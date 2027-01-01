"""Kiểm thử chuyên sâu các tính năng vận hành live production của VieVolatility."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import torch

from src.radar.api import app, get_service
from src.radar.baselines_live import (
    fit_and_save_baseline_models,
    load_baseline_models_meta,
    predict_incremental_baseline,
)
from src.radar.competition import issue_forecasts, list_forward_log
from src.radar.config import RadarConfig, VNMarketRules, get_ticker_exchange, get_ticker_price_limit
from src.radar import flows
from src.radar.ingestion import _CafeFListParser, sync_market_data_incremental
from src.radar.market_graph import build_live_panel_and_next_step
from src.radar.mlflow_registry import (
    predict_with_saved_st_gat_detailed,
    train_event_gated_ensemble,
)
from src.radar.news_alignment import align_to_forecast_session, parse_published_ict
from src.radar.quant_engine import run_paper_trading_ledger, simulate_vn_portfolio
from src.radar.service import RadarService, compute_freshness
from src.radar.storage import LiveRadarStore
from src.evaluation.protocol import split_by_date

ICT = timezone(timedelta(hours=7))


def _make_cfg(folder: Path, admin_token: str = "") -> RadarConfig:
    return RadarConfig(
        cohort="preperiod",
        live_dir=(folder / "live").resolve(),
        mlflow_tracking_uri=f"sqlite:///{(folder / 'mlflow.db').resolve().as_posix()}",
        mlflow_experiment="test_prod_exp",
        mlflow_model_name="test_stgat",
        admin_token=admin_token,
    )


class PreMarketNewsAlignmentTests(unittest.TestCase):
    def test_preopen_afterclose_intraday_utc_and_dateonly(self):
        cal = ["2026-01-05", "2026-01-06", "2026-01-07"]
        cal_set = set(cal)

        # 1. Tin sau đóng cửa 05/01 lúc 16:10 -> vào dự báo 06/01
        dt, ht = parse_published_ict("2026-01-05 16:10:00")
        self.assertTrue(ht)
        self.assertEqual(align_to_forecast_session(dt, ht, cal, cal_set), "2026-01-06")

        # 2. Tin sáng sớm trước ATO 06/01 lúc 08:30 -> vào dự báo 06/01
        dt, ht = parse_published_ict("06/01/2026 08:30")
        self.assertTrue(ht)
        self.assertEqual(align_to_forecast_session(dt, ht, cal, cal_set), "2026-01-06")

        # 3. Tin trong phiên 06/01 lúc 10:15 (>= 08:50) -> KHÔNG rò rỉ vào 06/01, chuyển sang 07/01
        dt, ht = parse_published_ict("06/01/2026 10:15")
        self.assertTrue(ht)
        self.assertEqual(align_to_forecast_session(dt, ht, cal, cal_set), "2026-01-07")

        # 4. Tin UTC ISO: 2026-01-05T08:00:00Z = 15:00 ICT -> sau ATO 05/01 -> vào dự báo 06/01
        dt, ht = parse_published_ict("2026-01-05T08:00:00Z")
        self.assertTrue(ht)
        self.assertEqual(dt.hour, 15)
        self.assertEqual(align_to_forecast_session(dt, ht, cal, cal_set), "2026-01-06")

        # 5. Tin chỉ có ngày / 00:00:00 trên 06/01 -> bảo thủ chuyển sang 07/01 (chống look-ahead)
        for raw in ("06/01/2026", "2026-01-06 00:00:00"):
            dt, ht = parse_published_ict(raw)
            self.assertFalse(ht)
            self.assertEqual(align_to_forecast_session(dt, ht, cal, cal_set), "2026-01-07")

        # 6. Chuỗi lỗi không đọc được -> trả None (không thay bằng datetime.now())
        dt, ht = parse_published_ict("2 gio truoc")
        self.assertIsNone(dt)
        self.assertFalse(ht)

    def test_cafef_stdlib_html_parser_fallback(self):
        sample = """
        <ul>
          <li>
            <span class="timeTitle">06/01/2026 07:45</span>
            <a href="/fpt-bao-lai-ky-luc.chn">FPT công bố lợi nhuận quý 4 tăng trưởng kỷ lục</a>
          </li>
        </ul>
        """
        parser = _CafeFListParser()
        parser.feed(sample)
        self.assertEqual(len(parser.items), 1)
        self.assertEqual(parser.items[0]["time"], "06/01/2026 07:45")
        self.assertIn("FPT", parser.items[0]["title"])


class CompetitionPreOpenSealingTests(unittest.TestCase):
    def test_rejects_afternoon_freeze_and_seals_preopen_with_hash(self):
        with TemporaryDirectory() as tmp:
            store = LiveRadarStore(_make_cfg(Path(tmp)))
            store.ensure_schema()
            panel = {
                "tickers": ["FPT", "MBB"],
                "dates": ["2026-01-05"],
                "last_closed_date": "2026-01-05",
                "next_trading_date": "2026-01-06",
                "sent_panel": {"news_count": np.array([[0, 0], [2, 0]], dtype=np.float32)},
            }
            preds = {"run_p6": np.array([0.021, 0.018]), "run_m0": np.array([0.020, 0.018])}

            # 15:45 chiều 05/01 -> KHÔNG được niêm phong sớm để chờ tin qua đêm!
            afternoon = datetime(2026, 1, 5, 15, 45, tzinfo=ICT)
            self.assertFalse(issue_forecasts(store, panel, preds, now=afternoon))
            self.assertFalse(issue_forecasts(store, panel, preds, now=datetime(2026, 1, 6, 2, 57, tzinfo=ICT)))

            # 08:30 sáng 06/01 -> niêm phong hợp lệ kèm mã băm SHA256
            morning = datetime(2026, 1, 6, 8, 30, tzinfo=ICT)
            self.assertTrue(issue_forecasts(store, panel, preds, now=morning))
            # Lần 2 trong cùng sáng -> bất biến (không ghi đè)
            self.assertFalse(issue_forecasts(store, panel, preds, now=morning))

            log = list_forward_log(store, champion_run="run_p6", challenger_run="run_m0")
            self.assertEqual(len(log), 1)
            self.assertEqual(log[0]["target_date"], "2026-01-06")
            self.assertEqual(len(log[0]["receipt_hash"]), 64)
            self.assertEqual(log[0]["fresh_news_tickers"], 1)


class QuantEngineMicrostructureTests(unittest.TestCase):
    def test_exchange_limits_suspended_lock_and_volatility_targeting(self):
        self.assertEqual(get_ticker_exchange("SHS"), "HNX")
        self.assertEqual(get_ticker_price_limit("SHS"), 0.10)
        self.assertEqual(get_ticker_exchange("VGI"), "UPCoM")
        self.assertEqual(get_ticker_price_limit("VGI"), 0.15)
        self.assertEqual(get_ticker_price_limit("FPT"), 0.07)

        # Kiểm tra khóa giao dịch khi observed_mask=False (mã 0 ngừng giao dịch phiên 1)
        targets = np.array([[0.5, 0.5], [0.0, 1.0], [0.0, 1.0]])
        opens = np.full((3, 2), 10.0)
        closes = np.full((3, 2), 10.0)
        obs = np.array([[True, True], [False, True], [True, True]])
        res = simulate_vn_portfolio(
            target_weights=targets,
            open_prices=opens,
            close_prices=closes,
            enforce_t25=False,
            no_trade_buffer=0.0,
            smoothing_alpha=1.0,
            max_weight=1.0,
            observed_mask=obs,
        )
        # Phiên 1: mã 0 bị khóa không cho bán ảo -> giữ nguyên 0.5
        self.assertAlmostEqual(res["exec_weights"][1, 0], 0.5, places=6)
        self.assertGreaterEqual(res["metrics"]["suspended_lock_count"], 1)

        # Kiểm tra Volatility Targeting giữ tiền mặt khi dự báo biến động cao hơn mục tiêu 15%
        high_vols = np.full((3, 2), 0.03)  # ~47.6%/năm >> 15%
        res_vt = simulate_vn_portfolio(
            target_weights=targets,
            open_prices=opens,
            close_prices=closes,
            enforce_t25=False,
            no_trade_buffer=0.0,
            smoothing_alpha=1.0,
            max_weight=1.0,
            target_ann_vol=0.15,
            est_vols=high_vols,
        )
        self.assertGreater(res_vt["metrics"]["mean_cash_pct"], 50.0)

    def test_paper_trading_unsettled_cash_t25_and_append_only_step(self):
        dates = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09"]
        tickers = ["VCB", "FPT"]
        sectors = ["Ngân hàng", "Công nghệ"]
        targets = np.array([[0.8, 0.2], [0.8, 0.2], [0.8, 0.2], [0.2, 0.8], [0.2, 0.8]])
        opens = np.full((5, 2), 50000.0)
        closes = np.full((5, 2), 50500.0)

        full = run_paper_trading_ledger(
            dates=dates,
            tickers=tickers,
            sectors=sectors,
            target_weights=targets,
            open_prices_raw=opens,
            close_prices_raw=closes,
            rules=VNMarketRules(),
            no_trade_buffer=0.01,
            smoothing_alpha=1.0,
            enforce_cash_t25=True,
        )
        # Ngày 4 (2026-01-08): bán ~600M VCB nhưng tiền bán bị khóa T+2.5 -> unsettled_cash_vnd > 500M
        # và lệnh mua FPT cùng phiên KHÔNG được tiêu tiền bán chưa về (chỉ tối đa tiền mặt dư từ ngày 0).
        day3_free_cash = full["nav_rows"][2]["cash_vnd"]
        day4_nav = full["nav_rows"][3]
        self.assertGreater(day4_nav["unsettled_cash_vnd"], 500_000_000.0)
        day4_buys_gross = sum(o["gross_vnd"] for o in full["order_rows"] if o["trading_date"] == "2026-01-08" and o["side"] == "BUY")
        self.assertLessEqual(day4_buys_gross, day3_free_cash)

        # Kiểm tra chạy tách 4 ngày đầu + 1 ngày append-only khớp tuyệt đối với chạy 5 ngày liền
        part1 = run_paper_trading_ledger(
            dates=dates[:4], tickers=tickers, sectors=sectors, target_weights=targets[:4],
            open_prices_raw=opens[:4], close_prices_raw=closes[:4], rules=VNMarketRules(),
            no_trade_buffer=0.01, smoothing_alpha=1.0, enforce_cash_t25=True,
        )
        part2 = run_paper_trading_ledger(
            dates=dates[4:], tickers=tickers, sectors=sectors, target_weights=targets[4:],
            open_prices_raw=opens[4:], close_prices_raw=closes[4:], rules=VNMarketRules(),
            no_trade_buffer=0.01, smoothing_alpha=1.0, enforce_cash_t25=True,
            initial_state=part1["final_state"],
        )
        self.assertEqual(part2["nav_rows"][0]["nav_vnd"], full["nav_rows"][4]["nav_vnd"])


class EnsembleIncrementalBaselineAndSchedulerTests(unittest.TestCase):
    def test_event_gated_ensemble_routing_and_incremental_baselines(self):
        with TemporaryDirectory() as tmp:
            cfg = _make_cfg(Path(tmp))
            store = LiveRadarStore(cfg)
            store.bootstrap_from_research()

            # Tạo panel nhỏ gọn nhưng thật trên dữ liệu bootstrap (dùng keyword plugin để nhanh)
            with patch.dict("os.environ", RADAR_SENTIMENT="keyword"):
                from src.sentiment_absa import get_production_absa_plugin
                get_production_absa_plugin.cache_clear()
                panel = build_live_panel_and_next_step(store, window_size=30, fevd_horizon=1, top_k=3, gamma_model=0.25)

            # Kiểm tra cache đồ thị tăng dần đã được tạo và tái sử dụng không cần tính lại VAR(1)
            cache_file = cfg.live_dir / "graph_cache_w30_h1.npz"
            self.assertTrue(cache_file.is_file())
            with patch("src.radar.market_graph.compute_diebold_yilmaz_var1", side_effect=AssertionError("should hit cache")):
                with patch.dict("os.environ", RADAR_SENTIMENT="keyword"):
                    panel2 = build_live_panel_and_next_step(store, window_size=30, fevd_horizon=1, top_k=3, gamma_model=0.25)
            np.testing.assert_allclose(panel["sector_spillover"], panel2["sector_spillover"])
            target = panel["next_trading_date"]
            articles = pd.DataFrame([
                dict(ticker=panel["tickers"][0], title="Tin trước giờ mở cửa", sapo="",
                     published_at=f"{target} 07:45", ingested_at=f"{target}T{at}+07:00", url=at)
                for at in ("08:00:00", "08:35:00.567", "08:50:00")
            ])
            with (patch.object(store, "load_news", return_value=articles),
                  patch.dict("os.environ", RADAR_SENTIMENT="keyword")):
                provisional = build_live_panel_and_next_step(store, window_size=30, fevd_horizon=1)
                sealed = build_live_panel_and_next_step(
                    store, window_size=30, fevd_horizon=1, latest_issue=(target, f"{target}T08:23:00+07:00"))
            self.assertEqual(provisional["aligned_news"]["forecast_date"].eq(target).sum(), 2)
            self.assertEqual(sealed["aligned_news"]["url"].tolist(), ["08:00:00"])

            # Giả lập kênh news_features 8 chiều để test huấn luyện 2-seed Event-Gated P6 vs M0 nhanh trên CPU
            t_len, n_stocks = panel["y"].shape
            rng = np.random.default_rng(7)
            panel["news_features"] = torch.tensor(rng.normal(0, 0.2, size=(t_len, n_stocks, 8)), dtype=torch.float32)
            panel["news_next"] = torch.tensor(rng.normal(0, 0.2, size=(n_stocks, 8)), dtype=torch.float32)
            fresh_next = np.zeros(n_stocks, dtype=bool)
            fresh_next[:5] = True
            panel["fresh_news_mask_next"] = fresh_next

            periods = split_by_date(panel["dates"])
            p6, m0 = train_event_gated_ensemble(panel, periods, seeds=(42, 123), max_epochs=2, device="cpu")
            self.assertEqual(p6["architecture"], "event_gated_ensemble")
            self.assertEqual(m0["architecture"], "price_graph_ensemble")

            det_p6 = predict_with_saved_st_gat_detailed(p6, panel)
            det_m0 = predict_with_saved_st_gat_detailed(m0, panel)
            # Khi KHÔNG có tin mới (index 5..29), P6 phải khớp tuyệt đối với M0!
            np.testing.assert_allclose(det_p6["next_pred"][5:], det_m0["next_pred"][5:], atol=1e-7)
            self.assertEqual(det_p6["routing_branch"][0], "MULTIMODAL")
            self.assertEqual(det_p6["routing_branch"][10], "PRICE_GRAPH")
            # Khoảng tin cậy 80% phải đảm bảo low <= pred <= high
            self.assertTrue(np.all(det_p6["next_low"] <= det_p6["next_pred"] + 1e-9))
            self.assertTrue(np.all(det_p6["next_pred"] <= det_p6["next_high"] + 1e-9))

            # Fit incremental baselines và kiểm tra suy luận sang ngày mới (không bị BASELINE_UNAVAILABLE)
            fit_and_save_baseline_models(cfg.registry_dir, panel, periods)
            meta = load_baseline_models_meta(cfg.registry_dir)
            self.assertIsNotNone(meta)
            for b_name in ("HAR-RV", "GARCH(1,1)", "XGBoost"):
                out = predict_incremental_baseline(b_name, meta, cfg.registry_dir, panel)
                self.assertIsNotNone(out, b_name)
                hist_b, next_b = out
                self.assertEqual(hist_b.shape, (t_len, n_stocks))
                self.assertEqual(next_b.shape, (n_stocks,))
                self.assertTrue(np.isfinite(next_b).all() and (next_b > 0).all())

    def test_scheduler_retries_failed_slot_and_skips_succeeded(self):
        with TemporaryDirectory() as tmp:
            cfg = _make_cfg(Path(tmp))
            store = LiveRadarStore(cfg)
            store.ensure_schema()
            t_pre = datetime(2026, 1, 6, 8, 25, tzinfo=ICT)

            # Lần 1 thất bại -> job_runs ghi FAILED, KHÔNG được đánh dấu SUCCESS
            with patch("src.radar.flows.task_sync_news", side_effect=RuntimeError("network down")), \
                 patch.object(LiveRadarStore, "bootstrap_from_research", return_value={}):
                triggered = flows.run_scheduler_step(cfg, now_vn=t_pre)
            self.assertEqual(triggered, ["pre_market"])
            self.assertFalse(store.has_succeeded_slot("2026-01-06", "pre_market"))

            # Ngay 1 phút sau (trong cooldown) -> chưa retry ngay
            triggered_soon = flows.run_scheduler_step(cfg, now_vn=t_pre + timedelta(minutes=1))
            self.assertEqual(triggered_soon, [])

            # Thiếu checkpoint, giá cũ hoặc chưa chốt không được chiếm slot thành công.
            for minute, state in [
                (6, {"status": "checkpoint_missing"}),
                (12, {"status": "stale"}),
                (18, {"status": "ready", "forecast_status": "PROVISIONAL"}),
            ]:
                with patch("src.radar.flows.task_sync_news", return_value={"new_articles": 0}), \
                     patch("src.radar.flows.task_refresh_serving_state", return_value=state), \
                     patch.object(LiveRadarStore, "bootstrap_from_research", return_value={}):
                    self.assertEqual(flows.run_scheduler_step(cfg, now_vn=t_pre + timedelta(minutes=minute)), ["pre_market"])
                self.assertFalse(store.has_succeeded_slot("2026-01-06", "pre_market"))

            # Lần thứ 5 đã chốt đúng ngày.
            with patch("src.radar.flows.task_sync_news", return_value={"new_articles": 1}), \
                 patch("src.radar.flows.task_refresh_serving_state", return_value={
                     "status": "ready", "forecast_status": "SEALED_PREMARKET", "next_trading_date": "2026-01-06"
                 }) as refresh, \
                 patch.object(LiveRadarStore, "bootstrap_from_research", return_value={}):
                triggered_retry = flows.run_scheduler_step(cfg, now_vn=t_pre + timedelta(minutes=24))
                self.assertTrue(refresh.call_args.kwargs["seal_premarket"])
            self.assertEqual(triggered_retry, ["pre_market"])
            self.assertTrue(store.has_succeeded_slot("2026-01-06", "pre_market"))

            # Đã thành công -> bỏ qua ở các nhịp sau
            self.assertEqual(flows.run_scheduler_step(cfg, now_vn=t_pre + timedelta(minutes=24)), [])

    def test_async_jobs_admin_token_and_freshness(self):
        f_stale = compute_freshness("2025-12-31", now_ict=datetime(2026, 1, 6, 16, 0, tzinfo=ICT))
        self.assertTrue(f_stale["is_stale"])
        self.assertEqual(f_stale["stale_sessions"], 2)

        f_ok = compute_freshness("2026-01-06", now_ict=datetime(2026, 1, 6, 16, 0, tzinfo=ICT))
        self.assertFalse(f_ok["is_stale"])
        future = compute_freshness("2026-12-31", datetime(2026, 12, 31, 15, 29, tzinfo=ICT))
        self.assertTrue(future["is_stale"])

        with TemporaryDirectory() as tmp:
            cfg = _make_cfg(Path(tmp), admin_token="secret-123")
            svc = RadarService(cfg)
            svc.store.ensure_schema()
            with (
                patch.dict(app.dependency_overrides, {get_service: lambda: svc}),
                patch("src.radar.api.get_radar_config", return_value=cfg),
                patch("src.radar.api.catchup_and_refresh_flow", return_value={"flow": "smart_catchup", "state": {"status": "checkpoint_missing"}}),
                patch.object(svc, "ensure_ready", return_value={"status": "checkpoint_missing", "message": "missing"}),
                TestClient(app) as client,
            ):
                self.assertTrue(client.get("/api/v1/auth/status").json()["admin_token_required"])
                # Thiếu token -> 401
                self.assertEqual(client.post("/api/v1/jobs/catchup?async_run=true", json={}).status_code, 401)
                # Đúng token -> 202 + job_id
                resp = client.post(
                    "/api/v1/jobs/catchup?async_run=true",
                    json={},
                    headers={"X-Radar-Token": "secret-123"},
                )
                self.assertEqual(resp.status_code, 202)
                job_id = resp.json()["job_id"]
                for _ in range(30):
                    st = client.get(f"/api/v1/jobs/{job_id}").json()
                    if st["status"] in {"SUCCESS", "FAILED"}:
                        break
                    time.sleep(0.05)
                self.assertEqual(st["status"], "SUCCESS")

                # Forward log CSV endpoint
                csv_resp = client.get("/api/v1/monitoring/forward-log?format=csv")
                self.assertEqual(csv_resp.status_code, 200)
                self.assertIn("target_date,issued_at,receipt_hash", csv_resp.text)


if __name__ == "__main__":
    unittest.main()
