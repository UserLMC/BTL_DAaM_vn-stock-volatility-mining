"""Kiểm thử toàn diện cho tầng công nghiệp hóa VieVolatility (`src/radar/`)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

from src.radar.api import app, get_service
from src.radar.calendar import next_business_date
from src.radar.config import RadarConfig, VNMarketRules
from src.radar import flows
from src.radar.mlflow_registry import RadarModelRegistry
from src.radar.ingestion import (
    compute_dynamic_count_back,
    detect_corporate_action_restatement,
    reconcile_or_quarantine_bar,
    sync_market_data_incremental,
    sync_news_incremental,
)
from src.radar.quant_engine import (
    compute_capped_inverse_variance_weights,
    project_bounded_simplex,
    run_paper_trading_ledger,
    simulate_vn_portfolio,
)
from src.radar.service import RadarService
from src.radar.storage import LiveRadarStore


def _make_temp_config(folder: Path) -> RadarConfig:
    return RadarConfig(
        cohort="preperiod",
        live_dir=(folder / "live").resolve(),
        mlflow_tracking_uri=f"sqlite:///{(folder / 'mlflow.db').resolve().as_posix()}",
        mlflow_experiment="test_radar_exp",
        mlflow_model_name="test_stgat",
    )


class InferenceOnlyTests(unittest.TestCase):
    def test_dashboard_stays_available_without_checkpoint(self):
        with TemporaryDirectory() as folder, patch.dict("os.environ", RADAR_SYNC_ON_STARTUP="false"):
            svc = RadarService(_make_temp_config(Path(folder)))
            with (patch.dict(app.dependency_overrides, {get_service: lambda: svc}),
                  patch.object(svc.store, "bootstrap_from_research", return_value={}),
                  patch.object(svc.registry, "train_and_register_walk_forward") as train):
                with TestClient(app) as client:
                    self.assertIn("VieVolatility", client.get("/").text)
                    self.assertEqual(client.get("/static/vievolatility.svg").status_code, 200)
                    self.assertEqual(client.get("/api/v1/health").json()["status"], "checkpoint_missing")
                    for path in ("ready", "radar/latest", "radar/ticker/FPT", "portfolio/paper-trading",
                                 "portfolio/backtest", "monitoring/overview", "spillover/network"):
                        response = client.get("/api/v1/" + path)
                        self.assertEqual(response.status_code, 503, path)
                        self.assertIn("checkpoint.pt", response.json()["detail"])
                    svc.registry.champion_dir.mkdir(exist_ok=True)
                    (svc.registry.champion_dir / "checkpoint.pt").touch()
                    self.assertIn("metadata.json", client.get("/api/v1/ready").json()["detail"])
                train.assert_not_called()

    def test_sync_never_trains_even_after_many_sessions(self):
        with TemporaryDirectory() as folder:
            cfg = _make_temp_config(Path(folder))
            refresh = getattr(flows.task_refresh_serving_state, "fn", flows.task_refresh_serving_state)
            with (patch.object(LiveRadarStore, "bootstrap_from_research", return_value={}),
                  patch.object(flows, "task_sync_market", return_value={"new_sessions": 60}),
                  patch.object(flows, "task_sync_news", return_value={"new_articles": 2}),
                  patch.object(flows, "task_refresh_serving_state", refresh),
                  patch.object(RadarModelRegistry, "train_and_register_walk_forward") as train):
                for flow in (flows.catchup_and_refresh_flow, flows.pre_market_forecast_flow,
                             flows.post_market_sync_flow, flows.bootstrap_radar_flow):
                    result = getattr(flow, "fn", flow)(cfg)
                    self.assertEqual(result.get("state", result)["status"], "checkpoint_missing")
                train.assert_not_called()


class RegistryTests(unittest.TestCase):
    def test_full_challenger_requires_news_before_retraining(self):
        with TemporaryDirectory() as folder:
            registry = RadarService(_make_temp_config(Path(folder))).registry
            registry.challenger_dir.mkdir()
            (registry.challenger_dir / "metadata.json").write_text(
                '{"alias":"@challenger","hyperparams":{"news_provider":"phobert_absa_v2"}}',
                encoding="utf-8",
            )
            self.assertIsNone(registry.get_challenger_metadata())
            (registry.challenger_dir / "checkpoint.pt").touch()
            with self.assertRaisesRegex(ValueError, "PhoBERT"):
                registry.train_and_register_walk_forward({})

    def test_only_current_champion_is_highlighted(self):
        with TemporaryDirectory() as folder:
            registry = RadarService(_make_temp_config(Path(folder))).registry
            registry._append_run_records([{"version": 1, "alias": "@champion"}])
            registry._append_run_records([{"version": 2, "alias": "@challenger"}])
            self.assertEqual(registry.load_runs_history()[0]["alias"], "@champion")
            registry._append_run_records([{"version": 3, "alias": "@champion"}])
            self.assertEqual([r["alias"] for r in registry.load_runs_history()],
                             ["@archived", "@challenger", "@champion"])
            registry._append_run_records([{"version": 4, "alias": "@challenger"}])
            self.assertEqual([r["alias"] for r in registry.load_runs_history()],
                             ["@archived", "@archived", "@champion", "@challenger"])


class QuantEngineVNTests(unittest.TestCase):
    def test_next_session_skips_exchange_closures(self):
        for last, expected in [
            ("2025-01-24", "2025-02-03"), ("2025-12-31", "2026-01-05"),
            ("2026-02-13", "2026-02-23"), ("2026-08-28", "2026-09-03"),
            ("2026-11-23", "2026-11-25"), ("2027-02-03", "2027-02-11"),
            ("2026-12-31", "2027-01-04"),
        ]:
            with self.subTest(last=last):
                self.assertEqual(next_business_date(last), expected)

    def test_t25_settlement_blocks_early_sell_until_t_plus_3(self):
        # 5 phiên, 2 tài sản giá đứng yên = 10 -> kiểm tra thuần túy cơ chế khóa T+2.5
        # Phiên 0: mua 100% mã A ([1, 0]).
        # Phiên 1 & 2: muốn đảo 100% sang mã B ([0, 1]), nhưng lô mua phiên 0 đang bị khóa T+2.5 (lock_sessions=2)!
        # Phiên 3 (ATO T+3): lô mua phiên 0 đã về tài khoản -> được phép bán A chuyển sang B!
        targets = np.array(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
                [0.0, 1.0],
                [0.0, 1.0],
            ]
        )
        prices = np.full((5, 2), 10.0)
        res_t25 = simulate_vn_portfolio(
            target_weights=targets,
            open_prices=prices,
            close_prices=prices,
            enforce_t25=True,
            no_trade_buffer=0.0,
            smoothing_alpha=1.0,
            rebalance_freq=1,
            max_weight=1.0,
            buy_cost_bps=0.0,
            sell_cost_bps=0.0,
            settlement_lock_sessions=2,
        )
        w = res_t25["exec_weights"]
        np.testing.assert_allclose(w[0], [1.0, 0.0], atol=1e-7)
        np.testing.assert_allclose(w[1], [1.0, 0.0], atol=1e-7)
        np.testing.assert_allclose(w[2], [1.0, 0.0], atol=1e-7)
        np.testing.assert_allclose(w[3], [0.0, 1.0], atol=1e-7)
        self.assertGreaterEqual(res_t25["metrics"]["t25_bind_count"], 2)

    def test_turnover_control_reduces_turnover_and_preserves_simplex(self):
        rng = np.random.default_rng(42)
        vols = rng.uniform(0.008, 0.035, size=(60, 10))
        targets = compute_capped_inverse_variance_weights(vols, max_weight=0.18)
        self.assertTrue(np.allclose(targets.sum(axis=1), 1.0, atol=1e-8))
        self.assertTrue((targets <= 0.18 + 1e-7).all())

        rets = rng.normal(0.0005, 0.015, size=(60, 10))
        closes = 20.0 * np.exp(np.cumsum(rets, axis=0))
        opens = np.vstack([np.full((1, 10), 20.0), closes[:-1]])

        naive = simulate_vn_portfolio(
            target_weights=targets,
            open_prices=opens,
            close_prices=closes,
            enforce_t25=True,
            no_trade_buffer=0.0,
            smoothing_alpha=1.0,
            rebalance_freq=1,
            max_weight=1.0,
        )
        controlled = simulate_vn_portfolio(
            target_weights=targets,
            open_prices=opens,
            close_prices=closes,
            enforce_t25=True,
            no_trade_buffer=0.02,
            smoothing_alpha=0.35,
            rebalance_freq=1,
            max_weight=0.18,
        )
        self.assertLess(
            controlled["metrics"]["avg_daily_turnover_pct"],
            naive["metrics"]["avg_daily_turnover_pct"] * 0.55,
        )
        np.testing.assert_allclose(controlled["exec_weights"].sum(axis=1), 1.0, atol=1e-7)

    def test_paper_trading_lot_size_100_and_t25_inventory(self):
        dates = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]
        tickers = ["VCB", "FPT"]
        sectors = ["Ngân hàng", "Công nghệ"]
        targets = np.array([[0.6, 0.4], [0.1, 0.9], [0.1, 0.9], [0.1, 0.9]])
        opens = np.full((4, 2), 50.0)   # 50 nghìn đồng -> tự nhân 1,000 = 50,000 VND/cp
        closes = np.full((4, 2), 50.5)
        ledger = run_paper_trading_ledger(
            dates=dates,
            tickers=tickers,
            sectors=sectors,
            target_weights=targets,
            open_prices_raw=opens,
            close_prices_raw=closes,
            rules=VNMarketRules(),
            no_trade_buffer=0.01,
            smoothing_alpha=1.0,
        )
        self.assertEqual(len(ledger["nav_rows"]), 4)
        self.assertTrue(all(o["shares"] % 100 == 0 and o["shares"] >= 100 for o in ledger["order_rows"]))
        # Không được có lệnh SELL nào trong ngày 06 hoặc 07 vì hàng mua ngày 05 phải tới ngày 08 mới bán được
        early_sells = [
            o for o in ledger["order_rows"]
            if o["side"] == "SELL" and o["trading_date"] in {"2026-01-06", "2026-01-07"}
        ]
        self.assertEqual(early_sells, [])
        day4_sells = [
            o for o in ledger["order_rows"]
            if o["side"] == "SELL" and o["trading_date"] == "2026-01-08"
        ]
        self.assertEqual(len(day4_sells), 1)

    def test_bounded_simplex_projection(self):
        w = project_bounded_simplex(
            target=np.array([0.7, 0.2, 0.1]),
            lower=np.array([0.15, 0.25, 0.0]),
            upper=np.array([0.45, 0.50, 0.50]),
        )
        self.assertAlmostEqual(float(w.sum()), 1.0, places=9)
        self.assertTrue(np.all(w >= np.array([0.15, 0.25, 0.0]) - 1e-8))
        self.assertTrue(np.all(w <= np.array([0.45, 0.50, 0.50]) + 1e-8))


class IngestionAndApiIntegrationTests(unittest.TestCase):
    def test_reconcile_quarantine_and_corporate_action_detector(self):
        bad_bar = {
            "trading_date": "2026-01-05",
            "ticker": "HPG",
            "open": 28.0,
            "high": 26.0,  # Lỗi high < open
            "low": 25.5,
            "close": 27.0,
            "volume": 1000000.0,
            "is_imputed": False,
        }
        fixed, ev_ok, _ = reconcile_or_quarantine_bar(
            bad_bar,
            prev_close=27.2,
            secondary_fetcher=lambda _tk, _d: {
                "open": 26800.0, "high": 27500.0, "low": 26500.0, "close": 27000.0, "volume": 1000000.0
            },
        )
        self.assertEqual(ev_ok, "AUTO_RECONCILED_OHLC")
        self.assertGreaterEqual(fixed["high"], max(fixed["open"], fixed["close"]))

        quarantined, ev_q, _ = reconcile_or_quarantine_bar(
            bad_bar, prev_close=27.2, secondary_fetcher=lambda _tk, _d: None
        )
        self.assertEqual(ev_q, "QUARANTINED_BAD_OHLC")
        self.assertTrue(quarantined["is_imputed"])
        self.assertEqual(quarantined["volume"], 0.0)

        old_df = pd.DataFrame(
            {"trading_date": ["2025-12-29", "2025-12-30", "2025-12-31"], "close": [30.0, 30.5, 31.0], "is_imputed": [False, False, False]}
        )
        split_df = pd.DataFrame(
            {"trading_date": ["2025-12-29", "2025-12-30", "2025-12-31", "2026-01-02"], "close": [25.0, 25.4, 25.8, 26.0]}
        )
        restated, diff = detect_corporate_action_restatement(old_df, split_df)
        self.assertTrue(restated)
        self.assertGreater(diff, 0.10)

        # Kiểm tra tính động số phiên cần kéo bù khi máy tắt ngắn ngày vs tắt cả năm
        from datetime import datetime, timedelta, timezone
        ict = timezone(timedelta(hours=7))
        self.assertEqual(
            compute_dynamic_count_back("2025-12-31", now_dt=datetime(2026, 1, 2, tzinfo=ict)),
            35,
        )
        year_gap_bars = compute_dynamic_count_back("2025-12-31", now_dt=datetime(2026, 12, 22, tzinfo=ict))
        self.assertGreaterEqual(year_gap_bars, 270)

    def test_end_to_end_bootstrap_sync_and_fastapi_endpoints(self):
        with TemporaryDirectory() as tmp:
            cfg = _make_temp_config(Path(tmp))
            store = LiveRadarStore(cfg)
            boot = store.bootstrap_from_research()
            self.assertEqual(boot["status"], "bootstrapped")
            last_d = boot["last_trading_date"]
            self.assertEqual(last_d, "2025-12-31")
            # Tin qua kỳ nghỉ Tết Dương lịch được gán vào đúng phiên dự báo.
            sync_news_incremental(store, custom_scraper=lambda tk, _known: [
                dict(ticker=tk, title="Tin đầu năm", sapo="", source="test",
                     published_at="2026-01-02 10:00:00", ingested_at="2026-01-02T10:01:00+07:00",
                     url="https://example.com/holiday")
            ] if tk == "FPT" else [])
            news = store.load_news()
            holiday = news.loc[news.url == "https://example.com/holiday", "trading_date"]
            self.assertEqual(holiday.tolist(), ["2026-01-05"])

            # Mô phỏng đồng bộ thêm 1 phiên mới năm 2026 + 2 bài tin mới mà không cần mạng ngoài
            ohlcv_prev = store.load_ohlcv()
            vni_prev = store.load_vnindex()

            def fake_market_fetcher(ticker: str, _count_back: int) -> pd.DataFrame:
                base = vni_prev if ticker == "VNINDEX" else ohlcv_prev[ohlcv_prev["ticker"] == ticker]
                tail = base[["trading_date", "open", "high", "low", "close", "volume"]].tail(12).copy()
                last_c = float(tail["close"].iloc[-1])
                new_row = pd.DataFrame(
                    [
                        {
                            "trading_date": "2026-01-05",
                            "open": round(last_c * 1.002, 2),
                            "high": round(last_c * 1.015, 2),
                            "low": round(last_c * 0.992, 2),
                            "close": round(last_c * 1.008, 2),
                            "volume": float(max(tail["volume"].iloc[-1], 100000.0)),
                        }
                    ]
                )
                return pd.concat([tail, new_row], ignore_index=True)

            sync_res = sync_market_data_incremental(store, custom_fetcher=fake_market_fetcher)
            self.assertEqual(sync_res["status"], "updated")
            self.assertEqual(sync_res["new_sessions"], 1)
            self.assertEqual(sync_res["last_trading_date"], "2026-01-05")

            news_res = sync_news_incremental(
                store,
                custom_scraper=lambda tk, _known: [
                    {
                        "ticker": tk,
                        "source": "TCBS",
                        "title": f"{tk} công bố lợi nhuận tăng trưởng vượt kế hoạch quý 4",
                        "sapo": "Doanh thu và biên lợi nhuận khởi sắc mạnh.",
                        "published_at": "2026-01-05 16:10:00",
                        "ingested_at": "2026-01-06T07:55:00+07:00",
                        "url": f"https://example.com/news/{tk}/20260105",
                    }
                ]
                if tk in {"MBB", "FPT"}
                else [],
            )
            self.assertEqual(news_res["status"], "updated")
            self.assertEqual(news_res["new_articles"], 2)

            svc = RadarService(cfg)
            # Stand-in predictions exercise the real API and ledger without any training.
            graph = json.loads((cfg.research_data_dir / "processed/run_summary.json").read_text())["graph"]
            hp = {key: graph[key] for key in ("gamma", "fevd_horizon", "window_size", "top_k")}
            metadata = dict(alias="@champion", run_id="fixture", model_name="ST-GAT",
                            version="v1", hyperparams=hp)
            svc.registry.champion_dir.mkdir(exist_ok=True)
            (svc.registry.champion_dir / "metadata.json").write_text(json.dumps(metadata))
            (svc.registry.champion_dir / "checkpoint.pt").touch()

            def predict(_bundle, panel):
                days, tickers = panel["y"].shape
                preds = 0.02 + 0.005 * np.sin(np.arange(days)[:, None] + np.arange(tickers))
                return preds, preds[-1]

            bundles = ({"metadata": metadata, "hyperparams": hp}, None)
            load = self.enterContext(patch.object(svc.registry, "load_active_bundles", return_value=bundles))
            self.enterContext(patch("src.radar.service.predict_with_saved_st_gat", side_effect=predict))
            self.enterContext(patch.dict("os.environ", RADAR_SYNC_ON_STARTUP="false"))
            train = self.enterContext(patch.object(svc.registry, "train_and_register_walk_forward",
                                                   side_effect=AssertionError("unexpected training")))
            ready = svc.ensure_ready()
            self.assertEqual(ready["last_closed_date"], "2026-01-05")
            self.assertEqual(ready["next_trading_date"], "2026-01-06")
            train.assert_not_called()

            app.dependency_overrides[get_service] = lambda: svc
            try:
                with TestClient(app) as client:
                    r_root = client.get("/")
                    self.assertEqual(r_root.status_code, 200)
                    self.assertIn("VieVolatility", r_root.text)
                    for path in ("/static/app.js", "/static/styles.css"):
                        self.assertEqual(client.get(path).status_code, 200)

                    # Khi tin mới đến và cache giá cũ, các request phải dùng chung một lần tính.
                    svc.store.news_path.touch()
                    np.savez(svc.registry.baselines_cache_path, dates=["2025-12-31"])
                    load.reset_mock()
                    self.assertEqual(client.get("/api/v1/ready").status_code, 200)
                    load.assert_not_called()
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        states = list(pool.map(lambda _: svc._get_or_compute_state(), range(4)))
                    load.assert_called_once()
                    self.assertTrue(all(s is states[0] for s in states))
                    with patch.object(svc.registry, "missing_champion_files", return_value=["checkpoint.pt"]):
                        self.assertEqual(client.get("/api/v1/ready").status_code, 503)
                    r_health = client.get("/api/v1/health")
                    self.assertEqual(r_health.status_code, 200)
                    self.assertEqual(r_health.json()["last_closed_date"], "2026-01-05")

                    plugins = r_health.json()["plugins"]
                    for old, key in (("tv1_sentiment", "sentiment"), ("tv2_spillover_graph", "spillover_graph"),
                                     ("tv3_forecaster", "forecaster")):
                        self.assertEqual(plugins[old], plugins[key])
                    self.assertFalse(plugins["forecaster"]["multimodal_ready"])
                    state = svc._get_or_compute_state()
                    for key in ("gamma", "fevd_horizon", "window_size", "top_k"):
                        self.assertEqual(state["panel"][key], state["champion_meta"]["hyperparams"][key])
                    # Tin sau giờ đóng cửa 05/01 (16:10) thuộc khung tin qua đêm trước ATO 06/01 nên PHẢI đi vào dự báo 06/01.
                    for ticker, expected in (("MBB", 1), ("FPT", 1)):
                        idx = state["panel"]["tickers"].index(ticker)
                        self.assertEqual(state["sent_panel"]["news_count"][-1, idx], expected)

                    r_radar = client.get("/api/v1/radar/latest")
                    self.assertEqual(r_radar.status_code, 200)
                    self.assertEqual(len(r_radar.json()["forecasts"]), 30)
                    self.assertEqual(r_radar.json()["target_date"], "2026-01-06")
                    self.assertEqual(state["baselines"], {})

                    r_tk = client.get("/api/v1/radar/ticker/FPT")
                    self.assertEqual(r_tk.status_code, 200)
                    self.assertEqual(r_tk.json()["ticker"], "FPT")
                    self.assertEqual(r_tk.json()["har_rv_pred_daily_vol_pct"], [])
                    self.assertEqual(state["baselines"], {})

                    r_sp = client.get("/api/v1/spillover/network")
                    self.assertEqual(r_sp.status_code, 200)
                    self.assertEqual(len(r_sp.json()["sector_names"]), 6)

                    r_bt = client.get("/api/v1/portfolio/backtest?enforce_t25=true&no_trade_buffer=0.015")
                    self.assertEqual(r_bt.status_code, 200)
                    bt_data = r_bt.json()
                    ctrl_row = next(
                        m for m in bt_data["metrics"] if m["strategy"] == "ST-GAT (T+2.5 + Turnover Ctrl)"
                    )
                    naive_row = next(
                        m for m in bt_data["metrics"] if m["strategy"] == "ST-GAT (Naive Daily Rebalance)"
                    )
                    self.assertLess(ctrl_row["avg_daily_turnover_pct"], naive_row["avg_daily_turnover_pct"])
                    self.assertEqual(len(bt_data["missing_baselines"]), 3)
                    self.assertTrue(np.isfinite(ctrl_row["net_sharpe_ratio"]))

                    r_pt = client.get("/api/v1/portfolio/paper-trading")
                    self.assertEqual(r_pt.status_code, 200)
                    self.assertGreater(len(r_pt.json()["nav_history"]), 200)

                    r_mon = client.get("/api/v1/monitoring/overview")
                    self.assertEqual(r_mon.status_code, 200)
                    self.assertEqual([m["alias"] for m in r_mon.json()["active_models"]], ["@champion"])
                    selected = r_mon.json()["research_evidence"]["top_graph_configs"][0]
                    for key, value in r_mon.json()["forecast_graph"].items():
                        self.assertEqual(value, selected[key])
                    self.assertEqual(r_mon.json()["drift_gate"]["status"], "BASELINE_UNAVAILABLE")
                    panel = state["panel"]
                    values = np.full(tuple(panel["y"].shape), 0.02)
                    np.savez(svc.registry.baselines_cache_path, dates=panel["dates"], tickers=panel["tickers"],
                             har_rv=values, garch=values, xgboost=values)
                    restored = client.get("/api/v1/monitoring/overview").json()
                    self.assertIn(restored["drift_gate"]["status"], {"HEALTHY", "WATCH", "RETRAIN_RECOMMENDED"})
                    self.assertEqual(client.get("/api/v1/portfolio/backtest").json()["missing_baselines"], [])
                    train.assert_not_called()
            finally:
                app.dependency_overrides.clear()


if __name__ == "__main__":
    unittest.main()
