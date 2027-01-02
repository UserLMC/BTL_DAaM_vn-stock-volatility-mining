"""Tầng dịch vụ nghiệp vụ trung tâm (RadarService) kết nối Storage, Registry, Spillover và Quant Engine."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from threading import Lock

import numpy as np
import pandas as pd

from src.evaluation.protocol import EPS_VOL, split_by_date

from .baselines_live import BASELINE_MODELS_FILE, load_baseline_models_meta, predict_incremental_baseline
from .calendar import is_trading_day
from .competition import (
    competition_status,
    frozen_forecasts,
    issue_forecasts,
    list_forward_log,
    score_forecasts,
)
from .config import (
    DEFAULT_MARKET_RULES,
    RadarConfig,
    get_radar_config,
    get_ticker_exchange,
    get_ticker_price_limit,
)
from .market_graph import build_live_panel_and_next_step, compute_spillover_analytics
from .mlflow_registry import (
    HAS_MLFLOW,
    RadarModelRegistry,
    compute_pointwise_qlike,
    predict_with_saved_st_gat,
    predict_with_saved_st_gat_detailed,
)
from .model_comparison import research_comparison
from .plugins import ASPECT_NAMES, get_plugin_status
from .quant_engine import (
    compute_capped_inverse_variance_weights,
    run_paper_trading_ledger,
    simulate_vn_portfolio,
)
from .storage import LiveRadarStore
from .rolling import snapshot, history
from .universe_version import verify_pair
from .rolling_evaluation import monitoring

ICT = timezone(timedelta(hours=7))

# Lưu tham chiếu gốc để unit test patch `predict_with_saved_st_gat` vẫn hoạt động chính xác.
_ORIG_PREDICT_ST_GAT = predict_with_saved_st_gat

# Prefect / background threads tạo RadarService riêng trong cùng tiến trình API.
_state_lock = Lock()
_baseline_lock = Lock()


class CheckpointUnavailable(RuntimeError):
    """Radar can still serve the dashboard and sync raw data."""


def compute_freshness(last_closed_date: str, now_ict: datetime | None = None) -> dict:
    """Đánh giá độ tươi của dữ liệu giá đóng cửa so với lịch giao dịch HOSE hiện tại (ICT)."""
    now = (now_ict or datetime.now(ICT)).astimezone(ICT)
    expected = now.date() if (now.hour, now.minute) >= (15, 30) else (now.date() - timedelta(days=1))
    while not is_trading_day(expected):
        expected -= timedelta(days=1)

    last_d = date.fromisoformat(str(last_closed_date)[:10])
    missed = 0
    if last_d < expected:
        cur = last_d + timedelta(days=1)
        while cur <= expected:
            if is_trading_day(cur):
                missed += 1
            cur += timedelta(days=1)

    is_stale = last_d != expected
    expected_iso = expected.isoformat()
    if last_d > expected:
        msg = f"Giá ngày {last_closed_date} vượt quá phiên đã đóng gần nhất ({expected_iso})."
    elif is_stale:
        msg = (
            f"Dữ liệu giá đóng cửa mới đến {last_closed_date}, chậm {missed} phiên so với phiên đóng cửa gần nhất ({expected_iso})."
        )
    else:
        msg = f"Dữ liệu giá đóng cửa đã cập nhật đến phiên gần nhất ({last_closed_date})."
    return {
        "last_closed_date": str(last_closed_date)[:10],
        "expected_last_closed_date": expected_iso,
        "is_stale": is_stale,
        "stale_sessions": missed,
        "message": msg,
    }


class RadarService:
    """Quản lý bộ nhớ đệm thông minh theo mtime và phục vụ dữ liệu cho FastAPI / CLI / Dashboard."""

    research_mode = False

    def __init__(self, config: RadarConfig | None = None):
        self.config = config or get_radar_config()
        self.store = LiveRadarStore(self.config)
        self.registry = RadarModelRegistry(self.store)
        self._cache_signature: tuple | None = None
        self._cached_state: dict | None = None

    def _current_signature(self) -> tuple:
        ohlcv_m = self.store.ohlcv_path.stat().st_mtime_ns if self.store.ohlcv_path.exists() else 0
        news_m = self.store.news_path.stat().st_mtime_ns if self.store.news_path.exists() else 0
        files = [
            folder / name
            for folder in (self.registry.champion_dir, self.registry.challenger_dir)
            for name in ("checkpoint.pt", "metadata.json")
        ]
        files.append(self.registry.baselines_cache_path)
        files.append(self.registry.registry_dir / BASELINE_MODELS_FILE)
        files.extend((self.store.vnindex_path, self.store.tickers_path))
        files.append(self.store.live_dir / "universe_events.csv")
        files.append(self.store.live_dir / "official_events.csv")
        files.append(self.registry.registry_dir / "universe.json")
        return (ohlcv_m, news_m, *(p.stat().st_mtime_ns if p.exists() else 0 for p in files),
                self.store.edit_revision() if self.store.rolling else 0, self.store.latest_issue())

    def reader_version(self) -> str:
        """Include the two time boundaries that can change status without a data write."""
        now = datetime.now(ICT)
        replay = self.store.live_dir / "membership_replay.json"
        replay_m = replay.stat().st_mtime_ns if replay.exists() else 0
        stamp = (self.store.live_dir.name, self._current_signature(), self.store.news_sync_status(),
                 replay_m, now.date().isoformat(), now.hour >= 9, (now.hour, now.minute) >= (15, 30))
        return sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest()[:24]

    def require_checkpoint(self) -> None:
        missing = self.registry.missing_champion_files()
        if missing:
            raise CheckpointUnavailable(
                f"Thiếu {', '.join(missing)} trong registry/champion của kho {self.config.cohort}. "
                "Hãy khôi phục bộ checkpoint và metadata cùng phiên bản rồi nhấn Thử lại. "
                "VieVolatility không tự huấn luyện."
            )
        if self.store.rolling is True:
            try:
                verify_pair(self.store)
            except (ValueError, OSError, KeyError) as exc:
                raise CheckpointUnavailable(f"Không thể xác nhận phiên bản rổ. {exc}") from exc

    def ensure_ready(self, *, seal_premarket: bool = False) -> dict:
        boot = self.store.bootstrap_from_research(force=False)
        try:
            state = self._get_or_compute_state()
        except CheckpointUnavailable as exc:
            return {
                "status": "checkpoint_missing",
                "message": str(exc),
                "bootstrap": boot,
                "training": None,
            }
        issued = False
        scored = score_forecasts(self.store, state["panel"])
        freshness = self._freshness_info(state["panel"]["last_closed_date"])
        if seal_premarket and state["challenger_meta"] and not freshness["is_stale"]:
            issued = issue_forecasts(
                self.store,
                state["panel"],
                dict(zip(state["runs"], (state["next_pred"], state["challenger_next"]))),
            )
            # Re-read the winning record even if another worker won INSERT OR IGNORE.
            state = self._get_or_compute_state()
        self._materialize_ledgers(state)
        return {
            "bootstrap": boot,
            "status": "stale" if freshness["is_stale"] else "ready",
            "freshness": freshness,
            "training": None,
            "last_closed_date": state["panel"]["last_closed_date"],
            "next_trading_date": state["panel"]["next_trading_date"],
            "forecast_status": self._forecast_status(state, freshness),
            "champion_version": state["champion_meta"].get("version", "v1"),
            "paired_sessions_scored": scored,
            "paired_forecast_issued": issued,
            "competition": competition_status(self.store, state["champion_meta"], state["challenger_meta"]),
        }

    def _get_or_compute_state(self) -> dict:
        with _state_lock:
            return self._load_state()

    def _infer_bundle(self, bundle: dict, panel: dict) -> dict:
        if predict_with_saved_st_gat is not _ORIG_PREDICT_ST_GAT or (
            "state_dict" not in bundle and "m0_members" not in bundle
        ):
            hist_preds, next_pred = predict_with_saved_st_gat(bundle, panel)
            next_arr = np.asarray(next_pred, dtype=np.float64)
            n = len(next_arr)
            fresh_next = panel.get("fresh_news_mask_next", np.zeros(n, dtype=bool))
            return {
                "hist_preds": hist_preds,
                "next_pred": next_arr,
                "next_low": np.maximum(next_arr * 0.70, EPS_VOL),
                "next_high": np.maximum(next_arr * 1.35, next_arr),
                "next_std": np.zeros(n, dtype=np.float64),
                "routing_branch": ["PRICE_GRAPH"] * n,
                "fresh_news_mask_next": np.asarray(fresh_next, dtype=bool),
            }
        return predict_with_saved_st_gat_detailed(bundle, panel)

    def _load_state(self) -> dict:
        self.require_checkpoint()
        if not self.store.is_bootstrapped():
            self.store.bootstrap_from_research(force=False)

        sig = self._current_signature()
        if self._cached_state is not None and self._cache_signature == sig:
            return self._cached_state

        bundle, challenger = self.registry.load_active_bundles()
        universe = None
        if self.store.rolling:
            meta = self.store.load_tickers()
            version = verify_pair(self.store)
            axis = sorted(meta.ticker)
            if any(not b or list(b["tickers"]) != axis for b in (bundle, challenger)):
                raise CheckpointUnavailable("Hai mô hình phải dùng đúng trục mã của rổ.")
            universe = snapshot(self.store, self.store.load_ohlcv(), dict(zip(meta.ticker, meta.sector)), version)
            if universe.get("pool_version", version["pool_version"]) != version["pool_version"]:
                raise CheckpointUnavailable("Phiên đã chốt bằng phiên bản rổ khác.")
        panel = build_live_panel_and_next_step(self.store, checkpoint=bundle["hyperparams"],
                                               latest_issue=sig[-1], universe=universe)
        if universe and universe["target_date"] != panel["next_trading_date"]:
            raise RuntimeError("Dữ liệu giá thay đổi giữa lúc chọn rổ và suy luận.")
        detail = self._infer_bundle(bundle, panel)
        hist_preds = detail["hist_preds"]
        next_pred = detail["next_pred"]

        runs = (bundle["metadata"]["run_id"],)
        challenger_next = None
        forecast_status = "PROVISIONAL"
        if challenger:
            runs += (challenger["metadata"]["run_id"],)
            hp = challenger["hyperparams"]
            other = panel
            if any(hp.get(k) != panel[k] for k in ("window_size", "fevd_horizon", "top_k", "gamma")):
                other = build_live_panel_and_next_step(self.store, checkpoint=hp, latest_issue=sig[-1], universe=universe)
                if any(other[k] != panel[k] for k in ("tickers", "dates", "next_trading_date")):
                    raise ValueError("Hai mô hình phải dự báo cùng phiên và cùng rổ.")
            challenger_next = self._infer_bundle(challenger, other)["next_pred"]
            frozen = frozen_forecasts(self.store, panel, runs, (next_pred, challenger_next))
            if frozen:
                next_pred, challenger_next = frozen
                forecast_status = "SEALED_PREMARKET"
        for pred in (next_pred, challenger_next):
            if pred is not None and (np.shape(pred) != (len(panel["tickers"]),)
                                     or not np.isfinite(pred).all() or np.any(pred <= 0)):
                raise ValueError("Dự báo biến động thiếu mã, không hữu hạn hoặc không dương.")
        spill_latest = compute_spillover_analytics(panel, target_date=panel["next_trading_date"])

        self._cached_state = {
            "panel": panel,
            "champion_meta": bundle.get("metadata", {}),
            "challenger_meta": challenger["metadata"] if challenger else None,
            "runs": runs,
            "challenger_next": challenger_next,
            "hist_preds": hist_preds,
            "next_pred": next_pred,
            "next_low": detail["next_low"],
            "next_high": detail["next_high"],
            "next_std": detail["next_std"],
            "routing_branch": detail["routing_branch"],
            "fresh_news_mask_next": detail["fresh_news_mask_next"],
            "forecast_status": forecast_status,
            "baselines": {},
            "baselines_next": {},
            "price_mtime": sig[0],
            "spill_latest": spill_latest,
            "sent_panel": panel["sent_panel"],
        }
        self._cache_signature = sig
        return self._cached_state

    def _oos_slice(self, state: dict) -> slice:
        """Cố định mốc bắt đầu Out-of-Sample theo metadata của Champion thay vì trượt dần theo tổng số ngày."""
        dates = state["panel"]["dates"]
        if not self.research_mode:
            test_start = state.get("champion_meta", {}).get("window", {}).get("test_start")
            if test_start and test_start in dates:
                start_idx = dates.index(test_start)
                if start_idx < len(dates):
                    return slice(start_idx, len(dates))
        return split_by_date(dates)["test"]

    def _baseline(self, state: dict, name: str) -> np.ndarray | None:
        """Ưu tiên suy luận tăng dần từ `baselines_models.json`; fallback sang `baselines_predictions.npz` khớp phiên."""
        with _baseline_lock:
            values = state["baselines"]
            if name in values:
                return values[name]
            panel = state["panel"]

            # 1. Đường suy luận tăng dần (hoạt động vĩnh viễn trên mọi phiên live mới)
            if not self.research_mode:
                models_meta = load_baseline_models_meta(self.registry.registry_dir)
                if models_meta is not None:
                    inc = predict_incremental_baseline(name, models_meta, self.registry.registry_dir, panel)
                    if inc is not None:
                        hist_p, next_p = inc
                        test = self._oos_slice(state)
                        if hist_p.shape == tuple(panel["y"].shape) and np.isfinite(hist_p[test]).all():
                            values[name] = hist_p
                            state.setdefault("baselines_next", {})[name] = next_p
                            return hist_p

            # 2. Fallback sang file cache tĩnh (bảo toàn tương thích kiểm thử & bản nghiên cứu)
            cache = self.registry.baselines_cache_path
            if not cache.is_file() or cache.stat().st_mtime_ns < state.get("price_mtime", 0):
                return None
            key = {"HAR-RV": "har_rv", "GARCH(1,1)": "garch", "XGBoost": "xgboost", "GRU": "gru"}[name]
            with np.load(cache, allow_pickle=False) as data:
                if (
                    "dates" not in data
                    or "tickers" not in data
                    or key not in data
                    or data["dates"].tolist() != panel["dates"]
                    or data["tickers"].tolist() != panel["tickers"]
                ):
                    return None
                preds = data[key]
                test = self._oos_slice(state)
                if preds.shape != tuple(panel["y"].shape) or not np.isfinite(preds[test]).all():
                    return None
                values[name] = preds
                return preds

    def _materialize_ledgers(self, state: dict) -> None:
        """Cập nhật bảng forecast_ledger và sổ cái Paper-Trading 1 tỷ VND trong SQLite."""
        panel = state["panel"]
        dates = panel["dates"]
        next_date = panel["next_trading_date"]
        tickers = panel["tickers"]
        sectors = panel["sectors"]
        y_np = panel["y"].numpy()
        hist_preds = state["hist_preds"]
        next_pred = state["next_pred"]
        champ_ver = str(state["champion_meta"].get("version", "v1"))
        top_sources = state["spill_latest"]["top_source_per_ticker"]
        sent_arr = state["sent_panel"]["sentiment"]
        cnt_arr = state["sent_panel"]["news_count"]

        recent_start = max(10, len(dates) - 25)
        forecast_rows: list[dict] = []
        universe = panel.get("universe")
        membership = {u["target_date"]: set(u["active"]) for u in history(self.store, 26)} if universe else {}

        for ti in range(recent_start, len(dates)):
            for ni, tk in enumerate(tickers):
                if universe and (tk not in membership.get(dates[ti], ()) or not panel["observed"][ti, ni]):
                    continue
                pv = float(hist_preds[ti, ni])
                rv = float(y_np[ti, ni])
                hist_col = y_np[:ti, ni]
                pct = float(np.mean(hist_col <= pv) * 100.0) if len(hist_col) > 0 else 50.0
                regime = (
                    "HIGH" if pct >= 90 else ("ELEVATED" if pct >= 75 else ("NORMAL" if pct >= 30 else "LOW"))
                )
                asp_vec = sent_arr[ti, ni]
                dom_idx = int(np.argmax(np.abs(asp_vec)))
                forecast_rows.append(
                    {
                        "target_date": dates[ti],
                        "ticker": tk,
                        "sector": sectors[ni],
                        "model_name": state["champion_meta"]["model_name"],
                        "model_version": champ_ver,
                        "pred_vol": round(pv, 6),
                        "realized_vol": round(rv, 6),
                        "qlike_error": round(compute_pointwise_qlike(rv, pv), 6),
                        "sq_error": round((rv - pv) ** 2, 10),
                        "risk_regime": regime,
                        "vol_percentile": round(pct, 1),
                        "top_spillover_from": top_sources.get(tk, ""),
                        "news_count_3d": int(cnt_arr[max(0, ti - 2) : ti + 1, ni].sum()),
                        "sentiment_score": round(float(asp_vec.sum()), 4),
                        "aspect_driver": ASPECT_NAMES[dom_idx],
                    }
                )

        ti_next = len(dates)
        for ni, tk in enumerate(tickers):
            if universe and tk not in universe["active"]:
                continue
            pv = float(next_pred[ni])
            pct = float(np.mean(y_np[:, ni] <= pv) * 100.0)
            regime = (
                "HIGH" if pct >= 90 else ("ELEVATED" if pct >= 75 else ("NORMAL" if pct >= 30 else "LOW"))
            )
            asp_vec = sent_arr[ti_next, ni]
            dom_idx = int(np.argmax(np.abs(asp_vec)))
            forecast_rows.append(
                {
                    "target_date": next_date,
                    "ticker": tk,
                    "sector": sectors[ni],
                    "model_name": state["champion_meta"]["model_name"],
                    "model_version": champ_ver,
                    "pred_vol": round(pv, 6),
                    "realized_vol": None,
                    "qlike_error": None,
                    "sq_error": None,
                    "risk_regime": regime,
                    "vol_percentile": round(pct, 1),
                    "top_spillover_from": top_sources.get(tk, ""),
                    "news_count_3d": int(cnt_arr[max(0, ti_next - 2) : ti_next + 1, ni].sum()),
                    "sentiment_score": round(float(asp_vec.sum()), 4),
                    "aspect_driver": ASPECT_NAMES[dom_idx],
                }
            )

        self.store.upsert_forecasts(forecast_rows, replace_pending=next_date if universe else None)
        self._materialize_paper(panel, hist_preds, state=state)

    def _materialize_paper(self, panel, hist_preds, state: dict | None = None):
        dates, tickers, sectors = panel["dates"], panel["tickers"], panel["sectors"]
        if state is not None:
            test_sl = self._oos_slice(state)
        else:
            test_sl = split_by_date(dates)["test"]
        oos_dates = dates[test_sl]
        opens, closes, _, volumes, obs_mask = self._extract_market_matrices(oos_dates, tickers)
        vni_df = self.store.load_vnindex().set_index("trading_date").loc[oos_dates]
        vni_o = vni_df["open"].to_numpy(dtype=np.float64)
        vni_c = vni_df["close"].to_numpy(dtype=np.float64)
        targets = compute_capped_inverse_variance_weights(hist_preds[test_sl])

        if self.research_mode:
            ledger = run_paper_trading_ledger(
                dates=oos_dates,
                tickers=tickers,
                sectors=sectors,
                target_weights=targets,
                open_prices_raw=opens,
                close_prices_raw=closes,
                vni_opens_raw=vni_o,
                vni_closes_raw=vni_c,
                enforce_cash_t25=False,
            )
            self.store.save_paper_trading_snapshot(
                nav_rows=ledger["nav_rows"],
                position_rows=ledger["position_rows"],
                order_rows=ledger["order_rows"],
            )
            return

        # Chế độ live: áp chuẩn TTCK VN (khóa tiền bán T+2.5, trần/sàn theo sàn, trượt giá, chặn mã ngừng GD)
        # và vận hành append-only (chỉ nối thêm phiên mới, không xóa lịch sử lệnh cũ!).
        price_limits = np.asarray(
            panel.get("price_limits") or [get_ticker_price_limit(tk) for tk in tickers],
            dtype=np.float64,
        )
        rules_sig = sha256(
            json.dumps(
                {
                    "start_date": oos_dates[0],
                    "tickers": tickers,
                    "rules": DEFAULT_MARKET_RULES.to_dict(),
                    "cash_t25": True,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]

        meta = self.store.get_paper_meta()
        existing_nav = self.store.get_paper_trading_state(max_orders=1)["nav_history"]

        if (
            existing_nav
            and meta.get("rules_sig") == rules_sig
            and meta.get("start_date") == oos_dates[0]
            and meta.get("last_date") in oos_dates
            and "state_json" in meta
        ):
            last_d = meta["last_date"]
            if last_d == oos_dates[-1]:
                return
            pos = oos_dates.index(last_d)
            delta_sl = slice(pos + 1, len(oos_dates))
            delta_ledger = run_paper_trading_ledger(
                dates=oos_dates[delta_sl],
                tickers=tickers,
                sectors=sectors,
                target_weights=targets[delta_sl],
                open_prices_raw=opens[delta_sl],
                close_prices_raw=closes[delta_sl],
                vni_opens_raw=vni_o[delta_sl],
                vni_closes_raw=vni_c[delta_sl],
                observed_mask=obs_mask[delta_sl],
                volumes=volumes[delta_sl],
                price_limits=price_limits,
                slippage_bps=DEFAULT_MARKET_RULES.default_slippage_bps,
                adv_cap_pct=DEFAULT_MARKET_RULES.default_adv_cap_pct,
                enforce_cash_t25=True,
                initial_state=json.loads(meta["state_json"]),
            )
            self.store.append_paper_trading_delta(
                new_nav_rows=delta_ledger["nav_rows"],
                position_rows=delta_ledger["position_rows"],
                new_order_rows=delta_ledger["order_rows"],
            )
            self.store.set_paper_meta(
                {
                    "rules_sig": rules_sig,
                    "start_date": oos_dates[0],
                    "last_date": oos_dates[-1],
                    "state_json": json.dumps(delta_ledger["final_state"]),
                }
            )
            return

        ledger = run_paper_trading_ledger(
            dates=oos_dates,
            tickers=tickers,
            sectors=sectors,
            target_weights=targets,
            open_prices_raw=opens,
            close_prices_raw=closes,
            vni_opens_raw=vni_o,
            vni_closes_raw=vni_c,
            observed_mask=obs_mask,
            volumes=volumes,
            price_limits=price_limits,
            slippage_bps=DEFAULT_MARKET_RULES.default_slippage_bps,
            adv_cap_pct=DEFAULT_MARKET_RULES.default_adv_cap_pct,
            enforce_cash_t25=True,
        )
        self.store.save_paper_trading_snapshot(
            nav_rows=ledger["nav_rows"],
            position_rows=ledger["position_rows"],
            order_rows=ledger["order_rows"],
        )
        self.store.set_paper_meta(
            {
                "rules_sig": rules_sig,
                "start_date": oos_dates[0],
                "last_date": oos_dates[-1],
                "state_json": json.dumps(ledger["final_state"]),
            }
        )

    def _extract_market_matrices(
        self, dates_subset: list[str], tickers: list[str]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
        ohlcv = self.store.load_ohlcv()
        all_dates = sorted(ohlcv["trading_date"].unique().tolist())
        first_idx = all_dates.index(dates_subset[0])
        prev_close_vec = None
        if first_idx > 0:
            prev_d = all_dates[first_idx - 1]
            prev_sub = ohlcv[ohlcv["trading_date"] == prev_d].set_index("ticker").reindex(tickers)
            prev_close_vec = prev_sub["close"].to_numpy(dtype=np.float64)

        indexed = ohlcv.set_index(["trading_date", "ticker"])
        grid = pd.MultiIndex.from_product([dates_subset, tickers], names=["trading_date", "ticker"])
        reidx = indexed.reindex(grid)
        shape = (len(dates_subset), len(tickers))
        opens = reidx["open"].to_numpy(dtype=np.float64).reshape(shape)
        closes = reidx["close"].to_numpy(dtype=np.float64).reshape(shape)
        volumes = reidx["volume"].fillna(0.0).to_numpy(dtype=np.float64).reshape(shape)
        imputed = reidx["is_imputed"].fillna(True).astype(bool).to_numpy(dtype=bool).reshape(shape)
        return opens, closes, prev_close_vec, volumes, ~imputed

    def _extract_price_matrices(
        self, dates_subset: list[str], tickers: list[str]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        opens, closes, prev_c, _, _ = self._extract_market_matrices(dates_subset, tickers)
        return opens, closes, prev_c

    def _forecast_state(self):
        return self._get_or_compute_state()

    def _forecast_status(self, state: dict, freshness: dict) -> str:
        if self.research_mode:
            return "REPLAY"
        if freshness["is_stale"]:
            return "STALE"
        if state.get("forecast_status") == "SEALED_PREMARKET":
            return "SEALED_PREMARKET"
        now = datetime.now(ICT)
        if state["panel"]["next_trading_date"] == now.date().isoformat() and now.hour >= 9:
            return "MISSED_PREMARKET"
        return "PROVISIONAL"

    def _freshness_info(self, last_closed_date: str) -> dict:
        if self.research_mode:
            return {
                "last_closed_date": last_closed_date,
                "expected_last_closed_date": last_closed_date,
                "is_stale": False,
                "stale_sessions": 0,
                "message": "Bản phát lại nghiên cứu cố định.",
            }
        return compute_freshness(last_closed_date)

    def get_health(self) -> dict:
        try:
            state = self._forecast_state()
        except CheckpointUnavailable as exc:
            return {"status": "checkpoint_missing", "service": "VieVolatility", "message": str(exc)}
        panel = state["panel"]
        freshness = self._freshness_info(panel["last_closed_date"])
        test_end = state["champion_meta"].get("window", {}).get("test_end")
        model_age_days = None
        if test_end:
            try:
                model_age_days = max((date.fromisoformat(panel["last_closed_date"]) - date.fromisoformat(test_end)).days, 0)
            except Exception:
                model_age_days = None

        status = self._forecast_status(state, freshness)
        news_sync = {} if self.research_mode else self.store.news_sync_status()
        degraded = status == "MISSED_PREMARKET" or news_sync.get("status") in {"partial", "unverified"}
        universe = panel.get("universe") or {}
        sectors = universe.get("sector_health", {})
        degraded |= any(row["status"] != "OK" or row["gaps"] for row in sectors.values())
        return {
            "status": "stale" if freshness["is_stale"] else ("degraded" if degraded else "ok"),
            "service": "VieVolatility",
            "cohort": self.config.cohort,
            "research_mode": self.research_mode,
            "last_closed_date": panel["last_closed_date"],
            "next_trading_date": panel["next_trading_date"],
            "forecast_status": status,
            "news_sync": news_sync,
            "freshness": freshness,
            "model_age_days": model_age_days,
            "n_tickers": len((panel.get("universe") or {}).get("active", panel["tickers"])),
            "model_tickers": len(panel["tickers"]),
            "universe_mode": "rolling" if panel.get("universe") else "fixed",
            "universe_revision": (panel.get("universe") or {}).get("revision"),
            "snapshot_id": self.reader_version() if not self.research_mode and self.store.rolling else None,
            "pool_version": universe.get("pool_version"),
            "sector_health": sectors,
            "total_sessions": len(panel["dates"]),
            "storage": self.store.engine_info(),
            "last_job_runs": [] if self.research_mode else self.store.get_recent_jobs(limit=5),
            "mlflow": {
                "sdk_installed": HAS_MLFLOW,
                "tracking_uri": self.config.mlflow_tracking_uri,
                "experiment": self.config.mlflow_experiment,
                "champion": state["champion_meta"],
                "challenger": state["challenger_meta"],
            },
            "plugins": get_plugin_status(state["champion_meta"]),
        }

    def get_pre_market_radar(self) -> dict:
        state = self._forecast_state()
        panel = state["panel"]
        dates = panel["dates"]
        next_date = panel["next_trading_date"]
        tickers = panel["tickers"]
        sectors = panel["sectors"]
        exchanges = panel.get("exchanges") or [get_ticker_exchange(tk) for tk in tickers]
        price_limits = panel.get("price_limits") or [get_ticker_price_limit(tk, ex) for tk, ex in zip(tickers, exchanges)]
        y_np = panel["y"].numpy()
        next_pred = state["next_pred"]
        next_low = state.get("next_low", np.maximum(next_pred * 0.70, EPS_VOL))
        next_high = state.get("next_high", np.maximum(next_pred * 1.35, next_pred))
        next_std = state.get("next_std", np.zeros_like(next_pred))
        routing_branch = state.get("routing_branch", ["MULTIMODAL"] * len(tickers))
        last_realized = y_np[-1]
        spill = state["spill_latest"]
        sent_arr = state["sent_panel"]["sentiment"]
        cnt_arr = state["sent_panel"]["news_count"]
        shock_arr = state["sent_panel"]["news_shock"]

        universe = panel.get("universe")
        selected = set(universe["active"] if universe else tickers)
        indices = [i for i, tk in enumerate(tickers) if tk in selected]
        suggested_w = np.zeros_like(next_pred)
        if indices:
            suggested_w[indices] = compute_capped_inverse_variance_weights(next_pred[indices])

        rows = []
        ti_next = len(dates)
        y_tail_252 = y_np[-252:]
        for ni, tk in enumerate(tickers):
            if tk not in selected:
                continue
            pv = float(next_pred[ni])
            pl = float(next_low[ni])
            ph = float(next_high[ni])
            ps = float(next_std[ni])
            prev_rv = float(last_realized[ni])
            ma20_rv = float(y_np[-20:, ni].mean())
            pct = float(np.mean(y_np[:, ni] <= pv) * 100.0)
            pct_252 = float(np.mean(y_tail_252[:, ni] <= pv) * 100.0)
            regime = (
                "HIGH" if pct >= 90 else ("ELEVATED" if pct >= 75 else ("NORMAL" if pct >= 30 else "LOW"))
            )
            asp_vec = sent_arr[ti_next, ni]
            dom_idx = int(np.argmax(np.abs(asp_vec)))
            fresh_cnt = int(cnt_arr[ti_next, ni])
            rows.append(
                {
                    "ticker": tk,
                    **({"trend": [round(float(y)*100,3) if obs else None
                                  for y,obs in zip(y_np[-20:,ni],panel["observed"][-20:,ni])]} if universe else {}),
                    "role": universe["members"][tk]["role"] if universe else "FIXED",
                    "sector": sectors[ni],
                    "exchange": exchanges[ni],
                    "price_limit_pct": round(float(price_limits[ni]) * 100.0, 1),
                    "pred_daily_vol_pct": round(pv * 100.0, 3),
                    "pred_low_daily_vol_pct": round(pl * 100.0, 3),
                    "pred_high_daily_vol_pct": round(ph * 100.0, 3),
                    "pred_uncertainty_pct": round(ps * 100.0, 3),
                    "pred_ann_vol_pct": round(pv * np.sqrt(252.0) * 100.0, 2),
                    "last_realized_vol_pct": round(prev_rv * 100.0, 3),
                    "ma20_vol_pct": round(ma20_rv * 100.0, 3),
                    "vol_change_vs_ma20_pct": round((pv / max(ma20_rv, EPS_VOL) - 1.0) * 100.0, 1),
                    "vol_percentile": round(pct, 1),
                    "vol_percentile_252d": round(pct_252, 1),
                    "risk_regime": regime,
                    "top_spillover_source": spill["top_source_per_ticker"].get(tk, ""),
                    "has_fresh_news": fresh_cnt > 0,
                    "fresh_news_count": fresh_cnt,
                    "routing_branch": routing_branch[ni],
                    "news_count_5d": int(cnt_arr[max(0, ti_next - 4) : ti_next + 1, ni].sum()),
                    "news_shock_z": round(float(shock_arr[ti_next, ni]), 2),
                    "sentiment_score": round(float(asp_vec.sum()), 3),
                    "dominant_aspect": ASPECT_NAMES[dom_idx],
                    "aspect_breakdown": {
                        ASPECT_NAMES[k]: round(float(asp_vec[k]), 3) for k in range(len(ASPECT_NAMES))
                    },
                    "suggested_weight_pct": round(float(suggested_w[ni]) * 100.0, 2),
                }
            )
        rows.sort(key=lambda r: r["pred_daily_vol_pct"], reverse=True)

        news_df = self.store.load_news() if self.research_mode else panel["aligned_news"]
        if universe and not news_df.empty:
            news_df = news_df[news_df.ticker.isin(selected)]
        recent_news = []
        if not news_df.empty:
            if self.research_mode:
                news_df = news_df.copy()
                news_df["forecast_date"] = news_df["trading_date"].astype(str).str.slice(0, 10)
            latest_n = news_df.sort_values("trading_date", ascending=False).head(25).copy()
            latest_n["used_in_next_forecast"] = latest_n["forecast_date"].astype(str) == next_date
            recent_news = latest_n[
                [
                    "trading_date", "forecast_date", "used_in_next_forecast",
                    "ticker", "sector", "source", "title", "aspect", "sentiment_score", "url",
                ]
            ].fillna("").to_dict(orient="records")

        high_cnt = sum(1 for r in rows if r["risk_regime"] == "HIGH")
        elev_cnt = sum(1 for r in rows if r["risk_regime"] == "ELEVATED")
        fresh_tickers_cnt = sum(1 for r in rows if r["has_fresh_news"])
        mean_ann_vol = round(float(np.mean([r["pred_ann_vol_pct"] for r in rows])), 2) if rows else None

        freshness = self._freshness_info(panel["last_closed_date"])
        return {
            "target_date": next_date,
            "universe": universe,
            "research_mode": self.research_mode,
            "last_closed_date": panel["last_closed_date"],
            "forecast_status": self._forecast_status(state, freshness),
            "freshness": freshness,
            "news_sync": {} if self.research_mode else self.store.news_sync_status(),
            "champion_model": {
                "name": state["champion_meta"].get("model_name", "ST-GAT (Price + Graph)"),
                "version": state["champion_meta"].get("version", "v1"),
                "architecture": state["champion_meta"].get("architecture", "single"),
                "val_qlike": round(float(state["champion_meta"].get("metrics", {}).get("val_qlike", 0.0)), 6),
                "test_qlike": round(float(state["champion_meta"].get("metrics", {}).get("test_qlike", 0.0)), 6),
            },
            "kpis": {
                "contagion_regime": spill["contagion_regime"],
                "current_tsi_pct": spill["current_tsi_pct"],
                "historical_mean_tsi_pct": spill["historical_mean_tsi_pct"],
                "mean_predicted_ann_vol_pct": mean_ann_vol,
                "high_risk_tickers": high_cnt,
                "elevated_risk_tickers": elev_cnt,
                "fresh_news_tickers": fresh_tickers_cnt,
            },
            "forecasts": rows,
            "recent_news": recent_news,
        }

    def get_ticker_detail(self, ticker: str, lookback: int = 90) -> dict:
        state = self._forecast_state()
        panel = state["panel"]
        tk = ticker.upper()
        if tk not in (panel.get("universe") or {}).get("active", panel["tickers"]):
            raise KeyError(f"Mã {tk} không thuộc danh mục theo dõi.")
        ni = panel["tickers"].index(tk)
        dates = panel["dates"][-lookback:]
        next_date = panel["next_trading_date"]
        realized = (panel["y"].numpy()[-lookback:, ni] * 100.0).round(4).tolist()
        if panel.get("universe"):
            realized = [y if obs else None for y,obs in zip(realized,panel["observed"][-lookback:,ni])]
        predicted = (state["hist_preds"][-lookback:, ni] * 100.0).round(4).tolist()
        har = self._baseline(state, "HAR-RV")
        har_pred = []
        if har is not None and np.isfinite(har[-lookback:, ni]).all():
            har_pred = (har[-lookback:, ni] * 100.0).round(4).tolist()
        har_next = state.get("baselines_next", {}).get("HAR-RV")
        har_next_pct = round(float(har_next[ni] * 100.0), 4) if har_next is not None else None

        next_pred_val = float(state["next_pred"][ni])
        next_low_val = float(state.get("next_low", np.maximum(state["next_pred"] * 0.70, EPS_VOL))[ni])
        next_high_val = float(state.get("next_high", np.maximum(state["next_pred"] * 1.35, state["next_pred"]))[ni])
        exchanges = panel.get("exchanges") or [get_ticker_exchange(t) for t in panel["tickers"]]
        price_limits = panel.get("price_limits") or [get_ticker_price_limit(t, ex) for t, ex in zip(panel["tickers"], exchanges)]

        news_df = self.store.load_news() if self.research_mode else panel["aligned_news"]
        tk_news = []
        if not news_df.empty:
            sub = news_df[news_df["ticker"] == tk].copy()
            if not sub.empty:
                if self.research_mode:
                    sub["forecast_date"] = sub["trading_date"].astype(str).str.slice(0, 10)
                sub = sub.sort_values("trading_date", ascending=False).head(15)
                sub["used_in_next_forecast"] = sub["forecast_date"].astype(str) == next_date
                tk_news = sub[
                    ["trading_date", "forecast_date", "used_in_next_forecast", "source", "title", "aspect", "sentiment_score", "url"]
                ].fillna("").to_dict(orient="records")

        return {
            "ticker": tk,
            "sector": panel["sectors"][ni],
            "forecast_status": self._forecast_status(state, self._freshness_info(panel["last_closed_date"])),
            "exchange": exchanges[ni],
            "price_limit_pct": round(float(price_limits[ni]) * 100.0, 1),
            "next_trading_date": next_date,
            "next_pred_daily_vol_pct": round(next_pred_val * 100.0, 4),
            "next_pred_low_pct": round(next_low_val * 100.0, 4),
            "next_pred_high_pct": round(next_high_val * 100.0, 4),
            "har_rv_next_pred_pct": har_next_pct,
            "dates": dates,
            "realized_daily_vol_pct": realized,
            "st_gat_pred_daily_vol_pct": predicted,
            "har_rv_pred_daily_vol_pct": har_pred,
            "recent_news": tk_news,
        }

    def get_spillover_network(self, target_date: str | None = None) -> dict:
        state = self._forecast_state()
        return compute_spillover_analytics(state["panel"], target_date=target_date)

    def run_backtest_comparison(
        self,
        enforce_t25: bool = True,
        no_trade_buffer: float = DEFAULT_MARKET_RULES.default_no_trade_buffer,
        smoothing_alpha: float = DEFAULT_MARKET_RULES.default_smoothing_alpha,
        rebalance_freq: int = DEFAULT_MARKET_RULES.default_rebalance_freq,
        max_weight: float = DEFAULT_MARKET_RULES.default_max_weight,
        buy_cost_bps: float = DEFAULT_MARKET_RULES.total_buy_cost_bps,
        sell_cost_bps: float = DEFAULT_MARKET_RULES.total_sell_cost_bps,
        slippage_bps: float = 0.0,
        target_ann_vol: float | None = None,
    ) -> dict:
        """So sánh trực tiếp chiến lược ST-GAT có T+2.5, biên độ theo sàn, chặn mã ngừng GD & tùy chọn Volatility Targeting."""
        state = self._get_or_compute_state()
        panel = state["panel"]
        test_sl = self._oos_slice(state)
        test_dates = panel["dates"][test_sl]
        tickers = panel["tickers"]
        sectors = panel["sectors"]

        opens, closes, prev_c, _, obs_mask = self._extract_market_matrices(test_dates, tickers)
        price_limits = np.asarray(
            panel.get("price_limits") or [get_ticker_price_limit(tk) for tk in tickers],
            dtype=np.float64,
        )
        n_days, n_stocks = opens.shape

        st_preds = state["hist_preds"][test_sl]
        st_targets_capped = compute_capped_inverse_variance_weights(st_preds, max_weight=max_weight)
        st_targets_uncapped = compute_capped_inverse_variance_weights(st_preds, max_weight=1.0)

        common_market_kw = dict(
            price_limits=price_limits,
            observed_mask=obs_mask,
            slippage_bps=slippage_bps,
        )

        sim_configs: list[tuple[str, np.ndarray, dict]] = [
            (
                "ST-GAT (T+2.5 + Turnover Ctrl)",
                st_targets_capped,
                dict(
                    enforce_t25=enforce_t25,
                    no_trade_buffer=no_trade_buffer,
                    smoothing_alpha=smoothing_alpha,
                    rebalance_freq=rebalance_freq,
                    max_weight=max_weight,
                    buy_cost_bps=buy_cost_bps,
                    sell_cost_bps=sell_cost_bps,
                    target_ann_vol=target_ann_vol,
                    est_vols=st_preds if target_ann_vol else None,
                    **common_market_kw,
                ),
            ),
            (
                "ST-GAT (Naive Daily Rebalance)",
                st_targets_uncapped,
                dict(
                    enforce_t25=enforce_t25,
                    no_trade_buffer=0.0,
                    smoothing_alpha=1.0,
                    rebalance_freq=1,
                    max_weight=1.0,
                    buy_cost_bps=buy_cost_bps,
                    sell_cost_bps=sell_cost_bps,
                    **common_market_kw,
                ),
            ),
        ]

        for b_name in ("GARCH(1,1)", "HAR-RV", "XGBoost"):
            baseline = self._baseline(state, b_name)
            if baseline is None:
                continue
            b_preds = baseline[test_sl]
            b_targets = compute_capped_inverse_variance_weights(b_preds, max_weight=max_weight)
            sim_configs.append(
                (
                    f"{b_name} (Controlled)",
                    b_targets,
                    dict(
                        enforce_t25=enforce_t25,
                        no_trade_buffer=no_trade_buffer,
                        smoothing_alpha=smoothing_alpha,
                        rebalance_freq=rebalance_freq,
                        max_weight=max_weight,
                        buy_cost_bps=buy_cost_bps,
                        sell_cost_bps=sell_cost_bps,
                        target_ann_vol=target_ann_vol,
                        est_vols=b_preds if target_ann_vol else None,
                        **common_market_kw,
                    ),
                )
            )

        eq_targets = np.full((n_days, n_stocks), 1.0 / n_stocks, dtype=np.float64)
        sim_configs.append(
            (
                "Equal-Weighted (1/N)",
                eq_targets,
                dict(
                    enforce_t25=enforce_t25,
                    no_trade_buffer=no_trade_buffer,
                    smoothing_alpha=1.0,
                    rebalance_freq=max(rebalance_freq, 5),
                    max_weight=1.0,
                    buy_cost_bps=buy_cost_bps,
                    sell_cost_bps=sell_cost_bps,
                    **common_market_kw,
                ),
            )
        )

        y_test = panel["y"].numpy()[test_sl]
        obs_test = panel["observed"].numpy()[test_sl].astype(bool) if "observed" in panel else obs_mask
        model_qlike: dict[str, float | None] = {}
        for label, arr in [
            ("ST-GAT (T+2.5 + Turnover Ctrl)", st_preds),
            ("ST-GAT (Naive Daily Rebalance)", st_preds),
            *((f"{name} (Controlled)", preds[test_sl]) for name, preds in state["baselines"].items()),
        ]:
            yt = np.maximum(y_test[obs_test], EPS_VOL)
            yp = np.maximum(arr[obs_test], EPS_VOL)
            r = (yt ** 2) / (yp ** 2)
            model_qlike[label] = round(float(np.mean(r - np.log(r) - 1.0)), 6)

        metrics_table = []
        nav_series: dict[str, list[float]] = {}
        dd_series: dict[str, list[float]] = {}
        proposed_exec_w = None

        for strat_name, t_w, kwargs in sim_configs:
            res = simulate_vn_portfolio(
                target_weights=t_w,
                open_prices=opens,
                close_prices=closes,
                prev_first_close=prev_c,
                **kwargs,
            )
            if strat_name == "ST-GAT (T+2.5 + Turnover Ctrl)":
                proposed_exec_w = res["exec_weights"]
            metrics_table.append(
                {
                    "strategy": strat_name,
                    **res["metrics"],
                    "test_vol_qlike": model_qlike.get(strat_name),
                }
            )
            nav_series[strat_name] = np.round(res["net_nav"], 5).tolist()
            dd_series[strat_name] = np.round(res["net_drawdown"] * 100.0, 3).tolist()

        vni_df = self.store.load_vnindex().set_index("trading_date").loc[test_dates]
        vni_o = vni_df[["open"]].to_numpy(dtype=np.float64)
        vni_c = vni_df[["close"]].to_numpy(dtype=np.float64)
        vni_res = simulate_vn_portfolio(
            target_weights=np.ones((n_days, 1), dtype=np.float64),
            open_prices=vni_o,
            close_prices=vni_c,
            enforce_t25=False,
            no_trade_buffer=0.0,
            smoothing_alpha=1.0,
            rebalance_freq=1,
            max_weight=1.0,
            buy_cost_bps=0.0,
            sell_cost_bps=0.0,
        )
        metrics_table.append(
            {
                "strategy": "VN-Index (Benchmark)",
                **vni_res["metrics"],
                "test_vol_qlike": None,
            }
        )
        nav_series["VN-Index (Benchmark)"] = np.round(vni_res["net_nav"], 5).tolist()
        dd_series["VN-Index (Benchmark)"] = np.round(vni_res["net_drawdown"] * 100.0, 3).tolist()

        sector_alloc = []
        if proposed_exec_w is not None:
            mean_w = proposed_exec_w.mean(axis=0)
            for sec in sorted(set(sectors)):
                w_sec = sum(float(mean_w[i]) for i, s in enumerate(sectors) if s == sec) * 100.0
                sector_alloc.append({"sector": sec, "mean_weight_pct": round(w_sec, 2)})
            sector_alloc.sort(key=lambda x: x["mean_weight_pct"], reverse=True)

        return {
            "first_date": test_dates[0],
            "last_date": test_dates[-1],
            "n_sessions": n_days,
            "parameters": {
                "enforce_t25": enforce_t25,
                "no_trade_buffer": no_trade_buffer,
                "smoothing_alpha": smoothing_alpha,
                "rebalance_freq": rebalance_freq,
                "max_weight": max_weight,
                "buy_cost_bps": buy_cost_bps,
                "sell_cost_bps": sell_cost_bps,
                "slippage_bps": slippage_bps,
                "target_ann_vol": target_ann_vol,
            },
            "metrics": metrics_table,
            "missing_baselines": [
                name for name in ("HAR-RV", "GARCH(1,1)", "XGBoost") if name not in state["baselines"]
            ],
            "dates": test_dates,
            "nav_series": nav_series,
            "drawdown_pct_series": dd_series,
            "sector_allocation": sector_alloc,
        }

    def get_paper_trading_summary(self) -> dict:
        self.require_checkpoint()
        pt = self.store.get_paper_trading_state(max_orders=150)
        if not pt["nav_history"]:
            self.ensure_ready()
            pt = self.store.get_paper_trading_state(max_orders=150)

        navs = pt["nav_history"]
        latest = navs[-1] if navs else {}
        init_cap = DEFAULT_MARKET_RULES.initial_capital_vnd
        total_pnl = float(latest.get("nav_vnd", init_cap)) - init_cap
        total_fees = sum(float(r["fees_taxes_vnd"]) for r in navs)
        locked_positions = sum(
            1 for p in pt["positions"] if (p["locked_t1_shares"] + p["locked_t2_shares"]) > 0
        )
        return {
            "account_rules": DEFAULT_MARKET_RULES.to_dict(),
            "summary": {
                "initial_capital_vnd": init_cap,
                "current_nav_vnd": latest.get("nav_vnd", init_cap),
                "total_pnl_vnd": round(total_pnl, 0),
                "total_return_pct": round(total_pnl / init_cap * 100.0, 2),
                "cash_vnd": latest.get("cash_vnd", init_cap),
                "unsettled_cash_vnd": latest.get("unsettled_cash_vnd", 0.0),
                "equity_vnd": latest.get("equity_vnd", 0.0),
                "locked_t25_equity_vnd": latest.get("locked_equity_vnd", 0.0),
                "current_drawdown_pct": latest.get("drawdown_pct", 0.0),
                "cumulative_fees_taxes_vnd": round(total_fees, 0),
                "tickers_with_locked_t25_lots": locked_positions,
                "last_marked_date": latest.get("trading_date", ""),
            },
            **pt,
        }

    def get_forward_log(self, limit: int = 200) -> list[dict]:
        try:
            state = self._get_or_compute_state()
            champ_run = state["champion_meta"].get("run_id")
            chal_run = state["challenger_meta"].get("run_id") if state.get("challenger_meta") else None
        except CheckpointUnavailable:
            champ_run, chal_run = None, None
        return list_forward_log(self.store, champion_run=champ_run, challenger_run=chal_run, limit=limit)

    def get_monitoring_overview(self, rolling_window: int = 20) -> dict:
        """Theo dõi Drift mô hình trực tuyến + Đối chiếu Champion vs Challenger + Nhật ký Forward & Job Runs."""
        state = self._get_or_compute_state()
        panel = state["panel"]
        test_sl = self._oos_slice(state)

        dates_oos = panel["dates"][test_sl]
        y_oos = np.maximum(panel["y"].numpy()[test_sl], EPS_VOL)
        obs_oos = panel["observed"].numpy()[test_sl].astype(bool) if "observed" in panel else np.ones_like(y_oos, dtype=bool)
        st_oos = np.maximum(state["hist_preds"][test_sl], EPS_VOL)

        def rolling(predictions):
            if predictions is None:
                return []
            ratio = (y_oos / np.maximum(predictions[test_sl], EPS_VOL)) ** 2
            ql = ratio - np.log(ratio) - 1.0
            daily = np.where(obs_oos.any(axis=1), np.where(obs_oos, ql, 0.0).sum(axis=1) / np.maximum(obs_oos.sum(axis=1), 1), np.nan)
            return pd.Series(daily).rolling(rolling_window, min_periods=5).mean().bfill().round(4).tolist()

        def vol_series(predictions):
            if predictions is None:
                return []
            return (predictions[test_sl].mean(axis=1) * 100.0).round(4).tolist()

        har_preds = self._baseline(state, "HAR-RV")
        gar_preds = self._baseline(state, "GARCH(1,1)")
        xgb_preds = self._baseline(state, "XGBoost")
        gru_preds = self._baseline(state, "GRU")

        s_st = rolling(state["hist_preds"])
        s_har = rolling(har_preds)
        s_gar = rolling(gar_preds)
        s_xgb = rolling(xgb_preds)
        s_gru = rolling(gru_preds)
        v_har = vol_series(har_preds)
        v_gar = vol_series(gar_preds)
        v_xgb = vol_series(xgb_preds)
        v_gru = vol_series(gru_preds)

        if not s_gru and self.registry.baselines_cache_path.is_file():
            with np.load(self.registry.baselines_cache_path, allow_pickle=False) as archive:
                if {"dates", "tickers", "gru"}.issubset(archive.files) and archive["tickers"].tolist() == panel["tickers"]:
                    saved_dates = archive["dates"].tolist()
                    saved_test = split_by_date(saved_dates)["test"]
                    saved_gru = archive["gru"][saved_test]
                    y_by_date = dict(zip(dates_oos, y_oos))
                    gru_vol_map = {}
                    gru_q_map = {}
                    for day, preds_row in zip(saved_dates[saved_test], saved_gru):
                        if np.isfinite(preds_row).all():
                            gru_vol_map[day] = round(float(preds_row.mean()) * 100.0, 4)
                            if day in y_by_date:
                                ratio = (y_by_date[day] / np.maximum(preds_row, EPS_VOL)) ** 2
                                gru_q_map[day] = float(np.mean(ratio - np.log(ratio) - 1.0))
                    if gru_vol_map:
                        v_gru = [gru_vol_map.get(day) for day in dates_oos]
                    q_gru_raw = pd.Series([gru_q_map.get(day, np.nan) for day in dates_oos], dtype="float64")
                    if q_gru_raw.notna().sum() >= 5:
                        first_v, last_v = q_gru_raw.first_valid_index(), q_gru_raw.last_valid_index()
                        rolled = q_gru_raw.rolling(rolling_window, min_periods=5).mean()
                        rolled.loc[first_v:last_v] = rolled.loc[first_v:last_v].bfill()
                        s_gru = [round(float(v), 4) if pd.notna(v) else None for v in rolled]

        latest_st_q = s_st[-1]
        latest_har_q = s_har[-1] if s_har else None
        if latest_har_q is None:
            drift_status = "BASELINE_UNAVAILABLE"
            drift_msg = "Chưa có dự báo HAR-RV khớp dữ liệu hiện tại. Chưa thể đánh giá độ lệch."
        elif latest_st_q <= latest_har_q:
            drift_status = "HEALTHY"
            drift_msg = (
                f"ST-GAT đang dẫn đầu: Rolling {rolling_window}D QLIKE = {latest_st_q:.4f} "
                f"(tốt hơn HAR-RV = {latest_har_q:.4f})."
            )
        elif latest_st_q <= latest_har_q * 1.05:
            drift_status = "WATCH"
            drift_msg = (
                f"ST-GAT tiệm cận baseline ({latest_st_q:.4f} vs HAR-RV {latest_har_q:.4f}) — tiếp tục theo dõi."
            )
        else:
            drift_status = "RETRAIN_RECOMMENDED"
            drift_msg = (
                f"Cảnh báo Drift: Rolling {rolling_window}D QLIKE của ST-GAT ({latest_st_q:.4f}) "
                f"cao hơn HAR-RV ({latest_har_q:.4f}) trên 5% -> khuyến nghị chạy `python -m src.radar.cli retrain`."
            )

        research_evidence = {}
        stat_path = self.config.research_data_dir / "processed/stat_tests.csv"
        if stat_path.exists():
            st_df = pd.read_csv(stat_path)
            research_evidence["adf_arch_summary"] = {
                "total_series": len(st_df),
                "return_stationary_count": int(st_df["ret_stationary"].sum()),
                "volatility_stationary_count": int(st_df["vol_stationary"].sum()),
                "arch_effect_count": int(st_df["has_arch_effect"].sum()),
            }
        grid_path = self.config.research_data_dir / "processed/graph_grid_search.csv"
        if grid_path.exists():
            g_df = pd.read_csv(grid_path)
            # A two-run screening score cannot outrank a six-run finalist.
            g_df = g_df.dropna(subset=["rank"]).sort_values("rank").head(5)
            fields = ["rank", "screen_rank", "screen_qlike", "window_size", "top_k", "gamma", "fevd_horizon", "val_qlike", "val_rmse", "n_runs"]
            research_evidence["top_graph_configs"] = g_df.filter(items=fields).to_dict(orient="records")

        champion = {**state["champion_meta"], "hyperparams": dict(state["champion_meta"]["hyperparams"])}
        champion["hyperparams"]["fevd_horizon"] = panel["fevd_horizon"]
        active_models = [champion]
        challenger_meta = state.get("challenger_meta")
        if challenger_meta:
            chal = {**challenger_meta, "hyperparams": dict(challenger_meta.get("hyperparams", {}))}
            active_models.append(chal)

        comp = (
            None
            if self.research_mode
            else competition_status(self.store, state["champion_meta"], challenger_meta)
        )
        test_end = state["champion_meta"].get("window", {}).get("test_end")
        live_forward_sessions = sum(1 for d in dates_oos if test_end and d > test_end)

        return {
            "active_models": active_models,
            "membership_metrics": monitoring(self.store, state) if panel.get("universe") else None,
            "research_comparison": research_comparison(self.config, active_models),
            "competition": comp,
            "freshness": self._freshness_info(panel["last_closed_date"]),
            "oos_anchor": {
                "oos_start": dates_oos[0],
                "historical_test_end": test_end,
                "live_forward_sessions": live_forward_sessions,
            },
            "drift_gate": {
                "status": drift_status,
                "rolling_window_days": rolling_window,
                "latest_st_gat_qlike": round(latest_st_q, 4),
                "latest_har_rv_qlike": latest_har_q,
                "latest_garch_qlike": s_gar[-1] if s_gar else None,
                "latest_xgboost_qlike": s_xgb[-1] if s_xgb else None,
                "message": drift_msg,
            },
            "rolling_series": {
                "dates": dates_oos,
                "st_gat_qlike": s_st,
                "har_rv_qlike": s_har,
                "garch_qlike": s_gar,
                "xgboost_qlike": s_xgb,
                "gru_qlike": s_gru,
                "market_realized_vol_pct": (y_oos.mean(axis=1) * 100.0).round(4).tolist(),
                "market_predicted_vol_pct": (st_oos.mean(axis=1) * 100.0).round(4).tolist(),
                "har_rv_vol_pct": v_har,
                "garch_vol_pct": v_gar,
                "xgboost_vol_pct": v_xgb,
                "gru_vol_pct": v_gru,
            },
            "champion": state["champion_meta"],
            "challenger": challenger_meta,
            "forecast_graph": {
                key: state["panel"][key] for key in ("window_size", "top_k", "gamma", "fevd_horizon")
            },
            "mlflow_runs": list(reversed(self.registry.load_runs_history()[-20:])),
            "plugins": get_plugin_status(state["champion_meta"]),
            "audit_events": self.store.get_audit_events(limit=60),
            "forward_log": [] if self.research_mode else self.get_forward_log(limit=30),
            "job_runs": [] if self.research_mode else self.store.get_recent_jobs(limit=20),
            "research_evidence": research_evidence,
            "artifacts_preserved": {
                "notebooks": ["reports/market_news_eda.ipynb"],
                "protocol": "reports/evaluation_protocol.md",
            },
        }
