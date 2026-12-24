"""Tầng dịch vụ nghiệp vụ trung tâm (RadarService) kết nối Storage, Registry, Spillover và Quant Engine."""

from __future__ import annotations

from threading import Lock

import numpy as np
import pandas as pd

from src.evaluation.protocol import EPS_VOL, split_by_date

from .config import DEFAULT_MARKET_RULES, RadarConfig, get_radar_config
from .competition import competition_status, frozen_forecasts, issue_forecasts, score_forecasts
from .market_graph import build_live_panel_and_next_step, compute_spillover_analytics
from .model_comparison import research_comparison
from .mlflow_registry import (
    HAS_MLFLOW,
    RadarModelRegistry,
    compute_pointwise_qlike,
    predict_with_saved_st_gat,
)
from .plugins import ASPECT_NAMES, get_plugin_status
from .quant_engine import (
    compute_capped_inverse_variance_weights,
    run_paper_trading_ledger,
    simulate_vn_portfolio,
)
from .storage import LiveRadarStore

# Prefect tạo RadarService riêng cho từng flow trong cùng tiến trình API.
_state_lock = Lock()
_baseline_lock = Lock()


class CheckpointUnavailable(RuntimeError):
    """Radar can still serve the dashboard and sync raw data."""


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
        files = [folder / name for folder in (self.registry.champion_dir, self.registry.challenger_dir)
                 for name in ("checkpoint.pt", "metadata.json")]
        files.append(self.registry.baselines_cache_path)
        return (ohlcv_m, news_m, *(p.stat().st_mtime_ns if p.exists() else 0 for p in files))

    def require_checkpoint(self) -> None:
        missing = self.registry.missing_champion_files()
        if missing:
            raise CheckpointUnavailable(
                f"Thiếu {', '.join(missing)} trong registry/champion của kho {self.config.cohort}. "
                "Hãy khôi phục bộ checkpoint và metadata cùng phiên bản rồi nhấn Thử lại. "
                "VieVolatility không tự huấn luyện."
            )

    def ensure_ready(self) -> dict:
        boot = self.store.bootstrap_from_research(force=False)
        try:
            state = self._get_or_compute_state()
        except CheckpointUnavailable as exc:
            return {"status": "checkpoint_missing", "message": str(exc), "bootstrap": boot,
                    "training": None}
        issued = False
        scored = score_forecasts(self.store, state["panel"])
        if state["challenger_meta"]:
            issued = issue_forecasts(self.store, state["panel"], dict(zip(
                state["runs"], (state["next_pred"], state["challenger_next"])
            )))
        self._materialize_ledgers(state)
        return {
            "bootstrap": boot,
            "status": "ready", "training": None,
            "last_closed_date": state["panel"]["last_closed_date"],
            "next_trading_date": state["panel"]["next_trading_date"],
            "champion_version": state["champion_meta"].get("version", "v1"),
            "paired_sessions_scored": scored, "paired_forecast_issued": issued,
            "competition": competition_status(self.store, state["champion_meta"], state["challenger_meta"]),
        }

    def _get_or_compute_state(self) -> dict:
        # Kiểm tra lại chữ ký sau khi lấy khóa để các request chờ dùng chung kết quả.
        with _state_lock:
            return self._load_state()

    def _load_state(self) -> dict:
        self.require_checkpoint()
        if not self.store.is_bootstrapped():
            self.store.bootstrap_from_research(force=False)

        sig = self._current_signature()
        if self._cached_state is not None and self._cache_signature == sig:
            return self._cached_state

        bundle, challenger = self.registry.load_active_bundles()
        panel = build_live_panel_and_next_step(self.store, checkpoint=bundle["hyperparams"])
        hist_preds, next_pred = predict_with_saved_st_gat(bundle, panel)
        runs = (bundle["metadata"]["run_id"],)
        challenger_next = None
        if challenger:
            runs += (challenger["metadata"]["run_id"],)
            hp = challenger["hyperparams"]
            other = panel
            if any(hp.get(k) != panel[k] for k in ("window_size", "fevd_horizon", "top_k", "gamma")):
                other = build_live_panel_and_next_step(self.store, checkpoint=hp)
                if any(other[k] != panel[k] for k in ("tickers", "dates", "next_trading_date")):
                    raise ValueError("Hai mô hình phải dự báo cùng phiên và cùng rổ.")
            _, challenger_next = predict_with_saved_st_gat(challenger, other)
            frozen = frozen_forecasts(self.store, panel, runs)
            if frozen:
                next_pred, challenger_next = frozen
        spill_latest = compute_spillover_analytics(panel, target_date=panel["next_trading_date"])

        self._cached_state = {
            "panel": panel,
            "champion_meta": bundle.get("metadata", {}),
            "challenger_meta": challenger["metadata"] if challenger else None,
            "runs": runs,
            "challenger_next": challenger_next,
            "hist_preds": hist_preds,
            "next_pred": next_pred,
            "baselines": {},
            "price_mtime": sig[0],
            "spill_latest": spill_latest,
            "sent_panel": panel["sent_panel"],
        }
        self._cache_signature = sig
        return self._cached_state

    def _baseline(self, state: dict, name: str) -> np.ndarray | None:
        """Only use saved predictions aligned with the current price snapshot."""
        with _baseline_lock:
            values = state["baselines"]
            if name in values:
                return values[name]
            panel = state["panel"]
            cache = self.registry.baselines_cache_path
            if not cache.is_file() or cache.stat().st_mtime_ns < state["price_mtime"]:
                return None
            key = {"HAR-RV": "har_rv", "GARCH(1,1)": "garch", "XGBoost": "xgboost", "GRU": "gru"}[name]
            with np.load(cache, allow_pickle=False) as data:
                if ("dates" not in data or "tickers" not in data or key not in data
                        or data["dates"].tolist() != panel["dates"]
                        or data["tickers"].tolist() != panel["tickers"]):
                    return None
                preds = data[key]
                # Warm-up and training dates can legitimately have no predictions.
                test = split_by_date(panel["dates"])["test"]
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

        # Ghi 25 phiên đóng cửa gần nhất (có cả pred_vol & realized_vol) + phiên kế tiếp (chưa có realized_vol)
        recent_start = max(10, len(dates) - 25)
        forecast_rows: list[dict] = []

        for ti in range(recent_start, len(dates)):
            for ni, tk in enumerate(tickers):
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

        # Phiên kế tiếp T_next (Pre-Market Forecast)
        ti_next = len(dates)
        for ni, tk in enumerate(tickers):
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

        self.store.upsert_forecasts(forecast_rows)

        self._materialize_paper(panel, hist_preds)

    def _materialize_paper(self, panel, hist_preds):
        dates, tickers, sectors = panel["dates"], panel["tickers"], panel["sectors"]
        # Khởi tạo / cập nhật sổ cái Live Paper-Trading trên tập Out-of-Sample (Test -> phiên mới nhất)
        periods = split_by_date(dates)
        test_sl = periods["test"]
        oos_dates = dates[test_sl]
        opens, closes, _ = self._extract_price_matrices(oos_dates, tickers)
        vni_df = self.store.load_vnindex().set_index("trading_date").loc[oos_dates]
        targets = compute_capped_inverse_variance_weights(hist_preds[test_sl])
        ledger = run_paper_trading_ledger(
            dates=oos_dates,
            tickers=tickers,
            sectors=sectors,
            target_weights=targets,
            open_prices_raw=opens,
            close_prices_raw=closes,
            vni_opens_raw=vni_df["open"].to_numpy(dtype=np.float64),
            vni_closes_raw=vni_df["close"].to_numpy(dtype=np.float64),
        )
        self.store.save_paper_trading_snapshot(
            nav_rows=ledger["nav_rows"],
            position_rows=ledger["position_rows"],
            order_rows=ledger["order_rows"],
        )

    def _extract_price_matrices(
        self, dates_subset: list[str], tickers: list[str]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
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
        panel_px = indexed.reindex(grid)[["open", "close"]].to_numpy(dtype=np.float64).reshape(
            len(dates_subset), len(tickers), 2
        )
        return panel_px[:, :, 0], panel_px[:, :, 1], prev_close_vec

    def _forecast_state(self):
        return self._get_or_compute_state()

    def get_health(self) -> dict:
        try:
            state = self._forecast_state()
        except CheckpointUnavailable as exc:
            return {"status": "checkpoint_missing", "service": "VieVolatility", "message": str(exc)}
        panel = state["panel"]
        return {
            "status": "ok",
            "service": "VieVolatility",
            "cohort": self.config.cohort,
            "research_mode": self.research_mode,
            "last_closed_date": panel["last_closed_date"],
            "next_trading_date": panel["next_trading_date"],
            "n_tickers": len(panel["tickers"]),
            "total_sessions": len(panel["dates"]),
            "storage": self.store.engine_info(),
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
        y_np = panel["y"].numpy()
        next_pred = state["next_pred"]
        last_realized = y_np[-1]
        spill = state["spill_latest"]
        sent_arr = state["sent_panel"]["sentiment"]
        cnt_arr = state["sent_panel"]["news_count"]
        shock_arr = state["sent_panel"]["news_shock"]

        # Đề xuất tỷ trọng danh mục cho phiên kế tiếp (có áp trần tỷ trọng 12%)
        suggested_w = compute_capped_inverse_variance_weights(next_pred)

        rows = []
        ti_next = len(dates)
        for ni, tk in enumerate(tickers):
            pv = float(next_pred[ni])
            prev_rv = float(last_realized[ni])
            ma20_rv = float(y_np[-20:, ni].mean())
            pct = float(np.mean(y_np[:, ni] <= pv) * 100.0)
            regime = (
                "HIGH" if pct >= 90 else ("ELEVATED" if pct >= 75 else ("NORMAL" if pct >= 30 else "LOW"))
            )
            asp_vec = sent_arr[ti_next, ni]
            dom_idx = int(np.argmax(np.abs(asp_vec)))
            rows.append(
                {
                    "ticker": tk,
                    "sector": sectors[ni],
                    "pred_daily_vol_pct": round(pv * 100.0, 3),
                    "pred_ann_vol_pct": round(pv * np.sqrt(252.0) * 100.0, 2),
                    "last_realized_vol_pct": round(prev_rv * 100.0, 3),
                    "ma20_vol_pct": round(ma20_rv * 100.0, 3),
                    "vol_change_vs_ma20_pct": round((pv / max(ma20_rv, EPS_VOL) - 1.0) * 100.0, 1),
                    "vol_percentile": round(pct, 1),
                    "risk_regime": regime,
                    "top_spillover_source": spill["top_source_per_ticker"].get(tk, ""),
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

        # Tin tức gần nhất để hiển thị bên cạnh cảnh báo rủi ro
        news_df = self.store.load_news()
        recent_news = []
        if not news_df.empty:
            latest_n = news_df.sort_values("trading_date", ascending=False).head(25)
            recent_news = latest_n[
                ["trading_date", "ticker", "sector", "source", "title", "aspect", "sentiment_score", "url"]
            ].fillna("").to_dict(orient="records")

        high_cnt = sum(1 for r in rows if r["risk_regime"] == "HIGH")
        elev_cnt = sum(1 for r in rows if r["risk_regime"] == "ELEVATED")
        mean_ann_vol = round(float(np.mean([r["pred_ann_vol_pct"] for r in rows])), 2)

        return {
            "target_date": next_date,
            "research_mode": self.research_mode,
            "last_closed_date": panel["last_closed_date"],
            "champion_model": {
                "name": state["champion_meta"].get("model_name", "ST-GAT (Price + Graph)"),
                "version": state["champion_meta"].get("version", "v1"),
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
            },
            "forecasts": rows,
            "recent_news": recent_news,
        }

    def get_ticker_detail(self, ticker: str, lookback: int = 90) -> dict:
        state = self._forecast_state()
        panel = state["panel"]
        tk = ticker.upper()
        if tk not in panel["tickers"]:
            raise KeyError(f"Mã {tk} không thuộc danh mục theo dõi.")
        ni = panel["tickers"].index(tk)
        dates = panel["dates"][-lookback:]
        realized = (panel["y"].numpy()[-lookback:, ni] * 100.0).round(4).tolist()
        predicted = (state["hist_preds"][-lookback:, ni] * 100.0).round(4).tolist()
        har = self._baseline(state, "HAR-RV")
        har_pred = []
        if har is not None and np.isfinite(har[-lookback:, ni]).all():
            har_pred = (har[-lookback:, ni] * 100.0).round(4).tolist()

        news_df = self.store.load_news()
        tk_news = []
        if not news_df.empty:
            sub = news_df[news_df["ticker"] == tk].sort_values("trading_date", ascending=False).head(15)
            tk_news = sub[
                ["trading_date", "source", "title", "aspect", "sentiment_score", "url"]
            ].fillna("").to_dict(orient="records")

        return {
            "ticker": tk,
            "sector": panel["sectors"][ni],
            "next_trading_date": panel["next_trading_date"],
            "next_pred_daily_vol_pct": round(float(state["next_pred"][ni] * 100.0), 4),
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
    ) -> dict:
        """So sánh trực tiếp chiến lược ST-GAT có T+2.5 & Turnover Control với bản Naive Daily và các Baseline."""
        state = self._get_or_compute_state()
        panel = state["panel"]
        periods = split_by_date(panel["dates"])
        test_sl = periods["test"]
        test_dates = panel["dates"][test_sl]
        tickers = panel["tickers"]
        sectors = panel["sectors"]

        opens, closes, prev_c = self._extract_price_matrices(test_dates, tickers)
        n_days, n_stocks = opens.shape

        st_preds = state["hist_preds"][test_sl]
        st_targets_capped = compute_capped_inverse_variance_weights(st_preds, max_weight=max_weight)
        st_targets_uncapped = compute_capped_inverse_variance_weights(st_preds, max_weight=1.0)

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
                ),
            ),
        ]

        for b_name in ("GARCH(1,1)", "HAR-RV", "XGBoost"):
            baseline = self._baseline(state, b_name)
            if baseline is None:
                continue
            b_targets = compute_capped_inverse_variance_weights(baseline[test_sl], max_weight=max_weight)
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
                ),
            )
        )

        # Chấm QLIKE tập Test cho từng mô hình dự báo để hiển thị song song
        y_test = panel["y"].numpy()[test_sl]
        model_qlike: dict[str, float | None] = {}
        for label, arr in [
            ("ST-GAT (T+2.5 + Turnover Ctrl)", st_preds),
            ("ST-GAT (Naive Daily Rebalance)", st_preds),
            *((f"{name} (Controlled)", preds[test_sl]) for name, preds in state["baselines"].items()),
        ]:
            yt = np.maximum(y_test, EPS_VOL)
            yp = np.maximum(arr, EPS_VOL)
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

        # Benchmark VN-Index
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
            },
            "metrics": metrics_table,
            "missing_baselines": [name for name in ("HAR-RV", "GARCH(1,1)", "XGBoost")
                                  if name not in state["baselines"]],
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
                "equity_vnd": latest.get("equity_vnd", 0.0),
                "locked_t25_equity_vnd": latest.get("locked_equity_vnd", 0.0),
                "current_drawdown_pct": latest.get("drawdown_pct", 0.0),
                "cumulative_fees_taxes_vnd": round(total_fees, 0),
                "tickers_with_locked_t25_lots": locked_positions,
                "last_marked_date": latest.get("trading_date", ""),
            },
            **pt,
        }

    def get_monitoring_overview(self, rolling_window: int = 20) -> dict:
        """Theo dõi Drift mô hình trực tuyến (Rolling QLIKE/RMSE so với HAR-RV & GARCH) + MLflow + Data Quality."""
        state = self._get_or_compute_state()
        panel = state["panel"]
        periods = split_by_date(panel["dates"])
        test_sl = periods["test"]

        dates_oos = panel["dates"][test_sl]
        y_oos = np.maximum(panel["y"].numpy()[test_sl], EPS_VOL)
        st_oos = np.maximum(state["hist_preds"][test_sl], EPS_VOL)

        def rolling(predictions):
            if predictions is None:
                return []
            ratio = (y_oos / np.maximum(predictions[test_sl], EPS_VOL)) ** 2
            daily = np.mean(ratio - np.log(ratio) - 1.0, axis=1)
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

        # Khi GRU được lưu ở cache phiên trước (lệch độ dài ngày), ghép các ngày kiểm thử trùng khớp.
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
                f"cao hơn HAR-RV ({latest_har_q:.4f}) trên 5% -> khuyến nghị chạy Walk-Forward Retrain."
            )

        # Thống kê nghiên cứu gốc (stat_tests.csv & graph_grid_search.csv) để bảo toàn giá trị phân tích cũ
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
            g_df = pd.read_csv(grid_path).sort_values(["val_qlike", "val_rmse"]).head(5)
            fields = ["window_size", "top_k", "gamma", "fevd_horizon", "val_qlike", "val_rmse", "n_runs"]
            research_evidence["top_graph_configs"] = g_df.filter(items=fields).to_dict(orient="records")

        champion = {**state["champion_meta"], "hyperparams": dict(state["champion_meta"]["hyperparams"])}
        champion["hyperparams"]["fevd_horizon"] = panel["fevd_horizon"]
        active_models = [champion]
        return {
            "active_models": active_models,
            "research_comparison": research_comparison(self.config, active_models),
            "competition": None,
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
            "forecast_graph": {key: state["panel"][key]
                               for key in ("window_size", "top_k", "gamma", "fevd_horizon")},
            "mlflow_runs": list(reversed(self.registry.load_runs_history()[-20:])),
            "plugins": get_plugin_status(state["champion_meta"]),
            "audit_events": self.store.get_audit_events(limit=60),
            "research_evidence": research_evidence,
            "artifacts_preserved": {
                "notebooks": ["reports/market_news_eda.ipynb"],
                "protocol": "reports/evaluation_protocol.md",
            },
        }
