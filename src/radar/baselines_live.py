"""Mô hình đối chứng suy luận tăng dần (HAR-RV, GARCH(1,1), XGBoost) cho chế độ vận hành live.

Lưu tham số nhẹ trong `registry/baselines_models.json` và `registry/xgboost_baseline.json`
để khi có phiên giao dịch mới, hệ thống suy luận ngay trong < 10ms mà không bị `BASELINE_UNAVAILABLE`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from src.evaluation.portfolio_backtest import _fit_garch11_batch_torch
from src.evaluation.protocol import EPS_VOL

BASELINE_MODELS_FILE = "baselines_models.json"
XGBOOST_MODEL_FILE = "xgboost_baseline.json"
SEED = 42


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, suffix=".tmp", delete=False, encoding="utf-8") as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)
    try:
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _fit_har_params(panel: dict, train: slice) -> tuple[np.ndarray, list[int]]:
    names = panel["feature_names"]
    har_cols = [names.index(c) for c in ("vol_lag1", "vol_ma5", "vol_ma22")]
    y = panel["y"].numpy().astype(np.float64)
    raw = panel["X_raw"].numpy()[:, :, har_cols].astype(np.float64)
    x = np.concatenate((np.ones((*y.shape, 1)), raw), axis=-1)
    obs = panel["observed"].numpy()[train]
    coefs = np.zeros((y.shape[1], 4), dtype=np.float64)
    for j in range(y.shape[1]):
        mask = obs[:, j]
        if mask.sum() >= 4:
            coefs[j] = np.linalg.lstsq(x[train, j][mask], y[train, j][mask], rcond=None)[0]
        else:
            coefs[j] = np.array([0.0, 0.5, 0.3, 0.2], dtype=np.float64)
    return coefs, har_cols


def _fit_garch_params(panel: dict, train: slice) -> dict:
    returns = panel["log_return"].numpy().astype(np.float64) * 100.0
    obs = panel["observed"].numpy()[train]
    n_stocks = returns.shape[1]
    mu = np.zeros(n_stocks, dtype=np.float64)
    omega = np.zeros(n_stocks, dtype=np.float64)
    alpha = np.zeros(n_stocks, dtype=np.float64)
    beta = np.zeros(n_stocks, dtype=np.float64)
    var_last = np.zeros(n_stocks, dtype=np.float64)

    try:
        from arch import arch_model

        for j, ticker in enumerate(panel["tickers"]):
            series = returns[train, j][obs[:, j]]
            res = arch_model(series, mean="Constant", p=1, q=1, rescale=False).fit(
                disp="off", options={"maxiter": 500}
            )
            if res.convergence_flag:
                raise RuntimeError(f"GARCH chưa hội tụ cho {ticker}")
            p = res.params
            mu[j] = float(p["mu"])
            omega[j] = float(p["omega"])
            alpha[j] = float(p["alpha[1]"])
            beta[j] = float(p["beta[1]"])
            var_last[j] = float(res.conditional_volatility[-1] ** 2)
    except Exception:
        for mask in np.unique(obs.T, axis=0):
            cols = (obs == mask[:, None]).all(axis=0)
            p_mu, p_om, p_al, p_be, p_var = _fit_garch11_batch_torch(returns[train][mask][:, cols])
            mu[cols] = p_mu
            omega[cols] = p_om
            alpha[cols] = p_al
            beta[cols] = p_be
            var_last[cols] = p_var

    return {
        "train_end_date": str(panel["dates"][train.stop - 1]),
        "mu": mu.tolist(),
        "omega": omega.tolist(),
        "alpha": alpha.tolist(),
        "beta": beta.tolist(),
        "var_at_train_end": var_last.tolist(),
    }


def _fit_xgb_booster(panel: dict, train: slice):
    try:
        import xgboost as xgb
    except ImportError:
        return None
    x = panel["X_raw"].numpy().astype(np.float32)
    y = panel["y"].numpy().astype(np.float32)
    mask = panel["observed"].numpy()[train]
    training = xgb.DMatrix(x[train][mask], label=y[train][mask], nthread=1)
    params = dict(
        objective="reg:squarederror",
        max_depth=3,
        eta=0.05,
        tree_method="hist",
        seed=SEED,
        nthread=1,
        base_score=float(y[train][mask].mean()),
    )
    return xgb.train(params, training, num_boost_round=150)


def fit_and_save_baseline_models(registry_dir: Path, panel: dict, periods: dict) -> dict[str, np.ndarray]:
    """Huấn luyện và lưu artifact suy luận tăng dần cho HAR-RV, GARCH(1,1) và XGBoost."""
    train = periods["train"]
    har_coefs, har_cols = _fit_har_params(panel, train)
    garch_params = _fit_garch_params(panel, train)
    xgb_booster = _fit_xgb_booster(panel, train)

    has_xgb = False
    xgb_path = registry_dir / XGBOOST_MODEL_FILE
    if xgb_booster is not None:
        registry_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=registry_dir, suffix=".json", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            tmp_path.write_bytes(xgb_booster.save_raw(raw_format="json"))
            tmp_path.replace(xgb_path)
            has_xgb = True
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    meta = {
        "format": 1,
        "cohort": panel["cohort"],
        "tickers": list(panel["tickers"]),
        "feature_names": list(panel["feature_names"]),
        "train_start": str(panel["dates"][train.start]),
        "train_end": str(panel["dates"][train.stop - 1]),
        "har_rv": {
            "har_cols": har_cols,
            "coefs": har_coefs.tolist(),
        },
        "garch": garch_params,
        "xgboost": {
            "enabled": has_xgb,
            "file": XGBOOST_MODEL_FILE,
        },
    }
    _atomic_write_text(registry_dir / BASELINE_MODELS_FILE, json.dumps(meta, ensure_ascii=False, indent=2))

    preds: dict[str, np.ndarray] = {}
    for name in ("HAR-RV", "GARCH(1,1)", "XGBoost"):
        out = predict_incremental_baseline(name, meta, registry_dir, panel)
        if out is not None:
            preds[name] = out[0]
    return preds


def load_baseline_models_meta(registry_dir: Path) -> dict | None:
    path = registry_dir / BASELINE_MODELS_FILE
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def predict_incremental_baseline(
    name: str,
    models_meta: dict | None,
    registry_dir: Path,
    panel: dict,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Suy luận nhanh (hist_preds (T, N), next_pred (N,)) trên bất kỳ độ dài lịch sử mới nào."""
    if not models_meta:
        return None
    if models_meta.get("tickers") != panel["tickers"] or models_meta.get("feature_names") != panel["feature_names"]:
        return None

    x_raw = panel["X_raw"].numpy().astype(np.float64)
    x_next = panel["X_next_raw"].numpy().astype(np.float64)[None, :, :]
    x_ext = np.concatenate([x_raw, x_next], axis=0)  # (T+1, N, F)

    if name == "HAR-RV":
        cfg = models_meta.get("har_rv")
        if not cfg:
            return None
        har_cols = list(cfg["har_cols"])
        coefs = np.asarray(cfg["coefs"], dtype=np.float64)  # (N, 4)
        raw_har = x_ext[:, :, har_cols]
        design = np.concatenate([np.ones((*raw_har.shape[:2], 1)), raw_har], axis=-1)
        out = np.maximum(np.einsum("tnf,nf->tn", design, coefs), EPS_VOL)
        return out[:-1], out[-1]

    if name == "GARCH(1,1)":
        cfg = models_meta.get("garch")
        if not cfg:
            return None
        train_end_date = cfg.get("train_end_date")
        dates = panel["dates"]
        if train_end_date not in dates:
            return None
        end_idx = dates.index(train_end_date)
        mu = np.asarray(cfg["mu"], dtype=np.float64)
        omega = np.asarray(cfg["omega"], dtype=np.float64)
        alpha = np.asarray(cfg["alpha"], dtype=np.float64)
        beta = np.asarray(cfg["beta"], dtype=np.float64)
        cur_var = np.asarray(cfg["var_at_train_end"], dtype=np.float64).copy()

        returns_pct = panel["log_return"].numpy().astype(np.float64) * 100.0
        obs = panel["observed"].numpy().astype(bool)
        t_len, n_stocks = returns_pct.shape
        hist_preds = np.full((t_len, n_stocks), np.nan, dtype=np.float64)

        for t in range(end_idx + 1, t_len):
            resid = np.where(obs[t - 1], returns_pct[t - 1] - mu, 0.0)
            cur_var = np.maximum(omega + alpha * (resid ** 2) + beta * cur_var, 1e-12)
            hist_preds[t] = np.maximum(np.sqrt(cur_var) / 100.0, EPS_VOL)

        resid_last = np.where(obs[t_len - 1], returns_pct[t_len - 1] - mu, 0.0)
        next_var = np.maximum(omega + alpha * (resid_last ** 2) + beta * cur_var, 1e-12)
        next_pred = np.maximum(np.sqrt(next_var) / 100.0, EPS_VOL)
        return hist_preds, next_pred

    if name == "XGBoost":
        cfg = models_meta.get("xgboost")
        if not cfg or not cfg.get("enabled"):
            return None
        model_path = registry_dir / cfg.get("file", XGBOOST_MODEL_FILE)
        if not model_path.is_file():
            return None
        try:
            import xgboost as xgb
        except ImportError:
            return None
        try:
            # Let Python handle Windows paths instead of XGBoost's native path resolver.
            booster = xgb.Booster()
            booster.load_model(bytearray(model_path.read_bytes()))
            flat = x_ext.astype(np.float32).reshape(-1, x_ext.shape[-1])
            preds = booster.predict(xgb.DMatrix(flat, nthread=1)).reshape(x_ext.shape[:2]).astype(np.float64)
        except (OSError, ValueError, xgb.core.XGBoostError) as exc:
            logging.getLogger(__name__).warning("Không dùng được đối chứng XGBoost: %s", exc)
            return None
        preds = np.maximum(preds, EPS_VOL)
        return preds[:-1], preds[-1]

    return None
