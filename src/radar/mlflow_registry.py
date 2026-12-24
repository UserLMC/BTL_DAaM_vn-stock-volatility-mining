"""Walk-Forward Model Training, MLflow Experiment Tracking & `@champion` Model Registry.

Hỗ trợ song song:
1. MLflow Tracking Server / File Store thực thụ khi cài đặt `mlflow` (trong Docker / Production).
2. Local Deterministic Registry Mirror (`data/live/registry/`) dùng `torch.save(state_dict)` an toàn
   (`weights_only=True`) giúp FastAPI suy luận < 30ms và hoạt động ổn định ngay cả khi chạy offline.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import inspect
import json
import logging
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import uuid

import numpy as np
import torch
import torch.nn.functional as F

from src.evaluation.portfolio_backtest import SpilloverSTGAT, predict_garch11
from src.evaluation.protocol import EPS_VOL, split_by_date, validation_rank_key
from src.models.price_baselines import gru, har_rv, xgboost_price

from src.models.multimodal_st_gat import (
    FullMultimodalSTGAT, MODEL_NAME, NEWS_DIM, PROVIDER, append_news,
)

from .storage import LiveRadarStore

try:
    import mlflow  # type: ignore

    HAS_MLFLOW = True
except ImportError:
    mlflow = None
    HAS_MLFLOW = False

SEED = 42
SEQ_LEN = 10


def _mlflow_export_options(model: SpilloverSTGAT) -> dict:
    # MLflow cũ chưa hỗ trợ PT2. Bản mới cần ví dụ và chữ ký cho cả ba tensor.
    if "serialization_format" not in inspect.signature(mlflow.pytorch.log_model).parameters:
        return {}
    from mlflow.models import ModelSignature
    from mlflow.types import Schema, TensorSpec

    nodes = model.stock_bias.shape[1]
    width = model.temporal_gru.input_size + (NEWS_DIM if isinstance(model, FullMultimodalSTGAT) else 0)
    inputs = {
        "x_seq": np.zeros((2, nodes, SEQ_LEN, width), dtype=np.float32),
        "adj": np.stack([np.eye(nodes, dtype=np.float32)] * 2),
        "har_raw": np.zeros((2, nodes, 3), dtype=np.float32),
    }
    specs = [TensorSpec(x.dtype, (-1, *x.shape[1:]), name=name) for name, x in inputs.items()]
    return {
        "serialization_format": "pt2",
        "input_example": tuple(inputs.values()),
        "signature": ModelSignature(inputs=Schema(specs)),
    }


def _score_split(panel: dict, split: str, period: slice, pred_matrix: np.ndarray) -> dict:
    """Score an aligned matrix, including subperiods used during walk-forward."""
    labels = panel["y"][period].numpy().astype(np.float64)
    observed = panel["observed"][period].numpy().astype(bool)
    if labels.shape != pred_matrix.shape or not observed.any():
        raise ValueError(f"Sai kích thước hoặc thiếu nhãn {split}.")
    actual = labels[observed]
    predicted = np.maximum(pred_matrix[observed].astype(np.float64), EPS_VOL)
    if not np.isfinite(predicted).all() or not np.isfinite(actual).all() or (actual < 0).any():
        raise ValueError(f"Dữ liệu không hợp lệ trên {split}.")
    error = actual - predicted
    ratio = (np.maximum(actual, EPS_VOL) / predicted) ** 2
    return dict(qlike=float(np.mean(ratio - np.log(ratio) - 1)),
                rmse=float(np.sqrt(np.mean(error ** 2))), mae=float(np.mean(np.abs(error))))


def compute_pointwise_qlike(y_true: float, y_pred: float) -> float:
    yt = max(float(y_true), EPS_VOL)
    yp = max(float(y_pred), EPS_VOL)
    ratio = (yt ** 2) / (yp ** 2)
    return float(ratio - np.log(ratio) - 1.0)


def train_st_gat_bundle(
    panel: dict,
    periods: dict,
    hidden_dim: int = 16,
    dropout: float = 0.2,
    lr: float = 3e-3,
    loss_beta: float = 0.04,
    max_epochs: int = 60,
    *,
    seed: int = SEED,
    model_factory: type[SpilloverSTGAT] | None = None,
) -> dict:
    """Huấn luyện SpilloverSTGAT và trả về đầy đủ state_dict + scaler để lưu trữ & suy luận live."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)

    train, val, test = periods["train"], periods["validation"], periods["test"]
    x_raw = panel["X_raw"].float()
    y_all = panel["y"].float()
    a_opt = panel["A_t"].float()
    observed = panel["observed"][train]

    mean_stk = x_raw[train].mean(dim=0, keepdim=True)
    std_stk = x_raw[train].std(dim=0, unbiased=False, keepdim=True)
    std_stk_safe = torch.where(std_stk < 1e-6, torch.ones_like(std_stk), std_stk)

    mean_glb = x_raw[train].mean(dim=(0, 1), keepdim=True)
    std_glb = x_raw[train].std(dim=(0, 1), unbiased=False, keepdim=True)
    std_glb_safe = torch.where(std_glb < 1e-6, torch.ones_like(std_glb), std_glb)

    x_in = torch.cat([(x_raw - mean_stk) / std_stk_safe, (x_raw - mean_glb) / std_glb_safe], dim=-1)

    names = panel["feature_names"]
    har_cols = [names.index(c) for c in ("vol_lag1", "vol_ma5", "vol_ma22")]
    vol_scale = float(y_all[train][observed].mean().item())
    har_scaled = x_raw[:, :, har_cols] / vol_scale

    price_dim = x_in.shape[-1]
    multimodal = "news_features" in panel
    if multimodal:
        x_in = append_news(x_in, panel["news_features"])
    windows_all = x_in.unfold(0, SEQ_LEN, 1).permute(0, 1, 3, 2)

    def _slice_tensors(period: slice):
        win = windows_all[period.start - SEQ_LEN + 1 : period.stop - SEQ_LEN + 1]
        return win, a_opt[period], har_scaled[period], y_all[period] / vol_scale

    tr_win, tr_adj, tr_har, tr_y = _slice_tensors(train)
    va_win, va_adj, va_har, _ = _slice_tensors(val)
    te_win, te_adj, te_har, _ = _slice_tensors(test)

    model_cls = FullMultimodalSTGAT if multimodal else SpilloverSTGAT
    model = (model_factory or model_cls)(
        n_features=price_dim,
        n_nodes=x_raw.shape[1],
        hidden_dim=hidden_dim,
        dropout=dropout,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best_key = (float("inf"), float("inf"))
    best_state = None
    best_epoch = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(tr_win.shape[0])
        for idx in perm.split(32):
            optimizer.zero_grad()
            pred_scaled = model(tr_win[idx], tr_adj[idx], tr_har[idx])
            p_obs = pred_scaled[observed[idx]]
            t_obs = tr_y[idx][observed[idx]]
            y_clamped = torch.clamp(t_obs, min=EPS_VOL / vol_scale)
            mse = F.mse_loss(p_obs, t_obs)
            ratio = (y_clamped ** 2) / (p_obs ** 2)
            qlike = torch.mean(ratio - torch.log(ratio) - 1.0)
            loss = mse + loss_beta * qlike
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = (model(va_win, va_adj, va_har) * vol_scale).numpy()
        val_metrics = _score_split(panel, "validation", val, val_pred)
        rk = validation_rank_key(val_metrics)
        if rk < best_key:
            best_key = rk
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
        elif epoch - best_epoch >= 10:
            break

    model.load_state_dict(best_state)
    model.eval()
    preds_all = np.full(y_all.shape, np.nan, dtype=np.float64)
    with torch.no_grad():
        preds_all[val] = (model(va_win, va_adj, va_har) * vol_scale).numpy()
        preds_all[test] = (model(te_win, te_adj, te_har) * vol_scale).numpy()

    val_scores = _score_split(panel, "validation", val, preds_all[val])
    test_scores = _score_split(panel, "test", test, preds_all[test])

    return {
        "model": model,
        "state_dict": best_state,
        "scaler": {
            "mean_stk": mean_stk,
            "std_stk": std_stk_safe,
            "mean_glb": mean_glb,
            "std_glb": std_glb_safe,
            "vol_scale": vol_scale,
            "har_cols": har_cols,
        },
        "hyperparams": {
            "news_provider": PROVIDER if multimodal else "none",
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "lr": lr,
            "loss_beta": loss_beta,
            "seq_len": SEQ_LEN,
            "best_epoch": best_epoch,
            "window_size": panel["window_size"],
            "top_k": panel["top_k"],
            "gamma": panel["gamma"],
            "fevd_horizon": panel.get("fevd_horizon"),
        },
        "val_metrics": val_scores,
        "test_metrics": test_scores,
        "predictions": preds_all,
    }


def predict_with_saved_st_gat(bundle: dict, panel: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Suy luận nhanh (< 30ms trên CPU) từ gói Champion đã lưu:
    Trả về:
      - `hist_preds`: (T, N) dự báo cho mọi phiên từ chỉ số SEQ_LEN - 1 đến T - 1
      - `next_pred`: (N,) dự báo biến động cho phiên giao dịch kế tiếp T_next trước giờ mở cửa!
    """
    for key in ("tickers", "feature_names", "cohort"):
        if key in bundle and bundle[key] != panel[key]:
            raise ValueError(f"Checkpoint ST-GAT không khớp {key}.")
    hp = bundle["hyperparams"]
    sc = bundle["scaler"]
    x_raw = panel["X_raw"].float()
    x_next_raw = panel["X_next_raw"].float().unsqueeze(0)  # (1, N, F)
    x_ext = torch.cat([x_raw, x_next_raw], dim=0)          # (T+1, N, F)

    mean_stk = sc["mean_stk"].float()
    std_stk = sc["std_stk"].float()
    mean_glb = sc["mean_glb"].float()
    std_glb = sc["std_glb"].float()
    vol_scale = float(sc["vol_scale"])
    har_cols = list(sc["har_cols"])

    x_in = torch.cat([(x_ext - mean_stk) / std_stk, (x_ext - mean_glb) / std_glb], dim=-1)
    price_dim = x_in.shape[-1]
    multimodal = hp.get("news_provider", "none") != "none"
    if multimodal:
        if hp["news_provider"] != PROVIDER or "news_next" not in panel or "news_features" not in panel:
            raise ValueError("Checkpoint đa phương thức cần dữ liệu PhoBERT-ABSA.")
        news = torch.cat([panel["news_features"], panel["news_next"].unsqueeze(0)])
        x_in = append_news(x_in, news)
    seq_len = int(hp.get("seq_len", SEQ_LEN))
    windows_ext = x_in.unfold(0, seq_len, 1).permute(0, 1, 3, 2)  # (T + 2 - L, N, L, 2F)

    a_ext = torch.cat([panel["A_t"].float(), panel["A_next"].float().unsqueeze(0)], dim=0)
    har_ext = x_ext[:, :, har_cols] / vol_scale

    model_cls = FullMultimodalSTGAT if multimodal else SpilloverSTGAT
    model = model_cls(
        n_features=price_dim,
        n_nodes=x_raw.shape[1],
        hidden_dim=int(hp["hidden_dim"]),
        dropout=float(hp["dropout"]),
    )
    model.load_state_dict(bundle["state_dict"])
    model.eval()

    with torch.no_grad():
        adj_slice = a_ext[seq_len - 1 :]
        har_slice = har_ext[seq_len - 1 :]
        out_ext = (model(windows_ext, adj_slice, har_slice) * vol_scale).numpy()

    hist_preds = np.full(panel["y"].shape, np.nan, dtype=np.float64)
    hist_preds[seq_len - 1 :] = out_ext[:-1]
    next_pred = out_ext[-1].astype(np.float64)
    return hist_preds, next_pred


class RadarModelRegistry:
    """Quản lý lịch sử huấn luyện MLflow + Model Registry (`@champion` vs `@challenger`)."""

    def __init__(self, store: LiveRadarStore):
        self.store = store
        self.registry_dir = store.config.registry_dir
        self.champion_dir = self.registry_dir / "champion"
        self.challenger_dir = self.registry_dir / "challenger"
        self.runs_path = self.registry_dir / "runs_history.json"
        self.baselines_cache_path = self.registry_dir / "baselines_predictions.npz"
        seed = os.getenv("RADAR_REGISTRY_SEED")
        if (seed and str(self.registry_dir) == os.getenv("RADAR_REGISTRY_DIR")
                and not self.registry_dir.exists()):
            self.registry_dir.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=self.registry_dir.parent) as temp:
                staged = Path(temp) / "registry"
                shutil.copytree(seed, staged)
                for role in ("champion", "challenger"):
                    for filename in ("metadata.json", "checkpoint.pt"):
                        if not (staged / role / filename).is_file():
                            raise FileNotFoundError(f"Kho mô hình nguồn thiếu {role}/{filename}")
                try:
                    staged.rename(self.registry_dir)
                except OSError:
                    if not self.has_champion() or not self.get_challenger_metadata():
                        raise
        self.registry_dir.mkdir(parents=True, exist_ok=True)

    def missing_champion_files(self) -> list[str]:
        return [name for name in ("checkpoint.pt", "metadata.json")
                if not (self.champion_dir / name).is_file()]

    def has_champion(self) -> bool:
        return not self.missing_champion_files()

    def load_runs_history(self) -> list[dict]:
        if not self.runs_path.exists():
            return []
        return json.loads(self.runs_path.read_text(encoding="utf-8"))

    def _append_run_records(self, records: list[dict]) -> None:
        history = self.load_runs_history()
        replaced = {r.get("alias") for r in records} & {"@champion", "@challenger"}
        for previous in history:
            if previous.get("alias") in replaced:
                previous["alias"] = "@archived"
        history.extend(records)
        self.runs_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    def get_champion_metadata(self) -> dict | None:
        meta_path = self.champion_dir / "metadata.json"
        if not meta_path.exists():
            return None
        return json.loads(meta_path.read_text(encoding="utf-8"))

    def get_challenger_metadata(self) -> dict | None:
        path = self.challenger_dir / "metadata.json"
        if not path.exists() or not (self.challenger_dir / "checkpoint.pt").exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def load_champion_bundle(self) -> dict:
        if not self.has_champion():
            raise FileNotFoundError("Chưa có model @champion trong Registry. Hãy khôi phục checkpoint.pt và metadata.json.")
        payload = torch.load(
            self.champion_dir / "checkpoint.pt", map_location="cpu", weights_only=True
        )
        meta = self.get_champion_metadata() or {}
        return {**payload, "metadata": meta}

    def load_active_bundles(self):
        # A scheduler and a web worker may read the same registry concurrently.
        with self.store._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            champion = self.load_champion_bundle()
            meta = self.get_challenger_metadata()
            if not meta:
                return champion, None
            payload = torch.load(self.challenger_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
            return champion, {**payload, "metadata": meta}

    def _log_to_mlflow_if_available(
        self,
        run_name: str,
        model_family: str,
        params: dict,
        metrics: dict,
        tags: dict,
        pytorch_model: SpilloverSTGAT | None = None,
        register_as_champion: bool = False,
    ) -> str | None:
        if not HAS_MLFLOW:
            return None
        try:
            mlflow.set_tracking_uri(self.store.config.mlflow_tracking_uri)
            mlflow.set_experiment(self.store.config.mlflow_experiment)
            with mlflow.start_run(run_name=run_name) as run:
                mlflow.set_tags({"model_family": model_family, **tags})
                mlflow.log_params({k: str(v) for k, v in params.items()})
                mlflow.log_metrics({k: float(v) for k, v in metrics.items() if np.isfinite(v)})
                if pytorch_model is not None:
                    mlflow.pytorch.log_model(
                        pytorch_model,
                        artifact_path="model",
                        registered_model_name=self.store.config.mlflow_model_name
                        if register_as_champion
                        else None,
                        **_mlflow_export_options(pytorch_model),
                    )
                return str(run.info.run_id)
        except Exception:
            logging.getLogger(__name__).exception("Không thể đồng bộ %s lên MLflow", run_name)
            return None

    def train_and_register_walk_forward(self, panel: dict, force_promote: bool = False) -> dict:
        """
        Huấn luyện Walk-Forward đồng bộ ST-GAT cùng 4 mô hình Baseline, log vào MLflow,
        và xét duyệt thăng hạng `@champion` theo Validation QLIKE.
        """
        challenger = self.get_challenger_metadata()
        if (challenger and challenger["hyperparams"].get("news_provider") == PROVIDER
                and "news_features" not in panel):
            raise ValueError("Cần PhoBERT-ABSA để cập nhật ứng viên đa phương thức.")
        periods = split_by_date(panel["dates"])
        train_sl, val_sl, test_sl = periods["train"], periods["validation"], periods["test"]
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        batch_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

        common_window = {
            "cohort": panel["cohort"],
            "train_start": panel["dates"][train_sl.start],
            "train_end": panel["dates"][train_sl.stop - 1],
            "val_start": panel["dates"][val_sl.start],
            "val_end": panel["dates"][val_sl.stop - 1],
            "test_start": panel["dates"][test_sl.start],
            "test_end": panel["dates"][test_sl.stop - 1],
            "n_dates": len(panel["dates"]),
        }

        baseline_fits = {
            "HAR-RV": har_rv,
            "GARCH(1,1)": predict_garch11,
            "XGBoost": xgboost_price,
            "GRU": gru,
        }
        baseline_preds: dict[str, np.ndarray] = {}
        run_records: list[dict] = []

        for b_name, fit_fn in baseline_fits.items():
            preds = fit_fn(panel, periods)
            baseline_preds[b_name] = preds
            v_sc = _score_split(panel, "validation", val_sl, preds[val_sl])
            t_sc = _score_split(panel, "test", test_sl, preds[test_sl])
            metrics_flat = {
                "val_qlike": v_sc["qlike"],
                "val_rmse": v_sc["rmse"],
                "val_mae": v_sc["mae"],
                "test_qlike": t_sc["qlike"],
                "test_rmse": t_sc["rmse"],
                "test_mae": t_sc["mae"],
            }
            mlf_id = self._log_to_mlflow_if_available(
                run_name=f"{b_name}_{batch_id}",
                model_family=b_name,
                params=common_window,
                metrics=metrics_flat,
                tags={"role": "baseline", "batch_id": batch_id},
            )
            run_records.append(
                {
                    "run_id": mlf_id or f"local_{uuid.uuid4().hex[:10]}",
                    "mlflow_synced": mlf_id is not None,
                    "created_at": now_iso,
                    "batch_id": batch_id,
                    "model_name": b_name,
                    "role": "baseline",
                    "alias": "",
                    "params": common_window,
                    "metrics": metrics_flat,
                }
            )

        # Huấn luyện ứng viên Spillover-ST-GAT
        st_bundle = train_st_gat_bundle(panel, periods)
        model_name = MODEL_NAME if "news_features" in panel else "ST-GAT (Price + Graph)"
        st_metrics = {
            "val_qlike": st_bundle["val_metrics"]["qlike"],
            "val_rmse": st_bundle["val_metrics"]["rmse"],
            "val_mae": st_bundle["val_metrics"]["mae"],
            "test_qlike": st_bundle["test_metrics"]["qlike"],
            "test_rmse": st_bundle["test_metrics"]["rmse"],
            "test_mae": st_bundle["test_metrics"]["mae"],
        }

        incumbent = self.get_champion_metadata()
        incumbent_val_qlike = (
            float(incumbent["metrics"]["val_qlike"]) if incumbent is not None else float("inf")
        )
        # Thăng hạng nếu chưa có Champion, hoặc force_promote, hoặc cửa sổ dữ liệu mới mở rộng / Val QLIKE tốt hơn
        data_expanded = incumbent is not None and common_window["test_end"] > incumbent.get(
            "window", {}
        ).get("test_end", "")
        har_val_qlike = next(r["metrics"]["val_qlike"] for r in run_records if r["model_name"] == "HAR-RV")
        passes_guardrail = st_metrics["val_qlike"] <= har_val_qlike * 1.03
        # A pinned Champion stays in service even if the comparison model is unavailable.
        benchmark_only = bool(incumbent and not force_promote and (
            challenger or incumbent.get("promotion_policy") == "fixed"
        ))
        should_promote = not benchmark_only and (
            force_promote
            or incumbent is None
            or st_metrics["val_qlike"] <= incumbent_val_qlike + 1e-6
            or (data_expanded and passes_guardrail)
        )

        existing_versions = [
            int(r.get("version", 0))
            for r in self.load_runs_history()
            if r.get("model_name") in ("ST-GAT (Price + Graph)", MODEL_NAME)
        ]
        next_version = (max(existing_versions) + 1) if existing_versions else 1

        st_params = {**common_window, **st_bundle["hyperparams"]}
        alias = "@archived" if benchmark_only else ("@champion" if should_promote else "@challenger")
        mlf_st_id = self._log_to_mlflow_if_available(
            run_name=f"ST-GAT_v{next_version}_{batch_id}",
            model_family=type(st_bundle["model"]).__name__,
            params=st_params,
            metrics=st_metrics,
            tags={"role": "candidate", "alias": alias[1:], "batch_id": batch_id},
            pytorch_model=st_bundle["model"],
            register_as_champion=should_promote,
        )
        run_id = mlf_st_id or f"local_{uuid.uuid4().hex[:10]}"

        st_record = {
            "run_id": run_id,
            "mlflow_synced": mlf_st_id is not None,
            "created_at": now_iso,
            "batch_id": batch_id,
            "model_name": model_name,
            "version": next_version,
            "role": "candidate",
            "alias": alias,
            "params": st_params,
            "metrics": st_metrics,
        }
        run_records.append(st_record)
        summary = {
            "promoted": should_promote, "benchmark_only": benchmark_only,
            "version": f"v{next_version}", "run_id": run_id, "mlflow_enabled": HAS_MLFLOW,
            "st_gat_metrics": st_metrics, "runs_logged": len(run_records),
        }

        # Lưu cache dự báo Baselines + ST-GAT phục vụ so sánh Backtest & Drift nhanh
        np.savez_compressed(
            self.baselines_cache_path,
            dates=np.array(panel["dates"]),
            tickers=np.array(panel["tickers"]),
            har_rv=baseline_preds["HAR-RV"],
            garch=baseline_preds["GARCH(1,1)"],
            xgboost=baseline_preds["XGBoost"],
            gru=baseline_preds["GRU"],
            **({"benchmark_st_gat": st_bundle["predictions"]} if benchmark_only
               else {"st_gat": st_bundle["predictions"]}),
        )

        if benchmark_only:
            with self.store._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                self._append_run_records(run_records)
            return summary

        target = self.champion_dir if should_promote else self.challenger_dir
        target.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": st_bundle["state_dict"],
                "scaler": st_bundle["scaler"],
                "hyperparams": st_bundle["hyperparams"],
                "tickers": panel["tickers"],
                "cohort": panel["cohort"],
                "feature_names": panel["feature_names"],
            },
            target / "checkpoint.pt",
        )
        metadata = {
            "model_name": model_name,
            "registry_name": self.store.config.mlflow_model_name,
            "version": f"v{next_version}",
            "alias": st_record["alias"],
            "run_id": run_id,
            "mlflow_enabled": HAS_MLFLOW,
            "mlflow_tracking_uri": self.store.config.mlflow_tracking_uri,
            "created_at": now_iso,
            "window": common_window,
            "hyperparams": st_bundle["hyperparams"],
            "metrics": st_metrics,
        }
        if should_promote:
            metadata["promoted_at"] = now_iso
        (target / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._append_run_records(run_records)
        if should_promote:
            self.store.log_audit(
                category="MLFLOW_MODEL_PROMOTED",
                severity="INFO",
                message=(
                    f"Thăng hạng ST-GAT v{next_version} lên @champion "
                    f"(Val QLIKE={st_metrics['val_qlike']:.4f}, Test QLIKE={st_metrics['test_qlike']:.4f})."
                ),
                details=metadata,
            )

        return summary
