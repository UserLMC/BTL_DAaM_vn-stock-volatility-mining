"""Huấn luyện ST-GAT cho thực nghiệm và suy luận từ checkpoint đã lưu."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F

from src.evaluation.portfolio_backtest import SpilloverSTGAT
from src.evaluation.protocol import EPS_VOL, validation_rank_key
from src.models.multimodal_st_gat import FullMultimodalSTGAT, PROVIDER, append_news

SEED = 42
SEQ_LEN = 10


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
    """Huấn luyện SpilloverSTGAT và trả về đầy đủ state_dict + scaler để lưu trữ & phát lại."""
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
    Suy luận từ checkpoint đã lưu.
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
