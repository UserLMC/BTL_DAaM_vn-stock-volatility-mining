"""Backtest chiến lược Volatility Timing / Minimum Variance Portfolio.

Chạy từ thư mục gốc dự án:
    python -m src.evaluation.portfolio_backtest

Hỗ trợ nạp thêm file dự báo ngoài (ví dụ Full Multimodal ST-GAT) qua cờ:
    python -m src.evaluation.portfolio_backtest --custom-preds path/to/predictions.csv
Định dạng CSV dự báo ngoài: trading_date,ticker,pred_vol (trên tập test rổ trước kỳ).
"""

import argparse
from copy import deepcopy
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from src.settings import ROOT
from src.evaluation.protocol import EPS_VOL, score_predictions, split_by_date, validation_rank_key
from src.models.price_baselines import BASELINE_MODELS

SEED = 42
TRADING_DAYS_PER_YEAR = 252
# Sàn biến động ngày tối thiểu (0.30%/phiên ~ 4.8%/năm) để tránh tỷ trọng cực đoan khi sigma_hat -> 0
VOL_FLOOR_PORTFOLIO = 3e-3
TRANSACTION_COST_BPS = 10.0  # 10 bps (0.10%) mỗi chiều để kiểm định thêm Sharpe sau phí


def _score_matrix(market: dict, split: str, period: slice, pred_matrix: np.ndarray) -> dict:
    """Chấm điểm ma trận dự báo (T_split, N) theo đúng quy ước protocol.py của dự án."""
    records = (
        (market["dates"][idx], ticker, float(pred_matrix[row, col]))
        for row, idx in enumerate(range(period.start, period.stop))
        for col, ticker in enumerate(market["tickers"])
    )
    return score_predictions(market, split, records)


def _fit_garch11_batch_torch(train_returns_pct: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Ước lượng hợp lý cực đại (Gaussian MLE) cho GARCH(1,1) trung bình hằng số trên đồng loạt 30 mã
    bằng PyTorch L-BFGS vector hóa (float64). Đây là ước lượng thay thế khi thiếu `arch`.
    """
    r = torch.tensor(train_returns_pct, dtype=torch.float64)  # (T_train, N)
    mu0 = r.mean(dim=0)                                       # (N,)
    var0 = torch.clamp(r.var(dim=0, unbiased=False), min=1e-6)

    mu_param = nn.Parameter(mu0.clone())
    raw_omega = nn.Parameter(torch.log(torch.expm1(0.05 * var0)))
    raw_persist = nn.Parameter(torch.full_like(mu0, 2.5))
    raw_ratio = nn.Parameter(torch.full_like(mu0, -2.0))

    optimizer = torch.optim.LBFGS(
        [mu_param, raw_omega, raw_persist, raw_ratio],
        lr=0.8,
        max_iter=80,
        line_search_fn="strong_wolfe",
    )

    def _unpack():
        omega = F.softplus(raw_omega) + 1e-6
        persist = 0.995 * torch.sigmoid(raw_persist)
        share_a = torch.sigmoid(raw_ratio)
        alpha = persist * share_a
        beta = persist * (1.0 - share_a)
        return mu_param, omega, alpha, beta

    def closure():
        optimizer.zero_grad()
        mu, omega, alpha, beta = _unpack()
        eps_sq = (r - mu.unsqueeze(0)) ** 2  # (T_train, N)
        h = var0
        nll = torch.log(h) + eps_sq[0] / h
        for t in range(1, r.shape[0]):
            h = omega + alpha * eps_sq[t - 1] + beta * h
            nll = nll + torch.log(h) + eps_sq[t] / h
        loss = 0.5 * torch.sum(nll) / r.shape[0]
        loss.backward()
        return loss

    optimizer.step(closure)

    with torch.no_grad():
        mu, omega, alpha, beta = _unpack()
        eps_sq = (r - mu.unsqueeze(0)) ** 2
        h_last = var0.clone()
        for t in range(1, r.shape[0]):
            h_last = omega + alpha * eps_sq[t - 1] + beta * h_last
        return (
            mu.numpy(),
            omega.numpy(),
            alpha.numpy(),
            beta.numpy(),
            h_last.numpy(),
        )


def predict_garch11(market: dict, periods: dict) -> np.ndarray:
    """Dự báo biến động 1 bước bằng GARCH(1,1) (ưu tiên thư viện `arch`, fallback sang PyTorch MLE)."""
    try:
        import arch  # noqa: F401
        from src.models.price_baselines import garch as fit_arch_garch

        return fit_arch_garch(market, periods)
    except ImportError:
        print("Cảnh báo: dùng GARCH PyTorch thay cho arch, điểm có thể khác baseline giá.")
        returns_pct = market["log_return"].numpy().astype(np.float64) * 100.0
        train = periods["train"]
        observed = market["observed"][train].numpy()
        # The batched fallback needs equal lengths. Group tickers by observation mask.
        params = np.empty((5, returns_pct.shape[1]))
        for mask in np.unique(observed.T, axis=0):
            columns = (observed == mask[:, None]).all(axis=0)
            params[:, columns] = _fit_garch11_batch_torch(returns_pct[train][mask][:, columns])
        mu, omega, alpha, beta, variance = params
        preds = np.full_like(returns_pct, np.nan)
        cur_var = variance.copy()
        for t in range(train.stop, len(returns_pct)):
            resid = returns_pct[t - 1] - mu
            cur_var = omega + alpha * (resid ** 2) + beta * cur_var
            preds[t] = np.sqrt(np.maximum(cur_var, 1e-12)) / 100.0
        return preds


class CrossSectorGATLayer(nn.Module):
    """
    Tầng chú ý đồ thị liên ngành (Cross-Sector Graph Attention) kết hợp tiên nghiệm ma trận kề A_t^{final}:
    Chỉ truyền thông điệp trên các cạnh dương của đồ thị tối ưu,
    cộng log-prior trọng số lan truyền Diebold-Yilmaz vào điểm chú ý GAT.
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=False)
        self.att_src = nn.Linear(out_dim, 1, bias=False)
        self.att_dst = nn.Linear(out_dim, 1, bias=False)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # h: (B, N, D_in), adj: (B, N, N) với adj[b, i, j] là cạnh truyền từ j -> i
        wh = self.proj(h)  # (B, N, D_out)
        e_dst = self.att_dst(wh)                       # (B, N, 1) cho nút nhận i
        e_src = self.att_src(wh).transpose(1, 2)       # (B, 1, N) cho nút truyền j
        logits = self.leaky_relu(e_dst + e_src)        # (B, N, N)

        # Kết hợp cấu trúc đồ thị lan truyền tối ưu làm mặt nạ & trọng số tiên nghiệm
        prior = torch.log(torch.clamp(adj, min=1e-8))
        masked_logits = torch.where(adj > 1e-7, logits + prior, torch.full_like(logits, -1e9))
        alpha = torch.softmax(masked_logits, dim=-1)
        alpha = self.dropout(alpha)
        return torch.bmm(alpha, wh)


class SpilloverSTGAT(nn.Module):
    """
    Mô hình Spatio-Temporal Graph Attention tích hợp nhánh Thời gian (GRU) + nhánh Không gian (GAT)
    + độ lệch đặc thù từng cổ phiếu (Stock Bias) & neo tự hồi quy HAR, tối ưu với L = MSE + beta * QLIKE.
    """

    def __init__(self, n_features: int, n_nodes: int = 30, hidden_dim: int = 16, dropout: float = 0.2):
        super().__init__()
        self.temporal_gru = nn.GRU(n_features, hidden_dim, batch_first=True)
        self.gat1 = CrossSectorGATLayer(hidden_dim, hidden_dim, dropout=dropout)
        self.gat2 = CrossSectorGATLayer(hidden_dim, hidden_dim, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim * 2 + 3, 1)
        self.stock_bias = nn.Parameter(torch.zeros(1, n_nodes, 1))

    def forward(self, x_seq: torch.Tensor, adj: torch.Tensor, har_raw: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, N, L, F), adj: (B, N, N), har_raw: (B, N, 3)
        bsz, n_nodes, seq_len, n_feat = x_seq.shape
        flat_seq = x_seq.reshape(bsz * n_nodes, seq_len, n_feat)
        _, h_last = self.temporal_gru(flat_seq)
        h_temp = h_last[-1].reshape(bsz, n_nodes, -1)  # (B, N, H)

        h_spatial = F.elu(self.gat1(h_temp, adj))
        h_spatial = self.dropout(h_spatial)
        h_spatial = F.elu(self.gat2(h_spatial, adj) + h_spatial)

        fused = torch.cat([h_temp, h_spatial, har_raw], dim=-1)
        out_raw = self.head(fused) + self.stock_bias
        return F.softplus(out_raw).squeeze(-1) + EPS_VOL


def fit_spillover_st_gat(market: dict, graph_v2: dict, periods: dict) -> np.ndarray:
    """
    Huấn luyện mô hình đối chứng (nhánh Giá + Đồ thị lan truyền tối ưu v2) trên Train,
    chọn checkpoint có Validation QLIKE thấp nhất và xuất dự báo cho Validation & Test.
    """
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(1)

    train, val, test = periods["train"], periods["validation"], periods["test"]
    x_raw = market["X_raw"].float()          # (T, 30, 5)
    y_all = market["y"].float()              # (T, 30)
    a_opt = graph_v2["A_t"].float()          # (T, 30, 30)

    # Kết hợp chuẩn hóa theo từng mã (bắt biến động tương đối) và chuẩn hóa toàn cục (giữ mặt bằng rủi ro chéo)
    mean_stk = x_raw[train].mean(dim=0, keepdim=True)
    std_stk = x_raw[train].std(dim=0, unbiased=False, keepdim=True)
    x_norm_stk = (x_raw - mean_stk) / torch.where(std_stk < 1e-6, torch.ones_like(std_stk), std_stk)

    mean_glb = x_raw[train].mean(dim=(0, 1), keepdim=True)
    std_glb = x_raw[train].std(dim=(0, 1), unbiased=False, keepdim=True)
    x_norm_glb = (x_raw - mean_glb) / torch.where(std_glb < 1e-6, torch.ones_like(std_glb), std_glb)
    x_in = torch.cat([x_norm_stk, x_norm_glb], dim=-1)  # (T, 30, 10)

    names = market["feature_names"]
    har_cols = [names.index(c) for c in ("vol_lag1", "vol_ma5", "vol_ma22")]
    observed = market["observed"][train]
    vol_scale = float(y_all[train][observed].mean().item())
    har_scaled = x_raw[:, :, har_cols] / vol_scale

    seq_len = 10
    # Cửa sổ trượt độ dài L=10 kết thúc tại phiên t (mọi đặc trưng tại dòng t đều chỉ dùng dữ liệu <= t-1)
    windows_all = x_in.unfold(0, seq_len, 1).permute(0, 1, 3, 2)  # (T-L+1, 30, 10, 10)

    def _build_split_tensors(period: slice):
        win = windows_all[period.start - seq_len + 1 : period.stop - seq_len + 1]
        adj = a_opt[period]
        har = har_scaled[period]
        target = y_all[period] / vol_scale
        return win, adj, har, target

    tr_win, tr_adj, tr_har, tr_y = _build_split_tensors(train)
    va_win, va_adj, va_har, _ = _build_split_tensors(val)
    te_win, te_adj, te_har, _ = _build_split_tensors(test)

    model = SpilloverSTGAT(
        n_features=x_in.shape[-1], n_nodes=x_raw.shape[1], hidden_dim=16, dropout=0.2
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)

    loss_beta = 0.04
    best_key = (float("inf"), float("inf"))
    best_state = None
    best_epoch = 0
    batch_days = 32

    for epoch in range(1, 61):
        model.train()
        perm = torch.randperm(tr_win.shape[0])
        for idx in perm.split(batch_days):
            optimizer.zero_grad()
            pred_scaled = model(tr_win[idx], tr_adj[idx], tr_har[idx])
            pred_scaled = pred_scaled[observed[idx]]
            target = tr_y[idx][observed[idx]]
            y_true_scaled = torch.clamp(target, min=EPS_VOL / vol_scale)
            mse = F.mse_loss(pred_scaled, target)
            ratio = (y_true_scaled ** 2) / (pred_scaled ** 2)
            qlike = torch.mean(ratio - torch.log(ratio) - 1.0)
            loss = mse + loss_beta * qlike
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = (model(va_win, va_adj, va_har) * vol_scale).numpy()
        val_metrics = _score_matrix(market, "validation", val, val_pred)
        rank_key = validation_rank_key(val_metrics)
        if rank_key < best_key:
            best_key = rank_key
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

    print(
        f"Spillover-ST-GAT: chọn epoch {best_epoch} | "
        f"Val QLIKE = {best_key[0]:.6f}, Val RMSE = {best_key[1]:.6f}",
        flush=True,
    )
    return preds_all


def compute_inverse_variance_weights(
    pred_vol: np.ndarray, vol_floor: float = VOL_FLOOR_PORTFOLIO
) -> np.ndarray:
    """
    Tính tỷ trọng phân bổ vốn ngược với rủi ro dự báo (Minimum Variance / Volatility Timing):
        w_{i,t} = sigma_hat_{i,t}^{-2} / sum_{j=1}^N sigma_hat_{j,t}^{-2}
    """
    safe_sigma = np.maximum(np.asarray(pred_vol, dtype=np.float64), vol_floor)
    inv_var = 1.0 / (safe_sigma ** 2)
    row_sums = inv_var.sum(axis=-1, keepdims=True)
    weights = inv_var / row_sums
    return weights


def load_test_prices(path: Path, dates: list[str], tickers: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Căn giá theo đúng hai trục của tensor. Không giả lập giao dịch ở giá điền khuyết."""
    df = pd.read_parquet(path).set_index(["trading_date", "ticker"])
    keys = pd.MultiIndex.from_product([dates, tickers], names=df.index.names)
    panel = df.reindex(keys)
    values = panel[["open", "close"]].to_numpy(dtype=np.float64)
    if (not np.isfinite(values).all() or (values <= 0).any()
            or panel["is_imputed"].any() or not (panel["volume"] > 0).all()):
        raise ValueError("Thiếu giá hoặc có phiên không giao dịch trong Test.")
    prices = values.reshape(len(dates), len(tickers), 2)
    return prices[:, :, 0], prices[:, :, 1]


def evaluate_portfolio_performance(
    weights: np.ndarray,
    open_prices: np.ndarray,
    close_prices: np.ndarray,
    cost_bps: float = TRANSACTION_COST_BPS,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Tái cân bằng tại mở cửa t, định giá NAV tại đóng cửa t. Phiên đầu bắt đầu từ tiền mặt."""
    if (weights.shape != open_prices.shape or weights.shape != close_prices.shape
            or weights.ndim != 2 or len(weights) < 2 or not np.isfinite(weights).all()
            or (weights < 0).any() or not np.allclose(weights.sum(axis=1), 1.0, atol=1e-6)):
        raise ValueError("Trục giá hoặc tỷ trọng không hợp lệ.")
    n_days = len(weights)
    # Từ đóng cửa hôm trước đến mở cửa hôm nay chỉ danh mục cũ hưởng biến động.
    at_close = weights * (close_prices / open_prices)
    intraday = at_close.sum(axis=1)
    at_next_open = at_close[:-1] * (open_prices[1:] / close_prices[:-1])
    overnight = np.ones(n_days)
    overnight[1:] = at_next_open.sum(axis=1) / intraday[:-1]
    drifted = at_next_open / at_next_open.sum(axis=1, keepdims=True)
    turnover_daily = np.ones(n_days)
    turnover_daily[1:] = np.abs(weights[1:] - drifted).sum(axis=1)
    gross = overnight * intraday
    port_ret = gross - 1.0
    net_ret = gross * (1.0 - turnover_daily * cost_bps * 1e-4) - 1.0

    nav = np.cumprod(1.0 + port_ret)
    running_peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    drawdown = (nav - running_peak) / running_peak  # <= 0

    mdd = float(np.max(np.abs(drawdown)))
    cum_return = float(nav[-1] - 1.0)
    cagr = float(nav[-1] ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0)

    mean_d = float(np.mean(port_ret))
    std_d = float(np.std(port_ret, ddof=1))
    ann_vol = float(std_d * np.sqrt(TRADING_DAYS_PER_YEAR))
    sharpe = float((mean_d / std_d) * np.sqrt(TRADING_DAYS_PER_YEAR)) if std_d > 1e-12 else 0.0
    calmar = float(cagr / mdd) if mdd > 1e-12 else 0.0

    downside = np.minimum(port_ret, 0.0)
    downside_std = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(TRADING_DAYS_PER_YEAR))
    sortino = float((mean_d * TRADING_DAYS_PER_YEAR) / downside_std) if downside_std > 1e-12 else 0.0

    net_mean_d = float(np.mean(net_ret))
    net_std_d = float(np.std(net_ret, ddof=1))
    net_sharpe = (
        float((net_mean_d / net_std_d) * np.sqrt(TRADING_DAYS_PER_YEAR)) if net_std_d > 1e-12 else 0.0
    )

    metrics = {
        "cumulative_return_pct": round(cum_return * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "annualized_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe_ratio": round(sharpe, 4),
        "max_drawdown_pct": round(mdd * 100.0, 2),
        "calmar_ratio": round(calmar, 4),
        "sortino_ratio": round(sortino, 4),
        "avg_daily_turnover_pct": round(float(np.mean(turnover_daily)) * 100.0, 2),
        "net_sharpe_10bps": round(net_sharpe, 4),
    }
    return metrics, nav, drawdown


def load_custom_predictions(csv_path: Path, dates_test: list[str], tickers: list[str]) -> np.ndarray:
    """Đọc file dự báo ngoài (trading_date, ticker, pred_vol) cho tập Test."""
    df = pd.read_csv(csv_path)
    if "cohort" in df and not df["cohort"].eq("preperiod").all():
        raise ValueError("CSV dự báo cho backtest phải thuộc rổ preperiod.")
    required = {"trading_date", "ticker", "pred_vol"}
    if not required.issubset(df.columns):
        raise ValueError(f"File dự báo phải có đủ cột {required}, nhận {list(df.columns)}.")
    keys = ["trading_date", "ticker"]
    if df.duplicated(keys).any():
        raise ValueError("Trùng ngày–mã trong dự báo ngoài.")
    expected = pd.MultiIndex.from_product([dates_test, tickers], names=keys)
    actual = pd.MultiIndex.from_frame(df[keys])
    if len(df) != len(expected) or not actual.isin(expected).all():
        raise ValueError("Thiếu hoặc thừa cặp ngày–mã so với Test.")
    piv = df.pivot(index="trading_date", columns="ticker", values="pred_vol")
    piv = piv.loc[dates_test, tickers]
    arr = piv.to_numpy(dtype=np.float64)
    if not np.isfinite(arr).all() or (arr < 0).any():
        raise ValueError("Phát hiện NaN/Inf hoặc biến động âm trong file dự báo ngoài.")
    return arr


def plot_cumulative_and_drawdown(nav_df: pd.DataFrame, dd_df: pd.DataFrame, out_path: Path):
    """Biểu đồ 1: Tăng trưởng tài sản tích lũy (NAV) và Đường cong sụt giảm (Drawdown) trên tập Test."""
    dates = pd.to_datetime(nav_df["trading_date"])
    palette = {
        "ST-GAT (Price + Graph)": ("#dc2626", 2.3, "-"),
        "HAR-RV": ("#2563eb", 1.7, "-"),
        "XGBoost": ("#b45309", 1.6, "-."),
        "GARCH(1,1)": ("#059669", 1.6, "-."),
        "GRU": ("#7c3aed", 1.5, "--"),
        "Equal-Weighted (1/N)": ("#475569", 1.8, "--"),
        "VN-Index (Benchmark)": ("#94a3b8", 1.4, ":"),
    }

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13.5, 7.8), sharex=True, gridspec_kw={"height_ratios": [1.45, 1.0]}
    )

    for col in nav_df.columns:
        if col == "trading_date":
            continue
        color, lw, ls = palette.get(col, ("#0f172a", 1.6, "-"))
        ax1.plot(dates, nav_df[col], label=col, color=color, linewidth=lw, linestyle=ls)
        ax2.plot(dates, dd_df[col] * 100.0, label=col, color=color, linewidth=lw, linestyle=ls)

    if "ST-GAT (Price + Graph)" in dd_df.columns:
        ax2.fill_between(
            dates,
            dd_df["ST-GAT (Price + Graph)"] * 100.0,
            0.0,
            color="#fecaca",
            alpha=0.30,
        )

    ax1.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
    ax1.set_title(
        "Hiệu quả Quản trị Danh mục Đầu tư Out-of-Sample trên Tập Test (rổ trước kỳ)\n"
        "Chiến lược Phân bổ Tỷ trọng Ngược Phương sai Dự báo: $w_{i,t} \\propto \\hat{\\sigma}_{i,t}^{-2}$",
        fontsize=12,
        fontweight="bold",
    )
    ax1.set_ylabel("Giá trị Tài sản Tích lũy (NAV, gốc = 1.0)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", ncol=2, frameon=True, fontsize=9.5)

    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_ylabel("Mức sụt giảm Drawdown (%)")
    ax2.set_xlabel("Ngày giao dịch (Tập kiểm thử)")
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_metrics_and_sector_weights(
    metrics_df: pd.DataFrame,
    proposed_weights: np.ndarray,
    sectors: list[str],
    out_path: Path,
):
    """Biểu đồ 2: So sánh Sharpe, Calmar, Rủi ro danh mục và Phân bổ vốn trung bình theo 6 nhóm ngành."""
    df = metrics_df[metrics_df["strategy"] != "VN-Index (Benchmark)"].copy()
    short_names = {
        "Equal-Weighted (1/N)": "Equal-Weight\n(1/N)",
        "GARCH(1,1)": "GARCH(1,1)",
        "HAR-RV": "HAR-RV",
        "GRU": "GRU",
        "ST-GAT (Price + Graph)": "ST-GAT\n(Giá + đồ thị)",
        "ST-GAT (Price + Graph + PhoBERT)": "ST-GAT\n(+ tin)",
    }
    labels = [short_names.get(s, s) for s in df["strategy"]]
    colors = ["#dc2626" if "Price + Graph" in s else "#3b82f6" for s in df["strategy"]]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0))

    # Panel 1: Sharpe Ratio & Calmar Ratio
    x = np.arange(len(df))
    w_bar = 0.36
    b1 = axes[0].bar(x - w_bar / 2, df["sharpe_ratio"], width=w_bar, color=colors, edgecolor="black", label="Sharpe Ratio")
    b2 = axes[0].bar(
        x + w_bar / 2,
        df["calmar_ratio"],
        width=w_bar,
        color=["#fca5a5" if "Price + Graph" in s else "#93c5fd" for s in df["strategy"]],
        edgecolor="black",
        label="Calmar Ratio",
    )
    for bar in b1:
        v = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar in b2:
        v = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].margins(y=0.22)
    axes[0].set_title("Hiệu quả Sinh lời Điều chỉnh Rủi ro\n(Sharpe & Calmar — càng cao càng tốt)", fontsize=10.8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(loc="upper left", fontsize=8.5)

    # Panel 2: Annualized Volatility (%) & Maximum Drawdown (%)
    b3 = axes[1].bar(
        x - w_bar / 2,
        df["annualized_vol_pct"],
        width=w_bar,
        color="#0f766e",
        edgecolor="black",
        label="Biến động năm hóa (%)",
    )
    b4 = axes[1].bar(
        x + w_bar / 2,
        df["max_drawdown_pct"],
        width=w_bar,
        color="#f59e0b",
        edgecolor="black",
        label="Max Drawdown (%)",
    )
    for bar in b3:
        v = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for bar in b4:
        v = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylim(0, max(df["annualized_vol_pct"].max(), df["max_drawdown_pct"].max()) * 1.22)
    axes[1].set_title("Kiểm soát Rủi ro Danh mục\n(Ann. Volatility & MDD — càng thấp càng tốt)", fontsize=10.8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(loc="upper right", fontsize=8.5)

    # Panel 3: Phân bổ tỷ trọng vốn trung bình theo 6 nhóm ngành (Proposed vs Equal-Weighted 16.67%)
    sec_names = sorted(list(set(sectors)))
    mean_stock_w = proposed_weights.mean(axis=0)
    sec_shares = [
        sum(mean_stock_w[idx] for idx, s in enumerate(sectors) if s == sec) * 100.0
        for sec in sec_names
    ]
    sec_df = pd.DataFrame({"sector": sec_names, "weight_pct": sec_shares}).sort_values("weight_pct", ascending=True)
    y_pos = np.arange(len(sec_df))
    bars_sec = axes[2].barh(y_pos, sec_df["weight_pct"], color="#2563eb", edgecolor="black", height=0.6)
    axes[2].axvline(100.0 / len(sec_names), color="#dc2626", linestyle="--", linewidth=1.3, label="Chia đều 1/N (16.7%)")
    for bar, val in zip(bars_sec, sec_df["weight_pct"]):
        axes[2].text(val + 0.4, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=8.8, fontweight="bold")
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(sec_df["sector"], fontsize=9)
    axes[2].set_xlim(0, max(sec_df["weight_pct"]) * 1.22)
    axes[2].set_xlabel("Tỷ trọng vốn trung bình (%)")
    axes[2].set_title("Phân bổ Vốn TB theo Ngành\n(Giá + đồ thị vs Chia đều)", fontsize=10.8)
    axes[2].grid(axis="x", linestyle="--", alpha=0.4)
    axes[2].legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Portfolio Backtesting - Volatility Timing")
    parser.add_argument(
        "--custom-preds",
        type=str,
        default=None,
        help="Đường dẫn tới CSV dự báo biến động ngoài (trading_date,ticker,pred_vol) trên tập Test.",
    )
    parser.add_argument(
        "--custom-name",
        type=str,
        default="External model",
        help="Tên hiển thị của mô hình dự báo ngoài nếu truyền --custom-preds.",
    )
    args = parser.parse_args(argv)

    cohort = ROOT / "data/preperiod"
    market = torch.load(cohort / "tensors/market_tensors.pt", map_location="cpu", weights_only=True)
    selected = pd.read_csv(cohort / "processed/selected_30_tickers.csv")
    if (market.get("cohort") != "preperiod" or sorted(selected.ticker) != market["tickers"]
            or not selected.selection_end.lt(market["dates"][0]).all()):
        raise ValueError("Backtest cần rổ chốt trước kỳ nghiên cứu.")
    graph_v2 = torch.load(
        cohort / "tensors/graph_adj_tensors_v2.pt", map_location="cpu", weights_only=True
    )
    periods = split_by_date(market["dates"])
    test_slice = periods["test"]
    val_slice = periods["validation"]

    dates_test = market["dates"][test_slice]
    tickers = market["tickers"]
    sectors = graph_v2["sectors"]

    if any(graph_v2[key] != market[key] for key in ("dates", "tickers", "sectors", "icb_codes")):
        raise ValueError("Lệch ngày, mã hoặc ngành giữa tensor thị trường và đồ thị.")
    opens, closes = load_test_prices(
        cohort / "processed/market_ohlcv_vol.parquet", dates_test, tickers
    )
    n_test, n_stocks = opens.shape
    fits = BASELINE_MODELS.copy()
    try:
        import arch  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "arch":
            raise
        del fits["GARCH(1,1)"]
        fits["GARCH(1,1) (PyTorch)"] = predict_garch11
    if args.custom_preds:
        reserved = {"trading_date", "VN-Index (Benchmark)", "Equal-Weighted (1/N)",
                    *BASELINE_MODELS, *fits, "ST-GAT (Price + Graph)"}
        if not args.custom_name.strip() or args.custom_name in reserved:
            parser.error("Tên mô hình ngoài trống hoặc trùng tên đã dùng.")
        custom_arr = load_custom_predictions(Path(args.custom_preds), dates_test, tickers)

    print("1. Đang tạo dự báo biến động Out-of-Sample trên tập Test (rổ trước kỳ)...", flush=True)
    forecast_models = {name: fit(market, periods) for name, fit in fits.items()}
    forecast_models["ST-GAT (Price + Graph)"] = fit_spillover_st_gat(market, graph_v2, periods)

    # In kiểm tra sai số dự báo biến động để đối chiếu nhất quán với evaluation_protocol.md
    print("\n--- ĐỐI CHIẾU SAI SỐ DỰ BÁO BIẾN ĐỘNG (PROTOCOL CHUẨN) ---")
    forecast_test_scores = {}
    for m_name, m_preds in forecast_models.items():
        val_sc = _score_matrix(market, "validation", val_slice, m_preds[val_slice])
        test_sc = _score_matrix(market, "test", test_slice, m_preds[test_slice])
        forecast_test_scores[m_name] = test_sc
        print(
            f"  {m_name:28s} | Val QLIKE={val_sc['qlike']:.4f}, RMSE={val_sc['rmse']:.6f} | "
            f"Test QLIKE={test_sc['qlike']:.4f}, RMSE={test_sc['rmse']:.6f}"
        )

    # Xây dựng từ điển tỷ trọng phân bổ vốn w_{i,t} trên tập Test cho từng chiến lược
    strategy_weights: dict[str, np.ndarray] = {
        "Equal-Weighted (1/N)": np.full((n_test, n_stocks), 1.0 / n_stocks, dtype=np.float64),
    }
    for m_name in forecast_models:
        strategy_weights[m_name] = compute_inverse_variance_weights(forecast_models[m_name][test_slice])

    if args.custom_preds:
        custom_sc = _score_matrix(market, "test", test_slice, custom_arr)
        forecast_test_scores[args.custom_name] = custom_sc
        strategy_weights[args.custom_name] = compute_inverse_variance_weights(custom_arr)

    print("\n2. Đang chạy Backtest danh mục đầu tư và tính Sharpe, MDD, Calmar...")
    rows = []
    nav_dict: dict[str, np.ndarray] = {"trading_date": np.array(dates_test)}
    dd_dict: dict[str, np.ndarray] = {"trading_date": np.array(dates_test)}

    for strat_name, weights in strategy_weights.items():
        assert np.allclose(weights.sum(axis=1), 1.0, atol=1e-6), f"Tổng tỷ trọng {strat_name} != 1!"
        assert (weights >= 0.0).all(), f"Phát hiện bán khống âm ở {strat_name}!"
        perf, nav, dd = evaluate_portfolio_performance(weights, opens, closes)
        f_sc = forecast_test_scores.get(strat_name, {})
        rows.append({
            "strategy": strat_name,
            **perf,
            "test_vol_qlike": f_sc.get("qlike", np.nan),
            "test_vol_rmse": f_sc.get("rmse", np.nan),
        })
        nav_dict[strat_name] = np.round(nav, 6)
        dd_dict[strat_name] = np.round(dd, 6)

    # Bổ sung chỉ số thị trường VN-Index cùng kỳ làm mốc tham chiếu
    vni_path = cohort / "processed/vnindex_ohlcv_vol.parquet"
    if vni_path.exists():
        vni_open, vni_close = load_test_prices(vni_path, dates_test, ["VNINDEX"])
        vni_w = np.ones((n_test, 1), dtype=np.float64)
        vni_perf, vni_nav, vni_dd = evaluate_portfolio_performance(vni_w, vni_open, vni_close, cost_bps=0.0)
        vni_perf["net_sharpe_10bps"] = np.nan
        rows.append({
            "strategy": "VN-Index (Benchmark)",
            **vni_perf,
            "test_vol_qlike": np.nan,
            "test_vol_rmse": np.nan,
        })
        nav_dict["VN-Index (Benchmark)"] = np.round(vni_nav, 6)
        dd_dict["VN-Index (Benchmark)"] = np.round(vni_dd, 6)

    metrics_df = pd.DataFrame(rows).assign(cohort="preperiod", first_date=dates_test[0], last_date=dates_test[-1])
    nav_df = pd.DataFrame(nav_dict)
    dd_df = pd.DataFrame(dd_dict)

    # Lưu kết quả CSV vào cả reports/ và data/processed/
    reports_dir = ROOT / "reports"
    figures_dir = reports_dir / "figures"
    processed_dir = ROOT / "data/processed"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    metrics_report_path = reports_dir / "portfolio_backtest_metrics.csv"
    metrics_proc_path = processed_dir / "portfolio_backtest_metrics.csv"
    nav_proc_path = processed_dir / "portfolio_daily_nav.csv"

    metrics_df.to_csv(metrics_report_path, index=False)
    metrics_df.to_csv(metrics_proc_path, index=False)
    nav_df.to_csv(nav_proc_path, index=False)

    fig1_path = figures_dir / "portfolio_cumulative_and_drawdown.png"
    fig2_path = figures_dir / "portfolio_metrics_comparison.png"
    plot_cumulative_and_drawdown(nav_df, dd_df, fig1_path)
    plot_metrics_and_sector_weights(
        metrics_df,
        strategy_weights["ST-GAT (Price + Graph)"],
        sectors,
        fig2_path,
    )

    print("\n================ KẾT QUẢ BACKTEST DANH MỤC ĐẦU TƯ (TẬP TEST: rổ trước kỳ) ================")
    print(metrics_df.to_string(index=False))
    print(f"\nĐã lưu bảng chỉ số Backtest : {metrics_report_path}")
    print(f"Đã lưu chuỗi NAV hàng ngày  : {nav_proc_path}")
    print(f"Đã lưu 2 biểu đồ Backtest   : {fig1_path} & {fig2_path}")


if __name__ == "__main__":
    main()
