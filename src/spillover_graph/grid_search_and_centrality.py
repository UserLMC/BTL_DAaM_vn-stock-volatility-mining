"""Grid Search siêu tham số đồ thị (gamma, Top-k, W) và phân tích Centrality / PageRank (Tuần 3 - TV2).

Chạy từ thư mục gốc dự án:
    python -m src.spillover_graph.grid_search_and_centrality
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.evaluation.protocol import EPS_VOL, split_by_date

from .build_spillover_graph import FEVD_HORIZON, PROCESSED_DIR, TENSORS_DIR, row_normalize
from .graph_refinement import (
    blend_static_dynamic_graph,
    build_refined_graph,
    compute_raw_spillover_sequence,
    summarize_graph_properties,
    topk_sparsify,
)

from src.settings import FIGURES_DIR, GRAPH, WINDOW_GRID, WINDOW_SIZE

GAMMA_GRID = GRAPH["gamma"]
TOPK_GRID = GRAPH["top_k"]

LOSS_BETA = 0.05      # Trọng số kết hợp L = MSE + beta * QLIKE
WEIGHT_DECAY = 1e-4   # Hệ số điều chuẩn L2 theo kế hoạch quản trị rủi ro GNN


def compute_volatility_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Tính bộ 3 độ đo sai số chuẩn của đề tài: RMSE, MAE và QLIKE.
    Áp dụng ngưỡng sàn nhỏ EPS_VOL = 1e-6 cho các phiên đứng giá (sigma_GK = 0).
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or not np.isfinite(yt).all() or not np.isfinite(yp).all() or (yt < 0).any():
        raise ValueError("Nhãn hoặc dự báo không hợp lệ.")
    yp = np.maximum(yp, EPS_VOL)

    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mae = float(np.mean(np.abs(yt - yp)))

    var_true = np.maximum(yt, EPS_VOL) ** 2
    var_pred = yp ** 2
    ratio = var_true / var_pred
    qlike = float(np.mean(ratio - np.log(ratio) - 1.0))
    mse = float(np.mean((yt - yp) ** 2))
    combined_loss = mse + LOSS_BETA * qlike

    return {
        "rmse": rmse,
        "mae": mae,
        "qlike": qlike,
        "combined_loss": combined_loss,
    }


class SpatialGraphVolatilityEvaluator(nn.Module):
    """
    Mô hình đánh giá cấu trúc đồ thị độc lập (Spatial Message-Passing HAR):
    Kết hợp truyền thông điệp 1 bước (A_t @ X_t) và 2 bước (A_t^2 @ X_t) để đo lường
    trực tiếp khả năng dự báo biến động sigma_{GK,t} của từng cấu hình đồ thị A_t^{final}
    trên tập Validation với hàm mất mát kết hợp L = MSE + beta * QLIKE.
    """

    def __init__(self, in_dim: int, init_bias: float):
        super().__init__()
        self.linear = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.constant_(self.linear.bias, init_bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.linear(z)).squeeze(-1) + EPS_VOL


def evaluate_graph_on_validation(
    a_seq: np.ndarray,
    x_norm: np.ndarray,
    y_vol: np.ndarray,
    n_train: int,
    n_val: int,
    observed: np.ndarray,
) -> dict:
    """
    Huấn luyện bộ đánh giá không gian - thời gian đồ thị (Residual Spatial-Temporal HAR-GNN)
    trên tập Train (70%) bằng L-BFGS tất định và chấm điểm trên tập Validation (15%) —
    mô phỏng đúng cấu trúc nhánh Thời gian (X_t) ghép với nhánh Không gian đồ thị (A_t @ X_t, A_t^2 @ X_t)
    mà không chạm vào tập Test (15%).
    """
    # Loại bỏ self-loop rồi chuẩn hóa hàng trên nhánh láng giềng để tách bạch hoàn toàn:
    # (1) Động lực nội tại X_t của chính cổ phiếu và (2) Tín hiệu lan truyền thuần túy từ láng giềng
    a_neigh = a_seq.copy()
    n_nodes = a_neigh.shape[-1]
    diag_idx = np.arange(n_nodes)
    a_neigh[:, diag_idx, diag_idx] = 0.0
    a_neigh_norm = row_normalize(a_neigh).astype(np.float32)

    # Lan truyền thông điệp láng giềng bậc 1 (1-hop) và bậc 2 (2-hop) ghép với nhánh thời gian nội tại X_t
    h1 = np.einsum("tij,tjf->tif", a_neigh_norm, x_norm)
    a2_seq = np.einsum("tij,tjk->tik", a_neigh_norm, a_neigh_norm)
    h2 = np.einsum("tij,tjf->tif", a2_seq, x_norm)
    z_all = np.concatenate([x_norm, h1, h2], axis=-1).astype(np.float32)  # (T, N, 3*F)

    z_train = torch.tensor(z_all[:n_train], dtype=torch.float32)
    y_train = torch.tensor(y_vol[:n_train], dtype=torch.float32)
    z_val = torch.tensor(z_all[n_train : n_train + n_val], dtype=torch.float32)
    y_val_np = y_vol[n_train : n_train + n_val]

    mask = observed[:n_train]
    z_train, y_train = z_train[mask], y_train[mask]
    # Khởi tạo bias sao cho softplus(bias) khớp trung bình biến động tập Train
    mean_train_vol = max(float(y_train.mean()), 1e-4)
    init_bias = float(np.log(np.expm1(mean_train_vol)))

    torch.manual_seed(42)
    model = SpatialGraphVolatilityEvaluator(in_dim=z_all.shape[-1], init_bias=init_bias)
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=0.5,
        max_iter=80,
        line_search_fn="strong_wolfe",
    )

    y_train_sq = torch.clamp(y_train, min=EPS_VOL) ** 2

    def closure():
        optimizer.zero_grad()
        pred = model(z_train)
        mse = torch.mean((y_train - pred) ** 2)
        pred_sq = pred ** 2
        ratio = y_train_sq / pred_sq
        qlike = torch.mean(ratio - torch.log(ratio) - 1.0)
        l2_reg = WEIGHT_DECAY * torch.sum(model.linear.weight ** 2)
        loss = mse + LOSS_BETA * qlike + l2_reg
        loss.backward()
        return loss

    model.train()
    optimizer.step(closure)

    model.eval()
    with torch.no_grad():
        val_pred = model(z_val).numpy()
        train_pred = model(z_train).numpy()

    train_metrics = compute_volatility_metrics(y_vol[:n_train][mask], train_pred)
    val_metrics = compute_volatility_metrics(y_val_np, val_pred)
    return {
        "train_qlike": train_metrics["qlike"],
        "val_qlike": val_metrics["qlike"],
        "val_rmse": val_metrics["rmse"],
        "val_mae": val_metrics["mae"],
        "val_combined_loss": val_metrics["combined_loss"],
    }


def run_hyperparameter_grid_search(market_df: pd.DataFrame, market_tensors: dict) -> tuple[pd.DataFrame, dict]:
    """
    Thực hiện Grid Search trên 45 cấu hình:
        gamma in {0.0, 0.25, 0.5, 0.75, 1.0}
        Top-k in {3, 5, 10}
        W     in {30, 60, 90}
    Đồng bộ mốc thời gian tại start_offset = max(W) = 90 để so sánh công bằng trên cùng tập Validation.
    """
    max_w = max(WINDOW_GRID)  # 90 phiên
    mt_dates = market_tensors["dates"]
    x_raw_full = market_tensors["X_raw"].numpy()
    y_full = market_tensors["y"].numpy()

    # Cắt market_tensors từ phiên thứ 90 trở đi (tức bỏ 30 phiên đầu của chuỗi bắt đầu ở 60)
    periods = split_by_date(mt_dates)
    eval_slice_start = periods["train"].start
    x_eval_raw = x_raw_full[eval_slice_start:]
    y_eval = y_full[eval_slice_start:]
    observed = market_tensors["observed"].numpy()[eval_slice_start:]
    eval_dates = mt_dates[eval_slice_start:]

    t_eval, n_stocks, _ = x_eval_raw.shape
    n_train = periods["train"].stop - eval_slice_start
    n_val = periods["validation"].stop - periods["validation"].start

    # Fit Z-score chỉ trên 70% tập Train của khung đánh giá chung
    mean = x_eval_raw[:n_train].mean(axis=0, keepdims=True)
    std = x_eval_raw[:n_train].std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    x_eval_norm = (x_eval_raw - mean) / std

    # 1. Đánh giá 2 mốc tham chiếu: Không dùng đồ thị (A_t = I) và Đồ thị dày đặc Tuần 2 (W={WINDOW_SIZE}, không cắt tỉa)
    eye_seq = np.broadcast_to(np.eye(n_stocks, dtype=np.float32), (t_eval, n_stocks, n_stocks)).copy()
    no_graph_res = evaluate_graph_on_validation(eye_seq, x_eval_norm, y_eval, n_train, n_val, observed)

    raw_by_w = {}
    for w in WINDOW_GRID:
        seq = compute_raw_spillover_sequence(
            market_df, window_size=w, fevd_horizon=FEVD_HORIZON, start_offset=max_w
        )
        if (seq["dates"] != eval_dates or seq["tickers"] != market_tensors["tickers"]
                or seq["icb_codes"] != market_tensors["icb_codes"]
                or seq["sectors"] != market_tensors["sectors"]):
            raise ValueError(f"Lệch ngày, mã hoặc ngành khi tính W={w}!")
        raw_by_w[w] = seq

    dense_reference = row_normalize(raw_by_w[WINDOW_SIZE]["a_raw"] + np.eye(n_stocks, dtype=np.float32))
    dense_reference_res = evaluate_graph_on_validation(dense_reference, x_eval_norm, y_eval, n_train, n_val, observed)

    # 2. Quét toàn bộ 45 cấu hình (W, Top-k, gamma)
    records = []
    for w in WINDOW_GRID:
        a_raw = raw_by_w[w]["a_raw"]
        a_static = raw_by_w[w]["a_static"]

        for k in TOPK_GRID:
            a_sparse = topk_sparsify(a_raw, top_k=k, add_self_loop=True, normalize=True)

            for gamma in GAMMA_GRID:
                a_final = blend_static_dynamic_graph(a_static, a_sparse, gamma=gamma)
                metrics = evaluate_graph_on_validation(a_final, x_eval_norm, y_eval, n_train, n_val, observed)
                graph_stats = summarize_graph_properties(a_final)

                records.append({
                    "window_size": w,
                    "top_k": k,
                    "gamma": gamma,
                    "val_qlike": metrics["val_qlike"],
                    "val_rmse": metrics["val_rmse"],
                    "val_mae": round(metrics["val_mae"], 6),
                    "val_combined_loss": round(metrics["val_combined_loss"], 6),
                    "train_qlike": round(metrics["train_qlike"], 6),
                    "avg_neighbors": round(graph_stats["avg_neighbors_per_node"], 2),
                    "sparsity_pct": round(graph_stats["off_diag_sparsity_pct"], 2),
                    "self_loop_share": round(graph_stats["mean_self_loop_weight"], 4),
                })

    grid_df = pd.DataFrame(records).sort_values(
        by=["val_qlike", "val_rmse", "gamma"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    grid_df["rank"] = np.arange(1, len(grid_df) + 1)

    best_row = grid_df.iloc[0].to_dict()
    clean_cols = [
        "rank", "window_size", "top_k", "gamma",
        "val_qlike", "val_rmse", "val_mae", "val_combined_loss",
        "train_qlike", "avg_neighbors", "sparsity_pct", "self_loop_share",
    ]
    grid_df = grid_df[clean_cols]

    baselines_info = {
        "no_graph": no_graph_res,
        "dense_reference": dense_reference_res,
        "best_config": best_row,
        "eval_dates_range": (eval_dates[0], eval_dates[-1]),
        "split_sizes": (n_train, n_val, t_eval - n_train - n_val),
    }
    return grid_df, baselines_info


def compute_centrality_statistics(
    a_final_seq: np.ndarray,
    sector_spillover_seq: np.ndarray,
    tickers: list[str],
    sectors: list[str],
    sector_names: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Thống kê các chỉ số trung tâm mạng lưới (Degree Centrality & PageRank) trên đồ thị tối ưu:
    1. Cấp 6 nhóm ngành (sector_centrality.csv):
       - Dùng FEVD cấp ngành tại W đã chọn. Tính riêng trọng số liên ngành của A_final.
       - Tính In-Degree Centrality (hứng chịu rủi ro), Out-Degree Centrality (phát tán rủi ro),
         Weighted In/Out Strength, PageRank Hứng chịu (Receiver) & PageRank Phát tán hệ thống (Transmitter).
    2. Cấp 30 cổ phiếu (stock_centrality.csv):
       - Tính Degree Centrality nhị phân & có trọng số, kèm PageRank trên đồ thị tối ưu 30x30.
    """
    # --- PHẦN A: CẤP 30 CỔ PHIẾU TRÊN ĐỒ THỊ TỐI ƯU ---
    n_stocks = len(tickers)
    diag_idx = np.arange(n_stocks)

    # Tính Degree Centrality nhị phân trung bình theo từng phiên giao dịch thực tế (tránh bão hòa khi gộp T ngày)
    a_off_seq = a_final_seq.copy()
    a_off_seq[:, diag_idx, diag_idx] = 0.0
    active_daily = (a_off_seq > 1e-7).astype(np.float64)
    # A[t, i, j] > 0 là cạnh j -> i: tổng theo cột j là In-degree của i, tổng theo hàng i là Out-degree của j
    daily_in_deg = active_daily.sum(axis=2).mean(axis=0) / (n_stocks - 1)
    daily_out_deg = active_daily.sum(axis=1).mean(axis=0) / (n_stocks - 1)

    mean_adj_stock = a_off_seq.mean(axis=0)
    g_stock = nx.DiGraph()
    for idx, tkr in enumerate(tickers):
        g_stock.add_node(tkr, sector=sectors[idx])

    for i_dst, dst in enumerate(tickers):
        for j_src, src in enumerate(tickers):
            w_val = float(mean_adj_stock[i_dst, j_src])
            if i_dst != j_src and w_val > 1e-6:
                # Quy ước đồng nhất với Tuần 2: A[i, j] là mức lan truyền từ j (src) sang i (dst)
                g_stock.add_edge(src, dst, weight=w_val)

    in_deg_bin = {tickers[idx]: float(daily_in_deg[idx]) for idx in range(n_stocks)}
    out_deg_bin = {tickers[idx]: float(daily_out_deg[idx]) for idx in range(n_stocks)}
    # Weighted Degree Centrality chuẩn hóa theo (N - 1)
    in_strength = {
        n: sum(d["weight"] for _, _, d in g_stock.in_edges(n, data=True)) / (n_stocks - 1)
        for n in tickers
    }
    out_strength = {
        n: sum(d["weight"] for _, _, d in g_stock.out_edges(n, data=True)) / (n_stocks - 1)
        for n in tickers
    }
    # PageRank trên G (đi theo dòng chảy rủi ro -> điểm nhận rủi ro) & trên G.reverse() (nguồn phát tán rủi ro)
    pr_receiver_stk = nx.pagerank(g_stock, alpha=0.85, weight="weight")
    pr_transmitter_stk = nx.pagerank(g_stock.reverse(copy=True), alpha=0.85, weight="weight")

    stock_rows = []
    for idx, tkr in enumerate(tickers):
        stock_rows.append({
            "ticker": tkr,
            "sector": sectors[idx],
            "out_degree_centrality": round(out_deg_bin[tkr], 4),
            "in_degree_centrality": round(in_deg_bin[tkr], 4),
            "weighted_out_centrality": round(out_strength[tkr], 5),
            "weighted_in_centrality": round(in_strength[tkr], 5),
            "pagerank_transmitter": round(pr_transmitter_stk[tkr], 5),
            "pagerank_receiver": round(pr_receiver_stk[tkr], 5),
        })
    stock_cent_df = (
        pd.DataFrame(stock_rows)
        .sort_values("pagerank_transmitter", ascending=False)
        .reset_index(drop=True)
    )

    # --- PHẦN B: CẤP 6 NHÓM NGÀNH TRÊN ĐỒ THỊ LAN TRUYỀN TỐI ƯU ---
    # 1) Ma trận lan truyền liên ngành từ Diebold-Yilmaz ứng với cửa sổ tối ưu W*
    mean_sec_dy = sector_spillover_seq.mean(axis=0).copy()  # (6, 6), tổng hàng = 1
    np.fill_diagonal(mean_sec_dy, 0.0)

    # 2) Bậc kết nối thực tế liên ngành rút ra từ đồ thị cổ phiếu tối ưu A_t^{final}
    sec_to_indices = {
        s: [i for i, sec in enumerate(sectors) if sec == s] for s in sector_names
    }
    k_sec = len(sector_names)
    sec_opt_mat = np.zeros((k_sec, k_sec), dtype=np.float64)
    for i_s, s_dst in enumerate(sector_names):
        dst_ids = sec_to_indices[s_dst]
        for j_s, s_src in enumerate(sector_names):
            if i_s == j_s:
                continue
            src_ids = sec_to_indices[s_src]
            # Tổng trọng số lan truyền trung bình từ các mã ngành j_s sang một mã ngành i_s
            sec_opt_mat[i_s, j_s] = float(mean_adj_stock[np.ix_(dst_ids, src_ids)].sum() / len(dst_ids))

    # Lọc cạnh liên ngành trên mức trung vị để tính bậc topo (Binary In/Out Degree Centrality)
    off_sec_vals = [
        mean_sec_dy[i, j] for i in range(k_sec) for j in range(k_sec) if i != j
    ]
    med_sec = float(np.median(off_sec_vals))

    g_sec_topo = nx.DiGraph()
    g_sec_full = nx.DiGraph()
    for s in sector_names:
        g_sec_topo.add_node(s)
        g_sec_full.add_node(s)

    for i_dst, s_dst in enumerate(sector_names):
        for j_src, s_src in enumerate(sector_names):
            if i_dst == j_src:
                continue
            w_dy = float(mean_sec_dy[i_dst, j_src])
            g_sec_full.add_edge(s_src, s_dst, weight=w_dy)
            if w_dy >= med_sec:
                g_sec_topo.add_edge(s_src, s_dst, weight=w_dy)

    sec_in_deg = nx.in_degree_centrality(g_sec_topo)
    sec_out_deg = nx.out_degree_centrality(g_sec_topo)
    sec_total_deg = {s: (sec_in_deg[s] + sec_out_deg[s]) / 2.0 for s in sector_names}

    # Weighted Degree Centrality liên ngành (trung bình trọng số truyền/nhận trên K-1 ngành khác)
    sec_w_out = {s_src: float(mean_sec_dy[:, j].sum() / (k_sec - 1)) for j, s_src in enumerate(sector_names)}
    sec_w_in = {s_dst: float(mean_sec_dy[i, :].sum() / (k_sec - 1)) for i, s_dst in enumerate(sector_names)}

    # PageRank cấp ngành (Transmitter: nguồn phát tán rủi ro; Receiver: điểm hấp thụ rủi ro)
    sec_pr_trans = nx.pagerank(g_sec_full.reverse(copy=True), alpha=0.85, weight="weight")
    sec_pr_recv = nx.pagerank(g_sec_full, alpha=0.85, weight="weight")

    # Tổng PageRank của 5 cổ phiếu đại diện trong từng ngành trên đồ thị tối ưu 30x30
    stk_pr_by_sec = stock_cent_df.groupby("sector")["pagerank_transmitter"].sum().to_dict()

    sec_rows = []
    for i_s, s in enumerate(sector_names):
        net_flow = (sec_w_out[s] - sec_w_in[s]) * (k_sec - 1) * 100.0
        sec_rows.append({
            "sector": s,
            "out_degree_centrality": round(sec_out_deg[s], 4),
            "in_degree_centrality": round(sec_in_deg[s], 4),
            "total_degree_centrality": round(sec_total_deg[s], 4),
            "weighted_out_centrality": round(sec_w_out[s], 4),
            "weighted_in_centrality": round(sec_w_in[s], 4),
            "pagerank_transmitter": round(sec_pr_trans[s], 4),
            "pagerank_receiver": round(sec_pr_recv[s], 4),
            "stock_group_pagerank_share": round(float(stk_pr_by_sec.get(s, 0.0)), 4),
            "cross_sector_opt_out_weight": round(float(sec_opt_mat[:, i_s].sum()), 4),
            "net_spillover_pct": round(net_flow, 2),
        })

    sector_cent_df = (
        pd.DataFrame(sec_rows)
        .sort_values("pagerank_transmitter", ascending=False)
        .reset_index(drop=True)
    )
    return sector_cent_df, stock_cent_df


def plot_grid_search_results(grid_df: pd.DataFrame, baselines_info: dict):
    """Biểu đồ 1: Heatmap kết quả Validation QLIKE trên 45 cấu hình (W x Top-k x gamma)."""
    fig, axes = plt.subplots(1, len(WINDOW_GRID), figsize=(max(12, 5.4 * len(WINDOW_GRID)), 4.8), sharey=True)
    axes = np.atleast_1d(axes)

    vmin = float(grid_df["val_qlike"].min())
    vmax = float(grid_df["val_qlike"].max())
    best = baselines_info["best_config"]

    im = None
    for idx, w in enumerate(WINDOW_GRID):
        ax = axes[idx]
        sub = grid_df[grid_df["window_size"] == w]
        piv = sub.pivot(index="top_k", columns="gamma", values="val_qlike").loc[TOPK_GRID, GAMMA_GRID]
        mat = piv.to_numpy()

        im = ax.imshow(mat, cmap="YlGnBu_r", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(GAMMA_GRID)))
        ax.set_xticklabels([f"{g:.2f}" for g in GAMMA_GRID])
        ax.set_yticks(range(len(TOPK_GRID)))
        ax.set_yticklabels([f"Top-{k}" for k in TOPK_GRID])
        ax.set_xlabel("Hệ số pha trộn $\\gamma$ (Tĩnh vs Động)")
        if idx == 0:
            ax.set_ylabel("Số láng giềng giữ lại (Top-$k$)")
        ax.set_title(f"Cửa sổ trượt $W = {w}$ phiên", fontsize=11.5, fontweight="bold")

        mid = (vmin + vmax) / 2.0
        for r_i, k_val in enumerate(TOPK_GRID):
            for c_i, g_val in enumerate(GAMMA_GRID):
                val = mat[r_i, c_i]
                is_best = (
                    w == int(best["window_size"])
                    and k_val == int(best["top_k"])
                    and np.isclose(g_val, float(best["gamma"]))
                )
                txt_color = "white" if val < mid else "#0f172a"
                label = f"{val:.4f}*" if is_best else f"{val:.4f}"
                ax.text(
                    c_i,
                    r_i,
                    label,
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold" if is_best else "normal",
                    color=txt_color,
                )

    no_g_q = baselines_info["no_graph"]["val_qlike"]
    dense_q = baselines_info["dense_reference"]["val_qlike"]
    fig.suptitle(
        f"Grid Search Siêu tham số Nhánh Đồ thị trên tập Validation (Độ đo QLIKE — càng thấp càng tốt)\n"
        f"Tham chiếu: Không đồ thị = {no_g_q:.4f} | Đồ thị đầy đủ Tuần 2 = {dense_q:.4f} | "
        f"Tối ưu (*) W={int(best['window_size'])}, Top-{int(best['top_k'])}, $\\gamma$={best['gamma']:.2f} "
        f"(QLIKE = {best['val_qlike']:.4f})",
        fontsize=11.5,
    )
    fig.subplots_adjust(right=0.90, top=0.80, wspace=0.12)
    cbar_ax = fig.add_axes([0.92, 0.16, 0.015, 0.62])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Validation QLIKE")

    fig.savefig(f"{FIGURES_DIR}/grid_search_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_centrality_and_optimal_graph(
    sector_cent_df: pd.DataFrame,
    a_final_seq: np.ndarray,
    tickers: list[str],
    sectors: list[str],
    best_cfg: dict,
):
    """Biểu đồ 2: So sánh Degree Centrality & PageRank của 6 ngành và Ma trận kề tối ưu 30x30."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Trái: PageRank & Weighted Degree Centrality của 6 ngành
    df_plot = sector_cent_df.sort_values("pagerank_transmitter", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_plot))
    bar_h = 0.26

    axes[0].barh(
        y_pos + bar_h,
        df_plot["pagerank_transmitter"],
        height=bar_h,
        color="#dc2626",
        edgecolor="black",
        label="PageRank Phát tán (Transmitter)",
    )
    axes[0].barh(
        y_pos,
        df_plot["weighted_out_centrality"],
        height=bar_h,
        color="#2563eb",
        edgecolor="black",
        label="Weighted Out-Degree Centrality",
    )
    axes[0].barh(
        y_pos - bar_h,
        df_plot["weighted_in_centrality"],
        height=bar_h,
        color="#10b981",
        edgecolor="black",
        label="Weighted In-Degree Centrality",
    )

    for i, pr_v in enumerate(df_plot["pagerank_transmitter"]):
        axes[0].text(pr_v + 0.003, i + bar_h, f"{pr_v:.3f}", va="center", ha="left", fontsize=8.5, fontweight="bold")

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(df_plot["sector"], fontsize=10)
    axes[0].set_ylim(-1.45, len(df_plot) - 0.25)
    axes[0].set_xlim(0, max(df_plot["pagerank_transmitter"].max(), df_plot["weighted_out_centrality"].max()) * 1.25)
    axes[0].set_xlabel("Giá trị chỉ số trung tâm (Centrality / PageRank)")
    axes[0].set_title("Chỉ số Mạng lưới của 6 Nhóm ngành (PageRank & Degree Centrality)", fontsize=11.5)
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)
    axes[0].legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.5)

    # Phải: Ma trận kề tối ưu trung bình 30x30 sắp xếp theo nhóm ngành để thấy rõ khối tĩnh + cạnh liên ngành
    order = sorted(range(len(tickers)), key=lambda idx: (sectors[idx], tickers[idx]))
    ordered_tickers = [tickers[idx] for idx in order]
    mean_adj = a_final_seq.mean(axis=0)[np.ix_(order, order)].copy()
    np.fill_diagonal(mean_adj, 0.0)  # Ẩn đường chéo để làm nổi bật cấu trúc cạnh láng giềng sau cắt tỉa

    im2 = axes[1].imshow(mean_adj, cmap="magma_r", aspect="equal")
    axes[1].set_xticks(range(len(ordered_tickers)))
    axes[1].set_xticklabels(ordered_tickers, rotation=90, fontsize=7.5)
    axes[1].set_yticks(range(len(ordered_tickers)))
    axes[1].set_yticklabels(ordered_tickers, fontsize=7.5)

    # Kẻ vạch phân ranh giới 6 nhóm ngành (mỗi ngành 5 mã)
    for boundary in range(5, 30, 5):
        axes[1].axhline(boundary - 0.5, color="#334155", linestyle="--", linewidth=0.7, alpha=0.6)
        axes[1].axvline(boundary - 0.5, color="#334155", linestyle="--", linewidth=0.7, alpha=0.6)

    axes[1].set_title(
        f"Ma trận Kề Tối ưu $A_t^{{\\mathrm{{final}}}}$ (Ngoài đường chéo, TB toàn giai đoạn)\n"
        f"Cấu hình: $W={int(best_cfg['window_size'])}$, Top-${int(best_cfg['top_k'])}$, $\\gamma={best_cfg['gamma']:.2f}$",
        fontsize=11.5,
    )
    axes[1].set_xlabel("Cổ phiếu truyền thông điệp rủi ro ($j$)")
    axes[1].set_ylabel("Cổ phiếu nhận thông điệp rủi ro ($i$)")
    cbar2 = fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    cbar2.set_label("Trọng số cạnh trung bình $A_{ij}^{\\mathrm{final}}$")

    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/centrality_and_optimal_graph.png", dpi=150)
    plt.close(fig)


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(TENSORS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    market_df = pd.read_parquet(f"{PROCESSED_DIR}/market_ohlcv_vol.parquet")
    market_tensors = torch.load(f"{TENSORS_DIR}/market_tensors.pt", weights_only=True)

    count = len(WINDOW_GRID) * len(TOPK_GRID) * len(GAMMA_GRID)
    print(f"1. Đang chạy Grid Search {count} cấu hình (gamma x Top-k x W) trên tập Validation...")
    grid_df, baselines_info = run_hyperparameter_grid_search(market_df, market_tensors)
    grid_path = f"{PROCESSED_DIR}/graph_grid_search.csv"
    grid_df.to_csv(grid_path, index=False)

    best = baselines_info["best_config"]
    best_w = int(best["window_size"])
    best_k = int(best["top_k"])
    best_gamma = float(best["gamma"])

    print(
        f"   -> Cấu hình tối ưu nhất: W = {best_w}, Top-k = {best_k}, gamma = {best_gamma:.2f} | "
        f"Val QLIKE = {best['val_qlike']:.6f}, Val RMSE = {best['val_rmse']:.6f}"
    )

    print("2. Đang đóng gói bộ đồ thị tối ưu đồng bộ với market_tensors.pt (T phiên x 30 mã)...")
    opt_seq = compute_raw_spillover_sequence(
        market_df, window_size=best_w, fevd_horizon=FEVD_HORIZON, start_offset=WINDOW_SIZE
    )
    assert opt_seq["dates"] == market_tensors["dates"], "Lệch danh sách ngày với market_tensors.pt!"
    assert opt_seq["tickers"] == market_tensors["tickers"], "Lệch danh sách mã với market_tensors.pt!"

    a_spillover_opt = topk_sparsify(opt_seq["a_raw"], top_k=best_k, add_self_loop=True, normalize=True)
    a_final_opt = build_refined_graph(
        opt_seq["a_raw"], opt_seq["a_static"], top_k=best_k, gamma=best_gamma
    )

    # Kiểm định chất lượng Tensor đầu ra
    assert np.isfinite(a_final_opt).all(), "Phát hiện NaN/Inf trong A_final!"
    assert np.allclose(a_final_opt.sum(axis=-1), 1.0, atol=1e-5), "A_final chưa chuẩn hóa hàng!"

    opt_stats = summarize_graph_properties(a_final_opt)
    tensor_payload = {
        "A_t": torch.tensor(a_final_opt, dtype=torch.float32),                 # (T, 30, 30) đồ thị tối ưu
        "A_spillover_sparse": torch.tensor(a_spillover_opt, dtype=torch.float32),  # (T, 30, 30) động đã lọc Top-k
        "A_static": torch.tensor(opt_seq["a_static"], dtype=torch.float32),    # (30, 30) tĩnh chuẩn hóa hàng
        "A_static_binary": torch.tensor(opt_seq["a_static_binary"], dtype=torch.float32),
        "sector_spillover": torch.tensor(opt_seq["sector_spillover"], dtype=torch.float32),
        "dates": opt_seq["dates"],
        "tickers": opt_seq["tickers"],
        "sectors": opt_seq["sectors"],
        "icb_codes": opt_seq["icb_codes"],
        "sector_names": opt_seq["sector_names"],
        "window_size": best_w,
        "top_k": best_k,
        "gamma": best_gamma,
        "fevd_horizon": FEVD_HORIZON,
        "validation_summary": {
            "val_qlike": float(best["val_qlike"]),
            "val_rmse": float(best["val_rmse"]),
            "val_mae": float(best["val_mae"]),
            "no_graph_val_qlike": float(baselines_info["no_graph"]["val_qlike"]),
            "dense_val_qlike": float(baselines_info["dense_reference"]["val_qlike"]),
        },
    }
    out_tensor_path = f"{TENSORS_DIR}/graph_adj_tensors_v2.pt"
    torch.save(tensor_payload, out_tensor_path)

    print("3. Đang thống kê Degree Centrality & PageRank và xuất biểu đồ...")
    sector_cent_df, stock_cent_df = compute_centrality_statistics(
        a_final_opt,
        opt_seq["sector_spillover"],
        opt_seq["tickers"],
        opt_seq["sectors"],
        opt_seq["sector_names"],
    )
    sec_cent_path = f"{PROCESSED_DIR}/sector_centrality.csv"
    stk_cent_path = f"{PROCESSED_DIR}/stock_centrality.csv"
    sector_cent_df.to_csv(sec_cent_path, index=False)
    stock_cent_df.to_csv(stk_cent_path, index=False)

    plot_grid_search_results(grid_df, baselines_info)
    plot_centrality_and_optimal_graph(
        sector_cent_df, a_final_opt, opt_seq["tickers"], opt_seq["sectors"], best
    )

    print("\n================ BÁO CÁO NGHIỆM THU TUẦN 3 - TV2 ================")
    print(f"Khoảng ngày Grid Search đồng bộ : {baselines_info['eval_dates_range'][0]} -> {baselines_info['eval_dates_range'][1]}")
    n_tr, n_va, n_te = baselines_info["split_sizes"]
    print(f"Chia tập Time-series Split      : Train={n_tr} | Val={n_va} | Test={n_te} (chỉ chọn trên Val)")
    print(f"Baseline Không đồ thị (A_t = I) : Val QLIKE = {baselines_info['no_graph']['val_qlike']:.6f} | RMSE = {baselines_info['no_graph']['val_rmse']:.6f}")
    print(f"Đồ thị dày đặc Tuần 2 (W={WINDOW_SIZE})    : Val QLIKE = {baselines_info['dense_reference']['val_qlike']:.6f} | RMSE = {baselines_info['dense_reference']['val_rmse']:.6f}")
    print(f"Đồ thị Tối ưu Tuần 3            : W={best_w}, Top-{best_k}, gamma={best_gamma:.2f}")
    print(f"  -> Kết quả Validation         : Val QLIKE = {best['val_qlike']:.6f} | RMSE = {best['val_rmse']:.6f} | MAE = {best['val_mae']:.6f}")
    print(f"  -> Cấu trúc ma trận tối ưu    : Láng giềng TB = {opt_stats['avg_neighbors_per_node']:.2f}/nút | Độ thưa = {opt_stats['off_diag_sparsity_pct']:.1f}% | Max|sum-1| = {opt_stats['max_row_sum_error']:.2e}")
    print("\n--- TOP 10 CẤU HÌNH ĐỒ THỊ TỐT NHẤT TRÊN VALIDATION ---")
    print(grid_df.head(10).to_string(index=False))
    print("\n--- THỐNG KÊ CENTRALITY & PAGERANK CỦA 6 NHÓM NGÀNH ---")
    print(sector_cent_df.to_string(index=False))
    print("\n--- TOP 10 CỔ PHIẾU PHÁT TÁN RỦI RO MẠNH NHẤT (PAGERANK TRANSMITTER) ---")
    print(stock_cent_df.head(10).to_string(index=False))
    print(f"\nĐã lưu Tensor đồ thị tối ưu : {out_tensor_path}")
    print(f"Đã lưu bảng Grid Search     : {grid_path}")
    print(f"Đã lưu bảng Centrality ngành: {sec_cent_path}")
    print(f"Đã lưu bảng Centrality mã   : {stk_cent_path}")


if __name__ == "__main__":
    main()
