"""Chọn đồ thị ST-GAT hai vòng (W, k, H, γ) và phân tích Centrality / PageRank.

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

from src.settings import FIGURES_DIR, PROCESSED_DIR, TENSORS_DIR, WINDOW_SIZE, FOLDS, SEEDS, SHORTLIST_SIZE
from .graph_refinement import blend_static_dynamic_graph, compute_raw_spillover_sequence, topk_sparsify
from .walk_forward import run_search


def compute_centrality_statistics(
    a_final_seq: np.ndarray,
    sector_spillover_seq: np.ndarray,
    tickers: list[str],
    sectors: list[str],
    sector_names: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Thống kê các chỉ số trung tâm mạng lưới (Degree Centrality & PageRank) trên đồ thị đã chọn:
    1. Cấp 6 nhóm ngành (sector_centrality.csv):
       - Dùng FEVD cấp ngành tại W đã chọn. Tính riêng trọng số liên ngành của A_final.
       - Tính In-Degree Centrality (hứng chịu rủi ro), Out-Degree Centrality (phát tán rủi ro),
         Weighted In/Out Strength, PageRank Hứng chịu (Receiver) & PageRank Phát tán hệ thống (Transmitter).
    2. Cấp 30 cổ phiếu (stock_centrality.csv):
       - Tính Degree Centrality nhị phân & có trọng số, kèm PageRank trên đồ thị đã chọn 30x30.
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
                # Quy ước hướng cạnh: A[i, j] là mức lan truyền từ j (src) sang i (dst)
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
    # 1) Ma trận lan truyền liên ngành từ Diebold-Yilmaz ứng với cửa sổ đã chọn W
    mean_sec_dy = sector_spillover_seq.mean(axis=0).copy()  # (6, 6), tổng hàng = 1
    np.fill_diagonal(mean_sec_dy, 0.0)

    # 2) Bậc kết nối thực tế liên ngành rút ra từ đồ thị cổ phiếu đã chọn A_t^{final}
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

    # Tổng PageRank của 5 cổ phiếu đại diện trong từng ngành trên đồ thị đã chọn 30x30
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


def plot_grid_search_results(grid):
    """Keep screening and confirmation scores on separate panels."""
    ranked = grid.sort_values("screen_rank")
    final = grid[grid.finalist].sort_values("rank")
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.6), layout="constrained")
    fig.suptitle(f"Chọn đồ thị ST-GAT · {FOLDS} giai đoạn · QLIKE càng thấp càng tốt",
                 fontsize=14, weight="bold", color="#19384c")
    for ax, rows, key, title in zip(
        axes, (ranked, final), ("screen_qlike", "val_qlike"),
        (f"Vòng 1 · Sàng lọc với seed {SEEDS[0]}", f"Vòng 2 · Xếp hạng với {len(SEEDS)} seed"),
    ):
        scores = rows[key].to_numpy()
        labels = ["ICB thuần" if r.gamma == 1 else
                  f"W{r.window_size}   k{r.top_k}   H{r.fevd_horizon}   γ={r.gamma:g}"
                  for r in rows.itertuples()]
        y = np.arange(len(rows))
        colors = ["#006b68" if r.finalist else "#768898" for r in rows.itertuples()]
        span = max(np.ptp(scores), 1e-6)
        ax.hlines(y, min(scores) - .06 * span, scores, color=colors, linewidth=2)
        ax.scatter(scores, y, c=colors, s=45, zorder=3)
        for x, pos in zip(scores, y):
            ax.annotate(f"{x:.6f}", (x, pos), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=9)
        ax.set_yticks(y, labels, fontsize=9)
        ax.set_xlim(min(scores) - .1 * span, max(scores) + .4 * span)
        ax.set_ylim(len(rows) - .4, -.6)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(title, pad=10, fontsize=11, color="#006b68")
    fig.savefig(FIGURES_DIR / "grid_search_heatmap.png", dpi=150)
    plt.close(fig)


def plot_centrality_and_optimal_graph(
    sector_cent_df: pd.DataFrame,
    a_final_seq: np.ndarray,
    tickers: list[str],
    sectors: list[str],
    best_cfg: dict,
):
    """Biểu đồ 2: So sánh Degree Centrality & PageRank của 6 ngành và Ma trận kề đã chọn 30x30."""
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

    # Phải: Ma trận kề đã chọn trung bình 30x30 sắp xếp theo nhóm ngành để thấy rõ khối tĩnh + cạnh liên ngành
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
        f"Ma trận kề đã chọn $A_t^{{\\mathrm{{final}}}}$ (Ngoài đường chéo, TB toàn giai đoạn)\n"
        f"H={int(best_cfg['fevd_horizon'])}, $W={int(best_cfg['window_size'])}$, Top-${int(best_cfg['top_k'])}$, $\\gamma={best_cfg['gamma']:.2f}$",
        fontsize=11.5,
    )
    axes[1].set_xlabel("Cổ phiếu truyền thông điệp rủi ro ($j$)")
    axes[1].set_ylabel("Cổ phiếu nhận thông điệp rủi ro ($i$)")
    cbar2 = fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    cbar2.set_label("Trọng số cạnh trung bình $A_{ij}^{\\mathrm{final}}$")

    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/centrality_and_optimal_graph.png", dpi=150)
    plt.close(fig)


def export_results(grid_df, runs):
    """Materialize the selected graph on the full date axis after ranking."""
    FIGURES_DIR.mkdir(exist_ok=True, parents=True)
    market_df = pd.read_parquet(PROCESSED_DIR / "market_ohlcv_vol.parquet")
    market_tensors = torch.load(TENSORS_DIR / "market_tensors.pt", weights_only=True)
    best = grid_df.iloc[0]
    best_h = int(best["fevd_horizon"])
    best_w = int(best["window_size"])
    best_k = int(best["top_k"])
    best_gamma = float(best["gamma"])

    print(
        f"   -> Chọn H={best_h}, W = {best_w}, Top-k = {best_k}, gamma = {best_gamma:.2f} | "
        f"Val QLIKE = {best['val_qlike']:.6f}, Val RMSE = {best['val_rmse']:.6f}"
    )

    print("2. Đang đóng gói bộ đồ thị đã chọn đồng bộ với market_tensors.pt (T phiên x 30 mã)...")
    opt_seq = compute_raw_spillover_sequence(
        market_df, window_size=best_w, fevd_horizon=best_h, start_offset=WINDOW_SIZE
    )
    assert opt_seq["dates"] == market_tensors["dates"], "Lệch danh sách ngày với market_tensors.pt!"
    assert opt_seq["tickers"] == market_tensors["tickers"], "Lệch danh sách mã với market_tensors.pt!"

    a_spillover_opt = topk_sparsify(opt_seq["a_raw"], top_k=best_k, add_self_loop=True, normalize=True)
    a_final_opt = blend_static_dynamic_graph(opt_seq["a_static"], a_spillover_opt, best_gamma)

    # Kiểm định chất lượng Tensor đầu ra
    assert np.isfinite(a_final_opt).all(), "Phát hiện NaN/Inf trong A_final!"
    assert np.allclose(a_final_opt.sum(axis=-1), 1.0, atol=1e-5), "A_final chưa chuẩn hóa hàng!"

    tensor_payload = {
        "A_t": torch.tensor(a_final_opt, dtype=torch.float32),                 # (T, 30, 30) đồ thị đã chọn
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
        "fevd_horizon": best_h,
        "validation_summary": {
            "val_qlike": float(best["val_qlike"]),
            "val_rmse": float(best["val_rmse"]),
            "val_mae": float(best["val_mae"]),
            "method": "two_stage_expanding_window",
            "candidates": len(grid_df),
            "shortlist_size": SHORTLIST_SIZE,
            "screening_seed": SEEDS[0],
            "total_runs": len(runs),
            "n_runs": int(best["n_runs"]),
            "folds": FOLDS,
            "seeds": SEEDS,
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

    grid_df.to_csv(PROCESSED_DIR / "graph_grid_search.csv", index=False)
    runs.to_csv(PROCESSED_DIR / "graph_walk_forward.csv", index=False)
    plot_grid_search_results(grid_df)
    plot_centrality_and_optimal_graph(
        sector_cent_df, a_final_opt, opt_seq["tickers"], opt_seq["sectors"], best
    )

    print(grid_df.to_string(index=False))


def main():
    export_results(*run_search())


if __name__ == "__main__":
    main()
