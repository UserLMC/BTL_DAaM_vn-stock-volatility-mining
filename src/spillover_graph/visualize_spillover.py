"""Trực quan hóa chỉ số lan truyền biến động liên ngành Diebold-Yilmaz.

Chạy từ thư mục gốc dự án:
    python -m src.spillover_graph.visualize_spillover
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import torch

from src.settings import PROCESSED_DIR, TENSORS_DIR, FIGURES_DIR


def compute_spillover_tables(sector_spillover: np.ndarray, sector_names: list[str], dates: list[str]):
    """Tính Total Spillover Index theo ngày và bảng tổng hợp To / From / Net cho 6 ngành."""
    t_len, k, _ = sector_spillover.shape

    # Total Spillover Index (TSI %) mỗi phiên = tổng phần tử ngoài đường chéo / K * 100
    diag_sum = np.trace(sector_spillover, axis1=1, axis2=2)
    tsi_series = (sector_spillover.sum(axis=(1, 2)) - diag_sum) / k * 100.0
    tsi_df = pd.DataFrame({
        "trading_date": pd.to_datetime(dates),
        "tsi_pct": tsi_series,
    })
    tsi_df["tsi_ma22"] = tsi_df["tsi_pct"].rolling(22, min_periods=1).mean()

    # Trung bình ma trận 6x6 toàn giai đoạn 2020-2025 (đơn vị %)
    mean_mat = sector_spillover.mean(axis=0) * 100.0
    off_diag = mean_mat.copy()
    np.fill_diagonal(off_diag, 0.0)

    from_others = off_diag.sum(axis=1)  # Hàng i: ngành i nhận từ các ngành khác
    to_others = off_diag.sum(axis=0)    # Cột j: ngành j truyền sang các ngành khác
    net_spillover = to_others - from_others

    summary_df = pd.DataFrame({
        "sector": sector_names,
        "own_variance_pct": np.diag(mean_mat).round(2),
        "from_others_pct": from_others.round(2),
        "to_others_pct": to_others.round(2),
        "net_spillover_pct": net_spillover.round(2),
        "role": np.where(net_spillover >= 0, "Net Transmitter", "Net Receiver"),
    }).sort_values("net_spillover_pct", ascending=False).reset_index(drop=True)

    return tsi_df, mean_mat, summary_df


def plot_tsi_timeseries(tsi_df: pd.DataFrame, window_size: int, horizon: int):
    """Biểu đồ 1: Diễn biến Total Spillover Index (TSI %) 2020 - 2025."""
    mean_tsi = tsi_df["tsi_pct"].mean()

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(tsi_df["trading_date"], tsi_df["tsi_pct"], color="#93c5fd", linewidth=1.0,
            label=f"TSI theo phiên (W={window_size}, H={horizon})")
    ax.plot(tsi_df["trading_date"], tsi_df["tsi_ma22"], color="#1d4ed8", linewidth=2.0, label="TSI trung bình trượt 22 phiên")
    ax.axhline(mean_tsi, color="#dc2626", linestyle="--", linewidth=1.2, label=f"Trung bình 2020-2025 ({mean_tsi:.1f}%)")

    # Đánh dấu các giai đoạn biến động vĩ mô nổi bật tại Việt Nam
    ax.axvspan(pd.Timestamp("2020-04-06"), pd.Timestamp("2020-07-01"), color="#fee2e2", alpha=0.45, label="Giai đoạn căng thẳng (COVID-19 / Trái phiếu 2022)")
    ax.axvspan(pd.Timestamp("2022-04-01"), pd.Timestamp("2022-12-31"), color="#fee2e2", alpha=0.45)

    ax.set_title("Chỉ số Lan truyền Biến động Liên ngành Diebold-Yilmaz (Total Spillover Index, 2020 - 2025)", fontsize=12.5)
    ax.set_xlabel("Ngày giao dịch")
    ax.set_ylabel("Total Spillover Index (%)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/eda_spillover_index_timeseries.png", dpi=150)
    plt.close(fig)


def plot_heatmap_and_net(mean_mat: np.ndarray, sector_names: list[str], summary_df: pd.DataFrame):
    """Biểu đồ 2: Heatmap lan truyền 6x6 và biểu đồ Net Spillover (Transmitter vs Receiver)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Trái: Heatmap 6x6 (dùng thuần Matplotlib để không phụ thuộc gói ngoài seaborn)
    im = axes[0].imshow(mean_mat, cmap="YlOrRd", aspect="auto")
    axes[0].set_xticks(range(len(sector_names)))
    axes[0].set_xticklabels(sector_names, rotation=25, ha="right")
    axes[0].set_yticks(range(len(sector_names)))
    axes[0].set_yticklabels(sector_names)
    mid_val = (float(mean_mat.min()) + float(mean_mat.max())) / 2.0
    for r_i in range(len(sector_names)):
        for c_i in range(len(sector_names)):
            val = mean_mat[r_i, c_i]
            txt_color = "white" if val > mid_val else "#0f172a"
            axes[0].text(c_i, r_i, f"{val:.1f}", ha="center", va="center", color=txt_color, fontsize=9.5)
    cbar = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    cbar.set_label("Tỷ trọng phương sai (%)")
    axes[0].set_title("Ma trận Lan truyền Diebold-Yilmaz TB 2020-2025 (%)")
    axes[0].set_xlabel("Ngành phát tán rủi ro (From j)")
    axes[0].set_ylabel("Ngành nhận rủi ro (To i)")
    axes[0].tick_params(axis="x", rotation=25)

    # Phải: Net Spillover (To - From)
    net_plot = summary_df.sort_values("net_spillover_pct", ascending=True)
    colors = ["#dc2626" if v >= 0 else "#2563eb" for v in net_plot["net_spillover_pct"]]
    axes[1].barh(net_plot["sector"], net_plot["net_spillover_pct"], color=colors, edgecolor="black")
    axes[1].axvline(0, color="black", linewidth=0.9)

    max_abs = max(abs(net_plot["net_spillover_pct"].min()), abs(net_plot["net_spillover_pct"].max()), 1.0)
    for i, val in enumerate(net_plot["net_spillover_pct"]):
        if val >= 0:
            axes[1].text(val + 0.3, i, f"+{val:.2f}%", va="center", ha="left", fontsize=9.5)
        else:
            axes[1].text(val - 0.3, i, f"{val:.2f}%", va="center", ha="right", fontsize=9.5)

    axes[1].set_xlim(-max_abs - 3.5, max_abs + 3.5)
    axes[1].set_title("Lan truyền ròng (Net = To - From)\nĐỏ: Phát tán rủi ro | Xanh: Hứng chịu rủi ro")
    axes[1].set_xlabel("Net Spillover (%)")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/eda_spillover_heatmap_and_net.png", dpi=150)
    plt.close(fig)


def plot_spillover_network(mean_mat: np.ndarray, sector_names: list[str], summary_df: pd.DataFrame):
    """Biểu đồ 3: Mạng lưới lan truyền rủi ro có hướng giữa 6 nhóm ngành (NetworkX)."""
    G = nx.DiGraph()
    net_map = dict(zip(summary_df["sector"], summary_df["net_spillover_pct"]))
    to_map = dict(zip(summary_df["sector"], summary_df["to_others_pct"]))

    for s in sector_names:
        G.add_node(s, net=net_map[s], to_val=to_map[s])

    # Chỉ vẽ các cạnh liên ngành mạnh hơn mức trung vị để sơ đồ thoáng, dễ nhìn
    off_vals = [mean_mat[i, j] for i in range(len(sector_names)) for j in range(len(sector_names)) if i != j]
    thresh = float(np.median(off_vals))

    for i, dst in enumerate(sector_names):
        for j, src in enumerate(sector_names):
            if i != j and mean_mat[i, j] >= thresh:
                G.add_edge(src, dst, weight=float(mean_mat[i, j]))

    pos = nx.circular_layout(G)
    node_colors = ["#ef4444" if G.nodes[n]["net"] >= 0 else "#3b82f6" for n in G.nodes()]
    node_sizes = [3400 + G.nodes[n]["to_val"] * 28 for n in G.nodes()]
    edge_weights = [G[u][v]["weight"] for u, v in G.edges()]
    edge_widths = [1.0 + (w - thresh) * 0.9 for w in edge_weights]

    # Ngắt dòng nhãn để nằm gọn đẹp bên trong hình tròn nút
    labels = {
        "Bán lẻ": "Bán lẻ",
        "Bất động sản": "Bất động\nsản",
        "Chứng khoán": "Chứng\nkhoán",
        "Công nghệ": "Công\nnghệ",
        "Ngân hàng": "Ngân\nhàng",
        "Thép & Vật liệu": "Thép &\nVật liệu",
    }
    node_labels = {n: labels.get(n, n) for n in G.nodes()}

    fig, ax = plt.subplots(figsize=(9, 7.5))
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, edgecolors="black", linewidths=1.2, ax=ax)
    nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=9.5, font_weight="bold", font_color="white", ax=ax)
    nx.draw_networkx_edges(
        G,
        pos,
        width=edge_widths,
        edge_color="#475569",
        alpha=0.75,
        arrows=True,
        arrowsize=18,
        connectionstyle="arc3,rad=0.14",
        min_source_margin=34,
        min_target_margin=34,
        ax=ax,
    )
    ax.margins(0.18)

    ax.set_title(
        f"Mạng lưới Lan truyền Rủi ro Liên ngành (Các cạnh >= trung vị {thresh:.1f}%)\n"
        f"Đỏ: Net Transmitter | Xanh: Net Receiver | Độ dày cạnh: Cường độ lan truyền",
        fontsize=11.5,
    )
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/eda_spillover_network.png", dpi=150)
    plt.close(fig)


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    graph_data = torch.load(f"{TENSORS_DIR}/graph_adj_tensors_v2.pt", weights_only=True)
    sector_spillover = graph_data["sector_spillover"].numpy()
    sector_names = graph_data["sector_names"]
    dates = graph_data["dates"]

    tsi_df, mean_mat, summary_df = compute_spillover_tables(sector_spillover, sector_names, dates)
    summary_df.to_csv(f"{PROCESSED_DIR}/sector_spillover_summary.csv", index=False)

    plot_tsi_timeseries(tsi_df, graph_data["window_size"], graph_data["fevd_horizon"])
    plot_heatmap_and_net(mean_mat, sector_names, summary_df)
    plot_spillover_network(mean_mat, sector_names, summary_df)

    print("--- TỔNG HỢP LAN TRUYỀN LIÊN NGÀNH DIEBOLD-YILMAZ (2020-2025) ---")
    print(summary_df.to_string(index=False))
    print(f"\nĐã lưu bảng tổng hợp tại: {PROCESSED_DIR}/sector_spillover_summary.csv")
    print(f"Đã lưu 3 biểu đồ Spillover tại: {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
