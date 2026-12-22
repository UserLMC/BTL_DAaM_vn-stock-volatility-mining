"""Rebuild report figures from the published ablation tables."""
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from src.evaluation.ablation import SEEDS
from src.evaluation.ablation_stats import COHORTS, OUT

LABELS = {
    "price": "Giá",
    "price_news": "Giá + tin",
    "static": "ICB",
    "volume": "ICB + lượng tin",
    "sentiment": "ICB + cảm xúc",
    "full": "ICB + tin",
    "ungated": "ICB + tin, bỏ cổng",
    "dynamic": "Động + tin",
    "mixed": "Hỗn hợp + tin",
}
INK = "#182d46"
COLORS = ["#075f76", "#ae4c22", "#7550a0"]


def panels(title, subtitle, labels, left):
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharex=True, sharey=True)
    fig.subplots_adjust(left=left, right=0.97, top=0.78, bottom=0.14, wspace=0.09)
    fig.text(0.034, 0.92, title, color=INK, weight="bold", size=18)
    fig.text(0.034, 0.865, subtitle, color=INK, size=11)
    for ax, cohort in zip(axes, COHORTS):
        ax.set_title(cohort.title(), loc="left", color=INK, weight="bold", pad=12)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.tick_params(axis="both", length=0, pad=8, colors=INK)
        ax.spines[:].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="x", color="#dce5ef", zorder=0)
        for i in range(0, len(labels), 2):
            ax.axhspan(i - 0.5, i + 0.5, color="#f2f6fa", zorder=-1)
    return fig, axes


def plot_seeds(metrics):
    fig, axes = panels("Độ ổn định của dự báo trên tập Test",
                       "QLIKE thấp hơn tốt hơn. Mỗi chấm là một lần huấn luyện. Hình thoi là trung bình ba lần.",
                       list(LABELS.values()), 0.19)
    for ax, cohort in zip(axes, COHORTS):
        table = metrics[(metrics.cohort == cohort) & (metrics.split == "test")]
        values = table.pivot(index="variant", columns="seed", values="qlike").loc[list(LABELS)]
        y = np.arange(len(values))
        ax.hlines(y, values.min(axis=1), values.max(axis=1), color="#9faebf", lw=2)
        for i, seed in enumerate(SEEDS):
            ax.scatter(values[seed], y + (i-1) * 0.16, color=COLORS[i], label=f"Seed {seed}", zorder=3)
        ax.scatter(values.mean(axis=1), y, marker="D", color=INK, edgecolor="white",
                   label="Trung bình", zorder=4)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="lower center",
               frameon=False, bbox_to_anchor=(0.55, 0.01))
    fig.savefig(OUT / "seeds.png", dpi=160)
    plt.close(fig)


def plot_pairs(comparisons):
    pairs = comparisons[comparisons.cohort == COHORTS[0]]
    labels = [f"{LABELS[r.candidate]}  −  {LABELS[r.reference]}" for r in pairs.itertuples()]
    fig, axes = panels("Thay đổi QLIKE khi thay từng thành phần",
                       "Chênh lệch × 1.000 trên Test và khoảng tin cậy 95% theo khối 10 phiên. Bên trái 0 có lợi cho mô hình đứng trước.",
                       labels, 0.30)
    for ax, cohort, color in zip(axes, COHORTS, COLORS):
        data = comparisons[comparisons.cohort == cohort]
        y = np.arange(len(data))
        ax.axvline(0, color=INK, lw=1.1, ls="--")
        ax.hlines(y, data.ci_low * 1000, data.ci_high * 1000, color=color, lw=2)
        ax.scatter(data.delta * 1000, y, color=color, zorder=3)
    fig.text(0.034, 0.035, "Khoảng tin cậy cho từng cặp. Kết luận kiểm định dựa trên p đã hiệu chỉnh Holm cho cả hai rổ.",
             color=INK, size=10)
    fig.savefig(OUT / "effects.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot_seeds(pd.read_csv(OUT / "metrics.csv"))
    plot_pairs(pd.read_csv(OUT / "comparisons.csv"))
