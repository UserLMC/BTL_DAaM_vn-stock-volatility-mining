"""Phân tích tương quan EDA giữa tần suất tin tức (TV1) và các đợt tăng vọt biến động thị trường (Tuần 1 - TV2).

Chạy từ thư mục gốc dự án:
    python -m src.data_collection.eda_market_news
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

from src.settings import PROCESSED_DIR, FIGURES_DIR


def load_and_merge_data():
    """Đọc dữ liệu thị trường (TV2) và tần suất tin tức (TV1), chuẩn hóa cột ngày."""
    market_df = pd.read_parquet(f"{PROCESSED_DIR}/market_ohlcv_vol.parquet")
    vni_df = pd.read_parquet(f"{PROCESSED_DIR}/vnindex_ohlcv_vol.parquet")
    news_df = pd.read_parquet(f"{PROCESSED_DIR}/news_frequency.parquet")

    for df in (market_df, vni_df, news_df):
        df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.normalize()

    # 1. Cấp cổ phiếu (30 mã x ngày giao dịch)
    panel_df = market_df.merge(
        news_df[["trading_date", "ticker", "news_count"]],
        on=["trading_date", "ticker"],
        how="left",
    )
    panel_df["news_count"] = panel_df["news_count"].fillna(0).astype(int)

    # 2. Cấp toàn thị trường theo ngày
    daily_news = news_df.groupby("trading_date", as_index=False)["news_count"].sum()
    daily_mean_vol = (
        market_df.groupby("trading_date", as_index=False)["sigma_gk"]
        .mean()
        .rename(columns={"sigma_gk": "mean_sigma_30"})
    )

    daily_market = (
        vni_df[["trading_date", "sigma_gk"]]
        .rename(columns={"sigma_gk": "vni_sigma_gk"})
        .merge(daily_mean_vol, on="trading_date", how="left")
        .merge(daily_news, on="trading_date", how="left")
        .sort_values("trading_date")
        .reset_index(drop=True)
    )
    daily_market["news_count"] = daily_market["news_count"].fillna(0).astype(int)

    # Khử xu hướng tăng dần theo năm của lượng bài cào bằng News Volume Shock (MA5 / MA60)
    news_ma5 = daily_market["news_count"].rolling(5, min_periods=1).mean()
    news_ma60 = daily_market["news_count"].rolling(60, min_periods=10).mean()
    daily_market["news_ma5"] = news_ma5
    daily_market["news_shock"] = (news_ma5 / news_ma60.clip(lower=1e-6)).fillna(1.0)
    daily_market["vol_ma5"] = daily_market["mean_sigma_30"].rolling(5, min_periods=1).mean()
    return panel_df, daily_market


def compute_correlation_summary(panel_df: pd.DataFrame, daily_market: pd.DataFrame) -> pd.DataFrame:
    """Tính tương quan Pearson & Spearman giữa khối lượng tin tức và biến động sigma_GK."""
    rows = []

    def _add_row(level: str, x: pd.Series, y: pd.Series):
        pr, pp = pearsonr(x, y)
        sr, sp = spearmanr(x, y)
        rows.append({
            "scope": level,
            "n_obs": len(x),
            "pearson_r": round(float(pr), 4),
            "pearson_p": round(float(pp), 6),
            "spearman_r": round(float(sr), 4),
            "spearman_p": round(float(sp), 6),
        })

    _add_row("Market (VN-Index vs Raw News)", daily_market["news_count"], daily_market["vni_sigma_gk"])
    _add_row("Market (30-Stock Vol MA5 vs News Shock)", daily_market["news_shock"], daily_market["vol_ma5"])
    _add_row("All 30 Stocks (Panel)", panel_df["news_count"], panel_df["sigma_gk"])

    for sector, grp in panel_df.groupby("sector", sort=True):
        _add_row(f"Sector: {sector}", grp["news_count"], grp["sigma_gk"])

    return pd.DataFrame(rows)


def plot_market_news_vs_volatility(daily_market: pd.DataFrame, corr_df: pd.DataFrame):
    """Biểu đồ 1: Đồng biến giữa Cú sốc khối lượng tin tức (News Shock) và Đỉnh biến động thị trường."""
    df = daily_market.copy()

    spike_thresh = df["vol_ma5"].quantile(0.95)
    spikes = df[df["vol_ma5"] >= spike_thresh]

    row_shock = corr_df.loc[corr_df["scope"] == "Market (30-Stock Vol MA5 vs News Shock)"].iloc[0]
    spearman_r, spearman_p = row_shock["spearman_r"], row_shock["spearman_p"]

    fig, ax1 = plt.subplots(figsize=(14, 5.5))

    ax1.fill_between(
        df["trading_date"],
        df["news_shock"],
        1.0,
        where=(df["news_shock"] >= 1.0),
        color="#60a5fa",
        alpha=0.45,
        label="News Volume Shock (MA5 / MA60 > 1)",
    )
    ax1.plot(df["trading_date"], df["news_shock"], color="#2563eb", linewidth=0.9, alpha=0.8)
    ax1.axhline(1.0, color="#1d4ed8", linestyle=":", linewidth=0.9, alpha=0.7)
    ax1.set_xlabel("Ngày giao dịch (2020 - 2025)")
    ax1.set_ylabel("Cú sốc tin tức (News MA5 / MA60)", color="#1d4ed8")
    ax1.tick_params(axis="y", labelcolor="#1d4ed8")

    ax2 = ax1.twinx()
    ax2.plot(
        df["trading_date"],
        df["vol_ma5"],
        color="#dc2626",
        linewidth=1.5,
        label="Biến động TB 30 mã $\\sigma_{GK}$ (MA5)",
    )
    ax2.scatter(
        spikes["trading_date"],
        spikes["vol_ma5"],
        color="#7f1d1d",
        s=14,
        zorder=5,
        label="Đỉnh biến động (Top 5% Volatility Spikes)",
    )
    ax2.set_ylabel("Độ biến động Garman-Klass ($\\sigma_{GK}$)", color="#b91c1c")
    ax2.tick_params(axis="y", labelcolor="#b91c1c")

    plt.title(
        f"Đồng biến giữa Cú sốc Khối lượng Tin tức và Biến động Thị trường "
        f"(Spearman r = {spearman_r:.3f}, p = {spearman_p:.4f})",
        fontsize=12.5,
    )
    ax1.grid(True, linestyle="--", alpha=0.35)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/eda_news_vs_volatility_market.png", dpi=150)
    plt.close(fig)


def plot_sector_and_regime(panel_df: pd.DataFrame, corr_df: pd.DataFrame):
    """Biểu đồ 2: Biến động theo mức độ tin tức và tương quan theo 6 nhóm ngành."""
    df = panel_df.copy()
    df["news_regime"] = pd.cut(
        df["news_count"],
        bins=[-1, 0, 2, np.inf],
        labels=["Không có tin (0)", "Ít tin (1-2)", "Nhiều tin (>=3)"],
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Trái: Mean sigma_gk theo 3 mức tin tức
    regime_stats = df.groupby("news_regime", observed=False)["sigma_gk"].mean()
    bars = axes[0].bar(
        regime_stats.index.astype(str),
        regime_stats.values,
        color=["#94a3b8", "#3b82f6", "#ef4444"],
        edgecolor="black",
    )
    for bar, val in zip(bars, regime_stats.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.0005,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    axes[0].set_ylim(0, regime_stats.max() * 1.15)
    axes[0].set_title("Biến động trung bình $\\sigma_{GK}$ theo mức độ tin tức")
    axes[0].set_ylabel("Trung bình $\\sigma_{GK}$")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Phải: Tương quan Spearman theo 6 nhóm ngành
    sec_df = corr_df[corr_df["scope"].str.startswith("Sector: ")].copy()
    sec_df["sector"] = sec_df["scope"].str.replace("Sector: ", "", regex=False)
    sec_df = sec_df.sort_values("spearman_r", ascending=True)

    axes[1].barh(sec_df["sector"], sec_df["spearman_r"], color="#0f766e", edgecolor="black")
    axes[1].axvline(0, color="black", linewidth=0.8)
    for i, val in enumerate(sec_df["spearman_r"]):
        if val >= 0:
            axes[1].text(val + 0.002, i, f"{val:.3f}", va="center", ha="left", fontsize=9.5)
        else:
            axes[1].text(val - 0.002, i, f"{val:.3f}", va="center", ha="right", fontsize=9.5)
    axes[1].set_xlim(sec_df["spearman_r"].min() - 0.018, sec_df["spearman_r"].max() + 0.018)
    axes[1].set_title("Tương quan Spearman (News Volume vs $\\sigma_{GK}$) theo ngành")
    axes[1].set_xlabel("Hệ số tương quan Spearman")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/eda_news_vol_sector_and_regime.png", dpi=150)
    plt.close(fig)


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)

    panel_df, daily_market = load_and_merge_data()
    corr_df = compute_correlation_summary(panel_df, daily_market)
    corr_df.to_csv(f"{PROCESSED_DIR}/news_vol_corr.csv", index=False)

    plot_market_news_vs_volatility(daily_market, corr_df)
    plot_sector_and_regime(panel_df, corr_df)

    print("--- TỔNG HỢP TƯƠNG QUAN TIN TỨC & BIẾN ĐỘNG (TUẦN 1 - TV2) ---")
    print(corr_df.to_string(index=False))
    print(f"\nĐã lưu bảng tương quan: {PROCESSED_DIR}/news_vol_corr.csv")
    print(f"Đã lưu 2 biểu đồ EDA tại: {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
