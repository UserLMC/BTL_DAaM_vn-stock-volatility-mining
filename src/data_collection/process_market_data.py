"""Căn chỉnh dữ liệu OHLCV theo lịch HOSE, tính Log-Return, biến động Garman-Klass và kiểm định ADF / ARCH-LM (Tuần 1 - TV2).

Chạy từ thư mục gốc dự án:
    python -m src.data_collection.process_market_data
"""

import os
import numpy as np
import pandas as pd

from src.settings import PROCESSED_DIR
from .reconcile import prepare, invalid_ohlc

ARCH_LAGS = 5  # 5 phiên = 1 tuần giao dịch


def align_and_compute_metrics(df: pd.DataFrame, calendar_dates: pd.Series, ticker: str, sector: str) -> pd.DataFrame:
    """Căn chỉnh theo lịch HOSE (chỉ ffill, chống look-ahead bias) và tính r_{i,t}, sigma_GK."""
    base = pd.DataFrame({"trading_date": calendar_dates})
    merged = base.merge(df.rename(columns={"time": "trading_date"}), on="trading_date",
                        how="left", validate="one_to_one")
    merged = merged.sort_values("trading_date").reset_index(drop=True)

    # Đánh dấu các phiên khuyết dữ liệu giữa chừng
    missing_mask = merged["close"].isna()
    merged["is_imputed"] = missing_mask

    # Chỉ forward-fill giá đóng cửa (tuyệt đối không bfill), phiên thiếu gán O=H=L=C và volume=0
    merged["close"] = merged["close"].ffill()
    for col in ["open", "high", "low"]:
        merged.loc[missing_mask, col] = merged.loc[missing_mask, "close"]
    merged["volume"] = merged["volume"].fillna(0.0)

    prices = merged[["open", "high", "low", "close"]]
    if (not np.isfinite(prices).all().all() or (prices <= 0).any().any()
            or not np.isfinite(merged.volume).all() or (merged.volume < 0).any()):
        raise ValueError(f"{ticker} thiếu giá đầu kỳ hoặc có OHLCV không hợp lệ.")

    # 1. Tỷ suất sinh lời logarit r_{i,t}
    merged["log_return"] = np.log(merged["close"] / merged["close"].shift(1))

    if invalid_ohlc(merged).any():
        raise ValueError(f"{ticker} có OHLC bất nhất chưa được đối chiếu.")
    merged["is_resumption"] = missing_mask.shift(fill_value=False) & ~missing_mask
    if "icbCode2" in merged:
        merged["icbCode2"] = merged.icbCode2.astype("string").ffill()
        merged.loc[missing_mask, "data_source"] = "transfer"

    # 2. Biến động Garman-Klass sigma_{GK,i,t}
    hl_log = np.log(merged["high"] / merged["low"])
    co_log = np.log(merged["close"] / merged["open"])
    gk_var = 0.5 * (hl_log ** 2) - (2 * np.log(2) - 1) * (co_log ** 2)
    merged["sigma_gk"] = np.sqrt(np.maximum(gk_var, 0.0))

    merged["ticker"] = ticker
    merged["sector"] = sector

    # Bỏ phiên đầu tiên (trading_date đầu tiên luôn có log_return = NaN)
    return merged.iloc[1:].reset_index(drop=True)


def run_statistical_tests(df: pd.DataFrame, name: str, sector: str) -> dict:
    """Chạy ADF test (trên r_{i,t} và sigma_GK) và Engle's ARCH-LM test (trên phần dư r_{i,t})."""
    from inspect import signature
    from statsmodels.stats.diagnostic import het_arch
    from statsmodels.tsa.stattools import adfuller

    observed = df.loc[~df.is_imputed]
    ret = observed["log_return"].dropna()
    vol = observed["sigma_gk"].dropna()

    # statsmodels 0.15 added the result_object switch.
    adf_kwargs = {"result_object": False} if "result_object" in signature(adfuller).parameters else {}
    arch_kwargs = {"result_object": False} if "result_object" in signature(het_arch).parameters else {}
    adf_ret_stat, adf_ret_p = adfuller(ret, autolag="AIC", **adf_kwargs)[:2]
    adf_vol_stat, adf_vol_p = adfuller(vol, autolag="AIC", **adf_kwargs)[:2]

    # ARCH-LM test kiểm định cụm biến động trên phần dư (r - mean(r))
    resid = ret - ret.mean()
    arch_stat, arch_p = het_arch(resid, nlags=ARCH_LAGS, **arch_kwargs)[:2]

    return {
        "ticker": name,
        "sector": sector,
        "n_obs": len(ret),
        "imputed_days": int(df["is_imputed"].sum()),
        "zero_vol_days": int((vol == 0).sum()),
        "mean_sigma_gk": round(float(vol.mean()), 6),
        "adf_ret_stat": round(float(adf_ret_stat), 4),
        "adf_ret_p": round(float(adf_ret_p), 6),
        "ret_stationary": adf_ret_p < 0.05,
        "adf_vol_stat": round(float(adf_vol_stat), 4),
        "adf_vol_p": round(float(adf_vol_p), 6),
        "vol_stationary": adf_vol_p < 0.05,
        "arch_lm_stat": round(float(arch_stat), 4),
        "arch_lm_p": round(float(arch_p), 6),
        "has_arch_effect": arch_p < 0.05,
    }


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    prices, calendar_dates = prepare()
    raw_stocks = prices[prices.ticker != "VNINDEX"]
    raw_vni = prices[prices.ticker == "VNINDEX"]

    processed_list = []
    test_results = []

    # 1. Xử lý 30 mã cổ phiếu
    print("Đang xử lý 30 mã cổ phiếu và chạy kiểm định ADF / ARCH...")
    for (ticker, sector), grp in raw_stocks.groupby(["ticker", "sector"], sort=True):
        proc_df = align_and_compute_metrics(grp, calendar_dates, ticker, sector)
        processed_list.append(proc_df)
        test_results.append(run_statistical_tests(proc_df, ticker, sector))

    market_df = pd.concat(processed_list, ignore_index=True)
    cols_order = [
        "trading_date", "ticker", "sector", "open", "high", "low", "close",
        "volume", "log_return", "sigma_gk", "is_imputed", "is_resumption", "data_source", "icbCode2"
    ]
    market_df = market_df[cols_order].sort_values(["ticker", "trading_date"]).reset_index(drop=True)

    # 2. Xử lý VN-Index
    print("Đang xử lý VN-Index...")
    vni_df = align_and_compute_metrics(raw_vni, calendar_dates, "VNINDEX", "Market Index")
    vni_df = vni_df[cols_order]
    test_results.append(run_statistical_tests(vni_df, "VNINDEX", "Market Index"))

    # 3. Lưu các file kết quả
    market_df.to_parquet(f"{PROCESSED_DIR}/market_ohlcv_vol.parquet", index=False)
    vni_df.to_parquet(f"{PROCESSED_DIR}/vnindex_ohlcv_vol.parquet", index=False)

    tests_df = pd.DataFrame(test_results)
    tests_df.to_csv(f"{PROCESSED_DIR}/stat_tests.csv", index=False)

    # 4. In tóm tắt nghiệm thu nhanh
    n_nan = int(market_df[["log_return", "sigma_gk"]].isna().sum().sum())
    print("\n--- TÓM TẮT NGHIỆM THU NGÀY 3-5 ---")
    print(f"Tổng số dòng market_ohlcv_vol.parquet : {len(market_df)} (Số ô NaN: {n_nan})")
    print(f"Số chuỗi dừng r_{{i,t}} (ADF p<0.05)    : {tests_df['ret_stationary'].sum()}/{len(tests_df)}")
    print(f"Số chuỗi dừng sigma_GK (ADF p<0.05)   : {tests_df['vol_stationary'].sum()}/{len(tests_df)}")
    print(f"Số chuỗi có hiệu ứng ARCH (p<0.05)    : {tests_df['has_arch_effect'].sum()}/{len(tests_df)}")
    print(f"\nĐã lưu dữ liệu tại: {PROCESSED_DIR}/market_ohlcv_vol.parquet")
    print(f"Đã lưu bảng kiểm định tại: {PROCESSED_DIR}/stat_tests.csv")


if __name__ == "__main__":
    main()
