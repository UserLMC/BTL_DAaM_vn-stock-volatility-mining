"""Trích xuất 5 đặc trưng kỹ thuật trễ (HAR, Abnormal Volume, RSI-14) và đóng gói market_tensors.pt (Tuần 2 - TV2).

Chạy từ thư mục gốc dự án:
    python -m src.spillover_graph.build_market_features
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import pandas as pd
import torch

from src.evaluation.protocol import split_by_date

from src.settings import WINDOW_SIZE, PROCESSED_DIR, TENSORS_DIR, EVAL, COHORT

FEATURE_NAMES = [
    "vol_lag1",        # Biến động trễ 1 ngày: sigma_{t-1}
    "vol_ma5",         # Biến động TB 5 ngày (tuần): sigma_{t-5:t-1}
    "vol_ma22",        # Biến động TB 22 ngày (tháng): sigma_{t-22:t-1}
    "abnormal_volume", # Khối lượng giao dịch bất thường tại t-1
    "rsi_14",          # Chỉ báo RSI 14 phiên tại t-1
]


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI theo trung bình trượt đơn. Giá đứng yên hoặc thiếu lịch sử cho RSI 50."""
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(period, min_periods=period).mean()
    loss = (-delta.clip(upper=0.0)).rolling(period, min_periods=period).mean()
    rsi = 100.0 * gain / (gain + loss).replace(0.0, np.nan)
    return rsi.fillna(50.0)


def build_ticker_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tính 5 đặc trưng kỹ thuật cho 1 mã cổ phiếu (tất cả dùng thông tin <= t-1)."""
    df = df.sort_values("trading_date").copy()

    # Các đặc trưng biến động trễ (HAR features)
    vol_prev = df["sigma_gk"].shift(1)
    df["vol_lag1"] = vol_prev
    df["vol_ma5"] = vol_prev.rolling(5, min_periods=5).mean()
    df["vol_ma22"] = vol_prev.rolling(22, min_periods=22).mean()

    # Khối lượng giao dịch bất thường: độ lệch log(volume) so với trung bình 20 phiên gần nhất
    log_vol_prev = np.log1p(df["volume"].shift(1))
    df["abnormal_volume"] = log_vol_prev - log_vol_prev.rolling(20, min_periods=20).mean()

    # Chỉ báo RSI 14 phiên (dịch 1 phiên để không rò rỉ dữ liệu ngày t)
    df["rsi_14"] = compute_rsi(df["close"], period=14).shift(1)
    return df


def main():
    os.makedirs(TENSORS_DIR, exist_ok=True)

    market_df = pd.read_parquet(f"{PROCESSED_DIR}/market_ohlcv_vol.parquet")
    market_df = market_df.sort_values(["ticker", "trading_date"]).reset_index(drop=True)

    tickers = sorted(market_df["ticker"].unique().tolist())
    sector_map = dict(zip(market_df["ticker"], market_df["sector"]))
    sectors = [sector_map[t] for t in tickers]

    all_dates = sorted(market_df["trading_date"].unique().tolist())
    valid_dates = all_dates[WINDOW_SIZE:]  # Bỏ 60 phiên đầu để đồng bộ với Spillover Graph
    train = split_by_date(valid_dates)["train"]
    observed = ~market_df.pivot(index="trading_date", columns="ticker", values="is_imputed").loc[
        valid_dates, tickers].to_numpy()
    if not observed[train.stop:].all():
        raise ValueError("Có giá điền trong Validation/Test, cần kiểm tra lại nhãn.")
    T, N, F = len(valid_dates), len(tickers), len(FEATURE_NAMES)

    X_raw = np.zeros((T, N, F), dtype=np.float32)
    y_vol = np.zeros((T, N), dtype=np.float32)
    log_ret = np.zeros((T, N), dtype=np.float32)

    for idx, ticker in enumerate(tickers):
        sub = build_ticker_features(market_df[market_df["ticker"] == ticker])
        sub = sub[sub["trading_date"].isin(valid_dates)].sort_values("trading_date")

        X_raw[:, idx, :] = sub[FEATURE_NAMES].to_numpy(dtype=np.float32)
        y_vol[:, idx] = sub["sigma_gk"].to_numpy(dtype=np.float32)
        log_ret[:, idx] = sub["log_return"].to_numpy(dtype=np.float32)

    # Loại phần lịch sử khởi tạo trước khi ước lượng tham số trên Train.
    mean = X_raw[train].mean(axis=0, keepdims=True)
    std = X_raw[train].std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    X_norm = (X_raw - mean) / std

    # Kiểm tra chắc chắn không có NaN / Inf
    assert np.isfinite(X_norm).all(), "Phát hiện NaN/Inf trong X_norm!"
    assert np.isfinite(y_vol).all(), "Phát hiện NaN/Inf trong y_vol!"
    assert np.isfinite(log_ret).all(), "Phát hiện NaN/Inf trong log_ret!"

    payload = {
        "X": torch.tensor(X_norm, dtype=torch.float32),          # (T, N, 5) đã chuẩn hóa Z-score
        "X_raw": torch.tensor(X_raw, dtype=torch.float32),       # (T, N, 5) chưa chuẩn hóa
        "y": torch.tensor(y_vol, dtype=torch.float32),           # (T, N) mục tiêu sigma_GK ngày t
        "log_return": torch.tensor(log_ret, dtype=torch.float32),# (T, N) log-return ngày t
        "dates": valid_dates,
        "tickers": tickers,
        "sectors": sectors,
        "feature_names": FEATURE_NAMES,
        "scaler_mean": torch.tensor(mean, dtype=torch.float32),
        "scaler_std": torch.tensor(std, dtype=torch.float32),
        "train_ratio": EVAL["train_pct"] / 100,
        "observed": torch.tensor(observed),
        "cohort": COHORT,
        "icb_codes": market_df.groupby("ticker").icbCode2.first().loc[tickers].tolist(),
        "scaler_train_slice": (train.start, train.stop),
    }

    out_path = f"{TENSORS_DIR}/market_tensors.pt"
    torch.save(payload, out_path)

    print("--- HOÀN THÀNH ĐÓNG GÓI MARKET TENSORS (TUẦN 2 - TV2) ---")
    print(f"File đầu ra    : {out_path}")
    print(f"Shape X        : {tuple(payload['X'].shape)} (T={T}, N={N}, F={F})")
    print(f"Shape y        : {tuple(payload['y'].shape)}")
    print(f"Khoảng ngày    : {valid_dates[0]} -> {valid_dates[-1]}")
    print(f"Đặc trưng      : {FEATURE_NAMES}")
    print(f"NaN / Inf      : 0 / 0")


if __name__ == "__main__":
    main()
