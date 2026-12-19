"""Xây dựng đồ thị tĩnh ICB và đồ thị lan truyền biến động động Diebold-Yilmaz (Tuần 2 - TV2).

Chạy từ thư mục gốc dự án:
    python -m src.spillover_graph.build_spillover_graph
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import pandas as pd
import torch

from src.settings import WINDOW_SIZE, FEVD_HORIZON, PROCESSED_DIR, TENSORS_DIR


def static_codes(frame, tickers):
    codes = frame.groupby("ticker").icbCode2
    if frame.icbCode2.isna().any() or not codes.nunique().eq(1).all():
        raise ValueError("Mỗi mã cần đúng một mã ICB cấp 2.")
    return codes.first().loc[tickers].tolist()


def row_normalize(mat: np.ndarray) -> np.ndarray:
    """Chuẩn hóa hàng (Row-normalization) sao cho tổng mỗi hàng bằng 1."""
    row_sum = mat.sum(axis=-1, keepdims=True)
    row_sum = np.where(row_sum <= 1e-12, 1.0, row_sum)
    return mat / row_sum


def build_static_graph(sectors: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Đồ thị tĩnh A_static: A_ij = 1 nếu cổ phiếu i và j cùng ngành ICB, ngược lại 0."""
    n = len(sectors)
    a_bin = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            if sectors[i] == sectors[j]:
                a_bin[i, j] = 1.0
    return a_bin, row_normalize(a_bin).astype(np.float32)


def compute_diebold_yilmaz_var1(
    window_data: np.ndarray, horizon: int = FEVD_HORIZON
) -> tuple[np.ndarray, bool]:
    """
    Tính ma trận lan truyền Diebold-Yilmaz (2012) từ mô hình VAR(1) trên K nhóm ngành.
    Trả về (ma trận KxK chuẩn hóa hàng, cờ was_stabilized nếu hệ VAR cần ổn định hóa nghiệm).
    """
    w, k = window_data.shape
    if horizon < 1 or w < 3 or not np.isfinite(window_data).all():
        raise ValueError("VAR cần ít nhất 3 phiên hữu hạn và horizon >= 1.")
    y = window_data[1:]        # (W-1, K)
    x_lag = window_data[:-1]   # (W-1, K)

    # Ước lượng VAR(1) có hệ số chặn bằng OLS có ổn định hóa Ridge rất nhỏ
    x_design = np.column_stack([np.ones(w - 1), x_lag])  # (W-1, K+1)
    ridge = 1e-6 * np.eye(k + 1)
    ridge[0, 0] = 0.0
    coef = np.linalg.solve(x_design.T @ x_design + ridge, x_design.T @ y)

    b_mat = coef[1:].T  # Ma trận hệ số tự hồi quy (K, K)

    # Kiểm tra điều kiện dừng của VAR(1): bán kính phổ rho(B) < 1
    max_eig = float(np.max(np.abs(np.linalg.eigvals(b_mat))))
    was_stabilized = False
    if max_eig >= 0.99:
        b_mat = b_mat * (0.98 / max_eig)
        # Tính cả phần dư và FEVD với cùng hệ VAR sau ổn định hóa.
        coef[1:] = b_mat.T
        coef[0] = y.mean(axis=0) - x_lag.mean(axis=0) @ coef[1:]
        was_stabilized = True

    resid = y - x_design @ coef
    sigma = (resid.T @ resid) / max(w - 2, 1) + 1e-8 * np.eye(k)

    # Tính Generalized FEVD (Pesaran & Shin, 1998; Diebold & Yilmaz, 2012)
    num = np.zeros((k, k), dtype=np.float64)
    den = np.zeros(k, dtype=np.float64)
    phi = np.eye(k, dtype=np.float64)

    for _ in range(horizon):
        phi_sigma = phi @ sigma
        num += phi_sigma ** 2
        den += np.diag(phi_sigma @ phi.T)
        phi = phi @ b_mat

    diag_sigma = np.maximum(np.diag(sigma), 1e-12)
    den = np.maximum(den, 1e-12)
    theta = (num / diag_sigma[None, :]) / den[:, None]

    return row_normalize(np.maximum(theta, 0.0)).astype(np.float32), was_stabilized


def main():
    os.makedirs(TENSORS_DIR, exist_ok=True)

    market_df = pd.read_parquet(f"{PROCESSED_DIR}/market_ohlcv_vol.parquet")
    market_df = market_df.sort_values(["ticker", "trading_date"]).reset_index(drop=True)

    tickers = sorted(market_df["ticker"].unique().tolist())
    sector_map = dict(zip(market_df["ticker"], market_df["sector"]))
    sectors = [sector_map[t] for t in tickers]
    sector_names = sorted(list(set(sectors)))
    sec_idx = np.array([sector_names.index(s) for s in sectors])

    # 1. Đồ thị tĩnh theo phân ngành ICB
    icb_codes = static_codes(market_df, tickers)
    a_static_bin, a_static = build_static_graph(icb_codes)

    # 2. Chuỗi biến động trung bình 6 ngành và biến động từng mã cổ phiếu (30 mã)
    sector_pivot = (
        market_df.groupby(["trading_date", "sector"])["sigma_gk"]
        .mean()
        .unstack("sector")[sector_names]
        .sort_index()
    )
    stock_pivot = (
        market_df.pivot(index="trading_date", columns="ticker", values="sigma_gk")[tickers]
        .sort_index()
    )

    all_dates = sector_pivot.index.tolist()
    valid_dates = all_dates[WINDOW_SIZE:]
    sector_values = sector_pivot.to_numpy(dtype=np.float64)
    stock_values = stock_pivot.to_numpy(dtype=np.float64)

    T, N, K = len(valid_dates), len(tickers), len(sector_names)
    sector_spillover = np.zeros((T, K, K), dtype=np.float32)
    a_dynamic = np.zeros((T, N, N), dtype=np.float32)
    eye_n = np.eye(N, dtype=np.float32)
    n_stabilized = 0

    # 3. Tính ma trận lan truyền động trên cửa sổ trượt W = 60 phiên (dùng [t-W : t], chống look-ahead)
    for t_out, t_raw in enumerate(range(WINDOW_SIZE, len(all_dates))):
        sec_win = sector_values[t_raw - WINDOW_SIZE : t_raw]
        theta_sec, stabilized = compute_diebold_yilmaz_var1(sec_win, horizon=FEVD_HORIZON)
        sector_spillover[t_out] = theta_sec
        if stabilized:
            n_stabilized += 1

        # Tương quan biến động trượt giữa từng cặp cổ phiếu (30x30) để phân biệt trọng số trong cùng ngành
        stk_win = stock_values[t_raw - WINDOW_SIZE : t_raw]
        corr_mat = np.corrcoef(stk_win.T)
        corr_pos = np.clip(np.nan_to_num(corr_mat, nan=0.0), 0.0, 1.0).astype(np.float32)

        # Kết hợp: Lan truyền có hướng liên ngành (Diebold-Yilmaz) x Tương quan trượt cổ phiếu + Self-loop
        a_stock = theta_sec[np.ix_(sec_idx, sec_idx)] * corr_pos
        np.fill_diagonal(a_stock, 0.0)
        a_dynamic[t_out] = row_normalize(a_stock + eye_n)

    # 4. Kiểm tra tự động: Row-normalized & không có NaN/Inf
    assert np.isfinite(a_dynamic).all(), "Phát hiện NaN/Inf trong A_t!"
    assert np.isfinite(a_static).all(), "Phát hiện NaN/Inf trong A_static!"
    assert np.allclose(a_dynamic.sum(axis=-1), 1.0, atol=1e-5), "A_t chưa chuẩn hóa hàng đúng!"
    assert np.allclose(a_static.sum(axis=-1), 1.0, atol=1e-5), "A_static chưa chuẩn hóa hàng đúng!"

    payload = {
        "A_t": torch.tensor(a_dynamic, dtype=torch.float32),                 # (T, N, N) đồ thị lan truyền động
        "A_static": torch.tensor(a_static, dtype=torch.float32),             # (N, N) đồ thị ngành tĩnh (row-norm)
        "A_static_binary": torch.tensor(a_static_bin, dtype=torch.float32),  # (N, N) nhị phân 0/1 cho Tuần 3
        "sector_spillover": torch.tensor(sector_spillover, dtype=torch.float32),  # (T, 6, 6) Diebold-Yilmaz
        "dates": valid_dates,
        "tickers": tickers,
        "sectors": sectors,
        "icb_codes": icb_codes,
        "sector_names": sector_names,
        "window_size": WINDOW_SIZE,
        "fevd_horizon": FEVD_HORIZON,
    }

    out_path = f"{TENSORS_DIR}/graph_adj_tensors.pt"
    torch.save(payload, out_path)

    # In tóm tắt nghiệm thu
    mean_sp = sector_spillover.mean(axis=0)
    total_spillover_index = float((mean_sp.sum() - np.trace(mean_sp)) / K * 100.0)
    print("--- HOÀN THÀNH XÂY DỰNG ĐỒ THỊ LAN TRUYỀN (TUẦN 2 - TV2) ---")
    print(f"File đầu ra           : {out_path}")
    print(f"Shape A_t             : {tuple(payload['A_t'].shape)}")
    print(f"Shape A_static        : {tuple(payload['A_static'].shape)}")
    print(f"Shape sector_spillover: {tuple(payload['sector_spillover'].shape)}")
    print(f"Khoảng ngày           : {valid_dates[0]} -> {valid_dates[-1]}")
    print(f"Total Spillover Index : {total_spillover_index:.2f}% (trung bình 2020-2025)")
    print(f"Độ ổn định VAR(1)     : {T - n_stabilized}/{T} cửa sổ ổn định tự nhiên ({n_stabilized} cửa sổ chuẩn hóa)")
    print(f"Kiểm tra chuẩn hóa hàng: max|sum-1| = {np.abs(a_dynamic.sum(axis=-1) - 1.0).max():.2e}")
    print(f"NaN / Inf             : 0 / 0")


if __name__ == "__main__":
    main()
