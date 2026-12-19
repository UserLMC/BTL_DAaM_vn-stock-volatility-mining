"""Module lọc cạnh (Thresholding / Top-k Sparsification) và pha trộn đồ thị tĩnh - động (Tuần 3 - TV2).

Chạy kiểm thử từ thư mục gốc dự án:
    python -m src.spillover_graph.graph_refinement
"""

import numpy as np
import pandas as pd

from .build_spillover_graph import (
    FEVD_HORIZON, WINDOW_SIZE, static_codes,
    PROCESSED_DIR,
    build_static_graph,
    compute_diebold_yilmaz_var1,
    row_normalize,
)


def extract_off_diagonal(adj: np.ndarray) -> np.ndarray:
    """
    Trích xuất các cạnh ngoài đường chéo (loại bỏ self-loop và giá trị âm).
    Hỗ trợ cả ma trận đơn (N, N) và chuỗi ma trận theo thời gian (T, N, N).
    """
    out = np.maximum(np.asarray(adj, dtype=np.float32), 0.0).copy()
    n = out.shape[-1]
    diag_idx = np.arange(n)
    out[..., diag_idx, diag_idx] = 0.0
    return out


def threshold_sparsify(
    adj: np.ndarray,
    threshold: float | None = None,
    quantile: float | None = 0.50,
    add_self_loop: bool = True,
    normalize: bool = True,
) -> np.ndarray:
    """
    Lọc cạnh theo ngưỡng (Thresholding) trên ma trận lan truyền ngoài đường chéo:
    - Nếu truyền `threshold`: giữ các cạnh A_{ij} >= threshold (i != j).
    - Nếu `threshold=None`: lọc động theo phân vị `quantile` (mặc định trung vị 50%)
      của các cạnh ngoài đường chéo tại mỗi phiên t.
    - Cộng ma trận đơn vị I (Self-loop) và chuẩn hóa hàng (Row-normalization).
    """
    off_diag = extract_off_diagonal(adj)
    n = off_diag.shape[-1]
    eye_n = np.eye(n, dtype=np.float32)
    off_mask = ~np.eye(n, dtype=bool)

    if threshold is not None:
        if threshold < 0.0:
            raise ValueError("threshold phải >= 0.")
        sparse = np.where(off_diag >= threshold, off_diag, 0.0)
    else:
        if quantile is None or not (0.0 <= quantile <= 1.0):
            raise ValueError("quantile phải nằm trong đoạn [0, 1].")
        if off_diag.ndim == 2:
            cutoff = float(np.quantile(off_diag[off_mask], quantile))
            sparse = np.where(off_diag >= cutoff, off_diag, 0.0)
        elif off_diag.ndim == 3:
            off_vals = off_diag[:, off_mask]  # (T, N*(N-1))
            cutoffs = np.quantile(off_vals, quantile, axis=1).astype(np.float32)
            sparse = np.where(off_diag >= cutoffs[:, None, None], off_diag, 0.0)
        else:
            raise ValueError(f"Chỉ hỗ trợ tensor 2D hoặc 3D, nhận ndim={off_diag.ndim}.")

    out = sparse.astype(np.float32)
    if add_self_loop:
        out = out + eye_n
    if normalize:
        out = row_normalize(out).astype(np.float32)
    return out


def topk_sparsify(
    adj: np.ndarray,
    top_k: int,
    add_self_loop: bool = True,
    normalize: bool = True,
) -> np.ndarray:
    """
    Cắt tỉa Top-k (Top-k Sparsification) trên ma trận lan truyền A_t:
    - Với mỗi nút nhận i (mỗi hàng), chỉ giữ lại đúng `top_k` láng giềng j != i
      có trọng số lan truyền rủi ro lớn nhất trong ngày t, triệt tiêu các cạnh nhiễu còn lại.
    - Cộng ma trận đơn vị I để mỗi nút giữ được thông tin của chính nó.
    - Áp dụng chuẩn hóa hàng (Row-normalization) sao cho tổng mỗi hàng bằng 1.
    """
    off_diag = extract_off_diagonal(adj)
    n = off_diag.shape[-1]
    if top_k < 0 or top_k > n - 1:
        raise ValueError(f"top_k phải nằm trong [0, {n - 1}], nhận top_k={top_k}.")

    if top_k == 0:
        sparse = np.zeros_like(off_diag, dtype=np.float32)
    elif top_k == n - 1:
        sparse = off_diag
    else:
        # Sắp xếp giảm dần theo hàng (trục cuối) để chọn đúng top_k láng giềng lớn nhất
        top_indices = np.argsort(off_diag, axis=-1)[..., -top_k:]
        sparse = np.zeros_like(off_diag, dtype=np.float32)
        kept_vals = np.take_along_axis(off_diag, top_indices, axis=-1)
        np.put_along_axis(sparse, top_indices, kept_vals, axis=-1)

    out = sparse
    if add_self_loop:
        out = out + np.eye(n, dtype=np.float32)
    if normalize:
        out = row_normalize(out).astype(np.float32)
    return out


def blend_static_dynamic_graph(
    a_static: np.ndarray,
    a_spillover: np.ndarray,
    gamma: float,
    normalize: bool = True,
) -> np.ndarray:
    """
    Pha trộn đồ thị ngành tĩnh và đồ thị lan truyền động theo công thức Tuần 3:
        A_t^{final} = gamma * A_static + (1 - gamma) * A_t^{spillover}
    Trong đó:
    - a_static: (N, N) ma trận đồ thị phân ngành ICB đã chuẩn hóa hàng.
    - a_spillover: (T, N, N) hoặc (N, N) ma trận lan truyền động đã lọc cạnh & chuẩn hóa hàng.
    - gamma in [0, 1]: hệ số cân bằng giữa cấu trúc ngành tĩnh và lan truyền động.
    """
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"Hệ số pha trộn gamma phải thuộc [0, 1], nhận gamma={gamma}.")

    static_arr = np.asarray(a_static, dtype=np.float32)
    dyn_arr = np.asarray(a_spillover, dtype=np.float32)

    if dyn_arr.ndim == 3 and static_arr.ndim == 2:
        blended = gamma * static_arr[None, :, :] + (1.0 - gamma) * dyn_arr
    elif dyn_arr.ndim == static_arr.ndim:
        blended = gamma * static_arr + (1.0 - gamma) * dyn_arr
    else:
        raise ValueError(
            f"Kích thước không tương thích: a_static={static_arr.shape}, a_spillover={dyn_arr.shape}."
        )

    if normalize:
        blended = row_normalize(blended).astype(np.float32)
    return blended.astype(np.float32)


def compute_raw_spillover_sequence(
    market_df: pd.DataFrame,
    window_size: int = WINDOW_SIZE,
    fevd_horizon: int = FEVD_HORIZON,
    start_offset: int = WINDOW_SIZE,
) -> dict:
    """
    Tính chuỗi ma trận lan truyền thô cấp cổ phiếu (chưa cộng self-loop, chưa chuẩn hóa hàng)
    trên cửa sổ trượt độ dài W = `window_size` (chỉ dùng dữ liệu quá khứ < t, chống look-ahead).

    Tham số `start_offset` giúp đồng bộ trục thời gian đầu ra:
    - Khi Grid Search với W in {30, 60, 90}: đặt start_offset = 90 để mọi W có cùng mốc ngày.
    - Khi xuất Tensor chính thức đồng bộ với market_tensors.pt: đặt start_offset = 60.
      Nếu W > 60 (ví dụ W = 90), 30 phiên đầu ở đầu tập Train dùng cửa sổ tích lũy [0 : t_raw] (>= 60 phiên).
    """
    df = market_df.sort_values(["ticker", "trading_date"]).reset_index(drop=True)
    tickers = sorted(df["ticker"].unique().tolist())
    sector_map = dict(zip(df["ticker"], df["sector"]))
    sectors = [sector_map[t] for t in tickers]
    sector_names = sorted(list(set(sectors)))
    sec_idx = np.array([sector_names.index(s) for s in sectors])

    icb_codes = static_codes(df, tickers)
    a_static_bin, a_static_norm = build_static_graph(icb_codes)

    sector_pivot = (
        df.groupby(["trading_date", "sector"])["sigma_gk"]
        .mean()
        .unstack("sector")[sector_names]
        .sort_index()
    )
    stock_pivot = (
        df.pivot(index="trading_date", columns="ticker", values="sigma_gk")[tickers]
        .sort_index()
    )

    all_dates = sector_pivot.index.tolist()
    valid_dates = all_dates[start_offset:]
    sector_values = sector_pivot.to_numpy(dtype=np.float64)
    stock_values = stock_pivot.to_numpy(dtype=np.float64)

    t_len, n_stocks, n_sectors = len(valid_dates), len(tickers), len(sector_names)
    sector_spillover = np.zeros((t_len, n_sectors, n_sectors), dtype=np.float32)
    a_raw = np.zeros((t_len, n_stocks, n_stocks), dtype=np.float32)
    n_stabilized = 0

    for t_out, t_raw in enumerate(range(start_offset, len(all_dates))):
        win_start = max(0, t_raw - window_size)
        sec_win = sector_values[win_start:t_raw]
        theta_sec, stabilized = compute_diebold_yilmaz_var1(sec_win, horizon=fevd_horizon)
        sector_spillover[t_out] = theta_sec
        if stabilized:
            n_stabilized += 1

        stk_win = stock_values[win_start:t_raw]
        corr_mat = np.corrcoef(stk_win.T)
        corr_pos = np.clip(np.nan_to_num(corr_mat, nan=0.0), 0.0, 1.0).astype(np.float32)

        # Trọng số lan truyền thô ngoài đường chéo (loại bỏ đường chéo trước khi đưa vào bước lọc cạnh)
        a_stock = theta_sec[np.ix_(sec_idx, sec_idx)] * corr_pos
        np.fill_diagonal(a_stock, 0.0)
        a_raw[t_out] = a_stock

    return {
        "a_raw": a_raw,
        "a_static": a_static_norm,
        "a_static_binary": a_static_bin,
        "sector_spillover": sector_spillover,
        "dates": valid_dates,
        "tickers": tickers,
        "sectors": sectors,
        "icb_codes": icb_codes,
        "sector_names": sector_names,
        "window_size": window_size,
        "fevd_horizon": fevd_horizon,
        "n_stabilized": n_stabilized,
    }


def build_refined_graph(
    a_raw: np.ndarray,
    a_static: np.ndarray,
    top_k: int = 5,
    gamma: float = 0.25,
) -> np.ndarray:
    """
    Pipeline hoàn chỉnh Ngày 15-18:
    1. Lọc Top-k cạnh lan truyền động lớn nhất mỗi ngày + cộng Self-loop I + Row-normalize.
    2. Pha trộn với đồ thị ngành tĩnh A_static theo trọng số gamma.
    """
    a_spillover_sparse = topk_sparsify(a_raw, top_k=top_k, add_self_loop=True, normalize=True)
    a_final = blend_static_dynamic_graph(a_static, a_spillover_sparse, gamma=gamma, normalize=True)
    return a_final


def summarize_graph_properties(adj: np.ndarray) -> dict:
    """Thống kê mật độ cạnh ngoài đường chéo, trọng số self-loop và kiểm tra chuẩn hóa."""
    n = adj.shape[-1]
    diag_vals = np.diagonal(adj, axis1=-2, axis2=-1)
    off_mask = ~np.eye(n, dtype=bool)
    if adj.ndim == 3:
        active_off_edges = (adj[:, off_mask] > 1e-7).sum(axis=-1) / n
    else:
        active_off_edges = float((adj[off_mask] > 1e-7).sum()) / n

    max_row_err = float(np.abs(adj.sum(axis=-1) - 1.0).max())
    return {
        "avg_neighbors_per_node": float(np.mean(active_off_edges)),
        "off_diag_sparsity_pct": float((1.0 - np.mean(active_off_edges) / (n - 1)) * 100.0),
        "mean_self_loop_weight": float(np.mean(diag_vals)),
        "max_row_sum_error": max_row_err,
        "is_finite": bool(np.isfinite(adj).all()),
    }


if __name__ == "__main__":
    market_df = pd.read_parquet(f"{PROCESSED_DIR}/market_ohlcv_vol.parquet")
    seq = compute_raw_spillover_sequence(market_df, window_size=WINDOW_SIZE, start_offset=WINDOW_SIZE)
    a_raw, a_static = seq["a_raw"], seq["a_static"]

    print("--- KIỂM THỬ MODULE TỐI ƯU HÓA CẤU TRÚC ĐỒ THỊ (NGÀY 15-18 - TV2) ---")
    a_thresh = threshold_sparsify(a_raw, quantile=0.75, add_self_loop=True, normalize=True)
    st_th = summarize_graph_properties(a_thresh)
    print(
        f"[Threshold q=0.75] Láng giềng TB/nút: {st_th['avg_neighbors_per_node']:.2f} | "
        f"Độ thưa: {st_th['off_diag_sparsity_pct']:.1f}% | "
        f"Sai số chuẩn hóa hàng: {st_th['max_row_sum_error']:.2e} | Finite: {st_th['is_finite']}"
    )

    for k in (3, 5, 10):
        for gm in (0.0, 0.25, 0.5):
            a_fin = build_refined_graph(a_raw, a_static, top_k=k, gamma=gm)
            st = summarize_graph_properties(a_fin)
            assert st["is_finite"] and st["max_row_sum_error"] < 1e-5
            print(
                f"[Top-k={k:2d}, gamma={gm:.2f}] Láng giềng TB/nút: {st['avg_neighbors_per_node']:.2f} | "
                f"Độ thưa: {st['off_diag_sparsity_pct']:.1f}% | "
                f"Self-loop TB: {st['mean_self_loop_weight']:.3f} | "
                f"Max|sum-1|: {st['max_row_sum_error']:.2e}"
            )
