"""Trích xuất đặc trưng live (bao gồm lát cắt dự báo phiên kế tiếp T+1) & Phân tích mạng lan truyền rủi ro."""

from __future__ import annotations

import json
import networkx as nx
import numpy as np
import pandas as pd
import torch

from src.spillover_graph.build_market_features import FEATURE_NAMES, build_ticker_features
from src.spillover_graph.build_spillover_graph import (
    build_static_graph,
    compute_diebold_yilmaz_var1,
    row_normalize,
)
from src.spillover_graph.graph_refinement import blend_static_dynamic_graph, topk_sparsify

from src.models.multimodal_st_gat import news_features
from .plugins import SCORE_COLUMNS, get_sentiment_plugin
from .calendar import next_business_date
from .storage import LiveRadarStore


def build_live_panel_and_next_step(
    store: LiveRadarStore,
    window_size: int | None = None,
    fevd_horizon: int | None = None,
    top_k: int | None = None,
    gamma_model: float | None = None,
    gamma_contagion_view: float = 0.25,
    checkpoint: dict | None = None,
) -> dict:
    """
    Xây dựng toàn bộ Tensor lịch sử + Lát cắt dự báo cho phiên giao dịch kế tiếp (next_trading_date):
    - Trục lịch sử `dates` có T phiên đã đóng cửa (khớp chuẩn chống look-ahead của repo).
    - Lát cắt `next_step` sử dụng dữ liệu đóng cửa đến hết phiên cuối cùng T_last để dự báo T_next.
    """
    # Training follows the published cohort. Inference must reconstruct its own graph,
    # including for a pre-walk-forward checkpoint whose H was fixed at 5.
    params = checkpoint
    if params is None:
        summary = store.config.research_data_dir / "processed/run_summary.json"
        params = {}
        if summary.exists():
            research = json.loads(summary.read_text(encoding="utf-8"))
            if research["cohort"] != store.config.cohort:
                raise ValueError("Sai rổ khi đọc cấu hình đồ thị.")
            params = research["graph"]
    w_size = int(window_size or params.get("window_size", store.config.window_size))
    horizon = int(fevd_horizon or params.get("fevd_horizon") or store.config.fevd_horizon)
    top_k = int(params.get("top_k", 5) if top_k is None else top_k)
    gamma_model = float(params.get("gamma", 1.0) if gamma_model is None else gamma_model)
    # A shorter FEVD window must not shift the training dates or the lagged news.
    offset = store.config.window_size

    market_df = store.load_ohlcv()
    tickers_meta = store.load_tickers().sort_values("ticker").reset_index(drop=True)
    tickers = tickers_meta["ticker"].tolist()
    sectors = tickers_meta["sector"].tolist()
    icb_codes = tickers_meta["icbCode2"].astype(str).tolist()
    sector_names = sorted(list(set(sectors)))
    sec_idx = np.array([sector_names.index(s) for s in sectors])

    market_df = market_df[market_df["ticker"].isin(set(tickers))].sort_values(
        ["ticker", "trading_date"]
    ).reset_index(drop=True)

    all_dates = sorted(market_df["trading_date"].unique().tolist())
    if len(all_dates) <= offset + 35:
        raise ValueError("Không đủ phiên lịch sử trong Live Store để tính cửa sổ đồ thị và chuỗi GRU.")

    valid_dates = all_dates[offset:]
    next_date = next_business_date(all_dates[-1])

    observed_df = ~market_df.pivot(index="trading_date", columns="ticker", values="is_imputed").loc[
        valid_dates, tickers
    ].astype(bool)
    observed = observed_df.to_numpy(dtype=bool)

    t_len, n_stocks, n_feat = len(valid_dates), len(tickers), len(FEATURE_NAMES)
    x_raw = np.zeros((t_len, n_stocks, n_feat), dtype=np.float32)
    x_next_raw = np.zeros((n_stocks, n_feat), dtype=np.float32)
    y_vol = np.zeros((t_len, n_stocks), dtype=np.float32)
    log_ret = np.zeros((t_len, n_stocks), dtype=np.float32)

    for idx, tk in enumerate(tickers):
        tk_hist = market_df[market_df["ticker"] == tk].sort_values("trading_date").copy()
        last_row = tk_hist.iloc[-1:].copy()
        last_row["trading_date"] = next_date
        extended = pd.concat([tk_hist, last_row], ignore_index=True)
        feat_ext = build_ticker_features(extended)

        hist_part = feat_ext[feat_ext["trading_date"].isin(valid_dates)].sort_values("trading_date")
        next_part = feat_ext[feat_ext["trading_date"] == next_date].iloc[-1]

        x_raw[:, idx, :] = hist_part[FEATURE_NAMES].to_numpy(dtype=np.float32)
        y_vol[:, idx] = hist_part["sigma_gk"].to_numpy(dtype=np.float32)
        log_ret[:, idx] = hist_part["log_return"].to_numpy(dtype=np.float32)
        x_next_raw[idx, :] = next_part[FEATURE_NAMES].to_numpy(dtype=np.float32)

    # Đồ thị tĩnh ICB và chuỗi lan truyền động Diebold-Yilmaz VAR(1) + FEVD
    a_static_bin, a_static_norm = build_static_graph(icb_codes)
    sector_pivot = (
        market_df.groupby(["trading_date", "sector"])["sigma_gk"]
        .mean()
        .unstack("sector")[sector_names]
        .sort_index()
    )
    stock_pivot = market_df.pivot(index="trading_date", columns="ticker", values="sigma_gk")[tickers].sort_index()
    sector_values = sector_pivot.to_numpy(dtype=np.float64)
    stock_values = stock_pivot.to_numpy(dtype=np.float64)

    n_sectors = len(sector_names)
    sector_spillover = np.zeros((t_len, n_sectors, n_sectors), dtype=np.float32)
    a_raw_seq = np.zeros((t_len, n_stocks, n_stocks), dtype=np.float32)

    def _compute_window_step(sec_win: np.ndarray, stk_win: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        theta_sec, _ = compute_diebold_yilmaz_var1(sec_win, horizon=horizon)
        corr_mat = np.corrcoef(stk_win.T)
        corr_pos = np.clip(np.nan_to_num(corr_mat, nan=0.0), 0.0, 1.0).astype(np.float32)
        a_stock = theta_sec[np.ix_(sec_idx, sec_idx)] * corr_pos
        np.fill_diagonal(a_stock, 0.0)
        return theta_sec, a_stock

    for t_out, t_raw in enumerate(range(offset, len(all_dates))):
        start = max(0, t_raw - w_size)
        theta_sec, a_stock = _compute_window_step(
            sector_values[start:t_raw],
            stock_values[start:t_raw],
        )
        sector_spillover[t_out] = theta_sec
        a_raw_seq[t_out] = a_stock

    # Cửa sổ mới nhất kết thúc ở phiên đóng cửa cuối cùng dùng cho dự báo phiên kế tiếp T_next
    theta_next, a_stock_next = _compute_window_step(
        sector_values[-w_size:],
        stock_values[-w_size:],
    )

    a_sparse_hist = topk_sparsify(a_raw_seq, top_k=top_k, add_self_loop=True, normalize=True)
    a_model_hist = blend_static_dynamic_graph(a_static_norm, a_sparse_hist, gamma=gamma_model, normalize=True)
    a_contagion_hist = blend_static_dynamic_graph(
        a_static_norm, a_sparse_hist, gamma=gamma_contagion_view, normalize=True
    )

    a_sparse_next = topk_sparsify(a_stock_next, top_k=top_k, add_self_loop=True, normalize=True)
    a_model_next = blend_static_dynamic_graph(a_static_norm, a_sparse_next, gamma=gamma_model, normalize=True)
    a_contagion_next = blend_static_dynamic_graph(
        a_static_norm, a_sparse_next, gamma=gamma_contagion_view, normalize=True
    )

    plugin = get_sentiment_plugin()
    news = store.load_news()
    if plugin.is_phobert and not news.empty:
        missing = news.reindex(columns=SCORE_COLUMNS).isna().any(axis=1)
        if missing.any():
            updated = plugin.annotate_news_frame(news.loc[missing])
            news = pd.concat([news.loc[~missing], updated]).sort_index()
    daily = plugin.build_daily_panel(news, all_dates, tickers, sectors)
    # The final closed session supplies the next forecast. Never use target-day news.
    aligned = {k: daily[k][offset - 1:] for k in
               ("sentiment", "news_count", "news_shock", "dispersion")}
    extra = {}
    if plugin.is_phobert:
        features = news_features(aligned)
        extra = {"news_features": features[:-1], "news_next": features[-1]}

    return {
        **extra,
        "sent_panel": aligned,
        "X_raw": torch.tensor(x_raw, dtype=torch.float32),
        "X_next_raw": torch.tensor(x_next_raw, dtype=torch.float32),
        "y": torch.tensor(y_vol, dtype=torch.float32),
        "log_return": torch.tensor(log_ret, dtype=torch.float32),
        "observed": torch.tensor(observed, dtype=torch.bool),
        "A_t": torch.tensor(a_model_hist, dtype=torch.float32),
        "A_next": torch.tensor(a_model_next, dtype=torch.float32),
        "A_contagion": a_contagion_hist,
        "A_contagion_next": a_contagion_next,
        "A_static": torch.tensor(a_static_norm, dtype=torch.float32),
        "A_static_binary": torch.tensor(a_static_bin, dtype=torch.float32),
        "sector_spillover": sector_spillover,
        "sector_spillover_next": theta_next,
        "dates": valid_dates,
        "last_closed_date": all_dates[-1],
        "next_trading_date": next_date,
        "tickers": tickers,
        "sectors": sectors,
        "sector_names": sector_names,
        "icb_codes": icb_codes,
        "feature_names": list(FEATURE_NAMES),
        "cohort": store.config.cohort,
        "window_size": w_size,
        "fevd_horizon": horizon,
        "top_k": top_k,
        "gamma": gamma_model,
    }


def compute_spillover_analytics(panel: dict, target_date: str | None = None) -> dict:
    """Tính TSI chuỗi thời gian, ma trận To/From/Net 6 ngành, PageRank 30 mã và danh sách cạnh lan truyền."""
    dates = panel["dates"]
    next_date = panel["next_trading_date"]
    sec_names = panel["sector_names"]
    tickers = panel["tickers"]
    sectors = panel["sectors"]
    k = len(sec_names)

    sec_seq = panel["sector_spillover"]  # (T, K, K)
    diag_sums = np.trace(sec_seq, axis1=1, axis2=2)
    tot_sums = sec_seq.sum(axis=(1, 2))
    tsi_series = ((tot_sums - diag_sums) / k * 100.0).astype(np.float64)

    theta_next = panel["sector_spillover_next"]
    tsi_next = float((theta_next.sum() - np.trace(theta_next)) / k * 100.0)

    if target_date is None or target_date == next_date or target_date > dates[-1]:
        chosen_date = next_date
        sec_mat = theta_next
        stock_adj = panel["A_contagion_next"]
        tsi_current = tsi_next
    else:
        idx = dates.index(target_date) if target_date in dates else len(dates) - 1
        chosen_date = dates[idx]
        sec_mat = sec_seq[idx]
        stock_adj = panel["A_contagion"][idx]
        tsi_current = float(tsi_series[idx])

    # Bảng To / From / Net Spillover cấp ngành (đơn vị %)
    sec_pct = sec_mat * 100.0
    off_sec = sec_pct.copy()
    np.fill_diagonal(off_sec, 0.0)
    from_others = off_sec.sum(axis=1)  # Hàng i nhận từ các ngành j != i
    to_others = off_sec.sum(axis=0)    # Cột j truyền sang các ngành i != j
    net_spillover = to_others - from_others

    sector_summary = [
        {
            "sector": sec_names[i],
            "to_others_pct": round(float(to_others[i]), 2),
            "from_others_pct": round(float(from_others[i]), 2),
            "net_spillover_pct": round(float(net_spillover[i]), 2),
            "role": "Net Transmitter" if net_spillover[i] >= 0 else "Net Receiver",
        }
        for i in range(k)
    ]
    sector_summary.sort(key=lambda x: x["net_spillover_pct"], reverse=True)

    # Đồ thị cấp cổ phiếu: A[i, j] là mức truyền rủi ro từ j -> i
    off_stock = stock_adj.copy()
    np.fill_diagonal(off_stock, 0.0)
    g = nx.DiGraph()
    for i, tk in enumerate(tickers):
        g.add_node(tk, sector=sectors[i])
    for i in range(len(tickers)):
        for j in range(len(tickers)):
            w = float(off_stock[i, j])
            if i != j and w > 1e-4:
                # Cạnh có hướng từ nguồn phát rủi ro j sang nút nhận rủi ro i
                g.add_edge(tickers[j], tickers[i], weight=w)

    try:
        pagerank = nx.pagerank(g.reverse(copy=True), weight="weight") if g.number_of_edges() > 0 else {
            tk: 1.0 / len(tickers) for tk in tickers
        }
    except Exception:
        pagerank = {tk: 1.0 / len(tickers) for tk in tickers}

    out_strength = off_stock.sum(axis=0)  # Tổng mức phát rủi ro từ mã j sang các mã khác
    in_strength = off_stock.sum(axis=1)   # Tổng mức nhận rủi ro của mã i từ các mã khác

    nodes = []
    top_source_per_ticker: dict[str, str] = {}
    for i, tk in enumerate(tickers):
        incoming_col = off_stock[i]
        cross_mask = np.array([sectors[j] != sectors[i] for j in range(len(tickers))])
        masked_in = np.where(cross_mask, incoming_col, -1.0)
        best_j = int(np.argmax(masked_in)) if np.max(masked_in) > 0 else int(np.argmax(incoming_col))
        if incoming_col[best_j] > 1e-4:
            top_source_per_ticker[tk] = f"{tickers[best_j]} ({sectors[best_j]})"
        else:
            top_source_per_ticker[tk] = f"Nội ngành ({sectors[i]})"

        nodes.append(
            {
                "ticker": tk,
                "sector": sectors[i],
                "pagerank": round(float(pagerank.get(tk, 0.0)), 5),
                "out_strength": round(float(out_strength[i]), 4),
                "in_strength": round(float(in_strength[i]), 4),
                "net_strength": round(float(out_strength[i] - in_strength[i]), 4),
                "top_contagion_source": top_source_per_ticker[tk],
            }
        )
    nodes.sort(key=lambda x: x["pagerank"], reverse=True)

    edges = []
    for src, dst, edata in g.edges(data=True):
        s_idx = tickers.index(src)
        d_idx = tickers.index(dst)
        edges.append(
            {
                "source": src,
                "target": dst,
                "source_sector": sectors[s_idx],
                "target_sector": sectors[d_idx],
                "cross_sector": sectors[s_idx] != sectors[d_idx],
                "weight": round(float(edata["weight"]), 5),
            }
        )
    edges.sort(key=lambda e: (e["cross_sector"], e["weight"]), reverse=True)

    q50, q80, q95 = np.quantile(tsi_series, [0.50, 0.80, 0.95])
    if tsi_current >= q95:
        regime = "CONTAGION_ALERT"
    elif tsi_current >= q80:
        regime = "ELEVATED"
    elif tsi_current >= q50:
        regime = "MODERATE"
    else:
        regime = "CALM"

    # Giữ chuỗi TSI gọn cho API/UI (lấy toàn bộ lịch sử ngày + điểm dự báo kế tiếp)
    tsi_timeline = [
        {"trading_date": d, "tsi_pct": round(float(v), 2)}
        for d, v in zip(dates, tsi_series)
    ] + [{"trading_date": next_date, "tsi_pct": round(tsi_next, 2)}]

    return {
        "target_date": chosen_date,
        "available_dates": dates[-120:] + [next_date],
        "current_tsi_pct": round(tsi_current, 2),
        "historical_mean_tsi_pct": round(float(tsi_series.mean()), 2),
        "tsi_quantiles": {"q50": round(float(q50), 2), "q80": round(float(q80), 2), "q95": round(float(q95), 2)},
        "contagion_regime": regime,
        "sector_names": sec_names,
        "sector_matrix_pct": np.round(sec_pct, 2).tolist(),
        "sector_summary": sector_summary,
        "nodes": nodes,
        "top_edges": edges[:90],
        "top_source_per_ticker": top_source_per_ticker,
        "tsi_timeline": tsi_timeline,
    }
