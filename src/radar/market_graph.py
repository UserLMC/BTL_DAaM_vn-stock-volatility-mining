"""Trích xuất đặc trưng live (bao gồm lát cắt dự báo phiên kế tiếp T+1) & Phân tích mạng lan truyền rủi ro.

Cải tiến vận hành thực tế:
- Cache tăng dần (incremental) chuỗi ma trận VAR(1)-FEVD & tương quan 30x30 theo dữ liệu OHLCV.
- Loại bỏ nhiễu volume=0 / sigma_gk=0 của các phiên ngừng giao dịch (is_imputed=True).
- Căn chỉnh tin tức theo mốc cắt trước giờ mở cửa ATO (mặc định 08:50 ICT) để tin qua đêm thực sự đi vào dự báo ngày mai.
- Tự động ghi ngược điểm PhoBERT mới tính vào kho `news_live.parquet` để không phải encode lại khi restart.
"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import networkx as nx
import numpy as np
import pandas as pd
import torch

from src.models.multimodal_st_gat import news_features
from src.spillover_graph.build_market_features import FEATURE_NAMES, build_ticker_features
from src.spillover_graph.build_spillover_graph import (
    build_static_graph,
    compute_diebold_yilmaz_var1,
)
from src.spillover_graph.graph_refinement import blend_static_dynamic_graph, topk_sparsify

from .calendar import next_business_date
from .config import get_ticker_exchange, get_ticker_price_limit
from .news_alignment import ICT, annotate_forecast_dates
from .plugins import SCORE_COLUMNS, get_sentiment_plugin
from .storage import LiveRadarStore, atomic_write_parquet


def _atomic_save_npz(target: Path, **arrays) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".npz", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        np.savez_compressed(tmp_path, **arrays)
        tmp_path.replace(target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _load_or_update_spillover_cache(
    cache_path: Path,
    all_dates: list[str],
    tickers: list[str],
    sector_names: list[str],
    sec_idx: np.ndarray,
    sector_values: np.ndarray,
    stock_values: np.ndarray,
    offset: int,
    w_size: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tái sử dụng chuỗi VAR(1)-FEVD đã tính cho lịch sử không đổi và chỉ tính mới các phiên tăng thêm."""
    t_len = len(all_dates) - offset
    n_sectors = len(sector_names)
    n_stocks = len(tickers)

    def _compute_window_step(sec_win: np.ndarray, stk_win: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        theta_sec, _ = compute_diebold_yilmaz_var1(sec_win, horizon=horizon)
        corr_mat = np.corrcoef(stk_win.T)
        corr_pos = np.clip(np.nan_to_num(corr_mat, nan=0.0), 0.0, 1.0).astype(np.float32)
        a_stock = theta_sec[np.ix_(sec_idx, sec_idx)] * corr_pos
        np.fill_diagonal(a_stock, 0.0)
        return theta_sec, a_stock

    reused_steps = 0
    sector_spillover = np.zeros((t_len, n_sectors, n_sectors), dtype=np.float32)
    a_raw_seq = np.zeros((t_len, n_stocks, n_stocks), dtype=np.float32)

    if cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as cached:
                c_dates = cached["all_dates"].tolist()
                c_tickers = cached["tickers"].tolist()
                c_sectors = cached["sector_names"].tolist()
                c_offset = int(cached["offset"])
                old_m = len(c_dates)
                if (
                    c_tickers == tickers
                    and c_sectors == sector_names
                    and c_offset == offset
                    and old_m <= len(all_dates)
                    and c_dates == all_dates[:old_m]
                    and np.allclose(cached["sector_values"], sector_values[:old_m], rtol=0.0, atol=1e-7)
                    and np.allclose(cached["stock_values"], stock_values[:old_m], rtol=0.0, atol=1e-7)
                ):
                    if old_m == len(all_dates):
                        return (
                            cached["sector_spillover"].astype(np.float32),
                            cached["a_raw_seq"].astype(np.float32),
                            cached["theta_next"].astype(np.float32),
                            cached["a_stock_next"].astype(np.float32),
                        )
                    old_t = old_m - offset
                    if old_t > 0:
                        sector_spillover[:old_t] = cached["sector_spillover"][:old_t]
                        a_raw_seq[:old_t] = cached["a_raw_seq"][:old_t]
                        reused_steps = old_t
        except Exception:
            reused_steps = 0

    for t_out in range(reused_steps, t_len):
        t_raw = offset + t_out
        start = max(0, t_raw - w_size)
        theta_sec, a_stock = _compute_window_step(
            sector_values[start:t_raw],
            stock_values[start:t_raw],
        )
        sector_spillover[t_out] = theta_sec
        a_raw_seq[t_out] = a_stock

    theta_next, a_stock_next = _compute_window_step(
        sector_values[-w_size:],
        stock_values[-w_size:],
    )

    try:
        _atomic_save_npz(
            cache_path,
            all_dates=np.array(all_dates),
            tickers=np.array(tickers),
            sector_names=np.array(sector_names),
            offset=np.array(offset),
            sector_values=sector_values.astype(np.float64),
            stock_values=stock_values.astype(np.float64),
            sector_spillover=sector_spillover,
            a_raw_seq=a_raw_seq,
            theta_next=theta_next,
            a_stock_next=a_stock_next,
        )
    except Exception:
        # Không chặn suy luận nếu thư mục đang read-only.
        pass

    return sector_spillover, a_raw_seq, theta_next, a_stock_next


def isolate_nodes(matrix, enabled):
    """Retain each node's index, with no messages between masked and usable nodes."""
    allowed = enabled[..., :, None] & enabled[..., None, :]
    result = np.where(allowed, matrix, 0.0)
    return result / np.maximum(result.sum(axis=-1, keepdims=True), 1e-8)


def build_live_panel_and_next_step(
    store: LiveRadarStore,
    window_size: int | None = None,
    fevd_horizon: int | None = None,
    top_k: int | None = None,
    gamma_model: float | None = None,
    gamma_contagion_view: float = 0.25,
    checkpoint: dict | None = None,
    latest_issue: tuple[str, str] | None = None,
    universe: dict | None = None,
) -> dict:
    """
    Xây dựng toàn bộ Tensor lịch sử + Lát cắt dự báo cho phiên giao dịch kế tiếp (next_trading_date):
    - Trục lịch sử `dates` có T phiên đã đóng cửa (khớp chuẩn chống look-ahead của repo).
    - Lát cắt `next_step` sử dụng dữ liệu đóng cửa đến hết phiên cuối cùng T_last + tin qua đêm đến trước ATO T_next.
    """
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
    offset = store.config.window_size

    market_df = store.load_ohlcv()
    tickers_meta = store.load_tickers().sort_values("ticker").reset_index(drop=True)
    tickers = tickers_meta["ticker"].tolist()
    sectors = tickers_meta["sector"].tolist()
    icb_codes = tickers_meta["icbCode2"].astype(str).tolist()
    exchanges = [
        str(row.get("exchange")) if pd.notna(row.get("exchange")) and str(row.get("exchange")).strip()
        else get_ticker_exchange(str(row["ticker"]))
        for row in tickers_meta.to_dict(orient="records")
    ]
    price_limits = [get_ticker_price_limit(tk, ex) for tk, ex in zip(tickers, exchanges)]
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

    if store.rolling:
        if (len(set(tickers)) != len(tickers) or len(market_df) != len(all_dates) * len(tickers)
                or market_df.duplicated(["trading_date", "ticker"]).any()):
            raise ValueError("Mỗi phiên phải có đúng một vị trí cho từng mã của phiên bản rổ.")
        market_df["is_imputed"] |= market_df["volume"].le(0)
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

        # Vệ sinh abnormal_volume khi có phiên ngừng giao dịch (is_imputed=True, volume=0)
        # để tránh tạo cú sốc z-score giả kéo dài 20 phiên kế tiếp.
        imp_flags = extended["is_imputed"].astype(bool)
        if imp_flags.any():
            prev_imp = imp_flags.shift(1, fill_value=False)
            log_vol_prev = np.log1p(extended["volume"].shift(1)).where(~prev_imp, np.nan)
            vol_ma20 = log_vol_prev.rolling(20, min_periods=1).mean()
            feat_ext["abnormal_volume"] = (log_vol_prev - vol_ma20).fillna(0.0)

        hist_part = feat_ext[feat_ext["trading_date"].isin(valid_dates)].sort_values("trading_date")
        next_part = feat_ext[feat_ext["trading_date"] == next_date].iloc[-1]

        x_raw[:, idx, :] = hist_part[FEATURE_NAMES].to_numpy(dtype=np.float32)
        y_vol[:, idx] = hist_part["sigma_gk"].to_numpy(dtype=np.float32)
        log_ret[:, idx] = hist_part["log_return"].to_numpy(dtype=np.float32)
        x_next_raw[idx, :] = next_part[FEATURE_NAMES].to_numpy(dtype=np.float32)

    # Đồ thị tĩnh ICB và chuỗi lan truyền động Diebold-Yilmaz VAR(1) + FEVD (có cache tăng dần)
    a_static_bin, a_static_norm = build_static_graph(icb_codes)
    clean_mkt = market_df.copy()
    clean_mkt["sigma_gk_obs"] = clean_mkt["sigma_gk"].where(~clean_mkt["is_imputed"].astype(bool), np.nan)
    sector_pivot = (
        clean_mkt.groupby(["trading_date", "sector"])["sigma_gk_obs"]
        .mean()
        .unstack("sector")[sector_names]
        .sort_index()
        .ffill()
    )
    stock_pivot = (
        clean_mkt.pivot(index="trading_date", columns="ticker", values="sigma_gk_obs")[tickers]
        .sort_index()
        .ffill()
    )
    if not store.rolling:
        sector_pivot = sector_pivot.bfill()
        stock_pivot = stock_pivot.bfill()
    sector_pivot = sector_pivot.fillna(0.0)
    stock_pivot = stock_pivot.fillna(0.0)
    sector_values = sector_pivot.to_numpy(dtype=np.float64)
    stock_values = stock_pivot.to_numpy(dtype=np.float64)

    cache_path = store.live_dir / f"graph_cache_w{w_size}_h{horizon}.npz"
    sector_spillover, a_raw_seq, theta_next, a_stock_next = _load_or_update_spillover_cache(
        cache_path=cache_path,
        all_dates=all_dates,
        tickers=tickers,
        sector_names=sector_names,
        sec_idx=sec_idx,
        sector_values=sector_values,
        stock_values=stock_values,
        offset=offset,
        w_size=w_size,
        horizon=horizon,
    )

    if store.rolling:
        # The graph for t may only use availability known by close t-1.
        known = ~market_df.pivot(index="trading_date", columns="ticker", values="is_imputed")[tickers].to_numpy(bool)
        enabled = known[offset-1:-1]
        enabled_next = known[-1].copy()
        if universe is not None:
            enabled_next &= np.array([universe["members"][tk]["status"] == "ACTIVE" for tk in tickers])
        a_raw_seq = np.where(enabled[:, :, None] & enabled[:, None, :], a_raw_seq, 0.0)
        a_stock_next = np.where(enabled_next[:, None] & enabled_next[None, :], a_stock_next, 0.0)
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

    if store.rolling:
        a_model_hist = isolate_nodes(a_model_hist, enabled)
        a_contagion_hist = isolate_nodes(a_contagion_hist, enabled)
        a_model_next = isolate_nodes(a_model_next, enabled_next)
        a_contagion_next = isolate_nodes(a_contagion_next, enabled_next)

    # Kênh tin tức theo mốc cắt trước ATO (premarket_cutoff, mặc định 08:50 ICT)
    plugin = get_sentiment_plugin()
    news = store.load_news()
    if plugin.is_phobert and not news.empty:
        missing = news.reindex(columns=SCORE_COLUMNS).isna().any(axis=1)
        if missing.any():
            updated = plugin.annotate_news_frame(news.loc[missing])
            news = pd.concat([news.loc[~missing], updated]).sort_index()
            try:
                atomic_write_parquet(news, store.news_path)
            except Exception:
                pass

    panel_dates = all_dates + [next_date]
    # Reconstruct only information available at issue time. Never move old backfills
    # into the current news bucket merely because they were downloaded today.
    if latest_issue and latest_issue[0] == next_date and "ingested_at" in news:
        seen = pd.to_datetime(news["ingested_at"], format="mixed", utc=True, errors="coerce")
        news = news.loc[seen <= pd.Timestamp(latest_issue[1])]
    news_aligned = annotate_forecast_dates(
        news,
        panel_dates,
        cutoff_hm=store.config.premarket_cutoff,
        enforce_ingested=False,
    )
    if not news_aligned.empty:
        if "ingested_at" in news_aligned:
            h, m = store.config.premarket_cutoff
            cutoff = pd.Timestamp(next_date, tz=ICT).replace(hour=h, minute=m)
            target = news_aligned["forecast_date"] == next_date
            seen = pd.to_datetime(news_aligned.loc[target, "ingested_at"], format="mixed", utc=True, errors="coerce")
            news_aligned.loc[seen.index[~(seen < cutoff)], "forecast_date"] = None
        news_for_panel = news_aligned.dropna(subset=["forecast_date"]).copy()
        news_for_panel["trading_date"] = news_for_panel["forecast_date"]
    else:
        news_for_panel = news_aligned

    daily = plugin.build_daily_panel(news_for_panel, panel_dates, tickers, sectors)
    # Mỗi ngày mục tiêu D (bao gồm next_date ở phần tử cuối) dùng đúng bucket tin trước ATO 08:50 ngày D.
    aligned = {
        k: daily[k][offset:]
        for k in ("sentiment", "news_count", "news_shock", "dispersion")
    }
    fresh_news_mask_hist = (aligned["news_count"][:-1] > 0).astype(bool)
    fresh_news_mask_next = (aligned["news_count"][-1] > 0).astype(bool)

    extra = {}
    if plugin.is_phobert:
        features = news_features(aligned)
        extra = {"news_features": features[:-1], "news_next": features[-1]}

    return {
        **extra,
        "universe": universe,
        "aligned_news": news_aligned,
        "sent_panel": aligned,
        "fresh_news_mask_hist": fresh_news_mask_hist,
        "fresh_news_mask_next": fresh_news_mask_next,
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
        "exchanges": exchanges,
        "price_limits": price_limits,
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

    universe = panel.get("universe")
    if universe and chosen_date == next_date:
        positions = [i for i, tk in enumerate(tickers) if tk in universe["active"]]
        tickers = [tickers[i] for i in positions]
        sectors = [sectors[i] for i in positions]
        stock_adj = stock_adj[np.ix_(positions, positions)]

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
                g.add_edge(tickers[j], tickers[i], weight=w)

    try:
        pagerank = nx.pagerank(g.reverse(copy=True), weight="weight") if g.number_of_edges() > 0 else {
            tk: 1.0 / len(tickers) for tk in tickers
        }
    except Exception:
        pagerank = {tk: 1.0 / len(tickers) for tk in tickers}

    out_strength = off_stock.sum(axis=0)
    in_strength = off_stock.sum(axis=1)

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
