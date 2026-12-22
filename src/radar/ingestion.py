"""Thu thập dữ liệu mới tăng dần (Incremental Daily Ingestion) & Data Quality Gate tự động.

Giải quyết trọn vẹn 4 bài toán thực tế khi công nghiệp hóa dữ liệu chứng khoán Việt Nam:
1. Phát hiện giá điều chỉnh hồi tố (cổ tức / chia tách) qua cửa sổ chồng lấn 10 phiên -> tự động
   tải lại lịch sử mã bị điều chỉnh để tránh nhảy vọt biến động giả tạo.
2. Tự động đối chiếu nến OHLC bất nhất với nguồn dự phòng (DNSE) hoặc cách ly (quarantine) an toàn
   kèm ghi nhận Audit Log thay vì làm sập toàn bộ pipeline.
3. Lịch giao dịch động theo VNINDEX + nhận diện cổ phiếu tạm ngừng giao dịch / chuyển sàn.
4. Quét tin tức tăng dần (dừng ngay khi gặp bài đã lưu), lưu đồng thời `published_at` & `ingested_at`
   và áp dụng mốc cắt chống look-ahead trước phiên mở cửa.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from time import sleep
from typing import Callable

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.data_collection.align_and_eda import align_to_trading_day, parse_published_time
from src.data_collection.reconcile import invalid_ohlc

from .calendar import is_trading_day, next_business_date
from .plugins import SCORE_COLUMNS, get_sentiment_plugin, normalize_vi_text
from .storage import LiveRadarStore, atomic_write_parquet

ICT = timezone(timedelta(hours=7))
VIETCAP_HISTORY_URL = "https://trading.vietcap.com.vn/api/chart/OHLCChart/gap-chart"
DNSE_HISTORY_URL = "https://services.entrade.com.vn/chart-api/v2/ohlcs/stock"


def _build_http_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "Origin": "https://trading.vietcap.com.vn",
            "Referer": "https://trading.vietcap.com.vn/",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) RiskContagionRadar/1.0",
        }
    )
    retry = Retry(
        total=3,
        backoff_factor=0.8,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def compute_garman_klass_series(df: pd.DataFrame) -> pd.DataFrame:
    """Tính lại log_return và biến động Garman-Klass chuẩn xác trên chuỗi giá đã sắp xếp của 1 mã."""
    out = df.sort_values("trading_date").reset_index(drop=True).copy()
    out["log_return"] = np.log(out["close"] / out["close"].shift(1)).fillna(0.0)
    hl_log = np.log(out["high"] / out["low"])
    co_log = np.log(out["close"] / out["open"])
    gk_var = 0.5 * (hl_log ** 2) - (2.0 * np.log(2.0) - 1.0) * (co_log ** 2)
    out["sigma_gk"] = np.sqrt(np.maximum(gk_var, 0.0))
    out.loc[out["is_imputed"].astype(bool), "sigma_gk"] = 0.0
    out["is_resumption"] = out["is_imputed"].astype(bool).shift(fill_value=False) & (
        ~out["is_imputed"].astype(bool)
    )
    return out


def detect_corporate_action_restatement(
    existing_ticker_df: pd.DataFrame,
    fetched_ticker_df: pd.DataFrame,
    overlap_days: int = 10,
    rel_tol: float = 0.005,
) -> tuple[bool, float]:
    """Kiểm tra xem giá đóng cửa quá khứ có bị nhà cung cấp điều chỉnh hồi tố (cổ tức/chia tách) không."""
    if existing_ticker_df.empty or fetched_ticker_df.empty:
        return False, 0.0
    recent_existing = (
        existing_ticker_df[~existing_ticker_df["is_imputed"].astype(bool)]
        .tail(overlap_days)
        .set_index("trading_date")["close"]
    )
    fetched_series = fetched_ticker_df.set_index("trading_date")["close"]
    common = recent_existing.index.intersection(fetched_series.index)
    if len(common) == 0:
        return False, 0.0
    old_vals = recent_existing.loc[common].to_numpy(dtype=np.float64)
    new_vals = fetched_series.loc[common].to_numpy(dtype=np.float64)
    rel_diff = np.abs(new_vals - old_vals) / np.maximum(old_vals, 1e-8)
    max_diff = float(np.max(rel_diff))
    return max_diff > rel_tol, max_diff


def fetch_vietcap_ohlcv(
    ticker: str,
    count_back: int = 40,
    to_dt: datetime | None = None,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Tải nến ngày OHLCV từ Vietcap API."""
    sess = session or _build_http_session()
    end_ts = int((to_dt or datetime.now(ICT)).timestamp())
    resp = sess.post(
        VIETCAP_HISTORY_URL,
        json={"timeFrame": "ONE_DAY", "symbols": [ticker], "countBack": int(count_back), "to": end_ts},
        timeout=20,
    )
    resp.raise_for_status()
    payload = resp.json()
    if not payload:
        return pd.DataFrame(columns=["trading_date", "open", "high", "low", "close", "volume"])
    item = payload[0]
    frame = pd.DataFrame(
        {
            col: item.get(key, [])
            for key, col in zip("tohlcv", ["time", "open", "high", "low", "close", "volume"])
        }
    )
    if frame.empty:
        return pd.DataFrame(columns=["trading_date", "open", "high", "low", "close", "volume"])
    frame["trading_date"] = (
        pd.to_datetime(frame["time"].astype(int), unit="s", utc=True)
        .dt.tz_convert("Asia/Ho_Chi_Minh")
        .dt.strftime("%Y-%m-%d")
    )
    frame = frame[["trading_date", "open", "high", "low", "close", "volume"]].drop_duplicates(
        subset=["trading_date"], keep="last"
    )
    for c in ("open", "high", "low", "close", "volume"):
        frame[c] = pd.to_numeric(frame[c], errors="coerce")
    return frame.dropna().sort_values("trading_date").reset_index(drop=True)


def fetch_dnse_fallback_bar(
    ticker: str,
    trading_date: str,
    session: requests.Session | None = None,
) -> dict | None:
    """Truy vấn nguồn đối chứng DNSE khi nến Vietcap có biên OHLC bất nhất."""
    sess = session or _build_http_session()
    dt_start = int(pd.Timestamp(f"{trading_date} 00:00:00", tz="Asia/Ho_Chi_Minh").timestamp())
    dt_end = int(pd.Timestamp(f"{trading_date} 23:59:59", tz="Asia/Ho_Chi_Minh").timestamp())
    try:
        resp = sess.get(
            DNSE_HISTORY_URL,
            params={"symbol": ticker, "resolution": "1D", "from": dt_start, "to": dt_end},
            timeout=15,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        times = data.get("t", [])
        if not times:
            return None
        for idx, ts in enumerate(times):
            d_str = (
                pd.to_datetime(int(ts), unit="s", utc=True)
                .tz_convert("Asia/Ho_Chi_Minh")
                .strftime("%Y-%m-%d")
            )
            if d_str == trading_date:
                return {
                    "open": float(data["o"][idx]),
                    "high": float(data["h"][idx]),
                    "low": float(data["l"][idx]),
                    "close": float(data["c"][idx]),
                    "volume": float(data["v"][idx]),
                }
    except Exception:
        return None
    return None


def reconcile_or_quarantine_bar(
    bar: dict,
    prev_close: float,
    secondary_fetcher: Callable[[str, str], dict | None] | None = None,
) -> tuple[dict, str | None, dict]:
    """Kiểm tra chất lượng nến ngày mới: hợp lệ -> giữ nguyên; lỗi OHLC -> đối chiếu DNSE; bất khả kháng -> cách ly."""
    ticker = bar["ticker"]
    t_date = bar["trading_date"]
    o, h, l, c, v = float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"]), float(bar["volume"])
    is_bad = (
        not np.isfinite([o, h, l, c, v]).all()
        or min(o, h, l, c) <= 0
        or v < 0
        or h < max(o, c)
        or l > min(o, c)
    )
    if not is_bad:
        return bar, None, {}

    ref = secondary_fetcher(ticker, t_date) if secondary_fetcher else None
    if ref is not None:
        ro, rh, rl, rc = ref["open"], ref["high"], ref["low"], ref["close"]
        ref_valid = min(ro, rh, rl, rc) > 0 and rh >= max(ro, rc) and rl <= min(ro, rc)
        if ref_valid and c > 0:
            scale = c / rc
            rev_o = round(ro * scale, 2)
            rev_h = round(rh * scale, 2)
            rev_l = round(rl * scale, 2)
            if rev_h >= max(rev_o, c) and rev_l <= min(rev_o, c):
                fixed = {
                    **bar,
                    "open": rev_o,
                    "high": rev_h,
                    "low": rev_l,
                    "close": c,
                    "data_source": "vietcap+dnse_auto",
                }
                return fixed, "AUTO_RECONCILED_OHLC", {"raw": bar, "dnse_ref": ref, "revised": fixed}

    quarantined = {
        **bar,
        "open": prev_close,
        "high": prev_close,
        "low": prev_close,
        "close": prev_close,
        "volume": 0.0,
        "is_imputed": True,
        "data_source": "quarantined_ohlc",
    }
    return quarantined, "QUARANTINED_BAD_OHLC", {"raw": bar, "fallback_prev_close": prev_close}


def compute_dynamic_count_back(
    last_date_iso: str,
    now_dt: datetime | None = None,
    min_bars: int = 35,
    overlap_bars: int = 15,
) -> int:
    """
    Tính động số phiên `count_back` cần kéo dựa trên khoảng trống từ `last_date_iso` tới hiện tại:
    - Nghỉ 1-3 ngày -> chỉ kéo `min_bars` (35 phiên, đủ cửa sổ chồng lấn 15 phiên để kiểm tra cổ tức/chia tách).
    - Tắt máy nhiều tuần / nhiều tháng -> tự động nới rộng `count_back` lấp đầy toàn bộ khoảng trống
      [last_date_iso + 1 ngày -> hôm nay] mà không bị đứt quãng chuỗi thời gian.
    """
    ref_date = (now_dt or datetime.now(ICT)).date()
    last_d = pd.Timestamp(last_date_iso).date()
    gap_calendar_days = max((ref_date - last_d).days, 0)
    estimated_sessions = int(np.ceil(gap_calendar_days * 0.75)) + overlap_bars
    return int(np.clip(max(min_bars, estimated_sessions), min_bars, 2000))


def sync_market_data_incremental(
    store: LiveRadarStore,
    count_back: int | None = None,
    custom_fetcher: Callable[[str, int], pd.DataFrame] | None = None,
    secondary_fetcher: Callable[[str, str], dict | None] | None = None,
) -> dict:
    """Đồng bộ OHLCV mới nhất cho VNINDEX + 30 mã với cửa sổ lấp khoảng trống tự động (Watermark Backfill)."""
    if not store.is_bootstrapped():
        store.bootstrap_from_research()

    existing_ohlcv = store.load_ohlcv()
    existing_vni = store.load_vnindex()
    tickers_meta = store.load_tickers()

    last_date = str(existing_vni["trading_date"].max())
    eff_count_back = int(count_back) if count_back is not None else compute_dynamic_count_back(last_date)
    session = _build_http_session() if custom_fetcher is None else None
    fetch_fn = custom_fetcher or (lambda tk, cb: fetch_vietcap_ohlcv(tk, count_back=cb, session=session))
    sec_fn = secondary_fetcher or (
        (lambda tk, d: fetch_dnse_fallback_bar(tk, d, session=session)) if session is not None else None
    )

    vni_fetched = fetch_fn("VNINDEX", eff_count_back)
    vni_fetched = vni_fetched[
        pd.to_datetime(vni_fetched["trading_date"]).dt.date.map(is_trading_day)
    ].sort_values("trading_date")
    new_dates = sorted(d for d in vni_fetched["trading_date"].tolist() if d > last_date)

    if not new_dates:
        store.log_audit(
            category="DAILY_MARKET_SYNC",
            severity="INFO",
            trading_date=last_date,
            message=f"Không có phiên giao dịch mới sau {last_date} (ngày nghỉ hoặc chưa đóng cửa).",
        )
        return {
            "status": "up_to_date",
            "last_trading_date": last_date,
            "new_sessions": 0,
            "restated_tickers": [],
            "reconciled_bars": 0,
            "quarantined_bars": 0,
        }

    # Cập nhật VNINDEX
    vni_new = vni_fetched[vni_fetched["trading_date"].isin(new_dates)].copy()
    vni_new["ticker"] = "VNINDEX"
    vni_new["sector"] = "Market Index"
    vni_new["is_imputed"] = False
    vni_new["is_resumption"] = False
    vni_new["data_source"] = "vietcap_live"
    vni_new["icbCode2"] = pd.NA
    vni_combined = compute_garman_klass_series(
        pd.concat([existing_vni, vni_new], ignore_index=True).drop_duplicates(
            subset=["trading_date"], keep="last"
        )
    )

    updated_groups: list[pd.DataFrame] = []
    restated_tickers: list[str] = []
    reconciled_count = 0
    quarantined_count = 0
    suspended_count = 0

    for meta in tickers_meta.to_dict(orient="records"):
        tk = str(meta["ticker"])
        sector = str(meta["sector"])
        icb_code = str(meta.get("icbCode2", ""))
        cur_tk_df = existing_ohlcv[existing_ohlcv["ticker"] == tk].sort_values("trading_date").copy()

        fetched_tk = fetch_fn(tk, eff_count_back)
        if session is not None and custom_fetcher is None:
            sleep(0.12)

        restated, max_rel_diff = detect_corporate_action_restatement(cur_tk_df, fetched_tk)
        if restated:
            restated_tickers.append(tk)
            full_fetched = fetch_fn(tk, max(len(cur_tk_df) + len(new_dates) + 30, 1800))
            full_map = full_fetched.set_index("trading_date")
            all_target_dates = sorted(set(cur_tk_df["trading_date"]).union(new_dates))
            rebuilt_rows = []
            prev_c = float(cur_tk_df["close"].iloc[0])
            for d_str in all_target_dates:
                if d_str in full_map.index:
                    r = full_map.loc[d_str]
                    prev_c = float(r["close"])
                    rebuilt_rows.append(
                        {
                            "trading_date": d_str,
                            "ticker": tk,
                            "sector": sector,
                            "open": float(r["open"]),
                            "high": float(r["high"]),
                            "low": float(r["low"]),
                            "close": prev_c,
                            "volume": float(r["volume"]),
                            "is_imputed": False,
                            "is_resumption": False,
                            "data_source": "vietcap_restated",
                            "icbCode2": icb_code,
                        }
                    )
                else:
                    rebuilt_rows.append(
                        {
                            "trading_date": d_str,
                            "ticker": tk,
                            "sector": sector,
                            "open": prev_c,
                            "high": prev_c,
                            "low": prev_c,
                            "close": prev_c,
                            "volume": 0.0,
                            "is_imputed": True,
                            "is_resumption": False,
                            "data_source": "suspended_carry",
                            "icbCode2": icb_code,
                        }
                    )
            tk_final = compute_garman_klass_series(pd.DataFrame(rebuilt_rows))
            updated_groups.append(tk_final)
            store.log_audit(
                category="CORPORATE_ACTION_REFRESH",
                severity="WARNING",
                ticker=tk,
                trading_date=new_dates[-1],
                message=f"Phát hiện điều chỉnh giá hồi tố ({max_rel_diff*100:.2f}%) ở {tk} -> tự động đồng bộ lại toàn chuỗi.",
                details={"max_rel_diff": round(max_rel_diff, 6)},
            )
            continue

        fetched_by_date = fetched_tk.set_index("trading_date")
        prev_close = float(cur_tk_df["close"].iloc[-1])
        appended_rows = []
        for d_str in new_dates:
            if d_str not in fetched_by_date.index:
                suspended_count += 1
                appended_rows.append(
                    {
                        "trading_date": d_str,
                        "ticker": tk,
                        "sector": sector,
                        "open": prev_close,
                        "high": prev_close,
                        "low": prev_close,
                        "close": prev_close,
                        "volume": 0.0,
                        "is_imputed": True,
                        "is_resumption": False,
                        "data_source": "suspended_carry",
                        "icbCode2": icb_code,
                    }
                )
                store.log_audit(
                    category="SUSPENDED_OR_MISSING_SESSION",
                    severity="WARNING",
                    ticker=tk,
                    trading_date=d_str,
                    message=f"Mã {tk} không có khớp lệnh trong phiên {d_str} -> giữ trục thời gian với observed=False.",
                )
                continue

            r = fetched_by_date.loc[d_str]
            candidate_bar = {
                "trading_date": d_str,
                "ticker": tk,
                "sector": sector,
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["volume"]),
                "is_imputed": False,
                "is_resumption": False,
                "data_source": "vietcap_live",
                "icbCode2": icb_code,
            }
            checked_bar, event_type, event_details = reconcile_or_quarantine_bar(
                candidate_bar, prev_close=prev_close, secondary_fetcher=sec_fn
            )
            if event_type == "AUTO_RECONCILED_OHLC":
                reconciled_count += 1
                store.log_audit(
                    category=event_type,
                    severity="INFO",
                    ticker=tk,
                    trading_date=d_str,
                    message=f"Tự động hiệu chỉnh biên OHLC của {tk} phiên {d_str} qua DNSE.",
                    details=event_details,
                )
            elif event_type == "QUARANTINED_BAD_OHLC":
                quarantined_count += 1
                store.log_audit(
                    category=event_type,
                    severity="ERROR",
                    ticker=tk,
                    trading_date=d_str,
                    message=f"Cách ly nến lỗi chưa xác minh của {tk} phiên {d_str} để bảo vệ mô hình.",
                    details=event_details,
                )
            prev_close = float(checked_bar["close"])
            appended_rows.append(checked_bar)

        combined_tk = pd.concat([cur_tk_df, pd.DataFrame(appended_rows)], ignore_index=True)
        combined_tk = compute_garman_klass_series(combined_tk)
        updated_groups.append(combined_tk)

    cols_order = list(existing_ohlcv.columns)
    all_ohlcv = pd.concat(updated_groups, ignore_index=True)[cols_order].sort_values(
        ["ticker", "trading_date"]
    ).reset_index(drop=True)
    if invalid_ohlc(all_ohlcv[~all_ohlcv["is_imputed"].astype(bool)]).any():
        raise RuntimeError("Data Quality Gate chặn ghi: phát hiện nến OHLC bất nhất lọt qua bước kiểm định.")

    atomic_write_parquet(all_ohlcv, store.ohlcv_path)
    atomic_write_parquet(vni_combined[cols_order], store.vnindex_path)

    summary = {
        "status": "updated",
        "previous_last_date": last_date,
        "last_trading_date": new_dates[-1],
        "new_sessions": len(new_dates),
        "new_dates": new_dates,
        "restated_tickers": restated_tickers,
        "reconciled_bars": reconciled_count,
        "quarantined_bars": quarantined_count,
        "suspended_bars": suspended_count,
    }
    store.log_audit(
        category="DAILY_MARKET_SYNC",
        severity="INFO",
        trading_date=new_dates[-1],
        message=f"Cập nhật thành công {len(new_dates)} phiên mới (đến {new_dates[-1]}).",
        details=summary,
    )
    return summary


def _scrape_tcbs_incremental(ticker: str, known_urls: set[str], max_pages: int = 2) -> list[dict]:
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
    records = []
    now_iso = datetime.now(ICT).strftime("%Y-%m-%dT%H:%M:%S+07:00")
    for page in range(max_pages):
        url = f"https://apipubaws.tcbs.com.vn/tcanalysis/v1/ticker/{ticker}/activity-news?page={page}&size=50"
        try:
            resp = requests.get(url, headers=headers, timeout=12)
            if resp.status_code != 200:
                break
            items = resp.json().get("listActivityNews", [])
            if not items:
                break
            hit_existing = False
            for item in items:
                art_url = item.get("url", "") or f"tcbs_{ticker}_{item.get('id', '')}"
                if art_url in known_urls:
                    hit_existing = True
                    continue
                title = normalize_vi_text(item.get("title", ""))
                if len(title) < 15:
                    continue
                records.append(
                    {
                        "ticker": ticker,
                        "source": item.get("source", "TCBS"),
                        "title": title,
                        "sapo": normalize_vi_text(item.get("shortContent", "") or ""),
                        "published_at": str(item.get("publishDate", "")),
                        "ingested_at": now_iso,
                        "url": art_url,
                    }
                )
            if hit_existing:
                break
        except Exception:
            break
    return records


def _scrape_cafef_incremental(ticker: str, known_urls: set[str], max_pages: int = 2) -> list[dict]:
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        return []
    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://cafef.vn/"}
    records = []
    now_iso = datetime.now(ICT).strftime("%Y-%m-%dT%H:%M:%S+07:00")
    for page in range(1, max_pages + 1):
        url = (
            f"https://cafef.vn/du-lieu/Ajax/Events_RelatedNews_New.aspx"
            f"?symbol={ticker}&floorID=0&configID=0&PageIndex={page}&PageSize=30&Type=2"
        )
        try:
            resp = requests.get(url, headers=headers, timeout=12)
            if resp.status_code != 200 or not resp.text.strip():
                break
            soup = BeautifulSoup(resp.text, "html.parser")
            li_tags = soup.select("li")
            if not li_tags:
                break
            hit_existing = False
            for li in li_tags:
                a_tag = li.select_one("a")
                if not a_tag:
                    continue
                link = a_tag.get("href", "")
                if link.startswith("/"):
                    link = "https://cafef.vn" + link
                if link in known_urls:
                    hit_existing = True
                    continue
                title = normalize_vi_text(a_tag.get_text(strip=True))
                if len(title) < 15:
                    continue
                time_tag = li.select_one("span.timeTitle") or li.select_one("span")
                records.append(
                    {
                        "ticker": ticker,
                        "source": "CafeF",
                        "title": title,
                        "sapo": "",
                        "published_at": time_tag.get_text(strip=True) if time_tag else "",
                        "ingested_at": now_iso,
                        "url": link,
                    }
                )
            if hit_existing:
                break
        except Exception:
            break
    return records


def sync_news_incremental(
    store: LiveRadarStore,
    max_pages_per_ticker: int | None = None,
    custom_scraper: Callable[[str, set[str]], list[dict]] | None = None,
) -> dict:
    """Quét tin tức mới tăng dần theo Watermark URL/ngày (tự nới số trang nếu máy tắt lâu ngày)."""
    if not store.is_bootstrapped():
        store.bootstrap_from_research()

    existing_news = store.load_news()
    vni_df = store.load_vnindex()
    tickers_df = store.load_tickers()

    if max_pages_per_ticker is None:
        last_news_d = (
            str(existing_news["trading_date"].max())
            if (not existing_news.empty and "trading_date" in existing_news.columns)
            else str(vni_df["trading_date"].max())
        )
        gap_days = max((datetime.now(ICT).date() - pd.Timestamp(last_news_d).date()).days, 0)
        eff_pages = int(np.clip((gap_days // 20) + 1, 1, 12))
    else:
        eff_pages = max(int(max_pages_per_ticker), 1)

    known_by_ticker = {tk: set(group.url.dropna()) for tk, group in existing_news.groupby("ticker")}
    sector_map = dict(zip(tickers_df["ticker"].str.upper(), tickers_df["sector"]))

    collected: list[dict] = []
    for tk in tickers_df["ticker"].str.upper().tolist():
        known_urls = known_by_ticker.get(tk, set())
        if custom_scraper is not None:
            collected.extend(custom_scraper(tk, known_urls))
        else:
            collected.extend(_scrape_tcbs_incremental(tk, known_urls, max_pages=eff_pages))
            collected.extend(_scrape_cafef_incremental(tk, known_urls, max_pages=eff_pages))
            sleep(0.08)

    if not collected:
        store.log_audit(
            category="DAILY_NEWS_SYNC",
            severity="INFO",
            message="Không phát hiện bài báo mới ngoài danh mục đã lưu.",
        )
        return {"status": "up_to_date", "new_articles": 0, "total_articles": len(existing_news)}

    new_df = pd.DataFrame(collected)
    new_df["ticker"] = new_df["ticker"].str.upper()
    new_df = new_df.drop_duplicates(subset=["ticker", "url"]).drop_duplicates(subset=["ticker", "title"])
    known = pd.MultiIndex.from_frame(existing_news[["ticker", "url"]])
    new_df = new_df[~pd.MultiIndex.from_frame(new_df[["ticker", "url"]]).isin(known)].copy()
    if new_df.empty:
        return {"status": "up_to_date", "new_articles": 0, "total_articles": len(existing_news)}

    new_df["published_dt"] = new_df["published_at"].apply(parse_published_time)
    fallback_dt = pd.Timestamp(datetime.now(ICT).replace(tzinfo=None))
    new_df["published_dt"] = new_df["published_dt"].fillna(fallback_dt)
    # Cả khi kho giá chậm nhiều phiên, tin sau giờ đóng cửa vẫn cần một phiên kế tiếp.
    ext_dates = list(pd.to_datetime(vni_df["trading_date"]).dt.normalize().sort_values().unique())
    latest_news = new_df["published_dt"].max().normalize()
    while ext_dates[-1] <= latest_news:
        ext_dates.append(pd.Timestamp(next_business_date(ext_dates[-1].date().isoformat())))
    ext_set = set(ext_dates)
    new_df["trading_date_dt"] = new_df["published_dt"].apply(
        lambda dt: align_to_trading_day(dt, ext_dates, ext_set)
    )
    new_df = new_df.dropna(subset=["trading_date_dt"]).copy()
    new_df["trading_date"] = new_df["trading_date_dt"].dt.strftime("%Y-%m-%d")
    new_df["sector"] = new_df["ticker"].map(sector_map)

    plugin = get_sentiment_plugin()
    new_df = plugin.annotate_news_frame(new_df)
    keep_cols = [
        "ticker", "sector", "source", "title", "sapo", "url",
        "published_at", "ingested_at", "trading_date", "aspect", "sentiment_score",
    ]
    if plugin.is_phobert:
        keep_cols.extend(SCORE_COLUMNS)
    new_df = new_df[keep_cols]
    merged = (
        pd.concat([existing_news, new_df], ignore_index=True)
        .drop_duplicates(subset=["ticker", "url"])
        .drop_duplicates(subset=["ticker", "title"])
        .reset_index(drop=True)
    )
    atomic_write_parquet(merged, store.news_path)

    added = len(merged) - len(existing_news)
    store.log_audit(
        category="DAILY_NEWS_SYNC",
        severity="INFO",
        message=f"Thu thập và phân loại cảm xúc thêm {added} bài báo mới (tổng {len(merged)} bài).",
        details={"new_articles": added, "sentiment_provider": plugin.plugin_name},
    )
    return {"status": "updated", "new_articles": added, "total_articles": len(merged)}
