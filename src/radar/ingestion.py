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
import logging
from time import sleep
from typing import Callable

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.data_collection.align_and_eda import align_to_trading_day
from src.data_collection.reconcile import invalid_ohlc

from .calendar import is_trading_day, next_business_date
from .news_alignment import align_to_forecast_session, extend_calendar, parse_published_ict
from .plugins import SCORE_COLUMNS, get_sentiment_plugin, normalize_vi_text
from .storage import LiveRadarStore, atomic_write_parquet
from .rolling import overrides

ICT = timezone(timedelta(hours=7))
VIETCAP_HISTORY_URL = "https://trading.vietcap.com.vn/api/chart/OHLCChart/gap-chart"
DNSE_HISTORY_URL = "https://services.entrade.com.vn/chart-api/v2/ohlcs/stock"
DNSE_INDEX_URL = "https://services.entrade.com.vn/chart-api/v2/ohlcs/index"
OHLC = ["open", "high", "low", "close"]
LOGGER = logging.getLogger(__name__)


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


def _daily_frame(item: dict, ticker: str, end_ts: int, provider: str) -> pd.DataFrame:
    """Decode parallel arrays. Never interpret an API error as a suspended stock."""
    if not isinstance(item, dict) or item.get("symbol", ticker) != ticker:
        raise ValueError(f"{provider}: sai mã hoặc định dạng cho {ticker}")
    if any(not isinstance(item.get(k), list) or not item[k] for k in "tohlcv"):
        raise ValueError(f"{provider}: thiếu dữ liệu OHLCV cho {ticker}")
    frame = pd.DataFrame({col: item[key] for key, col in zip("tohlcv", ["time", *OHLC, "volume"])})
    ts = pd.to_numeric(frame.pop("time"), errors="raise")
    frame["trading_date"] = (
        pd.to_datetime(ts, unit="s", utc=True).dt.tz_convert(ICT).dt.strftime("%Y-%m-%d")
    )
    frame = frame.loc[ts <= end_ts, ["trading_date", *OHLC, "volume"]].copy()
    for col in [*OHLC, "volume"]:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    if frame.empty or not np.isfinite(frame[[*OHLC, "volume"]].to_numpy(dtype=float)).all():
        raise ValueError(f"{provider}: nến trống hoặc không hữu hạn cho {ticker}")
    if provider == "dnse" and ticker != "VNINDEX":
        # DNSE quotes equities in thousands of VND. Index candles are already in points.
        frame[OHLC] = (frame[OHLC].astype(float) * 1000).round(2)
    if provider == "dnse" or ticker == "VNINDEX":
        if (frame[OHLC] <= 0).any().any() or (frame.volume < 0).any() or invalid_ohlc(frame).any():
            raise ValueError(f"{provider}: nến không hợp lệ cho {ticker}")
    frame = frame.drop_duplicates("trading_date", keep="last").sort_values("trading_date")
    frame.attrs["provider"] = provider
    return frame.reset_index(drop=True)


def fetch_vietcap_ohlcv(
    ticker: str,
    count_back: int = 40,
    to_dt: datetime | None = None,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Prefer Vietcap, then obtain the same daily window from DNSE on provider failure."""
    sess = session or _build_http_session()
    ticker = ticker.strip().upper()
    count = int(count_back)
    if not ticker or count <= 0:
        raise ValueError("Cần mã chứng khoán và số phiên dương.")
    end = to_dt or datetime.now(ICT)
    if end.tzinfo is None:
        end = end.replace(tzinfo=ICT)
    end_ts = int(end.timestamp())
    try:
        resp = sess.post(
            VIETCAP_HISTORY_URL,
            json={"timeFrame": "ONE_DAY", "symbols": [ticker], "countBack": count, "to": end_ts},
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list) or len(payload) != 1:
            raise ValueError("Thiếu chuỗi nến Vietcap")
        return _daily_frame(payload[0], ticker, end_ts, "vietcap")
    except (requests.RequestException, ValueError, OverflowError) as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        reason = f"HTTP {status}" if status else type(exc).__name__
        LOGGER.warning("Vietcap %s, mã %s, countBack=%d, to=%d. Chuyển sang DNSE.",
                       reason, ticker, count, end_ts)

    try:
        resp = sess.get(
            DNSE_INDEX_URL if ticker == "VNINDEX" else DNSE_HISTORY_URL,
            params={"symbol": ticker, "resolution": "1D", "from": end_ts - (2 * count + 30) * 86400,
                    "to": end_ts},
            headers={"Origin": None, "Referer": None},
            timeout=20,
        )
        resp.raise_for_status()
        return _daily_frame(resp.json(), ticker, end_ts, "dnse").tail(count).reset_index(drop=True)
    except (requests.RequestException, ValueError, OverflowError) as exc:
        raise RuntimeError(
            f"Không tải được {ticker} (countBack={count}). Vietcap {reason}, DNSE: {exc}"
        ) from exc


def fetch_dnse_fallback_bar(
    ticker: str,
    trading_date: str,
    session: requests.Session | None = None,
) -> dict | None:
    """Truy vấn nguồn đối chứng DNSE khi nến Vietcap có biên OHLC bất nhất (đơn vị quy về VND cho cổ phiếu)."""
    sess = session or _build_http_session()
    dt_start = int(pd.Timestamp(f"{trading_date} 00:00:00", tz="Asia/Ho_Chi_Minh").timestamp())
    dt_end = int(pd.Timestamp(f"{trading_date} 23:59:59", tz="Asia/Ho_Chi_Minh").timestamp())
    url = DNSE_INDEX_URL if ticker.upper() == "VNINDEX" else DNSE_HISTORY_URL
    scale = 1.0 if ticker.upper() == "VNINDEX" else 1000.0
    try:
        resp = sess.get(
            url,
            params={"symbol": ticker, "resolution": "1D", "from": dt_start, "to": dt_end},
            headers={"Origin": None, "Referer": None},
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
                    "open": round(float(data["o"][idx]) * scale, 2),
                    "high": round(float(data["h"][idx]) * scale, 2),
                    "low": round(float(data["l"][idx]) * scale, 2),
                    "close": round(float(data["c"][idx]) * scale, 2),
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
        ro, rh, rl, rc = float(ref["open"]), float(ref["high"]), float(ref["low"]), float(ref["close"])
        ref_valid = (
            np.isfinite([ro, rh, rl, rc]).all()
            and min(ro, rh, rl, rc) > 0
            and rh >= max(ro, rc)
            and rl <= min(ro, rc)
        )
        if ref_valid:
            # Nếu close từ nguồn chính lỗi nặng (<=0 hoặc nhảy lệch >50% so với phiên trước) trong khi DNSE hợp lý -> dùng trực tiếp DNSE.
            close_corrupt = (c <= 0) or (prev_close > 0 and abs(c / prev_close - 1.0) > 0.50)
            dnse_reasonable = (prev_close <= 0) or (abs(rc / prev_close - 1.0) <= 0.25)
            if close_corrupt and dnse_reasonable:
                fixed = {
                    **bar,
                    "open": round(ro, 2),
                    "high": round(rh, 2),
                    "low": round(rl, 2),
                    "close": round(rc, 2),
                    "volume": float(ref.get("volume", v)) if float(ref.get("volume", v)) >= 0 else max(v, 0.0),
                    "data_source": "dnse_reconciled",
                }
                return fixed, "AUTO_RECONCILED_OHLC", {"raw": bar, "dnse_ref": ref, "revised": fixed}
            if c > 0 and not close_corrupt:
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
    allow_reverify_last: bool = False,
) -> dict:
    """Đồng bộ giá VNINDEX và các mã của phiên bản đang dùng."""
    if not store.is_bootstrapped():
        store.bootstrap_from_research()

    existing_ohlcv = store.load_ohlcv()
    existing_vni = store.load_vnindex()
    tickers_meta = store.load_tickers()
    rolling = store.rolling is True
    if rolling and (store.config.registry_dir / "champion" / "checkpoint.pt").exists():
        from .universe_version import verify_pair
        verify_pair(store)

    last_date = str(existing_vni["trading_date"].max())
    eff_count_back = int(count_back) if count_back is not None else compute_dynamic_count_back(last_date)
    session = _build_http_session() if custom_fetcher is None else None
    fetch_fn = custom_fetcher or (lambda tk, cb: fetch_vietcap_ohlcv(tk, count_back=cb, session=session))
    sec_fn = secondary_fetcher or (
        (lambda tk, d: fetch_dnse_fallback_bar(tk, d, session=session)) if session is not None else None
    )

    fallback_symbols = set()

    def fetch_history(ticker, count):
        frame = fetch_fn(ticker, count)
        if frame.attrs.get("provider") == "dnse":
            fallback_symbols.add(ticker)
            store.log_audit(category="MARKET_PROVIDER_FALLBACK", severity="WARNING", ticker=ticker,
                            message=f"Dùng DNSE thay Vietcap cho {ticker}.",
                            details={"count_back": count})
        return frame

    vni_fetched = fetch_history("VNINDEX", eff_count_back)
    index_provider = vni_fetched.attrs.get("provider", "vietcap")
    if index_provider == "dnse" and last_date not in set(vni_fetched["trading_date"]):
        raise RuntimeError(f"DNSE thiếu phiên VNINDEX đối chiếu {last_date}. Giữ nguyên kho giá.")
    vni_fetched = vni_fetched[
        pd.to_datetime(vni_fetched["trading_date"]).dt.date.map(is_trading_day)
    ].sort_values("trading_date")
    # Chờ sau 15:30 ICT để đảm bảo dữ liệu chốt phiên EOD (gồm khớp thỏa thuận) đã ổn định.
    if custom_fetcher is None:
        now = datetime.now(ICT)
        cutoff = now.date() if (now.hour, now.minute) >= (15, 30) else now.date() - timedelta(days=1)
        vni_fetched = vni_fetched[pd.to_datetime(vni_fetched["trading_date"]).dt.date <= cutoff]
    new_dates = sorted({d for d in vni_fetched["trading_date"] if d > last_date})
    previous = last_date
    for day in new_dates:
        expected = next_business_date(previous)
        if day != expected:
            raise RuntimeError(f"VNINDEX thiếu phiên {expected} trước {day}. Giữ nguyên kho giá.")
        previous = day
    reverify_dates = (
        [last_date]
        if (allow_reverify_last and not new_dates and last_date in set(vni_fetched["trading_date"]))
        else []
    )
    target_dates = new_dates or reverify_dates

    if not target_dates:
        store.log_audit(
            category="DAILY_MARKET_SYNC",
            severity="INFO",
            trading_date=last_date,
            message=f"Không có phiên giao dịch mới sau {last_date} (ngày nghỉ hoặc chưa đóng cửa).",
        )
        return {
            "status": "up_to_date",
            "fallback_symbols": sorted(fallback_symbols),
            "last_trading_date": last_date,
            "new_sessions": 0,
            "restated_tickers": [],
            "reconciled_bars": 0,
            "quarantined_bars": 0,
        }

    # Cập nhật VNINDEX
    vni_new = vni_fetched[vni_fetched["trading_date"].isin(target_dates)].copy()
    vni_new["ticker"] = "VNINDEX"
    vni_new["sector"] = "Market Index"
    vni_new["is_imputed"] = False
    vni_new["is_resumption"] = False
    vni_new["data_source"] = f"{index_provider}_live"
    vni_new["icbCode2"] = pd.NA
    vni_base = existing_vni[~existing_vni["trading_date"].isin(target_dates)]
    vni_combined = compute_garman_klass_series(
        pd.concat([vni_base, vni_new], ignore_index=True).drop_duplicates(
            subset=["trading_date"], keep="last"
        )
    )

    updated_groups: list[pd.DataFrame] = []
    restated_tickers: list[str] = []
    reconciled_count = 0
    quarantined_count = 0
    suspended_count = 0
    provider_gaps = []
    blocked = {}
    if rolling:
        for day in target_dates:
            states = overrides(store, day, set(tickers_meta.ticker))
            blocked[day] = {tk for tk, status in states.items() if status != "ACTIVE"}

    for meta in tickers_meta.to_dict(orient="records"):
        tk = str(meta["ticker"])
        sector = str(meta["sector"])
        icb_code = str(meta.get("icbCode2", ""))
        cur_tk_df = existing_ohlcv[existing_ohlcv["ticker"] == tk].sort_values("trading_date").copy()

        skip = rolling and all(tk in blocked[day] for day in target_dates)
        try:
            fetched_tk = cur_tk_df.iloc[:0] if skip else fetch_history(tk, eff_count_back)
        except RuntimeError:
            if not rolling:
                raise
            store.log_audit(category="MISSING_PROVIDER", ticker=tk, severity="WARNING",
                            message="Không tải được nến. Tạm loại khỏi dự báo, giữ trục mô hình.")
            fetched_tk = cur_tk_df.iloc[:0]
        provider = fetched_tk.attrs.get("provider", "vietcap")
        if provider == "dnse" and (fetched_tk["trading_date"].min() > last_date
                                   or (not rolling and fetched_tk["trading_date"].max() < target_dates[-1])):
            raise RuntimeError(f"DNSE thiếu dữ liệu {tk} để ghép với phiên {last_date}. Giữ nguyên kho giá.")
        if session is not None and custom_fetcher is None:
            sleep(0.12)

        restated, max_rel_diff = detect_corporate_action_restatement(cur_tk_df, fetched_tk)
        if restated:
            restated_tickers.append(tk)
            full_fetched = fetch_history(tk, max(len(cur_tk_df) + len(target_dates) + 30, 1800))
            full_provider = full_fetched.attrs.get("provider", "vietcap")
            full_map = full_fetched.set_index("trading_date")
            observed_dates = cur_tk_df.loc[~cur_tk_df["is_imputed"].astype(bool), "trading_date"]
            if not set(observed_dates).issubset(full_map.index) or target_dates[-1] not in full_map.index:
                raise RuntimeError(f"{full_provider.upper()} thiếu lịch sử đã quan sát của {tk}. Giữ nguyên kho giá.")
            all_target_dates = sorted(set(cur_tk_df["trading_date"]).union(target_dates))
            rebuilt_rows = []
            prev_c = float(cur_tk_df["close"].iloc[0])
            for d_str in all_target_dates:
                if d_str in full_map.index and tk not in blocked.get(d_str, ()):
                    r = full_map.loc[d_str]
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
                        "data_source": f"{full_provider}_restated",
                        "icbCode2": icb_code,
                    }
                    checked_bar, event_type, event_details = reconcile_or_quarantine_bar(
                        candidate_bar, prev_close=prev_c, secondary_fetcher=sec_fn
                    )
                    if event_type == "AUTO_RECONCILED_OHLC":
                        reconciled_count += 1
                    elif event_type == "QUARANTINED_BAD_OHLC":
                        quarantined_count += 1
                        store.log_audit(
                            category=event_type,
                            severity="WARNING",
                            ticker=tk,
                            trading_date=d_str,
                            message=f"Cách ly nến lịch sử lỗi của {tk} phiên {d_str} khi tái tạo chuỗi hồi tố.",
                            details=event_details,
                        )
                    prev_c = float(checked_bar["close"])
                    rebuilt_rows.append(checked_bar)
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
                            "data_source": ("provider_gap" if rolling and tk not in blocked.get(d_str, ())
                                            else "suspended_carry"),
                            "icbCode2": icb_code,
                        }
                    )
            tk_final = compute_garman_klass_series(pd.DataFrame(rebuilt_rows))
            updated_groups.append(tk_final)
            store.log_audit(
                category="CORPORATE_ACTION_REFRESH",
                severity="WARNING",
                ticker=tk,
                trading_date=target_dates[-1],
                message=f"Phát hiện điều chỉnh giá hồi tố ({max_rel_diff*100:.2f}%) ở {tk} -> tự động đồng bộ lại toàn chuỗi.",
                details={"max_rel_diff": round(max_rel_diff, 6)},
            )
            continue

        fetched_by_date = fetched_tk.set_index("trading_date")
        base_tk_df = cur_tk_df[~cur_tk_df["trading_date"].isin(target_dates)].copy()
        prev_close = float(base_tk_df["close"].iloc[-1]) if not base_tk_df.empty else float(cur_tk_df["close"].iloc[-1])
        appended_rows = []
        for d_str in target_dates:
            missing = rolling and tk not in blocked[d_str] and d_str not in fetched_by_date.index
            if missing and sec_fn and provider != "dnse" and not fetched_tk.empty:
                bar = sec_fn(tk, d_str)
                if bar is not None:
                    cols = ["open", "high", "low", "close", "volume"]
                    fetched_by_date.loc[d_str, cols] = [bar[k] for k in cols]
                    fallback_symbols.add(tk)
            if d_str not in fetched_by_date.index or tk in blocked.get(d_str, ()):
                if missing:
                    provider_gaps.append([tk, d_str])
                    if d_str in reverify_dates:
                        appended_rows.append(cur_tk_df.loc[cur_tk_df.trading_date.eq(d_str)].iloc[-1].to_dict())
                        continue
                if not missing:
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
                        "data_source": "provider_gap" if missing else "suspended_carry",
                        "icbCode2": icb_code,
                    }
                )
                store.log_audit(
                    category="PRICE_DATA_GAP" if missing else "SUSPENDED_OR_MISSING_SESSION",
                    severity="WARNING",
                    ticker=tk,
                    trading_date=d_str,
                    message=f"Thiếu nến của {tk} phiên {d_str}. Chưa xác minh giao dịch." if missing
                            else f"Không có nến giao dịch cho {tk} phiên {d_str}.",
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
                "data_source": "dnse_gap_fill" if missing else f"{provider}_live",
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
            if rolling and d_str in reverify_dates and (checked_bar["is_imputed"] or checked_bar["volume"] <= 0):
                saved = cur_tk_df.loc[cur_tk_df.trading_date.eq(d_str)].iloc[-1]
                if not saved.is_imputed and saved.volume > 0:
                    checked_bar = saved.to_dict()
            prev_close = float(checked_bar["close"])
            appended_rows.append(checked_bar)

        combined_tk = pd.concat([base_tk_df, pd.DataFrame(appended_rows)], ignore_index=True)
        combined_tk = compute_garman_klass_series(combined_tk)
        updated_groups.append(combined_tk)

    cols_order = list(existing_ohlcv.columns)
    all_ohlcv = pd.concat(updated_groups, ignore_index=True)[cols_order].sort_values(
        ["ticker", "trading_date"]
    ).reset_index(drop=True)
    if invalid_ohlc(all_ohlcv[~all_ohlcv["is_imputed"].astype(bool)]).any():
        raise RuntimeError("Data Quality Gate chặn ghi: phát hiện nến OHLC bất nhất lọt qua bước kiểm định.")

    for day in target_dates:
        rows = all_ohlcv.loc[all_ohlcv["trading_date"] == day]
        observed = int((~rows["is_imputed"].astype(bool) & rows.volume.gt(0)).sum())
        expected = len(tickers_meta) - len(blocked.get(day, ()))
        if not expected or observed < 0.8 * expected:
            raise RuntimeError(f"Phiên {day} chỉ có giá thật cho {observed}/{expected} mã. Giữ nguyên kho giá.")

    # Count actual changes to stored values, not requests or provider label changes.
    revised_tickers = []
    index_revised = False
    if reverify_dates:
        fields = ["open", "high", "low", "close", "volume", "is_imputed"]
        def last_values(frame):
            return frame.loc[frame.trading_date.eq(last_date)].set_index("ticker")[fields].sort_index()

        before, after = last_values(existing_ohlcv), last_values(all_ohlcv)
        revised_tickers = after.index[after.ne(before.reindex(after.index)).any(axis=1)].tolist()
        index_revised = bool(last_values(existing_vni).ne(last_values(vni_combined)).any().any())
    observed_tickers = all_ohlcv.loc[
        all_ohlcv.trading_date.isin(new_dates) & ~all_ohlcv.is_imputed.astype(bool) & all_ohlcv.volume.gt(0),
        "ticker"
    ].nunique()
    atomic_write_parquet(all_ohlcv, store.ohlcv_path)
    atomic_write_parquet(vni_combined[cols_order], store.vnindex_path)

    summary = {
        "status": "updated" if new_dates else "reverified",
        "previous_last_date": last_date,
        "last_trading_date": target_dates[-1],
        "new_sessions": len(new_dates),
        "new_dates": new_dates,
        "reverified_dates": reverify_dates,
        "revised_tickers": revised_tickers,
        "index_revised": index_revised,
        "tickers_with_new_prices": int(observed_tickers),
        "restated_tickers": restated_tickers,
        "fallback_symbols": sorted(fallback_symbols),
        "reconciled_bars": reconciled_count,
        "quarantined_bars": quarantined_count,
        "suspended_bars": suspended_count,
        "provider_gaps": provider_gaps,
    }
    store.log_audit(
        category="DAILY_MARKET_SYNC",
        severity="INFO",
        trading_date=target_dates[-1],
        message=(
            f"Cập nhật thành công {len(new_dates)} phiên mới (đến {target_dates[-1]})."
            if new_dates
            else f"Đã đối chiếu lại nến chốt phiên {target_dates[-1]}."
        ),
        details=summary,
    )
    return summary


class _CafeFListParser(HTMLParser):
    """Trình phân tích HTML chuẩn thư viện (fallback khi môi trường chưa cài BeautifulSoup4)."""

    def __init__(self) -> None:
        super().__init__()
        self.items: list[dict] = []
        self._in_li = False
        self._in_a = False
        self._in_span = False
        self._cur_href = ""
        self._cur_title: list[str] = []
        self._cur_time: list[str] = []
        self._span_is_time = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "li":
            self._in_li = True
            self._cur_href = ""
            self._cur_title = []
            self._cur_time = []
            self._span_is_time = False
        elif self._in_li and tag == "a" and not self._cur_href:
            self._in_a = True
            self._cur_href = attr_map.get("href") or ""
        elif self._in_li and tag == "span":
            cls = attr_map.get("class") or ""
            if "timeTitle" in cls or not self._cur_time:
                self._in_span = True
                self._span_is_time = "timeTitle" in cls
                if self._span_is_time:
                    self._cur_time = []

    def handle_data(self, data: str) -> None:
        if self._in_a:
            self._cur_title.append(data)
        elif self._in_span:
            self._cur_time.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self._in_a = False
        elif tag == "span":
            self._in_span = False
        elif tag == "li" and self._in_li:
            self._in_li = False
            if self._cur_href or self._cur_title:
                self.items.append(
                    {
                        "href": self._cur_href,
                        "title": "".join(self._cur_title).strip(),
                        "time": "".join(self._cur_time).strip(),
                    }
                )


def _parse_cafef_html(html_text: str) -> list[dict]:
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html_text, "html.parser")
        parsed = []
        for li in soup.select("li"):
            a_tag = li.select_one("a")
            if not a_tag:
                continue
            time_tag = li.select_one("span.timeTitle") or li.select_one("span")
            parsed.append(
                {
                    "href": a_tag.get("href", ""),
                    "title": a_tag.get_text(strip=True),
                    "time": time_tag.get_text(strip=True) if time_tag else "",
                }
            )
        return parsed
    except ImportError:
        parser = _CafeFListParser()
        parser.feed(html_text)
        return parser.items


def _get_news_page(url: str, headers: dict) -> requests.Response:
    """Retry a transient network failure once, never retry an access denial."""
    try:
        response = requests.get(url, headers=headers, timeout=12)
        if response.status_code not in {502, 503, 504}:
            return response
    except (requests.Timeout, requests.ConnectionError):
        pass
    sleep(0.5)
    return requests.get(url, headers=headers, timeout=12)


def _scrape_tcbs_incremental(
    ticker: str,
    known_urls: set[str],
    max_pages: int = 2,
    errors: list[dict] | None = None,
) -> list[dict]:
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
    records = []
    for page in range(max_pages):
        url = f"https://apipubaws.tcbs.com.vn/tcanalysis/v1/ticker/{ticker}/activity-news?page={page}&size=50"
        try:
            resp = _get_news_page(url, headers)
            if resp.status_code != 200:
                if errors is not None:
                    errors.append({"source": "TCBS", "ticker": ticker, "page": page, "error": f"HTTP {resp.status_code}"})
                break
            items = resp.json()["listActivityNews"]
            if not isinstance(items, list):
                raise ValueError("TCBS trả sai định dạng danh sách tin")
            now_iso = datetime.now(ICT).isoformat()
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
        except Exception as exc:
            LOGGER.warning("Lỗi cào tin TCBS mã %s trang %d: %s", ticker, page, exc)
            if errors is not None:
                errors.append({"source": "TCBS", "ticker": ticker, "page": page, "error": str(exc)})
            break
    return records


def _scrape_cafef_incremental(
    ticker: str,
    known_urls: set[str],
    max_pages: int = 2,
    errors: list[dict] | None = None,
) -> list[dict]:
    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://cafef.vn/"}
    records = []
    for page in range(1, max_pages + 1):
        url = (
            f"https://cafef.vn/du-lieu/Ajax/Events_RelatedNews_New.aspx"
            f"?symbol={ticker}&floorID=0&configID=0&PageIndex={page}&PageSize=30&Type=2"
        )
        try:
            resp = _get_news_page(url, headers)
            if resp.status_code != 200:
                if errors is not None:
                    errors.append({"source": "CafeF", "ticker": ticker, "page": page, "error": f"HTTP {resp.status_code}"})
                break
            li_items = _parse_cafef_html(resp.text)
            if not li_items and page == 1:
                raise ValueError("CafeF không trả danh sách tin trên trang đầu")
            now_iso = datetime.now(ICT).isoformat()
            if not li_items:
                break
            hit_existing = False
            for item in li_items:
                link = item["href"]
                if link.startswith("/"):
                    link = "https://cafef.vn" + link
                if link in known_urls:
                    hit_existing = True
                    continue
                title = normalize_vi_text(item["title"])
                if len(title) < 15:
                    continue
                records.append(
                    {
                        "ticker": ticker,
                        "source": "CafeF",
                        "title": title,
                        "sapo": "",
                        "published_at": item["time"],
                        "ingested_at": now_iso,
                        "url": link,
                    }
                )
            if hit_existing:
                break
        except Exception as exc:
            LOGGER.warning("Lỗi cào tin CafeF mã %s trang %d: %s", ticker, page, exc)
            if errors is not None:
                errors.append({"source": "CafeF", "ticker": ticker, "page": page, "error": str(exc)})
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
    scrape_errors: list[dict] = []
    for tk in tickers_df["ticker"].str.upper().tolist():
        known_urls = known_by_ticker.get(tk, set())
        if custom_scraper is not None:
            collected.extend(custom_scraper(tk, known_urls))
        else:
            collected.extend(_scrape_tcbs_incremental(tk, known_urls, max_pages=eff_pages, errors=scrape_errors))
            collected.extend(_scrape_cafef_incremental(tk, known_urls, max_pages=eff_pages, errors=scrape_errors))
            sleep(0.08)

    by_src: dict[str, int] = {}
    if scrape_errors:
        for err in scrape_errors:
            by_src[err["source"]] = by_src.get(err["source"], 0) + 1
        store.log_audit(
            category="NEWS_SCRAPE_ERROR",
            severity="WARNING",
            message=f"Gặp {len(scrape_errors)} lỗi khi cào tin ({by_src}).",
            details={"counts": by_src, "samples": scrape_errors[:10]},
        )
        failed = {(e["source"], e["ticker"]) for e in scrape_errors}
        if not collected and len(failed) == 2 * len(tickers_df):
            raise RuntimeError("Cả TCBS và CafeF đều lỗi trên toàn bộ rổ. Chưa xác minh được tin mới.")

    def unchanged(dropped: int = 0) -> dict:
        summary = {
            "status": "up_to_date", "new_articles": 0, "total_articles": len(existing_news),
            "scrape_errors": len(scrape_errors), "errors_by_source": by_src,
            "dropped_unparseable": dropped,
        }
        store.log_audit(
            category="DAILY_NEWS_SYNC",
            severity="INFO",
            message="Không có bài mới đủ điều kiện để lưu.",
            details=summary,
        )
        return summary

    if not collected:
        return unchanged()

    new_df = pd.DataFrame(collected)
    new_df["ticker"] = new_df["ticker"].str.upper()
    new_df = new_df.drop_duplicates(subset=["ticker", "url"]).drop_duplicates(subset=["ticker", "title"])
    known = pd.MultiIndex.from_frame(existing_news[["ticker", "url"]])
    new_df = new_df[~pd.MultiIndex.from_frame(new_df[["ticker", "url"]]).isin(known)].copy()
    if new_df.empty:
        return unchanged()

    parsed_times = [parse_published_ict(v) for v in new_df["published_at"].tolist()]
    new_df["published_dt"] = [p[0] for p in parsed_times]
    new_df["has_clock_time"] = [p[1] for p in parsed_times]
    invalid_time_mask = new_df["published_dt"].isna()
    dropped_unparseable = int(invalid_time_mask.sum())
    if dropped_unparseable > 0:
        store.log_audit(
            category="NEWS_TIMESTAMP_QUARANTINE",
            severity="WARNING",
            message=f"Loại bỏ {dropped_unparseable} bài báo không đọc được thời gian công bố (tránh gán nhầm ngày hiện tại).",
            details={"samples": new_df.loc[invalid_time_mask, ["ticker", "source", "published_at", "url"]].head(5).to_dict(orient="records")},
        )
        new_df = new_df.loc[~invalid_time_mask].copy()
    if new_df.empty:
        return unchanged(dropped_unparseable)

    # Mở rộng lịch giao dịch vượt qua ngày tin mới nhất để căn đúng phiên giao dịch & phiên dự báo.
    base_cal = sorted(set(vni_df["trading_date"].astype(str).str.slice(0, 10).tolist()))
    latest_news_iso = new_df["published_dt"].max().strftime("%Y-%m-%d")
    ext_cal = extend_calendar(base_cal, latest_news_iso)
    ext_cal_set = set(ext_cal)

    ext_dates = [pd.Timestamp(d) for d in ext_cal]
    ext_set = set(ext_dates)
    new_df["trading_date_dt"] = new_df["published_dt"].apply(
        lambda dt: align_to_trading_day(dt, ext_dates, ext_set)
    )
    cutoff_hm = store.config.premarket_cutoff
    new_df["forecast_date"] = [
        align_to_forecast_session(dt, ht, ext_cal, ext_cal_set, cutoff_hm=cutoff_hm)
        for dt, ht in zip(new_df["published_dt"].tolist(), new_df["has_clock_time"].tolist())
    ]
    new_df = new_df.dropna(subset=["trading_date_dt", "forecast_date"]).copy()
    new_df["trading_date"] = new_df["trading_date_dt"].dt.strftime("%Y-%m-%d")
    new_df["sector"] = new_df["ticker"].map(sector_map)

    plugin = get_sentiment_plugin()
    new_df = plugin.annotate_news_frame(new_df)
    keep_cols = [
        "ticker", "sector", "source", "title", "sapo", "url",
        "published_at", "ingested_at", "trading_date", "forecast_date", "has_clock_time",
        "aspect", "sentiment_score",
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
        details={
            "new_articles": added,
            "dropped_unparseable": dropped_unparseable,
            "scrape_errors": len(scrape_errors),
            "errors_by_source": by_src,
            "sentiment_provider": plugin.plugin_name,
        },
    )
    return {
        "status": "updated",
        "new_articles": added,
        "total_articles": len(merged),
        "dropped_unparseable": dropped_unparseable,
        "scrape_errors": len(scrape_errors),
        "errors_by_source": by_src,
    }
