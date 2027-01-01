"""Căn chỉnh thời gian tin tức chuẩn chống look-ahead cho dự báo trước giờ mở cửa (Pre-Market ATO).

Quy ước múi giờ Việt Nam (ICT = UTC+7), mốc cắt mặc định trước ATO là 08:50:
- Tin có giờ công bố rõ ràng (khác 00:00:00) trước 08:50 của ngày giao dịch D -> vào dự báo phiên D.
- Tin công bố từ 08:50 trở đi của ngày D (trong phiên / sau đóng cửa) hoặc ngày nghỉ -> vào dự báo phiên giao dịch kế tiếp sau D.
- Tin chỉ có ngày (hoặc 00:00:00) -> xử lý bảo thủ coi như cuối ngày D -> vào dự báo phiên giao dịch kế tiếp sau D (tuyệt đối không rò rỉ trong phiên).
"""

from __future__ import annotations

import bisect
from datetime import timedelta, timezone
import re

import pandas as pd

from .calendar import next_business_date

ICT = timezone(timedelta(hours=7))
DEFAULT_PREMARKET_CUTOFF = (8, 50)

_EXPLICIT_TIME_RE = re.compile(r"(?:T|\s)(\d{1,2}):(\d{2})(?::(\d{2}))?")


def _to_naive_ict(ts: pd.Timestamp) -> pd.Timestamp:
    if ts.tzinfo is not None:
        return ts.tz_convert(ICT).tz_localize(None)
    return ts


def parse_published_ict(val) -> tuple[pd.Timestamp | None, bool]:
    """Parse chuỗi thời gian tin tức (CafeF, TCBS, ISO-8601) sang Timestamp naive theo ICT + cờ `has_clock_time`."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None, False
    if isinstance(val, pd.Timestamp):
        if pd.isna(val):
            return None, False
        ts = _to_naive_ict(val)
        has_time = not (ts.hour == 0 and ts.minute == 0 and ts.second == 0)
        return ts, has_time

    s = str(val).strip()
    if not s or s.lower() in {"nat", "none", "nan"}:
        return None, False

    m = _EXPLICIT_TIME_RE.search(s)
    has_clock_str = m is not None

    parsed: pd.Timestamp | None = None
    # 1. Kiểm tra ISO-8601 có múi giờ (Z hoặc +HH:MM / -HH:MM) trước để không bị dayfirst hiểu nhầm
    if re.match(r"^\d{4}-\d{2}-\d{2}", s):
        try:
            parsed = pd.to_datetime(s, utc=("Z" in s or "z" in s or bool(re.search(r"[+-]\d{2}:?\d{2}$", s))))
        except Exception:
            parsed = None
    if parsed is None or pd.isna(parsed):
        for fmt in (
            "%d/%m/%Y %H:%M:%S",
            "%d/%m/%Y %H:%M",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d %H:%M",
            "%d/%m/%Y",
            "%Y-%m-%d",
        ):
            try:
                parsed = pd.to_datetime(s, format=fmt)
                break
            except Exception:
                continue
    if parsed is None or pd.isna(parsed):
        try:
            parsed = pd.to_datetime(s, dayfirst=True, errors="coerce")
        except Exception:
            parsed = None

    if parsed is None or pd.isna(parsed):
        return None, False

    ts = _to_naive_ict(pd.Timestamp(parsed))
    # Bảo thủ: tin ghi 00:00:00 (như nhiều tin CafeF thiếu giờ) coi như date-only để tránh rò rỉ trong phiên
    has_time = bool(has_clock_str and not (ts.hour == 0 and ts.minute == 0 and ts.second == 0))
    return ts, has_time


def parse_iso_ict(val) -> pd.Timestamp | None:
    """Parse mốc thời gian `ingested_at` (ISO-8601) sang Timestamp naive theo ICT."""
    ts, _ = parse_published_ict(val)
    return ts


def extend_calendar(calendar_dates: list[str], until_iso: str) -> list[str]:
    """Mở rộng lịch giao dịch (đã sắp tăng dần) vượt qua ngày `until_iso` ít nhất 1 phiên."""
    cal = sorted(set(str(d)[:10] for d in calendar_dates))
    if not cal:
        return cal
    while cal[-1] <= until_iso:
        cal.append(next_business_date(cal[-1]))
    return cal


def align_to_forecast_session(
    published_dt: pd.Timestamp | None,
    has_time: bool,
    calendar_dates: list[str],
    calendar_set: set[str],
    ingested_dt: pd.Timestamp | None = None,
    cutoff_hm: tuple[int, int] = DEFAULT_PREMARKET_CUTOFF,
    enforce_ingested: bool = False,
) -> str | None:
    """Ánh xạ 1 bài báo vào đúng `forecast_date` (phiên giao dịch mà bài báo này được phép tham gia dự báo trước ATO)."""
    if published_dt is None or pd.isna(published_dt) or not calendar_dates:
        return None

    eff = published_dt
    if enforce_ingested and ingested_dt is not None and not pd.isna(ingested_dt) and ingested_dt > eff:
        eff = ingested_dt

    d_str = eff.strftime("%Y-%m-%d")
    if has_time and d_str in calendar_set and (eff.hour, eff.minute) < cutoff_hm:
        return d_str

    idx = bisect.bisect_right(calendar_dates, d_str)
    if idx < len(calendar_dates):
        return calendar_dates[idx]
    return None


def annotate_forecast_dates(
    news_df: pd.DataFrame,
    calendar_dates: list[str],
    cutoff_hm: tuple[int, int] = DEFAULT_PREMARKET_CUTOFF,
    enforce_ingested: bool = False,
) -> pd.DataFrame:
    """Thêm/cập nhật `forecast_date` và `has_clock_time` cho toàn bộ DataFrame tin tức."""
    if news_df.empty:
        out = news_df.copy()
        out["forecast_date"] = pd.Series(dtype="string")
        out["has_clock_time"] = pd.Series(dtype="bool")
        return out

    df = news_df.copy()
    parsed = [parse_published_ict(v) for v in df["published_at"].tolist()] if "published_at" in df.columns else [
        (None, False) for _ in range(len(df))
    ]
    pub_dts = [p[0] for p in parsed]
    has_times = [p[1] for p in parsed]

    # Fallback cho dòng cũ chỉ có trading_date (ví dụ dữ liệu fixture trong unit test)
    if "trading_date" in df.columns:
        td_vals = df["trading_date"].astype(str).str.slice(0, 10).tolist()
        for idx, dt in enumerate(pub_dts):
            if dt is None and td_vals[idx] and len(td_vals[idx]) == 10:
                fallback_dt, _ = parse_published_ict(td_vals[idx])
                pub_dts[idx] = fallback_dt
                has_times[idx] = False

    ing_dts = (
        [parse_iso_ict(v) for v in df["ingested_at"].tolist()]
        if (enforce_ingested and "ingested_at" in df.columns)
        else [None] * len(df)
    )

    valid_dts = [dt for dt in pub_dts if dt is not None]
    if enforce_ingested:
        valid_dts.extend(dt for dt in ing_dts if dt is not None)
    max_iso = max(dt.strftime("%Y-%m-%d") for dt in valid_dts) if valid_dts else (calendar_dates[-1] if calendar_dates else "2026-01-01")
    ext_cal = extend_calendar(calendar_dates, max_iso)
    ext_set = set(ext_cal)

    forecast_dates = [
        align_to_forecast_session(
            pub_dts[i],
            has_times[i],
            ext_cal,
            ext_set,
            ingested_dt=ing_dts[i],
            cutoff_hm=cutoff_hm,
            enforce_ingested=enforce_ingested,
        )
        for i in range(len(df))
    ]
    df["forecast_date"] = forecast_dates
    df["has_clock_time"] = has_times
    return df
