"""Lịch giao dịch dùng chung cho dự báo, căn tin và thanh toán."""

import csv
from datetime import date, timedelta
from functools import cache
import warnings

from .config import PROJECT_ROOT, RESEARCH_SETTINGS


# Nguồn HNX và các thông báo bổ sung được dẫn trong src/radar/README.md.
CLOSURES = {
    2026: {"01-01", "01-02", "02-16", "02-17", "02-18", "02-19", "02-20",
           "04-27", "04-30", "05-01", "08-31", "09-01", "09-02", "11-24"},
    2027: {"01-01", "02-04", "02-05", "02-08", "02-09", "02-10", "04-16",
           "04-30", "05-03", "07-27", "09-02", "09-03", "11-24"},
}


@cache
def _reference_sessions():
    path = PROJECT_ROOT / RESEARCH_SETTINGS["data"]["calendar"]
    with path.open(encoding="utf-8-sig") as stream:
        dates = [date.fromisoformat(row["trading_date"]) for row in csv.DictReader(stream)]
    return dates[0], dates[-1], frozenset(dates)


def is_trading_day(day: date) -> bool:
    first, last, sessions = _reference_sessions()
    if first <= day <= last:
        return day in sessions
    if day.year not in CLOSURES:
        warnings.warn(f"Thiếu lịch nghỉ giao dịch {day.year}, tạm dùng thứ Hai đến thứ Sáu.",
                      RuntimeWarning)
    return day.weekday() < 5 and day.strftime("%m-%d") not in CLOSURES.get(day.year, ())


def next_business_date(iso_date: str) -> str:
    day = date.fromisoformat(iso_date) + timedelta(days=1)
    while not is_trading_day(day):
        day += timedelta(days=1)
    return day.isoformat()
