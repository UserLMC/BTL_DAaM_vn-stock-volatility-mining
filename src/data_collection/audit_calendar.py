"""Đối chiếu lịch giao dịch Vietcap và DNSE, chỉ ghi trong data/calendar.

Chạy từ thư mục gốc bằng python -m src.data_collection.audit_calendar.
"""

import pandas as pd

from .align_and_eda import align_to_trading_day
from src.settings import INPUT, PROJECT
from .reconcile import REF, dnse_calendar, invalid_ohlc

DATA = PROJECT / "data"
CALENDAR_DIR = DATA / "calendar"


def main():
    history = pd.read_parquet(REF / "candidates.parquet")
    shared = dnse_calendar()
    selected = pd.read_parquet(DATA / "processed/selected_30_tickers.parquet")
    news = pd.read_parquet(DATA / "processed/news_aligned.parquet")
    reference = pd.read_csv(PROJECT / INPUT["calendar"]).trading_date
    sample = history[history.time.between(reference.iloc[0], reference.iloc[-1])]
    index = sample[sample.ticker == "VNINDEX"]
    stocks = sample[sample.ticker.isin(selected.ticker)].merge(
        selected[["ticker", "sector"]], on="ticker", validate="many_to_one"
    )
    days = index.time.reset_index(drop=True)
    if (not days.is_unique or not days.is_monotonic_increasing
            or not shared.isin(days).all() or not stocks.time.isin(days).all()):
        raise ValueError("Lịch đối chiếu bị trùng, sai thứ tự hoặc thiếu ngày.")
    if (stocks.duplicated(["time", "ticker"]).any()
            or set(stocks.ticker) != set(selected.ticker)):
        raise ValueError("Dữ liệu giá trùng ngày–mã hoặc khác rổ chung.")

    dates = pd.to_datetime(days)
    if not days.equals(reference):
        raise ValueError("Lịch khác bản tham chiếu đã chốt.")
    added = days[~days.isin(shared)].to_frame("trading_date")
    added["tickers"] = added.trading_date.map(stocks.groupby("time").ticker.nunique())
    if not added.tickers.eq(len(selected)).all():
        raise ValueError("Thiếu dữ liệu cổ phiếu ở phiên bổ sung.")
    sessions, session_set = dates.tolist(), set(dates)
    reassigned = news.published_dt.map(lambda dt: align_to_trading_day(dt, sessions, session_set))
    if reassigned.isna().any():
        raise ValueError("Không căn được ngày tin.")
    old = list(pd.to_datetime(shared))
    old_set = set(old)
    previous = news.published_dt.map(lambda dt: align_to_trading_day(dt, old, old_set))
    moved = reassigned[reassigned != previous]
    added["news_reassigned"] = added.trading_date.map(
        moved.dt.strftime("%Y-%m-%d").value_counts()
    ).fillna(0).astype(int)

    # Giữ bản thô để kiểm tra những hàng phải điều chỉnh biên OHLC.
    raw = pd.concat([stocks, index.assign(sector="Market Index")])
    invalid = raw.loc[invalid_ohlc(raw), [
        "time", "open", "high", "low", "close", "volume", "ticker", "sector", "data_source"
    ]]
    for name in ("market_ohlcv_vol.parquet", "vnindex_ohlcv_vol.parquet"):
        verified = pd.read_parquet(DATA / "processed" / name)
        if sorted(verified.trading_date.unique()) != days.tolist()[1:] or invalid_ohlc(verified).any():
            raise ValueError("Chạy lại src.pipeline trước khi đối chiếu.")
    added.to_csv(CALENDAR_DIR / "missing_sessions.csv", index=False)
    invalid.to_csv(CALENDAR_DIR / "ohlc_review.csv", index=False)
    print(f"{len(days)} phiên, thêm {len(added)}, đổi ngày {len(moved)} tin. "
          f"{len(invalid)} hàng OHLC gốc cần đối chiếu.")


if __name__ == "__main__":
    main()
