"""Đối chiếu lịch riêng của TV2, chỉ ghi trong data/tv2_calendar.

Chạy từ thư mục gốc bằng python -m src.data_collection.audit_tv2_calendar.
"""

from pathlib import Path

import pandas as pd

from .align_and_eda import align_to_trading_day
from .reconcile import DNSE, invalid_ohlc

DATA = Path(__file__).resolve().parents[2] / "data"
TV2 = DATA / "tv2_calendar"


def main():
    index = pd.read_parquet(TV2 / "vnindex_ohlcv_raw.parquet")
    stocks = pd.read_parquet(TV2 / "ohlcv_30_tickers_raw.parquet")
    shared = pd.read_parquet(DNSE / "vnindex_ohlcv_raw.parquet").rename(columns={"time": "trading_date"})
    selected = pd.read_parquet(DATA / "processed/selected_30_tickers.parquet")
    news = pd.read_parquet(DATA / "processed/news_aligned.parquet")
    days = index["time"]
    if (not days.is_unique or not days.is_monotonic_increasing
            or not shared.trading_date.isin(days).all() or not stocks.time.isin(days).all()):
        raise ValueError("Lịch đối chiếu bị trùng, sai thứ tự hoặc thiếu ngày.")
    if (stocks.duplicated(["time", "ticker"]).any()
            or set(stocks.ticker) != set(selected.ticker)):
        raise ValueError("Dữ liệu giá trùng ngày–mã hoặc khác rổ chung.")

    dates = pd.to_datetime(days)
    calendar = pd.DataFrame({"trading_date": days, "day_of_week": dates.dt.day_name(),
                             "session_idx": range(len(days))})
    added = calendar.loc[~days.isin(shared.trading_date), ["trading_date"]].copy()
    added["tickers"] = added.trading_date.map(stocks.groupby("time").ticker.nunique())
    if not added.tickers.eq(len(selected)).all():
        raise ValueError("Thiếu dữ liệu cổ phiếu ở phiên bổ sung.")
    sessions, session_set = dates.tolist(), set(dates)
    reassigned = news.published_dt.map(lambda dt: align_to_trading_day(dt, sessions, session_set))
    if reassigned.isna().any():
        raise ValueError("Không căn được ngày tin.")
    old = list(pd.to_datetime(shared.trading_date))
    old_set = set(old)
    previous = news.published_dt.map(lambda dt: align_to_trading_day(dt, old, old_set))
    moved = reassigned[reassigned != previous]
    added["news_reassigned"] = added.trading_date.map(
        moved.dt.strftime("%Y-%m-%d").value_counts()
    ).fillna(0).astype(int)

    # Giữ bản thô để kiểm tra những hàng phải điều chỉnh biên OHLC.
    raw = pd.concat([stocks, index.assign(ticker="VNINDEX", sector="Market Index")])
    invalid = raw[invalid_ohlc(raw)]
    if not calendar.trading_date.equals(pd.read_csv(TV2 / "trading_calendar.csv").trading_date):
        raise ValueError("Lịch khác bản tham chiếu đã chốt.")
    added.to_csv(TV2 / "missing_sessions.csv", index=False)
    invalid.to_csv(TV2 / "ohlc_review.csv", index=False)
    for name in ("market_ohlcv_vol.parquet", "vnindex_ohlcv_vol.parquet"):
        verified = pd.read_parquet(DATA / "processed" / name)
        if sorted(verified.trading_date.unique()) != days.tolist()[1:] or invalid_ohlc(verified).any():
            raise ValueError("Chạy lại src.pipeline trước khi đồng bộ.")
        verified.to_parquet(TV2 / name, index=False)
    print(f"{len(days)} phiên, thêm {len(added)}, đổi ngày {len(moved)} tin. "
          f"{len(invalid)} hàng OHLC gốc cần đối chiếu.")


if __name__ == "__main__":
    main()
