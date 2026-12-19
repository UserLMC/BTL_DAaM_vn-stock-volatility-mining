"""Từ thư mục gốc: python -m src.evaluation.validate_week1_data"""

import numpy as np
import pandas as pd

from src.data_collection.align_and_eda import align_to_trading_day, parse_published_time
from src.spillover_graph.build_market_features import FEATURE_NAMES, build_ticker_features
from .naive_random_walk import load_market
from src.settings import WINDOW_SIZE, INPUT, PROJECT, PROCESSED_DIR, COHORT
from .protocol import split_by_date

DATA = PROCESSED_DIR


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_panel(frame, dates, tickers):
    cols = ["open", "high", "low", "close", "volume", "log_return", "sigma_gk"]
    check(np.isfinite(frame[cols].to_numpy()).all(), "NaN/Inf trong dữ liệu thị trường.")
    check(frame["is_imputed"].notna().all(), "Thiếu cờ điền giá.")
    expected = pd.MultiIndex.from_product([tickers, dates], names=["ticker", "trading_date"])
    panel = frame.set_index(["ticker", "trading_date"]).sort_index()
    check(panel.index.equals(expected), "Thiếu, trùng hoặc sai khóa ngày–mã thị trường.")
    check((panel[["volume", "sigma_gk"]] >= 0).all().all(), "Khối lượng hoặc biến động âm.")
    check((panel.low > 0).all() and (panel.low <= panel[["open", "close"]].min(axis=1)).all()
          and (panel.high >= panel[["open", "close"]].max(axis=1)).all(), "OHLC không hợp lệ.")


def check_features(frame, market, calendar, tickers):
    dates = market["dates"]
    train = split_by_date(dates)["train"]
    check(market["scaler_train_slice"] == (train.start, train.stop), "Sai giai đoạn chuẩn hóa.")
    expected_mask = ~frame.pivot(index="trading_date", columns="ticker", values="is_imputed")
    np.testing.assert_array_equal(market["observed"], expected_mask.loc[dates, tickers].to_numpy())
    check(market["observed"][train.stop:].all(), "Không chấm điểm trên giá điền.")
    check(dates == calendar[WINDOW_SIZE + 1:] and market["tickers"] == tickers, "Sai trục tensor.")
    check(market["feature_names"] == FEATURE_NAMES, "Sai thứ tự đặc trưng.")
    raw, y = np.asarray(market["X_raw"]), np.asarray(market["y"])
    check(raw.shape == (len(dates), len(tickers), len(FEATURE_NAMES))
          and y.shape == raw.shape[:2], "Sai kích thước X_raw hoặc y.")
    for j, ticker in enumerate(tickers):
        sub = frame.loc[frame.ticker == ticker].sort_values("trading_date")
        target = sub.set_index("trading_date").loc[dates, "sigma_gk"]
        np.testing.assert_array_equal(y[:, j], target.to_numpy(dtype="float32"))
        features = build_ticker_features(sub).set_index("trading_date").loc[dates, FEATURE_NAMES]
        np.testing.assert_allclose(raw[:, j], features.to_numpy(dtype="float32"),
                                   rtol=1e-5, atol=1e-7, equal_nan=False)
        # Kiểm độc lập độ trễ một phiên, kể cả ngày đầu tiên của tensor.
        lag = sub.set_index("trading_date").sigma_gk.shift().loc[dates]
        np.testing.assert_array_equal(raw[:, j, FEATURE_NAMES.index("vol_lag1")],
                                      lag.to_numpy(dtype="float32"))


def check_news(calendar, sectors):
    clean = pd.read_parquet(PROJECT / INPUT["news"])
    aligned = pd.read_parquet(DATA / "news_aligned.parquet")
    freq = pd.read_parquet(DATA / "news_frequency.parquet")
    sessions = list(pd.to_datetime(calendar))
    session_set = set(sessions)
    probes = {"2020-01-03 14:44": "2020-01-03", "2020-01-03 14:45": "2020-01-03",
              "2020-01-03 14:46": "2020-01-06", "2020-01-03 15:01": "2020-01-06",
              "2020-01-04 09:00": "2020-01-06"}
    for stamp, day in probes.items():
        got = align_to_trading_day(pd.Timestamp(stamp), sessions, session_set)
        check(got == pd.Timestamp(day), f"Sai quy tắc căn tin tại {stamp}.")
    for col in ("ticker", "url", "title_clean", "tokenized_text", "published_at"):
        check(clean[col].fillna("").str.strip().ne("").all(), f"Tin sạch thiếu {col}.")
    check(clean.url.is_unique and aligned.url.is_unique, "Trùng URL tin.")
    parsed = clean.published_at.map(parse_published_time)
    check(parsed.notna().all(), "Có thời điểm đăng không đọc được.")
    expected = clean[["url", "ticker"]].copy()
    expected["published_dt"] = parsed
    expected["trading_date"] = parsed.map(lambda dt: align_to_trading_day(dt, sessions, session_set))
    expected["sector"] = expected.ticker.map(sectors)
    check(expected.sector.notna().all(), "Tin thuộc mã ngoài danh sách.")
    expected = expected.dropna(subset=["trading_date"]).set_index("url").sort_index()
    actual = aligned.set_index("url").sort_index()[expected.columns]
    pd.testing.assert_frame_equal(expected, actual, check_dtype=False)
    keys = ["trading_date", "ticker", "sector"]
    counted = aligned.groupby(keys).size().sort_index()
    pd.testing.assert_series_equal(counted, freq.set_index(keys).news_count.sort_index(),
                                   check_names=False, check_dtype=False)
    return len(clean), len(aligned), len(freq)


def validate():
    calendar = pd.read_parquet(DATA / "trading_calendar.parquet").trading_date.tolist()
    selected = pd.read_parquet(DATA / "selected_30_tickers.parquet").set_index("ticker")
    reference = pd.read_csv(PROJECT / INPUT["calendar"]).trading_date.tolist()
    check(calendar == reference, "Lịch xử lý khác lịch tham chiếu.")
    check(calendar == sorted(set(calendar)), "Lịch giao dịch lặp hoặc sai thứ tự.")
    check(selected.index.is_unique and len(selected) == 30, "Danh sách mã không hợp lệ.")
    tickers = sorted(selected.index)
    stocks = pd.read_parquet(DATA / "market_ohlcv_vol.parquet")
    vni = pd.read_parquet(DATA / "vnindex_ohlcv_vol.parquet")
    check_panel(stocks, calendar[1:], tickers)
    check_panel(vni, calendar[1:], ["VNINDEX"])
    check(stocks.sector.eq(stocks.ticker.map(selected.sector)).all(), "Ngành của mã bị lệch.")
    market = load_market()
    codes = pd.read_csv(PROJECT / INPUT["reference"] / "icb.csv", dtype=str).set_index("ticker").icbCode2
    check(market["icb_codes"] == codes.loc[tickers].tolist(), "Mã ngành ICB lệch nguồn.")
    check(stocks.icbCode2.eq(stocks.ticker.map(codes)).all(), "Sai ICB trong bảng giá.")
    gaps = pd.read_csv(DATA / "nontrading_sessions.csv")
    imputed = stocks[stocks.is_imputed]
    check(set(zip(imputed.ticker, imputed.trading_date)) == set(zip(gaps.ticker, gaps.time)),
          "Ngày điền giá khác nhật ký chuyển sàn.")
    check(imputed.volume.eq(0).all() and imputed.log_return.eq(0).all(), "Sai giá chuyển sàn.")
    check_features(stocks, market, calendar, tickers)
    if COHORT == "preperiod":
        check(selected.selection_end.max() < calendar[0], "Rổ chọn sau ngày bắt đầu.")
        return {"phiên trong lịch": len(calendar), "mã": len(tickers)}
    cleaned, aligned, groups = check_news(calendar, selected.sector)
    return {"phiên trong lịch": len(calendar), "mã": len(tickers),
            "dòng giá cổ phiếu": len(stocks), "dòng VN-Index": len(vni),
            "tin sạch": cleaned, "tin đã căn phiên": aligned, "nhóm ngày–mã có tin": groups}


if __name__ == "__main__":
    for name, value in validate().items():
        print(f"{name}: {value:,}")
