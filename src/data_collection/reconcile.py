"""Build reviewed price panels from immutable public snapshots."""
import numpy as np
import pandas as pd

from src.settings import COHORT, INPUT, PROJECT, PROCESSED_DIR
from .universe import CANDIDATE_POOL

REF = PROJECT / INPUT["reference"]
OHLC = ["open", "high", "low", "close"]
KEY = ["ticker", "time"]
GROUPS = {t: group for group, members in CANDIDATE_POOL.items() for t in members}


def select_preperiod(history, first_session):
    """Rank only pre-sample data. Volume avoids comparing retrospectively adjusted price levels."""
    start, end = INPUT["selection_start"], INPUT["selection_end"]
    if not start <= end < first_session:
        raise ValueError("Kỳ chọn rổ phải kết thúc trước phiên nghiên cứu đầu tiên.")
    prior = history[history.time.between(start, end)].sort_values(KEY)
    days = prior.loc[prior.ticker == "VNINDEX", "time"]
    if days.empty or prior.duplicated(KEY).any() or not prior.time.isin(days).all():
        raise ValueError("Thiếu lịch hoặc trùng ngày–mã trong kỳ chọn rổ.")
    records = []
    for ticker, group in GROUPS.items():
        frame = prior[prior.ticker == ticker].set_index("time").reindex(days)
        positive = (frame.volume > 0) & (frame.close > 0)
        prices = frame.close.where(positive)
        volume = frame.volume.where(positive)
        impact = np.log(prices).diff().abs() / volume
        lo, hi = impact.quantile([.01, .99])
        records.append(dict(ticker=ticker, sector=group, selection_start=start, selection_end=end,
                            valid_sessions=int(positive.sum()), coverage_ratio=positive.mean(),
                            active_session_ratio=(positive & (frame.high > frame.low)).mean(),
                            median_volume=volume.median() if positive.any() else np.nan, impact_per_share=impact.clip(lo, hi).mean()))
    ranks = pd.DataFrame(records)
    ok = ((ranks.coverage_ratio >= INPUT["min_coverage"])
          & (ranks.active_session_ratio >= INPUT["min_active"]) & ranks.impact_per_share.notna())
    valid = ranks[ok].groupby("sector")
    ranks["liquidity_score"] = (0.6 * valid.median_volume.rank(pct=True)
                                + 0.4 * valid.impact_per_share.rank(pct=True, ascending=False)).round(8)
    ranks = ranks.sort_values(["sector", "liquidity_score", "median_volume", "ticker"],
                              ascending=[True, False, False, True])
    ranks["selected"] = ranks.liquidity_score.notna() & (ranks.groupby("sector").cumcount() < 5)
    if ranks.selected.sum() != 30:
        raise ValueError("Không đủ 5 mã đủ điều kiện mỗi nhóm trước kỳ nghiên cứu.")
    return ranks


def invalid_ohlc(frame):
    return ((frame.high < frame[["open", "close"]].max(axis=1))
            | (frame.low > frame[["open", "close"]].min(axis=1)))


def reconcile_prices(prices, dnse, cafef):
    """Validate daily ratios against DNSE, rescale unadjusted CafeF bars to Vietcap closes."""
    prices = prices.copy().set_index(KEY, verify_integrity=True)
    bad = prices.loc[invalid_ohlc(prices), OHLC]
    quote = cafef.set_index(KEY, verify_integrity=True).reindex(bad.index)[OHLC]
    other = dnse.set_index(KEY, verify_integrity=True).reindex(bad.index)[OHLC]
    for source in (quote, other):
        if not np.isfinite(source).all().all() or (source <= 0).any().any() or invalid_ohlc(source).any():
            raise ValueError("Thiếu giá đối chứng hợp lệ cho OHLC bất nhất.")
    revised = quote.div(quote.close, axis=0).mul(bad.close, axis=0).round(2)
    # MBS on 15 May: Vietcap and DNSE agree on the open, CafeF differs.
    key = ("MBS", "2025-05-15")
    if key in revised.index and np.isclose(bad.at[key, "open"], other.at[key, "open"], rtol=.001):
        revised.at[key, "open"] = bad.at[key, "open"]
    # Providers differ on opening prints and rounding. Keep the original close and volume.
    if (not np.allclose(other.close, bad.close, rtol=.005)
            or not np.allclose(revised, other, rtol=.006) or invalid_ohlc(revised).any()):
        raise ValueError("CafeF và DNSE không xác nhận được biên OHLC.")
    prices.loc[bad.index, OHLC] = revised
    prices.loc[bad.index, "data_source"] = "vietcap+cafef"
    log = pd.concat([bad.add_prefix("vietcap_"), other.add_prefix("dnse_"),
                     quote.add_prefix("cafef_"), revised.add_prefix("final_")], axis=1)
    return prices.reset_index(), log.reset_index()


def check_transfers(prices, tickers, days, transfers):
    panel = prices.set_index(KEY, verify_integrity=True)
    expected = pd.MultiIndex.from_product([tickers, days], names=KEY)
    if not panel.index.isin(expected).all():
        raise ValueError("Giá nằm ngoài lịch hoặc rổ.")
    records = []
    for row in transfers.itertuples():
        if row.ticker not in tickers:
            continue
        for boundary in (row.last_session, row.first_session):
            if (row.ticker, boundary) not in panel.index:
                raise ValueError("Không xác nhận được biên chuyển sàn.")
        for day in days:
            if row.last_session < day < row.first_session:
                present = (row.ticker, day) in panel.index
                records.append((row.ticker, day, "excluded" if present else "absent", row.source))
    log = pd.DataFrame(records, columns=[*KEY, "raw_status", "source"])
    suspended = log.set_index(KEY, verify_integrity=True).index
    panel = panel[~panel.index.isin(suspended)]
    missing = expected.difference(panel.index).difference(suspended)
    if len(missing):
        raise ValueError(f"Thiếu giá chưa xác minh tại {missing[0]}.")
    return panel.reset_index(), log


def dnse_calendar():
    """Frozen dates for the coverage check and news reassignment audit only."""
    days = pd.read_csv(REF / "dnse_calendar.csv").trading_date
    if days.empty or not days.is_unique or not days.is_monotonic_increasing:
        raise ValueError("Lịch đối chứng DNSE không hợp lệ.")
    return days


def prepare():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    history = pd.read_parquet(REF / "candidates.parquet")
    days = pd.read_csv(PROJECT / INPUT["calendar"]).trading_date
    dates = pd.to_datetime(days, format="%Y-%m-%d")
    if (not days.is_unique or not days.is_monotonic_increasing or dates.dt.dayofweek.ge(5).any()
            or set(history.ticker) != set(GROUPS) | {"VNINDEX"}):
        raise ValueError("Lịch hoặc danh sách ứng viên không hợp lệ.")
    index = history[history.ticker == "VNINDEX"]
    if index.time[index.time.between(days.iloc[0], days.iloc[-1])].tolist() != days.tolist():
        raise ValueError("VNINDEX lệch lịch tham chiếu.")
    if not dnse_calendar().isin(days).all():
        raise ValueError("Lịch mới làm mất phiên đã có.")
    calendar = pd.DataFrame(dict(trading_date=days, day_of_week=dates.dt.day_name(),
                                 session_idx=range(len(days))))
    if COHORT == "study":
        selected = pd.read_csv(PROJECT / INPUT["study"])
        if not selected.sector.eq(selected.ticker.map(GROUPS)).all():
            raise ValueError("Sai nhóm nghiên cứu.")
    else:
        ranks = select_preperiod(history, days.iloc[0])
        ranks.to_csv(PROCESSED_DIR / "candidate_ranks.csv", index=False)
        selected = ranks[ranks.selected].copy()
    icb = pd.read_csv(REF / "icb.csv", dtype={"icbCode2": str}).set_index("ticker", verify_integrity=True)
    if set(icb.index) != set(GROUPS) or not icb.icbCode2.str.fullmatch(r"\d{4}", na=False).all():
        raise ValueError("Thiếu mã ICB cấp 2.")
    selected = selected.join(icb.icbCode2, on="ticker").assign(cohort=COHORT, data_source="vietcap")
    if len(selected) != 30 or not selected.ticker.is_unique or selected.icbCode2.isna().any():
        raise ValueError("Rổ không hợp lệ.")
    tickers = [*selected.ticker, "VNINDEX"]
    sample = history[history.time.between(days.iloc[0], days.iloc[-1]) & history.ticker.isin(tickers)]
    prices, gaps = check_transfers(sample, tickers, days, pd.read_csv(REF / "transfers.csv"))
    if (not np.isfinite(prices[OHLC + ["volume"]]).all().all()
            or (prices[OHLC] <= 0).any().any() or (prices.volume < 0).any()):
        raise ValueError("OHLCV không hữu hạn hoặc sai dấu.")
    dnse = pd.read_csv(REF / "dnse_ohlc.csv")
    quote = pd.read_csv(REF / "cafef.csv").rename(columns={
        "Symbol": "ticker", "GiaMoCua": "open", "GiaCaoNhat": "high",
        "GiaThapNhat": "low", "GiaDongCua": "close"})
    quote["time"] = pd.to_datetime(quote.Ngay, format="%d/%m/%Y").dt.strftime("%Y-%m-%d")
    prices, changes = reconcile_prices(prices, dnse, quote)
    prices["sector"] = prices.ticker.map(GROUPS).fillna("Market Index")
    prices["icbCode2"] = prices.ticker.map(icb.icbCode2)
    changes.to_csv(PROCESSED_DIR / "ohlc_corrections.csv", index=False)
    gaps.to_csv(PROCESSED_DIR / "nontrading_sessions.csv", index=False)
    for name, frame in [("trading_calendar", calendar), ("selected_30_tickers", selected)]:
        frame.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
        frame.to_parquet(PROCESSED_DIR / f"{name}.parquet", index=False)
    return prices, calendar.trading_date
