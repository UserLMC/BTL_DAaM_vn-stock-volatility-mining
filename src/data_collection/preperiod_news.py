"""Bổ sung các mã ngoài Study từ lịch sử CafeF, tách riêng dữ liệu Preperiod."""
import argparse
from datetime import datetime
from time import sleep
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.settings import PROJECT
from .align_and_eda import align_to_trading_day
from .news_scraper import HEADERS

DATA = PROJECT / "data"
PRE = DATA / "preperiod"
RAW = PRE / "raw/news_supplement.parquet"
URL = "https://cafef.vn/du-lieu/Ajax/Events_RelatedNews_New.aspx"


def fetch_history(session, ticker):
    rows = []
    visited = set()
    for page in range(1, 151):
        response = session.get(URL, params=dict(symbol=ticker, floorID=0, configID=0,
                               PageIndex=page, PageSize=50, Type=2), timeout=30)
        response.raise_for_status()
        items = BeautifulSoup(response.content, "html.parser", from_encoding="utf-8").select("#divEvents li")
        if not items:
            if page == 1 or "divEvents" not in response.text:
                raise ValueError(f"{ticker}: trang {page} sai cấu trúc")
            break
        links = tuple(item.select_one("a")["href"] for item in items)
        if links in visited:
            raise ValueError(f"{ticker}: trang lặp {page}")
        visited.add(links)
        years = []
        for item, link in zip(items, links):
            stamp = item.select_one(".timeTitle").get_text(strip=True)
            year = datetime.strptime(stamp, "%d/%m/%Y %H:%M").year
            years.append(year)
            if 2020 <= year <= 2025:
                rows.append(dict(ticker=ticker, source="CafeF", title=item.a.get_text(strip=True),
                                 sapo="", published_at=stamp, url=urljoin(URL, link).split("?")[0]))
        if max(years) < 2020:
            break
        sleep(0.35)
    else:
        raise ValueError(f"{ticker}: chưa tải hết lịch sử")
    if not rows:
        raise ValueError(f"{ticker}: không có dữ liệu")
    print(ticker, len(rows), rows[-1]["published_at"], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Tải lại lịch sử từ CafeF")
    args = parser.parse_args()
    study = pd.read_parquet(DATA / "processed/news_aligned.parquet")
    sectors = pd.read_csv(PRE / "processed/selected_30_tickers.csv").set_index("ticker").sector
    missing = sorted(set(sectors.index) - set(study.ticker))
    if args.fetch:
        with requests.Session() as session:
            session.headers.update(HEADERS)
            session.mount("https://", HTTPAdapter(max_retries=Retry(
                total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
            raw = pd.DataFrame(row for ticker in missing for row in fetch_history(session, ticker))
        RAW.parent.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(RAW, index=False)

    from .clean_news import normalize_text, tokenize_vi
    extra = pd.read_parquet(RAW)
    extra["published_dt"] = pd.to_datetime(extra.published_at, format="%d/%m/%Y %H:%M")
    extra = extra.sort_values("published_dt")
    extra["title_clean"] = extra.title.map(normalize_text)
    extra["sapo_clean"] = extra.sapo.map(normalize_text)
    extra = extra[extra.title_clean.str.len() >= 15].drop_duplicates(["ticker", "url"])
    extra = extra.drop_duplicates(["ticker", "title_clean"]).copy()
    extra["full_text"] = (extra.title_clean + ". " + extra.sapo_clean).str.strip(". ")
    extra["tokenized_text"] = extra.full_text.map(tokenize_vi)
    calendar = pd.read_csv(PRE / "processed/trading_calendar.csv")
    dates = list(pd.to_datetime(calendar.trading_date))
    sessions = set(dates)
    extra["trading_date"] = extra.published_dt.map(lambda dt: align_to_trading_day(dt, dates, sessions))
    extra["sector"] = extra.ticker.map(sectors)
    merged = pd.concat([study[study.ticker.isin(sectors.index)], extra.dropna(subset=["trading_date"])])
    if set(merged.ticker) != set(sectors.index) or not merged.sector.eq(merged.ticker.map(sectors)).all():
        raise ValueError("Sai rổ hoặc thiếu mã khi ghép tin.")
    merged = merged.sort_values(["trading_date", "ticker", "published_dt", "url"])
    merged = merged.drop_duplicates(["ticker", "url"]).drop_duplicates(["ticker", "title_clean"])
    print(pd.crosstab(merged.ticker, merged.trading_date.dt.year).loc[missing])
    merged.to_parquet(PRE / "processed/news_aligned.parquet", index=False)


if __name__ == "__main__":
    main()
