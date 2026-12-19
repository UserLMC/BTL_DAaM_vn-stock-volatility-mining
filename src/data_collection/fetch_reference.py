"""Download a new candidate snapshot into an empty directory for review."""
import argparse
from datetime import date
from pathlib import Path
from time import sleep

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .universe import CANDIDATE_POOL

BASE = "https://trading.vietcap.com.vn/api"
SYMBOLS = BASE + "/price/symbols/getAll"
HISTORY = BASE + "/chart/OHLCChart/gap-chart"


def download(dest):
    dest.mkdir(parents=True, exist_ok=False)
    pool = sorted(sum(CANDIDATE_POOL.values(), []))
    session = requests.Session()
    session.headers.update({"Origin": "https://trading.vietcap.com.vn",
                            "Referer": "https://trading.vietcap.com.vn/", "User-Agent": "Mozilla/5.0"})
    session.mount("https://", HTTPAdapter(max_retries=Retry(
        total=3, backoff_factor=1, status_forcelist=[429, 502, 503, 504], allowed_methods=["GET", "POST"])))
    response = session.get(SYMBOLS, timeout=30)
    response.raise_for_status()
    table = pd.DataFrame(response.json()).set_index("symbol").loc[pool, ["icbCode2"]]
    if table.isna().any().any() or not table.index.is_unique:
        raise ValueError("Thiếu hoặc trùng mã ICB")
    table.assign(source=SYMBOLS, retrieved=date.today()).to_csv(dest / "icb.csv", index_label="ticker")

    frames = []
    for ticker in ["VNINDEX", *pool]:
        response = session.post(HISTORY, json={
            "timeFrame": "ONE_DAY", "symbols": [ticker], "countBack": 1900,
            "to": int(pd.Timestamp("2025-12-31 23:59:59", tz="Asia/Ho_Chi_Minh").timestamp()),
        }, timeout=30)
        response.raise_for_status()
        item, = response.json()
        if item["symbol"] != ticker:
            raise ValueError(ticker)
        frame = pd.DataFrame({col: item[key] for key, col in zip("tohlcv", [
            "time", "open", "high", "low", "close", "volume"])})
        frame["time"] = pd.to_datetime(frame.time.astype(int), unit="s", utc=True).dt.tz_convert(
            "Asia/Ho_Chi_Minh").dt.strftime("%Y-%m-%d")
        frame = frame[frame.time.between("2019-01-01", "2025-12-31")]
        if frame.empty or not frame.time.is_unique:
            raise ValueError(ticker)
        frames.append(frame.assign(ticker=ticker, data_source="vietcap"))
        print(ticker, len(frame), flush=True)
        sleep(0.35)
    pd.concat(frames, ignore_index=True).to_parquet(dest / "candidates.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    download(parser.parse_args().dest)
