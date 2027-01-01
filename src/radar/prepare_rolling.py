"""Build a separate, fixed-axis store for the rolling live universe."""
import argparse
from pathlib import Path
import os
from shutil import copytree
from tempfile import TemporaryDirectory
from time import sleep

import pandas as pd
import torch

from .config import PROJECT_ROOT, get_radar_config
from .ingestion import (
    _build_http_session, _scrape_cafef_incremental, compute_garman_klass_series,
    fetch_vietcap_ohlcv, sync_news_incremental,
)
from .storage import LiveRadarStore, atomic_write_parquet
from .plugins import get_sentiment_plugin
from .universe_version import normalize, version_dir, pool_version
from .discovery import quality, quality_issues


def expand_prices(store, meta, extra):
    prices = store.load_ohlcv()
    dates = store.load_vnindex()["trading_date"].tolist()
    retained = prices.loc[prices.ticker.isin(meta.ticker)].copy()
    for column in ("sector", "icbCode2"):
        retained[column] = retained.ticker.map(meta.set_index("ticker")[column])
    groups = [retained]
    with _build_http_session() as session:
        for row in meta.itertuples():
            if row.ticker not in extra:
                continue
            raw = fetch_vietcap_ohlcv(row.ticker, len(dates) + 60, session=session)
            df = raw.set_index("trading_date").reindex(dates)
            valid = ((df.volume > 0) & (df.low > 0) & (df.low <= df[["open", "close"]].min(axis=1))
                     & (df.high >= df[["open", "close"]].max(axis=1)))
            if store.rolling:
                issues = quality_issues(quality(raw, dates, store.config.window_size), dates[-1])
                if issues:
                    raise ValueError(f"{row.ticker} chưa đạt điều kiện. " + ", ".join(issues) + ".")
            if not store.rolling and (valid.mean() < 0.8 or not valid.tail(5).any()):
                raise ValueError(f"Thiếu lịch sử {row.ticker}: {valid.sum()}/{len(dates)}")
            df["is_imputed"] = ~valid
            # Before listing use a neutral sentinel. Those sessions are masked.
            carried = df.close.where(valid).ffill().fillna(1.0)
            for col in ("open", "high", "low", "close"):
                df[col] = df[col].where(valid, carried)
            df["volume"] = df.volume.where(valid, 0.0)
            df["ticker"], df["sector"], df["icbCode2"] = row.ticker, row.sector, row.icbCode2
            df["data_source"] = raw.attrs["provider"] + "_live"
            df.loc[~valid, "data_source"] = "missing"
            df.loc[~valid.cummax(), "data_source"] = "before_history"
            df = compute_garman_klass_series(df.reset_index())
            df.loc[df.is_resumption, "log_return"] = 0.0
            groups.append(df[prices.columns])
            print(row.ticker, int(valid.sum()), flush=True)
            sleep(0.2)
    return pd.concat(groups, ignore_index=True)


def prepare(source: Path, candidates=None, version=None):
    dest = version_dir(source.parent, version) if version else source / "rolling"
    if dest.exists():
        raise FileExistsError(f"Không ghi đè {dest}")
    original = LiveRadarStore(get_radar_config(live_dir=source))
    if not original.is_bootstrapped():
        raise ValueError("Cần kho live gốc đã đồng bộ.")
    if original.rolling != bool(version) or bool(candidates) != bool(version):
        raise ValueError("Cần kho cố định khi khởi tạo hoặc kho động và cả --version, --candidates khi cập nhật.")
    meta = normalize(pd.read_csv(candidates or PROJECT_ROOT / "data/reference/candidate_universe.csv", dtype=str))
    old = original.load_tickers()
    extra = set(meta.ticker) - set(old.ticker)
    if (set(meta.sector) != set(old.sector) or meta.sector.nunique() != 6
            or meta.groupby("sector").size().min() < 5):
        raise ValueError("Cần đúng 6 ngành gốc, mỗi ngành có ít nhất 5 ứng viên.")
    if os.getenv("RADAR_REGISTRY_DIR"):
        raise ValueError("Không dùng registry chung khi tạo phiên bản mới.")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        store = LiveRadarStore(get_radar_config(live_dir=Path(tmp)))
        (store.live_dir / "rolling.enabled").write_text(pool_version(meta), encoding="ascii")
        store.ensure_schema()
        if original.rolling:
            original.ensure_schema()
            with original._connect() as src, store._connect() as dst:
                dst.executemany("INSERT INTO live_edits VALUES(?,?,?,?,?,?,?,?)",
                                src.execute("SELECT * FROM live_edits ORDER BY id").fetchall())
        meta.to_csv(store.tickers_path, index=False)
        atomic_write_parquet(expand_prices(original, meta, extra), store.ohlcv_path)
        atomic_write_parquet(original.load_vnindex(), store.vnindex_path)
        news = original.load_news()
        news = news.loc[news.ticker.isin(meta.ticker)].copy()
        news["sector"] = news.ticker.map(meta.set_index("ticker").sector)
        atomic_write_parquet(news, store.news_path)
        for filename in ("universe_events.csv", "official_events.csv", "notice_queue.csv"):
            path = source / filename
            if path.exists():
                events = pd.read_csv(path, dtype=str)
                events.loc[events.ticker.isin(meta.ticker)].to_csv(store.live_dir / filename, index=False)
        if (source / "notices").is_dir():
            copytree(source / "notices", store.live_dir / "notices")
        study = pd.read_parquet(PROJECT_ROOT / "data/processed/news_aligned.parquet") if extra else None
        errors = []

        def scrape(tk, known):
            if tk not in extra:
                return []
            articles = _scrape_cafef_incremental(tk, known, max_pages=12, errors=errors)
            prior = study.loc[study.ticker == tk].copy()
            prior["ingested_at"] = pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").isoformat()
            fields = ["ticker", "source", "title", "sapo", "published_at", "ingested_at", "url"]
            return articles + prior[fields].to_dict("records")

        previous_dir = os.environ.get("RADAR_LIVE_DIR")
        os.environ["RADAR_LIVE_DIR"] = tmp
        try:
            plugin = get_sentiment_plugin()
            if not plugin.is_phobert:
                raise ValueError("Cần PhoBERT cho P6.")
            if extra and torch.cuda.is_available():
                plugin.encoder.model.to("cuda")
            print(sync_news_incremental(store, custom_scraper=scrape), flush=True)
        finally:
            if previous_dir is None:
                os.environ.pop("RADAR_LIVE_DIR", None)
            else:
                os.environ["RADAR_LIVE_DIR"] = previous_dir
        if errors:
            store.log_audit(category="NEWS_SCRAPE_ERROR", severity="WARNING",
                            message="Thiếu một phần tin bổ sung.", details={"counts": {"CafeF": len(errors)}})
        print("News coverage", store.load_news().ticker.nunique(), flush=True)
        store.live_dir.rename(dest)
    print("Prepared", dest, pool_version(meta), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--version")
    args = parser.parse_args()
    source = get_radar_config().live_dir if args.version else Path(os.environ.get("RADAR_LIVE_DIR", PROJECT_ROOT / "data/live"))
    prepare(source.resolve(), args.candidates, args.version)
