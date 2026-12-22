"""Publish validated research tensors from one shared PhoBERT checkpoint."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch

from src.evaluation.sentiment_contract import build_sentiment
from src.pipeline import publish
from src.settings import PROJECT
from . import PhoBertABSA
from .encoder import ROOT, cache_features, corpus


def main():
    plugin = PhoBertABSA()
    texts = corpus().tokenized_text.tolist()
    features, _ = cache_features(texts)
    plugin.lookup = plugin.predict(features)
    plugin.lookup.index = texts
    with TemporaryDirectory(dir=PROJECT, prefix=".build-") as folder:
        stage = Path(folder) / "outputs"
        backup = Path(folder) / "backup"
        cache = stage / "data/absa/cache/scored.parquet"
        cache.parent.mkdir(parents=True)
        plugin.lookup.to_parquet(cache)
        for cohort, base in (("study", "data"), ("preperiod", "data/preperiod")):
            src = PROJECT / base
            market = torch.load(src / "tensors/market_tensors.pt", weights_only=True, map_location="cpu")
            if market["cohort"] != cohort:
                raise ValueError(f"Sai rổ {cohort}")
            calendar = pd.read_csv(src / "processed/trading_calendar.csv").trading_date.tolist()
            news = pd.read_parquet(src / "processed/news_aligned.parquet")
            bundle = build_sentiment(news, market, calendar, plugin)
            if not bundle["has_news"].any(dim=0).all():
                raise ValueError(f"Thiếu lịch sử tin trong {cohort}")
            output = stage / base / "tensors/sentiment_tensors_v2.pt"
            output.parent.mkdir(parents=True)
            torch.save(bundle, output)
            print(cohort, bundle["sentiment"].shape, int(bundle["news_count"].sum()))
        publish(stage, PROJECT, backup)


if __name__ == "__main__":
    main()
