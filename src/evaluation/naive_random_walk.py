"""Từ thư mục gốc: python -m src.evaluation.naive_random_walk"""

import csv
from pathlib import Path

import torch

from .protocol import score_predictions, split_by_date

ROOT = Path(__file__).resolve().parents[2]


def load_market():
    return torch.load(ROOT / "data/tensors/market_tensors.pt",
                      map_location="cpu", weights_only=True)


def evaluate(market):
    """Dự báo trước giờ mở cửa bằng biến động thực tế của phiên trước."""
    dates, tickers, labels = market["dates"], market["tickers"], market["y"]
    periods = split_by_date(dates)
    results = []
    for split in ("validation", "test"):
        period = periods[split]
        predictions = (
            (dates[i], ticker, labels[i - 1][j])
            for i in range(period.start, period.stop)
            for j, ticker in enumerate(tickers)
        )
        scores = score_predictions(market, split, predictions)
        results.append(dict(model="Naive Random Walk", split=split,
                            n_predictions=(period.stop - period.start) * len(tickers),
                            **scores))
    return results


def main():
    results = evaluate(load_market())
    path = ROOT / "reports/week1_naive_metrics.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for row in results:
        print(row)


if __name__ == "__main__":
    main()
