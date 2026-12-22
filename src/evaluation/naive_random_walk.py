"""Từ thư mục gốc: python -m src.evaluation.naive_random_walk"""

import csv
from src.settings import COHORT, ROOT, REPORTS, TENSORS_DIR

import torch

from .protocol import score_predictions, split_by_date




def load_market():
    market = torch.load(TENSORS_DIR / "market_tensors.pt", map_location="cpu", weights_only=True)
    if market.get("cohort") != COHORT:
        raise ValueError(f"Tensor thị trường không thuộc rổ {COHORT}.")
    return market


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
        results.append(dict(model="Naive Random Walk", cohort=market["cohort"], split=split,
                            first_date=dates[period.start], last_date=dates[period.stop - 1],
                            n_predictions=(period.stop - period.start) * len(tickers),
                            **scores))
    return results


def main():
    results = evaluate(load_market())
    path = REPORTS / "naive_random_walk_metrics.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for row in results:
        print(row)


if __name__ == "__main__":
    main()
