"""Paired price/graph and PhoBERT ST-GAT evaluation for STOCK_COHORT."""
import pandas as pd
import torch

from src.evaluation.protocol import split_by_date
from src.evaluation.sentiment_contract import validate_sentiment
from src.models.multimodal_st_gat import MODEL_NAME, PROVIDER, news_features
from src.radar.mlflow_registry import train_st_gat_bundle
from src.settings import COHORT, PROCESSED_DIR, PROJECT, REPORTS, TENSORS_DIR


def load_market_and_news():
    market = torch.load(TENSORS_DIR / "market_tensors.pt", map_location="cpu", weights_only=True)
    path = TENSORS_DIR / "sentiment_tensors_v2.pt"
    if not path.exists():
        # Isolated pipeline builds reuse the exported, lagged PhoBERT features.
        folder = PROJECT / ("data/preperiod" if COHORT == "preperiod" else "data")
        path = folder / "tensors" / path.name
    news = torch.load(path, map_location="cpu", weights_only=True)
    calendar = pd.read_csv(PROCESSED_DIR / "trading_calendar.csv").trading_date.tolist()
    validate_sentiment(news, market, calendar)
    if market["cohort"] != COHORT or news["provider"] != PROVIDER:
        raise ValueError("Sai rổ hoặc bộ chấm PhoBERT.")
    return market, news_features(news)


def load_panel():
    market, news = load_market_and_news()
    graph = torch.load(TENSORS_DIR / "graph_adj_tensors_v2.pt", map_location="cpu", weights_only=True)
    for key in ("dates", "tickers", "sectors", "icb_codes"):
        if graph[key] != market[key]:
            raise ValueError(f"Sai trục đồ thị {key}")
    panel = {**market, **{k: graph[k] for k in ("A_t", "top_k", "gamma", "window_size", "fevd_horizon")}}
    return panel, news


def main():
    panel, news = load_panel()
    periods = split_by_date(panel["dates"])
    metrics = []
    for name in ("ST-GAT (Price + Graph)", MODEL_NAME):
        if name == MODEL_NAME:
            panel["news_features"] = news
        result = train_st_gat_bundle(panel, periods)
        for split, key in (("validation", "val_metrics"), ("test", "test_metrics")):
            row = dict(cohort=COHORT, model=name, split=split, gamma=panel["gamma"],
                       fevd_horizon=panel["fevd_horizon"], window_size=panel["window_size"], top_k=panel["top_k"],
                       epoch=result["hyperparams"]["best_epoch"],
                       n=result["predictions"][periods[split]].size, **result[key])
            print(row, flush=True)
            metrics.append(row)

    test = periods["test"]
    keys = pd.MultiIndex.from_product([panel["dates"][test], panel["tickers"]],
                                      names=["trading_date", "ticker"])
    predictions = keys.to_frame(index=False)
    predictions["cohort"] = COHORT
    predictions["pred_vol"] = result["predictions"][test].ravel()
    checkpoint = {k: result[k] for k in ("state_dict", "scaler", "hyperparams")}
    checkpoint.update(cohort=COHORT, tickers=panel["tickers"], feature_names=panel["feature_names"],
                      validation_end=panel["dates"][test.start - 1])
    REPORTS.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, TENSORS_DIR / "multimodal_st_gat.pt")
    predictions.to_csv(REPORTS / "multimodal_predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(REPORTS / "multimodal_metrics.csv", index=False)


if __name__ == "__main__":
    main()
