"""Serve the frozen Preperiod study without touching the live store or fitting models."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import torch

from src.evaluation.protocol import score_predictions, split_by_date
from src.evaluation.sentiment_contract import validate_sentiment
from src.models.multimodal_st_gat import MODEL_NAME, PROVIDER, news_features
from src.spillover_graph.walk_forward import rank_results

from .config import PROJECT_ROOT, RadarConfig
from .market_graph import compute_spillover_analytics
from .mlflow_registry import predict_with_saved_st_gat
from .service import RadarService

ROOT = PROJECT_ROOT / "data/preperiod"
REPORTS = PROJECT_ROOT / "reports/preperiod"
RELEASE = ROOT / "release"
MANIFEST = RELEASE / "manifest.json"
CHECKPOINT = ROOT / "tensors/multimodal_st_gat.pt"
GRAPH_KEYS = ("window_size", "top_k", "gamma", "fevd_horizon")
BASELINES = {"HAR-RV": "har_rv", "GARCH(1,1)": "garch", "XGBoost": "xgboost"}
INPUTS = [
    CHECKPOINT, PROJECT_ROOT / "pipeline.toml", PROJECT_ROOT / "data/calendar/trading_calendar.csv",
    *(ROOT / "tensors" / name for name in (
        "market_tensors.pt", "graph_adj_tensors_v2.pt", "sentiment_tensors_v2.pt")),
    *(ROOT / "processed" / name for name in (
        "market_ohlcv_vol.parquet", "vnindex_ohlcv_vol.parquet", "selected_30_tickers.csv",
        "news_aligned.parquet", "trading_calendar.csv", "graph_grid_search.csv", "graph_walk_forward.csv", "stat_tests.csv")),
    *(REPORTS / name for name in (
        "multimodal_metrics.csv", "multimodal_predictions.csv", "baseline_metrics.csv")),
    PROJECT_ROOT / "reports/portfolio_backtest_metrics.csv",
    PROJECT_ROOT / "data/processed/portfolio_daily_nav.csv",
    RELEASE / "news_scores.parquet", RELEASE / "baselines.npz",
]


def fingerprints():
    def digest(path):
        data = path.read_bytes()
        if path.suffix in {".csv", ".toml"}:
            data = data.replace(b"\r\n", b"\n")
        return sha256(data).hexdigest()

    return {p.relative_to(PROJECT_ROOT).as_posix(): digest(p) for p in INPUTS}


def load_tensor(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_predictions(market, preds, row, split, name, tolerance=1e-6):
    period = split_by_date(market["dates"])[split]
    records = ((market["dates"][i], tk, preds[i, j])
               for i in range(period.start, period.stop)
               for j, tk in enumerate(market["tickers"]))
    scores = score_predictions(market, split, records)
    for key, value in scores.items():
        check(abs(value - row[key]) < tolerance, f"{name} lệch {key} trên {split}.")
    return scores


def read_release():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    check(manifest["format"] == 1 and manifest["cohort"] == "preperiod", "Sai phiên bản gói.")
    for name, digest in fingerprints().items():
        check(manifest["sha256"].get(name) == digest, f"Tệp khác bản công bố: {name}")

    market = load_tensor(ROOT / "tensors/market_tensors.pt")
    graph = load_tensor(ROOT / "tensors/graph_adj_tensors_v2.pt")
    sentiment = load_tensor(ROOT / "tensors/sentiment_tensors_v2.pt")
    bundle = load_tensor(CHECKPOINT)
    dates, tickers = market["dates"], market["tickers"]
    periods = split_by_date(dates)
    test = periods["test"]
    hp = bundle["hyperparams"]
    check(market["cohort"] == bundle["cohort"] == "preperiod", "Sai rổ.")
    check(hp["news_provider"] == sentiment["provider"] == PROVIDER, "Sai bộ chấm tin.")
    check(bundle["validation_end"] == dates[test.start - 1], "Sai mốc kết thúc Validation.")
    calendar = pd.read_csv(ROOT / "processed/trading_calendar.csv").trading_date.tolist()
    validate_sentiment(sentiment, market, calendar)
    for key in ("dates", "tickers", "sectors", "icb_codes"):
        check(graph[key] == market[key], f"Lệch trục đồ thị {key}.")
    grid = pd.read_csv(ROOT / "processed/graph_grid_search.csv", float_precision="round_trip")
    runs = pd.read_csv(ROOT / "processed/graph_walk_forward.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(grid, rank_results(runs), atol=1e-12, rtol=1e-12)
    winner = grid.iloc[0]
    check(winner["rank"] == 1 and winner.finalist and
          graph["validation_summary"]["total_runs"] == len(runs), "Sai kết quả chọn đồ thị hai vòng.")
    for key in GRAPH_KEYS:
        check(hp[key] == graph[key] == winner[key], f"Sai cấu hình {key}.")

    # Hold out the last input as the next session. No fitting, no future prices.
    news = news_features(sentiment)
    replay = dict(market, X_raw=market["X_raw"][:-1], X_next_raw=market["X_raw"][-1],
                  y=market["y"][:-1], A_t=graph["A_t"][:-1], A_next=graph["A_t"][-1],
                  news_features=news[:-1], news_next=news[-1])
    with torch.inference_mode():
        hist, last = predict_with_saved_st_gat(bundle, replay)
    predictions = np.vstack((hist, last))
    ref = pd.read_csv(REPORTS / "multimodal_predictions.csv")
    check(len(ref) == (test.stop - test.start) * len(tickers) and ref.cohort.eq("preperiod").all(),
          "Thiếu hoặc thừa dự báo Test.")
    expected = ref.pivot(index="trading_date", columns="ticker", values="pred_vol").loc[dates[test], tickers]
    error = float(np.abs(predictions[test] - expected.to_numpy()).max())
    check(error <= 1e-6, f"Dự báo khác bản công bố, sai lệch lớn nhất {error}.")
    metrics = {}
    table = pd.read_csv(REPORTS / "multimodal_metrics.csv")
    baseline_table = pd.read_csv(REPORTS / "baseline_metrics.csv")
    with np.load(RELEASE / "baselines.npz", allow_pickle=False) as saved:
        check(saved["dates"].tolist() == dates and saved["tickers"].tolist() == tickers, "Lệch trục đối chứng.")
        baselines = {name: saved[key] for name, key in BASELINES.items()}
    for split, prefix in (("validation", "val"), ("test", "test")):
        row = table[(table.model == MODEL_NAME) & (table.split == split)].iloc[0]
        check(row.cohort == "preperiod" and row.epoch == hp["best_epoch"]
              and all(row[k] == hp[k] for k in GRAPH_KEYS), "Sai cấu hình báo cáo.")
        verify_predictions(market, predictions, row, split, MODEL_NAME)
        metrics.update({f"{prefix}_{key}": float(row[key]) for key in ("qlike", "rmse", "mae")})
        for name, arr in baselines.items():
            row = baseline_table[(baseline_table.model == name) & (baseline_table.split == split)].iloc[0]
            verify_predictions(market, arr, row, split, name)
    portfolio = pd.read_csv(PROJECT_ROOT / "reports/portfolio_backtest_metrics.csv")
    check(portfolio.cohort.eq("preperiod").all() and portfolio.first_date.eq(dates[test.start]).all()
          and portfolio.last_date.eq(dates[test.stop - 1]).all(), "Sai kỳ đánh giá danh mục.")
    primary = portfolio[portfolio.strategy == MODEL_NAME]
    check(len(primary) == 1 and all(abs(primary.iloc[0][f"test_vol_{k}"] - metrics[f"test_{k}"]) < 1e-9
                                    for k in ("qlike", "rmse")), "Sai số danh mục khác báo cáo.")
    # Use the published predictions after parity checks to avoid platform rounding differences.
    predictions[test] = expected.to_numpy()
    window = {"cohort": "preperiod", "test_start": dates[test.start], "test_end": dates[-1],
              "n_predictions": len(ref), "sessions": len(dates[test]), "max_abs_error": error}
    meta = dict(model_name=MODEL_NAME, version=manifest["version"], alias="@champion",
                run_id=manifest["sha256"][CHECKPOINT.relative_to(PROJECT_ROOT).as_posix()][:16],
                hyperparams=hp, metrics=metrics, window=window, source="research")
    return market, graph, sentiment, predictions, baselines, meta


class ResearchRadar(RadarService):
    research_mode = True

    def __init__(self, folder: Path):
        super().__init__(RadarConfig(live_dir=folder, cohort="preperiod"))

    def ensure_ready(self):
        market, graph, sentiment, preds, baselines, meta = read_release()
        dates = market["dates"]
        self.store.ensure_schema()
        for name, dest in (("market_ohlcv_vol.parquet", self.store.ohlcv_path),
                           ("vnindex_ohlcv_vol.parquet", self.store.vnindex_path),
                           ("selected_30_tickers.csv", self.store.tickers_path)):
            copyfile(ROOT / "processed" / name, dest)
        self.registry.champion_dir.mkdir(exist_ok=True)
        copyfile(CHECKPOINT, self.registry.champion_dir / "checkpoint.pt")
        (self.registry.champion_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        articles = pd.read_parquet(ROOT / "processed/news_aligned.parquet")
        scores = pd.read_parquet(RELEASE / "news_scores.parquet")
        check(len(scores) == len(articles), "Lệch số lượng bài báo.")
        articles = articles.reset_index(drop=True)
        articles[scores.columns] = scores.reset_index(drop=True)
        articles["trading_date"] = articles.trading_date.dt.strftime("%Y-%m-%d")
        articles[articles.trading_date <= dates[-2]].to_parquet(self.store.news_path, index=False)

        # Forecast and spillover views end one session earlier than the scored backtest.
        adjacency = graph["A_t"].numpy()
        sector = graph["sector_spillover"].numpy()
        panel = dict(market, sector_names=graph["sector_names"], last_closed_date=dates[-2],
                     next_trading_date=dates[-1], **{k: graph[k] for k in GRAPH_KEYS})
        forecast = dict(panel, dates=dates[:-1], y=market["y"][:-1],
                        sector_spillover=sector[:-1], sector_spillover_next=sector[-1],
                        A_contagion=adjacency[:-1], A_contagion_next=adjacency[-1])
        daily = {k: sentiment[k].numpy() for k in ("sentiment", "news_count", "news_shock", "dispersion")}
        self.evaluation = dict(panel=panel, hist_preds=preds, baselines=baselines, champion_meta=meta,
                               challenger_meta=None, sent_panel=daily, next_pred=preds[-1])
        self.forecast = dict(self.evaluation, panel=forecast, hist_preds=preds[:-1],
                             baselines={k: a[:-1] for k, a in baselines.items()},
                             spill_latest=compute_spillover_analytics(forecast))
        self._materialize_paper(panel, preds)
        return {"status": "ready", "research": meta["window"]}

    def run_backtest_comparison(self, **kwargs):
        result = super().run_backtest_comparison(**kwargs)
        table = pd.read_csv(PROJECT_ROOT / "reports/portfolio_backtest_metrics.csv")
        result["published"] = json.loads(table.to_json(orient="records", double_precision=15))
        return result

    def get_ticker_detail(self, ticker, lookback=90):
        result = super().get_ticker_detail(ticker, lookback)
        data = self.evaluation["panel"]
        idx = data["tickers"].index(result["ticker"])
        result["test_realized_pct"] = float(data["y"][-1, idx]) * 100
        return result

    def _get_or_compute_state(self):
        return self.evaluation

    def _forecast_state(self):
        return self.forecast


def export_zip(destination: Path):
    """Portable source + exact input files only. Never include local databases or credentials."""
    read_release()
    files = [*INPUTS, MANIFEST, PROJECT_ROOT / "data/reference/candidate_universe.csv",
             PROJECT_ROOT / "requirements.txt", PROJECT_ROOT / "requirements/test.txt",
             PROJECT_ROOT / "requirements/demo.txt", PROJECT_ROOT / "src/data_collection/aspect_keywords.json",
             *PROJECT_ROOT.glob("src/**/*.py"), *(PROJECT_ROOT / "dashboard/web" / name for name in (
                 "app.js", "index.html", "styles.css", "vievolatility.svg", "vendor/plotly-2.35.2.min.js")),
             PROJECT_ROOT / "tests/test_research_release.py"]
    with ZipFile(destination, "x", compression=ZIP_DEFLATED) as archive:
        archive.write(RELEASE / "README.md", "VieVolatility/README.md")
        for path in files:
            if path.is_file():
                archive.write(path, "VieVolatility/" + path.relative_to(PROJECT_ROOT).as_posix())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Đóng gói bản demo ra ZIP mới")
    parser.add_argument("--verify", action="store_true", help="Chỉ đối chiếu checkpoint với báo cáo")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.export:
        export_zip(args.export)
    elif args.verify:
        print(json.dumps(read_release()[-1], ensure_ascii=False, indent=2))
    else:
        import uvicorn
        from .api import app, get_service
        with TemporaryDirectory(prefix="vievolatility-") as folder:
            service = ResearchRadar(Path(folder))
            app.dependency_overrides[get_service] = lambda: service
            try:
                uvicorn.run(app, host="127.0.0.1", port=args.port)
            finally:
                app.dependency_overrides.pop(get_service, None)


if __name__ == "__main__":
    main()
