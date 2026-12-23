"""Rebuild both cohorts offline. Publish only after every stage succeeds."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def build():
    import torch
    from src.settings import COHORT, REPORTS, TENSORS_DIR, PROCESSED_DIR, SETTINGS
    from src.data_collection import process_market_data, align_and_eda, eda_market_news
    from src.evaluation import naive_random_walk, validate_data, portfolio_backtest, multimodal
    from src.evaluation.protocol import split_by_date
    from src.models import price_baselines
    from src.spillover_graph import (build_market_features, build_spillover_graph,
                                     visualize_spillover, grid_search_and_centrality)

    torch.set_num_threads(1)
    REPORTS.mkdir(exist_ok=True, parents=True)
    process_market_data.main()
    if COHORT == "study":
        align_and_eda.main()
        eda_market_news.main()
    build_market_features.main()
    summary = validate_data.validate()
    build_spillover_graph.main()
    grid_search_and_centrality.main()
    visualize_spillover.main()
    market = naive_random_walk.load_market()
    for name in ("graph_adj_tensors.pt", "graph_adj_tensors_v2.pt"):
        graph = torch.load(TENSORS_DIR / name, weights_only=True, map_location="cpu")
        if any(graph[key] != market[key] for key in ("dates", "tickers", "sectors", "icb_codes")):
            raise ValueError(f"Lệch trục tensor {name}")
        for key in ("A_t", "A_static", "sector_spillover"):
            a = graph[key]
            if (not torch.isfinite(a).all() or (a < 0).any()
                    or (a.sum(-1) - 1).abs().max() > 1e-5):
                raise ValueError(f"Sai trọng số {name}/{key}")
    dates = market["dates"]
    summary["cohort"] = COHORT
    summary["settings"] = SETTINGS
    summary["splits"] = {
        name: dict(first=dates[sl.start], last=dates[sl.stop - 1], start=sl.start, stop=sl.stop,
                   sessions=sl.stop - sl.start, observations=int(market["observed"][sl].sum()))
        for name, sl in split_by_date(dates).items()
    }
    summary["graph"] = {**graph["validation_summary"], **{
        key: graph[key] for key in ("window_size", "top_k", "gamma", "fevd_horizon")}}
    summary["tickers"] = market["tickers"]
    (PROCESSED_DIR / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    naive_random_walk.main()
    price_baselines.main()
    multimodal.main()
    if COHORT == "preperiod":
        portfolio_backtest.main(["--custom-preds", str(REPORTS / "multimodal_predictions.csv"),
                                 "--custom-name", multimodal.MODEL_NAME])


def publish(stage, root, backup):
    installed = []
    try:
        for path in sorted(stage.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(stage)
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            previous = None
            if target.exists():
                previous = backup / relative
                previous.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, previous)
            path.replace(target)
            installed.append((target, previous))
    except BaseException:
        for target, previous in reversed(installed):
            if previous is None:
                target.unlink()
            else:
                previous.replace(target)
        raise


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "pipeline.toml")
    parser.add_argument("--check", action="store_true", help="Kiểm tra trọn quy trình, không xuất bản.")
    args = parser.parse_args()
    with TemporaryDirectory(dir=root, prefix=".build-") as folder:
        stage = Path(folder) / "outputs"
        for cohort in ("study", "preperiod"):
            env = dict(os.environ, STOCK_OUTPUT=str(stage), STOCK_COHORT=cohort,
                       STOCK_CONFIG=str(args.config.resolve()), MPLBACKEND="Agg",
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       PYTHONUTF8="1")
            subprocess.run([sys.executable, "-u", "-c", "from src.pipeline import build; build()"],
                           check=True, env=env, cwd=root)
        if not args.check:
            publish(stage, root, Path(folder) / "backup")


if __name__ == "__main__":
    main()
