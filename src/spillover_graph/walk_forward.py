"""Choose the FEVD horizon and graph blend on expanding ST-GAT validation folds."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
import os

import numpy as np
import pandas as pd
import torch

from src.evaluation.protocol import split_by_date
from src.evaluation.multimodal import load_market_and_news
from src.radar.mlflow_registry import train_st_gat_bundle
from src.settings import (COHORT, FEVD_HORIZON, FOLDS, GRAPH, HORIZONS, SEEDS,
                          PROCESSED_DIR, SELECTION_TOP_K, SELECTION_WINDOW)
from .graph_refinement import blend_static_dynamic_graph, compute_raw_spillover_sequence, topk_sparsify


def walk_forward_folds(dates):
    """Reserve the preceding block for early stopping. Only score the next block."""
    split = split_by_date(dates)
    validation = split["validation"]
    size = (validation.stop - validation.start) // FOLDS
    if size < 1 or validation.start - size <= split["train"].start:
        raise ValueError("Không đủ lịch sử để chia các giai đoạn walk-forward.")
    for block in np.array_split(np.arange(validation.start, validation.stop), FOLDS):
        start, stop = int(block[0]), int(block[-1]) + 1
        yield dict(train=slice(split["train"].start, start - size),
                   validation=slice(start - size, start), test=slice(start, stop))


def candidates():
    for gamma in GRAPH["gamma"]:
        # A purely static adjacency is identical for every H.
        for horizon in ([FEVD_HORIZON] if gamma == 1 else HORIZONS):
            yield horizon, gamma


@lru_cache(maxsize=1)
def search_data():
    torch.set_num_threads(1)
    market, news = load_market_and_news()
    end = split_by_date(market["dates"])["validation"].stop
    panel = {key: market[key][:end] for key in ("dates", "X_raw", "y", "observed")}
    for key in ("tickers", "sectors", "icb_codes", "feature_names"):
        panel[key] = market[key]
    panel.update(news_features=news[:end], window_size=SELECTION_WINDOW,
                 top_k=SELECTION_TOP_K)
    frame = pd.read_parquet(PROCESSED_DIR / "market_ohlcv_vol.parquet")
    return panel, frame[frame.trading_date <= panel["dates"][-1]], list(walk_forward_folds(market["dates"]))


@lru_cache(maxsize=2)
def graph_for_horizon(horizon):
    panel, frame, _ = search_data()
    seq = compute_raw_spillover_sequence(frame, SELECTION_WINDOW, horizon)
    for key in ("dates", "tickers", "sectors", "icb_codes"):
        if seq[key] != panel[key]:
            raise ValueError(f"Lệch trục {key} khi chọn đồ thị.")
    return seq["a_static"], topk_sparsify(seq["a_raw"], SELECTION_TOP_K)


def evaluate(task):
    horizon, gamma, fold, seed = task
    panel, _, folds = search_data()
    periods = folds[fold]
    static, dynamic = graph_for_horizon(horizon)
    adjacency = blend_static_dynamic_graph(static, dynamic, gamma)
    inputs = dict(panel, A_t=torch.from_numpy(adjacency), gamma=gamma, fevd_horizon=horizon)
    # The trainer calls the held-out block 'test'. Here it is a validation subperiod.
    result = train_st_gat_bundle(inputs, periods, seed=seed)
    dates = panel["dates"]
    score = periods["test"]
    return dict(window_size=SELECTION_WINDOW, top_k=SELECTION_TOP_K, fevd_horizon=horizon,
                gamma=gamma, fold=fold + 1, seed=seed, train_start=dates[periods["train"].start],
                train_end=dates[periods["train"].stop - 1], early_stop_start=dates[periods["validation"].start],
                early_stop_end=dates[score.start - 1], val_start=dates[score.start], val_end=dates[score.stop - 1],
                epoch=result["hyperparams"]["best_epoch"], **result["test_metrics"])


def rank_results(runs):
    keys = ["window_size", "top_k", "fevd_horizon", "gamma"]
    expected = set(product(candidates(), range(1, FOLDS + 1), SEEDS))
    actual = {((r.fevd_horizon, r.gamma), r.fold, r.seed) for r in runs.itertuples()}
    if (actual != expected or len(runs) != len(expected)
            or not runs.window_size.eq(SELECTION_WINDOW).all() or not runs.top_k.eq(SELECTION_TOP_K).all()
            or not np.isfinite(runs[["qlike", "rmse", "mae"]]).all().all()):
        raise ValueError("Kết quả walk-forward thiếu, trùng hoặc sai cấu hình.")
    grid = runs.groupby(keys, as_index=False).agg(
        val_qlike=("qlike", "mean"), val_rmse=("rmse", "mean"), val_mae=("mae", "mean"),
        n_runs=("seed", "size"))
    grid = grid.sort_values(["val_qlike", "val_rmse", "gamma", "fevd_horizon"]).reset_index(drop=True)
    grid.insert(0, "rank", np.arange(1, len(grid) + 1))
    return grid


def run_search():
    tasks = [(h, g, f, s) for (h, g), f, s in product(sorted(candidates()), range(FOLDS), SEEDS)]
    workers = int(os.environ.get("STOCK_WORKERS", "1"))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for i, row in enumerate(executor.map(evaluate, tasks), 1):
            rows.append(row)
            print(f"{COHORT} {i}/{len(tasks)} H={row['fevd_horizon']} gamma={row['gamma']} "
                  f"fold={row['fold']} seed={row['seed']} QLIKE={row['qlike']:.6f}", flush=True)
    runs = pd.DataFrame(rows)
    return rank_results(runs), runs
