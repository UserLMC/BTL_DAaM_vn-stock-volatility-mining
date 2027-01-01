"""Screen and confirm W, k, H and gamma on expanding ST-GAT validation folds."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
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
                          PROCESSED_DIR, WINDOW_SIZE, WINDOW_GRID, TOP_K_GRID, SHORTLIST_SIZE)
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


KEYS = ["window_size", "top_k", "fevd_horizon", "gamma"]


def candidates():
    for gamma in GRAPH["gamma"]:
        if gamma == 1:
            # Metadata for the descriptive spillover views only. A_static ignores W, k, H.
            yield WINDOW_SIZE, min(TOP_K_GRID), FEVD_HORIZON, gamma
        else:
            for w, k, h in product(WINDOW_GRID, TOP_K_GRID, HORIZONS):
                yield w, k, h, gamma


@lru_cache(maxsize=1)
def search_data():
    torch.set_num_threads(1)
    market, news = load_market_and_news()
    end = split_by_date(market["dates"])["validation"].stop
    panel = {key: market[key][:end] for key in ("dates", "X_raw", "y", "observed")}
    for key in ("tickers", "sectors", "icb_codes", "feature_names"):
        panel[key] = market[key]
    panel["news_features"] = news[:end]
    frame = pd.read_parquet(PROCESSED_DIR / "market_ohlcv_vol.parquet")
    return panel, frame[frame.trading_date <= panel["dates"][-1]], list(walk_forward_folds(market["dates"]))


@lru_cache(maxsize=4)
def graph_for_window_horizon(window, horizon):
    panel, frame, _ = search_data()
    seq = compute_raw_spillover_sequence(frame, window, horizon)
    for key in ("dates", "tickers", "sectors", "icb_codes"):
        if seq[key] != panel[key]:
            raise ValueError(f"Lệch trục {key} khi chọn đồ thị.")
    return seq["a_static"], seq["a_raw"]


def evaluate(task):
    (window, top_k, horizon, gamma), fold, seed = task
    panel, _, folds = search_data()
    periods = folds[fold]
    static, raw = graph_for_window_horizon(window, horizon)
    dynamic = topk_sparsify(raw, top_k)
    adjacency = blend_static_dynamic_graph(static, dynamic, gamma)
    inputs = dict(panel, window_size=window, top_k=top_k,
                  A_t=torch.from_numpy(adjacency), gamma=gamma, fevd_horizon=horizon)
    # The trainer calls the held-out block 'test'. Here it is a validation subperiod.
    result = train_st_gat_bundle(inputs, periods, seed=seed)
    dates = panel["dates"]
    score = periods["test"]
    return dict(stage=1 if seed == SEEDS[0] else 2, window_size=window, top_k=top_k, fevd_horizon=horizon,
                gamma=gamma, fold=fold + 1, seed=seed, train_start=dates[periods["train"].start],
                train_end=dates[periods["train"].stop - 1], early_stop_start=dates[periods["validation"].start],
                early_stop_end=dates[score.start - 1], val_start=dates[score.start], val_end=dates[score.stop - 1],
                epoch=result["hyperparams"]["best_epoch"], **result["test_metrics"])


def _check(rows, configs, seeds):
    expected = {(*cfg, f, s) for cfg, f, s in product(configs, range(1, FOLDS + 1), seeds)}
    actual = set(rows[KEYS + ["fold", "seed"]].itertuples(index=False, name=None))
    if (actual != expected or len(rows) != len(expected)
            or not np.isfinite(rows[["qlike", "rmse", "mae"]]).all().all()):
        raise ValueError("Kết quả thiếu, trùng hoặc sai cấu hình.")


def screen(rows):
    _check(rows, candidates(), [SEEDS[0]])
    scores = rows.groupby(KEYS, as_index=False).agg(
        screen_qlike=("qlike", "mean"), screen_rmse=("rmse", "mean"))
    scores = scores.sort_values(["screen_qlike", "screen_rmse", *KEYS]).reset_index(drop=True)
    scores["screen_rank"] = np.arange(1, len(scores) + 1)
    return scores


def shortlist(scores):
    return list(scores.head(SHORTLIST_SIZE)[KEYS].itertuples(index=False, name=None))


def rank_results(runs):
    if not runs.stage.isin([1, 2]).all():
        raise ValueError("Sai vòng chọn đồ thị.")
    scores = screen(runs[runs.stage == 1])
    finalists = shortlist(scores)
    _check(runs[runs.stage == 2], finalists, SEEDS[1:])
    grid = runs.groupby(KEYS, as_index=False).agg(
        val_qlike=("qlike", "mean"), val_rmse=("rmse", "mean"), val_mae=("mae", "mean"),
        n_runs=("seed", "size")).merge(scores, on=KEYS, validate="one_to_one")
    grid["finalist"] = grid.screen_rank <= SHORTLIST_SIZE
    # Only finalists have a final rank. Other rows retain their screening scores.
    grid = grid.sort_values(["finalist", "val_qlike", "val_rmse", *KEYS],
                            ascending=[False] + [True] * (2 + len(KEYS))).reset_index(drop=True)
    grid.insert(0, "rank", pd.Series(range(1, SHORTLIST_SIZE + 1), dtype=float))
    return grid


def run_search():
    workers = int(os.environ.get("STOCK_WORKERS", "1"))
    rows = []
    total = FOLDS * (len(list(candidates())) + SHORTLIST_SIZE * (len(SEEDS) - 1))
    pool = ProcessPoolExecutor(max_workers=workers) if workers != 1 else nullcontext()
    with pool as executor:
        run = executor.map if executor else map
        for seeds in (SEEDS[:1], SEEDS[1:]):
            configs = sorted(candidates()) if not rows else shortlist(screen(pd.DataFrame(rows)))
            tasks = product(configs, range(FOLDS), seeds)
            for row in run(evaluate, tasks):
                rows.append(row)
                print(f"{COHORT} {len(rows)}/{total} W={row['window_size']} k={row['top_k']} "
                      f"H={row['fevd_horizon']} gamma={row['gamma']} fold={row['fold']} "
                      f"seed={row['seed']} QLIKE={row['qlike']:.6f}", flush=True)
    runs = pd.DataFrame(rows)
    return rank_results(runs), runs
