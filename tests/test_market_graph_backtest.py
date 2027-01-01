"""Chạy từ thư mục gốc với python -m unittest discover -s tests -v."""

from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.data_collection.process_market_data import align_and_compute_metrics
from src.data_collection.reconcile import REF, prepare
from src.evaluation.naive_random_walk import load_market
from src.evaluation.portfolio_backtest import evaluate_portfolio_performance, load_custom_predictions
from src.evaluation.protocol import split_by_date
from src.models.price_baselines import BASELINE_MODELS
from src.spillover_graph.walk_forward import candidates, rank_results, walk_forward_folds
from src.spillover_graph import (
    build_ticker_features, compute_raw_spillover_sequence, compute_rsi,
    row_normalize, threshold_sparsify, topk_sparsify,
)

DATA = Path(__file__).resolve().parents[1] / "data"


class MarketTests(unittest.TestCase):
    def test_rsi_boundaries(self):
        values = pd.Series(np.arange(15, dtype=float))
        for prices, expected in [(values, 100), (-values, 0), (values * 0, 50)]:
            self.assertEqual(compute_rsi(prices).iloc[-1], expected)

    def test_duplicate_or_missing_first_price(self):
        raw = pd.read_parquet(REF / "candidates.parquet").query("ticker == 'VNINDEX'").head(3)
        for bad in (raw.iloc[1:], pd.concat([raw, raw.iloc[:1]])):
            with self.assertRaises(ValueError):
                align_and_compute_metrics(bad, raw.time, "VNINDEX", "Market Index")

    def test_truncated_calendar_never_writes(self):
        history = pd.read_parquet(REF / "candidates.parquet")
        added = pd.read_csv(DATA / "calendar/missing_sessions.csv").trading_date
        truncated = history[~((history.ticker == "VNINDEX") & history.time.isin(added))]
        with patch("pandas.read_parquet", return_value=truncated), \
                patch.object(pd.DataFrame, "to_parquet") as save, \
                patch.object(pd.DataFrame, "to_csv") as save_csv:
            with self.assertRaisesRegex(ValueError, "VNINDEX lệch lịch"):
                prepare()
            save_csv.assert_not_called()
            save.assert_not_called()

    def test_scaler_only_uses_training_dates(self):
        market = load_market()
        train = split_by_date(market["dates"])["train"]
        raw = market["X_raw"].numpy()
        mu, sd = raw[train].mean(0), raw[train].std(0)
        normalized = (raw - mu) / np.where(sd < 1e-6, 1.0, sd)
        np.testing.assert_allclose(market["X"], normalized, atol=1e-5)
        self.assertEqual(market["scaler_train_slice"], (train.start, train.stop))


class GraphTests(unittest.TestCase):
    def test_current_session_never_changes_inputs(self):
        frame = pd.read_parquet(DATA / "processed/market_ohlcv_vol.parquet")
        days = sorted(frame.trading_date.unique())
        frame = frame[frame.trading_date <= days[61]].copy()
        ticker = frame.ticker.iloc[0]

        def inputs():
            row = build_ticker_features(frame[frame.ticker == ticker]).iloc[60]
            graphs = [compute_raw_spillover_sequence(frame, window_size=w, fevd_horizon=h)["a_raw"][0]
                      for w in (30, 60) for h in (1, 5)]
            return row[load_market()["feature_names"]].to_numpy(float), *graphs

        before = inputs()
        self.assertFalse(np.allclose(before[1], before[-1]))
        frame.loc[frame.trading_date >= days[60], ["sigma_gk", "close", "volume"]] = 999
        for a, b in zip(before, inputs()):
            np.testing.assert_array_equal(a, b)

    def test_edges_and_isolated_nodes(self):
        adj = np.array([[9, 1, 2], [0, 0, 0], [4, 1, 9]])
        expected = row_normalize(np.array([[1, 0, 2], [0, 1, 0], [4, 0, 1]]))
        for result in (topk_sparsify(adj, 1), threshold_sparsify(adj, threshold=2)):
            np.testing.assert_allclose(result, expected)

    def test_graph_outputs_and_grid(self):
        market = load_market()
        for name in ("graph_adj_tensors.pt", "graph_adj_tensors_v2.pt"):
            graph = torch.load(DATA / "tensors" / name, weights_only=True)
            for key in ("dates", "tickers", "sectors"):
                self.assertEqual(graph[key], market[key])
            for key in ("A_t", "A_static", "sector_spillover"):
                a = graph[key].numpy()
                self.assertTrue(np.isfinite(a).all() and (a >= 0).all())
                self.assertTrue((np.diagonal(a, axis1=-2, axis2=-1) > 0).all())
                np.testing.assert_allclose(a.sum(-1), 1, atol=1e-5)

    def test_screening_does_not_compete_with_confirmed_scores(self):
        configs = list(candidates())
        self.assertEqual(len(configs), 17)
        self.assertEqual(sum(g == 1 for w, k, h, g in configs), 1)
        rows = []
        for i, (w, k, h, g) in enumerate(configs):
            for seed in ([42, 123, 2026] if i < 3 else [42]):
                for fold in (1, 2):
                    # All finalists score worse after confirmation than the fourth screening row.
                    score = i if seed == 42 else 100 - i
                    rows.append(dict(window_size=w, top_k=k, fevd_horizon=h, gamma=g, seed=seed,
                                     fold=fold, stage=1 if seed == 42 else 2,
                                     qlike=score, rmse=1., mae=1.))
        runs = pd.DataFrame(rows)
        grid = rank_results(runs.sample(frac=1, random_state=42))
        self.assertEqual(grid.screen_rank[:3].tolist(), [3, 2, 1])
        self.assertAlmostEqual(grid.iloc[0].val_qlike, (2 + 98 + 98) / 3)
        self.assertTrue(grid["rank"][3:].isna().all())
        with self.assertRaises(ValueError):
            rank_results(pd.concat([runs, runs.iloc[:1]]))
        with self.assertRaises(ValueError):
            rank_results(runs.assign(stage=1))
        wrong = runs.copy()
        wrong.loc[wrong.stage == 2, "top_k"] = 7
        with self.assertRaises(ValueError):
            rank_results(wrong)

    def test_walk_forward_selection(self):
        for root in (DATA, DATA / "preperiod"):
            graph = torch.load(root / "tensors/graph_adj_tensors_v2.pt", weights_only=True)
            grid = pd.read_csv(root / "processed/graph_grid_search.csv")
            runs = pd.read_csv(root / "processed/graph_walk_forward.csv")
            self.assertEqual(len(grid), len(list(candidates())))
            self.assertEqual(runs.stage.value_counts().to_dict(), {1: 34, 2: 12})
            self.assertEqual(grid.n_runs.tolist(), [6]*3 + [2]*14)
            self.assertEqual(set(grid.loc[grid.finalist, "screen_rank"]), {1, 2, 3})
            self.assertEqual(graph["validation_summary"]["total_runs"], 46)
            self.assertEqual(graph["validation_summary"]["method"], "two_stage_expanding_window")
            pd.testing.assert_frame_equal(grid, rank_results(runs), atol=1e-12, rtol=1e-12)
            with self.assertRaises(ValueError):
                rank_results(runs.iloc[:-1])
            best = grid.iloc[0]
            for key in ("window_size", "top_k", "gamma", "fevd_horizon"):
                self.assertEqual(graph[key], best[key])
            self.assertAlmostEqual(graph["validation_summary"]["val_qlike"], best.val_qlike)
            dates = graph["dates"]
            scored = []
            for fold, periods in enumerate(walk_forward_folds(dates), 1):
                train, stop, score = (periods[k] for k in ("train", "validation", "test"))
                self.assertEqual(stop.stop - stop.start, 105)
                self.assertEqual(score.stop - score.start, 106 if fold == 1 else 105)
                self.assertEqual(train.stop, stop.start)
                self.assertEqual(stop.stop, score.start)
                rows = runs[runs.fold == fold]
                for name, period in (("train", train), ("early_stop", stop), ("val", score)):
                    self.assertTrue(rows[name + "_start"].eq(dates[period.start]).all())
                    self.assertTrue(rows[name + "_end"].eq(dates[period.stop - 1]).all())
                scored.extend(dates[score])
            self.assertEqual(scored, dates[split_by_date(dates)["validation"]])


class BacktestTests(unittest.TestCase):
    def test_published_metrics_match_cohort_and_baselines(self):
        reports = DATA.parent / "reports"
        backtest = pd.read_csv(reports / "portfolio_backtest_metrics.csv").set_index(
            "strategy", verify_integrity=True)
        self.assertEqual(set(backtest.cohort), {"preperiod"})
        pd.testing.assert_frame_equal(backtest, pd.read_csv(
            DATA / "processed/portfolio_backtest_metrics.csv").set_index("strategy"))
        nav = pd.read_csv(DATA / "processed/portfolio_daily_nav.csv").set_index(
            "trading_date", verify_integrity=True)
        self.assertEqual(set(nav.columns), set(backtest.index))
        for cohort in ("study", "preperiod"):
            folder = Path() if cohort == "study" else Path("preperiod")
            market = torch.load(DATA / folder / "tensors/market_tensors.pt", weights_only=True)
            splits = split_by_date(market["dates"])
            for file, models in (("baseline_metrics.csv", set(BASELINE_MODELS)),
                                 ("naive_random_walk_metrics.csv", {"Naive Random Walk"})):
                metrics = pd.read_csv(reports / folder / file)
                self.assertEqual(set(metrics.cohort), {cohort})
                self.assertEqual(set(metrics.split), {"validation", "test"})
                for split, group in metrics.groupby("split"):
                    rows = group.set_index("model", verify_integrity=True)
                    days = market["dates"][splits[split]]
                    self.assertEqual(set(rows.index), models)
                    self.assertTrue(rows.n_predictions.eq(len(days) * len(market["tickers"])).all())
                    self.assertTrue(rows.first_date.eq(days[0]).all() and rows.last_date.eq(days[-1]).all())
                    if cohort == "preperiod" and split == "test" and file == "baseline_metrics.csv":
                        self.assertEqual(nav.index.tolist(), days)
                        self.assertTrue(backtest.first_date.eq(days[0]).all() and backtest.last_date.eq(days[-1]).all())
                        for name, col in (("qlike", "test_vol_qlike"), ("rmse", "test_vol_rmse")):
                            np.testing.assert_allclose(backtest.loc[rows.index, col], rows[name],
                                                       rtol=1e-7, atol=1e-12)

    def test_external_predictions_reject_study_tag(self):
        csv = StringIO("cohort,trading_date,ticker,pred_vol\nstudy,2025-03-03,A,0.02\n")
        with self.assertRaisesRegex(ValueError, "preperiod"):
            load_custom_predictions(csv, ["2025-03-03"], ["A"])

    def test_overnight_move_belongs_to_previous_weights(self):
        opens = np.array([[10., 10.], [12., 5.]])
        closes = np.array([[10., 10.], [12., 4.]])
        metrics, nav, dd = evaluate_portfolio_performance(np.eye(2), opens, closes)
        np.testing.assert_allclose(nav, [1., 1.2 * 0.8])
        np.testing.assert_allclose(dd, [0., -0.04], atol=1e-10)
        self.assertEqual(metrics["avg_daily_turnover_pct"], 150.)

    def test_external_predictions_require_exact_keys(self):
        def read(rows):
            data = StringIO("trading_date,ticker,pred_vol\n" + rows)
            return load_custom_predictions(data, ["2025-03-10"], ["A", "B"])

        valid = "2025-03-10,B,0.1\n2025-03-10,A,0.2\n"
        np.testing.assert_allclose(read(valid), [[0.2, 0.1]])
        for rows in (valid + valid, valid + "2025-03-11,A,0.1", valid.splitlines()[0],
                     valid.replace("0.1", "-1"), valid.replace("0.1", "inf")):
            with self.assertRaises(ValueError):
                read(rows)
