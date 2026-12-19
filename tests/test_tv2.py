"""Chạy từ thư mục gốc với python -m unittest discover -s tests -v."""

from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.data_collection.process_market_data import align_and_compute_metrics
from src.data_collection.vnstock_loader import extract_trading_calendar
from src.evaluation.naive_random_walk import load_market
from src.evaluation.portfolio_backtest import evaluate_portfolio_performance, load_custom_predictions
from src.evaluation.protocol import split_by_date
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
        raw = pd.read_parquet(DATA / "raw/vnindex_ohlcv_raw.parquet").head(3)
        for bad in (raw.iloc[1:], pd.concat([raw, raw.iloc[:1]])):
            with self.assertRaises(ValueError):
                align_and_compute_metrics(bad, raw.time, "VNINDEX", "Market Index")

    def test_truncated_calendar_never_writes(self):
        raw = pd.read_parquet(DATA / "raw/vnindex_ohlcv_raw.parquet")
        with patch("src.data_collection.vnstock_loader.fetch_ohlcv", return_value=(raw, "fixture")), \
                patch.object(pd.DataFrame, "to_parquet") as save:
            with self.assertRaisesRegex(ValueError, "thiếu 33 phiên"):
                extract_trading_calendar("2020-01-01", "2025-12-31", "unused", "unused")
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
            graph = compute_raw_spillover_sequence(frame)["a_raw"][0]
            return row[load_market()["feature_names"]].to_numpy(float), graph

        before = inputs()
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
        grid = pd.read_csv(DATA / "processed/graph_grid_search.csv")
        keys = ["window_size", "top_k", "gamma"]
        self.assertEqual(len(grid[keys].drop_duplicates()), 45)
        best = grid.sort_values(["val_qlike", "val_rmse"]).iloc[0]
        for key in keys:
            self.assertEqual(graph[key], best[key])
        self.assertAlmostEqual(graph["validation_summary"]["val_qlike"], best.val_qlike)


class BacktestTests(unittest.TestCase):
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
