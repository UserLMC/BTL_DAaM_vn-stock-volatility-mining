import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.data_collection.reconcile import (
    REF, check_transfers, invalid_ohlc, reconcile_prices, select_preperiod,
)
from src.evaluation.protocol import split_by_date
from src.pipeline import publish
from src.settings import PROJECT, WINDOW_SIZE


DATA = PROJECT / "data"


class ReviewTests(unittest.TestCase):
    def test_dnse_reference_covers_both_cohorts(self):
        keys = ["ticker", "time"]
        cols = ["open", "high", "low", "close"]
        expected = pd.concat([
            pd.read_csv(folder / "processed/ohlc_corrections.csv")
            for folder in (DATA, DATA / "preperiod")
        ])[keys + ["dnse_" + col for col in cols]].drop_duplicates()
        expected.columns = keys + cols
        evidence = pd.read_csv(REF / "dnse_ohlc.csv")
        pd.testing.assert_frame_equal(
            evidence.set_index(keys, verify_integrity=True).sort_index(),
            expected.set_index(keys, verify_integrity=True).sort_index(),
            check_exact=True,
        )

    def test_unverified_price_and_missing_bar_fail(self):
        bad = pd.DataFrame([dict(ticker="A", time="2020-01-02", open=10, high=8, low=7, close=8)])
        with self.assertRaises(ValueError):
            reconcile_prices(bad, bad, bad)
        with self.assertRaisesRegex(ValueError, "chưa xác minh"):
            check_transfers(bad, ["A"], ["2020-01-02", "2020-01-03"], pd.DataFrame())

    def test_calendar_news_and_transfers(self):
        processed = DATA / "processed"
        calendar = pd.read_csv(processed / "trading_calendar.csv")
        missing = pd.read_csv(DATA / "tv2_calendar/missing_sessions.csv")
        old = pd.read_csv(REF / "dnse_calendar.csv").trading_date
        self.assertEqual(len(old), 1466)
        self.assertTrue(old.isin(calendar.trading_date).all())
        added = calendar.trading_date[~calendar.trading_date.isin(old)]
        self.assertEqual(added.tolist(), missing.trading_date.tolist())
        self.assertEqual(len(added), 33)
        moved = pd.read_csv(processed / "news_reassigned.csv")
        self.assertTrue(moved.url.is_unique)
        self.assertEqual(len(moved), 164)
        self.assertTrue(moved.trading_date.isin(added).all())
        self.assertTrue((moved.previous_date > moved.trading_date).all())

        prices = pd.read_parquet(processed / "market_ohlcv_vol.parquet")
        index = pd.read_parquet(processed / "vnindex_ohlcv_vol.parquet")
        self.assertFalse(invalid_ohlc(pd.concat([prices, index])).any())
        self.assertEqual(len(prices[prices.trading_date.isin(added) & ~prices.is_imputed]), 990)
        self.assertEqual(prices[prices.is_imputed].groupby("ticker").size().to_dict(), {"CTR": 6, "VND": 6})
        self.assertTrue(prices.loc[prices.is_imputed, "volume"].eq(0).all())
        self.assertEqual(prices.is_resumption.sum(), 3)
        self.assertLess(prices.loc[prices.ticker == "CTR", "log_return"].abs().max(), .2)
        expected = np.log(prices.close / prices.groupby("ticker").close.shift(1))
        np.testing.assert_allclose(prices.log_return[expected.notna()], expected.dropna())
        changes = pd.read_csv(processed / "ohlc_corrections.csv")
        self.assertEqual(len(changes), 7)
        np.testing.assert_allclose(changes.vietcap_close, changes.final_close)
        self.assertEqual(len(pd.concat([prices, index]).query("data_source == 'vietcap+cafef'")), 7)

    def test_future_cannot_change_membership(self):
        history = pd.read_parquet(REF / "candidates.parquet")
        before = select_preperiod(history, "2020-01-02")
        history.loc[history.time >= "2020-01-01", ["volume", "close"]] = 1
        pd.testing.assert_frame_equal(before, select_preperiod(history, "2020-01-02"))
        selected = pd.read_csv(DATA / "preperiod/processed/selected_30_tickers.csv")
        self.assertEqual(before.loc[before.selected, "ticker"].tolist(), selected.ticker.tolist())
        self.assertEqual(len(selected), 30)
        self.assertTrue(selected.selection_end.lt("2020-01-01").all())

    def test_both_cohorts_use_reference_icb(self):
        icb = pd.read_csv(REF / "icb.csv", dtype=str).set_index("ticker").icbCode2
        for folder in (DATA, DATA / "preperiod"):
            tensor = folder / "tensors"
            market = torch.load(tensor / "market_tensors.pt", weights_only=True)
            codes = icb.loc[market["tickers"]].to_numpy()
            for name in ("graph_adj_tensors.pt", "graph_adj_tensors_v2.pt"):
                graph = torch.load(tensor / name, weights_only=True)
                self.assertEqual(graph["icb_codes"], codes.tolist())
                np.testing.assert_array_equal(graph["A_static_binary"], codes[:, None] == codes)
                self.assertEqual(graph["dates"], market["dates"])
            summary = json.loads((folder / "processed/run_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(market["dates"]), 1499 - 1 - WINDOW_SIZE)
            self.assertEqual(summary["splits"]["train"]["observations"], 29538)
            self.assertEqual(int((~market["observed"]).sum()), 12)
            self.assertTrue(market["observed"][split_by_date(market["dates"])["validation"].start:].all())

    def test_split_recomputes_and_rejects_malformed_dates(self):
        for size in (1405, 1438, 1580):
            days = pd.bdate_range("2018-01-01", periods=size).strftime("%Y-%m-%d").tolist()
            splits = split_by_date(days)
            self.assertEqual(splits["train"].stop, 30 + (size - 30) * 70 // 100)
            self.assertEqual(sum((days[v] for v in splits.values()), []), days)
        for bad in (days[:10], days[::-1], days + days[-1:], ["2017-12-31"] + days):
            with self.assertRaises(ValueError):
                split_by_date(bad)

    def test_failed_publication_restores_old_files(self):
        with TemporaryDirectory(dir=PROJECT) as temp:
            root = Path(temp)
            stage = root / "stage"
            stage.mkdir()
            (root / "one").write_text("old")
            for name in ("one", "two"):
                (stage / name).write_text("new")
            replace = Path.replace

            def fail_second(src, target):
                if src == stage / "two":
                    raise OSError("locked")
                return replace(src, target)

            with patch.object(Path, "replace", fail_second), self.assertRaises(OSError):
                publish(stage, root, root / "backup")
            self.assertEqual((root / "one").read_text(), "old")
            self.assertFalse((root / "two").exists())
