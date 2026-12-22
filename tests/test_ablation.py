import unittest

import numpy as np
import pandas as pd
import torch

from src.evaluation.ablation import DESIGN, SEEDS, UngatedSTGAT, graph_set, select_news
from src.evaluation.ablation_stats import (
    COHORTS, OUT, PAIRS, block_indices, evaluate, holm, losses, paired_test, score_cohort,
)
from src.evaluation.protocol import EPS_VOL, score_predictions, split_by_date
from src.settings import PROJECT


class AblationTests(unittest.TestCase):
    def test_controls(self):
        features = torch.arange(1, 9).float().reshape(1, 1, 8)
        self.assertEqual(select_news(features, "volume").flatten().tolist(),
                         [0, 0, 0, 0, 5, 6, 0, 8])
        self.assertEqual(select_news(features, "sentiment").flatten().tolist(),
                         [1, 2, 3, 4, 0, 0, 0, 0])
        self.assertEqual(select_news(features, "all").sum(), 36)
        static = torch.eye(2)
        dynamic = torch.stack([static, static.flip(0)])
        graphs = graph_set(dict(A_t=static.expand_as(dynamic), A_static=static,
                                A_spillover_sparse=dynamic))
        torch.testing.assert_close(graphs["mixed"][1], torch.full((2, 2), 0.5))
        torch.testing.assert_close(graphs["self"][1], torch.eye(2))
        model = UngatedSTGAT(10, n_nodes=2, dropout=0).eval()
        with torch.no_grad():
            model.news_projection.weight.fill_(0.1)
            args = (torch.ones(1, 2, 10, 18), static[None], torch.ones(1, 2, 3))
            pred = model(*args)
            model.gate.weight.fill_(float("nan"))
            torch.testing.assert_close(model(*args), pred)

    def test_paired_statistics(self):
        indices = block_indices(40, block=5, draws=500)
        np.testing.assert_array_equal(np.diff(indices[:, :5], axis=1) % 40, 1)
        diff = np.random.default_rng(4).normal(size=(3, 40))
        a = paired_test(diff, indices)
        b = paired_test(-diff, indices)
        self.assertAlmostEqual(a["dm"], -b["dm"])
        self.assertAlmostEqual(a["p"], b["p"])
        self.assertAlmostEqual(a["ci_low"], -b["ci_high"])
        self.assertEqual(paired_test(diff * 0, indices)["p"], 1)
        np.testing.assert_allclose(holm([0.04, 0.01, 0.03, 0.8]), [0.09, 0.04, 0.09, 0.8])
        loss, _ = losses(np.array([0.0]), np.array([EPS_VOL]))
        self.assertEqual(loss[0], 0)
        with self.assertRaises(ValueError):
            losses(np.ones(1), np.array([np.nan]))

    def test_published_results(self):
        frames = {c: pd.read_parquet(OUT / f"{c}.parquet") for c in COHORTS}
        tables = evaluate(frames)
        for name, expected in tables.items():
            pd.testing.assert_frame_equal(pd.read_csv(OUT / f"{name}.csv"), expected,
                                          check_exact=False, atol=1e-10, rtol=1e-9)
        metrics = tables["metrics"]
        self.assertEqual(len(metrics), len(DESIGN) * len(SEEDS) * 2 * len(COHORTS))
        self.assertEqual(len(tables["comparisons"]), len(PAIRS) * len(COHORTS))
        for cohort, frame in frames.items():
            folder = "" if cohort == "study" else "preperiod"
            market = torch.load(PROJECT / "data" / folder / "tensors/market_tensors.pt",
                                weights_only=True, map_location="cpu")
            damaged = frame.copy()
            damaged.loc[1, "date"] = damaged.loc[0, "date"]
            with self.assertRaisesRegex(ValueError, "trùng dự báo"):
                score_cohort(cohort, market, None, damaged)
            test = split_by_date(market["dates"])["test"]
            full = frame.query("seed == 42 and variant == 'full' and split == 'test'")
            self.assertEqual(full.date.tolist(), market["dates"][test])
            scores = score_predictions(market, "test", (
                (day, ticker, value) for day, row in zip(full.date, full[market["tickers"]].values)
                for ticker, value in zip(market["tickers"], row)))
            selected = metrics.query("cohort == @cohort and seed == 42 and variant == 'full' and split == 'test'")
            for key, value in scores.items():
                self.assertAlmostEqual(value, selected[key].item(), places=10)
