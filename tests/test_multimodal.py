import unittest

import numpy as np
import pandas as pd
import torch

from src.evaluation.portfolio_backtest import SpilloverSTGAT, load_custom_predictions
from src.evaluation.protocol import score_predictions, split_by_date
from src.models.multimodal_st_gat import FullMultimodalSTGAT, MODEL_NAME, news_features
from src.radar.mlflow_registry import predict_with_saved_st_gat
from src.settings import PROJECT


class MultimodalTests(unittest.TestCase):
    def test_zero_news_and_opposite_signals(self):
        torch.manual_seed(42)
        base = SpilloverSTGAT(10, 2).eval()
        torch.manual_seed(42)
        model = FullMultimodalSTGAT(10, 2).eval()
        x = torch.randn(1, 2, 10, 10)
        adj = torch.eye(2).unsqueeze(0)
        har = torch.ones(1, 2, 3)
        news = torch.zeros(1, 2, 10, 8)
        with torch.no_grad():
            model.news_projection.weight[:, 0] = 1
            def forecast():
                return model(torch.cat([x, news], dim=-1), adj, har)
            torch.testing.assert_close(forecast(), base(x, adj, har))
            news[:, 0, -1, 0] = 1
            positive = forecast()
            news[:, 0, -1, 0] = -1
            negative = forecast()
            self.assertNotEqual(positive[0, 0], negative[0, 0])
            self.assertEqual(positive[0, 1], negative[0, 1])

    def test_saved_models_and_causal_forecasts(self):
        for cohort, folder in (("study", ""), ("preperiod", "preperiod")):
            with self.subTest(cohort=cohort):
                root = PROJECT / "data" / folder / "tensors"
                reports = PROJECT / "reports" / folder

                def load(name):
                    return torch.load(root / name, weights_only=True, map_location="cpu")

                market = load("market_tensors.pt")
                graph = load("graph_adj_tensors_v2.pt")
                news = news_features(load("sentiment_tensors_v2.pt"))
                bundle = load("multimodal_st_gat.pt")
                for key in ("gamma", "fevd_horizon", "window_size", "top_k"):
                    self.assertEqual(bundle["hyperparams"][key], graph[key])
                test = split_by_date(market["dates"])["test"]
                dates = market["dates"][test]
                tickers = market["tickers"]
                path = reports / "multimodal_predictions.csv"
                if cohort == "preperiod":
                    load_custom_predictions(path, dates, tickers)
                records = pd.read_csv(path)
                self.assertTrue(records.cohort.eq(cohort).all())
                scores = score_predictions(market, "test", zip(
                    records.trading_date, records.ticker, records.pred_vol))
                table = pd.read_csv(reports / "multimodal_metrics.csv")
                row = table[(table.split == "test") & (table.model == MODEL_NAME)].iloc[0]
                for key, value in scores.items():
                    self.assertAlmostEqual(value, row[key], places=9)

                # Replay the final test day as a next-session forecast.
                panel = dict(market, X_raw=market["X_raw"][:-1], X_next_raw=market["X_raw"][-1],
                             y=market["y"][:-1], A_t=graph["A_t"][:-1], A_next=graph["A_t"][-1],
                             news_features=news[:-1], news_next=news[-1])
                hist, last = predict_with_saved_st_gat(bundle, panel)
                expected = records.pivot(index="trading_date", columns="ticker", values="pred_vol")
                np.testing.assert_allclose(np.vstack([hist[test.start:], last]),
                                           expected.loc[dates, tickers], atol=1e-6)
                panel["news_next"] = news[-1].clone()
                panel["news_next"][:, 0] += 1
                unchanged, changed = predict_with_saved_st_gat(bundle, panel)
                np.testing.assert_allclose(hist, unchanged, equal_nan=True)
                self.assertGreater(np.max(abs(changed - last)), 1e-7)
                del panel["news_next"]
                with self.assertRaises(ValueError):
                    predict_with_saved_st_gat(bundle, panel)
