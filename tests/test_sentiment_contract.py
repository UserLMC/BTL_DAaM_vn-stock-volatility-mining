import unittest

import pandas as pd
import torch

from src.evaluation.sentiment_contract import build_sentiment, validate_sentiment
from src.radar.plugins import KeywordAspectSentimentV1


class SentimentContractTests(unittest.TestCase):
    def setUp(self):
        self.calendar = ["2025-02-28", "2025-03-03", "2025-03-04"]
        self.market = dict(cohort="study", dates=self.calendar[1:],
                           tickers=["A", "B"], sectors=["bank", "bank"])
        news = pd.DataFrame({
            "trading_date": self.calendar, "ticker": ["A"] * 3,
            "aspect": ["EARNINGS"] * 3, "sentiment_score": [0.5, -0.4, 1.0],
        })
        self.bundle = build_sentiment(news, self.market, self.calendar, KeywordAspectSentimentV1())

    def test_previous_session_and_direct_coverage(self):
        self.assertEqual(self.bundle["source_dates"], self.calendar[:-1])
        torch.testing.assert_close(self.bundle["sentiment"][:, 0, 0], torch.tensor([0.5, -0.4]))
        self.assertEqual(self.bundle["has_news"].tolist(), [[True, False], [True, False]])

    def test_reject_misaligned_and_invalid_inputs(self):
        for key, value in (("cohort", "preperiod"), ("tickers", ["B", "A"]),
                           ("source_dates", self.calendar[1:]), ("aspect_names", []),
                           ("sentiment", torch.full((2, 2, 4), float("nan"))),
                           ("has_news", torch.ones((2, 2), dtype=torch.bool))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_sentiment({**self.bundle, key: value}, self.market, self.calendar)
