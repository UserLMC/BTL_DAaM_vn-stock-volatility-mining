import unittest

import pandas as pd
import torch

from src.radar.plugins import ASPECT_NAMES
from src.sentiment_absa import PhoBertABSA
from src.sentiment_absa.encoder import ROOT, corpus
from src.sentiment_absa.labels import weak_labels
from src.sentiment_absa.model import aspect_scores
from src.settings import PROJECT


class AspectTests(unittest.TestCase):
    def test_opposite_polarities_and_absence(self):
        self.assertEqual(weak_labels("Lợi nhuận tăng mạnh nhưng chủ tịch bị khởi tố"), [3, 0, 1, 0])
        logits = torch.eye(4)[[3, 0, 1, 2]].unsqueeze(0) * 6
        scores = aspect_scores(logits)[0]
        self.assertGreater(scores[0], 0.9)
        self.assertLess(scores[2], -0.9)
        self.assertEqual(scores[[1, 3]].tolist(), [0, 0])

    def test_checkpoint_and_daily_multi_aspect_panel(self):
        plugin = PhoBertABSA()
        self.assertEqual(plugin.predict(torch.zeros(1, 768)).shape, (1, 6))
        row = dict(trading_date="2025-01-02", ticker="A", aspect="EARNINGS", sentiment_score=0.7)
        for name, score in zip(ASPECT_NAMES, [0.7, 0, -0.5, 0]):
            row[f"score_{name}"] = score
        panel = plugin.build_daily_panel(pd.DataFrame([row]), ["2025-01-02"], ["A"], ["steel"])
        self.assertAlmostEqual(panel["sentiment"][0, 0, 2], -0.5)

    def test_supplement_coverage_and_keys(self):
        folder = PROJECT / "data/preperiod/processed"
        news = pd.read_parquet(folder / "news_aligned.parquet")
        sessions = pd.read_csv(folder / "trading_calendar.csv").trading_date
        self.assertTrue(news.trading_date.dt.strftime("%Y-%m-%d").isin(sessions).all())
        self.assertFalse(news.duplicated(["ticker", "url"]).any())
        self.assertFalse(news.duplicated(["ticker", "title_clean"]).any())
        for ticker in ("HAX", "HT1", "ITD", "MBS", "NLG"):
            selected = news.loc[news.ticker == ticker]
            self.assertEqual(set(selected.trading_date.dt.year), set(range(2020, 2026)))
            self.assertTrue(selected.url.str.startswith("https://cafef.vn/").all())

    def test_review_titles_held_out(self):
        review = pd.read_csv(ROOT / "review.csv")
        merged = review.merge(corpus(), on=["title", "url"], validate="one_to_one")
        self.assertEqual(len(merged), len(review))
        self.assertTrue(merged.trading_date.ge("2024-01-01").all())
        self.assertTrue(merged.tokenized_text.is_unique)
