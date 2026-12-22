"""Inference provider for the four financial aspects."""
from functools import cached_property, lru_cache
from importlib.util import find_spec
import os

import pandas as pd
import torch

from src.radar.plugins import ASPECT_NAMES, SCORE_COLUMNS, KeywordAspectSentimentV1
from .encoder import BACKBONE, CHECKPOINT, REVISION, ROOT, Encoder
from .labels import CLASSES
from .model import AspectModel, aspect_scores


class PhoBertABSA(KeywordAspectSentimentV1):
    plugin_name = "phobert_absa_v2"
    is_phobert = True

    def __init__(self):
        super().__init__()
        saved = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
        if (saved["revision"] != REVISION or saved["aspects"] != list(ASPECT_NAMES)
                or saved["classes"] != list(CLASSES)):
            raise ValueError("Checkpoint không khớp từ điển nhãn hoặc backbone.")
        self.model = AspectModel()
        self.model.load_state_dict(saved["state"])
        self.model.eval()

    @cached_property
    def encoder(self):
        return Encoder()

    @torch.no_grad()
    def predict(self, features):
        logits = self.model(features)
        scores = aspect_scores(logits)
        relevance = 1 - logits.softmax(-1)[..., 0]
        active_aspects = logits.argmax(-1).ne(0)
        primary = relevance.masked_fill(~active_aspects, -1).argmax(-1)
        result = pd.DataFrame(scores.numpy(), columns=SCORE_COLUMNS)
        present = active_aspects.any(-1)
        result["aspect"] = [ASPECT_NAMES[i] if active else "NONE"
                            for i, active in zip(primary.tolist(), present.tolist())]
        result["sentiment_score"] = scores.gather(1, primary[:, None]).flatten().numpy()
        return result

    @cached_property
    def lookup(self):
        path = ROOT / "cache/scored.parquet"
        if path.exists() and path.stat().st_mtime_ns >= CHECKPOINT.stat().st_mtime_ns:
            return pd.read_parquet(path)
        return pd.DataFrame()

    def annotate_news_frame(self, news_df):
        from src.data_collection.clean_news import normalize_text, tokenize_vi
        if "tokenized_text" in news_df:
            tokens = news_df.tokenized_text.tolist()
        else:
            tokens = [tokenize_vi((normalize_text(row.title) + ". " +
                                   normalize_text(getattr(row, "sapo", ""))).strip(". "))
                      for row in news_df.itertuples()]
        lookup = self.lookup
        missing = pd.Index(tokens).unique().difference(lookup.index)
        if len(missing):
            extra = self.predict(self.encoder.encode(missing.tolist()))
            extra.index = missing
            lookup = pd.concat([lookup, extra])
        result = news_df.copy()
        aligned = lookup.reindex(tokens)
        for column in [*SCORE_COLUMNS, "aspect", "sentiment_score"]:
            result[column] = aligned[column].to_numpy() if tokens else []
        return result

    def score_article(self, title, sapo=""):
        row = self.annotate_news_frame(pd.DataFrame([dict(title=title, sapo=sapo)])).iloc[0]
        return row.aspect, float(row.sentiment_score), dict(zip(ASPECT_NAMES, row[SCORE_COLUMNS]))


@lru_cache(maxsize=1)
def get_production_absa_plugin():
    mode = os.environ.get("RADAR_SENTIMENT", "auto")
    if mode not in {"auto", "keyword", "phobert"}:
        raise ValueError("RADAR_SENTIMENT phải là auto, keyword hoặc phobert.")
    ready = (CHECKPOINT.exists() and (BACKBONE / "pytorch_model.bin").exists()
             and find_spec("transformers") and find_spec("underthesea"))
    if mode == "keyword" or (mode == "auto" and not ready):
        return KeywordAspectSentimentV1()
    if not ready:
        raise RuntimeError("Cần requirements-absa.txt, backbone và checkpoint PhoBERT-ABSA.")
    return PhoBertABSA()
