"""Inference provider for the four financial aspects."""
from functools import cached_property, lru_cache
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import torch

from src.radar.plugins import ASPECT_NAMES, SCORE_COLUMNS, KeywordAspectSentimentV1
from src.settings import PROJECT
from .encoder import BACKBONE, CHECKPOINT, REVISION, ROOT, Encoder
from .labels import CLASSES
from .model import AspectModel, aspect_scores


def _live_cache_path() -> Path:
    live_dir = Path(os.environ.get("RADAR_LIVE_DIR", PROJECT / "data/live")).resolve()
    return live_dir / "absa_live_cache.parquet"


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
        frames = []
        base_path = ROOT / "cache/scored.parquet"
        if base_path.exists() and base_path.stat().st_mtime_ns >= CHECKPOINT.stat().st_mtime_ns:
            frames.append(pd.read_parquet(base_path))
        live_path = _live_cache_path()
        if live_path.exists() and live_path.stat().st_mtime_ns >= CHECKPOINT.stat().st_mtime_ns:
            try:
                frames.append(pd.read_parquet(live_path))
            except Exception:
                pass
        if not frames:
            return pd.DataFrame()
        combined = pd.concat(frames)
        return combined[~combined.index.duplicated(keep="last")]

    def _persist_live_cache(self, extra: pd.DataFrame) -> None:
        """Ghi nối kết quả chấm tin mới vào cache ghi được để không phải encode lại khi khởi động lại."""
        if extra.empty:
            return
        try:
            target = _live_cache_path()
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                existing = pd.read_parquet(target)
                merged = pd.concat([existing, extra])
                merged = merged[~merged.index.duplicated(keep="last")]
            else:
                merged = extra
            with NamedTemporaryFile(dir=target.parent, suffix=".parquet", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                merged.to_parquet(tmp_path)
                tmp_path.replace(target)
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise
        except Exception:
            # Không làm gián đoạn suy luận nếu thư mục cache đang ở chế độ chỉ đọc.
            pass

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
            self.lookup = lookup
            self._persist_live_cache(extra)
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
        raise RuntimeError("Cần requirements/absa.txt, backbone và checkpoint PhoBERT-ABSA.")
    return PhoBertABSA()
