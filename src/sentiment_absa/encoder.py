"""PhoBERT features immediately before the final LayerNorm affine transform."""
import hashlib

import pandas as pd
import torch
from torch import nn

from src.settings import PROJECT

ROOT = PROJECT / "data/absa"
BACKBONE = ROOT / "backbone"
CHECKPOINT = ROOT / "phobert_absa.pt"
REVISION = "9076a5896971b5d551588fe8a51c722c89731d36"
MODEL_ID = "wonrax/phobert-base-vietnamese-sentiment"
SHA256 = "c09addc0848350e599eaba524a84fadd1339d1be8b96e724338c5804f8eb8b40"


def download():
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL_ID, revision=REVISION, local_dir=BACKBONE,
                      allow_patterns=["*.json", "bpe.codes", "vocab.txt", "pytorch_model.bin"])


class Encoder:
    def __init__(self):
        from transformers import PhobertTokenizer, RobertaConfig, RobertaModel
        path = BACKBONE / "pytorch_model.bin"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
                raise ValueError("Sai SHA256 của PhoBERT. Kiểm tra lại checkpoint.")
        self.tokenizer = PhobertTokenizer.from_pretrained(BACKBONE, clean_up_tokenization_spaces=False)
        config = RobertaConfig.from_pretrained(BACKBONE)
        self.model = RobertaModel(config, add_pooling_layer=False)
        raw = torch.load(path, map_location="cpu", weights_only=True)
        weights = {k.removeprefix("roberta."): v for k, v in raw.items() if k.startswith("roberta.")}
        weights.pop("embeddings.position_ids", None)
        self.model.load_state_dict(weights)
        output = self.model.encoder.layer[-1].output
        self.affine = output.LayerNorm.state_dict()
        # Mean pooling commutes with the final affine transform. Cache its input once.
        output.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps,
                                        elementwise_affine=False)
        self.model.eval()

    @torch.no_grad()
    def encode(self, texts, batch_size=32):
        ids = self.tokenizer(list(texts), truncation=True, max_length=128)["input_ids"]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        result = torch.empty(len(ids), self.model.config.hidden_size)
        device = next(self.model.parameters()).device
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch = self.tokenizer.pad({"input_ids": [ids[i] for i in indices]}, return_tensors="pt")
            hidden = self.model(**batch.to(device)).last_hidden_state
            mask = batch.attention_mask.unsqueeze(-1)
            result[indices] = ((hidden * mask).sum(1) / mask.sum(1)).cpu()
        return result


def corpus():
    frames = [pd.read_parquet(PROJECT / "data" / folder / "processed/news_aligned.parquet")
              for folder in ("", "preperiod")]
    return pd.concat(frames).sort_values(["trading_date", "url"]).drop_duplicates("tokenized_text")


def cache_features(texts):
    directory = ROOT / "cache"
    directory.mkdir(exist_ok=True)
    encoder = Encoder()
    parts = []
    for start in range(0, len(texts), 512):
        chunk = texts[start:start + 512]
        key = hashlib.sha256((REVISION + repr(chunk)).encode()).hexdigest()
        path = directory / f"{key}.pt"
        if not path.exists():
            features = encoder.encode(chunk)
            temp = path.with_suffix(".tmp")
            torch.save(features, temp)
            temp.replace(path)
        parts.append(torch.load(path, weights_only=True, map_location="cpu"))
        print(f"PhoBERT: {start + len(chunk)}/{len(texts)}", flush=True)
    return torch.cat(parts), encoder.affine


if __name__ == "__main__":
    if not (BACKBONE / "pytorch_model.bin").exists():
        download()
    cache_features(corpus().tokenized_text.tolist())
