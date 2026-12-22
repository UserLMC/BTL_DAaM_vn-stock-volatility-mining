"""Fuse lagged PhoBERT features into the price sequence before GRU and GAT."""
import torch
from torch import nn

from src.evaluation.portfolio_backtest import SpilloverSTGAT

PROVIDER = "phobert_absa_v2"
NEWS_DIM = 8
MODEL_NAME = "ST-GAT (Price + Graph + PhoBERT)"


def news_features(daily):
    counts = torch.as_tensor(daily["news_count"], dtype=torch.float32)
    activity = torch.stack([
        counts.log1p(), torch.as_tensor(daily["news_shock"]),
        torch.as_tensor(daily["dispersion"]), counts.gt(0).float(),
    ], dim=-1)
    scores = torch.as_tensor(daily["sentiment"], dtype=torch.float32)
    result = torch.cat([scores, activity], dim=-1).float()
    if result.shape[-1] != NEWS_DIM or not torch.isfinite(result).all():
        raise ValueError("Đặc trưng tin tức không hợp lệ.")
    return result


def append_news(price, news):
    if news.shape != (*price.shape[:2], NEWS_DIM) or not torch.isfinite(news).all():
        raise ValueError("Sai trục hoặc thiếu dữ liệu cảm xúc.")
    return torch.cat([price, news], dim=-1)


class FullMultimodalSTGAT(SpilloverSTGAT):
    """A bias-free residual keeps zero news identical to the price path."""
    def __init__(self, n_features, n_nodes=30, hidden_dim=16, dropout=0.2):
        super().__init__(n_features, n_nodes, hidden_dim, dropout)
        # Keep batch order and dropout identical to the price-only control.
        with torch.random.fork_rng(devices=[]):
            self.news_projection = nn.Linear(NEWS_DIM, n_features, bias=False)
            self.gate = nn.Linear(n_features + NEWS_DIM, n_features)
        nn.init.zeros_(self.news_projection.weight)

    def forward(self, x_seq, adj, har_raw):
        price, news = x_seq.split([self.temporal_gru.input_size, NEWS_DIM], dim=-1)
        fused = price + self.gate(x_seq).sigmoid() * self.news_projection(news).tanh()
        return super().forward(fused, adj, har_raw)
