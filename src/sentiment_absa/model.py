"""Parameter-efficient fine-tuning of PhoBERT's final LayerNorm and four heads."""
import torch
from torch import nn

from src.radar.plugins import ASPECT_NAMES
from .labels import CLASSES


class AspectModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(768))
        self.bias = nn.Parameter(torch.zeros(768))
        self.register_buffer("mean", torch.zeros(768))
        self.register_buffer("std", torch.ones(768))
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(768, 192), nn.GELU(),
                                  nn.Dropout(0.2), nn.Linear(192, len(ASPECT_NAMES) * len(CLASSES)))

    def forward(self, features):
        normalized = (features * self.scale + self.bias - self.mean) / self.std
        return self.head(normalized).reshape(-1, len(ASPECT_NAMES), len(CLASSES))

    @torch.no_grad()
    def initialize(self, affine, train):
        self.scale.copy_(affine["weight"])
        self.bias.copy_(affine["bias"])
        projected = train * self.scale + self.bias
        self.mean.copy_(projected.mean(0))
        self.std.copy_(projected.std(0).clamp_min(0.01))


def aspect_scores(logits):
    probs = logits.softmax(dim=-1)
    labels = probs.argmax(-1)
    scores = probs[..., 3] - probs[..., 1]
    return scores.masked_fill((labels == 0) | (labels == 2), 0.0)
