"""Paired ST-GAT experiments. One worker trains one cohort and one seed."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.evaluation.multimodal import load_panel
from src.evaluation.portfolio_backtest import SpilloverSTGAT
from src.evaluation.protocol import split_by_date
from src.models.multimodal_st_gat import FullMultimodalSTGAT, NEWS_DIM
from src.radar.mlflow_registry import train_st_gat_bundle
from src.settings import COHORT, REPORTS, TENSORS_DIR

SEEDS = (42, 123, 2026)
# Graph, news channels. Self retains the same parameter budget without inter-stock edges.
DESIGN = {
    "static": ("static", "none"),
    "full": ("static", "all"),
    "price": ("self", "none"),
    "price_news": ("self", "all"),
    "dynamic": ("dynamic", "all"),
    "mixed": ("mixed", "all"),
    "volume": ("static", "volume"),
    "sentiment": ("static", "sentiment"),
    "ungated": ("static", "all"),
}


class UngatedSTGAT(FullMultimodalSTGAT):
    def forward(self, x_seq, adj, har_raw):
        price, news = x_seq.split([self.temporal_gru.input_size, NEWS_DIM], dim=-1)
        fused = price + self.news_projection(news).tanh()
        return SpilloverSTGAT.forward(self, fused, adj, har_raw)


def graph_set(graph):
    dynamic = graph["A_spillover_sparse"]
    static = graph["A_static"].expand_as(dynamic)
    for a in (static, dynamic):
        if (a < 0).any() or not torch.allclose(a.sum(-1), torch.ones_like(a[..., 0]), atol=1e-6):
            raise ValueError("Đồ thị không hợp lệ.")
    if torch.equal(dynamic, dynamic[:1].expand_as(dynamic)):
        raise ValueError("Đồ thị động không thay đổi.")
    return {"self": torch.eye(static.size(-1)).expand_as(dynamic), "static": static,
            "dynamic": dynamic, "mixed": (static + dynamic) / 2}


def select_news(news, mode):
    if mode == "all":
        return news
    out = torch.zeros_like(news)
    if mode == "volume":
        # Dispersion uses sentiment scores, so omit it along with polarity.
        out[..., [4, 5, 7]] = news[..., [4, 5, 7]]
    elif mode == "sentiment":
        out[..., :4] = news[..., :4]
    else:
        raise ValueError(mode)
    return out


def run(seed: int, output: Path, resume=False):
    panel, news = load_panel()
    graph = torch.load(TENSORS_DIR / "graph_adj_tensors_v2.pt", map_location="cpu", weights_only=True)
    graphs = graph_set(graph)
    periods = split_by_date(panel["dates"])
    output.mkdir(parents=True, exist_ok=True)
    graph_params = {key: graph[key] for key in ("fevd_horizon", "window_size", "top_k")}
    for variant, (network, mode) in DESIGN.items():
        path = output / f"{seed}-{variant}.parquet"
        if resume and path.is_file():
            previous = pd.read_parquet(path)
            if (not previous.empty and previous.cohort.eq(COHORT).all()
                    and all(key in previous and previous[key].eq(value).all()
                            for key, value in graph_params.items())):
                continue
        inputs = dict(panel, A_t=graphs[network])
        if mode != "none":
            inputs["news_features"] = select_news(news, mode)
        result = train_st_gat_bundle(inputs, periods, seed=seed,
                                     model_factory=UngatedSTGAT if variant == "ungated" else None)
        frames = []
        for split in ("validation", "test"):
            period = periods[split]
            pred = result["predictions"][period]
            if not np.isfinite(pred).all() or (pred <= 0).any():
                raise ValueError("Dự báo không hợp lệ.")
            frame = pd.DataFrame(pred, columns=panel["tickers"])
            frame.insert(0, "date", panel["dates"][period])
            frame.insert(0, "split", split)
            frames.append(frame)
        epoch = result["hyperparams"]["best_epoch"]
        frame = pd.concat(frames, ignore_index=True).assign(
            epoch=epoch, seed=seed, variant=variant, cohort=COHORT, **graph_params)
        temp = path.with_suffix(".tmp")
        frame.to_parquet(temp, index=False)
        temp.replace(path)
        print(COHORT, seed, variant, epoch, result["val_metrics"]["qlike"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--output", type=Path, default=REPORTS / "ablation/runs")
    parser.add_argument("--resume", action="store_true", help="Bỏ qua lượt đã lưu trong cùng thí nghiệm.")
    args = parser.parse_args()
    run(args.seed, args.output, args.resume)
