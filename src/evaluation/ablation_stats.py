"""Score saved forecasts and test paired daily loss differences."""
from math import erfc, sqrt

import numpy as np
import pandas as pd
import torch

from src.evaluation.ablation import DESIGN, SEEDS
from src.evaluation.protocol import EPS_VOL, split_by_date
from src.settings import ROOT

OUT = ROOT / "reports/ablation"
COHORTS = ("study", "preperiod")
# Candidate minus reference. A negative difference favors the candidate.
PAIRS = (
    ("full", "static"), ("price_news", "price"),
    ("static", "price"), ("full", "price_news"),
    ("dynamic", "full"), ("mixed", "full"),
    ("volume", "static"), ("sentiment", "static"),
    ("full", "volume"), ("full", "sentiment"), ("full", "ungated"),
)


def holm(values):
    p = np.asarray(values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def block_indices(n, block=10, draws=10000):
    rng = np.random.default_rng(2026)
    starts = rng.integers(0, n, size=(draws, (n + block - 1) // block))
    return ((starts[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]


def paired_test(diff, indices, lag=5):
    """Average matched seed differences first. Bartlett HAC and circular block CI."""
    daily = diff.mean(axis=0)
    n = len(daily)
    if n <= lag or indices.shape[1] != n or not np.isfinite(diff).all():
        raise ValueError("Chuỗi chênh lệch không hợp lệ.")
    delta = daily.mean()
    centered = daily - delta
    variance = centered @ centered
    for k in range(1, lag + 1):
        variance += 2 * (1 - k / (lag + 1)) * (centered[k:] @ centered[:-k])
    se = sqrt(max(0, variance)) / n
    if se == 0 and delta != 0:
        raise ValueError("Phương sai bằng 0, không thể kiểm định.")
    dm = delta / se if se else 0.0
    low, high = np.quantile(daily[indices].mean(axis=1), [0.025, 0.975])
    return dict(days=n, delta=delta, ci_low=low, ci_high=high, dm=dm,
                p=erfc(abs(dm) / sqrt(2)), seeds_better=int((diff.mean(axis=1) < 0).sum()))


def losses(truth, predictions):
    if (truth.shape != predictions.shape or not np.isfinite(truth).all() or
            not np.isfinite(predictions).all() or (truth < 0).any() or (predictions <= 0).any()):
        raise ValueError("Nhãn hoặc dự báo không hợp lệ.")
    pred = np.maximum(predictions, EPS_VOL)
    ratio = (np.maximum(truth, EPS_VOL) / pred) ** 2
    return ratio - np.log(ratio) - 1, pred - truth


def score_cohort(cohort, market, has_news, frame):
    periods = split_by_date(market["dates"])
    tickers = market["tickers"]
    expected_rows = (len(market["dates"]) - periods["validation"].start) * len(SEEDS) * len(DESIGN)
    if len(frame) != expected_rows or not frame.cohort.eq(cohort).all() or market["cohort"] != cohort:
        raise ValueError("Sai rổ hoặc số dòng dự báo.")
    expected_groups = {(v, s) for v in DESIGN for s in SEEDS}
    groups = frame.groupby(["variant", "seed"], sort=False)
    if set(groups.groups) != expected_groups or frame.duplicated(["variant", "seed", "date"]).any():
        raise ValueError("Thiếu cấu hình, sai seed hoặc trùng dự báo.")
    rows, tests, segments = [], [], []
    test = periods["test"]
    direct = has_news[test].numpy()
    lagged = market["X_raw"][:, :, market["feature_names"].index("vol_lag1")].numpy()
    threshold = np.quantile(lagged[periods["train"]], 0.8, axis=0)
    high = lagged[test] > threshold
    by_model = {}
    for variant in DESIGN:
        per_seed = []
        for seed in SEEDS:
            run = groups.get_group((variant, seed))
            if run.epoch.nunique(dropna=False) != 1 or not run.epoch.between(1, 60).all():
                raise ValueError("Sai epoch.")
            for split in ("validation", "test"):
                sl = periods[split]
                part = run.loc[run.split == split]
                if part.date.tolist() != market["dates"][sl]:
                    raise ValueError(f"Lệch ngày {cohort}/{variant}/{seed}/{split}")
                truth = market["y"][sl].numpy().astype(float)
                loss, error = losses(truth, part[tickers].to_numpy(dtype=float))
                rows.append(dict(cohort=cohort, variant=variant, seed=seed, split=split,
                                 epoch=int(run.epoch.iloc[0]), n=loss.size, qlike=loss.mean(),
                                 rmse=np.sqrt(np.mean(error**2)), mae=np.abs(error).mean()))
                if split == "test":
                    per_seed.append(loss)
        by_model[variant] = np.stack(per_seed)

    indices = block_indices(len(direct))
    for candidate, reference in PAIRS:
        a, b = by_model[candidate], by_model[reference]
        diff = a - b
        stats = paired_test(diff.mean(axis=2), indices)
        tests.append(dict(cohort=cohort, candidate=candidate, reference=reference,
                          **stats, change_pct=100 * stats["delta"] / b.mean()))
        for name, mask in (("direct", direct), ("no_direct", ~direct),
                           ("high_lag_vol", high), ("normal_lag_vol", ~high)):
            segments.append(dict(cohort=cohort, candidate=candidate, reference=reference,
                                 segment=name, n=int(mask.sum()), delta=diff[:, mask].mean(),
                                 reference_qlike=b[:, mask].mean(), candidate_qlike=a[:, mask].mean()))
    return rows, tests, segments


def read_runs(cohort):
    folder = ROOT / "reports" / ("" if cohort == "study" else cohort) / "ablation/runs"
    return pd.concat([pd.read_parquet(folder / f"{seed}-{variant}.parquet")
                      for variant in DESIGN for seed in SEEDS], ignore_index=True)


def evaluate(frames):
    metrics, comparisons, slices = [], [], []
    for cohort in COHORTS:
        path = ROOT / "data" / ("" if cohort == "study" else cohort) / "tensors"
        market = torch.load(path / "market_tensors.pt", map_location="cpu", weights_only=True)
        news = torch.load(path / "sentiment_tensors_v2.pt", map_location="cpu", weights_only=True)
        graph = torch.load(path / "graph_adj_tensors_v2.pt", map_location="cpu", weights_only=True)
        for key in ("fevd_horizon", "window_size", "top_k"):
            if key in frames[cohort] and not frames[cohort][key].eq(graph[key]).all():
                raise ValueError(f"Lượt ablation dùng đồ thị cũ ({cohort}, {key}).")
        if news["dates"] != market["dates"] or news["tickers"] != market["tickers"]:
            raise ValueError("Lệch trục tin.")
        rows, tests, segments = score_cohort(cohort, market, news["has_news"], frames[cohort])
        metrics.extend(rows)
        comparisons.extend(tests)
        slices.extend(segments)
    metrics = pd.DataFrame(metrics)
    summary = metrics.groupby(["cohort", "variant", "split"], sort=False).agg(
        qlike=("qlike", "mean"), qlike_sd=("qlike", "std"),
        rmse=("rmse", "mean"), mae=("mae", "mean")).reset_index()
    comparisons = pd.DataFrame(comparisons)
    comparisons["p_holm"] = holm(comparisons.p)
    return dict(metrics=metrics, summary=summary, comparisons=comparisons, segments=pd.DataFrame(slices))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-runs", action="store_true", help="Đọc lại các lượt huấn luyện mới.")
    args = parser.parse_args()
    frames = {c: read_runs(c) if args.from_runs else pd.read_parquet(OUT / f"{c}.parquet")
              for c in COHORTS}
    tables = evaluate(frames)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.from_runs:
        for name, frame in frames.items():
            frame.to_parquet(OUT / f"{name}.parquet", index=False, compression="zstd")
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
