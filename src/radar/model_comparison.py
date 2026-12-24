"""Kết quả kiểm thử của các mô hình trên cùng rổ và cùng tập phiên."""
import numpy as np
import pandas as pd

from .config import PROJECT_ROOT


def research_comparison(config, models):
    folder = PROJECT_ROOT / "reports"
    if config.cohort == "preperiod":
        folder /= "preperiod"
    result = {"scores": [], "cohort": config.cohort}
    files = [folder / name for name in ("baseline_metrics.csv", "multimodal_metrics.csv",
                                        "multimodal_predictions.csv")]
    if not all(path.is_file() for path in files):
        return result
    baselines, multimodal, predictions = (pd.read_csv(path) for path in files)
    keys = predictions.loc[predictions.cohort == config.cohort, ["trading_date", "ticker"]]
    days = keys.trading_date.nunique()
    count = len(keys)
    if not days or keys.duplicated().any() or count != days * keys.ticker.nunique():
        return result
    first, last = keys.trading_date.min(), keys.trading_date.max()
    result.update(first=first, last=last, sessions=days, tickers=keys.ticker.nunique())
    base = baselines.loc[(baselines.first_date == first) & (baselines.last_date == last)]
    scores = pd.concat([base.rename(columns={"n_predictions": "n"}), multimodal])
    for row in scores.itertuples():
        if (row.cohort != config.cohort or row.split != "test" or row.n != count
                or not np.isfinite([row.qlike, row.mae]).all()):
            continue
        model = next((m for m in models if m["model_name"] == row.model
                      and m["window"]["test_start"] == first and m["window"]["test_end"] == last
                      and np.allclose([m["metrics"]["test_qlike"], m["metrics"]["test_mae"]],
                                      [row.qlike, row.mae], rtol=1e-8, atol=1e-12)), None)
        result["scores"].append({"name": row.model, "version": model["version"] if model else None,
                                 "qlike": row.qlike, "mae_pct": row.mae * 100})
    result["scores"].sort(key=lambda r: r["qlike"])
    return result
