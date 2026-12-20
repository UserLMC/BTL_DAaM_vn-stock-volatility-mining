"""Chạy từ thư mục gốc: python -m src.models.price_baselines

Dự báo sigma_GK từng mã trước phiên t. HAR dùng ba đặc trưng biến động
trễ; XGBoost và GRU dùng năm đặc trưng giá trễ. GARCH dùng log-return.
Kết quả chỉ được ghi sau khi cả bốn mô hình đã được chấm thành công.
"""

import csv
import os
import platform
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from src.evaluation.protocol import score_predictions, split_by_date, validation_rank_key


SEED = 42


def har_rv(market, periods):
    """OLS riêng từng mã, gồm hệ số chặn và độ trễ 1, 5, 22 phiên."""
    names = market["feature_names"]
    cols = [names.index(name) for name in ("vol_lag1", "vol_ma5", "vol_ma22")]
    y = market["y"].numpy()
    raw = market["X_raw"].numpy()[:, :, cols].astype(np.float64)
    x = np.concatenate((np.ones((*y.shape, 1)), raw), axis=-1)
    train = periods["train"]
    observed = market["observed"].numpy()[train]
    coefficients = [np.linalg.lstsq(x[train, j][observed[:, j]], y[train, j][observed[:, j]], rcond=None)[0]
                    for j in range(y.shape[1])]
    return np.einsum("tnf,nf->tn", x, coefficients)


def garch(market, periods):
    """GARCH(1,1) Gaussian, trung bình hằng số, fit riêng từng mã."""
    from arch import arch_model

    returns = market["log_return"].numpy().astype(np.float64) * 100
    train = periods["train"]
    predictions = np.full_like(returns, np.nan)
    for j, ticker in enumerate(market["tickers"]):
        series = returns[train, j][market["observed"].numpy()[train, j]]
        result = arch_model(series, mean="Constant", p=1, q=1, rescale=False).fit(
            disp="off", options={"maxiter": 500})
        if result.convergence_flag:
            raise RuntimeError(f"GARCH chưa hội tụ cho {ticker}: {result.optimization_result.message}")
        params = result.params
        variance = result.conditional_volatility[-1] ** 2
        for t in range(train.stop, len(returns)):
            residual = returns[t - 1, j] - params["mu"]
            variance = params["omega"] + params["alpha[1]"] * residual**2 + params["beta[1]"] * variance
            predictions[t, j] = np.sqrt(variance) / 100
    return predictions


def fit_booster(x, y, train, mask):
    import xgboost as xgb

    features = x.shape[-1]
    training = xgb.DMatrix(x[train][mask], label=y[mask], nthread=1)
    params = dict(objective="reg:squarederror", max_depth=3, eta=0.05, tree_method="hist",
                  seed=SEED, nthread=1, base_score=float(y[mask].mean()))
    model = xgb.train(params, training, num_boost_round=150)
    return model.predict(xgb.DMatrix(x.reshape(-1, features), nthread=1)).reshape(x.shape[:2])


def xgboost_price(market, periods):
    x, y = market["X_raw"].numpy(), market["y"].numpy()
    train = periods["train"]
    mask = market["observed"].numpy()[train]
    if sys.platform != "darwin" or platform.machine() != "x86_64":
        return fit_booster(x, y[train], train, mask)

    # Worker macOS Intel chỉ nhận mảng NumPy và không import PyTorch.
    import torch
    with TemporaryDirectory() as folder:
        folder = Path(folder)
        np.savez(folder / "inputs.npz", x=x, y=y[train], mask=mask, start=train.start, stop=train.stop)
        env = os.environ.copy()
        runtime = Path(torch.__file__).parent / "lib/libiomp5.dylib"
        if runtime.exists() and not Path("/usr/local/opt/libomp/lib/libomp.dylib").exists():
            (folder / "libomp.dylib").symlink_to(runtime)
            env["DYLD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (
                str(folder), env.get("DYLD_LIBRARY_PATH"))))
        subprocess.run([sys.executable, "-m", "src.models.price_baselines",
                        "--xgb-worker", str(folder)], env=env, check=True,
                       cwd=Path(__file__).resolve().parents[2])
        return np.load(folder / "predictions.npy")


def booster_worker(folder):
    with np.load(folder / "inputs.npz") as inputs:
        train = slice(int(inputs["start"]), int(inputs["stop"]))
        predictions = fit_booster(inputs["x"], inputs["y"], train, inputs["mask"])
    np.save(folder / "predictions.npy", predictions)


def score(market, split, period, values):
    """values có một hàng cho mỗi ngày trong period, đúng thứ tự mã của tensor."""
    keys = ((market["dates"][i], ticker, values[row, j])
            for row, i in enumerate(range(period.start, period.stop))
            for j, ticker in enumerate(market["tickers"]))
    return score_predictions(market, split, keys)


def gru(market, periods):
    """GRU gộp 30 mã, 10 phiên, chọn epoch theo QLIKE rồi RMSE Validation."""
    import torch
    from torch import nn

    class VolatilityGRU(nn.Module):
        def __init__(self, n_features):
            super().__init__()
            self.encoder = nn.GRU(n_features, 16, batch_first=True)
            self.output = nn.Sequential(nn.Linear(16, 1), nn.Softplus())

        def forward(self, sequence):
            _, hidden = self.encoder(sequence)
            return self.output(hidden[-1]).squeeze(-1)

    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    train, val = periods["train"], periods["validation"]
    raw, target = market["X_raw"], market["y"]
    std = raw[train].std(dim=0, unbiased=False)
    x = (raw - raw[train].mean(dim=0)) / torch.where(std < 1e-6, 1.0, std)
    length = 10
    # windows[k, j] kết thúc ở dòng k + length - 1 của X (đã trễ một phiên).
    windows = x.unfold(0, length, 1).permute(0, 1, 3, 2)
    mask = market["observed"][train].reshape(-1)
    scale = target[train].reshape(-1)[mask].mean()
    net = VolatilityGRU(x.shape[-1])
    optimizer = torch.optim.Adam(net.parameters(), lr=0.002)

    def samples(period):
        block = windows[period.start - length + 1:period.stop - length + 1]
        return block.reshape(-1, length, x.shape[-1])

    def predict(block):
        net.eval()
        with torch.no_grad():
            return (net(block) * scale).reshape(-1, x.shape[1]).numpy()

    training = samples(train)[mask]
    labels = target[train].reshape(-1)[mask] / scale
    validation = samples(val)
    best_key = (float("inf"), float("inf"))
    best_epoch, best_weights = 0, None
    for epoch in range(1, 31):
        net.train()
        for indices in torch.randperm(len(labels)).split(512):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(net(training[indices]), labels[indices])
            loss.backward()
            optimizer.step()
        metrics = score(market, "validation", val, predict(validation))
        key = validation_rank_key(metrics)
        if key < best_key:
            best_epoch, best_key, best_weights = epoch, key, deepcopy(net.state_dict())
        elif epoch - best_epoch >= 5:
            break
    net.load_state_dict(best_weights)
    print(f"GRU: chọn epoch {best_epoch}", flush=True)
    predictions = np.full(target.shape, np.nan)
    for period in (val, periods["test"]):
        predictions[period] = predict(samples(period))
    return predictions


BASELINE_MODELS = {
    "HAR-RV": har_rv,
    "GARCH(1,1)": garch,
    "XGBoost": xgboost_price,
    "GRU": gru,
}


def evaluate_model(name, fit, market, periods):
    predictions = fit(market, periods)
    rows = []
    for split in ("validation", "test"):
        period = periods[split]
        metrics = score(market, split, period, predictions[period])
        row = dict(model=name, cohort=market["cohort"], split=split,
                   first_date=market["dates"][period.start], last_date=market["dates"][period.stop - 1],
                   n_predictions=predictions[period].size, **metrics)
        rows.append(row)
        print(row, flush=True)
    return rows


def main():
    from src.evaluation.naive_random_walk import load_market
    from src.settings import REPORTS

    market = load_market()
    periods = split_by_date(market["dates"])
    rows = []
    for name, fit in BASELINE_MODELS.items():
        rows.extend(evaluate_model(name, fit, market, periods))
    output = REPORTS / "baseline_metrics.csv"
    with NamedTemporaryFile(mode="w", dir=output.parent, delete=False,
                            newline="", encoding="utf-8") as stream:
        path = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    path.replace(output)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--xgb-worker":
        booster_worker(Path(sys.argv[2]))
    else:
        main()
