"""Quy ước đánh giá trong reports/evaluation_protocol.md. Chỉ cần thư viện chuẩn."""

from datetime import date
from math import fsum, isfinite, log, sqrt

from src.settings import EVAL, WARMUP


EPS_VOL = 1e-6


def split_by_date(dates):
    """Chronological slices on label dates. Keep every ticker for a date together."""
    dates = list(dates)
    if (dates != sorted(set(dates)) or
            any(date.fromisoformat(day).isoformat() != day or date.fromisoformat(day).weekday() >= 5
                for day in dates)):
        raise ValueError("Cần ngày ISO trong tuần, tăng dần và không trùng.")
    n = len(dates) - WARMUP
    train_end = WARMUP + n * EVAL["train_pct"] // 100
    val_end = train_end + n * EVAL["validation_pct"] // 100
    if not WARMUP < train_end < val_end < len(dates):
        raise ValueError("Không đủ ngày để chia tập.")
    return dict(warmup=slice(0, WARMUP), train=slice(WARMUP, train_end),
                validation=slice(train_end, val_end), test=slice(val_end, len(dates)))


def score_predictions(market_tensors, split, predictions):
    """Chấm các bộ (ngày ISO, mã, dự báo) theo nhãn gốc, bất kể thứ tự dòng.

    market_tensors là payload của market_tensors.pt, chứa dates, tickers và y.
    Truyền từng dòng dự báo để có thể phát hiện cả trường hợp lặp khóa.
    """
    if split not in ("validation", "test"):
        raise ValueError("Chọn tập 'validation' hoặc 'test' để chấm điểm.")
    dates = market_tensors["dates"]
    tickers = market_tensors["tickers"]
    labels = market_tensors["y"]
    period = split_by_date(dates)[split]
    if len(tickers) != 30 or len(set(tickers)) != 30:
        raise ValueError("Trục mã của tensor phải có đúng 30 mã riêng biệt.")
    if len(labels) != len(dates):
        raise ValueError("Số phiên trong nhãn và trục ngày không khớp.")

    expected = {}
    for index in range(period.start, period.stop):
        row = labels[index]
        if len(row) != len(tickers):
            raise ValueError(f"Số nhãn sai tại phiên {dates[index]}.")
        for ticker, label in zip(tickers, row):
            expected[dates[index], ticker] = float(label)

    actual = {}
    for day, ticker, prediction in predictions:
        key = (day, ticker)
        if key not in expected:
            raise ValueError(f"Cặp ngày–mã ngoài tập {split}: {key}.")
        if key in actual:
            raise ValueError(f"Trùng dự báo cho {key}.")
        value = float(prediction)
        if not isfinite(value):
            raise ValueError(f"Dự báo phải hữu hạn tại {key}.")
        actual[key] = max(value, EPS_VOL)
    if len(actual) != len(expected):
        missing = next(key for key in expected if key not in actual)
        raise ValueError(f"Thiếu {len(expected) - len(actual)} dự báo, gồm {missing}.")

    errors = []
    qlike_terms = []
    for key, label in expected.items():
        if not isfinite(label) or label < 0:
            raise ValueError(f"Nhãn biến động không hợp lệ tại {key}.")
        prediction = actual[key]
        errors.append(label - prediction)
        ratio = max(label, EPS_VOL) ** 2 / prediction ** 2
        qlike_terms.append(ratio - log(ratio) - 1.0)
    count = len(errors)
    return {
        "rmse": sqrt(fsum(error * error for error in errors) / count),
        "mae": fsum(map(abs, errors)) / count,
        "qlike": fsum(qlike_terms) / count,
    }


def validation_rank_key(validation_metrics):
    """Dùng với min hoặc sorted: ưu tiên QLIKE, sau đó RMSE chưa làm tròn."""
    return validation_metrics["qlike"], validation_metrics["rmse"]
