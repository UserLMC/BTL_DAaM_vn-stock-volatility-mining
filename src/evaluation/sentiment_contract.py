"""Kiểm tra giao diện tin tức → dự báo trước giờ mở cửa trên cả hai rổ."""

import argparse

import pandas as pd
import torch

from src.radar.plugins import ASPECT_NAMES, KeywordAspectSentimentV1
from src.settings import PROJECT


def previous_sessions(calendar, dates):
    """Ghép mỗi ngày mục tiêu với phiên trước, kể cả ngày đầu của tensor."""
    axis = pd.Index(calendar)
    if not axis.is_unique or not axis.is_monotonic_increasing:
        raise ValueError("Lịch giao dịch bị trùng hoặc sai thứ tự.")
    indices = axis.get_indexer(dates)
    if (indices < 1).any():
        raise ValueError("Thiếu ngày mục tiêu hoặc phiên liền trước.")
    return axis[indices - 1].tolist()


def validate_sentiment(bundle, market, calendar):
    expected = {
        "cohort": market["cohort"],
        "dates": market["dates"],
        "tickers": market["tickers"],
        "source_dates": previous_sessions(calendar, market["dates"]),
        "aspect_names": list(ASPECT_NAMES),
    }
    for key, value in expected.items():
        if bundle.get(key) != value:
            raise ValueError(f"Trục cảm xúc không khớp: {key}")
    if not bundle.get("provider"):
        raise ValueError("Thiếu tên bộ chấm cảm xúc.")
    shape = (len(market["dates"]), len(market["tickers"]))
    for key in ("sentiment", "news_count", "news_shock", "dispersion"):
        tensor = bundle.get(key)
        size = (*shape, len(ASPECT_NAMES)) if key == "sentiment" else shape
        if not isinstance(tensor, torch.Tensor) or tensor.shape != size or tensor.dtype != torch.float32:
            raise ValueError(f"Sai kích thước hoặc kiểu dữ liệu của {key}.")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"NaN/Inf trong {key}.")
    counts = bundle["news_count"]
    if (counts < 0).any() or (counts != counts.floor()).any() or (bundle["dispersion"] < 0).any():
        raise ValueError("Số tin hoặc độ phân tán không hợp lệ.")
    mask = bundle.get("has_news")
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or not torch.equal(mask, counts > 0):
        raise ValueError("has_news phải đánh dấu đúng phiên có tin trực tiếp.")


def build_sentiment(news, market, calendar, provider):
    """Chuyển bảng theo ngày xuất bản đã căn phiên sang trục ngày dự báo."""
    sources = previous_sessions(calendar, market["dates"])
    daily = provider.build_daily_panel(news, calendar, market["tickers"], market["sectors"])
    rows = pd.Index(calendar).get_indexer(sources)
    bundle = {
        "provider": provider.plugin_name,
        "cohort": market["cohort"],
        "dates": market["dates"],
        "tickers": market["tickers"],
        "source_dates": sources,
        "aspect_names": daily["aspect_names"],
    }
    for key in ("sentiment", "news_count", "news_shock", "dispersion"):
        bundle[key] = torch.as_tensor(daily[key][rows], dtype=torch.float32)
    bundle["has_news"] = bundle["news_count"] > 0
    validate_sentiment(bundle, market, calendar)
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-full-coverage", action="store_true",
                        help="Dừng nếu có mã chưa có tin trực tiếp trong toàn bộ kỳ đầu vào.")
    args = parser.parse_args()
    data = PROJECT / "data"
    study_news = pd.read_parquet(data / "processed/news_aligned.parquet")
    gaps = []
    for cohort, folder in (("study", data), ("preperiod", data / "preperiod")):
        market = torch.load(folder / "tensors/market_tensors.pt", map_location="cpu", weights_only=True)
        if market["cohort"] != cohort:
            raise ValueError(f"Sai rổ trong {folder}/tensors/market_tensors.pt")
        calendar = pd.read_csv(folder / "processed/trading_calendar.csv").trading_date.tolist()
        news = study_news if cohort == "study" else pd.read_parquet(folder / "processed/news_aligned.parquet")
        if set(news.ticker) != set(market["tickers"]) or news.duplicated(["ticker", "url"]).any():
            raise ValueError(f"{cohort}: sai mã hoặc trùng khóa tin.")
        bundle = build_sentiment(news, market, calendar, KeywordAspectSentimentV1())
        missing = [ticker for ticker, seen in zip(market["tickers"], bundle["has_news"].any(dim=0))
                   if not seen]
        print(f"{cohort}: {tuple(bundle['sentiment'].shape)}, "
              f"{int(bundle['news_count'].sum())} tin đầu vào, thiếu lịch sử: {missing}")
        if missing:
            gaps.append(f"{cohort}: {', '.join(missing)}")
        saved_path = folder / "tensors/sentiment_tensors_v2.pt"
        if saved_path.exists() or args.require_full_coverage:
            saved = torch.load(saved_path, weights_only=True, map_location="cpu")
            validate_sentiment(saved, market, calendar)
            if (saved["provider"] != "phobert_absa_v2"
                    or not torch.equal(saved["news_count"], bundle["news_count"])):
                raise ValueError(f"{cohort}: tensor PhoBERT lệch nguồn tin.")
    if gaps and args.require_full_coverage:
        raise SystemExit("Thiếu tin trực tiếp cho " + " / ".join(gaps))


if __name__ == "__main__":
    main()
