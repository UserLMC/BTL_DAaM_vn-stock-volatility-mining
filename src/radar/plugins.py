"""Ổ cắm tích hợp (Plug-in Interfaces) cho TV1 (PhoBERT-ABSA) và TV3 (Full Multimodal ST-GAT).

Thiết kế này đảm bảo:
1. Ngay bây giờ hệ thống hoạt động đầy đủ end-to-end với bộ chấm cảm xúc khía cạnh v1
   (từ điển khía cạnh + từ vựng cực tính tài chính tiếng Việt + phân rã mũ lambda=0.5)
   và mô hình dự báo biến động `Spillover-ST-GAT`.
2. Khi TV1 hoàn thành `src/sentiment_absa/` (PhoBERT-ABSA) hoặc xuất `sentiment_tensors_v2.pt`,
   và khi TV3 hoàn thành `FullMultimodalSTGAT`, hệ thống tự động nhận diện và nâng cấp
   mà không cần sửa API hay Dashboard.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT

ASPECT_NAMES = ("EARNINGS", "MACRO_POLICY", "CORP_GOV", "MARKET_SECTOR")

POSITIVE_TERMS = (
    "tăng trưởng", "vượt kế hoạch", "lãi kỷ lục", "lãi ròng tăng", "lãi lớn",
    "khởi sắc", "tích cực", "đột phá", "chia cổ tức", "hạ lãi suất", "giảm lãi suất",
    "mua ròng", "nâng hạng", "hồi phục", "phục hồi", "bứt phá", "tăng mạnh",
    "kỷ lục", "thắng lớn", "hưởng lợi", "mở rộng", "ký kết", "trúng thầu",
)

NEGATIVE_TERMS = (
    "báo lỗ", "lỗ ròng", "sụt giảm", "lao dốc", "vỡ kế hoạch", "giảm mạnh",
    "bắt tạm giam", "khởi tố", "xử phạt", "thanh tra", "vi phạm", "hủy niêm yết",
    "kiểm soát đặc biệt", "cảnh báo", "nợ xấu", "bán ròng", "đóng băng",
    "tăng lãi suất", "áp lực", "rủi ro", "thua lỗ", "đình trệ", "suy giảm",
    "bán giải chấp", "call margin", "trái phiếu chậm trả",
)


def _load_aspect_keywords() -> dict[str, list[str]]:
    kw_path = PROJECT_ROOT / "src/data_collection/aspect_keywords.json"
    if kw_path.exists():
        return json.loads(kw_path.read_text(encoding="utf-8"))
    return {k: [] for k in ASPECT_NAMES}


def normalize_vi_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    cleaned = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", cleaned).strip()


class KeywordAspectSentimentV1:
    """Bộ trích xuất cảm xúc 4 khía cạnh bản v1 (chạy cho mọi rổ cổ phiếu & tin live)."""

    plugin_name = "keyword_lexicon_absa_v1"
    is_phobert = False

    def __init__(self, decay_lambda: float = 0.5):
        self.keywords = _load_aspect_keywords()
        self.decay_lambda = decay_lambda

    def score_article(self, title: str, sapo: str = "") -> tuple[str, float, dict[str, float]]:
        text = normalize_vi_text(f"{title}. {sapo}").lower()
        if not text:
            return "MARKET_SECTOR", 0.0, {k: 0.0 for k in ASPECT_NAMES}

        pos_hits = sum(1 for term in POSITIVE_TERMS if term in text)
        neg_hits = sum(1 for term in NEGATIVE_TERMS if term in text)
        raw_polarity = 0.0
        if pos_hits + neg_hits > 0:
            raw_polarity = float(np.clip((pos_hits - neg_hits) / (pos_hits + neg_hits + 0.5), -1.0, 1.0))

        aspect_hits: dict[str, int] = {}
        for aspect in ASPECT_NAMES:
            terms = self.keywords.get(aspect, [])
            aspect_hits[aspect] = sum(1 for kw in terms if kw.lower() in text)

        best_aspect = max(ASPECT_NAMES, key=lambda a: aspect_hits.get(a, 0))
        if aspect_hits.get(best_aspect, 0) == 0:
            best_aspect = "MARKET_SECTOR"

        total_hits = sum(aspect_hits.values())
        aspect_scores: dict[str, float] = {}
        for aspect in ASPECT_NAMES:
            if total_hits > 0:
                weight = aspect_hits[aspect] / total_hits
            else:
                weight = 1.0 if aspect == "MARKET_SECTOR" else 0.0
            aspect_scores[aspect] = round(raw_polarity * weight, 4)
        return best_aspect, round(raw_polarity, 4), aspect_scores

    def annotate_news_frame(self, news_df: pd.DataFrame) -> pd.DataFrame:
        if news_df.empty:
            out = news_df.copy()
            out["aspect"] = pd.Series(dtype="string")
            out["sentiment_score"] = pd.Series(dtype="float64")
            return out
        df = news_df.copy()
        titles = df["title"].fillna("").astype(str).tolist()
        sapos = df["sapo"].fillna("").astype(str).tolist() if "sapo" in df.columns else [""] * len(df)
        aspects = []
        scores = []
        for t, s in zip(titles, sapos):
            asp, pol, _ = self.score_article(t, s)
            aspects.append(asp)
            scores.append(pol)
        df["aspect"] = aspects
        df["sentiment_score"] = scores
        return df

    def build_daily_panel(
        self,
        news_df: pd.DataFrame,
        dates: list[str],
        tickers: list[str],
        sectors: list[str],
    ) -> dict[str, np.ndarray]:
        """Tổng hợp cảm xúc theo ngày với Hierarchical Fallback + Exponential Decay (lambda=0.5)."""
        t_len, n_stocks, n_aspects = len(dates), len(tickers), len(ASPECT_NAMES)
        panel = np.zeros((t_len, n_stocks, n_aspects), dtype=np.float32)
        counts = np.zeros((t_len, n_stocks), dtype=np.float32)
        dispersion = np.zeros((t_len, n_stocks), dtype=np.float32)

        if news_df.empty:
            return {
                "sentiment": panel,
                "news_count": counts,
                "news_shock": np.zeros_like(counts),
                "dispersion": dispersion,
                "aspect_names": list(ASPECT_NAMES),
            }

        df = news_df.copy()
        if "aspect" not in df.columns or "sentiment_score" not in df.columns:
            df = self.annotate_news_frame(df)
        df["trading_date_str"] = df["trading_date"].astype(str).str.slice(0, 10)
        df = df[df["trading_date_str"].isin(set(dates)) & df["ticker"].isin(set(tickers))]

        date_idx = {d: i for i, d in enumerate(dates)}
        ticker_idx = {tk: i for i, tk in enumerate(tickers)}
        aspect_idx = {a: i for i, a in enumerate(ASPECT_NAMES)}
        ticker_sector = dict(zip(tickers, sectors))

        if not df.empty:
            for (d_str, tk), grp in df.groupby(["trading_date_str", "ticker"]):
                ti, ni = date_idx[d_str], ticker_idx[tk]
                counts[ti, ni] = float(len(grp))
                dispersion[ti, ni] = float(grp["sentiment_score"].std(ddof=0) or 0.0)
                for asp, sub in grp.groupby("aspect"):
                    if asp in aspect_idx:
                        panel[ti, ni, aspect_idx[asp]] = float(sub["sentiment_score"].mean())

        # Hierarchical fallback theo ngành + phân rã mũ lambda = 0.5 theo đặc tả TV1
        sector_members: dict[str, list[int]] = {}
        for idx, sec in enumerate(sectors):
            sector_members.setdefault(sec, []).append(idx)

        decayed = np.zeros_like(panel)
        for ti in range(t_len):
            sec_means = {}
            for sec, idxs in sector_members.items():
                active = [j for j in idxs if counts[ti, j] > 0]
                if active:
                    sec_means[sec] = panel[ti, active].mean(axis=0) * 0.5
                else:
                    sec_means[sec] = np.zeros(n_aspects, dtype=np.float32)

            for ni, tk in enumerate(tickers):
                if counts[ti, ni] > 0:
                    decayed[ti, ni] = panel[ti, ni]
                else:
                    prev = decayed[ti - 1, ni] * self.decay_lambda if ti > 0 else 0.0
                    decayed[ti, ni] = prev + 0.25 * sec_means[ticker_sector[tk]]

        # Cú sốc khối lượng tin tức (News Volume Shock Z-score trượt 20 phiên)
        news_shock = np.zeros_like(counts)
        for ti in range(t_len):
            start = max(0, ti - 20)
            hist = counts[start : ti + 1]
            mu = hist.mean(axis=0)
            sd = np.maximum(hist.std(axis=0), 0.5)
            news_shock[ti] = np.clip((counts[ti] - mu) / sd, -3.0, 5.0)

        return {
            "sentiment": decayed,
            "news_count": counts,
            "news_shock": news_shock,
            "dispersion": dispersion,
            "aspect_names": list(ASPECT_NAMES),
        }


def get_sentiment_plugin():
    """Tự động phát hiện module PhoBERT-ABSA của TV1 nếu đã bàn giao, ngược lại dùng bản v1."""
    tv1_spec = importlib.util.find_spec("src.sentiment_absa")
    if tv1_spec is not None:
        try:
            module = importlib.import_module("src.sentiment_absa")
            if hasattr(module, "get_production_absa_plugin"):
                return module.get_production_absa_plugin()
        except Exception:
            pass
    return KeywordAspectSentimentV1()


def get_plugin_status(live_dir: Path | None = None) -> dict:
    """Báo cáo trạng thái sẵn sàng của các ổ cắm tích hợp TV1 & TV3 cho API/Dashboard."""
    sentiment_plugin = get_sentiment_plugin()
    tv1_tensor = (PROJECT_ROOT / "data/tensors/sentiment_tensors_v2.pt").exists() or (
        PROJECT_ROOT / "data/tensors/sentiment_tensors.pt"
    ).exists()
    tv3_multimodal = (PROJECT_ROOT / "src/models/multimodal_st_gat.py").exists() or (
        live_dir is not None and (live_dir / "plugins/tv3_multimodal_preds.csv").exists()
    )
    return {
        "tv1_sentiment": {
            "active_provider": sentiment_plugin.plugin_name,
            "phobert_ready": bool(sentiment_plugin.is_phobert or tv1_tensor),
            "interface": "src.sentiment_absa.get_production_absa_plugin() | data/tensors/sentiment_tensors_v2.pt",
            "status": "upgraded" if sentiment_plugin.is_phobert else "active_v1_fallback",
        },
        "tv2_spillover_graph": {
            "active_provider": "diebold_yilmaz_var1_fevd_icb_v2",
            "status": "production_active",
        },
        "tv3_forecaster": {
            "active_provider": "full_multimodal_st_gat" if tv3_multimodal else "spillover_st_gat_price_graph",
            "multimodal_ready": bool(tv3_multimodal),
            "interface": "MLflow Registry model='vn_volatility_stgat' | --custom-preds CSV",
            "status": "upgraded" if tv3_multimodal else "active_price_graph_champion",
        },
    }
