"""Weak supervision for the training years only. No prices or future returns."""
import json
import re

from src.radar.plugins import ASPECT_NAMES, NEGATIVE_TERMS, POSITIVE_TERMS
from src.settings import PROJECT

CLASSES = ("absent", "negative", "neutral", "positive")
TERMS = json.loads((PROJECT / "src/data_collection/aspect_keywords.json").read_text(encoding="utf-8"))
TERMS["EARNINGS"] += ["báo lãi", "thua lỗ", "lãi trước", "lãi sau", "lợi tức", "bctc", "lnst"]
TERMS["CORP_GOV"] += ["hđqt", "đhcđ", "bks", "cbtt", "người nội bộ", "cổ đông lớn",
                      "quyền mua", "niêm yết", "chuyển nhượng", "phát hành", "giao dịch cổ phiếu"]
TERMS["MARKET_SECTOR"] += ["cổ phiếu", "thị giá", "vốn hóa", "tăng trần", "giảm sàn", "vn-index"]
PATTERNS = {name: re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, terms)) + r")(?!\w)")
            for name, terms in TERMS.items()}
POS = (*POSITIVE_TERMS, "lãi tăng", "tăng trần", "vượt đỉnh", "tăng gấp", "tăng tốc",
       "hoàn thành", "được chấp thuận", "thành công", "tăng vọt", "thoát lỗ")
NEG = (*NEGATIVE_TERMS, "bị phạt", "giảm sàn", "nợ thuế", "chậm trả", "bị loại",
       "lỗ nặng", "giảm lãi", "lãi giảm", "lỗ lũy kế", "khó khăn", "mất thị phần")


def weak_labels(title):
    votes = {name: [] for name in ASPECT_NAMES}
    for clause in re.split(r"[;!?]|,\s+|\b(?:nhưng|tuy nhiên|trong khi|mặc dù|dù)\b", title.lower()):
        clause = clause.replace("sau thuế", "sau_thuế").replace("trước thuế", "trước_thuế")
        positive = sum(term in clause for term in POS)
        negative = sum(term in clause for term in NEG)
        positive += bool(re.search(r"\btăng (?:hơn |gần )?\d", clause))
        negative += bool(re.search(r"\bgiảm (?:hơn |gần )?\d", clause))
        for name, pattern in PATTERNS.items():
            text = clause if name == "MACRO_POLICY" else clause.replace("_", " ")
            if pattern.search(text):
                votes[name].append(positive - negative)
    result = []
    for name in ASPECT_NAMES:
        scores = votes[name]
        if not scores:
            result.append(0)
        else:
            total = sum(scores)
            result.append(2 + (total > 0) - (total < 0))
    return result
