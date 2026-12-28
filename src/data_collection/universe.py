"""Nạp danh sách cổ phiếu ứng viên và phân nhóm nghiên cứu từ tệp tham chiếu ngoài."""
import csv
import os
from pathlib import Path

from src.settings import INPUT, PROJECT

DEFAULT_UNIVERSE_FILE = "candidate_universe.csv"


def resolve_universe_path(path: Path | str | None = None) -> Path:
    """Ưu tiên đường dẫn truyền trực tiếp, biến môi trường STOCK_UNIVERSE, cấu hình pipeline.toml, rồi mặc định."""
    raw = path or os.environ.get("STOCK_UNIVERSE") or INPUT.get("universe")
    if raw:
        candidate = Path(raw)
        return candidate if candidate.is_absolute() else PROJECT / candidate
    return PROJECT / INPUT["reference"] / DEFAULT_UNIVERSE_FILE


def load_candidate_metadata(path: Path | str | None = None) -> list[dict[str, str]]:
    """Đọc và kiểm tra bảng siêu dữ liệu ứng viên từ CSV (bắt buộc có ticker và sector, không trùng mã)."""
    source = resolve_universe_path(path)
    with source.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        if not {"ticker", "sector"}.issubset(fields):
            raise ValueError(f"Tệp ứng viên thiếu cột bắt buộc 'ticker' hoặc 'sector': {source}")
        rows: list[dict[str, str]] = []
        seen: set[str] = set()
        for row_idx, row in enumerate(reader, start=2):
            cleaned = {k: (v.strip() if isinstance(v, str) else "") for k, v in row.items() if k is not None}
            ticker = cleaned["ticker"].upper()
            sector = cleaned["sector"]
            if not ticker or not sector:
                raise ValueError(f"Thiếu ticker hoặc sector tại dòng {row_idx} trong {source}")
            if ticker in seen:
                raise ValueError(f"Trùng mã ứng viên '{ticker}' tại dòng {row_idx} trong {source}")
            seen.add(ticker)
            cleaned["ticker"] = ticker
            rows.append(cleaned)
    if not rows:
        raise ValueError(f"Tệp ứng viên rỗng: {source}")
    return rows


def load_candidate_pool(path: Path | str | None = None) -> dict[str, list[str]]:
    """Trả về ánh xạ {nhóm ngành: [danh sách mã]} theo đúng thứ tự trong tệp tham chiếu."""
    pool: dict[str, list[str]] = {}
    for row in load_candidate_metadata(path):
        pool.setdefault(row["sector"], []).append(row["ticker"])
    return pool


UNIVERSE_PATH = resolve_universe_path()
CANDIDATE_POOL = load_candidate_pool(UNIVERSE_PATH)
