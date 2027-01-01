"""Bind a live pool, including industry assignments, to an exact model pair."""
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from .config import get_ticker_exchange


def save_json(path, payload):
    with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as tmp:
        json.dump(payload, tmp, ensure_ascii=False, indent=2, allow_nan=False)
    Path(tmp.name).replace(path)


def normalize(meta):
    frame = meta.rename(columns={"icb_code2": "icbCode2"}).copy()
    for key in ("ticker", "sector", "icbCode2"):
        if key not in frame or frame[key].isna().any():
            raise ValueError(f"Thiếu {key} trong danh sách ứng viên.")
        frame[key] = frame[key].astype(str).str.strip()
    frame["ticker"] = frame.ticker.str.upper()
    if "exchange" not in frame:
        frame["exchange"] = frame.ticker.map(get_ticker_exchange)
    if (frame.ticker.duplicated().any() or not frame.ticker.str.fullmatch("[A-Z0-9]{2,10}").all()
            or not frame.icbCode2.str.fullmatch("[0-9]+").all() or frame.sector.eq("").any()
            or not frame.exchange.isin(["HOSE", "HNX", "UPCoM"]).all()):
        raise ValueError("Mã trùng hoặc thông tin ứng viên không hợp lệ.")
    return frame[["ticker", "sector", "icbCode2", "exchange"]].sort_values("ticker").reset_index(drop=True)


def pool_version(meta):
    rows = normalize(meta).to_dict("records")
    return sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()[:16]


def binding(store):
    meta = normalize(store.load_tickers())
    versions = {}
    for role in ("champion", "challenger"):
        folder = store.config.registry_dir / role
        details = (folder / "metadata.json").read_bytes()
        versions[role] = dict(run_id=json.loads(details)["run_id"],
                              metadata_sha256=sha256(details).hexdigest(),
                              model_sha256=sha256((folder / "checkpoint.pt").read_bytes()).hexdigest())
    return dict(pool_version=pool_version(meta), size=len(meta), models=versions)


def bind_pair(store, panel_tickers):
    import torch
    if not store.rolling:
        raise ValueError("Chỉ dùng cho kho động.")
    expected = normalize(store.load_tickers()).ticker.tolist()
    if list(panel_tickers) != expected:
        raise ValueError("Trục huấn luyện khác danh sách ứng viên.")
    payload = binding(store)
    for role in payload["models"]:
        ckpt = torch.load(store.config.registry_dir / role / "checkpoint.pt",
                          map_location="cpu", weights_only=True)
        if list(ckpt["tickers"]) != expected:
            raise ValueError(f"Trục mã {role} không khớp.")
    save_json(store.config.registry_dir / "universe.json", payload)
    return payload


def verify_pair(store):
    path = store.config.registry_dir / "universe.json"
    if not path.is_file():
        raise ValueError("Thiếu thông tin phiên bản rổ và cặp mô hình.")
    expected = json.loads(path.read_text(encoding="utf8"))
    if expected != binding(store):
        raise ValueError("Danh sách mã, ngành hoặc cặp mô hình khác phiên bản đã đăng ký.")
    return expected


def version_dir(root, version):
    if version in ("1", "rolling") or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}", version):
        raise ValueError("Tên phiên bản không hợp lệ.")
    return root / ("rolling-" + version)
