"""Shared configuration for standalone modules and isolated pipeline builds."""
import os
from pathlib import Path
import tomllib

PROJECT = Path(__file__).resolve().parents[1]
CONFIG = Path(os.environ.get("STOCK_CONFIG", PROJECT / "pipeline.toml"))
with CONFIG.open("rb") as stream:
    SETTINGS = tomllib.load(stream)

INPUT = SETTINGS["data"]
GRAPH = SETTINGS["graph"]
EVAL = SETTINGS["evaluation"]
WINDOW_SIZE = GRAPH["window"]
WINDOW_GRID = GRAPH["windows"]
FEVD_HORIZON = GRAPH["horizon"]
WARMUP = max(WINDOW_GRID) - WINDOW_SIZE
if (any(len(values) != len(set(values)) or not values
        for values in (WINDOW_GRID, GRAPH["top_k"], GRAPH["gamma"]))
        or any(k < 1 or k >= 30 for k in GRAPH["top_k"])
        or any(not 0 <= g <= 1 for g in GRAPH["gamma"]) or FEVD_HORIZON < 1):
    raise ValueError("Lưới tham số không hợp lệ.")
if WINDOW_SIZE < 22 or WINDOW_SIZE not in WINDOW_GRID or min(WINDOW_GRID) < 3 or WARMUP < 9:
    raise ValueError("Cần đủ lịch sử cho đặc trưng, VAR và chuỗi GRU 10 phiên.")
if not 0 < EVAL["train_pct"] < EVAL["train_pct"] + EVAL["validation_pct"] < 100:
    raise ValueError("Tỷ lệ chia tập không hợp lệ.")

ROOT = Path(os.environ.get("STOCK_OUTPUT", PROJECT)).resolve()
COHORT = os.environ.get("STOCK_COHORT", "study")
if COHORT not in {"study", "preperiod"}:
    raise ValueError("Sai rổ nghiên cứu.")
DATA = ROOT / "data" if COHORT == "study" else ROOT / "data/preperiod"
PROCESSED_DIR = DATA / "processed"
TENSORS_DIR = DATA / "tensors"
REPORTS = ROOT / "reports" if COHORT == "study" else ROOT / "reports/preperiod"
FIGURES_DIR = REPORTS / "figures"
