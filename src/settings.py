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
HORIZONS = GRAPH.get("horizons", [FEVD_HORIZON])
SEEDS = GRAPH.get("seeds", [42, 123, 2026])
FOLDS = GRAPH.get("folds", 3)
SELECTION_WINDOW = GRAPH.get("selection_window", min(WINDOW_GRID))
SELECTION_TOP_K = GRAPH.get("selection_top_k", min(GRAPH.get("top_k", [3])))
WARMUP = max(WINDOW_GRID) - WINDOW_SIZE
if (any(len(values) != len(set(values)) or not values
        for values in (WINDOW_GRID, HORIZONS, SEEDS, GRAPH["gamma"]))
        or any(type(h) is not int or h < 1 for h in HORIZONS)
        or type(FOLDS) is not int or FOLDS < 2
        or any(type(s) is not int or not 0 <= s < 2**32 for s in SEEDS)
        or SELECTION_WINDOW not in WINDOW_GRID or type(SELECTION_TOP_K) is not int
        or not 1 <= SELECTION_TOP_K < 30 or type(FEVD_HORIZON) is not int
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
