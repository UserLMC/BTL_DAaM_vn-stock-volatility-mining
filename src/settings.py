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
FOLDS = GRAPH["folds"]
TOP_K_GRID = GRAPH["top_k"]
SHORTLIST_SIZE = GRAPH["shortlist_size"]
WARMUP = GRAPH["warmup"]
CANDIDATE_COUNT = (len(WINDOW_GRID) * len(HORIZONS) * len(TOP_K_GRID)
                   * sum(g < 1 for g in GRAPH["gamma"]) + int(1 in GRAPH["gamma"]))
if (any(len(values) != len(set(values)) or not values
        for values in (WINDOW_GRID, HORIZONS, TOP_K_GRID, SEEDS, GRAPH["gamma"]))
        or any(type(h) is not int or h < 1 for h in HORIZONS)
        or any(type(k) is not int or not 1 <= k < 30 for k in TOP_K_GRID)
        or any(type(w) is not int or not 3 <= w <= WINDOW_SIZE for w in WINDOW_GRID)
        or type(SHORTLIST_SIZE) is not int or not 1 <= SHORTLIST_SIZE <= CANDIDATE_COUNT
        or type(FOLDS) is not int or FOLDS < 2 or len(SEEDS) < 2
        or any(type(s) is not int or not 0 <= s < 2**32 for s in SEEDS)
        or type(FEVD_HORIZON) is not int or FEVD_HORIZON not in HORIZONS
        or any(not 0 <= g <= 1 for g in GRAPH["gamma"])):
    raise ValueError("Lưới tham số không hợp lệ.")
if WINDOW_SIZE < 22 or WINDOW_SIZE not in WINDOW_GRID or type(WARMUP) is not int or WARMUP < 9:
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
