"""Cross-check public research artifacts without loading checkpoints or running notebooks."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FINAL = REPORTS / "final"
VARIANTS = {"P2": "M0", "P3": "M1", "P4": "U-P", "P5": "Gate-M1", "P6": "Gate-U-P"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(left, right, label):
    require(math.isclose(float(left), float(right), rel_tol=1e-8, abs_tol=1e-7),
            f"{label}: {left} != {right}")


def table(path, *keys):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = {}
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in keys)
            require(key not in records, f"{path.name}: duplicate {key}")
            records[key] = row
        return records


def check_sources():
    # Compile cells only. The Kaggle workers need private data and GPU access.
    notebooks = list((ROOT / "kaggle").glob("*.ipynb"))
    expected = {"Label-Context-Evidence", "PhoBERT-Final", "Train-PhoBERT-Final",
                "Train-ST-GAT-Final", "Evaluate-Event-Gated-Ensemble"}
    require({p.stem for p in notebooks} == expected, "Check public Kaggle notebook names")
    for file in notebooks:
        require(file.stat().st_size < 1_000_000, f"{file.name} exceeds upload limit")
        cells = json.loads(file.read_text(encoding="utf-8"))["cells"]
        require(any(c["cell_type"] == "code" and c["source"] for c in cells), f"Empty {file.name}")
        for cell in cells:
            if cell["cell_type"] == "code":
                require(not cell["outputs"], f"Remove private outputs from {file.name}")
                compile("".join(cell["source"]), file.name, "exec")
    manifest = json.loads((ROOT / "data/preperiod/release/manifest.json").read_text(encoding="utf-8"))
    require(len(manifest["sha256"]) == 21 and
            "data/preperiod/processed/graph_walk_forward.csv" in manifest["sha256"],
            "Incomplete release manifest")
    for name, expected in manifest["sha256"].items():
        data = (ROOT / name).read_bytes()
        # Match the replay loader when Git checks out text with Windows line endings.
        if Path(name).suffix in {".csv", ".toml"}:
            data = data.replace(b"\r\n", b"\n")
        require(hashlib.sha256(data).hexdigest() == expected,
                f"Preperiod-2025.2 mismatch: {name}")
    labels = table(REPORTS / "phobert_final/balance_before_after.csv", "aspect", "label")
    quality = json.loads((REPORTS / "phobert_final/quality.json").read_text(encoding="utf-8"))
    aspects = {"EARNINGS", "FINANCIAL_HEALTH", "CORPORATE_ACTIONS", "GOVERNANCE",
               "MACRO_POLICY", "INDUSTRY", "MARKET_SENTIMENT", "BUSINESS_OUTLOOK"}
    states = {"Absent", "-2", "-1", "0", "1", "2"}
    require(set(labels) == {(a, s) for a in aspects for s in states}, "Label coverage")
    require(all(int(r["kept"]) > 0 for r in labels.values()), "Empty label group")
    require(sum(int(r["kept"]) for r in labels.values()) == quality["kept_train"], "Train masks")
    runs = table(REPORTS / "phobert_final/results/runs.csv", "config", "seed")
    configs = {"title_weighted", "context_uniform", "context_weighted"}
    require(set(runs) == {(c, s) for c in configs for s in ("42", "123", "2026")}, "PhoBERT runs")
    print(f"OK · {len(notebooks)} notebooks · {len(manifest['sha256'])} release files · 48 labels · 9 runs")


def check_results():
    forecast = table(FINAL / "forecast.csv", "period", "cohort", "strategy", "subset")
    books = table(FINAL / "comparison.csv", "period", "cohort", "strategy")
    tests = table(FINAL / "tests.csv", "period", "cohort", "metric", "strategy", "baseline")
    require((len(forecast), len(books), len(tests)) == (60, 172, 132), "Incomplete G tables")
    for year, source, sessions in [("2025", "historical_2025.csv", 212),
                                    ("2026", "results/comparison.csv", 233)]:
        previous = table(REPORTS / "event_gated" / source, "cohort", "variant")
        family = sorted((r for k, r in tests.items() if k[0] == year), key=lambda r: float(r["p"]))
        require(len(family) == 66, f"Holm family for {year}")
        adjusted = 0.0
        for i, r in enumerate(family):
            require(r["block"] == "10" and 0 <= float(r["p"]) <= 1, "Invalid primary test")
            adjusted = max(adjusted, min(1.0, (len(family) - i) * float(r["p"])))
            close(adjusted, r["p_holm"], "Holm")
            require(r["metric"] in {"qlike", "vol_pp", "return_pp", "noninferiority"}, "Test metric")
            if r["metric"] == "qlike":
                continue  # Per-day mean loss differs from the per-cell score when prices are missing.
            field = "vol_pct" if r["metric"] == "vol_pp" else "net_pct"
            x, y = [books[year, r["cohort"], r[key]] for key in ("strategy", "baseline")]
            close(float(x[field]) - float(y[field]), r["delta"], f"{year} {field}")
        for cohort in ("preperiod", "study"):
            key = (year, cohort)
            group = [r for k, r in books.items() if k[:2] == key]
            require(len(group) == 43, f"Strategy count for {key}")
            for r in group:
                require(int(r["sessions"]) == sessions and r["scenario"] == "main", str(key))
                close(100 * (float(r["end_nav"]) / float(r["capital"]) - 1), r["net_pct"], "NAV")
            scores = {}
            for code, variant in VARIANTS.items():
                total, fresh, quiet = [forecast[year, cohort, code, sub] for sub in ("all", "fresh", "quiet")]
                n, a, b = [int(r["observations"]) for r in (total, fresh, quiet)]
                require(n == a + b and 0 < n <= sessions * 30, "Observation counts")
                scores[code] = float(total["qlike"])
                close((a * float(fresh["qlike"]) + b * float(quiet["qlike"])) / n, scores[code], "Subsets")
                close(previous[cohort, variant]["qlike"], scores[code], f"D vs G {key} {code}")
            gain = 100 * (1 - scores["P6"] / scores["P5"])
            p = float(tests[year, cohort, "qlike", "P6", "P5"]["p_holm"])
            net = float(books[year, cohort, "P6_COST"]["net_pct"])
            print(f"{year} {cohort:9} · QLIKE P6 {scores['P6']:.6f} · giảm so với P5 {gain:.3f}%"
                  f" · p Holm {p:.4f} · P6_COST {net:+.2f}%")
    print("OK · 60 forecast rows · 172 portfolio rows · 132 primary tests")


if __name__ == "__main__":
    check_sources()
    check_results()
