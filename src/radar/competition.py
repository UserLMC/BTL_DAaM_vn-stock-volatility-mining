"""Score only paired forecasts issued before the target exchange session (with SHA256 prospective seal)."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from math import ceil, isfinite
from statistics import mean

import numpy as np

from .calendar import next_business_date
from .mlflow_registry import compute_pointwise_qlike

ICT = timezone(timedelta(hours=7))
WINDOW = 20
MIN_COVERAGE = 0.8


def _pair_key(runs):
    return json.dumps(sorted(runs))


def _compute_receipt_hash(target_date: str, issued_at: str, values: dict, fresh_counts: dict | None = None) -> str:
    payload = json.dumps(
        {
            "target_date": target_date,
            "issued_at": issued_at,
            "forecasts": values,
            "fresh_counts": fresh_counts or {},
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(payload).hexdigest()


def _summary(conn, runs):
    champion, challenger = runs
    rows = conn.execute(
        """SELECT target_date, scores FROM paired_forecasts
           WHERE pair_key=? AND scores IS NOT NULL ORDER BY target_date DESC LIMIT ?""",
        (_pair_key(runs), WINDOW),
    ).fetchall()
    scores = [json.loads(row["scores"]) for row in rows]
    return {
        "window": WINDOW, "auto_switch": False, "sessions": len(rows),
        "last_scored": rows[0]["target_date"] if rows else None,
        "champion_qlike": mean(s[champion] for s in scores) if scores else None,
        "challenger_qlike": mean(s[challenger] for s in scores) if scores else None,
        "challenger_wins": sum(s[challenger] < s[champion] for s in scores),
    }


def competition_status(store, champion, challenger):
    if not challenger:
        return None
    runs = (champion["run_id"], challenger["run_id"])
    with store._connect() as conn:
        result = _summary(conn, runs)
        pending = conn.execute(
            "SELECT MAX(target_date) FROM paired_forecasts WHERE pair_key=? AND scored_at IS NULL",
            (_pair_key(runs),),
        ).fetchone()[0]
    return {**result, "pending_date": pending}


def issue_forecasts(store, panel, predictions, now=None, fresh_counts: dict[str, int] | None = None):
    """Niêm phong dự báo chính thức từ 08:00 đến trước 09:00 ICT của ngày mục tiêu.

    Không đóng băng sớm vào 15:45 chiều hôm trước để tin tức qua đêm đến sáng 08:00-08:50 luôn được đưa vào dự báo!
    Lần niêm phong hợp lệ đầu tiên trước 09:00 sáng ngày mục tiêu là bất biến (INSERT OR IGNORE).
    """
    now = (now or datetime.now(ICT)).astimezone(ICT)
    target = panel["next_trading_date"]
    source = panel["last_closed_date"]
    today = now.date().isoformat()
    if target != next_business_date(source) or today != target or now.hour != 8:
        return False
    if len(predictions) != 2:
        raise ValueError("Cần hai lần huấn luyện khác nhau.")
    universe = panel.get("universe")
    selected = set(universe["active"] if universe else panel["tickers"])
    if not selected or not selected.issubset(panel["tickers"]):
        raise ValueError("Rổ chốt rỗng hoặc lệch trục mã.")
    values = {}
    for run, preds in predictions.items():
        if len(preds) != len(panel["tickers"]) or not np.isfinite(preds).all() or np.any(preds <= 0):
            raise ValueError("Dự báo không hợp lệ.")
        values[run] = {tk: float(v) for tk, v in zip(panel["tickers"], preds) if tk in selected}
    issued_iso = now.isoformat()
    if fresh_counts is None and "sent_panel" in panel:
        cnt_row = panel["sent_panel"]["news_count"][-1]
        fresh_counts = {tk: int(c) for tk, c in zip(panel["tickers"], cnt_row) if tk in selected}
    receipt_hash = _compute_receipt_hash(target, issued_iso, values, fresh_counts)
    store.ensure_schema()
    with store._connect() as conn:
        if universe:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT snapshot FROM universe_snapshots WHERE target_date=?", (target,)).fetchone()
            if not row or json.loads(row[0]) != universe:
                raise RuntimeError("Rổ đã thay đổi trong khi suy luận. Cần chạy lại trước khi chốt.")
        inserted = conn.execute(
            """INSERT OR IGNORE INTO paired_forecasts
               (target_date, issued_at, pair_key, champion_run, forecasts, receipt_hash, fresh_counts)
               VALUES (?,?,?,?,?,?,?)""",
            (
                target,
                issued_iso,
                _pair_key(values),
                next(iter(values)),
                json.dumps(values),
                receipt_hash,
                json.dumps(fresh_counts or {}),
            ),
        )
        return inserted.rowcount == 1


def frozen_forecasts(store, panel, runs, fallback=None):
    store.ensure_schema()
    with store._connect() as conn:
        row = conn.execute(
            "SELECT forecasts FROM paired_forecasts WHERE target_date=? AND pair_key=?",
            (panel["next_trading_date"], _pair_key(runs)),
        ).fetchone()
    if not row:
        return None
    saved = json.loads(row["forecasts"])
    selected = set((panel.get("universe") or {}).get("active", panel["tickers"]))
    if any(set(saved[run]) != selected for run in runs):
        raise ValueError("Rổ đã chốt không khớp dự báo lưu trong SQLite.")
    return [np.array([saved[run][tk] if tk in selected else (fallback[i][j] if fallback is not None else np.nan)
                      for j, tk in enumerate(panel["tickers"])]) for i, run in enumerate(runs)]


def score_forecasts(store, panel, now=None):
    """Serialize concurrent refreshes. Each issued pair is scored at most once."""
    now = (now or datetime.now(ICT)).astimezone(ICT)
    today = now.date().isoformat()
    indices = {d: i for i, d in enumerate(panel["dates"])}
    store.ensure_schema()
    with store._connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        pending = conn.execute(
            """SELECT target_date, forecasts FROM paired_forecasts
               WHERE scored_at IS NULL AND target_date<=? ORDER BY target_date""",
            (min(today, panel["last_closed_date"]),),
        ).fetchall()
        scored = 0
        for row in pending:
            day = row["target_date"]
            if day not in indices or (day == today and (now.hour, now.minute) < (15, 30)):
                continue
            i = indices[day]
            forecasts = json.loads(row["forecasts"])
            actuals = {}
            for j, ticker in enumerate(panel["tickers"]):
                y = float(panel["y"][i, j])
                if (panel["observed"][i, j] and isfinite(y) and y >= 0
                        and all(ticker in preds for preds in forecasts.values())):
                    actuals[ticker] = y
            issued_count = len(next(iter(forecasts.values())))
            if not issued_count or len(actuals) < ceil(MIN_COVERAGE * issued_count):
                continue
            scores = {run: mean(compute_pointwise_qlike(y, preds[tk]) for tk, y in actuals.items())
                      for run, preds in forecasts.items()}
            conn.execute(
                "UPDATE paired_forecasts SET actuals=?, scores=?, scored_at=? WHERE target_date=?",
                (json.dumps(actuals), json.dumps(scores), now.isoformat(), day),
            )
            scored += 1
        return scored


def list_forward_log(
    store,
    champion_run: str | None = None,
    challenger_run: str | None = None,
    limit: int = 200,
) -> list[dict]:
    """Xuất nhật ký các phiên dự báo tiến về trước đã niêm phong (kèm SHA256 và điểm QLIKE thực tế)."""
    store.ensure_schema()
    with store._connect() as conn:
        rows = conn.execute(
            """SELECT target_date, issued_at, pair_key, champion_run, scored_at, actuals, scores, forecasts,
                      receipt_hash, fresh_counts
               FROM paired_forecasts ORDER BY target_date DESC LIMIT ?""",
            (int(limit),),
        ).fetchall()
    out = []
    for r in rows:
        scores = json.loads(r["scores"]) if r["scores"] else {}
        actuals = json.loads(r["actuals"]) if r["actuals"] else {}
        fresh = json.loads(r["fresh_counts"]) if r["fresh_counts"] else {}
        runs = json.loads(r["pair_key"]) if r["pair_key"] else []
        champ_key = champion_run if (champion_run and champion_run in scores) else r["champion_run"]
        chal_key = challenger_run if (challenger_run and challenger_run in scores) else next(
            (k for k in runs if k != champ_key), None
        )
        champ_q = scores.get(champ_key)
        chal_q = scores.get(chal_key) if chal_key else None
        out.append(
            {
                "target_date": r["target_date"],
                "issued_at": r["issued_at"],
                "receipt_hash": r["receipt_hash"] or "",
                "scored_at": r["scored_at"],
                "n_actuals": len(actuals),
                "n_issued": len(next(iter(json.loads(r["forecasts"]).values()))),
                "fresh_news_tickers": sum(1 for v in fresh.values() if int(v or 0) > 0),
                "champion_qlike": round(float(champ_q), 6) if champ_q is not None else None,
                "challenger_qlike": round(float(chal_q), 6) if chal_q is not None else None,
                "delta_qlike": round(float(champ_q - chal_q), 6) if (champ_q is not None and chal_q is not None) else None,
            }
        )
    return out
