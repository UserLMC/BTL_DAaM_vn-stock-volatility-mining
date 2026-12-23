"""Score only paired forecasts issued before the target exchange session."""
from datetime import datetime, timedelta, timezone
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


def issue_forecasts(store, panel, predictions, now=None):
    """The first timely forecast for each session wins, even across API restarts."""
    now = (now or datetime.now(ICT)).astimezone(ICT)
    target = panel["next_trading_date"]
    source = panel["last_closed_date"]
    today = now.date().isoformat()
    if (target != next_business_date(source) or today < source or today > target
            or (source == today and now.hour < 15) or (target == today and now.hour >= 9)):
        return False
    if len(predictions) != 2:
        raise ValueError("Cần hai lần huấn luyện khác nhau.")
    values = {}
    for run, preds in predictions.items():
        if len(preds) != len(panel["tickers"]) or not np.isfinite(preds).all() or np.any(preds <= 0):
            raise ValueError("Dự báo không hợp lệ.")
        values[run] = dict(zip(panel["tickers"], map(float, preds)))
    with store._connect() as conn:
        inserted = conn.execute(
            """INSERT OR IGNORE INTO paired_forecasts
               (target_date, issued_at, pair_key, champion_run, forecasts) VALUES (?,?,?,?,?)""",
            (target, now.isoformat(), _pair_key(values), next(iter(values)), json.dumps(values)),
        )
        return inserted.rowcount == 1


def frozen_forecasts(store, panel, runs):
    with store._connect() as conn:
        row = conn.execute(
            "SELECT forecasts FROM paired_forecasts WHERE target_date=? AND pair_key=?",
            (panel["next_trading_date"], _pair_key(runs)),
        ).fetchone()
    if not row:
        return None
    saved = json.loads(row["forecasts"])
    return [np.array([saved[run][tk] for tk in panel["tickers"]]) for run in runs]


def score_forecasts(store, panel, now=None):
    """Serialize concurrent refreshes. Each issued pair is scored at most once."""
    now = (now or datetime.now(ICT)).astimezone(ICT)
    today = now.date().isoformat()
    indices = {d: i for i, d in enumerate(panel["dates"])}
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
            if day not in indices or (day == today and now.hour < 15):
                continue
            i = indices[day]
            forecasts = json.loads(row["forecasts"])
            actuals = {}
            for j, ticker in enumerate(panel["tickers"]):
                y = float(panel["y"][i, j])
                if (panel["observed"][i, j] and isfinite(y) and y >= 0
                        and all(ticker in preds for preds in forecasts.values())):
                    actuals[ticker] = y
            if len(actuals) < ceil(MIN_COVERAGE * len(panel["tickers"])):
                continue
            scores = {run: mean(compute_pointwise_qlike(y, preds[tk]) for tk, y in actuals.items())
                      for run, preds in forecasts.items()}
            conn.execute(
                "UPDATE paired_forecasts SET actuals=?, scores=?, scored_at=? WHERE target_date=?",
                (json.dumps(actuals), json.dumps(scores), now.isoformat(), day),
            )
            scored += 1
        return scored
