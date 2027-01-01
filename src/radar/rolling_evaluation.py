"""Retrospective membership replay, separate from immutable pre-market receipts."""
from collections import defaultdict
from hashlib import sha256
import json
from math import ceil, sqrt, isfinite
from statistics import mean

from .competition import MIN_COVERAGE, _pair_key
from .mlflow_registry import compute_pointwise_qlike
from .rolling import overrides, select_members
from .universe_version import save_json


def errors(points):
    return dict(n=len(points),
                qlike=round(mean(compute_pointwise_qlike(y, p) for y,p in points), 6) if points else None,
                rmse=round(sqrt(mean((y-p)**2 for y,p in points)), 8) if points else None)


def forward_by_sector(store, runs, limit=20):
    if len(runs) != 2:
        return {}
    groups = defaultdict(list)
    with store._connect() as conn:
        rows = conn.execute(
            """SELECT p.forecasts, p.actuals, s.snapshot FROM paired_forecasts p
               JOIN universe_snapshots s USING(target_date)
               WHERE p.pair_key=? AND p.scored_at IS NOT NULL
               ORDER BY p.target_date DESC LIMIT ?""", (_pair_key(runs),limit)).fetchall()
    for row in rows:
        members = json.loads(row["snapshot"])["members"]
        pred = json.loads(row["forecasts"])[runs[0]]
        for tk, y in json.loads(row["actuals"]).items():
            groups[members[tk]["sector"]].append((y, pred[tk]))
    return dict(sessions=len(rows), sectors={key: errors(pts) for key,pts in groups.items()})


def evaluation_key(store, state):
    files = [store.ohlcv_path, store.news_path, store.live_dir / "official_events.csv",
             store.live_dir / "universe_events.csv"]
    meta = [state["panel"]["universe"]["pool_version"], list(state["runs"]),
            [p.stat().st_mtime_ns if p.exists() else None for p in files]]
    return sha256(json.dumps(meta).encode()).hexdigest()


def replay(service):
    store = service.store
    if service.research_mode or not store.rolling:
        raise ValueError("Chỉ đánh giá kho live động.")
    state = service._get_or_compute_state()
    panel = state["panel"]
    key = evaluation_key(store, state)
    frame = store.load_ohlcv()
    sectors = dict(zip(panel["tickers"], panel["sectors"]))
    window = state["champion_meta"]["window"]
    groups = defaultdict(list)
    points, daily = [], []
    previous = None
    for i, day in enumerate(panel["dates"]):
        if not window["test_start"] <= day <= window["test_end"]:
            continue
        if not i:
            raise ValueError("Thiếu phiên liền trước để chọn rổ.")
        source = panel["dates"][i-1]
        u = select_members(frame, sectors, source, previous, overrides(store,day,sectors))
        if u["target_date"] != day:
            raise ValueError(f"Lịch sử thiếu phiên trước {day}.")
        chosen = set(u["active"])
        observed = {tk: (float(panel["y"][i,j]),float(state["hist_preds"][i,j]))
                    for j,tk in enumerate(panel["tickers"]) if tk in chosen and panel["observed"][i,j]}
        if any(not isfinite(y) or y < 0 or not isfinite(p) or p <= 0 for y,p in observed.values()):
            raise ValueError(f"Dự báo hoặc giá trị thực không hợp lệ ngày {day}.")
        scored = bool(chosen and len(observed) >= ceil(MIN_COVERAGE*len(chosen)))
        if scored:
            for tk, pair in observed.items():
                groups[sectors[tk]].append(pair)
                points.append(pair)
        daily.append(dict(target=day, source=source, active=u["active"], observed=len(observed), scored=scored,
                          joined=sorted(chosen-set(previous["active"])) if previous else [],
                          qlike=errors(list(observed.values()))["qlike"] if scored else None))
        previous = u
    if not daily or evaluation_key(store, state) != key:
        raise ValueError("Thiếu tập kiểm thử hoặc dữ liệu thay đổi khi đánh giá.")
    result = dict(key=key, pool_version=panel["universe"]["pool_version"], run_id=state["runs"][0],
                  start=daily[0]["target"], end=daily[-1]["target"], sessions=len(daily),
                  scored=sum(d["scored"] for d in daily), entries=sum(len(d["joined"]) for d in daily),
                  short_sessions=sum(len(d["active"]) < 30 for d in daily), **errors(points),
                  sectors={key:errors(pts) for key,pts in groups.items()})
    save_json(store.live_dir / "membership_replay.json", dict(summary=result, daily=daily))
    return result


def monitoring(store, state):
    path = store.live_dir / "membership_replay.json"
    summary = None
    if path.exists():
        summary = json.loads(path.read_text(encoding="utf8"))["summary"]
        if summary["run_id"] != state["runs"][0] or summary["pool_version"] != state["panel"]["universe"]["pool_version"]:
            summary = None
        else:
            summary["inputs_changed"] = evaluation_key(store,state) != summary["key"]
    return dict(replay=summary, forward=forward_by_sector(store,state["runs"]))
