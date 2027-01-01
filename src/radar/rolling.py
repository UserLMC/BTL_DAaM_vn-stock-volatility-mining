"""Point-in-time membership for a fixed model axis. Roles never change tensor order."""
from datetime import date
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from .calendar import next_business_date
from .config import RESEARCH_SETTINGS


def overrides(store, day, tickers):
    """Only explicit lifecycle records can declare a delisting or a suspension."""
    files = [store.live_dir / name for name in ("universe_events.csv", "official_events.csv")]
    frames = [pd.read_csv(p, dtype=str) for p in files if p.exists()]
    if not frames:
        return {}
    events = pd.concat(frames, ignore_index=True)
    if events.duplicated(["effective_date", "ticker"]).any():
        raise ValueError("Trùng ngày và mã trong dữ liệu sự kiện.")
    result = {}
    for event in events.sort_values("effective_date").itertuples():
        if (event.ticker not in tickers or event.status not in {"ACTIVE", "SUSPENDED", "REMOVED"}
                or date.fromisoformat(event.effective_date).isoformat() != event.effective_date):
            raise ValueError(f"Sự kiện không hợp lệ: {event}")
        if event.effective_date <= day:
            result[event.ticker] = event.status
    return result


def _period(iso, months):
    d = date.fromisoformat(iso)
    return d.year, (d.month - 1) // months


def select_members(prices, sectors, source, previous=None, events=None, pins=None):
    target = next_business_date(source)
    prior = (previous or {}).get("members", {})
    last = (previous or {}).get("target_date")
    review = {m: not last or _period(last, m) != _period(target, m) for m in (1, 3, 6)}
    start = (pd.Timestamp(source) + pd.Timedelta(days=1) - pd.DateOffset(years=1)).date().isoformat()
    frame = prices.loc[prices.trading_date.between(start, source)]
    days = sorted(frame.trading_date.unique())
    if len(days) < 120 or days[-1] != source:
        raise ValueError("Không đủ lịch sử chọn rổ.")
    cfg = RESEARCH_SETTINGS["data"]
    members = {}
    for tk, group in frame.groupby("ticker"):
        f = group.set_index("trading_date").reindex(days)
        valid = f.is_imputed.eq(False) & f.volume.gt(0) & f.close.gt(0)
        active = valid & f.high.gt(f.low)
        volume = f.volume.where(valid)
        impact = np.log(f.close.where(valid)).diff().abs() / volume
        lo, hi = impact.quantile([.01, .99])
        impact = impact.clip(lo, hi).mean()
        status = (events or {}).get(tk, "ACTIVE")
        reason = "manual" if status == "EXCLUDED" else "confirmed" if status != "ACTIVE" else ""
        if status == "ACTIVE" and not valid.iloc[-1]:
            status = "WATCHLIST" if valid.tail(3).any() else "UNAVAILABLE"
            reason = "missing_bar"
            origin = f["data_source"].iloc[-1] if "data_source" in f else None
            if origin in ("provider_gap", "quarantined_ohlc"):
                reason = origin
                if status == "WATCHLIST":
                    status = "DATA_GAP"
        if status == "ACTIVE" and (valid.mean() < cfg["min_coverage"] or
                                   active.mean() < cfg["min_active"] or not np.isfinite(impact)):
            status, reason = "WATCHLIST", "coverage"
        members[tk] = dict(sector=sectors[tk], status=status, reason=reason, role="RESERVE",
                           coverage=round(float(valid.mean()), 4), activity=round(float(active.mean()), 4),
                           volume=float(volume.median()) if valid.any() else 0.,
                           impact=float(impact) if np.isfinite(impact) else None,
                           rank=prior.get(tk, {}).get("rank"))
    if members.keys() != sectors.keys():
        raise ValueError("Trục mã chọn rổ khác trục mô hình.")
    for sector in sorted(set(sectors.values())):
        eligible = [tk for tk, r in members.items() if r["sector"] == sector and r["status"] == "ACTIVE"]
        held = [tk for tk, r in members.items() if r["sector"] == sector and r["status"] == "DATA_GAP"
                and prior.get(tk, {}).get("role") in ("CORE", "SATELLITE")]
        for tk in held:
            members[tk]["role"] = prior[tk]["role"]
        if review[1] and eligible:
            data = pd.DataFrame([members[tk] for tk in eligible], index=eligible)
            scores = .6 * data.volume.rank(pct=True) + .4 * data.impact.rank(pct=True, ascending=False)
            eligible.sort(key=lambda tk: (-round(scores[tk], 8), -members[tk]["volume"], tk))
            for i, tk in enumerate(eligible, 1):
                members[tk]["rank"] = i
        else:
            eligible.sort(key=lambda tk: (members[tk]["rank"] or 999, tk))
        for role, count, cycle in (("CORE", 3, 6), ("SATELLITE", 2, 3)):
            forced = [tk for tk in eligible if (pins or {}).get(tk) == role]
            keep = [] if review[cycle] else [tk for tk in eligible if prior.get(tk, {}).get("role") == role]
            free = count - sum(members[tk]["role"] == role for tk in held)
            others = [tk for tk in eligible if tk not in (pins or {})]
            chosen = list(dict.fromkeys(forced + keep + others + eligible))[:free]
            for tk in chosen:
                members[tk]["role"] = role
                eligible.remove(tk)
    for tk, r in members.items():
        del r["volume"], r["impact"]
        if r["status"] != "ACTIVE":
            r["rank"] = None
        r["previous_role"] = prior.get(tk, {}).get("role")
    active = sorted(tk for tk, r in members.items() if r["role"] != "RESERVE" and r["status"] == "ACTIVE")
    sector_health = {}
    for sector in sorted(set(sectors.values())):
        rows = [r for r in members.values() if r["sector"] == sector]
        ready = sum(r["status"] == "ACTIVE" and r["role"] == "RESERVE" for r in rows)
        issued = sum(r["status"] == "ACTIVE" and r["role"] != "RESERVE" for r in rows)
        sector_health[sector] = dict(candidates=len(rows), available=issued, reserves=ready,
                                     gaps=sum(r["reason"] in ("provider_gap","quarantined_ohlc") for r in rows),
                                     status="SHORT" if issued < 5 else "LOW" if ready < 2 else "OK")
    return dict(source_date=source, target_date=target, window_start=start, members=members, active=active,
                sector_health=sector_health,
                ranked_on=target if review[1] else previous["ranked_on"],
                review="CORE" if review[6] else "SATELLITE" if review[3] else "RESERVE" if review[1] else "DAILY")


def admin_rules(conn, target, sectors, events):
    """Apply the latest local exclusion per ticker without changing exchange data."""
    edits = {r["ticker"]:r for r in conn.execute(
        "SELECT * FROM live_edits WHERE effective<=? ORDER BY effective,id", (target,))}
    pins = {}
    for tk,row in edits.items():
        if tk not in sectors or row["action"] == "RESTORE":
            continue
        if events.get(tk, "ACTIVE") == "ACTIVE":
            events[tk] = "EXCLUDED"
        new = row["replacement"]
        if new and row["effective"] == target and sectors.get(new) == sectors[tk]:
            pins[new] = row["role"]
    return pins


def snapshot(store, prices, sectors, version=None):
    source = prices.trading_date.max()
    target = next_business_date(source)
    with store._connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        saved = conn.execute("SELECT snapshot FROM universe_snapshots WHERE target_date=?", (target,)).fetchone()
        if conn.execute("SELECT 1 FROM paired_forecasts WHERE target_date=?", (target,)).fetchone():
            if not saved:
                raise ValueError("Thiếu rổ đã chốt.")
            return json.loads(saved[0])
        prior = conn.execute("SELECT snapshot FROM universe_snapshots WHERE target_date<? "
                             "ORDER BY target_date DESC LIMIT 1", (target,)).fetchone()
        events = overrides(store, target, sectors)
        pins = admin_rules(conn, target, sectors, events) if store.rolling else {}
        result = select_members(prices, sectors, source, json.loads(prior[0]) if prior else None, events, pins)
        if version:
            result["pool_version"] = version["pool_version"]
            result["model_runs"] = {k: v["run_id"] for k,v in version["models"].items()}
        result["revision"] = sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:16]
        conn.execute("INSERT OR REPLACE INTO universe_snapshots VALUES (?,?,?)",
                     (target, source, json.dumps(result, ensure_ascii=False, allow_nan=False)))
        return result


def history(store, limit):
    with store._connect() as conn:
        rows = conn.execute("SELECT snapshot FROM universe_snapshots ORDER BY target_date DESC LIMIT ?",
                            (limit,)).fetchall()
    return [json.loads(row[0]) for row in rows]
