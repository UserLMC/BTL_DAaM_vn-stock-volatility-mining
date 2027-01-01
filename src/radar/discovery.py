"""Discover exchange symbols without changing the model that is currently serving."""
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import re
from time import sleep

import pandas as pd

from .config import get_radar_config
from .ingestion import _build_http_session, fetch_vietcap_ohlcv
from .rolling import overrides, select_members, admin_rules
from .storage import LiveRadarStore
from .universe_version import normalize, pool_version, save_json

SYMBOLS = "https://trading.vietcap.com.vn/api/price/symbols/getAll"
ICT = timezone(timedelta(hours=7))
BOARDS = {"HSX":"HOSE", "HOSE":"HOSE", "HNX":"HNX", "UPCOM":"UPCoM"}
SECTORS = {"8300":"Ngân hàng", "8600":"Bất động sản", "9500":"Công nghệ",
           "6500":"Công nghệ"}
MATERIALS = ("thép", "xi măng", "vật liệu xây dựng", "đá xây dựng", "tôn ")
TARGET = 8


def classify(code, name):
    lower = name.lower()
    if code == "9500" and not any(k in lower for k in ("công nghệ","viễn thông","tin học","phần mềm","điện tử")):
        return None
    if code == "5300" and any(k in lower for k in ("phân phối","điện máy","bán lẻ","siêu thị")):
        return "Bán lẻ"
    if code == "8700" and "chứng khoán" in lower:
        return "Chứng khoán"
    if code in ("1700","2300") and any(word in lower for word in MATERIALS):
        return "Thép & Vật liệu"
    return SECTORS.get(code)


def catalog(rows, current):
    old = dict(zip(current.ticker, current.sector))
    out = {}
    for row in rows:
        board = BOARDS.get(str(row.get("board")).upper())
        tk = str(row.get("symbol", "")).strip().upper()
        if row.get("type") != "STOCK" or not board or not re.fullmatch("[A-Z0-9]{2,10}", tk):
            continue
        code = str(row.get("icbCode2") or "")
        name = str(row.get("organName") or row.get("organShortName") or tk)
        sector = old.get(tk) or classify(code,name)
        if tk in out:
            raise ValueError(f"Trùng mã nguồn {tk}. Giữ danh mục cũ.")
        out[tk] = dict(ticker=tk, name=name, exchange=board, icbCode2=code,
                       sector=sector, current=tk in old,
                       status="CURRENT" if tk in old else "NEW" if sector else "REVIEW")
    return out


def quality(raw, dates, offset=60):
    """The first observed date is a history boundary, not evidence of a listing date."""
    df = raw.set_index("trading_date").reindex(dates)
    valid = ((df.volume > 0) & (df.low > 0) & (df.low <= df[["open","close"]].min(axis=1,skipna=False))
             & (df.high >= df[["open","close"]].max(axis=1,skipna=False)))
    since = (pd.Timestamp(dates[-1]) + pd.Timedelta(days=1) - pd.DateOffset(years=1)).date().isoformat()
    window = valid.loc[since:]
    activity = (valid & df.high.gt(df.low)).loc[since:]
    first = valid[valid].index.min() if valid.any() else None
    from src.evaluation.protocol import split_by_date
    train = split_by_date(dates[offset:])["train"]
    return dict(first=first, observations=int(valid.sum()), train_observed=int(valid.iloc[offset:].iloc[train].sum()),
                coverage=float(window.mean()),
                activity=float(activity.mean()), last_valid=bool(valid.iloc[-1]))


def quality_issues(q, source):
    issues = []
    if q["train_observed"] < 120:
        issues.append(f"chỉ có {q['train_observed']}/120 phiên huấn luyện")
    for key, label, minimum in (("coverage", "độ phủ", .8), ("activity", "hoạt động", .9)):
        if q[key] < minimum:
            value = f"{q[key]:.1%}".replace(".", ",")
            issues.append(f"{label} {value} dưới {minimum:.0%}")
    if not q["last_valid"]:
        issues.append("thiếu giá hợp lệ ngày " + "/".join(reversed(source.split("-"))))
    return issues


def eligible(q):
    return not quality_issues(q, "")


def read_scan(store):
    path = store.live_dir / "discovery.json"
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}


def scan_changes(previous, pool, proposed):
    """Compare consecutive provider catalogs, independently of the trained pool."""
    old = {item["ticker"]: item for item in previous.get("items", [])}
    if not old:
        return None
    fields = ("name", "exchange", "icbCode2", "sector")
    updated = [tk for tk in pool.keys() & old.keys()
               if any(old[tk].get(k) != pool[tk].get(k) for k in fields)]
    prior = set(previous.get("proposed", []))
    return dict(added=sorted(pool.keys() - old.keys()), absent=sorted(old.keys() - pool.keys()),
                updated=sorted(updated), new_proposals=sorted(set(proposed) - prior),
                dropped_proposals=sorted(prior - set(proposed)))


def discover(store, *, target=TARGET, limit=80):
    if not store.rolling:
        raise ValueError("Chỉ quét trong kho động.")
    current = normalize(store.load_tickers())
    prices = store.load_ohlcv()
    dates = sorted(prices.trading_date.unique())
    sectors = dict(zip(current.ticker, current.sector))
    from .calendar import next_business_date
    day = next_business_date(dates[-1])
    rules = overrides(store, day, sectors)
    store.ensure_schema()
    with store._connect() as conn:
        admin_rules(conn, day, sectors, rules)
    state = select_members(prices, sectors, dates[-1], events=rules)
    counts = Counter(r["sector"] for r in state["members"].values() if r["status"] == "ACTIVE")
    old = read_scan(store)
    seen = {x["ticker"]:x for x in old.get("items",[])}
    now = datetime.now(ICT)
    with _build_http_session() as session:
        r = session.get(SYMBOLS,timeout=20)
        r.raise_for_status()
        pool = catalog(r.json(), current)
        if len(pool) < max(500, .8*len(seen)) or len(set(sectors) & set(pool)) < len(sectors)*.8:
            raise ValueError("Danh mục nguồn thiếu nhiều mã. Giữ kết quả quét trước.")
        for tk, row in pool.items():
            prev = seen.get(tk,{})
            row["first_seen"] = prev.get("first_seen",now.date().isoformat())
            row["last_checked"] = prev.get("last_checked","")
            if not row["current"] and prev.get("checked") == dates[-1] and "train_observed" in prev.get("quality",{}):
                row.update(checked=dates[-1],quality=prev["quality"])
                if not eligible(row["quality"]):
                    row["status"] = "WAIT"
        # Round robin across sectors that need more eligible observations.
        queues = {}
        for sector in sorted(set(sectors.values())):
            choices = [v for v in pool.values() if not v["current"] and v["sector"] == sector
                       and re.fullmatch(r"[0-9]{4}",v["icbCode2"])]
            queues[sector] = sorted(choices,key=lambda v: (not bool(v.get("quality")),v["last_checked"],v["ticker"]))
        added, attempts, failures = [], 0, []
        while True:
            progressed = False
            for sector, choices in queues.items():
                if counts[sector] >= target or not choices:
                    continue
                item = choices.pop(0)
                if "quality" not in item:
                    if attempts >= limit:
                        continue
                    attempts += 1
                    try:
                        raw = fetch_vietcap_ohlcv(item["ticker"],len(dates)+60,session=session)
                        item["quality"] = quality(raw,dates,store.config.window_size)
                    except (RuntimeError,ValueError,KeyError):
                        item["status"] = "SOURCE_ERROR"
                        failures.append(item["ticker"])
                    item["checked"] = dates[-1]
                    item["last_checked"] = now.isoformat(timespec="seconds")
                    sleep(.18)
                progressed = True
                if item.get("quality") and eligible(item["quality"]):
                    item["status"] = "PROPOSED"
                    added.append(item["ticker"])
                    counts[sector] += 1
                elif item.get("quality"):
                    item["status"] = "WAIT"
            if not progressed:
                break
    changes = {r.ticker:pool[r.ticker]["exchange"] for r in current.itertuples()
               if r.ticker in pool and pool[r.ticker]["exchange"] != r.exchange}
    report = dict(scanned=now.isoformat(timespec="seconds"), source_date=dates[-1],
                  changes=scan_changes(old, pool, added),
                  version=pool_version(current), boards=dict(Counter(x["exchange"] for x in pool.values())),
                  missing=sorted(set(sectors)-pool.keys()), exchange_changes=changes, proposed=added,
                  target=target, attempts=attempts, failures=failures, items=list(pool.values()))
    save_json(store.live_dir / "discovery.json",report)
    return {k:v for k,v in report.items() if k!="items"}


def proposal(store, report, additions):
    base = normalize(store.load_tickers())
    if not report or report["version"] != pool_version(base) or report["source_date"] != store.load_vnindex().trading_date.max():
        raise ValueError("Cần quét lại danh mục sau khi cập nhật giá hoặc đổi rổ.")
    items = {r["ticker"]:r for r in report["items"]}
    if len(additions) > 18 or len(set(additions)) != len(additions):
        raise ValueError("Tối đa 18 mã mới mỗi phiên bản, không được trùng.")
    rows = []
    for tk,sector in additions.items():
        row = items.get(tk)
        if not row or row["current"] or sector not in set(base.sector):
            raise ValueError("Mã bổ sung hoặc ngành không hợp lệ.")
        rows.append({**row, "sector":sector})
    for tk, board in report["exchange_changes"].items():
        base.loc[base.ticker == tk,"exchange"] = board
    result = normalize(pd.concat([base,pd.DataFrame(rows)],ignore_index=True))
    if pool_version(result) == report["version"]:
        raise ValueError("Danh sách không có thay đổi.")
    return result


def check_candidate(store, ticker, sector):
    """Validate the requested symbol before spending time on an isolated build."""
    report = read_scan(store)
    proposal(store, report, {ticker: sector})
    item = next(r for r in report["items"] if r["ticker"] == ticker)
    dates = store.load_vnindex().trading_date.tolist()
    if dates[-1] != report["source_date"]:
        raise ValueError("Dữ liệu đã đổi. Hãy quét lại danh mục.")
    try:
        with _build_http_session() as session:
            raw = fetch_vietcap_ohlcv(ticker, len(dates)+60, session=session)
        q = quality(raw, dates, store.config.window_size)
    except (RuntimeError, ValueError, KeyError, OSError) as exc:
        raise ValueError(f"Chưa xác minh được lịch sử {ticker}. Hãy thử lại sau.") from exc
    issues = quality_issues(q, dates[-1])
    if issues:
        report["proposed"] = [t for t in report.get("proposed", []) if t != ticker]
    status = "WAIT" if issues else "PROPOSED" if ticker in report.get("proposed", []) else "ELIGIBLE"
    item.update(quality=q, status=status, checked=dates[-1], last_checked=datetime.now(ICT).isoformat(timespec="seconds"))
    save_json(store.live_dir / "discovery.json", report)
    return dict(item=item, issues=issues)


if __name__ == "__main__":
    store = LiveRadarStore(get_radar_config())
    print(json.dumps(discover(store), ensure_ascii=False))
