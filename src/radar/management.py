"""Operations restricted to live stores. No code here writes to the research release."""
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import NamedTemporaryFile

from .calendar import is_trading_day, next_business_date
from .config import PROJECT_ROOT, get_radar_config
from .discovery import ICT, discover, proposal, read_scan, quality_issues
from .job_results import feedback
from .universe_version import save_json, version_dir, verify_pair

ROOT = PROJECT_ROOT / "data/live"


def admin_key(service):
    if service.config.admin_token:
        return service.config.admin_token
    if service.research_mode or not service.store.rolling:
        return ""
    path = service.store.live_dir.parent / "radar-admin.key"
    return path.read_text(encoding="ascii").strip() if path.exists() else ""


def init_key(service):
    if not service.research_mode and service.store.rolling and not service.config.admin_token:
        path = service.store.live_dir.parent / "radar-admin.key"
        try:
            with path.open("x",encoding="ascii") as out:
                out.write(secrets.token_urlsafe(32))
            path.chmod(0o600)
        except FileExistsError:
            pass


def edit(store, target, revision, edit_id, ticker, action, replacement, reason):
    """Serialize the edit against both other admins and the morning seal."""
    if not store.rolling or action not in {"REMOVE","PAUSE","RESTORE"} or not reason.strip():
        raise ValueError("Thao tác không hợp lệ hoặc thiếu lý do.")
    with store._connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT snapshot FROM universe_snapshots ORDER BY target_date DESC LIMIT 1").fetchone()
        u = json.loads(row[0]) if row else {}
        current = conn.execute("SELECT COALESCE(MAX(id),0) FROM live_edits").fetchone()[0]
        if u.get("target_date") != target or u.get("revision") != revision or edit_id != current:
            raise ValueError("Rổ đã thay đổi. Tải lại trước khi sửa.")
        sealed = conn.execute("SELECT 1 FROM paired_forecasts WHERE target_date=?", (target,)).fetchone()
        effective = next_business_date(target) if sealed else target
        members = u["members"]
        if ticker not in members:
            raise ValueError("Mã không thuộc tập hiện hành.")
        member = members[ticker]
        latest = {r["ticker"]:r for r in conn.execute("SELECT * FROM live_edits WHERE effective<=? ORDER BY id",(effective,))}
        excluded = {tk for tk,r in latest.items() if r["action"] != "RESTORE"}
        if (action=="RESTORE") != (ticker in excluded):
            raise ValueError("Mã đã bị loại hoặc không có thao tác nào để hoàn tác.")
        if replacement:
            new = members.get(replacement)
            reserved = {r["replacement"] for r in latest.values()
                        if r["effective"]==effective and r["action"]!="RESTORE"}
            if (action=="RESTORE" or not new or replacement == ticker or replacement in reserved
                    or replacement in excluded or member["role"]=="RESERVE" or new["role"]!="RESERVE"
                    or new["status"]!="ACTIVE" or new["sector"] != member["sector"]):
                raise ValueError("Cần một mã dự phòng hợp lệ, chưa được chọn và cùng ngành.")
        conn.execute("""INSERT INTO live_edits(created,effective,ticker,action,replacement,role,reason)
                     VALUES (?,?,?,?,?,?,?)""",(datetime.now(ICT).isoformat(timespec="seconds"),effective,
                                                ticker,action,replacement,member["role"],reason.strip()))
        if not sealed:
            # A pending worker cannot issue the old members after this commit.
            conn.execute("DELETE FROM universe_snapshots WHERE target_date=?", (target,))
    return dict(effective=effective, queued=bool(sealed))


def control(store):
    path = store.live_dir / "control.json"
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else dict(target=8, auto_build=True)


def stage_state(store):
    path = store.live_dir / "staging.json"
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}


def input_revision(store):
    names = ("universe_events.csv","official_events.csv","notice_queue.csv","control.json")
    return [store.edit_revision(),*[sha256((store.live_dir/n).read_bytes()).hexdigest()
                                    if (store.live_dir/n).exists() else None for n in names]]


def candidate_errors(report, additions):
    errors = []
    for item in report.get("items", []):
        if item["ticker"] in additions and item.get("quality") and item.get("checked") == report["source_date"]:
            issues = quality_issues(item["quality"], report["source_date"])
            if issues:
                errors.append(item["ticker"] + " chưa đạt điều kiện. " + ", ".join(issues) + ".")
    return " ".join(errors)


def preview_members(dest):
    from .storage import LiveRadarStore
    from .rolling import snapshot
    trial = LiveRadarStore(get_radar_config(live_dir=dest))
    meta = trial.load_tickers()
    u = snapshot(trial, trial.load_ohlcv(), dict(zip(meta.ticker, meta.sector)), verify_pair(trial))
    return dict(target=u["target_date"], active=u["active"])


def build(store, additions):
    """Run training in a child process so its cache and live_dir never affect API requests."""
    report = read_scan(store)
    meta = proposal(store, report, additions)
    errors = candidate_errors(report, additions)
    if errors:
        raise ValueError(errors)
    version = datetime.now(ICT).strftime("scan%Y%m%d%H%M%S") + secrets.token_hex(2)
    dest = version_dir(store.live_dir.parent,version)
    csv = store.live_dir / (version+".csv")
    meta.to_csv(csv,index=False)
    status = dict(version=version, additions=additions, source=report["source_date"],
                  inputs=input_revision(store), size=len(meta))
    path = store.live_dir / "staging.json"
    env = dict(os.environ, RADAR_LIVE_DIR=str(store.live_dir),RADAR_SENTIMENT="phobert",
               RADAR_REGISTRY_DIR="",RADAR_REGISTRY_SEED="",RADAR_WEBHOOK_URL="",RADAR_TELEGRAM_BOT_TOKEN="")
    phase = "PREPARING"
    try:
        with (store.live_dir / (version+".log")).open("w",encoding="utf8") as log:
            for phase, args in [
                ("PREPARING",["src.radar.prepare_rolling","--version",version,"--candidates",str(csv)]),
                ("TRAINING",["src.radar.cli","retrain","--device","auto"]),
                ("EVALUATING",["src.radar.cli","replay-universe"])]:
                save_json(path,dict(status,phase=phase))
                subprocess.run([sys.executable,"-m",*args],cwd=PROJECT_ROOT,env=env,check=True,
                               stdout=log,stderr=subprocess.STDOUT,timeout=3600,
                               creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                env["RADAR_LIVE_DIR"]=str(dest)
        result=json.loads((dest/"membership_replay.json").read_text(encoding="utf8"))["summary"]
        if not result["scored"] or result["qlike"] is None:
            raise ValueError("Thiếu điểm hồi cứu.")
        status.update(phase="READY", qlike=result["qlike"], sessions=result["scored"],
                      preview=preview_members(dest))
        save_json(path,status)
        return status
    except Exception as exc:
        phases = {"PREPARING":"chuẩn bị dữ liệu", "TRAINING":"huấn luyện", "EVALUATING":"đánh giá"}
        message = f"Không thể {phases.get(phase, 'tạo bản thử')}. Bản live vẫn giữ nguyên."
        if isinstance(exc, subprocess.TimeoutExpired):
            message = "Quá thời gian " + phases[phase] + ". Bản live vẫn giữ nguyên."
        elif isinstance(exc, subprocess.CalledProcessError):
            lines = (store.live_dir / (version+".log")).read_text(encoding="utf8", errors="replace").splitlines()
            if lines and lines[-1].startswith("ValueError: ") and " chưa đạt điều kiện." in lines[-1]:
                message = lines[-1].removeprefix("ValueError: ")
        elif isinstance(exc, ValueError):
            message = str(exc)
        save_json(path,dict(status,phase="FAILED", error=message))
        raise ValueError(message) from exc


def scan(store, automatic=False):
    settings=control(store)
    summary=discover(store,target=settings["target"])
    previous=stage_state(store)
    if (automatic and settings["auto_build"] and (summary["proposed"] or summary["exchange_changes"])
            and previous.get("source","")[:7]!=summary["source_date"][:7]):
        additions={x["ticker"]:x["sector"] for x in read_scan(store)["items"] if x["status"]=="PROPOSED"}
        summary["stage"]=build(store,additions)
    return summary


def activate(service, version):
    from .service import RadarService
    store=service.store
    info=stage_state(store)
    if (os.environ.get("RADAR_LIVE_DIR") or store.live_dir.parent!=ROOT or info.get("phase")!="READY"
            or info.get("version")!=version or info.get("inputs")!=input_revision(store)):
        raise ValueError("Phiên bản chưa sẵn sàng, cấu hình đã đổi hoặc đang ghim RADAR_LIVE_DIR.")
    dest=version_dir(ROOT,version)
    new=RadarService(get_radar_config(live_dir=dest))
    verify_pair(new.store)
    state=new.get_health()
    old=service.get_health()
    if info.get("preview"):
        actual = new._forecast_state()["panel"]["universe"]
        if info["preview"] != dict(target=actual["target_date"], active=actual["active"]):
            raise ValueError("Danh sách dự báo đã khác bản xem trước. Hãy tạo lại bản thử.")
    if (state["last_closed_date"]!=old["last_closed_date"] or state["status"]=="stale"
            or state["n_tickers"] < 30 or old["forecast_status"]=="SEALED_PREMARKET"
            or info["source"]!=old["last_closed_date"]):
        raise ValueError("Chưa thể chuyển khi thiếu dữ liệu, khác phiên hoặc đã chốt.")
    now=datetime.now(ICT)
    if is_trading_day(now.date()) and ((8,0)<=(now.hour,now.minute)<(9,5) or (15,20)<=(now.hour,now.minute)<(18,40)):
        raise ValueError("Chỉ chuyển ngoài khung giờ đồng bộ và chốt.")
    if any(job["status"]=="RUNNING" for job in store.get_recent_jobs(12)):
        raise ValueError("Đang đồng bộ dữ liệu, hãy đợi hoàn tất.")
    save_json(dest/"control.json",control(store))
    if not (dest/"discovery.json").exists():
        discover(new.store,target=control(store)["target"])
    new.store.log_audit(category="LIVE_VERSION",severity="INFO",message="Đổi phiên bản từ "+store.live_dir.name)
    with NamedTemporaryFile("w",encoding="ascii",dir=ROOT,delete=False) as f:
        f.write(version)
    Path(f.name).replace(ROOT/"rolling.active")
    return dict(version=version)


def overview(service):
    store=service.store
    u=service._forecast_state()["panel"]["universe"]
    with store._connect() as conn:
        edits=[dict(r) for r in conn.execute("SELECT * FROM live_edits ORDER BY id DESC")]
        sealed=bool(conn.execute("SELECT 1 FROM paired_forecasts WHERE target_date=?",(u["target_date"],)).fetchone())
    latest={r["ticker"]:r["action"] for r in reversed(edits)}
    report, stage = read_scan(store), stage_state(store)
    recent = store.get_recent_jobs(24)
    # An asynchronous API request wraps a separately logged flow. Show one result per action.
    wrapped = {j["summary"].get("job_id") for j in recent if j["job_type"].startswith("async_")}
    jobs = [{k:j.get(k) for k in ("id","job_type","status","started_at","error_text","summary")}
            for j in recent if j["id"] not in wrapped][:12]
    for job in jobs:
        error = job["error_text"] or ""
        if job["job_type"] == "universe_build" and error.startswith("Command '["):
            message = "Không thể hoàn tất bản thử. Bản live vẫn giữ nguyên."
            if stage.get("version") and stage["version"] in error and stage["source"] == report.get("source_date"):
                message = candidate_errors(report, stage["additions"]) or message
            job["error_text"] = message
        job.update(feedback(job))
        job.pop("summary")
    return dict(universe=u, sealed=sealed, effective=next_business_date(u["target_date"]) if sealed else u["target_date"],
                edits=edits[:100], edit_id=edits[0]["id"] if edits else 0,
                excluded=[tk for tk,act in latest.items() if act!="RESTORE"], settings=control(store),
                scan=report, stage=stage, store=store.live_dir.name, jobs=jobs)
