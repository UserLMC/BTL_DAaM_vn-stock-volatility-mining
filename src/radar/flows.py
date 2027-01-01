"""Luồng điều phối tự động (Prefect / Local Daemon) + Bộ lập lịch bền vững theo SQLite `job_runs` (giờ Việt Nam ICT).

Bao gồm 4 luồng vận hành cốt lõi:
1. `pre_market_forecast_flow` (08:15-08:50 T2-T6): Quét tin qua đêm -> chấm PhoBERT -> niêm phong dự báo trước ATO -> gửi Pre-Market Brief.
2. `post_market_sync_flow` (15:40-17:00 T2-T6): Kéo OHLCV cuối phiên -> đối chiếu đa nguồn -> chấm điểm dự báo & cập nhật Paper-Trading -> cảnh báo Drift.
3. `eod_reverify_flow` (18:00-18:30 T2-T6): Đối chiếu lại nến chốt phiên & sao lưu trực tuyến SQLite.
4. `catchup_and_refresh_flow`: Bù giá và tin còn thiếu, tuyệt đối không tự huấn luyện.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
import time

from .alerts import AlertDispatcher
from .calendar import is_trading_day
from .config import RadarConfig, get_radar_config
from .ingestion import sync_market_data_incremental, sync_news_incremental
from .service import RadarService, compute_freshness
from .exchange_notices import sync_notices

try:
    from prefect import flow, task  # type: ignore

    HAS_PREFECT = True
except ImportError:
    HAS_PREFECT = False

    def task(*_args, **_kwargs):
        def _decorator(fn):
            return fn

        return _decorator

    def flow(*_args, **_kwargs):
        def _decorator(fn):
            return fn

        return _decorator


ICT = timezone(timedelta(hours=7))
LOGGER = logging.getLogger(__name__)
MAX_SLOT_ATTEMPTS = 5
RETRY_COOLDOWN_SECONDS = 300


@task(name="sync-market-ohlcv", retries=2, retry_delay_seconds=15)
def task_sync_market(service: RadarService, allow_reverify_last: bool = False) -> dict:
    return sync_market_data_incremental(service.store, allow_reverify_last=allow_reverify_last)


@task(name="sync-financial-news", retries=2, retry_delay_seconds=10)
def task_sync_news(service: RadarService, max_pages: int | None = None) -> dict:
    return sync_news_incremental(service.store, max_pages_per_ticker=max_pages)


@task(name="refresh-forecasts-and-paper-ledger")
def task_refresh_serving_state(service: RadarService, *, seal_premarket: bool = False) -> dict:
    state = service.ensure_ready(seal_premarket=seal_premarket)
    if state["status"] == "checkpoint_missing":
        print(state["message"], flush=True)
    return state


def _run_tracked_job(
    service: RadarService,
    job_type: str,
    runner,
    *,
    slot_name: str | None = None,
    trading_date: str | None = None,
    started_at: str | None = None,
) -> dict:
    day = trading_date or datetime.now(ICT).strftime("%Y-%m-%d")
    attempts = 1
    if slot_name:
        prev_cnt, _ = service.store.get_slot_attempts(day, slot_name)
        attempts = prev_cnt + 1
    job_id = service.store.record_job_start(
        job_type=job_type,
        trading_date=day,
        slot_name=slot_name,
        attempts=attempts,
        started_at=started_at,
    )
    try:
        notices = None
        if service.store.rolling is True:
            notices = sync_notices(service.store, fetch_pending=False)
        result = runner()
        if notices:
            result["exchange_notices"] = notices
        state = result.get("state", {})
        if slot_name and state.get("status") != "ready":
            raise RuntimeError(state.get("message") or state.get("freshness", {}).get("message")
                               or "Dự báo chưa sẵn sàng.")
        if slot_name == "pre_market" and (
            state.get("next_trading_date") != day or state.get("forecast_status") != "SEALED_PREMARKET"
        ):
            raise RuntimeError(f"Chưa chốt được dự báo trước giờ mở cửa cho {day}.")
        service.store.record_job_finish(job_id, status="SUCCESS", summary=result)
        return {**result, "job_id": job_id}
    except Exception as exc:
        service.store.record_job_finish(job_id, status="FAILED", error_text=str(exc))
        AlertDispatcher(service.config, service.store).send_operational_alert(
            title=f"Lỗi tác vụ {job_type}",
            message=f"Tác vụ {job_type} (phiên {day}, lần thử #{attempts}) thất bại: {exc}",
            severity="ERROR",
        )
        raise


@flow(name="radar-smart-catchup")
def catchup_and_refresh_flow(config: RadarConfig | None = None, *, slot_name: str | None = None) -> dict:
    """Bù dữ liệu, giữ nguyên mô hình bất kể số phiên mới."""
    service = RadarService(config or get_radar_config())

    def _run():
        service.store.bootstrap_from_research(force=False)
        market_res = task_sync_market(service)
        news_res = task_sync_news(service, max_pages=None)
        serving_res = task_refresh_serving_state(service)
        return {
            "flow": "smart_catchup",
            "prefect_enabled": HAS_PREFECT,
            "market": market_res,
            "news": news_res,
            "auto_retrained": False,
            "retrain": None,
            "state": serving_res,
        }

    return _run_tracked_job(service, "catchup", _run, slot_name=slot_name)


@flow(name="radar-bootstrap-flow")
def bootstrap_radar_flow(config: RadarConfig | None = None) -> dict:
    service = RadarService(config or get_radar_config())
    return task_refresh_serving_state(service)


@flow(name="radar-post-market-sync")
def post_market_sync_flow(
    config: RadarConfig | None = None,
    *,
    slot_name: str | None = None,
    trading_date: str | None = None,
    started_at: str | None = None,
) -> dict:
    """Chạy lúc 15:40-17:00 (ICT) sau khi đóng cửa sàn HOSE/HNX."""
    service = RadarService(config or get_radar_config())

    def _run():
        service.store.bootstrap_from_research(force=False)
        market_res = task_sync_market(service)
        serving_res = task_refresh_serving_state(service)
        if serving_res.get("status") == "ready":
            try:
                mon = service.get_monitoring_overview()
                dg = mon.get("drift_gate", {})
                if dg.get("status") == "RETRAIN_RECOMMENDED":
                    AlertDispatcher(service.config, service.store).send_operational_alert(
                        title="Cảnh báo Model Drift",
                        message=dg.get("message", "ST-GAT kém HAR-RV trên 5%."),
                        severity="WARNING",
                        details=dg,
                    )
            except Exception as exc:
                LOGGER.warning("Không kiểm tra được drift sau post-market: %s", exc)
        return {
            "flow": "post_market_sync",
            "prefect_enabled": HAS_PREFECT,
            "market": market_res,
            "state": serving_res,
        }

    return _run_tracked_job(service, "post_market", _run, slot_name=slot_name, trading_date=trading_date, started_at=started_at)


@flow(name="radar-pre-market-forecast")
def pre_market_forecast_flow(
    config: RadarConfig | None = None,
    max_news_pages: int = 1,
    *,
    slot_name: str | None = None,
    trading_date: str | None = None,
    started_at: str | None = None,
) -> dict:
    """Chạy lúc 08:15-08:50 (ICT) trước phiên khớp lệnh mở cửa ATO."""
    service = RadarService(config or get_radar_config())

    def _run():
        boot = service.store.bootstrap_from_research(force=False)
        market_res = None
        if boot.get("last_trading_date") and compute_freshness(boot["last_trading_date"])["is_stale"]:
            market_res = task_sync_market(service)
        elif service.store.rolling is True:
            last = service.store.load_ohlcv()
            last = last[last.trading_date == boot.get("last_trading_date")]
            if last.data_source.isin(["provider_gap", "quarantined_ohlc"]).any():
                market_res = task_sync_market(service, allow_reverify_last=True)
        news_res = task_sync_news(service, max_pages=max_news_pages)
        serving_res = task_refresh_serving_state(service, seal_premarket=True)
        if serving_res.get("paired_forecast_issued"):
            try:
                radar = service.get_pre_market_radar()
                AlertDispatcher(service.config, service.store).send_premarket_brief(radar)
            except Exception as exc:
                LOGGER.warning("Không gửi được Pre-Market Brief: %s", exc)
        return {
            "flow": "pre_market_forecast",
            "prefect_enabled": HAS_PREFECT,
            "market": market_res,
            "news": news_res,
            "state": serving_res,
        }

    return _run_tracked_job(service, "pre_market", _run, slot_name=slot_name, trading_date=trading_date, started_at=started_at)


@flow(name="radar-eod-reverify")
def eod_reverify_flow(
    config: RadarConfig | None = None,
    *,
    slot_name: str | None = None,
    trading_date: str | None = None,
    started_at: str | None = None,
) -> dict:
    """Đối chiếu lại nến EOD lúc 18:00 ICT và sao lưu trực tuyến SQLite."""
    service = RadarService(config or get_radar_config())

    def _run():
        service.store.bootstrap_from_research(force=False)
        market_res = task_sync_market(service, allow_reverify_last=True)
        serving_res = task_refresh_serving_state(service)
        day = (trading_date or datetime.now(ICT).strftime("%Y-%m-%d")).replace("-", "")
        backup_dir = service.config.live_dir / "backups"
        backup_path = service.store.backup_sqlite(backup_dir / f"radar_state_{day}.db")
        # Chỉ giữ 14 bản sao lưu gần nhất để tránh đầy ổ đĩa
        backups = sorted(backup_dir.glob("radar_state_*.db"))
        for old in backups[:-14]:
            old.unlink(missing_ok=True)
        return {
            "flow": "eod_reverify",
            "market": market_res,
            "state": serving_res,
            "backup_path": str(backup_path),
        }

    return _run_tracked_job(service, "eod_reverify", _run, slot_name=slot_name, trading_date=trading_date, started_at=started_at)


def _should_attempt_slot(store, day_key: str, slot: str, now_utc: datetime) -> bool:
    if store.has_succeeded_slot(day_key, slot):
        return False
    attempts, last_at = store.get_slot_attempts(day_key, slot)
    if attempts >= MAX_SLOT_ATTEMPTS:
        return False
    if last_at:
        try:
            last_dt = datetime.strptime(last_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            if (now_utc - last_dt).total_seconds() < RETRY_COOLDOWN_SECONDS:
                return False
        except Exception:
            pass
    return True


def run_scheduler_step(cfg: RadarConfig, now_vn: datetime | None = None) -> list[str]:
    """Chạy 1 nhịp kiểm tra lịch (hữu ích cho cả daemon và unit test retry)."""
    now_vn = (now_vn or datetime.now(ICT)).astimezone(ICT)
    if not is_trading_day(now_vn.date()):
        return []
    now_utc = now_vn.astimezone(timezone.utc)
    day_key = now_vn.strftime("%Y-%m-%d")
    hhmm = (now_vn.hour, now_vn.minute)
    store = RadarService(cfg).store
    triggered: list[str] = []

    now_utc_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    schedule_windows = [
        ("pre_market", (8, 15), (8, 50), lambda: pre_market_forecast_flow(cfg, slot_name="pre_market", trading_date=day_key, started_at=now_utc_iso)),
        ("post_market", (15, 40), (17, 0), lambda: post_market_sync_flow(cfg, slot_name="post_market", trading_date=day_key, started_at=now_utc_iso)),
        ("eod_reverify", (18, 0), (18, 30), lambda: eod_reverify_flow(cfg, slot_name="eod_reverify", trading_date=day_key, started_at=now_utc_iso)),
    ]

    for slot, start_hm, end_hm, fn in schedule_windows:
        if start_hm <= hhmm < end_hm and _should_attempt_slot(store, day_key, slot, now_utc):
            print(f"[Radar Scheduler] Kích hoạt {slot} ({day_key} {now_vn.strftime('%H:%M')} ICT)...", flush=True)
            triggered.append(slot)
            try:
                fn()
            except Exception as exc:
                print(f"[Radar Scheduler] Lỗi {slot} (sẽ tự thử lại sau {RETRY_COOLDOWN_SECONDS}s): {exc}", flush=True)
    return triggered


def run_scheduler_daemon(poll_seconds: int = 30) -> None:
    """Worker chạy nền: khởi động kéo bù Catch-Up, sau đó canh lịch 08:15, 15:40, 18:00 ICT có retry theo DB."""
    cfg = get_radar_config()
    print("[Radar Scheduler] Khởi động -> chạy Smart Catch-Up để bù dữ liệu...", flush=True)
    try:
        catchup_and_refresh_flow(cfg)
    except Exception as exc:
        print(f"[Radar Scheduler] Catch-Up gặp lỗi mạng, dùng snapshot sẵn có ({exc})", flush=True)
        bootstrap_radar_flow(cfg)

    print("[Radar Scheduler] Đang lắng nghe lịch giao dịch HOSE (múi giờ UTC+7, lưu trạng thái SQLite)...", flush=True)
    while True:
        cfg = get_radar_config()
        run_scheduler_step(cfg)
        now = datetime.now(ICT)
        if (now.hour,now.minute) >= (18,35):
            from .storage import LiveRadarStore
            store=LiveRadarStore(cfg)
            key=now.date().isoformat()
            if store.rolling and _should_attempt_slot(store,key,"market_scan",now.astimezone(timezone.utc)):
                from .management import scan
                from filelock import FileLock
                previous,_=store.get_slot_attempts(key,"market_scan")
                job=store.record_job_start("market_scan",key,"market_scan",previous+1)
                try:
                    with FileLock(str(store.live_dir/"admin.lock"),timeout=0):
                        result=scan(store,automatic=True)
                    store.record_job_finish(job,"SUCCESS",summary=result)
                except Exception as exc:
                    store.record_job_finish(job,"FAILED",error_text=str(exc))
        time.sleep(poll_seconds)
