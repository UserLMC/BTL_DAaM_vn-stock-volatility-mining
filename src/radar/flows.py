"""Luồng điều phối tự động Prefect (Prefect Flows & Tasks) + Bộ lập lịch theo giờ Việt Nam (ICT).

Bao gồm 3 luồng vận hành cốt lõi:
1. `post_market_sync_flow` (15:45 T2-T6): Kéo OHLCV cuối phiên -> đối chiếu / kiểm tra cổ tức -> chấm điểm dự báo thực tế & Mark-to-Market Paper-Trading.
2. `pre_market_forecast_flow` (08:00 T2-T6): Quét tin tức qua đêm -> phân loại cảm xúc 4 khía cạnh -> cập nhật đồ thị Spillover -> phát dự báo biến động trước phiên ATO.
3. `catchup_and_refresh_flow` bù giá và tin, chỉ dự báo khi có checkpoint.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import time

from .calendar import is_trading_day
from .config import RadarConfig, get_radar_config
from .ingestion import sync_market_data_incremental, sync_news_incremental
from .service import RadarService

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


@task(name="sync-market-ohlcv", retries=2, retry_delay_seconds=15)
def task_sync_market(service: RadarService) -> dict:
    return sync_market_data_incremental(service.store)


@task(name="sync-financial-news", retries=2, retry_delay_seconds=10)
def task_sync_news(service: RadarService, max_pages: int | None = None) -> dict:
    return sync_news_incremental(service.store, max_pages_per_ticker=max_pages)


@flow(name="radar-smart-catchup")
def catchup_and_refresh_flow(config: RadarConfig | None = None) -> dict:
    """Bù dữ liệu, giữ nguyên mô hình bất kể số phiên mới."""
    service = RadarService(config or get_radar_config())
    service.store.bootstrap_from_research(force=False)
    market_res = task_sync_market(service)
    news_res = task_sync_news(service, max_pages=None)

    serving_res = task_refresh_serving_state(service)
    return {
        "flow": "smart_catchup",
        "prefect_enabled": HAS_PREFECT,
        "market": market_res,
        "news": news_res,
        "auto_retrained": False, "retrain": None,
        "state": serving_res,
    }


@task(name="refresh-forecasts-and-paper-ledger")
def task_refresh_serving_state(service: RadarService) -> dict:
    state = service.ensure_ready()
    if state["status"] == "checkpoint_missing":
        print(state["message"], flush=True)
    return state


@flow(name="radar-bootstrap-flow")
def bootstrap_radar_flow(config: RadarConfig | None = None) -> dict:
    service = RadarService(config or get_radar_config())
    return task_refresh_serving_state(service)


@flow(name="radar-post-market-sync")
def post_market_sync_flow(config: RadarConfig | None = None) -> dict:
    """Chạy lúc 15:45 (ICT) sau khi đóng cửa sàn HOSE/HNX."""
    service = RadarService(config or get_radar_config())
    service.store.bootstrap_from_research(force=False)
    market_res = task_sync_market(service)
    serving_res = task_refresh_serving_state(service)
    return {"flow": "post_market_sync", "prefect_enabled": HAS_PREFECT, "market": market_res, "state": serving_res}


@flow(name="radar-pre-market-forecast")
def pre_market_forecast_flow(config: RadarConfig | None = None, max_news_pages: int = 1) -> dict:
    """Chạy lúc 08:00 (ICT) trước phiên khớp lệnh mở cửa ATO."""
    service = RadarService(config or get_radar_config())
    service.store.bootstrap_from_research(force=False)
    news_res = task_sync_news(service, max_pages=max_news_pages)
    serving_res = task_refresh_serving_state(service)
    return {"flow": "pre_market_forecast", "prefect_enabled": HAS_PREFECT, "news": news_res, "state": serving_res}


def run_scheduler_daemon(poll_seconds: int = 30) -> None:
    """Worker chạy nền trong Docker: vừa bật lên là tự kéo bù khoảng trống (Catch-Up), sau đó canh lịch 08:00 & 15:45."""
    cfg = get_radar_config()
    print("[Radar Scheduler] Khởi động -> chạy Smart Catch-Up để bù dữ liệu trong thời gian tắt máy...", flush=True)
    try:
        catchup_and_refresh_flow(cfg)
    except Exception as exc:
        print(f"[Radar Scheduler] Catch-Up gặp lỗi mạng, dùng snapshot sẵn có ({exc})", flush=True)
        bootstrap_radar_flow(cfg)

    executed_slots: set[str] = set()
    print("[Radar Scheduler] Đang lắng nghe lịch giao dịch HOSE (múi giờ UTC+7)...", flush=True)
    while True:
        now_vn = datetime.now(ICT)
        if is_trading_day(now_vn.date()):
            day_key = now_vn.strftime("%Y-%m-%d")
            hhmm = (now_vn.hour, now_vn.minute)

            pre_slot = f"{day_key}_pre"
            if hhmm >= (8, 0) and hhmm < (8, 25) and pre_slot not in executed_slots:
                print(f"[Radar Scheduler] Kích hoạt Pre-Market Forecast ({day_key} 08:00 ICT)...", flush=True)
                try:
                    pre_market_forecast_flow(cfg)
                except Exception as exc:
                    print(f"[Radar Scheduler] Lỗi Pre-Market Flow: {exc}", flush=True)
                executed_slots.add(pre_slot)

            post_slot = f"{day_key}_post"
            if hhmm >= (15, 45) and hhmm < (16, 30) and post_slot not in executed_slots:
                print(f"[Radar Scheduler] Kích hoạt Post-Market Sync ({day_key} 15:45 ICT)...", flush=True)
                try:
                    post_market_sync_flow(cfg)
                except Exception as exc:
                    print(f"[Radar Scheduler] Lỗi Post-Market Flow: {exc}", flush=True)
                executed_slots.add(post_slot)

        time.sleep(poll_seconds)
