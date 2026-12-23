"""Luồng điều phối tự động Prefect (Prefect Flows & Tasks) + Bộ lập lịch theo giờ Việt Nam (ICT).

Bao gồm 3 luồng vận hành cốt lõi:
1. `post_market_sync_flow` (15:45 T2-T6): Kéo OHLCV cuối phiên -> đối chiếu / kiểm tra cổ tức -> chấm điểm dự báo thực tế & Mark-to-Market Paper-Trading.
2. `pre_market_forecast_flow` (08:00 T2-T6): Quét tin tức qua đêm -> phân loại cảm xúc 4 khía cạnh -> cập nhật đồ thị Spillover -> phát dự báo biến động trước phiên ATO.
3. `monthly_walk_forward_retrain_flow` (Định kỳ hàng tháng / khi Drift): Huấn luyện lại trên cửa sổ dữ liệu mới nhất -> log MLflow -> xét thăng hạng `@champion`.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import time

from .calendar import is_trading_day, next_business_date
from .config import RadarConfig, get_radar_config
from .market_graph import build_live_panel_and_next_step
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
def catchup_and_refresh_flow(
    config: RadarConfig | None = None,
    retrain_threshold_sessions: int = 22,
) -> dict:
    """
    Luồng 'Bù dữ liệu thông minh' (Smart Catch-Up) dành cho máy cá nhân không bật 24/7:
    1. Đọc mốc ngày cuối cùng đã lưu (`last_trading_date`) -> tự tính khoảng trống tới hôm nay
       và kéo bù toàn bộ các phiên giá + tin tức bị lỡ.
    2. Kiểm tra độ cũ của mô hình `@champion`: nếu đã tích lũy >= `retrain_threshold_sessions`
       (mặc định 22 phiên ~ 1 tháng giao dịch) kể từ lần train gần nhất thì tự động chạy
       Walk-Forward Retrain & cập nhật MLflow; ngược lại chỉ chạy Inference nhanh (< 1 giây).
    """
    service = RadarService(config or get_radar_config())
    service.store.bootstrap_from_research(force=False)
    market_res = task_sync_market(service)
    news_res = task_sync_news(service, max_pages=None)

    ohlcv_dates = sorted(service.store.load_vnindex()["trading_date"].unique().tolist())
    champ_meta = service.registry.get_champion_metadata()
    trained_until = champ_meta.get("window", {}).get("test_end", "") if champ_meta else ""
    if service.registry.get_challenger_metadata() or (champ_meta or {}).get("promotion_policy") == "fixed":
        trained_until = max([trained_until] + [
            record["params"]["test_end"] for record in service.registry.load_runs_history()
            if record.get("role") == "candidate" and record.get("params", {}).get("test_end")
        ])
    unseen_sessions = sum(1 for d in ohlcv_dates if d > trained_until) if trained_until else len(ohlcv_dates)

    retrain_res = None
    if not service.registry.has_champion() or unseen_sessions >= int(retrain_threshold_sessions):
        panel = build_live_panel_and_next_step(service.store)
        retrain_res = service.registry.train_and_register_walk_forward(panel, force_promote=False)

    serving_res = task_refresh_serving_state(service, force_retrain=False)
    return {
        "flow": "smart_catchup",
        "prefect_enabled": HAS_PREFECT,
        "market": market_res,
        "news": news_res,
        "new_sessions_since_last_train": unseen_sessions,
        "auto_retrained": retrain_res is not None,
        "retrain": retrain_res,
        "state": serving_res,
    }


@task(name="refresh-forecasts-and-paper-ledger")
def task_refresh_serving_state(service: RadarService, force_retrain: bool = False) -> dict:
    return service.ensure_ready(force_retrain=force_retrain)


@flow(name="radar-bootstrap-flow")
def bootstrap_radar_flow(config: RadarConfig | None = None, force_retrain: bool = False) -> dict:
    service = RadarService(config or get_radar_config())
    return task_refresh_serving_state(service, force_retrain=force_retrain)


@flow(name="radar-post-market-sync")
def post_market_sync_flow(config: RadarConfig | None = None) -> dict:
    """Chạy lúc 15:45 (ICT) sau khi đóng cửa sàn HOSE/HNX."""
    service = RadarService(config or get_radar_config())
    service.store.bootstrap_from_research(force=False)
    market_res = task_sync_market(service)
    serving_res = task_refresh_serving_state(service, force_retrain=False)
    return {"flow": "post_market_sync", "prefect_enabled": HAS_PREFECT, "market": market_res, "state": serving_res}


@flow(name="radar-pre-market-forecast")
def pre_market_forecast_flow(config: RadarConfig | None = None, max_news_pages: int = 1) -> dict:
    """Chạy lúc 08:00 (ICT) trước phiên khớp lệnh mở cửa ATO."""
    service = RadarService(config or get_radar_config())
    service.store.bootstrap_from_research(force=False)
    news_res = task_sync_news(service, max_pages=max_news_pages)
    serving_res = task_refresh_serving_state(service, force_retrain=False)
    return {"flow": "pre_market_forecast", "prefect_enabled": HAS_PREFECT, "news": news_res, "state": serving_res}


@flow(name="radar-monthly-walk-forward-retrain")
def monthly_walk_forward_retrain_flow(config: RadarConfig | None = None, force_promote: bool = False) -> dict:
    """Huấn luyện lại theo cửa sổ Walk-Forward, lưu MLflow và kiểm duyệt thăng hạng `@champion`."""
    service = RadarService(config or get_radar_config())
    service.store.bootstrap_from_research(force=False)
    panel = build_live_panel_and_next_step(service.store)
    reg_res = service.registry.train_and_register_walk_forward(panel, force_promote=force_promote)
    serving_res = task_refresh_serving_state(service, force_retrain=False)
    return {"flow": "monthly_retrain", "prefect_enabled": HAS_PREFECT, "registry": reg_res, "state": serving_res}


def run_scheduler_daemon(poll_seconds: int = 30) -> None:
    """Worker chạy nền trong Docker: vừa bật lên là tự kéo bù khoảng trống (Catch-Up), sau đó canh lịch 08:00 & 15:45."""
    cfg = get_radar_config()
    print("[Radar Scheduler] Khởi động -> chạy Smart Catch-Up để bù dữ liệu trong thời gian tắt máy...", flush=True)
    try:
        catchup_and_refresh_flow(cfg)
    except Exception as exc:
        print(f"[Radar Scheduler] Catch-Up gặp lỗi mạng, dùng snapshot sẵn có ({exc})", flush=True)
        bootstrap_radar_flow(cfg, force_retrain=False)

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

            month_slot = f"{now_vn.strftime('%Y-%m')}_retrain"
            if (18, 0) <= hhmm < (18, 30) and month_slot not in executed_slots:
                previous_month_end = now_vn.date().replace(day=1) - timedelta(days=1)
                if now_vn.day <= 3 or day_key == next_business_date(previous_month_end.isoformat()):
                    print(f"[Radar Scheduler] Kích hoạt Monthly Walk-Forward Retrain ({month_slot})...", flush=True)
                    try:
                        monthly_walk_forward_retrain_flow(cfg)
                    except Exception as exc:
                        print(f"[Radar Scheduler] Lỗi Monthly Retrain Flow: {exc}", flush=True)
                    executed_slots.add(month_slot)

        time.sleep(poll_seconds)
