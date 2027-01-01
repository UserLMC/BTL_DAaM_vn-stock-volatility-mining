"""CLI thống nhất cho VieVolatility (dùng cho Local, Docker Worker và vận hành định kỳ).

Ví dụ sử dụng:
    python -m src.radar.cli bootstrap
    python -m src.radar.cli pre-market
    python -m src.radar.cli post-market
    python -m src.radar.cli catchup
    python -m src.radar.cli eod-verify
    python -m src.radar.cli retrain --force-promote --device auto
    python -m src.radar.cli fit-baselines
    python -m src.radar.cli export-forward --out forward_log.csv
    python -m src.radar.cli backup --out data/live/backups/manual.db
    python -m src.radar.cli alert-test
    python -m src.radar.cli status
    python -m src.radar.cli scheduler
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from .alerts import AlertDispatcher
from .flows import (
    bootstrap_radar_flow,
    catchup_and_refresh_flow,
    eod_reverify_flow,
    post_market_sync_flow,
    pre_market_forecast_flow,
    run_scheduler_daemon,
)
from .market_graph import build_live_panel_and_next_step
from .mlflow_registry import ENSEMBLE_SEEDS
from .service import RadarService

ICT = timezone(timedelta(hours=7))


def _parse_seeds(raw: str) -> tuple[int, ...]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise ValueError("Cần ít nhất 1 seed.")
    return tuple(vals)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VieVolatility CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("replay-universe", help="Đánh giá hồi cứu rổ động trên tập kiểm thử, tách khỏi nhật ký chốt.")
    sub.add_parser("sync-notices", help="Tải và kiểm tra thông báo HOSE, HNX trong danh sách chờ.")

    sub.add_parser("bootstrap", help="Khởi tạo kho và nạp checkpoint có sẵn.")

    p_pre = sub.add_parser("pre-market", help="Quét tin qua đêm & cập nhật dự báo rủi ro trước phiên ATO (08:15-08:50).")
    p_pre.add_argument("--max-pages", type=int, default=1, help="Số trang tin tối đa mỗi mã.")

    sub.add_parser("post-market", help="Đồng bộ giá OHLCV cuối phiên, đối chiếu & chấm điểm live (15:40).")
    sub.add_parser("catchup", help="Bù giá và tin mà không huấn luyện.")
    sub.add_parser("eod-verify", help="Đối chiếu lại nến chốt phiên (18:00) và sao lưu SQLite.")

    p_retrain = sub.add_parser("retrain", help="Huấn luyện ngoại tuyến (offline) cặp Event-Gated P6 + M0 đa seed & baseline tăng dần.")
    p_retrain.add_argument("--seeds", type=str, default=",".join(map(str, ENSEMBLE_SEEDS)), help="Danh sách seed cách nhau bởi dấu phẩy.")
    p_retrain.add_argument("--force-promote", action="store_true", help="Bỏ qua điều kiện incumbent để thăng hạng checkpoint mới.")
    p_retrain.add_argument("--research-graph", action="store_true",
                           help="Lấy cấu hình đồ thị mới từ run_summary.json khi huấn luyện lại.")
    p_retrain.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Thiết bị huấn luyện.")

    sub.add_parser("fit-baselines", help="Fit và lưu artifact suy luận tăng dần cho HAR-RV, GARCH(1,1) và XGBoost.")

    p_fwd = sub.add_parser("export-forward", help="Xuất nhật ký dự báo tiến về trước đã niêm phong ra CSV.")
    p_fwd.add_argument("--out", type=Path, default=Path("data/live/forward_log.csv"), help="Đường dẫn file CSV đầu ra.")

    p_bak = sub.add_parser("backup", help="Sao lưu trực tuyến SQLite State Store.")
    p_bak.add_argument("--out", type=Path, default=None, help="Đường dẫn file backup .db.")

    sub.add_parser("alert-test", help="Kiểm tra kết nối gửi cảnh báo Telegram / Webhook.")
    sub.add_parser("status", help="In trạng thái sức khỏe hệ thống, dữ liệu live và mô hình @champion.")
    sub.add_parser("scheduler", help="Chạy vòng lặp lập lịch tự động theo giờ giao dịch Việt Nam (ICT).")

    args = parser.parse_args(argv)

    if args.command == "sync-notices":
        from .exchange_notices import sync_notices
        res = sync_notices(RadarService().store)
    elif args.command == "replay-universe":
        from .rolling_evaluation import replay
        res = replay(RadarService())
    elif args.command == "bootstrap":
        res = bootstrap_radar_flow()
    elif args.command == "pre-market":
        res = pre_market_forecast_flow(max_news_pages=args.max_pages)
    elif args.command == "post-market":
        res = post_market_sync_flow()
    elif args.command == "catchup":
        res = catchup_and_refresh_flow()
    elif args.command == "eod-verify":
        res = eod_reverify_flow()
    elif args.command == "retrain":
        svc = RadarService()
        svc.store.bootstrap_from_research(force=False)
        existing_meta = svc.registry.get_champion_metadata()
        hp = existing_meta.get("hyperparams") if existing_meta and not args.research_graph else None
        panel = build_live_panel_and_next_step(svc.store, checkpoint=hp)
        res = svc.registry.retrain_production_pair(
            panel,
            seeds=_parse_seeds(args.seeds),
            force_promote=args.force_promote,
            device=args.device,
        )
        res["serving_state"] = svc.ensure_ready()
    elif args.command == "fit-baselines":
        svc = RadarService()
        svc.store.bootstrap_from_research(force=False)
        existing_meta = svc.registry.get_champion_metadata()
        hp = existing_meta.get("hyperparams") if existing_meta else None
        panel = build_live_panel_and_next_step(svc.store, checkpoint=hp)
        res = svc.registry.fit_and_save_incremental_baselines(panel)
    elif args.command == "export-forward":
        svc = RadarService()
        rows = svc.get_forward_log(limit=500)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "target_date", "issued_at", "receipt_hash", "scored_at",
            "n_actuals", "n_issued", "fresh_news_tickers", "champion_qlike", "challenger_qlike", "delta_qlike",
        ]
        with args.out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        res = {"exported_rows": len(rows), "path": str(args.out)}
    elif args.command == "backup":
        svc = RadarService()
        day = datetime.now(ICT).strftime("%Y%m%d_%H%M%S")
        dest = args.out or (svc.config.live_dir / "backups" / f"radar_state_{day}.db")
        path = svc.store.backup_sqlite(dest)
        res = {"status": "backed_up", "path": str(path)}
    elif args.command == "alert-test":
        svc = RadarService()
        res = AlertDispatcher(svc.config, svc.store).send_operational_alert(
            title="Kiểm tra cảnh báo VieVolatility",
            message="Kênh cảnh báo vận hành live đang hoạt động bình thường.",
            severity="INFO",
        )
    elif args.command == "status":
        res = RadarService().get_health()
    elif args.command == "scheduler":
        run_scheduler_daemon()
        return 0
    else:
        parser.error(f"Lệnh không hợp lệ: {args.command}")
        return 2

    print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
    if args.command in {"pre-market", "post-market", "catchup", "eod-verify", "bootstrap"}:
        state = res.get("state", res)
        if state.get("status") != "ready":
            return 1
        if args.command == "pre-market" and state.get("forecast_status") != "SEALED_PREMARKET":
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
