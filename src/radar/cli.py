"""CLI thống nhất cho Risk & Contagion Radar (dùng cho Local, Docker Worker và GitHub Actions).

Ví dụ sử dụng:
    python -m src.radar.cli bootstrap
    python -m src.radar.cli pre-market
    python -m src.radar.cli post-market
    python -m src.radar.cli retrain
    python -m src.radar.cli status
    python -m src.radar.cli scheduler
"""

from __future__ import annotations

import argparse
import json

from .flows import (
    bootstrap_radar_flow,
    catchup_and_refresh_flow,
    monthly_walk_forward_retrain_flow,
    post_market_sync_flow,
    pre_market_forecast_flow,
    run_scheduler_daemon,
)
from .service import RadarService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VN Stock Risk & Contagion Radar CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_boot = sub.add_parser("bootstrap", help="Khởi tạo Live Store, huấn luyện Champion lần đầu và tạo sổ cái.")
    p_boot.add_argument("--force-retrain", action="store_true", help="Bắt buộc huấn luyện lại mô hình.")

    p_pre = sub.add_parser("pre-market", help="Quét tin mới & cập nhật dự báo rủi ro trước phiên ATO (08:00).")
    p_pre.add_argument("--max-pages", type=int, default=1, help="Số trang tin tối đa mỗi mã.")

    sub.add_parser("post-market", help="Đồng bộ giá OHLCV cuối phiên, đối chiếu & chấm điểm live (15:45).")

    p_cat = sub.add_parser(
        "catchup",
        help="Tự động kéo bù toàn bộ giá & tin từ phiên cuối cùng tới hôm nay + tự retrain nếu đủ >= 22 phiên mới.",
    )
    p_cat.add_argument("--retrain-threshold", type=int, default=22, help="Số phiên mới kích hoạt auto-retrain.")

    p_ret = sub.add_parser("retrain", help="Chạy Walk-Forward Retrain & log MLflow Model Registry.")
    p_ret.add_argument("--force-promote", action="store_true", help="Bắt buộc thăng hạng lên @champion.")

    sub.add_parser("status", help="In trạng thái sức khỏe hệ thống, dữ liệu live và mô hình @champion.")
    sub.add_parser("scheduler", help="Chạy vòng lặp lập lịch tự động theo giờ giao dịch Việt Nam (ICT).")

    args = parser.parse_args(argv)

    if args.command == "bootstrap":
        res = bootstrap_radar_flow(force_retrain=args.force_retrain)
    elif args.command == "pre-market":
        res = pre_market_forecast_flow(max_news_pages=args.max_pages)
    elif args.command == "post-market":
        res = post_market_sync_flow()
    elif args.command == "catchup":
        res = catchup_and_refresh_flow(retrain_threshold_sessions=args.retrain_threshold)
    elif args.command == "retrain":
        res = monthly_walk_forward_retrain_flow(force_promote=args.force_promote)
    elif args.command == "status":
        res = RadarService().get_health()
    elif args.command == "scheduler":
        run_scheduler_daemon()
        return 0
    else:
        parser.error(f"Lệnh không hợp lệ: {args.command}")
        return 2

    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
