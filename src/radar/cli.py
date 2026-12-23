"""CLI thống nhất cho VieVolatility (dùng cho Local, Docker Worker và GitHub Actions).

Ví dụ sử dụng:
    python -m src.radar.cli bootstrap
    python -m src.radar.cli pre-market
    python -m src.radar.cli post-market
    python -m src.radar.cli status
    python -m src.radar.cli scheduler
"""

from __future__ import annotations

import argparse
import json

from .flows import (
    bootstrap_radar_flow,
    catchup_and_refresh_flow,
    post_market_sync_flow,
    pre_market_forecast_flow,
    run_scheduler_daemon,
)
from .service import RadarService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VieVolatility CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("bootstrap", help="Khởi tạo kho và nạp checkpoint có sẵn.")

    p_pre = sub.add_parser("pre-market", help="Quét tin mới & cập nhật dự báo rủi ro trước phiên ATO (08:00).")
    p_pre.add_argument("--max-pages", type=int, default=1, help="Số trang tin tối đa mỗi mã.")

    sub.add_parser("post-market", help="Đồng bộ giá OHLCV cuối phiên, đối chiếu & chấm điểm live (15:45).")

    sub.add_parser("catchup", help="Bù giá và tin mà không huấn luyện.")

    sub.add_parser("status", help="In trạng thái sức khỏe hệ thống, dữ liệu live và mô hình @champion.")
    sub.add_parser("scheduler", help="Chạy vòng lặp lập lịch tự động theo giờ giao dịch Việt Nam (ICT).")

    args = parser.parse_args(argv)

    if args.command == "bootstrap":
        res = bootstrap_radar_flow()
    elif args.command == "pre-market":
        res = pre_market_forecast_flow(max_news_pages=args.max_pages)
    elif args.command == "post-market":
        res = post_market_sync_flow()
    elif args.command == "catchup":
        res = catchup_and_refresh_flow()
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
