# API phát lại Preperiod-2025.1

Chạy `python -m src.radar.research` từ thư mục gốc sau khi [cài thư viện](../../docs/research.md#mở-bản-phát-lại). Xem [giao diện](http://127.0.0.1:8000/) và [tài liệu API](http://127.0.0.1:8000/docs).

- [research.py](research.py) kiểm tra mã băm, nạp trọng số và đối chiếu 6.360 dự báo với báo cáo trước khi máy chủ sẵn sàng.
- [service.py](service.py) giữ dữ liệu trong bộ nhớ. Tổng quan và Lan truyền chỉ dùng lịch sử đến 30/12/2025. Danh mục và Giám sát đánh giá đến hết 31/12/2025.
- [api.py](api.py) chỉ cung cấp các đường dẫn GET cho [bốn tab](../../docs/dashboard.md). Các thao tác thay đổi tham số mô phỏng không ghi vào dữ liệu gốc.

## Lịch thanh toán mô phỏng

Khi HNX điều chỉnh lịch, cập nhật `CLOSURES` và ca kiểm thử chuyển phiên. Nguồn gồm [lịch 2026](https://www.gov.hnx.vn/vi-vn/chi-tiet-lich-nghi-gd-60021971.html?_page=1), [bổ sung 02/01](https://www.gov.hnx.vn/vi-vn/chi-tiet-lich-nghi-gd-60022084.html?_page=1), [bổ sung 24/11](https://hnx.vn/vi-vn/chi-tiet-lich-nghi-gd-60023839.html?_page=1) và [lịch 2027](https://hnx.vn/vi-vn/chi-tiet-lich-nghi-gd-60024060.html?_page=1).
