# VN Stock Risk & Contagion Radar (`src/radar/` & `dashboard/web/`)

Tầng công nghiệp hóa (**Production MLOps & Quant Layer**) chuyển đổi pipeline nghiên cứu dự báo biến động & đồ thị lan truyền liên ngành thành hệ thống vận hành tự động hằng ngày, hoàn toàn **không sửa đè dữ liệu nghiên cứu gốc** (`data/reference`, `data/processed`, `data/preperiod`) và hỗ trợ **PhoBERT-ABSA** cùng **Full Multimodal ST-GAT**.

---

## 1. Khởi chạy nhanh (Quickstart)

### Cách 1: Chạy toàn bộ hệ thống bằng Docker Compose (FastAPI + Dashboard + MLflow + Prefect Scheduler)
```bash
docker compose up --build -d --wait
docker compose ps
```
- **Interactive Dashboard**: `http://localhost:8000/`
- **FastAPI OpenAPI / Swagger**: `http://localhost:8000/docs`
- **MLflow Tracking UI**: `http://localhost:5000/`

Ba dịch vụ dùng chung image do `radar-api` build. Lần đầu, API chờ MLflow sẵn sàng rồi khởi tạo dữ liệu và huấn luyện mô hình trước khi nhận kết nối. Scheduler chỉ chạy sau khi API báo `healthy`. Nếu web chưa mở được, kiểm tra [trạng thái API](http://localhost:8000/api/v1/health) và chạy `docker compose logs --tail 80 radar-api mlflow radar-scheduler`. Khi cần tạo lại container, dùng `docker compose up --build -d --force-recreate --wait` để giữ các volume dữ liệu.

### Cách 2: Chạy trực tiếp trên môi trường Conda `dev_env`
```bash
# 1. Khởi tạo Live Store (từ snapshot kiểm chứng), huấn luyện @champion và lập sổ cái Paper-Trading T+2.5
python -m src.radar.cli bootstrap

# 2. Mở API & giao diện Web Dashboard tại http://localhost:8000
uvicorn src.radar.api:app --host 0.0.0.0 --port 8000 --reload
```

### Các lệnh vận hành CLI / Prefect Flows
```bash
python -m src.radar.cli pre-market    # 08:00 T2-T6: Quét tin mới, ABSA 4 khía cạnh & dự báo phiên sắp mở cửa
python -m src.radar.cli post-market   # 15:45 T2-T6: Kéo OHLCV cuối phiên, đối chiếu đa nguồn & chấm Live Drift
python -m src.radar.cli retrain       # Đánh giá lần huấn luyện mới, giữ nguyên cặp đang đối chiếu
python -m src.radar.cli status        # Kiểm tra sức khỏe hệ thống, DB, MLflow và trạng thái các thành phần
```

---

## Đối chiếu hai mô hình

Khi kho cục bộ có cả `registry/champion` và `registry/challenger`, mỗi lần làm mới Radar đều tính dự báo của hai mô hình. Champion cung cấp dự báo chính thức. Để làm mới tự động, chạy dịch vụ lịch hoặc `python -m src.radar.cli scheduler` trong môi trường có đủ thư viện và trọng số cho cả hai mô hình.

- Radar lưu lần dự báo hợp lệ đầu tiên sau khi phiên nguồn đóng cửa và trước 09 giờ ngày mục tiêu theo giờ Việt Nam. SQLite lưu hai dự báo theo mã lần huấn luyện trong `paired_forecasts`. Dự báo tính lại sau giờ mở cửa và các phiên cũ kéo bù không được dùng để tạo lịch sử đối chiếu.
- Sau khi có giá đóng cửa, Radar tính QLIKE trên cùng các mã có dữ liệu thật, bỏ giá điền khuyết. Phiên phải có ít nhất 80% số mã, tức 24/30. Mỗi phiên có trọng số bằng nhau. Chỉ số trên biểu đồ lịch sử của mô hình hiện tại được tính riêng.
- Champion được giữ cố định. QLIKE trung bình và số phiên ứng viên thắng trong 20 phiên hợp lệ gần nhất chỉ dùng để đối chiếu. Trên kho Preperiod đã cấu hình, v3 dùng giá, đồ thị và PhoBERT để dự báo chính thức. V2 dùng giá và đồ thị để so sánh.
- Xem `competition` trong `/api/v1/monitoring/overview` để kiểm tra số phiên, số lần thắng và QLIKE hai bên. Chưa có đủ hai mô hình thì trường này bằng `null`. Khi cặp đang hoạt động, huấn luyện định kỳ chỉ ghi điểm đối chứng. Lệnh `retrain --force-promote` có thể thay Champion thủ công và bắt đầu cửa sổ mới cho cặp mới.

## Tên thành phần trong API

Trong `plugins` của `/api/v1/health` và `/api/v1/monitoring/overview`, dùng `sentiment` cho bộ chấm tin, `spillover_graph` cho đồ thị và `forecaster` cho mô hình dự báo. API v1 vẫn trả về ba bí danh cũ `tv1_sentiment`, `tv2_spillover_graph`, `tv3_forecaster` với cùng nội dung để các ứng dụng hiện có tiếp tục hoạt động.

## Chấm cảm xúc

Xem [cách cài đặt PhoBERT](../../reports/absa/README.md) trước khi khởi động Radar. `RADAR_SENTIMENT=phobert` yêu cầu checkpoint và thư viện NLP. `keyword` dùng từ khóa. Mặc định `auto` chọn PhoBERT khi đã có đủ tệp và thư viện trên máy. Docker mặc định dùng bộ từ khóa. Xem `active_provider` trên trang giám sát. Trạng thái tensor nghiên cứu được hiển thị riêng.
Khi huấn luyện với PhoBERT, Radar đưa tin của phiên đã đóng vào dự báo phiên kế tiếp. Chế độ từ khóa giữ ST-GAT giá và đồ thị. Trang giám sát đọc loại mô hình từ checkpoint đang phục vụ. Kho có sẵn vẫn giữ mô hình cũ đến khi ứng viên được thăng hạng. Dùng `RADAR_SENTIMENT=phobert python -m src.radar.cli retrain` để đánh giá ứng viên. Nếu checkpoint đang dùng yêu cầu PhoBERT, cần duy trì bộ chấm này khi khởi động lại. Xem [đánh giá hai rổ](../../reports/multimodal.md).

## Cấu hình đồ thị

Khi huấn luyện, Radar lấy γ, H, W và Top-k từ `processed/run_summary.json` của rổ tương ứng. Lệnh `retrain` huấn luyện một ứng viên trên đồ thị đã chọn. Chạy `python -m src.pipeline` để tìm lại γ và H bằng [walk-forward](../../reports/evaluation_protocol.md#chọn-gamma-và-chân-trời-fevd). Khi suy luận, Radar dựng lại đồ thị theo thông số của checkpoint đang phục vụ. Tỷ lệ trộn riêng của màn hình lan truyền là 0,25.

## Lịch giao dịch

Radar dùng [lịch tham chiếu](../../data/calendar/trading_calendar.csv) cho 2020–2025. Các phiên tiếp theo dùng ngày trong tuần và bảng nghỉ trong [calendar.py](calendar.py), áp dụng cho dự báo, căn tin, lọc giá mới, ngày được bán và lịch chạy tự động. Vẫn có thể đồng bộ thủ công vào ngày nghỉ. Khi sang năm chưa có lịch, Radar cảnh báo và tạm dùng thứ Hai đến thứ Sáu.

Khi HNX điều chỉnh lịch, cập nhật `CLOSURES` và ca kiểm thử chuyển phiên. Nguồn gồm [lịch 2026](https://www.gov.hnx.vn/vi-vn/chi-tiet-lich-nghi-gd-60021971.html?_page=1), [bổ sung 02/01](https://www.gov.hnx.vn/vi-vn/chi-tiet-lich-nghi-gd-60022084.html?_page=1), [bổ sung 24/11](https://hnx.vn/vi-vn/chi-tiet-lich-nghi-gd-60023839.html?_page=1) và [lịch 2027](https://hnx.vn/vi-vn/chi-tiet-lich-nghi-gd-60024060.html?_page=1).

## 2. Cấu trúc Module (`src/radar/`)

| Tệp | Chức năng cốt lõi |
| :--- | :--- |
| `config.py` | Cấu hình đường dẫn `data/live/`, thông số MLflow và quy tắc vi cấu trúc TTCK Việt Nam (`T+2.5`, lô 100, phí mua 15 bps, phí bán + thuế 25 bps, trần/sàn ±7%). |
| `storage.py` | **Live Operational Store** (`DuckDB/PyArrow + Parquet` kết hợp `SQLite WAL`) lưu giá live, tin live, sổ cái dự báo, sổ lệnh Paper-Trading và Audit Log. |
| `ingestion.py` | Thu thập tăng dần giá Vietcap + đối chiếu DNSE/cách ly nến lỗi tự động + phát hiện điều chỉnh hồi tố (cổ tức/chia tách) + cào tin CafeF/TCBS chống trùng. |
| `plugins.py` | Giao diện **phân tích cảm xúc** (`src.sentiment_absa.get_production_absa_plugin()`) và **dự báo biến động** (`MLflow Registry` / `--custom-preds`), kèm bản chạy ngay `KeywordAspectSentimentV1`. |
| `market_graph.py` | Tạo đặc trưng live + lát cắt dự báo phiên kế tiếp `T_next`, tính chuỗi **Total Spillover Index (TSI)**, ma trận Diebold–Yilmaz `6x6` và **PageRank** tâm chấn rủi ro. |
| `mlflow_registry.py` | Huấn luyện Walk-Forward đồng bộ `ST-GAT` & 4 Baselines, log MLflow + Local Deterministic Mirror (`weights_only=True`), tự động kiểm duyệt thăng hạng `@champion`. |
| `quant_engine.py` | Mô phỏng danh mục thực chiến có khóa thanh toán **T+2.5**, khóa trần/sàn ±7%, kiểm soát đảo danh mục (**No-trade buffer + EWMA smoothing**) và sổ cái **1 tỷ VND lô chẵn 100 cp**. |
| `flows.py` & `cli.py` | Các Prefect Flows (`@flow`, `@task`) và bộ lập lịch tự động theo múi giờ `Asia/Ho_Chi_Minh`. |
| `api.py` | Dịch vụ REST API (`FastAPI` + `Pydantic v2`) và phục vụ giao diện Web Dashboard 4 trang tại `/`. |
