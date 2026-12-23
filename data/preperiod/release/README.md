# VieVolatility · Preperiod-2025.1

Bản phát lại phiên 31/12/2025 dùng ST-GAT đa phương thức đã huấn luyện, điểm tin PhoBERT-ABSA v2 và đồ thị Preperiod (γ = 0,25, H = 1, W = 30, Top-k = 3). Dữ liệu được lưu sẵn. Ba tab ngoài Tổng quan cần mạng để tải Plotly từ CDN.

## Mở bản demo

Giải nén nếu dùng ZIP. Mở Terminal tại thư mục chứa `pipeline.toml`. Dùng môi trường Python 3.11 của dự án. Trên máy mới, tạo và kích hoạt môi trường ảo rồi cài thư viện một lần.

```sh
python -m pip install -r requirements-test.txt "uvicorn[standard]>=0.29"
```

Kiểm tra trước khi trình bày và mở [Dashboard](http://127.0.0.1:8000).

```sh
python -m src.radar.research --verify
python -m src.radar.research
```

Nếu cổng đã dùng, thêm `--port 8001` và mở http://127.0.0.1:8001. Dừng bằng Ctrl+C. Chế độ này dùng kho tạm, chặn đồng bộ và chỉ suy luận. Không cần tải trọng số PhoBERT hay khôi phục kho vận hành.

## Đối chiếu bốn tab

- **Tổng quan** hiển thị 30 mã với dữ liệu đã đóng đến 30/12/2025. Chọn FPT để xem dự báo ngày 31/12 khoảng 1,163% và mức thực tế được hiển thị riêng.
- **Lan truyền** dùng ma trận đã lưu cho cùng phiên dự báo.
- **Danh mục** hiển thị bảng từ `reports/portfolio_backtest_metrics.csv`. Mô phỏng bên dưới dùng quy tắc T+2.5, phí và ràng buộc tùy chỉnh nên hiệu quả có thể khác bảng gốc.
- **Giám sát** hiển thị 212 phiên Test từ 03/03 đến 31/12/2025, QLIKE 0,562169, RMSE 0,010215 và MAE 0,007282. Đường 20 phiên chỉ tính trên cửa sổ gần nhất.

## Kiểm tra và xuất gói

```sh
python -m unittest discover -s tests -p test_research_release.py
python -m src.radar.research --export VieVolatility-Preperiod-2025.1.zip
```

Chọn tên ZIP chưa tồn tại. Bản xuất gồm mã nguồn, giao diện, kiểm thử, checkpoint, đầu vào và báo cáo cần thiết. Thư viện Python được cài riêng. Kho live và tệp cấu hình cá nhân không đi kèm.

Trong `data/preperiod/release/`, `manifest.json` lưu SHA-256 của đầu vào. `news_scores.parquet` lưu điểm theo đúng thứ tự của `processed/news_aligned.parquet`, lấy từ bộ nhớ đệm PhoBERT đã chấm. `baselines.npz` lưu dự báo HAR-RV, GARCH và XGBoost kèm trục ngày và mã. Hai tệp này phục vụ phát lại, không dùng để chấm tin mới.

Khi khởi động, chương trình kiểm tra các tệp, cấu hình đồ thị, sai số Validation và Test, đồng thời so khớp từng dự báo ST-GAT với `reports/preperiod/multimodal_predictions.csv`. Nếu độ lệch tuyệt đối vượt 0,000001, chương trình dừng. Sau khi khớp, Dashboard dùng chuỗi Test đã công bố để tránh sai số làm tròn giữa các máy. Nếu thiếu tệp hoặc sai mã kiểm tra, khôi phục bộ tệp cùng phiên bản từ repo hoặc giải nén lại ZIP vào thư mục trống.
