# Giai đoạn 3 • Dự báo biến động với ST-GAT và PhoBERT

Xem thêm [thực nghiệm Giai đoạn 4](ablation/README.md) để đối chiếu kết quả một seed dưới đây với ba seed và các biến thể đồ thị, lượng tin, cảm xúc và cổng kết hợp.

## Kết quả

Thêm tin tức giúp QLIKE Test giảm khoảng 0,047% trên Study và 0,093% trên Preperiod so với đối chứng huấn luyện cùng lần. Trên Validation, QLIKE tăng nhẹ ở cả hai rổ. Với tiêu chí chọn mô hình theo Validation, **giá + đồ thị vẫn đứng trước**. Một lần chạy với seed 42 chưa đủ để kết luận tin tức cải thiện dự báo ổn định.

| Rổ | Đầu vào | QLIKE Validation ↓ | QLIKE Test ↓ | RMSE Test ↓ | MAE Test ↓ |
|---|---|---:|---:|---:|---:|
| Study | Giá + đồ thị | 0,397173 | 0,543567 | 0,01007838 | 0,00698485 |
| Study | Thêm tin | 0,397545 | 0,543312 | 0,01008677 | 0,00699195 |
| Preperiod | Giá + đồ thị | 0,418297 | 0,574401 | 0,01018702 | 0,00714991 |
| Preperiod | Thêm tin | 0,418345 | 0,573870 | 0,01018704 | 0,00714993 |

Mỗi rổ có 6.330 dự báo Validation và 6.360 dự báo Test. [Bảng Study](multimodal_metrics.csv) và [bảng Preperiod](preperiod/multimodal_metrics.csv) lưu đủ độ chính xác. RMSE và MAE Test tăng nhẹ ở cả hai rổ. So sánh này đo tác động chung của điểm cảm xúc và hoạt động tin tức. Muốn tách riêng đóng góp của cực tính, cần thêm đối chứng chỉ dùng lượng tin.

QLIKE Test của đối chứng Preperiod chạy lại là 0,574401, khác mốc 0,565409 trong [backtest cũ](portfolio_backtest_metrics.csv). Chạy lại độc lập hàm `fit_spillover_st_gat` của backtest trên cùng máy cũng cho 0,574401. Giữ nguyên bảng cũ và dùng đối chứng chạy cùng môi trường cho phép so sánh trên. Chưa xác định nguyên nhân chênh lệch giữa hai lần chạy.

## Dữ liệu đi vào mô hình như thế nào?

Ví dụ dự báo sáng thứ Hai 03/03/2025 dùng điểm tin của phiên thứ Sáu 28/02/2025. Trong tensor nghiên cứu, điểm đó đã nằm tại dòng 03/03 nên mô hình đọc trực tiếp. Radar tính từ bảng tin theo ngày, dùng phiên liền trước mỗi ngày đích. Dự báo tiếp theo dùng phiên đã đóng gần nhất. Tin được căn vào ngày đích chưa tham gia dự báo ngày đó.

1. Với mỗi mã và mỗi bước trong chuỗi 10 phiên, năm đặc trưng giá được chuẩn hóa theo mã và theo toàn rổ, tạo 10 giá trị. Cả hai bộ chuẩn hóa chỉ dùng Train.
2. [Nhánh tin](../src/models/multimodal_st_gat.py) nhận bốn điểm PhoBERT-ABSA, log(1 + số tin), mức bất thường của lượng tin, độ phân tán và cờ có tin trực tiếp. Ngày vắng tin vẫn có thể mang tín hiệu suy giảm từ lịch sử hoặc từ ngành.
3. Mô hình học trọng số từ 0 đến 1 cho từng đặc trưng giá. Mỗi trọng số điều chỉnh phần tín hiệu tin được cộng vào đặc trưng đó. Phép chiếu tin khởi tạo bằng 0. Khi cả tám đầu vào tin bằng 0, phần cộng thêm luôn bằng 0.
4. GRU đọc chuỗi đã kết hợp. Hai lớp GAT truyền tín hiệu qua đồ thị v2. Lớp cuối dùng cả đầu ra GRU, GAT, các mốc biến động 1, 5 và 22 phiên cùng hệ số riêng từng mã để dự báo biến động ngày. Cả hai rổ dùng đồ thị ICB tĩnh theo cấu hình đã chọn (gamma = 1).

[Chương trình so sánh](../src/evaluation/multimodal.py) dùng chung [hàm huấn luyện Radar](../src/radar/mlflow_registry.py) cho hai kiến trúc. Giữ nguyên khởi tạo nhánh giá, thứ tự batch và dropout. Dùng Adam, tốc độ học 0,003, batch 32 ngày, MSE + 0,04 × QLIKE, bỏ nhãn thiếu theo mặt nạ observed. Tối đa 60 epoch, dừng sau 10 epoch không cải thiện. Cả bốn lần huấn luyện chọn epoch 34 theo [quy ước Validation](evaluation_protocol.md). Tập Test từ 03/03 đến 31/12/2025 chỉ dùng sau khi chọn trọng số. Các giới hạn về nhãn do AI gán và dữ liệu nội mẫu trước 25/04/2024 được ghi trong [báo cáo PhoBERT](absa/README.md).

## Tái lập và kiểm tra

Dùng Python 3.11 và các thư viện trong requirements-test.txt. Lần chạy này dùng PyTorch 2.2.2 trên CPU. Các lệnh sau dùng tensor đã có và ghi lại checkpoint cùng bảng kết quả từng rổ.

```bash
STOCK_COHORT=study python -m src.evaluation.multimodal
STOCK_COHORT=preperiod python -m src.evaluation.multimodal
python -m unittest discover -s tests -p test_multimodal.py -v
```

- [Checkpoint Study](../data/tensors/multimodal_st_gat.pt) và [dự báo Study](multimodal_predictions.csv).
- [Checkpoint Preperiod](../data/preperiod/tensors/multimodal_st_gat.pt) và [dự báo Preperiod](preperiod/multimodal_predictions.csv). File dự báo này dùng được với tùy chọn `--custom-preds` của backtest.
- Kiểm thử nạp lại trọng số và scaler, dự báo lại toàn bộ Test, đối chiếu CSV và mô phỏng phiên cuối như một phiên chưa mở cửa. Thay đổi tin của riêng phiên dự báo tiếp theo phải giữ nguyên các dự báo trước đó.

## Radar

Radar dùng kho checkpoint riêng. Để kiểm tra độc lập sau khi [cài PhoBERT](absa/README.md), chạy trong thư mục gốc với kho tạm. Lệnh này huấn luyện từ snapshot trong kho riêng.

```bash
demo_dir="$(mktemp -d)"
RADAR_LIVE_DIR="$demo_dir" MLFLOW_TRACKING_URI="sqlite:///$demo_dir/mlflow.db" \
  RADAR_SENTIMENT=phobert python -m src.radar.cli bootstrap
```

Với kho đang vận hành, xem [cách đăng ký ứng viên](../src/radar/README.md#chấm-cảm-xúc). Kiểm tra `forecaster.active_provider` để biết mô hình phục vụ. Checkpoint giá và đồ thị cũ vẫn dùng được. Nếu thiếu đầu vào PhoBERT cho checkpoint đa phương thức, Radar báo lỗi để tránh dự báo với dữ liệu sai.
