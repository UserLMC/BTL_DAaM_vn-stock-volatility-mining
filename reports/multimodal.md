# Giai đoạn 3 • Dự báo biến động với ST-GAT và PhoBERT

> Tài liệu của bản đa phương thức ban đầu. Xem [giao thức cuối](../docs/reproduction.md) và [kết quả G](final/README.md).

Xem thêm [thực nghiệm Giai đoạn 4](ablation/README.md) để đối chiếu kết quả một seed dưới đây với ba seed và các biến thể đồ thị, lượng tin, cảm xúc và cổng kết hợp.

## Chọn đồ thị trước khi huấn luyện lại

ST-GAT với đủ tám kênh tin được huấn luyện lại từ đầu cho mỗi tổ hợp tham số, giai đoạn và seed. Lấy trung bình QLIKE của 9 lượt để xếp hạng. Bảng dưới so sánh với đối chứng ICB và với H = 5 tại cùng γ đã chọn.

| Rổ | γ | H | QLIKE walk-forward | Cùng γ, H = 5 | ICB thuần |
|---|---:|---:|---:|---:|---:|
| [Study](../data/processed/graph_grid_search.csv) | 0,75 | 1 | 0,403858 | 0,404410 | 0,404066 |
| [Preperiod](../data/preperiod/processed/graph_grid_search.csv) | 0,25 | 1 | 0,421776 | 0,421951 | 0,423001 |

Study dành 75% trọng số ban đầu cho ICB, Preperiod dành 25%. Với H = 1, Generalized FEVD phản ánh đồng biến tức thời của phần dư VAR. Mô hình vẫn dự báo phiên kế tiếp. Giữ W = 30 và Top-k = 3 trong cả phép so sánh. Chênh lệch QLIKE với cấu hình đứng thứ hai lần lượt là 0,000103 và 0,000060. So với ICB thuần, mỗi cấu hình được chọn có sai số thấp hơn ở hai trong ba giai đoạn. Đây là kết quả trong lưới đã thử.

Xem biểu đồ [Study](figures/grid_search_heatmap.png) và [Preperiod](preperiod/figures/grid_search_heatmap.png), cùng [quy ước chia thời gian](evaluation_protocol.md#chọn-gamma-và-chân-trời-fevd).

## Kết quả

Giữ nguyên đồ thị của mỗi rổ, thêm tin làm QLIKE Test giảm 0,000205 trên Preperiod và tăng 0,000110 trên Study. RMSE và MAE giảm nhẹ ở cả hai rổ. Đây là so sánh có điều kiện trên đồ thị đã chọn với đủ tin và một seed, nên chưa thể kết luận tin tức luôn cải thiện dự báo.

| Rổ | Đầu vào | QLIKE Validation ↓ | QLIKE Test ↓ | RMSE Test ↓ | MAE Test ↓ |
|---|---|---:|---:|---:|---:|
| Study | Giá + đồ thị | 0,397615 | 0,532794 | 0,01018386 | 0,00718146 |
| Study | Thêm tin | 0,397999 | 0,532904 | 0,01018250 | 0,00717419 |
| Preperiod | Giá + đồ thị | 0,418991 | 0,562375 | 0,01022268 | 0,00729156 |
| Preperiod | Thêm tin | 0,418894 | 0,562169 | 0,01021541 | 0,00728200 |

Mỗi rổ có 6.330 dự báo Validation và 6.360 dự báo Test. Cả hai mô hình chọn epoch 27 trên Study và 30 trên Preperiod. [Bảng Study](multimodal_metrics.csv) và [bảng Preperiod](preperiod/multimodal_metrics.csv) lưu điểm số trước khi làm tròn. [Backtest](portfolio_backtest_metrics.csv) dùng cả hai chuỗi dự báo Preperiod.

### So với ICB thuần trên cùng môi trường

Giữ đủ kênh tin và seed 42, đối chứng `full` trong [bảng từng lượt](ablation/metrics.csv) đạt QLIKE Test 0,533114 trên Study và 0,564987 trên Preperiod. Đồ thị được chọn giảm QLIKE lần lượt khoảng 0,039% và 0,499%. Kiểm định 22 cặp trong báo cáo ablation áp dụng cho các cấu hình cố định trong báo cáo đó. So sánh đồ thị được chọn với ICB ở đây là kết quả mô tả của một seed.

## Dữ liệu đi vào mô hình như thế nào?

Ví dụ dự báo sáng thứ Hai 03/03/2025 dùng điểm tin của phiên thứ Sáu 28/02/2025. Trong tensor nghiên cứu, điểm đó đã nằm tại dòng 03/03 nên mô hình đọc trực tiếp. Radar tính từ bảng tin theo ngày, dùng phiên liền trước mỗi ngày đích. Dự báo tiếp theo dùng phiên đã đóng gần nhất. Tin được căn vào ngày đích chưa tham gia dự báo ngày đó.

1. Với mỗi mã và mỗi bước trong chuỗi 10 phiên, năm đặc trưng giá được chuẩn hóa theo mã và theo toàn rổ, tạo 10 giá trị. Cả hai bộ chuẩn hóa chỉ dùng Train.
2. [Nhánh tin](../src/models/multimodal_st_gat.py) nhận bốn điểm PhoBERT-ABSA, log(1 + số tin), mức bất thường của lượng tin, độ phân tán và cờ có tin trực tiếp. Ngày vắng tin vẫn có thể mang tín hiệu suy giảm từ lịch sử hoặc từ ngành.
3. Mô hình học trọng số từ 0 đến 1 cho từng đặc trưng giá. Mỗi trọng số điều chỉnh phần tín hiệu tin được cộng vào đặc trưng đó. Phép chiếu tin khởi tạo bằng 0. Khi cả tám đầu vào tin bằng 0, phần cộng thêm luôn bằng 0.
4. GRU đọc chuỗi đã kết hợp. Hai lớp GAT truyền tín hiệu qua đồ thị v2. Lớp cuối dùng cả đầu ra GRU, GAT, các mốc biến động 1, 5 và 22 phiên cùng hệ số riêng từng mã để dự báo biến động ngày. Mỗi rổ dùng một đồ thị do ST-GAT đa phương thức chọn qua [ba giai đoạn walk-forward](evaluation_protocol.md#chọn-gamma-và-chân-trời-fevd). Cặp có tin và không có tin dùng chung đồ thị để giữ cố định quan hệ giữa các mã.

[Chương trình so sánh](../src/evaluation/multimodal.py) dùng chung [hàm huấn luyện Radar](../src/radar/mlflow_registry.py) cho hai kiến trúc. Giữ nguyên khởi tạo nhánh giá, thứ tự batch và dropout. Dùng Adam, tốc độ học 0,003, batch 32 ngày, MSE + 0,04 × QLIKE, bỏ nhãn thiếu theo mặt nạ observed. Tối đa 60 epoch, dừng sau 10 epoch không cải thiện. Cột `epoch` ghi thời điểm chọn trọng số theo [quy ước Validation](evaluation_protocol.md). Tập Test từ 03/03 đến 31/12/2025 chỉ dùng sau khi chọn trọng số. Các giới hạn về nhãn do AI gán và dữ liệu nội mẫu trước 25/04/2024 được ghi trong [báo cáo PhoBERT](absa/README.md).

## Tái lập và kiểm tra

Dùng Python 3.11 và các thư viện trong requirements-test.txt. Lần chạy này dùng PyTorch 2.15.0 trên CPU. Các lệnh sau dùng tensor đã có và ghi lại checkpoint cùng bảng kết quả từng rổ.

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
