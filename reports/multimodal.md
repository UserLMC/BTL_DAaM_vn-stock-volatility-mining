# Giai đoạn 3 • Dự báo biến động với ST-GAT và PhoBERT

> Tài liệu của bản đa phương thức ban đầu. Xem [giao thức cuối](../docs/reproduction.md) và [kết quả G](final/README.md).

Xem thêm [thực nghiệm Giai đoạn 4](ablation/README.md) để đối chiếu kết quả một seed dưới đây với ba seed và các biến thể đồ thị, lượng tin, cảm xúc và cổng kết hợp.

## Chọn đồ thị trước khi huấn luyện lại

Mỗi rổ có 17 cấu hình. Seed 42 sàng lọc trên hai đoạn Validation. Ba cấu hình có QLIKE thấp nhất được chạy thêm với seed 123 và 2026 trên cùng hai đoạn. Hạng cuối dùng cả sáu lượt của mỗi cấu hình vào vòng hai.

| Rổ | Cấu hình | Hạng vòng 1 | QLIKE vòng 1 | Hạng cuối | QLIKE 3 seed |
|---|---|---:|---:|---:|---:|
| Study | W=30, k=5, H=1, γ=0,5 | 1 | 0,398999 | 1 | 0,400139 |
| Study | W=60, k=5, H=1, γ=0,5 | 2 | 0,399022 | 2 | 0,400187 |
| Study | W=30, k=5, H=5, γ=0,5 | 3 | 0,399055 | 3 | 0,400237 |
| Preperiod | W=60, k=5, H=1, γ=0,0 | 1 | 0,418862 | 1 | 0,419591 |
| Preperiod | W=60, k=5, H=5, γ=0,0 | 2 | 0,418929 | 2 | 0,419724 |
| Preperiod | W=30, k=3, H=5, γ=0,0 | 3 | 0,419293 | 3 | 0,420390 |

Cả hai rổ giữ nguyên thứ hạng sau khi thêm hai seed. Khoảng cách giữa hai cấu hình dẫn đầu chỉ là 0,000047 ở Study và 0,000133 ở Preperiod. H = 1 phản ánh đồng biến tức thời của phần dư VAR. Không thể suy ra chiều lan truyền trễ từ hướng cạnh sau chuẩn hóa và lọc Top-5.

[Toàn bộ lưới Study](../data/processed/graph_grid_search.csv) · [Toàn bộ lưới Preperiod](../data/preperiod/processed/graph_grid_search.csv). Các cấu hình bị loại sau hai lượt đầu chỉ có hạng sàng lọc. Việc dùng một seed ở vòng đầu có thể loại sớm một cấu hình tốt.

Xem biểu đồ [Study](figures/grid_search_heatmap.png) và [Preperiod](preperiod/figures/grid_search_heatmap.png), cùng [quy ước chia thời gian](evaluation_protocol.md#chọn-đồ-thị-hai-vòng).

## Kết quả

Hai mô hình dùng chung đồ thị trong mỗi rổ. Huấn luyện lại với seed 42 trên 985 phiên, chọn epoch trên cả 211 phiên Validation. Mỗi hàng có 6.330 dự báo Validation và 6.360 dự báo Test.

| Rổ | Đầu vào | Epoch | QLIKE Validation | QLIKE Test | RMSE Test | MAE Test |
|---|---|---:|---:|---:|---:|---:|
| Study | Giá + đồ thị | 27 | 0,396864 | 0,531801 | 0,01016644 | 0,00716160 |
| Study | Thêm tin | 27 | 0,397306 | 0,532129 | 0,01016432 | 0,00715163 |
| Preperiod | Giá + đồ thị | 30 | 0,416700 | 0,561505 | 0,01021228 | 0,00725776 |
| Preperiod | Thêm tin | 30 | 0,416876 | 0,561178 | 0,01020656 | 0,00725339 |

Chênh lệch QLIKE Test khi thêm tin (có tin trừ không có tin) là 0,000328 trên Study và -0,000327 trên Preperiod. Số âm tương ứng với sai số thấp hơn. Đây là so sánh mô tả một seed trên đồ thị đã chọn với đủ tin.

[Bảng Study](multimodal_metrics.csv) · [Bảng Preperiod](preperiod/multimodal_metrics.csv) · [Backtest Preperiod](portfolio_backtest_metrics.csv).

## Dữ liệu đi vào mô hình như thế nào?

Ví dụ dự báo sáng thứ Hai 03/03/2025 dùng điểm tin của phiên thứ Sáu 28/02/2025. Trong tensor nghiên cứu, điểm đó đã nằm tại dòng 03/03 nên mô hình đọc trực tiếp. Radar tính từ bảng tin theo ngày, dùng phiên liền trước mỗi ngày đích. Dự báo tiếp theo dùng phiên đã đóng gần nhất. Tin được căn vào ngày đích chưa tham gia dự báo ngày đó.

1. Với mỗi mã và mỗi bước trong chuỗi 10 phiên, năm đặc trưng giá được chuẩn hóa theo mã và theo toàn rổ, tạo 10 giá trị. Cả hai bộ chuẩn hóa chỉ dùng Train.
2. [Nhánh tin](../src/models/multimodal_st_gat.py) nhận bốn điểm PhoBERT-ABSA, log(1 + số tin), mức bất thường của lượng tin, độ phân tán và cờ có tin trực tiếp. Ngày vắng tin vẫn có thể mang tín hiệu suy giảm từ lịch sử hoặc từ ngành.
3. Mô hình học trọng số từ 0 đến 1 cho từng đặc trưng giá. Mỗi trọng số điều chỉnh phần tín hiệu tin được cộng vào đặc trưng đó. Phép chiếu tin khởi tạo bằng 0. Khi cả tám đầu vào tin bằng 0, phần cộng thêm luôn bằng 0.
4. GRU đọc chuỗi đã kết hợp. Hai lớp GAT truyền tín hiệu qua đồ thị v2. Lớp cuối dùng cả đầu ra GRU, GAT, các mốc biến động 1, 5 và 22 phiên cùng hệ số riêng từng mã để dự báo biến động ngày. Mỗi rổ dùng một đồ thị do ST-GAT đa phương thức chọn qua [hai vòng chọn đồ thị](evaluation_protocol.md#chọn-đồ-thị-hai-vòng). Cặp có tin và không có tin dùng chung đồ thị để giữ cố định quan hệ giữa các mã.

[Chương trình so sánh](../src/evaluation/multimodal.py) dùng chung [hàm huấn luyện Radar](../src/radar/mlflow_registry.py) cho hai kiến trúc. Giữ nguyên khởi tạo nhánh giá, thứ tự batch và dropout. Dùng Adam, tốc độ học 0,003, batch 32 ngày, MSE + 0,04 × QLIKE, bỏ nhãn thiếu theo mặt nạ observed. Tối đa 60 epoch, dừng sau 10 epoch không cải thiện. Cột `epoch` ghi thời điểm chọn trọng số theo [quy ước Validation](evaluation_protocol.md). Tập Test từ 03/03 đến 31/12/2025 chỉ dùng sau khi chọn trọng số. Các giới hạn về nhãn do AI gán và dữ liệu nội mẫu trước 25/04/2024 được ghi trong [báo cáo PhoBERT](absa/README.md).

## Tái lập và kiểm tra

Dùng Python 3.11 và các thư viện trong requirements/test.txt. Lần chạy này dùng PyTorch 2.15.0 trên CPU. Các lệnh sau dùng tensor đã có và ghi lại checkpoint cùng bảng kết quả từng rổ.

```bash
STOCK_COHORT=study python -m src.evaluation.multimodal
STOCK_COHORT=preperiod python -m src.evaluation.multimodal
python -m unittest discover -s tests -p test_multimodal.py -v
```

- [Checkpoint Study](../data/tensors/multimodal_st_gat.pt) và [dự báo Study](multimodal_predictions.csv).
- [Checkpoint Preperiod](../data/preperiod/tensors/multimodal_st_gat.pt) và [dự báo Preperiod](preperiod/multimodal_predictions.csv). File dự báo này dùng được với tùy chọn `--custom-preds` của backtest.
- Kiểm thử nạp lại trọng số và scaler, dự báo lại toàn bộ Test, đối chiếu CSV và mô phỏng phiên cuối như một phiên chưa mở cửa. Thay đổi tin của riêng phiên dự báo tiếp theo phải giữ nguyên các dự báo trước đó.

## Đối chiếu trên giao diện

Xem [hướng dẫn phát lại](../data/preperiod/release/README.md) để so sánh kết quả Preperiod với dự báo của checkpoint đã lưu.
