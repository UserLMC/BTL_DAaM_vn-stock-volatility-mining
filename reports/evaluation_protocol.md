# Quy ước đánh giá dự báo biến động

> Phạm vi của tài liệu này là pipeline 2020–2025. Giao thức PhoBERT Final, ST-GAT và danh mục được mô tả trong [hướng dẫn tái lập](../docs/reproduction.md).

Trước giờ mở cửa phiên giao dịch (t), mô hình xuất một dự báo biến động Garman–Klass theo ngày cho mỗi mã trong danh sách 30 cổ phiếu. Nhãn là `y[t]` của phiên đó. Naive Random Walk, bốn baseline, mô hình đa phương thức và các biến thể ablation đều dùng quy ước này.

## Chia tập theo ngày mục tiêu

Mỗi rổ có một bộ tensor giá và đồ thị riêng. Rổ khảo sát nằm trong `data/tensors`. Rổ chọn theo thanh khoản 2019 dùng cho backtest nằm trong `data/preperiod/tensors`. Thứ tự mã lấy từ `tickers` trong từng bộ. Hai rổ có cùng lịch, khác 5 mã.

Sau khi bỏ phiên đầu để tính lợi suất, bỏ thêm `graph.window` phiên cho đặc trưng. Dùng `graph.warmup` phiên tiếp theo để khởi tạo. Trên phần còn lại, lấy phần nguyên của 70% cho Train, phần nguyên của 15% cho Validation và phần còn lại cho Test. Các tham số nằm trong [pipeline.toml](../pipeline.toml). Hàm [split_by_date](../src/evaluation/protocol.py) tính lại lát cắt cho mọi mô hình. Lấy ngày chạy thực tế từ [bản tổng hợp khảo sát](../data/processed/run_summary.json) hoặc [bản tổng hợp backtest](../data/preperiod/processed/run_summary.json).

Với lịch 1.499 phiên, mỗi tensor có 1.438 ngày mục tiêu.

| Tập | Ngày đầu | Ngày cuối | Lát cắt Python | Số phiên | Nhãn dùng để fit hoặc chấm |
|---|---|---|---|---:|---:|
| Khởi tạo | 2020-04-06 | 2020-05-19 | `[0:30]` | 30 | 0 |
| Train | 2020-05-20 | 2024-04-24 | `[30:1015]` | 985 | 29.538 |
| Validation | 2024-04-25 | 2025-02-28 | `[1015:1226]` | 211 | 6.330 |
| Test | 2025-03-03 | 2025-12-31 | `[1226:1438]` | 212 | 6.360 |

Mọi mã của cùng ngày nằm trong cùng tập. Cửa sổ đầu vào có thể dùng lịch sử từ tập trước. Dự báo ngày 03/03/2025 dùng dữ liệu đến hết ngày 28/02/2025. Mặt nạ `observed` loại 12 nhãn chuyển sàn khi fit. Các phiên này vẫn nằm trên trục thời gian với giá mang sang, khối lượng và biến động bằng 0 để duy trì lịch sử liên tục cho đặc trưng và đồ thị. Phiên giao dịch trở lại có cờ `is_resumption`. Quy trình dừng nếu có giá điền ở Validation hoặc Test.

## Đầu vào được phép dùng

| Dữ liệu | Quy ước cho dự báo phiên `t` |
|---|---|
| Đặc trưng giá | Dùng `X_raw[t]`. Năm đặc trưng ở dòng này đã được tính từ dữ liệu đến hết phiên `t−1`. |
| Đồ thị | Dùng `A_t[t]` trong tensor đồ thị v2. Cửa sổ ước lượng kết thúc ở phiên `t−1`. |
| Cảm xúc | Với cách gom tin theo ngày hiện tại, dùng `S[t−1]` của phiên giao dịch trước. Tin được gán cho phiên `t` có thể xuất hiện sau lúc phát dự báo. |
| Lợi suất và nhãn | Với mô hình cần lịch sử lợi suất hoặc biến động, giá trị mới nhất được dùng là `log_return[t−1]` hoặc `y[t−1]`. Dùng `y[t]` làm đích huấn luyện hoặc giá trị thực khi chấm. |
| Chuẩn hóa | Fit scaler từ `X_raw[train]` rồi giữ nguyên cho Validation và Test. Tensor lưu hai mốc ở `scaler_train_slice`. |

Các quy ước thời gian dựa trên [mã tạo đặc trưng giá](../src/spillover_graph/build_market_features.py), [cửa sổ ước lượng đồ thị](../src/spillover_graph/graph_refinement.py) và [quy tắc căn ngày tin tức](../src/data_collection/align_and_eda.py).

## Chọn đồ thị hai vòng

[Quy trình chọn đồ thị](../src/spillover_graph/walk_forward.py) chạy riêng trên từng rổ. Mỗi cấu hình dùng ST-GAT với đủ tám kênh tin. Thay đổi cửa sổ VAR và tương quan W ∈ {30, 60}, số cạnh động tối đa mỗi hàng k ∈ {3, 5}, chân trời FEVD H ∈ {1, 5} và tỷ trọng đồ thị tĩnh γ ∈ {0, 0,5, 1}. Lưới có 16 cấu hình động hoặc trộn và một đối chứng ICB thuần. Với γ = 1, W = 60, k = 3 và H = 5 chỉ dùng để dựng các thống kê phụ. Lọc Top-k trước khi trộn, nên tổng số láng giềng sau trộn có thể lớn hơn k.

Giữ nguyên 30 phiên khởi tạo dù lưới W thay đổi. Chia 211 phiên Validation theo thứ tự thời gian. Mỗi lượt khởi tạo lại mạng và ước lượng bộ chuẩn hóa trên phần huấn luyện mở rộng. Dành 105 phiên trước đoạn chấm cho việc chọn epoch. Giữ trọng số cố định trong đoạn chấm và cập nhật đồ thị, đặc trưng đến hết phiên trước. Tập Test từ 03/03/2025 không tham gia hai vòng.

| Lượt | Huấn luyện từ 20/05/2020 đến | Chọn epoch | Chấm để xếp hạng | Số phiên chấm |
|---|---|---|---|---:|
| 1 | 20/11/2023 | 21/11/2023 – 24/04/2024 | 25/04 – 26/09/2024 | 106 |
| 2 | 25/04/2024 | 26/04 – 26/09/2024 | 27/09/2024 – 28/02/2025 | 105 |

1. **Sàng lọc.** Chạy seed 42 cho 17 cấu hình trên hai đoạn (34 lượt). Xếp theo trung bình QLIKE rồi trung bình RMSE, mỗi đoạn có trọng số bằng nhau. Giữ ba cấu hình đầu.
2. **Xác nhận.** Với từng cấu hình được giữ, chạy thêm seed 123 và 2026 trên cả hai đoạn (12 lượt). Xếp hạng lại trong ba cấu hình bằng trung bình sáu lượt, gồm hai lượt seed 42 đã chạy. Nếu hòa cả QLIKE và RMSE, ưu tiên lần lượt W, k, H, γ nhỏ hơn ở cả hai vòng.

Mỗi rổ có 46 lượt. Trong bảng kết quả, `screen_rank` và `screen_qlike` so sánh cả 17 cấu hình. Chỉ ba dòng `finalist` có hạng cuối `rank` và `n_runs = 6`. Các dòng còn lại chỉ có điểm của hai lượt sàng lọc. Không xếp lẫn điểm của hai nhóm. Việc dùng một seed ở vòng đầu có thể bỏ sót cấu hình tốt. Hai vòng dùng chung ngày Validation nên đây là một quy trình chọn tham số, không phải hai phép đánh giá độc lập.

Với H = 1, vòng lặp [Generalized FEVD](../src/spillover_graph/build_spillover_graph.py) chỉ dùng ma trận phản ứng tại bước 0 (ma trận đơn vị). Khi đó, trước khi chuẩn hóa hàng, phần tử giữa hai ngành là bình phương tương quan phần dư VAR. Chuẩn hóa hàng và lọc Top-k có thể tạo trọng số hai chiều khác nhau. H = 1 phản ánh đồng biến tức thời sau khi loại phần dự báo từ quá khứ. Các bước phản ứng trễ bắt đầu đóng góp từ H = 2.

Xem nhật ký [Study](../data/processed/graph_walk_forward.csv) và [Preperiod](../data/preperiod/processed/graph_walk_forward.csv). Sau khi chọn đồ thị, huấn luyện lại cặp ST-GAT có và không có tin với seed 42 trên 985 phiên Train, chọn epoch trên toàn bộ 211 phiên Validation và chấm trên 212 phiên Test. QLIKE Validation của cặp này và QLIKE walk-forward dùng các giai đoạn huấn luyện khác nhau.

## Chấm điểm và chọn mô hình

Khi xếp hạng, dùng cùng `cohort`, `split`, ngày đầu, ngày cuối và tập khóa ngày–mã.
Hai rổ đều có 6.360 quan sát Test. Bảng baseline cho backtest là
[`reports/preperiod/baseline_metrics.csv`](preperiod/baseline_metrics.csv).
Các cột `test_vol_qlike` và `test_vol_rmse` trong bảng backtest chấm dự báo
biến động. Các cột Sharpe và MDD đo hiệu quả danh mục. Backtest dùng cùng bốn
baseline giá với bảng dự báo, gồm HAR-RV, GARCH, XGBoost và GRU.

Tính riêng RMSE, MAE và QLIKE cho từng tập, gộp tất cả cặp ngày–mã với trọng số bằng nhau. Cả ba chỉ số càng thấp càng tốt. Giữ các phiên có biến động bằng 0. Đặt `eps = 1e-6` và tính trên từng cặp như sau.

- Gọi `y` là biến động thực tế và `p = max(dự báo, eps)`. Tính `RMSE = sqrt(mean((y − p)²))` và `MAE = mean(|y − p|)` trên biến động ngày.
- Với QLIKE, lấy tỷ số phương sai `r = (max(y, eps) / p)²`, sau đó tính `mean(r − ln(r) − 1)`.

Fit mô hình trên Train. Chọn siêu tham số và checkpoint có **QLIKE Validation thấp nhất**. Nếu QLIKE bằng nhau ở độ chính xác đầy đủ, ưu tiên RMSE Validation thấp hơn. Khóa cấu hình, scaler và trọng số trước khi chấm Test.

Mỗi mô hình phải có đúng một dự báo hữu hạn cho từng cặp ngày–mã trong tập tương ứng. Kiểm tra khóa ngày–mã, nhãn và dự báo trước khi tính điểm. Nếu thiếu cặp, trùng cặp hoặc có NaN/Inf, sửa lần chạy trước khi ghi kết quả vào bảng so sánh.

## Dữ liệu cảm xúc

Chạy `python -m src.evaluation.sentiment_contract` để dựng thử hai rổ trong bộ nhớ bằng bộ chấm từ khóa. Hàm `build_sentiment` dùng cùng giao diện `build_daily_panel` với Radar. Mỗi dòng đầu ra ứng với **ngày dự báo**. Ví dụ, dự báo 03/03/2025 dùng điểm tin của 28/02/2025. Căn trễ một lần khi tạo tensor, kể cả ngày đầu tiên. Mô hình đọc trực tiếp dòng ngày dự báo.

Khi xuất `sentiment_tensors_v2.pt` trong thư mục tensor từng rổ, kiểm tra bằng `validate_sentiment`. Các trường trong từ điển gồm

| Trường | Kiểu và ý nghĩa |
|---|---|
| `cohort`, `provider` | Tên rổ và bộ chấm điểm |
| `dates`, `tickers` | Danh sách chuỗi theo đúng thứ tự trong `market_tensors.pt` |
| `source_dates` | Phiên giao dịch ngay trước mỗi ngày mục tiêu, định dạng YYYY-MM-DD |
| `aspect_names` | EARNINGS, MACRO_POLICY, CORP_GOV, MARKET_SECTOR theo thứ tự |
| `sentiment` | float32 [T, N, 4], hiện là [1438, 30, 4] |
| `news_count`, `news_shock`, `dispersion` | float32 [T, N], số tin trực tiếp, mức bất thường và độ phân tán |
| `has_news` | bool [T, N], đúng khi có ít nhất một tin trực tiếp. Điểm suy từ ngành hoặc quá khứ vẫn có thể khác 0 khi cờ này tắt |

### Bổ sung tin cho Preperiod

Preperiod dùng `data/preperiod/processed/news_aligned.parquet` với 25 mã chung và lịch sử CafeF của HAX, HT1, ITD, MBS, NLG. Xem [báo cáo ABSA](absa/README.md). CI chạy `python -m src.evaluation.sentiment_contract --require-full-coverage` để kiểm tra dữ liệu và số tin theo từng cặp ngày–mã trong cả hai tensor PhoBERT. Những ngày vắng tin giữ `has_news=False`.

## Mốc so sánh sau khi chọn đồ thị

QLIKE làm tròn sáu chữ số. Mỗi rổ có 6.330 dự báo Validation và 6.360 dự báo Test. Các bảng [Study](baseline_metrics.csv), [Preperiod](preperiod/baseline_metrics.csv) và [ST-GAT](multimodal.md) dùng chung ngày và tập khóa. Cả hai rổ chọn HAR-RV trong nhóm bốn baseline giá theo Validation.

| Mô hình | Study Validation | Study Test | Preperiod Validation | Preperiod Test |
|---|---:|---:|---:|---:|
| HAR-RV | 0,415613 | 0,563058 | 0,434779 | 0,599630 |
| GARCH(1,1) | 0,565646 | 0,577855 | 0,564256 | 0,605030 |
| XGBoost | 0,418278 | 0,563133 | 0,438057 | 0,596747 |
| GRU | 0,524721 | 0,654265 | 0,551558 | 0,684835 |
| ST-GAT (giá + đồ thị) | 0,396864 | 0,531801 | 0,416700 | 0,561505 |
| ST-GAT (giá + đồ thị + PhoBERT) | 0,397306 | 0,532129 | 0,416876 | 0,561178 |
