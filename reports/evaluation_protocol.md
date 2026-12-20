# Quy ước đánh giá dự báo biến động

Trước giờ mở cửa phiên giao dịch (t), mô hình xuất một dự báo biến động Garman–Klass theo ngày cho mỗi mã trong danh sách 30 cổ phiếu. Nhãn là `y[t]` của phiên đó. Naive Random Walk, bốn baseline, mô hình đa phương thức và các biến thể ablation đều dùng quy ước này.

## Chia tập theo ngày mục tiêu

Mỗi rổ có một bộ tensor giá và đồ thị riêng. Rổ khảo sát nằm trong `data/tensors`. Rổ chọn theo thanh khoản 2019 dùng cho backtest nằm trong `data/preperiod/tensors`. Thứ tự mã lấy từ `tickers` trong từng bộ. Hai rổ có cùng lịch, khác 5 mã.

Sau khi bỏ phiên đầu để tính lợi suất, bỏ thêm `graph.window` phiên cho đặc trưng. Dùng `max(graph.windows) − graph.window` phiên tiếp theo để khởi tạo. Trên phần còn lại, lấy phần nguyên của 70% cho Train, phần nguyên của 15% cho Validation và phần còn lại cho Test. Các tham số nằm trong [pipeline.toml](../pipeline.toml). Hàm [split_by_date](../src/evaluation/protocol.py) tính lại lát cắt cho mọi mô hình. Lấy ngày chạy thực tế từ [bản tổng hợp khảo sát](../data/processed/run_summary.json) hoặc [bản tổng hợp backtest](../data/preperiod/processed/run_summary.json).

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

## Chấm điểm và chọn mô hình

Khi xếp hạng, dùng cùng `cohort`, `split`, ngày đầu, ngày cuối và tập khóa ngày–mã.
Hai rổ đều có 6.360 quan sát Test. Bảng baseline cho backtest là
[`reports/preperiod/baseline_metrics.csv`](preperiod/baseline_metrics.csv).
Các cột `test_vol_qlike` và `test_vol_rmse` trong bảng backtest chấm dự báo
biến động. Các cột Sharpe và MDD đo hiệu quả danh mục. Backtest dùng cùng bốn
baseline giá với bảng dự báo, gồm HAR-RV, GARCH, XGBoost và GRU.

Khi tích hợp cảm xúc, đối chiếu cả danh sách mã theo đúng thứ tự và ngày trong tensor.
Tin đã căn phiên hiện thuộc rổ Study. Rổ Preperiod có thêm HAX, HT1, ITD, MBS và NLG
so với Study. TV1 và TV3 cần thống nhất nguồn đặc trưng cảm xúc cho năm mã này
trước khi xuất dự báo Full Model cho backtest Preperiod.

Tính riêng RMSE, MAE và QLIKE cho từng tập, gộp tất cả cặp ngày–mã với trọng số bằng nhau. Cả ba chỉ số càng thấp càng tốt. Giữ các phiên có biến động bằng 0. Để khớp với hàm `compute_volatility_metrics`, đặt `eps = 1e-6` và tính trên từng cặp như sau.

- Gọi `y` là biến động thực tế và `p = max(dự báo, eps)`. Tính `RMSE = sqrt(mean((y − p)²))` và `MAE = mean(|y − p|)` trên biến động ngày.
- Với QLIKE, lấy tỷ số phương sai `r = (max(y, eps) / p)²`, sau đó tính `mean(r − ln(r) − 1)`.

Fit mô hình trên Train. Chọn siêu tham số và checkpoint có **QLIKE Validation thấp nhất**. Nếu QLIKE bằng nhau ở độ chính xác đầy đủ, ưu tiên RMSE Validation thấp hơn. Khóa cấu hình, scaler và trọng số trước khi chấm Test.

Mỗi mô hình phải có đúng một dự báo hữu hạn cho từng cặp ngày–mã trong tập tương ứng. Kiểm tra khóa ngày–mã, nhãn và dự báo trước khi tính điểm. Nếu thiếu cặp, trùng cặp hoặc có NaN/Inf, sửa lần chạy trước khi ghi kết quả vào bảng so sánh.
