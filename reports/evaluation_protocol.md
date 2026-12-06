# Quy ước đánh giá dự báo biến động

Trước giờ mở cửa phiên giao dịch (t), mô hình xuất một dự báo biến động Garman–Klass theo ngày cho mỗi mã trong danh sách 30 cổ phiếu. Nhãn là `y[t]` của phiên đó. Naive Random Walk, bốn baseline, mô hình đa phương thức và các biến thể ablation đều dùng quy ước này.

## Chia tập theo ngày mục tiêu

Hai tệp `data/tensors/market_tensors.pt` và `data/tensors/graph_adj_tensors_v2.pt` có cùng 1.405 ngày và cùng thứ tự 30 mã. Dùng 30 phiên đầu làm lịch sử khởi tạo. Trong 1.375 phiên còn lại, lấy phần nguyên của 70% cho Train, phần nguyên của 15% cho Validation và phần còn lại cho Test. Cách chia này khớp với [thực nghiệm chọn cấu hình đồ thị của TV2](../src/spillover_graph/grid_search_and_centrality.py).

| Tập | Ngày đầu | Ngày cuối | Lát cắt trên tensor gốc | Số phiên | Số cặp ngày–mã có nhãn dùng để fit hoặc chấm |
|---|---|---|---|---:|---:|
| Lịch sử khởi tạo | 2020-04-06 | 2020-05-21 | `[0:30]` | 30 | 0 |
| Train | 2020-05-25 | 2024-05-10 | `[30:992]` | 962 | 28.860 |
| Validation | 2024-05-13 | 2025-03-07 | `[992:1198]` | 206 | 6.180 |
| Test | 2025-03-10 | 2025-12-31 | `[1198:1405]` | 207 | 6.210 |

Các mốc ngày bao gồm cả hai đầu. Lát cắt dùng quy ước Python, loại chỉ số cuối. Toàn bộ 30 mã của cùng ngày thuộc cùng tập. Gán mẫu vào tập theo ngày của nhãn; cửa sổ đầu vào được dùng lịch sử từ tập trước. Ví dụ, dự báo ngày 2025-03-10 được dùng dữ liệu đã biết tới hết phiên 2025-03-07. Nhờ vậy, các cửa sổ 5, 10 và 22 phiên có cùng ngày chấm đầu tiên.

## Đầu vào được phép dùng

| Dữ liệu | Quy ước cho dự báo phiên `t` |
|---|---|
| Đặc trưng giá | Dùng `X_raw[t]`. Năm đặc trưng ở dòng này đã được tính từ dữ liệu đến hết phiên `t−1`. |
| Đồ thị | Dùng `A_t[t]` trong tensor đồ thị v2. Cửa sổ ước lượng kết thúc ở phiên `t−1`. |
| Cảm xúc | Với cách gom tin theo ngày hiện tại, dùng `S[t−1]` của phiên giao dịch trước. Tin được gán cho phiên `t` có thể xuất hiện sau lúc phát dự báo. |
| Lợi suất và nhãn | Với mô hình cần lịch sử lợi suất hoặc biến động, giá trị mới nhất được dùng là `log_return[t−1]` hoặc `y[t−1]`. Dùng `y[t]` làm đích huấn luyện hoặc giá trị thực khi chấm. |
| Chuẩn hóa | Mô hình cần chuẩn hóa phải fit scaler từ `X_raw[30:992]`, rồi dùng cùng tham số cho Validation và Test. Trường `X` đóng gói sẵn dùng mốc fit khác. |

Các quy ước thời gian dựa trên [mã tạo đặc trưng giá](../src/spillover_graph/build_market_features.py), [cửa sổ ước lượng đồ thị](../src/spillover_graph/graph_refinement.py) và [quy tắc căn ngày tin tức](../src/data_collection/align_and_eda.py).

## Chấm điểm và chọn mô hình

Tính riêng RMSE, MAE và QLIKE cho từng tập, gộp tất cả cặp ngày–mã với trọng số bằng nhau. Cả ba chỉ số càng thấp càng tốt. Giữ các phiên có biến động bằng 0. Để khớp với hàm `compute_volatility_metrics`, đặt `eps = 1e-6` và tính trên từng cặp như sau.

- Gọi `y` là biến động thực tế và `p = max(dự báo, eps)`. Tính `RMSE = sqrt(mean((y − p)²))` và `MAE = mean(|y − p|)` trên biến động ngày.
- Với QLIKE, lấy tỷ số phương sai `r = (max(y, eps) / p)²`, sau đó tính `mean(r − ln(r) − 1)`.

Fit mô hình trên Train. Chọn siêu tham số và checkpoint có **QLIKE Validation thấp nhất**. Nếu QLIKE bằng nhau ở độ chính xác đầy đủ, ưu tiên RMSE Validation thấp hơn. Khóa cấu hình, scaler và trọng số trước khi chấm Test.

Mỗi mô hình phải có đúng một dự báo hữu hạn cho từng cặp ngày–mã trong tập tương ứng. Kiểm tra khóa ngày–mã, nhãn và dự báo trước khi tính điểm. Nếu thiếu cặp, trùng cặp hoặc có NaN/Inf, sửa lần chạy trước khi ghi kết quả vào bảng so sánh.
