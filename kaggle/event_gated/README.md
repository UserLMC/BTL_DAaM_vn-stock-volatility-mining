# VieVolatility · D4–D5 · Event-Gated U-P Ensemble

## Chạy trên Kaggle

1. Tạo Dataset **Private** với tệp `dist/VieVolatility-Event-Gated-Inputs.zip`. Đổi tên Dataset tùy ý. Giữ nguyên tệp và cấu trúc bên trong. ZIP đã có các checkpoint, dữ liệu và tham chiếu. Không cần thêm Results hoặc Resume cũ.
2. Import [Evaluate-Event-Gated-Ensemble.ipynb](../Evaluate-Event-Gated-Ensemble.ipynb). Chọn **Add Input**, gắn Dataset vừa tạo, bật Internet và chọn **GPU T4 ×2**. Khi thiếu GPU, một GPU CUDA từ 14 GiB cũng chạy được cùng quy trình tuần tự.
3. **Save & Run All**. Notebook tải backbone PhoBERT theo phiên bản và mã băm cố định. Dữ liệu lịch sử trong ZIP không đổi theo ngày bấm chạy. Không tải lại tin, OCR, train, chọn epoch hay chỉnh nhiệt độ.
4. Tải **VieVolatility-Event-Gated-Results.zip**. Đọc `coverage.csv`, `comparison.csv`, `paired.csv` và `sensitivity.csv`. Nếu đối chiếu thất bại, kiểm tra log trước khi dùng bất kỳ dự báo nào.

## D4 · Khóa mô hình

Dùng ba checkpoint PhoBERT U 42, 123, 2026. Mỗi tiêu đề có tiền tố mã, qua cùng quy trình tách từ và giới hạn 96 token như vòng trước. Giữ nhiệt độ hiện diện lần lượt 2,5, 2 và 2. Lấy trung bình xác suất cho từng khía cạnh qua ba checkpoint rồi lấy trung bình các tin theo phiên và mã. U-P dùng log(1 + số tin) và tám xác suất. Không suy diễn hướng giá.

Mỗi rổ có 15 checkpoint ST-GAT, gồm ba nhánh với năm seed 42, 123, 2026, 2027 và 3407. Dùng đúng thứ tự mã, đồ thị ngành tĩnh, chuẩn hóa giá, RMS tin và thang mục tiêu đã lưu. Giữ epoch 25 ở Study và 16 ở Preperiod. Gộp trung bình năm **dự báo** trước khi tính điểm. Hai rổ chia sẻ 25 mã. Ưu tiên Preperiod và dùng Study để kiểm tra độ nhạy.

| Phương án | Khi mã có tin mới tại phiên nguồn | Khi không có |
|---|---|---|
| M0 | Giá và đồ thị | M0 |
| M1 | M0 thêm số tin | M1 |
| U-P | Số tin và xác suất khía cạnh | U-P |
| Gate-M1 | M1 | M0 |
| Gate-U-P | U-P | M0 |

Quyết định theo từng mã trước phiên mục tiêu. Mã khác có tin không kích hoạt cổng cho mã hiện tại. Đầu vào dài mười phiên. Chỉ dòng mới nhất quyết định mở cổng. Các nhánh vẫn chạy trên toàn đồ thị. Xem [kết quả 2025 đã đối chiếu bằng dự báo lưu sẵn](../../reports/event_gated/historical_2025.csv). Quy tắc được đề xuất sau khi xem năm 2025 nên điểm ở đây chỉ dùng để tái lập.

Trên Kaggle, hai GPU đối chiếu lại 30 checkpoint với toàn bộ 212 phiên Test cũ rồi chia đôi tiêu đề, dùng lại 10 lớp đầu đã đóng băng. So khớp xác suất U với 128 tiêu đề đã lưu trước khi chấm kỳ mới. Sai lệch trung bình phải dưới 0,002 và sai lệch lớn nhất dưới 0,03. Sai số dự báo cũ phải nằm trong dung sai tuyệt đối 0,000002 cộng 0,02% giá trị tham chiếu. Dừng khi sai trọng số, lịch hoặc mã băm.

## D5 · Dữ liệu mới

Đã đóng băng [thiết kế](protocol.json) trước khi tính điểm mới. Nguồn là các bảng OHLCV ngày của DNSE, lịch VNINDEX và danh sách tiêu đề CafeF. `sources.csv` trong gói ghi URL, thời điểm tải và SHA-256 của từng phản hồi. Đọc 35 mã từ hai rổ gốc. Giá được lấy thống nhất từ tháng 10/2025 để tạo đặc trưng trễ mà không nối chuỗi từ hai nhà cung cấp. Đợt huấn luyện cũ chủ yếu dùng Vietcap nên vẫn có rủi ro khác biệt về điều chỉnh giá.

- 243 phiên đầu năm 2026 đến 25/12. Dành 10 phiên cho lịch sử tin, chấm 233 phiên từ 19/01. Đã kiểm tra không có URL trùng với 6.042 tin cũ sau khi bỏ phần truy vấn.
- Đọc 3.865 dòng tiêu đề, loại 8 tiêu đề trùng mã và phiên, 17 dòng ngoài lịch dự báo, còn 3.840 sự kiện có thể dùng trong chuỗi. Không tải PDF mới nên không thể gộp trùng theo mã băm PDF như vòng trước. Dùng tiêu đề theo đúng nhánh U-P.
- Giờ Việt Nam. Tin sau 14:45 hoặc vào ngày nghỉ được gán cho phiên kế tiếp. Từ phiên gán tin, lùi thêm một phiên trước khi dự báo. Đặc trưng giá tại phiên t chỉ dùng dữ liệu đến t−1.
- Giữ lịch VNINDEX. Với phiên thiếu OHLCV, chỉ mang giá đóng cửa trước đó sang và đặt khối lượng bằng 0 để duy trì lịch sử. Loại ô thiếu khỏi mọi phép chấm điểm. [Danh sách thiếu](../../reports/event_gated/missing.csv) gồm cả một phiên năm 2025 chỉ thuộc lịch sử. Một số ô ITD có thể khác theo nguồn. Không ghép giá từ hai nguồn. [Bảng độ phủ](../../reports/event_gated/coverage.csv) có 6.986 cặp ngày–mã hợp lệ ở Study và 6.983 ở Preperiod.

**Đây là kiểm chứng hồi cứu trên giai đoạn mới.** Dữ liệu được tải ngày 28/12/2026, sau kỳ chấm. 2.287 tiêu đề có giờ 00:00, không có bằng chứng về phiên bản ban đầu hoặc thời điểm chỉnh sửa. Giá cũng có thể được nhà cung cấp điều chỉnh hồi tố. Bước kiểm tra dùng thêm thời điểm nhận thực tế cho thấy không tin nào đủ điều kiện gọi là đã quan sát trực tiếp trong giai đoạn này. Không dùng kết quả để tuyên bố đã kiểm chứng giao dịch trực tiếp. Chưa bật Radar hoặc đặt lịch thu thập. Phần xác nhận tương lai cần ghi tin ngay khi nhận, lưu dự báo trước mở cửa và chấm 126 phiên liên tục theo kế hoạch.

## Đọc kết quả

Chỉ số chính là QLIKE trên phương sai với sàn biến động 0,000001. RMSE và MAE là chỉ số bổ sung. So sánh Gate-U-P với M0 để đo lợi ích tổng thể và với Gate-M1 để tách lợi ích bổ sung của xác suất chủ đề. Lấy mẫu theo khối vòng 10 phiên, 5.000 lần và giữ nguyên tập mã có giá trong phiên. Khoảng 95% theo từng cặp. Hiệu chỉnh Holm trên cả bốn phép thử. Delta âm có lợi cho Gate-U-P. Không chọn lại quy tắc bằng điểm năm 2026.

`members.npz` lưu dự báo theo nhánh, seed, phiên, mã. `predictions.parquet` lưu năm dự báo tổ hợp, nhãn quan sát, phiên nguồn và số sự kiện. `timing.csv`, `event_probabilities.parquet` và `title_replay.json` dùng để kiểm tra đường đi của tin. Đây là dữ liệu nghiên cứu riêng tư.

## Tái lập gói

Từ gốc repo, `python3 kaggle/event_gated/build.py` nhúng mã vào Notebook từ gói có sẵn. `python3 kaggle/event_gated/test_package.py --report` kiểm tra ngoại tuyến với Results ST-GAT Final cũ trong Downloads. Bài kiểm tra chỉ dùng dự báo đã lưu của 2025 và dữ liệu mô phỏng khi thử quy trình chấm 2026.

`collect.py` và `snapshot.py` dành cho việc tái tạo ảnh chụp nguồn, lưu riêng tại `dist/vie-d5-snapshot/`. Bỏ qua bước này khi đã có `VieVolatility-Event-Gated-Inputs.zip`. `pack.py` chọn checkpoint từ Results cũ và ST-GAT Final Inputs trong dist. Việc tải mới có thể thay đổi nội dung, do đó cần lưu ZIP gốc riêng và dựng lại Notebook khi thay gói.
