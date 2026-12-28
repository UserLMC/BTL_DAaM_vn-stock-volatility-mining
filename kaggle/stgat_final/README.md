# VieVolatility · PhoBERT U/W và ST-GAT Final

## Chạy trên Kaggle

1. Tạo một **Dataset Private** với duy nhất `dist/VieVolatility-ST-GAT-Final-Inputs.zip`. Có thể đổi tên Dataset. Giữ nguyên các tệp bên trong. Gói chứa văn bản, URL và trọng số, cần giữ riêng tư.
2. Import `Train-ST-GAT-Final.ipynb`, gắn Dataset qua Add Input, chọn **GPU T4 ×2** và **Internet On**. Chọn **Save & Run All**. Notebook tải backbone cố định và kiểm tra SHA-256. Không chạy lại OCR, gán nhãn hay huấn luyện PhoBERT.
3. Tải **VieVolatility-ST-GAT-Final-Results.zip**. Có thể giữ thêm **VieVolatility-ST-GAT-Final-Resume.zip** để chạy nối. Nếu phiên dừng và còn ZIP Resume, gắn thêm nó làm Dataset Private cạnh Inputs rồi chạy lại Notebook. Resume ghi sau bước đối chiếu và sau mỗi cửa sổ Validation hoàn tất. Lượt đang dở và bước huấn luyện cuối sẽ được chạy lại. Phiên Kaggle bị hủy có thể không giữ lại Output.

## Sáu cấu hình chính

| Mã | Đầu vào ngoài lịch sử giá và đồ thị ngành |
|---|---|
| M0 | Không thêm tin |
| M1 | Log tự nhiên của 1 cộng số sự kiện theo mã và phiên |
| C | M1 cùng xác suất hiện diện và điểm cảm xúc mềm của PhoBERT C cho 8 khía cạnh |
| U-P | M1 cùng xác suất hiện diện của U cho 8 khía cạnh |
| U-S | U-P cộng hướng và cường độ cho EARNINGS và BUSINESS_OUTLOOK |
| W-S | Cùng đặc trưng với U-S, thay U bằng W có trọng số lớp |

So sánh chính dùng tiêu đề lịch sử. Ba lượt đối chiếu U-P, U-S, W-S với ngữ cảnh chạy riêng, dùng chung M0, M1 và C. Không đưa 3 lượt này vào chọn cấu hình chính. Ngữ cảnh gồm tiêu đề và các đoạn sẵn có từ bài, PDF hoặc OCR. Một số tài liệu chỉ được trích xuất một phần. So sánh ngữ cảnh cũng thay tập hiệu chỉnh xác suất nên không thể quy mọi thay đổi cho văn bản.

## D1 · Suy luận và hiệu chỉnh

- Gói có 6.042 bài sau ngày khóa Validation NLP và 250 bài Validation. Không chứa nhãn Test hay nhãn Train. C đã huấn luyện từ trước. U và W mỗi loại có ba checkpoint 42, 123, 2026. Hai GPU chia đôi mã bài, mỗi GPU dùng lại đầu ra FP16 của 10 lớp đầu. Mỗi cửa sổ tối đa 224 token. Gộp trung bình logits trên các cửa sổ hợp lệ.
- Đối chiếu C với dự đoán trên 121 tiêu đề và U/W với 1.100 bài ở cả hai chế độ. Dừng trước huấn luyện nếu khớp nhãn dưới 99,5% hoặc sai khác tuyệt đối trung bình xác suất hiện diện U/W vượt 0,002. Đây là kiểm tra tái lập dự đoán, không phải độ chính xác mô hình.
- Ước lượng nhiệt độ riêng cho hiện diện và cảm xúc theo từng checkpoint bằng log-loss trên Validation NLP. Tiêu đề dùng 121 nhãn lịch sử. Ngữ cảnh dùng 250 bài có nhãn AI, bỏ ô Uncertain. Cả hai chưa phải bộ chuẩn được người đọc xác nhận. Brier và log-loss đo ngay trên tập hiệu chỉnh.
- Lấy trung bình theo seed của xác suất chung p × q, trong đó p là xác suất có đề cập và q là phân phối năm mức khi có đề cập. Tổng xác suất chung cho biết mức hiện diện. Hướng dùng trọng số −1, −0,5, 0, 0,5, 1. Cường độ lấy trị tuyệt đối các trọng số.

## D2 · Căn thời gian và chuẩn hóa

- Mốc sử dụng sớm nhất là 25/04/2024. Tiêu đề và ngày đăng khớp với bản tin lịch sử trong từng rổ. Lấy ngày muộn nhất giữa ngày đăng, ngày giao dịch gắn sẵn và ngày sửa nếu có. Quy về phiên giao dịch đầu tiên từ ngày đó rồi dùng cho dự báo từ phiên kế tiếp. Có 81 tin sửa muộn và 357 tin thiếu ngày sửa. Không có bản lưu theo từng thời điểm để xác nhận mọi phiên bản. Cả hai kết quả đều mang tính hồi cứu.
- Mỗi mã chỉ đếm một lần với tiêu đề trùng trong phiên. Bỏ sự kiện nếu tất cả mã băm PDF của nó đã gặp ở mã cổ phiếu đó. Không khẳng định khử hết các bài viết lại. Study dùng 5.349/5.430, Preperiod dùng 5.126/5.206. Hai rổ có mã chung, không cộng số bài của hai rổ.
- Cùng không gian 58 kênh. Kênh 0 đếm tin, 1–8 hướng, 9–16 hiện diện, 17–24 cường độ. Kênh ngoài cấu hình bằng 0. Gộp trung bình sự kiện trong phiên. Chia từng kênh cho căn trung bình bình phương ở những mã và phiên có tin trong Train. Không trừ trung bình tin để giữ đúng số 0 khi thiếu tin. Giá dùng trung bình và độ lệch chuẩn riêng theo mã và toàn rổ, ước lượng lại trên Train từng cửa sổ.

## D3 · Thực nghiệm và đọc kết quả

- Study và Preperiod mỗi rổ 30 mã, chạy mỗi GPU một rổ. Đồ thị ngành tĩnh, chuỗi 10 phiên, batch 32. Ba cửa sổ Validation lần lượt tháng 9–10/2024, 11–12/2024 và 1–2/2025. Mỗi nhánh có 40 epoch và năm seed 42, 123, 2026, 2027, 3407. Tất cả dùng chung epoch tốt nhất của M0 trong rổ. So sánh chính gồm 180 lượt Validation và 60 lượt huấn luyện cuối. Đối chiếu ngữ cảnh thêm 90 và 30 lượt.
- Chọn theo QLIKE trung bình trên Validation, hòa thì xét RMSE. Khóa trước khi huấn luyện lại đến hết tháng 2/2025 và chấm 212 phiên tháng 3–12/2025. Giai đoạn này đã dùng ở vòng nghiên cứu trước. Cần dữ liệu mới để xác nhận ngoài mẫu. Không suy ra lợi nhuận từ QLIKE.
- Đọc `comparison.csv` trước. Cột selected đánh dấu lựa chọn trên Validation. QLIKE, RMSE, MAE thấp hơn tốt hơn. Delta âm là giảm QLIKE so với đối chứng. `context_sensitivity.csv` đối chiếu ngữ cảnh. `locked.json` lưu lựa chọn từng rổ. `independent_epochs.csv` chỉ tham khảo trên Validation.
- `paired_test.csv` dùng bootstrap vòng theo khối 10 phiên, 5.000 lần, khoảng 95% từng cặp và p hiệu chỉnh Holm chung hai rổ. So U-P với M1, U-S với U-P, W-S với U-S và ứng viên NLP tốt nhất Validation với M0, M1. Gộp phép thử trùng. `leave_one_seed_out.csv` đo độ nhạy khi bỏ từng seed. Bootstrap theo phiên không đo hết bất định do huấn luyện.
- Mỗi rổ có lịch sử, dự báo theo ngày và mã, trọng số cùng hệ số chuẩn hóa, `daily.npz`, `train_rms.npz`, `events.csv`. Các tệp `raw_*.npz`, `joint.npz`, `replay.csv`, `calibration.csv`, `signals.parquet` cho phép kiểm tra suy luận, nguồn, xác suất và hiệu chỉnh. Đối chiếu bằng id, không dựa vào thứ tự dòng.

## Đóng gói lại từ gốc repo

Cần các ZIP Research-Inputs, PhoBERT-Final-Inputs và PhoBERT-Final-Dataset trong dist, cùng ZIP kết quả PhoBERT đã tải. Chỉ dùng các lệnh dưới khi cần dựng lại gói. Bản kiểm tra dùng dữ liệu bảng và kết quả mô phỏng, không nạp mô hình hoặc train.

```bash
python3 kaggle/stgat_final/pack.py ~/Downloads/VieVolatility-PhoBERT-Final-Results.zip
python3 kaggle/stgat_final/build.py
python3 kaggle/stgat_final/test_package.py
```
