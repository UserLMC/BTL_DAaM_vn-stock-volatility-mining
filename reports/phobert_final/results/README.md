# VieVolatility · PhoBERT Final và phương án thử với ST-GAT

**Giữ `context_uniform` là cấu hình chính theo quy tắc đã khóa. Mang thêm `context_weighted` vào một thí nghiệm đối chứng. Giữ M0 làm mốc dự báo biến động.** Các kết quả sau khi tích hợp nằm trong [báo cáo ST-GAT](../../stgat_final/README.md) và [tổng kết](../../final/README.md).

[Mở bảng tương tác theo tập đánh giá, chỉ số và seed](PhoBERT-Final.html)

## 1. Mức độ tin cậy của lần chạy

Đã đối chiếu mã băm manifest với Dataset đã rà soát, bảng trọng số, mã đánh giá, 9 lịch sử huấn luyện, 9 tệp dự đoán và 9 checkpoint có mã băm khác nhau. Mỗi lượt lưu 1.100 ID duy nhất, đúng 250 Validation và 850 Test. Kiểm tra 45 epoch và 315 cặp epoch–ngưỡng. Tính lại 243 ma trận nhầm lẫn tổng hợp của Test, các điểm theo seed và bảng so sánh đều khớp. Không nạp trọng số, không chạy lại suy luận hoặc huấn luyện. Kết quả này xác nhận tính nhất quán của các đầu ra, chưa kiểm tra việc tái tạo dự đoán từ best.pt.

Train có 6.061 bài có ít nhất một nhãn được dùng và 31.759 ô hợp lệ trên tám khía cạnh. Tiêu đề T dùng trọng số. Ngữ cảnh U dùng trọng số bằng nhau. Ngữ cảnh W dùng trọng số lớp. Cả ba đều dùng cùng tập nhãn Train đã qua rà soát. U và W gộp trung bình đầu ra của tối đa ba cửa sổ 224 token gồm tiêu đề, tiêu đề kèm nội dung và tiêu đề kèm tài liệu. Cách này có thể bỏ sót đoạn dài.

## 2. Chín lượt huấn luyện

Điểm dưới đây là Macro-F1 trên thang 100, dùng đúng đầu vào chính của từng cấu hình. Ngưỡng áp dụng cho nhận diện khía cạnh. Cột Test cũ và Validation cũ dùng nhãn tiêu đề cũ. Natural và Challenge dùng nhãn ngữ cảnh Qwen, tách riêng. Mỗi dòng đã chọn epoch và ngưỡng bằng Validation cũ.

| Cấu hình | Seed | Epoch | Ngưỡng | Val cũ | Test cũ | Natural | Challenge |
|---|---:|---:|---:|---:|---:|---:|---:|
| T · title_weighted | 42 | 2 | 0,8 | 30,67 | 30,12 | 14,93 | 21,65 |
| T | 123 | 5 | 0,8 | 30,20 | 21,10 | 17,49 | 25,97 |
| T | 2026 | 5 | 0,8 | 32,73 | 28,35 | 18,88 | 24,19 |
| U · context_uniform | 42 | 5 | 0,8 | 37,61 | 28,94 | 27,74 | 34,74 |
| U | 123 | 4 | 0,8 | 35,21 | 30,18 | 21,21 | 33,37 |
| U | 2026 | 2 | 0,7 | 32,98 | 30,09 | 17,09 | 30,19 |
| W · context_weighted | 42 | 4 | 0,8 | 32,35 | 24,57 | 25,26 | 34,45 |
| W | 123 | 3 | 0,8 | 32,84 | 25,71 | 24,63 | 36,03 |
| W | 2026 | 5 | 0,8 | 33,10 | 26,05 | 26,34 | 32,33 |

Loss Train giảm qua cả 5 epoch ở cả 9 lượt. Chỉ 4/9 lượt chọn epoch cuối. U seed 2026 đạt đỉnh Validation ở epoch 2, sau đó loss vẫn giảm nhưng điểm không trở lại đỉnh. Chưa có cơ sở tăng epoch đồng loạt. Loss giữa các cấu hình dùng trọng số khác nhau không thể xếp hạng trực tiếp.

8/9 lượt chọn 0,8, biên trên của lưới. Nếu tái hiệu chỉnh, thử thêm vùng 0,80–0,95 trên Validation và ưu tiên xác suất liên tục cho ST-GAT. Với đầu ra hiện có, không thể hạ ngưỡng để khôi phục đầy đủ cực tính của các ô bị dự đoán Absent.

## 3. Ba cấu hình thắng ở đâu?

Trung bình ± độ lệch chuẩn mẫu qua 3 seed. Mỗi hàng dùng cùng tập ID cho cả ba cấu hình. Điểm này là trung bình ba lần chấm riêng, không phải điểm của mô hình tổ hợp.

| Nguồn tham chiếu | Bài | T | U | W |
|---|---:|---:|---:|---:|
| Validation cũ, chọn cấu hình | 121 | 31,20 ± 1,35 | **35,26 ± 2,32** | 32,76 ± 0,38 |
| Validation mở rộng, Qwen | 129 | 25,74 ± 5,48 | 22,65 ± 2,51 | **26,20 ± 0,95** |
| Test cũ | 121 | 26,52 ± 4,78 | **29,73 ± 0,69** | 25,44 ± 0,78 |
| Cùng 121 bài Test cũ, chấm với Qwen | 121 | 24,79 ± 0,61 | 26,97 ± 3,95 | **27,23 ± 2,90** |
| Test Extension, Qwen | 129 | 14,77 ± 6,07 | **23,23 ± 4,71** | 21,28 ± 3,22 |
| Test Natural, Qwen | 400 | 17,10 ± 2,00 | 22,02 ± 5,37 | **25,41 ± 0,87** |
| Test Challenge, Qwen | 200 | 23,94 ± 2,17 | 32,77 ± 2,33 | **34,27 ± 1,86** |

Macro-F1 loại Absent khỏi trung bình nhưng vẫn tính lỗi nhận diện thừa hoặc bỏ sót. Uncertain bị bỏ khi chấm Qwen. Validation cũ thiếu mức −2, còn Test cũ chỉ có 1 ô −2. Khi cố định đủ 5 mức, Validation của T, U, W lần lượt là 24,96, 28,21 và 26,21. Vì vậy không thể lấy 35,26 trừ 29,73 rồi kết luận mức quá khớp.

**Kiểm tra độ bất định.** Lấy mẫu lại 2.000 lần theo bài, giữ chung bài cho hai phương án và giữ nguyên 3 seed. Khoảng 95% dưới đây dùng Macro-F1 cố định 5 mức. Chỉ phản ánh biến động chọn bài, chưa tính việc train lại, trùng sự kiện, phụ thuộc theo mã hoặc sai nhãn. Các phép so sánh mang tính thăm dò, chưa hiệu chỉnh đa kiểm định.

| Hiệu số điểm | Ước lượng | Khoảng 95% |
|---|---:|---:|
| Natural, W − T | +8,31 | +5,20 đến +11,04 |
| Natural, W − U | +3,40 | +1,04 đến +5,74 |
| Challenge, W − U | +1,50 | −0,90 đến +4,13 |
| Test cũ, U − W | +4,29 | −0,49 đến +8,16 |
| Validation mở rộng, W − U | +3,55 | −1,29 đến +7,09 |

Lợi thế của W trên Natural khá nhất quán khi lấy mẫu lại bài của ba lượt đã có. U vẫn thắng W ở seed 42 trên Natural. Không chọn seed tốt nhất bằng Test.

## 4. Mô hình đang đọc được gì?

### Khả năng phát hiện chủ đề và chấm sắc thái

Trên Natural có 2.805/3.200 ô Qwen xác định, gồm 438 ô có đề cập. Các tỷ lệ dưới đây đo mức khớp Qwen. Brier là sai số bình phương của xác suất hiện diện, thấp hơn tốt hơn.

| Cấu hình | Precision | Recall | F1 hiện diện | Brier | Macro-F1 gộp âm, trung tính, dương |
|---|---:|---:|---:|---:|---:|
| T | 73,25 | 44,90 | 55,33 | 0,0954 | 27,76 |
| U | **78,45** | 55,94 | 65,00 | **0,0745** | 31,79 |
| W | 70,26 | **64,46** | **67,10** | 0,0972 | **36,21** |

W bắt thêm khoảng 37 ô có đề cập nhưng báo thừa thêm khoảng 53 ô mỗi seed so với U. Trên Validation mở rộng, Brier của U cũng thấp hơn W, 0,0478 so với 0,0614. Với ST-GAT cần xác suất mềm, đây là một lý do để giữ U làm ứng viên chính. Brier thấp hơn chưa chứng minh xác suất đã được hiệu chỉnh tốt.

| Natural | Ô có đề cập | F1 hiện diện U / W | Macro-F1 sắc thái U / W |
|---|---:|---:|---:|
| EARNINGS | 88 | 83,27 / 85,37 | 27,74 / 28,17 |
| BUSINESS_OUTLOOK | 95 | 78,32 / 81,22 | 23,83 / 27,23 |
| FINANCIAL_HEALTH | 44 | 51,76 / 62,44 | 17,20 / 25,14 |
| MARKET_SENTIMENT | 27 | 64,46 / 64,02 | 27,76 / 25,14 |
| INDUSTRY | 28 | 53,13 / 51,75 | 17,22 / 26,53 |
| GOVERNANCE | 30 | 36,59 / 55,05 | 9,00 / 13,14 |
| CORPORATE_ACTIONS | 115 | 52,85 / 52,85 | 0,00 / 0,22 |
| MACRO_POLICY | 11 | 13,89 / 28,04 | 0,00 / 13,30 |

Điểm theo khía cạnh chỉ lấy các mức có mẫu trong khía cạnh đó. Không lấy trung bình bảng để thay điểm chung. Độ tin cậy của MACRO_POLICY thấp vì số mẫu nhỏ. Với W trên Natural, F1 ở −2, −1, 0, +1, +2 lần lượt là 25,35, 18,76, 22,95, 40,97, 19,04. Cần kiểm tra kỹ trước khi dùng cường độ cực đoan.

### Vì sao CORPORATE_ACTIONS gần 0?

Trong Train, 1.410/1.438 ô có đề cập dùng được là trung tính. Trên Natural, Qwen chỉ ghi **1/115** ô có đề cập là trung tính, 98 ô là dương, 16 ô là âm. Còn 166/400 bài bị bỏ qua ở khía cạnh này vì Uncertain. Tập Train đã qua quy tắc sửa thông báo thủ tục trong khi Test giữ nhãn Qwen thô. Hai nguồn có phân bố và cách hiểu khác hẳn nhau.

Ví dụ ID bắt đầu bằng 86de0b462, thông báo MWG giảm vốn điều lệ. Qwen chọn +2, đoạn dẫn chỉ xác nhận việc công bố báo cáo. U seed 42 chọn trung tính. Chưa thể kết luận bên nào đúng chỉ từ điểm tự động. Nên chấm độc lập các ca bất đồng, kèm nhóm chọn ngẫu nhiên và các ca Uncertain. Không sửa nhãn Test theo dự đoán. Trước mắt chỉ thử tín hiệu có sự kiện, không đưa chiều tích cực hoặc tiêu cực của nhóm này vào dự báo chính.

### Đọc thêm PDF/OCR giúp bao nhiêu?

Giữ nguyên checkpoint W, trên Natural, chỉ tiêu đề đạt 16,31, tiêu đề kèm nội dung đạt 24,94, tiêu đề kèm tài liệu đạt 17,56, gộp cả ba cửa sổ đạt 25,41. Thêm tài liệu sau khi đã đọc nội dung chỉ tăng 0,48 điểm với khoảng 95% từ −0,41 đến +1,42.

Trên 270 bài Natural có đủ ba cửa sổ, tiêu đề kèm tài liệu đạt 19,56 còn gộp toàn bộ đạt 15,93. Trên 127 bài không có cửa sổ tài liệu, W tăng từ 16,93 lên 29,09 khi thêm nội dung. Các nhóm có thành phần tin rất khác nhau. Đây là phép tắt nguồn lúc suy luận trên cùng trọng số, không phải thí nghiệm train lại.

Đã thử hậu kiểm cách ưu tiên tài liệu nếu có và dùng bài viết nếu thiếu tài liệu. W đạt 27,12 thay vì 26,20 trên Validation mở rộng, 25,87 thay vì 25,41 trên Natural nhưng giảm từ 21,28 xuống 20,41 trên Test Extension. Chưa đủ cơ sở thay cách gộp mặc định hoặc bỏ PDF.

## 5. Có tốt hơn PhoBERT cũ không?

Tính lại cùng 121 ID Test và cùng thứ tự 8 khía cạnh. Hai nguồn đồng ý 628/828 ô có thể so, 148 ô khác nhau ngay ở việc có đề cập hay không. 140 ô Qwen Uncertain bị bỏ khi dùng nguồn mới. C và F là kết quả một lượt cũ, T/U/W là trung bình ba lượt.

| Tham chiếu | C cũ | F cũ | T | U | W |
|---|---:|---:|---:|---:|---:|
| Tiêu đề cũ | 41,15 | 43,38 | 26,52 | 29,73 | 25,44 |
| Qwen ngữ cảnh | 5,24 | 6,75 | 24,79 | 26,97 | 27,23 |

Thứ hạng đảo chiều khi đổi nguồn chấm. Dữ liệu, quy tắc nhãn và đầu vào cũng thay đổi. Chưa có đánh giá độc lập để tuyên bố bản Final tốt hơn toàn diện. Cần giữ C để so với chuỗi ST-GAT trước và giữ F khi đối chiếu NLP lịch sử.

## 6. Quy trình tích hợp ST-GAT đề xuất

### Điểm xuất phát và điều kiện dữ liệu

Trong thí nghiệm theo cửa sổ thời gian trước đây, M0 giá và đồ thị thắng Validation ở cả hai rổ. QLIKE Test càng thấp càng tốt.

| Rổ | M0 | M1 đếm tin | M3 điểm mềm C | M7 đầy đủ |
|---|---:|---:|---:|---:|
| Study | 0,674621 | 0,674171 | 0,674515 | 0,675690 |
| Preperiod | 0,699329 | 0,706442 | 0,706279 | 0,706532 |

Study M1 giảm khoảng 0,067% so với M0, p sau Holm 0,774. Trên Preperiod, M1 và M7 kém M0. Chênh lệch nhạy với seed 3407 và số epoch. Giữ đầy đủ các seed. Chưa thể khẳng định thêm tin sẽ cải thiện dự báo.

Đã ghép theo mã, URL và ngày giao dịch từ 25/04/2024. Hai rổ 30 mã trùng 25 mã, hợp lại 35 mã. Dữ liệu đầu vào của giai đoạn này có 6.042 cặp tin–mã duy nhất, gồm 5.192 Reserve và 850 Test NLP. Không cộng tổng hai rổ.

| Rổ | Tin trong giai đoạn phát triển | Có dự đoán | Tin giai đoạn Test | Có dự đoán |
|---|---:|---:|---:|---:|
| Study | 2.492 | 0 | 2.938 | 781 |
| Preperiod | 2.415 | 0 | 2.791 | 734 |

Nếu ghép thẳng predictions.npz rồi điền 0 cho phần trống, ST-GAT sẽ không thấy tín hiệu NLP ở giai đoạn học. Các NPZ chỉ chứa nhãn rời rạc và xác suất có đề cập. Không thể khôi phục phân phối 5 mức từ argmax. Cần suy luận lại trên các tin đủ điều kiện, bao gồm 850 bài đã dùng đánh giá. Dùng 850 bài để kiểm tra tái lập đầu ra cùng cách tạo cửa sổ. Không dùng nhãn Test để tạo đặc trưng.

### Trình tự thực nghiệm

1. **Đóng băng 6 checkpoint U và W.** Dùng đúng backbone, 10 lớp đầu đóng băng và 2 lớp cuối cùng đầu phân loại của từng best.pt. Tạo cửa sổ từ cả Reserve, khác với prepare_final.py chỉ chuẩn bị Train/Validation/Test. Tính đầu ra 10 lớp đầu một lần mỗi cửa sổ trên GPU và dùng lại cho 6 lượt. Lưu logits, xác suất, phiên bản văn bản, thời điểm khả dụng và tập nguồn đã dùng. Đối chiếu với NPZ, không chạy lại Qwen hay train lại PhoBERT.
2. **Chặn rò rỉ thời gian.** Validation NLP kết thúc ngày 24/04/2024. Bắt đầu tin cho ST-GAT từ 25/04/2024. Có 81/6.042 mẫu ghi ngày sửa muộn hơn ngày giao dịch gắn cho tin. Không có cờ sửa muộn cũng chưa chứng minh nội dung hoặc PDF đã có sẵn lúc đăng. Chỉ dùng phiên bản có bằng chứng đã khả dụng trước mốc dự báo. Khi thiếu thời điểm, chỉ dùng tiêu đề lịch sử xác minh được. Nếu không có nguồn xác minh thì cách ly khỏi nhánh chính. Chạy toàn văn hồi cứu như thí nghiệm riêng. Dùng lịch giao dịch và trễ một phiên sau thời điểm khả dụng. Gộp trùng theo sự kiện, tránh đưa cùng một PDF dưới nhiều URL vào nhiều lần.
3. **Hiệu chỉnh trước khi gộp.** Dùng riêng Validation NLP trước mốc trên để kiểm tra Brier, log-loss và hiệu chỉnh nhiệt độ theo tác vụ. Giữ cả phương án không hiệu chỉnh. Đo riêng tiêu đề và ngữ cảnh. Mỗi khía cạnh có xác suất hiện diện p và phân phối q trên 5 mức khi có đề cập. Gộp ba seed bằng trung bình các xác suất chung p × q. Tính hướng bằng tổng có trọng số theo v = [−1, −0,5, 0, 0,5, 1], cường độ dùng |v|. Không nhân trung bình p với trung bình q. Tách không có tin khỏi trung tính bằng số tin và cờ nguồn.
4. **Tận dụng nhánh tin đã có.** [FullMultimodalSTGAT](../../../src/models/multimodal_st_gat.py) đã có cổng điều chỉnh và khởi tạo phần tin bằng 0. Giữ cùng kiến trúc 58 kênh của [bộ đặc trưng ST-GAT](../../../kaggle/stgat_final/features.py) cho mọi nhánh. Dùng tín hiệu theo mã và phiên, không nối thêm toàn bộ embedding vào GRU trong thử nghiệm đầu. Đóng góp đầu tiên nên đo là có tin về chủ đề nào. Rồi mới hỏi chiều và cường độ có giúp thêm không.
5. **Kiểm tra rổ và thời gian riêng.** Dùng lại ba cửa sổ mở rộng tháng 9–10/2024, tháng 11–12/2024 và tháng 1–2/2025, lịch giao dịch thực, đầu vào 10 phiên, 5 seed 42, 123, 2026, 2027, 3407. Chạy riêng Study và Preperiod, cùng ngày, mã, mini-batch, số epoch đối chứng và chuẩn hóa chỉ trên Train từng cửa sổ. Tháng 3–12/2025 đã được dùng ở vòng trước, chỉ dùng để đối chiếu hồi cứu. Cần giai đoạn chưa quan sát sau khi khóa thiết kế để xác nhận.

### Sáu nhánh tối thiểu

| Nhánh | Dữ liệu thêm vào giá và đồ thị | Câu hỏi |
|---|---|---|
| M0 | Không | Mốc dự báo hiện tại |
| M1 | log(1 + số sự kiện) | Tần suất có ích không? |
| C | M1 và PhoBERT C cũ theo tiêu đề | Có hơn hệ thống NLP trước không? |
| U-P | M1 và xác suất hiện diện 8 khía cạnh của U | Biết loại sự kiện đã đủ chưa? |
| U-S | U-P cùng hướng và cường độ của EARNINGS và BUSINESS_OUTLOOK | Sắc thái có ích hơn hiện diện không? |
| W-S | Cùng đặc trưng U-S nhưng lấy từ W | Trọng số lớp có cải thiện QLIKE không? |

M0, M1, C cần chạy lại đồng bộ nếu thay quy tắc thời gian, khử trùng hoặc lịch epoch. Giữ cùng tập tin cho U-S và W-S. Hai chủ đề đầu tiên là giả thuyết thăm dò vì đã xem Test NLP. Tách riêng nhánh dùng thêm bài viết hoặc tài liệu cùng ID và cùng mốc khi có thể xác minh. Nếu muốn đo riêng tác dụng của cường độ, thêm một nhánh chỉ dùng hướng sau khi U-S có tín hiệu. Chưa đưa chiều CORPORATE_ACTIONS hay MACRO_POLICY vào nhánh chính.

**Quy tắc quyết định.** Xếp theo trung bình QLIKE qua các cửa sổ và seed trên Validation, kèm RMSE/MAE và chênh lệch từng cửa sổ. Khóa trước so sánh U-P với M1, U-S với U-P, W-S với U-S và ứng viên cuối với M0/M1. Báo cáo bootstrap theo khối 10 phiên và hiệu chỉnh Holm cho họ so sánh. Kiểm tra độ nhạy khi bỏ lần lượt từng seed, không loại seed trong kết quả chính. Chỉ đề xuất thay M0 khi cải thiện nhất quán so với cả M0 và M1 trên dữ liệu chưa dùng, không lệ thuộc một seed. Đánh giá lợi nhuận, drawdown, vòng quay và phí là một thử nghiệm tiếp theo với quy tắc danh mục khóa trước. Điểm F1 và QLIKE không xác nhận lợi nhuận.

## 7. Dữ liệu đối chiếu

- [9 lượt](runs.csv) · [45 epoch](epochs.csv) · [Điểm trung bình](means.csv) · [Từng seed và nguồn](scores.csv)
- [Từng khía cạnh](aspects.csv) · [Từng mức](classes.csv) · [Phân bố](aspect_distributions.csv) · [Cùng 121 bài](same_articles.csv)
- [Khoảng chênh lệch](paired_intervals.csv) · [Nguồn văn bản](modalities.csv) · [Thử chọn nguồn](exploratory_routing.csv) · [Phạm vi ST-GAT](coverage.csv)

Các tệp điểm dùng thang 0–1, trừ paired_intervals.csv theo điểm phần trăm. Kiểm tra lại từ thư mục gốc bằng Python có NumPy, pandas, PyArrow và các gói dữ liệu hiện có trong dist. Không cần PyTorch.

```bash
python3 reports/phobert_final/results/check_results.py ~/Downloads/VieVolatility-PhoBERT-Final-Results.zip ~/Downloads/VieVolatility-PhoBERT-Results.zip
```
