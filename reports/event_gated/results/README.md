# VieVolatility · Kiểm chứng hồi cứu 2026 và đề xuất Giai đoạn E

> Báo cáo kiểm chứng D. Xem [danh mục sau phí](../../portfolio/README.md) và [kết luận cuối](../../final/README.md).

**Gate-U-P dẫn đầu năm cấu hình theo QLIKE và RMSE trên cả hai rổ.** M0 vẫn có MAE nhỏ nhất. Đề xuất dùng Gate-U-P làm ứng viên chính cho backtest, giữ M0 làm chuẩn và thêm một đối chứng chỉ điều chỉnh mức rủi ro khi có tin.

![Mức cải thiện trên từng rổ và từng tháng](forecast_2026.png)

## 1. Kết quả kiểm tra đầu ra

Hai GPU Tesla T4 đã chạy quy trình D5. Kiểm tra CRC gói Results, mã băm của mã nguồn nhúng và manifest so với Notebook, đối chiếu [thiết kế đã khóa](../../../kaggle/event_gated/protocol.json), nhiệt độ và dữ liệu nguồn. Đầu ra ghi sai lệch tuyệt đối lớn nhất của 30 checkpoint ST-GAT khi tái lập 2025 là 7,45 × 10⁻⁹. PhoBERT trên 128 bài tham chiếu có MAE xác suất 0,0000176. Đây là phép kiểm tra khả năng tái tạo.

Tính lại biến động Garman–Klass từ OHLC, số tin, ngày nguồn, đầu ra trung bình năm seed và quy tắc chuyển nhánh từ các bảng gốc. Tái tạo đúng 10 dòng tổng hợp, 140 dòng phân nhóm, 4 kiểm định và p sau Holm. Không thực thi mã từ ZIP hay nạp mô hình.

| Dữ liệu | Preperiod, rổ chính | Study, kiểm tra độ nhạy |
|---|---:|---:|
| Số phiên từ 19/01 đến 25/12/2026 | 233 | 233 |
| Cặp ngày–mã chấm điểm | 6.983 | 6.986 |
| Cặp thiếu giá đã loại | 7 | 4 |
| Tin đủ điều kiện trong phần chấm | 3.258 | 3.377 |
| Cặp có tin mới, tính trên ô có giá | 2.077 (29,74%) | 2.111 (30,22%) |

Hai rổ trùng 25/30 mã và cùng lịch, nên không xem là hai mẫu độc lập. Có 3.840 sự kiện dùng được cho cả chuỗi của 35 mã, bao gồm lịch sử trước ngày chấm. Dữ liệu được thu thập ngày 28/12/2026. Tin sau 14:45 hoặc ngày nghỉ được gán sang phiên sau, rồi dùng từ phiên kế tiếp. Kiểm tra theo giờ nhận thực tế thì không có tin nào được ghi nhận trước ngày dự báo. Đây là kiểm chứng hồi cứu bằng tiêu đề và thời điểm công bố lưu trên nguồn. Chưa xác nhận được phiên bản tin tức và giá điều chỉnh sẵn có vào thời điểm đó.

## 2. So sánh năm cấu hình

QLIKE, RMSE và MAE càng thấp càng tốt. Mức giảm QLIKE tính tương đối so với M0 cùng rổ. Số % trong bảng là thay đổi của sai số dự báo.

| Cấu hình | Preperiod QLIKE | Giảm | Study QLIKE | Giảm |
|---|---:|---:|---:|---:|
| M0 · giá và đồ thị | 0,608913 | mốc | 0,549150 | mốc |
| M1 · thêm tần suất tin | 0,607563 | 0,222% | 0,548761 | 0,071% |
| U-P · thêm 8 xác suất chủ đề | 0,607048 | 0,306% | 0,548453 | 0,127% |
| Gate-M1 · dùng M1 khi có tin mới | 0,606771 | 0,352% | 0,548161 | 0,180% |
| **Gate-U-P · dùng U-P khi có tin mới** | **0,603863** | **0,829%** | **0,547166** | **0,361%** |

| Cấu hình | Preperiod RMSE | Preperiod MAE | Study RMSE | Study MAE |
|---|---:|---:|---:|---:|
| M0 | 0,00958494 | **0,00660963** | 0,00980234 | **0,00666982** |
| M1 | 0,00958208 | 0,00661085 | 0,00980145 | 0,00667059 |
| U-P | 0,00958658 | 0,00662363 | 0,00980157 | 0,00667758 |
| Gate-M1 | 0,00957988 | 0,00661156 | 0,00979986 | 0,00667086 |
| Gate-U-P | **0,00957412** | 0,00661895 | **0,00979842** | 0,00667422 |

So với [kết quả 2025](../historical_2025.csv), mức giảm QLIKE của Gate-U-P giảm từ 1,075% xuống 0,829% tại Preperiod và từ 0,535% xuống 0,361% tại Study. Hai giai đoạn có nguồn giá và điều kiện thị trường khác nhau. Quy tắc Gate được đề xuất sau khi quan sát 2025 nên năm đó chỉ là mốc phát triển.

## 3. Các kiểm định đã khóa

Δ bằng QLIKE của Gate-U-P trừ đối chứng. Bootstrap vòng 5.000 lần với khối 10 phiên, cùng ngày cho mọi mã và giữ trọng số theo số ô quan sát. Khoảng 95% cho từng cặp. Hiệu chỉnh Holm cho 4 p-value. Chỉ QLIKE được kiểm định theo thiết kế này.

| Rổ | Đối chứng | Δ | Khoảng 95% | p Holm | Phiên tốt hơn |
|---|---|---:|---|---:|---:|
| Preperiod | M0 | −0,005050 | [−0,006944 · −0,003278] | 0,0008 | 146/233 |
| Preperiod | Gate-M1 | −0,002908 | [−0,004268 · −0,001622] | 0,0008 | 130/233 |
| Study | M0 | −0,001983 | [−0,003380 · −0,000643] | 0,0076 | 124/233 |
| Study | Gate-M1 | −0,000995 | [−0,002307 · +0,000289] | 0,1312 | 117/233 |

Ba trong bốn phép thử đạt ngưỡng 5%. So với Gate-M1 có cùng quy tắc chuyển nhánh, Gate-U-P giảm thêm 0,479% trên Preperiod và 0,181% trên Study. Chỉ rổ chính có bằng chứng đủ mạnh cho phần tăng thêm. Đổi độ dài khối sang 5 và 20 phiên trong phân tích độ nhạy vẫn cho cùng kết luận. Đây là độ bất định theo phiên với các mô hình đã huấn luyện.

## 4. Khi nào lợi thế xuất hiện?

- **Có tin mới.** Ở Preperiod, QLIKE giảm từ 0,709887 xuống 0,692908 (2,392%). Ở Study, giảm từ 0,618451 xuống 0,611888 (1,061%). Khi không có tin mới, U-P luôn bật kém M0 lần lượt 0,004533 và 0,001844 QLIKE. Gate-U-P dùng M0 chính xác trên các ô này, nên không chịu phần sai số tăng đó.
- **Theo tháng và mã.** Gate-U-P tốt hơn M0 ở 12/12 tháng và 26/30 mã Preperiod, 8/12 tháng và 18/30 mã Study. Tháng 1 và 12 không đủ cả tháng. Bỏ riêng từng tháng, mã, ngày hay seed rồi gộp lại đều giữ dấu cải thiện so với M0. Với từng seed riêng lẻ, Preperiod thắng 5/5, Study thắng 4/5. PNJ đóng góp lớn nhất ở cả hai rổ, nhưng bỏ PNJ vẫn giảm QLIKE lần lượt 0,003905 và 0,001477.
- **Theo mức biến động thực tế.** Nhóm 10% cặp ngày–mã có mức biến động thực cao nhất đóng góp khoảng 80,6% và 80,8% mức giảm QLIKE ròng so với M0. Trong nhóm này cả RMSE và MAE đều giảm. Ở 90% còn lại, QLIKE giảm nhẹ nhưng RMSE và MAE tăng. Điều này giải thích vì sao MAE tổng thể vẫn nghiêng về M0. Không dùng nhóm xác định sau phiên làm tín hiệu đầu vào.
- **Theo thời điểm tin.** Nếu chỉ xét các ô có ít nhất một tin ghi giờ khác 00:00, Gate-U-P vẫn giảm QLIKE so với M0 lần lượt 2,980% và 1,461%. Với các ô chỉ có tin lúc 00:00 ở Study, Gate-U-P kém Gate-M1 khoảng 0,056%. Có giờ trên nguồn chưa chứng minh tin đã thực sự được hệ thống nhận kịp.
- **Theo chất lượng dữ liệu.** Giữ riêng các ngày đủ 30 mã, mức giảm so với M0 còn 0,848% và 0,364%. Kết quả không phụ thuộc vào việc giữ các ngày có vài mã thiếu giá.

## 5. Phép thử bổ sung sau khi xem kết quả

Trên mã có tin mới, U-P dự báo mức biến động cao hơn M0 ở 86,86% số ô Preperiod và 61,16% Study. Liệu chỉ tăng dự báo khi có tin cũng đủ?

Tính hệ số cố định cho mỗi rổ bằng trung bình tỉ số dự báo U-P/M0 của các ô có tin trong năm 2025. Khi có tin mới, nhân M0 với hệ số đó. Nếu không, giữ M0. Cách này không đọc nội dung tin năm 2026. Hệ số vẫn bắt nguồn từ hành vi của U-P năm 2025.

| Rổ | Hệ số | QLIKE quy tắc cố định | QLIKE Gate-U-P | Δ Gate-U-P trừ quy tắc cố định, khoảng 95% |
|---|---:|---:|---:|---|
| Preperiod | 1,018121 | 0,603309 | 0,603863 | [−0,000471 · +0,001567] |
| Study | 1,008940 | 0,546290 | 0,547166 | [−0,000409 · +0,002215] |

Quy tắc đơn giản có điểm trung bình thấp hơn một chút ở cả hai rổ. Cả hai khoảng đều chứa 0. Đây là đối chứng thăm dò phát sinh sau khi xem Test, tách khỏi bốn kiểm định đã khóa. Dữ liệu hiện có ủng hộ việc phản ứng với tin mới. Chưa thể kết luận việc phân biệt tám chủ đề tốt hơn một mức tăng rủi ro cố định khi có tin.

## 6. Đề xuất Giai đoạn E

**Câu hỏi chính** là liệu lợi thế về dự báo rủi ro có giúp giảm biến động danh mục sau chi phí, và phải đánh đổi bao nhiêu lợi nhuận. Đừng train lại trước khi trả lời câu hỏi này.

**E1 · Khóa thiết kế và dữ liệu.** Dùng dự báo đã lưu, Preperiod là rổ chính và Study để đối chiếu. Giữ toàn bộ năm cấu hình, bổ sung chia đều, biến động lịch sử 22 phiên trễ và đối chứng hệ số cố định. Giữ riêng kết quả năm 2025 dùng phát triển và năm 2026 hồi cứu. Không chọn chiến lược bằng lợi nhuận tốt nhất trên 2026. Lưu phiên bản nguồn, ngày công bố, thời điểm nhận tin và dự báo trước mở cửa cho 126 phiên tương lai. Kiểm tra điều chỉnh cổ tức, chia tách, khối lượng và khả năng khớp trước khi tính lợi suất.

**E2 · Mô phỏng danh mục.** Tách phần chấm danh mục của [mã hiện có](../../../src/evaluation/portfolio_backtest.py) thành đường chạy chỉ đọc dự báo. Hàm chính hiện có bước fit lại mô hình và bộ nạp giá từ chối ô thiếu. Giữ công thức tỷ trọng tỉ lệ nghịch bình phương biến động, sàn 0,003, chỉ mua, không vay. Đề xuất trần 10% mỗi mã, phân phối lại phần vượt trần. Tái cân bằng tại mở cửa mỗi ngày, kiểm tra thêm mỗi tuần. Lợi suất qua đêm thuộc vị thế cũ. Phiên không có giá khớp phải giữ lượng cổ phiếu sẵn có, tạm định giá theo giá gần nhất, không mua bán giả, không xóa cả ngày. Không dùng khối lượng cuối ngày để quyết định lệnh lúc mở cửa. Ghi riêng giả định thanh toán và thanh khoản. Báo cáo ảnh hưởng nếu lệnh bị hoãn một phiên.

**E3 · Chi phí và kiểm định.** Lấy 10 điểm cơ bản mỗi chiều theo giả định repo. Chạy thêm 0, 5, 20 và 30 điểm cơ bản để kiểm tra độ nhạy. Tính trên giá trị mua cộng bán sau trôi tỷ trọng, bao gồm khởi tạo danh mục. Xác định nhất quán cách xử lý cuối kỳ và tránh tính hai lần phí hoặc trượt giá. Đo biến động năm hóa sau phí làm tiêu chí chính. Ghi thêm NAV ròng, lợi nhuận tích lũy, Sharpe, Sortino, sụt giảm tối đa, vòng quay, tỷ trọng tối đa và chi phí hòa vốn. So sánh ghép cặp Gate-U-P với M0, Gate-M1 và quy tắc cố định bằng bootstrap khối ngày, hiệu chỉnh Holm. Báo cáo riêng lợi nhuận qua đêm và trong phiên vì biến động Garman–Klass mô tả biên độ trong phiên.

**E4 · Quyết định triển khai.** Chỉ ưu tiên Gate-U-P trên Dashboard nếu giảm rủi ro ổn định so với đối chứng đơn giản, chi phí không triệt tiêu lợi ích và mức đánh đổi lợi nhuận được chấp nhận. Nếu chưa rõ, hiển thị song song Gate-U-P với M0 trong chế độ thử nghiệm.

Phép kiểm tra sơ bộ dùng tỷ trọng mục tiêu nghịch đảo phương sai của repo, chưa tính giao dịch. Trung bình một nửa tổng chênh lệch tuyệt đối tỷ trọng giữa Gate-U-P và M0 chỉ bằng 0,950% tài sản ở Preperiod và 0,725% ở Study. Mức thay đổi mục tiêu liên tiếp lần lượt là 5,244% và 5,129%, cao hơn M0 (5,100% và 5,037%). Đây không phải vòng quay thực hay lợi nhuận. Chênh lệch nhỏ là lý do nên ưu tiên kiểm tra phí và khả năng khớp lệnh.

## Tái lập

[Điểm 5 cấu hình](comparison.csv) · [Kiểm định](paired.csv) · [Độ ổn định](robustness.csv) · [Nhóm quan sát](slices.csv) · [Theo tháng](months.csv) · [Theo mã](stocks.csv) · [Theo seed](seeds.csv) · [Đối chứng cố định](exploratory_fixed.csv) · [Tỷ trọng mục tiêu](allocation_diagnostics.csv)

Từ thư mục gốc repo, giữ ZIP Inputs D5 trong dist và hai gói Results theo lệnh dưới. Phần kiểm tra dùng NumPy, pandas, PyArrow. Biểu đồ dùng Matplotlib.

```bash
python3 reports/event_gated/results/audit.py ~/Downloads/VieVolatility-Event-Gated-Results.zip ~/Downloads/VieVolatility-ST-GAT-Final-Results.zip
python3 reports/event_gated/results/figure.py
```
