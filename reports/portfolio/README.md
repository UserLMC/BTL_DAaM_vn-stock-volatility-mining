# VieVolatility · Hiệu quả danh mục sau phí

> Đây là thử nghiệm danh mục ban đầu. [Báo cáo G](../final/README.md) bổ sung đối chứng và tách tác dụng của PhoBERT.

**Kết luận E1–E4** — Giữ P6 (Gate-U-P) để nghiên cứu dự báo, P2 (M0) để đo giá trị bổ sung của tin và P1 (biến động lịch sử 22 phiên) làm chuẩn đầu tư. Quy tắc đã khóa cho kết quả **RETAIN_CONTROLS**, P6 đạt 0/3 đối chứng ở rổ chính. Chưa có căn cứ đặt P6 làm chiến lược mặc định trên Dashboard.

![Diễn biến vốn, lợi nhuận và chênh lệch rủi ro của P6](portfolio_2026.png)

## 1. Phạm vi kiểm chứng

- Kỳ phát triển 03/03–31/12/2025 có 212 phiên. Kỳ hồi cứu 19/01–25/12/2026 có 233 phiên. Mỗi kỳ bắt đầu lại với 100 triệu đồng. Preperiod là rổ chính. Study kiểm tra độ nhạy. Hai rổ cùng lịch và trùng 25/30 mã.
- Phiên bản chính tái cân bằng tại mở cửa mỗi ngày, thu 0,1% trên giá trị mua cộng bán, kể cả mua ban đầu. Giữ vị thế cuối kỳ theo giá đóng cửa, không giả định thanh lý. Lãi tiền mặt bằng 0. Không bán khống hay vay. Trần mục tiêu mỗi mã 10%. Khi thiếu giá, giữ số lượng và đánh dấu theo giá gần nhất.
- 21 kịch bản mỗi rổ và năm gồm hai lịch, năm mức phí, hai độ trễ và một thử nghiệm giới hạn thanh khoản. 672 dòng mô phỏng dùng chung dữ liệu theo kỳ. Chúng không tạo ra 672 quan sát độc lập.
- [Kiểm tra độc lập](audit.py) xác nhận CRC của ZIP, 38 mã băm, mã mô phỏng khớp repo và dữ liệu nhúng khớp biên bản chạy. Dùng giá mở cửa và giá trị từng lệnh để khôi phục số lượng, tiền, phí, NAV và đóng góp lãi lỗ của từng mã cho cả 32 danh mục chính. Đối chiếu bảng theo tháng, lợi nhuận, Sharpe, mức sụt giảm và biến động. Kiểm tra 32 dòng chính với bảng 672 dòng, tính lại sáu kiểm định chính và hiệu chỉnh Holm cho 36 dòng. Không chạy lại 672 trường hợp hay huấn luyện mô hình.

## 2. So sánh tám chiến lược

Lợi nhuận ròng tích lũy theo kỳ, biến động năm hóa theo 252 phiên, sụt giảm tối đa ghi độ lớn dương. Phí bằng triệu đồng, vòng quay tính cả mua và bán trên NAV trước phí. P0 chia đều, các chiến lược còn lại phân bổ theo nghịch đảo phương sai từng mã. [Bảng đủ 32 danh mục](strategies.csv) có thêm NAV, Sortino và Calmar.

| Preperiod 2026 | Lợi nhuận | Biến động | Sụt giảm | Sharpe | Phí | Vòng quay/ngày |
|---|---:|---:|---:|---:|---:|---:|
| P0 · Chia đều | −31,497% | 21,152% | 31,845% | **−1,827** | **0,377** | 1,81% |
| **P1 · Lịch sử 22 phiên** | **−30,084%** | **19,932%** | **30,876%** | −1,841 | 1,563 | 7,64% |
| P2 · M0 | −31,664% | 20,504% | 32,123% | −1,904 | 2,179 | 10,82% |
| P3 · M1 | −31,632% | 20,507% | 32,096% | −1,902 | 2,183 | 10,83% |
| P4 · U-P | −31,572% | 20,528% | 32,016% | −1,895 | 2,228 | 11,05% |
| P5 · Gate-M1 | −31,640% | 20,506% | 32,095% | −1,902 | 2,182 | 10,83% |
| **P6 · Gate-U-P** | −31,608% | 20,517% | 32,024% | −1,899 | 2,241 | 11,10% |
| P7 · Điều chỉnh cố định khi có tin | −31,616% | 20,506% | 32,052% | −1,900 | 2,212 | 10,97% |

P0 có Sharpe ít âm nhất ở rổ chính. Khi lợi suất trung bình âm, mẫu số lớn hơn có thể kéo tỷ số về 0. P1 có cả mức lỗ, độ biến động và sụt giảm thấp nhất ở Preperiod. P4 giữ lại nhiều tiền nhất trong nhóm P2–P7 trên cả hai rổ. Ở rổ chính, chênh lệch giữa P4 và P2, hai đầu của nhóm, chỉ khoảng 92.909 đồng trên 100 triệu.

| Phương án | Preperiod 2025 | Study 2025 | Study 2026 | Biến động Study 2026 | Sụt giảm Study 2026 |
|---|---:|---:|---:|---:|---:|
| P0 | +17,641% | +18,426% | −31,577% | 21,872% | 32,047% |
| P1 | **+24,014%** | **+21,713%** | **−29,284%** | 21,460% | **29,939%** |
| P2 | +17,221% | +15,702% | −30,976% | 21,251% | 31,520% |
| P3 | +17,316% | +15,732% | −30,955% | 21,252% | 31,508% |
| P4 | +17,427% | +15,645% | −30,921% | 21,257% | 31,447% |
| P5 | +17,289% | +15,715% | −30,963% | 21,251% | 31,511% |
| P6 | +17,328% | +15,559% | −30,936% | 21,255% | 31,443% |
| P7 | +17,215% | +15,671% | −30,925% | **21,249%** | 31,469% |

P1 đứng đầu về lợi nhuận trong cả bốn bảng chính. Riêng Study 2026, P7 có biến động thấp nhất và P6 cũng ít biến động hơn P1 khoảng 0,205 điểm phần trăm. Thứ hạng phụ thuộc tiêu chí. Kỳ 2025 đã được dùng phát triển, không gộp hai năm để tuyên bố chiến lược thắng ổn định.

## 3. 100 triệu đồng đã thay đổi ra sao?

[Phân rã dòng tiền](attribution.csv) theo vị thế thực của mỗi chiến lược ở Preperiod 2026. Cộng các khoản dưới đây bằng tiền để tránh cộng trực tiếp hai tỷ suất ghép lãi.

| Triệu đồng | Qua đêm | Trong phiên | Phí đã trả | NAV cuối kỳ |
|---|---:|---:|---:|---:|
| P0 | −7,344 | −23,776 | 0,377 | 68,503 |
| P1 | −9,126 | −19,395 | 1,563 | 69,916 |
| P2 | −1,700 | −27,785 | 2,179 | 68,336 |
| P6 | −1,621 | −27,747 | 2,241 | 68,392 |

- **P6 so với P1** giữ thêm 7,505 triệu qua đêm, mất thêm 8,351 triệu trong phiên và chịu thêm 0,678 triệu phí. Kết quả còn ít hơn 1,524 triệu đồng. P6 chỉ vượt P1 ở 4/12 tháng quan sát.
- **P6 so với M0** giữ thêm 79.077 đồng qua đêm và 38.447 đồng trong phiên, trả thêm 61.366 đồng phí. Chênh cuối kỳ khoảng **56.159 đồng**. So với P7 chỉ còn **7.418 đồng**. Tại Study, P6 cao hơn M0 39.814 đồng nhưng thấp hơn P7 11.420 đồng.
- **Mức lỗ trải rộng.** Với giá trong bộ dữ liệu, 29/30 mã mỗi rổ có giá đánh dấu cuối kỳ thấp hơn giá mở cửa đầu kỳ. 28/30 mã đóng góp âm vào P6 rổ chính. [Năm khoản lỗ lớn nhất](stocks.csv) là PNJ 4,273 triệu, FPT 3,345 triệu, CMG 1,810 triệu, HAX 1,616 triệu và HPG 1,554 triệu. Tổng 12,599 triệu, khoảng 39,9% lỗ ròng. Đây là lãi lỗ theo vị thế đã giao dịch, không phải lợi suất mua và giữ từng mã.
- **Thời điểm lỗ.** P6 chỉ có ba tháng dương ở Preperiod. Tháng 7 giảm 10,91%, tháng 3 giảm 9,17%, tháng 8 hồi 8,33%. Phiên 09/03 giảm 6,65%, trong đó phần qua đêm đã giảm 6,58%. Ngày 24/12 ghi nhận sụt giảm tối đa 32,02%. Giao dịch tại mở cửa không thể tránh cú giảm đã xảy ra trước khi khớp. [Chuỗi NAV](nav_2026.csv).

## 4. Phí, lịch giao dịch và độ trễ

Cả 336 dòng năm 2026 đều âm, từ −35,06% đến −27,62%. Trong [bảng kịch bản](scenarios.csv), so sánh từng thay đổi với lịch ngày 10 bps, không trễ. 1 bps tương ứng 0,01% mỗi chiều.

| Preperiod 2026 | P0 | P1 | P2 | P4 | P6 |
|---|---:|---:|---:|---:|---:|
| Không phí | −31,206% | −28,828% | −29,920% | −29,787% | −29,816% |
| 5 bps | −31,352% | −29,459% | −30,798% | −30,685% | −30,718% |
| 10 bps | −31,497% | −30,084% | −31,664% | −31,572% | −31,608% |
| 20 bps | −31,786% | −31,318% | −33,365% | −33,310% | −33,355% |
| 30 bps | −32,073% | −32,531% | −35,023% | −35,004% | −35,056% |
| Mỗi tuần, 10 bps | −32,548% | −31,801% | −31,309% | −31,085% | −31,183% |

**Phí thu hẹp lợi thế.** P6 mất 1,793 điểm phần trăm lợi nhuận cuối kỳ khi tăng phí từ 0 lên 10 bps. Tổng tiền phí 2,241 triệu lớn hơn mức giảm NAV so với lần chạy 0 phí vì tiền đã trừ phí cũng không còn chịu các biến động sau đó. P6 hơn P2 khoảng 0,1045 điểm khi miễn phí và 0,0562 điểm ở mức 10 bps. Theo nội suy trong lưới, P6 mất lợi thế tương đối so với P7 ở 13,65 bps, P5 ở 17,16 bps và P2 ở 22,30 bps. Đây là ngưỡng hai chiến lược bằng nhau trong mẫu. Lợi nhuận vẫn âm ngay ở 0 bps.

**Đổi lịch có tác động lớn hơn đổi mô hình trong ví dụ này.** Với P6, lịch tuần giảm phí còn 0,796 triệu và cải thiện lợi nhuận 0,425 điểm nhưng tăng biến động từ 20,517% lên 20,534%. P1 lại kém đi 1,717 điểm khi đổi sang tuần. P4 cao nhất cả hai rổ ở lịch tuần 10 bps không trễ, chỉ hơn P6 khoảng 0,098 và 0,050 điểm. Đây là quan sát sau khi xem dữ liệu.

**Trễ một phiên đảo dấu lợi thế.** P6 đạt −30,749%, P2 −30,621% ở rổ chính, so với mức hơn P2 khi không trễ. Phiên đầu của kịch bản này giữ tiền mặt. Giới hạn lệnh ở 1% thanh khoản trung bình 20 phiên chạm trần 12 ngày với P6 và cho −31,596%. Study không chiến lược nào chạm trần, nên kết quả giống nhau tại đó cung cấp ít thông tin về khả năng khớp.

## 5. Kiểm định xác nhận và phân tích bổ sung

[Kiểm định chính](paired.csv) dùng lợi suất ròng cùng ngày, bootstrap vòng 5.000 lần với khối 10 phiên, seed 42. Chênh biến động năm hóa bằng P6 trừ đối chứng, đơn vị điểm phần trăm. Số âm ủng hộ mục tiêu giảm rủi ro. Khoảng 95% là khoảng phân vị từng cặp. Giá trị p hai phía đã hiệu chỉnh Holm trên sáu phép thử.

| Rổ | Đối chứng | Chênh biến động | Khoảng 95% | p Holm | Chênh lợi nhuận |
|---|---|---:|---:|---:|---:|
| Preperiod | P2 | +0,0130 | [−0,0071, +0,0351] | 0,869 | +0,0562 |
| Preperiod | P5 | +0,0114 | [−0,0038, +0,0287] | 0,856 | +0,0313 |
| Preperiod | P7 | +0,0113 | [−0,0025, +0,0243] | 0,590 | +0,0074 |
| Study | P2 | +0,0040 | [−0,0107, +0,0199] | 1,000 | +0,0398 |
| Study | P5 | +0,0039 | [−0,0091, +0,0179] | 1,000 | +0,0268 |
| Study | P7 | +0,0063 | [−0,0059, +0,0185] | 0,939 | −0,0114 |

**Không có bằng chứng P6 giảm biến động so với ba đối chứng.** Cả sáu ước lượng đều dương, tất cả khoảng đều chứa 0. Cũng chưa có bằng chứng P6 làm rủi ro tăng. [Đổi khối sang 5 và 20 phiên](sensitivity.csv) không thay đổi kết luận. P6 có biến động cao hơn P2 trong cả 21 kịch bản mỗi rổ năm 2026. Năm 2025 chênh lệch mang dấu âm nhưng không đạt ý nghĩa. Các kịch bản cùng dựa trên một chuỗi ngày.

**Kiểm tra thêm lợi nhuận sau khi đã xem kết quả.** [Bảng thăm dò riêng](exploratory_returns.csv) lấy cùng các khối 10 ngày, ghép lãi lại trong từng mẫu, tính chênh lợi nhuận ròng cả kỳ giữa P6 và từng chiến lược còn lại. Hiệu chỉnh Holm riêng 14 cặp. Tất cả khoảng 95% đều chứa 0. Ở Preperiod, P6 trừ P2 bằng +0,056 điểm, khoảng [−0,134, +0,276]. P6 trừ P1 bằng −1,524 điểm, khoảng [−5,317, +2,742]. Không dùng thứ hạng trong mẫu để tuyên bố P1 hay P4 vượt trội về mặt thống kê. Bootstrap phản ánh bất định của chuỗi lợi suất đã lưu, chưa bao gồm bất định khi huấn luyện lại, chọn rổ hoặc sửa dữ liệu.

## 6. Vì sao điểm dự báo tốt hơn chưa dẫn tới danh mục tốt hơn?

[D5](../event_gated/results/README.md) cho thấy Gate-U-P giảm sai số QLIKE so với M0 khoảng 0,829% tại Preperiod và 0,361% tại Study. Mục tiêu đó đo dự báo biến động Garman–Klass từng mã trong phiên. Danh mục còn phụ thuộc biến động qua đêm, các mã cùng tăng giảm ra sao, tỷ trọng sau chuẩn hóa và phí. Tín hiệu U-P ở đây dựa trên xác suất khía cạnh từ tiêu đề. Kết quả chưa đánh giá trực tiếp mọi cách dùng cảm xúc hoặc nội dung PDF.

Với tỷ trọng tỷ lệ nghịch bình phương biến động, nếu mọi dự báo cùng tăng theo một tỷ lệ, tỷ trọng chuẩn hóa có thể giữ nguyên. Thực tế, trung bình nửa tổng chênh lệch tuyệt đối tỷ trọng sau lệnh giữa P6 và P2 chỉ là 0,950% NAV ở Preperiod và 0,725% ở Study. Tương quan lợi suất ròng ngày lần lượt 0,999971 và 0,999977. Mức khác biệt nhỏ này giải thích vì sao hai đường NAV gần như trùng nhau. Các chiến lược hiện tại gần như luôn dùng hết vốn, nên khi phần lớn mã cùng giảm, khả năng bảo toàn vốn bằng đổi tỷ trọng giữa các mã bị giới hạn.

## 7. Điều kiện sử dụng và đề xuất Giai đoạn F

1. **F1 · Kiểm tra giá và thời điểm dữ liệu trước.** Kiểm tra nguồn giá thứ hai và lịch điều chỉnh quyền của PNJ, FPT, VGI, xác minh ngày thiếu cuối kỳ. Chuỗi PNJ lưu trong gói giảm 83,22% từ mở cửa đầu kỳ đến cuối kỳ, cần đối chiếu trước khi giải thích nguyên nhân. VGI có năm phiên lệch giá mở cửa trên 10%. Tổng đóng góp riêng năm phiên này của VGI cho P6 là +197.333 đồng ở Preperiod. Không tự loại ngày bất lợi. Xác minh thêm điều kiện khớp mở cửa, lô, thanh toán, thuế, cổ tức và trượt giá. Mức 10 bps là giả định gộp.
2. **F2 · Giữ nguyên dự báo, thử thay cách phân bổ vốn.** Giữ P0, P1, P2 làm mốc và đưa P4, P6 qua cùng một bộ quy tắc. So sánh theo từng bước với phân bổ xét tương quan giữa mã, sau đó thêm mục tiêu biến động cấp danh mục cho phép giữ tiền mặt, rồi thêm ngưỡng tái cân bằng để giảm phí. Tất cả ước lượng chỉ dùng dữ liệu đến phiên trước. Thêm chuẩn giữ tiền mặt và chuẩn giữ tỷ lệ cổ phiếu cố định có mức phơi nhiễm tương đương để tách tác động giảm vốn đầu tư khỏi tác động của tin.
3. **F3 · Khóa trước cách chọn.** Dùng lịch sử phát triển để đặt mức rủi ro, tỷ lệ tối đa, chi phí và ngưỡng lợi nhuận chấp nhận. Giữ kết quả E làm mốc. Nếu thay chiến lược sau khi xem 2026, mọi kết quả chạy lại trên năm này chỉ có tính thăm dò. Đánh giá cả rủi ro, lợi nhuận sau phí, sụt giảm và mức tiếp xúc cổ phiếu. Không chọn theo mức lời cao nhất trên 2026.
4. **F4 · Kiểm chứng tiến về trước.** Ghi dự báo, thời điểm công bố và tiếp nhận thật, mã băm và lệnh mô phỏng trước mỗi phiên. Dùng 126 phiên mới làm mốc rà soát đầu tiên, không bảo đảm đủ lực kiểm định. Trên Dashboard tách bảng dự báo và bảng mô phỏng, gắn nhãn hồi cứu. Chỉ cân nhắc đổi mặc định khi có kiểm chứng mới.

**Lưu ý cuối kỳ.** Preperiod thiếu 7 ô giá, Study thiếu 4. Trong hai phiên cuối thiếu MBS và SHS ở Preperiod, PLC và SHS ở Study. Khoảng 2,65% NAV P6 mỗi rổ dùng giá cũ cuối kỳ. Tại phiên 23/12 đủ giá, P6 vẫn hơn M0 khoảng 51.936 đồng và 40.806 đồng tương ứng. Tin lịch sử thu thập hồi cứu chưa chứng minh sẵn có tại thời điểm phát dự báo. Kết luận chỉ áp dụng cho dữ liệu và giả định đã lưu.

## Tái lập

Giữ Notebook riêng tư trong dist. Từ gốc repo, dùng Python có NumPy, pandas và Matplotlib. Các lệnh sau chỉ đọc dữ liệu, đối chiếu kết quả và tạo lại biểu đồ.

```bash
python3 reports/portfolio/audit.py ~/Downloads/VieVolatility-Portfolio-Results.zip
python3 reports/portfolio/figure.py
```
