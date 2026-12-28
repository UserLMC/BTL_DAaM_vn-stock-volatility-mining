# VieVolatility · Quản trị rủi ro và tiền mặt sau phí

> Đây là báo cáo trước khi khóa ứng viên cuối. Xem [kết quả G](../../final/README.md) để đối chiếu VT cũ và VT mới.

**Kết luận nghiên cứu** — Giữ P1 làm đối chứng lịch sử, P6_FIXED làm đối chứng tiền mặt và P6_COST làm ứng viên nghiên cứu giao dịch. Chưa đưa chiến lược mới lên mặc định. Năm 2026, P6_VT giảm biến động nhưng lỗ nhiều hơn P6, còn P6_COST giảm phí so với P6_MV. Khi so ở cùng ngân sách cổ phiếu, chưa thấy lợi thế rõ rệt của PhoBERT. Tất cả danh mục có cổ phiếu đều kém VN-Index trong hai kỳ quan sát.

![So sánh NAV và tiền mặt trên rổ Preperiod](risk_2026.png)

## 1. Phạm vi và đối chiếu

- Kỳ 2025 gồm 212 phiên từ 03/03 đến 31/12. Kỳ 2026 gồm 233 phiên từ 19/01 đến 25/12. Đã xem cả hai kỳ ở Giai đoạn E. F là nghiên cứu hồi cứu. Preperiod là rổ chính, Study là kiểm tra độ nhạy với 25/30 mã chung.
- Mỗi kỳ bắt đầu lại từ 100 triệu đồng. Kịch bản chính tái cân bằng tại mở cửa hằng ngày, phí gộp 0,10% cả khi mua và khi bán, gồm lệnh mua đầu. Tiền mặt lãi 0%. Đánh dấu NAV theo giá đóng cửa, không thanh lý cuối kỳ. Giả định thanh toán ngay, giao dịch lẻ và khớp tại mở cửa. Sụt giảm tối đa ghi độ lớn dương.
- [Đối chiếu độc lập](audit.py) kiểm CRC, 35 mã SHA-256, năm mô-đun, dữ liệu nhúng, cấu hình chính thức và dashboard.json. Từ lượng tiền mua bán và giá mở cửa đã dựng lại số cổ phiếu, tiền mặt, lãi lỗ qua đêm và trong phiên của 22.250 dòng. Khớp 100 sổ danh mục, 4 chuỗi chỉ số tham chiếu, 20 đối chứng E và 240 kiểm định. Đã kiểm tra cấu trúc 1.144 dòng kịch bản và quy tắc sàng lọc. Chỉ kịch bản chính có sổ lệnh chi tiết.
- [Đối chiếu giá F1](../README.md) ghi nhận bảy ô thiếu ở Preperiod và bốn ở Study năm 2026. VNDIRECT ghi khối lượng khớp bằng 0 tại các ô đó. So với kịch bản chính, chuyển sang bộ giá VNDIRECT làm lợi nhuận 2026 lệch tối đa 0,054 điểm phần trăm ở Preperiod và 0,120 ở Study. Đó vẫn là chênh lệch lớn so với một số lợi thế vài phần trăm của một điểm giữa các mô hình. Chưa xác minh độc lập toàn bộ quyền cổ đông và giá khớp thực.

## 2. Ai giữ được vốn và ai giảm được rủi ro?

[Đủ 26 dòng mỗi rổ và kỳ](comparison.csv) · [Tất cả kịch bản](scenarios.csv). Bảng dưới dùng Preperiod 2026 cho năm cột đầu sau tên. Cột cuối là lợi nhuận Study. Phí tính bằng triệu đồng, tiền mặt là tỷ lệ trung bình sau giao dịch.

| Phương án | Lãi ròng | Biến động năm | Sụt giảm | Tiền mặt | Phí | Lãi Study |
|---|---:|---:|---:|---:|---:|---:|
| CASH | 0% | 0% | 0% | 100% | 0 | 0% |
| VN-Index | −16,97% | 19,12% | 18,51% | — | — | −16,97% |
| P0 · Chia đều | −31,50% | 21,15% | 31,84% | 0% | 0,38 | −31,58% |
| P1 · Lịch sử | −30,08% | 19,93% | 30,88% | 0% | 1,56 | −29,28% |
| P2 · M0 | −31,66% | 20,50% | 32,12% | 0% | 2,18 | −30,98% |
| P4 · U-P | −31,57% | 20,53% | 32,02% | 0% | 2,23 | −30,92% |
| P6 · Gate-U-P | −31,61% | 20,52% | 32,02% | 0% | 2,24 | −30,94% |
| **P6_FIXED** | **−28,12%** | 17,95% | **28,50%** | 12,49% | 2,00 | **−27,53%** |
| P1_VT | −32,41% | **17,16%** | 32,79% | 10,51% | 1,43 | −31,70% |
| P6_VT | −33,73% | 17,57% | 33,96% | 10,09% | 2,06 | −33,07% |
| P6_MV | −33,77% | 18,08% | 34,47% | 4,96% | 4,33 | −33,80% |
| P6_RP | −34,23% | 17,41% | 34,45% | 9,28% | 1,55 | −34,62% |
| P1_COST | −32,19% | 17,19% | 33,03% | 5,13% | 1,97 | −32,70% |
| P2_COST | −30,66% | 17,93% | 31,46% | 4,62% | 2,03 | −31,98% |
| P4_COST | −30,62% | 17,93% | 31,42% | 4,71% | 2,04 | −32,03% |
| P6_COST | −30,64% | 17,92% | 31,44% | 4,72% | 2,04 | −32,05% |
| P1_MATCH | −32,04% | 17,17% | 32,53% | 10,08% | 1,49 | −31,65% |
| P2_MATCH | −33,78% | 17,56% | 34,00% | 10,09% | 2,01 | −33,10% |

**P6_FIXED** giữ cơ cấu P6 nhưng cố định ngân sách cổ phiếu quanh 87,52% ở Preperiod và 87,60% ở Study, lấy từ mức mục tiêu trung bình của P6_VT năm 2025. Trọng số từng mã vẫn tái cân bằng. Đây là danh mục có cổ phiếu giữ nhiều vốn nhất và sụt giảm ít nhất trong kịch bản chính 2026 ở cả hai rổ. Nó đứng đầu lợi nhuận nhóm cổ phiếu ở 10/11 kịch bản mỗi rổ. Các kịch bản có chung dữ liệu và thay đổi mục tiêu VT không tác động lên FIXED, nên không coi là 10 lần kiểm chứng độc lập.

**P1_VT** có biến động thấp nhất trong kịch bản chính cả hai rổ, 17,16% và 17,83%. Ở Preperiod, Sharpe của P6_VT là −2,443, P6 là −1,899, P6_FIXED là −1,898 và P1 là −1,841. Khi lợi nhuận bình quân âm, giảm độ lệch chuẩn có thể làm Sharpe âm hơn. Cần đọc cùng mức lỗ, drawdown và chi phí.

**Mốc thị trường** đáng chú ý hơn chênh lệch giữa các mô hình. Trong 1.056 dòng có cổ phiếu, không dòng nào vượt chỉ số trong kỳ tương ứng. Năm 2026, từ chia đều P0 đến P6_FIXED cải thiện 3,38 điểm ở Preperiod, còn cách VN-Index 11,15 điểm. Năm 2025, VN-Index tăng 36,54%, P1 đạt 24,01% và 21,71%, P6 đạt 17,33% và 15,56%, P6_COST đạt 14,81% và 15,17%, P6_VT đạt 7,82% và 7,10%. P6_FIXED năm 2025 chỉ dùng 60% cổ phiếu, đạt 10,95% và 9,98%. VN-Index là chỉ số giá, khác thành phần, phương pháp tính và chi phí. Chưa thể quy toàn bộ chênh lệch cho chọn mã.

## 3. Vì sao giảm biến động vẫn lỗ thêm?

[Chi tiết theo tháng](monthly.csv) · [NAV từng phiên](nav_2026.csv) · [Các phiên xấu](tail.csv).

P6_VT giảm biến động so với P6 trong 11/11 kịch bản ở từng rổ 2026. Ở Preperiod, trung bình 12 phiên tệ nhất cải thiện từ −3,12% xuống −2,86%, nhưng sụt giảm tối đa tăng từ 32,02% lên 33,96%. P6_FIXED có trung bình 12 phiên tệ nhất −2,73%. Các ngày được chọn riêng cho từng chiến lược. Thua lỗ nhỏ kéo dài hoặc bỏ lỡ hồi phục có thể đẩy NAV xuống sâu dù chuỗi lợi suất ít dao động hơn.

- 23/03, P6 giảm 3,74%, VT chỉ giảm 1,97%, FIXED giảm 3,27%.
- 08/04, khi P6 hồi 5,17%, VT giữ khoảng 49,19% tiền mặt sau lệnh, chỉ hồi 2,58%. FIXED hồi 4,52%. Tỷ lệ sau lệnh không mô tả toàn bộ phần qua đêm.
- 20/07, VT gần như hết tiền mặt dự phòng và giảm 3,92% cùng P6. FIXED giảm 3,43%.
- Trong kỳ, VT có dưới 0,001% tiền mặt sau khớp ở 123/233 phiên Preperiod. VT chỉ vượt FIXED 1/12 tháng ở Preperiod và 0/12 tháng ở Study. Tháng đầu và tháng cuối là tháng không trọn vẹn.

### Phân rã chênh lệch VT trừ FIXED

| Thành phần, điểm phần trăm | Preperiod | Study |
|---|---:|---:|
| Chênh lệch vốn cổ phiếu bình quân | −0,607 | −0,382 |
| Thời điểm tăng giảm vốn qua đêm | −1,920 | −1,781 |
| Thời điểm tăng giảm vốn trong phiên | −2,969 | −3,262 |
| Khác biệt cơ cấu còn lại | −0,004 | −0,005 |
| Chi phí trực tiếp | −0,117 | −0,107 |
| **Tổng chênh lợi nhuận** | **−5,617** | **−5,536** |

[Phân rã từng ngày](timing.csv) dùng mức lãi lỗ P6 trên mỗi đồng cổ phiếu làm chuẩn, tách qua đêm và trong phiên. Vốn đầu tư từng phần được chia cho NAV đóng cửa hôm trước. Tách chênh vốn thành trung bình và phần lệch từng ngày. Phần qua đêm loại phiên đầu khi tính trung bình. Phần chưa giải thích do cơ cấu cổ phiếu được giữ riêng. Dùng hệ số liên kết log để tổng đóng góp khớp chênh lợi nhuận ghép lãi. Đây là mô tả kế toán phụ thuộc chuẩn P6, không phải bằng chứng nhân quả. Riêng thời điểm thay đổi vốn đóng góp −4,89 điểm trong chênh −5,62 điểm ở Preperiod.

### Mục tiêu rủi ro có được đáp ứng?

[Kiểm tra ngân sách](risk_budget.csv) cho thấy với P6_VT, căn trung bình bình phương biến động dự báo sau nhân ngân sách là 13,73% ở Preperiod, còn biến động thực tế 17,57%, cao hơn mục tiêu 15% tới 2,57 điểm. Study tương ứng 13,77% và 17,87%. Ngân sách tại mở cửa không điều khiển được biến động qua đêm của lượng cổ phiếu đã mua từ hôm trước. Do đó phép so này là dấu hiệu cần hiệu chỉnh cả dự báo và thời gian thực thi.

Mục tiêu 10% cho P6_VT đạt biến động 12,86%, lợi nhuận −26,90%, tiền mặt 31,91% ở rổ chính. P1_MATCH với cùng mục tiêu vốn đạt −25,28% và −24,83% ở hai rổ. Đây là kết quả tốt nhất khi xét lợi nhuận toàn bộ lưới cổ phiếu 2026, vẫn thấp hơn VN-Index lần lượt 8,30 và 7,86 điểm. Chưa có đối chứng P1 giữ tỷ lệ cố định khoảng 68% để tách tác động giữ nhiều tiền. Không chọn 10% sau khi đã nhìn kết quả rồi coi đó là thiết kế độc lập.

## 4. Tối ưu giao dịch và vai trò PhoBERT

- **MV so với COST.** Preperiod 2026, vòng quay mua cộng bán trung bình giảm từ 22,39% xuống 10,18% NAV mỗi ngày. Phí giảm từ 4,325 xuống 2,036 triệu đồng, tiết kiệm 52,9%. Lợi nhuận ròng tăng 3,130 điểm. Study tiết kiệm 2,229 triệu và cải thiện 1,746 điểm. Khi miễn phí, chênh lệch còn +1,264 và −0,098 điểm. COST cũng thay đổi quỹ đạo vị thế và hệ số phạt phụ thuộc phí.
- **Lịch tuần.** P6_COST cải thiện từ −30,64% lên −29,09% và từ −32,05% lên −29,80%. Phí còn 0,513 và 0,508 triệu. Biến động Study tăng từ 19,08% lên 19,33%. So với P6 gốc ở lịch ngày, COST cải thiện 0,971 điểm Preperiod nhưng kém 1,115 điểm Study.
- **Giới hạn thực thi.** COST tuân thủ giới hạn giao dịch 10% NAV sau khởi tạo, nhưng có ít nhất một mã trên 10% NAV sau lệnh ở 125 phiên Preperiod và 111 phiên Study. Đỉnh tương ứng 10,406% và 10,497%. Đây là trần mục tiêu trong thiết kế hiện tại. Nếu cần trần bắt buộc, phải ưu tiên lệnh giảm tỷ trọng vượt trần, ghi rõ ngoại lệ khi mã bị khóa. MV không cảnh báo hội tụ. RP áp trần sau cân bằng nên phần đóng góp rủi ro có thể lệch đáng kể khỏi mức đều.
- **Giá trị tin.** Ở cùng ngân sách P6_VT, chênh lợi nhuận so với P2_MATCH chỉ +0,0457 và +0,0310 điểm. Biến động lại cao hơn 0,0124 và 0,0059 điểm. P6_COST trừ P2_COST đổi dấu từ +0,0181 sang −0,0734 điểm. P6_COST kém P4_COST khoảng 0,02 điểm mỗi rổ. P1_MATCH dùng tỷ trọng P1 nhưng vẫn nhận ngân sách từ P6, vì thế không thể dùng riêng kết quả đó để kết luận loại bỏ PhoBERT. Thiếu P1_FIXED và P2_FIXED cùng tỷ lệ vốn với P6_FIXED.

## 5. Kiểm định và giới hạn suy luận

[240 kiểm định](tests.csv) · [40 phép sàng lọc](screen.csv). Khối vòng ghép cặp 10 phiên, 5.000 lần, seed 42. Mỗi nhóm Holm gồm 40 phép thử theo cùng kỳ và độ dài khối. Khoảng 95% theo phân vị từng cặp, p hai phía sau hiệu chỉnh. Chênh lệch tính bằng điểm phần trăm của phương án đầu trừ phương án sau.

| Preperiod 2026 | Chỉ tiêu | Chênh | Khoảng 95% riêng | p Holm |
|---|---|---:|---:|---:|
| VT − P6 | Biến động | −2,948 | [−5,051, −0,976] | 0,172 |
| VT − FIXED | Lợi nhuận | −5,617 | [−9,403, −2,610] | 0,192 |
| VT − P2_MATCH | Lợi nhuận | +0,046 | [−0,132, +0,242] | 1,000 |
| COST − MV | Lợi nhuận | +3,130 | [+0,658, +5,446] | 0,455 |
| COST − P6 | Lợi nhuận | +0,971 | [−8,914, +8,924] | 1,000 |

Không phép nào trong 40 kiểm định chính năm 2026 đạt 5% sau Holm. Khoảng riêng có thể không chứa 0 trong khi p đã hiệu chỉnh vẫn trên 0,05. Với khối 5 phiên, VT giảm biến động so với P6 ở cả hai rổ, p Holm 0,031 và 0,024. Với khối 10 là 0,172 và 0,096, khối 20 là 0,576 và 0,429. Năm 2025, COST giảm biến động so với P6 có ý nghĩa ở cả hai rổ với khối 10, nhưng lợi nhuận cùng giảm. Không có phép thử lợi nhuận nào đạt 5% sau Holm trong cả 240 dòng. Không cặp nào đạt toàn bộ tiêu chí sàng lọc. Chưa kiểm định trực tiếp FIXED với P1 trong thiết kế đã khóa.

## 6. Đề xuất Giai đoạn G

1. **Khóa đối chứng trước khi tối ưu tiếp.** Đo riêng P0 chia đều mua và giữ, P0 tái cân bằng, chỉ số cùng rổ nếu có trọng số phù hợp và VN-Index. Tách ảnh hưởng phạm vi mã, ngành, tỷ trọng và chi phí. Không đổi rổ dựa trên người thắng năm 2026.
2. **Đo giá trị tăng thêm của tin.** Cho P1, P2 và P6 dùng cùng tỷ lệ cổ phiếu cố định và cùng lịch, thêm một đối chứng chỉ dựa vào giá để quyết định ngân sách tiền mặt. Giữ quy tắc so sánh cố định trước khi có dữ liệu mới. Dùng chia cửa sổ theo thời gian trên phần phát triển để nghiên cứu hiệu chỉnh dự báo biến động, đo riêng qua đêm và trong phiên.
3. **Kiểm tra khả năng thực thi.** So sánh lịch tuần với lịch ngày giới hạn giao dịch, thêm trần tỷ trọng cứng khi bán được, mô phỏng lô, thanh toán và trượt giá. Kiểm tra lại trường hợp không thể vừa giữ trần vừa giữ giới hạn giao dịch.
4. **Kiểm chứng tương lai.** Đóng băng một ứng viên và đối chứng, đặt trước ngưỡng lợi nhuận chấp nhận khi giảm rủi ro. Lưu dữ liệu và dấu thời gian độc lập trước mở cửa, chấm 126 phiên mới như lần rà soát đầu tiên. Báo riêng sai số bám mục tiêu, lỗ ở đuôi phân phối, drawdown, phí và chênh sau phí. Trạng thái hiện tại là PENDING_126_SESSIONS.

## Tái lập

Giữ tệp Notebook F đã chạy trong dist. Từ gốc repo dùng Python có NumPy, pandas và Matplotlib. Hai lệnh chỉ phân tích dữ liệu đã lưu, không thực thi mã lấy từ ZIP.

```bash
python3 reports/risk/results/audit.py ~/Downloads/VieVolatility-Risk-Results.zip
python3 reports/risk/results/figure.py
```
