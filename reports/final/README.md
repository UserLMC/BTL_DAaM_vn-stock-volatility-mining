# VieVolatility · Kết luận hai câu hỏi nghiên cứu

**Dự báo.** Trên rổ chính Preperiod năm 2026, dùng xác suất khía cạnh do PhoBERT trích xuất khi có tin mới giúp giảm sai số QLIKE 0,479% so với mô hình đã biết số tin và 0,829% so với ST-GAT chỉ dùng giá và đồ thị. Đóng góp riêng so với đếm tin đạt ý nghĩa thống kê ở rổ và kỳ này. Ba tổ hợp rổ và kỳ còn lại cùng chiều, chưa đạt ngưỡng sau hiệu chỉnh.

**Đầu tư.** Trong mô phỏng 2026, quy tắc quản trị vốn giảm biến động và giảm lỗ so với mua giữ cùng rổ. Lợi nhuận sau phí vẫn thấp hơn VN-Index trong cả hai kỳ chính. Khi giữ cùng quy tắc tiền mặt, chưa có bằng chứng PhoBERT làm tăng lợi nhuận. Không chiến lược ứng viên nào được phê duyệt giao dịch thật.

![Chênh lệch giữa hai nhánh có và không có xác suất khía cạnh](phobert.png)

## 1. PhoBERT đóng góp gì cho dự báo?

Mục tiêu là mức dao động trong phiên kế tiếp, đo bằng Garman–Klass từ bốn giá mở, cao, thấp, đóng cửa. Dự báo lớn chỉ báo mức dao động lớn. Giá có thể tăng hoặc giảm. Thước đo chính là QLIKE, càng thấp càng tốt.

- **P2** dùng ST-GAT với dữ liệu thị trường và đồ thị. **P3** thêm số tin. **P4** thêm xác suất xuất hiện của 8 khía cạnh từ PhoBERT U vào đầu vào của P3.
- **P5** dùng P3 khi mã có tin mới, còn lại dùng P2. **P6** dùng P4 với cùng điều kiện, còn lại dùng P2. So sánh P6 với P5 kiểm soát cả việc đếm tin lẫn quy tắc chuyển nhánh. P6 so với P2 đo tổng lợi ích từ tin.
- Nhánh U-P dùng xác suất chủ đề khi suy luận từ tiêu đề. Kết quả này chưa kiểm chứng riêng đóng góp của hướng cảm xúc, thang cường độ, toàn văn, PDF hay OCR. Xem [đặc trưng và cách chọn mô hình](../stgat_final/README.md) và [giao thức kiểm chứng 2026](../event_gated/results/README.md).

| Rổ và kỳ | P2 | P5 | P6 | Giảm so với P2 | Giảm so với P5 | p Holm P6 so với P5 |
|---|---:|---:|---:|---:|---:|---:|
| Preperiod 2025 | 0,691305 | 0,688898 | **0,683877** | 1,075% | 0,729% | 0,3921 |
| Preperiod 2026 | 0,608913 | 0,606771 | **0,603863** | 0,829% | 0,479% | **0,0132** |
| Study 2025 | 0,665203 | 0,663872 | **0,661644** | 0,535% | 0,336% | 1,0000 |
| Study 2026 | 0,549150 | 0,548161 | **0,547166** | 0,361% | 0,181% | 1,0000 |

**Kết quả ổn định nhất là số tin kết hợp quy tắc chuyển nhánh.** P5 giảm QLIKE so với P2 ở cả 4 tổ hợp, p Holm 0,0240 năm 2025 và 0,0132 năm 2026. Riêng phần thông tin ngữ nghĩa thêm vào có tác dụng rõ nhất ở Preperiod 2026. Khi bỏ điều kiện có tin mới và so P4 với P3, không tổ hợp nào đạt ngưỡng 5% sau Holm. Chưa có kiểm định trực tiếp về tương tác giữa điều kiện có tin và loại đặc trưng.

### Đọc kỹ rổ chính năm 2026

- Có 2.077 trong 6.983 cặp mã–phiên đủ giá có tin mới. Tại các ô này, QLIKE từ 0,702684 xuống 0,692908, giảm **1,391%**. Khi không có tin mới, P5 và P6 trả cùng một dự báo theo thiết kế, nên hiệu ứng toàn rổ nhỏ hơn.
- Chênh QLIKE theo ngày −0,002905, khoảng bootstrap 95% riêng [−0,004259, −0,001619]. p Holm 0,0132 ở cả ba độ dài khối 5, 10 và 20 phiên. Tính mô tả, P6 tốt hơn P5 ở 130/233 phiên, 12/12 tháng quan sát và 23/30 mã. Khi lần lượt bỏ từng mã khỏi phép tính điểm, chênh lệch trung bình vẫn âm. Study chỉ có 7/12 tháng và 16/30 mã cùng chiều.
- RMSE của P6 là 0,009574, thấp hơn P5 ở mức 0,009580 và P2 ở mức 0,009585. MAE của P6 là 0,006619, cao hơn P5 ở mức 0,006612 và P2 ở mức 0,006610. Kết luận ưu tiên P6 gắn với QLIKE, không áp dụng cho mọi chỉ số sai số.
- Tỷ lệ giảm sai số không phải tỷ lệ dự đoán đúng giá, xác suất sinh lời hay lợi suất.

[Bảng điểm và nhóm có tin](forecast.csv) · [Độ ổn định theo mã, tháng](robustness.csv) · [Kiểm định chính](tests.csv)

## 2. Dự báo tốt hơn có giúp đầu tư hiệu quả hơn?

Mỗi kỳ bắt đầu với 100 triệu đồng. Kịch bản chính khớp theo giá mở cửa, cho phép phần lẻ và thanh toán ngay, phí 0,10% mỗi chiều kể cả lệnh đầu. Tiền mặt lãi 0%. Giá trị cuối kỳ chưa trừ chi phí thanh lý. Biến động được năm hóa, lợi nhuận là của cả kỳ. VN-Index là chỉ số giá tham chiếu khác phạm vi, không trừ phí. P6_COST là ứng viên đã chọn trước lần chạy G, áp dụng mục tiêu biến động 15%, làm mượt tỷ trọng cổ phiếu và hạn chế giao dịch.

| Preperiod | Lãi ròng 2025 | Lãi ròng 2026 | Biến động 2026 | Sụt giảm tối đa 2026 |
|---|---:|---:|---:|---:|
| VN-Index | +36,54% | −16,97% | 19,12% | 18,51% |
| Mua giữ chia đều | +18,06% | −31,98% | 20,82% | 32,37% |
| Chia đều tái cân bằng | +17,64% | −31,50% | 21,15% | 31,84% |
| Cân bằng theo 11 nhóm ICB | +8,46% | −37,40% | 21,33% | 38,66% |
| P1_COST · biến động lịch sử | +7,06% | −25,93% | 12,28% | 26,01% |
| P2_COST · ST-GAT theo giá | +3,78% | −26,11% | 12,09% | 26,24% |
| P5_COST · đếm tin có điều kiện | +3,81% | −26,12% | 12,09% | 26,24% |
| **P6_COST · PhoBERT có điều kiện** | **+3,87%** | **−26,16%** | **12,10%** | **26,29%** |
| P6_FIXED · tỷ lệ vốn cố định | +10,95% | −28,12% | 17,95% | 28,50% |

### Giá trị tăng thêm của PhoBERT sau phí

| Chênh lệch P6 trừ P5, điểm phần trăm | Preperiod 2025 | Preperiod 2026 | Study 2025 | Study 2026 |
|---|---:|---:|---:|---:|
| Cùng tỷ lệ vốn cố định | +0,024 | +0,029 | −0,089 | +0,025 |
| Cùng tỷ lệ động do P1 xác định | +0,072 | +0,017 | −0,058 | +0,016 |
| Mỗi nhánh tự quản trị vốn và hạn chế giao dịch | +0,059 | −0,041 | −0,089 | −0,024 |

Preperiod 2026, giữ cố định tỷ lệ cổ phiếu giúp cô lập tác dụng của phân bổ giữa các mã. Chênh lệch chỉ khoảng **+29.083 đồng** trên 100 triệu với khoảng 95% riêng từ −111.481 đến +179.268 đồng. Khi để cả hai nhánh tự điều chỉnh, thay phân bổ giữa các mã đóng góp +0,0106 điểm, thay ngân sách góp −0,0515 điểm, tương tác −0,0002 điểm. Tổng cộng gần **−41.010 đồng**. Đây là phân rã trong mô phỏng, chưa xác định tác động nhân quả.

**Không có phép so sánh lợi nhuận nào trong 56 phép chính đạt 5% sau Holm.** Kết luận này vẫn giữ ở khối 5 và 20 phiên. Chưa thể khẳng định hai cách đầu tư tương đương. Biên không thua kém 1 điểm phần trăm của P6_COST so với P6_FIXED cũng chưa được xác nhận ở cả bốn tổ hợp. So sánh P6_COST với P1_COST cho lợi nhuận thấp hơn 3,187 điểm năm 2025 và 0,232 điểm năm 2026 trên rổ chính.

### Quản trị rủi ro có ích đến đâu?

- **Cùng P6, tách riêng VT mới và cũ.** Biến động năm hóa giảm từ 20,58% xuống 17,12% năm 2025 và từ 17,57% xuống 12,04% năm 2026, p Holm 0,0132 ở cả hai kỳ. Tuy vậy, sai số bám mục tiêu trên cửa sổ 21 phiên từ 6,78 xuống 5,39 điểm năm 2025 nhưng từ 4,55 tăng lên 4,83 điểm năm 2026. Giảm dao động không luôn đồng nghĩa bám sát mức 15%.
- **So với tỷ lệ vốn cố định.** Năm 2026, P6_COST giảm biến động 5,847 điểm (p Holm 0,0132), giảm sụt tối đa 2,21 điểm, giảm lỗ bình quân 5% phiên xấu nhất từ 2,73% xuống 2,04%. Lợi nhuận cao hơn 1,956 điểm, khoảng 95% riêng [−8,784, +8,828]. Tiền mặt bình quân tăng từ 12,49% lên 36,38%. Năm 2025, P6_COST có biến động cao hơn 3,902 điểm, lợi nhuận thấp hơn 7,073 điểm. Tỷ lệ cố định thay đổi theo thiết kế, 60% cổ phiếu năm 2025 và 87,52% năm 2026 trên rổ chính.
- **So với thị trường.** Năm 2026, P6_COST giảm lỗ 5,824 điểm so với mua giữ nhưng vẫn kém VN-Index 9,189 điểm. Năm 2025 kém chỉ số 32,663 điểm. Ngay trước phí, riêng mua giữ rổ 30 mã đã kém VN-Index 14,945 điểm năm 2026 và 18,359 điểm năm 2025. Khoảng cách liên quan cả lựa chọn rổ và cách tính chỉ số. Không đủ lịch sử vốn hóa để tạo đối chứng vốn hóa cùng rổ.
- **Độ nhạy với phí.** Preperiod 2026, P6_COST đạt −24,91% khi miễn phí, −26,16% ở 10 bps và −28,60% ở 30 bps mỗi chiều. Tái cân bằng tuần đạt −26,35% và giảm phí từ 1,481 triệu xuống 0,485 triệu. Năm 2025, lịch tuần đạt +12,46%. Những tình huống này dùng để kiểm tra độ nhạy, không chọn lại người thắng sau khi xem kết quả.

### Vì sao mô phỏng lô 100 trông có vẻ tốt hơn?

Với 100 triệu, lô 100 và thanh toán T+2,5, P6_COST còn 118,16 triệu năm 2025 và 86,39 triệu năm 2026. Hai kỳ bắt đầu lại độc lập. Tỷ lệ tiền mặt trung bình lần lượt là 49,66% và 60,41%. **P2_COST, P5_COST và P6_COST có chuỗi lợi suất giống hệt từng phiên ở cả hai rổ và hai kỳ** trong kịch bản này. Vì vậy không thể gán kết quả đó cho PhoBERT.

Lô tối thiểu làm mất nhiều chênh lệch tỷ trọng nhỏ. Với cùng giả định phí, thanh khoản, thanh toán và vốn 100 triệu nhưng cho phép giao dịch lẻ, P6_COST năm 2026 đạt −27,20% và giữ 37,32% tiền mặt. Với vốn 1 tỷ và lô 100, P6_COST đạt −25,52%, chênh P5_COST +0,084 điểm ở Preperiod nhưng −0,241 điểm ở Study. Kịch bản lô chỉ xấp xỉ giao dịch bằng giá thô và lợi suất điều chỉnh, chưa có sổ đầy đủ cho mọi quyền cổ đông hoặc khả năng khớp thực tế.

[Bảng chính](comparison.csv) · [Phân rã lãi ròng và rủi ro](attribution.csv) · [Khoảng cách với chỉ số](bridge.csv) · [Độ nhạy](sensitivity.csv) · [Đối chiếu lợi suất theo lô](execution.csv)

## 3. Phạm vi kết luận và khả năng tái lập

- Preperiod được chọn từ trước giai đoạn nghiên cứu. Study dùng kiểm tra độ nhạy và trùng 25/30 mã. Hai kỳ gồm 212 phiên từ 03/03 đến 31/12/2025 và 233 phiên từ 19/01 đến 25/12/2026. Cả hai kỳ đã được xem. G dùng lại dự báo D nên không tạo mẫu độc lập mới. Tin 2026 thu thập hồi cứu theo thời điểm công bố lưu trên nguồn, chưa chứng minh phiên bản sẵn có thực tế trước mở cửa. Kiểm chứng 126 phiên mới còn chờ dữ liệu.
- QLIKE mô tả tính bình quân từng cặp mã–phiên hợp lệ. Kiểm định lấy trung bình theo ngày, vì thế chênh lệch có thể hơi khác khi có ô thiếu. Kết quả Kaggle dùng 5.000 mẫu bootstrap ghép theo khối tròn, chính 10 phiên, nhạy cảm 5 và 20. Holm hiệu chỉnh 66 phép trong mỗi kỳ và độ dài khối. Khoảng 95% riêng chưa hiệu chỉnh. Báo cáo D5 trước đây dùng nhóm kiểm định nhỏ hơn.
- Đã đối chiếu 55 mã băm trong ZIP, CRC, mã nguồn, đầu vào Notebook, 170 dòng kiểm tra, 2.236 dòng kịch bản với dữ liệu Dashboard, 37.380 dòng danh mục chính theo ngày, 60 dòng dự báo và chênh lệch cùng p Holm của 396 dòng kiểm định. Tính lại chỉ tiêu từ chuỗi lợi suất của ba kịch bản có lưu chuỗi riêng. Phần kiểm tra dùng các p gốc đã xuất, không lấy mẫu bootstrap lại. Không chạy lại mô hình hoặc backtest. Mã kiểm tra chỉ đọc dữ liệu, không thực thi chương trình từ ZIP.

Từ gốc dự án với Notebook riêng tư còn trong dist, chạy hai lệnh dưới đây để tái tạo các bảng và hình minh họa.

```bash
python3 reports/final/audit.py ~/Downloads/VieVolatility-Final-Results.zip
python3 reports/final/figure.py
```
