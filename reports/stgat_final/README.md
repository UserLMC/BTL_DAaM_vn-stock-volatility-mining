# VieVolatility · Đánh giá ST-GAT Final sau D1–D3

> Kết quả tại thời điểm chọn mô hình. Bước tiếp theo đã được đánh giá trong [kiểm chứng 2026](../event_gated/results/README.md).

**Giữ M0 theo quy tắc chọn đã khóa. Ưu tiên kiểm chứng U-P khi có tin mới.** U-P dẫn đầu sáu cấu hình chính về QLIKE và RMSE trên Test ở cả hai rổ. Lợi thế QLIKE so với M0 chỉ khoảng 0,31–0,48% và còn phụ thuộc giai đoạn. Chưa có bằng chứng đủ mạnh để thay M0 trong dự báo chính.

![So sánh từng cặp và ảnh hưởng của thời điểm có tin](comparison.png)

## 1. Độ tin cậy của đầu ra

- Hai ZIP đọc được toàn bộ, gồm 227 mục Results và 9 mục Resume. Mã băm của hai phần logits và sáu cửa sổ lưu trong Resume khớp Results. Mã giao thức khớp Notebook, mã đã đóng gói và manifest đầu vào. Có 90 tệp trọng số cho các lượt huấn luyện cuối. Không nạp trọng số hay train lại.
- Có 270 lượt Validation × 40 epoch, tương ứng 10.800 dòng. Kiểm tra khóa chọn cấu hình và epoch, lịch chia tập, số tin trên từng mã và phiên, hệ số chuẩn hóa tin của từng cửa sổ. Tính lại QLIKE, RMSE, MAE từ 90 bảng dự báo, mỗi bảng cùng 6.360 cặp ngày–mã trong rổ. Tất cả khớp. Tái tạo được cả 9 kiểm định theo thiết kế.
- Kaggle báo khớp 100% nhãn dự đoán cũ với bản chạy lại C trên 121 bài và U/W trên 1.100 bài ở hai chế độ. Đây là kiểm tra tái lập đầu ra. Chất lượng nhãn thực cần đối chiếu chuyên gia.
- Hai rổ dùng chung 25/30 mã và trùng ngày. Chúng cung cấp hai góc nhìn có phụ thuộc. Giai đoạn Test đã dùng trong các vòng trước. Đợt này dùng đồ thị ngành tĩnh và lịch Train từ 14/05/2024. Cần giữ đúng thiết kế này khi so sánh, tránh trộn với các báo cáo đồ thị động và Train dài từ 2020.

## 2. So sánh sáu cấu hình chính

Mỗi ô là QLIKE trung bình, càng thấp càng tốt. Validation lấy đều ba cửa sổ và năm seed. Test lấy trung bình điểm của năm seed từ 03/03 đến 31/12/2025. Các nhánh trong cùng rổ dùng chung epoch được chọn bằng M0.

| Dữ liệu | Study Val | Study Test | Preperiod Val | Preperiod Test |
|---|---:|---:|---:|---:|
| M0 · giá và đồ thị | **0,442450** | 0,674621 | **0,464789** | 0,699329 |
| M1 · thêm số sự kiện | 0,442666 | 0,674193 | 0,464986 | 0,698145 |
| C · thêm điểm mềm PhoBERT cũ | 0,444939 | 0,677525 | 0,467230 | 0,697534 |
| U-P · U nhận diện 8 khía cạnh | 0,444761 | **0,672520** | 0,467689 | **0,696001** |
| U-S · thêm hướng và cường độ | 0,445049 | 0,673133 | 0,468202 | 0,697229 |
| W-S · như U-S với trọng số lớp | 0,444777 | 0,673496 | 0,467892 | 0,697708 |

Mọi nhánh NLP đều có số tin như M1. U-S và W-S thêm hướng cùng cường độ cho EARNINGS và BUSINESS_OUTLOOK. Sáu cấu hình chính dùng tiêu đề khi suy luận. U và W từng được huấn luyện với ngữ cảnh.

**Validation.** Study khóa epoch 25 và Preperiod khóa epoch 16. M0 đứng đầu cả hai. Trong nhóm NLP, Study chọn U-P và Preperiod chọn C. Nếu cho chọn epoch riêng, M0 vẫn đứng đầu QLIKE cả hai. So với M0, U-P tốt hơn ở tháng 9–10/2024 nhưng kém ở cả hai cửa sổ sau trên mỗi rổ.

| Δ QLIKE của U-P so với M0 | 9–10/2024 | 11–12/2024 | 1–2/2025 |
|---|---:|---:|---:|
| Study | −0,001632 | +0,004227 | +0,004338 |
| Preperiod | −0,001089 | +0,006637 | +0,003153 |

**Test.** U-P giảm QLIKE so với M1 lần lượt 0,248% và 0,307%. RMSE của U-P đạt 0,010447 và 0,010563. MAE thấp nhất thuộc U-P ở Study (0,006932), C ở Preperiod (0,007102). MAE Preperiod của U-P cao hơn M0 khoảng 0,00000041. Chênh lệch nhỏ và thứ tự phụ thuộc thước đo.

**Độ ổn định.** So với M0, U-P có QLIKE thấp hơn ở 5/5 và 4/5 seed, 21/30 và 24/30 mã, 6/10 và 7/10 tháng nhưng chỉ 105/212 và 100/212 phiên. Bỏ lần lượt một seed vẫn giữ lợi thế trung bình. Bỏ riêng tháng 4, chênh lệch còn −0,000738 và −0,000773. 10% cặp ngày–mã có biến động thực tế cao nhất đóng góp gần như toàn bộ lợi thế ròng. Chỉ biết nhóm này sau khi phiên kết thúc, nên không thể dùng nó làm điều kiện phát dự báo.

## 3. PhoBERT U và W có ích đến đâu?

- **Nhận diện chủ đề.** U-P tốt hơn C trên Test ở cả năm seed mỗi rổ. C khác cả mô hình, cách huấn luyện, tập đặc trưng và số checkpoint. Không thể quy toàn bộ khác biệt cho việc gán lại nhãn. U-P so với M1 giúp đo giá trị bổ sung của xác suất khía cạnh sau khi đã có số tin.
- **Chiều và cường độ.** U-S cao hơn U-P 0,000614 ở Study và 0,001228 ở Preperiod. U-S chỉ thắng 1/5 và 0/5 seed. Hai tín hiệu được thêm cùng lúc nên chưa thể tách riêng tác động từng tín hiệu. Tăng hoặc giảm lợi nhuận doanh nghiệp đều có thể đi kèm biến động mạnh. Mô hình dự báo độ lớn biến động, không dự báo chiều giá.
- **Trọng số lớp.** W-S cao hơn U-S 0,000363 và 0,000480. Trong [đánh giá PhoBERT trước](../phobert_final/results/README.md), W có Macro-F1 cao hơn U trên Natural và Challenge theo nhãn Qwen. Chất lượng phân lớp và chất lượng dự báo biến động là hai câu hỏi khác nhau. Chưa có W-P nên chưa biết W có cạnh tranh được với U nếu chỉ dùng xác suất hiện diện.
- **Hiệu chỉnh.** Trên chính tập hiệu chỉnh tiêu đề, Brier hiện diện trung bình của U là 0,295 và W là 0,341. Với nhãn ngữ cảnh tương ứng là 0,159 và 0,202. Brier thấp hơn tốt hơn. Không so trực tiếp hai nguồn do bộ nhãn khác nhau. Cả sáu đầu cảm xúc ngữ cảnh đều chọn nhiệt độ 4, mức cao nhất thử nghiệm. Nên kiểm tra độ tin cậy của cực tính trước khi mở rộng thang nhãn.
- **Văn bản bổ sung.** Có cửa sổ tài liệu ở 3.620/5.349 sự kiện Study và 3.607/5.126 Preperiod. U-P dùng ngữ cảnh giảm QLIKE 0,000383 tại Study nhưng tăng 0,000116 tại Preperiod. U-S giảm 0,000792 và 0,000058. W-S giảm 0,000653 và tăng 0,000024. Cả sáu khoảng 95% thăm dò đều chứa 0. Đầu vào là trích đoạn và tập hiệu chỉnh thay đổi cùng đầu vào. Đây chưa phải phép đo riêng tác dụng của PDF hoặc OCR.

## 4. Độ chắc chắn của kết luận

Lấy mẫu lại 5.000 lần theo khối 10 phiên, giữ chung ngày cho mọi mã và seed. Khoảng dưới đây là khoảng từng cặp, chưa điều chỉnh. **Không cặp nào trong 9 phép thử định trước đạt ngưỡng 5% sau hiệu chỉnh Holm.** Chênh lệch nhỏ nhất về p là U-S so với U-P ở Preperiod, p thô 0,021 và p Holm 0,189, theo hướng U-S kém hơn.

| So sánh | Study, khoảng 95% của Δ QLIKE | Preperiod, khoảng 95% của Δ QLIKE |
|---|---:|---:|
| U-P trừ M0 | [−0,005165 · +0,000759] | [−0,008213 · +0,000620]¹ |
| U-P trừ M1 | [−0,004334 · +0,000900] | [−0,006240 · +0,001212] |
| U-S trừ U-P | [−0,000378 · +0,001677] | [+0,000328 · +0,002377] |
| W-S trừ U-S | [−0,000270 · +0,001199] | [−0,000142 · +0,001260] |

¹ C được chọn làm ứng viên NLP của Preperiod nên U-P so với M0 tại rổ này là phép tính bổ sung. Các hàng planned=False trong bảng dữ liệu đều là thăm dò. Bootstrap phiên không bao quát hết biến thiên khi train lại.

## 5. Phát hiện thăm dò và bước kế tiếp

Tin mới nghĩa là sự kiện được tính vào dòng đầu vào mới nhất của mã sau khi lùi một phiên theo lịch. Nhóm chỉ có tin cũ gồm chín dòng trước trong cửa sổ 10 phiên. Δ âm có lợi cho U-P.

| U-P trừ M0 | Study, số cặp | Study, Δ | Preperiod, số cặp | Preperiod, Δ |
|---|---:|---:|---:|---:|
| Có tin mới | 1.881 | −0,010739 | 1.852 | −0,025362 |
| Chỉ có tin cũ | 3.779 | +0,001133 | 3.852 | +0,005578 |
| Không có tin trong 10 phiên | 700 | +0,003649 | 656 | +0,006587 |

Thử ghép lại dự báo từng seed theo điều kiện có thể quan sát trước giờ mở cửa. Nếu mã có tin mới thì dùng U-P, còn lại dùng M0. Làm tương tự với M1 để tách giá trị của NLP khỏi tác dụng của việc đổi mô hình. Không huấn luyện thêm.

| Quy tắc | Study | Preperiod |
|---|---:|---:|
| Luôn M0 | 0,674621 | 0,699329 |
| Luôn U-P | 0,672520 | 0,696001 |
| Có tin dùng M1 | 0,673327 | 0,696893 |
| Có tin dùng U-P | **0,671445** | **0,691943** |

Quy tắc U-P giảm QLIKE 0,471% và 1,056% so với M0, giảm 0,280% và 0,710% so với quy tắc dùng M1. Thắng M0 ở 8/10 và 10/10 tháng, cả 5 seed trên mỗi rổ. Nếu lấy trung bình dự báo năm seed trước khi chấm, quy tắc U-P đạt 0,661644 và 0,683877 so với M0 tổ hợp 0,665203 và 0,691305. Cần so cùng cách tổ hợp. Những quy tắc này được nghĩ ra sau khi xem Test, nên chưa thể tuyên bố hiệu quả ngoài mẫu.

1. **Khóa thử nghiệm tiếp theo.** Ưu tiên Preperiod vì rổ được chọn theo thanh khoản trước giai đoạn nghiên cứu. Giữ Study để kiểm tra độ nhạy. Dùng bốn phương án trên, cùng phương pháp gộp seed. Đặt hai so sánh chính là quy tắc U-P với M0 và với quy tắc M1. Chốt trước khoảng đánh giá mới, lấy mọi phiên đủ điều kiện sau ngày khóa. Ghi thời điểm lần đầu hệ thống nhận được tin và lưu phiên bản tiêu đề. Có 357/6.042 tin thiếu ngày sửa và 4.227 tin ghi giờ 00:00:00. Tính trễ theo ngày chưa chứng minh được phiên bản lịch sử.
2. **Tránh lặp lại toàn bộ vòng train.** Có thể tính lại dự báo cho các cửa sổ Validation bằng checkpoint được huấn luyện lại đúng lịch nếu cần phân tích lịch sử, vì ZIP chỉ lưu điểm tổng hợp của Validation. Ưu tiên dùng checkpoint cuối đã có để thu thập dự báo mới. Chỉ thử W-P nếu cần trả lời riêng câu hỏi về trọng số lớp.
3. **Tách đánh giá danh mục.** Sau khi khóa quy tắc, giữ cùng rổ, lịch tái cân bằng, giới hạn tỷ trọng, phí và giả định khớp lệnh. So sánh biến động thực tế, lợi nhuận sau phí, sụt giảm tối đa và vòng quay với M0, M1 và chia đều. Cần dữ liệu lợi suất và giá thực hiện. QLIKE giảm 1% không tương đương lợi nhuận tăng 1%.

## Tệp kiểm chứng

[Điểm tổng hợp](comparison.csv) · [Cửa sổ](folds.csv) · [Seed](seeds.csv) · [Tháng](months.csv) · [Kiểm định](paired.csv) · [Nhóm quan sát](subsets.csv) · [Quy tắc có tin](routing.csv) · [Tổ hợp](ensemble.csv) · [Hiệu chỉnh](calibration.csv) · [Độ phủ](coverage.csv)

Chạy từ thư mục gốc với hai ZIP và gói Inputs gốc trong dist. Mã kiểm tra chỉ đọc tệp dữ liệu và đối chiếu mã băm, không thực thi mã trong ZIP.

```bash
python3 reports/stgat_final/analyze.py ~/Downloads/VieVolatility-ST-GAT-Final-Results.zip ~/Downloads/VieVolatility-ST-GAT-Final-Resume.zip
python3 reports/stgat_final/figure.py
```
