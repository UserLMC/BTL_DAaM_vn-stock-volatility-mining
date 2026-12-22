# Giai đoạn 4 • Tác động của tin tức và đồ thị lên dự báo biến động

## Câu hỏi thực nghiệm

Trước giờ mở cửa, liệu tin tức đã công bố và quan hệ giữa các mã có giúp dự báo biến động ngày tốt hơn? Dùng [quy ước đánh giá](../evaluation_protocol.md) trên hai rổ. Study phục vụ khảo sát. Preperiod chọn mã bằng thanh khoản 2019 để giảm thiên lệch nhìn trước. Hai rổ có 25 mã chung, nên kết quả trên hai rổ có liên hệ với nhau.

## Kết quả trên hai rổ

**Không có cặp nào trong 22 phép so sánh đạt ngưỡng 5% sau hiệu chỉnh Holm.** Giá trị p đã hiệu chỉnh nhỏ nhất là 0,1275 khi so đồ thị hỗn hợp với ICB trên Study, cùng dùng đủ tin. Kết quả chưa đủ để khẳng định cấu hình nào vượt trội ổn định, cũng chưa chứng minh chúng tương đương.

QLIKE trung bình ba seed, càng thấp càng tốt. In đậm cấu hình được chọn theo Validation của từng rổ.

| Cấu hình | Study Validation | Study Test | Preperiod Validation | Preperiod Test |
|---|---:|---:|---:|---:|
| `static` | 0,398063 | 0,542690 | 0,418736 | 0,570287 |
| `full` | 0,398166 | 0,542882 | 0,418807 | 0,570015 |
| `price` | 0,401770 | 0,537805 | 0,421784 | 0,570653 |
| `price_news` | 0,401952 | 0,538013 | 0,421834 | 0,570467 |
| `dynamic` | 0,400517 | 0,536509 | 0,419218 | 0,568840 |
| `mixed` | 0,398315 | 0,538125 | **0,418492** | 0,569122 |
| `volume` | 0,398182 | 0,542694 | 0,418793 | 0,569799 |
| `sentiment` | **0,398049** | 0,542917 | 0,418734 | 0,570461 |
| `ungated` | 0,398197 | 0,543154 | 0,418964 | 0,570368 |

**Chọn mô hình.** Theo Validation, Study chọn ICB với bốn điểm cảm xúc, chỉ hơn ICB không tin khoảng 0,000014. Preperiod chọn đồ thị hỗn hợp với đầy đủ tin. Đây là ứng viên cho backtest tiếp theo. Đồ thị động thuần có QLIKE Test thấp nhất ở cả hai rổ nhưng đứng sau các ứng viên này trên Validation. Không dùng Test để đổi cấu hình của Radar.

**Tin tức.** Khi thêm đủ tám kênh vào ICB, QLIKE Test tăng 0,000192 trên Study (giảm ở 1/3 seed) và giảm 0,000272 trên Preperiod (giảm ở 3/3 seed). Khoảng tin cậy 95% lần lượt là [−0,000914, 0,001277] và [−0,000948, 0,000394]. Riêng seed 42 tái lập 12.720 dự báo Test Giai đoạn 3 với sai lệch tuyệt đối dưới 10⁻¹⁵.

**Vì sao tác động trung bình nhỏ?** Với tin trực tiếp, QLIKE giảm 0,001231 trên 1.883 cặp ngày–mã Study và 0,002357 trên 1.858 cặp Preperiod. Trên phần còn lại, QLIKE tăng lần lượt 0,000790 và 0,000588. Hai nhóm có tác động trái chiều. Điểm suy giảm từ quá khứ và ngành vẫn tồn tại khi không có tin trực tiếp. Cần thử riêng cơ chế này trên dữ liệu mới trước khi quy nguyên nhân cho nó.

**Cảm xúc và cổng kết hợp.** Khi chỉ thêm bốn điểm cảm xúc vào ICB, QLIKE Test tăng nhẹ ở cả hai rổ. Trên Preperiod, chỉ dùng lượng tin đạt 0,569799 so với 0,570015 khi dùng đủ tin. Cổng học được giúp giảm QLIKE trung bình so với cộng trực tiếp ở cả hai rổ, nhưng khác biệt chưa đạt ý nghĩa thống kê. Chất lượng [nhãn ABSA](../absa/README.md) và số seed còn hạn chế.

![QLIKE từng seed](seeds.png)

![Chênh lệch và khoảng tin cậy từng cặp](effects.png)

## Thiết kế đối chứng

Cả chín cấu hình đều nhận giá và dùng cùng kiến trúc GRU, GAT, biến HAR và hệ số riêng từng mã. Với ma trận đơn vị, mỗi mã chỉ nhìn thấy chính nó trong GAT. Các lớp và số tham số nhánh giá được giữ nguyên để cô lập tác động của các cạnh nối mã. Đây là đối chứng không truyền tin giữa các mã. Baseline GRU riêng nằm trong [bảng mô hình giá](../baseline_metrics.csv).

| Mã trong CSV | Đồ thị | Kênh tin | Cách kết hợp |
|---|---|---|---|
| `price` | Đơn vị | Không | — |
| `price_news` | Đơn vị | Đủ 8 | Cổng học được |
| `static` | ICB | Không | — |
| `full` | ICB | Đủ 8 | Cổng học được |
| `dynamic` | Lan truyền động | Đủ 8 | Cổng học được |
| `mixed` | 50% ICB và 50% động | Đủ 8 | Cổng học được |
| `volume` | ICB | log(1 + số tin), cú sốc lượng tin, cờ có tin | Cổng học được |
| `sentiment` | ICB | 4 điểm cảm xúc PhoBERT | Cổng học được |
| `ungated` | ICB | Đủ 8 | Cộng trực tiếp tín hiệu sau phép chiếu và tanh |

Kênh thứ tám ngoài bốn điểm và ba biến lượng tin là độ phân tán của điểm cảm xúc. Vì thế, `full − volume` đo lợi ích bổ sung của cả cảm xúc và độ phân tán. Dùng `sentiment − static` để xem riêng bốn điểm cảm xúc. Giá trị 0 và cơ chế suy giảm điểm theo thời gian vẫn có thể phản ánh việc có tin. Đây là so sánh dự báo, không suy ra quan hệ nhân quả.

Đồ thị động lấy từ `A_spillover_sparse` của từng rổ, cửa sổ 30 phiên, Top-3, có cạnh tự nối. Đây là thiết lập lưu cùng tensor v2. Khi gamma bằng 1, thứ hạng các cửa sổ và Top-k đồng hạng nên chưa thể kết luận đây là cấu hình tốt nhất cho nhánh động. Tỷ lệ 50/50 được cố định trước khi chấm. Dữ liệu giá và đồ thị kết thúc ở phiên trước. [Tensor PhoBERT](../absa/README.md) đã dịch trễ một phiên, được đọc trực tiếp.

## Cách đọc số liệu

- Mỗi cấu hình được huấn luyện lại với seed 42, 123 và 2026. Các cặp dùng chung seed, thứ tự batch và khởi tạo nhánh giá. Giữ nguyên cách huấn luyện [Giai đoạn 3](../multimodal.md). Chọn epoch bằng QLIKE Validation thấp nhất, sau đó RMSE nếu bằng điểm. So sánh cấu hình theo trung bình Validation. Test chỉ dùng để báo cáo sau khi chọn epoch.
- Validation có 211 phiên từ 25/04/2024 đến 28/02/2025. Test có 212 phiên từ 03/03 đến 31/12/2025. Mỗi phiên giữ nguyên 30 mã. Chấm từng lần chạy rồi lấy trung bình và độ lệch chuẩn mẫu giữa ba seed. Không lấy trung bình dự báo trước khi tính lỗi.
- Với mỗi cặp, tính QLIKE ứng viên trừ QLIKE đối chứng trên từng mã, ngày và seed. Lấy trung bình theo mã và seed để còn 212 chênh lệch theo ngày. **Số âm có lợi cho ứng viên.** Cột `change_pct` chia chênh lệch cho QLIKE của đối chứng rồi nhân 100.
- Kiểm định Diebold–Mariano hai phía dùng xấp xỉ chuẩn với phương sai dài hạn Newey–West, trọng số Bartlett, độ trễ 5 phiên. Giả thuyết gốc là kỳ vọng chênh lệch bằng 0. Hiệu chỉnh Holm cho 11 cặp × 2 rổ, ngưỡng 5%. Dùng `p_holm` để kết luận. Không coi các mã hay seed là mẫu độc lập.
- Khoảng tin cậy 95% riêng từng cặp dùng phân vị bootstrap vòng tròn theo khối 10 phiên liên tiếp, lấy lại 10.000 mẫu, seed 2026. Các khoảng này chưa hiệu chỉnh đa kiểm định. Kết quả phản ánh biến thiên theo ngày với ba seed đã chạy. Các mô hình có thể lồng nhau và Test đã được xem ở Giai đoạn 3 nên đây là bằng chứng thăm dò.
- [Phân nhóm](segments.csv) tách ngày–mã có tin trực tiếp ở phiên nguồn và ngày–mã còn lại. Phép tách thứ hai dùng biến động phiên trước cao hơn phân vị 80% trên Train của chính mã đó. Hai cách chia độc lập về định nghĩa và có thể chồng lấp. Đây là thống kê mô tả.

## Chạy lại

Dùng Python 3.11 và `requirements-test.txt`. Các tensor đầu vào đã được lưu. Để tính lại bảng và vẽ hình từ dự báo đã lưu, chạy tại thư mục gốc.

```bash
python -m src.evaluation.ablation_stats
MPLBACKEND=Agg python -m src.evaluation.ablation_plots
python -m unittest discover -s tests -p test_ablation.py -v
```

Để huấn luyện lại từ đầu, chạy các lệnh sau. Mỗi lần chạy một seed sẽ tạo đủ chín cấu hình. Nếu bị gián đoạn, thêm `--resume` vào lệnh huấn luyện khi dữ liệu và cấu hình vẫn giữ nguyên. Tệp trung gian dưới `ablation/runs/` được loại khỏi Git. Lệnh tổng hợp kiểm tra đủ rổ, seed, ngày, mã và giá trị dự báo trước khi ghi bảng.

```bash
for cohort in study preperiod; do
  for seed in 42 123 2026; do
    STOCK_COHORT="$cohort" python -m src.evaluation.ablation --seed "$seed" || exit 1
  done
done
python -m src.evaluation.ablation_stats --from-runs
MPLBACKEND=Agg python -m src.evaluation.ablation_plots
```

[Dự báo Study](study.parquet) và [Preperiod](preperiod.parquet) lưu một dòng cho mỗi cấu hình, seed và ngày, gồm 30 cột dự báo theo mã. [Điểm từng lượt](metrics.csv), [điểm trung bình](summary.csv) và [kiểm định theo cặp](comparisons.csv) dùng cùng các mã cấu hình. Lần chạy gốc dùng PyTorch 2.2.2 trên CPU. Kết quả có thể thay đổi giữa phiên bản thư viện hoặc phần cứng.
