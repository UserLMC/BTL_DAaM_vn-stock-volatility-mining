# Giai đoạn 4 • Tác động của tin tức và đồ thị lên dự báo biến động

> Thí nghiệm đối chứng cho kiến trúc ban đầu. [So sánh ST-GAT Final](../stgat_final/README.md) sử dụng dữ liệu và lịch huấn luyện khác.

## Câu hỏi thực nghiệm

Trước giờ mở cửa, liệu tin tức đã công bố và quan hệ giữa các mã có giúp dự báo biến động ngày tốt hơn? Dùng [quy ước đánh giá](../evaluation_protocol.md) trên hai rổ. Study phục vụ khảo sát. Preperiod chọn mã bằng thanh khoản 2019 để giảm thiên lệch nhìn trước. Hai rổ có 25 mã chung, nên kết quả trên hai rổ có liên hệ với nhau.

## Kết quả trên hai rổ

**3 trong 22 so sánh đạt ngưỡng 5% sau hiệu chỉnh Holm.** Bảng dưới gồm các cặp đạt ngưỡng và hai đối chứng đồ thị của mỗi rổ. Chênh lệch được tính bằng QLIKE Test của ứng viên trừ đối chứng. Giá trị âm có lợi cho ứng viên.

| Rổ | Ứng viên | Đối chứng | Δ QLIKE | p Holm |
|---|---|---|---:|---:|
| Study | full | static | 0,004106 | 0,0154 |
| Study | dynamic | full | -0,003040 | 0,5033 |
| Study | mixed | full | -0,003933 | 0,0916 |
| Study | volume | static | 0,003970 | 0,0157 |
| Study | full | sentiment | 0,003928 | 0,0155 |
| Preperiod | dynamic | full | -0,004405 | 0,7532 |
| Preperiod | mixed | full | -0,002834 | 0,9196 |

QLIKE trung bình ba seed, càng thấp càng tốt. In đậm cấu hình được chọn theo Validation của từng rổ.

| Cấu hình | Study Validation | Study Test | Preperiod Validation | Preperiod Test |
|---|---:|---:|---:|---:|
| `static` | 0,398381 | 0,534358 | 0,418529 | 0,566808 |
| `full` | 0,398451 | 0,538464 | 0,418700 | 0,566757 |
| `price` | 0,400707 | 0,539863 | 0,420041 | 0,570585 |
| `price_news` | 0,400853 | 0,538809 | 0,420113 | 0,570410 |
| `dynamic` | **0,397504** | 0,535424 | **0,418226** | 0,562352 |
| `mixed` | 0,397736 | 0,534531 | 0,419024 | 0,563923 |
| `volume` | 0,398441 | 0,538328 | 0,418569 | 0,566591 |
| `sentiment` | 0,398373 | 0,534536 | 0,418572 | 0,566933 |
| `ungated` | 0,398531 | 0,538392 | 0,418989 | 0,566730 |

**So sánh cấu hình cố định.** Trung bình ba seed, đồ thị động với đủ tin dẫn đầu Validation ở cả hai rổ. Trên Test, cấu hình này giữ hạng đầu ở Preperiod, còn ICB với giá dẫn đầu Study. Các so sánh đồ thị động hoặc trộn với ICB khi có đủ tin đều chưa đạt ngưỡng 5% sau hiệu chỉnh Holm. Thí nghiệm này đo ảnh hưởng của từng thành phần, dùng một lần chia Train và Validation. [Bước chọn W, k, H và γ](../multimodal.md) dùng hai cửa sổ mở rộng để sàng lọc rồi xác nhận ba cấu hình vào vòng cuối.

**Tin tức.** Khi thêm đủ tám kênh vào ICB, chênh lệch QLIKE Test trung bình của Study là +0,004106, khoảng tin cậy 95% [0,001888, 0,006680]. Seed 42 và 123 có mức giảm nhỏ, còn seed 2026 tăng từ 0,531308 lên 0,543951. Trên Preperiod, chênh lệch là −0,000051, khoảng tin cậy [−0,002655, 0,003376]. Kết luận về giá trị của tin tức phụ thuộc vào rổ và lần khởi tạo.

**Theo độ phủ tin.** Trên Study, QLIKE tăng 0,003445 ở 1.883 cặp ngày–mã có tin trực tiếp và tăng 0,004384 ở 4.477 cặp còn lại. Trên Preperiod, QLIKE giảm 0,003668 ở 1.858 cặp có tin trực tiếp và tăng 0,001441 ở 4.502 cặp còn lại. Xem [bảng phân nhóm](segments.csv).

**Cổng kết hợp.** Khi dùng ICB với đầy đủ tin, bỏ cổng làm QLIKE trung bình giảm nhẹ ở cả hai rổ. Chênh lệch chưa đạt ý nghĩa thống kê sau hiệu chỉnh. Các thí nghiệm dùng ba seed và [nhãn ABSA](../absa/README.md) gán tự động.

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

Đồ thị động lấy từ `A_spillover_sparse` với W, k và H được chọn riêng cho từng rổ qua [hai vòng](../evaluation_protocol.md#chọn-đồ-thị-hai-vòng). Các đối chứng giữ γ cố định ở 0, 0,5 hoặc 1. Mỗi đối chứng chỉ tự nối hoặc dùng ICB thuần độc lập với W, k và H. Dữ liệu giá và đồ thị kết thúc ở phiên trước. [Tensor PhoBERT](../absa/README.md) đã dịch trễ một phiên, được đọc trực tiếp.

## Cách đọc số liệu

- Mỗi cấu hình được huấn luyện lại với seed 42, 123 và 2026. Các cặp dùng chung seed, thứ tự batch và khởi tạo nhánh giá. Giữ nguyên cách huấn luyện [Giai đoạn 3](../multimodal.md). Chọn epoch bằng QLIKE Validation thấp nhất, sau đó RMSE nếu bằng điểm. So sánh cấu hình theo trung bình Validation. Test chỉ dùng để báo cáo sau khi chọn epoch.
- Validation có 211 phiên từ 25/04/2024 đến 28/02/2025. Test có 212 phiên từ 03/03 đến 31/12/2025. Mỗi phiên giữ nguyên 30 mã. Chấm từng lần chạy rồi lấy trung bình và độ lệch chuẩn mẫu giữa ba seed. Không lấy trung bình dự báo trước khi tính lỗi.
- Với mỗi cặp, tính QLIKE ứng viên trừ QLIKE đối chứng trên từng mã, ngày và seed. Lấy trung bình theo mã và seed để còn 212 chênh lệch theo ngày. **Số âm có lợi cho ứng viên.** Cột `change_pct` chia chênh lệch cho QLIKE của đối chứng rồi nhân 100.
- Kiểm định Diebold–Mariano hai phía dùng xấp xỉ chuẩn với phương sai dài hạn Newey–West, trọng số Bartlett, độ trễ 5 phiên. Giả thuyết gốc là kỳ vọng chênh lệch bằng 0. Hiệu chỉnh Holm cho 11 cặp × 2 rổ, ngưỡng 5%. Dùng `p_holm` để kết luận. Không coi các mã hay seed là mẫu độc lập.
- Khoảng tin cậy 95% riêng từng cặp dùng phân vị bootstrap vòng tròn theo khối 10 phiên liên tiếp, lấy lại 10.000 mẫu, seed 2026. Các khoảng này chưa hiệu chỉnh đa kiểm định. Kết quả phản ánh biến thiên theo ngày với ba seed đã chạy. Các mô hình có thể lồng nhau và Test đã được xem ở Giai đoạn 3 nên đây là bằng chứng thăm dò.
- [Phân nhóm](segments.csv) tách ngày–mã có tin trực tiếp ở phiên nguồn và ngày–mã còn lại. Phép tách thứ hai dùng biến động phiên trước cao hơn phân vị 80% trên Train của chính mã đó. Hai cách chia độc lập về định nghĩa và có thể chồng lấp. Đây là thống kê mô tả.

## Chạy lại

Dùng Python 3.11 và `requirements/test.txt`. Các tensor đầu vào đã được lưu. Để tính lại bảng và vẽ hình từ dự báo đã lưu, chạy tại thư mục gốc.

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

[Dự báo Study](study.parquet) và [Preperiod](preperiod.parquet) lưu một dòng cho mỗi cấu hình, seed và ngày, gồm 30 cột dự báo theo mã. [Điểm từng lượt](metrics.csv), [điểm trung bình](summary.csv) và [kiểm định theo cặp](comparisons.csv) dùng cùng các mã cấu hình. Lần chạy này dùng PyTorch 2.15.0 trên CPU. Kết quả có thể thay đổi giữa phiên bản thư viện hoặc phần cứng.
