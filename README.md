<p align="center">
    <img src="docs/assets/vievolatility-3d.png" width="180" alt="Logo VieVolatility" />
</p>

<h1 align="center">VieVolatility</h1>

<p align="center">
  <img alt="Course • Data Mining and Analyst" src="https://img.shields.io/badge/Course-Data%20Mining%20and%20Analyst-155E75?style=for-the-badge&amp;labelColor=102536" />
</p>

<p align="center">
  <strong>Dự báo biến động cổ phiếu Việt Nam trước giờ mở cửa</strong><br />
  Kết hợp dữ liệu giá, thông tin từ tin tức và quan hệ giữa các cổ phiếu.
</p>

<p align="center">
  <a href="#mô-tả-đề-tài"><img alt="Market • Vietnam Equities" src="https://img.shields.io/badge/Market-Vietnam%20Equities-1864AB?style=flat-square&amp;labelColor=102536" /></a>
  <a href="#dữ-liệu-và-giới-hạn"><img alt="Data • 2020–2026" src="https://img.shields.io/badge/Data-2020%E2%80%932026-0E7490?style=flat-square&amp;labelColor=102536" /></a>
  <a href="#kết-quả"><img alt="Evaluation • 445 sessions per basket" src="https://img.shields.io/badge/Evaluation-445%20sessions%20per%20basket-047857?style=flat-square&amp;labelColor=102536" /></a>
  <br />
  <a href="#luồng-xử-lý"><img alt="Volatility • ST-GAT" src="https://img.shields.io/badge/Volatility-ST--GAT-0F766E?style=flat-square&amp;labelColor=102536" /></a>
  <a href="#luồng-xử-lý"><img alt="Sentiment • PhoBERT-ABSA" src="https://img.shields.io/badge/Sentiment-PhoBERT--ABSA-6D4BCD?style=flat-square&amp;labelColor=102536" /></a>
  <a href="#luồng-xử-lý"><img alt="Spillover • VAR-FEVD" src="https://img.shields.io/badge/Spillover-VAR--FEVD-B45309?style=flat-square&amp;labelColor=102536" /></a>
  <a href="docs/dashboard.md"><img alt="Dashboard • FastAPI" src="https://img.shields.io/badge/Dashboard-FastAPI-087F8C?style=flat-square&amp;labelColor=102536" /></a>
</p>

<p align="center">
  <a href="reports/final/README.md">Kết luận nghiên cứu</a> ·
  <a href="docs/reproduction.md">Tái lập thực nghiệm</a> ·
  <a href="kaggle/README.md">Notebook Kaggle</a> ·
  <a href="docs/dashboard.md">Hướng dẫn Dashboard</a>
</p>

## Mô tả đề tài

**VieVolatility** nghiên cứu khả năng dự báo mức biến động của cổ phiếu Việt Nam trước giờ mở cửa và ứng dụng dự báo đó để phân bổ vốn. Ví dụ, khi một doanh nghiệp công bố kết quả kinh doanh, việc nhận diện nội dung tin có giúp ước lượng mức dao động của phiên tiếp theo tốt hơn việc chỉ đếm tin? Nếu giảm tỷ trọng cổ phiếu có rủi ro cao, danh mục còn giữ được bao nhiêu tiền sau phí?

Dự án kết hợp khai phá dữ liệu tài chính, xử lý ngôn ngữ tiếng Việt và học trên đồ thị. **Biến động** mô tả độ lớn của dao động giá. Dự báo biến động 2% vẫn có thể đi cùng một phiên tăng hoặc giảm. Vì vậy, dự án đo sai số dự báo và hiệu quả đầu tư riêng.

## Kết quả

| Câu hỏi nghiên cứu | Kết luận trên rổ chính Preperiod năm 2026 |
|---|---|
| PhoBERT đóng góp gì cho dự báo? | Khi có tin mới, dùng thêm xác suất khía cạnh giúp giảm QLIKE toàn rổ **0,479%** so với chỉ đếm tin, p sau Holm **0,0132**. So với ST-GAT chỉ dùng thị trường và đồ thị, mức giảm là **0,829%**. |
| Mô phỏng sau phí có hiệu quả hơn không? | Ứng viên P6_COST lỗ **26,16%**, trong khi mua giữ cùng rổ lỗ **31,98%** và VN-Index giảm **16,97%**. Biến động danh mục giảm so với P6_FIXED. Chưa có bằng chứng PhoBERT làm tăng lợi nhuận ổn định. |

### Dự báo biến động trong phiên

QLIKE đo sai số trên phương sai, càng thấp càng tốt. P2 dùng giá, khối lượng và đồ thị. Khi mã có tin mới, P5 dùng thêm số tin, còn P6 dùng cả số tin và xác suất xuất hiện của 8 khía cạnh. Khi thiếu tin mới, cả hai dùng lại P2.

| Rổ | Kỳ | P2 | P5 | P6 | Giảm QLIKE của P6 so với P5 | p Holm |
|---|---|---:|---:|---:|---:|---:|
| Preperiod | 2025 | 0,691305 | 0,688898 | **0,683877** | 0,729% | 0,3921 |
| Preperiod | 2026 | 0,608913 | 0,606771 | **0,603863** | 0,479% | 0,0132 |
| Study | 2025 | 0,665203 | 0,663872 | **0,661644** | 0,336% | 1,0000 |
| Study | 2026 | 0,549150 | 0,548161 | **0,547166** | 0,181% | 1,0000 |

P6 có QLIKE thấp nhất trong cả bốn trường hợp. Riêng phần tăng thêm so với P5 đạt ngưỡng ý nghĩa 5% ở Preperiod 2026. Trong 2.077 cặp mã–phiên có tin mới của rổ này, QLIKE giảm 1,391%. MAE lại thấp hơn ở P2. [Điểm theo nhóm tin](reports/final/forecast.csv) · [Kiểm định theo cặp](reports/final/tests.csv)

![Đóng góp của PhoBERT so với đếm tin theo kỳ và rổ](reports/final/phobert.png)

### Mô phỏng đầu tư

Mỗi kỳ bắt đầu lại với 100 triệu đồng. Kịch bản chính cho phép giao dịch lẻ, khớp mở cửa, thanh toán ngay và tính phí 0,1% mỗi chiều. P6_COST điều chỉnh tỷ lệ cổ phiếu theo mục tiêu biến động 15% năm và hạn chế giao dịch. P6_FIXED giữ tỷ lệ vốn cổ phiếu cố định trong từng kỳ.

| Rổ Preperiod | Lợi nhuận kỳ 2025 | Lợi nhuận kỳ 2026 | Biến động năm hóa 2026 | Sụt giảm tối đa 2026 |
|---|---:|---:|---:|---:|
| Mua giữ chia đều | +18,06% | −31,98% | 20,82% | 32,37% |
| P5_COST | +3,81% | −26,12% | 12,09% | 26,24% |
| P6_FIXED | +10,95% | −28,12% | 17,95% | 28,50% |
| P6_COST | +3,87% | −26,16% | 12,10% | 26,29% |
| VN-Index tham chiếu | +36,54% | −16,97% | 19,12% | 18,51% |

Năm 2026, P6_COST giữ trung bình 36,38% tiền mặt. Khi cố định tỷ lệ cổ phiếu giống nhau giữa P6 và P5, chênh lệch chỉ khoảng **+29.083 đồng** trên 100 triệu. Không phép nào trong 56 so sánh lợi nhuận chính đạt ngưỡng 5% sau Holm. Trong kịch bản lô 100 với vốn 100 triệu, ba nhánh P2_COST, P5_COST và P6_COST cho cùng lợi suất từng ngày.

[Báo cáo đầy đủ](reports/final/README.md) · [43 phương án và đối chứng](reports/final/comparison.csv) · [Độ nhạy](reports/final/sensitivity.csv) · [Ảnh hưởng lô và thanh toán](reports/final/execution.csv)

## Luồng xử lý

```mermaid
flowchart LR
    A["OHLCV và lịch giao dịch"] --> B["Đặc trưng trễ và đồ thị"]
    C["Tiêu đề, bài báo, PDF và OCR"] --> D["Chọn đoạn, gán nhãn, lưu bằng chứng"]
    D --> E["PhoBERT-ABSA"]
    E --> F["Đặc trưng theo mã và phiên"]
    B --> G["ST-GAT"]
    F --> G
    G --> H["Chọn nhánh theo tin mới"]
    H --> I["Đối chiếu Garman–Klass"]
    H --> J["Phân bổ vốn và tiền mặt"]
    J --> K["Lợi nhuận, rủi ro và phí"]
```

1. **Chuẩn bị dữ liệu.** Căn giá, lịch và tin theo mã. Gán tin sau giờ chốt hoặc ngày nghỉ sang phiên hợp lệ. Dự báo dùng thông tin phiên trước.
2. **Gán nhãn.** E5 tìm đoạn, Qwen đề xuất nhãn và dẫn chứng từ tiêu đề, nội dung, PDF và OCR. Phân biệt 5 mức cảm xúc từ −2 đến +2 với Absent (không đề cập). Ô Uncertain được bỏ qua khi học. Trong 9.195 bài Train, 6.061 bài có ít nhất một ô đạt, tổng cộng 31.759 ô. [Rà soát dữ liệu](reports/phobert_final/README.md)
3. **Huấn luyện và so sánh.** Ba cấu hình PhoBERT với ba seed, sau đó sáu cấu hình ST-GAT chính trên hai rổ. Phiên bản cuối dùng đồ thị ngành tĩnh và xác suất khía cạnh từ tiêu đề khi suy luận. Các thử nghiệm VAR–FEVD thuộc nhánh nghiên cứu lan truyền. [PhoBERT](reports/phobert_final/results/README.md) · [ST-GAT](reports/stgat_final/README.md)
4. **Đánh giá.** Lấy trung bình dự báo của năm seed rồi chấm theo mã và phiên. Mô phỏng danh mục dưới 13 kịch bản. Bootstrap ghép cặp theo khối ngày và hiệu chỉnh Holm. [Giao thức và cách đọc kết quả](kaggle/final/README.md)

## Kiểm tra từ bản clone

Từ thư mục chứa `pipeline.toml`, dùng Python 3.11. Lệnh sau chỉ cần thư viện chuẩn, đọc số liệu công khai và kiểm tra cú pháp Notebook. Không cần ZIP riêng, GPU hay tải mô hình.

```bash
python3 scripts/verify_research.py
```

Để chấm lại từ đầu ra Kaggle hoặc huấn luyện lại, xem [hướng dẫn tái lập](docs/reproduction.md). Các bước train chạy trên GPU Kaggle. [GitHub Actions](.github/workflows/pr-checks.yml) kiểm tra PR và các lần push vào main. [Đồng bộ Radar](.github/workflows/daily-radar-sync.yml) là quy trình vận hành riêng.

## Cấu trúc dự án

| Đường dẫn | Nội dung |
|---|---|
| [data/](data/) | Giá, lịch, tin, tensor và bản phát lại Preperiod-2025.1 |
| [src/](src/) | Thu thập, đồ thị, mô hình, đánh giá nền và Radar |
| [kaggle/](kaggle/README.md) | Notebook, mã nguồn và bộ đóng gói thực nghiệm cuối |
| [reports/](reports/README.md) | Danh mục báo cáo theo câu hỏi, phiên bản và bằng chứng |
| [scripts/](scripts/verify_research.py) | Kiểm tra kết quả công khai sau khi clone |
| [tests/](tests/) | Kiểm thử hồi quy của pipeline và Radar |
| [docs/](docs/reproduction.md) | Hướng dẫn dữ liệu, tái lập và trình bày |
| [dashboard/web/](dashboard/web/) | Giao diện Tổng quan, Lan truyền, Danh mục và Giám sát |
| [pipeline.toml](pipeline.toml) | Cấu hình pipeline nền, rổ và lưới tham số |

## Dashboard và bản phát lại

Bản phát lại **Preperiod-2025.1** dùng checkpoint và dữ liệu đã đóng gói cho phiên 31/12/2025. Kết quả G trong báo cáo được tính riêng. Phiên bản mô hình phục vụ không tự chuyển khi có kết quả nghiên cứu mới.

[Hướng dẫn bốn tab](docs/dashboard.md) · [Cài và mở bản demo](data/preperiod/release/README.md) · [Vận hành Radar](src/radar/README.md)

## Dữ liệu và giới hạn

- Preperiod là rổ chính, chọn theo thanh khoản năm 2019. Study là rổ kiểm tra độ nhạy. Mỗi rổ gồm 30 mã, chung 25 mã. [Nguồn giá và cách chọn rổ](docs/data.md)
- Dữ liệu nền trải từ 2020 đến 2025. Hai kỳ chấm cuối gồm 212 phiên từ 03/03 đến 31/12/2025 và 233 phiên từ 19/01 đến 25/12/2026. Cả hai đã được quan sát trong quá trình phát triển.
- Nhãn ngữ cảnh do AI hỗ trợ, chưa được chuyên gia xác nhận độc lập. Chưa tách được đóng góp riêng của PDF, OCR hay cường độ cảm xúc.
- Chưa xác nhận đủ phiên bản tin có sẵn trước mỗi lần dự báo, lịch sử vốn hóa và nhật ký độc lập 126 phiên mới. VN-Index có phạm vi khác rổ. Kết quả mô phỏng chỉ phục vụ nghiên cứu.
