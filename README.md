<p align="center">
  <img src="docs/assets/vievolatility-3d.png" width="188" alt="Biểu trưng VieVolatility" />
</p>

<h1 align="center">VieVolatility</h1>

<p align="center">
  <strong>Dự báo biến động cổ phiếu Việt Nam trước giờ mở cửa</strong><br />
  Từ giá giao dịch và tin tức tiếng Việt đến dự báo rủi ro và mô phỏng danh mục sau phí
</p>

<p align="center">
  <img alt="Học phần Data Mining and Analyst" src="https://img.shields.io/badge/Course-Data%20Mining%20and%20Analyst-155E75?style=for-the-badge&amp;labelColor=102536" />
</p>

<p align="center">
  <a href="https://github.com/UserLMC/BTL_DAaM_vn-stock-volatility-mining/actions/workflows/pr-checks.yml"><img alt="Kiểm tra trên GitHub Actions" src="https://github.com/UserLMC/BTL_DAaM_vn-stock-volatility-mining/actions/workflows/pr-checks.yml/badge.svg?branch=main" /></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&amp;logoColor=white" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ST--GAT-EE4C2C?logo=pytorch&amp;logoColor=white" />
  <img alt="PhoBERT-ABSA" src="https://img.shields.io/badge/NLP-PhoBERT--ABSA-6842A1" />
  <img alt="VAR và FEVD" src="https://img.shields.io/badge/Spillover-VAR--FEVD-B45309" />
  <img alt="FastAPI" src="https://img.shields.io/badge/Dashboard-FastAPI-087F73?logo=fastapi&amp;logoColor=white" />
</p>

<p align="center">
  <a href="output/pdf/VieVolatility_PhoBERT_STGAT.pdf"><strong>Báo cáo kỹ thuật 52 trang</strong></a> ·
  <a href="reports/final/README.md">Kết quả cuối</a> ·
  <a href="docs/reproduction.md">Tái lập thực nghiệm</a> ·
  <a href="kaggle/README.md">Notebook Kaggle</a> ·
  <a href="docs/dashboard.md">Dashboard</a>
</p>

## Mô tả đề tài

Một doanh nghiệp công bố lợi nhuận vượt kỳ vọng, nhưng dòng tiền kinh doanh lại giảm. Trước khi thị trường mở cửa, nhà đầu tư đã biết hai thông tin này. **Liệu đọc nội dung tin có giúp dự báo cổ phiếu sẽ dao động mạnh đến đâu trong phiên tới?** Và nếu phân bổ ít vốn hơn cho cổ phiếu có rủi ro cao, danh mục sẽ thay đổi thế nào sau phí?

VieVolatility kết hợp khai phá dữ liệu tài chính, xử lý ngôn ngữ tiếng Việt và học trên đồ thị để trả lời hai câu hỏi đó. Với mỗi mã và phiên, hệ thống dùng lịch sử thị trường, quan hệ ngành và tin đã căn theo lịch giao dịch để dự báo **độ lớn biến động trong phiên**. Giá có thể tăng hoặc giảm ngay cả khi dự báo biến động giống nhau.

| Câu hỏi nghiên cứu | Kết luận trên rổ chính Preperiod năm 2026 |
|---|---|
| **Dự báo biến động** | So với mô hình đã biết số tin và dùng cùng quy tắc chọn nhánh, thêm xác suất khía cạnh của PhoBERT giúp giảm sai số QLIKE **0,479%** trên toàn rổ và **1,391%** tại các mã có tin mới. Kết quả toàn rổ có p sau hiệu chỉnh Holm bằng **0,0132**. |
| **Mô phỏng đầu tư** | Với 100 triệu đồng đầu kỳ, chiến lược có PhoBERT và quản trị vốn còn **73,84 triệu đồng** sau phí. Mua giữ cùng rổ cho giá trị cuối kỳ **68,02 triệu đồng**. Chỉ đếm tin và áp dụng cùng quy tắc quản trị vốn cho **73,88 triệu đồng**. Chưa có bằng chứng PhoBERT làm tăng lợi nhuận ổn định. |

**Cách đọc kết quả.** QLIKE đo sai số theo tỷ lệ giữa phương sai quan sát và phương sai dự báo, càng thấp càng tốt. Ngưỡng kiểm định là 5% sau khi hiệu chỉnh Holm cho nhiều phép so sánh. Chỉ một trong bốn tổ hợp rổ và kỳ đạt ngưỡng này khi so PhoBERT với đếm tin. Xem [kết quả dự báo](#kết-quả-dự-báo) và [mô phỏng đầu tư](#mô-phỏng-đầu-tư) để đối chiếu từng kỳ.

## Bắt đầu từ đâu?

| Bạn muốn làm gì? | Điểm bắt đầu |
|---|---|
| Hiểu cách xử lý một tin cụ thể | [Theo dõi một phiên của HPG](#một-phiên-của-hpg) |
| Kiểm tra số liệu sau khi clone | [Kiểm tra nhanh](#kiểm-tra-nhanh) với Python 3.11, không cần GPU hay dữ liệu riêng |
| Xem giao diện với mô hình đã lưu | [Mở bản phát lại](#mở-bản-phát-lại) và thử [bốn tab Dashboard](#bốn-tab-dashboard) |
| Tìm hiểu phương pháp | [Sơ đồ tổng thể](#luồng-xử-lý) · [Dữ liệu](#dữ-liệu) · [PhoBERT-ABSA](#phobert-absa) · [ST-GAT](#st-gat) · [Kiểm định](#kết-quả-dự-báo) |
| Kiểm tra bảng gốc hoặc làm lại thí nghiệm | [Danh mục báo cáo](reports/README.md) · [Tái lập trên Kaggle](#tái-lập-trên-kaggle) · [Cấu trúc kho mã](#cấu-trúc-kho-mã) |
| Đánh giá phạm vi ứng dụng | [Giới hạn nghiên cứu](#giới-hạn-nghiên-cứu) · [Radar và API](#radar-và-api) |

### Kiểm tra nhanh

Từ một máy có Git và Python 3.11, chạy ba lệnh sau. Nếu đã có mã nguồn, mở thư mục chứa `pipeline.toml` và chạy dòng cuối.

```bash
git clone https://github.com/UserLMC/BTL_DAaM_vn-stock-volatility-mining.git
cd BTL_DAaM_vn-stock-volatility-mining
python3 scripts/verify_research.py
```

Trên Windows có thể dùng `py -3.11 scripts/verify_research.py`. [Chương trình kiểm tra](scripts/verify_research.py) chỉ dùng thư viện chuẩn. Nó đọc bảng công khai, kiểm tra cú pháp 5 Notebook, mã băm 19 tệp phát lại, 48 tổ hợp nhãn, 9 lượt PhoBERT và đối chiếu các chỉ tiêu chính. Không tải trọng số, huấn luyện hay ghi đè dữ liệu.

Trong kết quả in ra, hãy tìm hai dòng dưới đây. P6 là nhánh dùng PhoBERT khi có tin mới. P5 chỉ đếm tin với cùng điều kiện. Hậu tố COST chỉ chiến lược điều chỉnh vốn và giới hạn giao dịch.

```text
2026 preperiod · QLIKE P6 0.603863 · giảm so với P5 0.479% · p Holm 0.0132 · P6_COST -26.16%
OK · 60 forecast rows · 172 portfolio rows · 132 primary tests
```

### Ba phiên bản cần phân biệt

| Thành phần | Dữ liệu và mô hình | Dùng để làm gì? |
|---|---|---|
| [Nghiên cứu cuối](reports/final/README.md) | Hai rổ, hai kỳ 2025 và 2026. Tổ hợp 5 lần huấn luyện ST-GAT, chọn nhánh theo tin mới | Trích kết luận, kiểm định đóng góp của PhoBERT và phân tích lợi nhuận sau phí |
| [Bản phát lại Preperiod-2025.1](data/preperiod/release/README.md) | Phiên 31/12/2025, checkpoint đa phương thức và điểm PhoBERT v2 đã đóng gói | Demo trên bản clone với dữ liệu cố định, không cần kho vận hành |
| [Radar](src/radar/README.md) | Dữ liệu vận hành và mô hình được chọn trong kho riêng | Theo dõi, đồng bộ, suy luận và so sánh mô hình phục vụ |

**Khi trích kết quả nghiên cứu, dùng các bảng trong [reports/final](reports/final/).** Việc công bố một thí nghiệm mới không tự thay mô hình đang phục vụ trên Radar. Chỉ số của bản phát lại thuộc một thiết kế khác.

## Luồng xử lý

```mermaid
flowchart TD
    A["Giá, khối lượng và lịch phiên"] --> B["Đặc trưng thị trường trễ"]
    C["Phân ngành ICB"] --> D["Đồ thị cổ phiếu cùng ngành"]
    E["Tiêu đề, bài báo, PDF và OCR"] --> F["E5 tìm đoạn và Qwen gán nhãn"]
    F --> G["Rà bằng chứng và huấn luyện PhoBERT"]
    H["Tiêu đề có sẵn trước phiên"] --> I["Suy luận theo từng mã"]
    G --> I
    I --> J["Số tin và xác suất 8 khía cạnh"]
    B --> K["ST-GAT trên chuỗi 10 phiên"]
    D --> K
    J --> K
    K --> L["Gộp 5 dự báo và chọn nhánh theo tin mới"]
    L --> M["Chấm sai số khi có giá cuối phiên"]
    L --> N["Phân bổ cổ phiếu và tiền mặt"]
    N --> O["Đo lợi nhuận và rủi ro sau phí"]
```

Ở bước tạo nhãn và huấn luyện, mô hình được tiếp cận các đoạn trích từ nhiều nguồn. Khi kiểm chứng năm 2026, nhánh PhoBERT dùng **tiêu đề** vì đó là nguồn tin có mặt đồng nhất trong kỳ mới. ST-GAT nhận các đặc trưng số đã tính sẵn. Quá trình huấn luyện ST-GAT giữ nguyên trọng số PhoBERT.

### Một phiên của HPG

Ngày 17/03/2025, một bài CafeF đưa ra dự báo doanh thu và lợi nhuận năm của Hòa Phát. Đó là kỳ vọng tương lai, chưa phải kết quả công ty đã thực hiện. Sau khi căn lịch, tin này được dùng cho dự báo ngày **18/03/2025** trên rổ Preperiod.

1. **Đọc tin.** PhoBERT U ước lượng xác suất bài đề cập kết quả kinh doanh là **88,70%** và triển vọng kinh doanh là **74,07%**. Một bài có thể nói về nhiều chủ đề nên tổng các xác suất có thể vượt 100%.
2. **Ghép theo phiên.** HPG có một tin đủ điều kiện. Kênh số tin nhận `ln(1 + 1)`. Các xác suất được chuẩn hóa bằng hệ số học trên Train rồi ghép vào bước mới nhất của chuỗi 10 phiên.
3. **Dự báo trước mở cửa.** Vì HPG có tin mới, hệ thống dùng nhánh có tin cho mã này. Các mã khác được xét riêng.
4. **Chấm sau đóng cửa.** Bốn mức giá thực tế cho biến động Garman–Klass khoảng **0,92535%**.

| Dự báo HPG ngày 18/03/2025 | Biến động dự báo | QLIKE ↓ |
|---|---:|---:|
| Giá và đồ thị | 0,86573% | 0,009279 |
| Thêm số tin | 0,87396% | 0,006787 |
| Thêm số tin và xác suất khía cạnh | **0,91381%** | **0,000318** |

Ở phiên 03/03/2025 của chính HPG, nhánh có xác suất khía cạnh lại dự báo kém hơn nhánh đếm tin. [Báo cáo kỹ thuật, trang 43–44](output/pdf/VieVolatility_PhoBERT_STGAT.pdf#page=43) trình bày cả hai trường hợp và dự báo từng lần huấn luyện.

## Dữ liệu

### Hai rổ cổ phiếu

**Preperiod** là rổ chính, chọn theo thanh khoản của 250 phiên năm 2019 để tránh dùng thanh khoản tương lai khi xếp hạng. **Study** chọn theo toàn kỳ để khảo sát độ nhạy. Mỗi rổ có 30 mã thuộc 6 nhóm khảo sát, chung 25 mã và có tổng cộng 35 mã phân biệt.

<details>
<summary><strong>Xem danh sách mã và cách chọn rổ</strong></summary>

| Nhóm khảo sát | Mã chung | Riêng Preperiod | Riêng Study |
|---|---|---|---|
| Bán lẻ | DGW, MSN, MWG, PNJ | HAX | FRT |
| Bất động sản | DIG, DXG, PDR, VHM | NLG | NVL |
| Chứng khoán | HCM, SHS, SSI, VND | MBS | VCI |
| Công nghệ | CMG, CTR, FPT, VGI | ITD | ELC |
| Ngân hàng | CTG, MBB, STB, TCB, VPB | — | — |
| Thép và vật liệu | HPG, HSG, KSB, NKG | HT1 | PLC |

Trong 47 ứng viên, Preperiod yêu cầu độ phủ ít nhất 80% và tỷ lệ phiên hoạt động ít nhất 90%. Điểm xếp hạng kết hợp 60% hạng khối lượng trung vị với 40% hạng đảo của mức biến động giá trên khối lượng. Mỗi nhóm lấy 5 mã. Sáu nhóm khảo sát phục vụ lấy mẫu. Đồ thị tĩnh dùng mã ngành ICB cấp 2.

[Danh sách Preperiod](data/preperiod/processed/selected_30_tickers.csv) · [Danh sách Study](data/processed/selected_30_tickers.csv) · [Xếp hạng ứng viên](data/preperiod/processed/candidate_ranks.csv)

</details>

### Thu thập và làm sạch

| Nguồn | Xử lý trước khi đưa vào mô hình |
|---|---|
| Giá và khối lượng | Lấy giá mở cửa, cao nhất, thấp nhất, đóng cửa và khối lượng (OHLCV). Dùng Vietcap cho kho nền, đối chiếu CafeF và DNSE. Kỳ 2026 dùng DNSE với lịch sử đệm từ tháng 10/2025. VNDIRECT cung cấp chuỗi đối chiếu cho mô phỏng. |
| Lịch giao dịch | Căn theo VN-Index. Bổ sung 33 phiên thiếu vào lịch nền, đưa tổng số lên 1.499. Đánh dấu các ô chuyển sàn hoặc không có khớp lệnh. Khi cần duy trì lịch sử đầu vào, dùng giá phiên trước và loại ô thiếu khỏi phần chấm điểm. |
| Báo chí và công bố | Thu thập danh sách tin theo mã qua CafeF và TCBS. Chuẩn hóa Unicode, khoảng trắng, thời gian và liên kết. Kho mở rộng có **16.529 URL**, lấy được 16.509 trang, gồm 11.841 công bố và 4.668 bài báo. |
| Nội dung và tài liệu | Giữ riêng phần dẫn, thân bài và tệp đính kèm. Trích chữ trực tiếp ở PDF có lớp văn bản, dùng OCR cho trang quét. Ghi nguồn, số trang, mã băm và độ tin cậy để lần lại bằng chứng. |
| Phân ngành | Dùng `icbCode2` của Vietcap để nối các mã cùng ngành. Nhánh VAR–FEVD ước lượng lan truyền giữa các nhóm và phục vụ phân tích trên Dashboard. |

### Tin nào được phép dùng trước phiên?

Tin đến hết **14 giờ 45** theo giờ Việt Nam trong ngày giao dịch được gán vào phiên đó. Tin muộn hơn hoặc vào ngày nghỉ chuyển sang phiên giao dịch kế tiếp. Khi có ngày sửa, hệ thống chọn ngày muộn nhất trong ngày đăng, ngày sửa và phiên đã gán, rồi tìm phiên nguồn hợp lệ. Tin được dùng để dự báo từ **phiên sau phiên nguồn**.

Ví dụ, tin HPG lúc 15 giờ 09 ngày 04/03/2025 thuộc phiên nguồn 05/03 và được dùng cho ngày 06/03. Với một mã trong cùng phiên, hệ thống bỏ tiêu đề trùng. Khi có tệp gốc, mã băm PDF còn giúp nhận diện công bố lặp. Đợt 2026 chỉ có tiêu đề nên không áp dụng được bước khử trùng PDF.

[Đặc tả dữ liệu và lịch](docs/data.md) · [Khảo sát dữ liệu](reports/market_news_eda.ipynb) · [Đối chiếu giá](reports/risk/README.md) · [Mã căn phiên](kaggle/stgat_final/features.py)

## PhoBERT-ABSA

PhoBERT là mô hình ngôn ngữ tiếng Việt được tinh chỉnh cho bài toán phân tích cảm xúc theo khía cạnh (*Aspect-Based Sentiment Analysis*, ABSA). Mô hình phân tích sắc thái theo **từng khía cạnh của một doanh nghiệp**. Ví dụ minh họa, câu “Lợi nhuận tăng 18% nhưng dòng tiền kinh doanh chuyển âm” có thể tích cực ở `EARNINGS` và tiêu cực ở `FINANCIAL_HEALTH`.

| Khía cạnh | Nội dung cần nhận diện | Khía cạnh | Nội dung cần nhận diện |
|---|---|---|---|
| `EARNINGS` | Doanh thu, lợi nhuận, biên lãi | `MACRO_POLICY` | Thuế, lãi suất, chính sách |
| `FINANCIAL_HEALTH` | Nợ, dòng tiền, thanh khoản | `INDUSTRY` | Nhu cầu, cung ứng, cạnh tranh ngành |
| `CORPORATE_ACTIONS` | Cổ tức, phát hành, mua lại | `MARKET_SENTIMENT` | Tâm lý, mua bán ròng, dòng tiền thị trường |
| `GOVERNANCE` | Lãnh đạo, kiểm toán, pháp lý | `BUSINESS_OUTLOOK` | Dự án, hợp đồng, triển vọng |

Mỗi khía cạnh có **6 trạng thái** gồm `Absent` và năm mức từ `−2` rất tiêu cực đến `+2` rất tích cực. **0** nghĩa là có đề cập nhưng trung tính. **Absent** nghĩa là vắng đề cập khi có đủ căn cứ. **Uncertain** đánh dấu ô cần bỏ qua, không tạo thêm một lớp học.

### Tạo nhãn, kiểm tra bằng chứng và cân bằng dữ liệu

1. **Tìm đoạn.** [E5 đa ngôn ngữ](kaggle/context_labels/label.py) so khớp từng đoạn với tám mô tả chủ đề. Đoạn dài tối đa 320 ký tự, chồng 40 ký tự. Giữ tối đa 14 đoạn, ưu tiên tiêu đề và các nguồn khác nhau.
2. **Gán nhãn.** Qwen3-4B-Instruct-2507 đọc mã mục tiêu và các đoạn được chọn. Mỗi quyết định có đề cập cần trỏ về một đoạn gốc. Con trỏ giúp kiểm tra câu dẫn có thật, còn ý nghĩa của câu vẫn có thể bị đọc sai.
3. **Rà soát.** [Bộ lọc chất lượng](kaggle/phobert_final/quality.py) đánh dấu bằng chứng yếu, OCR kém, thiếu trang, nghi trùng và mức cực đoan thiếu căn cứ. Mỗi cặp bài viết và khía cạnh là một ô nhãn. Cờ giữ hoặc loại của từng ô cho phép học từ bằng chứng về lợi nhuận và bỏ qua nhãn nợ thiếu căn cứ trong cùng bài.
4. **Giảm lệch lớp.** Tính trọng số riêng cho phát hiện và sắc thái trên Train, tăng trọng số cho lớp hiếm theo công thức `√(N / (K × n))`, giới hạn từ 0,5 đến 4. N là tổng số ô đang xét, K là số lớp có mẫu và n là số ô của lớp. Giữ nguyên phân bố Validation và Test. Cả 48 tổ hợp đều có mẫu nhưng 8 tổ hợp còn dưới 10 mẫu.

| Phần dữ liệu | Số hồ sơ | Vai trò |
|---|---:|---|
| Train | 9.195 | **6.061 bài** có ít nhất một ô hợp lệ, tổng **31.759 ô** tham gia huấn luyện |
| Validation | 250 | 121 bài tham chiếu tiêu đề cũ để chọn mô hình và 129 bài mở rộng |
| Test | 850 | 121 bài cũ, 129 bài mở rộng, 400 bài Natural và 200 bài Challenge |
| Reserve | 6.235 | Giữ ngoài quá trình tinh chỉnh PhoBERT |
| Supplement | 28 | Mẫu bổ sung cần kiểm nguồn, lưu riêng |
| **Tổng** | **16.558** | 16.530 cặp URL–mã và 28 hồ sơ bổ sung |

<details>
<summary><strong>Một ví dụ từ dữ liệu Train · Vì sao một công bố của PLC chỉ giữ 2 trong 8 nhãn?</strong></summary>

Tiêu đề công bố quý II/2023 của PLC cho biết có giải trình nhưng chưa nói lãi tăng hay giảm. Trên trang 1 của bản quét, đoạn OCR số 2 cho thấy doanh thu thuần giảm 0,86% và lợi nhuận sau thuế giảm 46,33%. Đoạn 12 nhắc sức mua yếu và cạnh tranh giữa các hãng.

- Giữ `EARNINGS = −1` và `INDUSTRY = −1` vì có bằng chứng cụ thể.
- Bỏ hai dự đoán cực đoan về sức khỏe tài chính và nghiệp vụ vốn do thiếu căn cứ.
- Bỏ bốn nhãn `Absent` vì tài liệu còn thiếu trang, chưa thể xác nhận các chủ đề đó vắng mặt.

Trên toàn bộ Train, trong 6.952 ô có đề cập được giữ, bằng chứng chính đến từ thân bài 3.046 lần, phần dẫn 2.065, tiêu đề 1.393, OCR 337 và PDF chữ 111. Đây là số ô nhãn. Một bài có thể đóng góp nhiều ô. [Xem trường hợp PLC trong báo cáo, trang 14](output/pdf/VieVolatility_PhoBERT_STGAT.pdf#page=14).

</details>

### Tinh chỉnh và đánh giá PhoBERT

Mỗi bài được chia thành tối đa ba phần đầu vào, gọi là cửa sổ. Mỗi cửa sổ chứa tối đa **224 token**. Cửa sổ đầu chứa mã và tiêu đề. Hai cửa sổ còn lại ghép tiêu đề với thân bài hoặc tài liệu. Sau khi tách từ tiếng Việt và mã hóa, mô hình giữ cố định 10 lớp đầu, tinh chỉnh 2 lớp cuối và đầu phân loại. Mô hình lấy trung bình điểm đầu ra của các cửa sổ hợp lệ trước khi tính mất mát để một bài có ba cửa sổ vẫn chỉ đóng góp một bộ nhãn.

Đầu phân loại trả về **8 × 6 số**. Với mỗi khía cạnh, một số dùng để phát hiện sự hiện diện bằng sigmoid, năm số còn lại tạo phân phối sắc thái bằng softmax. Hàm mất mát cộng hai phần, phát hiện trên mọi ô hợp lệ và phân loại sắc thái chỉ trên ô có đề cập.

| Cấu hình | Đầu vào | Trọng số lớp | Val cũ | Test cũ | Natural | Challenge |
|---|---|---|---:|---:|---:|---:|
| T | Tiêu đề | Có | 31,20 | 26,52 | 17,10 | 23,94 |
| U | Ngữ cảnh | Đồng đều | **35,26** | **29,73** | 22,02 | 32,77 |
| W | Ngữ cảnh | Có | 32,76 | 25,44 | **25,41** | **34,27** |

**Đọc bảng.** Macro-F1 là trung bình F1 của các mức sắc thái có mẫu, loại Absent khỏi trung bình. Điểm càng cao càng tốt. Bảng quy về thang 100 và lấy trung bình ba lần huấn luyện. Hai cột cũ dùng nhãn tiêu đề. Natural và Challenge là hai nhóm Test dùng nhãn ngữ cảnh của Qwen.

**U được chọn trên Validation cũ** và có sai số xác suất hiện diện Brier trên Natural thấp hơn W (0,0745 so với 0,0972). **W** nhận diện được nhiều chủ đề hơn và dẫn đầu theo nhãn Qwen trên Natural và Challenge. Hai nguồn tham chiếu dùng quy tắc khác nhau, đặc biệt với thông báo cổ tức và phát hành.

<details>
<summary><strong>Thông số 9 lượt huấn luyện và đóng góp của PDF/OCR</strong></summary>

- Backbone `wonrax/phobert-base-vietnamese-sentiment`. Dùng AdamW với tốc độ học 0,00002 cho hai lớp cuối và 0,0004 cho đầu mới, batch 16 bài, 5 epoch, ba seed 42, 123, 2026. Chọn epoch và ngưỡng hiện diện từ 0,2 đến 0,8 bằng Validation trước khi chấm Test.
- Trên 400 bài Natural, giữ nguyên checkpoint W rồi thay đầu vào, chỉ tiêu đề đạt 16,31, thêm thân bài đạt 24,94, thêm tài liệu vào tiêu đề đạt 17,56 và gộp cả ba đạt 25,41. Mức tăng do thêm tài liệu sau thân bài khoảng 0,48 điểm, khoảng 95% từ −0,41 đến +1,42.
- Với `CORPORATE_ACTIONS`, Train có 1.410/1.438 ô hiện diện trung tính, còn Qwen chỉ gán trung tính cho 1/115 ô hiện diện trên Natural. Điểm sắc thái gần 0 ở nhóm này phản ánh cả sự khác biệt về chuẩn nhãn. Chưa có đánh giá độc lập của chuyên gia.
- [Bộ đối chứng 4 khía cạnh × 4 trạng thái](reports/absa/README.md) thuộc phiên bản nền. C trong thí nghiệm ST-GAT dưới đây là một mô hình 8 khía cạnh cũ.

</details>

[Rà soát nhãn](reports/phobert_final/README.md) · [Bảng 48 tổ hợp](reports/phobert_final/balance_before_after.csv) · [Phân tích 9 lượt](reports/phobert_final/results/README.md) · [Mã huấn luyện](kaggle/phobert_final/train.py)

## ST-GAT

ST-GAT (*Spatio-Temporal Graph Attention Network*) học từ **lịch sử của từng cổ phiếu** và **quan hệ giữa các cổ phiếu**. GRU tóm tắt chuỗi thời gian. GAT học cách kết hợp tín hiệu của những mã có liên kết ngành. Dự án so sánh nhiều cách đưa tin vào cùng cấu trúc này để đo thông tin tăng thêm.

### Mục tiêu dự báo

Với ngày đích `t`, mô hình dùng thông tin đến phiên `t−1` để dự báo một giá trị biến động dương cho mỗi mã. Sau khi phiên `t` kết thúc, dự án dùng giá mở cửa O, cao nhất H, thấp nhất L và đóng cửa C để tính **ước lượng Garman–Klass** làm mốc đối chiếu.

```math
\sigma_t = \sqrt{\max\left(0,\ \frac{1}{2}\ln^2(H_t/L_t) - (2\ln 2-1)\ln^2(C_t/O_t)\right)}
```

Nếu giá đóng cửa bằng giá mở cửa, biến động vẫn có thể lớn khi mức cao nhất và thấp nhất cách xa nhau. Công thức này đo dao động trong phiên. Rủi ro qua đêm được xem xét riêng khi phân bổ vốn.

### Kiến trúc và luồng dữ liệu

```mermaid
flowchart TD
    A["5 biến giá và khối lượng"] --> B["Chuẩn hóa riêng từng mã và chung toàn rổ"]
    B --> C["10 kênh thị trường"]
    D["Số tin và đặc trưng PhoBERT"] --> E["Chuẩn hóa RMS trên Train"]
    C --> F["Cổng hợp nhất giá và tin"]
    E --> F
    F --> G["GRU đọc 10 phiên cho mỗi mã"]
    G --> H["Hai tầng GAT"]
    I["Đồ thị ngành ICB tĩnh"] --> H
    G --> J["Ghép 16 chiều thời gian, 16 chiều đồ thị và 3 biến HAR"]
    H --> J
    A --> K["Biến động trễ 1, 5 và 22 phiên"]
    K --> J
    J --> L["Lớp tuyến tính, độ lệch từng mã và Softplus"]
    L --> M["30 dự báo biến động cho một ngày"]
```

| Thành phần | Cách xử lý |
|---|---|
| **Thị trường** | Biến động phiên trước, trung bình 5 và 22 phiên, khối lượng bất thường so với 20 phiên và RSI 14 phiên. Chuẩn hóa theo mã và toàn rổ tạo 10 kênh. |
| **Tin tức** | Hiệu chỉnh xác suất bằng Validation NLP. Gộp theo mã và phiên, dùng `ln(1 + số tin)` cùng trung bình đặc trưng. Chia cho căn trung bình bình phương (RMS) trên Train ở các ô có tin để giữ giá trị 0 khi thiếu tin. |
| **Cổng hợp nhất** | Mỗi bước nhận 10 kênh thị trường và khung 58 kênh tin. Chỉ mở các kênh của cấu hình đang xét. Phần tin được chiếu về 10 chiều và cộng có điều kiện vào giá. Khi đầu vào tin bằng 0, phần điều chỉnh tại bước ấy bằng 0. |
| **GRU** | Nén lịch sử 10 phiên của mỗi mã thành 16 giá trị. Các mã dùng cùng trọng số nhưng giữ trạng thái riêng. |
| **GAT** | Hai tầng chú ý trao đổi thông tin giữa các mã có cùng ICB, kể cả nút hiện tại. Nhánh này dùng đồ thị tĩnh. [VAR–FEVD](src/spillover_graph/README.md) phục vụ nghiên cứu lan truyền và thiết kế nền. |
| **Đầu dự báo** | Ghép 16 giá trị GRU, 16 giá trị GAT và 3 biến HAR. Lớp tuyến tính thêm độ lệch riêng cho từng mã, sau đó Softplus bảo đảm dự báo dương. |

<details>
<summary><strong>Xem công thức tín hiệu mềm, kích thước tensor và hàm mất mát</strong></summary>

Với mỗi khía cạnh và mỗi checkpoint PhoBERT, gọi `p` là xác suất có đề cập, `q` là phân phối năm mức khi có đề cập. Tính `p × q` rồi lấy trung bình qua ba seed để được vector `J`. Tổng các phần tử của `J` là xác suất hiện diện. Tích vô hướng với `[-1, -0.5, 0, 0.5, 1]` cho hướng cảm xúc. Lấy trị tuyệt đối **của các trọng số** trước khi nhân để đo cường độ. Một tin có thể có hướng gần 0 nhưng cường độ cao nếu xác suất phân tán về hai cực.

Mạng dùng Adam với tốc độ học 0,003, weight decay 0,0001, dropout 0,2 và batch tối đa 32 ngày. Với `B` ngày trong một batch, tensor đầu vào có dạng `[B, 30, 10, 68]`. Sau cổng là `[B, 30, 10, 10]`. GRU và GAT mỗi nhánh trả về `[B, 30, 16]`. Lớp cuối nhận `[B, 30, 35]` và trả về `[B, 30]`.

Gọi `s` là trung bình biến động quan sát trong Train. Mô hình tối ưu MSE của biến động chia cho `s`, cộng 0,04 lần QLIKE trung bình. QLIKE dùng tỷ lệ phương sai, với sàn biến động 0,000001 để phép chia và log có nghĩa.

```math
r = \left(\frac{\max(\sigma,10^{-6})}{\max(\hat{\sigma},10^{-6})}\right)^2,
\qquad \mathrm{QLIKE}=r-\ln(r)-1
```

QLIKE bằng 0 khi dự báo khớp quan sát. RMSE là căn sai số bình phương trung bình, nhạy với lỗi lớn. MAE là sai số tuyệt đối trung bình. Cả ba càng thấp càng tốt. Chỉ chấm các ô có quan sát hợp lệ.

[Mã hiệu chỉnh](kaggle/stgat_final/calibration.py) · [Đặc trưng tin](kaggle/stgat_final/features.py) · [Cổng hợp nhất](src/models/multimodal_st_gat.py) · [GRU và GAT](src/evaluation/portfolio_backtest.py)

</details>

### Huấn luyện và chọn cấu hình

Thí nghiệm cuối lấy tin từ 25/04/2024. Sau khi có đủ 10 bước lịch sử, mục tiêu Train đầu tiên là **14/05/2024**. Ba lượt kiểm định cuốn chiếu giữ chung ngày bắt đầu, mở rộng Train và ước lượng lại hệ số chuẩn hóa trên phần quá khứ của từng lượt.

| Lượt | Train đến | Khoảng chấm | Số phiên chấm |
|---|---|---|---:|
| Validation 1 | 30/08/2024 | 04/09–31/10/2024 | 42 |
| Validation 2 | 31/10/2024 | 01/11–31/12/2024 | 43 |
| Validation 3 | 31/12/2024 | 02/01–28/02/2025 | 37 |
| Test 2025 | 28/02/2025 | 03/03–31/12/2025 | 212 |
| Hồi cứu 2026 | Giữ nguyên checkpoint | 19/01–25/12/2026 | 233 |

Mỗi cấu hình được huấn luyện với 5 giá trị khởi tạo ngẫu nhiên (seed) 42, 123, 2026, 2027 và 3407. Mỗi lượt đi qua toàn bộ tập học được gọi là một epoch. Trong 40 epoch, chọn epoch của nhánh chỉ dùng thị trường và đồ thị (M0) có QLIKE trung bình trên Validation thấp nhất, dùng RMSE nếu bằng điểm. Cố định cùng epoch cho mọi nhánh trong rổ, **16 ở Preperiod và 25 ở Study**, rồi huấn luyện lại trên 201 phiên.

| Cấu hình | Thông tin thêm ngoài giá và đồ thị | Preperiod Val | Preperiod Test 2025 | Study Test 2025 |
|---|---|---:|---:|---:|
| M0 | Không thêm tin | **0,464789** | 0,699329 | 0,674621 |
| M1 | Số tin | 0,464986 | 0,698145 | 0,674193 |
| C | Số tin, hiện diện và hướng từ PhoBERT cũ | 0,467230 | 0,697534 | 0,677525 |
| U-P | Số tin và 8 xác suất hiện diện từ U | 0,467689 | **0,696001** | **0,672520** |
| U-S | U-P cộng hướng và cường độ của kết quả kinh doanh và triển vọng | 0,468202 | 0,697229 | 0,673133 |
| W-S | Cùng đặc trưng như U-S, dùng W | 0,467892 | 0,697708 | 0,673496 |

Bảng ghi **trung bình QLIKE của từng seed**. M0 đứng đầu Validation ở cả hai rổ. U-P có QLIKE Test thấp nhất trong sáu nhánh chính nhưng chưa có cặp nào trong 9 kiểm định định trước đạt ngưỡng 5% sau Holm. Ba cấu hình bổ sung dùng ngữ cảnh cho kết quả phụ thuộc rổ. Tổng cộng có 270 lượt Validation và 90 lượt huấn luyện cuối khi tính cả các đối chứng này.

[Phân tích sáu cấu hình](reports/stgat_final/README.md) · [Kết quả đầy đủ](reports/stgat_final/comparison.csv) · [Kiểm định theo cặp](reports/stgat_final/paired.csv) · [Mã huấn luyện](kaggle/stgat_final/experiment.py)

<details>
<summary><strong>Xem biểu đồ so sánh từng cặp và độ nhạy theo thời điểm có tin</strong></summary>

![So sánh các nhánh ST-GAT trên Test 2025](reports/stgat_final/comparison.png)

</details>

### Khi nào nên dùng tin?

Ở Preperiod 2025, U-P có lợi thế rõ nhất tại 1.852 ô có tin mới. Khi chỉ có tin cũ hoặc không có tin trong cửa sổ, sai số trung bình lại cao hơn M0. Từ quan sát này, dự án thiết kế quy tắc chọn nhánh **riêng cho từng mã ở bước mới nhất**.

| Mã đánh giá | Khi có tin mới | Khi không có tin mới |
|---|---|---|
| P2 | M0 | M0 |
| P3 | M1 | M1 |
| P4 | U-P | U-P |
| P5 · Gate-M1 | M1 | M0 |
| P6 · Gate-U-P | U-P | M0 |

Đây là quy tắc chọn **đầu ra** sau khi lấy trung bình dự báo của năm seed trong từng nhánh. Nó khác với cổng học được **bên trong** ST-GAT. So P6 với P5 để đo giá trị bổ sung của nội dung khi đã biết số tin. So P6 với P2 để đo tổng lợi ích của thiết kế có tin.

> **Vì sao QLIKE của M0 năm 2025 thay đổi giữa hai bảng?** Trên Preperiod, trung bình năm điểm riêng là 0,699329. Chấm một lần trên dự báo trung bình cho 0,691305. QLIKE là hàm phi tuyến nên hai phép tính cho kết quả khác nhau. [Đối chiếu hai cách tính](reports/stgat_final/ensemble.csv)

## Kết quả dự báo

Các số dưới đây dùng **dự báo tổ hợp**. Hai kỳ có tổng cộng 445 phiên mỗi rổ. Năm 2025 có 6.360 cặp mã–phiên mỗi rổ. Năm 2026 còn 6.983 ô ở Preperiod và 6.986 ở Study sau khi loại các ô thiếu giá.

| Rổ | Kỳ | QLIKE P2 | QLIKE P5 | QLIKE P6 | P6 giảm so với P5 | p sau Holm |
|---|---|---:|---:|---:|---:|---:|
| Preperiod | 2025 | 0,691305 | 0,688898 | **0,683877** | 0,729% | 0,3921 |
| Preperiod | 2026 | 0,608913 | 0,606771 | **0,603863** | 0,479% | **0,0132** |
| Study | 2025 | 0,665203 | 0,663872 | **0,661644** | 0,336% | 1,0000 |
| Study | 2026 | 0,549150 | 0,548161 | **0,547166** | 0,181% | 1,0000 |

![So sánh sai số của PhoBERT với đếm tin và giá trị bổ sung trong danh mục](reports/final/phobert.png)

- **Tín hiệu ổn định nhất là số tin đi cùng quy tắc chọn nhánh.** P5 giảm QLIKE so với P2 ở cả bốn tổ hợp và đều đạt ngưỡng 5% sau Holm.
- **Đóng góp riêng của PhoBERT rõ nhất ở Preperiod 2026.** P6 giảm QLIKE 0,829% so với P2 và 0,479% so với P5. Tại 2.077 ô có tin mới, QLIKE giảm từ 0,702684 xuống 0,692908. P6 thắng P5 ở 130/233 phiên, 12/12 tháng và 23/30 mã.
- **Thứ hạng phụ thuộc thước đo.** Ở Preperiod 2026, P6 có RMSE 0,009574, thấp hơn P2 ở 0,009585. MAE của P6 là 0,006619, cao hơn P2 ở 0,006610.

<details>
<summary><strong>Kiểm định thống kê và so sánh với mô hình chỉ dùng giá</strong></summary>

Dự án lấy mẫu lại 5.000 lần theo khối ngày ghép cặp, giữ chung ngày cho các phương án. Khối chính dài 10 phiên, kiểm tra độ nhạy với 5 và 20 phiên. Hiệu chỉnh Holm cho 66 phép trong từng kỳ và độ dài khối. Điểm mô tả lấy trung bình các ô hợp lệ, kiểm định lấy trung bình theo ngày nên có thể chênh nhẹ khi thiếu giá.

Ở Preperiod 2026, hiệu QLIKE theo ngày của P6 trừ P5 là −0,002905. Khoảng 95% riêng từ −0,004259 đến −0,001619. p Holm bằng 0,0132 ở cả ba độ dài khối. Báo cáo kiểm chứng trước đó dùng nhóm kiểm định nhỏ hơn. Khi trích kết luận cuối, dùng [bảng kiểm định G](reports/final/tests.csv).

Các [mô hình giá nền](reports/preperiod/baseline_metrics.csv) dùng lịch học dài hơn. Cùng kỳ Test Preperiod 2025, XGBoost đạt QLIKE 0,596747 và HAR-RV đạt 0,599630, thấp hơn P6 ở 0,683877. Trong [nghiên cứu loại bỏ thành phần ban đầu](reports/ablation/README.md), cả 4/22 cặp đạt ngưỡng sau Holm đều thuộc Study. Các thí nghiệm hiện có chưa chứng minh ST-GAT vượt mọi đối chứng hoặc tách riêng tác dụng của đồ thị.

</details>

[Bảng dự báo theo nhóm tin](reports/final/forecast.csv) · [Độ ổn định theo mã và thời gian](reports/final/robustness.csv) · [Kiểm chứng năm 2026](reports/event_gated/results/README.md)

## Mô phỏng đầu tư

Dự án bắt đầu bằng [8 chiến lược phân bổ](reports/portfolio/README.md), tiếp tục [kiểm chứng giá và quản trị rủi ro](reports/risk/results/README.md), sau đó so sánh **43 phương án và đối chứng trong 13 kịch bản**. Mỗi kỳ bắt đầu lại với 100 triệu đồng. Lợi nhuận dưới đây là của từng kỳ, biến động được năm hóa và sụt giảm tối đa được ghi theo độ lớn.

| Rổ Preperiod | Lợi nhuận 2025 | Lợi nhuận 2026 | Biến động năm hóa 2026 | Sụt giảm tối đa 2026 |
|---|---:|---:|---:|---:|
| Mua giữ chia đều | +18,06% | −31,98% | 20,82% | 32,37% |
| P1_COST · biến động lịch sử | +7,06% | −25,93% | 12,28% | 26,01% |
| P2_COST · giá và đồ thị | +3,78% | −26,11% | 12,09% | 26,24% |
| P5_COST · đếm tin | +3,81% | −26,12% | 12,09% | 26,24% |
| P6_FIXED · tỷ lệ vốn cố định | +10,95% | −28,12% | 17,95% | 28,50% |
| **P6_COST · PhoBERT và quản trị vốn** | **+3,87%** | **−26,16%** | **12,10%** | **26,29%** |
| VN-Index tham chiếu | +36,54% | −16,97% | 19,12% | 18,51% |

**Cơ chế phân bổ.** Trong nghiên cứu cuối, các nhánh dự báo chia vốn theo nghịch đảo phương sai, trần mục tiêu 10% mỗi mã. `FIXED` giữ tỷ lệ vốn cổ phiếu cố định trong kỳ. `COST` điều chỉnh tỷ lệ này theo mục tiêu biến động 15% năm, giữ phần còn lại bằng tiền mặt và hạn chế giao dịch nhỏ.

**Điều kiện mô phỏng.** Kịch bản chính khớp lệnh lúc mở cửa, cho phép phần lẻ, thanh toán ngay, tính phí 0,10% mỗi chiều kể cả lệnh đầu. Tiền mặt hưởng lãi 0%, cuối kỳ chưa trừ chi phí thanh lý. VN-Index là chỉ số giá khác phạm vi và không trừ phí.

**Phần nào tạo ra khác biệt?** Năm 2026, P6_COST giữ trung bình 36,38% tiền mặt so với 12,49% của P6_FIXED. Biến động giảm khoảng 5,85 điểm phần trăm. Đổi lại, P6_COST bỏ lỡ một phần đà tăng năm 2025. Khi giữ cùng tỷ lệ vốn cố định, P6 hơn P5 khoảng 29.083 đồng trên 100 triệu. Khi cả hai tự điều chỉnh, P6 kém khoảng 41.010 đồng.

Không phép nào trong 56 so sánh lợi nhuận chính đạt ngưỡng 5% sau Holm. Trong kịch bản vốn 100 triệu, lô 100 cổ phiếu và thanh toán T+2,5, P2_COST, P5_COST và P6_COST cho cùng chuỗi lợi suất từng ngày. Khác biệt nhỏ trong dự báo có thể biến mất sau khi áp ràng buộc giao dịch.

[Danh mục chính](reports/final/comparison.csv) · [Phân rã đóng góp](reports/final/attribution.csv) · [Độ nhạy với phí và quy tắc](reports/final/sensitivity.csv) · [Lô và thanh toán](reports/final/execution.csv)

## Dashboard và Radar

### Mở bản phát lại

Đây là cách xem cả bốn tab từ bản clone. Mở terminal tại thư mục chứa `pipeline.toml` và dùng **Python 3.11**. Chỉ cần cài thư viện một lần trong môi trường ảo.

**macOS hoặc Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt "uvicorn[standard]>=0.29"
python -m src.radar.research --verify
python -m src.radar.research
```

<details>
<summary><strong>Windows PowerShell</strong></summary>

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt "uvicorn[standard]>=0.29"
.\.venv\Scripts\python.exe -m src.radar.research --verify
.\.venv\Scripts\python.exe -m src.radar.research
```

</details>

Mở [http://127.0.0.1:8000](http://127.0.0.1:8000/). Chọn **FPT** trong Tổng quan. Bản phát lại dùng giá đóng cửa đến 30/12/2025 để dự báo 31/12/2025, với biến động FPT khoảng **1,163%**. Tab Giám sát hiển thị QLIKE Test **0,562169** của bản phát lại. Chế độ này dùng kho tạm, chặn đồng bộ và chỉ suy luận từ mô hình đã lưu.

Dừng bằng `Ctrl+C`. Lần sau, kích hoạt lại môi trường và chạy `python -m src.radar.research` hoặc dùng lại dòng cuối của khối PowerShell trên Windows. Nếu cổng bận, thêm `--port 8001` vào lệnh rồi mở [cổng 8001](http://127.0.0.1:8001/).

### Bốn tab Dashboard

| Tab | Thao tác gợi ý | Cách đọc |
|---|---|---|
| [Tổng quan](docs/dashboard.md#tổng-quan) | Tìm mã, lọc ngành và rủi ro, đánh dấu sao, chọn mã để xem chi tiết | Đối chiếu dự báo với trung bình 20 phiên và phân vị lịch sử của chính mã đó |
| [Lan truyền](docs/dashboard.md#lan-truyền) | Chọn phiên, xem mạng cổ phiếu, PageRank, ma trận FEVD và lịch sử TSI | Đọc ma trận từ cột truyền sang hàng nhận. TSI tóm tắt mức lan truyền toàn hệ thống |
| [Danh mục](docs/dashboard.md#danh-mục) | Thay phí, thuế, trần tỷ trọng, chu kỳ tái cân bằng và khóa T+2,5 | So sánh giá trị tài sản, rủi ro và chi phí. Phân biệt mô phỏng tự chọn với kết quả đã công bố |
| [Giám sát](docs/dashboard.md#giám-sát) | Xem 20 phiên, 60 phiên hoặc toàn bộ lịch sử, kiểm tra mô hình đang phục vụ | Theo dõi QLIKE trượt, dự báo và thực tế, so với các mô hình nền và kiểm tra nguồn chấm tin |

**Xem báo cáo F hoặc G trong giao diện.** Nếu đã có ZIP kết quả Kaggle, giải nén `dashboard.json`. Vào **Danh mục → Đối chứng và quản trị rủi ro → Mở kết quả**, chọn tệp JSON rồi chọn kỳ, rổ, kịch bản và mẫu so sánh. Trình duyệt đọc tệp tại máy. Thao tác này không thay checkpoint.

Chế độ sáng/tối áp dụng cho cả bốn tab. Trình duyệt ghi nhớ giao diện và danh sách đánh dấu theo địa chỉ truy cập. Ba tab ngoài Tổng quan cần truy cập Plotly CDN để vẽ biểu đồ.

### Radar và API

Radar phục vụ dữ liệu mới cần một **bộ checkpoint vận hành** đúng phiên bản. Bản clone không chứa kho `data/live/`. Khi thiếu mô hình, Radar báo tệp cần bổ sung. Khởi động và đồng bộ không tự huấn luyện trên CPU. Nếu chỉ muốn trình bày dự án, dùng [bản phát lại](#mở-bản-phát-lại).

<details>
<summary><strong>Cấu hình Radar, Docker, API và cách xử lý lỗi</strong></summary>

Với cấu hình Python mặc định, khôi phục `data/live/registry/champion/checkpoint.pt` và `metadata.json` từ cùng một bản xuất tin cậy. Nếu đặt `RADAR_REGISTRY_DIR`, dùng thư mục đó. Cần đúng rổ, thứ tự mã, đặc trưng và bộ chấm cảm xúc. Tệp ST-GAT nghiên cứu đứng riêng chưa đủ để phục vụ Radar. Xem [thư viện NLP](requirements-absa.txt) và [cách chọn bộ chấm cảm xúc](src/radar/README.md#chấm-cảm-xúc) nếu cần chấm tin mới bằng PhoBERT.

Trong môi trường Python 3.11 đã kích hoạt, cài thư viện vận hành và mở máy chủ.

```bash
python -m pip install -r requirements-prod.txt
python -m uvicorn src.radar.api:app --host 127.0.0.1 --port 8000
```

| Đường dẫn GET | Nội dung |
|---|---|
| [`/docs`](http://127.0.0.1:8000/docs) | Tài liệu API tương tác của FastAPI |
| `/api/v1/health` và `/api/v1/ready` | Trạng thái dịch vụ và khả năng phục vụ khi đã có dữ liệu, checkpoint |
| `/api/v1/radar/latest` và `/api/v1/radar/ticker/HPG` | Toàn rổ và lịch sử một mã |
| `/api/v1/spillover/network` | Mạng lan truyền |
| `/api/v1/portfolio/backtest` và `/api/v1/portfolio/paper-trading` | Mô phỏng lịch sử và danh mục giả lập |
| `/api/v1/monitoring/overview` | Chỉ số theo dõi mô hình |

[Dịch vụ Docker Compose](docker-compose.yml) gồm API ở cổng 8000, MLflow ở cổng 5000 và bộ lập lịch có thể tải dữ liệu mới. Cấu hình đi kèm sử dụng PhoBERT. Chuẩn bị `data/live/registry/`, `data/absa/backbone/` và `data/absa/cache/` theo [hướng dẫn Docker](docs/dashboard.md#chạy-bằng-docker-compose) trước khi chạy `docker compose up --build -d --wait`. Dừng bằng `docker compose down`.

| Hiện tượng | Cách kiểm tra |
|---|---|
| `No module named uvicorn` | Dùng đúng Python của môi trường ảo. Chạy `python -m pip install "uvicorn[standard]>=0.29"` với cùng trình thông dịch dùng để mở Dashboard. |
| Bản phát lại báo sai mã băm | Đối chiếu [manifest](data/preperiod/release/manifest.json) và khôi phục bộ tệp cùng phiên bản. Không sửa mã băm để bỏ qua kiểm tra. |
| Radar báo thiếu checkpoint | Kiểm tra đúng thư mục registry, checkpoint và metadata. Nếu chưa có gói vận hành, mở bản phát lại. |
| Biểu đồ trống hoặc kết quả khác báo cáo | Kiểm tra kết nối Plotly CDN, phiên dự báo, chế độ đang mở, kỳ, rổ và kịch bản phí. |

[Hướng dẫn vận hành](src/radar/README.md) · [Đồng bộ dữ liệu](docs/dashboard.md#đồng-bộ-dữ-liệu) · [Mã API](src/radar/api.py)

</details>

## Tái lập trên Kaggle

Chọn điểm bắt đầu theo dữ liệu đang có. **Bản clone đủ để kiểm tra bảng công khai và mở demo.** Các ZIP chứa nội dung bài báo, PDF, trọng số và Notebook nhúng dữ liệu được quản lý riêng. Thư mục `dist/` không được đưa lên Git.

| Mục tiêu | Đầu vào cần có | Hướng dẫn |
|---|---|---|
| Đối chiếu bảng công khai | Bản clone và Python 3.11 | [Kiểm tra nhanh](#kiểm-tra-nhanh) |
| Tính lại chỉ tiêu từ dự báo và giao dịch đã lưu | Notebook G và `VieVolatility-Final-Results.zip` đúng phiên bản | [Kiểm toán ZIP](docs/reproduction.md) với [audit.py](reports/final/audit.py) trên bản sao repo |
| Chạy lại mô phỏng danh mục | `VieVolatility-Final-Study.ipynb` riêng tư đã nhúng dữ liệu | Kaggle Private, Accelerator None, Internet Off. Không cần gắn Dataset hay train lại |
| Tái tạo nhãn, huấn luyện hoặc suy luận | Dataset riêng đúng từng bước, trọng số và GPU Kaggle | [Danh mục Notebook và đầu vào](kaggle/README.md) · [Quy trình đầy đủ](docs/reproduction.md) |

<details>
<summary><strong>Thứ tự năm Notebook công khai và ba gói mô phỏng</strong></summary>

Các tệp ZIP trong bảng đều có tiền tố `VieVolatility-`. Với các bước dùng mô hình, bật Internet và chọn GPU T4 ×2 trên Kaggle. Nếu đã có đầu ra đúng phiên bản, có thể bắt đầu từ bước sử dụng đầu ra đó.

| Công việc | Notebook | ZIP đầu vào riêng |
|---|---|---|
| Tìm đoạn và gán nhãn | [Label-Context-Evidence](kaggle/Label-Context-Evidence.ipynb) | `Context-Inputs.zip` |
| Hoàn tất Qwen từ đoạn E5 đã lưu | [PhoBERT-Final](kaggle/PhoBERT-Final.ipynb), giữ `TRAIN=False` | `PhoBERT-Final-Inputs.zip` |
| So sánh T, U, W | [Train-PhoBERT-Final](kaggle/Train-PhoBERT-Final.ipynb) | `PhoBERT-Final-Dataset.zip` đã rà soát |
| Suy luận PhoBERT và train ST-GAT | [Train-ST-GAT-Final](kaggle/Train-ST-GAT-Final.ipynb) | `ST-GAT-Final-Inputs.zip` |
| Phát lại 2025 và kiểm chứng 2026 | [Evaluate-Event-Gated-Ensemble](kaggle/Evaluate-Event-Gated-Ensemble.ipynb) | `Event-Gated-Inputs.zip` có checkpoint |

Hai Notebook đầu là hai điểm vào quy trình tạo nhãn. Đợt công bố dùng 173 phần E5 rồi hoàn tất Qwen từ bản lưu. Dùng [quy trình rà soát](kaggle/phobert_final/package_reviewed.py) trước khi huấn luyện PhoBERT. Các gói [danh mục E](kaggle/portfolio/README.md), [quản trị rủi ro F](kaggle/risk/README.md) và [nghiên cứu cuối G](kaggle/final/README.md) dùng dự báo đã lưu. Không cần chạy lại E và F nếu đã có Notebook G đúng phiên bản.

</details>

## Cấu trúc kho mã

| Đường dẫn | Vai trò và tệp nên đọc trước |
|---|---|
| [`data/`](data/) | [Lịch](data/calendar/), [dữ liệu tham chiếu](data/reference/), [rổ Study](data/processed/), [rổ Preperiod](data/preperiod/) và [bản phát lại](data/preperiod/release/) |
| [`src/data_collection/`](src/data_collection/) | Thu thập giá và tin, làm sạch, chọn rổ, căn phiên và khảo sát dữ liệu |
| [`src/sentiment_absa/`](src/sentiment_absa/) | Nhánh phân tích cảm xúc nền. Quy trình PhoBERT Final nằm trong [kaggle/phobert_final](kaggle/phobert_final/) |
| [`src/spillover_graph/`](src/spillover_graph/) | Đặc trưng giá, đồ thị ngành, VAR–FEVD và đo lan truyền |
| [`src/models/`](src/models/) và [`src/evaluation/`](src/evaluation/) | Mô hình nền, ST-GAT đa phương thức, đánh giá, kiểm định và mô phỏng |
| [`kaggle/`](kaggle/README.md) | Mã và Notebook của các thí nghiệm cuối, từ gán nhãn đến kiểm chứng danh mục |
| [`reports/`](reports/README.md) | Báo cáo, hình và bảng kết quả theo từng nghiên cứu. [Tổng kết cuối](reports/final/README.md) tập hợp bằng chứng trả lời hai câu hỏi chính |
| [`src/radar/`](src/radar/) và [`dashboard/web/`](dashboard/web/) | Dịch vụ FastAPI, kho dữ liệu, mô hình phục vụ và giao diện bốn tab |
| [`pipeline.toml`](pipeline.toml) và [`src/pipeline.py`](src/pipeline.py) | Cấu hình và quy trình nghiên cứu nền. Các tham số của lần chạy cuối được quy định trong từng bộ mã Kaggle |
| [`scripts/`](scripts/) và [`tests/`](tests/) | Đối chiếu kết quả công khai và kiểm thử hồi quy |
| [`docs/`](docs/) | [Dữ liệu](docs/data.md) · [Dashboard](docs/dashboard.md) · [Tái thực nghiệm](docs/reproduction.md) |

[GitHub Actions](.github/workflows/pr-checks.yml) kiểm tra khi mở, cập nhật hoặc mở lại pull request và khi push vào `main`. Quy trình kiểm tra cú pháp, kết quả nghiên cứu công khai, dữ liệu hai rổ, độ phủ tin và kiểm thử hồi quy. [Đồng bộ Radar](.github/workflows/daily-radar-sync.yml) là tác vụ vận hành chạy theo lịch hoặc kích hoạt thủ công.

## Giới hạn nghiên cứu

- **Nhãn văn bản.** E5 và Qwen hỗ trợ gán nhãn, có lưu bằng chứng. Chưa có bộ đánh giá độc lập do chuyên gia xác nhận. Còn 773 trang chưa xác minh được giữ riêng. Chưa thể quy mức cải thiện dự báo cho riêng PDF, OCR hay cường độ cảm xúc.
- **Dữ liệu theo thời điểm.** Tin năm 2026 được thu thập hồi cứu theo ngày công bố. Chưa xác nhận mọi phiên bản tin và giá điều chỉnh đã sẵn có trước từng lần dự báo. Phân ngành ICB tĩnh có thể khác lịch sử thực tế.
- **Độ độc lập.** Hai rổ trùng 25/30 mã. Quy tắc chọn nhánh được đề xuất sau khi xem năm 2025. Nghiên cứu cuối dùng lại dự báo đã lưu, chưa có nhật ký 126 phiên tương lai độc lập.
- **Khả năng đầu tư.** Chưa đủ vốn hóa lịch sử để lập đối chứng theo vốn hóa cùng rổ. Kết quả nhạy với phí, thanh khoản, quy mô lô, tỷ lệ tiền mặt và quy tắc thanh toán. Mô phỏng chỉ phục vụ nghiên cứu, không phải khuyến nghị giao dịch.

[Báo cáo kỹ thuật](output/pdf/VieVolatility_PhoBERT_STGAT.pdf) · [Bằng chứng và kết luận cuối](reports/final/README.md) · [Trở về phần mở đầu](#mô-tả-đề-tài)
