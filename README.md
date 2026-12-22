# VN Stock Volatility Mining

**Dự báo biến động cổ phiếu Việt Nam trước giờ mở cửa bằng dữ liệu giá, cảm xúc từ tin tức và đồ thị lan truyền liên ngành.**

**Tiến độ cập nhật theo commit `55f8afc`** · Đã hoàn thành Giai đoạn 1–4. Giai đoạn 5 đang triển khai. Dashboard đã có bốn màn hình. Việc tiếp theo là backtest cấu hình đồ thị hỗn hợp đã chọn trên rổ Preperiod.

[Mô tả đề tài](#mô-tả-đề-tài) · [Tiến độ](#tiến-độ) · [Chạy thử](#chạy-thử) · [Luồng xử lý](#luồng-xử-lý) · [Kết quả](#kết-quả) · [Cấu trúc](#cấu-trúc-dự-án) · [Tái lập](#tái-lập-thực-nghiệm) · [Kiểm thử](#kiểm-tra-trước-khi-commit)

## Mô tả đề tài

**Tên đề tài:** Khai phá quan điểm tài chính theo khía cạnh và mô hình hóa lan truyền liên ngành nhằm dự báo độ biến động trên thị trường chứng khoán Việt Nam.

*Aspect-Based Financial Sentiment Mining and Cross-Sector Spillover Modeling for Volatility Prediction in the Vietnamese Stock Market.*

### Bài toán và động lực nghiên cứu

Hai cổ phiếu có thể cùng đóng cửa ở mức giá mở cửa, dù một mã gần như đứng giá còn mã kia tăng mạnh rồi giảm trở lại. Nếu chỉ nhìn vào mức thay đổi từ đầu đến cuối phiên, người quan sát sẽ bỏ qua sự khác biệt này. Dự án tập trung vào câu hỏi **trước khi thị trường mở cửa, có thể ước lượng mức dao động giá trong phiên tới của từng cổ phiếu chính xác đến đâu?**

Lịch sử giá cho biết một cổ phiếu đã biến động như thế nào. Tin tức bổ sung bối cảnh về doanh nghiệp và thị trường. Bên cạnh đó, biến động ở một ngành có thể chứa thông tin hữu ích cho dự báo ở ngành khác. Đề tài kiểm tra xem từng nguồn thông tin bổ sung có giúp giảm sai số so với mô hình chỉ dùng dữ liệu thị trường hay không.

### Cách tiếp cận

Nghiên cứu sử dụng dữ liệu giai đoạn **2020–2025** trên hai rổ, mỗi rổ gồm **30 cổ phiếu** thuộc sáu nhóm ngành — ngân hàng, chứng khoán, bất động sản, thép và vật liệu, bán lẻ, công nghệ.

- **Giá và khối lượng giao dịch.** Mô hình học từ mức biến động gần đây, xu hướng giá và những thay đổi bất thường của khối lượng giao dịch.
- **Cảm xúc theo khía cạnh.** PhoBERT-ABSA phân tích riêng từng nội dung trong tiêu đề tin. Chẳng hạn, tiêu đề giả định “Doanh nghiệp báo lãi tăng mạnh nhưng bị xử phạt vì chậm công bố thông tin” mang tín hiệu tích cực về kết quả kinh doanh và tiêu cực về quản trị. Hai tín hiệu được giữ riêng để mô hình học tác động của từng khía cạnh.
- **Lan truyền liên ngành.** Dự án biểu diễn mỗi cổ phiếu bằng một nút trên đồ thị. Các cạnh thể hiện quan hệ cùng ngành hoặc mức liên hệ ước lượng từ dữ liệu theo thời gian. Ví dụ, mô hình có thể kiểm tra liệu biến động gần đây của nhóm ngân hàng có giúp dự báo biến động của nhóm bất động sản hay không.

Mô hình **ST-GAT** kết hợp diễn biến theo thời gian với thông tin từ các mã có liên hệ trên đồ thị. Để đánh giá đóng góp của từng thành phần, nhóm lần lượt thay đổi loại đồ thị, bỏ điểm cảm xúc hoặc chỉ giữ thông tin về lượng tin, rồi so sánh sai số trên cùng các phiên giao dịch. Mối liên hệ quan sát được giữa các ngành chưa đủ để kết luận quan hệ nhân quả.

### Đầu ra và cách diễn giải

Trước phiên **03/03/2025**, hệ thống dùng dữ liệu đến hết phiên **28/02/2025** để đưa ra một dự báo cho mỗi mã. Nếu VN Radar hiển thị **2,8%** ở cột *Dự báo ngày*, con số này ước lượng độ biến động trong phiên. Nó không cho biết chiều tăng giảm hay giới hạn dao động của giá.

Sau khi phiên kết thúc, hệ thống dùng giá mở cửa, cao nhất, thấp nhất và đóng cửa để tính biến động thực tế theo công thức Garman–Klass và chấm sai số dự báo. Người dùng có thể xem kết quả trên [VN Radar](#chạy-thử), đối chiếu với tin tức của từng mã và thử nghiệm cách phân bổ vốn trong danh mục mô phỏng.

## Tiến độ

| Giai đoạn | Trạng thái | Kết quả và việc còn lại |
|---|---|---|
| 1 · Dữ liệu và quy trình đánh giá | Hoàn thành | Chuẩn hóa lịch, đối chiếu giá, tách hai rổ, chia tập theo thời gian và kiểm tra đầu vào. Xem [quy ước đánh giá](reports/evaluation_protocol.md). |
| 2 · PhoBERT-ABSA | Hoàn thành | Bổ sung 2.015 tin cho HAX, HT1, ITD, MBS, NLG. Cả hai rổ đều có lịch sử tin cho 30/30 mã. Đã xuất [nhãn, điểm đánh giá và tensor cảm xúc](reports/absa/README.md). |
| 3 · ST-GAT đa phương thức | Hoàn thành | Kết hợp giá, đồ thị và tin tức. Đã lưu trọng số, dự báo và [đối chứng có và không có tin](reports/multimodal.md). Radar hỗ trợ cả hai kiến trúc. |
| 4 · Thực nghiệm loại bỏ thành phần | Hoàn thành | [9 cấu hình × 3 seed × 2 rổ](reports/ablation/README.md), 54 lượt huấn luyện và 22 phép kiểm định theo cặp. |
| 5 · Backtest và demo | Đang thực hiện | Đã có [backtest cơ sở](reports/portfolio_backtest_metrics.csv), danh mục mô phỏng và [VN Radar](src/radar/README.md). Còn đánh giá `mixed` trên Preperiod, đối chiếu lại mốc ST-GAT cũ, kiểm tra triển khai PhoBERT và chốt kịch bản demo. |
| 6 · Bàn giao | Chưa hoàn tất | Đã có báo cáo từng phần. Còn tổng hợp báo cáo cuối kỳ, slide, nội dung bảo vệ và hướng dẫn tái lập cho bản nộp. |

### Việc ưu tiên cho Giai đoạn 5

- [ ] Từ [dự báo Preperiod](reports/ablation/preperiod.parquet), tách cấu hình `mixed` cho tập Test. Ghi rõ cách xử lý ba seed trước khi tính hiệu quả danh mục.
- [ ] Kiểm tra đủ 6.360 cặp ngày–mã cho mỗi chuỗi dự báo. [Chương trình backtest](src/evaluation/portfolio_backtest.py) nhận CSV qua `--custom-preds` với các cột `trading_date`, `ticker`, `pred_vol` theo đơn vị biến động ngày.
- [ ] Chạy đối chứng cùng ngày, cùng quy tắc giao dịch và chi phí. Giải thích chênh lệch QLIKE giữa các lần chạy ST-GAT trước khi chốt bảng kết quả.
- [ ] Kiểm tra mô hình thực sự đang phục vụ trên Dashboard, ngày đóng cửa gần nhất và khả năng chạy lại demo từ một kho dữ liệu mới.

## Chạy thử

### Xem kết quả ngay trên GitHub

- [Notebook khảo sát giá và tin tức](reports/market_news_eda.ipynb) trình bày dữ liệu, tương quan và dự báo đơn giản dùng biến động phiên trước.
- [Báo cáo PhoBERT](reports/absa/README.md) giải thích cách gán nhãn. [Báo cáo ST-GAT](reports/multimodal.md) giải thích cách đưa tin vào mô hình.
- [Bảng so sánh 9 cấu hình](reports/ablation/summary.csv) và [kiểm định](reports/ablation/comparisons.csv) cho phép đối chiếu kết quả mà không cần huấn luyện lại.

### Mở Dashboard bằng Python

Các lệnh dưới đây dùng Python 3.11 và terminal macOS/Linux. Nếu đã có repo, bắt đầu từ thư mục chứa `pipeline.toml` và bỏ qua hai lệnh đầu.

```bash
git clone https://github.com/UserLMC/BTL_DAaM_vn-stock-volatility-mining.git
cd BTL_DAaM_vn-stock-volatility-mining
python3.11 -m venv "$HOME/.venvs/vn-stock-radar"
source "$HOME/.venvs/vn-stock-radar/bin/activate"
python -m pip install -r requirements-prod.txt
python -m uvicorn src.radar.api:app --host 127.0.0.1 --port 8000
```

Đợi máy chủ khởi động xong rồi mở **[VN Radar](http://127.0.0.1:8000/)**. Lần đầu Radar tạo kho `data/live/` từ dữ liệu nghiên cứu và huấn luyện mô hình nếu chưa có phiên bản phục vụ. Dừng bằng `Ctrl+C`. Trình duyệt cần truy cập Plotly CDN để hiển thị biểu đồ ở ba tab ngoài Tổng quan.

| Màn hình | Cách kiểm tra | API đọc dữ liệu |
|---|---|---|
| Tổng quan | Tìm FPT, đổi cửa sổ 20/60/90 phiên, so sánh thực tế với ST-GAT và HAR-RV, đọc tin theo mã | [Dự báo](http://127.0.0.1:8000/api/v1/radar/latest) · [FPT](http://127.0.0.1:8000/api/v1/radar/ticker/FPT) |
| Lan truyền | Đổi phiên, lọc cạnh khác ngành, xem ma trận FEVD và chỉ số lan truyền toàn thị trường TSI | [Đồ thị](http://127.0.0.1:8000/api/v1/spillover/network) |
| Danh mục | Điều chỉnh trần tỷ trọng, chu kỳ tái cân bằng và phí. So sánh tăng trưởng tài sản, sụt giảm và lượng cổ phiếu chờ về | [Backtest](http://127.0.0.1:8000/api/v1/portfolio/backtest) · [Danh mục mô phỏng](http://127.0.0.1:8000/api/v1/portfolio/paper-trading) |
| Giám sát | Xem QLIKE trượt 20 phiên, phiên bản mô hình, thành phần đang hoạt động và nhật ký dữ liệu | [Giám sát](http://127.0.0.1:8000/api/v1/monitoring/overview) |

**Kiểm tra phiên dữ liệu trước khi demo.** Dữ liệu nghiên cứu kết thúc ngày 31/12/2025. Radar có thể hiển thị ngày mới hơn nếu kho vận hành đã đồng bộ. Xem [trạng thái API](http://127.0.0.1:8000/api/v1/health) để kiểm tra `last_closed_date`, `next_trading_date`, `plugins.sentiment.active_provider` và `plugins.forecaster.active_provider`. Tài liệu tương tác nằm tại [Swagger UI](http://127.0.0.1:8000/docs).

Chế độ `RADAR_SENTIMENT=auto` chọn PhoBERT khi đủ thư viện và trọng số, nếu thiếu sẽ dùng từ khóa. Việc cài thêm PhoBERT không tự thay checkpoint đang phục vụ. Xem [hướng dẫn chấm cảm xúc](src/radar/README.md#chấm-cảm-xúc) để đăng ký ứng viên mới. Chỉ dùng các lệnh đồng bộ khi muốn cập nhật kho vận hành.

### Chạy bằng Docker Compose

[Dịch vụ Compose](docker-compose.yml) gồm FastAPI, MLflow và bộ lập lịch Radar. Bộ lập lịch có thể tải dữ liệu mới. Bản Docker mặc định dùng bộ chấm từ khóa. Nếu chỉ cần xem dữ liệu đã lưu, ưu tiên cách chạy Python bên trên.

```bash
docker compose up --build -d --wait
docker compose ps
docker compose logs --tail 80 radar-api
```

Mở [Dashboard](http://localhost:8000/) hoặc [MLflow](http://localhost:5000/). Dùng `docker compose down` để dừng các dịch vụ và giữ volume dữ liệu. Xem [tài liệu vận hành](src/radar/README.md) để chạy từng tác vụ từ dòng lệnh.

## Luồng xử lý

```mermaid
flowchart LR
    P["Giá và khối lượng"] --> X["Đặc trưng trễ"]
    P --> D["Đồ thị động VAR và FEVD"]
    I["Phân ngành ICB"] --> G["Đồ thị tĩnh, động hoặc hỗn hợp"]
    D --> G
    N["Tin tức đã căn phiên"] --> A["PhoBERT-ABSA và lượng tin"]
    X --> F["Kết hợp theo trọng số học được"]
    A --> F
    F --> R["GRU theo thời gian"]
    R --> T["GAT giữa các mã"]
    G --> T
    R --> Y["Dự báo biến động ngày"]
    T --> Y
    X --> Y
    Y --> E["Đánh giá ngoài mẫu"]
    Y --> V["VN Radar và danh mục mô phỏng"]
```

Sơ đồ mô tả các nhánh của mô hình đa phương thức. Mỗi thí nghiệm có thể tắt một số nhánh. Radar dùng cấu hình của checkpoint đang phục vụ.

1. **Giá và nhãn.** Biến động thực tế của phiên mục tiêu được tính từ giá mở cửa, cao nhất, thấp nhất và đóng cửa theo Garman–Klass. Đầu vào gồm biến động phiên trước, trung bình 5 và 22 phiên, khối lượng bất thường và RSI 14 phiên.
2. **Tin tức.** PhoBERT chấm riêng kết quả kinh doanh, chính sách vĩ mô, quản trị doanh nghiệp và thị trường/ngành. Bốn điểm được ghép với số tin đã biến đổi log, mức bất thường của lượng tin, độ phân tán và cờ có tin trực tiếp. Khi thiếu tin, điểm có thể còn ảnh hưởng từ lịch sử và ngành.
3. **Đồ thị.** ICB thể hiện quan hệ cùng ngành. Mô hình VAR và phân rã phương sai sai số dự báo (FEVD) ước lượng mức lan truyền động. [Lưới 45 cấu hình](data/preperiod/processed/graph_grid_search.csv) chọn đồ thị tĩnh cho đối chứng Giai đoạn 3. Giai đoạn 4 thử riêng đồ thị động và phương án trộn 50/50.
4. **Dự báo.** Cổng kết hợp điều chỉnh ảnh hưởng của tin ở từng bước. GRU đọc chuỗi 10 phiên. Hai lớp GAT tổng hợp tín hiệu giữa các mã. Lớp cuối kết hợp thông tin thời gian, đồ thị và các mốc biến động lịch sử để dự báo từng mã.
5. **Đánh giá.** So sánh với Naive Random Walk, HAR-RV, GARCH(1,1), XGBoost và GRU. RMSE, MAE và QLIKE càng thấp càng tốt. Hiệu quả danh mục được đánh giá riêng qua tăng trưởng tài sản, Sharpe, mức sụt giảm tối đa và chi phí giao dịch.

### Hai rổ và cách chia thời gian

| Rổ | Cách chọn | Tin đã căn phiên | Sử dụng |
|---|---|---:|---|
| [Study](data/processed/run_summary.json) | 30 mã chọn theo thanh khoản toàn kỳ | 14.515 | Khảo sát và phát triển mô hình |
| [Preperiod](data/preperiod/processed/run_summary.json) | 30 mã chọn theo thanh khoản năm 2019 | 14.589 | Đánh giá ngoài mẫu và backtest |

Hai rổ chung 25 mã. Mỗi rổ có 6 nhóm khảo sát, mỗi nhóm 5 mã. Lịch gốc có 1.499 phiên, còn 1.438 ngày mục tiêu sau khi tạo đặc trưng. Tensor cảm xúc có kích thước `[1438, 30, 4]` theo thứ tự ngày dự báo, mã và khía cạnh.

| Tập | Khoảng ngày mục tiêu | Phiên | Số nhãn dùng mỗi rổ |
|---|---|---:|---:|
| Khởi tạo | 06/04/2020 – 19/05/2020 | 30 | 0 |
| Train | 20/05/2020 – 24/04/2024 | 985 | 29.538 |
| Validation | 25/04/2024 – 28/02/2025 | 211 | 6.330 |
| Test | 03/03/2025 – 31/12/2025 | 212 | 6.360 |

Toàn bộ mã cùng ngày nằm trong một tập. Chỉ dùng Train để ước lượng tham số chuẩn hóa. Loại 12 nhãn chuyển sàn khi huấn luyện. Giá và đồ thị của dòng dự báo đã được tính đến phiên trước. Tensor tin cũng đã dịch trễ một lần nên được đọc trực tiếp. Xem [quy tắc chống rò rỉ dữ liệu](reports/evaluation_protocol.md).

## Kết quả

### Phân tích cảm xúc

Trên 80 tiêu đề Test, tương ứng 320 cặp tiêu đề–khía cạnh, **Macro-F1 của PhoBERT-ABSA đạt 70,83%**, so với 52,96% của bộ từ khóa. Recall tăng từ 43,43% lên 72,71%. Precision giảm từ 70,06% xuống 69,78%.

Mô hình dùng 9.195 tiêu đề gán nhãn tự động để huấn luyện. Tập đối chiếu do AI gán nhãn riêng, có chọn mẫu theo chủ đích và chưa được chuyên gia thẩm định. Điểm F1 của nhóm thị trường/ngành chỉ đạt 21,83%. Xem [điểm theo khía cạnh](reports/absa/metrics.csv), [ma trận nhầm lẫn](reports/absa/confusion.csv) và [dự báo từng tiêu đề](reports/absa/predictions.csv).

### Dự báo biến động

Bảng dưới trích [QLIKE trung bình ba seed](reports/ablation/summary.csv). Chọn cấu hình theo Validation, dùng RMSE nếu QLIKE bằng nhau. Mỗi lượt chấm Test trên cùng 6.360 cặp ngày–mã của rổ tương ứng.

| Cấu hình | Study Validation | Study Test | Preperiod Validation | Preperiod Test |
|---|---:|---:|---:|---:|
| ICB, chỉ giá | 0,398063 | 0,542690 | 0,418736 | 0,570287 |
| ICB và bốn điểm cảm xúc | **0,398049** | 0,542917 | 0,418734 | 0,570461 |
| ICB và đủ tám kênh tin | 0,398166 | 0,542882 | 0,418807 | 0,570015 |
| Đồ thị động và đủ tin | 0,400517 | 0,536509 | 0,419218 | 0,568840 |
| Đồ thị hỗn hợp và đủ tin | 0,398315 | 0,538125 | **0,418492** | 0,569122 |

**Ứng viên cho backtest Preperiod là `mixed`**, do có QLIKE Validation thấp nhất. Cấu hình `dynamic` có QLIKE Test thấp nhất ở cả hai rổ. Kết quả Test được giữ để đánh giá sau lựa chọn.

Khi thêm đủ tám kênh tin vào mô hình ICB, QLIKE Test tăng 0,000192 trên Study và giảm 0,000272 trên Preperiod. [Phân tích theo nhóm](reports/ablation/segments.csv) cho thấy sai số giảm ở các mã có tin trực tiếp trong phiên nguồn và tăng ở nhóm còn lại. **Không có cặp nào trong 22 phép kiểm định đạt ngưỡng 5% sau hiệu chỉnh Holm.** Chưa đủ bằng chứng kết luận tin tức hoặc một loại đồ thị luôn giúp dự báo tốt hơn.

![Chênh lệch QLIKE theo cặp và khoảng tin cậy 95% trên hai rổ](reports/ablation/effects.png)

Xem [độ ổn định qua ba seed](reports/ablation/seeds.png), [phương pháp kiểm định](reports/ablation/README.md) và các baseline giá của [Study](reports/baseline_metrics.csv) và [Preperiod](reports/preperiod/baseline_metrics.csv).

### Phạm vi của kết quả danh mục

[Bảng backtest đã công bố](reports/portfolio_backtest_metrics.csv) có ST-GAT giá và đồ thị, các baseline, danh mục đều và VN-Index. Chưa có dòng cho `mixed`. Mốc QLIKE Test của ST-GAT Preperiod trong bảng cũ là 0,565409, còn [lần chạy lại với seed 42](reports/multimodal.md) là 0,574401. Nguyên nhân chênh lệch chưa được xác định. Khi đánh giá đóng góp của tin tức, dùng các cặp chạy cùng môi trường và cùng seed.

Radar có mô phỏng chi phí, lô giao dịch và thời gian chờ thanh toán. Kết quả mô phỏng phụ thuộc vào các giả định này. Dự án phục vụ học tập và nghiên cứu.

## Cấu trúc dự án

```text
BTL_DAaM_vn-stock-volatility-mining/
├── .github/workflows/          # Kiểm tra PR và đồng bộ Radar
├── dashboard/web/              # HTML, CSS, JavaScript
├── data/
│   ├── raw/                    # Tin gốc
│   ├── reference/              # Giá, phân ngành và nguồn đối chiếu
│   ├── calendar/               # Lịch chuẩn và nhật ký kiểm tra
│   ├── processed/              # Dữ liệu đã xử lý của Study
│   ├── tensors/                # Đầu vào mô hình và checkpoint Study
│   ├── preperiod/              # raw/, processed/, tensors/ của rổ trước kỳ
│   └── absa/                   # Nhãn và trọng số phân tích cảm xúc
├── src/
│   ├── data_collection/        # Thu thập, làm sạch và căn phiên
│   ├── sentiment_absa/         # Mã hóa, huấn luyện và xuất điểm cảm xúc
│   ├── spillover_graph/        # Đặc trưng giá và mạng lan truyền
│   ├── models/                 # Baseline giá và ST-GAT đa phương thức
│   ├── evaluation/             # Chia tập, đo sai số, kiểm định và backtest
│   ├── radar/                  # API, lưu trữ, đăng ký mô hình và lịch chạy
│   ├── pipeline.py             # Dựng dữ liệu và kết quả cơ sở cho hai rổ
│   └── settings.py             # Đọc cấu hình và chọn đường dẫn theo rổ
├── reports/
│   ├── absa/                   # Đánh giá phân loại cảm xúc
│   ├── ablation/               # Dự báo từng seed và so sánh theo cặp
│   ├── figures/                # Biểu đồ dữ liệu, đồ thị và danh mục
│   └── preperiod/              # Kết quả dự báo riêng của Preperiod
├── tests/                      # Kiểm thử tự động
├── pipeline.toml               # Cấu hình nghiên cứu
├── requirements*.txt           # Thư viện theo mục đích sử dụng
├── Dockerfile
└── docker-compose.yml
```

Để đọc mã theo luồng xử lý, bắt đầu từ [pipeline.py](src/pipeline.py) và [settings.py](src/settings.py). Phần kết hợp tin nằm trong [multimodal_st_gat.py](src/models/multimodal_st_gat.py), còn [mlflow_registry.py](src/radar/mlflow_registry.py) huấn luyện và nạp mô hình. [FastAPI](src/radar/api.py) cung cấp dữ liệu cho [giao diện web](dashboard/web).

### Tệp cần tìm khi đối chiếu kết quả

| Nội dung | Study | Preperiod |
|---|---|---|
| Dữ liệu đã xử lý | [data/processed](data/processed) | [data/preperiod/processed](data/preperiod/processed) |
| Tensor và checkpoint ST-GAT | [data/tensors](data/tensors) | [data/preperiod/tensors](data/preperiod/tensors) |
| Naive Random Walk | [Điểm Study](reports/naive_random_walk_metrics.csv) | [Điểm Preperiod](reports/preperiod/naive_random_walk_metrics.csv) |
| ST-GAT, seed 42 | [Điểm Study](reports/multimodal_metrics.csv) | [Điểm Preperiod](reports/preperiod/multimodal_metrics.csv) |
| Dự báo Test, seed 42 | [CSV Study](reports/multimodal_predictions.csv) | [CSV Preperiod](reports/preperiod/multimodal_predictions.csv) |

Khi ghép tensor, đối chiếu cả tên rổ, ngày và thứ tự mã. Mỗi thư mục tensor có các tệp `market_tensors.pt`, `graph_adj_tensors_v2.pt` và `sentiment_tensors_v2.pt`. Kho vận hành `data/live/`, trọng số nền `data/absa/backbone/` và bộ nhớ đệm `data/absa/cache/` được tạo cục bộ và nằm ngoài Git.

### Quy ước đặt tên

- Dùng tiếng Anh và `snake_case` cho thư mục, mô-đun Python và tệp dữ liệu. Đặt tên theo chức năng, tránh mã thành viên và số tuần.
- Lệnh xử lý bắt đầu bằng động từ như `audit_calendar.py`, `validate_data.py`. Tệp kiểm thử dùng `test_<chức_năng>.py`.
- Tên tệp kết quả dùng tên mô hình và loại kết quả, ví dụ [naive_random_walk_metrics.csv](reports/naive_random_walk_metrics.csv). Khi thư mục đã xác định thí nghiệm, dùng tên ngắn như [absa/metrics.csv](reports/absa/metrics.csv).
- Giữ tên theo quy ước công cụ như `README.md`, `Dockerfile`, `requirements-*.txt` và tên workflow. Giữ hậu tố phiên bản tensor khi các phiên bản có ý nghĩa khác nhau.

## Tái lập thực nghiệm

Chạy từ thư mục gốc sau khi kích hoạt môi trường Python 3.11. Chọn nhóm lệnh theo mục tiêu. Các kết quả tham chiếu của Giai đoạn 3 và 4 dùng PyTorch 2.2.2 trên CPU. Phiên bản thư viện và phần cứng khác có thể cho kết quả khác.

| Tệp phụ thuộc | Dùng cho |
|---|---|
| [requirements.txt](requirements.txt) | Xử lý dữ liệu, notebook, đồ thị và baseline |
| [requirements-test.txt](requirements-test.txt) | Kiểm tra dữ liệu, kiểm thử Radar và chấm lại dự báo đã lưu |
| [requirements-absa.txt](requirements-absa.txt) | Mã hóa và tinh chỉnh PhoBERT, chấm tin mới |
| [requirements-prod.txt](requirements-prod.txt) | API, Dashboard, MLflow, Prefect và DuckDB. Tệp này bao gồm `requirements.txt` |

### 1. Chấm lại dự báo đã lưu

Hai lệnh dưới đọc [dự báo Study](reports/ablation/study.parquet) và [Preperiod](reports/ablation/preperiod.parquet), sau đó ghi lại bảng CSV và biểu đồ trong `reports/ablation/`. Không cần tải trọng số PhoBERT.

```bash
python -m pip install -r requirements-test.txt
python -m src.evaluation.ablation_stats
MPLBACKEND=Agg python -m src.evaluation.ablation_plots
```

### 2. Dựng lại dữ liệu, đồ thị và baseline

```bash
python -m pip install -r requirements.txt
python -m src.pipeline --check
```

Chế độ `--check` chạy quy trình cơ sở cho hai rổ trong thư mục tạm rồi bỏ kết quả. Khi muốn cập nhật các tệp đầu ra trong repo, chạy lệnh sau.

```bash
python -m src.pipeline --config pipeline.toml
```

[Pipeline cơ sở](src/pipeline.py) đọc giá Vietcap đã lưu, các bảng đối chiếu và tin đã làm sạch. Chương trình xử lý giá, căn tin Study, dựng đặc trưng, đồ thị, baseline và backtest Preperiod. Chỉ thay các tệp đầu ra sau khi cả hai rổ chạy thành công. [Cấu hình](pipeline.toml) điều khiển nguồn dữ liệu, cách chọn rổ, lưới đồ thị và tỷ lệ chia tập.

Chạy `python -m src.data_collection.audit_calendar` để đối chiếu lại lịch Study với DNSE và cập nhật [các phiên bổ sung](data/calendar/missing_sessions.csv) cùng [các dòng OHLC cần xem xét](data/calendar/ohlc_review.csv).

### 3. Dựng lại tin Preperiod và tensor PhoBERT

Bước này cần mạng khi tải trọng số nền lần đầu. Nếu chỉ cần dùng Radar với checkpoint PhoBERT đã có, thực hiện hai lệnh đầu rồi khởi động Radar với `RADAR_SENTIMENT=phobert`.

```bash
python -m pip install -r requirements-absa.txt
python -c 'from src.sentiment_absa.encoder import download; download()'
python -m src.data_collection.preperiod_news
python -m src.sentiment_absa.train
python -m src.sentiment_absa.export
python -m src.evaluation.sentiment_contract --require-full-coverage
```

Mặc định bước bổ sung tin dùng bản lưu trong repo. Tùy chọn `--fetch` của `preperiod_news` tải lại CafeF. Các lệnh huấn luyện và xuất tensor cập nhật trọng số, báo cáo và dữ liệu dẫn xuất. Xem [nguồn trọng số và quy tắc gán nhãn](reports/absa/README.md).

### 4. Huấn luyện ST-GAT và chạy đối chứng

Khi cả hai rổ đã có tensor giá, đồ thị và cảm xúc tương ứng, chạy cặp mô hình Giai đoạn 3. Có thể dùng ngay tensor trong repo nếu chưa thay đổi đầu vào. Nếu dùng môi trường nghiên cứu tối thiểu, cài `requirements-test.txt` trước khi chạy.

```bash
STOCK_COHORT=study python -m src.evaluation.multimodal
STOCK_COHORT=preperiod python -m src.evaluation.multimodal
```

Mỗi lệnh ghi checkpoint đa phương thức và bảng dự báo của rổ được chọn. Để chạy lại toàn bộ 54 lượt của Giai đoạn 4 với các seed 42, 123 và 2026, làm theo [hướng dẫn chạy từng seed và tổng hợp](reports/ablation/README.md#chạy-lại). Chỉ dùng `--resume` khi dữ liệu, cấu hình và mã huấn luyện vẫn khớp với lần chạy bị gián đoạn.

## Kiểm tra trước khi commit

Dùng Python 3.11 trong môi trường ảo. Từ thư mục gốc, chạy các kiểm tra giống CI trên macOS hoặc Linux.

```bash
python -m pip install -r requirements-test.txt
python -m pip check
STOCK_COHORT=study python -m src.evaluation.validate_data
STOCK_COHORT=preperiod python -m src.evaluation.validate_data
python -m src.evaluation.sentiment_contract --require-full-coverage
python -m unittest discover -s tests -v
```

[Kiểm tra tự động](.github/workflows/pr-checks.yml) chạy khi mở, mở lại, cập nhật PR và khi push vào `main`. Test Radar dùng dữ liệu mô phỏng trong thư mục tạm. Xem [mốc so sánh và quy ước cảm xúc](reports/evaluation_protocol.md#dữ-liệu-cảm-xúc) và [lịch Radar](src/radar/README.md#lịch-giao-dịch).

[Đồng bộ Radar](.github/workflows/daily-radar-sync.yml) là quy trình riêng, có lịch chạy lúc 08:00 và 15:45 theo giờ Việt Nam từ thứ Hai đến thứ Sáu. Quy trình kiểm tra lịch giao dịch trước khi chạy và hỗ trợ kích hoạt thủ công.

## Nguồn dữ liệu và giới hạn

| Hạng mục | Cách xử lý |
|---|---|
| Lịch | Đối chiếu VNINDEX với [lịch tham chiếu 1.499 phiên](data/calendar/trading_calendar.csv). [Lịch DNSE 1.466 phiên](data/reference/dnse_calendar.csv) chỉ dùng để kiểm tra độ phủ và tính lại ngày tin cũ. [33 phiên bổ sung](data/calendar/missing_sessions.csv) có đủ 990 giá. [164 tin đổi phiên](data/processed/news_reassigned.csv) có cả ngày cũ và ngày mới. |
| OHLC | [Nhật ký sửa 7 dòng](data/processed/ohlc_corrections.csv) lưu cả ba nguồn. Nhân OHLC CafeF với tỷ số đóng cửa Vietcap/CafeF và làm tròn 2 chữ số. Giữ đóng cửa và khối lượng Vietcap. Sai khác cho phép so với DNSE là 0,5% cho đóng cửa và 0,6% cho OHLC. Ngoài ngưỡng thì dừng. Rổ trước kỳ có [9 dòng cần sửa](data/preperiod/processed/ohlc_corrections.csv), gồm 3 dòng MBS và không có PLC. Riêng giá mở MBS 15/05/2025 dùng Vietcap vì khớp DNSE trong 0,1% và khác CafeF. |
| Chuyển sàn | [Nhật ký 12 ngày–mã](data/processed/nontrading_sessions.csv) ghi nguồn xác minh. VND chuyển [sang HNX](https://thoibaonganhang.vn/vndirect-chuyen-san-sang-giao-dich-tren-hnx-113308.html) và [về HOSE](https://www.vndirect.com.vn/tin_vndirect/tb-chuyen-giao-dich-co-phieu-cong-ty-cp-chung-khoan-vndirect-ma-ck-vnd/). [CTR chuyển từ UPCoM sang HOSE](https://cafef.vn/viettel-construction-ctr-chuyen-niem-yet-hose-trong-thang-2-chot-gia-chao-san-85400-dong-co-phieu-20220215151004956.chn). Có 7 dòng vắng và 5 dòng CTR lặp trong khoảng ngừng giao dịch. Giá mang sang chỉ giữ trục thời gian. Loại nhãn này khi fit và kiểm định. Giá thiếu ngoài khoảng đã xác minh khiến quy trình dừng. |
| Ngành | [ICB cấp 2](data/reference/icb.csv) lấy từ trường `icbCode2` của [Vietcap](https://trading.vietcap.com.vn/api/price/symbols/getAll). Đồ thị tĩnh nối các mã cùng ICB. Sáu nhóm của [đề tài](src/data_collection/universe.py) dùng để lấy mẫu, tổng hợp tin và tính VAR. Rổ khảo sát có 11 mã ngành ICB phân biệt. |

### Cách chọn mã và nguy cơ thiên lệch

- **Khảo sát** giữ [30 mã ban đầu](data/processed/selected_30_tickers.csv) để khớp tin đã thu thập. Lựa chọn ban đầu dùng thanh khoản cả giai đoạn. Giá và tensor nằm trong `data/processed` và `data/tensors`. [Kết quả chia tập](data/processed/run_summary.json) và [baseline](reports/baseline_metrics.csv) thuộc rổ này.
- **Preperiod** dùng [30 mã chọn trước kỳ](data/preperiod/processed/selected_30_tickers.csv), có 5 mã khác rổ khảo sát. Chỉ dùng 250 phiên năm 2019 trong [bảng xếp hạng 47 ứng viên](data/preperiod/processed/candidate_ranks.csv). 46 mã có dữ liệu năm 2019, ICT bắt đầu năm 2020. Điều kiện gồm độ phủ tối thiểu 80% và ít nhất 90% số phiên có khối lượng dương và giá cao nhất lớn hơn giá thấp nhất. Mỗi nhóm lấy 5 mã có điểm cao nhất. Điểm gồm 60% hạng khối lượng trung vị và 40% hạng đảo của trung bình `|log_return| / volume` sau khi chặn ở phân vị 1% và 99%. Dùng khối lượng để tránh xếp hạng theo mức giá đã điều chỉnh hồi tố. Đây là thước đo theo số cổ phiếu, khác Amihud tính theo giá trị giao dịch. Các mô hình giá và đồ thị được huấn luyện lại riêng trong `data/preperiod`. Xem [chia tập](data/preperiod/processed/run_summary.json), [baseline cùng rổ](reports/preperiod/baseline_metrics.csv) và [báo cáo backtest](reports/portfolio_backtest_metrics.csv).

Việc chọn rổ trước kỳ loại ảnh hưởng trực tiếp của thanh khoản 2020–2025 lên xếp hạng. Danh sách ứng viên do nhóm lập, giá là bản điều chỉnh hồi tố và bảng ICB là ảnh chụp ngày 19/12/2026. Vẫn có thể có thiên lệch do doanh nghiệp còn tồn tại và thay đổi phân ngành. Chưa có lịch sử thành phần toàn thị trường và ICB theo từng thời điểm.

### Nguồn đối chiếu

Tệp `data/reference/candidates.parquet` lưu OHLCV của VNINDEX và 47 mã theo [API Vietcap](https://trading.vietcap.com.vn/api/chart/OHLCChart/gap-chart) từ 2019 đến hết 2025. Có thể tải riêng giá và ICB bằng `python -m src.data_collection.fetch_reference data/new_snapshot` vào thư mục chưa tồn tại. So sánh trước khi đổi cấu hình. Cần giữ các bảng đối chứng cùng thư mục tham chiếu gồm `transfers.csv`, [CafeF](data/reference/cafef.csv) và [10 dòng OHLC đối chứng DNSE của cả hai rổ](data/reference/dnse_ohlc.csv). Các dòng đối chứng lấy từ [lịch sử CafeF](https://cafef.vn/du-lieu/Ajax/PageNew/DataHistory/PriceHistory.ashx) và [DNSE](https://services.entrade.com.vn/chart-api/v2/ohlcs/stock), giá DNSE trong tệp tính bằng đồng.

Xem [quy ước đánh giá](reports/evaluation_protocol.md) và [đặc tả đồ thị](src/spillover_graph/README.md).
