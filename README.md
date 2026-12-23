<p align="center">
  <img src="docs/assets/vievolatility-3d.png" width="180" alt="Logo VieVolatility" />
</p>

<h1 align="center">VieVolatility</h1>

<p align="center">
  <strong>Dự báo biến động cổ phiếu Việt Nam trước giờ mở cửa</strong><br />
  Kết hợp dữ liệu giá, cảm xúc từ tin tức và đồ thị lan truyền liên ngành.
</p>

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&amp;logoColor=white" />
  <img alt="PyTorch Deep Learning" src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&amp;logoColor=white" />
  <img alt="Model ST-GAT" src="https://img.shields.io/badge/Model-ST--GAT-008E88" />
  <img alt="Model PhoBERT-ABSA" src="https://img.shields.io/badge/Model-PhoBERT--ABSA-7254C7" />
</p>

**Tiến độ** · Đã hoàn thành Giai đoạn 1–4. Giai đoạn 5 đang triển khai. Dashboard có [bốn tab tương tác](#hướng-dẫn-sử-dụng-dashboard), hỗ trợ giao diện sáng và tối trên máy tính và điện thoại. Đã có backtest Preperiod. Đã có [bản phát lại Preperiod](data/preperiod/release/README.md). Còn hoàn tất [kế hoạch bàn giao](reports/project_review.md).

[Mô tả đề tài](#mô-tả-đề-tài) · [Tiến độ](#tiến-độ) · [Chạy thử](#chạy-thử) · [Hướng dẫn Dashboard](#hướng-dẫn-sử-dụng-dashboard) · [Luồng xử lý](#luồng-xử-lý) · [Kết quả](#kết-quả) · [Cấu trúc](#cấu-trúc-dự-án) · [Tái lập](#tái-lập-thực-nghiệm) · [Kiểm thử](#kiểm-tra-trước-khi-commit)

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

Trước phiên **03/03/2025**, hệ thống dùng dữ liệu đến hết phiên **28/02/2025** để đưa ra một dự báo cho mỗi mã. Nếu VieVolatility hiển thị **2,8%** ở cột *Dự báo ngày*, con số này ước lượng độ biến động trong phiên. Nó không cho biết chiều tăng giảm hay giới hạn dao động của giá.

Sau khi phiên kết thúc, hệ thống dùng giá mở cửa, cao nhất, thấp nhất và đóng cửa để tính biến động thực tế theo công thức Garman–Klass và chấm sai số dự báo. Người dùng có thể xem kết quả trên [VieVolatility](#chạy-thử), đối chiếu với tin tức của từng mã và thử nghiệm cách phân bổ vốn trong danh mục mô phỏng.

## Tiến độ

| Giai đoạn | Trạng thái | Kết quả và việc còn lại |
|---|---|---|
| 1 · Dữ liệu và quy trình đánh giá | Hoàn thành | Chuẩn hóa lịch, đối chiếu giá, tách hai rổ, chia tập theo thời gian và kiểm tra đầu vào. Xem [quy ước đánh giá](reports/evaluation_protocol.md). |
| 2 · PhoBERT-ABSA | Hoàn thành | Bổ sung 2.015 tin cho HAX, HT1, ITD, MBS, NLG. Cả hai rổ đều có lịch sử tin cho 30/30 mã. Đã xuất [nhãn, điểm đánh giá và tensor cảm xúc](reports/absa/README.md). |
| 3 · ST-GAT đa phương thức | Hoàn thành | Kết hợp giá, đồ thị và tin tức. Đã lưu trọng số, dự báo và [đối chứng có và không có tin](reports/multimodal.md). Radar hỗ trợ cả hai kiến trúc. |
| 4 · Thực nghiệm loại bỏ thành phần | Hoàn thành | [9 cấu hình × 3 seed × 2 rổ](reports/ablation/README.md), 54 lượt huấn luyện và 22 phép kiểm định theo cặp. |
| 5 · Backtest và demo | Đang thực hiện | Đã có [backtest cơ sở](reports/portfolio_backtest_metrics.csv), danh mục mô phỏng và [VieVolatility](src/radar/README.md). Backtest đã có cả hai mô hình dùng đồ thị được chọn. Đã đóng gói bản phát lại với điểm PhoBERT có sẵn. Còn kiểm tra trên máy trình bày. |
| 6 · Bàn giao | Chưa hoàn tất | Đã có báo cáo từng phần. Còn tổng hợp báo cáo cuối kỳ, slide, nội dung bảo vệ và hướng dẫn tái lập cho bản nộp. |

### Việc ưu tiên cho Giai đoạn 5

- [x] Đối chiếu 6.360 cặp ngày–mã của mô hình đa phương thức trên Preperiod, dùng seed 42 và đồ thị đã chọn.
- [x] Chạy lại đối chứng giá và đồ thị cùng giai đoạn, kiểm tra QLIKE Test trong backtest với [bảng ST-GAT](reports/preperiod/multimodal_metrics.csv).
- [x] Đóng gói checkpoint Preperiod và kiểm tra bốn tab qua API trong kho tạm.
- [ ] Thử giao diện trên máy trình bày, kiểm tra mạng cho Plotly và chốt kịch bản demo.

## Chạy thử

### Phát lại kết quả nghiên cứu

Dùng Python 3.11 trong môi trường dự án. Xem [cách cài đặt, kiểm tra và xuất ZIP](data/preperiod/release/README.md) nếu dùng máy mới.

```sh
python -m src.radar.research
```

Mở [VieVolatility](http://127.0.0.1:8000). Nhãn **Preperiod** cho biết Dashboard đang phát lại phiên 31/12/2025 từ dữ liệu đóng cửa đến 30/12. Chọn FPT để đối chiếu dự báo và thực tế. Tab Danh mục tách kết quả công bố khỏi mô phỏng tùy chỉnh. Tab Giám sát hiển thị QLIKE Test 0,562169 trên 6.360 dự báo. Chế độ này dùng kho tạm và điểm PhoBERT có sẵn, không đồng bộ hay huấn luyện. Các hướng dẫn dùng kho live bên dưới dành cho vận hành với dữ liệu mới.

### Xem kết quả ngay trên GitHub

- [Notebook khảo sát giá và tin tức](reports/market_news_eda.ipynb) trình bày dữ liệu, tương quan và dự báo đơn giản dùng biến động phiên trước.
- [Báo cáo PhoBERT](reports/absa/README.md) giải thích cách gán nhãn. [Báo cáo ST-GAT](reports/multimodal.md) giải thích cách đưa tin vào mô hình.
- [Bảng so sánh 9 cấu hình](reports/ablation/summary.csv) và [kiểm định](reports/ablation/comparisons.csv) cho phép đối chiếu kết quả mà không cần huấn luyện lại.

### Mở Dashboard bằng Python

> **Radar chỉ suy luận từ mô hình đã lưu.** Khi thiếu checkpoint, trang vẫn mở và hiển thị tên tệp cần bổ sung. Khởi động, mở tab, đồng bộ, bù dữ liệu và lịch nền đều không huấn luyện. Không cần chạy pipeline nghiên cứu để mở giao diện.

**Chuẩn bị mô hình.** Với rổ mặc định `preperiod`, khôi phục bộ tệp cùng phiên bản từ một bản xuất Radar tin cậy vào kho vận hành. Thư mục này được Git bỏ qua, nên một bản clone mới chưa có mô hình phục vụ.

```text
data/live/registry/
├── champion/
│   ├── checkpoint.pt
│   └── metadata.json
├── challenger/                 # Tùy chọn, cần cả hai tệp như champion
└── baselines_predictions.npz   # Tùy chọn, dự báo đối chứng khớp dữ liệu
```

Nếu dùng `RADAR_LIVE_DIR`, đặt `registry/` trong thư mục đó. Chọn bộ tệp đúng rổ, mã, đặc trưng và cấu hình PhoBERT. Tệp nghiên cứu `multimodal_st_gat.pt` đứng riêng chưa đủ để thay cho bộ tệp Radar. Sau khi bổ sung, nhấn **Thử lại**. Xem [hướng dẫn vận hành](src/radar/README.md) nếu dùng Docker.

Các lệnh dưới đây dùng Python 3.11 và terminal macOS/Linux. Nếu đã có repo, bắt đầu từ thư mục chứa `pipeline.toml` và bỏ qua hai lệnh đầu.

```bash
git clone https://github.com/UserLMC/BTL_DAaM_vn-stock-volatility-mining.git
cd BTL_DAaM_vn-stock-volatility-mining
python3.11 -m venv "$HOME/.venvs/vn-stock-radar"
source "$HOME/.venvs/vn-stock-radar/bin/activate"
python -m pip install -r requirements-prod.txt
python -m uvicorn src.radar.api:app --host 127.0.0.1 --port 8000
```

Đợi máy chủ khởi động xong rồi mở **[VieVolatility](http://127.0.0.1:8000/)**. Lần đầu Radar tạo kho `data/live/` từ dữ liệu nghiên cứu và tìm mô hình đã lưu. Dừng bằng `Ctrl+C`. Trình duyệt cần truy cập Plotly CDN để hiển thị biểu đồ ở ba tab ngoài Tổng quan.

**Chạy lại ở những lần sau.** Từ thư mục gốc của dự án, dùng môi trường đã cài ở trên.

```bash
source "$HOME/.venvs/vn-stock-radar/bin/activate"
python -m uvicorn src.radar.api:app --host 127.0.0.1 --port 8000
```

| Hướng dẫn từng tab | Thao tác thử | API đọc dữ liệu |
|---|---|---|
| [Tổng quan](#tổng-quan) | Tìm FPT, đổi cửa sổ 20/60/90 phiên, so sánh thực tế với ST-GAT và HAR-RV, đọc tin theo mã | [Dự báo](http://127.0.0.1:8000/api/v1/radar/latest) · [FPT](http://127.0.0.1:8000/api/v1/radar/ticker/FPT) |
| [Lan truyền](#lan-truyền) | Đổi phiên, lọc cạnh khác ngành, xem ma trận FEVD và chỉ số lan truyền toàn thị trường TSI | [Đồ thị](http://127.0.0.1:8000/api/v1/spillover/network) |
| [Danh mục](#danh-mục) | Điều chỉnh trần tỷ trọng, chu kỳ tái cân bằng và phí. So sánh tăng trưởng tài sản, sụt giảm và lượng cổ phiếu chờ về | [Backtest](http://127.0.0.1:8000/api/v1/portfolio/backtest) · [Danh mục mô phỏng](http://127.0.0.1:8000/api/v1/portfolio/paper-trading) |
| [Giám sát](#giám-sát) | Xem QLIKE trượt 20 phiên, phiên bản mô hình, thành phần đang hoạt động và nhật ký dữ liệu | [Giám sát](http://127.0.0.1:8000/api/v1/monitoring/overview) |

**Kiểm tra phiên dữ liệu trước khi demo.** Dữ liệu nghiên cứu kết thúc ngày 31/12/2025. Radar có thể hiển thị ngày mới hơn nếu kho vận hành đã đồng bộ. Xem [trạng thái API](http://127.0.0.1:8000/api/v1/health) để kiểm tra `last_closed_date`, `next_trading_date`, `plugins.sentiment.active_provider` và `plugins.forecaster.active_provider`. Tài liệu tương tác nằm tại [Swagger UI](http://127.0.0.1:8000/docs).

Chế độ `RADAR_SENTIMENT=auto` chọn PhoBERT khi đủ thư viện và trọng số, nếu thiếu sẽ dùng từ khóa. Việc cài thêm PhoBERT không tự thay checkpoint đang phục vụ. Xem [hướng dẫn chấm cảm xúc](src/radar/README.md#chấm-cảm-xúc) để kiểm tra cấu hình suy luận. Chỉ dùng các lệnh đồng bộ khi muốn cập nhật kho vận hành.

### Chạy bằng Docker Compose

[Dịch vụ Compose](docker-compose.yml) gồm FastAPI, MLflow và bộ lập lịch Radar. Bộ lập lịch có thể tải dữ liệu mới. Bản Docker mặc định dùng bộ chấm từ khóa. Nếu chỉ cần xem dữ liệu đã lưu, ưu tiên cách chạy Python bên trên.

```bash
docker compose up --build -d --wait
docker compose ps
docker compose logs --tail 80 radar-api
```

Mở [Dashboard](http://localhost:8000/) hoặc [MLflow](http://localhost:5000/). Dùng `docker compose down` để dừng các dịch vụ và giữ volume dữ liệu. Xem [tài liệu vận hành](src/radar/README.md) để chạy từng tác vụ từ dòng lệnh.

## Hướng dẫn sử dụng Dashboard

[**Tổng quan**](#tổng-quan) · [**Lan truyền**](#lan-truyền) · [**Danh mục**](#danh-mục) · [**Giám sát**](#giám-sát) · [**Đồng bộ**](#đồng-bộ-dữ-liệu) · [**Xử lý sự cố**](#xử-lý-sự-cố)

Mở [VieVolatility](http://127.0.0.1:8000/) sau khi [khởi động máy chủ](#mở-dashboard-bằng-python). Để thử cả bốn tab với dữ liệu đã lưu, làm theo các ví dụ bên dưới. Có thể bỏ qua **Đồng bộ** trong lúc demo.

### Thanh điều hướng và giao diện

- **Ngày dữ liệu.** Đọc *Dữ liệu đóng cửa đến* để biết phiên gần nhất đã có giá và *Phiên dự báo* để biết ngày mô hình đang dự báo. *Đã kết nối* cho biết trình duyệt liên lạc được với máy chủ. Hãy kiểm tra ngày trước khi sử dụng kết quả.
- **Sáng và tối.** Lần đầu mở trang, Dashboard dùng nền tối. Nhấn ☀️ cạnh **Đồng bộ** để chuyển sang nền sáng, nhấn 🌙 để quay lại nền tối. Cả bốn tab, bảng và biểu đồ đổi màu ngay, giữ nguyên bộ lọc và tham số đang chọn.
- **Ghi nhớ lựa chọn.** Trình duyệt lưu giao diện và danh sách mã đánh dấu sao trong `localStorage`. Mở lại bằng cùng trình duyệt, hồ sơ và địa chỉ để dùng lại lựa chọn. `localhost:8000` và `127.0.0.1:8000` có vùng lưu riêng. Nếu chặn lưu trữ, lựa chọn có thể mất khi tải lại.
- **Biểu đồ thu nhỏ.** Các đường trên thẻ chỉ số tóm tắt tối đa 60 phiên gần nhất của chuỗi tương ứng. Rê chuột lên đường để xem số phiên. Bên dưới, dùng biểu đồ lớn để xem giá trị theo ngày.
- **Trên điện thoại.** Chạm vào mã trong bảng để cuộn đến phần chi tiết. Dùng **↑ Bảng theo dõi** để quay lại. Vuốt ngang bên trong các bảng rộng để xem thêm cột.

### Tổng quan

**Thử với FPT.** Nhấn `/` để đưa con trỏ vào ô tìm kiếm, nhập `FPT`, rồi nhấn ngôi sao bên cạnh mã. Xóa nội dung tìm kiếm và chọn **★ Đã lưu** để chỉ xem các mã đã đánh dấu. Nhấn lại nút này để bỏ lọc hoặc nhấn lại ngôi sao để bỏ lưu mã.

1. **Đọc bốn thẻ đầu trang.** Đồng hồ thể hiện chỉ số lan truyền toàn thị trường (TSI). Mỗi chấm trên thẻ rủi ro đại diện cho một mã. Các cột nhỏ xếp biến động năm hóa từ thấp đến cao. Vòng tròn cho biết tỷ lệ mã có biến động dự báo vượt trung bình 20 phiên (MA20).
2. **Lọc và sắp xếp.** Kết hợp ô tìm kiếm với bộ lọc ngành, mức rủi ro và danh sách đã lưu. Nhấn tiêu đề cột để sắp xếp, nhấn lần nữa để đảo chiều. Bộ đếm cho biết số mã đang hiện trên tổng số mã. Nếu không có kết quả, chọn **Xóa bộ lọc**.
3. **So sánh dự báo.** Chọn một dòng rồi đổi giữa **20 / 60 / 90 phiên**. Nhấn tên **Thực tế**, **HAR-RV** hoặc **ST-GAT** để ẩn hoặc hiện từng đường. Biểu đồ luôn giữ ít nhất một đường. Rê chuột, chạm hoặc đặt tiêu điểm vào biểu đồ và dùng phím `←` / `→` để xem từng phiên. Điểm ST-GAT ở phiên kế tiếp là dự báo đang chờ giá thực tế.
4. **Xem bối cảnh.** Đối chiếu biến động phiên trước, MA20, phân vị, tỷ trọng mô phỏng, nguồn lan truyền, số tin 5 phiên, điểm cảm xúc và khía cạnh nổi bật. Dưới biểu đồ có tên mô hình, phiên bản và QLIKE kiểm thử. Trong **Tin liên quan**, nhấn tiêu đề có liên kết để mở bài gốc.

| Chỉ số | Cách đọc |
|---|---|
| Dự báo ngày | Ước lượng mức biến động. Ví dụ, 2,4% không cho biết giá sẽ tăng hay giảm. |
| So với MA20 | Nếu biến động dự báo là 2,4% và trung bình biến động thực tế 20 phiên là 2,0%, cột này hiển thị **+20%**. Đây là mức chênh lệch tương đối của biến động. |
| Phân vị và rủi ro | P88 nghĩa là khoảng 88% số phiên lịch sử của chính mã đó có biến động thực tế thấp hơn hoặc bằng dự báo. Hệ thống xếp **Thấp** dưới P30, **Bình thường** từ P30 đến dưới P75, **Tăng** từ P75 đến dưới P90 và **Cao** từ P90. |
| Tỷ trọng | Tỷ lệ vốn mô phỏng cho từng mã. Xem tab **Danh mục** để khảo sát tác động của chi phí và giới hạn giao dịch. |

### Lan truyền

**Thử với HPG.** Chọn một **Phiên phân tích**, đặt **Liên kết** ở **Top 25**, chọn `HPG` trong **Cổ phiếu** hoặc bấm vào nút HPG trên mạng. Bật rồi tắt **Chỉ khác ngành** để so sánh các liên kết. Bấm lại nút HPG hoặc chọn **Tất cả mã** để xem toàn mạng.

- **Bốn thẻ đầu trang** hiển thị TSI của phiên đã chọn, ngành truyền ròng nhiều nhất, ngành nhận ròng nhiều nhất và mã có PageRank cao nhất. Lọc một mã chỉ thu hẹp mạng hiển thị. Các thẻ vẫn mô tả toàn thị trường trong phiên đó.
- **Mạng cổ phiếu.** Màu nút phân biệt sáu ngành, kích thước phản ánh PageRank. Rê chuột lên nút để xem mức truyền, mức nhận và nguồn lan truyền chính. **Top 25 / 45 / 80** là giới hạn số liên kết mạnh nhất sau lọc. Bộ đếm có thể nhỏ hơn giới hạn.
- **Ma trận FEVD.** Đọc từ **cột truyền** sang **hàng nhận**. Ví dụ, ô ở cột *Ngân hàng*, hàng *Bất động sản* cho biết phần biến động sai số dự báo của ngành bất động sản mà mô hình quy cho cú sốc từ ngân hàng. Ô sáng hơn biểu thị tỷ lệ cao hơn.
- **Lan truyền ròng.** Lấy mức truyền sang các ngành khác trừ mức nhận từ các ngành khác. Giá trị dương biểu thị truyền ròng, giá trị âm biểu thị nhận ròng.
- **Lịch sử TSI.** Đường biểu diễn kết thúc tại phiên phân tích. So sánh với hai đường tham chiếu P80 và P95 để nhận biết mức tăng và mức cảnh báo. Khi xem phiên cũ, đọc ngày trên thẻ TSI để phân biệt với phiên dự báo mới nhất ở đầu trang.

### Danh mục

Tab này có hai phần dùng dữ liệu riêng. **Kiểm thử lịch sử** so sánh các chiến lược trên cùng giai đoạn ngoài mẫu. **Danh mục mô phỏng** phía dưới theo dõi tài khoản vốn đầu kỳ 1 tỷ đồng, các vị thế và lệnh đã mô phỏng.

**Thử so sánh hai chu kỳ tái cân bằng**

1. Chọn **Chiến lược xem nhanh**, chẳng hạn `ST-GAT (T+2.5 + Turnover Ctrl)`. Ghi lại khoảng ngày, số phiên và bốn chỉ số gồm lợi nhuận ròng, sụt giảm tối đa, Sharpe ròng và biến động năm hóa. Dòng tương ứng trong bảng được tô sáng.
2. Giữ nguyên các tham số khác, đổi **Chu kỳ tái cân bằng** từ mỗi phiên sang 5 phiên. Khi có thông báo tham số đã thay đổi, kết quả trên màn hình vẫn thuộc lần chạy trước. Nhấn **Chạy mô phỏng** và đợi thông báo cập nhật.
3. Đối chiếu lợi nhuận ròng, Sharpe, vòng quay trung bình mỗi ngày và mức sụt giảm. Dùng biểu đồ **Tăng trưởng tài sản ròng** (NAV ban đầu bằng 1) và **Mức sụt giảm** để xem thời điểm các chiến lược phân kỳ. Nhấn tên chiến lược trong chú thích để ẩn hoặc hiện đường tương ứng.
4. Chọn **Khôi phục mặc định** rồi nhấn **Chạy mô phỏng** để tính lại theo cấu hình ban đầu.

| Thiết lập | Tác dụng trong mô phỏng |
|---|---|
| Khóa thanh toán T+2.5 | Khi bật, lô mua lúc mở cửa phiên *t* có thể bán từ lúc mở cửa phiên *t+3* theo quy ước của dự án. |
| Ngưỡng giao dịch | Bỏ qua thay đổi tỷ trọng nhỏ hơn ngưỡng sau khi làm mượt. |
| Hệ số EWMA (α) | α càng lớn, tỷ trọng sau khi làm mượt càng gần mục tiêu mới. |
| Chu kỳ tái cân bằng | Chọn 1, 3, 5 hoặc 10 phiên giữa hai lần điều chỉnh. |
| Tỷ trọng tối đa | Đặt trần phân bổ cho một mã, có xét các lô đang bị khóa. |
| Phí mua / bán và thuế | Nhập chi phí theo điểm cơ bản (bps). Ví dụ, 15 bps tương đương 0,15%. |

Bảng so sánh hai cách tái cân bằng của ST-GAT với GARCH(1,1), HAR-RV, XGBoost, danh mục chia đều và VN-Index. Ngoài bốn chỉ số đầu trang, bảng có QLIKE kiểm thử, Sharpe trước phí, tăng trưởng kép năm (CAGR), tỷ lệ Calmar, vòng quay và số lần chạm giới hạn thanh toán.

Các chiến lược đối chứng có quy tắc riêng. Ví dụ, ST-GAT tái cân bằng hằng ngày dùng ngưỡng bằng 0 và α bằng 1. Xem [cấu hình từng chiến lược](src/radar/service.py) và [cách mô phỏng khớp lệnh](src/radar/quant_engine.py).

**Đọc tài khoản mô phỏng.** Cuộn xuống để xem NAV, lãi/lỗ sau phí và thuế, tiền mặt, giá trị cổ phiếu đang khóa và tổng chi phí. Đối chiếu số cổ phiếu khả dụng, khóa T+1 và T+2 với ngày mua, ngày được bán, khối lượng, giá khớp, phí và lý do trong nhật ký. Chạy lại kiểm thử lịch sử không sửa sổ lệnh này. Dashboard không gửi lệnh ra thị trường.

### Giám sát

**Kiểm tra mô hình đang phục vụ.** Tìm dòng **Champion** trong bảng **Champion và ứng viên ST-GAT**. Đối chiếu tên mô hình với tab **Tổng quan**. Xem **Thành phần hệ thống** để biết bộ chấm cảm xúc đang dùng PhoBERT hay từ khóa, bộ dựng đồ thị và bộ dự báo đang hoạt động.

- **Bốn thẻ đầu trang** hiển thị QLIKE trượt của ST-GAT và HAR-RV, biến động thực tế và dự báo ST-GAT gần nhất. QLIKE càng thấp thì sai số theo thước đo này càng nhỏ.
- **Diễn biến mô hình.** Chọn **20 phiên**, **60 phiên** hoặc **Tất cả** để đổi phạm vi của cả hai biểu đồ. Lựa chọn chỉ thay đổi phần lịch sử hiển thị. Cửa sổ tính QLIKE vẫn là 20 phiên. Biểu đồ sai số có thêm GARCH(1,1) để đối chiếu. Biểu đồ còn lại đặt biến động thực tế và dự báo cạnh nhau.
- **Champion và ứng viên ST-GAT** tách điểm kiểm thử khỏi QLIKE thực tế. Champion cố định tạo dự báo chính thức. Radar dùng 20 phiên hợp lệ gần nhất để đối chiếu với ứng viên. [Cách chấm điểm hai mô hình](src/radar/README.md#đối-chiếu-hai-mô-hình).
- **Nhật ký kiểm tra dữ liệu.** Lọc theo **Thông tin**, **Cảnh báo** hoặc **Lỗi**. Xem thời gian UTC, hạng mục, mã, phiên và thông điệp để xác định sự kiện cần kiểm tra. Chọn **Tất cả mức độ** để bỏ lọc.

| Trạng thái | So sánh QLIKE trượt gần nhất |
|---|---|
| `BASELINE_UNAVAILABLE` | Thiếu dự báo HAR-RV phù hợp. Chưa thể kết luận về độ lệch của mô hình. |
| `HEALTHY` | ST-GAT thấp hơn hoặc bằng HAR-RV. |
| `WATCH` | ST-GAT cao hơn HAR-RV tối đa 5%. |
| `RETRAIN_RECOMMENDED` | ST-GAT cao hơn HAR-RV trên 5%. Đây là khuyến nghị kiểm tra và huấn luyện lại. |

### Đồng bộ dữ liệu

Các tác vụ trong **Đồng bộ** cần kết nối tới nguồn dữ liệu và có thể ghi vào kho vận hành `data/live/`. Chọn tác vụ phù hợp, chờ thông báo hoàn tất rồi kiểm tra lại ngày dữ liệu. Nếu chỉ muốn xem lại dữ liệu hiện có, tải lại trang.

| Mục trong menu | Khi sử dụng |
|---|---|
| **Quét tin trước phiên** | Lấy tin mới và cập nhật dự báo phiên kế tiếp. |
| **Cập nhật giá đóng cửa** | Bổ sung dữ liệu thị trường sau phiên và cập nhật kết quả theo giá mới. |
| **Bù giá và tin còn thiếu** | Bổ sung giá và tin, giữ nguyên mô hình. Nếu thiếu checkpoint, tác vụ vẫn có thể lưu dữ liệu và báo chưa cập nhật dự báo. |
| **Tài liệu API** | Mở [Swagger UI](http://127.0.0.1:8000/docs) để xem tham số và cấu trúc dữ liệu. |

### Xử lý sự cố

| Hiện tượng | Cách kiểm tra |
|---|---|
| **Chưa có mô hình dự báo** | Kiểm tra `registry/champion/` theo [hướng dẫn chuẩn bị](#mở-dashboard-bằng-python). API trạng thái báo `checkpoint_missing`. API dự báo và `/api/v1/ready` trả HTTP 503. |
| Thiếu đường HAR-RV, GARCH hoặc XGBoost | Kiểm tra `registry/baselines_predictions.npz`. Sau đồng bộ, các chuỗi đối chứng có thể hết hạn. Radar bỏ qua chuỗi thiếu thay vì tự khớp lại mô hình. |
| `No module named uvicorn` | Kích hoạt lại môi trường ảo đã tạo, chạy `python -m pip install -r requirements-prod.txt` rồi khởi động bằng `python -m uvicorn` như [hướng dẫn](#mở-dashboard-bằng-python). |
| Không mở được Dashboard | Giữ terminal chạy máy chủ, kiểm tra [API trạng thái](http://127.0.0.1:8000/api/v1/health) và đối chiếu cổng với lệnh khởi động. |
| Tổng quan hoạt động nhưng ba tab còn lại thiếu biểu đồ | Kiểm tra trình duyệt có tải được Plotly từ `cdn.plot.ly` rồi nhấn **Thử lại**. |
| Vẫn thấy giao diện cũ | Tải lại bỏ qua bộ nhớ đệm bằng `⌘ + Shift + R` trên macOS hoặc `Ctrl + Shift + R` trên Windows/Linux. |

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
    Y --> V["VieVolatility và danh mục mô phỏng"]
```

Sơ đồ mô tả các nhánh của mô hình đa phương thức. Mỗi thí nghiệm có thể tắt một số nhánh. Radar dùng cấu hình của checkpoint đang phục vụ.

1. **Giá và nhãn.** Biến động thực tế của phiên mục tiêu được tính từ giá mở cửa, cao nhất, thấp nhất và đóng cửa theo Garman–Klass. Đầu vào gồm biến động phiên trước, trung bình 5 và 22 phiên, khối lượng bất thường và RSI 14 phiên.
2. **Tin tức.** PhoBERT chấm riêng kết quả kinh doanh, chính sách vĩ mô, quản trị doanh nghiệp và thị trường/ngành. Bốn điểm được ghép với số tin đã biến đổi log, mức bất thường của lượng tin, độ phân tán và cờ có tin trực tiếp. Khi thiếu tin, điểm có thể còn ảnh hưởng từ lịch sử và ngành.
3. **Đồ thị.** ICB thể hiện quan hệ cùng ngành. Mô hình VAR và phân rã phương sai sai số dự báo (FEVD) ước lượng mức lan truyền động. [Walk-forward trên ST-GAT](reports/evaluation_protocol.md#chọn-gamma-và-chân-trời-fevd) chọn tỷ lệ trộn γ và chân trời FEVD H cho từng rổ. Thử H bằng 1, 3, 5 và 10 phiên với W = 30 và Top-k = 3. Mục tiêu dự báo vẫn là biến động phiên kế tiếp.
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

[ST-GAT walk-forward](reports/multimodal.md) chọn **γ = 0,75, H = 1** cho Study và **γ = 0,25, H = 1** cho Preperiod. QLIKE trung bình trên ba giai đoạn và ba seed lần lượt là 0,403858 và 0,421776. Xem [biểu đồ Study](reports/figures/grid_search_heatmap.png) và [biểu đồ Preperiod](reports/preperiod/figures/grid_search_heatmap.png).

Bảng dưới trích [QLIKE trung bình ba seed](reports/ablation/summary.csv). Chọn cấu hình theo Validation, dùng RMSE nếu QLIKE bằng nhau. Mỗi lượt chấm Test trên cùng 6.360 cặp ngày–mã của rổ tương ứng.

| Cấu hình | Study Validation | Study Test | Preperiod Validation | Preperiod Test |
|---|---:|---:|---:|---:|
| ICB, chỉ giá | 0,398381 | 0,534358 | **0,418529** | 0,566808 |
| ICB và bốn điểm cảm xúc | 0,398373 | 0,534536 | 0,418572 | 0,566933 |
| ICB và đủ tám kênh tin | 0,398451 | 0,538464 | 0,418700 | 0,566757 |
| Đồ thị động và đủ tin | 0,398838 | 0,541000 | 0,419534 | 0,564342 |
| Đồ thị hỗn hợp và đủ tin | **0,398114** | 0,534731 | 0,418613 | 0,565594 |

Trong chín cấu hình đối chứng, QLIKE Validation trung bình thấp nhất thuộc về đồ thị trộn đều với đủ tin trên Study và ICB chỉ giá trên Preperiod. Tỷ lệ trộn của mô hình chính được chọn riêng bằng walk-forward trên lưới rộng hơn.

[Kiểm định theo cặp](reports/ablation/comparisons.csv) cho thấy 4 trong 22 cặp đạt ngưỡng 5% sau hiệu chỉnh Holm, đều trên Study. Chẳng hạn, khi giữ đủ tin, trộn đều hai đồ thị giảm QLIKE Test so với ICB thuần. [Phân tích theo nhóm](reports/ablation/segments.csv) cho thấy tác động của tin khác nhau theo rổ và độ phủ tin.

![Chênh lệch QLIKE theo cặp và khoảng tin cậy 95% trên hai rổ](reports/ablation/effects.png)

Xem [độ ổn định qua ba seed](reports/ablation/seeds.png), [phương pháp kiểm định](reports/ablation/README.md) và các baseline giá của [Study](reports/baseline_metrics.csv) và [Preperiod](reports/preperiod/baseline_metrics.csv).

### Phạm vi của kết quả danh mục

[Bảng backtest Preperiod](reports/portfolio_backtest_metrics.csv) có ST-GAT giá và đồ thị, ST-GAT thêm PhoBERT, các baseline, danh mục đều và VN-Index. Hai mô hình ST-GAT dùng γ = 0,25, H = 1 và seed 42. QLIKE Test lần lượt là 0,562375 và 0,562169, khớp với [bảng dự báo](reports/preperiod/multimodal_metrics.csv).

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
| Xếp hạng γ và H | [Study](data/processed/graph_grid_search.csv) | [Preperiod](data/preperiod/processed/graph_grid_search.csv) |
| Theo từng giai đoạn và seed | [Study](data/processed/graph_walk_forward.csv) | [Preperiod](data/preperiod/processed/graph_walk_forward.csv) |
| ST-GAT, seed 42 | [Điểm Study](reports/multimodal_metrics.csv) | [Điểm Preperiod](reports/preperiod/multimodal_metrics.csv) |
| Dự báo Test, seed 42 | [CSV Study](reports/multimodal_predictions.csv) | [CSV Preperiod](reports/preperiod/multimodal_predictions.csv) |

Khi ghép tensor, đối chiếu cả tên rổ, ngày và thứ tự mã. Mỗi thư mục tensor có các tệp `market_tensors.pt`, `graph_adj_tensors_v2.pt` và `sentiment_tensors_v2.pt`. Kho vận hành `data/live/`, trọng số nền `data/absa/backbone/` và bộ nhớ đệm `data/absa/cache/` được tạo cục bộ và nằm ngoài Git.

### Quy ước đặt tên

- Dùng tiếng Anh và `snake_case` cho thư mục, mô-đun Python và tệp dữ liệu. Đặt tên theo chức năng, tránh mã thành viên và số tuần.
- Lệnh xử lý bắt đầu bằng động từ như `audit_calendar.py`, `validate_data.py`. Tệp kiểm thử dùng `test_<chức_năng>.py`.
- Tên tệp kết quả dùng tên mô hình và loại kết quả, ví dụ [naive_random_walk_metrics.csv](reports/naive_random_walk_metrics.csv). Khi thư mục đã xác định thí nghiệm, dùng tên ngắn như [absa/metrics.csv](reports/absa/metrics.csv).
- Giữ tên theo quy ước công cụ như `README.md`, `Dockerfile`, `requirements-*.txt` và tên workflow. Giữ hậu tố phiên bản tensor khi các phiên bản có ý nghĩa khác nhau.

## Tái lập thực nghiệm

Chạy từ thư mục gốc sau khi kích hoạt môi trường Python 3.11. Chọn nhóm lệnh theo mục tiêu. Các kết quả tham chiếu của Giai đoạn 3 và 4 dùng PyTorch 2.15.0 trên CPU. Phiên bản thư viện và phần cứng khác có thể cho kết quả khác.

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

### 2. Dựng lại dữ liệu, chọn đồ thị và huấn luyện mô hình

> **Phạm vi nghiên cứu.** Các bước 2–4 bên dưới có thể huấn luyện trên CPU, kể cả `src.pipeline --check`. Không dùng chúng để kiểm tra giao diện hoặc khi cần tránh huấn luyện CPU. Chỉ có GPU trên máy chưa đảm bảo mã hiện tại sử dụng GPU.

```bash
python -m pip install -r requirements.txt
python -m src.pipeline --check
```

Chế độ `--check` chạy quy trình cơ sở cho hai rổ trong thư mục tạm rồi bỏ kết quả. Khi muốn cập nhật các tệp đầu ra trong repo, chạy lệnh sau.

```bash
python -m src.pipeline --config pipeline.toml
```

[Pipeline cơ sở](src/pipeline.py) đọc giá Vietcap đã lưu, các bảng đối chiếu và tin đã làm sạch. Chương trình xử lý giá, căn tin Study, dùng lại hai tensor PhoBERT đã căn trễ, chạy 306 lượt ST-GAT để chọn đồ thị, huấn luyện lại cặp mô hình có và không có tin, chạy baseline và backtest Preperiod. Mặc định chạy tuần tự. Đặt biến môi trường `STOCK_WORKERS` để thay đổi số tiến trình tìm cấu hình, ví dụ `$env:STOCK_WORKERS = "3"` trong PowerShell. Chỉ thay các tệp đầu ra sau khi cả hai rổ chạy thành công. [Cấu hình](pipeline.toml) điều khiển nguồn dữ liệu, cách chọn rổ, lưới đồ thị và tỷ lệ chia tập.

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
