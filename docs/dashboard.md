# Hướng dẫn bản phát lại và Radar

Tài liệu này mô tả giao diện và dữ liệu phục vụ hiện có. Bản Preperiod-2025.1 độc lập với [báo cáo cuối](../reports/final/README.md). Không dùng chỉ số trên bản demo để thay cho kết quả G.

### Phát lại kết quả nghiên cứu

Dùng Python 3.11 trong môi trường dự án. Xem [cách cài đặt, kiểm tra và xuất ZIP](../data/preperiod/release/README.md) nếu dùng máy mới.

```sh
python -m src.radar.research
```

Mở [VieVolatility](http://127.0.0.1:8000). Nhãn **Preperiod** cho biết Dashboard đang phát lại phiên 31/12/2025 từ dữ liệu đóng cửa đến 30/12. Chọn FPT để đối chiếu dự báo và thực tế. Tab Danh mục tách kết quả công bố khỏi mô phỏng tùy chỉnh. Tab Giám sát hiển thị QLIKE Test 0,562169 trên 6.360 dự báo. Chế độ này dùng kho tạm và điểm PhoBERT có sẵn, không đồng bộ hay huấn luyện. Các hướng dẫn dùng kho live bên dưới dành cho vận hành với dữ liệu mới.

### Xem kết quả ngay trên GitHub

- [Notebook khảo sát giá và tin tức](../reports/market_news_eda.ipynb) trình bày dữ liệu, tương quan và dự báo đơn giản dùng biến động phiên trước.
- [Báo cáo PhoBERT](../reports/absa/README.md) giải thích cách gán nhãn. [Báo cáo ST-GAT](../reports/multimodal.md) giải thích cách đưa tin vào mô hình.
- [Bảng so sánh 9 cấu hình](../reports/ablation/summary.csv) và [kiểm định](../reports/ablation/comparisons.csv) cho phép đối chiếu kết quả mà không cần huấn luyện lại.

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

Nếu dùng `RADAR_LIVE_DIR`, đặt `registry/` trong thư mục đó. Chọn bộ tệp đúng rổ, mã, đặc trưng và cấu hình PhoBERT. Tệp nghiên cứu `multimodal_st_gat.pt` đứng riêng chưa đủ để thay cho bộ tệp Radar. Sau khi bổ sung, nhấn **Thử lại**. Xem [hướng dẫn vận hành](../src/radar/README.md) nếu dùng Docker.

Các lệnh dưới đây dùng Python 3.11 và terminal macOS/Linux. Nếu đã có repo, bắt đầu từ thư mục chứa `pipeline.toml` và bỏ qua hai lệnh đầu.

```bash
git clone https://github.com/UserLMC/BTL_DAaM_vn-stock-volatility-mining.git
cd BTL_DAaM_vn-stock-volatility-mining
python3.11 -m venv "$HOME/.venvs/vn-stock-radar"
source "$HOME/.venvs/vn-stock-radar/bin/activate"
python -m pip install -r requirements/prod.txt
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

**Kiểm tra phiên dữ liệu trước khi demo.** Bản phát lại kết thúc ngày 31/12/2025. Radar có thể hiển thị ngày mới hơn nếu kho vận hành đã đồng bộ. Xem [trạng thái API](http://127.0.0.1:8000/api/v1/health) để kiểm tra `last_closed_date`, `next_trading_date`, `plugins.sentiment.active_provider` và `plugins.forecaster.active_provider`. Tài liệu tương tác nằm tại [Swagger UI](http://127.0.0.1:8000/docs).

Chế độ `RADAR_SENTIMENT=auto` chọn PhoBERT khi đủ thư viện và trọng số, nếu thiếu sẽ dùng từ khóa. Việc cài thêm PhoBERT không tự thay checkpoint đang phục vụ. Xem [hướng dẫn chấm cảm xúc](../src/radar/README.md#chấm-cảm-xúc) để kiểm tra cấu hình suy luận. Chỉ dùng các lệnh đồng bộ khi muốn cập nhật kho vận hành.

### Chạy bằng Docker Compose

[Dịch vụ Compose](../docker-compose.yml) gồm FastAPI, MLflow và bộ lập lịch Radar. Bộ lập lịch có thể tải dữ liệu mới. Sao chép `.env.example` thành `.env` nếu chưa có. Cấu hình mẫu dùng PhoBERT và khởi tạo từ kho mô hình có sẵn. Cần chuẩn bị data/live/registry, data/absa/backbone và data/absa/cache trước khi dùng cấu hình này. Nếu chỉ cần xem dữ liệu đã lưu, ưu tiên cách chạy Python bên trên.

```bash
docker compose up --build -d --wait
docker compose ps
docker compose logs --tail 80 radar-api
```

Mở [Dashboard](http://localhost:8000/) hoặc [MLflow](http://localhost:5000/). Dùng `docker compose down` để dừng các dịch vụ và giữ volume dữ liệu. Xem [tài liệu vận hành](../src/radar/README.md) để chạy từng tác vụ từ dòng lệnh.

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

Các chiến lược đối chứng có quy tắc riêng. Ví dụ, ST-GAT tái cân bằng hằng ngày dùng ngưỡng bằng 0 và α bằng 1. Xem [cấu hình từng chiến lược](../src/radar/service.py) và [cách mô phỏng khớp lệnh](../src/radar/quant_engine.py).

**Đọc tài khoản mô phỏng.** Cuộn xuống để xem NAV, lãi/lỗ sau phí và thuế, tiền mặt, giá trị cổ phiếu đang khóa và tổng chi phí. Đối chiếu số cổ phiếu khả dụng, khóa T+1 và T+2 với ngày mua, ngày được bán, khối lượng, giá khớp, phí và lý do trong nhật ký. Chạy lại kiểm thử lịch sử không sửa sổ lệnh này. Dashboard không gửi lệnh ra thị trường.

### Giám sát

**Kiểm tra mô hình đang phục vụ.** Tìm dòng **Champion** trong bảng **Champion và ứng viên ST-GAT**. Đối chiếu tên mô hình với tab **Tổng quan**. Xem **Thành phần hệ thống** để biết bộ chấm cảm xúc đang dùng PhoBERT hay từ khóa, bộ dựng đồ thị và bộ dự báo đang hoạt động.

- **Bốn thẻ đầu trang** hiển thị QLIKE trượt của ST-GAT và HAR-RV, biến động thực tế và dự báo ST-GAT gần nhất. QLIKE càng thấp thì sai số theo thước đo này càng nhỏ.
- **Diễn biến mô hình.** Chọn **20 phiên**, **60 phiên** hoặc **Tất cả** để đổi phạm vi của cả hai biểu đồ. Lựa chọn chỉ thay đổi phần lịch sử hiển thị. Cửa sổ tính QLIKE vẫn là 20 phiên. Biểu đồ sai số có thêm GARCH(1,1) để đối chiếu. Biểu đồ còn lại đặt biến động thực tế và dự báo cạnh nhau.
- **Champion và ứng viên ST-GAT** tách điểm kiểm thử khỏi QLIKE thực tế. Champion cố định tạo dự báo chính thức. Radar dùng 20 phiên hợp lệ gần nhất để đối chiếu với ứng viên. [Cách chấm điểm hai mô hình](../src/radar/README.md#đối-chiếu-hai-mô-hình).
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
| `No module named uvicorn` | Kích hoạt lại môi trường ảo đã tạo, chạy `python -m pip install -r requirements/prod.txt` rồi khởi động bằng `python -m uvicorn` như [hướng dẫn](#mở-dashboard-bằng-python). |
| Không mở được Dashboard | Giữ terminal chạy máy chủ, kiểm tra [API trạng thái](http://127.0.0.1:8000/api/v1/health) và đối chiếu cổng với lệnh khởi động. |
| Tổng quan hoạt động nhưng ba tab còn lại thiếu biểu đồ | Kiểm tra trình duyệt có tải được Plotly từ `cdn.plot.ly` rồi nhấn **Thử lại**. |
| Vẫn thấy giao diện cũ | Tải lại bỏ qua bộ nhớ đệm bằng `⌘ + Shift + R` trên macOS hoặc `Ctrl + Shift + R` trên Windows/Linux. |
