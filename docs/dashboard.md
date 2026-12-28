# Hướng dẫn phát lại Preperiod-2025.1

Mở [hướng dẫn cài đặt](research.md#mở-bản-phát-lại), chạy `python -m src.radar.research` tại thư mục gốc rồi truy cập [VieVolatility](http://127.0.0.1:8000/). Mô hình dùng dữ liệu đến **30/12/2025** để dự báo **31/12/2025**. Danh mục và Giám sát có thêm kết quả thực tế của phiên cuối để đối chiếu.

[**Tổng quan**](#tổng-quan) · [**Lan truyền**](#lan-truyền) · [**Danh mục**](#danh-mục) · [**Giám sát**](#giám-sát) · [**Xử lý sự cố**](#xử-lý-sự-cố)

### Thanh điều hướng và giao diện

- **Ngày dữ liệu.** Đọc *Dữ liệu đóng cửa đến* để biết phiên gần nhất đã có giá và *Phiên dự báo* để biết ngày mô hình đang dự báo. *Đã kết nối* cho biết trình duyệt liên lạc được với máy chủ. Hãy kiểm tra ngày trước khi sử dụng kết quả.
- **Sáng và tối.** Lần đầu mở trang, Dashboard dùng nền tối. Nhấn ☀️ để chuyển sang nền sáng, nhấn 🌙 để quay lại nền tối. Cả bốn tab, bảng và biểu đồ đổi màu ngay, giữ nguyên bộ lọc và tham số đang chọn.
- **Ghi nhớ lựa chọn.** Trình duyệt lưu giao diện và danh sách mã đánh dấu sao trong `localStorage`. Mở lại bằng cùng trình duyệt, hồ sơ và địa chỉ để dùng lại lựa chọn. `localhost:8000` và `127.0.0.1:8000` có vùng lưu riêng. Nếu chặn lưu trữ, lựa chọn có thể mất khi tải lại.
- **Biểu đồ thu nhỏ.** Các đường trên thẻ chỉ số tóm tắt tối đa 60 phiên gần nhất của chuỗi tương ứng. Rê chuột lên đường để xem số phiên. Bên dưới, dùng biểu đồ lớn để xem giá trị theo ngày.
- **Trên điện thoại.** Chạm vào mã trong bảng để cuộn đến phần chi tiết. Dùng **↑ Bảng theo dõi** để quay lại. Vuốt ngang bên trong các bảng rộng để xem thêm cột.

### Tổng quan

**Thử với FPT.** Nhấn `/` để đưa con trỏ vào ô tìm kiếm, nhập `FPT`, rồi nhấn ngôi sao bên cạnh mã. Xóa nội dung tìm kiếm và chọn **★ Đã lưu** để chỉ xem các mã đã đánh dấu. Nhấn lại nút này để bỏ lọc hoặc nhấn lại ngôi sao để bỏ lưu mã.

1. **Đọc bốn thẻ đầu trang.** Đồng hồ thể hiện chỉ số lan truyền toàn thị trường (TSI). Mỗi chấm trên thẻ rủi ro đại diện cho một mã. Các cột nhỏ xếp biến động năm hóa từ thấp đến cao. Vòng tròn cho biết tỷ lệ mã có biến động dự báo vượt trung bình 20 phiên (MA20).
2. **Lọc và sắp xếp.** Kết hợp ô tìm kiếm với bộ lọc ngành, mức rủi ro và danh sách đã lưu. Nhấn tiêu đề cột để sắp xếp, nhấn lần nữa để đảo chiều. Bộ đếm cho biết số mã đang hiện trên tổng số mã. Nếu không có kết quả, chọn **Xóa bộ lọc**.
3. **So sánh dự báo.** Chọn một dòng rồi đổi giữa **20 / 60 / 90 phiên**. Nhấn tên **Thực tế**, **HAR-RV** hoặc **ST-GAT** để ẩn hoặc hiện từng đường. Biểu đồ luôn giữ ít nhất một đường. Rê chuột, chạm hoặc đặt tiêu điểm vào biểu đồ và dùng phím `←` / `→` để xem từng phiên. Điểm ST-GAT cuối là dự báo cho phiên phát lại. Mức thực tế hiển thị riêng để đối chiếu.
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

Trong **Mô hình phát lại**, kiểm tra khoảng thời gian từ 03/03 đến 31/12/2025 và 6.360 dự báo của 30 mã. QLIKE toàn tập Test là **0,562169**. Đường QLIKE trượt chỉ đo các phiên trong cửa sổ tương ứng.

Xem **Thành phần hệ thống** để kiểm tra điểm tin PhoBERT đã lưu và cấu hình đồ thị. Đối chiếu [kết quả của mô hình](../reports/preperiod/multimodal_metrics.csv) với [các mô hình nền](../reports/preperiod/baseline_metrics.csv). Kết quả của [nghiên cứu cuối](../reports/final/README.md) được trình bày riêng.

### Xử lý sự cố

- Nếu cổng 8000 đang bận, chạy `python -m src.radar.research --port 8001` rồi mở [cổng 8001](http://127.0.0.1:8001/).
- Nếu ba tab ngoài Tổng quan thiếu biểu đồ, kiểm tra kết nối tới Plotly CDN và tải lại trang.
- Nếu máy chủ không khởi động, chạy `python -m src.radar.research --verify` để xác định tệp bị thiếu hoặc sai phiên bản. Xem [hướng dẫn gói phát lại](../data/preperiod/release/README.md).
