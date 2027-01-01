# VieVolatility dự báo phiên kế tiếp như thế nào?

Radar ước tính **mức biến động trong một phiên** của từng mã trong rổ. Ví dụ, con số 2% là một ước lượng về độ biến động. Nó không cho biết giá sẽ tăng hay giảm 2%, không phải biên dao động chắc chắn và cũng không phải xác suất tăng giá.

## Giao diện người xem và quản lý

[Hướng dẫn đọc bản tin](http://127.0.0.1:8000/static/guide.html) dành cho người xem. Sau khi đăng nhập [Quản lý](http://127.0.0.1:8000/admin), chọn **Hướng dẫn quản lý** để tra cứu lịch chạy, cách thay mã, duyệt rổ và xử lý cảnh báo.

- [Bản tin](http://127.0.0.1:8000/) hiển thị ngày giá, phiên dự báo, cảnh báo nguồn, tóm tắt 6 ngành và danh sách mã. Chọn ngành để lọc và bấm vào một dòng để xem 60 phiên, khoảng ước tính và tin liên quan.
- [Phân tích sâu](http://127.0.0.1:8000/details) mở các báo cáo, lịch sử mô hình và giám sát. Đồng bộ trực tiếp trên bản động được chuyển sang khu vực quản lý.
- [Quản lý](http://127.0.0.1:8000/admin) yêu cầu khóa từ `RADAR_ADMIN_TOKEN` hoặc tệp `data/live/radar-admin.key` được tạo lần đầu trên máy chủ. Khóa không được đưa vào Git, URL hay nhật ký. Không chia sẻ tệp này. Trang dùng một khóa chung, chưa có tài khoản cá nhân. Giữ máy chủ trên địa chỉ cục bộ 127.0.0.1.

### Thay thế và khôi phục mã

Trong **Rổ đang dùng**, tìm mã → **Chỉnh sửa**, chọn tạm dừng hoặc loại, chọn mã dự phòng cùng ngành hoặc để hệ thống tự chọn, ghi lý do và xác nhận. Cả hai thao tác ngừng xét mã tới khi khôi phục. Nội dung thao tác và lý do được lưu riêng trong bảng `live_edits`. Việc loại khỏi rổ giữ nguyên lịch sử, dữ liệu giá và vị trí kỹ thuật của mã trong mô hình. Tại bộ lọc **Đã loại / tạm dừng**, chọn **Khôi phục** để cho phép xét lại. Mã vẫn cần đạt quy tắc dữ liệu và trạng thái chính thức.

Nếu đã chốt, thay đổi được ghi cho phiên kế tiếp. Mã thay thế phải còn đủ điều kiện khi tới ngày hiệu lực. Khi có thay đổi từ cửa sổ khác, tải lại trước khi sửa. Nhật ký hiển thị 100 thay đổi mã gần nhất và các tác vụ đồng bộ.

### Khám phá và duyệt phiên bản

Mỗi ngày từ 18:35 giờ Việt Nam, khi tiến trình lịch hoạt động, [bộ quét](../src/radar/discovery.py) đọc danh mục cổ phiếu từ Vietcap, đối chiếu sàn và phân nhóm sơ bộ bằng mã ICB cùng tên doanh nghiệp. Các mã chưa xác định được nhóm nằm trong **Cần xét ngành**. Việc mất tên trên nguồn chỉ tạo cảnh báo. Danh mục ứng viên cũ vẫn được giữ nếu lần tải thất bại hoặc nguồn thiếu nhiều mã.

Mặc định mỗi ngành hướng tới 8 mã đủ điều kiện gồm 5 mã dự báo và 3 mã dự phòng. Trong **Đồng bộ và cài đặt** có thể điều chỉnh thành 7–10 mã. Chỉ ngành thiếu mới cần kiểm tra thêm lịch sử, tối đa 80 lượt tải mã mỗi lần quét. Nhãn chưa kiểm tra không cho biết mã có đạt điều kiện hay không. Lịch sử trước nến đầu tiên được đánh dấu thiếu. Yêu cầu tối thiểu 120 phiên hợp lệ trong phần huấn luyện, đạt 80% độ phủ, 90% hoạt động trong cửa sổ một năm và có giá hợp lệ phiên gần nhất.

Khi bật tự tạo bản thử, nếu có mã bổ sung hoặc đổi sàn, hệ thống tạo tối đa một bản thử tự động mỗi tháng dữ liệu. Có thể dùng **Khám phá mã → Quét thị trường** để tải lại danh mục, chọn đề xuất hoặc tự gán ngành rồi thêm tối đa 18 mã và chọn **Tạo bản thử**. Tác vụ chạy trong kho riêng, tải dữ liệu giá và tin, huấn luyện lại và đánh giá hồi cứu. Kiểm tra kết quả và ngành trước khi bấm **Kích hoạt**. Nếu dữ liệu đã sang phiên khác hoặc có thay đổi quản lý trong khi huấn luyện, cần tạo lại bản thử. API và lịch đọc phiên bản mới qua `data/live/rolling.active`. Cần bỏ biến `RADAR_LIVE_DIR` khi muốn sử dụng cơ chế chuyển phiên bản trên giao diện.

## Rổ động trên bản live

[Radar cổng 8000](http://127.0.0.1:8000/) dùng hai mô hình P6 và M0. Phiên bản expanded02 mở rộng [47 mã gốc](../data/reference/candidate_universe.csv) lên 51 mã. Mỗi mã có vị trí cố định trên đồ thị. Radar chọn tối đa 30 mã để công bố dự báo, gồm 3 Core và 2 Satellite cho mỗi ngành trong 6 ngành. Các ứng viên dự phòng đủ điều kiện vẫn có thể cung cấp thông tin cho đồ thị. Việc đổi vai trò trong tập mã hiện tại không cần huấn luyện lại. Mở rộng ra ngoài danh sách này cần xây lại dữ liệu và mô hình.

| Thời điểm theo phiên mục tiêu | Quy tắc |
|---|---|
| Mỗi phiên | Kiểm tra trạng thái và chất lượng giá. Tạm giữ vị trí khi lỗi nguồn. Nếu cần thay thế, điền Core trước rồi tới Satellite bằng mã cùng ngành. Nếu thiếu ứng viên, để trống vị trí. |
| Phiên đầu tháng | Xếp hạng lại từng ngành dựa trên 12 tháng kết thúc ở phiên vừa đóng cửa. Ưu tiên khối lượng trung vị cao (60%) và mức thay đổi giá trên mỗi đơn vị khối lượng thấp (40%). Hai thành phần dùng thứ hạng phần trăm. |
| Đầu tháng 1, 4, 7, 10 | Chọn lại Satellite sau khi xác định Core. |
| Đầu tháng 1 và 7 | Chọn lại cả Core. Lần khởi tạo đầu tiên cũng chọn lại toàn bộ rổ. |

[Bộ chọn rổ](../src/radar/rolling.py) cần ít nhất 120 phiên trong cửa sổ. Mã đủ điều kiện cần có giá thật và khối lượng dương ở ít nhất 80% số phiên, có giao dịch với giá cao nhất lớn hơn giá thấp nhất ở ít nhất 90% số phiên và đủ dữ liệu để tính điểm.

- Khi thiếu nến nguồn hoặc giá bị cách ly, Radar đánh dấu `DATA_GAP`, tạm giữ vị trí Core hoặc Satellite cũ tối đa 2 phiên và ngừng phát hành dự báo cho mã đó. Trước phiên, bộ lập lịch thử xác minh lại ngày gần nhất. Nếu dữ liệu mới bị lỗi khi kiểm tra lại, Radar giữ nến hợp lệ đã có.
- Nến có khối lượng bằng 0 hoặc thiếu điều kiện chất lượng dẫn tới `WATCHLIST`. Ba phiên liên tiếp không có giá hợp lệ dẫn tới `UNAVAILABLE`. Khi đó vị trí được xét thay thế. Các trạng thái này không xác nhận mã bị đình chỉ. Sự kiện chính thức được ưu tiên.
- Trên mục **Rổ động**, `LOW` báo ngành đủ 5 dự báo nhưng còn dưới 2 mã dự phòng hợp lệ. `SHORT` báo có dưới 5 dự báo. Ngành có sự cố dữ liệu hoặc thiếu dự phòng làm trạng thái hệ thống chuyển sang `degraded`.

### Thông báo của HOSE và HNX

Kho live có thể nhận [văn bản từ sở](../src/radar/exchange_notices.py) qua `notice_queue.csv` trong thư mục kho, với tiêu đề `effective_date,ticker,status,url,sha256`. Dùng ngày hiệu lực `YYYY-MM-DD`, mã trong rổ, trạng thái `SUSPENDED` khi đình chỉ, `REMOVED` khi loại hoặc `ACTIVE` khi được xét lại. Mỗi ngày và mã chỉ có một sự kiện.

1. Nhập đường dẫn HTTPS trực tiếp tới PDF của HOSE hoặc HNX, để trống trường cuối. Chạy `python -m src.radar.cli sync-notices` để tải văn bản vào `notices/` và nhận mã SHA-256.
2. Đối chiếu mã, hành động và ngày hiệu lực trong văn bản. Điền mã SHA-256 của văn bản đã duyệt vào trường cuối. Giá trị này chỉ kiểm tra đúng tệp đã duyệt. Radar chưa tự dò mọi văn bản mới hoặc tự diễn giải PDF.
3. Lần đồng bộ kế tiếp tải lại văn bản, kiểm tra nội dung và ghi sự kiện đã duyệt vào `official_events.csv`. Có thể chạy lại lệnh ở bước 1 để nhập ngay. Nếu nội dung đã duyệt thay đổi hoặc trùng sự kiện, tác vụ báo lỗi. Dòng chưa duyệt được bỏ qua trong lịch tự động.

Vẫn có thể nhập sự kiện đã xác minh vào `universe_events.csv` với tiêu đề `effective_date,ticker,status`. Dùng một nguồn cho mỗi cặp ngày và mã. Sự kiện mới nhất có hiệu lực đến phiên mục tiêu được áp dụng trước bước kiểm tra chất lượng.

Mở **Rổ động** hoặc [lịch sử rổ](http://127.0.0.1:8000/api/v1/radar/universe?limit=20) để xem phiên bản tập mã, ngày nguồn, ngày mục tiêu, thứ hạng, vai trò cũ và mới, trạng thái và lý do. Rổ tạm có thể thay đổi trước giờ chốt. Sau khi lưu cặp dự báo, Radar khóa rổ của phiên đó và chỉ chấm các mã đã phát hành.

### Đọc kết quả hồi cứu

Trong **Giám sát → Sai số dự báo theo rổ**, phần hồi cứu chọn lại thành viên theo từng phiên kiểm thử bằng giá đến ngày trước đó. Radar dùng dự báo lịch sử của mô hình hiện tại và chỉ chấm các mã được chọn có giá thật, với độ phủ mỗi phiên từ 80% trở lên. QLIKE và RMSE ở đây tính trên toàn bộ cặp mã và phiên hợp lệ. Xem từng ngày trong `membership_replay.json` và chạy lại bằng `python -m src.radar.cli replay-universe` sau khi dữ liệu thay đổi.

Kết quả phụ thuộc danh sách ứng viên, lịch sử giá, tin và sự kiện hiện có. Đây là đánh giá hồi cứu việc chọn thành viên, không tái tạo chính xác mọi đầu vào đã có tại thời điểm phát hành xưa. Cột đã chốt dùng tối đa 20 phiên có điểm của đúng cặp mô hình, lấy từ SQLite. Ma trận ngành, biểu đồ sai số tổng và mô phỏng danh mục vẫn dùng toàn bộ tập mô hình.

Bản đối chiếu tùy chọn ở cổng 8001 dùng kho live cố định 30 mã riêng. Bản phát lại nghiên cứu vẫn chạy bằng `python -m src.radar.research`.

## Đọc nhanh một kết quả

Mở [Tổng quan](http://127.0.0.1:8000/) và kiểm tra ba thông tin trước khi xem các con số.

1. **Ngày giá đóng cửa** phải khớp với phiên gần nhất đã chốt dữ liệu. Radar dùng mốc 15:30 giờ Việt Nam. Trước mốc này, phiên trong ngày chưa được dùng làm giá cuối ngày.
2. **Phiên dự báo** là phiên giao dịch liền sau ngày giá. Ví dụ, sau thứ Năm 31/12/2026 là thứ Hai 04/01/2027 do [nghỉ Tết Dương lịch theo HOSE](https://www.hsx.vn/lich-giao-dich/hose--thong-bao-ve-viec-cong-bo-lich-nghi-giao-dich-trong-nam-2027/2520608) và hai ngày cuối tuần.
3. **Trạng thái dự báo và nguồn tin** cho biết kết quả còn thay đổi được hay đã lưu trước giờ mở cửa, cũng như có nguồn nào gặp lỗi.

| Trạng thái | Cách hiểu |
|---|---|
| `PROVISIONAL` | Bản tạm. Tin mới và dữ liệu được hiệu chỉnh có thể làm kết quả thay đổi. |
| `SEALED_PREMARKET` | Cặp dự báo đã được lưu trước phiên. Xem thời điểm thực tế trong nhật ký. |
| `MISSED_PREMARKET` | Đã tới 09:00 mà chưa có bản chốt cho cặp mô hình hiện tại. Không tính lại để nhận điểm live. |
| `STALE` | Ngày giá khác ngày đóng cửa kỳ vọng. Kiểm tra ngày nguồn trước khi đọc kết quả. |
| `REPLAY` | Bản phát lại nghiên cứu dùng dữ liệu cố định. |

[API sức khỏe](http://127.0.0.1:8000/api/v1/health) trả `degraded` khi thiếu nguồn tin hoặc lỡ giờ chốt. Mở `news_sync.errors_by_source` để xem số lỗi. `partial` nghĩa là có lỗi trong lần quét, `unverified` nghĩa là chưa xác nhận được kết quả và `unknown` nghĩa là chưa có nhật ký. Trường `checked_at` dùng UTC, cộng 7 giờ để đổi sang giờ Việt Nam. [API sẵn sàng](http://127.0.0.1:8000/api/v1/ready) phục vụ kiểm tra khởi động cho Docker. Nó có thể trả 200 khi kho còn cần đồng bộ để bộ lập lịch có thể khởi động và bù dữ liệu.

## Từ dữ liệu đến một dự báo

| Bước | Hoạt động | Mã nguồn |
|---|---|---|
| 1. Lịch | Tra lịch tham chiếu và các ngày nghỉ, bỏ cuối tuần. Năm chưa có lịch riêng sẽ phát cảnh báo và tạm dùng ngày trong tuần. | [calendar.py](../src/radar/calendar.py) |
| 2. Giá | Tải VNINDEX và từng mã từ Vietcap. DNSE là nguồn dự phòng và đối chiếu khi phát hiện nến lỗi. Radar kiểm tra giá mở, cao, thấp, đóng và khối lượng. Phiên VNINDEX bị khuyết giữa hai ngày hoặc phiên có dưới 80% số mã dự kiến có giá thật sẽ chặn lần ghi mới. Khi chưa có sự kiện loại mã, cần ít nhất 41/51 ở rổ động và 24/30 ở rổ cố định. | [ingestion.py](../src/radar/ingestion.py) |
| 3. Tin | Quét CafeF và TCBS, loại trùng theo mã và URL hoặc tiêu đề. PhoBERT chấm bốn khía cạnh gồm kết quả kinh doanh, vĩ mô và chính sách, quản trị doanh nghiệp, thị trường và ngành. | [news_alignment.py](../src/radar/news_alignment.py), [plugins.py](../src/radar/plugins.py) |
| 4. Đặc trưng | Dùng độ biến động phiên trước, trung bình 5 và 22 phiên, khối lượng bất thường so với 20 phiên và RSI 14 phiên. Các biến được dịch lùi để dự báo bằng thông tin đã có. | [build_market_features.py](../src/spillover_graph/build_market_features.py) |
| 5. Quan hệ giữa các mã | Kết hợp liên kết cùng ngành ICB và quan hệ biến động gần đây. VAR và phân rã phương sai sai số dự báo ước tính phần biến động liên quan đến các ngành khác. Tương quan dương giúp phân bổ liên kết xuống từng mã. | [market_graph.py](../src/radar/market_graph.py) |
| 6. Mô hình | ST-GAT đọc chuỗi thời gian và học trọng số cho các mã liên quan trên đồ thị. Mô hình chính P6 chọn nhánh có tin hoặc nhánh giá và đồ thị riêng cho từng mã. Mô hình đối chiếu M0 dùng giá và đồ thị. | [mlflow_registry.py](../src/radar/mlflow_registry.py) |
| 7. Phục vụ và kiểm chứng | FastAPI trả kết quả cho dashboard. SQLite lưu lần chốt và điểm sau đóng cửa. Bộ lập lịch chạy riêng với API và cùng đọc một kho. | [service.py](../src/radar/service.py), [competition.py](../src/radar/competition.py), [flows.py](../src/radar/flows.py) |

### Tin nào thực sự tham gia?

Tin đăng sau mốc cắt của một ngày giao dịch, vào ngày nghỉ hoặc chỉ ghi ngày sẽ được xếp vào phiên giao dịch sau ngày đó. Tin có giờ chính xác trước 08:50 ngày giao dịch có thể được xếp vào chính phiên đó. Khi đọc dữ liệu cho phiên mục tiêu, Radar kiểm tra thêm thời điểm thu thập. Bài tải bù từ nhiều năm trước vẫn thuộc lịch sử.

**Mốc cắt 08:50 là giới hạn trên.** Nếu tác vụ đã chốt lúc 08:23, tin tới lúc 08:35 không tham gia bản đó, kể cả khi tin ghi giờ đăng 08:10. Có thể kiểm tra thời điểm chốt trong [nhật ký dự báo](http://127.0.0.1:8000/api/v1/monitoring/forward-log). Mất nguồn tin cũng có thể khiến một mã đi vào nhánh chỉ dùng giá và đồ thị.

### Mô hình của bản cố định 30 mã ngày 31/12/2026

Khi chạy lệnh retrain, thêm tùy chọn --research-graph để huấn luyện với W, H, k và γ từ kết quả hai vòng của rổ hiện tại. Nếu đã có checkpoint và bỏ qua tùy chọn này, Radar giữ cấu hình của checkpoint. Khi chưa có checkpoint, Radar đọc run_summary.json. Cập nhật báo cáo nghiên cứu không thay trọng số đang phục vụ.

Checkpoint chính v4 dùng chuỗi 10 bước, đồ thị tính trên 30 phiên, giữ tối đa 3 liên kết mạnh theo cấu hình, hệ số trộn 0,25 và 5 lần khởi tạo mô hình. Dự báo điểm lấy trung bình các thành viên của nhánh được chọn. Khoảng 80% được ước tính từ phân vị sai số và độ phân tán giữa các thành viên. Muốn biết tỷ lệ bao phủ thực tế, cần đếm các phiên đã chốt có giá trị quan sát rơi vào khoảng đã phát hành.

Mốc huấn luyện cuối là 26/12/2024, tập xác thực kết thúc 24/12/2025 và tập kiểm thử gốc kết thúc 28/12/2026. Thời điểm tạo tệp mô hình khác ngày cuối của dữ liệu huấn luyện. Đồng bộ hàng ngày giữ nguyên trọng số.

## Một ngày vận hành theo giờ Việt Nam

| Giờ bắt đầu tác vụ cục bộ | Việc thực hiện |
|---|---|
| Khi khởi động bộ lập lịch | Bù giá và tin còn thiếu. Mở API hoặc chạy bù không chốt dự báo. |
| Từ 08:15 đến trước 08:50 | Kiểm tra giá phiên trước, bù nếu thiếu, quét tin, suy luận và chốt lần hợp lệ đầu tiên. Tác vụ phải chốt xong trước 09:00. |
| Từ 15:40 đến trước 17:00 | Đồng bộ giá, tính biến động quan sát, chấm dự báo đã lưu, cập nhật mô phỏng và tạo bản tạm cho phiên kế tiếp. |
| Từ 18:00 đến trước 18:30 | Đối chiếu lại dữ liệu cuối ngày và sao lưu SQLite. Kho giữ 14 bản sao lưu định kỳ gần nhất. |

Bộ lập lịch kiểm tra mỗi 30 giây trong ngày giao dịch. Một khung có tối đa 5 lần thử, cách nhau ít nhất 5 phút tính từ lúc bắt đầu. Tác vụ sáng chỉ được đánh dấu thành công khi có bản chốt đúng ngày. Lệnh thủ công `pre-market` có thể chốt từ 08:00 đến trước 09:00. Nếu đã qua giờ, không tạo bản chốt hồi tố.

## Bốn tab trong Phân tích sâu

- **Tổng quan** hiển thị dự báo theo ngày, khoảng ước tính và tin được sử dụng. Mức năm hóa nhân độ biến động ngày với căn bậc hai của 252. Phân vị 90 nghĩa là ước tính hiện tại cao hơn hoặc bằng khoảng 90% quan sát lịch sử của chính mã. Đây không phải xác suất xảy ra sự kiện.
- **Lan truyền** hiển thị phần biến động ước tính giữa các ngành. TSI tổng hợp tỷ trọng ngoài đường chéo của ma trận. Hàng thể hiện bên nhận, cột thể hiện bên truyền. Quan hệ thống kê không chứng minh quan hệ nhân quả.
- **Danh mục** trình bày mô phỏng trên dữ liệu lịch sử, với các giả định về phí, trượt giá, thanh khoản, lô và thời gian thanh toán. Các con số phụ thuộc vào giả định khớp lệnh. Nhật ký mô phỏng không xác nhận giao dịch thật.
- **Giám sát** hiển thị mô hình đang dùng, các mô hình đối chứng, điểm tính lại, cặp dự báo chốt trước giờ mở cửa, tác vụ gần nhất và lỗi dữ liệu. Xem [API giám sát](http://127.0.0.1:8000/api/v1/monitoring/overview).

## Đánh giá chất lượng và những giới hạn thực tế

Sau đóng cửa, hệ thống tính độ biến động Garman–Klass từ bốn giá trong ngày. Thước đo này không phản ánh đầy đủ cú nhảy từ đóng cửa hôm trước đến mở cửa hôm sau. QLIKE so sánh phương sai quan sát và phương sai dự báo, điểm thấp hơn là tốt hơn khi so trên cùng dữ liệu.

**Có hai loại bằng chứng cần tách riêng.** Đường QLIKE trượt dùng dự báo tính lại trên lịch sử hiện có. Giá có thể được điều chỉnh hồi tố, tin có thể được tải bù và mô hình có thể thay đổi. Bảng `forecast_ledger` cũng được cập nhật lại. Chỉ dùng `paired_forecasts` để trả lời câu hỏi hệ thống thực sự dự báo gì trước phiên. Mỗi phiên cần ít nhất 80% số mã có giá quan sát và được chấm tối đa một lần. Điểm đối chiếu là trung bình của tối đa 20 phiên hợp lệ gần nhất cho cùng cặp mô hình. Đây là so sánh với M0, khác so sánh lịch sử với HAR-RV, GARCH và XGBoost.

Tại lần kiểm tra ngày 31/12/2026, bản cố định có ba phiên giá sau tập kiểm thử nhưng chỉ một phiên chốt đã chấm, ngày 29/12. Phiên đó được ghi lúc 02:57 theo cơ chế cũ. Hai phiên 30 và 31/12 được bù giá, không có dự báo chốt để chấm. Bản động bắt đầu theo dõi riêng từ phiên mục tiêu 04/01/2027. Dữ liệu tin lịch sử của các mã bổ sung có thể thiếu do giới hạn số trang và lỗi nguồn. Cần tích lũy thêm các lần chốt đúng giờ và đối chiếu sai số theo nhiều giai đoạn trước khi kết luận về độ ổn định.

## Vận hành lại trên máy

Các tiến trình chạy trực tiếp bằng Python chỉ hoạt động khi máy đang thức và tiến trình còn chạy. Sau khi khởi động lại máy, mở hai cửa sổ tại thư mục dự án, dùng cùng môi trường `dev_env` và kho do `data/live/rolling.active` chỉ định. Chỉ chạy một bộ lập lịch cho mỗi kho.

```powershell
# Cửa sổ thứ nhất
conda activate dev_env
Remove-Item Env:RADAR_LIVE_DIR -ErrorAction SilentlyContinue
$env:RADAR_SENTIMENT = "phobert"
python -m uvicorn src.radar.api:app --host 127.0.0.1 --port 8000
```

```powershell
# Cửa sổ thứ hai
conda activate dev_env
Remove-Item Env:RADAR_LIVE_DIR -ErrorAction SilentlyContinue
$env:RADAR_SENTIMENT = "phobert"
python -m src.radar.cli scheduler
```

Khi cần kiểm tra, xem [sức khỏe](http://127.0.0.1:8000/api/v1/health), [dự báo](http://127.0.0.1:8000/api/v1/radar/latest) và [nhật ký](http://127.0.0.1:8000/api/v1/monitoring/forward-log). Nếu thiếu giá, dùng **Quản lý → Đồng bộ và cài đặt → Bù giá và tin** và kiểm tra lại ngày nguồn. Khi nguồn tin từ chối truy cập, kiểm tra nhật ký theo nguồn. Tránh coi số bài bằng 0 là bằng chứng thị trường không có tin.

Để chạy bản cố định, đổi đường dẫn trong cả hai cửa sổ thành `data/live` và dùng cổng 8001 nếu bản động còn chạy. Biến `RADAR_LIVE_DIR` được ưu tiên. Khi không đặt biến này, tệp `data/live/rolling.active` chọn bản động mặc định. Kho Docker và cache GitHub Actions tách khỏi thư mục live trên máy. Sao lưu toàn bộ kho kể cả danh sách mã, tệp đánh dấu, tệp Parquet, thư mục `registry` và SQLite trước khi chuyển môi trường. Tác vụ sao lưu cuối ngày chỉ sao lưu SQLite. Xem thêm [hướng dẫn vận hành](../src/radar/README.md).

### Tạo phiên bản ứng viên mới

Mỗi phiên bản có một thư mục riêng, gồm dữ liệu, mô hình, kết quả hồi cứu và nhật ký chốt. Tệp `registry/universe.json` ràng buộc danh sách mã, ngành, ICB và sàn với hai checkpoint cùng metadata. Thay đổi trực tiếp các tệp này có thể khiến API dự báo trả 503. Không chép mô hình cũ sang rổ mới.

Chuẩn bị tệp UTF-8 gồm các cột `ticker,sector,icbCode2,exchange`. Giữ đúng 6 ngành gốc và ít nhất 5 ứng viên khác nhau mỗi ngành. Sàn nhận các giá trị `HOSE`, `HNX` và `UPCoM`. Kho mới được tạo bên cạnh kho nguồn. Ví dụ dưới đây đặt tên phiên bản là `v2`.

```powershell
conda activate dev_env
$env:RADAR_SENTIMENT = "phobert"
Remove-Item Env:RADAR_LIVE_DIR -ErrorAction SilentlyContinue
Remove-Item Env:RADAR_REGISTRY_DIR -ErrorAction SilentlyContinue
python -m src.radar.prepare_rolling --version v2 --candidates candidates-v2.csv
if ($LASTEXITCODE -ne 0) { throw "Không tạo được phiên bản mới" }
$env:RADAR_LIVE_DIR = (Resolve-Path 'data/live/rolling-v2').Path
python -m src.radar.cli retrain --device auto
if ($LASTEXITCODE -ne 0) { throw "Huấn luyện thất bại" }
python -m src.radar.cli replay-universe
python -m src.radar.cli status
```

Chỉ chuyển sau khi kiểm tra ngày nguồn, số mã, tình trạng từng ngành, phiên bản mô hình và điểm hồi cứu. Tránh chuyển giữa lúc đã chốt dự báo và chưa chấm xong phiên đó. Dừng API và bộ lập lịch cũ rồi dùng đường dẫn mới trong cả hai cửa sổ. Khi cần quay lại, chọn thư mục trước đó và đồng bộ bù. Nếu chạy không đặt `RADAR_LIVE_DIR`, dùng `Set-Content -Path data/live/rolling.active -Value v2 -Encoding ascii` để chọn mặc định hoặc thay `v2` bằng `rolling` để về kho ban đầu.

Phiên bản mới khởi tạo lại các vị trí từ đầu. Nhật ký các phiên đã chốt nằm trong kho tương ứng. Mã bổ sung cần đáp ứng quy tắc ở phần Khám phá và duyệt phiên bản. Khi nâng cấp một kho động cũ thiếu `registry/universe.json`, xác minh nguồn gốc danh sách và huấn luyện lại trên kho riêng trước khi chuyển.

### Khởi tạo trên máy chưa có kho động

Chỉ thực hiện một lần từ thư mục dự án có kho cố định đã đồng bộ, dữ liệu nghiên cứu, PhoBERT và môi trường `dev_env`. Dừng nếu một lệnh thất bại. [Chương trình chuẩn bị](../src/radar/prepare_rolling.py) từ chối ghi đè thư mục `rolling` đã tồn tại. Không dùng chung thư mục mô hình của hai kho.

```powershell
$env:RADAR_SENTIMENT = "phobert"
$env:RADAR_LIVE_DIR = (Resolve-Path 'data/live').Path
Remove-Item Env:RADAR_REGISTRY_DIR -ErrorAction SilentlyContinue
python -m src.radar.prepare_rolling
if ($LASTEXITCODE -ne 0) { throw "Không tạo được kho động" }
$env:RADAR_LIVE_DIR = (Resolve-Path 'data/live/rolling').Path
@'
from src.radar.service import RadarService
from src.radar.market_graph import build_live_panel_and_next_step
s = RadarService()
p = build_live_panel_and_next_step(s.store)  # Lấy cấu hình đã chọn từ run_summary.json
result = s.registry.retrain_production_pair(p, device="auto")
print(result["promoted"])
'@ | python -
```

Kiểm tra kết quả `True`, khởi chạy API với đường dẫn kho động và kiểm tra `universe_mode`, `model_tickers`, `n_tickers` trong API sức khỏe. Khi đã xác nhận, có thể tạo tệp mặc định bằng `Set-Content -Path data/live/rolling.active -Value 1 -Encoding ascii`.
