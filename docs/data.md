# Nguồn dữ liệu và các mốc thời gian

## Thực nghiệm cuối

Giá và tin dùng hai rổ cố định. Đầu vào tin cho ST-GAT Final bắt đầu ngày 25/04/2024. Kỳ kiểm tra năm 2025 có 212 phiên, kỳ hồi cứu năm 2026 có 233 phiên. [Giao thức thử nghiệm](reproduction.md) tách lịch huấn luyện này với lịch của bản phát lại dưới đây. Xem [thống kê tin và ngày thiếu giá](../kaggle/event_gated/README.md) và [đối chiếu VNDIRECT](../reports/risk/README.md).

## Dữ liệu nền và bản phát lại Preperiod-2025.2

### Hai rổ và cách chia thời gian

| Rổ | Cách chọn | Tin đã căn phiên | Sử dụng |
|---|---|---:|---|
| [Study](../data/processed/run_summary.json) | 30 mã chọn theo thanh khoản toàn kỳ | 14.515 | Khảo sát và phát triển mô hình |
| [Preperiod](../data/preperiod/processed/run_summary.json) | 30 mã chọn theo thanh khoản năm 2019 | 14.589 | Đánh giá ngoài mẫu và backtest |

Hai rổ chung 25 mã. Mỗi rổ có 6 nhóm khảo sát, mỗi nhóm 5 mã. Lịch gốc có 1.499 phiên, còn 1.438 ngày mục tiêu sau khi tạo đặc trưng. Tensor cảm xúc có kích thước `[1438, 30, 4]` theo thứ tự ngày dự báo, mã và khía cạnh.

| Tập | Khoảng ngày mục tiêu | Phiên | Số nhãn dùng mỗi rổ |
|---|---|---:|---:|
| Khởi tạo | 06/04/2020 – 19/05/2020 | 30 | 0 |
| Train | 20/05/2020 – 24/04/2024 | 985 | 29.538 |
| Validation | 25/04/2024 – 28/02/2025 | 211 | 6.330 |
| Test | 03/03/2025 – 31/12/2025 | 212 | 6.360 |

Toàn bộ mã cùng ngày nằm trong một tập. Chỉ dùng Train để ước lượng tham số chuẩn hóa. Loại 12 nhãn chuyển sàn khi huấn luyện. Giá và đồ thị của dòng dự báo đã được tính đến phiên trước. Tensor tin cũng đã dịch trễ một lần nên được đọc trực tiếp. Xem [quy tắc chống rò rỉ dữ liệu](../reports/evaluation_protocol.md).

## Nguồn dữ liệu và giới hạn

| Hạng mục | Cách xử lý |
|---|---|
| Lịch | Đối chiếu VNINDEX với [lịch tham chiếu 1.499 phiên](../data/calendar/trading_calendar.csv). [Lịch DNSE 1.466 phiên](../data/reference/dnse_calendar.csv) chỉ dùng để kiểm tra độ phủ và tính lại ngày tin cũ. [33 phiên bổ sung](../data/calendar/missing_sessions.csv) có đủ 990 giá. [164 tin đổi phiên](../data/processed/news_reassigned.csv) có cả ngày cũ và ngày mới. |
| OHLC | [Nhật ký sửa 7 dòng](../data/processed/ohlc_corrections.csv) lưu cả ba nguồn. Nhân OHLC CafeF với tỷ số đóng cửa Vietcap/CafeF và làm tròn 2 chữ số. Giữ đóng cửa và khối lượng Vietcap. Sai khác cho phép so với DNSE là 0,5% cho đóng cửa và 0,6% cho OHLC. Ngoài ngưỡng thì dừng. Rổ trước kỳ có [9 dòng cần sửa](../data/preperiod/processed/ohlc_corrections.csv), gồm 3 dòng MBS và không có PLC. Riêng giá mở MBS 15/05/2025 dùng Vietcap vì khớp DNSE trong 0,1% và khác CafeF. |
| Chuyển sàn | [Nhật ký 12 ngày–mã](../data/processed/nontrading_sessions.csv) ghi nguồn xác minh. VND chuyển [sang HNX](https://thoibaonganhang.vn/vndirect-chuyen-san-sang-giao-dich-tren-hnx-113308.html) và [về HOSE](https://www.vndirect.com.vn/tin_vndirect/tb-chuyen-giao-dich-co-phieu-cong-ty-cp-chung-khoan-vndirect-ma-ck-vnd/). [CTR chuyển từ UPCoM sang HOSE](https://cafef.vn/viettel-construction-ctr-chuyen-niem-yet-hose-trong-thang-2-chot-gia-chao-san-85400-dong-co-phieu-20220215151004956.chn). Có 7 dòng vắng và 5 dòng CTR lặp trong khoảng ngừng giao dịch. Giá mang sang chỉ giữ trục thời gian. Loại nhãn này khi fit và kiểm định. Giá thiếu ngoài khoảng đã xác minh khiến quy trình dừng. |
| Ngành | [ICB cấp 2](../data/reference/icb.csv) lấy từ trường `icbCode2` của [Vietcap](https://trading.vietcap.com.vn/api/price/symbols/getAll). Đồ thị tĩnh nối các mã cùng ICB. Sáu nhóm của [đề tài](../src/data_collection/universe.py) dùng để lấy mẫu, tổng hợp tin và tính VAR. Rổ khảo sát có 11 mã ngành ICB phân biệt. |

### Cách chọn mã và nguy cơ thiên lệch

- **Khảo sát** giữ [30 mã ban đầu](../data/processed/selected_30_tickers.csv) để khớp tin đã thu thập. Lựa chọn ban đầu dùng thanh khoản cả giai đoạn. Giá và tensor nằm trong `data/processed` và `data/tensors`. [Kết quả chia tập](../data/processed/run_summary.json) và [baseline](../reports/baseline_metrics.csv) thuộc rổ này.
- **Preperiod** dùng [30 mã chọn trước kỳ](../data/preperiod/processed/selected_30_tickers.csv), có 5 mã khác rổ khảo sát. Chỉ dùng 250 phiên năm 2019 trong [bảng xếp hạng 47 ứng viên](../data/preperiod/processed/candidate_ranks.csv). 46 mã có dữ liệu năm 2019, ICT bắt đầu năm 2020. Điều kiện gồm độ phủ tối thiểu 80% và ít nhất 90% số phiên có khối lượng dương và giá cao nhất lớn hơn giá thấp nhất. Mỗi nhóm lấy 5 mã có điểm cao nhất. Điểm gồm 60% hạng khối lượng trung vị và 40% hạng đảo của trung bình `|log_return| / volume` sau khi chặn ở phân vị 1% và 99%. Dùng khối lượng để tránh xếp hạng theo mức giá đã điều chỉnh hồi tố. Đây là thước đo theo số cổ phiếu, khác Amihud tính theo giá trị giao dịch. Các mô hình giá và đồ thị được huấn luyện lại riêng trong `data/preperiod`. Xem [chia tập](../data/preperiod/processed/run_summary.json), [baseline cùng rổ](../reports/preperiod/baseline_metrics.csv) và [báo cáo backtest](../reports/portfolio_backtest_metrics.csv).

Việc chọn rổ trước kỳ loại ảnh hưởng trực tiếp của thanh khoản 2020–2025 lên xếp hạng. Danh sách ứng viên do nhóm lập, giá là bản điều chỉnh hồi tố và bảng ICB là ảnh chụp ngày 19/12/2026. Vẫn có thể có thiên lệch do doanh nghiệp còn tồn tại và thay đổi phân ngành. Chưa có lịch sử thành phần toàn thị trường và ICB theo từng thời điểm.

### Nguồn đối chiếu

Tệp `data/reference/candidates.parquet` lưu OHLCV của VNINDEX và 47 mã theo [API Vietcap](https://trading.vietcap.com.vn/api/chart/OHLCChart/gap-chart) từ 2019 đến hết 2025. Có thể tải riêng giá và ICB bằng `python -m src.data_collection.fetch_reference data/new_snapshot` vào thư mục chưa tồn tại. So sánh trước khi đổi cấu hình. Cần giữ các bảng đối chứng cùng thư mục tham chiếu gồm `transfers.csv`, [CafeF](../data/reference/cafef.csv) và [10 dòng OHLC đối chứng DNSE của cả hai rổ](../data/reference/dnse_ohlc.csv). Các dòng đối chứng lấy từ [lịch sử CafeF](https://cafef.vn/du-lieu/Ajax/PageNew/DataHistory/PriceHistory.ashx) và [DNSE](https://services.entrade.com.vn/chart-api/v2/ohlcs/stock), giá DNSE trong tệp tính bằng đồng.

Xem [quy ước đánh giá](../reports/evaluation_protocol.md) và [đặc tả đồ thị](../src/spillover_graph/README.md).
