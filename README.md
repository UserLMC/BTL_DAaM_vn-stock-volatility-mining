# VN Stock Volatility Mining

Aspect-Based Financial Sentiment Mining and Cross-Sector Spillover Modeling for Volatility Prediction in the Vietnamese Stock Market (Khai phá quan điểm tài chính theo khía cạnh và Mô hình hóa lan truyền liên ngành nhằm dự báo độ biến động trên thị trường chứng khoán Việt Nam)

## Cấu trúc dự án

| Thành phần | Đường dẫn | Mục đích |
|---|---|---|
| Dữ liệu đầu vào | [data/reference](data/reference), [data/calendar](data/calendar), [data/raw](data/raw) | Nguồn đối chiếu, lịch giao dịch và tin gốc |
| Dữ liệu nghiên cứu | [data/processed](data/processed), [data/tensors](data/tensors), [data/preperiod](data/preperiod) | Hai thư mục đầu dành cho Study. Preperiod có dữ liệu và tensor riêng |
| Thu thập và xử lý | [src/data_collection](src/data_collection) | Làm sạch giá, căn phiên tin, đối chiếu lịch |
| Phân tích cảm xúc | [src/sentiment_absa](src/sentiment_absa), [data/absa](data/absa) | PhoBERT-ABSA, nhãn và trọng số |
| Đồ thị và mô hình | [src/spillover_graph](src/spillover_graph), [src/models](src/models) | Đặc trưng thị trường, đồ thị lan truyền, baseline và ST-GAT |
| Đánh giá | [src/evaluation](src/evaluation), [reports](reports) | [Notebook EDA](reports/market_news_eda.ipynb), [báo cáo ABSA](reports/absa/README.md), [thực nghiệm đối chứng](reports/ablation/README.md) và backtest |
| Radar | [src/radar](src/radar/README.md), [dashboard/web](dashboard/web) | API, đồng bộ dữ liệu và giao diện VN Radar |
| Kiểm thử | [tests](tests), [.github/workflows](.github/workflows) | Kiểm thử tự động và lịch chạy GitHub Actions |

### Quy ước đặt tên

- Dùng tiếng Anh và `snake_case` cho thư mục, mô-đun Python và tệp dữ liệu. Đặt tên theo chức năng, tránh mã thành viên và số tuần.
- Lệnh xử lý bắt đầu bằng động từ như `audit_calendar.py`, `validate_data.py`. Tệp kiểm thử dùng `test_<chức_năng>.py`.
- Tên tệp kết quả dùng tên mô hình và loại kết quả, ví dụ [naive_random_walk_metrics.csv](reports/naive_random_walk_metrics.csv). Khi thư mục đã xác định thí nghiệm, dùng tên ngắn như [absa/metrics.csv](reports/absa/metrics.csv).
- Giữ tên theo quy ước công cụ như `README.md`, `Dockerfile`, `requirements-*.txt` và tên workflow. Giữ hậu tố phiên bản tensor khi các phiên bản có ý nghĩa khác nhau.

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

CI chạy khi mở, mở lại, cập nhật PR và khi push vào `main`. Test Radar dùng dữ liệu mô phỏng trong thư mục tạm. Xem [mốc so sánh và quy ước cảm xúc](reports/evaluation_protocol.md#dữ-liệu-cảm-xúc) và [lịch Radar](src/radar/README.md#lịch-giao-dịch).

## PhoBERT-ABSA và tin tức hai rổ

Hai rổ có lịch sử tin riêng và tensor cảm xúc đã căn trễ một phiên. Xem [dữ liệu, nhãn, kết quả và cách chạy](reports/absa/README.md). Bộ test đọc được các tensor đã xuất mà không cần tải PhoBERT.

## ST-GAT đa phương thức

Dùng tensor PhoBERT đã xuất để huấn luyện lại cặp mô hình có và không có tin trên từng rổ. Hai lệnh này chạy riêng sau khi có đủ tensor giá, đồ thị và cảm xúc. Xem [kết quả, checkpoint và cách kiểm tra Radar](reports/multimodal.md).

```bash
STOCK_COHORT=study python -m src.evaluation.multimodal
STOCK_COHORT=preperiod python -m src.evaluation.multimodal
```

## Ablation Study và kiểm định thực nghiệm

[Báo cáo Giai đoạn 4](reports/ablation/README.md) so sánh 9 cấu hình trên hai rổ, mỗi cấu hình dùng 3 seed. Xem [điểm tổng hợp](reports/ablation/summary.csv), [kiểm định theo cặp](reports/ablation/comparisons.csv) và [biểu đồ chênh lệch](reports/ablation/effects.png). Có thể tính lại kết quả từ dự báo đã lưu mà không huấn luyện lại.

```bash
python -m src.evaluation.ablation_stats
MPLBACKEND=Agg python -m src.evaluation.ablation_plots
```

## Chạy lại từ dữ liệu đã lưu

Dùng Python 3.11 từ thư mục gốc. Trên máy đã cấu hình Conda có thể dùng `conda activate dev_env` trước khi chạy.

```bash
python -m pip install -r requirements.txt
python -m src.pipeline
```

Lệnh `python -m src.pipeline` đọc giá Vietcap từ `data/reference/candidates.parquet`, bảng đối chiếu và tin đã làm sạch. Lệnh tạo lại lịch, giá, thống kê, tin căn phiên, EDA, tensor, đồ thị, lưới tham số, baseline và backtest. Mỗi rổ được kiểm tra trong thư mục tạm. Chỉ sau khi cả hai rổ chạy thành công, chương trình mới thay các tệp đầu ra và phục hồi bản cũ nếu gặp lỗi khi thay tệp.

- `python -m src.pipeline --check` chạy đủ các bước và bỏ kết quả tạm.
- `python -m src.pipeline --config pipeline.toml` dùng [cấu hình](pipeline.toml) cho đường dẫn đầu vào, khoảng chọn rổ, ngưỡng thanh khoản, cửa sổ đồ thị, lưới và tỷ lệ chia tập. Đường dẫn dữ liệu tính từ thư mục gốc.
- `python -m src.data_collection.audit_calendar` đối chiếu Vietcap với lịch DNSE và cập nhật hai báo cáo `missing_sessions.csv`, `ohlc_review.csv` trong `data/calendar`. Dùng bảng giá đã xử lý trong `data/processed` hoặc `data/preperiod/processed` theo rổ.

## Dữ liệu và quyết định xử lý

| Hạng mục | Cách xử lý |
|---|---|
| Lịch | Đối chiếu VNINDEX với [lịch tham chiếu 1.499 phiên](data/calendar/trading_calendar.csv). [Lịch DNSE 1.466 phiên](data/reference/dnse_calendar.csv) chỉ dùng để kiểm tra độ phủ và tính lại ngày tin cũ. [33 phiên bổ sung](data/calendar/missing_sessions.csv) có đủ 990 giá. [164 tin đổi phiên](data/processed/news_reassigned.csv) có cả ngày cũ và ngày mới. |
| OHLC | [Nhật ký sửa 7 dòng](data/processed/ohlc_corrections.csv) lưu cả ba nguồn. Nhân OHLC CafeF với tỷ số đóng cửa Vietcap/CafeF và làm tròn 2 chữ số. Giữ đóng cửa và khối lượng Vietcap. Sai khác cho phép so với DNSE là 0,5% cho đóng cửa và 0,6% cho OHLC. Ngoài ngưỡng thì dừng. Rổ trước kỳ có [9 dòng cần sửa](data/preperiod/processed/ohlc_corrections.csv), gồm 3 dòng MBS và không có PLC. Riêng giá mở MBS 15/05/2025 dùng Vietcap vì khớp DNSE trong 0,1% và khác CafeF. |
| Chuyển sàn | [Nhật ký 12 ngày–mã](data/processed/nontrading_sessions.csv) ghi nguồn xác minh. VND chuyển [sang HNX](https://thoibaonganhang.vn/vndirect-chuyen-san-sang-giao-dich-tren-hnx-113308.html) và [về HOSE](https://www.vndirect.com.vn/tin_vndirect/tb-chuyen-giao-dich-co-phieu-cong-ty-cp-chung-khoan-vndirect-ma-ck-vnd/). [CTR chuyển từ UPCoM sang HOSE](https://cafef.vn/viettel-construction-ctr-chuyen-niem-yet-hose-trong-thang-2-chot-gia-chao-san-85400-dong-co-phieu-20220215151004956.chn). Có 7 dòng vắng và 5 dòng CTR lặp trong khoảng ngừng giao dịch. Giá mang sang chỉ giữ trục thời gian. Loại nhãn này khi fit và kiểm định. Giá thiếu ngoài khoảng đã xác minh khiến quy trình dừng. |
| Ngành | [ICB cấp 2](data/reference/icb.csv) lấy từ trường `icbCode2` của [Vietcap](https://trading.vietcap.com.vn/api/price/symbols/getAll). Đồ thị tĩnh nối các mã cùng ICB. Sáu nhóm của [đề tài](src/data_collection/universe.py) dùng để lấy mẫu, tổng hợp tin và tính VAR. Rổ khảo sát có 11 mã ngành ICB phân biệt. |

### Phân biệt hai rổ

- **Khảo sát** giữ [30 mã ban đầu](data/processed/selected_30_tickers.csv) để khớp tin đã thu thập. Lựa chọn ban đầu dùng thanh khoản cả giai đoạn. Giá và tensor nằm trong `data/processed` và `data/tensors`. [Kết quả chia tập](data/processed/run_summary.json) và [baseline](reports/baseline_metrics.csv) thuộc rổ này.
- **Backtest** dùng [30 mã chọn trước kỳ](data/preperiod/processed/selected_30_tickers.csv), có 5 mã khác rổ khảo sát. Chỉ dùng 250 phiên năm 2019 trong [bảng xếp hạng 47 ứng viên](data/preperiod/processed/candidate_ranks.csv). 46 mã có dữ liệu năm 2019, ICT bắt đầu năm 2020. Điều kiện gồm độ phủ tối thiểu 80% và ít nhất 90% số phiên có khối lượng dương và giá cao nhất lớn hơn giá thấp nhất. Mỗi nhóm lấy 5 mã có điểm cao nhất. Điểm gồm 60% hạng khối lượng trung vị và 40% hạng đảo của trung bình `|log_return| / volume` sau khi chặn ở phân vị 1% và 99%. Dùng khối lượng để tránh xếp hạng theo mức giá đã điều chỉnh hồi tố. Đây là thước đo theo số cổ phiếu, khác Amihud tính theo giá trị giao dịch. Các mô hình giá và đồ thị được huấn luyện lại riêng trong `data/preperiod`. Xem [chia tập](data/preperiod/processed/run_summary.json), [baseline cùng rổ](reports/preperiod/baseline_metrics.csv) và [báo cáo backtest](reports/portfolio_backtest_metrics.csv).

Việc chọn rổ trước kỳ loại ảnh hưởng trực tiếp của thanh khoản 2020–2025 lên xếp hạng. Danh sách ứng viên do nhóm lập, giá là bản điều chỉnh hồi tố và bảng ICB là ảnh chụp ngày 19/12/2026. Vẫn có thể có thiên lệch do doanh nghiệp còn tồn tại và thay đổi phân ngành. Chưa có lịch sử thành phần toàn thị trường và ICB theo từng thời điểm.

### Nguồn và tái lập

Tệp `data/reference/candidates.parquet` lưu OHLCV của VNINDEX và 47 mã theo [API Vietcap](https://trading.vietcap.com.vn/api/chart/OHLCChart/gap-chart) từ 2019 đến hết 2025. Có thể tải riêng giá và ICB bằng `python -m src.data_collection.fetch_reference data/new_snapshot` vào thư mục chưa tồn tại. So sánh trước khi đổi cấu hình. Cần giữ các bảng đối chứng cùng thư mục tham chiếu gồm `transfers.csv`, [CafeF](data/reference/cafef.csv) và [10 dòng OHLC đối chứng DNSE của cả hai rổ](data/reference/dnse_ohlc.csv). Các dòng đối chứng lấy từ [lịch sử CafeF](https://cafef.vn/du-lieu/Ajax/PageNew/DataHistory/PriceHistory.ashx) và [DNSE](https://services.entrade.com.vn/chart-api/v2/ohlcs/stock), giá DNSE trong tệp tính bằng đồng.

Xem [quy ước đánh giá](reports/evaluation_protocol.md) và [đặc tả đồ thị](src/spillover_graph/README.md).
