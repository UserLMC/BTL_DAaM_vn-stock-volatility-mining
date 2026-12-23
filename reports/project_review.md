# VieVolatility · Rà soát trước khi bàn giao

**Mốc đối chiếu** là dữ liệu và kết quả nghiên cứu tại `d0c2016`, cùng các thay đổi Radar đang chờ kiểm tra. Đây là rà soát mã nguồn và kết quả đã lưu. Chưa kiểm thử vận hành bản sửa mới, chưa xác nhận môi trường GPU hoặc chạy lại thí nghiệm.

## Kết luận

Phần nghiên cứu đã có đủ dữ liệu, mô hình, đối chứng và backtest để viết báo cáo. Phần còn thiếu quan trọng nhất là khả năng tái hiện kết quả trên máy trình bày. Phải ghi rõ rổ, phiên, phiên bản, đầu vào tin tức và cấu hình đồ thị của bản demo. Không dùng chỉ số của một lần huấn luyện để giới thiệu cho một checkpoint khác.

| Hạng mục | Bằng chứng trong repo | Giới hạn cần trình bày |
|---|---|---|
| Dữ liệu | [Quy ước đánh giá](evaluation_protocol.md) và [rổ Preperiod](../data/preperiod/processed/selected_30_tickers.csv) | Hai rổ khác nhau 5 mã. Dùng Preperiod để trả lời câu hỏi về chọn rổ trước kỳ, Study để đối chiếu. Nêu cách xử lý ngày chuyển sàn và dữ liệu giá đã sửa. |
| PhoBERT-ABSA | [Kết quả theo khía cạnh](absa/metrics.csv) và [quy trình gán nhãn](absa/README.md) | Macro-F1 đạt 70,83% trên 80 tiêu đề kiểm thử. Nhóm thị trường/ngành chỉ đạt 21,83%. Nhãn đối chiếu chưa được chuyên gia thẩm định. |
| Chọn đồ thị | [Study](../data/processed/graph_grid_search.csv) và [Preperiod](../data/preperiod/processed/graph_grid_search.csv) | Mỗi rổ có 17 cấu hình × 3 giai đoạn × 3 seed. Cùng H = 1, W = 30, Top-k = 3, nhưng γ lần lượt là 0,75 và 0,25. Chênh lệch với cấu hình hạng nhì rất nhỏ. |
| Dự báo | [Kết quả Study](multimodal_metrics.csv) và [Preperiod](preperiod/multimodal_metrics.csv) | So sánh mô hình chính dùng seed 42 trên 212 phiên × 30 mã mỗi rổ. Đồ thị được chọn khi dùng đủ kênh tin. |
| Ablation | [54 lượt chạy](ablation/summary.csv) và [22 so sánh theo cặp](ablation/comparisons.csv) | 4 cặp đạt ngưỡng 5% sau hiệu chỉnh Holm, đều ở Study. Cấu hình trộn đều trong ablation khác cấu hình được chọn bằng walk-forward. |
| Danh mục | [Backtest Preperiod](portfolio_backtest_metrics.csv) | Báo cáo nghiên cứu dùng giả định chi phí khác mô phỏng có khóa T+2.5 trên Dashboard. Không gộp hai bộ số liệu. |
| Vận hành | [Radar](../src/radar/README.md) và [giao diện](../dashboard/web) | Kho vận hành bị Git bỏ qua. Clone mới cần gói mô hình riêng. Chế độ so sánh trực tiếp chỉ có dữ liệu khi hai mô hình đã phát dự báo hợp lệ. |

## Tác dụng của tin tức

QLIKE càng thấp càng tốt. Cột cuối lấy QLIKE có PhoBERT trừ QLIKE chỉ có giá và đồ thị, trên cùng rổ và cùng cấu hình đồ thị.

| Rổ | Giá + đồ thị | Thêm PhoBERT | Chênh lệch |
|---|---:|---:|---:|
| Study | 0,532794 | 0,532904 | +0,000110 |
| Preperiod | 0,562375 | 0,562169 | −0,000205 |

Chênh lệch tính trước khi làm tròn. RMSE và MAE giảm nhẹ ở cả hai rổ. Tác dụng của tin lên QLIKE phụ thuộc rổ. Chưa có cơ sở để khẳng định PhoBERT luôn cải thiện dự báo hoặc giúp danh mục đạt hiệu quả cao hơn.

Trên Preperiod, Sharpe sau chi phí 10 bps của ST-GAT giá và đồ thị là 0,8438, của bản thêm PhoBERT là 0,8338 và của GARCH là 0,9827. Khi thuyết trình, tách câu hỏi về độ chính xác dự báo khỏi câu hỏi về hiệu quả phân bổ vốn. Giải thích thêm vòng quay và mức sụt giảm tối đa.

## Thứ tự hoàn thiện

| Ưu tiên | Việc cần làm | Tiêu chí hoàn tất |
|---|---|---|
| P0 · Demo | Đóng gói checkpoint phục vụ, metadata, bảng dự báo đối chứng và thông tin phiên bản của bộ chấm tin. Chuẩn bị bản hướng dẫn phục hồi trên máy sạch. | Phiên bản, rổ, thông số đồ thị, mốc dữ liệu và một dự báo mẫu khớp bản xuất. Khi thiếu checkpoint, giao diện hiển thị thông báo và không train. |
| P0 · Độ tin cậy | Đối chiếu lần phát dự báo đầu tiên với lần quét tin trước phiên. [Cơ chế lưu cặp](../src/radar/competition.py) giữ dự báo hợp lệ đầu tiên. | Phân biệt dự báo đã chốt từ chiều hôm trước với dự báo có tin qua đêm. Hiển thị giờ chốt và mốc tin, tránh diễn giải sai khi bản tin đã đổi mà dự báo vẫn giữ nguyên. |
| P0 · Bàn giao | Hoàn thiện báo cáo, slide, kịch bản demo và bảng dẫn nguồn kết quả. Chuẩn bị ảnh dự phòng cho ba tab dùng Plotly CDN. | Người khác tìm được từng số liệu, hiểu giới hạn và xem được minh họa ngay cả khi không có mạng. |
| P1 · Đánh giá | Lưu dự báo theo ngày–mã cho cả mô hình giá và bản có tin ở đúng cấu hình cuối. Dùng cùng ngày, cùng seed, tính chênh lệch theo phiên và khoảng tin cậy có xét phụ thuộc thời gian. | Báo cáo khoảng tin cậy cho chính hai mô hình trong bảng trên. Tránh dùng kiểm định của biến thể khác hoặc chọn lại cấu hình theo Test. |
| P1 · Dữ liệu tin | Ưu tiên rà nhãn ngành/thị trường và các tiêu đề dễ nhầm giữa trung tính và không đề cập. Tách tập thẩm định độc lập. | Có hướng dẫn gán nhãn, mức đồng thuận giữa người chấm, số mẫu và F1 từng khía cạnh. |
| P1 · Danh mục | So sánh cùng ngày, phí, trần tỷ trọng và quy tắc thanh toán. Đặt trước tiêu chí đánh giá chi phí và giới hạn vòng quay. | Có bảng độ nhạy đối với phí và chu kỳ tái cân bằng, kèm đối chứng chia đều và VN-Index. |
| P2 · Vận hành | Kiểm tra phiên bản và tính toàn vẹn của gói mô hình trước khi thay thế, theo dõi phiên cuối của bộ đối chứng, bổ sung kiểm thử trình duyệt cho bốn tab và hai giao diện. | Gói lỗi không ghi đè gói đang chạy. Các chuỗi thiếu không được hiển thị như giá trị 0. |

Ưu tiên tận dụng kết quả đã lưu. Nếu sau này cần thêm thí nghiệm, cần chuẩn bị riêng đường huấn luyện GPU và xác nhận thiết bị của mô hình lẫn tensor. Các lệnh nghiên cứu hiện có vẫn có thể dùng CPU. Không dùng chúng làm bước khởi động, đồng bộ hoặc kiểm tra Dashboard.
