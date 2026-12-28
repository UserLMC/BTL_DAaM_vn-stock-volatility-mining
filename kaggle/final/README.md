# VieVolatility · Tổng kết nghiên cứu G1–G4

Import **VieVolatility-Final-Study.ipynb** trong dist vào Kaggle Private. Chọn Accelerator None, Internet Off và Save & Run All. Không gắn Dataset khi chạy hồi cứu. Dữ liệu, dự báo và mã đều có trong Notebook. Không tải mô hình, không train. Giữ riêng tư vì có dữ liệu giá.

Tải **VieVolatility-Final-Results.zip**. Đọc conclusions.md và decision.json trước. Mở dashboard.json tại Danh mục → Mở kết quả. Tệp checksums.json dùng kiểm tra toàn vẹn. Mọi kết quả 2025 và 2026 là hồi cứu vì đã được xem từ các giai đoạn trước. Đây là bước kết thúc triển khai, không chọn người thắng theo dữ liệu đã xem.

## G1 · Kiểm chứng đối chứng

Mỗi kỳ đặt lại vốn, từ mở cửa đầu kỳ đến đóng cửa cuối kỳ. Preperiod chính, Study kiểm tra độ nhạy. Hai rổ 30 mã có 25 mã chung. Chạy 212 phiên 2025 và 233 phiên 2026. Dùng giá điều chỉnh và dự báo gốc D–F theo đúng mã và ngày. Không khớp khi thiếu giá, giữ giá đánh dấu gần nhất. Chạy riêng chuỗi VNDIRECT với nến sai hoặc không khớp bị khóa. Không tự suy diễn quyền cổ đông hay cổ tức thực nhận.

- BUY_HOLD chia đều và mua một lần. P0 chia đều và tái cân bằng. Sáu nhóm ngành dự án đều có 5 mã, nên SECTOR dùng 11 nhóm icbCode2 có sẵn, chia đều theo nhóm rồi theo mã. Phân ngành tĩnh có thể có sai lệch lịch sử. CASH lãi 0%. VNINDEX dùng mở cửa đầu kỳ và đóng cửa từng phiên, không trừ phí, khác phạm vi và cách điều chỉnh. Đây là tham chiếu thị trường.
- CAP_WEIGHT chỉ có khi gắn một market_cap.csv theo mẫu xuất ra. Cần vốn hóa cuối phiên trước, đủ 35 mã và mọi ngày nguồn của hai kỳ, giá trị dương, nguồn và lịch sử có thể kiểm chứng. Người cung cấp chịu trách nhiệm về thời điểm khả dụng. Thiếu nguồn ghi UNAVAILABLE, không thay bằng thanh khoản. Đối chứng này và BUY_HOLD được miễn trần theo mã.
- checks.csv kiểm tra 170 giá trị từ báo cáo D5, F và công thức mua giữ. F_anchors.csv giữ cả P6_COST cũ dựa trên phương sai tối thiểu. P6_COST trong G dùng nghịch đảo phương sai và quy tắc mới. bridge.csv phân rã tuần tự chênh lệch với chỉ số từ danh mục miễn phí tới sau phí. Thành phần rổ bao gồm khác biệt cơ chế chỉ số. Thứ tự phân rã có ảnh hưởng.

## G2 · Kiểm soát biến động

P1 dùng độ lệch chuẩn 22 lợi suất log đóng cửa. P2 là M0 chỉ có giá, P3 là M1 thêm số tin, P4 là U-P thêm xác suất khía cạnh PhoBERT. P5 và P6 lần lượt dùng P3 và P4 khi có tin mới, dùng P2 ở các ô còn lại. Phân bổ theo nghịch đảo phương sai, sàn sigma 0,003 và trần mục tiêu 10% vốn mỗi mã. Các nhánh dùng cùng lịch và chi phí.

| Hậu tố | Ngân sách cổ phiếu |
|---|---|
| Không có | 100% |
| FIXED | 60% năm 2025, tỷ lệ F tính từ 2025 cho năm 2026 và kỳ mới |
| SHARED | Tất cả dùng cùng tỷ lệ do P1 xác định |
| FVT | VT cũ của F với cửa sổ đều 22 phiên |
| VT | VT mới có hiệu chỉnh và làm mượt |
| COST | VT mới, bỏ qua thay đổi dưới 2% NAV và giới hạn tổng mua bán 10% sau lần vào đầu |

Mục tiêu 15% năm, không vay. Dùng tương quan 22 phiên với trọng số EWMA 0,94, co 25% về ma trận đơn vị. Cộng phương sai khoảng trống qua đêm dạng trung bình bình phương vào dự báo trong phiên. P1 đã bao gồm qua đêm. Hiệu chỉnh cuốn chiếu bằng căn tỷ số giữa trung bình bình phương lợi suất log có trọng số lý thuyết và phương sai dự báo trong 42 phiên trước, tối thiểu 15, chặn 0,75–1,5. Đây là xấp xỉ rủi ro, không phải lợi suất khớp lệnh. Tăng rủi ro ước tính tối đa 25% nếu phần bình phương lỗ chiếm ưu thế. Rổ đều giảm quá 8% từ đỉnh thì giảm ngân sách, hệ số thấp nhất 0,65. Điều chỉnh 50% khoảng cách khi giảm vốn và 15% khi tăng. Các đầu vào quản trị rủi ro dừng ở phiên trước. calibration.csv lưu từng thành phần cho P6.

## G3 · Hai câu hỏi nghiên cứu

1. forecast.csv đo QLIKE, MAE, RMSE với biến động Garman–Klass trên cùng các ô hợp lệ, riêng có tin và không có tin. P6 trừ P5 và P4 trừ P3 đo giá trị thêm của đặc trưng PhoBERT khi đã có số tin. P6 trừ P2 gồm cả tác dụng của số tin. Suy luận dùng tiêu đề và checkpoint cố định. Không suy luận nhân quả hoặc đánh đồng QLIKE và lợi nhuận.
2. comparison.csv là bảng chính. scenarios.csv gồm các kiểm tra độ nhạy. attribution.csv cho chênh lệch P6 so với P5 khi cố định vốn, dùng chung vốn và thay lần lượt tỷ trọng mã, ngân sách rồi đo tương tác. P6_B5_COST dùng tỷ trọng P6 với vốn P5, P5_B6_COST làm ngược lại. Tỷ lệ mục tiêu bằng nhau vẫn có thể cho tỷ lệ thực tế khác nhau do phí và ràng buộc.

tests.csv dùng 5.000 bootstrap tròn ghép cặp theo phiên, seed 42. Điểm QLIKE lấy bình quân các mã từng ngày rồi bình quân ngày, nên có thể lệch nhẹ bình quân theo ô trong forecast.csv. Khối chính 10, kiểm tra 5 và 20 phiên. Holm theo kỳ và độ dài khối, gộp cả hai rổ và các chỉ tiêu. Khoảng 95% phân vị riêng chưa hiệu chỉnh. Kiểm định hai phía với phân phối định tâm, riêng noninferiority một phía với giả thuyết chênh lợi nhuận kỳ không vượt −1 điểm phần trăm. Các ngưỡng là lựa chọn nghiên cứu. Không gộp hai rổ như hai mẫu độc lập.

## G4 · Khả năng thực thi và quy tắc kết thúc

Kịch bản chính 100 triệu đồng, khớp mở cửa lý tưởng, 10 bps mỗi chiều kể cả lệnh đầu, thanh toán ngay, không thanh lý cuối kỳ. Kịch bản phụ gồm miễn phí, 30 bps, tuần, trễ một phiên, mục tiêu 10% và 20%, giá VNDIRECT. Năm kịch bản ràng buộc giả định phí mua 15, bán 25 bps, trượt 5 bps mỗi chiều (slip15 dùng 15), giới hạn 1% giá trị giao dịch bình quân 20 phiên trước. Mô phỏng T+2,5 bảo thủ với lệnh mở cửa, cổ phiếu mua và tiền bán dùng lại từ mở cửa T+3. Tiền chờ về vẫn thuộc NAV. So sánh giao dịch lẻ với lô 100 ở 100 triệu và 1 tỷ. Làm tròn theo giá mở cửa thô VNDIRECT, đánh dấu bằng lợi suất điều chỉnh. Đây là xấp xỉ lô theo giá trị, chưa phải sổ cổ phiếu có xử lý từng quyền. Không đảm bảo khớp thực tế.

Bán cưỡng chế về trần được ưu tiên hơn giới hạn giao dịch và lịch tuần nếu bán được. Báo số ngày vượt trần, bán bắt buộc và vượt giới hạn riêng. NAV ghi cuối ngày, sụt giảm tính độ lớn dương, ES là âm bình quân 5% phiên kém nhất, sai số bám mục tiêu tính trên biến động năm hóa 21 phiên. Phí gồm trượt giá. Từng thư mục có sổ chính, biểu đồ và lợi suất một số kịch bản ràng buộc.

Khóa P6_COST. Đạt sàng lọc rủi ro nếu giảm biến động so với P6_FIXED, chênh lợi nhuận trên −1 điểm, cả hai kiểm định đạt p Holm dưới 0,05 và biến động thấp hơn trong mọi kịch bản cùng kỳ. Đạt tiêu chí này chưa chứng minh PhoBERT đóng góp hay cho phép triển khai thật. Báo kết quả âm hoặc chưa đủ bằng chứng như quan sát được.

Không có nhật ký mới thì ghi PENDING_126_SESSIONS. Không cần tệp này để kết thúc hồi cứu. Khi có đủ 126 phiên mới của Preperiod và 23 phiên khởi tạo, dùng lại cùng Notebook với ba CSV theo template_forward_*.csv, bỏ tiền tố template_. Cần P2, P3, P4, chỉ báo tin, OHLCV, VN-Index, xác minh quyền và dấu thời gian có múi giờ. Dùng forward.py với đường dẫn forward_signals.csv để lấy SHA-256 từng ngày, lưu biên nhận độc lập trước mở cửa. Kiểm tra lịch phiên, thời điểm khóa giao thức và biên nhận ngoài Notebook. Kỳ mới không chạy lô, vốn hóa hoặc giá thay thế. Nhật ký lỗi ghi REJECTED_FORWARD_INPUT. Không có lệnh giao dịch tự động.

Tạo lại từ gốc repo bằng python3 kaggle/final/build.py rồi python3 kaggle/final/check.py. Cần các tệp F riêng tư, giá gốc trong dist/vie-risk-sources, ZIP kết quả F trong Downloads, báo cáo D5, NumPy, pandas, Matplotlib, nbformat, IPython và Node. Không commit dữ liệu nhúng.
