# VieVolatility · F1–F4 · Quản trị rủi ro và tiền mặt

## Chạy một Notebook

1. Import `dist/VieVolatility-Risk-Portfolio.ipynb` ở chế độ **Private**. Chọn **Accelerator None** và **Internet Off**. Không cần Add Input cho lần chạy 2025–2026.
2. Chọn **Save Version → Save & Run All**. Chờ dòng xác nhận đã kiểm tra ZIP. Notebook dùng dự báo đã lưu, không huấn luyện hoặc tải mô hình. Mã và dữ liệu đã nhúng, có kiểm tra SHA-256. Bộ đóng gói giới hạn tệp ở 950.000 byte.
3. Tải `VieVolatility-Risk-Results.zip` từ Output. Xem `comparison.csv`, `screen.csv`, `tests.csv`, `decision.json` và các hình `risk.png`. Trong Dashboard, chọn **Danh mục → Mở kết quả** và mở `dashboard.json` đã giải nén. Trình duyệt đọc báo cáo cục bộ. Bộ lọc này độc lập với mô phỏng T+2.5 và không thay đổi mô hình đang phục vụ.

## F1 · Kiểm chứng giá

Dữ liệu E giữ nguyên 212 phiên từ 03/03 đến 31/12/2025 và 233 phiên từ 19/01 đến 25/12/2026, thêm 23 phiên khởi tạo mỗi kỳ. Rổ chính Preperiod và rổ Study chung 25 trong 30 mã. Giá gốc của thí nghiệm dùng bảng dự án năm 2025 và ảnh chụp DNSE năm 2026. `VNINDEX` dùng chỉ số giá từ mở cửa ngày đầu đến từng lần đóng cửa, không phí, không cộng cổ tức. Đây là chỉ số tham chiếu, không mô phỏng một lệnh mua chỉ số.

Đối chiếu độc lập với VNDIRECT cho 35 mã, 492 phiên mỗi mã. So sánh lợi suất đóng cửa giữa hai phiên có đủ giá, thay đổi trong phiên, tỷ lệ cao/thấp và hệ số giá điều chỉnh/giá gốc. Gắn cờ chênh lệch trên 50 điểm cơ bản hoặc chênh mở cửa trên 10%. Lịch thay đổi hệ số trên 0,3% có trong `factor_changes.csv`. Bảng `action_evidence.csv` trỏ về tối đa ba tin cùng mã trong 30 ngày đến ngày thay đổi. `explicit_match` chỉ đúng khi ngày GDKHQ ghi trong tiêu đề trùng ngày thay đổi. Cần kiểm tra thông báo chính thức để xác nhận quyền. Các tin này chỉ phục vụ hậu kiểm.

Giá của hai nguồn được mô phỏng riêng. Chạy lại dự báo cố định của E với giá VNDIRECT ở kịch bản `vndirect`, không chạy suy luận lại. VNDIRECT dùng giá điều chỉnh và khối lượng khớp, không cộng lại quyền. Phiên khối lượng bằng 0 hoặc nến sai giữ nguyên số lượng, tạm đánh dấu theo giá hợp lệ cuối cùng, cập nhật khi có giá trở lại. Xem `price_audit.csv`, `price_flags.csv`, `sources.json`. Tệp `protocol.json` ghi mã băm gói và phiên bản thư viện.

## F2 · Tín hiệu, rủi ro và tiền mặt

- 100 triệu VND ban đầu cho mỗi rổ, mỗi kỳ, mỗi chiến lược. Giữ P0 chia đều, P1 biến động lịch sử, P2 M0, P4 U-P, P6 Gate-U-P. Kiểm tra lại NAV cuối, tổng phí, biến động và sụt giảm của 20 dòng tương ứng trong Output E. Nếu khác ngoài sai số số học, dừng trước khi xuất báo cáo.
- P6 dùng P4 khi có tin mới ở phiên nguồn, còn lại dùng P2. Tính tương quan từ 22 lợi suất log đóng cửa trước phiên giao dịch. Trộn 75% tương quan mẫu và 25% ma trận đơn vị. Độ lệch chuẩn ngày của P1 dùng lịch sử. Với P2, P4, P6, cộng bình phương dự báo trong phiên với trung bình bình phương biến động log qua đêm trong 22 phiên rồi lấy căn. Giả định không có hiệp phương sai giữa hai thành phần này. Dùng sàn 0,003 trước khi cộng rủi ro qua đêm. Mọi cửa sổ dừng ở phiên trước.
- Với tỷ trọng cổ phiếu chuẩn hóa w và hiệp phương sai ngày Σ, biến động dự kiến năm là √(252 × wᵀΣw). Ngân sách cổ phiếu bằng min(1, mục tiêu / biến động dự kiến). Phần còn lại giữ tiền mặt lãi suất 0%. Mục tiêu chính 15%/năm là giả định nghiên cứu, không bảo đảm rủi ro thực tế đạt 15%. Không vay hoặc bán khống.
- Trần mục tiêu 10% mỗi mã. Vị thế bị khóa, trôi giá và hạn chế khớp có thể làm vượt trần thực tế. Bán trước mua, cho phép cổ phiếu lẻ và tiền bán về ngay. Lãi lỗ qua đêm thuộc vị thế cũ. Khớp tại mở cửa, giả định tính được lượng giao dịch theo giá mở cửa. Chốt NAV theo giá đóng cửa cuối kỳ, không bán hết. Phí gộp 10 bps mỗi chiều trên mua cộng bán, kể cả khởi tạo. Không cộng riêng thuế, trượt giá hoặc lãi tiền mặt.

## F3 · Cách đọc mã chiến lược

| Ký hiệu | Cách phân bổ |
|---|---|
| P0, P1, P2, P4, P6 | Đối chứng E dùng hết vốn khi đủ giá |
| _VT | Giữ cơ cấu nghịch đảo phương sai của E, thay ngân sách theo rủi ro |
| _MV | Giảm phương sai danh mục bằng gradient chiếu lên tập tổng tỷ trọng bằng 1, mỗi mã từ 0 đến 10%, sau đó áp dụng VT |
| _RP | Giải cân bằng đóng góp rủi ro bằng cập nhật từng biến, áp trần và phân phối lại rồi áp dụng VT. Sau trần các đóng góp có thể khác nhau |
| _COST | Dùng mục tiêu MV với VT và tối ưu phần lệnh thực hiện, có vùng không giao dịch và giới hạn vòng quay |
| P1_MATCH, P2_MATCH | Dùng đúng ngân sách cổ phiếu mục tiêu của P6_VT mỗi ngày, giữ cơ cấu P1 hoặc P2. Vị thế khớp thực tế có thể khác khi thiếu giá |
| P6_FIXED | Giữ cơ cấu P6, ngân sách 60% ở kỳ phát triển. Năm 2026 và kỳ mới dùng ngân sách trung bình mục tiêu P6_VT của chính rổ đó năm 2025 |
| CASH, VNINDEX | Giữ tiền mặt và chỉ số tham chiếu |

Với COST, gọi d là phần thay đổi tỷ trọng để tới đích trước phí. Chọn tỷ lệ khớp a dọc theo hướng đó để giảm ½‖(1−a)d‖² + phí × a‖d‖₁, với 0 ≤ a ≤ 1. Không đổi khi tổng thay đổi dưới 2%, giới hạn tổng mua bán 10% NAV mỗi ngày, trừ lần mở vị thế. Sau đó cân lại ngân sách sau phí và tiền có thể dùng. Đây là tối ưu một chiều, không tìm danh mục tối ưu toàn cục sau chi phí. Trong `optimization.csv`, kiểm tra phần dư nghiệm MV và độ lệch đóng góp RP sau trần. Có cảnh báo khi phần dư chiếu MV vượt 0,0001.

Mỗi rổ và năm có 26 dòng mỗi kịch bản, gồm 25 danh mục và VN-Index. Mười một kịch bản gồm chính, các mức phí 0/5/20/30 bps, lịch tuần, chậm một phiên, giới hạn 1% giá trị khớp trung bình 20 phiên trước, mục tiêu 10% và 20%, cùng giá VNDIRECT. Thay từng yếu tố. Kịch bản trễ giữ tiền mặt ngày đầu. Lịch tuần dùng phiên đầu tuần. Dòng tiền, tỷ trọng sau lệnh, mức tiền mặt, giá trị chưa có giá mới và giao dịch ở kịch bản chính nằm trong `daily.csv` và `ledger.npz`. Các trục tỷ trọng theo ngày, chiến lược và mã. Phí bằng VND, turnover là tỷ lệ mua cộng bán trên NAV trước phí, cash_pct là phần trăm tiền sau khớp.

## F4 · Đánh giá và dữ liệu tương lai

Cả hai năm đã được xem ở E. Mọi thay đổi ở F đều là phân tích thăm dò. Xem chênh lệch P6_COST với P1_COST, P2_COST, P4_COST, P6_MV, P1 và P6. So sánh P6_VT với P6, P6_FIXED, P2_MATCH và P1_MATCH để tách phần thay đổi ngân sách. Tách năm và rổ. Không chọn theo mức lợi nhuận tốt nhất trên 2026.

Kiểm định ghép cặp trên lợi suất sau phí, 5.000 lần lấy mẫu khối vòng 10 phiên, seed 42, thêm 5 và 20 để thử độ nhạy. Chênh lệch bằng chiến lược trừ đối chứng, đơn vị điểm phần trăm. Biến động năm hóa thấp hơn và lợi nhuận tích lũy cao hơn là hướng có lợi. Khoảng 95% theo phân vị riêng từng cặp, p hai phía từ mẫu đã trừ chênh quan sát, hiệu chỉnh Holm trong từng kỳ và độ dài khối trên cả hai chỉ số và các rổ. `passes` yêu cầu giảm biến động với p Holm dưới 0,05, lợi nhuận quan sát không thấp hơn và giảm biến động ở mọi kịch bản. Đây là tiêu chí sàng lọc, chưa phải kiểm định tương đương lợi nhuận. Không tự triển khai.

**Chưa có 126 phiên mới** thì `PENDING_126_SESSIONS` là bình thường. Lần chạy hiện tại hoàn tất độc lập. Notebook có bộ chấm nhật ký, không tự tạo bằng chứng trước mở cửa, không tự chạy mỗi ngày.

Khi đã thu đủ dữ liệu mới, gắn một Dataset riêng tư có ba CSV bỏ tiền tố `template_` từ mẫu trong ZIP, rồi chạy lại cùng Notebook. Giữ nguyên thứ tự cột và định dạng văn bản. Dùng rổ Preperiod trong `forward_universe.csv`.

1. `forward_signals.csv` gồm 126 phiên sau 25/12/2026 × 30 mã. P2, P4 là độ lệch chuẩn ngày dạng thập phân, fresh là 0/1. Ghi phiên bản nguồn thật và thời điểm công bố, nhận dữ liệu, dự báo dạng ISO 8601 có múi giờ. Khi không có tin, dùng thời điểm nguồn giá đầu vào đã được công bố và nhận.
2. `forward_seals.csv` gồm 126 dòng. Trước mở cửa, chạy `python3 forward.py forward_signals.csv` từ mã trong ZIP để tính SHA-256 từng ngày, lưu dấu thời gian độc lập và mã biên nhận riêng từng phiên. Ghi sealed_at và open_at có múi giờ. Notebook kiểm tra thứ tự thời gian, ngày giao dịch, toàn vẹn theo mã băm. Vẫn cần xác minh biên nhận với nơi lưu, lịch nghỉ và tính liên tục của 126 phiên.
3. `forward_prices.csv` gồm 23 phiên khởi tạo và 126 phiên cần chấm × 30 mã. Giá OHLC dương cùng cơ sở điều chỉnh, khối lượng bằng 0 nếu đình chỉ và giá đánh dấu bằng giá gần nhất. VN-Index cùng phiên phải giống nhau cho mọi mã. Chỉ đặt actions_checked bằng 1 khi đã đối chiếu điều chỉnh quyền.

Nếu đầu vào mới bị từ chối, xem `forward_error.txt`. Không coi 126 phiên là bảo đảm đủ lực thống kê.

## Tái tạo tệp từ repo

Cần Python, NumPy, pandas, PyArrow, Matplotlib, IPython, nbformat và Node cho kiểm tra giao diện. Giữ Notebook E trong dist, Results E ở Downloads, Inputs D5 trong dist và VNINDEX.json từ ảnh chụp D5 trong dist/vie-risk-sources. Nếu thiếu bảng giá đối chiếu đã lưu, collect.py đọc dữ liệu công khai của VNDIRECT. Dữ liệu tải lại sau này có thể thay đổi. Đối chiếu sources.json trước khi so sánh.

```bash
python3 kaggle/risk/collect.py
python3 kaggle/risk/build.py
python3 kaggle/risk/check.py
```

Notebook riêng tư và bộ nguồn thô được bỏ qua khi commit. Dùng bản đã tạo để tái lập đúng ảnh chụp này.
