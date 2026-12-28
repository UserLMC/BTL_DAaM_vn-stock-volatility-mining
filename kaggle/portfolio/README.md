# VieVolatility · Backtest danh mục sau phí

**Câu hỏi nghiên cứu** — Gate-U-P có làm giảm biến động danh mục sau phí so với M0, Gate-M1 và quy tắc điều chỉnh cố định khi có tin? Mức đánh đổi lợi nhuận là bao nhiêu?

## Một lần chạy trên Kaggle

Notebook nén chung dữ liệu hai rổ bằng XZ, giữ nguyên độ chính xác của từng giá trị. Bộ đóng gói kiểm tra dung lượng tối đa 950.000 byte. Notebook kiểm tra mã SHA-256 trước và sau giải nén.

1. Import `dist/VieVolatility-Portfolio-Backtest.ipynb` vào Notebook **Private**. Tệp đã nhúng giá, khối lượng, dự báo gộp và số tin. Giữ cả Notebook và Output ở chế độ riêng tư.
2. Chọn **Accelerator None**, **Internet Off**, không cần Add Input. Chọn **Save Version → Save & Run All**. Chỉ dùng NumPy, pandas, Matplotlib và thư viện sẵn có. Không huấn luyện, không gọi mô hình, không thu thập lại tin.
3. Tải `VieVolatility-Portfolio-Results.zip` trong Output sau khi thấy thông báo kiểm tra thành công. Xem `comparison.csv`, `paired.csv`, `screen.csv` và `decision.json` trước.

## E1 · Khóa dữ liệu và chiến lược

Mỗi rổ có 30 mã. Preperiod là rổ chính. Study là kiểm tra độ nhạy, chung 25 mã với Preperiod. Tách kỳ phát triển 03/03–31/12/2025 (212 phiên) và kiểm chứng hồi cứu 19/01–25/12/2026 (233 phiên). Mỗi lần bắt đầu với 100 triệu VND tiền mặt. Không nối NAV giữa các kỳ. Dữ liệu trước kỳ chỉ dùng để tính thống kê trễ.

| Mã | Tín hiệu rủi ro dùng trước mở cửa |
|---|---|
| P0 | Chia đều |
| P1 | Độ lệch chuẩn mẫu của 22 lợi suất log đóng cửa đến hết phiên trước |
| P2 | M0, giá và đồ thị ngành |
| P3 | M1, thêm số tin |
| P4 | U-P, thêm số tin và xác suất khía cạnh PhoBERT U |
| P5 | Gate-M1, có tin mới dùng M1, còn lại dùng M0 |
| P6 | Gate-U-P, có tin mới dùng U-P, còn lại dùng M0 |
| P7 | Có tin mới thì nhân M0 với hệ số của rổ, còn lại giữ M0 |

Mỗi nhánh mô hình dùng trung bình dự báo của năm seed. Tin mới dựa trên phiên nguồn trước ngày dự báo trong Output D. P7 lấy trung bình U-P/M0 trên các ô có tin. Năm 2025 cập nhật bằng các phiên trước ngày đang xét, khởi đầu bằng 1. Năm 2026 cố định từ toàn bộ kỳ 2025, khoảng 1,018121 ở Preperiod và 1,008940 ở Study. P7 giúp kiểm tra liệu một điều chỉnh đơn giản có đủ để giải thích lợi thế P6.

Bộ đóng gói đối chiếu lịch, mã, phiên tin, năm seed, quy tắc Gate, mã băm nguồn và biến động Garman–Klass tính lại từ giá. Năm 2025 dùng bảng giá dự án, năm 2026 dùng bản giá D5. Tin lịch sử được thu thập hồi cứu, chưa có bằng chứng mọi bản tin đã sẵn sàng tại thời điểm ra quyết định. Chưa xác nhận độc lập tất cả điều chỉnh cổ tức và chia tách giữa các nhà cung cấp. Kết quả đo trên chuỗi giá đã lưu, không cộng riêng cổ tức. Xem các ô thiếu, biên độ bằng 0 và chênh mở cửa so với giá đánh dấu trước trên 10% trong `price_flags.csv` trước khi kết luận. Bảng `flagged_pnl.csv` cho biết giá trị lệnh (mua dương, bán âm), lãi lỗ qua đêm, trong phiên, phí và đóng góp ròng bằng VND của từng mã được gắn cờ cho từng chiến lược. Tổng đóng góp trên tất cả các mã được đối chiếu với thay đổi NAV mỗi phiên. Không loại phiên theo kết quả lợi nhuận.

## E2 · Mô phỏng

- Tỷ trọng mục tiêu tỷ lệ với 1 / max(σ, 0,003)², trần 10% mỗi mã, phân phối lại phần vượt trần. Chỉ mua bằng vốn có sẵn. Trôi giá, vị thế bị khóa và giới hạn khớp có thể làm tỷ trọng thực tế vượt trần. Tiền dư hưởng lãi 0%.
- Phiên chính tái cân bằng tại giá mở cửa hằng ngày. Vị thế cũ hưởng phần qua đêm, vị thế sau lệnh hưởng phần trong phiên. Lịch tuần dùng phiên đầu tiên quan sát được trong tuần. Khi trễ một phiên, khớp mục tiêu cũ ở mở cửa phiên kế tiếp và giữ tiền mặt phiên đầu.
- Khi thiếu giá, giữ số lượng, đánh dấu theo giá đóng cửa gần nhất và không khớp. Khi có giá trở lại, chênh lệch được ghi nhận trước giao dịch. P1 cũng dùng giá đánh dấu này, giá trị giao dịch của phiên thiếu được tính bằng 0 cho ADV.
- Mô phỏng giả định giao dịch lẻ, thanh toán ngay, bán để cấp vốn mua và có thể khớp tại mở cửa. Chạy thêm giới hạn mỗi lệnh bằng 1% trung bình giá đóng cửa × khối lượng 20 phiên trước, thu nhỏ lệnh mua nếu thiếu tiền. Đây là phép thử độ nhạy, chưa mô phỏng sổ lệnh, lô, biên giá hay chu kỳ thanh toán thực tế. Xem `limit_hit_days` để biết giới hạn có thực sự tác động.
- Phí gộp giả định 10 bps (0,10%) mỗi chiều trên giá trị mua cộng bán, kể cả lần mua đầu. Tính lại ngân sách sau phí cho đến khi cân bằng. Không cộng riêng thuế hoặc trượt giá. Chốt NAV ở giá đóng cửa cuối kỳ, không bán hết. Chạy đủ 2 lịch × 5 mức phí (0, 5, 10, 20, 30 bps) × 2 độ trễ và một kịch bản giới hạn thanh khoản ở lịch ngày 10 bps không trễ.

## E3 · Đọc hiệu quả và kiểm định

- `comparison.csv` có 32 dòng chính. `all_scenarios.csv` có 672 dòng. So sánh lợi nhuận ròng tích lũy, NAV, biến động năm hóa, Sharpe, Sortino, Calmar, sụt giảm tối đa (độ lớn dương), phí VND, vòng quay hai chiều trên NAV trước phí và tỷ trọng lớn nhất. Năm hóa theo 252 phiên, lãi phi rủi ro và ngưỡng Sortino bằng 0. Tỷ số không xác định để trống. CAGR chỉ là quy đổi.
- `gross_return_pct` ghép lãi phần qua đêm và trong phiên trên các vị thế mô phỏng trước tác động trực tiếp của phí. `fee_drag_pp` là chênh gộp và ròng theo điểm phần trăm. Đối chiếu riêng với lần chạy 0 bps. `break_even.csv` nội suy tuyến tính điểm hòa vốn đầu tiên trong lưới so với tiền mặt và ba đối chứng của P6, không ngoại suy. positive_all/negative_all nghĩa là chênh dương/âm ở mọi mức đã thử.
- `paired.csv` kiểm định **biến động năm hóa của lợi suất ròng ngày**, chênh P6 trừ từng đối chứng, âm là giảm rủi ro. Bootstrap vòng theo khối 10 phiên liên tiếp, cùng ngày cho các chiến lược, 5.000 lần, seed 42. Khoảng 95% theo phân vị riêng từng cặp. p hai phía từ phân phối chênh đã trừ chênh quan sát, cộng 1 ở tử và mẫu. Hiệu chỉnh Holm cho 6 so sánh năm 2026 trên hai rổ ở kịch bản chính, ngưỡng 0,05. `all_tests.csv` thêm khối 5, 20 và kỳ 2025, hiệu chỉnh riêng từng năm và độ dài khối. Không suy ra ý nghĩa thống kê của lợi nhuận từ kiểm định rủi ro.
- Mỗi thư mục rổ và năm lưu kịch bản chính. `daily.csv` chứa lợi suất dạng thập phân, drawdown âm, NAV và lệnh bằng VND. `monthly.csv` ghép lợi suất theo tháng. `positions.npz` lưu trục ngày, chiến lược, mã cho tỷ trọng mục tiêu, thực tế sau lệnh và giao dịch có dấu. `nav.png` vẽ NAV, sụt giảm và chênh NAV tương đối. `protocol.json`, `coverage.csv`, `checksums.json` và `code/` phục vụ đối chiếu.

## E4 · Quy tắc đọc kết quả

`screen.csv` so sánh P6 với P2, P5, P7. Đề xuất thận trọng khi chưa có ngưỡng chấp nhận đánh đổi lợi nhuận. Ở rổ chính năm 2026, từng cặp phải giảm biến động có ý nghĩa sau Holm, lợi nhuận ròng không thấp hơn đối chứng và vẫn giảm biến động ở lịch tuần, phí 20 bps, trễ một phiên và giới hạn thanh khoản (thay từng yếu tố). Không lựa chọn theo mức phí có kết quả cao nhất.

`decision.json` chỉ ghi CANDIDATE_FOR_FORWARD_TEST khi đạt cả ba cặp. Nếu chưa đạt, RETAIN_CONTROLS gợi ý giữ P6 và M0 song song trong chế độ thử nghiệm. Không tự đổi Dashboard. Kết quả hồi cứu chưa xác nhận hiệu quả tương lai. `forward_log_template.csv` là mẫu trống để ghi thời điểm công bố, nhận tin, dự báo, phiên bản, xác minh điều chỉnh và khớp thực cho 126 phiên tương lai. Cần lưu dữ liệu trước mở cửa theo từng phiên và đánh giá riêng sau khi đủ kỳ.

## Tái tạo Notebook từ repo

Dùng Python có NumPy, pandas, PyArrow và nbformat. Đặt VieVolatility-ST-GAT-Final-Results.zip và VieVolatility-Event-Gated-Results.zip trong ~/Downloads, giữ VieVolatility-Event-Gated-Inputs.zip trong dist và các bảng market_ohlcv_vol.parquet trong data/processed và data/preperiod/processed. Chạy từ thư mục gốc để đóng gói và kiểm tra nhỏ.

```bash
python3 kaggle/portfolio/build.py
python3 kaggle/portfolio/test_package.py
```

Notebook chứa dữ liệu riêng, được bỏ qua khi commit. Không đẩy tệp đã nhúng dữ liệu hoặc ZIP kết quả lên kho công khai.
