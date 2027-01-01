# Tái lập thực nghiệm VieVolatility

Chạy các lệnh từ thư mục chứa `pipeline.toml`. Chọn đúng mục theo dữ liệu đang có. Để kiểm tra số liệu khi chấm bài, chỉ cần mục 1. Tác vụ OCR, suy luận hàng loạt, train và mô phỏng đầy đủ thực hiện trên Kaggle.

| Mục tiêu | Tệp cần thêm ngoài bản clone | Kết quả |
|---|---|---|
| 1. Kiểm tra bảng công khai | Không cần | Các chỉ tiêu đối chiếu, cơ cấu nhãn và kiểm định chính |
| 2. Kiểm toán kết quả đã lưu | Notebook G và ZIP kết quả G đúng phiên bản | Tính lại số liệu từ dự báo, NAV và giao dịch đã lưu |
| 3. Chạy lại danh mục | Notebook G đã đóng gói hoặc đầu vào F tương ứng | Toàn bộ 13 kịch bản và bootstrap |
| 4. Huấn luyện hoặc suy luận lại | Dataset và trọng số riêng của từng bước | Đầu ra mới từ GPU Kaggle |

## 1. Kiểm tra bằng Python 3.11

```bash
git clone https://github.com/UserLMC/BTL_DAaM_vn-stock-volatility-mining.git
cd BTL_DAaM_vn-stock-volatility-mining
python3 scripts/verify_research.py
```

Nếu đã clone thì chỉ cần dòng cuối. Trên Windows có thể dùng `py -3.11` thay cho `python3`. Script dùng thư viện chuẩn và không ghi tệp. GitHub Actions chạy cùng lệnh trước bước cài các thư viện kiểm thử.

- Đối chiếu 21 tệp trong manifest của bản phát lại, 48 tổ hợp khía cạnh và trạng thái, 9 lượt PhoBERT và cú pháp 5 Notebook công khai.
- Đối chiếu QLIKE từ D với G, bình quân theo nhóm tin, NAV cuối kỳ với lợi nhuận, chênh lệch danh mục và hiệu chỉnh Holm từ p gốc. Bảng công khai gồm 60 dòng dự báo, 172 dòng danh mục chính và 132 dòng kiểm định khối 10.
- Mốc kiểm tra Preperiod 2026 là P6 đạt QLIKE 0,603863, giảm 0,479% so với P5, p Holm 0,0132 và P6_COST đạt −26,16% sau phí. Nếu lệch, kiểm tra năm, rổ, loại bình quân và phiên bản ZIP trước khi diễn giải.

Lệnh này kiểm tra tính nhất quán của các bảng đã công bố. Để tái tạo từ cấp mã–phiên cần các tệp mục 2. [Các bảng nguồn](../reports/README.md) · [Cách đọc kết quả](../reports/final/README.md)

## 2. Đối chiếu ZIP cuối với sổ giao dịch

Dùng hai tệp riêng tư cùng lần chạy. Đặt Notebook `VieVolatility-Final-Study.ipynb` trong `dist/`. Ví dụ dưới đây giả định ZIP ở `~/Downloads`. Cài thư viện kiểm toán trong môi trường riêng. Các lệnh audit và figure ghi lại bảng và hình trong reports/final, nên dùng bản sao repo khi so sánh phiên bản.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/research.txt
python reports/final/audit.py ~/Downloads/VieVolatility-Final-Results.zip
python reports/final/figure.py
python scripts/verify_research.py
```

Trên PowerShell kích hoạt bằng `.venv\Scripts\Activate.ps1`. Với bản đã công bố, Notebook G có 900.520 byte, SHA-256 `dd29ff616a9e5c6e9c56f9d37325fb29c0b9c365036e49c4e8464fe43818a39a`. Giá trị đầu vào `input_sha256` trong protocol.json là `9a0d62737a86de29d78d58005a7951fa56f4bc9eeec1ec1ec94bf3fe9cbb6859`. Khi tạo lại Notebook, metadata tệp có thể khác. Đối chiếu cả giao thức và đầu vào.

Bản ZIP chuẩn có 55 mục trong checksums.json, 170 dòng đối chiếu, 2.236 dòng kịch bản và 396 dòng kiểm định. Audit kiểm tra mã băm, tính lại Garman–Klass, QLIKE, RMSE, MAE, lợi suất, phí và các chênh lệch từ tệp đã lưu. Script dùng p gốc trong ZIP. Bước lấy mẫu 5.000 lần nằm trong Notebook. Audit không chạy chương trình lấy từ ZIP và không nạp checkpoint.

## 3. Chạy lại trên Kaggle bằng dự báo đã lưu

Nếu đã có Notebook G, import thẳng vào **Kaggle Private**, chọn **Accelerator None**, **Internet Off**, không gắn Dataset cho lần hồi cứu. Chọn Save & Run All. Chờ thông báo kiểm tra ZIP và tải `VieVolatility-Final-Results.zip`. Xem lần lượt conclusions.md, decision.json, forecast.csv, comparison.csv, tests.csv và attribution.csv.

Nếu thiếu Notebook, có thể dựng lại từ đầu ra trước đó. Mỗi dòng dưới đây chỉ cần thực hiện khi thiếu tệp ở cột cuối. Tất cả tên rút gọn của tệp VieVolatility trong bảng có tiền tố `VieVolatility-`. Thư mục dist là thư mục riêng, các lệnh build có thể ghi lại gói đã có. Giữ bản gốc để đối chiếu.

| Lệnh từ gốc repo | Đầu vào | Tệp sinh trong dist |
|---|---|---|
| `python kaggle/portfolio/build.py` | Downloads chứa ST-GAT-Final-Results.zip, Event-Gated-Results.zip. Dist chứa Event-Gated-Inputs.zip. Giá 2025 có trong repo. | Portfolio-Backtest.ipynb |
| `python kaggle/risk/build.py` | Portfolio-Backtest.ipynb, Event-Gated-Inputs.zip, giá gốc trong dist/vie-risk-sources và Portfolio-Results.zip trong Downloads | Risk-Portfolio.ipynb |
| `python kaggle/final/build.py` | Risk-Portfolio.ipynb, giá mở cửa thô gốc trong dist/vie-risk-sources, Risk-Results.zip trong Downloads và các báo cáo D | Final-Study.ipynb |

Khi thiếu ZIP kết quả E hoặc F, chạy Notebook tương ứng trên Kaggle Private với cùng thiết lập ngoại tuyến rồi tải ZIP về Downloads trước bước sau. Không cần chạy E và F nếu đã có các đầu vào cần cho G. Không dùng bảng giá tải mới thay cho ảnh chụp lịch sử mà không đối chiếu mã băm. Dữ liệu khác thời điểm phải được ghi như thí nghiệm khác.

Khi cần kiểm tra gói trước khi upload, `python kaggle/final/check.py` dùng các đoạn 25 phiên, đầu ra F và Node.js để kiểm tra đọc báo cáo bằng giao diện giả lập. Không cần thao tác này để chạy mục 1.

## 4. Tái tạo thí nghiệm NLP và ST-GAT

Các Notebook trong [kaggle](../kaggle/README.md) chỉ chứa mã và hướng dẫn. Gắn đúng Dataset Private của từng Notebook. Dùng Internet On, GPU T4 ×2 và Save & Run All. Không train trên CPU. Có thể bắt đầu tại bất kỳ bước nào đã có đầu vào đúng phiên bản.

### 4.1. Nhãn và dữ liệu PhoBERT

Bắt đầu từ `VieVolatility-Context-Inputs.zip` cho E5 và Qwen. Khi có sẵn `VieVolatility-PhoBERT-Final-Dataset.zip` đã rà soát, bỏ qua cả khâu gán nhãn. Để tái tạo theo đúng đường đi của lần công bố, sử dụng các bản Resume gốc.

| Bước | Đầu vào và thao tác |
|---|---|
| Ghép nguồn | `python kaggle/context_labels/package.py` đọc Research-Inputs.zip và PhoBERT-ABSA-Dataset.zip trong dist, Full-Text-Recovered.zip trong Downloads. Dùng tiền tố VieVolatility- cho ba tệp. |
| Đối chiếu E5 | `python kaggle/phobert_final/audit_pack.py` đọc Context-Inputs trong dist và VieVolatility-Context-Resume.zip trong Downloads. Cần đúng 173 phần tìm đoạn. |
| Hoàn tất Qwen | Dùng [PhoBERT-Final](../kaggle/PhoBERT-Final.ipynb) với PhoBERT-Final-Inputs.zip, giữ TRAIN=False. Tải VieVolatility-Final-Resume.zip. |
| Đóng gói bản đã rà soát | `python kaggle/phobert_final/package_reviewed.py ~/Downloads/VieVolatility-Final-Resume.zip`. Kiểm tra quality.json và các mask trước khi dùng. |

Các bước ghép và rà soát có thể lớn. Đây là các lệnh tái tạo dành cho môi trường xử lý riêng với đúng cây thư mục, không nằm trong kiểm tra GitHub. Kho nguồn ban đầu, PDF, OCR và bản thử được lưu riêng. Repo không tự khôi phục được dữ liệu có bản quyền hoặc các phiên bản tin quá khứ.

### 4.2. Huấn luyện trên GPU

1. [PhoBERT Final](../kaggle/phobert_final/TRAIN.md) dùng 9.195 dòng Train gốc, 6.061 bài có ô hợp lệ. Giữ 250 Validation và 850 Test. Tập tham chiếu tiêu đề cũ gồm 121 bài mỗi tập, dùng riêng khi chọn cấu hình và đối chiếu. So sánh T, U, W qua seed 42, 123, 2026. Đọc [bảng 9 lượt](../reports/phobert_final/results/runs.csv).
2. [ST-GAT Final](../kaggle/stgat_final/README.md) dùng đầu vào đã đóng gói. Nếu phải dựng lại, chạy `python kaggle/stgat_final/pack.py ~/Downloads/VieVolatility-PhoBERT-Final-Results.zip` với ba ZIP Research-Inputs, PhoBERT-Final-Inputs, PhoBERT-Final-Dataset trong dist. Chạy Train-ST-GAT-Final.ipynb trên Kaggle. Giữ cả Results và Resume.
3. [Kiểm chứng theo sự kiện](../kaggle/event_gated/README.md) dùng Event-Gated-Inputs đã có checkpoint. Chạy Evaluate-Event-Gated-Ensemble.ipynb để suy luận lại năm 2026. Nếu dựng gói từ phản hồi gốc, `kaggle/event_gated/pack.py` cần ảnh chụp ở `dist/vie-d5-snapshot/` cùng ST-GAT-Final-Inputs trong dist và ST-GAT-Final-Results trong Downloads. Tải mới không bảo đảm trùng bản đã chốt.

Giá và tin dùng cùng lịch. Ba cửa sổ Validation của ST-GAT là tháng 9–10/2024, 11–12/2024 và 1–2/2025. Các seed 42, 123, 2026, 2027, 3407 dùng chung epoch đã chọn theo M0 trong từng rổ. Test 2025 có 212 phiên. Kỳ hồi cứu 2026 có 233 phiên. Đầu ra dự báo ghép từ 5 seed trước khi tính QLIKE. [Giao thức đã khóa](../kaggle/event_gated/protocol.json)

### 4.3. Đọc đúng kết quả

- Giữ riêng hai rổ, không cộng số mẫu như hai nghiên cứu độc lập. Điểm QLIKE mô tả tính theo cặp hợp lệ, kiểm định ghép theo ngày. Dùng khối chính 10 phiên, khối 5 và 20 để kiểm tra độ nhạy, 5.000 mẫu và Holm trong từng kỳ và độ dài khối.
- Tỷ trọng, phí, trượt giá, T+2,5, lô và tiêu chí sàng lọc được mô tả trong [thiết kế G](../kaggle/final/README.md). Năm 2025 và 2026 đều đã được xem. Kết quả G đánh giá lại dự báo đã lưu.
- `PENDING_126_SESSIONS` nghĩa là chưa có nhật ký tương lai. `UNAVAILABLE_NO_HISTORICAL_CAP` nghĩa là thiếu vốn hóa lịch sử. Hai trạng thái này không làm mất kết quả hồi cứu. Không gắn dữ liệu giả để đổi trạng thái.

## 5. Phân biệt với bản phát lại

### Tái tạo phần chọn đồ thị

Phiên bản Preperiod-2025.2 dùng hai vòng theo [giao thức chọn đồ thị](../reports/evaluation_protocol.md#chọn-đồ-thị-hai-vòng). Lệnh `python -m src.pipeline` tạo hai rổ, chạy 46 lượt mỗi rổ, huấn luyện lại ST-GAT có và không có tin, xuất thống kê mạng và tính lại mô phỏng danh mục Preperiod. Nếu chỉ cần kiểm tra bảng xếp hạng từ nhật ký, chạy `python -m unittest discover -s tests -p test_market_graph_backtest.py`. Sau khi đổi đồ thị, chạy lại [đối chứng chín biến thể](../reports/ablation/README.md#chạy-lại) và kiểm tra lại các tệp của bản phát lại. Giữ riêng các đợt ST-GAT Final và Event-Gated dùng ICB tĩnh.

Bộ [Preperiod-2025.2](../data/preperiod/release/README.md) dùng 21 tệp đã khóa theo manifest. Giữ nguyên các đường dẫn trong data, reports và pipeline.toml. Lệnh chạy lại pipeline nền có thể ghi đè tensor, checkpoint và báo cáo của bản phát lại. Tách một bản làm việc khác khi nghiên cứu mô hình mới.

[Chỉ mục báo cáo](../reports/README.md) · [Nguồn dữ liệu](data.md) · [Hướng dẫn Dashboard hiện có](dashboard.md)
