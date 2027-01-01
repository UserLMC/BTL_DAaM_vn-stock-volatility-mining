<h1 align="center">Dự báo biến động cổ phiếu Việt Nam</h1>

<p align="center">
  <strong>Khai phá cảm xúc tài chính theo khía cạnh &amp; mô hình hóa lan truyền liên ngành</strong><br />
  Từ giá OHLCV và tin tức tiếng Việt đến dự báo biến động nội phiên trước giờ mở cửa và mô phỏng danh mục sau phí
</p>

<p align="center">
  <img alt="Học phần Data Mining and Analyst" src="https://img.shields.io/badge/Course-Data%20Mining%20and%20Analyst-155E75?style=for-the-badge&amp;labelColor=102536" />
</p>

<p align="center">
  <a href="https://github.com/UserLMC/BTL_DAaM_vn-stock-volatility-mining/actions/workflows/pr-checks.yml"><img alt="Kiểm tra trên GitHub Actions" src="https://github.com/UserLMC/BTL_DAaM_vn-stock-volatility-mining/actions/workflows/pr-checks.yml/badge.svg?branch=main" /></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&amp;logoColor=white" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ST--GAT-EE4C2C?logo=pytorch&amp;logoColor=white" />
  <img alt="PhoBERT-ABSA" src="https://img.shields.io/badge/NLP-PhoBERT--ABSA-6842A1" />
  <img alt="VAR và FEVD" src="https://img.shields.io/badge/Spillover-VAR--FEVD-B45309" />
  <img alt="FastAPI" src="https://img.shields.io/badge/Dashboard-FastAPI-087F73?logo=fastapi&amp;logoColor=white" />
</p>

## Tài liệu trình bày

[Bài báo ngắn](docs/submission/vievolatility.pdf) · [Báo cáo kỹ thuật 52 trang](docs/submission/technical-report.pdf) · [Mã LaTeX](docs/submission/vievolatility.tex)

## Giới thiệu dự án

Dự án của nhóm nghiên cứu bài toán dự báo **độ biến động nội phiên Garman–Klass** của **30 cổ phiếu thanh khoản cao** thuộc **6 nhóm ngành trụ cột** (Ngân hàng, Bất động sản, Chứng khoán, Thép & Vật liệu, Bán lẻ, Công nghệ) trước giờ mở cửa phiên kế tiếp. Hệ thống do nhóm xây dựng kết hợp ba thành phần chính theo quy trình chống rò rỉ dữ liệu tương lai:

- **PhoBERT-ABSA:** Khai phá sắc thái và xác suất đề cập theo khía cạnh tài chính từ tin tức tiếng Việt đã căn theo lịch giao dịch HOSE.
- **Đồ thị lan truyền liên ngành:** Kết hợp phân ngành ICB với ma trận lan truyền rủi ro động VAR–FEVD (Diebold–Yilmaz) và chỉ số lan truyền toàn thị trường (TSI).
- **ST-GAT đa phương thức & Quản trị danh mục:** Mạng đồ thị không–thời gian (`GRU + GAT`) chọn nhánh có tin khi xuất hiện tin mới (`Event-Gated Ensemble`), gắn với mô phỏng danh mục sau phí, lô chẵn 100 và khóa thanh toán `T+2.5`.

## Kết quả đạt được

- **Dự báo biến động (QLIKE):** Trên rổ chính **Preperiod 2026**, nhánh có PhoBERT khi xuất hiện tin mới (**P6**) đạt QLIKE **`0,603863`**, giảm **`0,479%`** so với chỉ đếm tin (**P5**, `p Holm = 0,0132`; giảm **`1,391%`** trên 2.077 cặp mã–phiên có tin mới) và giảm **`0,829%`** so với chỉ dùng giá + đồ thị (**P2**). Ba tổ hợp rổ và kỳ còn lại cùng chiều nhưng chưa đạt ngưỡng 5% sau hiệu chỉnh Holm.
- **Mô phỏng danh mục sau phí:** Quy tắc quản trị rủi ro (`P6_COST`) giảm biến động năm hóa 2026 từ `17,95%` xuống **`12,10%`** (`p Holm = 0,0132`) và giảm lỗ so với mua giữ cùng rổ (`−26,16%` so với `−31,98%`), nhưng chưa có bằng chứng PhoBERT tăng lợi nhuận ròng so với đếm tin và cả hai đều thấp hơn VN-Index (`−16,97%`).
- **Hệ thống vận hành (Radar Live):** Hoàn thiện FastAPI + Web Dashboard 4 tab, bộ lập lịch tự động theo giờ giao dịch Việt Nam, rổ động Core–Satellite và cơ chế đối chiếu cặp mô hình `@champion` (P6) / `@challenger` (M0) trước giờ mở cửa. Xem chi tiết tại [bảng kết quả cuối và giới hạn](reports/final/README.md).

## Hướng dẫn cài đặt và chạy sau khi `git clone`

Yêu cầu **Git** và **Python 3.11** (chạy được trên Windows, macOS và Linux).

```bash
git clone https://github.com/UserLMC/BTL_DAaM_vn-stock-volatility-mining.git
cd BTL_DAaM_vn-stock-volatility-mining
```

Tạo và kích hoạt môi trường **Python 3.11** tại thư mục gốc dự án (chọn 1 trong 2 cách):

- **Cách 1 — Conda / Miniconda (Windows, macOS, Linux — tự cài đúng Python 3.11):**
  ```bash
  conda create -n vn-vol python=3.11 -y
  conda activate vn-vol
  ```
- **Cách 2 — `venv` chuẩn (khi máy đã cài sẵn Python 3.11):**
  - **Windows (PowerShell):**
    ```powershell
    python -m venv .venv
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
    .\.venv\Scripts\Activate.ps1
    ```
    *(Kiểm tra `python --version` phải là `3.11.x`; nếu máy cài nhiều bản qua python.org thì thay `python` bằng `py -3.11`.)*
  - **macOS / Linux:**
    ```bash
    python3.11 -m venv .venv
    source .venv/bin/activate
    ```

### 1. Chạy bản nghiên cứu (phát lại dữ liệu cố định 31/12/2025)

Chạy ngay sau khi clone, không cần tải thêm trọng số hay huấn luyện lại:

```bash
python -m pip install -r requirements/demo.txt
python -m src.radar.research
```

Mở [http://127.0.0.1:8000](http://127.0.0.1:8000/) để xem bản phát lại `Preperiod-2025.1` (chỉ đọc, chặn đồng bộ; thêm `--port 8001` nếu cổng 8000 bận).

Để đối chiếu toàn bộ bảng kết quả nghiên cứu và mã băm 19 tệp đầu vào (chỉ dùng thư viện chuẩn Python 3.11):

```bash
python scripts/verify_research.py
```

### 2. Chạy bản live trên máy mới

Kho vận hành `data/live/` và trọng số backbone PhoBERT nằm ngoài Git, nên máy mới cần cài thư viện và khởi tạo mô hình **một lần đầu**:

```bash
# 1. Cài thư viện vận hành
python -m pip install -r requirements/prod.txt

# 2. (Tuỳ chọn) Cài thêm PhoBERT-ABSA để bật nhánh P6 đa phương thức
python -m pip install -r requirements/absa.txt
python -c "from src.sentiment_absa.encoder import download; download()"

# 3. Khởi tạo kho data/live/, huấn luyện cặp mô hình ban đầu và cập nhật giá/tin mới nhất
python -m src.radar.cli retrain --force-promote --device auto
python -m src.radar.cli catchup
```

Mở **hai cửa sổ terminal** tại thư mục dự án (đều đã kích hoạt môi trường ở trên) để chạy dịch vụ live:

```bash
# Cửa sổ 1: API và giao diện Dashboard
python -m uvicorn src.radar.api:app --host 127.0.0.1 --port 8000
```

```bash
# Cửa sổ 2: Bộ lập lịch tự động theo giờ Việt Nam (08:15, 15:40, 18:00, 18:35)
python -m src.radar.cli scheduler
```

- **Truy cập:** [Dashboard](http://127.0.0.1:8000/) · [Phân tích sâu](http://127.0.0.1:8000/details) · [Quản lý rổ động](http://127.0.0.1:8000/admin) · [Swagger API](http://127.0.0.1:8000/docs).
- **Lần chạy sau:** Chỉ cần kích hoạt lại môi trường và chạy 2 lệnh ở bước trên (không cần chạy lại `retrain`). Mặc định `RADAR_SENTIMENT=auto` tự dùng PhoBERT nếu đã cài ở bước 2, nếu bỏ qua bước 2 hệ thống vẫn chạy bằng ST-GAT giá + đồ thị (M0).
- **Tuỳ chọn nâng cao:** Khởi tạo [rổ động Core–Satellite](docs/radar-live.md#khởi-tạo-trên-máy-chưa-có-kho-động) hoặc chạy bằng Docker (`cp .env.example .env` rồi `docker compose up --build -d --wait`). Xem chi tiết tại [hướng dẫn bản live](docs/radar-live.md) và [hướng dẫn vận hành](src/radar/README.md).

## Tài liệu và mã nguồn

| Nội dung | Liên kết |
|---|---|
| Phương pháp | [Quy trình nghiên cứu](docs/research.md#luồng-xử-lý) · [Dữ liệu](docs/data.md) · [Mô hình](src/models/) |
| Thực nghiệm | [Notebook Kaggle](kaggle/README.md) · [Tái lập](docs/reproduction.md) · [Kiểm định](reports/evaluation_protocol.md) |
| Kết quả | [Báo cáo cuối](reports/final/README.md) · [Danh mục báo cáo](reports/README.md) · [Mô phỏng](docs/research.md#mô-phỏng-đầu-tư) |
| Demo & Live | [Bản live](docs/radar-live.md) · [Dashboard](docs/dashboard.md) · [API](src/radar/api.py) · [Bản phát lại](data/preperiod/release/README.md) |
| Kiểm tra | [Kiểm thử](tests/) · [Thư viện](requirements/) · [Cấu trúc kho mã](docs/research.md#cấu-trúc-kho-mã) |
