<p align="center">
  <img src="docs/assets/vievolatility-3d.png" width="188" alt="Biểu trưng VieVolatility" />
</p>

<h1 align="center">VieVolatility</h1>

<p align="center">
  <strong>Dự báo biến động cổ phiếu Việt Nam trước giờ mở cửa</strong><br />
  Từ giá giao dịch và tin tức tiếng Việt đến dự báo rủi ro và mô phỏng danh mục sau phí
</p>

<p align="center">
  <img alt="Học phần Data Mining and Analyst" src="https://img.shields.io/badge/Course-Data%20Mining%20and%20Analyst-155E75?style=for-the-badge&amp;labelColor=102536" />
</p>

<p align="center">
  <a href="https://github.com/UserLMC/BTL_DAaM_vn-stock-volatility-mining/actions/workflows/pr-checks.yml"><img alt="Kiểm tra trên GitHub Actions" src="https://github.com/UserLMC/BTL_DAaM_vn-stock-volatility-mining/actions/workflows/pr-checks.yml/badge.svg?branch=developing" /></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&amp;logoColor=white" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ST--GAT-EE4C2C?logo=pytorch&amp;logoColor=white" />
  <img alt="PhoBERT-ABSA" src="https://img.shields.io/badge/NLP-PhoBERT--ABSA-6842A1" />
  <img alt="VAR và FEVD" src="https://img.shields.io/badge/Spillover-VAR--FEVD-B45309" />
  <img alt="FastAPI" src="https://img.shields.io/badge/Dashboard-FastAPI-087F73?logo=fastapi&amp;logoColor=white" />
</p>

## Tài liệu trình bày

[Bài báo ngắn](docs/submission/vievolatility.pdf) · [Báo cáo kỹ thuật 52 trang](docs/submission/technical-report.pdf) · [Slide thuyết trình](docs/submission/slides.pptx) · [Mã LaTeX](docs/submission/vievolatility.tex)

Dự án nghiên cứu liệu nội dung tin tức tiếng Việt có giúp dự báo **mức biến động trong phiên** của cổ phiếu hay không. Mô hình ST-GAT kết hợp lịch sử giá, đồ thị lan truyền giữa các ngành và đặc trưng tin tức do PhoBERT trích xuất.

## Demo live trên nhánh `developing`

Nhánh này giữ API, kho mô hình và bộ lập lịch cho phiên giao dịch tiếp theo. Để trình bày với dữ liệu cố định, dùng nhánh `main`.

Chuẩn bị [checkpoint và dữ liệu cục bộ](docs/dashboard.md#mở-dashboard-bằng-python) trước khi chạy. Với Docker, sao chép `.env.example` thành `.env` nếu chưa có, kiểm tra thư mục trọng số rồi làm theo [hướng dẫn vận hành](src/radar/README.md). Lệnh sau khởi động cả API và bộ lập lịch.

```sh
docker compose up --build -d --wait
```

Mở [Dashboard](http://127.0.0.1:8000). Bộ lập lịch chạy trên máy đang bật Docker, lấy tin lúc 08:00 và cập nhật giá đóng cửa lúc 15:45 theo giờ Việt Nam trong ngày giao dịch. Dừng bằng `docker compose down`.

Nếu chạy trực tiếp bằng Python, cài `requirements/prod.txt` và chuẩn bị kho mô hình theo [hướng dẫn](docs/dashboard.md). Mở hai terminal tại thư mục dự án, mỗi cửa sổ chạy một lệnh sau trong cùng môi trường.

```sh
python -m uvicorn src.radar.api:app --host 127.0.0.1 --port 8000
python -m src.radar.cli scheduler
```

Lịch tự động trên máy chỉ hoạt động khi tiến trình scheduler đang chạy. GitHub Actions chỉ chạy lịch trên nhánh mặc định. Dữ liệu cá nhân, kho mô hình và `.env` nằm ngoài Git.

## Kết quả nghiên cứu

Trên rổ Preperiod năm 2026, bổ sung thông tin khía cạnh từ PhoBERT giúp giảm QLIKE **0,479%** so với chỉ đếm tin khi áp dụng cùng quy tắc chọn mô hình. Chỉ một trong bốn tổ hợp rổ và kỳ đạt ngưỡng ý nghĩa 5% sau hiệu chỉnh Holm. Xem [bảng kết quả cuối và giới hạn](reports/final/README.md).

| Nội dung | Tài liệu và mã nguồn |
|---|---|
| Phương pháp | [Quy trình nghiên cứu](docs/research.md#luồng-xử-lý) · [Dữ liệu](docs/data.md) · [Mô hình](src/models/) |
| Thực nghiệm | [Notebook Kaggle](kaggle/README.md) · [Tái lập](docs/reproduction.md) · [Kiểm định](reports/evaluation_protocol.md) |
| Kết quả | [Danh mục báo cáo](reports/README.md) · [Dự báo](docs/research.md#kết-quả-dự-báo) · [Mô phỏng](docs/research.md#mô-phỏng-đầu-tư) |
| Demo | [Giao diện](dashboard/web/) · [API](src/radar/api.py) · [Dữ liệu phát lại](data/preperiod/release/README.md) |
| Kiểm tra | [Kiểm thử](tests/) · [Thư viện](requirements/) · [Cấu trúc kho mã](docs/research.md#cấu-trúc-kho-mã) |

Để đối chiếu bảng kết quả và kiểm tra tệp đầu vào, chạy lệnh sau ở thư mục gốc bằng Python 3.11. Bước này chỉ dùng thư viện chuẩn.

```sh
python scripts/verify_research.py
```
