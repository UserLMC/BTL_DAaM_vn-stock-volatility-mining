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
  <a href="https://github.com/UserLMC/BTL_DAaM_vn-stock-volatility-mining/actions/workflows/pr-checks.yml"><img alt="Kiểm tra trên GitHub Actions" src="https://github.com/UserLMC/BTL_DAaM_vn-stock-volatility-mining/actions/workflows/pr-checks.yml/badge.svg?branch=main" /></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&amp;logoColor=white" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ST--GAT-EE4C2C?logo=pytorch&amp;logoColor=white" />
  <img alt="PhoBERT-ABSA" src="https://img.shields.io/badge/NLP-PhoBERT--ABSA-6842A1" />
  <img alt="VAR và FEVD" src="https://img.shields.io/badge/Spillover-VAR--FEVD-B45309" />
  <img alt="FastAPI" src="https://img.shields.io/badge/Dashboard-FastAPI-087F73?logo=fastapi&amp;logoColor=white" />
</p>

## Tài liệu trình bày

[Bài báo ngắn](docs/submission/vievolatility.pdf) · [Báo cáo kỹ thuật 52 trang](docs/submission/technical-report.pdf) · [Slide thuyết trình](docs/submission/slides.pptx) · [Mã LaTeX](docs/submission/vievolatility.tex)

Dự án nghiên cứu liệu nội dung tin tức tiếng Việt có giúp dự báo **mức biến động trong phiên** của cổ phiếu hay không. Mô hình ST-GAT kết hợp lịch sử giá, đồ thị lan truyền giữa các ngành và đặc trưng tin tức do PhoBERT trích xuất.

## Phát lại phiên 31/12/2025

Nhánh `main` chỉ có demo phát lại. Chương trình dùng dữ liệu đã đóng gói và mô hình đã huấn luyện. Từ thư mục chứa `pipeline.toml`, chạy bằng **Python 3.11** trong môi trường ảo.

```sh
python -m pip install -r requirements/demo.txt
python -m src.radar.research
```

Mở [VieVolatility](http://127.0.0.1:8000), chọn **FPT** và đối chiếu biến động dự báo khoảng **1,163%** với thực tế. Tab **Giám sát** có 6.360 dự báo trên 212 phiên kiểm thử. Dừng máy chủ bằng `Ctrl+C`.

[Thiết lập Windows, macOS và Linux](docs/research.md#mở-bản-phát-lại) · [Hướng dẫn bốn tab](docs/dashboard.md) · [Kiểm tra và xuất ZIP](data/preperiod/release/README.md#kiểm-tra-và-xuất-gói)

Ba tab ngoài Tổng quan cần kết nối mạng để tải Plotly. Bản phát lại minh họa mô hình Preperiod-2025.1. Kết quả nghiên cứu cuối bên dưới dùng thiết kế thí nghiệm riêng.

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
