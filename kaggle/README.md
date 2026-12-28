# VieVolatility · Notebook và đầu vào

[Quy trình tái lập](../docs/reproduction.md) · [Kết quả cuối](../reports/final/README.md)

## Chọn điểm bắt đầu

- **Chỉ cần kiểm tra kết quả công bố** — chạy `python3 scripts/verify_research.py` từ gốc repo.
- **Đã có Notebook riêng tư cuối** — import `dist/VieVolatility-Final-Study.ipynb` vào Kaggle Private, chọn Accelerator None, Internet Off và Save & Run All. Dữ liệu đã được nhúng. Mở `conclusions.md` trong ZIP kết quả.
- **Cần tái tạo một thí nghiệm** — chọn dòng tương ứng bên dưới. Giữ nguyên tên và cấu trúc tệp bên trong Dataset. Các ZIP, checkpoint và Notebook đã nhúng dữ liệu chỉ lưu riêng tư.

## Năm Notebook mã nguồn

Trong bảng, tên ZIP đều có tiền tố `VieVolatility-`. Các bước dùng mô hình chạy trên GPU Kaggle và cần Internet để tải đúng phiên bản thư viện hoặc trọng số. Không cần chạy lại các bước đã có đầu ra đúng phiên bản.

| Mục tiêu | Notebook | Đầu vào riêng tư | Đầu ra chính |
|---|---|---|---|
| Tìm đoạn và gán nhãn có dẫn chứng | [Label-Context-Evidence](Label-Context-Evidence.ipynb) | Context-Inputs.zip | Context-Labels.zip khi hoàn tất, Context-Resume.zip để chạy tiếp |
| Tiếp tục từ các đoạn E5 đã lưu | [PhoBERT-Final](PhoBERT-Final.ipynb) | PhoBERT-Final-Inputs.zip | Final-Resume.zip chứa nhãn Qwen, giữ `TRAIN=False` |
| So sánh ba cấu hình PhoBERT, mỗi cấu hình ba seed | [Train-PhoBERT-Final](Train-PhoBERT-Final.ipynb) | PhoBERT-Final-Dataset.zip đã rà soát | PhoBERT-Final-Results.zip |
| Suy luận và so sánh sáu cấu hình ST-GAT chính | [Train-ST-GAT-Final](Train-ST-GAT-Final.ipynb) | ST-GAT-Final-Inputs.zip | ST-GAT-Final-Results.zip và ST-GAT-Final-Resume.zip |
| Kiểm chứng chuyển nhánh theo tin mới | [Evaluate-Event-Gated-Ensemble](Evaluate-Event-Gated-Ensemble.ipynb) | Event-Gated-Inputs.zip | Event-Gated-Results.zip |

Hai Notebook đầu là các điểm vào của quy trình gán nhãn. Thực nghiệm đã dùng 173 phần đoạn trong Context-Resume, sau đó hoàn tất qua PhoBERT-Final. Bản dùng cho chín lượt train do `phobert_final/package_reviewed.py` đóng gói sau rà soát. Không lấy thẳng Dataset sơ bộ từ bước gán nhãn để thay thế.

[Quy tắc bằng chứng](context_labels/README.md) · [Chất lượng nhãn](../reports/phobert_final/README.md) · [Train PhoBERT](phobert_final/TRAIN.md) · [ST-GAT](stgat_final/README.md) · [Kiểm chứng 2026](event_gated/README.md)

## Ba Notebook chứa dữ liệu riêng

| Mục tiêu | Bộ đóng gói | Tệp tạo trong dist | Kết quả Kaggle |
|---|---|---|---|
| So sánh tám chiến lược | [portfolio](portfolio/README.md) | VieVolatility-Portfolio-Backtest.ipynb | VieVolatility-Portfolio-Results.zip |
| Đối chiếu giá, rủi ro và tiền mặt | [risk](risk/README.md) | VieVolatility-Risk-Portfolio.ipynb | VieVolatility-Risk-Results.zip |
| Kết luận hai câu hỏi | [final](final/README.md) | VieVolatility-Final-Study.ipynb | VieVolatility-Final-Results.zip |

Cả ba chạy hồi cứu trên Kaggle với Accelerator None, Internet Off. Mỗi bộ đóng gói giới hạn Notebook ở 950.000 byte. Thư mục [shared](shared/) chứa mã dùng chung để tạo các Notebook GPU. Chạy các trình tạo từ gốc repo bằng đường dẫn tệp để chúng tìm đúng mô-đun cùng thư mục.
