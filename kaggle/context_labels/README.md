# VieVolatility · Nhãn AI theo ngữ cảnh

## Chạy một notebook

Tạo Dataset Private với dist/VieVolatility-Context-Inputs.zip. Import [Label-Context-Evidence.ipynb](../Label-Context-Evidence.ipynb). Gắn Dataset, bật Internet và T4 ×2 rồi Run All. Có thể dùng một GPU CUDA từ 14 GiB, thời gian sẽ khác. Chỉ tải trọng số công khai. Nội dung tin được xử lý trong phiên Kaggle, không gửi cho API sinh văn bản. Không cần khóa API, không train.

Chờ hai pha encoder và judge hoàn thành. Mỗi pha chia dữ liệu thành 173 phần, tối đa 96 mẫu mỗi phần. Hai GPU nhận các phần xen kẽ. Để tiếp tục sau khi chuyển phiên, tải VieVolatility-Context-Resume.zip từ /kaggle/working trước khi đóng, gắn lại cùng Dataset ban đầu và Run All. Gói này cập nhật khoảng hai phút một lần khi worker đang chạy và khi kết thúc pha. Một phiên bị hủy có thể mất file chưa lưu. Không gắn nhiều bản Resume. Tên Dataset có thể đổi. Mã phiên bản của trọng số được ghi vào context_run.json và dùng lại khi tiếp tục. Kết quả cuối là VieVolatility-Context-Labels.zip.

## Phạm vi và nguồn

- Train gốc có 9.195 bài. Validation có 250 và Test có 850, tách riêng legacy, extension, natural, challenge. Giữ nguyên ID của 1.100 bài kiểm chứng.
- Reserve có 6.235 cặp mã–URL còn lại. Một trong 16.529 URL xuất hiện với hai mã. Supplement gồm 7 đoạn trích và 21 ví dụ bổ trợ, có cả diễn giải. Không tự thêm reserve hoặc supplement vào Train.
- Tất cả 16.558 mẫu được chấm theo tám khía cạnh. Nguồn gồm tiêu đề, sapo, thân bài, văn bản PDF và OCR có sẵn. Bài thiếu nguồn được gắn cờ. Danh sách unverified_page_keys.csv tách 773 trang đang chờ kiểm chứng, có thể tra lại bằng pdf_url và page trong gói Full-Text-Recovered. Không coi nội dung chưa kiểm chứng là bằng chứng.
- Bộ 4×4 cũ vẫn giữ nguyên để đối chứng. Các nhãn cũ 8×6 chỉ dùng đối chiếu ngoài prompt. Chưa kiểm chứng con người, chưa cập nhật Dashboard hay dùng dữ liệu hồi cứu cho ST-GAT.

## AI đọc như thế nào

[Multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small) mã hóa mọi đoạn văn bản khả dụng. Từng đoạn tối đa 320 ký tự, chồng 40 ký tự khi nguồn dài. Xếp hạng theo tám truy vấn, ưu tiên giữ tiêu đề và đại diện từng loại nguồn. [Qwen3 4B Instruct 2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) đọc tối đa 14 đoạn với giới hạn 2.700 token cả prompt. Đây là đọc có chọn lọc. Những sự kiện ở đoạn ngoài cửa sổ có thể bị bỏ sót. So sánh scanned và shown để xem mức bao phủ.

Mô hình chọn nhãn và một mã đoạn cho mỗi khía cạnh. Chương trình đối chiếu chính xác trích dẫn bằng src, start và end trên văn bản nguồn đã lưu, từ vị trí start đến trước end. Với PDF có thêm pdf_url, pdf_sha256, page đánh số từ 1 và ocr_confidence khi có. Các trường này xác nhận nguồn của đoạn văn, chưa chứng minh cách hiểu của AI là đúng.

Nhãn hợp lệ gồm Absent, -2, -1, 0, 1 và 2. Absent nghĩa là không tìm thấy đề cập trong ngữ cảnh đã đọc. 0 là có đề cập nhưng trung tính. Uncertain là trạng thái từ chối chấm do thiếu căn cứ, loại khỏi loss. Không gán trích dẫn giả cho Absent hay Uncertain. label_score và evidence_score chỉ là mức ưu tiên tương đối giữa các lựa chọn giới hạn, chưa hiệu chỉnh thành xác suất đúng.

## Thứ tự kiểm tra sau khi chạy

1. summary.json, diagnostic_gpu_*.json và distribution.csv cho biết quy mô, thử nghiệm ví dụ, mức bỏ phiếu và phân phối từng lớp. Dừng trước khi train nếu thấy suy biến một nhãn hoặc một khía cạnh.
2. aspect_evidence.parquet lưu 132.464 dòng gồm cả ô vắng. selected_passages.parquet lưu các đoạn mà mô hình đọc. all_articles.parquet và từng CSV theo split lưu nhãn cùng tiêu đề và ngữ cảnh đã chọn. Không đưa cột nhãn hoặc cờ vào đầu vào PhoBERT.
3. label_changes.csv đối chiếu 9.195 bài Train và 242 bài đánh giá cũ. review_queue.parquet lưu bất đồng và cảnh báo. train_priority_review.csv là mẫu ưu tiên, không phải ước lượng độ chính xác. Mở CSV dưới dạng văn bản để giữ đúng mã và nội dung nguồn.
4. mask_ theo khía cạnh chỉ là đề xuất lọc Train. Loại trường hợp mơ hồ, cực đoan, số liệu OCR cần xem lại, nguồn trùng và Absent khi chưa đọc đủ. Không dùng các CSV với loader cũ vốn không hiểu mask và Uncertain. Kiểm tra sự kiện gần trùng và số lượng mẫu còn lại từng lớp trước khi chốt.
5. Đánh giá độc lập bằng phiếu mù và văn bản từ bộ Full-Text-Recovered. Không đưa nhãn dự đoán cho người chấm. Dùng cùng ID đối chiếu tiêu đề và toàn văn. Không dùng nhãn AI làm chuẩn báo cáo Test. Chỉ sử dụng tập Train để cân bằng dữ liệu.

Tái tạo bằng package.py rồi build.py trong thư mục kaggle/context_labels. Xem [hướng dẫn tái lập](../../docs/reproduction.md) để kiểm tra các gói đúng phiên bản. Mọi tệp dữ liệu và checkpoint để ở chế độ riêng tư.
