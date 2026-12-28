# VieVolatility · PhoBERT Final · Train

## Chạy trên Kaggle

1. Tạo một Dataset Private từ `VieVolatility-PhoBERT-Final-Dataset.zip`. Giữ nguyên các tên tệp bên trong. Có thể đổi tên Dataset.
2. Import `Train-PhoBERT-Final.ipynb`, gắn duy nhất Dataset trên. Chọn GPU T4 ×2 hoặc một GPU CUDA từ 14 GiB, bật Internet để lấy thư viện và backbone. Chọn Run All hoặc Save & Run All.
3. Tải `VieVolatility-PhoBERT-Final-Results.zip`. Kiểm tra selection.json, validation.csv, comparison.csv, test_by_seed.csv, test_metrics.json, history.csv và best.pt của từng lần chạy. Chỉ dùng best.pt cùng backbone, thứ tự nhãn, cách tạo cửa sổ và ngưỡng đã lưu. Đây là thí nghiệm NLP. Không cập nhật Dashboard hoặc ST-GAT.

## Đọc Dataset

- train.csv có 9.195 dòng gốc. Với từng khía cạnh, chỉ dùng ô có mask_ tương ứng bằng 1. Dòng không có ô đạt bị bỏ khi train. Ô mask bằng 0 có thể giữ dự đoán gốc để truy vết. Không đưa các cột nhãn, mask, điểm hoặc con trỏ bằng chứng vào đầu vào mô hình.
- validation.csv gồm 250 bài. test.csv gồm 850 bài. Hai tập giữ nguyên nhãn Qwen. legacy/ chứa hai tập đối chứng nhãn tiêu đề cũ, mỗi tập 121 bài. Reserve và supplement chỉ để tham khảo. Không có nhãn được người chấm độc lập xác nhận.
- Bốn tệp tra cứu chính là evidence.parquet, passages.parquet, audit/decisions.csv và train_balance.csv. Ghép theo id và pointer, dùng support_pointers để kiểm tra nhiều đoạn. Bằng chứng có thể đến từ tiêu đề, bài viết, PDF hoặc OCR. Chỉ sử dụng các đoạn đã được chọn trong phạm vi cửa sổ. 773 trang chưa xác minh vẫn bị cách ly.
- Với nhãn đã sửa, điểm mô hình cũ ở teacher_score trong audit/decisions.csv. Không sử dụng điểm đó làm xác suất đúng cho nhãn mới. Xem phiên bản trước và sau lọc tại audit/balance_before_after.csv. Những trường hợp xem xét riêng có lý do ở audit/individual_reviews.csv. audit/corporate_actions_excluded.csv liệt kê tất cả ô bị loại của khía cạnh này.
- Absent là không đề cập trong phần được xét. 0 là có đề cập nhưng trung tính. Hai mức âm và hai mức dương phản ánh sắc thái của tin. Uncertain là trạng thái bỏ qua. Chỉ một phần các nhãn có trích dẫn đạt điều kiện Train.

## Quy tắc rà soát

Chỉ sửa tập Train. So khớp từng phần nhãn với mã bài, mã cổ phiếu, các đoạn đã duyệt, con trỏ, trang và vị trí. Loại ô thiếu nguồn tin cậy, nghi trùng hoặc tiêu đề có mã khác cần xác minh. Bài có PDF thiếu trang vẫn có thể cung cấp bằng chứng khẳng định qua đoạn gốc khác. Không suy ra Absent từ PDF thiếu hoặc tài liệu bị cắt.

Với CORPORATE_ACTIONS, thông báo quy trình về cổ tức, phát hành, ESOP và quyền cổ đông không mặc định có lợi. Dùng quy tắc chỉ cho thông báo đúng mã hoặc giao dịch thứ cấp đủ đoạn không có dấu hiệu hành động của doanh nghiệp. Các trường hợp định hướng được xét riêng theo trích dẫn. Loại khỏi Train các dự đoán chưa xác nhận được chủ thể, hướng hoặc mức độ. Đếm Uncertain và tổng số ô bị loại riêng. Tỷ lệ Uncertain không đo độ chính xác.

MACRO_POLICY +2 có bằng chứng về ưu đãi đã thực hiện và kết quả vượt trội của HAX. Tin khác cùng sự kiện bị loại khỏi ô đó. Nhãn phản ánh cách bài viết giải thích kết quả, chưa chứng minh quan hệ nhân quả. Một số nhóm chỉ có một mẫu. Xem low_support trong quality.json. Chưa đủ để kết luận khả năng khái quát cho các nhóm này.

## So sánh

- Ba cấu hình title_weighted, context_uniform và context_weighted, mỗi cấu hình chạy 3 seed 42, 123, 2026. Mỗi lượt dùng 5 epoch, cùng tập bài và mask. Chỉ tinh chỉnh 2 lớp cuối và đầu phân loại. Hai GPU chia nhau các lượt độc lập. Không có bước chạy lại E5, Qwen hoặc OCR.
- Mỗi bài dùng tối đa ba cửa sổ 224 token gồm tiêu đề, tiêu đề kèm nội dung và tiêu đề kèm tài liệu. Chia ngân sách giữa các đoạn, không chọn đoạn theo câu trả lời Qwen. Có thể mất thông tin khi cắt. Lấy trung bình logits của các cửa sổ có mặt trước khi tính loss.
- Tính trọng số nhận diện và sắc thái riêng theo khía cạnh từ Train sau lọc bằng căn bậc hai của N/(K × n), giới hạn từ 0,5 đến 4. K là số lớp có mẫu trong tác vụ đó. Không nhân bản bài hiếm. context_uniform dùng trọng số bằng nhau cho ô hợp lệ. Không cân bằng Validation hoặc Test.
- Chọn epoch, ngưỡng và cấu hình qua macro-F1 trên 121 bài Validation cũ trước khi chấm Test. legacy_title_reference đo đối chiếu tiêu đề cũ. teacher_ đo đồng thuận với AI theo từng nhóm. teacher_paired_ chỉ gồm bài đủ ba nguồn. macro chỉ lấy các mức cảm xúc xuất hiện trong nhãn tham chiếu, macro_fixed tính đủ năm mức. Cả hai đều bỏ Absent khỏi trung bình nhưng tính lỗi bỏ sót và dự đoán thừa. Dùng kết quả để nghiên cứu, chưa coi đây là phép đo độc lập hiệu quả đầu tư.
