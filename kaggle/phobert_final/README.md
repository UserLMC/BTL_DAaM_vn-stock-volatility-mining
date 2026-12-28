# VieVolatility · PhoBERT Final

Gắn riêng VieVolatility-PhoBERT-Final-Inputs.zip vào [PhoBERT-Final.ipynb](../PhoBERT-Final.ipynb) trên Kaggle. Nếu còn thiếu nhãn, dùng Internet On, GPU T4 ×2 hoặc một GPU CUDA tối thiểu 14 GiB. Run All. Không cần gắn tệp Context-Resume cũ. Phần chọn đoạn E5 đã hoàn tất. Gói đầu vào chứa các đoạn đã kiểm tra và nhãn đối chứng, chưa có nhãn Qwen.

## Chạy và lưu tiến độ

**Fix03** mặc định chỉ xuất Dataset và Resume. Nếu Fix02 đã báo lưu nhưng phiên tương tác vẫn đang mở, hãy kiểm tra `/kaggle/working` trước khi thoát. Gắn Resume từ Fix02 cùng Inputs để tiếp tục. Khi đủ 173 phần nhãn, chọn Accelerator None để chỉ kiểm tra và đóng gói lại. Khi có cảnh báo, Notebook vẫn cho tải hai ZIP và bỏ qua train cùng test. Xem `empty_train_groups` và `uncertain_train_by_aspect` trong quality.json.

**Fix02** sửa lỗi thiếu hàm `chunks` khi tạo mẫu thử HPG. Nếu bản trước dừng ở 0/173, chỉ cần thay Notebook và giữ nguyên Inputs. Trước khi tải Qwen, chương trình kiểm tra mẫu HPG, 173 phần E5, mã bài, mã cổ phiếu, dữ liệu đối chứng và các nhãn đã lưu. Dòng `Fix03 OK` xác nhận bước này. Dòng `judge ... labels-0000.json.gz` hoặc `labels-0001.json.gz` xuất hiện khi đã ghi được phần nhãn đầu tiên. Hai GPU có thể hoàn thành khác thứ tự.

Chế độ tùy chọn TRAIN=True chạy Qwen, kiểm tra, xuất Dataset, sau đó train nếu kiểm tra đạt. Đặt TRAIN=False để chỉ xuất Dataset. Mỗi GPU xử lý các phần khác nhau. Gói VieVolatility-Final-Resume.zip trong /kaggle/working lưu các cụm Qwen hoàn thành khoảng mỗi 90 giây và cuối pha. Tải gói này trước khi đóng phiên nếu cần chuyển phiên. Gắn lại cùng gói Inputs để tiếp tục, không cần tải lại đoạn E5. Resume chỉ lưu nhãn đã xong, không khôi phục optimizer giữa epoch PhoBERT. Chưa có Dataset.zip nghĩa là chưa hoàn tất bước nhãn và kiểm tra.

## Ý nghĩa dữ liệu

- 16.558 mẫu, 8 khía cạnh. Gồm 9.195 Train, 250 Validation, 850 Test, 6.235 Reserve và 28 Supplement. Chỉ Train được dùng để tối ưu trọng số.
- Đầu vào có 192.234 đoạn đã đối chiếu ký tự và vị trí với kho gốc. Đây là đoạn ứng viên, không phải 192.234 nhãn. Các đoạn nằm ngoài cửa sổ của Qwen không được chấm. 773 trang OCR chờ xác minh vẫn cách ly.
- Dataset xuất dưới tên VieVolatility-PhoBERT-Final-Dataset.zip. train.csv, validation.csv, test.csv, reserve.csv và supplement.csv nối với passages.parquet qua id. Đọc label dạng chuỗi. 0 là trung tính, Absent là không đề cập trong phần đã xem. Uncertain không phải lớp thứ bảy. Mỗi quyết định nằm trong evidence.parquet. Dùng id, aspect, pointer để tra đoạn, số trang và URL. Label_score trong quy trình này được lưu ở cột score, chưa hiệu chỉnh thành độ chính xác.
- Chương trình đối chiếu từng đoạn Qwen sử dụng với bản đã kiểm tra và đánh dấu nhãn thiếu bằng chứng, điểm chọn thấp, OCR yếu, nhãn cực đoan thiếu căn cứ, nguồn thiếu và nghi trùng. Không ép nhãn cũ làm đáp án. Xem quality.json, changes.csv, train_review_sample.csv và blind_review.csv. Không coi tự động khớp trích dẫn là xác nhận đúng ngữ nghĩa. Dùng bộ Full-Text-Recovered để duyệt độc lập.
- mask_ theo khía cạnh bằng 0 loại ô khỏi cả hai hàm mất mát. Loại Absent nếu đã cắt đoạn hoặc PDF thiếu. Nhãn có đề cập được phép dùng bằng chứng rõ trên phần tài liệu khả dụng. Các ngưỡng là quy ước lọc thử nghiệm, chưa được xác nhận bởi người chấm. Bỏ qua train và test nếu số bài dùng được dưới 1.000, có khía cạnh dưới 5 mẫu hiện diện hoặc vắng, trên 35% Uncertain, hoặc thiếu hoàn toàn một trong các mức −1, 0, +1.
- train_balance.csv chứa số lượng trước/sau lọc của đủ 48 ô. Tính riêng trọng số nhận diện và cảm xúc cho từng khía cạnh trên Train bằng căn bậc hai của N/(K × n), K là số lớp có mẫu, giới hạn 0,5 đến 4. Ô trống có trọng số 0. Không tự tạo mẫu và không cân bằng Validation hoặc Test.

## Thí nghiệm

PhoBERT giữ nguyên backbone và revision trước. Đóng băng 10 lớp đầu, tinh chỉnh 2 lớp cuối và đầu phân loại. Dùng title_weighted, context_uniform và context_weighted với 3 seed 42, 123, 2026. Cùng nhãn, cùng mask. Mỗi bài có tối đa ba cửa sổ 224 token gồm tiêu đề, tiêu đề kèm nội dung và tiêu đề kèm tài liệu. Phân bổ token giữa các đoạn mà không nhìn nhãn hoặc đoạn Qwen đã chọn làm bằng chứng. Có thể mất thông tin do giới hạn token. Trung bình logits các cửa sổ khả dụng trước khi tính loss, mỗi bài chỉ có một bộ mục tiêu.

VieVolatility-PhoBERT-Final-Results.zip chứa selection.json, validation.csv, comparison.csv, test_by_seed.csv, test_metrics.json và thư mục từng lần chạy. Chọn epoch, ngưỡng và cấu hình qua 121 mẫu Validation cũ, trước khi dự đoán Test. Nhãn đối chứng lịch sử chỉ dựa trên tiêu đề, chưa được kiểm chứng độc lập. legacy_title_reference đo đối chiếu 121 Test cũ. teacher_ đo đồng thuận với chính nguồn nhãn AI, không chứng minh độ chính xác thực. teacher_paired_ chỉ gồm những ID có đủ cả ba nguồn. macro bỏ Absent và lớp không xuất hiện trong tập tham chiếu. macro_fixed giữ cố định năm mức, tính 0 nếu lớp không xuất hiện. Không cập nhật ST-GAT, Dashboard hay tự triển khai checkpoint.

Mã tái tạo từ thư mục gốc gồm kaggle/phobert_final/audit_pack.py và build.py. Tệp Resume gốc chỉ có passages. Lỗi vị trí 560/556 được sửa trong kaggle/context_labels/label.py và notebook mới.
