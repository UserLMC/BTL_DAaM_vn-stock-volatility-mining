# VieVolatility · Rà soát nhãn trước khi train PhoBERT Final

Đã khôi phục từ 173 phần nhãn Fix03 và gói Inputs đã kiểm tra. Đối chiếu 16.558 mẫu × 8 khía cạnh với mã bài, mã cổ phiếu, thứ tự trích đoạn và chỉ số bằng chứng. Đã xác nhận các trích dẫn có con trỏ khớp nguyên văn với passages.parquet. Việc này không chứng minh diễn giải của mô hình là chính xác. Không có nhãn do người chấm độc lập xác nhận.

| Chỉ số trên Train | Fix03 | Sau rà soát |
|---|---:|---:|
| Bài có ít nhất một ô đạt | 5.697 | 6.061 |
| Ô dùng để tính loss | 31.687 | 31.759 |
| Tổ hợp có mẫu | 47/48 | 48/48 |
| CORPORATE_ACTIONS chưa chắc chắn | 3.657 | 2.570 |
| CORPORATE_ACTIONS dùng được | 2.811 | 3.060 |

Không thay đổi phân chia gốc. Giữ nguyên 250 mẫu Validation và 850 mẫu Test, tách 6.235 Reserve và 28 Supplement. Tham chiếu lịch sử gồm 121 bài Validation và 121 bài Test chỉ dựa trên tiêu đề. Kết quả so với Qwen phản ánh mức đồng thuận với nguồn gán nhãn. Xem [kết quả 9 lượt huấn luyện](results/README.md) và [bảng tương tác](results/PhoBERT-Final.html).

## Điều gì xảy ra với CORPORATE_ACTIONS?

Trong 3.657 ô Uncertain, Qwen chọn sắc thái nhưng không cung cấp đoạn hỗ trợ cho 3.587 ô. 70 ô còn lại là lựa chọn không chắc chắn trực tiếp. Vì vậy tăng ngưỡng cảnh báo hoặc chấp nhận nguyên điểm Qwen đều không giải quyết được thiếu bằng chứng.

Đã sàng lọc cả 9.195 dòng Train theo quy tắc. Có 55 quyết định xét riêng trên các khía cạnh, gồm 33 cho CORPORATE_ACTIONS. Đây là rà soát bằng AI và quy tắc. Các quyết định riêng ghi mã bài, lý do và con trỏ đến đoạn gốc trong audit/individual_reviews.csv.

- Trong số các ô ban đầu chưa rõ, 1.064 ô nay có thể dùng. Gồm 653 trung tính, 400 Absent, 10 tiêu cực và 1 tích cực. Thêm 23 ô có nhãn nhưng vẫn bị loại khi lọc nguồn. Tỷ lệ Uncertain giảm từ 39,77% xuống 27,95%. Giữ nguyên ngưỡng cảnh báo 35%.
- Thông báo quyền biểu quyết, lịch chốt quyền và thủ tục phát hành thuần túy được xét trung tính. Chỉ suy ra Absent mới ở giao dịch thứ cấp đúng mã, đủ đoạn và không có dấu hiệu nghiệp vụ vốn hoặc quyền. Nếu có ESOP hoặc quyền mua phải xét lại nghiệp vụ.
- Đã loại 1.169 ô từng được dùng vì không đủ cơ sở. Ví dụ bài về DIG hủy chào bán 100 triệu cổ phiếu được sửa từ +2 xuống −2 dựa trên quyết định dừng sau nhiều lần lùi, hạ giá và kế hoạch huy động 1.500 tỷ đồng. Thông báo lặp không tính lần hai.
- Tổng cộng 6.135 ô CORPORATE_ACTIONS bị che khi train, trong đó có 2.570 Uncertain. Một ô có giá trị dự đoán trong CSV vẫn có thể bị loại. Luôn dùng mask_CORPORATE_ACTIONS.

## Nhóm thiếu và độ lệch còn lại

MACRO_POLICY +2 được bổ sung nhờ bài về HAX năm 2020. Đoạn dẫn số 2 ghi nhận ưu đãi lãi vay, mức giảm 50% lệ phí trước bạ và lợi nhuận gấp 2,5 lần. Các đoạn 5, 8 và 7 bổ sung thời điểm chính sách, doanh số bốn đại lý và kết quả quý. Đã loại một bài khác lặp lại sự kiện. Đây là sắc thái trong bài viết, không ước lượng tác động riêng của chính sách. PDF thiếu trang nên căn cứ ở đây là nội dung bài.

| Khía cạnh | Absent | −2 | −1 | 0 | +1 | +2 |
|---|---:|---:|---:|---:|---:|---:|
| EARNINGS | 2.933 | 258 | 244 | 167 | 765 | 299 |
| FINANCIAL_HEALTH | 3.087 | 82 | 159 | 486 | 48 | 38 |
| CORPORATE_ACTIONS | 1.622 | 3 | 16 | 1.410 | 8 | 1 |
| GOVERNANCE | 3.222 | 8 | 53 | 304 | 52 | 2 |
| MACRO_POLICY | 3.937 | 1 | 22 | 63 | 24 | 1 |
| INDUSTRY | 3.642 | 23 | 109 | 148 | 184 | 1 |
| MARKET_SENTIMENT | 3.370 | 109 | 56 | 39 | 312 | 86 |
| BUSINESS_OUTLOOK | 2.994 | 49 | 130 | 297 | 827 | 68 |

Trọng số được tính riêng theo khía cạnh cho hai nhiệm vụ phát hiện và phân loại sắc thái, giới hạn 0,5–4. Không sao chép mẫu. Còn 8 tổ hợp dưới 10 mẫu, trong đó 4 tổ hợp chỉ có 1 mẫu. Việc lọc chặt dự đoán định hướng làm tỷ lệ trung tính trong CORPORATE_ACTIONS tăng mạnh. Chỉ 28 ô của khía cạnh này mang hướng âm hoặc dương. Khi đọc kết quả cần so sánh có và không có trọng số, xem từng mức và số mẫu, tránh kết luận chỉ từ điểm tổng hợp. Ưu tiên đối chứng độc lập và bổ sung sự kiện khác doanh nghiệp nếu muốn khẳng định khả năng khái quát.

## Tệp liên quan

- [Hướng dẫn Kaggle](../../kaggle/phobert_final/TRAIN.md) và [Notebook train](../../kaggle/Train-PhoBERT-Final.ipynb)
- [Bảng trước và sau](balance_before_after.csv) và [thống kê chất lượng](quality.json)
- Mã tái tạo từ thư mục gốc với Python có pandas, NumPy và PyArrow. Cần sẵn dist/VieVolatility-PhoBERT-Final-Inputs.zip và bản Resume tương ứng. Build lại Notebook cùng lần đóng gói vì Notebook kiểm tra mã băm của manifest.

```bash
python3 kaggle/phobert_final/package_reviewed.py ~/Downloads/VieVolatility-Final-Resume.zip
python3 kaggle/phobert_final/build_train.py
```
