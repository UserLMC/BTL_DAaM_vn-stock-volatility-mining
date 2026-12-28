# VieVolatility · Bản đồ kết quả

**Để trích dẫn kết luận cuối, bắt đầu từ [tổng kết G](final/README.md).** Các báo cáo theo giai đoạn bên dưới giữ nguyên bối cảnh lựa chọn mô hình lúc thực hiện. Các đề xuất nghiên cứu trong báo cáo trước đã được đánh giá ở những bước sau.

| Câu hỏi cần kiểm tra | Báo cáo | Dữ liệu đối chiếu |
|---|---|---|
| Có bao nhiêu nhãn dùng được? | [Chất lượng dữ liệu](phobert_final/README.md) | [48 tổ hợp khía cạnh và trạng thái](phobert_final/balance_before_after.csv) |
| Vì sao chọn PhoBERT U? | [Chín lượt train](phobert_final/results/README.md) | [Điểm từng lượt](phobert_final/results/runs.csv) |
| Đưa tín hiệu tin vào ST-GAT như thế nào? | [Sáu cấu hình chính](stgat_final/README.md) | [Validation và Test](stgat_final/comparison.csv) |
| Khi nào nên dùng nhánh tin tức? | [Kiểm chứng hồi cứu 2026](event_gated/results/README.md) | [Năm cấu hình](event_gated/results/comparison.csv) |
| Dùng dự báo để phân bổ vốn ra sao? | [Tám chiến lược ban đầu](portfolio/README.md) | [Sau phí](portfolio/strategies.csv) |
| Dữ liệu giá và ngân sách tiền mặt có đáng tin? | [Đối chiếu giá](risk/README.md) · [Quản trị rủi ro](risk/results/README.md) | [Kịch bản F](risk/results/scenarios.csv) |
| PhoBERT đóng góp gì sau khi kiểm soát số tin và vốn? | [Kết luận G](final/README.md) | [Dự báo](final/forecast.csv) · [Danh mục](final/comparison.csv) · [Kiểm định](final/tests.csv) |

## Đọc đúng phiên bản

- **Kết quả cuối** dùng dự báo tổ hợp năm seed. Báo cáo ST-GAT giai đoạn chọn mô hình có cả điểm trung bình của từng seed. Hai cách tổng hợp có thể khác nhau. Khi trích QLIKE của P6, dùng bảng dự báo trong final.
- **P6_COST** của F dùng tỷ trọng tối thiểu phương sai. G dùng nghịch đảo phương sai với ngân sách mới. Đối chiếu VT cũ qua P6_FVT trong G.
- **Bản phát lại Preperiod-2025.1** và pipeline nền còn dùng các tệp CSV ở cấp gốc và trong preperiod. Giữ đường dẫn để khớp manifest và kiểm thử. [Giao thức nền](evaluation_protocol.md) · [Khảo sát dữ liệu](market_news_eda.ipynb) · [ABSA 4 khía cạnh](absa/README.md) · [Đa phương thức](multimodal.md) · [Ablation](ablation/README.md)

[Hướng dẫn tái lập](../docs/reproduction.md) phân biệt kiểm tra bảng công khai, kiểm toán ZIP và chạy lại trên Kaggle.
