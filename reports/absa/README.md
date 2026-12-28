# Cảm xúc tài chính theo khía cạnh

> Đối chứng 4 khía cạnh cho bản phát lại 2025. Xem [PhoBERT Final với 8 khía cạnh](../phobert_final/results/README.md) cho nghiên cứu cuối.

## Dữ liệu

Nguồn bổ sung là [lịch sử tin theo mã trên CafeF](https://cafef.vn/du-lieu/Ajax/Events_RelatedNews_New.aspx?symbol=HAX&floorID=0&configID=0&PageIndex=1&PageSize=50&Type=2). Lưu 2.130 dòng gốc trong `data/preperiod/raw/news_supplement.parquet`. Sau chuẩn hóa, lọc tiêu đề ngắn, loại trùng theo mã–URL và mã–tiêu đề, còn 2.015 tin bổ sung.

| Mã | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | Tổng |
|---|---:|---:|---:|---:|---:|---:|---:|
| HAX | 45 | 79 | 62 | 84 | 60 | 77 | 407 |
| HT1 | 32 | 36 | 38 | 53 | 39 | 50 | 248 |
| ITD | 32 | 45 | 31 | 59 | 34 | 46 | 247 |
| MBS | 52 | 91 | 86 | 49 | 66 | 94 | 438 |
| NLG | 96 | 129 | 110 | 83 | 121 | 136 | 675 |

Study có 14.515 tin. Preperiod có 14.589 tin sau khi ghép và loại trùng trên toàn rổ. Nguồn cung cấp tiêu đề, trường sapo để trống. Có 734 tin bổ sung ghi giờ 00:00, độ chính xác trong ngày của các bản ghi này chưa được xác nhận. Giữ thời điểm nguồn, căn phiên theo mốc 14h45 và chỉ đưa vào mô hình dự báo từ phiên kế tiếp. Số tin đầu vào tensor nhỏ hơn tổng số tin do cắt cửa sổ lịch sử và dịch trễ.

## Nhãn và cách đánh giá

Mỗi tiêu đề có bốn nhãn độc lập. Gán `absent` khi khía cạnh vắng mặt, `neutral` khi tiêu đề chỉ thông báo hoặc chưa rõ chiều tác động, `positive` khi có tín hiệu thuận lợi, `negative` khi có tín hiệu bất lợi. Chấm theo thông tin đã công bố, không dùng giá sau ngày đăng.

| Khía cạnh | Phạm vi |
|---|---|
| EARNINGS | Lợi nhuận, doanh thu, cổ tức và kết quả kinh doanh |
| MACRO_POLICY | Thuế, lãi suất, chính sách, tín dụng, trái phiếu |
| CORP_GOV | Nhân sự, quyền sở hữu, quyết định quản trị, phát hành cổ phần và vi phạm |
| MARKET_SECTOR | Diễn biến cổ phiếu, dòng tiền, hoạt động ngành và thị phần |

Ví dụ “Lợi nhuận tăng mạnh nhưng chủ tịch bị khởi tố” được gán EARNINGS tích cực và CORP_GOV tiêu cực. Hai khía cạnh còn lại vắng mặt.

Gộp hai rổ, giữ lần xuất hiện đầu của mỗi văn bản đã tách từ. Tập huấn luyện 2020–2023 gồm 9.195 tiêu đề gán nhãn yếu theo từ khóa và cực tính từng mệnh đề trong [labels.py](../../src/sentiment_absa/labels.py). Các nhãn được lưu trong `data/absa/weak_train.parquet`.

[Bộ đối chiếu](../../data/absa/review.csv) gồm 80 tiêu đề Validation từ 01/01 đến 24/04/2024 và 80 tiêu đề Test từ 03/03 đến 31/12/2025. Mỗi tập chọn 14 tiêu đề theo mỗi nhóm từ khóa, 8 tiêu đề ngẫu nhiên và 16 tiêu đề giàu tín hiệu tăng, giảm hoặc bất lợi. AI đọc và gán nhãn riêng cho bốn khía cạnh trước khi huấn luyện. Mẫu nhỏ, chọn có chủ đích và chưa được chuyên gia thẩm định, nên điểm số chỉ dùng cho đánh giá sơ bộ.

Khởi tạo từ [PhoBERT tiếng Việt của wonrax](https://huggingface.co/wonrax/phobert-base-vietnamese-sentiment/tree/9076a5896971b5d551588fe8a51c722c89731d36). Giữ cố định các khối attention, tinh chỉnh hệ số và độ lệch của LayerNorm cuối cùng cùng bộ phân loại bốn khía cạnh. Lấy trung bình theo token thực, giới hạn 128 token. Phép biến đổi affine cuối được thực hiện sau trung bình vì hai phép toán này giao hoán. Thống kê chuẩn hóa chỉ lấy trên Train. Dùng AdamW, seed 42, batch 128, chọn epoch có Macro-F1 Validation cao nhất trong 30 epoch.

Mỗi khía cạnh dự báo bốn lớp. Điểm đưa vào tensor là xác suất tích cực trừ xác suất tiêu cực, đặt 0 khi dự báo trung lập hoặc vắng mặt. Tổng hợp trung bình từng khía cạnh theo ngày–mã rồi dùng cùng quy tắc suy giảm và tín hiệu ngành của Radar. Xem [quy ước tensor](../evaluation_protocol.md#dữ-liệu-cảm-xúc).

Macro-F1 tính trung bình F1 của ba lớp có khía cạnh. Dự báo sai giữa `absent` và một trong ba lớp này vẫn tạo lỗi. Dòng ALL gộp 320 cặp tiêu đề–khía cạnh cho mỗi tập. Đối chứng từ khóa v1 chọn một khía cạnh chính. Xem [điểm](metrics.csv), [ma trận nhầm lẫn, hàng là nhãn tham chiếu](confusion.csv) và [dự báo theo URL](predictions.csv).

## Kết quả trên bộ đối chiếu

Checkpoint được chọn tại epoch 3. Mỗi dòng chấm cùng 80 tiêu đề của tập tương ứng.

| Mô hình | Tập | Precision macro | Recall macro | F1 macro |
|---|---|---:|---:|---:|
| Từ khóa | Validation | 0,7502 | 0,4845 | 0,5773 |
| PhoBERT | Validation | 0,6825 | 0,6645 | 0,6660 |
| Từ khóa | Test | 0,7006 | 0,4343 | 0,5296 |
| PhoBERT | Test | 0,6978 | 0,7271 | 0,7083 |

PhoBERT tăng 0,1787 điểm F1 trên Test, chủ yếu nhờ tìm được thêm các khía cạnh thực sự xuất hiện. Precision thấp hơn 0,0027. F1 theo khía cạnh lần lượt là EARNINGS 0,9153, MACRO_POLICY 0,4986, CORP_GOV 0,5837 và MARKET_SECTOR 0,2183. Cần ưu tiên rà lại nhãn thị trường và ngành. Khi một lớp thiếu mẫu, F1 của lớp đó được tính bằng 0. Dòng ALL tính từ toàn bộ các cặp gộp nên khác trung bình của bốn dòng khía cạnh.

Các tensor dùng một checkpoint chung. Phần lịch sử trước 25/04/2024 là dữ liệu nội mẫu của bước xây dựng NLP. Chỉ dùng các kỳ sau mốc chọn checkpoint để đánh giá ngoài mẫu dự báo biến động. Hiệu quả trên QLIKE cần đo riêng ở giai đoạn mô hình đa phương thức.

## Chạy lại trên Python 3.11

Từ thư mục gốc, cài thêm thư viện trong môi trường của dự án. Lần đầu chạy encoder cần mạng để tải đúng phiên bản trọng số. Thư mục backbone và cache được loại khỏi Git. Chạy riêng hai dòng đầu nếu chỉ cần mở Radar với checkpoint đã lưu.

```bash
python -m pip install -r requirements/absa.txt
python -c 'from src.sentiment_absa.encoder import download; download()'
python -m src.data_collection.preperiod_news
python -m src.sentiment_absa.train
python -m src.sentiment_absa.export
python -m src.evaluation.sentiment_contract --require-full-coverage
```

Lệnh xử lý tin mặc định dùng snapshot. Thêm `--fetch` chỉ khi cần tải lại CafeF và đối chiếu thay đổi nguồn. Khi muốn tạo cache đặc trưng riêng, chạy `python -m src.sentiment_absa.encoder`. Xuất tensor tạo thêm bảng điểm cục bộ để tăng tốc lần khởi tạo Radar. Dùng `RADAR_SENTIMENT=phobert` để yêu cầu suy luận PhoBERT khi chạy Radar. Kho Live được tạo từ trước có thể thiếu lịch sử của năm mã, nên dùng `RADAR_LIVE_DIR` mới khi kiểm tra snapshot này.
