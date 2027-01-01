# Module Đồ thị Lan truyền Liên ngành & Đặc trưng Thị trường (`src/spillover_graph/`)

Thư mục này chứa quy trình trích xuất đặc trưng kỹ thuật thị trường, xây dựng đồ thị tĩnh theo phân ngành ICB, ước lượng đồ thị lan truyền biến động động **Diebold–Yilmaz (2012)** trên cửa sổ trượt, cắt tỉa nhiễu liên ngành (**Top-$k$ / Thresholding**), pha trộn đồ thị tĩnh – động và phân tích chỉ số trung tâm mạng lưới (**Degree Centrality & PageRank**).

---

## 1. Cấu trúc tệp mã nguồn

| Tệp | Giai đoạn | Chức năng chính | Đầu ra |
| :--- | :---: | :--- | :--- |
| `build_market_features.py` | Xây dựng | Tính 5 đặc trưng trễ ($\le t-1$): `vol_lag1`, `vol_ma5`, `vol_ma22`, `abnormal_volume`, `rsi_14`; chuẩn hóa Z-score trên Train. | `data/tensors/market_tensors.pt` |
| `build_spillover_graph.py` | Xây dựng | Xây dựng đồ thị tĩnh $A_{\text{static}}$ (cùng ngành ICB) và đồ thị lan truyền động $A_t$ từ VAR(1) – Generalized FEVD ($W=60, H=5$) kết hợp tương quan trượt cấp cổ phiếu. | `data/tensors/graph_adj_tensors.pt` |
| `visualize_spillover.py` | Xây dựng | Tính chuỗi *Total Spillover Index (TSI)*, bảng tổng hợp *To / From / Net Spillover* và vẽ 3 biểu đồ mạng lưới liên ngành. | `data/processed/sector_spillover_summary.csv`, `reports/figures/eda_spillover_*.png` |
| `graph_refinement.py` | Tối ưu | Cài đặt hàm cắt tỉa cạnh `threshold_sparsify`, `topk_sparsify` (kèm cộng Self-loop $+I$ & chuẩn hóa hàng) và pha trộn $A_t^{\text{final}} = \gamma A_{\text{static}} + (1-\gamma)A_t^{\text{spillover}}$. | Module hàm dùng chung & kiểm thử tự động |
| `grid_search_and_centrality.py` | Tối ưu | Dùng [walk_forward.py](walk_forward.py) chọn W, k, H và γ qua hai vòng bằng ST-GAT, xuất tensor đã chọn và thống kê Degree Centrality & PageRank. | `data/tensors/graph_adj_tensors_v2.pt`, `data/processed/graph_grid_search.csv`, `graph_walk_forward.csv`, `sector_centrality.csv`, `stock_centrality.csv`, `reports/figures/grid_search_heatmap.png`, `centrality_and_optimal_graph.png` |

> **Portfolio Backtesting** Script đánh giá hiệu quả quản trị danh mục đầu tư theo chiến lược *Volatility Timing / Minimum Variance Portfolio* ($w_{i,t} \propto \hat{\sigma}_{i,t}^{-2}$) được đặt tại `src/evaluation/portfolio_backtest.py`.

---

## 2. Quy ước Toán học & Chống rò rỉ dữ liệu tương lai (Anti-Look-Ahead)

1. **Đặc trưng nút $X_t \in \mathbb{R}^{30 \times 5}$:** Toàn bộ 5 đặc trưng tại chỉ số ngày mục tiêu $t$ được dịch trễ `shift(1)`, đảm bảo chỉ sử dụng thông tin giá/khối lượng đã đóng cửa đến hết phiên $t-1$.
2. **Đồ thị lan truyền động $A_t^{\text{spillover}} \in \mathbb{R}^{30 \times 30}$:** Tại phiên mục tiêu $t$, mô hình VAR(1) có điều chuẩn Ridge nhẹ ($\lambda = 10^{-6}$, kiểm soát bán kính phổ $\rho(B) < 0.99$) và ma trận tương quan trượt chỉ ước lượng trên cửa sổ lịch sử $[t-W, t-1]$.
3. **Quy ước chiều cạnh có hướng:** Phần tử $A_{t, ij}$ biểu diễn cường độ truyền thông điệp rủi ro **từ cổ phiếu/ngành $j$ sang cổ phiếu/ngành $i$** ($j \to i$). Mọi ma trận kề xuất ra đều thỏa mãn:
   $$A_{t, ij} \ge 0, \quad A_{t, ii} > 0 \text{ (Self-loop)}, \quad \sum_{j=1}^{30} A_{t, ij} = 1, \quad \text{NaN/Inf} = 0.$$
4. **Phân ngành.** Cạnh tĩnh dựa vào `icb_codes` cấp 2 từ [Vietcap](../../data/reference/icb.csv). Chuỗi VAR, phân tích tin và thống kê ngành dùng sáu nhóm khảo sát trong `sectors`. Hai cách phân nhóm có mục đích riêng.
5. **Chọn cấu hình.** Xem [lưới khảo sát](../../data/processed/graph_grid_search.csv) và [lưới trước kỳ](../../data/preperiod/processed/graph_grid_search.csv). Sàng lọc 17 cấu hình trên hai đoạn Validation với seed 42. Chạy thêm hai seed cho ba cấu hình đầu và xếp hạng theo QLIKE trung bình sáu lượt. Mỗi rổ cần 46 lượt. Lưới gồm W = 30 hoặc 60, k = 3 hoặc 5, H = 1 hoặc 5, γ = 0, 0,5 hoặc 1. ICB thuần chỉ xuất hiện một lần. Xem [mốc thời gian và cách tính điểm](../../reports/evaluation_protocol.md#chọn-đồ-thị-hai-vòng).
6. **Đầu ra.** Tensor gốc giữ mốc tham chiếu W = 60, H = 5. Tensor v2, thống kê ngành, biểu đồ và mô hình dự báo dùng cấu hình đã chọn. Mọi tensor dùng cùng trục ngày.

## 3. Tái lập

Từ thư mục gốc, chạy `python -m src.pipeline`. Xem [hướng dẫn nguồn và xử lý giá](../../README.md) cùng [quy ước chia tập](../../reports/evaluation_protocol.md). Để chạy riêng phần kiểm tra, dùng `python -m unittest discover -s tests -v`.

### Đầu vào backtest

Backtest giả định cập nhật tỷ trọng ở giá mở cửa, bắt đầu từ tiền mặt và tính NAV theo giá đóng cửa.
Biến động qua đêm thuộc về tỷ trọng cũ. Sharpe sau phí giả định 10 điểm cơ bản mỗi chiều, gồm lần mua đầu,
chưa tính thanh lý cuối kỳ. Cài `arch==7.2.0` để dùng cùng GARCH với các mô hình giá.

`ST-GAT (Price + Graph)` chỉ dùng giá và đồ thị. Để kiểm tra mô hình đầy đủ với [dự báo đa phương thức](../../reports/preperiod/multimodal_predictions.csv),
truyền `--custom-preds` và `--custom-name`. CSV cần đúng 6.360 cặp `trading_date,ticker` của Test theo rổ `data/preperiod/processed/selected_30_tickers.csv`
và cột `pred_vol` hữu hạn, không âm, ở đơn vị biến động ngày.
