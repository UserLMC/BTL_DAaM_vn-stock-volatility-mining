# VieVolatility · Đối chiếu giá trước mô phỏng F

Đối chiếu 35 mã, 492 ngày từ VNDIRECT với giá của dự án và DNSE. Nguồn, thời điểm và mã băm trong [sources.json](sources.json). Hai rổ có 25 mã chung. Không cộng số ô của hai rổ để tính số quan sát độc lập.

| Rổ | Năm | Số ô | Cùng có giá dùng được | Không khớp ở VNDIRECT | Nến VNDIRECT sai |
|---|---:|---:|---:|---:|---:|
| Preperiod | 2025 | 6.360 | 6.358 | 1 | 1 |
| Study | 2025 | 6.360 | 6.359 | 0 | 1 |
| Preperiod | 2026 | 6.990 | 6.983 | 7 | 0 |
| Study | 2026 | 6.990 | 6.986 | 4 | 0 |

Tất cả ô thiếu giá E năm 2026 đều có khối lượng khớp bằng 0 ở VNDIRECT. MBS, SHS, PLC không có khớp 24–25/12. ITD không có khớp 25/05 và 27–28/10. Năm 2025, ELC và NLG ngày 16/10 có giá đóng cửa điều chỉnh cao hơn đỉnh điều chỉnh ở VNDIRECT. ITD ngày 21/11 có khối lượng bằng 0 ở nguồn đối chiếu. Trong kịch bản VNDIRECT, các vị thế đó bị khóa thay vì mua bán trên một mức giá giả định.

| Mã | Giá E từ mở cửa 19/01 đến đóng cửa 25/12/2026 | VNDIRECT điều chỉnh | Khoảng cách lớn nhất giữa lợi suất đóng cửa hai nguồn |
|---|---:|---:|---:|
| PNJ | −83,2173% | −83,2182% | 1,05 bps |
| FPT | −50,5668% | −50,5678% | 2,98 bps |
| VGI | −47,5542% | −47,5507% | 1,08 bps |

Không có chênh lệch trên 50 bps về lợi suất đóng cửa năm 2026 trên các cặp phiên đủ giá. Vẫn có chênh lệch trong phiên trên 50 bps ở MBS 08/06, SHS 14/09. Không suy diễn rằng luôn khớp được đúng giá mở cửa. Hai nguồn cùng ghi nhận mức giảm rất lớn của PNJ sau điều chỉnh. Hệ số giá điều chỉnh/giá thô thay đổi khoảng 49,91% ngày 23/04, trùng ngày ghi trong tin về cổ phiếu thưởng 2:1. Đối chiếu tiêu đề giúp định vị sự kiện. Việc xác minh độc lập từng khoản quyền, thuế và dòng tiền thực nhận vẫn cần chứng từ.

[Bảng từng mã](price_audit.csv) · [Phiên gắn cờ](price_flags.csv) · [Hệ số điều chỉnh](factor_changes.csv) · [Tin liên quan](action_evidence.csv) · [Hướng dẫn Kaggle](../../kaggle/risk/README.md)

Xem tiếp [kết quả mô phỏng, kiểm định F1–F4 và đề xuất Giai đoạn G](results/README.md).
