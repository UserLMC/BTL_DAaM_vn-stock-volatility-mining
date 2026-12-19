from src.settings import PROCESSED_DIR, FIGURES_DIR, INPUT, PROJECT
import bisect
import pandas as pd
import matplotlib.pyplot as plt

def parse_published_time(val):
    """Chuyển đổi chuỗi thời gian CafeF (vd: '15/05/2024 14:30') sang datetime."""
    if pd.isna(val):
        return pd.NaT
    s = str(val).strip()
    # Thử định dạng phổ biến của CafeF: dd/mm/yyyy HH:MM
    for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y"):
        try:
            return pd.to_datetime(s, format=fmt)
        except Exception:
            continue
    return pd.to_datetime(s, dayfirst=True, errors="coerce")

def align_to_trading_day(dt, trading_dates_list, trading_dates_set):
    """
    Quy tắc chống Look-ahead Bias:
    - Đăng vào ngày giao dịch và trước 14:45 -> gán cho ngày t.
    - Đăng sau 14:45 (bao gồm sau 15:00) hoặc ngày nghỉ/cuối tuần -> gán cho phiên giao dịch kế tiếp t+1.
    """
    if pd.isna(dt):
        return pd.NaT

    d = dt.normalize()
    is_after_cutoff = (dt.hour > 14) or (dt.hour == 14 and dt.minute > 45)

    if d in trading_dates_set and not is_after_cutoff:
        return d

    # Tìm ngày giao dịch kế tiếp lớn hơn d
    idx = bisect.bisect_right(trading_dates_list, d)
    if idx < len(trading_dates_list):
        return trading_dates_list[idx]
    return pd.NaT

def main():
    # 1. Đọc dữ liệu
    news_df = pd.read_parquet(PROJECT / INPUT["news"])
    tickers_df = pd.read_csv(PROCESSED_DIR / "selected_30_tickers.csv")
    cal_df = pd.read_csv(PROCESSED_DIR / "trading_calendar.csv")

    # Lấy cột ngày giao dịch từ trading_calendar.csv
    date_col = next((c for c in cal_df.columns if "date" in c.lower() or "time" in c.lower()), cal_df.columns[0])
    trading_dates = pd.to_datetime(cal_df[date_col]).dt.normalize().dropna().sort_values().unique()
    trading_dates_list = list(trading_dates)
    trading_dates_set = set(trading_dates_list)

    # 2. Parse thời gian và căn chỉnh ngày giao dịch
    print("Đang căn chỉnh thời gian bài báo vào lịch giao dịch HOSE...")
    news_df["published_dt"] = news_df["published_at"].apply(parse_published_time)
    news_df["trading_date"] = news_df["published_dt"].apply(
        lambda x: align_to_trading_day(x, trading_dates_list, trading_dates_set)
    )

    # Lọc các bài nằm trong phạm vi lịch giao dịch
    valid_news = news_df.dropna(subset=["trading_date"]).copy()
    print(f"Số bài báo khớp lịch giao dịch: {len(valid_news)} / {len(news_df)}")

    # Gắn thêm thông tin nhóm ngành (sector) từ selected_30_tickers.csv
    ticker_col = next((c for c in tickers_df.columns if c.lower() in ["ticker", "symbol"]), tickers_df.columns[0])
    sector_col = next((c for c in tickers_df.columns if "sector" in c.lower()), tickers_df.columns[1])
    sector_map = dict(zip(tickers_df[ticker_col].str.upper(), tickers_df[sector_col]))
    valid_news["sector"] = valid_news["ticker"].str.upper().map(sector_map)

    if valid_news.sector.isna().any():
        raise ValueError("Tin ngoài rổ nghiên cứu.")
    legacy = pd.read_parquet(PROJECT / INPUT["dnse"] / "vnindex_ohlcv_raw.parquet")
    old_days = list(pd.to_datetime(legacy.time))
    old_set = set(old_days)
    audit = valid_news[["ticker", "url", "published_dt", "trading_date"]].copy()
    audit["previous_date"] = audit.published_dt.map(lambda dt: align_to_trading_day(dt, old_days, old_set))
    audit[audit.previous_date != audit.trading_date].to_csv(PROCESSED_DIR / "news_reassigned.csv", index=False)

    # Lưu bản tin đã căn chỉnh (dùng trực tiếp cho Tuần 2)
    valid_news.to_parquet(PROCESSED_DIR / "news_aligned.parquet", index=False)

    # 3. Xuất bảng tần suất tin tức theo ngày & mã cổ phiếu (news_frequency.parquet)
    freq_df = (
        valid_news.groupby(["trading_date", "ticker", "sector"])
        .size()
        .reset_index(name="news_count")
        .sort_values(["trading_date", "ticker"])
    )
    freq_path = PROCESSED_DIR / "news_frequency.parquet"
    freq_df.to_parquet(freq_path, index=False)
    print(f"Đã xuất bảng tần suất tin tức tại: {freq_path} ({len(freq_df)} dòng)")

    # 4. Vẽ 2 biểu đồ EDA lưu vào reports/figures/
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Biểu đồ 1: Phân phối số lượng tin tức theo 6 nhóm ngành
    sector_counts = valid_news["sector"].value_counts()
    plt.figure(figsize=(10, 5))
    sector_counts.plot(kind="bar", color="#2b6cb0", edgecolor="black")
    plt.title("Phân phối số lượng tin tức theo 6 nhóm ngành (2020 - 2025)", fontsize=13)
    plt.xlabel("Nhóm ngành")
    plt.ylabel("Số lượng bài báo")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_news_by_sector.png", dpi=150)
    plt.close()

    # Biểu đồ 2: Phân phối số lượng tin tức theo từng tháng
    valid_news["year_month"] = valid_news["trading_date"].dt.to_period("M").astype(str)
    monthly_counts = valid_news.groupby("year_month").size()
    plt.figure(figsize=(14, 5))
    monthly_counts.plot(kind="line", marker="o", color="#d97706", linewidth=1.8, markersize=3)
    plt.title("Tần suất tin tức tài chính theo từng tháng", fontsize=13)
    plt.xlabel("Tháng")
    plt.ylabel("Số lượng bài báo")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_news_by_month.png", dpi=150)
    plt.close()

    print("Đã xuất xong 2 biểu đồ EDA tại thư mục reports/figures/!")

if __name__ == "__main__":
    main()