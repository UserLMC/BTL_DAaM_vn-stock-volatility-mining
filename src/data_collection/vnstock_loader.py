import os
import time
import requests
import pandas as pd
import numpy as np

try:
    from vnstock import Market
    HAS_VNSTOCK = True
except ImportError:
    HAS_VNSTOCK = False

# 1. Danh sách ứng viên cho 6 nhóm ngành ICB (đã bổ sung mã dự phòng cho Bán lẻ & Công nghệ)
CANDIDATE_POOL = {
    "Ngân hàng": ["VCB", "BID", "CTG", "TCB", "MBB", "VPB", "ACB", "STB"],
    "Bất động sản": ["VHM", "VIC", "NVL", "KDH", "NLG", "PDR", "DIG", "DXG"],
    "Chứng khoán": ["SSI", "VND", "VCI", "HCM", "SHS", "MBS", "FTS", "VIX"],
    "Thép & Vật liệu": ["HPG", "HSG", "NKG", "HT1", "BCC", "KSB", "PLC"],
    "Bán lẻ": ["MWG", "PNJ", "FRT", "DGW", "PET", "HAX", "MSN", "AST"],
    "Công nghệ": ["FPT", "CMG", "ELC", "CTR", "ITD", "SGT", "VGI", "ICT"],
}

START_DATE = "2020-01-01"
END_DATE = "2025-12-31"
VN_TZ = "Asia/Ho_Chi_Minh"

# Lưu trạng thái các nguồn vnstock còn hoạt động để tránh lặp lỗi ở mọi mã
ACTIVE_VNSTOCK_SOURCES = ["vci", "kbs", "msn", "tcbs", "vnd"] if HAS_VNSTOCK else []

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
}


def _to_vn_unix_ts(date_str: str, end_of_day: bool = False) -> int:
    """Chuyển chuỗi YYYY-MM-DD sang Unix timestamp theo chuẩn giờ Việt Nam (UTC+7)."""
    ts = pd.Timestamp(date_str, tz=VN_TZ)
    if end_of_day:
        ts = ts + pd.Timedelta(hours=23, minutes=59, seconds=59)
    return int(ts.timestamp())


def _normalize_ohlcv_df(df: pd.DataFrame, start_date: str, end_date: str, is_index: bool) -> pd.DataFrame:
    """Chuẩn hóa kiểu dữ liệu, lọc ngày, làm sạch OHLC lỗi và đồng nhất đơn vị giá về VNĐ."""
    cols = ["open", "high", "low", "close", "volume"]
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["time"] + cols).copy()
    df = df[(df["time"] >= start_date) & (df["time"] <= end_date)]
    df = df.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)

    # Lọc các phiên lỗi dữ liệu OHLC (tránh NaN/Inf khi tính Garman-Klass Volatility)
    valid_ohlc = (
        (df["open"] > 0)
        & (df["high"] > 0)
        & (df["low"] > 0)
        & (df["close"] > 0)
        & (df["high"] >= df["low"])
    )
    df = df[valid_ohlc].reset_index(drop=True)

    if df.empty:
        return df

    # Chuẩn hóa đơn vị giá cổ phiếu về VNĐ (nếu API trả đơn vị nghìn đồng, VD: 25.5 -> 25500)
    if not is_index and df["close"].median() < 1000:
        for col in ["open", "high", "low", "close"]:
            df[col] = df[col] * 1000.0

    return df[["time", "open", "high", "low", "close", "volume"]]


def _fetch_from_dnse(symbol: str, start_ts: int, end_ts: int, is_index: bool) -> pd.DataFrame:
    asset_type = "index" if is_index else "stock"
    url = (
        f"https://services.entrade.com.vn/chart-api/v2/ohlcs/{asset_type}"
        f"?symbol={symbol}&resolution=1D&from={start_ts}&to={end_ts}"
    )
    resp = requests.get(url, headers=HEADERS, timeout=15)
    if resp.status_code == 200:
        data = resp.json()
        if "t" in data and len(data["t"]) > 0:
            times_vn = (
                pd.to_datetime(data["t"], unit="s", utc=True)
                .tz_convert(VN_TZ)
                .strftime("%Y-%m-%d")
        )
            return pd.DataFrame({
                "time": times_vn,
                "open": data["o"],
                "high": data["h"],
                "low": data["l"],
                "close": data["c"],
                "volume": data["v"],
            })
    return pd.DataFrame()


def _fetch_from_vndirect(symbol: str, start_ts: int, end_ts: int) -> pd.DataFrame:
    url = (
        f"https://dchart-api.vndirect.com.vn/dchart/history"
        f"?resolution=D&symbol={symbol}&from={start_ts}&to={end_ts}"
    )
    vnd_headers = {**HEADERS, "Referer": "https://dchart.vndirect.com.vn/"}
    resp = requests.get(url, headers=vnd_headers, timeout=15)
    if resp.status_code == 200:
        data = resp.json()
        if data.get("s") == "ok" and len(data.get("t", [])) > 0:
            times_vn = (
                pd.to_datetime(data["t"], unit="s", utc=True)
                .tz_convert(VN_TZ)
                .strftime("%Y-%m-%d")
            )
            return pd.DataFrame({
                "time": times_vn,
                "open": data["o"],
                "high": data["h"],
                "low": data["l"],
                "close": data["c"],
                "volume": data["v"],
            })
    return pd.DataFrame()


def _fetch_from_cafef(symbol: str) -> pd.DataFrame:
    url = (
        f"https://s.cafef.vn/Ajax/PageNew/DataHistory/PriceHistory.ashx"
        f"?Symbol={symbol}&StartDate=&EndDate=&PageIndex=1&PageSize=3000"
    )
    resp = requests.get(url, headers=HEADERS, timeout=15)
    if resp.status_code == 200:
        items = resp.json().get("Data", {}).get("Data", [])
        if items:
            raw_df = pd.DataFrame(items)
            return pd.DataFrame({
                "time": pd.to_datetime(raw_df["Ngay"], format="%d/%m/%Y").dt.strftime("%Y-%m-%d"),
                "open": raw_df["GiaMoCua"],
                "high": raw_df["GiaCaoNhat"],
                "low": raw_df["GiaThapNhat"],
                "close": raw_df["GiaDongCua"],
                "volume": raw_df["KhoiLuongKhopLenh"],
            })
    return pd.DataFrame()


def fetch_ohlcv(
    symbol: str,
    start_date: str,
    end_date: str,
    is_index: bool = False,
    preferred_source: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """
    Tải dữ liệu OHLCV ngày. Trả về (DataFrame, tên_nguồn).
    Ưu tiên nguồn đã thành công trước đó để đảm bảo tính đồng nhất dữ liệu.
    """
    start_ts = _to_vn_unix_ts(start_date, end_of_day=False)
    end_ts = _to_vn_unix_ts(end_date, end_of_day=True)

    # Tầng 1: Thử qua vnstock (tự động loại nguồn lỗi/đòi API key sau lần thử đầu)
    for src in list(ACTIVE_VNSTOCK_SOURCES):
        try:
            mkt = Market(source=src)
            target = mkt.index(symbol) if is_index else mkt.equity(symbol)
            df = target.ohlcv(start=start_date, end=end_date)
            if df is not None and not df.empty:
                df.columns = [col.lower() for col in df.columns]
                df["time"] = pd.to_datetime(df["time"]).dt.strftime("%Y-%m-%d")
                clean_df = _normalize_ohlcv_df(df, start_date, end_date, is_index)
                if not clean_df.empty:
                    return clean_df, f"vnstock:{src}"
        except Exception:
            if src in ACTIVE_VNSTOCK_SOURCES:
                ACTIVE_VNSTOCK_SOURCES.remove(src)

    # Tầng 2: Các cổng dữ liệu công khai (ưu tiên preferred_source nếu có)
    fallback_order = ["dnse", "vndirect", "cafef"]
    if preferred_source in fallback_order:
        fallback_order.remove(preferred_source)
        fallback_order.insert(0, preferred_source)

    for source_name in fallback_order:
        try:
            if source_name == "dnse":
                raw_df = _fetch_from_dnse(symbol, start_ts, end_ts, is_index)
            elif source_name == "vndirect":
                raw_df = _fetch_from_vndirect(symbol, start_ts, end_ts)
            else:
                raw_df = _fetch_from_cafef(symbol)

            if not raw_df.empty:
                clean_df = _normalize_ohlcv_df(raw_df, start_date, end_date, is_index)
                if not clean_df.empty:
                    if source_name == "cafef":
                        print(f"  [WARN] {symbol} phải dùng nguồn dự phòng CafeF (cần kiểm tra lại độ đầy đủ).")
                    return clean_df, source_name
        except Exception:
            errors = []
            for source_name in fallback_order:
                try:
                    if source_name == "dnse":
                        raw_df = _fetch_from_dnse(symbol, start_ts, end_ts, is_index)
                    elif source_name == "vndirect":
                        raw_df = _fetch_from_vndirect(symbol, start_ts, end_ts)
                    else:
                        raw_df = _fetch_from_cafef(symbol)

                    if not raw_df.empty:
                        clean_df = _normalize_ohlcv_df(raw_df, start_date, end_date, is_index)
                        if not clean_df.empty:
                            if source_name == "cafef":
                                print(f"  [WARN] {symbol} phải dùng nguồn dự phòng CafeF (cần kiểm tra lại độ đầy đủ).")
                            return clean_df, source_name
                    errors.append(f"{source_name}: empty")
                except Exception as e:
                    errors.append(f"{source_name}: {type(e).__name__}({e})")
                    continue

            print(f"  [!] Lỗi tải {symbol} trên mọi nguồn -> {' | '.join(errors)}")
            return pd.DataFrame(), "none"

def extract_trading_calendar(
    start_date: str, end_date: str, raw_dir: str, processed_dir: str
) -> tuple[pd.DataFrame, str]:
    """Tải OHLCV thô của VNINDEX và trích xuất lịch giao dịch chuẩn sàn HOSE."""
    print("Đang tải dữ liệu VNINDEX...")
    vnindex_df, source_used = fetch_ohlcv("VNINDEX", start_date, end_date, is_index=True)
    if vnindex_df.empty:
        raise RuntimeError("Không thể tải dữ liệu VNINDEX. Vui lòng kiểm tra kết nối mạng.")

    os.makedirs(raw_dir, exist_ok=True)
    vnindex_df["data_source"] = source_used
    vnindex_df.to_parquet(f"{raw_dir}/vnindex_ohlcv_raw.parquet", index=False)
    vnindex_df.to_csv(f"{raw_dir}/vnindex_ohlcv_raw.csv", index=False)

    calendar_df = (
        vnindex_df[["time"]]
        .rename(columns={"time": "trading_date"})
        .drop_duplicates()
        .sort_values("trading_date")
        .reset_index(drop=True)
    )
    calendar_df["day_of_week"] = pd.to_datetime(calendar_df["trading_date"]).dt.day_name()

    # Kiểm tra chắc chắn không bị lệch múi giờ sang Thứ 7 / Chủ nhật
    weekend_rows = calendar_df[calendar_df["day_of_week"].isin(["Saturday", "Sunday"])]
    if not weekend_rows.empty:
        raise ValueError(
            f"Phát hiện {len(weekend_rows)} ngày cuối tuần trong Trading Calendar! "
            f"Kiểm tra lại múi giờ của nguồn {source_used}."
        )

    calendar_df["session_idx"] = np.arange(len(calendar_df))

    os.makedirs(processed_dir, exist_ok=True)
    calendar_df.to_parquet(f"{processed_dir}/trading_calendar.parquet", index=False)
    calendar_df.to_csv(f"{processed_dir}/trading_calendar.csv", index=False)

    print(
        f"Đã lưu VNINDEX (nguồn: {source_used}) vào {raw_dir} "
        f"và {len(calendar_df)} ngày giao dịch chuẩn vào {processed_dir}."
    )
    return calendar_df, source_used


def survey_liquidity_and_select_top30(
    candidate_pool: dict,
    start_date: str,
    end_date: str,
    calendar_df: pd.DataFrame,
    raw_dir: str,
    processed_dir: str,
    preferred_source: str | None = None,
) -> pd.DataFrame:
    """Khảo sát thanh khoản đa tiêu chí (Median Turnover + Winsorized Mean Amihud Illiquidity)."""
    valid_dates = set(calendar_df["trading_date"])
    total_sessions = len(valid_dates)

    records = []
    raw_ohlcv_dict = {}

    for sector, tickers in candidate_pool.items():
        print(f"\nĐang khảo sát ngành: {sector}...")
        for ticker in tickers:
            try:
                df, source_used = fetch_ohlcv(
                    ticker,
                    start_date,
                    end_date,
                    is_index=False,
                    preferred_source=preferred_source,
                )
                if df.empty:
                    print(f"  [-] Bỏ qua {ticker}: Không có dữ liệu.")
                    continue

                # Chỉ giữ các phiên khớp với lịch giao dịch chuẩn HOSE
                df = df[df["time"].isin(valid_dates)].sort_values("time").reset_index(drop=True)
                if df.empty:
                    print(f"  [-] Bỏ qua {ticker}: Không khớp ngày giao dịch HOSE.")
                    continue

                df["ticker"] = ticker
                df["sector"] = sector
                df["data_source"] = source_used

                coverage_ratio = len(df) / total_sessions

                # 1. Giá điển hình (Typical Price) và Giá trị giao dịch (VNĐ)
                typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
                trading_value = typical_price * df["volume"]

                # 2. Tỷ lệ phiên giao dịch tích cực (khối lượng > 0 và có biên độ dao động)
                active_session_ratio = float(((df["volume"] > 0) & (df["high"] > df["low"])).mean())

                # 3. Hệ số Amihud Illiquidity dùng Winsorized Mean (1%-99%)
                log_return = np.log(df["close"] / df["close"].shift(1)).abs()
                valid_tv = trading_value.replace(0, np.nan)
                amihud_series = (log_return / valid_tv).replace([np.inf, -np.inf], np.nan).dropna()
                if amihud_series.empty:
                    print(f"  [-] Bỏ qua {ticker}: Không đủ dữ liệu tính Amihud.")
                    continue

                q_low, q_high = amihud_series.quantile([0.01, 0.99])
                amihud_illiq = float(amihud_series.clip(q_low, q_high).mean()) * 1e9

                if coverage_ratio >= 0.80 and active_session_ratio >= 0.90:
                    raw_ohlcv_dict[ticker] = df
                    records.append({
                        "ticker": ticker,
                        "sector": sector,
                        "data_source": source_used,
                        "valid_sessions": len(df),
                        "median_trading_value": float(trading_value.median()),
                        "mean_trading_value": float(trading_value.mean()),
                        "amihud_illiq": amihud_illiq,
                        "active_session_ratio": round(active_session_ratio, 4),
                        "coverage_ratio": round(coverage_ratio, 4),
                    })
                    print(
                        f"  [+] {ticker} ({source_used}): Đạt | "
                        f"Phủ: {coverage_ratio:.1%} | Active: {active_session_ratio:.1%} | "
                        f"Med TV: {trading_value.median()/1e9:.1f} tỷ | Amihud: {amihud_illiq:.4f}"
                    )
                else:
                    print(
                        f"  [-] {ticker} ({source_used}): Loại | "
                        f"Phủ: {coverage_ratio:.1%}, Active: {active_session_ratio:.1%}"
                    )

                time.sleep(0.3)
            except Exception as e:
                print(f"  [!] Lỗi khi xử lý mã {ticker}: {e}")

    summary_df = pd.DataFrame(records)
    if summary_df.empty:
        raise RuntimeError("Không thu thập được mã cổ phiếu nào đạt chuẩn.")

    # Xếp hạng nội bộ từng ngành chuẩn hóa về [0, 1] (60% Median Turnover + 40% Amihud Illiquidity)
    summary_df["rank_turnover"] = summary_df.groupby("sector")["median_trading_value"].rank(
        ascending=True, pct=True
    )
    summary_df["rank_amihud"] = summary_df.groupby("sector")["amihud_illiq"].rank(
        ascending=False, pct=True
    )
    summary_df["liquidity_score"] = (
        0.6 * summary_df["rank_turnover"] + 0.4 * summary_df["rank_amihud"]
    ).round(4)

    os.makedirs(raw_dir, exist_ok=True)
    summary_df.to_csv(f"{raw_dir}/all_candidates_liquidity_raw.csv", index=False)

    top30_df = (
        summary_df.sort_values(
            ["sector", "liquidity_score", "median_trading_value"],
            ascending=[True, False, False],
        )
        .groupby("sector")
        .head(5)
        .reset_index(drop=True)
    )

    # Kiểm tra chặt đầu ra: bắt buộc đủ 6 ngành x 5 mã = 30 mã
    sector_counts = top30_df["sector"].value_counts()
    if len(top30_df) != 30 or (sector_counts != 5).any():
        raise RuntimeError(
            f"Chưa đủ đúng 5 mã cho mỗi ngành (N=30)! Phân bổ hiện tại:\n{sector_counts}\n"
            f"Gợi ý: Mở rộng thêm mã ứng viên trong CANDIDATE_POOL hoặc kiểm tra file "
            f"{raw_dir}/all_candidates_liquidity_raw.csv."
        )

    # Cảnh báo nếu dữ liệu 30 mã bị lẫn nhiều nguồn khác nhau
    unique_sources = top30_df["data_source"].unique().tolist()
    if len(unique_sources) > 1:
        print(f"\n[WARN] Bộ 30 mã đang lấy từ nhiều nguồn khác nhau: {unique_sources}.")

    top30_tickers = top30_df["ticker"].tolist()
    top30_raw_ohlcv = pd.concat([raw_ohlcv_dict[t] for t in top30_tickers], ignore_index=True)
    top30_raw_ohlcv = top30_raw_ohlcv.sort_values(by=["ticker", "time"]).reset_index(drop=True)
    top30_raw_ohlcv.to_parquet(f"{raw_dir}/ohlcv_30_tickers_raw.parquet", index=False)

    os.makedirs(processed_dir, exist_ok=True)
    top30_df.to_parquet(f"{processed_dir}/selected_30_tickers.parquet", index=False)
    top30_df.to_csv(f"{processed_dir}/selected_30_tickers.csv", index=False)

    print(f"\n=> Đã lưu OHLCV thô của {len(top30_tickers)} mã vào {raw_dir}/ohlcv_30_tickers_raw.parquet")
    print(f"=> Đã lưu danh sách {len(top30_tickers)} mã chính thức vào {processed_dir}/selected_30_tickers.parquet")
    return top30_df


if __name__ == "__main__":
    RAW_DIR = "data/raw"
    PROCESSED_DIR = "data/processed"

    calendar_df, vnindex_source = extract_trading_calendar(
        START_DATE, END_DATE, RAW_DIR, PROCESSED_DIR
    )
    top30_df = survey_liquidity_and_select_top30(
        CANDIDATE_POOL,
        START_DATE,
        END_DATE,
        calendar_df,
        RAW_DIR,
        PROCESSED_DIR,
        preferred_source=vnindex_source,
    )
    print("\n--- DANH SÁCH TOP 30 MÃ CỔ PHIẾU ĐÃ CHỐT ---")
    print(
        top30_df[
            [
                "sector",
                "ticker",
                "data_source",
                "median_trading_value",
                "amihud_illiq",
                "liquidity_score",
                "coverage_ratio",
            ]
        ].to_string(index=False)
    )