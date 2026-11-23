import os
import time
import random
import requests
import pandas as pd
from bs4 import BeautifulSoup
from datetime import datetime

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json, text/html, */*;q=0.8",
    "Referer": "https://cafef.vn/"
}

def scrape_cafef_new(ticker: str, start_year: int = 2020, max_pages: int = 25) -> list:
    """Cào tin tức từ đường dẫn mới của CafeF."""
    records = []
    for page in range(1, max_pages + 1):
        url = (
            f"https://cafef.vn/du-lieu/Ajax/Events_RelatedNews_New.aspx"
            f"?symbol={ticker}&floorID=0&configID=0&PageIndex={page}&PageSize=50&Type=2"
        )
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            if resp.status_code != 200 or not resp.text.strip():
                break

            soup = BeautifulSoup(resp.text, "html.parser")
            items = soup.select("li")
            if not items:
                break

            stop_paging = False
            for item in items:
                a_tag = item.select_one("a")
                time_tag = item.select_one("span.timeTitle") or item.select_one("span")
                if not a_tag:
                    continue

                title = a_tag.get_text(strip=True)
                link = a_tag.get("href", "")
                if link.startswith("/"):
                    link = "https://cafef.vn" + link

                pub_time = time_tag.get_text(strip=True) if time_tag else ""
                try:
                    dt = datetime.strptime(pub_time[:10], "%d/%m/%Y")
                    if dt.year < start_year:
                        stop_paging = True
                        continue
                except Exception:
                    pass

                records.append({
                    "ticker": ticker,
                    "source": "CafeF",
                    "title": title,
                    "sapo": "",
                    "published_at": pub_time,
                    "url": link
                })

            if stop_paging:
                break
            time.sleep(random.uniform(0.3, 0.7))
        except Exception as e:
            print(f"  [CafeF] Lỗi {ticker} trang {page}: {e}")
            break
    return records

def scrape_tcbs_news(ticker: str, start_year: int = 2020, max_pages: int = 15) -> list:
    """Lấy tin tức JSON tổng hợp (CafeF, Vietstock, VnExpress...) từ API công khai của TCBS."""
    records = []
    for page in range(0, max_pages):
        url = f"https://apipubaws.tcbs.com.vn/tcanalysis/v1/ticker/{ticker}/activity-news?page={page}&size=100"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            if resp.status_code != 200:
                break
            data = resp.json()
            news_list = data.get("listActivityNews", [])
            if not news_list:
                break

            stop_paging = False
            for item in news_list:
                pub_date = item.get("publishDate", "")  # dạng "YYYY-MM-DD HH:MM:SS"
                if pub_date and len(pub_date) >= 4:
                    try:
                        if int(pub_date[:4]) < start_year:
                            stop_paging = True
                            continue
                    except Exception:
                        pass

                records.append({
                    "ticker": ticker,
                    "source": item.get("source", "TCBS"),
                    "title": item.get("title", ""),
                    "sapo": item.get("shortContent", "") or "",
                    "published_at": pub_date,
                    "url": item.get("url", "") or f"tcbs_{ticker}_{item.get('id', '')}"
                })

            if stop_paging:
                break
            time.sleep(random.uniform(0.2, 0.5))
        except Exception as e:
            print(f"  [TCBS] Lỗi {ticker} trang {page}: {e}")
            break
    return records

def main():
    tickers_df = pd.read_csv("data/processed/selected_30_tickers.csv")
    ticker_col = next((c for c in tickers_df.columns if c.lower() in ["ticker", "symbol", "ma_ck"]), tickers_df.columns[0])
    tickers = tickers_df[ticker_col].dropna().unique().tolist()

    all_news = []
    for i, ticker in enumerate(tickers, 1):
        t = str(ticker).strip().upper()
        cafef_news = scrape_cafef_new(t, start_year=2020, max_pages=25)
        tcbs_news = scrape_tcbs_news(t, start_year=2020, max_pages=15)
        print(f"[{i}/{len(tickers)}] {t}: CafeF={len(cafef_news)} bài | TCBS={len(tcbs_news)} bài")
        all_news.extend(cafef_news)
        all_news.extend(tcbs_news)

    if not all_news:
        print("CẢNH BÁO: Cả 2 nguồn đều trả về 0 bài. Kiểm tra lại mạng hoặc firewall.")
        return

    os.makedirs("data/raw", exist_ok=True)
    out_path = "data/raw/news_raw.parquet"
    df_out = pd.DataFrame(all_news)
    df_out.to_parquet(out_path, index=False)
    print(f"\nHoàn tất! Đã lưu tổng cộng {len(df_out)} bài báo vào {out_path}")

if __name__ == "__main__":
    main()