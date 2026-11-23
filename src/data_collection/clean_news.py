import re
import unicodedata
import pandas as pd
from underthesea import word_tokenize

def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # Chuẩn hóa bảng mã Unicode NFC
    text = unicodedata.normalize("NFC", text)
    # Xóa ký tự thừa, khoảng trắng dư
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize_vi(text: str) -> str:
    if not text:
        return ""
    # Tách từ tiếng Việt dạng nối dấu gạch dưới (chuẩn đầu vào cho PhoBERT)
    return word_tokenize(text, format="text")

def main():
    in_path = "data/raw/news_raw.parquet"
    out_path = "data/processed/news_cleaned.parquet"

    df = pd.read_parquet(in_path)
    print(f"Số bài báo ban đầu: {len(df)}")

    # 1. Xóa trùng lặp theo URL và tiêu đề
    df = df.drop_duplicates(subset=["url"]).drop_duplicates(subset=["ticker", "title"])

    # 2. Chuẩn hóa Unicode cho title & sapo
    df["title_clean"] = df["title"].apply(normalize_text)
    df["sapo_clean"] = df["sapo"].apply(normalize_text)

    # 3. Lọc bỏ tin rác (tiêu đề quá ngắn < 15 ký tự hoặc thiếu thời gian)
    df = df[df["title_clean"].str.len() >= 15].copy()
    df = df[df["published_at"].astype(str).str.strip() != ""].copy()

    # 4. Ghép title + sapo và tách từ bằng underthesea
    df["full_text"] = (df["title_clean"] + ". " + df["sapo_clean"]).str.strip(". ")
    print("Đang tách từ bằng underthesea (có thể mất vài phút)...")
    df["tokenized_text"] = df["full_text"].apply(tokenize_vi)

    df.to_parquet(out_path, index=False)
    print(f"Hoàn tất! Đã lưu {len(df)} bài báo sạch vào {out_path}")

if __name__ == "__main__":
    main()