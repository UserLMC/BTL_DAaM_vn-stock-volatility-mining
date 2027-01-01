"""Import reviewed exchange notices. An unreviewed document cannot change membership."""
from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import pandas as pd
import requests

HOSTS = {"www.hsx.vn", "hsx.vn", "staticfile.hsx.vn", "hnx.vn", "www.hnx.vn", "owa.hnx.vn"}
FIELDS = ["effective_date", "ticker", "status", "url", "sha256"]
MAX_SIZE = 12 * 1024 * 1024


def fetch_document(url):
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.netloc not in HOSTS or not parts.path.lower().endswith(".pdf"):
        raise ValueError("Cần liên kết HTTPS trực tiếp đến PDF của HOSE hoặc HNX.")
    with requests.get(url, timeout=(5, 12), allow_redirects=False, stream=True) as response:
        if response.status_code != 200:
            raise ValueError(f"Sở trả HTTP {response.status_code}.")
        data = bytearray()
        for chunk in response.iter_content(65536):
            data.extend(chunk)
            if len(data) > MAX_SIZE:
                raise ValueError("Văn bản vượt 12 MiB.")
        if not data.startswith(b"%PDF-") or b"%%EOF" not in data[-1024:]:
            raise ValueError("Văn bản PDF không đầy đủ.")
        return bytes(data)


def sync_notices(store, *, fetch_pending=True):
    if not store.rolling:
        raise ValueError("Chỉ đọc thông báo cho rổ động.")
    queue = store.live_dir / "notice_queue.csv"
    if not queue.exists():
        return {"status": "no_queue", "added": 0}
    requests_df = pd.read_csv(queue, dtype=str, keep_default_na=False)[FIELDS]
    output = store.live_dir / "official_events.csv"
    records = pd.read_csv(output, dtype=str).to_dict("records") if output.exists() else []
    confirmed = {(r["effective_date"],r["ticker"]): r for r in records}
    manual = store.live_dir / "universe_events.csv"
    occupied = set()
    if manual.exists():
        occupied = {(r.effective_date,r.ticker) for r in pd.read_csv(manual,dtype=str).itertuples()}
    tickers = set(store.load_tickers().ticker)
    pending, added = [], 0
    for item in requests_df.to_dict("records"):
        day, tk = item["effective_date"], item["ticker"]
        if (tk not in tickers or day != date.fromisoformat(day).isoformat()
                or item["status"] not in ("REMOVED","SUSPENDED","ACTIVE") or (day,tk) in occupied):
            raise ValueError(f"Sự kiện không hợp lệ hoặc trùng dữ liệu thủ công cho {tk} ngày {day}.")
        if (day,tk) in confirmed:
            if item != confirmed[day,tk]:
                raise ValueError(f"Xung đột thông báo cho {tk} ngày {day}.")
            continue
        if not item["sha256"] and not fetch_pending:
            pending.append(item)
            continue
        data = fetch_document(item["url"])
        digest = sha256(data).hexdigest()
        archive = store.live_dir / "notices"
        archive.mkdir(exist_ok=True)
        (archive / (digest + ".pdf")).write_bytes(data)
        if not item["sha256"]:
            pending.append(dict(item, sha256=digest))
            continue
        if digest != item["sha256"]:
            raise ValueError(f"Nội dung thông báo {tk} khác bản đã duyệt.")
        records.append(item)
        confirmed[day,tk] = item
        added += 1
    if added:
        with NamedTemporaryFile("w", dir=store.live_dir, encoding="utf8", newline="", delete=False) as tmp:
            pd.DataFrame(records, columns=FIELDS).to_csv(tmp, index=False)
        Path(tmp.name).replace(output)
    return dict(status="review" if pending else "ok", added=added, pending=pending)
