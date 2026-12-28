"""Read public end-of-day data only. One small price history per symbol."""
from pathlib import Path
from datetime import datetime,timezone
import csv,hashlib,json,re,subprocess,time

ROOT=Path(__file__).resolve().parents[2]
CACHE=ROOT/'dist/vie-risk-sources'
def collect():
    symbols=sorted({r['ticker'] for r in csv.DictReader((ROOT/'reports/portfolio/stocks.csv').open())})
    assert len(symbols)==35 and all(re.fullmatch('[A-Z0-9]{3}',s) for s in symbols)
    CACHE.mkdir(parents=True,exist_ok=True)
    for s in ['PNJ','FPT','VGI']+[t for t in symbols if t not in ('PNJ','FPT','VGI')]:
        path=CACHE/(s+'.json')
        if path.exists():continue
        url=f'https://api-finfo.vndirect.com.vn/v4/stock_prices?sort=date:desc&size=550&page=1&q=code:{s}~date:gte:2025-01-01~date:lte:2026-12-25'
        time.sleep(.45)
        raw=subprocess.check_output(['curl','-fsS','--max-time','18','--retry','1',url])
        rows=json.loads(raw)['data']
        assert all(r['code']==s for r in rows) and len(rows)>=440,(s,len(rows))
        path.with_suffix('.meta').write_text(json.dumps(dict(url=url,at=datetime.now(timezone.utc).isoformat(),
            sha256=hashlib.sha256(raw).hexdigest())))
        path.write_bytes(raw)
        print(s,len(rows),rows[-1]['date'],rows[0]['date'],flush=True)
if __name__=='__main__':collect()
