"""Small public daily bars and title lists only. Never download article bodies or PDFs."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import json, hashlib, time, re
from urllib.parse import urljoin,urlsplit
from zipfile import ZipFile
import io
import numpy as np
import requests
from bs4 import BeautifulSoup
from urllib3.util.retry import Retry
from requests.adapters import HTTPAdapter

BASE=Path(__file__).resolve().parent
END=json.loads((BASE/'protocol.json').read_text())['snapshot_end']
ICT=timezone(timedelta(hours=7))
URL='https://services.entrade.com.vn/chart-api/v2/ohlcs/'
NEWS='https://cafef.vn/du-lieu/Ajax/Events_RelatedNews_New.aspx'
CACHE=BASE.parents[1]/'dist/vie-d5-snapshot'
def now():return datetime.now(ICT).isoformat(timespec='seconds')
def tickers():
    with ZipFile(Path.home()/'Downloads/VieVolatility-ST-GAT-Final-Results.zip') as z:
        return sorted(set.union(*[set(np.load(io.BytesIO(z.read(c+'/daily.npz')))['tickers'].tolist()) for c in ['study','preperiod']]))
def parse(raw):
    html=BeautifulSoup(raw.decode('utf-8-sig'),'html.parser')
    rows=[]
    for li in html.select('li'):
        link=li.select_one('a[href]')
        at=li.select_one('span.timeTitle') or li.select_one('span')
        if not link or not at:continue
        url=urljoin('https://cafef.vn/',link['href'])
        if urlsplit(url).hostname not in ['cafef.vn','www.cafef.vn']:raise ValueError(url)
        title=' '.join(link.get_text(' ',strip=True).split())
        text=at.get_text(strip=True)
        pub=datetime.strptime(text[:16],'%d/%m/%Y %H:%M' if len(text)>=16 else '%d/%m/%Y')
        if not title:raise ValueError('empty title')
        rows.append([pub.isoformat(sep=' '),title,url])
    if not rows:raise ValueError('No articles')
    return rows
def get(session,url,params,key):
    path=CACHE/key
    info=path.with_suffix('.meta')
    if path.exists() and info.exists():
        raw=path.read_bytes()
        meta=json.loads(info.read_text())
        assert meta['sha256']==hashlib.sha256(raw).hexdigest()
        return raw,meta
    time.sleep(.35)
    r=session.get(url,params=params,timeout=15)
    r.raise_for_status()
    raw=r.content
    meta=dict(url=r.url,at=now(),sha256=hashlib.sha256(raw).hexdigest())
    path.write_bytes(raw)
    info.write_text(json.dumps(meta))
    return raw,meta
def collect():
    CACHE.mkdir(parents=True,exist_ok=True)
    s=requests.Session()
    s.headers.update({'User-Agent':'Mozilla/5.0 VieVolatility/1.0'})
    s.mount('https://',HTTPAdapter(max_retries=Retry(total=2,backoff_factor=1,status_forcelist=[429,502,503,504])))
    listing=tickers()
    assert len(listing)==35 and all(re.fullmatch('[A-Z0-9]{3}',x) for x in listing)
    for tk in ['VNINDEX',*listing]:
        key='index' if tk=='VNINDEX' else 'stock'
        start=int(datetime(2025,10,1,tzinfo=ICT).timestamp())
        end=int(datetime.fromisoformat(END+'T23:59:59+07:00').timestamp())
        try:
            raw,meta=get(s,URL+key,{'symbol':tk,'resolution':'1D','from':start,'to':end},tk+'.json')
            d=json.loads(raw)
            assert len(d['t'])>200
            print(tk,len(d['t']),flush=True)
        except Exception as err:print('PRICE ERROR',tk,err,flush=True)
    for tk in listing:
        try:
            for page in range(1,21):
                raw,meta=get(s,NEWS,dict(symbol=tk,floorID=0,configID=0,PageIndex=page,PageSize=100,Type=2),f'{tk}-{page}.html')
                rows=parse(raw)
                if rows[-1][0]<'2026-01-01':break
            else:raise ValueError('incomplete paging')
            print(tk,page,rows[0][0],rows[-1][0],flush=True)
        except Exception as err:print('NEWS ERROR',tk,err,flush=True)

if __name__=='__main__':collect()
