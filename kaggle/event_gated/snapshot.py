from collect import BASE,CACHE,tickers,parse,ICT
from datetime import datetime
import json, hashlib
import pandas as pd
from panel import aligned,market
PLAN=json.loads((BASE/'protocol.json').read_text())

def read_snapshot():
    symbols=tickers()
    sources=[]
    def read(name):
        path=CACHE/name
        meta=json.loads(path.with_suffix('.meta').read_text())
        raw=path.read_bytes()
        assert meta['sha256']==hashlib.sha256(raw).hexdigest()
        sources.append(dict(file=name,**meta))
        return raw,meta['at']
    def bars(x,tk):
        assert len(set(len(x[k]) for k in 'tohlcv'))==1
        b=pd.DataFrame({c:x[k] for c,k in zip(['date','open','high','low','close','volume'],'tohlcv')})
        b['date']=[datetime.fromtimestamp(int(t),ICT).date().isoformat() for t in b.date]
        assert b.date.is_unique and b.date.is_monotonic_increasing
        return b.assign(ticker=tk)
    cal=bars(json.loads(read('VNINDEX.json')[0]),'VNINDEX').date.tolist()
    assert cal[-1]==PLAN['snapshot_end']
    frames=[];records=[]
    for tk in symbols:
        b=bars(json.loads(read(tk+'.json')[0]),tk)
        for k in ['open','high','low','close']:b[k]=(1000*b[k]).round(2)
        frames.append(b)
        last='9999-12-31'
        seen=set()
        for i in range(1,21):
            raw,at=read(f'{tk}-{i}.html')
            rows=parse(raw)
            assert rows[0][0][:10]<=last and rows[-1][0][:10]<=last,(tk,i,last)
            urls={r[2] for r in rows}
            assert urls-seen
            seen.update(urls)
            last=rows[-1][0][:10]
            for pub,title,url in rows:
                if PLAN['news_start']<=pub[:10]<=PLAN['snapshot_end']:
                    records.append(dict(ticker=tk,published=pub,title=title,url=url,retrieved_at=at,seen_local=at[:19].replace('T',' ')))
            if last<PLAN['news_start']:break
        assert last<PLAN['news_start']
    all_bars=pd.concat(frames,ignore_index=True)
    events=aligned(pd.DataFrame(records),cal)
    assert set(events.ticker)==set(symbols)
    _,_,valid=market(all_bars,cal,symbols)
    missing=pd.MultiIndex.from_product([cal,symbols],names=['date','ticker']).to_frame(index=False)[~valid.ravel()].copy()
    missing['reason']='not_observed_dnse'
    print(len(cal),len(all_bars),len(records),events.status.value_counts().to_dict())
    print(missing)
    return cal,all_bars,events,missing,pd.DataFrame(sources)
if __name__=='__main__':read_snapshot()
