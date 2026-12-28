"""Package the exact E arrays, E result anchors and an independent price panel."""
from pathlib import Path
import base64, hashlib, io, json, lzma
from zipfile import ZipFile
import numpy as np
import pandas as pd
from collect import ROOT,CACHE

DIST=ROOT/'dist'
HERE=Path(__file__).resolve().parent
NAME='VieVolatility-Risk-Portfolio.ipynb'
def sha(raw):return hashlib.sha256(raw).hexdigest()

def assemble():
    book=json.loads((DIST/'VieVolatility-Portfolio-Backtest.ipynb').read_text())
    pieces=[''.join(c['source']).split('"""')[1] for c in book['cells'] if c['id'].startswith('data-')]
    raw=lzma.decompress(base64.b64decode(''.join(pieces)))
    with ZipFile(Path.home()/'Downloads/VieVolatility-Portfolio-Results.zip') as z:
        checks=json.loads(z.read('checksums.json'))
        for f in ['protocol.json','comparison.csv','code/engine.py']:
            assert sha(z.read(f))==checks[f]
        assert z.read('code/engine.py')==(HERE.parent/'portfolio/engine.py').read_bytes()
        protocol=json.loads(z.read('protocol.json'))
        assert sha(raw)==protocol['input_sha256']
        anchor=z.read('comparison.csv')
    data=dict(np.load(io.BytesIO(raw),allow_pickle=False))
    assert json.loads(data['sources'].item())==protocol['sources']
    symbols=sorted(set(data['study_2026_tickers'])|set(data['preperiod_2026_tickers']))
    files={}
    frames=[]
    for s in symbols:
        v=(CACHE/(s+'.json')).read_bytes()
        meta=json.loads((CACHE/(s+'.meta')).read_text())
        assert meta['sha256']==sha(v)
        files[s]=meta
        frame=pd.DataFrame(json.loads(v)['data']).sort_values('date')
        assert frame.code.eq(s).all() and frame.date.is_unique
        if frames:assert frame.date.tolist()==days
        days=frame.date.tolist()
        frames.append(frame)
    assert len(symbols)==35 and len(days)==492
    fields=['adOpen','adHigh','adLow','adClose','close','nmVolume']
    quotes=np.stack([f[fields].to_numpy(float) for f in frames],axis=1)
    quotes=quotes*np.array([1000,1000,1000,1000,1000,1])
    np.testing.assert_allclose(quotes,np.rint(quotes),atol=1e-6,rtol=0)
    assert quotes.min()>=0 and quotes.max()<2**31
    data.update(vnd=quotes.round().astype('i4'),symbols=np.array(symbols),calendar=np.array(days),
                references=np.array(json.dumps(files)),e_anchor=np.array(anchor.decode()),e_hash=np.array(sha(raw)))
    index=ROOT/'data/processed/vnindex_ohlcv_vol.parquet'
    old=pd.read_parquet(index)
    old.index=old.trading_date.astype(str)
    with ZipFile(DIST/'VieVolatility-Event-Gated-Inputs.zip') as z:
        meta=pd.read_csv(io.BytesIO(z.read('sources.csv'))).set_index('file').loc['VNINDEX.json'].to_dict()
        news=z.read('articles.parquet')
        assert sha(news)==json.loads(z.read('event_gated_manifest.json'))['articles.parquet']
        events=pd.read_parquet(io.BytesIO(news))
        clues=events[events.title.str.contains('cổ tức|cổ phiếu thưởng|tăng vốn|chia tách|quyền mua|ngày GDKHQ|cổ phiếu phát hành',case=False)]
        hints=clues[['ticker','published','url']].copy()
        hints['explicit_date']=clues.title.str.extract(r'(\d{1,2}[./]\d{1,2}[./]2026),? ngày GDKHQ',expand=False)
        hints['topic']=np.select([clues.title.str.contains('cổ tức',case=False),clues.title.str.contains('quyền mua',case=False)],
                                  ['dividend','rights'],default='capital')
        data['events_csv']=np.array(hints.to_csv(index=False))
        data['articles_hash']=np.array(sha(news))
    src=CACHE/'VNINDEX.json'
    if not src.exists():
        source=DIST/'vie-d5-snapshot/VNINDEX.json'
        assert sha(source.read_bytes())==meta['sha256']
        src.write_bytes(source.read_bytes())
    assert sha(src.read_bytes())==meta['sha256']
    idx=json.loads(src.read_bytes())
    dates=pd.to_datetime(idx['t'],unit='s',utc=True).tz_convert('Asia/Ho_Chi_Minh').strftime('%Y-%m-%d')
    new=pd.DataFrame(dict(open=idx['o'],close=idx['c']),index=dates)
    for year,frame in [(2025,old),(2026,new)]:
        dates=data[f'preperiod_{year}_dates']
        np.testing.assert_array_equal(dates,data[f'study_{year}_dates'])
        assert dates.tolist()==[d for d in days if dates[0]<=d<=dates[-1]]
        data['index_'+str(year)]=frame.loc[dates,['open','close']].to_numpy(float)
        assert (data['index_'+str(year)]>0).all()
    data['index_sources']=np.array(json.dumps({'2025':sha(index.read_bytes()),'2026':meta}))
    # The five seed means lie exactly on this grid. Reject rounding or overflow.
    for k,x in list(data.items()):
        if k.endswith('_pred'):
            packed=np.rint(x*(5*2**32)).astype('u4')
            np.testing.assert_array_equal(packed.astype(float)/(5*2**32),x)
            data[k]=packed
    for y in (2025,2026):
        combined=np.full((len(data[f'study_{y}_dates'])+23,35,5),np.nan)
        for c in ('preperiod','study'):
            k=f'{c}_{y}_'
            ix=np.searchsorted(symbols,data[k+'tickers'])
            combined[:,ix]=data[k+'bars']
        for c in ('preperiod','study'):
            k=f'{c}_{y}_'
            np.testing.assert_array_equal(combined[:,np.searchsorted(symbols,data[k+'tickers'])],data.pop(k+'bars'))
        scale=[100,100,100,100,1]
        ints=np.nan_to_num(np.rint(combined*scale),nan=-1).astype('i4')
        np.testing.assert_array_equal(np.where(ints<0,np.nan,ints/np.array(scale)),combined)
        data[f'bars_{y}']=ints.transpose(1,0,2).copy()
    data['vnd']=data['vnd'].transpose(1,0,2).copy()
    buf=io.BytesIO()
    np.savez(buf,**data)
    return buf.getvalue()
