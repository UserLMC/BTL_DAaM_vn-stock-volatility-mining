"""Validate saved ensembles and OHLC for the private, standalone Phase E notebook."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import io
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DIST=ROOT/'dist'
COHORTS=('preperiod','study')
SEEDS=[42,123,2026,2027,3407]
NAMES=['M0','M1','U-P']

def sha(b):
    return hashlib.sha256(b).hexdigest()

def parquet(z,name):
    return pd.read_parquet(io.BytesIO(z.read(name+'.parquet')))

def prior(z,c):
    with np.load(io.BytesIO(z.read(c+'/daily.npz')),allow_pickle=False) as f:
        dates=f['dates'][-212:]
        tickers=f['tickers']
        n=f['variants'].tolist().index('M1')
        counts=np.rint(np.expm1(f['data'][n,-212:,:,0])).astype(int)
        assert (f['source'][-212:]<dates).all()
    idx=pd.MultiIndex.from_product([dates,tickers],names=['date','ticker'])
    forecasts=[]
    actual=None
    for v in NAMES:
        parts=[]
        for seed in SEEDS:
            x=parquet(z,f'{c}/{v}_{seed}').set_index(['date','ticker'],verify_integrity=True)
            assert len(x)==len(idx)
            x=x.loc[idx]
            if actual is None:actual=x.actual.to_numpy(float)
            np.testing.assert_array_equal(actual,x.actual.values)
            parts.append(x.forecast.to_numpy(float))
        forecasts.append(np.mean(parts,0).reshape(counts.shape))
    return dates,tickers,np.stack(forecasts),counts,actual.reshape(counts.shape)

def new(z,c):
    df=parquet(z,c+'/predictions')
    with np.load(io.BytesIO(z.read(c+'/members.npz')),allow_pickle=False) as m:
        dates=m['dates']
        tickers=m['tickers']
        counts=m['counts']
        assert m['variants'].tolist()==NAMES and m['seeds'].tolist()==SEEDS
        pred=m['pred'].astype(float).mean(1)
    idx=pd.MultiIndex.from_product([dates,tickers],names=['date','ticker'])
    assert df.set_index(['date','ticker']).index.equals(idx) and (df.news_session<df.date).all()
    assert np.array_equal(counts.ravel(),df.new_events)
    for j,v in enumerate(NAMES):
        np.testing.assert_allclose(pred[j].ravel(),df[v],atol=1e-12,rtol=0)
        if j:np.testing.assert_allclose(np.where(counts>0,pred[j],pred[0]).ravel(),df['Gate-'+v],atol=1e-12,rtol=0)
    return dates,tickers,pred,counts,df.actual.to_numpy(float).reshape(counts.shape)

def assemble(bars,dates,tickers,pred,counts,actual):
    assert len(tickers)==30 and len(set(tickers))==30 and (dates[1:]>dates[:-1]).all()
    assert pred.shape==(3,len(dates),30) and (pred>0).all() and np.isfinite(pred).all()
    assert (counts>=0).all() and (counts==np.floor(counts)).all()
    days=np.array(sorted(bars.date.unique()),dtype=str)
    first=days.searchsorted(dates[0])
    assert first>=23 and np.array_equal(days[first:first+len(dates)],dates)
    idx=pd.MultiIndex.from_product([days[first-23:first+len(dates)],tickers],names=['date','ticker'])
    a=bars.set_index(['date','ticker'],verify_integrity=True).reindex(idx)
    if 'is_imputed' in a:a.loc[a.is_imputed.fillna(False),['open','high','low','close','volume']]=np.nan
    x=a[['open','high','low','close','volume']].to_numpy(float).reshape(-1,30,5)
    valid=np.isfinite(x).all(2)
    assert (valid|np.isnan(x).all(2)).all() and (x[valid]>0).all()
    o,h,l,cl,vol=x.transpose(2,0,1)
    assert ((h[valid]>=np.maximum(o,cl)[valid])&(l[valid]<=np.minimum(o,cl)[valid])).all()
    gk=np.sqrt(np.maximum(0,.5*np.log(h/l)**2-(2*np.log(2)-1)*np.log(cl/o)**2))
    np.testing.assert_allclose(gk[23:].astype('float32'),actual,rtol=1e-5,atol=1e-8,equal_nan=True)
    assert np.array_equal(valid[23:],np.isfinite(actual))
    return dict(dates=dates.astype('U10'),tickers=tickers.astype('U8'),bars=x,pred=pred,count=counts.astype('int16'))

def package(downloads):
    old=downloads/'VieVolatility-ST-GAT-Final-Results.zip'
    result=downloads/'VieVolatility-Event-Gated-Results.zip'
    snapshot=DIST/'VieVolatility-Event-Gated-Inputs.zip'
    data={}
    fingerprints={p.name:sha(p.read_bytes()) for p in [old,result]}
    with ZipFile(old) as z,ZipFile(result) as r,ZipFile(snapshot) as s:
        assert json.loads(z.read('protocol.json'))==json.loads(r.read('prior.json'))
        manifest=s.read('event_gated_manifest.json')
        assert sha(manifest)==json.loads(r.read('run.json'))['inputs']
        assert sha(s.read('bars.parquet'))==json.loads(manifest)['bars.parquet']
        fingerprints['bars_2026']=sha(s.read('bars.parquet'))
        fresh=parquet(s,'bars')
        for c in COHORTS:
            path=ROOT/('data/preperiod' if c=='preperiod' else 'data')/'processed/market_ohlcv_vol.parquet'
            fingerprints[c+'_2025']=sha(path.read_bytes())
            history=pd.read_parquet(path).rename(columns={'trading_date':'date'})
            history['date']=history.date.astype(str)
            for year,frame,info in [(2025,history,prior(z,c)),(2026,fresh,new(r,c))]:
                block=assemble(frame,*info)
                assert len(block['dates'])=={2025:212,2026:233}[year]
                print(c,year,block['dates'][0],block['dates'][-1],int(np.isnan(block['bars'][23:,:,0]).sum()),'missing')
                data.update({f'{c}_{year}_{k}':v for k,v in block.items()})
            assert np.array_equal(data[c+'_2025_tickers'],data[c+'_2026_tickers'])
    packed=io.BytesIO()
    # Keep the arrays uncompressed here so XZ can share a dictionary across both baskets.
    np.savez(packed,**data,sources=np.asarray(json.dumps(fingerprints,sort_keys=True)))
    return packed.getvalue()

if __name__=='__main__':print(len(package(Path.home()/'Downloads')))
