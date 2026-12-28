"""F1. Frozen inputs, no requests, no quote substitution on zero matched volume."""
import io,json
import numpy as np
import pandas as pd

def load(raw):
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        return dict(z)

def panel(data,c,y):
    k=f'{c}_{y}_'
    dates=data[k+'dates']
    stocks=data[k+'tickers']
    ix=np.searchsorted(data['symbols'],stocks)
    np.testing.assert_array_equal(data['symbols'][ix],stocks)
    orig=data['bars_'+str(y)][ix].transpose(1,0,2)
    primary=np.where(orig<0,np.nan,orig/np.array([100,100,100,100,1]))
    i=np.searchsorted(data['calendar'],dates[0])
    full=data['calendar'][i-23:i+len(dates)]
    np.testing.assert_array_equal(full[23:],dates)
    v=data['vnd'][ix,i-23:i+len(dates)].transpose(1,0,2).astype(float)
    other=v[:,:,[0,1,2,3,5]].copy()
    o,h,l,cl,vol=other.transpose(2,0,1)
    zero=vol<=0
    invalid=(h<np.maximum(o,cl))|(l>np.minimum(o,cl))|(np.min(other[:,:,:4],axis=2)<=0)
    other[zero|invalid]=np.nan
    for bars in [primary,other]:
        valid=np.isfinite(bars).all(2)
        assert (valid|np.isnan(bars).all(2)).all() and (bars[valid]>0).all()
        o,h,l,cl,_=bars.transpose(2,0,1)
        assert (h[valid]>=np.maximum(o,cl)[valid]).all() and (l[valid]<=np.minimum(o,cl)[valid]).all()
        assert valid[0].all()
    pred=data[k+'pred'].astype(float)/(5*2**32)
    assert pred.shape==(3,len(dates),30) and (pred>0).all()
    return dict(dates=dates,tickers=stocks,bars=primary,other=other,zero=zero,invalid=invalid,raw=v[:,:,4],full=full,
                pred=pred,count=data[k+'count'],index=data['index_'+str(y)])


def history(data,c,y):
    p=panel(data,c,y)
    j=np.searchsorted(data['symbols'],p['tickers'])
    t=np.searchsorted(data['calendar'],p['dates'])
    p['raw_open']=data['raw_open'][j][:,t].T.astype(float)
    p['icb']=data[c+'_icb']
    assert np.all(p['raw_open'][np.isfinite(p['other'][23:,:,0])]>0)
    assert len(set(p['icb']))==11
    assert (p['index']>0).all() and (p['count']>=0).all()
    return p

def cap_weights(root,out,data):
    # Optional dated end-of-day snapshots, never substitute turnover or today's weights.
    cols=['date','ticker','market_cap_vnd','source']
    pd.DataFrame(columns=cols).to_csv(out/'template_market_cap.csv',index=False)
    files=list(root.rglob('market_cap.csv')) if root.exists() else []
    if not files:return None
    assert len(files)==1
    x=pd.read_csv(files[0])
    assert list(x)==cols and x.source.fillna('').str.strip().ne('').all()
    days=set()
    for year in (2025,2026):
        t=np.searchsorted(data['calendar'],data['study_'+str(year)+'_dates'])
        days.update(data['calendar'][t-1])
    table=x.pivot(index='date',columns='ticker',values='market_cap_vnd').loc[sorted(days),data['symbols']]
    assert np.isfinite(table.to_numpy(float)).all() and (table>0).all().all()
    x.to_csv(out/'cap_sources.csv',index=False)
    return table
