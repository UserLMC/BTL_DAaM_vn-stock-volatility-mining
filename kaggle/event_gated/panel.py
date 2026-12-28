"""Calendar, event availability and causal features. All timestamps are Vietnam local time."""
import bisect, hashlib, unicodedata
import numpy as np
import pandas as pd

FEATURES=['vol_lag1','vol_ma5','vol_ma22','abnormal_volume','rsi_14']
BASELINES=['M0','M1','U-P']

def aligned(news,calendar,strict=False):
    cal=list(calendar)
    assert cal==sorted(set(cal))
    n=news.copy()
    n['effective']=n.published
    if strict:
        if 'seen_local' not in n or n.seen_local.fillna('').eq('').any():
            raise ValueError('Missing first-seen time')
        n['effective']=[max(a,b) for a,b in zip(n.published,n.seen_local)]
    n['id']=[hashlib.sha256((t+'|'+url.split('?')[0]).encode()).hexdigest() for t,url in zip(n.ticker,n.url)]
    n=n.sort_values(['effective','id']).drop_duplicates('id').copy()
    positions=[bisect.bisect_right(cal,t[:10]) if t[11:16]>'14:45' else bisect.bisect_left(cal,t[:10]) for t in n.effective]
    n['source_day']=[cal[i] if i<len(cal) else '' for i in positions]
    n['forecast_day']=[cal[i+1] if i+1<len(cal) else '' for i in positions]
    n['normalized']=[' '.join(unicodedata.normalize('NFC',x).casefold().split()) for x in n.title]
    n['status']=np.where(n.forecast_day.eq(''),'outside',np.where(n.duplicated(['ticker','source_day','normalized']),'repeat','used'))
    a=n[n.status=='used']
    assert (a.forecast_day>a.source_day).all() and (a.source_day>=a.effective.str[:10]).all()
    return n.drop(columns='normalized').reset_index(drop=True)

def market(bars,calendar,tickers):
    idx=pd.MultiIndex.from_product([calendar,tickers],names=['date','ticker'])
    d=bars[bars.ticker.isin(tickers)].set_index(['date','ticker'],verify_integrity=True)
    assert d.index.isin(idx).all()
    cols=['open','high','low','close']
    assert np.isfinite(d[cols+['volume']]).all().all() and (d[cols]>0).all().all() and (d.volume>=0).all()
    assert (d.high>=d[['open','close']].max(axis=1)).all() and (d.low<=d[['open','close']].min(axis=1)).all()
    d=d.reindex(idx)
    valid=d.close.notna()
    assert valid.groupby(level='ticker').mean().min()>.97
    d['close']=d.close.groupby(level='ticker').ffill()
    for k in cols[:-1]:d[k]=d[k].fillna(d.close)
    d['volume']=d.volume.fillna(0.)
    assert d[cols].notna().all().all()
    gk=.5*np.log(d.high/d.low)**2-(2*np.log(2)-1)*np.log(d.close/d.open)**2
    d['sigma_gk']=np.sqrt(gk.clip(lower=0))
    parts=[]
    for tk in tickers:
        s=d.xs(tk,level='ticker')
        lag=s.sigma_gk.shift(1)
        volume=np.log1p(s.volume.shift(1))
        delta=s.close.diff()
        gain=delta.clip(lower=0).rolling(14).mean()
        down=(-delta.clip(upper=0)).rolling(14).mean()
        rsi=(100*gain/(gain+down).replace(0,np.nan)).fillna(50).shift(1)
        parts.append(np.column_stack((lag,lag.rolling(5).mean(),lag.rolling(22).mean(),
                                      volume-volume.rolling(20).mean(),rsi)))
    shape=(len(calendar),len(tickers))
    return np.stack(parts,axis=1).astype('float32'),d.sigma_gk.to_numpy('float32').reshape(shape),valid.to_numpy().reshape(shape)

def daily(rows,dates,tickers):
    cols=[f'p{i}' for i in range(8)]
    a=rows[rows.ticker.isin(tickers)&rows.forecast_day.isin(dates)]
    assert a.id.is_unique and len(a) and (a.status=='used').all()
    assert (a.source_day<a.forecast_day).all() and a[cols].notna().all().all()
    assert ((a[cols]>=0)&(a[cols]<=1)).all().all()
    g=a.groupby(['forecast_day','ticker'])
    idx=pd.MultiIndex.from_product([dates,tickers])
    shape=(len(dates),len(tickers))
    count=g.size().reindex(idx,fill_value=0).to_numpy().reshape(shape)
    assert count.sum()==len(a)
    x=np.zeros((3,*shape,58),np.float32)
    x[1:,:,:,0]=np.log1p(count)
    x[2,:,:,9:17]=g[cols].mean().reindex(idx,fill_value=0).to_numpy().reshape(*shape,8)
    return x,count

def combine(pred,count):
    # [branch, seed, day, ticker] -> [branch, day, ticker]
    assert pred.shape==(3,5,*count.shape) and (pred>0).all() and np.isfinite(pred).all()
    mean=pred.astype('float64').mean(axis=1)
    return np.concatenate([mean,np.where(count[None]>0,mean[1:],mean[0])],axis=0)
