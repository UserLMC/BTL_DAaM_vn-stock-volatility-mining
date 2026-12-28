import numpy as np
import pandas as pd
from core import START

PRIMARY=['M0','M1','C','U-P','U-S','W-S']
NAMES=PRIMARY+['U-P_context','U-S_context','W-S_context']
SEEDS=[42,123,2026,2027,3407]
WIDTH=58
TEST='2025-03-01'

def boundaries(dates,source):
    dates=np.asarray(dates,dtype=str)
    source=np.asarray(source,dtype=str)
    assert (source<dates).all() and (dates[1:]>dates[:-1]).all() and (source[1:]==dates[:-1]).all()
    start=int(np.searchsorted(source,START))+9
    cuts=np.searchsorted(dates,['2024-09-01','2024-11-01','2025-01-01',TEST]).tolist()
    assert start<cuts[0] and all(i<j for i,j in zip(cuts,cuts[1:]+[len(dates)]))
    return start,list(zip(cuts,cuts[1:]))

def events(rows,calendar):
    """Use the next session after the first eligible source session, even for revised text."""
    cal=np.asarray(calendar,dtype=str)
    assert (cal[1:]>cal[:-1]).all()
    d=rows.copy()
    assert not d.calibration.any() and d.id.is_unique and (d.day>=START).all()
    assert d.day.isin(cal).all()
    d['available']=[max(day,pub[:10],mod[:10]) for day,pub,mod in zip(d.day,d.published,d.modified)]
    d['late']=d.modified.str[:10]>d.day
    d['source_day']=np.append(cal,'')[np.searchsorted(cal,d.available.to_numpy(str))]
    d['forecast_day']=np.append(cal[1:],'')[np.searchsorted(cal,d.available.to_numpy(str)).clip(max=len(cal)-1)]
    d=d.sort_values(['available','published','id'])
    titles,documents=set(),set()
    reason=[]
    for r in d.itertuples():
        title=(r.ticker,r.source_day,' '.join(r.title.casefold().split()))
        hashes={(r.ticker,h) for h in r.pdf_hashes.split('|') if h}
        if not r.published or not r.title.strip():reason.append('missing')
        elif not r.forecast_day:reason.append('outside')
        elif title in titles:reason.append('title_repeat')
        elif hashes and hashes<=documents:reason.append('pdf_repeat')
        else:
            assert r.available<=r.source_day<r.forecast_day
            reason.append('used')
            titles.add(title)
            documents.update(hashes)
    d['status']=reason
    return d

def daily(rows,source,tickers):
    idx=pd.MultiIndex.from_product([source,tickers])
    assert rows.ticker.isin(tickers).all() and rows.source_day.isin(source).all()
    g=rows.groupby(['source_day','ticker'])
    def shaped(x):
        return x.reindex(idx,fill_value=0).to_numpy(dtype=np.float32).reshape(len(source),len(tickers),-1)
    count=shaped(g.size())
    assert count.sum()==len(rows)>0
    out=np.zeros((len(NAMES),len(source),len(tickers),WIDTH),np.float32)
    out[1:,:,:,:1]=np.log1p(count)
    for j,name in enumerate(NAMES[2:],2):
        view='context' if name.endswith('_context') else 'title'
        def mean(kind):
            return shaped(g[[f'{name[0]}_{view}_{kind}{i}' for i in range(8)]].mean())
        out[j,:,:,9:17]=mean('p')
        if name=='C':out[j,:,:,1:9]=mean('s')
        elif '-S' in name:
            for offset,kind in [(1,'s'),(17,'i')]:
                x=mean(kind)
                for i in (0,7):out[j,:,:,offset+i]=x[:,:,i]
    assert np.isfinite(out).all()
    return out

def rms(x,first,end):
    # Scale only active observations. Preserve zero for missing news and masked channels.
    a=x[first:end].astype(float)
    active=a[:,:,0]>0
    if not active.any():return np.ones(x.shape[-1],np.float32)
    scale=np.sqrt(np.mean(a[active]**2,axis=0))
    return np.where(scale<1e-6,1,scale).astype(np.float32)

def choose(history):
    keys=['variant','epoch','fold','seed']
    expected=pd.MultiIndex.from_product([NAMES,range(1,41),range(3),SEEDS],names=keys)
    assert history.set_index(keys).index.sort_values().equals(expected.sort_values())
    cols=['qlike','rmse','mae']
    assert np.isfinite(history[cols]).all().all()
    m=history.groupby(keys[:2],as_index=False)[cols].mean()
    epoch=m[m.variant=='M0'].sort_values(['qlike','rmse','epoch']).epoch.iloc[0]
    return m[m.epoch==epoch].sort_values(['qlike','rmse','variant']).reset_index(drop=True)
