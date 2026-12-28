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

def audit(data,out):
    reports=[]; alerts=[]; changes=[]
    for y in (2025,2026):
        for c in ('preperiod','study'):
            p=panel(data,c,y)
            a,b=p['bars'],p['other']
            start=23
            for j,t in enumerate(p['tickers']):
                u,v=a[:,j],b[:,j]
                close=pd.DataFrame({'E':u[:,3],'V':v[:,3]}).ffill().values
                ret=close[1:]/close[:-1]-1
                diff=np.r_[np.nan,10000*abs(ret[:,0]-ret[:,1])]
                intraday=10000*abs(u[:,3]/u[:,0]-v[:,3]/v[:,0])
                # Compare relative high/low too. Constant rescaling across vendors cancels.
                span=10000*abs(u[:,1]/u[:,2]-v[:,1]/v[:,2])
                gap=np.r_[np.nan,u[1:,0]/close[:-1,0]-1]
                scale=v[:,3]/p['raw'][:,j]
                adjustment=np.r_[np.nan,pd.Series(scale).ffill().pct_change(fill_method=None).values[1:]]
                subset=slice(start,None)
                valid=np.isfinite(u[:,3])&np.isfinite(v[:,3])
                e_missing=np.isnan(u[:,3])
                v_missing=np.isnan(v[:,3])
                diff[~(valid & np.r_[False,valid[:-1]])]=np.nan
                issue=(diff>50)|(intraday>50)|(span>50)|e_missing|v_missing|(abs(gap)>.100000001)
                reports.append(dict(cohort=c,year=y,ticker=t,sessions=len(p['dates']),matched=valid[subset].sum(),
                    E_missing=e_missing[subset].sum(),zero_volume=p['zero'][subset,j].sum(),invalid=p['invalid'][subset,j].sum(),
                    return_gap_gt50bp=(diff[subset]>50).sum(),intra_gap_gt50bp=(intraday[subset]>50).sum(),
                    range_gap_gt50bp=(span[subset]>50).sum(),max_gap_bp=np.nanmax(diff[subset]),
                    E_pct=100*(close[-1,0]/u[start,0]-1),VND_pct=100*(close[-1,1]/v[start,0]-1),
                    raw_close_to_close_pct=100*(p['raw'][-1,j]/p['raw'][start,j]-1),factor_changes=(abs(adjustment[subset])>.003).sum()))
                for i in np.where(issue & (np.arange(len(issue))>=start))[0]:
                    alerts.append(dict(cohort=c,date=p['full'][i],ticker=t,E_close=u[i,3],VND_close=v[i,3],
                        raw_close=p['raw'][i,j],VND_no_volume=p['zero'][i,j],VND_invalid=p['invalid'][i,j],E_missing=e_missing[i],
                        close_diff_bp=diff[i],intraday_diff_bp=intraday[i],range_diff_bp=span[i],E_overnight_pct=100*gap[i]))
                for i in np.where(abs(adjustment)>.003)[0]:
                    changes.append(dict(ticker=t,date=p['full'][i],raw_close=p['raw'][i,j],adjusted_close=v[i,3],
                                        factor_change_pct=100*adjustment[i],warmup=i<start))
    r=pd.DataFrame(reports)
    r.to_csv(out/'price_audit.csv',index=False)
    pd.DataFrame(alerts).to_csv(out/'price_flags.csv',index=False)
    factors=pd.DataFrame(changes).drop_duplicates()
    factors.to_csv(out/'factor_changes.csv',index=False)
    hints=pd.read_csv(io.StringIO(data['events_csv'].item()))
    associated=[]
    for row in factors.itertuples():
        prev=hints[hints.ticker==row.ticker].copy()
        prev['days_before']=(pd.Timestamp(str(row.date))-pd.to_datetime(prev.published).dt.normalize()).dt.days
        prev=prev[prev.days_before.between(0,30)].copy()
        prev['explicit_match']=pd.to_datetime(prev.explicit_date.str.replace('/','.',regex=False),
                                                format='%d.%m.%Y',errors='coerce').eq(pd.Timestamp(str(row.date)))
        prev['factor_date']=row.date
        associated.append(prev.sort_values(['explicit_match','days_before'],ascending=[False,True]).head(3))
    pd.concat(associated,ignore_index=True).to_csv(out/'action_evidence.csv',index=False)
    source=dict(articles_sha256=data['articles_hash'].item(),phase_E_input=data['e_hash'].item(),phase_E_sources=json.loads(data['sources'].item()),
                vnindex=json.loads(data['index_sources'].item()),vndirect=json.loads(data['references'].item()))
    (out/'sources.json').write_text(json.dumps(source,indent=2))
    return r
