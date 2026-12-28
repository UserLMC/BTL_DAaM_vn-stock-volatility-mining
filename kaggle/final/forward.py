"""Templates and prospective validation. Reads data only, never runs uploaded code."""
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd

SIGNALS=['date','ticker','published_at','received_at','forecast_at','source_version','P2','P3','P4','fresh']
PRICES=['date','ticker','open','high','low','close','volume','vnindex_open','vnindex_close','actions_checked']
SEALS=['date','sha256','sealed_at','open_at','receipt']

def digest(g):
    return sha256(g[SIGNALS].sort_values('ticker').to_csv(index=False,lineterminator='\n').encode()).hexdigest()

def seal(path):
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    for date,g in df.groupby('date'):
        if len(g)!=30 or g.ticker.nunique()!=30:raise ValueError('Expected 30 tickers')
        print(date,digest(g))

def prepare(root,out,tickers,asof=None):
    files=[('forward_signals.csv',SIGNALS),('forward_prices.csv',PRICES),('forward_seals.csv',SEALS)]
    found=[]
    for name,cols in files:
        pd.DataFrame(columns=cols).to_csv(out/('template_'+name),index=False)
        paths=list(root.rglob(name)) if root.exists() else []
        if len(paths)>1:raise ValueError('Duplicate '+name)
        if paths:found.append(pd.read_csv(paths[0],dtype=str,keep_default_na=False))
    pd.DataFrame({'ticker':tickers}).to_csv(out/'forward_universe.csv',index=False)
    if not found:return None
    if len(found)!=3:raise ValueError('Need all three CSV files')
    sig,bars,seals=found
    for frame,(_,cols) in zip(found,files):
        assert list(frame)==cols
        assert pd.to_datetime(frame.date,format='%Y-%m-%d').dt.strftime('%Y-%m-%d').eq(frame.date).all()
    dates=sorted(sig.date.unique())
    assert len(dates)==126 and dates[0]>'2026-12-25'
    full=sorted(bars.date.unique())
    now=pd.Timestamp.now(tz='Asia/Ho_Chi_Minh') if asof is None else asof
    assert pd.Timestamp(dates[-1]+' 15:30',tz='Asia/Ho_Chi_Minh')<=now, 'Future period has not closed'
    assert (pd.to_datetime(full).weekday<5).all(), 'Unexpected weekend'
    assert len(full)==149 and full[23:]==dates and sorted(seals.date)==dates
    for df,ds in [(sig,dates),(bars,full)]:
        assert set(df.ticker)==set(tickers) and len(df)==30*len(ds) and not df.duplicated(['date','ticker']).any()
    def timestamp(x):
        assert x.str.contains(r'(?:Z|[+-]\d\d:\d\d)$',regex=True).all()
        return pd.to_datetime(x,utc=True,format='mixed')
    sealed=seals.set_index('date').loc[dates]
    assert sealed.receipt.str.strip().ne('').all() and sealed.receipt.is_unique
    ts=timestamp(sealed.sealed_at)
    op=timestamp(sealed.open_at)
    assert (ts<op).all() and op.dt.tz_convert('Asia/Ho_Chi_Minh').dt.strftime('%Y-%m-%d').tolist()==dates
    assert (op.dt.tz_convert('Asia/Ho_Chi_Minh').dt.strftime('%H:%M:%S')<='09:00:00').all()
    for date,g in sig.groupby('date'):
        assert digest(g)==sealed.at[date,'sha256'] and g.source_version.str.strip().ne('').all()
        pub,recv,issued=[timestamp(g[k]) for k in ['published_at','received_at','forecast_at']]
        assert (issued>pd.Timestamp(full[full.index(date)-1]+' 14:45',tz='Asia/Ho_Chi_Minh')).all()
        assert ((pub<=recv)&(recv<=issued)&(issued<=ts.at[date])).all()
    assert bars.actions_checked.eq('1').all() and sig.fresh.isin(['0','1']).all()
    def matrix(df,days,cols):
        order=pd.MultiIndex.from_product([days,tickers])
        a=df.set_index(['date','ticker']).loc[order,cols].to_numpy(float).reshape(len(days),30,len(cols))
        assert np.isfinite(a).all()
        return a
    x=matrix(bars,full,PRICES[2:7])
    assert (x[:,:,:4]>0).all() and (x[:,:,4]>=0).all()
    o,h,l,c,v=x.transpose(2,0,1)
    assert (h>=np.maximum(o,c)).all() and (l<=np.minimum(o,c)).all() and (v[0]>0).all()
    x[v==0]=np.nan
    idx=matrix(bars,full,PRICES[7:9])[23:]
    assert (idx>0).all() and (idx==idx[:,:1]).all()
    m=matrix(sig,dates,['P2','P3','P4','fresh'])
    assert (m[:,:,:3]>0).all()
    return dict(tickers=tickers,dates=np.array(dates),bars=x,pred=m[:,:,:3].transpose(2,0,1),
                count=m[:,:,3],index=idx[:,0])
if __name__=='__main__':
    import sys
    seal(Path(sys.argv[1]))
