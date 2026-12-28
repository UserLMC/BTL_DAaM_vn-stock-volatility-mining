"""Prespecified paired contrasts. Calendar blocks keep all stocks and arms together."""
import numpy as np
import pandas as pd
from design import CANDIDATE as A
from engine import CAPITAL

QPAIRS=[('P6','P5'),('P4','P3'),('P6','P2'),('P5','P2')]
PAIRS=[(A,k) for k in ('P5_COST','P1_COST','P2_COST','P6_FIXED','P6_VT','P0','BUY_HOLD','VNINDEX')]+[
       ('P6_FIXED','P5_FIXED'),('P4_FIXED','P3_FIXED'),('P6_SHARED','P5_SHARED'),
       ('P6_FIXED','P1_FIXED'),('P6_VT','P6_FVT'),('P6_VT','P6_FIXED')]
MARGIN=1.0
def holm(p):
    p=np.asarray(p)
    idx=p.argsort()
    a=np.empty_like(p)
    a[idx]=np.minimum(1,np.maximum.accumulate(p[idx]*np.arange(len(p),0,-1)))
    return a

def paired(net,loss,draws):
    n=len(net)
    names=list(net)
    r=net.to_numpy()
    rows=[]
    for block in [5,10,20]:
        rng=np.random.default_rng(42)
        starts=rng.integers(n,size=(draws,(n+block-1)//block))
        ids=((starts[:,:,None]+np.arange(block))%n).reshape(draws,-1)[:,:n]
        count=np.zeros((draws+1,n))
        count[0]=1
        np.add.at(count,(np.arange(draws)[:,None]+1,ids),1)
        mean=count@r/n
        vol=100*np.sqrt(252*np.maximum(0,count@(r*r)-n*mean**2)/(n-1))
        ret=100*np.expm1(count@np.log1p(r))
        def record(metric,x,y,d,margin=None):
            val=d[0]
            z=d[1:]
            lo,hi=np.quantile(z,[.025,.975])
            if margin is None:
                p=(1+np.sum(abs(z-val)>=abs(val)))/(1+draws)
            else:
                p=(1+np.sum(z-val>=val+margin))/(1+draws)
            rows.append(dict(block=block,metric=metric,strategy=x,baseline=y,delta=val,
                             lo95=lo,hi95=hi,p=p,margin_pp=margin))
        q=count@loss/n
        for x,y in QPAIRS:
            record('qlike',x,y,q[:,int(x[1])-2]-q[:,int(y[1])-2])
        for x,y in PAIRS:
            j,k=names.index(x),names.index(y)
            record('return_pp',x,y,ret[:,j]-ret[:,k])
            record('vol_pp',x,y,vol[:,j]-vol[:,k])
            if x==A and y=='P6_FIXED':
                record('noninferiority',x,y,ret[:,j]-ret[:,k],MARGIN)
    return pd.DataFrame(rows)

def stats(p,names,b,cfg):
    cap=cfg.get('capital',CAPITAL)
    ix=p['index']
    assert ix.shape==(len(p['dates']),2) and np.isfinite(ix).all()
    idx=ix[:,1]/ix[0,0]
    ri=idx/np.r_[1.,idx[:-1]]-1
    np.testing.assert_allclose(np.cumprod(1+ri),idx)
    nav=np.column_stack([b['nav'],cap*idx])
    r=np.column_stack([b['net'],ri])
    names=names+['VNINDEX']
    vol=r.std(0,ddof=1)*np.sqrt(252)
    dd=1-nav/np.maximum.accumulate(np.maximum(cap,nav),axis=0)
    tail=np.sort(r,axis=0)[:int(np.ceil(.05*len(r)))]
    rolling=pd.DataFrame(r).rolling(21).std().iloc[20:].to_numpy()*np.sqrt(252)
    target=cfg.get('target',.15)
    frame=dict(strategy=names,sessions=len(r),capital=cap,end_nav=nav[-1],net_pct=100*(nav[-1]/cap-1),
        vol_pct=100*vol,max_dd_pct=100*dd.max(0),es05_loss_pct=-100*tail.mean(0),
        target_gap_pp=100*abs(vol-target),rolling_mae_pp=100*abs(rolling-target).mean(0),
        sharpe=np.divide(r.mean(0)*252,vol,out=np.full_like(vol,np.nan),where=vol>1e-12),
        vs_index_pp=100*(nav[-1]/cap-idx[-1]),tracking_error_pct=100*(r-ri[:,None]).std(0,ddof=1)*np.sqrt(252))
    for k,v in [('fee_vnd',b['fee'].sum(0)),('slippage_vnd',b['slippage'].sum(0)),
                ('daily_turnover_pct',100*b['turnover'].mean(0)),('mean_cash_pct',b['cash_pct'].mean(0)),
                ('max_open_pct',100*b['max_weight'].max(0)),('stale_end_vnd',b['stale_vnd'][-1]),
                ('overnight_vnd',b['overnight_vnd'].sum(0)),('intraday_vnd',b['intraday_vnd'].sum(0)),
                ('pending_end_vnd',b['pending_vnd'][-1])]:
        frame[k]=np.r_[v,np.nan]
    for k in ('cap_breach','forced','over_limit','blocked'):frame[k+'_days']=np.r_[b[k].sum(0),np.nan]
    return pd.DataFrame(frame),pd.DataFrame(r,index=p['dates'],columns=names)

def attribution(frame):
    a=frame.set_index('strategy')
    rows=[]
    for metric in ['net_pct','vol_pct','max_dd_pct','fee_vnd','mean_cash_pct','rolling_mae_pp']:
        x=a[metric]
        v00,v10,v01,v11=x[['P5_COST','P6_B5_COST','P5_B6_COST',A]].to_numpy()
        interaction=v11-v10-v01+v00
        rows.append(dict(metric=metric,sleeve=v10-v00,budget=v01-v00,interaction=interaction,
                         total=v11-v00,shared=x.P6_SHARED-x.P5_SHARED,fixed=x.P6_FIXED-x.P5_FIXED))
    return pd.DataFrame(rows)

def bridge(frame,free):
    a=frame.set_index('strategy').net_pct
    r=free.set_index('strategy').net_pct
    x=dict(basket_vs_index=r.BUY_HOLD-r.VNINDEX,rebalancing=r.P0-r.BUY_HOLD,
           icb_mix=r.SECTOR-r.P0,weighting=r.P6-r.SECTOR,
           exposure=r.P6_VT-r.P6,turnover_control=r.P6_COST-r.P6_VT,
           cost_drag=a.P6_COST-r.P6_COST)
    assert abs(sum(x.values())-(a.P6_COST-a.VNINDEX))<1e-7
    return dict(**x,total_vs_index=a.P6_COST-a.VNINDEX)
