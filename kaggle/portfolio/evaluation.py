"""E3-E4. Inference uses only the pre-specified net volatility contrasts."""
import numpy as np
import pandas as pd
from engine import STRATEGIES,LABELS,CONTRASTS,ANNUAL,CAPITAL,BASIS

def ratio(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>1e-14)

def drawdown(nav):
    return nav/np.maximum.accumulate(np.maximum(nav,CAPITAL),axis=0)-1

def metrics(book):
    r=book['net']
    n=len(r)
    wealth=book['nav']
    vol=r.std(axis=0,ddof=1)*np.sqrt(ANNUAL)
    mean=r.mean(0)*ANNUAL
    downside=np.sqrt(np.mean(np.minimum(0.,r)**2,axis=0)*ANNUAL)
    mdd=-drawdown(wealth).min(0)
    end=wealth[-1]/CAPITAL
    cagr=end**(ANNUAL/n)-1
    gross=np.prod(1+book['gross'],axis=0)-1
    cols=dict(strategy=STRATEGIES,name=LABELS,sessions=n,end_nav=wealth[-1],
              net_return_pct=100*(end-1),gross_return_pct=100*gross,cagr_pct=100*cagr,
              volatility_pct=100*vol,sharpe=ratio(mean,vol),sortino=ratio(mean,downside),
              drawdown_pct=100*mdd,calmar=ratio(cagr,mdd),turnover_daily_pct=100*book['turnover'].mean(0),
              total_turnover=book['turnover'].sum(0),fee_vnd=book['fee'].sum(0),fee_drag_pp=100*(1+gross-end),
              overnight_pct=100*(np.prod(1+book['overnight'],axis=0)-1),
              intraday_pct=100*(np.prod(1+book['intraday'],axis=0)-1),
              max_weight_close_pct=100*book['max_weight'].max(0),
              max_weight_open_pct=100*book['max_open_weight'].max(0),
              stale_days=(book['stale_value']>0).sum(0),limit_hit_days=book['limited'].sum(0),end_cash=book['cash'][-1])
    return pd.DataFrame(cols)

def holm(values):
    p=np.asarray(values,float)
    order=np.argsort(p)
    out=np.empty_like(p)
    out[order]=np.minimum(1.,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return out

def paired(r,c,year,block=10,draws=5000):
    """Circular paired bootstrap of the net return series, including cross-day dependence."""
    assert len(r)>block and r.shape[1]==8 and np.isfinite(r).all()
    n=len(r)
    rng=np.random.default_rng(42)
    sim=[]
    for start in range(0,draws,250):
        s=rng.integers(n,size=(min(250,draws-start),(n+block-1)//block))
        idx=((s[:,:,None]+np.arange(block))%n).reshape(len(s),-1)[:,:n]
        sample=r[idx][:,:,[6,2,5,7]]
        sim.append(sample.std(axis=1,ddof=1)*np.sqrt(ANNUAL)*100)
    sim=np.concatenate(sim)
    actual=np.std(r,axis=0,ddof=1)*np.sqrt(ANNUAL)*100
    rows=[]
    for j,base in enumerate(CONTRASTS,1):
        k=STRATEGIES.index(base)
        delta=actual[6]-actual[k]
        boot=sim[:,0]-sim[:,j]
        lo,hi=np.quantile(boot,[.025,.975])
        p=(1+np.sum(np.abs(boot-delta)>=abs(delta)))/(draws+1)
        rows.append(dict(cohort=c,year=year,block=block,draws=draws,strategy='P6',baseline=base,
                         delta_vol_pp=delta,lo95_pp=lo,hi95_pp=hi,p=p,
                         family='primary_2026' if year==2026 and block==10 else 'sensitivity'))
    return pd.DataFrame(rows)

def corrections(df):
    df=df.copy()
    df['p_holm']=df.groupby(['year','block']).p.transform(lambda x:holm(x.values))
    df['lower_risk']=(df.delta_vol_pp<0)&(df.p_holm<.05)
    return df

def crossings(x,y):
    """All in-grid zero crossings. Outside-grid results are reported as bounds only."""
    if np.allclose(y,0,atol=1e-12):return 'equal',np.nan,0
    hits=list(x[y==0])
    for i in np.where(y[:-1]*y[1:]<0)[0]:
        hits.append(x[i]-y[i]*(x[i+1]-x[i])/(y[i+1]-y[i]))
    if hits:return ('crosses' if len(hits)==1 else 'multiple'),min(hits),len(hits)
    return ('positive_all' if min(y)>0 else 'negative_all'),np.nan,0

def break_even(summary):
    rows=[]
    standard=summary[(summary.delay==0)&(summary.liquidity=='unlimited')]
    for (c,year,freq),group in standard.groupby(['cohort','year','frequency']):
        mat=group.pivot(index='bps',columns='strategy',values='net_return_pct').sort_index()
        for v in STRATEGIES:
            for b in (['cash']+CONTRASTS if v=='P6' else ['cash']):
                gap=mat[v].values-(0. if b=='cash' else mat[b].values)
                status,bps,n=crossings(mat.index.values,gap)
                rows.append(dict(cohort=c,year=year,frequency=freq,strategy=v,baseline=b,
                                 status=status,first_approx_bps=bps,crossings=n))
    return pd.DataFrame(rows)

def decisions(summary,tests):
    rows=[]
    for t in tests[(tests.year==2026)&(tests.block==10)].itertuples():
        s=summary[(summary.cohort==t.cohort)&(summary.year==t.year)]
        def difference(freq,fee,delay=0,liquidity='unlimited'):
            m=s[(s.frequency==freq)&(s.bps==fee)&(s.delay==delay)&(s.liquidity==liquidity)].set_index('strategy')
            assert len(m)==len(STRATEGIES)
            return m.loc['P6',['volatility_pct','net_return_pct','drawdown_pct','sharpe']].astype(float)-m.loc[t.baseline,['volatility_pct','net_return_pct','drawdown_pct','sharpe']].astype(float)
        v,g,dd,sr=difference('daily',BASIS)
        assert np.isclose(v,t.delta_vol_pp)
        stresses=[difference('weekly',BASIS),difference('daily',20),difference('daily',BASIS,1),
                  difference('daily',BASIS,0,'1pct_ADV20')]
        rows.append(dict(cohort=t.cohort,baseline=t.baseline,delta_vol_pp=v,delta_net_pp=g,
                         delta_drawdown_pp=dd,delta_sharpe=sr,p_holm=t.p_holm,lower_risk=t.lower_risk,
                         weekly_vol_pp=stresses[0].volatility_pct,high_cost_vol_pp=stresses[1].volatility_pct,
                         delayed_vol_pp=stresses[2].volatility_pct,limited_vol_pp=stresses[3].volatility_pct,
                         robust_risk=all(x.volatility_pct<0 for x in stresses),
                         passes_screen=bool(t.lower_risk and g>=0 and all(x.volatility_pct<0 for x in stresses))))
    return pd.DataFrame(rows)
