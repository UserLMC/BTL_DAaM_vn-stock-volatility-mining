"""Reconcile archived F positions and decompose exposure changes without replaying models."""
from pathlib import Path
from zipfile import ZipFile
import base64, io, hashlib, json, lzma, sys
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
def sha(x):return hashlib.sha256(x).hexdigest()
def check(a,b,tol=1e-7):
    np.testing.assert_allclose(a,b,rtol=1e-9,atol=tol,equal_nan=True)

def raw_data():
    book=json.loads((ROOT/'dist/VieVolatility-Risk-Portfolio.ipynb').read_text())
    parts=[''.join(c['source']).split('"""')[1] for c in book['cells'] if c['id'].startswith('data-')]
    return lzma.decompress(base64.b85decode(''.join(''.join(parts).split())))

def decompose(r,prior,held,opening,overnight,intra,fee,names):
    # Units of exposure are VND invested per VND of previous close NAV.
    # Link arithmetic daily differences with common logarithmic factors.
    j,k,ref=[names.index(s) for s in ['P6_VT','P6_FIXED','P6']]
    u,v=r[:,j],r[:,k]
    a,b=np.log1p(u),np.log1p(v)
    weights=np.divide(a-b,u-v,out=1/(1+v),where=abs(u-v)>1e-10)
    weights*=100*(np.exp(a.sum())-np.exp(b.sum()))/(a.sum()-b.sum())
    parts={}
    for key,assets,pnl in [('night',held,overnight),('session',opening,intra)]:
        unit=np.divide(pnl[:,ref],assets[:,ref],out=np.zeros(len(r)),where=assets[:,ref]>0)
        dx=assets[:,j]/prior[:,j]-assets[:,k]/prior[:,k]
        mean=dx[1:].mean() if key=='night' else dx.mean()
        parts[key+'_average']=unit*mean
        parts[key+'_timing']=unit*(dx-mean)
        parts[key+'_mix']=pnl[:,j]/prior[:,j]-pnl[:,k]/prior[:,k]-unit*dx
    parts['fees']=fee[:,k]/prior[:,k]-fee[:,j]/prior[:,j]
    check(sum(parts.values()),u-v,1e-11)
    df=pd.DataFrame(parts).mul(weights,axis=0)
    df['linked_pp']=df.sum(axis=1)
    check(df.linked_pp.sum(),100*(np.prod(1+u)-np.prod(1+v)))
    return df

def bootstrap(r,names,config,cohort,period):
    # Lightweight cross-check using block sums instead of daily resampled arrays.
    n=len(r)
    pairs=config['comparisons']
    unique=sorted(set(sum(pairs,[])))
    r=r[:,[names.index(k) for k in unique]]
    draws=config['bootstrap']
    out=[]
    for block in (5,10,20):
        m,q=divmod(n,block)
        starts=np.random.default_rng(config['seed']).integers(n,size=(draws,m+bool(q)))
        def total(x):
            def sumblock(length):
                return sum(np.roll(x,-i,axis=0) for i in range(length))
            ans=sumblock(block)[starts[:,:m]].sum(1)
            if q:ans+=sumblock(q)[starts[:,-1]]
            return ans
        vol=100*np.sqrt(252*np.maximum(0,total(r*r)-total(r)**2/n)/(n-1))
        ret=100*np.expm1(total(np.log1p(r)))
        for metric,sim,pop in [('volatility',vol,100*r.std(0,ddof=1)*np.sqrt(252)),('return',ret,100*((1+r).prod(0)-1))]:
            for s,b in pairs:
                i,j=unique.index(s),unique.index(b)
                delta=pop[i]-pop[j]
                dist=sim[:,i]-sim[:,j]
                low,high=np.quantile(dist,[.025,.975])
                p=(1+(abs(dist-delta)>=abs(delta)).sum())/(draws+1)
                out.append([period,cohort,metric,block,s,b,delta,low,high,p])
    return out

def audit(path):
    z=ZipFile(path)
    files=json.loads(z.read('checksums.json'))
    assert z.testzip() is None and len(z.namelist())==len(files)+1==36
    assert set(files)==set(z.namelist())-{'checksums.json'}
    for f,h in files.items():
        assert sha(z.read(f))==h
        if f.endswith('.py'):
            assert z.read(f)==(ROOT/'kaggle'/('portfolio' if f=='engine.py' else 'risk')/f).read_bytes()
    cfg=json.loads(z.read('protocol.json'))
    assert not cfg['simulated'] and cfg['price_anchor_rows']==20
    raw=raw_data()
    assert sha(raw)==cfg['input_sha256']
    data=np.load(io.BytesIO(raw),allow_pickle=False)
    def read(f):return pd.read_csv(io.BytesIO(z.read(f+'.csv')))
    a,b,t,s=[read(k) for k in ['scenarios','comparison','tests','screen']]
    assert (len(a),len(b),len(t),len(s))==(1144,104,240,40)
    assert not a.duplicated(['period','cohort','strategy','scenario']).any()
    pd.testing.assert_frame_equal(a.query('scenario=="main"').reset_index(drop=True),b)
    ui=pd.DataFrame(json.loads(z.read('dashboard.json'))['rows'])
    ui.period=ui.period.astype(int)
    pd.testing.assert_frame_equal(ui,a,rtol=1e-8,atol=1e-8,check_dtype=False)
    e=pd.read_csv(io.StringIO(data['e_anchor'].item()))
    rows=[]; months=[]; plots=[]; impacts=[]; stats=[]; risks=[]
    capital=cfg['initial']
    for (c,y),frame in b.groupby(['cohort','period']):
        key=f'{c}_{y}'
        book=np.load(io.BytesIO(z.read(key+'/ledger.npz')),allow_pickle=False)
        daily=read(key+'/daily')
        names=book['strategies'].tolist()
        ticks=book['tickers']
        dates=book['dates']
        assert names==cfg['strategies'] and len(names)==25
        np.testing.assert_array_equal(ticks,data[key+'_tickers'])
        np.testing.assert_array_equal(dates,data[key+'_dates'])
        assert len(daily)==len(names)*len(dates)
        def values(col):
            return daily.pivot(index='date',columns='strategy',values=col).loc[dates,names].values
        bars=data['bars_'+str(y)][np.searchsorted(data['symbols'],ticks)].transpose(1,0,2)
        mark=pd.DataFrame(np.where(bars[:,:,3]<0,np.nan,bars[:,:,3]/100)).ffill().values
        cl=mark[23:];prev=mark[22:-1]
        missing=bars[23:,:,0]<0
        op=np.where(missing,prev,bars[23:,:,0]/100)
        trades=book['trades_vnd']
        assert not (trades*missing[:,None,:]).any()
        shares=np.cumsum(trades/op[:,None,:],axis=0)
        fees=np.abs(trades).sum(2)*.001
        cash=capital-np.cumsum(trades.sum(2)+fees,axis=0)
        assert cash.min()>-.01 and shares.min()>-1e-6
        start_qty=np.zeros_like(shares);start_qty[1:]=shares[:-1]
        held=(start_qty*prev[:,None,:]).sum(2)
        opening=(shares*op[:,None,:]).sum(2)
        overnight=(start_qty*(op-prev)[:,None,:]).sum(2)
        intra=(shares*(cl-op)[:,None,:]).sum(2)
        nav=(shares*cl[:,None,:]).sum(2)+cash
        prior=np.vstack([np.full(len(names),capital),nav[:-1]])
        cp=100*cash/(opening+cash)
        w=shares*op[:,None,:]/(opening+cash)[:,:,None]
        check(w,book['open_weights'])
        check(nav,prior+overnight+intra-fees,.001)
        r=nav/prior-1
        dd=100*(1-nav/np.maximum.accumulate(np.maximum(capital,nav),axis=0))
        turnover=abs(trades).sum(2)/(prior+overnight)
        for field,x in [('fee',fees),('nav',nav),('overnight_vnd',overnight),('intraday_vnd',intra),
                        ('cash_pct',cp),('drawdown_pct',-dd),('turnover',turnover),('net',r)]:
            check(x,values(field),1e-4 if field.endswith('vnd') or field=='nav' else 1e-7)
        panel=frame.set_index('strategy').loc[names]
        risk=r.std(axis=0,ddof=1)*np.sqrt(252)
        for field,x in [('end_nav',nav[-1]),('fee_vnd',fees.sum(0)),('net_pct',(nav[-1]/capital-1)*100),
                ('vol_pct',risk*100),('mean_cash_pct',cp.mean(0)),('max_dd_pct',dd.max(0)),
                ('sharpe',np.divide(r.mean(0)*252,risk,out=np.full_like(risk,np.nan),where=risk>1e-12))]:
            check(panel[field].values,x)
        idx=data['index_'+str(y)]
        check(values('VNINDEX_nav')[:,0],idx[:,1]/idx[0,0]*capital)
        previous=e[(e.cohort==c)&(e.year==y)].set_index('strategy').loc[names[:5]]
        check(previous.end_nav,nav[-1,:5],.01)
        check(previous.fee_vnd,fees.sum(0)[:5],.01)
        stats.extend(bootstrap(r,names,cfg,c,y))
        for j,source in enumerate(book['volatility_sources']):
            for method in ['VT','MV','RP']:
                col=names.index(source+'_'+method)
                fc=book['forecast_risk'][:,book['methods'].tolist().index(method),j]
                budget=np.minimum(1,cfg['target']/fc)
                check(budget,book['targets'][:,col].sum(1))
                risks.append(dict(cohort=c,period=y,strategy=names[col],full_days=int((budget==1).sum()),
                    projected_full_rms_pct=100*np.sqrt((fc**2).mean()),
                    projected_budget_rms_pct=100*np.sqrt(((budget*fc)**2).mean()),
                    realized_vol_pct=100*risk[col],above_target_pp=100*(risk[col]-cfg['target'])))
        n_tail=int(np.ceil(len(r)*.05))
        for j,name in enumerate(names):
            rows.append(dict(period=y,cohort=c,strategy=name,worst_day_pct=100*r[:,j].min(),
                             tail_n=n_tail,tail_mean_pct=100*np.sort(r[:,j])[:n_tail].mean(),
                             cash_below_001pct=int((cp[:,j]<.001).sum()),peak_cash_pct=cp[:,j].max(),
                             max_turnover_after_start_pct=100*turnover[1:,j].max(),
                             days_over_10pct_position=int((w[:,j,:].max(1)>.10000001).sum()),
                             cash_gap_abs_pp=np.abs(cp[:,j]-(100-100*book['targets'][:,j].sum(1))).mean()))
        mon=pd.Series(dates).str[:7]
        returns=(1+pd.DataFrame(r,columns=names)).groupby(mon).prod().sub(1)*100
        returns['VT_cash_pct']=pd.Series(cp[:,names.index('P6_VT')]).groupby(mon).mean()
        months.append(returns.rename_axis('month').reset_index().assign(cohort=c))
        effects=decompose(r,prior,held,opening,overnight,intra,fees,names)
        impacts.append(effects.assign(date=dates,cohort=c,period=y))
        if y==2026:
            track=pd.DataFrame(nav[:,:],columns=names).assign(date=dates,cohort=c,VNINDEX=values('VNINDEX_nav')[:,0])
            track['VT_cash_pct']=cp[:,names.index('P6_VT')]
            plots.append(track)
    keys=['period','cohort','metric','block','strategy','baseline']
    ref=pd.DataFrame(stats,columns=keys+['delta_pp','lo95_pp','hi95_pp','p']).set_index(keys)
    for col in ref:check(ref[col],t.set_index(keys).loc[ref.index,col],1e-7)
    for _,group in t.groupby(['period','block']):
        p=group.sort_values('p')
        check(np.minimum(1,np.maximum.accumulate(p.p.values*np.arange(len(p),0,-1))),p.p_holm)
    for row in s.itertuples():
        m=a[(a.cohort==row.cohort)&(a.period==row.period)].pivot(index='scenario',columns='strategy',values='vol_pct')
        ok=(m[row.strategy]<m[row.baseline]).sum()
        assert ok==row.lower_vol_scenarios and bool(row.passes)==bool(ok==11 and row.delta_vol_pp<0 and row.vol_p_holm<.05 and row.delta_return_pp>=0)
    for name,frame in [('comparison',b),('scenarios',a),('screen',s),('tests',t),('tail',pd.DataFrame(rows)),
                       ('monthly',pd.concat(months)),('risk_budget',pd.DataFrame(risks)),('timing',pd.concat(impacts)),('nav_2026',pd.concat(plots))]:
        frame.to_csv(OUT/(name+'.csv'),index=False,float_format='%.12g')
    print('Verified ledger entries',len(names)*(212+233)*2,'tests',len(stats))
    print(pd.concat(impacts).groupby(['cohort','period']).sum(numeric_only=True).round(5).to_string())
    print(pd.DataFrame(rows).query("period==2026 and cohort=='preperiod' and strategy in ['P6_VT','P6_FIXED','P6_COST','P6_MV','P6','P1']").round(4).to_string(index=False))
if __name__=='__main__':audit(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads/VieVolatility-Risk-Results.zip')
