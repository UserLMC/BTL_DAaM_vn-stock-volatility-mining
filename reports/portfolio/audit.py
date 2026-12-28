"""Reconcile Phase E exports with saved fills. No execution of notebook or ZIP code."""
from pathlib import Path
from zipfile import ZipFile
import base64, hashlib, io, json, lzma, sys
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
CAPITAL = 100_000_000
N = 5000

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def embedded():
    notebook = json.loads((ROOT/'dist/VieVolatility-Portfolio-Backtest.ipynb').read_text())
    parts = [''.join(c['source']).split('"""')[1] for c in notebook['cells'] if c['id'].startswith('data-')]
    return lzma.decompress(base64.b64decode(''.join(parts)))

def holm(p):
    v = np.asarray(p)
    idx = np.argsort(v)
    out = np.empty_like(v)
    out[idx] = np.minimum(1, np.maximum.accumulate(v[idx]*np.arange(len(v),0,-1)))
    return out

def bootstrap(r, cohort, original):
    # Summed blocks avoid materializing a 5000 x 233 x 8 daily tensor.
    n = len(r)
    full, rem = divmod(n,10)
    starts = np.random.default_rng(42).integers(n,size=(N,full+bool(rem)))
    def totals(x):
        def windows(length):
            return x[(np.arange(n)[:,None]+np.arange(length))%n].sum(axis=1)
        out = windows(10)[starts[:,:full]].sum(axis=1)
        if rem:
            out += windows(rem)[starts[:,-1]]
        return out
    vol = 100*np.sqrt(252*np.maximum(0.,totals(r*r)-totals(r)**2/n)/(n-1))
    ret = 100*np.expm1(totals(np.log1p(r)))
    rows = []
    for metric, sample, observed in [('vol',vol,100*r.std(0,ddof=1)*np.sqrt(252)),
                                     ('net',ret,100*((1+r).prod(0)-1))]:
        for j in [0,1,2,3,4,5,7]:
            dif = sample[:,6]-sample[:,j]
            delta = observed[6]-observed[j]
            lo,hi = np.quantile(dif,[.025,.975])
            p = (1+(np.abs(dif-delta)>=abs(delta)).sum())/(N+1)
            if metric=='vol' and j in [2,5,7]:
                row = original.loc[(cohort,'P'+str(j))]
                np.testing.assert_allclose([delta,lo,hi,p],row[['delta_vol_pp','lo95_pp','hi95_pp','p']].to_numpy(float),atol=1e-8)
            elif metric=='net':
                rows.append(dict(cohort=cohort,baseline='P'+str(j),delta_net_pp=delta,lo95_pp=lo,hi95_pp=hi,p=p))
    return rows

def audit(path):
    z = ZipFile(path)
    hashes = json.loads(z.read('checksums.json'))
    assert z.testzip() is None and len(set(z.namelist()))==len(z.namelist())==39
    assert set(hashes)==set(z.namelist())-{'checksums.json'}
    for k,v in hashes.items():
        assert digest(z.read(k))==v
        if k.startswith('code/'):
            assert z.read(k)==(ROOT/'kaggle/portfolio'/Path(k).name).read_bytes()
    protocol = json.loads(z.read('protocol.json'))
    raw = embedded()
    assert digest(raw)==protocol['input_sha256']
    inputs = np.load(io.BytesIO(raw),allow_pickle=False)
    assert json.loads(inputs['sources'].item())==protocol['sources']
    def csv(k):
        return pd.read_csv(io.BytesIO(z.read(k+'.csv')))
    b=csv('comparison')
    a=csv('all_scenarios')
    p=csv('paired')
    tests=csv('all_tests')
    assert len(b)==32 and len(a)==672 and len(p)==6 and len(tests)==36
    keys=['cohort','year','strategy','frequency','bps','delay','liquidity']
    assert not a.duplicated(keys).any()
    primary=a.query("frequency=='daily' and bps==10 and delay==0 and liquidity=='unlimited'")
    pd.testing.assert_frame_equal(primary.reset_index(drop=True),b)
    for _,group in tests.groupby(['year','block']):
        np.testing.assert_allclose(holm(group.p),group.p_holm)
    pd.testing.assert_frame_equal(tests[tests.family=='primary_2026'].reset_index(drop=True),p)
    p=p.set_index(['cohort','baseline'])
    exploratory=[]; panel=[]; stocks=[]; calendar=[]
    for (c,y),group in b.groupby(['cohort','year']):
        key=f'{c}_{y}'
        daily=csv(key+'/daily')
        pos=np.load(io.BytesIO(z.read(key+'/positions.npz')),allow_pickle=False)
        tickers=pos['tickers']
        dates=pos['dates']
        names=pos['strategies']
        bars=inputs[key+'_bars']
        assert np.array_equal(tickers,inputs[key+'_tickers']) and np.array_equal(dates,inputs[key+'_dates'])
        assert np.array_equal(pos['events'],inputs[key+'_count'])
        assert len(daily)==len(dates)*8
        def arr(field):
            return daily.pivot(index='date',columns='strategy',values=field).loc[dates,names].values
        marks=pd.DataFrame(bars[:,:,3]).ffill().values
        prev,close=marks[22:-1],marks[23:]
        opening=np.where(pos['available'],bars[23:,:,0],prev)
        trades=pos['trades_vnd']
        assert np.array_equal(pos['available'],np.isfinite(bars[23:,:,0]))
        assert not np.any(trades*np.logical_not(pos['available'])[:,None,:])
        units=np.cumsum(trades/opening[:,None,:],axis=0)
        fees=np.abs(trades)*.001
        cash=CAPITAL-np.cumsum((trades+fees).sum(2),axis=0)
        assert units.min()>-1e-6 and cash.min()>-.01
        before=np.zeros_like(units)
        before[1:]=units[:-1]
        night=before*(opening-prev)[:,None,:]
        day=units*(close-opening)[:,None,:]
        contribution=night+day-fees
        nav=(units*close[:,None,:]).sum(2)+cash
        start=np.vstack([np.full(8,CAPITAL),nav[:-1]])
        np.testing.assert_allclose(start+contribution.sum(2),nav,atol=.001,rtol=0)
        for k,values in [('fee',fees.sum(2)),('nav',nav),('buy',trades.clip(min=0).sum(2)),('sell',-trades.clip(max=0).sum(2)),('cash',cash)]:
            np.testing.assert_allclose(arr(k),values,atol=.001,rtol=0)
        r=nav/start-1
        np.testing.assert_allclose(r,arr('net'),atol=1e-10,rtol=0)
        risk=r.std(axis=0,ddof=1)*np.sqrt(252)
        dd=1-nav/np.maximum.accumulate(np.maximum(CAPITAL,nav),axis=0)
        report=group.set_index('strategy').loc[names]
        for k,v in [('net_return_pct',100*(nav[-1]/CAPITAL-1)),('volatility_pct',100*risk),
                    ('drawdown_pct',100*dd.max(0)),('sharpe',r.mean(0)*252/risk),('fee_vnd',fees.sum((0,2)))]:
            np.testing.assert_allclose(report[k],v,rtol=1e-9,atol=1e-8)
        months=csv(key+'/monthly').pivot(index='month',columns='strategy',values='net_pct')
        mcalc=(pd.DataFrame(1+r,index=dates,columns=names).groupby([d[:7] for d in dates]).prod()-1)*100
        np.testing.assert_allclose(mcalc,months,atol=1e-8)
        if y==2026:
            exploratory.extend(bootstrap(r,c,p))
            for d,v in zip(dates,nav):
                calendar.append(dict(cohort=c,date=d,**dict(zip(names,v))))
        w=pos['open_weights']
        for j,s in enumerate(names):
            panel.append(dict(cohort=c,year=y,strategy=s,overnight_vnd=night[:,j].sum(),
                intraday_vnd=day[:,j].sum(),fees_vnd=fees[:,j].sum(),ending_vnd=nav[-1,j],
                stale_at_end_vnd=arr('stale_value')[-1,j],correlation_with_P6=np.corrcoef(r[:,j],r[:,6])[0,1],
                active_vs_P6_pct=50*np.abs(w[:,j]-w[:,6]).sum(1).mean(),
                months_above_P6=int((months[s]>months.P6).sum()),positive_months=int((months[s]>0).sum())))
            for k,ticker in enumerate(tickers):
                stocks.append(dict(cohort=c,year=y,strategy=s,ticker=ticker,overnight_vnd=night[:,j,k].sum(),
                    intraday_vnd=day[:,j,k].sum(),fees_vnd=fees[:,j,k].sum(),net_vnd=contribution[:,j,k].sum(),
                    price_change_pct=100*(close[-1,k]/opening[0,k]-1),
                    final_value_vnd=units[-1,j,k]*close[-1,k],stale=not pos['available'][-1,k]))
    extra=pd.DataFrame(exploratory)
    extra['p_holm_14']=holm(extra.p)
    for stem,table in [('exploratory_returns',extra),('attribution',pd.DataFrame(panel)),
                       ('stocks',pd.DataFrame(stocks)),('nav_2026',pd.DataFrame(calendar)),
                       ('strategies',b),('paired',p.reset_index()),('scenarios',a),('sensitivity',tests)]:
        table.to_csv(OUT/(stem+'.csv'),index=False,float_format='%.12g')
    print('Verified checksums, notebook data, 32 ledgers, 6 primary tests, Holm adjustments.')
    print(extra.round(5).to_string(index=False))
    print(pd.DataFrame(panel).query("year==2026 and strategy in ['P0','P1','P2','P6']").round(4).to_string(index=False))

if __name__=='__main__':
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads/VieVolatility-Portfolio-Results.zip')
