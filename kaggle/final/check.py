"""Small reproducible checks. Does not run historical portfolio backtests or any model."""
from pathlib import Path
import os,tempfile,sys,io,json,subprocess
os.environ["MPLBACKEND"]="Agg"
from zipfile import ZipFile
import nbformat as nb
import numpy as np
import pandas as pd
from pack import DIST,NAME,HERE,decode

def tiny(p):
    n=25
    b=p['bars'][:23+n].copy()
    b[27,0]=np.nan
    return dict(p,dates=p['dates'][:n],bars=b,other=b.copy(),pred=p['pred'][:,:n],count=p['count'][:n],index=p['index'][:n],raw_open=p['raw_open'][:n])

def forward_test(folder,tickers):
    import forward as f
    root=folder/'future'
    root.mkdir()
    dates=pd.bdate_range('2027-01-04',periods=149).strftime('%Y-%m-%d')
    signals=[];prices=[];seals=[]
    for i,date in enumerate(dates):
        for t in tickers:
            prices.append([date,t,100,101,99,100,1000,1000,1001,1])
            if i>=23:signals.append([date,t,date+'T00:00Z',date+'T00:01Z',date+'T00:30Z','v1',.01,.015,.02,1])
    signal=pd.DataFrame(signals,columns=f.SIGNALS)
    for d,g in signal.astype(str).groupby('date'):
        seals.append([d,f.digest(g),d+'T01:00Z',d+'T02:00Z','receipt'+d])
    signal.to_csv(root/'forward_signals.csv',index=False)
    pd.DataFrame(prices,columns=f.PRICES).to_csv(root/'forward_prices.csv',index=False)
    pd.DataFrame(seals,columns=f.SEALS).to_csv(root/'forward_seals.csv',index=False)
    assert len(f.prepare(root,root,tickers,pd.Timestamp('2028-01-01',tz='UTC'))['dates'])==126
    signal.loc[0,'P2']=.99
    signal.to_csv(root/'forward_signals.csv',index=False)
    try:f.prepare(root,root,tickers,pd.Timestamp('2028-01-01',tz='UTC'))
    except AssertionError:pass
    else:raise AssertionError('Tampered log accepted')

def checks(d):
    from prices import history,load
    from design import plan,forecast,targets
    from execute import simulate,SCENARIOS
    from run import check_f
    prior=load(decode(json.loads((DIST/'VieVolatility-Risk-Portfolio.ipynb').read_bytes())))
    for key in prior.keys() & d.keys():np.testing.assert_array_equal(prior[key],d[key])
    count=0
    with ZipFile(Path.home()/'Downloads/VieVolatility-Risk-Results.zip') as z:
        for c in ['preperiod','study']:
            for y in (2025,2026):
                p=history(d,c,y)
                if y==2026:
                    ref=pd.read_csv(io.StringIO(d['d5'].item()))
                    np.testing.assert_allclose(forecast(p)[0].qlike[:5],ref[ref.cohort==c].qlike,rtol=0,atol=1e-7)
                    count+=5
                daily=pd.read_csv(io.BytesIO(z.read(f'{c}_{y}/daily.csv')))
                tab=[]
                for s in ['P0','P1','P2','P4','P6','P6_VT','P6_FIXED','VNINDEX']:
                    row=daily[daily.strategy==s]
                    nav=daily.groupby('date').VNINDEX_nav.first().values if s=='VNINDEX' else row.nav.values
                    net=nav/np.r_[1e8,nav[:-1]]-1
                    tab.append(dict(strategy='P6_FVT' if s=='P6_VT' else s,end_nav=nav[-1],fee_vnd=row.fee.sum(),
                        net_pct=100*(nav[-1]/1e8-1),vol_pct=100*np.std(net,ddof=1)*np.sqrt(252),
                        max_dd_pct=100*(1-nav/np.maximum.accumulate(np.maximum(1e8,nav))).max()))
                px=p['bars'][23:]
                hold=1e8/1.001*(pd.DataFrame(px[:,:,3]).ffill().to_numpy()[-1]/px[0,:,0]).mean()
                tab.append(dict(strategy='BUY_HOLD',net_pct=100*(hold/1e8-1)))
                count+=len(check_f(d,p,pd.DataFrame(tab),c,y))
                sample=dict(tiny(p),bars=p['bars'][:48].copy())
                fixed=.6 if y==2025 else json.loads(d['fixed'].item())[c]
                names,b,_=simulate(sample,plan(sample),fixed)
                for name in ['P0','P1','P2','P4','P6','P6_VT','P6_FIXED']:
                    j=names.index('P6_FVT' if name=='P6_VT' else name)
                    for key in ['nav','fee']:
                        np.testing.assert_allclose(b[key][:,j],daily[daily.strategy==name][key][:25],atol=.001,rtol=1e-8)
    assert count==170
    print('PASS: original arrays, 170 saved checks and 4 x 25 sessions vs F')
    p=tiny(p)
    names,w,_=targets(p,plan(p),.6)
    q=dict(p,bars=p['bars'].copy())
    q['bars'][33:,:,:4]*=1.3
    np.testing.assert_allclose(w[:11],targets(q,plan(q),.6)[1][:11])
    for s in ['FIXED','SHARED']:
        np.testing.assert_allclose(w[:,names.index('P6_'+s)].sum(1),w[:,names.index('P5_'+s)].sum(1))
    no=dict(p,count=np.zeros_like(p['count']))
    ns,b,_=simulate(no,plan(no),.6,detail=True)
    np.testing.assert_allclose(b['nav'][:,ns.index('P6_COST')],b['nav'][:,ns.index('P5_COST')])
    assert not b['trades'][4,:,0].any()
    cap=dict(p,cap=np.ones((25,30)))
    ns,b,_=simulate(cap,plan(cap),.6,detail=True,**SCENARIOS['lots100'])
    assert 'CAP_WEIGHT' in ns and (b['trades'][1:3]>=0).all()
    np.testing.assert_allclose(b['nav'][:,ns.index('CASH')],1e8)
    for c in ('preperiod','study'):
        p=history(d,c,2026)
        tail=dict(p,dates=p['dates'][-25:],bars=p['bars'][-48:],pred=p['pred'][:,-25:],
                  count=p['count'][-25:],index=p['index'][-25:],raw_open=p['raw_open'][-25:])
        for scenario in ('main','lots100'):
            names,b,_=simulate(tail,plan(tail),.87,detail=True,**SCENARIOS[scenario])
            assert not b['trades'].transpose(0,2,1)[np.isnan(tail['bars'][23:,:,0])].any()
    print('PASS: future perturbation, matched budgets, zero news, no fill, settlement, optional cap')

def main():
    import contextlib
    book=nb.read(DIST/NAME,as_version=4)
    nb.validate(book)
    assert (DIST/NAME).stat().st_size<950000
    assert not book.metadata.kaggle.isInternetEnabled and not book.metadata.kaggle.isGpuEnabled
    cells={c.id:c.source for c in book.cells if c.cell_type=='code'}
    from IPython.core.inputtransformer2 import TransformerManager
    tm=TransformerManager()
    for k,v in cells.items():compile(tm.transform_cell(v),k,'exec')
    with tempfile.TemporaryDirectory() as td:
        old=tempfile.tempdir
        tempfile.tempdir=td
        state={}
        try:
            for k,v in cells.items():
                if k=='execute':break
                with contextlib.redirect_stdout(io.StringIO()):exec(tm.transform_cell(v),state)
        finally:tempfile.tempdir=old
        work=state['work']
        assert work.parent==Path(td)
        sys.path.insert(0,str(work))
        import prices,run
        for f in run.FILES:
            origin=HERE/f
            assert origin.read_bytes()==(work/f).read_bytes()
        d=prices.load(state['blob'])
        checks(d)
        forward_test(work,d['preperiod_2026_tickers'])
        dst=work/'smoke.zip'
        run.run(work,dst,work/'empty',draws=39,fixture=tiny)
        with ZipFile(dst) as z:
            assert json.loads(z.read('decision.json'))['forward']=='PENDING_126_SESSIONS'
            assert json.loads(z.read('protocol.json'))['simulated']
            df=pd.read_csv(io.BytesIO(z.read('scenarios.csv')))
            assert len(df)==43*13*4
            subprocess.run(['node',str(HERE/'check_ui.js')],input=z.read('dashboard.json'),check=True)
            assert b'P6_COST' in z.read('conclusions.md')
        print('PASS: extracted notebook, 13 scenarios on 25-session slices, compressed output and tamper checks')
if __name__=='__main__':main()
