"""Small reproducible checks. Does not run historical portfolio backtests or any model."""
from pathlib import Path
import os,tempfile,sys,io,json,subprocess,hashlib
from zipfile import ZipFile
import nbformat as nb
import numpy as np
import pandas as pd
from build import DIST,NAME,LIMIT,HERE

def tiny(p):
    n=25
    b=p['bars'][:23+n].copy()
    b[27,0]=np.nan
    return dict(p,dates=p['dates'][:n],bars=b,other=b.copy(),pred=p['pred'][:,:n],count=p['count'][:n],index=p['index'][:n])

def forward_test(folder,tickers):
    import forward as f
    root=folder/'future'
    root.mkdir()
    dates=pd.bdate_range('2027-01-04',periods=149).strftime('%Y-%m-%d')
    signals=[];prices=[];seals=[]
    for i,date in enumerate(dates):
        for t in tickers:
            prices.append([date,t,100,101,99,100,1000,1000,1001,1])
            if i>=23:signals.append([date,t,date+'T00:00Z',date+'T00:01Z',date+'T00:30Z','v1',.01,.02,1])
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

def verify_anchors(run,prices,d):
    # Derive the 20 locked metrics from the exported Phase E ledgers, without rerunning E.
    ref=pd.read_csv(io.StringIO(d['e_anchor'].item()))
    names=run.NAMES[:5]
    with ZipFile(Path.home()/'Downloads/VieVolatility-Portfolio-Results.zip') as prior:
        for c in ['preperiod','study']:
            for year in (2025,2026):
                p=prices.panel(d,c,year)
                daily=pd.read_csv(io.BytesIO(prior.read(f'{c}_{year}/daily.csv')))
                def values(key):
                    x=daily.pivot(index='date',columns='strategy',values=key).loc[p['dates'],names]
                    return np.tile(x.to_numpy(),(1,5))
                b={k:values(k) for k in ['nav','net','fee','turnover','stale_value','max_open_weight','limited']}
                b.update(cash_pct=100*values('cash')/values('nav'),max_weight=b['max_open_weight'],
                    stale_vnd=b['stale_value'],hit_limit=b['limited'],overnight_vnd=values('overnight'),
                    intraday_vnd=values('intraday'))
                report=run.stats(b,p,str(year),c,'main')
                run.anchors(ref,report,str(year),c)
                # Exercise the F ledger on a short slice and compare it with the saved E trades.
                x=tiny(p)
                x['bars']=p['bars'][:48].copy()
                sub=run.simulate(x,run.design(x),.6)
                for key in ['nav','fee']:
                    np.testing.assert_allclose(sub[key][:,:5],b[key][:25,:5],rtol=2e-7,atol=.001)
    print('PASS: 20 Phase E anchors, first 25 sessions across all four panels')

def main():
    import contextlib,inspect
    book=nb.read(DIST/NAME,as_version=4)
    nb.validate(book)
    assert (DIST/NAME).stat().st_size<=LIMIT<1000000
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
        import prices,allocate,run
        for f in run.FILES:
            origin=HERE.parent/'portfolio'/f if f=='engine.py' else HERE/f
            assert origin.read_bytes()==(work/f).read_bytes()
        d=prices.load(state['blob'])
        from pack import ROOT
        sys.path.insert(0,str(ROOT/'reports/portfolio'))
        from audit import embedded
        with np.load(io.BytesIO(embedded()),allow_pickle=False) as e:
            for c in ['preperiod','study']:
                for y in [2025,2026]:
                    p=prices.panel(d,c,y)
                    for key in ['dates','tickers','pred','bars','count']:
                        np.testing.assert_array_equal(p[key],e[f'{c}_{y}_{key}'])
        verify_anchors(run,prices,d)
        forward_test(work,p['tickers'])
        p=tiny(p)
        plan=allocate.design(p)
        w=allocate.targets(plan,.6)
        np.testing.assert_allclose(w[:,allocate.NAMES.index('P6_VT')].sum(1),w[:,allocate.NAMES.index('P2_MATCH')].sum(1))
        assert w.max()<=.1000001 and w.min()>=0
        assert plan['error'].max()<.001
        q=dict(p,bars=p['bars'].copy())
        q['bars'][23+10:,:,:4]*=1.2
        later=allocate.design(q)
        np.testing.assert_allclose(w[:11],allocate.targets(later,.6)[:11],atol=1e-9)
        result=allocate.simulate(p,plan,.6,detail=True)
        assert (result['trades'][4,:,0]==0).all()
        assert (result['cash_pct']>=0).all()
        np.testing.assert_allclose(result['cash_pct'][:,-1],100)
        flat=dict(p,bars=np.full_like(p['bars'],100.))
        b=allocate.simulate(flat,allocate.design(flat),.6,detail=True)
        np.testing.assert_allclose(b['nav'][:,0],1e8/1.001)
        t=allocate.simulate(p,plan,.6,delay=1)
        np.testing.assert_allclose(t['nav'][0],1e8)
        assert abs(run.holm([.01,.02,.5])[1]-.04)<1e-8
        s=run.compare(np.zeros((25,len(allocate.NAMES))),'2026','study',40)
        assert s.p.eq(1).all()
        smoke="""from pathlib import Path
import numpy as np
import run
"""+inspect.getsource(tiny)+"""
run.run(Path.cwd(),Path('sample.zip'),Path('empty'),draws=35,fixture=tiny)
"""
        (work/'smoke.py').write_text(smoke)
        if os.environ.get('MPLCONFIGDIR'):state['env']['MPLCONFIGDIR']=os.environ['MPLCONFIGDIR']
        subprocess.run([sys.executable,'smoke.py'],cwd=work,env=state['env'],check=True)
        with ZipFile(work/'sample.zip') as z:
            for name,h in json.loads(z.read('checksums.json')).items():assert hashlib.sha256(z.read(name)).hexdigest()==h
            info=json.loads(z.read('dashboard.json'))
            assert len(info['rows'])==1144 and info['decision']['forward']=='PENDING_126_SESSIONS'
            assert len(pd.read_csv(io.BytesIO(z.read('tests.csv'))))==240
            assert len(pd.read_csv(io.BytesIO(z.read('screen.csv'))))==40
            assert z.read('preperiod_2026/risk.png').startswith(b'\x89PNG')
            if (HERE/'check_ui.js').exists():
                subprocess.run(['node',str(HERE/'check_ui.js')],input=z.read('dashboard.json'),check=True)
        print('PASS: notebook, exact phase E input, forward seals, lag, costs, 4 small panels, archive')
if __name__=='__main__':main()
