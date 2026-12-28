"""Light checks on the shipped cells, with small synthetic portfolios only."""
import io
import os
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile
import nbformat as nb
import numpy as np
import pandas as pd
from build import DIST,HERE,NAME,MODULES,MAX_BYTES

def fixture(n=25):
    bars=np.full((n+23,30,5),100.)
    bars[:,:,4]=1e6
    p=np.broadcast_to(np.linspace(.01,.025,30),(3,n,30)).copy()
    p[1]*=1.2
    p[2]*=.9
    events=np.zeros((n,30),int)
    events[:,::2]=1
    return dict(bars=bars,pred=p,count=events,dates=pd.bdate_range('2025-01-06',periods=n).strftime('%Y-%m-%d').to_numpy(str),
                tickers=np.arange(30).astype(str))

def cases(work):
    import engine as e
    import evaluation as ev
    assert Path(e.__file__).parent==work
    np.testing.assert_allclose(ev.holm([.01,.02,.04,.6]),[.04,.06,.08,.6])
    np.testing.assert_allclose(ev.paired(np.zeros((25,8)),'study',2026,draws=50).p,1)
    assert ev.crossings(np.array([0,10,20]),np.array([1,-1,-3]))==('crosses',5.,1)
    assert e.schedule(fixture()['dates'],'weekly',1).nonzero()[0].tolist()==[1,6,11,16,21]
    a=fixture()
    sig=e.signals(a,2025,None)
    np.testing.assert_allclose(sig['factor'],np.r_[1.,np.full(24,.9)])
    assert np.allclose(sig['raw'][:,6,::2],sig['raw'][:,4,::2])
    assert np.allclose(sig['raw'][:,6,1::2],sig['raw'][:,2,1::2])
    # A frozen event factor prevents turnover on day two in this flat-market test.
    sig=e.signals(a,2026,.9)
    b=e.simulate(a,sig,'daily',10,detail=True)
    np.testing.assert_allclose(b['nav'],e.CAPITAL/1.001)
    np.testing.assert_allclose(b['fee'][1:],0.,atol=1e-5)
    late=e.simulate(a,sig,'weekly',10,1)
    np.testing.assert_allclose(late['nav'][0],e.CAPITAL)
    np.testing.assert_allclose(late['nav'][1:],e.CAPITAL/1.001)
    thin=e.simulate(a,sig,'daily',10,participation=.01,detail=True)
    np.testing.assert_allclose(thin['trades'][0],1e6)
    np.testing.assert_allclose(thin['cash'][0],e.CAPITAL-30e6*1.001)
    assert thin['limited'][0].all()
    a['bars'][24,0]=np.nan
    a['bars'][25,0,:4]=120.
    b=e.simulate(a,e.signals(a,2025,None),'daily',0,detail=True)
    assert (b['trades'][1,:,0]==0.).all()
    np.testing.assert_allclose(b['stale_value'][1],b['weights'][0,:,0]*e.CAPITAL)
    np.testing.assert_allclose(b['overnight'][2],b['weights'][0,:,0]*.2)
    np.testing.assert_allclose(b['intraday'][2],0.,atol=1e-12)
    a['pred'][2,12:,0]=.00001
    a['bars'][35:,2,3]=102.
    sig=e.signals(a,2025,None)
    assert np.isclose(sig['target'][12,4,0],.1)
    assert np.isclose(sig['factor'][12],.9)
    original=fixture()
    original['bars'][:35]=a['bars'][:35]
    old=e.signals(original,2025,None)
    np.testing.assert_array_equal(old['target'][:12],sig['target'][:12])
    np.testing.assert_array_equal(old['target'][12,1],sig['target'][12,1])
    np.testing.assert_array_equal(old['adv'][12],sig['adv'][12])
    em=e.signals(a,2026,1.024)
    assert (em['factor']==1.024).all()
    with np.load(work/'panels.npz',allow_pickle=False) as d:
        assert len(set(d['preperiod_2026_tickers'])&set(d['study_2026_tickers']))==25
        assert len(pd.read_csv(work/'audit.csv'))==4

# Run the original workflow and last display cell in a disposable directory.
# Keep full input validation, substitute synthetic sessions only at the simulation boundary.
SMOKE="""
from pathlib import Path
import numpy as np, pandas as pd
import workflow as w
runner=w.run_panel
def tiny(folder,c,year,panel,prior):
    rng=np.random.default_rng(13)
    p=fixture()
    p['dates']=pd.bdate_range(str(year)+'-02-02',periods=25).strftime('%Y-%m-%d').to_numpy(str)
    p['bars'][:,:,:4]*=np.exp(rng.normal(0,.01,(48,30,1)).cumsum(0))
    p['bars'][26,1]=np.nan
    p['bars'][:,3,4]=20.
    p['pred']*=rng.uniform(.5,1.5,p['pred'].shape)
    return runner(folder,c,year,p,prior,draws=30)
w.run_panel=tiny
save=w.finish
w.finish=lambda work,out,target:save(work,out,Path('output')/target.name)
w.main(Path.cwd())
"""
def check():
    import inspect
    assert (DIST/NAME).stat().st_size<=MAX_BYTES<1_000_000
    book=nb.read(DIST/NAME,as_version=4)
    nb.validate(book)
    assert not book.metadata.kaggle.isInternetEnabled and not book.metadata.kaggle.isGpuEnabled
    cells={c.id:c.source for c in book.cells if c.cell_type=='code'}
    for name,s in cells.items():compile(s,name,'exec')
    state={}
    with tempfile.TemporaryDirectory(prefix='portfolio-check-') as temp:
        cwd=Path.cwd()
        original=tempfile.tempdir
        tempfile.tempdir=temp
        try:
            for name,s in cells.items():
                if name=='execute':break
                exec(s,state)
            work=state['work']
            assert work.parent==Path(temp)
            for name in MODULES:assert (work/name).read_bytes()==(HERE/name).read_bytes()
            sys.path.insert(0,str(work))
            cases(work)
            (work/'output').mkdir()
            (work/'smoke.py').write_text(inspect.getsource(fixture)+SMOKE)
            # Send the synthetic report to a file inside the temporary directory.
            import subprocess
            if os.environ.get('MPLCONFIGDIR'):
                state['env']['MPLCONFIGDIR']=os.environ['MPLCONFIGDIR']
            with (work/'report.txt').open('w') as log:
                subprocess.run([sys.executable,'smoke.py'],cwd=work,env=state['env'],stdout=log,check=True)
            state['completed']=True
            state['output']=work/'output'
            state['target']=work/'output'/'VieVolatility-Portfolio-Results.zip'
            state['display']=lambda *args:None
            print('SYNTHETIC ONLY · dữ liệu giả lập, không sử dụng kết quả này')
            exec(cells['report'],state)
            with ZipFile(state['target']) as z:
                assert len(pd.read_csv(io.BytesIO(z.read('break_even.csv'))))==88
                assert len(pd.read_csv(io.BytesIO(z.read('all_tests.csv'))))==36
                assert len(pd.read_csv(io.BytesIO(z.read('preperiod_2026/daily.csv'))))==25*8
                flags=pd.read_csv(io.BytesIO(z.read('study_2025/flagged_pnl.csv')))
                assert len(flags)==8*len(pd.read_csv(io.BytesIO(z.read('study_2025/price_flags.csv'))))
                assert (flags.net_pnl_vnd.abs()>0).any()
                assert z.read('study_2025/nav.png').startswith(b'\x89PNG')
        finally:
            os.chdir(cwd)
            tempfile.tempdir=original
    print('PASS · validated embedded inputs, accounting, lag, bootstrap, 672 synthetic summaries, ZIP & report')

if __name__=='__main__':check()
