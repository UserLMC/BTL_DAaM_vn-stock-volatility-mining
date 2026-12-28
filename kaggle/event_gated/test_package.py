"""Inspect the final notebook, real input tables and saved 2025 forecasts. No model execution."""
from pathlib import Path
from zipfile import ZipFile
import sys,os,tempfile,hashlib,subprocess,json
import pandas as pd
import numpy as np
import nbformat
import build
from panel import aligned,market,daily,combine,BASELINES

def expect_fail(fn):
    try:fn()
    except (ValueError,AssertionError,RuntimeError):return
    raise AssertionError('Expected failure')

def run(tmp):
    nb=nbformat.read(build.NOTEBOOK,as_version=4)
    nbformat.validate(nb)
    work=tmp/'work'
    work.mkdir()
    env={'work':work}
    for cell in nb.cells:
        if cell.cell_type!='code':continue
        compile(cell.source,'notebook','exec')
        if cell.source.startswith('(work/') or 'def stage(' in cell.source:exec(cell.source,env)
    files=build.modules()
    assert {k.name:k.read_text() for k in work.iterdir()}==files
    assert not any('torch.optim.' in s or '.backward(' in s for s in files.values())
    folder=tmp/'renamed'
    folder.mkdir()
    (folder/'upload.zip').symlink_to(build.TARGET)
    with ZipFile(build.TARGET) as z:
        stamp=hashlib.sha256(z.read('event_gated_manifest.json')).hexdigest()
        assert stamp in build.NOTEBOOK.read_text()
    env['stage'](folder,work,stamp)
    expect_fail(lambda:env['stage'](folder,work,'bad hash'))
    meta=json.dumps({'test.csv':env['sha'](b'abc')}).encode()
    (folder/'event_gated_manifest.json').write_bytes(meta)
    (folder/'test.csv').write_bytes(b'abc')
    env['stage'](folder,tmp/'other',env['sha'](meta))
    (folder/'test.csv').write_bytes(b'corrupted')
    expect_fail(lambda:env['stage'](folder,tmp/'other',env['sha'](meta)))
    env['pair'](work,dict(os.environ,CUDA_VISIBLE_DEVICES='2,4'),[
        ['-c',f'import os;assert os.environ["CUDA_VISIBLE_DEVICES"]=="{i}"'] for i in (2,4)])
    sys.path.insert(0,str(work))
    import audit,score_titles,forecast,evaluate,download
    from core import DATA,OUT,COHORTS
    expect_fail(forecast.gpu)
    expect_fail(download.guard)
    OUT.mkdir()
    audit.check()
    audit_table=pd.read_csv(OUT/'coverage.csv')
    assert audit_table.valid.tolist()==[6986,6983]
    historical=[]
    plan=json.loads((DATA/'protocol.json').read_text())
    cal=json.loads((DATA/'calendar.json').read_text())
    bars=pd.read_parquet(DATA/'bars.parquet')
    refs,events,rows=score_titles.items()
    assert len(rows)==3968 and len(refs)==128
    # Replay merge mechanics using fixtures, including actual reference probabilities.
    for rank in range(2):
        part=rows.iloc[rank::2][['id']].copy()
        for j in range(8):part[f'p{j}']=part.id.map(refs.set_index('id')[f'U_title_p{j}']).fillna(.25)
        part.to_parquet(work/f'part{rank}.parquet',index=False)
    score_titles.merge()
    logits=pd.read_parquet(OUT/'event_probabilities.parquet')
    days=[d for d in cal if d>=plan['news_start']]
    # Cross-check features against the original implementation using AST-extracted pure functions.
    from_source=build.pick(build.ROOT/'src/spillover_graph/build_market_features.py',['build_ticker_features','compute_rsi'])
    scope={'np':np,'pd':pd}
    exec(from_source,scope)
    t=['HPG']
    x,y,ok=market(bars,cal,t)
    raw=bars[bars.ticker=='HPG'].sort_values('date').rename(columns={'date':'trading_date'}).assign(sigma_gk=y[:,0].astype(float))
    f=scope['build_ticker_features'](raw)
    from panel import FEATURES
    np.testing.assert_allclose(x[22:,0],f[FEATURES].values[22:],atol=1e-6,rtol=1e-5)
    future=bars.copy()
    future.loc[future.date>=days[40],'volume']*=4
    for k in ['open','high','low','close']:future.loc[future.date>=days[40],k]*=1.3
    xn,_,_=market(future,cal,t)
    np.testing.assert_array_equal(x[:cal.index(days[40])+1],xn[:cal.index(days[40])+1])
    for c in COHORTS:
        dest=OUT/c
        dest.mkdir()
        with np.load(DATA/c/'replay.npz') as r:
            tickers=r['tickers'].tolist()
            cnt=np.rint(np.expm1(r['daily'][1,9:,:,0])).astype(int)
            prior=combine(r['reference'],cnt)
            # D4 true replay against the reported routing experiment, based on saved forecasts only.
            with ZipFile(Path.home()/'Downloads/VieVolatility-ST-GAT-Final-Results.zip') as z:
                import io
                truth=pd.read_parquet(io.BytesIO(z.read(c+'/M0_42.parquet'))).sort_values(['date','ticker']).actual.to_numpy(float).reshape(212,30)
            q=evaluate.qlike(truth,prior).mean((1,2))
            old=pd.read_csv(build.ROOT/'reports/stgat_final/routing.csv')
            old=old[(old.cohort==c)&(old['mode']=='ensemble')&(old.baseline=='M0')].set_index('variant')
            np.testing.assert_allclose(q[1:],old.loc[['M1','U-P','gate_M1','gate_U-P'],'qlike'],atol=1e-9)
            historical.extend(dict(cohort=c,variant=v,year=2025,qlike=value,gain_pct=100*(1-value/q[0])) for v,value in zip(plan['variants'],q))
            print('2025 D4 actual',c,q)
        # Only mock outputs for 2026. Never produce model scores from test fixtures in the project.
        xs,ys,obs=market(bars,cal,tickers)
        news,count=daily(logits,days[1:],tickers)
        assert not news[0].any() and not news[1,:,:,1:].any()
        assert np.all(news[2,:,:,9:17][count>0]==.25) and not news[:,:, :,17:].any()
        dates=days[10:]
        count=count[9:]
        member=np.random.default_rng(3).uniform(.01,.02,size=(3,5,*count.shape))
        gate=combine(member,count)
        d=pd.MultiIndex.from_product([dates,tickers],names=['date','ticker']).to_frame(index=False)
        d['news_session']=np.repeat(days[9:-1],30)
        d['new_events']=count.ravel()
        d['observed']=obs[-len(dates):].ravel()
        d['actual']=np.where(d.observed,ys[-len(dates):].ravel(),np.nan)
        for k,v in zip(plan['variants'],gate):d[k]=v.ravel()
        d.to_parquet(dest/'predictions.parquet',index=False)
        np.savez(dest/'members.npz',pred=member,counts=count,seeds=plan['seeds'],variants=BASELINES)
        broken=d.copy()
        broken['Gate-U-P']=broken['U-P']
        expect_fail(lambda:evaluate.score(broken,c,plan))
    import contextlib,io
    with contextlib.redirect_stdout(io.StringIO()):evaluate.main()
    pairs=pd.read_csv(OUT/'paired.csv')
    assert len(pairs)==4 and (pairs.holm>=pairs.p).all()
    np.testing.assert_allclose(evaluate.holm([.01,.02,.04,.6]),[.04,.06,.08,.6])
    # Execute the actual output-packaging fragment in the temporary fixture workspace.
    final=nb.cells[-1].source
    fragment=final[final.index('target=Path'):final.index('from IPython.display')]
    dest=tmp/'mock-results.zip'
    env.update(out=OUT)
    exec(fragment.replace('/kaggle/working/VieVolatility-Event-Gated-Results.zip',str(dest)),env)
    assert dest.exists()
    if '--report' in sys.argv:
        folder=build.ROOT/'reports/event_gated'
        folder.mkdir(exist_ok=True)
        pd.DataFrame(historical).to_csv(folder/'historical_2025.csv',index=False)
        for name in ['coverage.csv','missing.csv']:(folder/name).write_bytes((OUT/name).read_bytes())
    print('PASS: isolated imports, staging, GPU guards, market parity, no lookahead, 2025 ensemble, 2026 masks, gating, scoring')

def test_calendar():
    dates=['2026-01-09','2026-01-12','2026-01-13','2026-01-14']
    rows=pd.DataFrame([dict(ticker='HPG',title=str(i),url='https://example.com/'+str(i),published='2026-01-'+s,
                         seen_local='2026-01-12 17:30:00') for i,s in enumerate(['09 14:45:00','09 14:46:00','10 00:00:00'])])
    assert aligned(rows,dates).sort_values('title').forecast_day.tolist()==[dates[1],dates[2],dates[2]]
    assert set(aligned(rows,dates,True).forecast_day)=={dates[3]}
    expect_fail(lambda:aligned(rows.drop(columns='seen_local'),dates,True))

if __name__=='__main__':
    test_calendar()
    with tempfile.TemporaryDirectory() as p:run(Path(p))
