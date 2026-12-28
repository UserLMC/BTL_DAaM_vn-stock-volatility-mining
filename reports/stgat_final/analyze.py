"""Audit the two Kaggle archives using only tabular outputs, never loading weights."""
from pathlib import Path
from zipfile import ZipFile
import io, hashlib, json, sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
SEEDS=[42,123,2026,2027,3407]
MAIN=['M0','M1','C','U-P','U-S','W-S']
ALL=MAIN+[v+'_context' for v in MAIN[-3:]]
COHORTS=['study','preperiod']

def sha(b):return hashlib.sha256(b).hexdigest()
def loss(y,f):
    ratio=(np.maximum(y,1e-6)/np.maximum(f,1e-6))**2
    return ratio-1-np.log(ratio)

def write(rows,name):
    pd.DataFrame(rows).to_csv(HERE/(name+'.csv'),index=False,float_format='%.10g')

def verify(z,r):
    assert z.testzip() is None and r.testzip() is None
    for arc in [z,r]:assert len(arc.namelist())==len(set(arc.namelist()))
    protocol=json.loads(z.read('protocol.json'))
    meta=json.loads(r.read('stgat_resume.json'))
    assert meta['protocol']==protocol['protocol']
    assert len(meta['sha256'])==8
    for name,h in meta['sha256'].items():
        assert sha(r.read(name))==h==sha(z.read(name))
    nb=(BASE/'kaggle/Train-ST-GAT-Final.ipynb').read_text()
    assert protocol['protocol'] in nb
    with ZipFile(BASE/'dist/VieVolatility-ST-GAT-Final-Inputs.zip') as inp:
        assert sha(inp.read('stgat_final.json'))==protocol['manifest']
    files={name[5:]:z.read(name).decode() for name in z.namelist() if name.startswith('code/')}
    files['README.md']=z.read('README.md').decode()
    assert sha((protocol['manifest']+json.dumps(files,sort_keys=True)).encode())==protocol['protocol']
    weights=[name for name in z.namelist() if name.endswith('.pt')]
    assert len(weights)==90 and all(z.getinfo(n).file_size>0 for n in weights)
    print('Archive checks',len(z.namelist()),len(r.namelist()),protocol)

def audit(z):
    def csv(key):return pd.read_csv(io.BytesIO(z.read(key+'.csv')))
    def parquet(key):return pd.read_parquet(io.BytesIO(z.read(key+'.parquet')))
    decisions=json.loads(z.read('locked.json'))
    scores=pd.concat([csv('comparison'),csv('context_sensitivity')],ignore_index=True)
    pairs=csv('paired_test')
    assert len(pairs)==9
    checks=csv('replay')
    assert len(checks)==13 and checks.exact.eq(1).all()
    signals=parquet('signals')
    assert len(signals)==signals.id.nunique()==6042 and not signals.calibration.any()
    cal=csv('calibration')
    cal['model']=cal.name.str[0]
    cal['view']=cal.name.str.split('_').str[-1]
    write(cal.groupby(['model','view','task'],as_index=False)[['temperature','cells','nll_raw','nll','brier_raw','brier']].mean(),'calibration')
    results=[]; checks=[]; folds=[]; seed_rows=[]; details=[]; out=[]; coverage=[]; ensemble=[]
    daily_stocks={}; routes=[]
    for c in COHORTS:
        prefix=c+'/'
        dec=decisions[c]
        assert sha(z.read(prefix+'validation_ranking.csv'))==dec['digest']
        h=csv(prefix+'validation_history')
        grid=pd.MultiIndex.from_product([ALL,range(3),SEEDS,range(1,41)],names=['variant','fold','seed','epoch'])
        assert h.set_index(grid.names).index.sort_values().equals(grid.sort_values())
        assert (h.train_end<h.val_start).all() and h.val_end.max()<'2025-03-01'
        for j in range(3):
            f=csv(prefix+'fold_'+str(j))
            pd.testing.assert_frame_equal(h.loc[h.fold==j,f.columns].reset_index(drop=True),f)
        means=h.groupby(['variant','epoch']).qlike.mean().unstack()
        epoch=int(means.loc['M0'].idxmin())
        assert set(dec['epochs'].values())=={epoch} and means.loc[MAIN,epoch].idxmin()==dec['winner']
        assert means.loc[MAIN[2:],epoch].idxmin()==dec['candidate']
        valid=h[h.epoch==epoch].groupby(['fold','variant']).qlike.mean().unstack()
        for fold,line in valid.iterrows():
            info=h[h.fold==fold].iloc[0]
            for v in ALL:
                folds.append(dict(cohort=c,fold=fold+1,start=info.val_start,end=info.val_end,variant=v,
                    qlike=line[v],delta_M0=line[v]-line.M0,delta_M1=line[v]-line.M1))
        events=csv(prefix+'events')
        a=events[events.status=='used']
        assert (a.available<=a.source_day).all() and (a.source_day<a.forecast_day).all()
        assert set(events.id)==set(signals.loc[signals[c],'id'])
        coverage.append(dict(cohort=c,all_events=len(events),used=len(a),article=a.has_article.sum(),document=a.has_document.sum(),
            delayed=events.late.sum(),outside=(events.status=='outside').sum(),repeat=(events.status=='pdf_repeat').sum()))
        with np.load(io.BytesIO(z.read(prefix+'daily.npz'))) as m:
            dates=m['dates']; tickers=m['tickers']; mat=m['data']
            assert m['variants'].tolist()==ALL and mat.shape==(9,len(dates),30,58)
            assert (m['source']<dates).all() and np.isfinite(mat).all() and not mat[0].any()
            assert np.array_equal(mat[3,:,:,9:17],mat[4,:,:,9:17])
            assert np.all(mat[1:,:,:,0]==mat[1,:,:,0])
            counts=np.rint(np.expm1(mat[1,:,:,0])).astype(int)
            observed=pd.crosstab(a.forecast_day,a.ticker).reindex(index=dates,columns=tickers,fill_value=0)
            assert np.array_equal(counts,observed.to_numpy())
            recent=np.lib.stride_tricks.sliding_window_view(counts,10,axis=0).sum(-1)[-212:]
            with np.load(io.BytesIO(z.read(prefix+'train_rms.npz'))) as scales:
                for j in range(3):
                    info=h[h.fold==j].iloc[0]
                    train=(dates>=info.train_start)&(dates<=info.train_end)
                    for i,x in enumerate(mat[:,train]):
                        active=x[x[:,:,0]>0].astype(float)
                        s=np.sqrt((active**2).mean(0)) if len(active) else np.ones(58)
                        np.testing.assert_allclose(np.where(s<1e-6,1,s),scales[f'fold_{j}'][i],rtol=1e-6)
            del mat
        daily_stocks[c]=set(tickers)
        idx=pd.MultiIndex.from_product([dates[-212:],tickers],names=['date','ticker'])
        assert len(idx)==6360 and dates[-212]=='2025-03-03' and dates[-1]=='2025-12-31'
        month=dates[-212:].astype('U7')
        truth=None
        saved=csv(prefix+'test_by_seed').set_index(['variant','seed'])
        assert len(saved)==45 and saved.epoch.eq(epoch).all()
        losses={}; seed_scores={}; forecasts={}
        for v in ALL:
            pred=[]
            for seed in SEEDS:
                key=prefix+f'{v}_{seed}'
                assert z.getinfo(key+'.pt').file_size>0
                frame=parquet(key).set_index(['date','ticker']).sort_index()
                assert frame.index.equals(idx)
                actual=frame.actual.to_numpy(float).reshape(212,30)
                if truth is None:truth=actual
                assert np.array_equal(actual,truth)
                p=frame.forecast.to_numpy(float).reshape(212,30)
                assert np.isfinite(p).all() and (p>0).all()
                pred.append(p)
            pred=np.stack(pred)
            forecasts[v]=pred
            q=loss(truth,pred)
            mat=np.stack([q.mean((1,2)),np.sqrt(((truth-pred)**2).mean((1,2))),np.abs(truth-pred).mean((1,2))],1)
            np.testing.assert_allclose(mat,saved.loc[v].loc[SEEDS,['qlike','rmse','mae']],atol=1e-12,rtol=1e-10)
            s=scores[(scores.cohort==c)&(scores.variant==v)].iloc[0]
            np.testing.assert_allclose(mat.mean(0),[s.test_qlike,s.test_rmse,s.test_mae],atol=1e-12)
            np.testing.assert_allclose(means.loc[v,epoch],s.validation_qlike,atol=1e-12)
            losses[v]=q.mean(0)
            seed_scores[v]=mat[:,0]
            results.append(dict(cohort=c,variant=v,epoch=epoch,valid=means.loc[v,epoch],best_epoch=means.loc[v].idxmin(),
                best_valid=means.loc[v].min(),test=s.test_qlike,sd=s.sd,rmse=s.test_rmse,mae=s.test_mae,
                gain_pct_M0=-100*s.delta_M0/(s.test_qlike-s.delta_M0),gain_pct_M1=-100*s.delta_M1/(s.test_qlike-s.delta_M1)))
            ensemble.append(dict(cohort=c,variant=v,mean_loss=s.test_qlike,loss_of_mean=loss(truth,pred.mean(0)).mean()))
        # Same resampled dates across all stocks and seeds. Additional comparisons kept separate.
        starts=np.random.default_rng(42).integers(212,size=(5000,22))
        ix=((starts[:,:,None]+np.arange(10))%212).reshape(5000,-1)[:,:212]
        weights=np.zeros((5000,212),dtype=np.int16)
        np.add.at(weights,(np.arange(5000)[:,None],ix),1)
        # Hypothesis generated after test inspection. Forecast routing uses only lagged news.
        fresh=counts[-212:]>0
        candidates={key:forecasts[key] for key in ['M0','M1','U-P']}
        for key in ['M1','U-P']:
            candidates['gate_'+key]=np.where(fresh[None],forecasts[key],forecasts['M0'])
        for mode in ['individual','ensemble']:
            l={}
            for key,pred in candidates.items():
                if mode=='ensemble':pred=pred.mean(0,keepdims=True)
                l[key]=loss(truth,pred)
            for key,base in [('M1','M0'),('U-P','M0'),('gate_M1','M0'),('gate_U-P','M0'),('gate_U-P','gate_M1'),('gate_U-P','U-P')]:
                d=l[key]-l[base]
                day=d.mean((0,2))
                bs=weights@day/212
                lo,hi=np.quantile(bs,[.025,.975])
                routes.append(dict(cohort=c,mode=mode,variant=key,baseline=base,qlike=l[key].mean(),control=l[base].mean(),
                    gain_pct=-100*d.mean()/l[base].mean(),delta=d.mean(),lo95=lo,hi95=hi,
                    delta_ex_april=day[month!='2025-04'].mean(),months_won=sum(day[month==m].mean()<0 for m in np.unique(month)),
                    seed_count=len(d),wins=(d.mean((1,2))<0).sum()))
        contrasts=list(pairs[pairs.cohort==c][['variant','baseline']].itertuples(index=False,name=None))
        fixed=len(contrasts)
        for pair in [('U-P','M0'),('U-P','C'),('U-P','W-S'),('M1','M0'),('U-S','M0'),('W-S','M0')]+[(v+'_context',v) for v in MAIN[-3:]]:
            if pair not in contrasts:contrasts.append(pair)
        for j,(v,b) in enumerate(contrasts):
            delta=losses[v]-losses[b]
            byseed=seed_scores[v]-seed_scores[b]
            byday=delta.mean(1)
            sims=weights@byday/212
            lo,hi=np.quantile(sims,[.025,.975])
            p=(1+(np.abs(sims-delta.mean())>=abs(delta.mean())).sum())/5001
            holm=np.nan
            if j<fixed:
                row=pairs[(pairs.cohort==c)&(pairs.variant==v)&(pairs.baseline==b)].iloc[0]
                np.testing.assert_allclose([delta.mean(),lo,hi,p],[row.delta,row.lo95,row.hi95,row.p],atol=1e-11)
                holm=row.holm
            leave=(byseed.sum()-byseed)/4
            for seed,d,omit in zip(SEEDS,byseed,leave):
                seed_rows.append(dict(cohort=c,variant=v,baseline=b,seed=seed,delta=d,without_seed=omit))
            checks.append(dict(cohort=c,variant=v,baseline=b,planned=j<fixed,delta=delta.mean(),lo95=lo,hi95=hi,p=p,holm=holm,
                seeds_won=(byseed<0).sum(),days_won=(byday<0).sum(),stocks_won=(delta.mean(0)<0).sum(),
                months_won=sum(byday[month==m].mean()<0 for m in np.unique(month)),loo_min=leave.min(),loo_max=leave.max()))
            if (v,b) in [('U-P','M0'),('U-P','M1'),('U-S','U-P'),('W-S','U-S'),('U-P_context','U-P')]:
                for m in np.unique(month):
                    out.append(dict(cohort=c,variant=v,baseline=b,month=m,days=(month==m).sum(),delta=byday[month==m].mean(),
                        without_month=byday[month!=m].mean()))
                for label,mask in [('fresh',counts[-212:]>0),('older_only',(counts[-212:]==0)&(recent>0)),('none_10',recent==0),
                                   ('top_10pct_actual',truth>=np.quantile(truth,.9)),('bottom_90pct_actual',truth<np.quantile(truth,.9))]:
                    details.append(dict(cohort=c,variant=v,baseline=b,subset=label,n=mask.sum(),qlike=losses[v][mask].mean(),
                        baseline_qlike=losses[b][mask].mean(),delta=delta[mask].mean(),contribution=delta[mask].sum()/delta.size))
        print(c,'UP minus M0',pd.Series((losses['U-P']-losses['M0']).mean(1),index=dates[-212:]).nsmallest(6))
    assert len(daily_stocks['study']&daily_stocks['preperiod'])==25
    np.testing.assert_allclose(np.minimum(1,np.maximum.accumulate(pairs.p.values*np.arange(len(pairs),0,-1))),pairs.holm)
    for rows,n in [(routes,'routing'),(results,'comparison'),(checks,'paired'),(seed_rows,'seeds'),(folds,'folds'),(out,'months'),(details,'subsets'),(ensemble,'ensemble'),(coverage,'coverage')]:
        write(rows,n)
    print('OK · 10800 validation entries, 90 prediction panels, 9 paired tests')

if __name__=='__main__':
    with ZipFile(sys.argv[1]) as z, ZipFile(sys.argv[2]) as r:
        verify(z,r)
        audit(z)
