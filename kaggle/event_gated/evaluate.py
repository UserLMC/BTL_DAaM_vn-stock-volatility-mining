"""Score every branch on identical observed rows. No selection or threshold search."""
import json
import numpy as np
import pandas as pd
from core import COHORTS,OUT,DATA

def qlike(y,p):
    r=(np.maximum(y,1e-6)/np.maximum(p,1e-6))**2
    return r-1-np.log(r)

def holm(p):
    order=np.argsort(p)
    out=np.empty(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate(np.asarray(p)[order]*np.arange(len(p),0,-1)))
    return out

def score(d,cohort,plan):
    names=plan['variants']
    assert names==['M0','M1','U-P','Gate-M1','Gate-U-P']
    assert not d.duplicated(['date','ticker']).any() and d.groupby('date').ticker.nunique().eq(30).all()
    assert (d.news_session<d.date).all() and d.date.min()>plan['design_cutoff']
    assert d.loc[~d.observed,'actual'].isna().all() and d.groupby('date')['observed'].sum().min()>0
    for v in ['M1','U-P']:
        assert np.array_equal(d['Gate-'+v],np.where(d.new_events>0,d[v],d.M0))
    d=d[d.observed].copy()
    y=d.actual.to_numpy(float)
    pred=d[names].to_numpy(float)
    assert np.isfinite(pred).all() and (pred>0).all() and np.isfinite(y).all() and (y>=0).all()
    loss=qlike(y[:,None],pred)
    metrics=[]; tests=[]; groups=[]
    months=d.date.str[:7]
    fresh=d.new_events.to_numpy()>0
    assert fresh.any() and not fresh.all()
    for j,v in enumerate(names):
        err=pred[:,j]-y
        metrics.append(dict(cohort=cohort,variant=v,days=d.date.nunique(),cells=len(d),fresh=int(fresh.sum()),
            qlike=loss[:,j].mean(),gain_vs_M0_pct=100*(1-loss[:,j].mean()/loss[:,0].mean()),
            rmse=np.sqrt(np.mean(err**2)),mae=np.abs(err).mean()))
        for label,mask in [('fresh',fresh),('no_fresh',~fresh),*[(m,(months==m).to_numpy()) for m in sorted(months.unique())]]:
            groups.append(dict(cohort=cohort,variant=v,subset=label,n=int(mask.sum()),qlike=loss[mask,j].mean(),
                               delta_M0=(loss[mask,j]-loss[mask,0]).mean()))
    daily=pd.DataFrame(loss,columns=names).assign(date=d.date.values).groupby('date')
    counts=daily.size().to_numpy()
    sums=daily.sum()
    n=len(counts)
    cfg=plan['bootstrap']
    block,draws=cfg['block'],cfg['draws']
    assert n>=block
    start=np.random.default_rng(cfg['seed']).integers(n,size=(draws,(n+block-1)//block))
    idx=((start[:,:,None]+np.arange(block))%n).reshape(draws,-1)[:,:n]
    for a,b in plan['contrasts']:
        diff=(sums[a]-sums[b]).values
        delta=diff.sum()/counts.sum()
        sim=diff[idx].sum(1)/counts[idx].sum(1)
        lo,hi=np.quantile(sim,[.025,.975])
        p=(1+(np.abs(sim-delta)>=abs(delta)).sum())/(draws+1)
        tests.append(dict(cohort=cohort,variant=a,baseline=b,delta=delta,lo95=lo,hi95=hi,p=p,
                          days_won=int((diff<0).sum()),days_tied=int((diff==0).sum())))
    return metrics,tests,groups

def main():
    plan=json.loads((DATA/'protocol.json').read_text())
    metrics=[]; tests=[]; groups=[]
    for cohort in COHORTS:
        folder=OUT/cohort
        frame=pd.read_parquet(folder/'predictions.parquet')
        with np.load(folder/'members.npz') as saved:
            assert saved['seeds'].tolist()==plan['seeds']
            assert saved['variants'].tolist()==plan['variants'][:3]
            assert np.array_equal(saved['counts'].ravel(),frame.new_events.values)
            member=saved['pred'].astype(float)
            for j,v in enumerate(saved['variants']):
                np.testing.assert_allclose(member[j].mean(0).ravel(),frame[v],atol=1e-12)
        m,t,g=score(frame,cohort,plan)
        metrics.extend(m);tests.extend(t);groups.extend(g)
    table=pd.DataFrame(metrics)
    paired=pd.DataFrame(tests)
    paired['holm']=holm(paired.p.values)
    paired['supports_reduction']=(paired.delta<0)&(paired.holm<.05)
    table.to_csv(OUT/'comparison.csv',index=False)
    paired.to_csv(OUT/'paired.csv',index=False)
    pd.DataFrame(groups).to_csv(OUT/'sensitivity.csv',index=False)
    print(table.to_string(index=False))
    print(paired.to_string(index=False))
    print('Hồi cứu 2026. Không phải kết quả dự báo trực tiếp hoặc lợi nhuận danh mục.')

if __name__=='__main__':main()
