"""Lock on validation. Paired circular block bootstrap on retrospective test dates."""
import json,hashlib,sys
import numpy as np
import pandas as pd
from features import PRIMARY,NAMES,SEEDS,choose
from core import OUT,COHORTS

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def lock():
    decisions={}
    for c in COHORTS:
        folder=OUT/c
        path=folder/'validation_ranking.csv'
        ranked=pd.read_csv(path)
        hist=pd.read_csv(folder/'validation_history.csv')
        pd.testing.assert_frame_equal(choose(hist),ranked)
        main=ranked[ranked.variant.isin(PRIMARY)]
        decisions[c]=dict(winner=main.variant.iloc[0],candidate=main[~main.variant.isin(['M0','M1'])].variant.iloc[0],
                          epochs=dict(zip(ranked.variant,ranked.epoch)),digest=digest(path))
        selected=hist.merge(ranked[['variant','epoch']],on=['variant','epoch'])
        selected.to_csv(folder/'validation_by_fold_seed.csv',index=False)
        metrics=['qlike','rmse','mae']
        folds=selected.groupby(['fold','variant'],as_index=False)[metrics].mean()
        for name in ['M0','M1']:
            folds['delta_'+name]=folds.qlike-folds.fold.map(folds[folds.variant==name].set_index('fold').qlike)
        folds.to_csv(folder/'validation_by_fold.csv',index=False)
        best=hist.groupby(['variant','epoch'],as_index=False)[metrics].mean()
        best.sort_values(['qlike','rmse','epoch']).drop_duplicates('variant').to_csv(folder/'independent_epochs.csv',index=False)
    (OUT/'locked.json').write_text(json.dumps(decisions,indent=2))
    print(decisions)

def report(draws=5000):
    decisions=json.loads((OUT/'locked.json').read_text())
    pairs,table,loo=[],[],[]
    for c in COHORTS:
        folder=OUT/c
        rows=pd.read_csv(folder/'test_by_seed.csv')
        decision=decisions[c]
        assert digest(folder/'validation_ranking.csv')==decision['digest']
        assert len(rows)==len(SEEDS)*len(NAMES) and (rows.epoch==rows.variant.map(decision['epochs'])).all()
        ranking=pd.read_csv(folder/'validation_ranking.csv').rename(columns={k:'validation_'+k for k in ['qlike','rmse','mae']})
        summary=rows.groupby('variant').agg(test_qlike=('qlike','mean'),sd=('qlike','std'),test_rmse=('rmse','mean'),test_mae=('mae','mean')).reset_index()
        compare=ranking.merge(summary,on='variant',validate='one_to_one')
        for name in ['M0','M1']:
            compare['delta_'+name]=compare.test_qlike-compare.loc[compare.variant==name,'test_qlike'].item()
        table.append(compare.assign(cohort=c,selected=compare.variant==decision['winner']))
        losses={}
        truth=None
        for name in NAMES:
            for seed in SEEDS:
                d=pd.read_parquet(folder/f'{name}_{seed}.parquet').sort_values(['date','ticker']).reset_index(drop=True)
                y=d[['date','ticker','actual']]
                assert not y.duplicated(['date','ticker']).any() and (truth is None or y.equals(truth))
                truth=y
                r=(d.actual.astype(float).clip(lower=1e-6)/d.forecast.astype(float).clip(lower=1e-6))**2
                loss=r-1-np.log(r)
                assert np.isclose(loss.mean(),rows[(rows.variant==name)&(rows.seed==seed)].qlike.item())
                losses[name,seed]=loss.groupby(d.date).sum()
        frame=pd.DataFrame(losses)
        counts=truth.groupby('date').size().reindex(frame.index).values
        assert frame.notna().all().all() and counts.sum()==len(truth)
        n=len(frame)
        start=np.random.default_rng(42).integers(n,size=(draws,(n+9)//10))
        idx=((start[:,:,None]+np.arange(10))%n).reshape(draws,-1)[:,:n]
        candidate=decision['candidate']
        contrasts=[('U-P','M1'),('U-S','U-P'),('W-S','U-S'),(candidate,'M0'),(candidate,'M1')]
        for a,b in dict.fromkeys(contrasts):
            x=frame[a]-frame[b]
            values=x.mean(axis=1).values
            delta=values.sum()/counts.sum()
            sims=values[idx].sum(axis=1)/counts[idx].sum(axis=1)
            lo,hi=np.quantile(sims,[.025,.975])
            p=(1+np.sum(abs(sims-delta)>=abs(delta)))/(draws+1)
            pairs.append(dict(cohort=c,variant=a,baseline=b,delta=delta,lo95=lo,hi95=hi,p=p))
            for seed in SEEDS:
                loo.append(dict(cohort=c,variant=a,baseline=b,omitted=seed,
                                delta=x.drop(columns=seed).mean(axis=1).sum()/counts.sum()))
    t=pd.DataFrame(pairs).sort_values('p')
    t['holm']=(t.p*np.arange(len(t),0,-1)).cummax().clip(upper=1)
    t.to_csv(OUT/'paired_test.csv',index=False)
    pd.DataFrame(loo).to_csv(OUT/'leave_one_seed_out.csv',index=False)
    result=pd.concat(table,ignore_index=True)
    main=result[result.variant.isin(PRIMARY)]
    main.to_csv(OUT/'comparison.csv',index=False)
    extra=result[~result.variant.isin(PRIMARY)].copy()
    extra['title']=extra.variant.str.replace('_context','',regex=False)
    extra=extra.merge(main[['cohort','variant','test_qlike']].rename(columns={'variant':'title','test_qlike':'title_qlike'}),on=['cohort','title'])
    extra['delta_title']=extra.test_qlike-extra.title_qlike
    extra.to_csv(OUT/'context_sensitivity.csv',index=False)
    print(main.to_string(index=False))
    print(extra.to_string(index=False))

if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:report()
