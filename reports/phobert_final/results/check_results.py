"""Audit only. Never import code or deserialize PyTorch checkpoints from the results ZIP.
Run with Python, numpy, pandas and pyarrow. Arguments: new results ZIP and old results ZIP.
"""
import hashlib,io,json,sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

out=Path(__file__).resolve().parent
root=out.parents[2]
D=ZipFile(root/'dist/VieVolatility-PhoBERT-Final-Dataset.zip')
Z=ZipFile(Path(sys.argv[1]).expanduser())
old=ZipFile(Path(sys.argv[2]).expanduser())
def csv(z,name):
    return pd.read_csv(io.BytesIO(z.read(name)),dtype=str,keep_default_na=False)
def save(rows,name):
    pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.8f')
def j(name):return json.loads(Z.read(name))
def sha(x):return hashlib.sha256(x).hexdigest()
release=j('release.json')
assert release['manifest_sha256']==sha(D.read('phobert_final_train.json'))
assert release['quality']==json.loads(D.read('quality.json'))
assert all(sha(D.read(k))==v for k,v in json.loads(D.read('phobert_final_train.json')).items())
assert Z.read('train_balance.csv')==D.read('train_balance.csv')
for k in ['train.py','evaluate.py','prepare_final.py','stage_train.py']:
    assert Z.read(k)==(root/'kaggle/phobert_final'/k).read_bytes()
chosen=j('selection.json');runs=chosen['runs']
T,U,W='title_weighted','context_uniform','context_weighted'
configs=[T,U,W]
seeds=[42,123,2026]
assert {(r['experiment'],r['seed']) for r in runs}=={(n,s) for n in configs for s in seeds} and len(runs)==9
aspects=runs[0]['aspects'];levels=runs[0]['levels']
assert levels==['Absent','-2','-1','0','1','2']
def encode(df):
    return np.array([[levels.index(v) if v in levels else -1 for v in row] for row in df[aspects].values])
ev=pd.concat([csv(D,s+'.csv') for s in ['test','validation']]).set_index('id',verify_integrity=True)
assert len(ev)==1100 and set(ev.index).isdisjoint(csv(D,'train.csv').id)
passages=pd.read_parquet(io.BytesIO(D.read('passages.parquet')),columns=['id','src','source'])
p=passages[passages.id.isin(ev.index)&passages.src.ne(0)]
both=set(p.id[p.source.isin(['pdf','ocr'])])&set(p.id[~p.source.isin(['pdf','ocr'])])
groups={}
for split,ref in [('test','legacy_title_reference'),('validation','val_old')]:
    legacy=csv(D,'legacy/'+split+'.csv').set_index('id',verify_integrity=True)
    assert len(legacy)==121 and set(legacy.index)==set(ev.index[(ev.batch=='legacy')&(ev.split==split)])
    groups[ref]=legacy
    for batch,b in ev.loc[ev.split.eq(split)].groupby('batch'):
        if split=='test':
            groups['teacher_'+batch]=b
            groups['teacher_paired_'+batch]=b.loc[b.index.isin(both)]
        else:groups['val_teacher_'+batch]=b
L='legacy_title_reference';N='teacher_natural';H='teacher_challenge'
Y={k:encode(v) for k,v in groups.items()}
def scores(y,p,prob=None):
    good=y>=0
    a,b=y[good],p[good]
    cm=np.bincount(6*a+b,minlength=36).reshape((6,6))
    support=cm.sum(1)
    pred=cm.sum(0)
    f=2*cm.diagonal()/np.maximum(1,support+pred)
    use=support[1:]>0
    tp=cm[1:,1:].sum();pos=support[1:].sum();det=pred[1:].sum()
    sign=np.array([0,1,1,2,3,3])
    sc=np.bincount(4*sign[a]+sign[b],minlength=16).reshape((4,4))
    merged=2*sc.diagonal()/np.maximum(1,sc.sum(1)+sc.sum(0))
    vals=dict(cells=len(a),positive_cells=pos,detected=det,macro=f[1:][use].mean() if use.any() else 0.,
              macro_fixed=f[1:].mean(),presence=2*tp/max(1,pos+det),precision=tp/max(det,1),recall=tp/max(pos,1),
              sign_macro_fixed=merged[1:].mean(),exact_given_detected=cm.diagonal()[1:].sum()/max(1,tp),
              wrong_direction=sc[1,3]+sc[3,1],miss=cm[1:,0].sum(),false_alarm=cm[0,1:].sum())
    if prob is not None:vals.update(brier=np.mean((prob[good]-(a>0))**2))
    return vals,cm,f
test=j('test_metrics.json')
rows=[];summ=[];per_a=[];per_l=[];saved={};epoch_rows=[]
def native(n):return 'title' if n==T else 'context'
seen=set();ckhash=set()
for run in runs:
    n,s=run['experiment'],run['seed'];key=f'{n}_{s}/'
    assert run==j(key+'validation.json') and run['aspects']==aspects and run['levels']==levels
    # Read CRC and digest, never load the serialized weights.
    ckhash.add(sha(Z.read(key+'best.pt')))
    hist=csv(Z,key+'history.csv').astype(float)
    assert len(hist)==35 and len(hist.drop_duplicates(['epoch','threshold']))==35 and np.isfinite(hist.values).all()
    assert set(hist.threshold)==set(np.arange(2,9)/10) and set(hist.epoch)==set(range(1,6))
    top=hist.sort_values(['macro','presence'],ascending=False,kind='stable').iloc[0]
    assert np.allclose(top[['macro','presence','epoch','threshold']],[run[k] for k in ('validation_macro','validation_presence','epoch','threshold')])
    for e,h in hist.groupby('epoch'):
        assert h.loss.nunique()==1
        epoch_rows.append(dict(config=n,seed=s,epoch=int(e),loss=h.loss.iloc[0],best_val=h.macro.max(),at_05=h.macro[h.threshold.eq(.5)].iloc[0],at_08=h.macro[h.threshold.eq(.8)].iloc[0]))
    data=np.load(io.BytesIO(Z.read(key+'predictions.npz')),allow_pickle=False)
    ids=pd.Index(data['id'])
    assert ids.is_unique and set(ids)==set(ev.index)
    views=['title'] if n==T else ['title','article','document','context']
    one=dict(config=n,seed=s,epoch=run['epoch'],threshold=run['threshold'],loss_1=hist.loss.iloc[0],loss_5=hist.loss.iloc[-1])
    for view in views:
        pred,pr=data[view],data[view+'_presence']
        assert pred.shape==pr.shape==(1100,8) and np.isin(pred,range(6)).all() and np.all((pr>=0)&(pr<=1))
        assert np.array_equal(pred>0,pr>=run['threshold'])
        for ref,g in groups.items():
            where=ids.get_indexer(g.index)
            y,p,prob=Y[ref],pred[where],pr[where]
            saved[ref,n,s,view]=p
            m,cm,f=scores(y,p,prob)
            rows.append(dict(reference=ref,experiment=n,seed=s,view=view,articles=len(g),**m))
            if not ref.startswith('val_'):
                k=f'{n}/{s}/{ref}/{view}'
                orig=test[k]['overall']
                assert np.array_equal(cm,orig['confusion']) and np.allclose(f,orig['f1'])
                assert np.allclose([m[k] for k in ['macro','macro_fixed','presence']],[orig[k] for k in ['macro','macro_fixed','presence']])
                seen.add(k)
            if view!=native(n):continue
            if ref=='val_old':
                assert np.allclose([m['macro'],m['presence']],[run['validation_macro'],run['validation_presence']])
                one['val_fixed']=m['macro_fixed']
            one[ref]=m['macro']
            if ref in (N,H,L,'val_teacher_extension','teacher_legacy'):
                for idx,a in enumerate(aspects):
                    by,_,_=scores(y[:,idx],p[:,idx],prob[:,idx])
                    per_a.append(dict(reference=ref,experiment=n,seed=s,aspect=a,**by))
                for idx,label in enumerate(levels):
                    per_l.append(dict(reference=ref,experiment=n,seed=s,label=label,support=cm[idx].sum(),predicted=cm[:,idx].sum(),correct=cm[idx,idx],f1=f[idx]))
    summ.append(one)
assert len(ckhash)==9 and len(seen)==len(test)
df=pd.DataFrame(rows)
keys=['reference','experiment','view','seed']
recomputed=df.loc[~df.reference.str.startswith('val_')].set_index(keys)
provided=csv(Z,'test_by_seed.csv').astype({'seed':int}).set_index(keys)
cols=['articles','cells','macro','macro_fixed','presence']
assert len(provided)==len(recomputed) and np.allclose(recomputed.loc[provided.index,cols],provided[cols].astype(float))
means=df.groupby(keys[:3]).agg(articles=('articles','first'),cells=('cells','first'),positive=('positive_cells','first'),
    macro=('macro','mean'),sd=('macro','std'),macro_fixed=('macro_fixed','mean'),presence=('presence','mean'),precision=('precision','mean'),recall=('recall','mean'),
    sign_macro=('sign_macro_fixed','mean'),brier=('brier','mean'),false_alarm=('false_alarm','mean'),miss=('miss','mean'))
reported=csv(Z,'comparison.csv').set_index(keys[:3]).astype(float)
assert np.allclose(means.loc[reported.index,reported.columns],reported)
val=means.loc['val_old']
assert chosen['chosen']==max(configs,key=lambda n:val.loc[(n,native(n)),'macro'])
print('Checked',len(seen),'test matrices and',len(ckhash),'distinct checkpoint hashes. Selection',chosen['chosen'])
save(summ,'runs');save(rows,'scores');save(means.reset_index(),'means');save(epoch_rows,'epochs')
for what,detail,key in [('aspects',per_a,'aspect'),('classes',per_l,'label')]:
    save(pd.DataFrame(detail).drop(columns='seed').groupby(['reference','experiment',key]).mean().reset_index(),what)

# Two independent target definitions for the same 121 IDs. No classification or refitting.
teacher=groups['teacher_legacy'].loc[groups[L].index]
other=encode(teacher);common=other>=0
audit=[]
for n in ['C','F']:
    f=next(s for s in old.namelist() if s.startswith(n+'_') and s.endswith('/test_predictions.csv'))
    curr=csv(old,f)
    def lookup(field):
        return encode(curr.pivot(index='id',columns='aspect',values=field).loc[groups[L].index])
    assert np.array_equal(lookup('truth'),Y[L])
    pred=lookup('prediction')
    for ref,y in [('legacy',Y[L]),('teacher',other)]:
        audit.append(dict(model=n,reference=ref,**scores(y,pred)[0]))
    saved[L,n,42,'title']=pred
for ref,y in [('legacy',Y[L]),('teacher',other)]:
    for n in configs:
        ms=[scores(y,saved[L,n,s,native(n)])[0] for s in seeds]
        audit.append(dict(model=n,reference=ref,**pd.DataFrame(ms).mean().to_dict()))
save(audit,'same_articles')
print('Both known',common.sum(),'same',(Y[L][common]==other[common]).sum(),'presence mismatch',((Y[L][common]>0)!=(other[common]>0)).sum())
print(pd.DataFrame(audit)[['model','reference','macro','presence']].round(4).to_string(index=False))
# Resample articles jointly for all systems. Keep the original five-class denominator.
# CI conditions on the actual seeds; it is not a distribution over future training runs.
intervals=[]
for ref in [L,N,H,'teacher_extension','val_teacher_extension','teacher_paired_natural']:
    y=Y[ref];n=len(y)
    rng=np.random.default_rng(187)
    mult=rng.multinomial(n,np.full(n,1/n),size=2000).astype('float64')
    cache={}
    def bootstrap(model,view):
        if (model,view) in cache:return cache[model,view]
        vals=[]
        for seed in (seeds if model in configs else [42]):
            p=saved[ref,model,seed,view]
            lev=np.arange(1,6)
            a=y[...,None]==lev
            b=(p[...,None]==lev)&(y[...,None]>=0)
            num=2*(a&b).sum(1);den=a.sum(1)+b.sum(1)
            vals.append(((mult@num)/np.maximum(1,mult@den)).mean(1))
        cache[model,view]=np.mean(vals,axis=0)
        return cache[model,view]
    def measure(m,v):
        return np.mean([scores(y,saved[ref,m,s,v])[0]['macro_fixed'] for s in (seeds if m in configs else [42])])
    for a,v,b,u in [(W,'context',U,'context'),(W,'context',T,'title'),(U,'context',T,'title'),
                    (W,'context',W,'article'),(W,'context',W,'title'),(U,'context',U,'article'),
                    (U,'context',U,'title')]+([(U,'context','C','title'),(U,'context','F','title')] if ref==L else []):
        lo,hi=np.percentile((bootstrap(a,v)-bootstrap(b,u))*100,[2.5,97.5])
        intervals.append(dict(reference=ref,A=a+'/'+v,B=b+'/'+u,delta_pp=100*(measure(a,v)-measure(b,u)),lo95=lo,hi95=hi))
save(intervals,'paired_intervals')
# Show distribution shift for aspects with many unmatched or rare labels.
profiles=[]
for ref in [N,H,L,'teacher_legacy','val_teacher_extension']:
    y=Y[ref]
    for i,aspect in enumerate(aspects):
        for model in ['reference']+configs:
            vs=[y] if model=='reference' else [saved[ref,model,s,native(model)] for s in seeds]
            counts=np.mean([np.bincount(p[:,i][y[:,i]>=0],minlength=6) for p in vs],axis=0)
            profiles.append(dict(reference=ref,aspect=aspect,model=model,unknown=int((y[:,i]<0).sum()),**dict(zip(levels,counts))))
save(profiles,'aspect_distributions')
# Count rather than assume coverage of news used in the prior ST-GAT experiment.
items=pd.DataFrame(json.loads(ZipFile(root/'dist/VieVolatility-PhoBERT-Final-Inputs.zip').read('items.json')))
assert set(items[items.split.isin(['validation','test'])].id)==set(ev.index)
items=items.loc[items.day.ge('2024-04-25')].copy()
items['late_update']=items.modified.str[:10]>items.day
print('Available after NLP validation',len(items),items.split.value_counts().to_dict(),items.late_update.sum())
with ZipFile(root/'dist/VieVolatility-Research-Inputs.zip') as research:
    coverage=[]
    for cohort in ('study','preperiod'):
        news=pd.read_parquet(io.BytesIO(research.read(cohort+'/news_aligned.parquet')),columns=['ticker','url','trading_date'])
        news['day']=pd.to_datetime(news.trading_date).dt.strftime('%Y-%m-%d')
        news=news.loc[news.day.ge('2024-04-25')].drop_duplicates(['ticker','url'])
        matched=news.merge(items,on=['ticker','url','day'],how='left',validate='one_to_one')
        assert matched.id.notna().all()
        for period,g in matched.groupby(np.where(matched.day<'2025-03-01','development','test_period')):
            coverage.append(dict(cohort=cohort,period=period,news=len(g),npz=g.id.isin(ev.index).sum(),updated_after_day=g.late_update.sum()))
save(coverage,'coverage')
print(pd.DataFrame(coverage).to_string(index=False))
# Post-hoc diagnostics. No decision thresholds are tuned on these subsets.
modalities=[]
doc_ids=set(passages.id[passages.source.isin(['pdf','ocr'])])
for ref in (N,H,'teacher_extension'):
    y=Y[ref]
    docs=groups[ref].index.isin(doc_ids)
    for label,mask in [('document_window',docs),('without_document',~docs)]:
        for model in configs:
            for view in (['title'] if model==T else ['title','article','document','context']):
                metrics=[scores(y[mask],saved[ref,model,s,view][mask])[0] for s in seeds]
                modalities.append(dict(group=ref,subset=label,articles=int(mask.sum()),model=model,view=view,**pd.DataFrame(metrics).mean().to_dict()))
save(modalities,'modalities')
# Exploratory only. Do not promote a routing policy using Test scores.
routing=[]
for ref in ['val_teacher_extension','val_teacher_legacy',L,N,H,'teacher_extension','teacher_legacy']:
    has_doc=groups[ref].index.isin(doc_ids)[:,None]
    for model in [U,W]:
        for seed in seeds:
            routed=np.where(has_doc,saved[ref,model,seed,'document'],saved[ref,model,seed,'article'])
            base=scores(Y[ref],saved[ref,model,seed,'context'])[0]
            alt=scores(Y[ref],routed)[0]
            routing.append(dict(reference=ref,model=model,seed=seed,documents=int(has_doc.sum()),base_macro=base['macro'],route_macro=alt['macro'],
                base_presence=base['presence'],route_presence=alt['presence']))
save(routing,'exploratory_routing')
print(pd.DataFrame(routing).groupby(['reference','model'])[['base_macro','route_macro','base_presence','route_presence']].mean().round(4).to_string())
