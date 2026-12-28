from core import *

def truth_array(df):
    return np.array([[LEVELS.index(l) if l in LEVELS[:6] else -100 for l in row] for row in df[ASPECTS].values],int)

def report(result,jobs,metrics):
    test=pd.read_csv(OUT/'test.csv',dtype=str,keep_default_na=False).set_index('id')
    legacy=read('reference/test.csv').set_index('id')
    assert len(legacy)==121 and set(legacy.index)==set(test.index[test.batch=='legacy'])
    coverage=load(BASE/'index.json')
    groups=[('legacy_title_reference',legacy)]
    groups.extend(('teacher_'+batch,g) for batch,g in test.groupby('batch'))
    groups.extend(('teacher_paired_'+batch,g.loc[[uid for uid in g.index if min(coverage[uid])>=0]])
                  for batch,g in test.groupby('batch'))
    rows=[];details={}
    for name,seed in jobs:
        pred=np.load(result/f'{name}_{seed}'/'predictions.npz')
        index=pd.Index(pred['id'])
        assert index.is_unique and not set(test.index)-set(index)
        for group,refs in groups:
            if refs.empty:continue
            y=truth_array(refs)
            if not (y>=0).any():continue
            for view in ['title','article','document','context']:
                if view not in pred:continue
                p=pred[view][index.get_indexer(refs.index)]
                m=metrics(y,p)
                rows.append(dict(experiment=name,seed=seed,reference=group,view=view,articles=len(refs),cells=m['n'],
                                 macro=m['macro'],macro_fixed=m['macro_fixed'],presence=m['presence']))
                details[f'{name}/{seed}/{group}/{view}']=dict(overall=m,by_aspect={a:metrics(y[:,j],p[:,j]) for j,a in enumerate(ASPECTS) if (y[:,j]>=0).any()})
    dump(result/'test_metrics.json',details)
    frame=pd.DataFrame(rows)
    frame.to_csv(result/'test_by_seed.csv',index=False)
    comp=frame.groupby(['reference','experiment','view']).agg(articles=('articles','first'),macro=('macro','mean'),
            sd=('macro','std'),macro_fixed=('macro_fixed','mean'),presence=('presence','mean'))
    comp.to_csv(result/'comparison.csv')
    print(comp.loc['legacy_title_reference'])
