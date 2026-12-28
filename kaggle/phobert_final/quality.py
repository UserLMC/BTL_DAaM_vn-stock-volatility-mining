"""Evidence-linked silver labels, with train-only weights and abstentions."""
from core import *
from zipfile import ZipFile, ZIP_DEFLATED
import gzip,shutil

def validate(r,row,original):
    assert row['id']==r['id']==original['id'] and row['ticker']==r['ticker']==original['ticker']
    assert row['parts']==original['parts'] and len(row['answers'])==8
    seg=row['selected']
    assert seg and seg==original['selected'][:len(seg)],'Đoạn trích không khớp kho đã kiểm tra'
    result=[]
    for a,(code,ptr,score,conf) in zip(ASPECTS,row['answers']):
        assert code in range(7) and ptr in range(len(seg)+1) and 0<=score<=1 and 0<=conf<=1
        code=int(code);ptr=int(ptr)
        if code in [0,6]:assert not ptr
        value=LEVELS[code] if ptr or code==0 else 'Uncertain'
        p=seg[ptr-1] if ptr else {}
        flags=set(r['warnings'])
        if value=='Uncertain':flags.add('abstain')
        if score<.65:flags.add('weak_choice')
        if ptr and conf<.35:flags.add('weak_pointer')
        if p.get('source')=='ocr' and (p.get('ocr_confidence') or 0)<85:flags.add('weak_ocr')
        if code==0 and (len(seg)<row['parts'] or 'partial_pdf' in flags):flags.add('incomplete_absence')
        if value in ['2','-2']:
            flags.add('extreme')
            if score<.8 or conf<.5 or not re.search(r'\d|kỷ lục|phá sản|mất khả năng|vỡ nợ|khủng hoảng',p['quote'],re.I):
                flags.add('weak_extreme')
        if ptr and p['source'] in ['ocr','pdf'] and (not p.get('pdf_sha256') or not p.get('page')):flags.add('missing_page_ref')
        if ptr and len(p['quote'].strip())<12:flags.add('short_quote')
        usable=r['split']=='train' and not flags-{'extreme','partial_pdf'}
        result.append(dict(id=r['id'],ticker=r['ticker'],url=r['url'],split=r['split'],batch=r['batch'],
                    aspect=a,label=value,score=score,evidence_score=conf if ptr else None,
                    kept=usable,flags='|'.join(sorted(flags)),pointer=ptr,**p))
    return result

def weights(values,size):
    counts=np.bincount(np.asarray(values,dtype=int),minlength=size)
    w=np.zeros(size,float)
    nonzero=counts>0
    if nonzero.any():
        w[nonzero]=np.sqrt(counts.sum()/(nonzero.sum()*counts[nonzero])).clip(.5,4)
    return counts.tolist(),w.tolist()

def plan(evidence):
    train=evidence[evidence.split.eq('train')]
    rows=[];alerts=[]
    for a in ASPECTS:
        group=train[train.aspect.eq(a)]
        selected=group.loc[group.kept,'label']
        y=np.array([LEVELS.index(x) for x in selected],int)
        assert (y<6).all()
        n,pw=weights(y>0,2)
        counts,sw=weights(y[y>0]-1,5)
        if min(n)<5:alerts.append(a+' thiếu mẫu hiện diện hoặc vắng')
        if group.label.eq('Uncertain').mean()>.35:alerts.append(a+' quá nhiều nhãn không chắc')
        before=group.label.value_counts()
        for j,l in enumerate(LEVELS[:6]):
            rows.append(dict(aspect=a,label=l,raw=int(before.get(l,0)),kept=int(n[0] if not j else counts[j-1]),
                             presence_weight=pw[int(j>0)],sentiment_weight=0 if j==0 else sw[j-1]))
    if train.loc[train.kept,'id'].nunique()<1000:alerts.append('Dưới 1.000 bài có nhãn khả dụng')
    for l in ['-1','0','1']:
        if not (train.kept&train.label.eq(l)).any():alerts.append('Thiếu toàn bộ mức '+l)
    return pd.DataFrame(rows),alerts

def main(expected=16558,review=None):
    items=load(DATA/'items.json')
    labels=[];wide=[];passages=[]
    with ZipFile(DATA/'passages.pack') as z:
        for j,start in enumerate(range(0,len(items),96)):
            orig=json.loads(gzip.decompress(z.read(f'passages-{j:04}.json.gz')))
            with gzip.open(WORK/f'labels-{j:04}.json.gz','rt',encoding='utf8') as f:results=json.load(f)
            subset=items[start:start+96]
            assert len(subset)==len(results)==len(orig)
            for r,row,original in zip(subset,results,orig):
                checked=validate(r,row,original)
                if review is not None:checked=review(r,row,checked)
                labels.extend(checked)
                # Keep input selection independent of answers. No model-picked pointer is used to choose features.
                for n,p in enumerate(row['selected']):passages.append(dict(id=r['id'],pointer=n+1,**p))
                wide.append(dict(id=r['id'],ticker=r['ticker'],title=r['title'],url=r['url'],split=r['split'],batch=r['batch'],
                    scanned=row['parts'],shown=len(row['selected']),warnings='|'.join(r['warnings']),
                    **{x['aspect']:x['label'] for x in checked},**{'mask_'+x['aspect']:int(x['kept']) for x in checked}))
    ev=pd.DataFrame(labels);df=pd.DataFrame(wide)
    assert df.id.is_unique and len(df)==expected and len(ev)==8*expected and not ev.duplicated(['id','aspect']).any()
    assert not ev.loc[ev.split!='train','kept'].any()
    if 'quote' not in ev:ev['quote']=None  # All abstentions or absences still need a QA report.
    assert ev['quote'].notna().equals(~ev.label.isin(['Absent','Uncertain']))
    dist,alerts=plan(ev)
    for split,rows in df.groupby('split'):
        rows.to_csv(OUT/(split+'.csv'),index=False,encoding='utf-8-sig')
    old=pd.concat([read('reference/'+s+'.csv') for s in ['train','validation','test']])
    old=old.melt(id_vars=['id'],value_vars=ASPECTS,var_name='aspect',value_name='prior')
    ev=ev.merge(old,on=['id','aspect'],how='left',validate='one_to_one')
    ev['changed']=ev.prior.notna()&ev.prior.ne(ev.label)
    ev.to_parquet(OUT/'evidence.parquet',index=False)
    pd.DataFrame(passages).to_parquet(OUT/'passages.parquet',index=False)
    dist.to_csv(OUT/'train_balance.csv',index=False)
    ev.groupby(['split','batch','aspect','label']).size().reset_index(name='n').to_csv(OUT/'label_counts.csv',index=False)
    ev.dropna(subset=['prior']).groupby(['split','aspect','prior','label']).size().reset_index(name='n').to_csv(OUT/'changes.csv',index=False)
    sample=ev[ev.split.eq('train')].sample(frac=1,random_state=42)
    sample.groupby(['aspect','label','kept']).head(5).to_csv(OUT/'train_review_sample.csv',index=False,encoding='utf-8-sig')
    blind=df[df.split.isin(['validation','test'])][['id','ticker','title','url']].copy()
    for a in ASPECTS+['reviewer','evidence']:blind[a]=''
    blind.sample(frac=1,random_state=42).to_csv(OUT/'blind_review.csv',index=False,encoding='utf-8-sig')
    for name in ['retrieval_audit.csv','unverified_page_keys.csv']:shutil.copyfile(DATA/name,OUT/name)
    train=ev.loc[ev.split.eq('train')]
    unsure=train.label.eq('Uncertain').groupby(train.aspect).agg(['sum','size','mean'])
    summary=dict(n=len(df),cells=len(ev),kept_train=int(ev.kept.sum()),kept_articles=int(ev.loc[ev.kept,'id'].nunique()),
        uncertain_train_by_aspect=unsure.rename(columns={'sum':'count','size':'total','mean':'fraction'}).to_dict('index'),
        empty_train_groups=dist.loc[dist.kept.eq(0),['aspect','label']].to_dict('records'),
        labels=ev.label.value_counts().to_dict(),support=int(ev['quote'].notna().sum()),uncertain=int(ev.label.eq('Uncertain').sum()),
        missing_train_cells=int(dist.kept.eq(0).sum()),alerts=alerts,human_verified=0)
    dump(OUT/'quality.json',summary)
    print(summary,flush=True)
    if review is not None:return summary
    path=WORK.parent/'VieVolatility-PhoBERT-Final-Dataset.zip'
    with ZipFile(path.with_suffix('.part'),'w',ZIP_DEFLATED,compresslevel=2) as z:
        for p in OUT.iterdir():
            if p.is_file():z.write(p,p.name)
        for split in ['validation','test']:z.write(DATA/'reference'/(split+'.csv'),'legacy/'+split+'.csv')
    path.with_suffix('.part').replace(path)
if __name__=='__main__':main()
