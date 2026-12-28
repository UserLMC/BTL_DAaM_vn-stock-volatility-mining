"""Audit every pointer against the original Unicode slice before exporting."""
from core import *
import gzip
FIELDS=['source','page','pdf_url','pdf_sha256','ocr_confidence','src','start','end','quote']
def verify(r,row,docs):
    assert r['id']==row['id'] and r['ticker']==row['ticker'] and len(row['answers'])==8
    selected=row['selected']
    assert 0<len(selected)<=14 and selected[0]['src']==0
    for p in selected:
        assert 0<=p['src']<len(docs)
        doc=docs[p['src']]
        assert 0<=p['start']<p['end']<=len(doc['text'])
        assert p['quote']==doc['text'][p['start']:p['end']]
        assert all(doc.get(k)==p.get(k) for k in FIELDS[:5])
    output=[]
    for a,ans in zip(ASPECTS,row['answers']):
        code,ref,score,match=ans
        assert code in range(7) and ref in range(len(selected)+1) and 0<=score<=1 and 0<=match<=1
        value=LEVELS[int(code)]
        warnings=list(r['warnings'])
        if value in ('Absent','Uncertain'):assert ref==0
        if ref==0 and value not in ('Absent','Uncertain'):
            warnings.append('no_support');value='Uncertain'
        if value=='Uncertain':warnings.append('abstain')
        if value in ('-2','2'):warnings.append('extreme')
        if score<.65:warnings.append('ambiguous_label')
        if ref and match<.45:warnings.append('ambiguous_evidence')
        if ref and abs(int(value))==2 and not re.search(r'\d|kỷ lục|phá sản|mất khả năng|vỡ nợ',selected[int(ref)-1]['quote'],re.I):
            warnings.append('weak_extreme')
        ev=selected[int(ref)-1] if ref else {}
        if ref and ev['source']=='ocr' and (ev.get('ocr_confidence') or 0)<85:warnings.append('check_ocr')
        if not ref and row['parts']>len(selected):warnings.append('incomplete_view')
        if not ref and 'partial_pdf' in warnings:warnings.append('incomplete_source')
        use=(r['split']=='train' and value!='Uncertain' and not set(warnings)-{'incomplete_view','partial_pdf'} and
             not (value=='Absent' and 'incomplete_view' in warnings))
        output.append(dict(id=r['id'],ticker=r['ticker'],split=r['split'],batch=r['batch'],url=r['url'],aspect=a,
                     label=value,raw_choice=LEVELS[int(code)],label_score=score,evidence_score=match if ref else None,
                     flags='|'.join(warnings),candidate_mask=int(use),pointer=chr(64+int(ref)) if ref else '',
                     **{k:ev.get(k) for k in FIELDS}))
    return output

def main(expected=16558):
    items=load(BASE/'items.json')
    allrows=[];wide=[];passages=[]
    for j,start in enumerate(range(0,len(items),96)):
        with gzip.open(WORK/f'labels-{j:04}.json.gz','rt',encoding='utf8') as fh:records=json.load(fh)
        chunk=items[start:start+96]
        assert len(records)==len(chunk)
        for r,row in zip(chunk,records):
            docs=load(BASE/'docs'/(r['id']+'.json'))
            results=verify(r,row,docs)
            allrows.extend(results)
            for i,p in enumerate(row['selected']):
                passages.append(dict(id=r['id'],pointer=chr(65+i),**p))
            # Identical candidate text regardless of predicted labels. No old labels, explanations or inferred sentiment in input.
            text='\n'.join(p['quote'] for p in sorted(row['selected'],key=lambda x:(x['src'],x['start'])) if p['src']!=0)
            wide.append(dict(**{k:v for k,v in r.items() if k not in ('warnings','source_counts')},
                         body=text,source_warnings='|'.join(r['warnings']),scanned=row['parts'],shown=len(row['selected']),
                         sources=json.dumps(r['source_counts']),**{x['aspect']:x['label'] for x in results},
                         **{'mask_'+x['aspect']:x['candidate_mask'] for x in results}))
    evidence=pd.DataFrame(allrows)
    df=pd.DataFrame(wide)
    assert len(items)==expected and len(evidence)==expected*8 and not evidence.duplicated(['id','aspect']).any()
    assert evidence.label.isin(LEVELS).all() and evidence['quote'].notna().equals(~evidence.label.isin(['Absent','Uncertain']))
    assert not evidence.loc[evidence.split!='train','candidate_mask'].any()
    pd.DataFrame(passages).to_parquet(OUT/'selected_passages.parquet',index=False)
    evidence.to_parquet(OUT/'aspect_evidence.parquet',index=False)
    evidence.groupby(['split','batch','aspect','source'],dropna=False).size().reset_index(name='cells').to_csv(OUT/'evidence_sources.csv',index=False)
    df.groupby(['split','batch']).agg(records=('id','size'),scanned=('scanned','sum'),shown=('shown','sum'),
        flagged=('source_warnings',lambda x:int(x.ne('').sum()))).reset_index().to_csv(OUT/'context_coverage.csv',index=False)
    df.to_parquet(OUT/'all_articles.parquet',index=False)
    for (split,batch),g in df.groupby(['split','batch']):
        folder=OUT/split
        folder.mkdir(exist_ok=True)
        g.to_csv(folder/f'{split}_{batch}_ai.csv',index=False,encoding='utf-8-sig')
    # Baseline labels are read for comparison AFTER inference, never fed to the models.
    old=pd.concat([read(f'{s}/{s}_8x6.csv') for s in ['train','validation','test']])
    prior=old.melt(id_vars=['id'],value_vars=ASPECTS,var_name='aspect',value_name='previous')
    checks=evidence.merge(prior,on=['id','aspect'],how='left',validate='one_to_one')
    checks['changed']=checks.previous.notna()&checks.previous.ne(checks.label)
    checks['needs_review']=checks['flags'].ne('')|checks.changed
    checks[checks.needs_review].to_parquet(OUT/'review_queue.parquet',index=False)
    checks.groupby(['split','batch','aspect','label']).agg(n=('id','size'),masked_in=('candidate_mask','sum'),
               review=('needs_review','sum')).reset_index().to_csv(OUT/'distribution.csv',index=False)
    checks.dropna(subset=['previous']).groupby(['split','aspect','previous','label']).size().reset_index(name='n').to_csv(OUT/'label_changes.csv',index=False)
    train=checks[checks.split=='train'].copy()
    train['priority']=train.label.isin(['1','-1','2','-2']).astype(int)+train.changed.astype(int)+train['flags'].str.contains('ambiguous|weak_extreme').astype(int)
    shortlist=train.sample(frac=1,random_state=42).sort_values('priority',ascending=False,kind='stable').groupby(['aspect','label']).head(5)
    shortlist.to_csv(OUT/'train_priority_review.csv',index=False,encoding='utf-8-sig')
    # Blinded forms do not include machine predictions.
    blind=df[df.split.isin(['validation','test'])][['id','ticker','title','url']].sample(frac=1,random_state=123)
    for field in ASPECTS+['evidence','reviewer','status']:blind[field]=''
    blind.to_csv(OUT/'blind_evaluation.csv',index=False,encoding='utf-8-sig')
    report=dict(articles=len(df),splits=df.split.value_counts().to_dict(),unique_urls=int(df.url.nunique()),
                cells=len(evidence),labels=evidence.label.value_counts().to_dict(),with_evidence=int(evidence['quote'].notna().sum()),
                changed_vs_prior=int(checks.changed.sum()),compared=int(len(prior)),source_warnings=int(df.source_warnings.ne('').sum()),
                passages_scanned=int(df.scanned.sum()),passages_shown=int(df.shown.sum()),human_verified=0,
                quality_alerts=[a for a,g in evidence.groupby('aspect') if g.label.nunique()<3 or g.label.eq('Uncertain').mean()>.25 or g.label.eq('Absent').mean()>.99])
    dump(OUT/'summary.json',report)
    print(report,flush=True)
if __name__=='__main__':main()
