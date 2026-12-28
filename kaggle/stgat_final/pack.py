"""Build the private input without deserializing model weights or exporting test labels."""
from zipfile import ZipFile, ZIP_DEFLATED
import io, json, hashlib, sys
import numpy as np
import pandas as pd
from core import BASE, COHORTS, ASPECTS, NLP, START, LEVELS, Path

DIST = BASE.parents[1]/'dist'
TARGET = DIST/'VieVolatility-ST-GAT-Final-Inputs.zip'
def sha(b):
    return hashlib.sha256(b).hexdigest()

def pack(models):
    manifest = {}
    with ZipFile(models) as runs, ZipFile(DIST/'VieVolatility-Research-Inputs.zip') as research, \
         ZipFile(DIST/'VieVolatility-PhoBERT-Final-Dataset.zip') as data, \
         ZipFile(DIST/'VieVolatility-PhoBERT-Final-Inputs.zip') as source, \
         ZipFile(TARGET.with_suffix('.tmp'),'w',ZIP_DEFLATED,compresslevel=1) as out:
        def put(name,b):
            assert name not in manifest
            manifest[name]=sha(b)
            out.writestr(name,b)
        def csv(z,key):
            return pd.read_csv(io.BytesIO(z.read(key)),dtype=str,keep_default_na=False)
        assert sha(data.read('phobert_final_train.json'))==json.loads(runs.read('release.json'))['manifest_sha256']
        items=pd.DataFrame(json.loads(source.read('items.json')))
        assert items.id.is_unique and len(items)==16558
        val=csv(data,'validation.csv')
        legacy=csv(research,'validation/validation_8x6.csv')
        assert len(val)==250 and len(legacy)==121 and set(legacy.id)<=set(val.id)
        rows=items[(items.day>=START)|items.id.isin(val.id)].copy()
        rows['calibration']=rows.id.isin(val.id)
        assert (rows.calibration==(rows.day<START)).all() and len(rows)==6292
        assert set(rows.loc[~rows.calibration,'split'])=={'test','reserve'}
        assert not set(rows.url)&(set(csv(research,'train/train_8x6.csv').url)|set(csv(data,'train.csv').url))
        for ref in [val,legacy,csv(data,'test.csv'),csv(data,'reserve.csv')]:
            assert len(rows.merge(ref,on=['id','ticker','title','url']))==ref.id.isin(rows.id).sum()
        for key,frame in [('title',legacy),('context',val)]:
            put(f'calibration/{key}.csv',frame[['id',*ASPECTS]].to_csv(index=False).encode())
        old=json.loads(research.read('research_inputs.json'))
        def original(k):
            b=research.read(k)
            assert sha(b)==old[k]
            put(k,b)
        original('C/best.pt')
        ref=csv(research,'C/validation_predictions.csv')
        ref=ref.pivot(index='id',columns='aspect',values='prediction').loc[legacy.id,ASPECTS]
        put('C/replay.csv',ref.to_csv().encode())
        for c,n in zip(COHORTS,[5430,5206]):
            for k in ['market_tensors.pt','graph_adj_tensors_v2.pt','trading_calendar.csv']:
                original(c+'/'+k)
            a=pd.read_parquet(io.BytesIO(research.read(c+'/news_aligned.parquet')))
            a['day']=pd.to_datetime(a.trading_date).dt.strftime('%Y-%m-%d')
            a['published']=pd.to_datetime(a.published_dt).dt.strftime('%Y-%m-%d %H:%M:%S')
            a=a[a.day>=START].drop_duplicates(['ticker','url'])
            ids=rows.merge(a,on=['ticker','url','title','published','day'],validate='one_to_one').id
            assert len(ids)==len(a)==n
            rows[c]=rows.id.isin(ids)
        assert (rows[COHORTS].any(axis=1)==~rows.calibration).all()
        passages=pd.read_parquet(io.BytesIO(data.read('passages.parquet')))
        passages=passages[passages.id.isin(rows.id)].copy()
        assert set(passages.id)==set(rows.id)
        def summarize(key):
            return passages.groupby('id')[key].agg(lambda v:'|'.join(sorted(set(v.dropna())-{''})))
        rows['pdf_hashes']=rows.id.map(summarize('pdf_sha256'))
        rows['sources']=rows.id.map(summarize('source'))
        rows['warnings']=rows.warnings.map('|'.join)
        cols=['id','ticker','title','url','published','day','modified','pdf_hashes','sources','warnings','calibration',*COHORTS]
        put('articles.parquet',rows[cols].sort_values('id').to_parquet(index=False))
        put('passages.parquet',passages[['id','src','start','source','quote']].to_parquet(index=False))
        for tag,(name,seed) in NLP.items():
            prefix=f'{name}_{seed}/'
            meta=json.loads(runs.read(prefix+'validation.json'))
            assert (meta['experiment'],meta['seed'],meta['aspects'],meta['levels'])==(name,seed,ASPECTS,LEVELS)
            put(tag+'/best.pt',runs.read(prefix+'best.pt'))
            b=runs.read(prefix+'predictions.npz')
            with np.load(io.BytesIO(b),allow_pickle=False) as check:
                assert len(check['id'])==1100 and set(check['id'])==set(val.id)|set(csv(data,'test.csv').id)
            put(tag+'/replay.npz',b)
        assert len({h for k,h in manifest.items() if k.endswith('best.pt')})==7
        out.writestr('stgat_final.json',json.dumps(manifest,sort_keys=True))
    TARGET.with_suffix('.tmp').replace(TARGET)
    print(TARGET,len(manifest),TARGET.stat().st_size)

if __name__=='__main__':
    pack(Path(sys.argv[1]).expanduser())
