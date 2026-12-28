"""Read a checksum-pinned reviewed release, either expanded or as a ZIP."""
from core import *
from zipfile import ZipFile,is_zipfile
import sys,shutil

MARKER='phobert_final_train.json'
def digest(b):return hashlib.sha256(b).hexdigest()
def source(root,stamp):
    for path in root.rglob(MARKER):
        data=path.read_bytes()
        if digest(data)==stamp:
            yield json.loads(data),lambda name:(path.parent/name).read_bytes()
    for path in root.rglob('*.zip'):
        if not is_zipfile(path):continue
        with ZipFile(path) as z:
            for name in z.namelist():
                if Path(name).name!=MARKER:continue
                data=z.read(name)
                if digest(data)==stamp:
                    prefix=name[:-len(MARKER)]
                    yield json.loads(data),lambda k:z.read(prefix+k)
def stage(root,stamp):
    OUT.mkdir(exist_ok=True,parents=True)
    (DATA/'reference').mkdir(exist_ok=True,parents=True)
    for manifest,readfile in source(root,stamp):
        for name,checksum in manifest.items():
            b=readfile(name)
            if digest(b)!=checksum:raise ValueError('Sai checksum '+name)
            if name.startswith('legacy/'):(DATA/'reference'/Path(name).name).write_bytes(b)
            elif name in ('train.csv','validation.csv','test.csv','train_balance.csv','quality.json','passages.parquet'):
                (OUT/name).write_bytes(b)
        break
    else:raise ValueError('Gắn đúng VieVolatility-PhoBERT-Final-Dataset.zip đã rà soát, có phobert_final_train.json')
    qa=load(OUT/'quality.json')
    assert qa['alerts']==[] and qa['missing_train_cells']==0 and qa['cells']==132464
    seen=set();urls=set()
    for split,size in [('train',9195),('validation',250),('test',850)]:
        df=pd.read_csv(OUT/(split+'.csv'),dtype=str,keep_default_na=False)
        assert len(df)==df.id.nunique()==size and df.split.eq(split).all()
        assert not seen.intersection(df.id)
        seen.update(df.id)
        masks=df[['mask_'+a for a in ASPECTS]].astype(int)
        assert masks.isin([0,1]).all().all()
        if split=='train':
            urls.update(df.url)
            assert int(masks.to_numpy().sum())==qa['kept_train']
            assert int(masks.any(axis=1).sum())==qa['kept_articles']
            weights=pd.read_csv(OUT/'train_balance.csv',dtype={'label':str})
            assert len(weights)==48 and not weights.duplicated(['aspect','label']).any()
            for a in ASPECTS:
                labels=df.loc[masks['mask_'+a].eq(1),a]
                assert set(labels)==set(LEVELS[:6])
                assert labels.value_counts().to_dict()==weights[weights.aspect==a].set_index('label').kept.to_dict()
                for y,w in [(labels.ne('Absent').astype(int),'presence_weight'),(labels[labels.ne('Absent')],'sentiment_weight')]:
                    count=y.value_counts()
                    for label,n in count.items():
                        records=weights[weights.aspect.eq(a)]
                        sel=records.label.eq(label) if w=='sentiment_weight' else records.label.ne('Absent').eq(bool(label))
                        expect=np.clip(np.sqrt(len(y)/(len(count)*n)),.5,4.)
                        assert sel.any() and np.allclose(records.loc[sel,w],expect)
        else:
            assert not masks.to_numpy().any() and not urls.intersection(df.url)
            prev=read('reference/'+split+'.csv')
            assert len(prev)==121 and set(prev.id)==set(df.id[df.batch.eq('legacy')])
            assert prev[ASPECTS].isin(LEVELS[:6]).all().all()
    assert set(pd.read_parquet(OUT/'passages.parquet',columns=['id']).id)>=seen
    print('Dataset OK · 48/48 ·',qa['kept_articles'],'bài train ·',qa['kept_train'],'ô nhãn hợp lệ',flush=True)
    print('Dưới 10 mẫu',qa['low_support'])
    dump(BASE/'release.json',dict(manifest_sha256=stamp,quality=qa))
if __name__=='__main__':stage(Path('/kaggle/input'),sys.argv[1])
