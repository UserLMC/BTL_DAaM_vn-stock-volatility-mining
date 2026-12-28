"""Validate every retrieved Unicode span in source order, without re-encoding it."""
from pathlib import Path
import hashlib,json,gzip,sys,tempfile
from zipfile import ZipFile,ZIP_DEFLATED
from collections import Counter
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
CTX=ROOT/'kaggle/context_labels'
sys.path.insert(0,str(CTX))
import core
from export import FIELDS

def run(resume):
    folder=ROOT/'reports/phobert_final'
    folder.mkdir(parents=True,exist_ok=True)
    target=ROOT/'dist/VieVolatility-PhoBERT-Final-Inputs.zip'
    with tempfile.TemporaryDirectory() as tmp,ZipFile(ROOT/'dist/VieVolatility-Context-Inputs.zip') as raw,ZipFile(resume) as z:
        core.BASE=core.DATA=core.OUT=Path(tmp)
        manifest=raw.read('context_manifest.json')
        conf=json.loads(z.read('context_run.json'))
        protocol=core.sha(hashlib.sha256(manifest).hexdigest()+''.join((CTX/k).read_text() for k in ['core.py','label.py','export.py']))
        assert conf['protocol'] in (protocol,'77fdf367a061673781e67ef3886a99d2df30844fa18e94a41f062a265fd6cbd1') and conf['models']==core.MODELS
        for key,digest in json.loads(manifest).items():
            b=raw.read(key)
            assert hashlib.sha256(b).hexdigest()==digest
            path=Path(tmp)/key
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_bytes(b)
        def batches():
            for n in range(173):
                rows=json.loads(gzip.decompress(z.read(f'passages-{n:04}.json.gz')))
                assert len(rows)==min(96,16558-96*n)
                yield from rows
        source=batches()
        counts=[]
        orig=core.dump
        def check(path,docs):
            if path.name=='items.json':return orig(path,docs)
            row=next(source)
            assert row['id']==path.stem and 'answers' not in row
            parts=row['selected']
            assert parts[0]['src']==0 and 0<len(parts)<=min(14,row['parts'])
            assert len(set((p['src'],p['start'],p['end']) for p in parts))==len(parts)
            for p in parts:
                assert 0<=p['src']<len(docs)
                d=docs[p['src']]
                assert all(d.get(k)==p.get(k) for k in FIELDS[:5])
                assert 0<=p['start']<p['end']<=len(d['text'])
                assert d['text'][p['start']:p['end']]==p['quote']
            kinds=Counter(p['source'] for p in parts)
            counts.append(dict(id=row['id'],ticker=row['ticker'],selected=len(parts),scanned=row['parts'],
                               only_title=all(p['src']==0 for p in parts),partial=row['parts']>len(parts),
                               **{k:kinds[k] for k in ['title','lead','body','pdf','ocr','excerpt','excerpt_body']}))
        core.dump=check
        try:core.prepare()
        finally:core.dump=orig
        assert next(source,None) is None
        items=core.load(Path(tmp)/'items.json')
        df=pd.DataFrame(counts)
        assert len(df)==df.id.nunique()==16558 and list(df.ticker)==[r['ticker'] for r in items]
        df['split']=[r['split'] for r in items]
        df['duplicate']=['duplicate_check' in r['warnings'] for r in items]
        df['incomplete_pdf']=['partial_pdf' in r['warnings'] for r in items]
        df['with_pdf_or_ocr']=df.pdf.add(df.ocr).gt(0)
        summary=df.drop(columns=['id','ticker']).assign(records=1).groupby('split').sum()
        summary.loc['total']=summary.sum()
        print(summary.to_string())
        summary.to_csv(folder/'retrieval_audit.csv')
        with ZipFile(target.with_suffix('.tmp'),'w') as out:
            hashes={}
            def put(name,buf,compression=ZIP_DEFLATED):
                hashes[name]=hashlib.sha256(buf).hexdigest()
                out.writestr(name,buf,compress_type=compression)
            put('passages.pack',resume.read_bytes(),0)
            put('items.json',(Path(tmp)/'items.json').read_bytes())
            for split in ['train','validation','test']:
                put('reference/'+split+'.csv',raw.read(split+'/'+split+'_8x6.csv'))
            put('unverified_page_keys.csv',(Path(tmp)/'unverified_page_keys.csv').read_bytes())
            put('retrieval_audit.csv',(folder/'retrieval_audit.csv').read_bytes())
            out.writestr('phobert_final_inputs.json',json.dumps(hashes,sort_keys=True))
        target.with_suffix('.tmp').replace(target)
        print(target,target.stat().st_size)
if __name__=='__main__':run(Path.home()/'Downloads/VieVolatility-Context-Resume.zip')
