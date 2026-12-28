from pathlib import Path
import csv,hashlib,json,os,sys
from zipfile import ZipFile,is_zipfile

NAMES=dict(A='baseline_4x4',B='unweighted_8x6',C='class_weights_8x6',D='event_weights_8x6',
           E='balanced_sampling_8x6',F='event_weights_extra_nlp_8x6')
JOBS=('ACE','BDF')
MODEL='wonrax/phobert-base-vietnamese-sentiment'
REVISION='9076a5896971b5d551588fe8a51c722c89731d36'
MODEL_HASH='c09addc0848350e599eaba524a84fadd1339d1be8b96e724338c5804f8eb8b40'
MANIFEST='phobert_dataset.json'
SEED=42
MAX_LEN=224

def require(test,message):
    if not test:raise ValueError(message)

def dump(path,obj):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def locate(root,dest,expected):
    # Never execute files from a dataset or extract arbitrary archive paths.
    def match(raw):return hashlib.sha256(raw).hexdigest()==expected
    dirs=[p for p in root.rglob(MANIFEST) if match(p.read_bytes())]
    sources=[(p.parent,None) for p in dirs]
    if not sources:
        for p in root.rglob('*.zip'):
            if not is_zipfile(p):continue
            with ZipFile(p) as z:
                for n in z.namelist():
                    if Path(n).name==MANIFEST and match(z.read(n)):sources.append((p,n[:-len(MANIFEST)]))
    require(sources,'Không thấy đúng Dataset. Gắn VieVolatility-PhoBERT-ABSA-Dataset.zip hoặc thư mục đã giải nén.')
    p,prefix=sources[0]
    print('Dataset',p,flush=True)
    def copy(load):
        raw=load(MANIFEST)
        meta=json.loads(raw)
        dest.mkdir(parents=True,exist_ok=True)
        (dest/MANIFEST).write_bytes(raw)
        for name,h in meta['sha256'].items():
            buf=load(name)
            require(hashlib.sha256(buf).hexdigest()==h,'Sai nội dung '+name)
            path=dest/name
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_bytes(buf)
    if prefix is None:copy(lambda n:(p/n).read_bytes())
    else:
        with ZipFile(p) as z:copy(lambda n:z.read(prefix+n))

def paired(data,split):
    both=[read(data/split/f'{split}_{schema}.csv') for schema in ('4x4','8x6')]
    require(len(both[0])==len(both[1]) and all(all(x[k]==y[k] for k in ('id','ticker','title','body','url')) for x,y in zip(*both)),split+' không khớp')
    return both

def score(y,p,n):
    # Micro rows, macro over non-absent classes supported by ground truth.
    import numpy as np
    y=np.asarray(y).reshape(-1)
    p=np.asarray(p).reshape(-1)
    cm=np.bincount(y*n+p,minlength=n*n).reshape(n,n)
    sup=cm.sum(1)
    f=2*cm.diagonal()/np.maximum(1,sup+cm.sum(0))
    active=np.flatnonzero(sup[1:])+1
    tp=int(((y>0)&(p>0)).sum())
    return dict(macro_f1=float(f[active].mean()) if len(active) else None,
                presence_f1=2*tp/max(1,int((y>0).sum()+(p>0).sum())),
                accuracy=float((p==y).mean()),support=sup.tolist(),class_f1=[float(v) if s else None for v,s in zip(f,sup)],confusion=cm.tolist())

def bridge(pred):
    # Approximate comparison against the original 4 labels. Never used as training labels.
    import numpy as np
    out=[]
    for group in [[0],[4,1],[3,2],[6,5,7]]:
        v=pred[:,group]
        net=np.sign(np.where(v==0,0,v-3).sum(1))
        out.append(np.where((v!=0).any(1),2+net,0))
    return np.stack(out,axis=1).astype(int)

def choose(results):
    require(set(results)==set(NAMES),'Thiếu kết quả Validation')
    return dict(best_8x6=max('BCDEF',key=lambda k:results[k]['native_f1']),
                best_common_proxy=max('ABCDEF',key=lambda k:results[k]['common_f1']),
                baseline='A',selected_on='validation')
