"""Stage, resume, and orchestrate two isolated CUDA workers."""
from core import *
from zipfile import ZipFile,is_zipfile,ZIP_DEFLATED
import sys,os,subprocess,shutil,time,gzip

from importlib.metadata import version

ROOT=Path('/kaggle/input')
SAVE=WORK.parent/'VieVolatility-Context-Resume.zip'
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def stage(expected):
    key='context_manifest.json'
    def copy(read):
        for name,digest in json.loads(read(key)).items():
            data=read(name)
            if sha_bytes(data)!=digest:raise ValueError('Checksum '+name)
            dest=DATA/name
            dest.parent.mkdir(exist_ok=True,parents=True)
            dest.write_bytes(data)
    for path in ROOT.rglob(key):
        if sha_bytes(path.read_bytes())==expected:
            copy(lambda name:(path.parent/name).read_bytes())
            return
    for path in ROOT.rglob('*.zip'):
        if not is_zipfile(path):continue
        with ZipFile(path) as z:
            for n in z.namelist():
                if Path(n).name==key and sha_bytes(z.read(n))==expected:
                    prefix=n[:-len(key)]
                    copy(lambda name:z.read(prefix+name))
                    return
    raise ValueError('Gắn đúng VieVolatility-Context-Inputs.zip hoặc thư mục đã giải nén.')

def restore(protocol):
    key='context_run.json'
    def import_files(read,names):
        config=json.loads(read(key))
        if config.get('protocol')!=protocol:
            # Before the first-field mask fix the encoder produced valid passages,
            # but no judge outputs may be transferred across versions.
            if config.get('protocol')!='77fdf367a061673781e67ef3886a99d2df30844fa18e94a41f062a265fd6cbd1':return
            config['protocol']=protocol
            names=[k for k in names if k.startswith('passages-')]
        prev=WORK/key
        if prev.exists() and load(prev)!=config:raise ValueError('Không trộn hai revision. Dùng một gói Resume duy nhất.')
        if not prev.exists():dump(prev,config)
        for k in names:
            if re.fullmatch(r'(?:passages|labels)-\d{4}\.json\.gz',k) and not (WORK/k).exists():
                b=read(k)
                json.loads(gzip.decompress(b))
                (WORK/k).write_bytes(b)
    for path in ROOT.rglob(key):import_files(lambda n:(path.parent/n).read_bytes(),[x.name for x in path.parent.iterdir()])
    for p in ROOT.rglob('*.zip'):
        if not is_zipfile(p):continue
        with ZipFile(p) as z:
            for n in z.namelist():
                if Path(n).name==key:
                    prefix=n[:-len(key)]
                    import_files(lambda n:z.read(prefix+n),[i[len(prefix):] for i in z.namelist() if i.startswith(prefix)])
    if not (WORK/key).exists():
        from huggingface_hub import HfApi
        api=HfApi()
        revisions={k:api.model_info(v).sha for k,v in MODELS.items()}
        dump(WORK/key,dict(protocol=protocol,revisions=revisions,models=MODELS,versions={p:version(p) for p in ['torch','transformers','tokenizers','huggingface-hub']}))
    conf=load(WORK/key)
    assert conf['protocol']==protocol and conf['models']==MODELS and all(re.fullmatch('[a-f0-9]{40}',v) for v in conf['revisions'].values())
    return conf

def checkpoint():
    path=SAVE.with_suffix('.part')
    with ZipFile(path,'w') as z:
        z.write(WORK/'context_run.json','context_run.json')
        for p in WORK.glob('*.json.gz'):
            if p.name.startswith('passages-') and p.with_name(p.name.replace('passages','labels')).exists():continue
            z.write(p,p.name)
    path.replace(SAVE)

def execute(phase,ngpu,conf):
    if phase=='encoder' and all((WORK/f'passages-{i:04}.json.gz').exists() or (WORK/f'labels-{i:04}.json.gz').exists() for i in range(173)):return
    if phase=='judge' and len(list(WORK.glob('labels-*.json.gz')))==173:return
    from huggingface_hub import snapshot_download
    snapshot_download(MODELS[phase],revision=conf['revisions'][phase],local_dir=BASE/phase,max_workers=3,
                      allow_patterns=['*.json','*.txt','*.model','*.jinja','*.safetensors'],
                      ignore_patterns=['onnx/*','openvino/*','1_Pooling/*'])
    jobs=[]
    try:
        for i in range(ngpu):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i))
            jobs.append(subprocess.Popen([sys.executable,str(BASE/'label.py'),phase,str(i),str(ngpu)],env=env))
        last=time.monotonic()
        while any(p.poll() is None for p in jobs):
            if any(p.poll() not in (0,None) for p in jobs):raise RuntimeError('GPU worker failed. Check traceback.')
            if time.monotonic()-last>=120:
                checkpoint()
                print('Saved',SAVE,'•',len(list(WORK.glob('labels-*.json.gz'))),'/ 173',flush=True)
                last=time.monotonic()
            time.sleep(3)
        if any(p.wait() for p in jobs):raise RuntimeError('GPU worker failed')
    finally:
        for p in jobs:
            if p.poll() is None:p.terminate()
        checkpoint()

def main(manifest,ngpu):
    if not ROOT.exists() or ngpu not in (1,2):raise RuntimeError('Kaggle CUDA required')
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    protocol=sha(manifest+''.join((BASE/k).read_text() for k in ['core.py','label.py','export.py']))
    stage(manifest)
    conf=restore(protocol)
    print(conf,flush=True)
    prepare()
    for phase in MODELS:execute(phase,ngpu,conf)
    subprocess.run([sys.executable,str(BASE/'export.py')],check=True)
    shutil.copyfile(WORK/'context_run.json',OUT/'context_run.json')
    shutil.copyfile(BASE/'README.md',OUT/'README.md')
    target=WORK.parent/'VieVolatility-Context-Labels.zip'
    with ZipFile(target.with_suffix('.part'),'w',ZIP_DEFLATED,compresslevel=2) as z:
        for p in OUT.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(OUT))
    target.with_suffix('.part').replace(target)
    print('Completed',target,flush=True)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
