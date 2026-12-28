import hashlib,json,os,sys,tempfile,subprocess,time
from pathlib import Path
from zipfile import ZipFile,is_zipfile,ZIP_DEFLATED

def locate(root,marker,match):
    for p in root.rglob(marker):
        if match(p.read_bytes()):
            return p.parent,None
    for p in root.rglob('*.zip'):
        if not is_zipfile(p):continue
        with ZipFile(p) as z:
            for n in z.namelist():
                if Path(n).name==marker and match(z.read(n)):
                    return p,n[:-len(marker)]
    return None

def sha(b):
    return hashlib.sha256(b).hexdigest()

def stage(root,work,expected):
    marker='stgat_final.json'
    hit=locate(root,marker,lambda b:sha(b)==expected)
    if hit is None:raise ValueError('Gắn đúng VieVolatility-ST-GAT-Final-Inputs.zip vào Input')
    path,prefix=hit
    print('Dataset',path)
    def copy(read):
        for name,h in json.loads(read(marker)).items():
            raw=read(name)
            if sha(raw)!=h:raise ValueError('Sai checksum '+name)
            dest=work/'data'/name
            dest.parent.mkdir(exist_ok=True,parents=True)
            dest.write_bytes(raw)
    if prefix is None:copy(lambda name:(path/name).read_bytes())
    else:
        with ZipFile(path) as z:copy(lambda name:z.read(prefix+name))

RAW=['raw_0.npz','raw_1.npz']
FOLDS=[f'{c}/fold_{i}.csv' for c in ['study','preperiod'] for i in range(3)]
def restore(root,out,protocol):
    marker='stgat_resume.json'
    def match(b):
        return json.loads(b).get('protocol')==protocol
    hit=locate(root,marker,match)
    if not hit:return
    path,prefix=hit
    def copy(read):
        hashes=json.loads(read(marker))['sha256']
        assert set(RAW)<=set(hashes)<=set(RAW+FOLDS)
        for name,h in hashes.items():
            raw=read(name)
            assert sha(raw)==h
            (out/name).parent.mkdir(exist_ok=True)
            (out/name).write_bytes(raw)
        print('Resume',path,len(hashes)-2,'/ 6 folds')
    if prefix is None:copy(lambda n:(path/n).read_bytes())
    else:
        with ZipFile(path) as z:copy(lambda n:z.read(prefix+n))

def backup(out,protocol,target):
    hashes={}
    with ZipFile(target.with_suffix('.tmp'),'w') as z:
        for name in RAW+FOLDS:
            if name in FOLDS and not (out/name).exists():continue
            b=(out/name).read_bytes()
            z.writestr(name,b)
            hashes[name]=sha(b)
        z.writestr('stgat_resume.json',json.dumps(dict(protocol=protocol,sha256=hashes)))
    target.with_suffix('.tmp').replace(target)
    print('Đã lưu',target.name,len(hashes)-2,'/ 6 folds',flush=True)

def pair(work,env,commands,progress=None):
    devices=env.get('CUDA_VISIBLE_DEVICES','').split(',')
    if len(devices)<2:devices=['0','1']
    assert len(commands)==2 and devices[0].strip()!=devices[1].strip()
    jobs=[]
    try:
        for i,args in enumerate(commands):
            print('GPU',i,*args,flush=True)
            jobs.append(subprocess.Popen([sys.executable,*args],cwd=work,
                        env=dict(env,CUDA_VISIBLE_DEVICES=devices[i].strip())))
        while any(p.poll() is None for p in jobs):
            if any(p.poll() not in (None,0) for p in jobs):break
            if progress:progress()
            time.sleep(2)
        if any(p.poll()!=0 for p in jobs):
            raise RuntimeError(f'Lỗi GPU {[p.poll() for p in jobs]}, xem traceback phía trên')
    finally:
        for p in jobs:
            if p.poll() is None:p.terminate()
        for p in jobs:p.wait()
        if progress:progress()

def finish(out,target):
    with ZipFile(target.with_suffix('.tmp'),'w',ZIP_DEFLATED,compresslevel=2) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.suffix!='.tmp':z.write(p,p.relative_to(out))
    with ZipFile(target.with_suffix('.tmp')) as z:
        assert z.testzip() is None and sum(n.endswith('.pt') for n in z.namelist())==90
        assert {'comparison.csv','paired_test.csv','context_sensitivity.csv','locked.json'}<=set(z.namelist())
    target.with_suffix('.tmp').replace(target)
