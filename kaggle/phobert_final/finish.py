"""Finish just the missing Qwen pass. Resume files never supply executable code."""
from core import *
from zipfile import ZipFile,is_zipfile
import os,sys,shutil,time,subprocess,gzip,hashlib

ROOT=Path('/kaggle/input')
ARCHIVE=WORK.parent/'VieVolatility-Final-Resume.zip'
def sources(marker):
    for path in ROOT.rglob(marker):
        yield (lambda n:(path.parent/n).read_bytes()),[p.name for p in path.parent.iterdir()]
    for file in ROOT.rglob('*.zip'):
        if not is_zipfile(file):continue
        with ZipFile(file) as z:
            for p in z.namelist():
                if Path(p).name==marker:
                    prefix=p[:-len(marker)]
                    yield (lambda n:z.read(prefix+n)),[k[len(prefix):] for k in z.namelist() if k.startswith(prefix)]

def stage(stamp):
    key='phobert_final_inputs.json'
    for readfile,names in sources(key):
        raw=readfile(key)
        if hashlib.sha256(raw).hexdigest()!=stamp:continue
        for n,h in json.loads(raw).items():
            data=readfile(n)
            if hashlib.sha256(data).hexdigest()!=h:raise ValueError('Sai checksum '+n)
            p=DATA/n;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(data)
        shutil.copyfile(DATA/'items.json',BASE/'items.json')
        return
    raise ValueError('Gắn VieVolatility-PhoBERT-Final-Inputs.zip')

def snapshot():
    with ZipFile(ARCHIVE.with_suffix('.tmp'),'w') as z:
        for f in [WORK/'resume_final.json',*WORK.glob('labels-*.json.gz')]:z.write(f,f.name)
    ARCHIVE.with_suffix('.tmp').replace(ARCHIVE)

def resume(stamp):
    protocol=sha(stamp+(BASE/'label.py').read_text()+(BASE/'core.py').read_text())
    key='resume_final.json'
    if (WORK/key).exists() and load(WORK/key)['protocol']!=protocol:
        if any(WORK.glob('labels-*.json.gz')):raise ValueError('Đã có nhãn từ bản khác. Dùng phiên sạch.')
        print('Bản trước chưa ghi nhãn. Tiếp tục từ E5.')
    if not (WORK/key).exists() and any(WORK.glob('labels-*.json.gz')):
        raise ValueError('Không có thông tin phiên cho nhãn cũ. Dùng phiên sạch.')
    dump(WORK/key,dict(protocol=protocol))
    def backups():
        if ARCHIVE.is_file():
            with ZipFile(ARCHIVE) as z:
                yield z.read,z.namelist()
        yield from sources(key)
    for readfile,names in backups():
        if json.loads(readfile(key)).get('protocol')!=protocol:
            print('Bỏ qua Resume khác phiên bản',flush=True)
            continue
        for name in names:
            if re.fullmatch(r'labels-\d{4}\.json\.gz',name) and not (WORK/name).exists():
                b=readfile(name)
                json.loads(gzip.decompress(b))
                (WORK/name).write_bytes(b)
    with ZipFile(DATA/'passages.pack') as z:
        conf=json.loads(z.read('context_run.json'))
        for j in range(173):
            name=f'passages-{j:04}.json.gz'
            (WORK/name).write_bytes(z.read(name))
    return conf

def preflight(conf):
    import label,quality,pyarrow.parquet
    sample='Lợi nhuận sau thuế của HPG đã tăng 30% so với cùng kỳ.'
    assert label.pieces([dict(source='title',text=sample)])==[
        dict(src=0,start=0,end=len(sample),quote=sample,source='title')]
    assert conf['models']==MODELS and re.fullmatch('[a-f0-9]{40}',conf['revisions']['judge'])
    items=load(BASE/'items.json')
    assert len(items)==len({r['id'] for r in items})==16558
    for split,total in [('train',9195),('validation',121),('test',121)]:
        ref=read('reference/'+split+'.csv')
        ids={r['id'] for r in items if r['split']==split and (split=='train' or r['batch']=='legacy')}
        assert len(ref)==len(ids)==total and set(ref.id)==ids and ref[ASPECTS].isin(LEVELS[:6]).all().all()
    for j,start in enumerate(range(0,len(items),96)):
        rows=items[start:start+96]
        src=label.get_chunk(WORK/f'passages-{j:04}.json.gz')
        assert [(r['id'],r['ticker']) for r in src]==[(r['id'],r['ticker']) for r in rows],j
        assert all(0<len(r['selected'])<=min(14,r['parts']) and 'answers' not in r for r in src),j
        saved=WORK/f'labels-{j:04}.json.gz'
        if saved.exists():
            results=label.get_chunk(saved)
            assert len(results)==len(rows),saved
            for item,result,source in zip(rows,results,src):quality.validate(item,result,source)
    print('Fix03 OK · chunks + mẫu HPG · 173/173 phần E5 · 16.558 mẫu · đối chứng hợp lệ',flush=True)

def workers(command,n):
    jobs=[]
    try:
        devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
        if len(devices)<n or not all(d.strip() for d in devices):devices=list(map(str,range(n)))
        for i in range(n):
            jobs.append(subprocess.Popen([sys.executable,*command,str(i),str(n)],cwd=BASE,
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[i].strip())))
        last=0
        while any(p.poll() is None for p in jobs):
            if any(p.poll() not in (0,None) for p in jobs):raise RuntimeError('Xem lỗi GPU phía trên')
            if command[0]=='label.py' and time.monotonic()-last>90:
                snapshot();last=time.monotonic()
                print('Đã lưu',len(list(WORK.glob('labels-*.json.gz'))),'/173 phần Qwen',flush=True)
            time.sleep(3)
        if any(p.wait() for p in jobs):raise RuntimeError('GPU worker failed')
    finally:
        for p in jobs:
            if p.poll() is None:p.terminate()
        if command[0]=='label.py':snapshot()

def main(stamp,n):
    assert ROOT.is_dir() and n in (0,1,2)
    OUT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    stage(stamp)
    conf=resume(stamp)
    preflight(conf)
    print('173 phần E5 sẵn sàng. Qwen đã có',len(list(WORK.glob('labels-*.json.gz'))),flush=True)
    dump(OUT/'context_run.json',conf)
    shutil.copyfile(BASE/'README.md',OUT/'README.md')
    if any(not (WORK/f'labels-{j:04}.json.gz').exists() for j in range(173)):
        if n==0:raise RuntimeError('Chưa đủ 173 phần nhãn. Gắn Resume đầy đủ hoặc chọn GPU để xử lý phần còn thiếu.')
        from huggingface_hub import snapshot_download
        for attempt in range(3):
            try:
                snapshot_download(MODELS['judge'],revision=conf['revisions']['judge'],local_dir=BASE/'judge',
                      max_workers=2,allow_patterns=['*.json','*.txt','*.model','*.jinja','*.safetensors'])
                break
            except Exception:
                if attempt==2:raise
                time.sleep(10)
        workers(['label.py','judge'],n)
    else:
        print('Đủ 173 phần nhãn. Bỏ qua Qwen và đóng gói lại.',flush=True)
        snapshot()
    subprocess.run([sys.executable,'quality.py'],cwd=BASE,check=True)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
