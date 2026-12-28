"""Bundle trusted workspace code only. Never execute sources from external archives."""
import ast,hashlib,json,sys
from pathlib import Path
from zipfile import ZipFile
BASE=Path(__file__).resolve().parent
PRIOR=BASE.parent/'stgat_final'
ROOT=BASE.parents[1]
DIST=ROOT/'dist'
TARGET=DIST/'VieVolatility-Event-Gated-Inputs.zip'
NOTEBOOK=BASE.parent/'Evaluate-Event-Gated-Ensemble.ipynb'
sys.path.insert(0,str(BASE.parent))
from phobert_final.build import check_links,backbone_source,absa
from shared.architecture import architecture

def pick(path,names):
    nodes=ast.parse(path.read_text()).body
    chosen=[n for n in nodes if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    assert {n.name for n in chosen}==set(names)
    return '\n\n'.join(ast.unparse(n) for n in chosen)

def modules():
    files={k+'.py':(BASE/(k+'.py')).read_text() for k in ['panel','forecast','score_titles','audit','evaluate']}
    files['common.py']=(absa/'common.py').read_text()
    files['core.py']=(PRIOR/'core.py').read_text()
    files['architecture.py']=architecture()
    files['backbone_impl.py']=backbone_source()
    files['download.py']='''import hashlib,torch
from core import BASE,Path
from common import MODEL,REVISION,MODEL_HASH
'''+pick(PRIOR/'infer.py',['guard','download'])+"\nif __name__=='__main__':download()\n"
    check_links(files)
    return files

def runtime():
    return '''import hashlib,json,os,sys,subprocess,tempfile,time
from zipfile import ZipFile,is_zipfile,ZIP_DEFLATED
from pathlib import Path
'''+pick(PRIOR/'runtime.py',['locate','sha','stage','pair']).replace('stgat_final.json','event_gated_manifest.json').replace('ST-GAT-Final-Inputs','Event-Gated-Inputs')

def build():
    cells=[]
    def add(s,md=False):
        item=dict(cell_type='markdown' if md else 'code',id='block-'+str(len(cells)),metadata={},source=s.strip().splitlines(True))
        if not md:
            compile(s,'notebook','exec')
            item.update(execution_count=None,outputs=[])
        cells.append(item)
    with ZipFile(TARGET) as z:stamp=hashlib.sha256(z.read('event_gated_manifest.json')).hexdigest()
    files=modules()
    codehash=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    add("""# VieVolatility · D4–D5 · Event-Gated U-P Ensemble
Gắn **VieVolatility-Event-Gated-Inputs.zip** dưới dạng Dataset Private. Chọn **GPU T4 ×2**, bật Internet và Save & Run All. Nếu phải chờ lâu, có thể dùng một GPU CUDA từ 14 GiB. Hai phần việc sẽ lần lượt chạy trên GPU đó.

Chỉ suy luận từ trọng số đã khóa. 2026 là tập hồi cứu mới. Mốc nhận tin thực tế muộn hơn kỳ đánh giá nên kết quả không đại diện cho giao dịch trực tiếp.""",True)
    add(runtime())
    add(f"""import torch
root=Path('/kaggle/input')
if not root.is_dir() or not torch.cuda.is_available():
    raise RuntimeError('Dùng Kaggle có GPU CUDA. Không chạy mô hình trên CPU.')
ngpu=min(2,torch.cuda.device_count())
if ngpu<1:raise RuntimeError('Thiếu GPU')
for i in range(ngpu):
    device=torch.cuda.get_device_properties(i)
    print(i,device.name,round(device.total_memory/2**30,1),'GiB')
    if device.total_memory<14*2**30:raise RuntimeError('Cần GPU từ 14 GiB')
work=Path(tempfile.mkdtemp(prefix='vie-gate-',dir='/tmp'))
out=work/'output'
out.mkdir()
stamp='{stamp}'
stage(root,work,stamp)
env=dict(os.environ,USE_TF='0',USE_FLAX='0',HF_HUB_DISABLE_XET='1',HF_HUB_DOWNLOAD_TIMEOUT='240',
         HF_HUB_ETAG_TIMEOUT='60',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',
         MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONPATH=str(work/'deps')+os.pathsep+os.environ.get('PYTHONPATH',''))
def run(*args):
    subprocess.run([sys.executable,*args],cwd=work,env=env,check=True)
def launch(commands):
    if ngpu==2:pair(work,env,commands)
    else:
        for args in commands:run(*args)
run_info=dict(inputs=stamp,code='{codehash}',gpu=[torch.cuda.get_device_name(i) for i in range(ngpu)],torch=torch.__version__)
(out/'run.json').write_text(json.dumps(run_info))
checked=scored=False""")
    add('## Mã nguồn\nCác mô-đun độc lập được ghi vào thư mục tạm. Chỉ đọc dữ liệu từ gói đã kiểm tra.',True)
    for key,s in files.items():
        assert "'''" not in s
        add(f"(work/{key!r}).write_text(r'''"+s+"''',encoding='utf-8');")
    add("""## D4 · Đối chiếu checkpoint và đặc trưng
Đọc 30 checkpoint ST-GAT đã huấn luyện. Đối chiếu với 212 phiên năm 2025 cho từng mã và seed. Kiểm tra lịch, mặt nạ thiếu giá và thời điểm tin trước khi tải backbone.""",True)
    add("""checked=scored=False
run('audit.py')
launch([['forecast.py',c,'replay'] for c in ['study','preperiod']])
checked=True""")
    add("""## D4 · PhoBERT U
Chia đều tiêu đề cho hai GPU, dùng lại 10 lớp đầu và chạy ba đầu U. Dùng nhiệt độ hiệu chỉnh cũ. So lại xác suất trên 128 bài gốc. Không gán nhãn hay train lại.""",True)
    add("""assert checked
scored=False
run('-m','pip','install','-q','underthesea==9.6.0')
run('-m','pip','install','-q','--target',str(work/'deps'),'--no-deps','transformers==4.49.0',
    'tokenizers==0.21.4','huggingface-hub==0.34.4','safetensors==0.6.2','sentencepiece==0.2.1')
run('download.py')
launch([['score_titles.py',str(i)] for i in range(2)])
run('score_titles.py','merge')
scored=True""")
    add("""## D5 · Chấm dữ liệu mới
Dự báo từ 19/01 đến 25/12/2026. Mỗi rổ có 30 mã. Gộp trung bình năm dự báo trước khi chấm. Gate-U-P chỉ dùng U-P cho mã có tin mới ở phiên nguồn. Gate-M1 dùng cùng điều kiện với M1. Thiếu nhãn thực thì bỏ cùng ô ở mọi nhánh.""",True)
    add("""assert checked and scored
launch([['forecast.py',c,'predict'] for c in ['study','preperiod']])
run('evaluate.py')
target=Path('/kaggle/working/VieVolatility-Event-Gated-Results.zip')
with ZipFile(target.with_suffix('.tmp'),'w',ZIP_DEFLATED,compresslevel=2) as z:
    for p in sorted(out.rglob('*')):
        if p.is_file():z.write(p,p.relative_to(out))
    for p in sorted(work.glob('*.py')):z.write(p,'code/'+p.name)
with ZipFile(target.with_suffix('.tmp')) as z:
    assert z.testzip() is None
    assert {'comparison.csv','paired.csv','coverage.csv','study/predictions.parquet','preperiod/predictions.parquet'}<=set(z.namelist())
    assert len(z.read('comparison.csv').decode().splitlines())==11
    assert len(z.read('paired.csv').decode().splitlines())==5
target.with_suffix('.tmp').replace(target)
print('Đã kiểm tra ZIP. Tải',target.name)
from IPython.display import FileLink, display
os.chdir(target.parent)
display(FileLink(target.name))""")
    nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')))
    NOTEBOOK.write_text(json.dumps(nb,ensure_ascii=False,indent=1))
    print(NOTEBOOK,stamp)
if __name__=='__main__':build()
