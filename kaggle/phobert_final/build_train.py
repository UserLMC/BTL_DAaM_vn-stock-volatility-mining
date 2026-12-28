"""Build a train-only Kaggle notebook bound to the reviewed ZIP manifest."""
import ast,hashlib,json
from zipfile import ZipFile
import build
from build import here,root

DATASET=root/'dist/VieVolatility-PhoBERT-Final-Dataset.zip'
NOTEBOOK=here.parent/'Train-PhoBERT-Final.ipynb'

def modules():
    files={name:(here/name).read_text() for name in ['stage_train.py','prepare_final.py','train.py','evaluate.py']}
    files['README.md']=(here/'TRAIN.md').read_text()
    files['core.py']=(build.ctx/'core.py').read_text()
    files['common.py']=(build.absa/'common.py').read_text()
    files['backbone_impl.py']=build.backbone_source()
    files['finish.py']='''from core import BASE
import os,sys,subprocess,time

def workers(command,n):
    if command not in (['train.py','fit'],['train.py','test']) or n not in (1,2):
        raise ValueError(command)
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if len(devices)<n or not all(d.strip() for d in devices):devices=list(map(str,range(n)))
    jobs=[]
    try:
        for rank in range(n):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[rank].strip())
            jobs.append(subprocess.Popen([sys.executable,*command,str(rank),str(n)],cwd=BASE,env=env))
        while any(p.poll() is None for p in jobs):
            if any(p.poll() not in (0,None) for p in jobs):raise RuntimeError('Lỗi tiến trình GPU, xem log phía trên')
            time.sleep(2)
        if any(p.wait() for p in jobs):raise RuntimeError('Lỗi GPU, xem log phía trên')
    finally:
        for p in jobs:
            if p.poll() is None:p.terminate()
'''
    build.check_links(files)
    return files

def make():
    with ZipFile(DATASET) as z:
        stamp=hashlib.sha256(z.read('phobert_final_train.json')).hexdigest()
    cells=[]
    def add(s,md=False):
        cell=dict(cell_type='markdown' if md else 'code',metadata={},id='train-'+str(len(cells)),source=s.strip().splitlines(True))
        if not md:
            compile(s,'cell','exec')
            cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add("""# VieVolatility · Train PhoBERT Final

Dùng một Dataset Private chứa **VieVolatility-PhoBERT-Final-Dataset.zip** đã rà soát. Bật Internet và chọn GPU T4 ×2 hoặc một GPU CUDA ≥14 GiB. Run All để chạy ba cấu hình × ba seed. Không cần Resume hay Inputs. Không chạy lại OCR, E5 hoặc Qwen.

Chỉ dùng các ô có mask hợp lệ trong Train. Tập tham chiếu lịch sử gồm nhãn tiêu đề cũ. Kết quả so với nhãn ngữ cảnh đo mức đồng thuận với AI. Các nhóm ít mẫu cần thêm dữ liệu trước khi kết luận.""",True)
    add("""from pathlib import Path
import os,sys,subprocess,tempfile,torch,json
from zipfile import ZipFile
from IPython.display import FileLink,display
if not Path('/kaggle/input').is_dir() or not torch.cuda.is_available():
    raise RuntimeError('Chỉ chạy trên Kaggle có GPU CUDA')
ngpu=min(2,torch.cuda.device_count())
assert ngpu>0
for i in range(ngpu):
    gpu=torch.cuda.get_device_properties(i)
    print(gpu.name,round(gpu.total_memory/2**30,1),'GiB')
    if gpu.total_memory<14*2**30:raise RuntimeError('Cần GPU từ 14 GiB')
work=Path(tempfile.mkdtemp(prefix='vie-train-',dir='/tmp'))
env=dict(os.environ,USE_TF='0',USE_FLAX='0',HF_HUB_DISABLE_XET='1',HF_HUB_DOWNLOAD_TIMEOUT='240',
         HF_HUB_ETAG_TIMEOUT='60',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',
         MKL_NUM_THREADS='1',PYTHONPATH=str(work/'deps')+os.pathsep+os.environ.get('PYTHONPATH',''))
def run(*args):
    subprocess.run([sys.executable,*args],cwd=work,check=True,env=env)
staged=prepared=fitted=False""")
    for k,s in modules().items():
        assert "'''" not in s
        add(f"(work/{k!r}).write_text(r'''"+s+"''',encoding='utf-8');")
    add('## 1 · Kiểm tra tập dữ liệu, mã bài, mặt nạ và trọng số cho 48 nhóm',True)
    add(f"""staged=prepared=fitted=False
run('stage_train.py','{stamp}')
staged=True""")
    add('## 2 · Chuẩn bị PhoBERT và tách từ cho tiêu đề, nội dung, PDF và OCR',True)
    add("""assert staged
prepared=fitted=False
run('-m','pip','install','-q','underthesea==9.6.0')
run('-m','pip','install','-q','--target',str(work/'deps'),'--no-deps','transformers==4.49.0',
    'tokenizers==0.21.4','huggingface-hub==0.34.4','safetensors==0.6.2','sentencepiece==0.2.1')
run('-c','from transformers import PhobertTokenizer,RobertaModel; import train,underthesea,torch; assert torch.cuda.is_available()')
run('prepare_final.py')
prepared=True""")
    add('## 3 · Huấn luyện trên GPU và khóa lựa chọn theo Validation\n\nSo sánh tiêu đề có trọng số, ngữ cảnh đồng trọng số, ngữ cảnh có trọng số. Mỗi lượt chạy 5 epoch. Tiến trình thứ nhất chạy 5 lượt, tiến trình còn lại chạy 4 lượt khi có hai GPU.',True)
    add("""assert staged and prepared
fitted=False
run('train.py','fit',str(ngpu))
selection=json.loads(Path('/kaggle/working/final_runs/selection.json').read_text())
assert len(selection['runs'])==9
print('Validation chọn',selection['chosen'])
fitted=True""")
    add('## 4 · Chấm Test sau khi đã khóa cấu hình và tải kết quả',True)
    add("""assert fitted
run('train.py','test',str(ngpu))
os.chdir('/kaggle/working')
result='VieVolatility-PhoBERT-Final-Results.zip'
with ZipFile(result) as z:
    assert z.testzip() is None
    assert sum(k.endswith('/best.pt') for k in z.namelist())==9
    assert json.loads(z.read('selection.json'))==selection
    assert 'comparison.csv' in z.namelist()
print('Hoàn thành 9 lượt train và đánh giá',result)
display(FileLink(result))""")
    nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')))
    NOTEBOOK.write_text(json.dumps(nb,ensure_ascii=False,indent=1))
if __name__=='__main__':make()
