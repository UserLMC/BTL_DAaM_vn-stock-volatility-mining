from pathlib import Path
import json,hashlib,ast,builtins,dis,types
from zipfile import ZipFile
here=Path(__file__).parent.resolve()
root=here.parents[1]
ctx=here.parent/'context_labels'
absa=here.parent/'shared'
stamp='2f7f008f08a7762bdf17b76d5ddfab418ddad21951e6499f2d250a21b186edd5'

def check_links(files):
    # Compile the exact embedded files. Look inside nested functions too, including
    # paths that need CUDA or the Hugging Face environment to execute.
    compiled={k[:-3]:compile(s,k,'exec') for k,s in files.items() if k.endswith('.py')}
    names={k:{op.argval for op in dis.get_instructions(code) if op.opname in ('STORE_NAME','STORE_GLOBAL')}
           for k,code in compiled.items()}
    def references(code):
        for op in dis.get_instructions(code):
            if op.opname=='LOAD_GLOBAL':yield op.argval
        for sub in code.co_consts:
            if isinstance(sub,types.CodeType):yield from references(sub)
    for module,code in compiled.items():
        scope=names[module]|set(vars(builtins))|{'__file__','__name__'}
        for node in ast.walk(ast.parse(files[module+'.py'])):
            if not isinstance(node,ast.ImportFrom) or node.module not in names:continue
            for alias in node.names:
                if alias.name=='*':scope.update(n for n in names[node.module] if not n.startswith('_'))
                elif alias.name not in names[node.module]:raise ValueError(f'{module}: missing {node.module}.{alias.name}')
        missing=set(references(code))-scope
        if missing:raise ValueError(f'{module}: missing globals {sorted(missing)}')

def backbone_source():
    return (absa/'backbone_impl.py').read_text()

def modules():
    core=(ctx/'core.py').read_text().replace('/working/context_progress','/working/final_label_progress')
    assert '/working/final_label_progress' in core
    files={'core.py':core,'common.py':(absa/'common.py').read_text(),'backbone_impl.py':backbone_source(),'label.py':(ctx/'label.py').read_text(),
            **{n:(here/n).read_text() for n in ['finish.py','quality.py','prepare_final.py','train.py','evaluate.py','README.md']}}
    check_links(files)
    return files
def build():
    with ZipFile(root/'dist/VieVolatility-PhoBERT-Final-Inputs.zip') as z:
        if hashlib.sha256(z.read('phobert_final_inputs.json')).hexdigest()!=stamp:
            raise ValueError('Sai phiên bản đầu vào PhoBERT Final')
    cells=[]
    def add(s,md=False):
        cell=dict(cell_type='markdown' if md else 'code',id='part-'+str(len(cells)),metadata={},source=s.strip().splitlines(True))
        if not md:
            ast.parse(s)
            cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add('''# VieVolatility · PhoBERT Final · Fix03
Gắn **VieVolatility-PhoBERT-Final-Inputs.zip** ở chế độ Private. Nếu có **VieVolatility-Final-Resume.zip** từ Fix02, gắn kèm để dùng lại nhãn. Đủ 173 phần nhãn thì có thể chọn Accelerator None. Nếu còn thiếu, chọn GPU T4 ×2 hoặc một GPU CUDA ≥14 GiB và Internet On.

Mặc định chỉ xuất Dataset và Resume. Cảnh báo nhãn sẽ chặn huấn luyện và vẫn cho phép hoàn thành phiên. Các nhãn AI chưa được kiểm chứng độc lập.''',True)
    add("""import torch,sys,os,subprocess,tempfile,json
from pathlib import Path
TRAIN=False
print('PhoBERT Final · Fix03')
if not Path('/kaggle/input').is_dir():raise RuntimeError('Chỉ chạy trên Kaggle')
output_dir=Path('/kaggle/working')
ngpu=min(2,torch.cuda.device_count()) if torch.cuda.is_available() else 0
for i in range(ngpu):
    print(torch.cuda.get_device_name(i))
    if torch.cuda.get_device_properties(i).total_memory<14*2**30:raise RuntimeError('Cần GPU >=14 GiB')
work=Path(tempfile.mkdtemp(prefix='phobert-final-',dir='/tmp'))
def environment(dep):
    return dict(os.environ,USE_TF='0',USE_FLAX='0',HF_HUB_DISABLE_XET='1',HF_HUB_DOWNLOAD_TIMEOUT='240',
        HF_HUB_ETAG_TIMEOUT='60',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        PYTHONPATH=str(work/dep)+os.pathsep+os.environ.get('PYTHONPATH',''))
def run(dep,*args):
    subprocess.run([sys.executable,*args],cwd=work,check=True,env=environment(dep))
def install(dep,packages):
    run(dep,'-m','pip','install','-q','--target',str(work/dep),'--no-deps',*packages)
common_deps=['tokenizers==0.21.4','huggingface-hub==0.34.4','safetensors==0.6.2','sentencepiece==0.2.1']
if ngpu:install('qdeps',['transformers==4.55.4','accelerate==1.10.1',*common_deps])""")
    for name,s in modules().items():
        if name.endswith('.py'):ast.parse(s)
        assert "'''" not in s
        add(f"(work/{name!r}).write_text(r'''"+s+"''',encoding='utf-8');")
    add('## 1 · Kiểm tra nhãn, chạy phần còn thiếu và xuất Dataset\n\nTải cả hai ZIP trước khi đóng phiên tương tác. Nếu cần kiểm tra lại nhãn, xem quality.json trong Dataset.',True)
    add(f"""ready=False
fitted=False
run('qdeps','finish.py','{stamp}',str(ngpu))
from zipfile import ZipFile
from IPython.display import FileLink,display
os.chdir(output_dir)
for filename in ['VieVolatility-PhoBERT-Final-Dataset.zip','VieVolatility-Final-Resume.zip']:
    with ZipFile(filename) as z:
        if z.testzip() is not None:raise ValueError('ZIP bị lỗi '+filename)
        if filename.endswith('Dataset.zip'):
            quality=json.loads(z.read('quality.json'))
            assert quality==json.loads((work/'output/quality.json').read_text())
        else:
            assert all(f'labels-{{i:04}}.json.gz' in z.namelist() for i in range(173))
    print('Đã kiểm tra',filename,round(Path(filename).stat().st_size/2**20,2),'MiB')
    display(FileLink(filename))
print('Nhóm còn thiếu',quality['empty_train_groups'])
for aspect,stats in quality['uncertain_train_by_aspect'].items():
    print(aspect,stats['count'],'/',stats['total'],format(stats['fraction'],'.1%'),'Uncertain')
ready=bool(TRAIN and not quality['alerts'] and ngpu)
if quality['alerts']:
    print('ĐÃ XUẤT DỮ LIỆU · Bỏ qua train và test để rà soát nhãn.',*quality['alerts'],sep='\\n')
elif not ready:
    print('ĐÃ XUẤT DỮ LIỆU · Chỉ train khi TRAIN=True và có GPU.')""")
    add('## 2 · Tách từ và train 3 cấu hình × 3 seed trên cùng tập Train\n\nCân bằng theo từng khía cạnh, loại ô không đạt. Chọn epoch và ngưỡng bằng Validation cũ 121 bài, trước khi chấm Test.',True)
    add("""if ready:
    fitted=False
    run('pdeps','-m','pip','install','-q','underthesea==9.6.0')
    install('pdeps',['transformers==4.49.0',*common_deps])
    run('pdeps','prepare_final.py')
    run('pdeps','train.py','fit',str(ngpu))
    fitted=True""")
    add('## 3 · Đánh giá Test sau khi khóa lựa chọn\n\nTách riêng kết quả đối chiếu với nhãn cũ và mức đồng thuận với Qwen. Không gộp Natural và Challenge.',True)
    add("""if ready and fitted:
    run('pdeps','train.py','test',str(ngpu))
    print('Đã lưu VieVolatility-PhoBERT-Final-Results.zip')""")
    nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')))
    payload=json.dumps(nb,ensure_ascii=False,indent=1)
    (here.parent/'PhoBERT-Final.ipynb').write_text(payload)
if __name__=='__main__':build()
