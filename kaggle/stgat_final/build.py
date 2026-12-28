"""Generate a self-contained Kaggle notebook using the actual frozen model definitions."""
import ast,hashlib,json,sys
from zipfile import ZipFile
from core import BASE
from pack import TARGET,DIST
sys.path.insert(0,str(BASE.parent))
from phobert_final.build import check_links, backbone_source, absa
from shared.architecture import architecture

NOTEBOOK=BASE.parent/'Train-ST-GAT-Final.ipynb'

def modules():
    files={n:(BASE/n).read_text() for n in ['core.py','calibration.py','features.py','experiment.py','report.py','infer.py','README.md']}
    files['architecture.py']=architecture()
    files['backbone_impl.py']=backbone_source()
    files['common.py']=(absa/'common.py').read_text()
    helpers=['import torch']
    for file,name in [('prepare_final','allocate'),('train','logits')]:
        tree=ast.parse((BASE.parent/'phobert_final'/f'{file}.py').read_text())
        fn,=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name]
        helpers.append(ast.unparse(fn))
    files['window_helpers.py']='\n\n'.join(helpers)
    check_links(files)
    return files

def build():
    cells=[]
    def add(s,md=False):
        cell=dict(cell_type='markdown' if md else 'code',id='part-'+str(len(cells)),metadata={},source=s.strip().splitlines(True))
        if not md:
            compile(s,'cell','exec')
            cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    with ZipFile(TARGET) as z:stamp=hashlib.sha256(z.read('stgat_final.json')).hexdigest()
    files=modules()
    protocol=hashlib.sha256((stamp+json.dumps(files,sort_keys=True)).encode()).hexdigest()
    add("""# VieVolatility · PhoBERT U/W → ST-GAT Final
Gắn **VieVolatility-ST-GAT-Final-Inputs.zip** dưới dạng Dataset Private. Chọn **GPU T4 ×2**, Internet On và Save & Run All. Nếu chạy nối có thể gắn thêm ZIP Resume của đúng phiên bản. Không cần các ZIP nghiên cứu trước.

So sánh chính dùng tiêu đề lịch sử. Thí nghiệm phụ dùng thêm trích đoạn bài, PDF và OCR cùng mã tin và lịch. Cả hai đều là đánh giá hồi cứu. Đầu ra chính là **VieVolatility-ST-GAT-Final-Results.zip**.""",True)
    add((BASE/'runtime.py').read_text())
    add(f"""import torch
root=Path('/kaggle/input')
if not root.is_dir() or not torch.cuda.is_available() or torch.cuda.device_count()!=2:
    raise RuntimeError('Chọn GPU T4 ×2 trên Kaggle. Không chạy trên CPU.')
for i in range(2):
    g=torch.cuda.get_device_properties(i)
    print(i,g.name,round(g.total_memory/2**30,1),'GiB')
    if g.total_memory<14*2**30:raise RuntimeError('Cần 14 GiB trên mỗi GPU')
work=Path(tempfile.mkdtemp(prefix='vie-stgat-',dir='/tmp'))
out=work/'output'
out.mkdir()
protocol='{protocol}'
stamp='{stamp}'
dest=Path('/kaggle/working')
resume=dest/'VieVolatility-ST-GAT-Final-Resume.zip'
result=dest/'VieVolatility-ST-GAT-Final-Results.zip'
env=dict(os.environ,USE_TF='0',USE_FLAX='0',HF_HUB_DISABLE_XET='1',HF_HUB_DOWNLOAD_TIMEOUT='240',
         HF_HUB_ETAG_TIMEOUT='60',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',
         MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONPATH=str(work/'deps')+os.pathsep+os.environ.get('PYTHONPATH',''))
def run(*args):
    subprocess.run([sys.executable,*args],cwd=work,env=env,check=True)
ready=locked=False
stage(root,work,stamp)
restore(root,out,protocol)
(out/'protocol.json').write_text(json.dumps(dict(protocol=protocol,manifest=stamp,torch=torch.__version__,
    gpu=[torch.cuda.get_device_name(i) for i in range(2)])))""")
    add('## Mã nguồn độc lập\nCác ô sau tạo các mô-đun trong thư mục tạm. Không chạy mã từ Dataset.',True)
    for name,s in files.items():
        assert "'''" not in s
        add(f"(work/{name!r}).write_text(r'''"+s+"''',encoding='utf-8');")
    add("""## D1 · Suy luận song song
Mỗi T4 nhận một nửa số bài. Mười lớp đầu của PhoBERT chạy một lần trên mỗi cửa sổ. Sáu checkpoint U/W dùng lại bộ nhớ đệm. C dùng tiêu đề theo cách tách từ cũ. Kiểm tra dự đoán đã lưu trước khi train.""",True)
    add("""ready=locked=False
pair(work,env,[['experiment.py',c,'check'] for c in ['study','preperiod']])
if not all((out/n).exists() for n in RAW):
    run('-m','pip','install','-q','underthesea==9.6.0')
    run('-m','pip','install','-q','--target',str(work/'deps'),'--no-deps','transformers==4.49.0',
        'tokenizers==0.21.4','huggingface-hub==0.34.4','safetensors==0.6.2','sentencepiece==0.2.1')
    run('infer.py','download')
    pair(work,env,[['infer.py',str(i)] for i in range(2)])
run('calibration.py')
backup(out,protocol,resume)
ready=True""")
    add("""## D2 · Chuẩn hóa theo Train và chạy walk-forward
GPU 0 xử lý Study, GPU 1 xử lý Preperiod. Ba cửa sổ Validation, năm seed, 40 epoch. Mỗi rổ dùng chung epoch do M0 chọn. Xếp hạng sáu cấu hình chính theo QLIKE. Ba phép thử bổ sung thay tiêu đề của U và W bằng ngữ cảnh. Lưu tiến độ sau mỗi cửa sổ hoàn chỉnh.""",True)
    add("""assert ready
locked=False
saved=set(n for n in FOLDS if (out/n).exists())
def progress():
    current=set(n for n in FOLDS if (out/n).exists())
    if current!=saved:
        backup(out,protocol,resume)
        saved.update(current)
def train(phase):
    pair(work,env,[['experiment.py',c,phase] for c in ['study','preperiod']],progress if phase=='cv' else None)
train('cv')
run('report.py','lock')
locked=True""")
    add("""## D3 · Đánh giá hồi cứu và đóng gói
Huấn luyện lại trên dữ liệu đến hết tháng 2/2025, chấm tháng 3–12/2025. Điểm thấp hơn tốt hơn. Xem comparison.csv trước, sau đó xem paired_test.csv và context_sensitivity.csv.""",True)
    add("""assert ready and locked
train('test')
run('report.py','test')
(out/'README.md').write_bytes((work/'README.md').read_bytes())
for p in work.glob('*.py'):
    (out/'code').mkdir(exist_ok=True)
    (out/'code'/p.name).write_bytes(p.read_bytes())
finish(out,result)
from IPython.display import display,FileLink
os.chdir(dest)
print('Hoàn thành · tải',result.name)
display(FileLink(result.name))
display(FileLink(resume.name))""")
    nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')))
    NOTEBOOK.write_text(json.dumps(nb,ensure_ascii=False,indent=1))
    print(NOTEBOOK,protocol)

if __name__=='__main__':build()
