from pathlib import Path
from zipfile import ZipFile
import ast,hashlib,json
here=Path(__file__).resolve().parent
with ZipFile(here.parents[1]/'dist/VieVolatility-Context-Inputs.zip') as z:
    digest=hashlib.sha256(z.read('context_manifest.json')).hexdigest()
cells=[]
def add(text,md=False):
    cell=dict(cell_type='markdown' if md else 'code',metadata={},id='part-'+str(len(cells)),source=text.strip().splitlines(True))
    if not md:
        ast.parse(text)
        cell.update(outputs=[],execution_count=None)
    cells.append(cell)
add("""# VieVolatility · Gán nhãn theo ngữ cảnh và lưu bằng chứng
**Input Private** VieVolatility-Context-Inputs.zip · Internet On · GPU T4 ×2 hoặc 1 GPU CUDA đủ bộ nhớ. Có thể gắn thêm VieVolatility-Context-Resume.zip của chính lần chạy này. Chạy Run All. Không huấn luyện.

Quét nguồn văn bản bằng multilingual-e5-small. Qwen3-4B-Instruct-2507 chấm riêng từng mã theo 8 khía cạnh trên tối đa 14 đoạn. Các trang chưa xác minh được giữ riêng. Tập đánh giá có nhãn AI chỉ để đối chiếu, chưa phải nhãn chuẩn.""",True)
add("""import os,sys,tempfile,subprocess,torch,json
from pathlib import Path
if not Path('/kaggle/input').is_dir() or not torch.cuda.is_available():
    raise RuntimeError('Cần Kaggle GPU CUDA. Không chạy suy luận trên CPU.')
ngpu=min(torch.cuda.device_count(),2)
for i in range(ngpu):
    props=torch.cuda.get_device_properties(i)
    print(props.name,round(props.total_memory/2**30,1),'GiB')
    if props.total_memory<14*2**30:raise RuntimeError('GPU cần tối thiểu 14 GiB')
work=Path(tempfile.mkdtemp(prefix='vie-context-',dir='/tmp'))
env=dict(os.environ,HF_HUB_DISABLE_XET='1',HF_HUB_DOWNLOAD_TIMEOUT='180',HF_HUB_ETAG_TIMEOUT='60',USE_TF='0',USE_FLAX='0',
         PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',
         PYTHONPATH=str(work/'deps')+os.pathsep+os.environ.get('PYTHONPATH',''))
subprocess.run([sys.executable,'-m','pip','install','-q','--target',str(work/'deps'),'--no-deps',
                'transformers==4.55.4','accelerate==1.10.1','tokenizers==0.21.4','huggingface-hub==0.34.4',
                'safetensors==0.6.2','sentencepiece==0.2.1'],check=True,env=env)
""")
for file,heading in [('core.py','Ghép nguồn theo mã, URL, tệp và số trang'),('label.py','Tìm đoạn và chọn nhãn có dẫn chứng'),('export.py','Đối chiếu trích dẫn và tách Train, Validation, Test'),('launch.py','Điều phối GPU và khôi phục tiến độ'),('README.md','Hướng dẫn đọc kết quả')]:
    add('### '+heading,True)
    code=(here/file).read_text()
    if file.endswith('.py'):ast.parse(code)
    assert "'''" not in code
    add(f"(work/{file!r}).write_text(r'''"+code+"''',encoding='utf-8');")
add('## Chạy toàn bộ\n\nTheo dõi encoder và judge riêng. Mỗi cụm tối đa 96 bài. Nếu cần chuyển phiên, tải gói Resume trong /kaggle/working trước khi phiên đóng. File tạm chưa lưu có thể mất.',True)
add(f"""subprocess.run([sys.executable,str(work/'launch.py'),'{digest}',str(ngpu)],env=env,check=True)
print(json.loads((work/'output/summary.json').read_text()))
print('Tải VieVolatility-Context-Labels.zip')""")
nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3')))
(here.parent/'Label-Context-Evidence.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1))
