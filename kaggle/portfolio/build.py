"""Build a private, offline Kaggle notebook from checked Phase D outputs."""
import base64
import lzma
from pathlib import Path
import textwrap
import nbformat as nb
from pack import HERE,DIST,package,sha

NAME='VieVolatility-Portfolio-Backtest.ipynb'
MAX_BYTES=950_000  # Leave headroom under the 1 MB import limit.
MODULES=['engine.py','evaluation.py','workflow.py','README.md']

def build():
    blob=package(Path.home()/'Downloads')
    cells=[]
    def md(name,s):
        cells.append(nb.v4.new_markdown_cell(s.strip(),id=name))
    def code(name,s,hide=False):
        compile(s,name,'exec')
        meta={'jupyter':{'source_hidden':True},'collapsed':True} if hide else {}
        cells.append(nb.v4.new_code_cell(s.strip(),metadata=meta,id=name))
    guide=(HERE/'README.md').read_text(encoding='utf-8')
    md('intro',guide.split('## E1')[0])
    md('design','## E1'+guide.split('## E1')[1].split('## E2')[0])
    code('setup',"""from pathlib import Path
import base64, hashlib, io, json, lzma, os, subprocess, sys, tempfile
from zipfile import ZipFile
from IPython.display import display, Image, FileLink
import pandas as pd
work=Path(tempfile.mkdtemp(prefix='vie-portfolio-'))
env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
         MPLBACKEND='Agg', MPLCONFIGDIR=str(work/'plots'), PYTHONOPTIMIZE='0', PYTHONPATH=str(work))
blocks={}
print('E1 · Đang kiểm tra dữ liệu đã nhúng. Không cần gắn Dataset.')""")
    compressed=lzma.compress(blob,preset=6)
    b64=base64.b64encode(compressed).decode()
    for n,i in enumerate(range(0,len(b64),90000)):
        text='\n'.join(textwrap.wrap(b64[i:i+90000],240))
        code(f'data-{n}',f'blocks[{n}] = """\n{text}\n"""',True)
    code('checksum',f"""packed=base64.b64decode(''.join(''.join(blocks[i] for i in sorted(blocks)).split()),validate=True)
if hashlib.sha256(packed).hexdigest()!='{sha(compressed)}':
    raise ValueError('Thiếu hoặc sai dữ liệu nén. Chạy lại tất cả các ô từ đầu.')
blob=lzma.decompress(packed,format=lzma.FORMAT_XZ)
if hashlib.sha256(blob).hexdigest()!='{sha(blob)}':
    raise ValueError('Dữ liệu nhúng bị thay đổi. Import lại Notebook gốc và chạy từ đầu.')
(work/'panels.npz').write_bytes(blob)
print('Dữ liệu hợp lệ ·',len(blob),'bytes')""")
    for file in MODULES:
        content=(HERE/file).read_text(encoding='utf-8')
        if file.endswith('.py'):compile(content,file,'exec')
        assert "'''" not in content
        code('source-'+file.split('.')[0].lower(),f"(work/'{file}').write_text(r'''{content}''',encoding='utf-8')\nprint('✓ {file}')",True)
    code('audit',"""def launch(*args):
    subprocess.run([sys.executable,'-u',*args],cwd=work,env=env,check=True)
launch('-c', '''import numpy as np
from workflow import inspect_inputs
with np.load("panels.npz",allow_pickle=False) as data:
    inspect_inputs(data).to_csv("audit.csv",index=False)''')
display(pd.read_csv(work/'audit.csv'))""")
    md('simulation','## E2'+guide.split('## E2')[1].split('## E4')[0])
    code('execute',"""completed=False
output=Path('/kaggle/working')
if not output.is_dir():
    raise RuntimeError('Chạy phần mô phỏng đầy đủ trên Kaggle.')
target=output/'VieVolatility-Portfolio-Results.zip'
print('Bắt đầu mô phỏng 8 chiến lược. Chờ đến khi E4 xác nhận tệp ZIP.')
launch('workflow.py')
completed=True""")
    md('decision','## E4'+guide.split('## E4')[1].split('## Tái tạo')[0])
    code('report',"""if not completed:raise RuntimeError('Chưa chạy thành công bước E2–E3.')
with ZipFile(target) as archive:
    digests=json.loads(archive.read('checksums.json'))
    if archive.testzip() is not None or any(hashlib.sha256(archive.read(k)).hexdigest()!=h for k,h in digests.items()):
        raise ValueError('ZIP không vượt qua kiểm tra toàn vẹn.')
    assert json.loads(archive.read('protocol.json'))['input_sha256']==hashlib.sha256(blob).hexdigest()
    def table(name):
        return pd.read_csv(io.BytesIO(archive.read(name+'.csv')))
    basic=table('comparison')
    assert len(basic)==32 and len(table('all_scenarios'))==672 and len(table('paired'))==6
    for cohort in ['preperiod','study']:
        print('2026 ·',cohort,'· 10 bps mỗi chiều')
        cols=['strategy','name','net_return_pct','volatility_pct','sharpe','sortino','drawdown_pct','fee_vnd','turnover_daily_pct']
        display(basic.loc[(basic.year==2026)&(basic.cohort==cohort),cols].round(5))
        display(Image(data=archive.read(cohort+'_2026/nav.png'),width=980))
    display(table('paired').round(6))
    display(table('screen').round(6))
    verdict=json.loads(archive.read('decision.json'))
    print('Đạt',verdict['passed'],'/ 3 đối chứng ở Preperiod ·',verdict['verdict'])
    print('Đề xuất kiểm chứng tiến về trước.' if verdict['passed']==3 else 'Giữ Gate-U-P và M0 song song để đối chiếu.')
print('E4 · Đã kiểm tra thành công. Tải',target.name,'trong Output.')
os.chdir(output)
display(FileLink(target.name))""")
    book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':dict(display_name='Python 3',language='python',name='python3'),
        'language_info':{'name':'python'},'kaggle':{'isInternetEnabled':False,'isGpuEnabled':False,'language':'python','sourceType':'notebook'}})
    nb.validate(book)
    DIST.mkdir(exist_ok=True)
    content=nb.writes(book).encode('utf-8')
    if len(content)>MAX_BYTES:
        raise ValueError(f'Notebook vượt giới hạn đóng gói ({len(content)} bytes).')
    (DIST/NAME).write_bytes(content)
    print(NAME,(DIST/NAME).stat().st_size,'bytes',sha(blob))

if __name__=='__main__':build()
