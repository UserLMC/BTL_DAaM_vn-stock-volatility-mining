"""Build one private notebook, keeping the serialized file below 950,000 bytes."""
import base64,json,lzma
import nbformat as nb
from pack import assemble,sha,HERE,DIST,NAME
from run import FILES

LIMIT=950000
def build():
    raw=assemble()
    xz=lzma.compress(raw)
    cells=[]
    def md(name,text):
        cells.append(nb.v4.new_markdown_cell(text,id=name))
    def code(name,text,hide=False):
        compile(text,name,'exec')
        cells.append(nb.v4.new_code_cell(text,id=name,metadata={'jupyter':{'source_hidden':True},'collapsed':True} if hide else {}))
    md('intro',"""# VieVolatility · Tổng kết hai câu hỏi nghiên cứu
**Private · Accelerator None · Internet Off · Save & Run All**. Không cần Dataset. Không train. Chạy từ đầu, đợi ZIP được xác minh. Giữ Notebook riêng tư.

## G1 · Đối chứng
Đọc lại dự báo, giá, nguồn đối chiếu và kết quả đã khóa. Kiểm tra rổ mua giữ, chia đều, cân bằng ngành và VN-Index. Vốn hóa chỉ chạy nếu có dữ liệu lịch sử phù hợp.""")
    code('setup',"""import base64,hashlib,io,json,lzma,os,sys,subprocess,tempfile
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
from IPython.display import display,Image,FileLink
work=Path(tempfile.mkdtemp(prefix='vie-final-'))
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg',
         MPLCONFIGDIR=str(work/'mpl'),PYTHONPATH=str(work),PYTHONOPTIMIZE='0')
blocks={}
def digest(x):return hashlib.sha256(x).hexdigest()
def launch(*args):subprocess.run([sys.executable,'-u',*args],cwd=work,env=env,check=True)
print('G1 · Đọc dữ liệu nhúng')""")
    encoded=base64.b85encode(xz).decode()
    for n,i in enumerate(range(0,len(encoded),80000)):
        part=encoded[i:i+80000]
        lines='\n'.join(part[j:j+250] for j in range(0,len(part),250))
        code(f'data-{n}',f'blocks[{n}]="""\n{lines}\n"""',True)
    code('unpack',f"""packed=base64.b85decode(''.join(''.join(blocks[i] for i in sorted(blocks)).split()))
if digest(packed)!='{sha(xz)}':raise ValueError('Thiếu dữ liệu. Import lại bản gốc và chạy từ đầu.')
blob=lzma.decompress(packed)
if digest(blob)!='{sha(raw)}':raise ValueError('Không khớp SHA-256')
(work/'data.npz').write_bytes(blob)
print('Đã xác thực đầu vào D–F và hai nguồn giá.')""")
    for file in FILES:
        src=(HERE/file).read_text()
        assert "'''" not in src
        if file.endswith('.py'):compile(src,file,'exec')
        code('source-'+file.split('.')[0].lower(),f"(work/'{file}').write_text(r'''{src}''',encoding='utf-8')\nprint('✓ {file}')",True)
    md('methods',"""## G2 · Mục tiêu biến động
So sánh VT cũ và mới, cùng tỷ lệ cổ phiếu, phí, trượt giá, lịch tuần, thanh toán và lô 100. Quy tắc chỉ dùng thông tin trễ để đặt ngân sách.

## G3 · Giá trị bổ sung của PhoBERT
So sánh P6 với P5 và P4 với P3. Kiểm tra cả sai số và lợi nhuận sau phí. Kiểm định theo khối ngày với hiệu chỉnh Holm.

## G4 · Kết luận
P6_COST là ứng viên cố định. Cả 2025 và 2026 là hồi cứu. PENDING chỉ báo thiếu 126 phiên tương lai. Không cần chạy thêm để lấy kết quả hồi cứu.""")
    code('execute',"""complete=False
output=Path('/kaggle/working')
if not output.is_dir():raise RuntimeError('Chạy trên Kaggle.')
target=output/'VieVolatility-Final-Results.zip'
if (work/'results').exists():
    raise RuntimeError('Hãy chạy từ ô đầu để tạo thư mục tạm mới.')
launch('run.py',str(target))
complete=True""")
    code('report',"""if not complete:raise RuntimeError('Cần chạy xong G1–G4.')
with ZipFile(target) as z:
    checks=json.loads(z.read('checksums.json'))
    if z.testzip() is not None or any(digest(z.read(k))!=h for k,h in checks.items()):raise ValueError('ZIP lỗi')
    protocol=json.loads(z.read('protocol.json'))
    assert protocol['input_sha256']==digest(blob) and not protocol['simulated']
    from IPython.display import Markdown
    assert len(pd.read_csv(io.BytesIO(z.read('checks.csv'))))==170
    display(Markdown(z.read('conclusions.md').decode()))
    main=pd.read_csv(io.BytesIO(z.read('comparison.csv')))
    keep=['P0','BUY_HOLD','SECTOR','CAP_WEIGHT','P1_COST','P2_COST','P5_COST','P6_COST','P6_FIXED','P6_FVT','P6_VT','VNINDEX']
    for c in ('preperiod','study'):
        print('2026 ·',c)
        display(main[(main.period.astype(str)=='2026')&(main.cohort==c)&main.strategy.isin(keep)][['strategy','net_pct','vol_pct','max_dd_pct','rolling_mae_pp','mean_cash_pct','fee_vnd']].round(3))
        display(Image(data=z.read(c+'_2026/summary.png'),width=900))
print('Đã kiểm tra ZIP. Tải',target.name,'từ Output. Mở dashboard.json trong tab Danh mục.')
os.chdir(output)
display(FileLink(target.name))""")
    book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':dict(name='python3',language='python',display_name='Python 3'),
        'language_info':{'name':'python'},'kaggle':{'isInternetEnabled':False,'isGpuEnabled':False,'language':'python','sourceType':'notebook'}})
    nb.validate(book)
    body=nb.writes(book).encode()
    print(NAME,len(body),'bytes',sha(body))
    if len(body)>LIMIT:raise ValueError('Notebook exceeds size budget')
    (DIST/NAME).write_bytes(body)
if __name__=='__main__':build()
