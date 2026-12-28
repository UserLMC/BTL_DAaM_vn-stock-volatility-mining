"""Build one private notebook, keeping the serialized file below 950,000 bytes."""
import base64,json,lzma
import nbformat as nb
from pack import assemble,sha,HERE,DIST,NAME
from prices import load,audit

LIMIT=950000
def build():
    raw=assemble()
    xz=lzma.compress(raw)
    report=HERE.parents[1]/'reports/risk'
    report.mkdir(exist_ok=True)
    print(audit(load(raw),report).groupby(['cohort','year'])[['matched','zero_volume','invalid']].sum())
    cells=[]
    def md(name,text):
        cells.append(nb.v4.new_markdown_cell(text,id=name))
    def code(name,text,hide=False):
        compile(text,name,'exec')
        cells.append(nb.v4.new_code_cell(text,id=name,metadata={'jupyter':{'source_hidden':True},'collapsed':True} if hide else {}))
    md('intro',"""# VieVolatility · Rủi ro và tiền mặt
**Private · Accelerator None · Internet Off · Save & Run All**. Không gắn Dataset cho lần chạy hồi cứu. Dữ liệu E, VNDIRECT và VN-Index đã nhúng. Không train hoặc tải mô hình. Không chia sẻ công khai.
    
## F1 · Kiểm tra giá
So sánh biến động giá đã điều chỉnh ở hai nguồn, đánh dấu phiên không có giao dịch, nến sai và thay đổi hệ số. Giữ hai chuỗi tách biệt. Cột giá thô chỉ dùng đối chiếu.""")
    code('setup',"""import base64,hashlib,io,json,lzma,os,sys,subprocess,tempfile
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
from IPython.display import display,Image,FileLink
work=Path(tempfile.mkdtemp(prefix='vie-risk-'))
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg',
         MPLCONFIGDIR=str(work/'mpl'),PYTHONPATH=str(work),PYTHONOPTIMIZE='0')
blocks={}
def digest(x):return hashlib.sha256(x).hexdigest()
def launch(*args):subprocess.run([sys.executable,'-u',*args],cwd=work,env=env,check=True)
print('F1 · Đọc dữ liệu nhúng')""")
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
print('Đã xác thực dữ liệu E và hai nguồn giá.')""")
    for file in ['engine.py','prices.py','allocate.py','forward.py','run.py','README.md']:
        src=((HERE.parent/'portfolio' if file=='engine.py' else HERE)/file).read_text()
        assert "'''" not in src
        if file.endswith('.py'):compile(src,file,'exec')
        code('source-'+file.split('.')[0].lower(),f"(work/'{file}').write_text(r'''{src}''',encoding='utf-8')\nprint('✓ {file}')",True)
    code('audit',"""launch('-c', '''from prices import *
from pathlib import Path
audit(load(Path("data.npz").read_bytes()),Path.cwd())''')
qa=pd.read_csv(work/'price_audit.csv')
display(qa.groupby(['cohort','year'])[['sessions','matched','E_missing','zero_volume','invalid','return_gap_gt50bp','intra_gap_gt50bp']].sum())
display(qa[(qa.year==2026)&(qa.cohort=='preperiod')&qa.ticker.isin(['PNJ','FPT','VGI'])])""")
    md('methods',"""## F2–F3 · Mục tiêu biến động và tối ưu danh mục
Vốn 100 triệu đồng, trần mục tiêu 10% mỗi mã. P1 dùng lịch sử, P2 dùng M0, P4 dùng U-P, P6 dùng Gate-U-P. VT thay tỷ trọng cổ phiếu theo rủi ro, MV giảm phương sai, RP cân bằng đóng góp rủi ro, COST giảm mua bán. So sánh với tiền mặt, tỷ lệ cố định, tỷ lệ khớp P6 và VN-Index. Mục tiêu 15%/năm là tham số thực nghiệm. Mọi kết quả 2025 và 2026 đều hồi cứu.
    
## F4 · Báo cáo
Kiểm tra lại 20 dòng đối chứng E. Bootstrap khối ghép cặp 5.000 lần. Nếu chưa có nhật ký của 126 phiên mới, phần tương lai ghi PENDING. Không bật giao dịch thật. Đợi bước kiểm tra ZIP hoàn tất.""")
    code('execute',"""complete=False
output=Path('/kaggle/working')
if not output.is_dir():raise RuntimeError('Chạy trên Kaggle.')
target=output/'VieVolatility-Risk-Results.zip'
if (work/'results').exists():
    raise RuntimeError('Hãy chạy từ ô đầu để tạo thư mục tạm mới.')
launch('run.py',str(target))
complete=True""")
    code('report',"""if not complete:raise RuntimeError('Cần chạy xong F2–F4.')
with ZipFile(target) as z:
    checks=json.loads(z.read('checksums.json'))
    if z.testzip() is not None or any(digest(z.read(k))!=h for k,h in checks.items()):raise ValueError('ZIP lỗi')
    protocol=json.loads(z.read('protocol.json'))
    assert protocol['input_sha256']==digest(blob) and not protocol['simulated'] and protocol['price_anchor_rows']==20
    def table(k):return pd.read_csv(io.BytesIO(z.read(k+'.csv')))
    display(json.loads(z.read('decision.json')))
    main=table('comparison')
    for c in ('preperiod','study'):
        print('2026 ·',c,'· 10 bps mỗi chiều')
        display(main[(main.cohort==c)&(main.period.astype(str)=='2026')][['strategy','net_pct','vol_pct','max_dd_pct','sharpe','mean_cash_pct','fee_vnd']].round(4))
        display(Image(data=z.read(c+'_2026/risk.png'),width=930))
    scores=table('screen')
    display(scores[scores.period.astype(str)=='2026'].round(5))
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
