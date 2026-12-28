from pathlib import Path
import hashlib,json,re
from collections import Counter,defaultdict
import pandas as pd
import numpy as np
BASE=Path(__file__).parent
DATA=BASE/'data'
WORK=Path('/kaggle/working/context_progress')
OUT=BASE/'output'
MODELS={'encoder':'intfloat/multilingual-e5-small','judge':'Qwen/Qwen3-4B-Instruct-2507'}
ASPECTS=['EARNINGS','FINANCIAL_HEALTH','CORPORATE_ACTIONS','GOVERNANCE','MACRO_POLICY','INDUSTRY','MARKET_SENTIMENT','BUSINESS_OUTLOOK']
DESCRIPTIONS=['Doanh thu lợi nhuận lãi lỗ biên lợi nhuận kết quả kinh doanh so cùng kỳ',
'Nợ vay dòng tiền thanh khoản trả nợ trái phiếu khả năng thanh toán',
'Cổ tức phát hành mua lại chia tách cổ phiếu quyền cổ đông',
'Quản trị lãnh đạo vi phạm pháp lý xử phạt kiểm toán',
'Chính sách thuế tỷ giá lãi suất điều hành kinh tế vĩ mô',
'Nhu cầu ngành cạnh tranh nguồn cung giá nguyên liệu xu hướng ngành',
'Tâm lý giao dịch dòng tiền nhà đầu tư mua bán ròng biến động giá cổ phiếu',
'Hợp đồng đơn hàng dự án tiến độ triển vọng kế hoạch kinh doanh tương lai']
LEVELS=['Absent','-2','-1','0','1','2','Uncertain']
def sha(text):return hashlib.sha256(text.encode()).hexdigest()
def read(p):return pd.read_csv(DATA/p,keep_default_na=False,dtype=str)
def dump(path,obj):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.replace(path)
def load(p):return json.loads(p.read_text())
def units():
    news=pd.concat([pd.read_parquet(DATA/c/'news_aligned.parquet',columns=['ticker','url','title','published_dt','trading_date']) for c in ['study','preperiod']]).drop_duplicates(['url','ticker'])
    train=read('train/train_8x6.csv')
    ev=read('recovered/index.csv')
    inv=read('sources/inventory.csv')
    assert len(news)==16530 and news.url.nunique()==16529 and set(news.url)==set(inv.url)
    assert len(ev)==1100 and len(train)==9195 and not set(train.url)&set(ev.url)
    special={(x.url,x.ticker):dict(id=x.id,split=x.split,batch=x.batch,title=x.title) for x in ev.itertuples()}
    for x in train.itertuples():special[x.url,x.ticker]=dict(id=x.id,split='train',batch='original',title=x.title)
    items=[]
    for x in news.itertuples():
        meta=special.get((x.url,x.ticker),dict(id=sha(x.url+'|'+x.ticker),split='reserve',batch='unassigned',title=x.title))
        items.append(dict(**meta,url=x.url,ticker=x.ticker,published=str(x.published_dt),day=str(x.trading_date)[:10]))
    for path,batch in [('reference_only/unpaired_train_excerpts_8x6.csv','excerpts'),('train/auxiliary/train_extra_aspect_labels_8x6.csv','auxiliary')]:
        for x in read(path).to_dict('records'):
            items.append(dict(id=x['id'],split='supplement',batch=batch,ticker=x['ticker'],url=x['url'],
                              title=x.get('text') or x['title'],published=x.get('published',''),day='',extra=x.get('body','')))
    assert len(items)==len({r['id'] for r in items})==16558
    assert Counter(r['split'] for r in items)==dict(train=9195,validation=250,test=850,reserve=6235,supplement=28)
    assert all(re.fullmatch('[0-9a-f]{64}',r['id']) for r in items)
    return items

def chunks(text,limit=320):
    start=0
    while start<len(text):
        end=min(start+limit,len(text))
        if end<len(text):
            pos=max(text.rfind(m,start+limit//2,end) for m in ('. ','; ','\n'))
            if pos<0:pos=text.rfind(' ',start+limit//2,end)
            if pos>=0:end=pos+1
        if text[start:end].strip():yield start,end
        if end==len(text):break
        start=end-40

def prepare():
    items=units()
    articles=pd.read_parquet(DATA/'sources/articles.parquet').fillna('').set_index('url',verify_integrity=True).to_dict('index')
    docs=read('sources/documents.csv').drop_duplicates(['url','pdf_url'])
    links=defaultdict(list)
    for x in docs.itertuples():links[x.url].append(x)
    pages=pd.read_parquet(DATA/'sources/pages.parquet')
    updated=pd.read_parquet(DATA/'recovered/pdf_pages.parquet')
    pages=pd.concat([pages,updated[pages.columns]]).drop_duplicates(['pdf_url','page'],keep='last')
    pages=pages.sort_values(['pdf_url','page'])
    bypdf=defaultdict(list)
    for x in pages.itertuples():bypdf[x.pdf_url].append(x)
    # Unresolved pages stay separate. Never use an unverified candidate as support.
    review=pd.read_parquet(DATA/'recovered/unverified_pages.parquet',columns=['id','pdf_url','page'])
    assert len(review)==773 and not set(zip(review.pdf_url,review.page))&set(zip(pages.pdf_url,pages.page))
    review.to_csv(OUT/'unverified_page_keys.csv',index=False)
    groups=defaultdict(set)
    (BASE/'docs').mkdir(exist_ok=True)
    for r in items:
        url=r['url'];a=articles.get(url,{})
        sources=[];flags=[]
        def add(field,text,**kw):
            if str(text).strip():sources.append(dict(source=field,text=str(text),**kw))
        extra=r.pop('extra','')
        add('excerpt' if r['split']=='supplement' else 'title',r['title'])
        add('excerpt_body',extra)
        add('lead',a.get('lead',''))
        add('body',a.get('body',''))
        if not a and r['split']!='supplement':flags.append('missing_archive')
        if r['batch']=='auxiliary':flags.append('supplement_check_original')
        if a and len(json.loads(a['pdf'] or '[]'))>len(links[url]):flags.append('unmapped_attachment')
        for doc in links[url]:
            stored=bypdf[doc.pdf_url]
            if not stored or len(stored)<int(float(doc.pages or 0)):flags.append('partial_pdf')
            if doc.sha256:groups['pdf:'+doc.sha256].add(r['id'])
            for p in stored:
                add('ocr' if p.method=='ocr' else 'pdf',p.text,page=int(p.page),pdf_url=p.pdf_url,pdf_sha256=doc.sha256,
                    ocr_confidence=None if pd.isna(p.confidence) else int(p.confidence))
        groups['url:'+url.split('?')[0].lower()].add(r['id'])
        groups['title:'+re.sub(r'\W+','',r['title'].casefold())].add(r['id'])
        if len(a.get('body',''))>150:groups['body:'+sha(a['body'])].add(r['id'])
        assert sources and sources[0]['source'] in ('title','excerpt')
        r.update(warnings=sorted(set(flags)),modified=str(a.get('modified','')),documents=len(links[url]),
                 source_counts=dict(Counter(p['source'] for p in sources)))
        dump(BASE/'docs'/(r['id']+'.json'),sources)
    conflicts={k for group in groups.values() if len(group)>1 for k in group}
    for r in items:
        if r['id'] in conflicts:r['warnings'].append('duplicate_check')
    dump(BASE/'items.json',items)
    print('Documents',len(items),'pages',len(pages),'warnings',Counter(w for r in items for w in r['warnings']))
if __name__=='__main__':prepare()
