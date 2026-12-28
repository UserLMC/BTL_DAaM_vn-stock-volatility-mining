"""Small CPU checks with synthetic choices. No model weights, OCR or training."""
import tempfile,types,shutil,io
from zipfile import ZipFile
import nbformat,torch
import core,label,export,launch
from core import *

def test_files():
    path=BASE.parent/'Label-Context-Evidence.ipynb'
    obj=nbformat.read(path,as_version=4)
    nbformat.validate(obj)
    for cell in obj.cells:
        if cell.cell_type=='code':compile(cell.source,path.name,'exec')
    with tempfile.TemporaryDirectory() as tmp:
        launch.ROOT=Path(tmp)
        launch.DATA=core.DATA=Path(tmp)/'data'
        archive=BASE.parents[1]/'dist/VieVolatility-Context-Inputs.zip'
        with ZipFile(archive) as z:
            manifest=launch.sha_bytes(z.read('context_manifest.json'))
        assert manifest in path.read_text()
        (Path(tmp)/'bundle.zip').symlink_to(archive)
        launch.stage(manifest)
        rows=core.units()
        assert all(r['title'].strip() for r in rows)
        print('Real IDs',Counter(r['split'] for r in rows))
        assert len({x['id'] for x in rows})*8==132464
        launch.WORK=Path(tmp)/'run'
        launch.WORK.mkdir()
        launch.SAVE=Path(tmp)/'checkpoint.zip'
        settings=dict(protocol='example',models=MODELS,revisions={k:'a'*40 for k in MODELS})
        dump(launch.WORK/'context_run.json',settings)
        label.save_chunk(launch.WORK/'labels-0000.json.gz',[{'x':1}])
        launch.checkpoint()
        shutil.rmtree(launch.WORK)
        launch.WORK.mkdir()
        assert launch.restore('example')==settings
        assert label.get_chunk(launch.WORK/'labels-0000.json.gz')==[{'x':1}]

def test_pointer():
    docs=[{'source':'title','text':'Báo cáo HPG'},{'source':'ocr','page':5,'pdf_url':'x','ocr_confidence':92,
        'pdf_sha256':'abc','text':'Lợi nhuận tăng 20% so với cùng kỳ. '*64}]
    parts=label.pieces(docs)
    assert parts[-1]['end']==len(docs[1]['text'])
    selected=label.retrieve(parts,np.ones((len(parts),8)))
    r=dict(id='a',ticker='HPG',url='u',split='train',batch='original',warnings=[])
    row=dict(id='a',ticker='HPG',parts=len(parts),selected=selected,answers=[[4,2,.95,.85],[3,0,.91,.8]]+[[0,0,.93,1]]*6)
    ev=export.verify(r,row,docs)
    assert ev[0]['page']==5 and ev[0]['label']=='1' and ev[0]['candidate_mask']==1
    assert ev[1]['label']=='Uncertain' and not ev[1]['candidate_mask']
    assert ev[2]['label']=='Absent' and ev[2]['quote'] is None
    assert not any(x['candidate_mask'] for x in export.verify(dict(r,split='test'),row,docs))
    selected[1]['quote']='fabricated'
    try:export.verify(r,row,docs)
    except AssertionError:pass
    else:raise AssertionError('quote mismatch')
def test_decoder():
    class FakeTokenizer:
        def encode(self,text,**kw):return [1]*4 if text=='EARNINGS:' else list(map(ord,text))
        def pad(self,b,**kw):
            ids=torch.ones((len(b),556),dtype=torch.long)
            ids[1,:10]=0
            return types.SimpleNamespace(to=lambda device:types.SimpleNamespace(input_ids=ids,attention_mask=ids))
    def fake(**kw):
        previous=kw['past_key_values'] or 0
        batch,width=kw['input_ids'].shape
        if not previous:assert width==560
        assert kw['attention_mask'].shape==(batch,previous+width)
        assert kw['position_ids'].shape==(batch,width)
        assert kw['position_ids'][1,-1].item()==previous+width-11
        x=torch.zeros(batch,1,128)
        x[0,0,ord('4')]=8
        x[0,0,ord('B')]=7
        x[1,0,ord('0')]=8
        x[1,0,ord('A')]=8
        return types.SimpleNamespace(past_key_values=previous+width,last_hidden_state=x)
    obj=types.SimpleNamespace(model=fake,lm_head=types.SimpleNamespace(weight=torch.eye(128)))
    a,b=label.decode(obj,FakeTokenizer(),[dict(selected=[1,2],input_ids=[1]),dict(selected=[1],input_ids=[1])])
    assert all(v[:2]==[4,2] for v in a) and all(v[:2]==[0,0] for v in b)
def test_outputs():
    with tempfile.TemporaryDirectory() as tmp:
        loc=Path(tmp)
        export.BASE=loc
        export.OUT=loc/'out'
        export.WORK=loc/'progress'
        core.DATA=loc/'data'
        for d in [loc/'docs',export.OUT,export.WORK]:d.mkdir()
        items=[];answers=[]
        for split in ['train','validation','test']:
            d=core.DATA/split
            d.mkdir(parents=True)
            pd.DataFrame([dict(id=split,**{a:'Absent' for a in ASPECTS})]).to_csv(d/(split+'_8x6.csv'),index=False)
            docs=[dict(source='title',text='ABC tăng lợi nhuận 10%')]
            dump(loc/'docs'/(split+'.json'),docs)
            items.append(dict(id=split,ticker='ABC',title=docs[0]['text'],url='url',split=split,batch='legacy',warnings=[],source_counts={'title':1}))
            answers.append(dict(id=split,ticker='ABC',parts=1,selected=label.pieces(docs),answers=[[4,1,.9,.9]]+[[0,0,.95,1]]*7))
        dump(loc/'items.json',items)
        label.save_chunk(export.WORK/'labels-0000.json.gz',answers)
        export.main(expected=3)
        assert load(export.OUT/'summary.json')['changed_vs_prior']==3
        assert pd.read_parquet(export.OUT/'aspect_evidence.parquet').candidate_mask.sum()==8
        assert pd.read_csv(export.OUT/'blind_evaluation.csv')[ASPECTS].isna().all().all()

if __name__=='__main__':
    test_files()
    test_pointer()
    test_decoder()
    test_outputs()
    print('Checks passed')
