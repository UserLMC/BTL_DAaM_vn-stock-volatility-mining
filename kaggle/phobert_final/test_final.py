"""Validate the embedded notebook, masks, evidence and selection without model execution."""
from pathlib import Path
from tempfile import TemporaryDirectory
import types,sys,nbformat,json,gzip,os
from unittest.mock import patch
from zipfile import ZipFile
import build
from test_embedded import exercise_workers
import numpy as np,pandas as pd

def exercise_export(nb,work):
    # Run the actual last three cells without launching external processes.
    cells=[c.source for c in nb.cells if c.cell_type=='code'][-3:]
    output=work/'exports'
    output.mkdir()
    (output/'output').mkdir()
    with ZipFile(output/'VieVolatility-Final-Resume.zip','w') as z:
        for j in range(173):z.writestr(f'labels-{j:04}.json.gz',b'fixture')
    cwd=Path.cwd()
    try:
        for enabled,gpu,alerts in [(True,2,['CORPORATE_ACTIONS quá nhiều nhãn không chắc']),(False,2,[]),(True,0,[]),(True,2,[])]:
            calls=[]
            report=dict(alerts=alerts,empty_train_groups=[],uncertain_train_by_aspect={'CORPORATE_ACTIONS':dict(count=4,total=10,fraction=.4)})
            raw=json.dumps(report)
            (output/'output/quality.json').write_text(raw)
            with ZipFile(output/'VieVolatility-PhoBERT-Final-Dataset.zip','w') as z:z.writestr('quality.json',raw)
            ns=dict(work=output,output_dir=output,TRAIN=enabled,ngpu=gpu,Path=Path,json=json,os=os,common_deps=[],
                    run=lambda *args:calls.append(args[1:3]),install=lambda *a:None)
            with patch('IPython.display.display') as show:
                for cell in cells:exec(cell,ns)
                assert show.call_count==2
            assert calls[0]==('finish.py',build.stamp)
            if enabled and gpu and not alerts:assert calls[-2:]==[('train.py','fit'),('train.py','test')]
            else:assert len(calls)==1 and not ns['ready'] and not ns['fitted']
    finally:os.chdir(cwd)

def test_notebook():
    release=build.here.parent/'PhoBERT-Final.ipynb'
    nb=nbformat.read(release,as_version=4)
    nbformat.validate(nb)
    for c in nb.cells:
        if c.cell_type=='code':compile(c.source,'cell','exec')
    with TemporaryDirectory() as folder:
        work=Path(folder)
        for c in nb.cells:
            if c.source.startswith('(work/'):exec(c.source,{'work':work})
        files=build.modules()
        for k,v in files.items():assert (work/k).read_text()==v
        broken=dict(files)
        broken['core.py']=files['core.py'].split('def units():')[0]
        try:build.check_links(broken)
        except ValueError as error:assert 'chunks' in str(error)
        else:raise AssertionError('Old broken bundle was accepted')
        assert build.hashlib.sha256((build.stamp+files['label.py']+files['core.py']).encode()).hexdigest()=='1aed596aa99868046d2a9c039c5ce7d19813454345a1ac607bdcac7e5fa1c057'
        exercise_export(nb,work)
        sys.path.insert(0,folder)
        import core,finish,quality,prepare_final,evaluate
        finish.ROOT=work/'input'
        finish.ROOT.mkdir()
        (finish.ROOT/'renamed.zip').symlink_to(build.root/'dist/VieVolatility-PhoBERT-Final-Inputs.zip')
        finish.WORK=work/'stage';finish.WORK.mkdir()
        core.dump(finish.WORK/'resume_final.json',{'protocol':'failed-first-run'})
        finish.stage(build.stamp);finish.preflight(finish.resume(build.stamp))
        assert len(list(finish.WORK.glob('passages-*')))==173
        assert not list(finish.WORK.glob('labels-*'))
        exercise_workers(work,core,finish,quality)
        item=core.load(work/'items.json')[0]
        src=json.loads(gzip.decompress((finish.WORK/'passages-0000.json.gz').read_bytes()))[0]
        ans=[[4,1,.95,.95],[2,0,.96,.5],[0,0,.97,1],[1,1,.2,.95]]+[[6,0,.6,1]]*4
        base=dict(item,split='train',warnings=[])
        row=dict(src,answers=ans)
        checked=quality.validate(base,row,src)
        assert checked[0]['kept'] and checked[1]['label']=='Uncertain' and not checked[3]['kept']
        assert not any(x['kept'] for x in quality.validate(dict(base,split='test'),row,src))
        try:quality.validate(base,dict(row,selected=[dict(src['selected'][0],quote='fake')]),src)
        except AssertionError:pass
        else:raise AssertionError('Foreign quote')
        n,w=quality.weights([0]*1000+[1]*2,3)
        assert n==[1000,2,0] and w[1]==4 and w[0]<1 and w[2]==0
        plan,alerts=quality.plan(pd.DataFrame(checked))
        assert len(plan)==48 and alerts
        assert prepare_final.allocate([[1]*5,[2]*5],7,[0])==[1,1,1,0,2,2,2]
        stub=types.ModuleType('transformers')
        stub.RobertaConfig=stub.RobertaModel=None
        sys.modules['transformers']=stub
        import train,backbone_impl
        assert callable(backbone_impl.inputs) and callable(backbone_impl.freeze_prefix)
        assert len(train.JOBS)==9
        sample=dict(split='train')
        for r in checked:
            sample[r['aspect']]=r['label']
            sample['mask_'+r['aspect']]=int(r['kept'])
        y,pw,sw=train.training([sample],plan)
        assert y[0,0]==4 and y[0,1]==-100 and pw[0,1]==0 and sw[0,1]==0
        assert train.metrics(np.array([1,0,-100]),np.array([1,0,1]))['macro']==1
        # Simulated output, no PyTorch model or optimizer.
        fake=work/'simulated';fake.mkdir()
        for split in ['validation','test']:
            a=core.read('reference/'+split+'.csv')
            a['batch']='legacy'
            a.to_csv(fake/(split+'.csv'),index=False)
        core.dump(work/'index.json',{k:[1,2,3] for k in a.id})
        evaluate.OUT=fake
        (fake/'context_weighted_42').mkdir()
        np.savez(fake/'context_weighted_42/predictions.npz',id=np.array(list(a.id),dtype=str),context=evaluate.truth_array(a))
        evaluate.report(fake,[('context_weighted',42)],train.metrics)
        assert pd.read_csv(fake/'comparison.csv').macro.eq(1).all()
        print('PASS')
if __name__=='__main__':test_notebook()
