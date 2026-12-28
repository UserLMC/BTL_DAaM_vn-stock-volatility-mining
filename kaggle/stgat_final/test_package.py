"""Lightweight offline checks. No model deserialization, forward pass, OCR or training."""
import hashlib, io, json, os, subprocess, sys, tempfile
from pathlib import Path
from zipfile import ZipFile
import nbformat
import numpy as np
import pandas as pd
import build, runtime, calibration, report
from features import events, daily, rms, boundaries, choose, NAMES, SEEDS, PRIMARY
from core import NLP, COHORTS, ASPECTS, LEVELS
from pack import TARGET

def structure(work):
    nb=nbformat.read(build.NOTEBOOK,as_version=4)
    nbformat.validate(nb)
    files=build.modules()
    scope={'work':work}
    for c in nb.cells:
        if c.cell_type=='code':
            compile(c.source,'cell','exec')
            if c.source.startswith('(work/'):exec(c.source,scope)
    assert {p.name:p.read_text() for p in work.iterdir()}==files
    assert (work/'core.py').is_file()
    subprocess.run([sys.executable,'-c',"""
import experiment,infer,calibration,report,torch
for f in [experiment.require_gpu,infer.guard]:
    try:f()
    except RuntimeError:pass
    else:raise AssertionError('CUDA guard')
class Tokenizer:
    def encode(self,t,**k):return [3]*len(t.split())
    def num_special_tokens_to_add(self,pair):return 2
    def build_inputs_with_special_tokens(self,x):return [0]+x+[2]
import pandas as pd
a=pd.DataFrame([dict(id='a',ticker='HPG',title='abc'),dict(id='b',ticker='FPT',title='def')])
p=pd.DataFrame([dict(id='a',src=i,start=i,quote='abc '*230,source=s) for i,s in enumerate(['title','body','ocr'])])
seq,ix,old=infer.windows(a,p,Tokenizer(),lambda x,format:x)
assert max(map(len,seq))==224 and (ix[1,1:]==-1).all() and min(ix[0])>=0
"""],cwd=work,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    runtime.pair(work,dict(os.environ,CUDA_VISIBLE_DEVICES='2,5'),[
        ['-c',f'import os;assert os.environ["CUDA_VISIBLE_DEVICES"]=="{i}"'] for i in (2,5)])

def stage(tmp):
    base=tmp/'upload'
    base.mkdir()
    stamp=json.dumps({'x':runtime.sha(b'test')}).encode()
    with ZipFile(base/'renamed.zip','w') as z:
        z.writestr('sub/stgat_final.json',stamp)
        z.writestr('sub/x',b'test')
    for i in range(2):
        runtime.stage(base,tmp/'test',runtime.sha(stamp))
        assert (tmp/'test/data/x').read_bytes()==b'test'
        (base/'stgat_final.json').write_bytes(stamp)
        (base/'x').write_bytes(b'test')
    (base/'x').write_bytes(b'bad')
    try:runtime.stage(base,tmp/'test',runtime.sha(stamp))
    except ValueError:pass
    else:raise AssertionError('checksum')
    out=tmp/'output'
    out.mkdir()
    for n in runtime.RAW+[runtime.FOLDS[0]]:
        (out/n).parent.mkdir(exist_ok=True)
        (out/n).write_bytes(b'abc')
    runtime.backup(out,'protocol',base/'resume.zip')
    resume=tmp/'restore'
    resume.mkdir()
    runtime.restore(base,resume,'old')
    assert not list(resume.iterdir())
    runtime.restore(base,resume,'protocol')
    assert (resume/runtime.FOLDS[0]).read_bytes()==b'abc'
    for k in runtime.RAW:assert (resume/k).read_bytes()==b'abc'

def data_checks(tmp):
    # Verify byte integrity and the two calendars. Only inspect tabular data.
    with ZipFile(TARGET) as z:
        manifest=json.loads(z.read('stgat_final.json'))
        assert len(manifest)==24 and all(runtime.sha(z.read(k))==h for k,h in manifest.items())
        assert not any('test.csv' in k or 'train.csv' in k for k in manifest)
        d=pd.read_parquet(io.BytesIO(z.read('articles.parquet')))
        assert d.calibration.sum()==250 and len(d)==6292
        assert (d.modified.str[:10]>d.day)[~d.calibration].sum()==81
        for c,n in zip(COHORTS,[5349,5126]):
            cal=pd.read_csv(io.BytesIO(z.read(c+'/trading_calendar.csv'))).trading_date.to_numpy(str)
            a=events(d[d[c]],cal)
            used=a[a.status=='used']
            assert len(used)==n and used.ticker.nunique()==30
            assert (used.forecast_day>used.available).all() and (used.available>=used.modified.str[:10]).all()
            i,folds=boundaries(cal[1:],cal[:-1])
            assert folds[-1][1]-i==201 and [b-a for a,b in folds]==[42,43,37] and len(cal)-1-folds[-1][1]==212
        for k in manifest:
            if k.endswith(('.csv','.npz')) or k=='articles.parquet':
                p=tmp/'data'/k
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(z.read(k))
    # Construct synthetic logits matching saved reference predictions, never use them in the deliverable.
    calibration.DATA=tmp/'data'
    calibration.OUT=tmp/'sim'
    calibration.OUT.mkdir()
    ids=pd.Index(d.id)
    data={'id':ids.to_numpy(str),'windows':np.ones((len(d),3),bool)}
    for tag in ['C',*NLP]:
        if tag=='C':
            ref=pd.read_csv(tmp/'data/C/replay.csv',dtype=str)
            saved={'id':ref.id,'title':np.array([[LEVELS.index(v) for v in row] for row in ref[ASPECTS].values])}
        else:
            with np.load(tmp/'data'/tag/'replay.npz') as f:saved={k:f[k] for k in f.files}
        ix=ids.get_indexer(saved['id'])
        for view in (['title'] if tag=='C' else ['title','context']):
            pred=saved[view]
            prob=saved.get(view+'_presence',np.where(pred>0,.9,.1)).astype(float).clip(1e-9,1-1e-9)
            data[tag+'_threshold']=float(.5 if tag=='C' else (.7 if tag=='U2026' else .8))
            z=np.zeros((len(ids),8,6),np.float32)
            z[ix,:,0]=np.log(prob/(1-prob))
            z[ix,:,1:]=np.eye(5)[pred-1]
            data[tag+'_'+view]=z
    for i in range(2):
        np.savez(calibration.OUT/f'raw_{i}.npz',**{k:v if k.endswith('threshold') else v[i::2] for k,v in data.items()})
    calibration.run()
    a=pd.read_parquet(calibration.OUT/'signals.parquet')
    assert len(a)==6042 and not a.calibration.any()
    assert len(pd.read_csv(calibration.OUT/'calibration.csv'))==26
    sample=events(a[a.study],cal).query('status=="used"').iloc[:3].copy()
    for k in sample:
        if k.startswith(('U_','W_','C_')):sample[k]=.7
    days=sorted(set(sample.source_day))
    m=daily(sample,days,[*sample.ticker.unique(),'NONE'])
    assert not m[0].any() and not m[:,:,-1].any() and not m[1,:,:,1:].any()
    assert not m[3,:,:,1:9].any() and (m[3,:,:,9:17]==m[4,:,:,9:17]).all()
    assert np.flatnonzero(m[4].max(axis=(0,1))).tolist()==[0,1,8,*range(9,17),17,24]
    original=rms(m[4],0,1)
    m[4,1:]=1e5
    assert np.array_equal(original,rms(m[4],0,1))
    p=np.array([.2,.8])
    q=np.eye(5)[[0,4]]
    assert np.isclose(calibration.signals((p[:,None]*q).mean(0))['s'],.3)

def synthetic_report(tmp):
    report.OUT=tmp/'report'
    for c in COHORTS:
        dest=report.OUT/c
        dest.mkdir(parents=True)
        hist=pd.MultiIndex.from_product([NAMES,range(1,41),range(3),SEEDS],names=['variant','epoch','fold','seed']).to_frame(index=False)
        hist['qlike']=(hist.epoch-5).abs()+hist.variant.map({k:(i-4)**2 for i,k in enumerate(NAMES)})
        hist['rmse']=hist['mae']=1.
        hist.to_csv(dest/'validation_history.csv',index=False)
        choose(hist).to_csv(dest/'validation_ranking.csv',index=False)
        try:choose(hist.iloc[:-1])
        except AssertionError:pass
        else:raise AssertionError('incomplete grid')
        scores=[]
        for i,name in enumerate(NAMES):
            for seed in SEEDS:
                x=pd.DataFrame(dict(date=pd.date_range('2025-03-03',periods=22).astype(str),ticker='HPG',actual=1.,
                                    forecast=1.1+i/20+np.arange(22)*.01))
                x.to_parquet(dest/f'{name}_{seed}.parquet',index=False)
                r=(x.actual/x.forecast)**2
                scores.append(dict(variant=name,seed=seed,epoch=5,qlike=(r-r.apply(np.log)-1).mean(),rmse=1.,mae=1.))
                (dest/f'{name}_{seed}.pt').write_bytes(b'dummy')
        pd.DataFrame(scores).to_csv(dest/'test_by_seed.csv',index=False)
    report.lock()
    report.report(draws=50)
    table=pd.read_csv(report.OUT/'comparison.csv')
    assert len(table)==12 and list(table[table.selected].variant)==['U-S']*2
    assert len(pd.read_csv(report.OUT/'context_sensitivity.csv'))==6
    assert pd.read_csv(report.OUT/'paired_test.csv').holm.between(0,1).all()
    runtime.finish(report.OUT,tmp/'mock.zip')

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as path:
        tmp=Path(path)
        structure(tmp)
        stage(tmp)
        data_checks(tmp)
        synthetic_report(tmp)
    print('PASS · notebook, isolated imports, GPU guards, routing, restore, checksums, calendars, replay plumbing, scales, selection and export')
