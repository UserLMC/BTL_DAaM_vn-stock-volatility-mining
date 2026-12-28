"""Read-only checks of both Kaggle layouts and the serialized notebook, without training."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys,nbformat,numpy as np,pandas as pd,hashlib,types,json
from unittest.mock import patch
from build_train import NOTEBOOK,DATASET,modules,root

def test_release():
    nb=nbformat.read(NOTEBOOK,as_version=4)
    nbformat.validate(nb)
    with TemporaryDirectory() as tmp:
        work=Path(tmp)
        for c in nb.cells:
            if c.cell_type=='code':compile(c.source,'cell','exec')
            if c.source.startswith('(work/'):exec(c.source,{'work':work})
        for k,v in modules().items():assert (work/k).read_text()==v
        sys.path.insert(0,tmp)
        import core,stage_train,evaluate
        bundled=work/'zipped';bundled.mkdir()
        (bundled/'renamed.zip').symlink_to(DATASET)
        folder=work/'expanded'/'datasets'/'renamed'
        with ZipFile(DATASET) as z:
            assert z.testzip() is None
            stamp=hashlib.sha256(z.read(stage_train.MARKER)).hexdigest()
            assert stamp in NOTEBOOK.read_text()
            for n in z.namelist():
                p=folder/n
                assert p.resolve().is_relative_to(folder.resolve())
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(z.read(n))
        for path in [bundled,work/'expanded']:stage_train.stage(path,stamp)
        (folder/'train.csv').write_text('invalid')
        try:stage_train.stage(work/'expanded',stamp)
        except ValueError as err:assert 'checksum' in str(err)
        else:raise AssertionError('Modified CSV accepted')
        ev=pd.read_parquet(folder/'evidence.parquet')
        assert len(ev)==132464 and not ev.loc[ev.split.ne('train'),'kept'].any()
        assert not ev.loc[ev.kept,'label'].eq('Uncertain').any()
        assert ev.loc[ev.split.ne('train'),'review_method'].isna().all()
        seg=pd.read_parquet(folder/'passages.parquet',columns=['id','pointer','quote']).set_index(['id','pointer'])
        assert seg.index.is_unique
        linked=ev.loc[ev.pointer.gt(0)].set_index(['id','pointer'])
        assert list(linked['quote'])==list(seg.loc[linked.index,'quote'])
        macro=ev[ev.kept & ev.aspect.eq('MACRO_POLICY') & ev.label.eq('2')]
        assert macro.ticker.tolist()==['HAX'] and 'giảm 50%' in macro.iloc[0]['quote']
        assert len(ev.query("split=='train' and aspect=='CORPORATE_ACTIONS'").dropna(subset=['review_method']))==9195
        fake=types.ModuleType('transformers')
        fake.RobertaConfig=fake.RobertaModel=None
        with patch.dict(sys.modules,transformers=fake):
            import train,backbone_impl
            train_rows=train.examples('train')
            y,pw,sw=train.training(train_rows,pd.read_csv(core.OUT/'train_balance.csv',dtype={'label':str}))
            assert (pw[y==-100]==0).all() and (sw[y<=0]==0).all()
            assert (pw[y>=0]>0).all() and (sw[y>0]>0).all()
            assert all(set(y[:,j])==set(range(6))|{-100} for j in range(8))
            assert len(train.JOBS)==9 and len(set(train.JOBS))==9
            assert len(backbone_impl.meta['aspects']['8x6'])==8
            assert len(backbone_impl.meta['levels']['8x6'])==6
            sim=work/'sim';sim.mkdir()
            ids=[x['id'] for x in train.examples('test')+train.examples('validation')]
            core.dump(work/'index.json',{k:[1,2,3] for k in ids})
            for name,seed in train.JOBS:
                d=sim/f'{name}_{seed}';d.mkdir()
                p=np.zeros((len(ids),8),dtype=int)
                np.savez(d/'predictions.npz',id=np.array(ids),title=p,context=p)
            evaluate.report(sim,train.JOBS,train.metrics)
            assert len(pd.read_csv(sim/'test_by_seed.csv').experiment.unique())==3
            print('PASS · data only · 9 simulated prediction files')
if __name__=='__main__':test_release()
