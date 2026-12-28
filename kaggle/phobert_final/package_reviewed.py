"""Rebuild the training release from a verified Fix03 Resume and the existing E5 input."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from tempfile import TemporaryDirectory
import hashlib,sys,shutil,json
import pandas as pd
import build,review
sys.path.insert(0,str(build.ctx))
import core,quality

ZIP=build.root/'dist/VieVolatility-PhoBERT-Final-Dataset.zip'
REPORT=build.root/'reports/phobert_final'
def digest(data):return hashlib.sha256(data).hexdigest()
def stage(src,data,progress):
    with ZipFile(build.root/'dist/VieVolatility-PhoBERT-Final-Inputs.zip') as inputs, ZipFile(src) as z:
        manifest=inputs.read('phobert_final_inputs.json')
        assert digest(manifest)==build.stamp=='2f7f008f08a7762bdf17b76d5ddfab418ddad21951e6499f2d250a21b186edd5'
        for name,expected in json.loads(manifest).items():
            b=inputs.read(name)
            assert digest(b)==expected
            path=data/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(b)
        names=[f'labels-{i:04}.json.gz' for i in range(173)]
        assert sorted(z.namelist())==names+['resume_final.json']
        protocol=json.loads(z.read('resume_final.json'))['protocol']
        assert protocol=='1aed596aa99868046d2a9c039c5ce7d19813454345a1ac607bdcac7e5fa1c057'
        for name in names:(progress/name).write_bytes(z.read(name))
        return dict(resume_sha256=digest(src.read_bytes()),protocol=protocol,input_hash=build.stamp)
def package(src):
    with TemporaryDirectory() as tmp:
        base=Path(tmp)
        data=base/'data';progress=base/'progress';out=base/'output'
        for folder in [data,progress,out,out/'legacy',out/'audit']:folder.mkdir()
        meta=stage(src,data,progress)
        core.DATA=quality.DATA=data
        quality.WORK=progress
        quality.OUT=out
        reviewer=review.Review()
        summary=quality.main(review=reviewer)
        assert reviewer.seen==dict.fromkeys(review.DECISIONS,1),set(review.DECISIONS)-set(reviewer.seen)
        raw=pd.DataFrame(reviewer.raw)
        old,alerts=quality.plan(raw.assign(split='train'))
        decisions=pd.DataFrame(reviewer.rows)
        ca=decisions[decisions.aspect.eq('CORPORATE_ACTIONS')]
        assert len(ca)==ca.id.nunique()==9195
        dist=pd.read_csv(out/'train_balance.csv',dtype={'label':str})
        compare=old[['aspect','label','kept']].rename(columns={'kept':'before'}).merge(dist,on=['aspect','label'],validate='one_to_one')
        assert len(compare)==48
        print(compare.pivot(index='aspect',columns='label',values='kept').to_string())
        print(ca.groupby('method').kept.agg(['size','sum']))
        assert not summary['alerts'] and not summary['missing_train_cells']
        summary.update(teacher_alerts=alerts,teacher_kept=int(raw.kept.sum()),case_reviews=len(reviewer.seen),
            corporate_actions=dict(teacher_uncertain=int(ca.teacher_label.eq('Uncertain').sum()),
                no_pointer=int((ca.teacher_label.eq('Uncertain')&ca.teacher_code.between(1,5)).sum()),
                resolved_kept=int((ca.teacher_label.eq('Uncertain')&ca.kept).sum()),
                kept=int(ca.kept.sum()),masked=int((~ca.kept).sum()),withheld_after_review=int((ca.teacher_kept&~ca.kept).sum())),
            low_support=dist.loc[dist.kept.lt(10),['aspect','label','kept']].to_dict('records'),**meta)
        core.dump(out/'quality.json',summary)
        print(summary['corporate_actions'],summary['low_support'])
        decisions.to_csv(out/'audit/decisions.csv',index=False,encoding='utf-8-sig')
        decisions[decisions.method.eq('case_review')].to_csv(out/'audit/individual_reviews.csv',index=False,encoding='utf-8-sig')
        ca[~ca.kept].to_csv(out/'audit/corporate_actions_excluded.csv',index=False,encoding='utf-8-sig')
        compare.to_csv(out/'audit/balance_before_after.csv',index=False)
        for split in ['test','validation']:shutil.copyfile(data/'reference'/(split+'.csv'),out/'legacy'/(split+'.csv'))
        shutil.copyfile(build.here/'TRAIN.md',out/'README.md')
        files=sorted(p for p in out.rglob('*') if p.is_file())
        manifest={str(p.relative_to(out)):digest(p.read_bytes()) for p in files}
        core.dump(out/'phobert_final_train.json',manifest)
        with ZipFile(ZIP.with_suffix('.tmp'),'w',ZIP_DEFLATED,compresslevel=1) as z:
            for path in files+[out/'phobert_final_train.json']:z.write(path,path.relative_to(out))
        ZIP.with_suffix('.tmp').replace(ZIP)
        REPORT.mkdir(parents=True,exist_ok=True)
        for name in ['quality.json','audit/balance_before_after.csv']:
            shutil.copyfile(out/name,REPORT/Path(name).name)
        print(ZIP,ZIP.stat().st_size)
if __name__=='__main__':package(Path(sys.argv[1]).expanduser())
