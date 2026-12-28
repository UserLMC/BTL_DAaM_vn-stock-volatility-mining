"""Assemble a private, frozen D5 snapshot. Treat all weights as opaque files."""
from pathlib import Path
from zipfile import ZipFile,ZIP_STORED,ZIP_DEFLATED
import hashlib,io,json
import numpy as np
import pandas as pd
from snapshot import PLAN,read_snapshot,BASE
from panel import BASELINES

DIST=BASE.parents[1]/'dist'
TARGET=DIST/'VieVolatility-Event-Gated-Inputs.zip'
def sha(raw):return hashlib.sha256(raw).hexdigest()

def make():
    cal,bars,ev,missing,sources=read_snapshot()
    manifest={}
    with ZipFile(DIST/'VieVolatility-ST-GAT-Final-Inputs.zip') as inp, \
         ZipFile(Path.home()/'Downloads/VieVolatility-ST-GAT-Final-Results.zip') as res, \
         ZipFile(TARGET.with_suffix('.tmp'),'w') as z:
        def add(name,b):
            assert name not in manifest
            manifest[name]=sha(b)
            z.writestr(name,b,compress_type=ZIP_STORED if name.endswith('.pt') else ZIP_DEFLATED)
        def parquet(name,d):add(name+'.parquet',d.to_parquet(index=False))
        prior=json.loads(res.read('protocol.json'))
        assert prior['manifest']==sha(inp.read('stgat_final.json'))
        assert prior['protocol'] in (BASE.parent/'Train-ST-GAT-Final.ipynb').read_text()
        original=json.loads(inp.read('stgat_final.json'))
        def copy(key):
            b=inp.read(key)
            assert sha(b)==original[key]
            add(key,b)
        add('protocol.json',(BASE/'protocol.json').read_bytes())
        add('prior.json',res.read('protocol.json'))
        add('calendar.json',json.dumps(cal).encode())
        add('missing.csv',missing.to_csv(index=False).encode())
        add('sources.csv',sources.to_csv(index=False).encode())
        parquet('bars',bars)
        parquet('articles',ev)
        old=pd.read_parquet(io.BytesIO(res.read('signals.parquet')))
        assert not set(ev.url.str.split('?').str[0])&set(old.url.str.split('?').str[0])
        refs=old.sort_values('id').head(128)[['id','ticker','title',*[f'U_title_p{i}' for i in range(8)]]]
        parquet('reference',refs)
        cali=pd.read_csv(io.BytesIO(res.read('calibration.csv'))).query('task=="presence"').set_index('name')
        temp={}
        for tag in PLAN['nlp']:
            copy(f'{tag}/best.pt')
            temp[tag]=float(cali.loc[tag+'_title','temperature'])
        add('temperature.json',json.dumps(temp).encode())
        add('locked.json',res.read('locked.json'))
        for cohort in ['study','preperiod']:
            for f in ['graph_adj_tensors_v2.pt','market_tensors.pt']:copy(cohort+'/'+f)
            with np.load(io.BytesIO(res.read(cohort+'/daily.npz'))) as d:
                dates=d['dates'][-212:]; tickers=d['tickers']
                names=d['variants'].tolist()
                previous=d['data'][[names.index(k) for k in BASELINES],-221:]
            assert dates[0]=='2025-03-03' and dates[-1]==PLAN['design_cutoff']
            idx=pd.MultiIndex.from_product([dates,tickers],names=['date','ticker'])
            refs=[]
            for variant in BASELINES:
                one=[]
                for seed in PLAN['seeds']:
                    stem=f'{cohort}/{variant}_{seed}'
                    add(stem+'.pt',res.read(stem+'.pt'))
                    d=pd.read_parquet(io.BytesIO(res.read(stem+'.parquet'))).set_index(['date','ticker'],verify_integrity=True).loc[idx]
                    one.append(d.forecast.to_numpy().reshape(len(dates),len(tickers)))
                refs.append(one)
            buf=io.BytesIO()
            np.savez_compressed(buf,tickers=tickers,dates=dates,daily=previous,reference=np.array(refs))
            add(cohort+'/replay.npz',buf.getvalue())
        assert len(set(h for name,h in manifest.items() if name.endswith('.pt')))==37
        z.writestr('event_gated_manifest.json',json.dumps(manifest,sort_keys=True))
    TARGET.with_suffix('.tmp').replace(TARGET)
    print(TARGET,len(manifest),TARGET.stat().st_size)

if __name__=='__main__':make()
