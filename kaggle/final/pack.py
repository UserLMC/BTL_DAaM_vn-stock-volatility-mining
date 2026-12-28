"""Read only archived F results and the immutable F input. Never execute an input."""
import base64,hashlib,io,json,lzma
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DIST=ROOT/'dist'
NAME='VieVolatility-Final-Study.ipynb'
def sha(x):return hashlib.sha256(x).hexdigest()

def decode(book):
    parts=[''.join(c['source']).split('"""')[1] for c in book['cells'] if c['id'].startswith('data-')]
    return lzma.decompress(base64.b85decode(''.join(''.join(parts).split())))

def assemble():
    buf=decode(json.loads((DIST/'VieVolatility-Risk-Portfolio.ipynb').read_bytes()))
    with ZipFile(Path.home()/'Downloads/VieVolatility-Risk-Results.zip') as z:
        checks=json.loads(z.read('checksums.json'))
        for name in ['protocol.json','comparison.csv','decision.json','run.py','allocate.py','prices.py']:
            assert checks[name]==sha(z.read(name))
            if name.endswith('.py'):assert z.read(name)==(HERE.parent/'risk'/name).read_bytes()
        meta=json.loads(z.read('protocol.json'))
        assert sha(buf)==meta['input_sha256'] and not meta['simulated']
        anchors=pd.read_csv(io.BytesIO(z.read('comparison.csv')))
        fixed=json.loads(z.read('decision.json'))['fixed_2026']
    data=dict(np.load(io.BytesIO(buf),allow_pickle=False))
    for name in ('events_csv','e_anchor','articles_hash'):data.pop(name)
    keep=['P0','P1','P2','P4','P6','P6_FIXED','P6_VT','P6_COST','VNINDEX']
    f=anchors[anchors.strategy.isin(keep)]
    assert len(f)==36
    data.update(anchors=np.array(f.to_csv(index=False)),fixed=np.array(json.dumps(fixed)),
                f_sha=np.array(sha(buf)),results_sha=np.array(checks['comparison.csv']),
                d5=np.array((ROOT/'reports/event_gated/results/comparison.csv').read_text()))
    for c,path in [('preperiod','data/preperiod'),('study','data')]:
        a=pd.read_csv(ROOT/path/'processed/selected_30_tickers.csv').set_index('ticker')
        tickers=data[c+'_2026_tickers']
        assert set(a.index)==set(tickers) and a.sector.value_counts().eq(5).all()
        np.testing.assert_array_equal(tickers,data[c+'_2025_tickers'])
        data[c+'_icb']=a.loc[tickers,'icbCode2'].to_numpy('i4')
    refs=json.loads(data['references'].item())
    opening=[]
    for s in data['symbols']:
        b=(DIST/'vie-risk-sources'/(s+'.json')).read_bytes()
        assert sha(b)==refs[s]['sha256']
        df=pd.DataFrame(json.loads(b)['data']).sort_values('date')
        assert df.date.tolist()==data['calendar'].tolist() and df.code.eq(s).all()
        opening.append(df.open.to_numpy(float)*1000)
    np.testing.assert_allclose(opening,np.rint(opening),rtol=0,atol=1e-6)
    data['raw_open']=np.rint(opening).astype('i4')
    out=io.BytesIO()
    np.savez(out,**data)
    return out.getvalue()
