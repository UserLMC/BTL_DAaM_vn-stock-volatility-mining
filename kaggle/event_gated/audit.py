"""Verify the frozen design, source cutoff and masks before requesting GPU inference."""
import json
import pandas as pd
import numpy as np
from core import DATA,OUT,COHORTS
from panel import aligned,market

def check():
    plan=json.loads((DATA/'protocol.json').read_text())
    cal=json.loads((DATA/'calendar.json').read_text())
    val=[d for d in cal if plan['news_start']<=d<=plan['snapshot_end']][plan['warmup_sessions']:]
    assert len(val)==233 and val[0]=='2026-01-19' and val[-1]==plan['snapshot_end']
    events=pd.read_parquet(DATA/'articles.parquet')
    check=aligned(events,cal)
    pd.testing.assert_frame_equal(events,check,check_dtype=False)
    strict=aligned(events,cal,strict=True)
    assert not strict.status.eq('used').any()
    a=events[events.status=='used']
    assert a.published.min()>=plan['news_start'] and a.ticker.nunique()==35
    assert len(a)==3840 and a.id.is_unique
    prices=pd.read_parquet(DATA/'bars.parquet')
    assert set(prices.ticker)==set(a.ticker)
    coverage=[]
    for cohort in COHORTS:
        with np.load(DATA/cohort/'replay.npz') as r:
            tickers=r['tickers'].tolist()
            assert r['reference'].shape==(3,5,212,30) and r['daily'].shape==(3,221,30,58)
        x,y,ok=market(prices,cal,tickers)
        assert np.isfinite(x[-len(val)-9:]).all() and np.isfinite(y).all()
        obs=ok[-len(val):]
        used=a[a.ticker.isin(tickers)&a.forecast_day.isin(val)]
        flagged=used.groupby(['forecast_day','ticker']).size().reindex(pd.MultiIndex.from_product([val,tickers]),fill_value=0)
        coverage.append(dict(cohort=cohort,start=val[0],end=val[-1],sessions=len(val),valid=int(obs.sum()),
                             missing=int((~obs).sum()),eligible_news=len(used),fresh=int(((flagged.values>0)&obs.ravel()).sum()),
                             prospective_news=0))
    summary=pd.DataFrame(coverage)
    print(summary.to_string(index=False))
    summary.to_csv(OUT/'coverage.csv',index=False)
    for key in ['protocol.json','sources.csv','missing.csv','temperature.json','prior.json']:
        (OUT/key).write_bytes((DATA/key).read_bytes())
    events[['id','ticker','published','retrieved_at','source_day','forecast_day','status']].to_csv(OUT/'timing.csv',index=False)

if __name__=='__main__':check()
