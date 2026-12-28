"""Audit saved G outputs only. No backtest, training, or execution of archived code."""
import base64, hashlib, io, json, lzma, sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]

def check(a,b,tol=1e-8):
    np.testing.assert_allclose(a,b,atol=tol,rtol=1e-9,equal_nan=True)

def sha(buf):return hashlib.sha256(buf).hexdigest()

def audit(path):
    book=json.loads((ROOT/'dist/VieVolatility-Final-Study.ipynb').read_bytes())
    pieces=[''.join(c['source']).split('"""')[1] for c in book['cells'] if c['id'].startswith('data-')]
    raw=lzma.decompress(base64.b85decode(''.join(''.join(pieces).split())))
    data=dict(np.load(io.BytesIO(raw),allow_pickle=False))
    with ZipFile(path) as z:
        assert not z.testzip() and len(z.namelist())==len(set(z.namelist()))
        manifest=json.loads(z.read('checksums.json'))
        assert set(manifest)==set(z.namelist())-{'checksums.json'}
        for k,h in manifest.items():
            assert sha(z.read(k))==h
            if k.endswith('.py'):assert z.read(k)==(ROOT/'kaggle/final'/k).read_bytes()
        proto=json.loads(z.read('protocol.json'))
        assert not proto['simulated'] and proto['input_sha256']==sha(raw) and proto['bootstrap']==5000
        assert proto['f_input']==data['f_sha'].item() and proto['f_comparison']==data['results_sha'].item()
        assert proto['main_block']==10 and proto['candidate']=='P6_COST'
        def df(name):return pd.read_csv(io.BytesIO(z.read(name+'.csv')))
        s,t,f,a,at,br,checks=map(df,['scenarios','tests','forecast','comparison','attribution','bridge','checks'])
        assert [len(x) for x in [s,t,f,a,at,br,checks]]==[2236,396,60,172,312,4,170]
        assert checks.difference.abs().max()<.001
        keys=['period','cohort','scenario','strategy']
        assert not s.duplicated(keys).any() and (s.groupby(keys[:3]).size()==43).all()
        pd.testing.assert_frame_equal(s[s.scenario=='main'].reset_index(drop=True),a)
        dash=json.loads(z.read('dashboard.json'))
        assert dash['decision']==json.loads(z.read('decision.json'))
        ui=pd.DataFrame(dash['rows'])
        ui.period=ui.period.astype(int)
        pd.testing.assert_frame_equal(ui[s.columns],s,check_dtype=False,atol=.0001,rtol=1e-8)
        for (_,block),g in t.groupby(['period','block']):
            v=g.sort_values('p')
            check(np.minimum(1,np.maximum.accumulate(v.p.values*np.arange(len(g),0,-1))),v.p_holm)
        cols=['net_pct','vol_pct','max_dd_pct','end_nav']
        qrows=[]; lots=[]
        for (y,c),frame in a.groupby(['period','cohort']):
            group=c+'_'+str(y)
            key=group+'_'
            dates=data[key+'dates']
            tickers=data[key+'tickers']
            d=df(group+'/daily')
            main=frame.set_index('strategy')
            def panel(field):return d.pivot(index='date',columns='strategy',values=field).loc[dates]
            nav=panel('nav')
            nav['VNINDEX']=1e8*data['index_'+str(y)][:,1]/data['index_'+str(y)][0,0]
            ret=nav/np.vstack((np.full(43,1e8),nav.values[:-1]))-1
            check(ret[panel('net').columns],panel('net'))
            check(panel('fee').sum(),main.loc[panel('fee').columns,'fee_vnd'],.001)
            def scores(r,capital=1e8):
                value=(1+r).cumprod()
                return pd.DataFrame(dict(net_pct=100*(value.iloc[-1]-1),vol_pct=100*np.sqrt(252)*r.std(),
                    max_dd_pct=100*(1-value/value.cummax().clip(lower=1)).max(),end_nav=capital*value.iloc[-1]))
            check(scores(ret)[cols],main.loc[ret.columns,cols],.005)
            v=s[(s.period==y)&(s.cohort==c)]
            for setting in ['lots100','lots1000','settled']:
                r=df(group+'/'+setting+'_returns').set_index('date')
                assert list(r.index)==list(dates)
                ref=v[v.scenario==setting].set_index('strategy').loc[r.columns]
                check(scores(r,ref.capital.iloc[0])[cols],ref[cols],.005)
                x=r.P6_COST
                lots.append(dict(period=y,cohort=c,scenario=setting,days=len(r),
                    different_from_P2=int((x!=r.P2_COST).sum()),different_from_P5=int((x!=r.P5_COST).sum()),
                    delta_vs_P5_pp=ref.net_pct.P6_COST-ref.net_pct.P5_COST,
                    cash_pct=ref.mean_cash_pct.P6_COST,net_pct=ref.net_pct.P6_COST))
            with np.load(io.BytesIO(z.read(group+'/ledger.npz')),allow_pickle=False) as ledger:
                assert np.array_equal(ledger['dates'],dates) and np.array_equal(ledger['tickers'],tickers)
                ids=list(ledger['strategies'])
                trades=ledger['trades_vnd']
                check(.001*abs(trades).sum(2),panel('fee')[ids],.001)
                for src in ['FIXED','SHARED']:
                    check(ledger['targets'][:,ids.index('P6_'+src)].sum(1),ledger['targets'][:,ids.index('P5_'+src)].sum(1))
            bars=data['bars_'+str(y)][np.searchsorted(data['symbols'],tickers),23:,:4].transpose(1,0,2)
            assert not (trades.transpose(0,2,1)[bars[:,:,0]<0]).any()
            o,h,l,cl=np.where(bars>0,bars/100,np.nan).transpose(2,0,1)
            truth=np.sqrt(np.maximum(0,.5*np.log(h/l)**2-(2*np.log(2)-1)*np.log(cl/o)**2)).astype('f4').astype(float)
            fresh=data[key+'count']>0
            p2,p3,p4=data[key+'pred'].astype(float)/(5*2**32)
            qday=df(group+'/daily_qlike').set_index('date').loc[dates]
            losses={}
            for j,p in enumerate([p2,p3,p4,np.where(fresh,p3,p2),np.where(fresh,p4,p2)],2):
                name='P'+str(j)
                ratio=(np.maximum(truth,1e-6)/np.maximum(p,1e-6))**2
                q=ratio-1-np.log(ratio)
                losses[name]=q
                check(np.nanmean(q,1),qday[name])
                rows=f[(f.period==y)&(f.cohort==c)&(f.strategy==name)].set_index('subset')
                for label,mask in [('all',np.isfinite(truth)),('fresh',fresh),('quiet',~fresh)]:
                    keep=mask&np.isfinite(truth)
                    error=p[keep]-truth[keep]
                    check([keep.sum(),q[keep].mean(),np.sqrt(np.mean(error**2)),abs(error).mean()],
                          rows.loc[label,['observations','qlike','rmse','mae']].to_numpy(float))
            delta=losses['P6']-losses['P5']
            month=(qday.P6-qday.P5).groupby(qday.index.str[:7]).mean()
            leave=(np.nansum(delta)-np.nansum(delta,0))/(np.isfinite(delta).sum()-np.isfinite(delta).sum(0))
            qrows.append(dict(period=y,cohort=c,win_months=(month<0).sum(),months=len(month),win_days=(qday.P6<qday.P5).sum(),
                days=len(dates),win_tickers=(np.nanmean(delta,0)<0).sum(),max_delta_drop_one=leave.max(),
                fresh_gain_pct=100*(1-np.nanmean(losses['P6'][fresh])/np.nanmean(losses['P5'][fresh]))))
            for row in t[(t.period==y)&(t.cohort==c)].itertuples():
                series=qday.mean() if row.metric=='qlike' else main.vol_pct if row.metric=='vol_pp' else main.net_pct
                check(series[row.strategy]-series[row.baseline],row.delta)
            check(br[(br.period==y)&(br.cohort==c)].total_vs_index.iloc[0],main.vs_index_pp.P6_COST)
            for row in at[(at.period==y)&(at.cohort==c)].itertuples():
                values=v[v.scenario==row.scenario].set_index('strategy')[row.metric]
                check(row.total,row.sleeve+row.budget+row.interaction,.0001)
                check(row.total,values.P6_COST-values.P5_COST,.001)
            print(group, len(d),'daily rows verified')
        for name,x in [('forecast',f),('comparison',a),('tests',t[t.block==10]),('bridge',br),
                       ('attribution',at[at.scenario=='main']),('robustness',pd.DataFrame(qrows)),
                       ('execution',pd.DataFrame(lots)),('sensitivity',s[s.strategy.isin(['P6_COST','P5_COST','P2_COST','P1_COST','P6_FIXED'])])]:
            x.to_csv(OUT/(name+'.csv'),index=False,float_format='%.10g')
        print(len(manifest),'checksums OK. Verified saved contrasts and Holm, no bootstrap rerun.')
        print(pd.DataFrame(qrows).to_string(index=False))
        print(pd.DataFrame(lots).round(4).to_string(index=False))
if __name__=='__main__':audit(Path(sys.argv[1]))
