"""Independent audit of D5 tabular results. No training, model loading or execution of archived code."""
import hashlib, io, json, sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
K=ROOT/'kaggle/event_gated'
COHORTS=['preperiod','study']
def sha(b):return hashlib.sha256(b).hexdigest()
def csv(z,n):return pd.read_csv(io.BytesIO(z.read(n+'.csv')))
def parquet(z,n):return pd.read_parquet(io.BytesIO(z.read(n+'.parquet')))
def close(a,b):np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-11)
def q(y,f):
    r=(np.maximum(y,1e-6)/np.maximum(f,1e-6))**2
    return r-1-np.log(r)
def adjust(t):
    s=t.sort_values()
    return (s*np.arange(len(s),0,-1)).cummax().clip(upper=1).sort_index()
def block_test(d,counts,plan,length):
    cfg=plan['bootstrap']
    n=len(d)
    rng=np.random.default_rng(cfg['seed'])
    starts=rng.integers(0,n,(cfg['draws'],(n+length-1)//length))
    ix=((starts[:,:,None]+np.arange(length))%n).reshape(len(starts),-1)[:,:n]
    delta=d.sum()/counts.sum()
    samples=d[ix].sum(1)/counts[ix].sum(1)
    lo,hi=np.quantile(samples,[.025,.975])
    return dict(delta=delta,lo95=lo,hi95=hi,p=(1+(abs(samples-delta)>=abs(delta)).sum())/(1+len(samples)))

def verify(z,inp):
    assert z.testzip() is None and len(set(z.namelist()))==len(z.namelist())
    run=json.loads(z.read('run.json'))
    manifest=inp.read('event_gated_manifest.json')
    assert run['inputs']==sha(manifest)
    source={k[5:]:z.read(k).decode() for k in z.namelist() if k.startswith('code/')}
    assert run['code']==sha(json.dumps(source,sort_keys=True).encode())
    notebook=(ROOT/'kaggle/Evaluate-Event-Gated-Ensemble.ipynb').read_text()
    assert all(run[k] in notebook for k in ['code','inputs'])
    for k in ['evaluate','panel','forecast','audit','score_titles']:
        assert source[k+'.py']==(K/(k+'.py')).read_text()
    assert z.read('protocol.json')==inp.read('protocol.json')==(K/'protocol.json').read_bytes()
    for k in ['articles.parquet','bars.parquet','calendar.json','protocol.json','sources.csv','missing.csv','temperature.json']:
        assert sha(inp.read(k))==json.loads(manifest)[k]
    for k in ['sources.csv','missing.csv','temperature.json']:assert inp.read(k)==z.read(k)
    plan=json.loads(z.read('protocol.json'))
    events=parquet(inp,'articles')
    used=events[events.status=='used']
    probs=parquet(z,'event_probabilities')
    assert len(probs)==len(used)==3840 and set(used.id)==set(probs.id) and probs.id.is_unique
    assert probs[[f'p{i}' for i in range(8)]].apply(lambda v:v.between(0,1)).all().all()
    pd.testing.assert_frame_equal(used.sort_values('id').reset_index(drop=True),probs[used.columns].sort_values('id').reset_index(drop=True),check_dtype=False)
    cal=np.array(json.loads(inp.read('calendar.json')))
    offset=np.searchsorted(cal,used.published.str[:10].to_numpy(str))
    offset+=((cal[offset]==used.published.str[:10])&(used.published.str[11:16]>'14:45')).to_numpy(int)
    assert (cal[offset]==used.source_day).all() and (cal[offset+1]==used.forecast_day).all()
    assert (used.seen_local.str[:10]>used.forecast_day).all()
    replay=pd.concat([csv(z,c+'/replay') for c in COHORTS])
    assert len(replay)==30 and replay.n.eq(6360).all() and replay.max_error.max()<2e-6
    assert json.loads(z.read('title_replay.json'))['mae']<.002
    print('Verified',run,'max replay error',replay.max_error.max())
    return plan,used.copy(),cal

def prior_multiplier(old,c,plan,tickers):
    # Exploratory only. Use 2025 forecasts without price targets or 2026 parameters.
    with np.load(io.BytesIO(old.read(c+'/daily.npz'))) as prev:
        i=prev['variants'].tolist().index('M1')
        assert prev['tickers'].tolist()==tickers
        idx=pd.MultiIndex.from_product([prev['dates'][-212:],tickers],names=['date','ticker'])
        fresh=prev['data'][i,-212:,:,0].ravel()>0
    def prior(v):
        def load(seed):
            d=parquet(old,f'{c}/{v}_{seed}').set_index(['date','ticker'],verify_integrity=True)
            assert len(d)==len(idx)
            return d.loc[idx,'forecast'].to_numpy(float)
        return np.mean([load(seed) for seed in plan['seeds']],axis=0)
    base,up=prior('M0'),prior('U-P')
    return (up[fresh]/base[fresh]).mean(),int(fresh.sum())

def audit(z,inp,old):
    plan,events,cal=verify(z,inp)
    events['precise']=~events.published.str.endswith('00:00:00')
    agg=events.groupby(['forecast_day','ticker']).precise.agg(['size','sum'])
    daily_bars=parquet(inp,'bars').set_index(['date','ticker'],verify_integrity=True)
    dates=cal[cal>=plan['news_start']][plan['warmup_sessions']:]
    variants=plan['variants']
    summary=csv(z,'comparison').set_index(['cohort','variant'])
    given=csv(z,'paired').set_index(['cohort','variant','baseline'])
    sensitivity=csv(z,'sensitivity').set_index(['cohort','variant','subset'])
    cover=csv(z,'coverage').set_index('cohort')
    hist=pd.read_csv(OUT.parent/'historical_2025.csv').set_index(['cohort','variant'])
    exploratory=[]
    panels={c:parquet(z,c+'/predictions') for c in COHORTS}
    common=set.intersection(*(set(t.ticker) for t in panels.values()))
    assert len(common)==25
    rows=[]; contrasts=[]; groups=[]; stability=[]; months=[]; stocks=[]; weights=[]; seeds=[]
    for c,df in panels.items():
        tickers=sorted(set(df.ticker))
        idx=pd.MultiIndex.from_product([dates,tickers],names=['date','ticker'])
        assert len(idx)==6990 and df.set_index(['date','ticker']).index.equals(idx)
        assert np.array_equal(df.news_session,np.repeat(cal[-len(dates)-1:-1],30))
        bars=daily_bars.reindex(idx)
        valid=df.observed.to_numpy(bool)
        assert np.array_equal(valid,bars.close.notna()) and df.actual.isna().equals(~df.observed)
        assert (bars.volume[valid]>0).all()
        actual=np.sqrt(np.maximum(0,.5*np.log(bars.high/bars.low)**2-(2*np.log(2)-1)*np.log(bars.close/bars.open)**2))
        close(actual.to_numpy('float32')[valid],df.actual.values[valid])
        counts=agg.reindex(idx,fill_value=0)
        assert np.array_equal(df.new_events,counts['size'])
        fresh=df.new_events.to_numpy()>0
        assert [len(dates),valid.sum(),(~valid).sum(),df.new_events.sum(),(valid&fresh).sum()]==cover.loc[c,['sessions','valid','missing','eligible_news','fresh']].tolist()
        with np.load(io.BytesIO(z.read(c+'/members.npz')),allow_pickle=False) as a:
            assert a['seeds'].tolist()==plan['seeds'] and a['variants'].tolist()==variants[:3]
            assert np.array_equal(a['dates'],dates) and a['tickers'].tolist()==tickers
            assert np.array_equal(a['counts'].ravel(),df.new_events)
            raw=a['pred'].astype(float).reshape(3,5,len(df))
        assert (raw>0).all() and np.isfinite(raw).all()
        members=np.concatenate([raw,np.where(fresh,raw[1:],raw[0])])
        pred=members.mean(1)
        close(pred,df[variants].values.T)
        y=df.actual.to_numpy(float)[valid]
        loss=q(y,pred[:,valid])
        fresh=fresh[valid]
        sub=df[valid].reset_index(drop=True)
        month=sub.date.str[:7].to_numpy()
        precise=counts['sum'].values[valid]>0
        daily=sub.groupby('date').size().values
        for j,v in enumerate(variants):
            err=pred[j,valid]-y
            metrics=[loss[j].mean(),100*(1-loss[j].mean()/loss[0].mean()),np.sqrt(np.mean(err**2)),np.abs(err).mean()]
            close(metrics,summary.loc[(c,v),['qlike','gain_vs_M0_pct','rmse','mae']].values)
            rows.append(dict(cohort=c,variant=v,qlike=metrics[0],gain_pct=metrics[1],rmse=metrics[2],mae=metrics[3],
                             old_gain_pct=hist.loc[(c,v),'gain_pct'],fresh=loss[j,fresh].mean(),no_fresh=loss[j,~fresh].mean()))
            for label,mask in [('fresh',fresh),('no_fresh',~fresh)]+[(m,month==m) for m in np.unique(month)]:
                close([mask.sum(),loss[j,mask].mean(),(loss[j,mask]-loss[0,mask]).mean()],
                      sensitivity.loc[(c,v,label),['n','qlike','delta_M0']].values)
        # Post-hoc falsification check: replace per-event U-P changes by one prior mean.
        factor,old_n=prior_multiplier(old,c,plan,tickers)
        simple=pred[0]*np.where(df.new_events.values>0,factor,1.)
        simpleloss=q(y,simple[valid])
        bydate=pd.Series(loss[4]-simpleloss).groupby(sub.date).sum().values
        t=block_test(bydate,daily,plan,10)
        uplift=(pred[4,valid]/pred[0,valid])[fresh]
        exploratory.append(dict(cohort=c,old_n=old_n,factor=factor,mean_adjustment_pct=100*(uplift.mean()-1),
            pct_raised=100*(uplift>1).mean(),qlike_simple=simpleloss.mean(),gain_simple_pct=100*(1-simpleloss.mean()/loss[0].mean()),
            qlike_gate=loss[4].mean(),days_gate_better=int((bydate<0).sum()),**t))
        # Diagnostic target weights only. No returns, drift, transaction model or assumed executions.
        inv=np.maximum(pred.reshape(5,len(dates),30),.003)**(-2)
        w=inv/inv.sum(2,keepdims=True)
        for j,v in enumerate(variants):
            weights.append(dict(cohort=c,variant=v,max_weight_pct=100*w[j].max(),
                mean_target_shift_pct=50*np.abs(np.diff(w[j],axis=0)).sum(1).mean(),
                mean_distance_M0_pct=50*np.abs(w[j]-w[0]).sum(1).mean(),
                mean_distance_GateM1_pct=50*np.abs(w[j]-w[3]).sum(1).mean()))
        for v,b in [*plan['contrasts'],['Gate-U-P','U-P']]:
            j,k=variants.index(v),variants.index(b)
            delta=loss[j]-loss[k]
            key=dict(cohort=c,variant=v,baseline=b)
            byday=pd.Series(delta).groupby(sub.date).sum().values
            assert len(byday)==len(daily)
            if [v,b] in plan['contrasts']:
                for block in [5,10,20]:
                    test=block_test(byday,daily,plan,block)
                    if block==10:
                        saved=given.loc[c,v,b]
                        close(list(test.values()),[saved[t] for t in test])
                        assert saved.days_won==(byday<0).sum() and saved.days_tied==(byday==0).sum()
                    contrasts.append(dict(**key,block=block,**test))
            mn=[];tk=[];drop=[]
            for m in np.unique(month):
                ok=month==m
                mn.append(delta[ok].mean())
                drop.append(delta[~ok].mean())
                months.append(dict(**key,month=m,delta=mn[-1],excluding=drop[-1],cells=int(ok.sum())))
            for t in tickers:
                ok=(sub.ticker==t).values
                tk.append(delta[ok].mean())
                stocks.append(dict(**key,ticker=t,shared=t in common,delta=tk[-1],excluding=delta[~ok].mean()))
            top=y>=np.quantile(y,.9)
            for name,ok in [('fresh',fresh),('no_fresh',~fresh),('only_midnight',fresh&~precise),('has_time',precise),
                            ('shared',sub.ticker.isin(common).values),('unique',~sub.ticker.isin(common).values),
                            ('top_decile_actual',top),('other_actual',~top),('first_half',month<'2026-07'),('second_half',month>='2026-07'),
                            ('complete_dates',sub.date.isin(dates[daily==30]).values)]:
                groups.append(dict(**key,subset=name,n=int(ok.sum()),delta=delta[ok].mean(),contribution=delta[ok].sum()/len(delta),
                    gain_pct=-100*delta[ok].sum()/loss[k,ok].sum(),rmse_change=np.sqrt(np.mean((pred[j,valid][ok]-y[ok])**2))-np.sqrt(np.mean((pred[k,valid][ok]-y[ok])**2)),
                    mae_change=np.mean(abs(pred[j,valid][ok]-y[ok])-abs(pred[k,valid][ok]-y[ok]))))
            loo=[]
            for i,seed in enumerate(plan['seeds']):
                solo=members[:,i][:,valid]
                omit=np.delete(members,i,axis=1).mean(1)[:,valid]
                loo.append((q(y,omit[j])-q(y,omit[k])).mean())
                seeds.append(dict(**key,seed=seed,solo=(q(y,solo[j])-q(y,solo[k])).mean(),omit=loo[-1]))
            stability.append(dict(**key,delta=delta.mean(),gain_pct=-100*delta.sum()/loss[k].sum(),days_won=int((byday<0).sum()),
                months_won=int((np.array(mn)<0).sum()),tickers_won=int((np.array(tk)<0).sum()),worst_omit_month=max(drop),
                worst_omit_seed=max(loo),worst_omit_ticker=max(r['excluding'] for r in stocks[-30:]),
                worst_omit_day=np.max((delta.sum()-byday)/(len(delta)-daily))))
    tests=pd.DataFrame(contrasts)
    tests['holm']=tests.groupby('block').p.transform(adjust)
    for r in tests.query('block==10').itertuples():
        close(r.holm,given.loc[(r.cohort,r.variant,r.baseline),'holm'])
    for title,table in [('exploratory_fixed',exploratory),('comparison',rows),('paired',tests),('slices',groups),('robustness',stability),
                        ('months',months),('stocks',stocks),('allocation_diagnostics',weights),('seeds',seeds)]:
        pd.DataFrame(table).to_csv(OUT/(title+'.csv'),index=False,float_format='%.10g')
    print('PASS: 15 forecasts per cell, target OHLC, timing, gates, 10 score rows, 140 slices, 4 locked tests')
if __name__=='__main__':
    with ZipFile(sys.argv[1]) as z, ZipFile(ROOT/'dist/VieVolatility-Event-Gated-Inputs.zip') as inp, ZipFile(sys.argv[2]) as old:
        assert json.loads(old.read('protocol.json'))==json.loads(z.read('prior.json'))
        audit(z,inp,old)
