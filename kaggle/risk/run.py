"""Offline F1–F4 evaluation. Outputs are exploratory, never deployed automatically."""
import hashlib,io,json,sys
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import pandas as pd
from engine import CAPITAL
from prices import load,panel,audit
from allocate import design,simulate,NAMES,TARGET,BASE
from forward import prepare

SCENARIOS={'main':{},'free':{'bps':0},'fee5':{'bps':5},'fee20':{'bps':20},'fee30':{'bps':30},
           'weekly':{'freq':'weekly'},'delay1':{'delay':1},'adv1pct':{'adv':True},
           'target10':{'target':.10},'target20':{'target':.20}}
PAIRS=[('P6_COST',b) for b in ('P1_COST','P2_COST','P4_COST','P6_MV','P1','P6')]+[
       ('P6_VT',b) for b in ('P6','P6_FIXED','P2_MATCH','P1_MATCH')]
FILES=['engine.py','prices.py','allocate.py','forward.py','run.py','README.md']
def sha(x):return hashlib.sha256(x).hexdigest()
def holm(p):
    p=np.asarray(p)
    ix=p.argsort()
    out=np.empty_like(p)
    out[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*np.arange(len(p),0,-1)))
    return out

def compare(net,period,cohort,draws):
    n=len(net)
    res=[]
    for block in [5,10,20]:
        full,tail=divmod(n,block)
        ids=np.random.default_rng(42).integers(n,size=(draws,full+bool(tail)))
        def totals(x):
            def sums(m):return x[(np.arange(n)[:,None]+np.arange(m))%n].sum(1)
            v=sums(block)[ids[:,:full]].sum(1)
            if tail:v+=sums(tail)[ids[:,-1]]
            return v
        vol=100*np.sqrt(252*np.maximum(0,totals(net*net)-totals(net)**2/n)/(n-1))
        ret=100*np.expm1(totals(np.log1p(net)))
        for field,sim,point in [('volatility',vol,100*net.std(0,ddof=1)*np.sqrt(252)),
                                ('return',ret,100*((1+net).prod(0)-1))]:
            for name,base in PAIRS:
                j,k=NAMES.index(name),NAMES.index(base)
                boot=sim[:,j]-sim[:,k]
                d=point[j]-point[k]
                lo,hi=np.quantile(boot,[.025,.975])
                res.append(dict(period=period,cohort=cohort,metric=field,block=block,strategy=name,baseline=base,
                                delta_pp=d,lo95_pp=lo,hi95_pp=hi,p=(1+np.sum(abs(boot-d)>=abs(d)))/(1+draws)))
    return pd.DataFrame(res)

def bench(p):
    idx=p['index']
    nav=CAPITAL*idx[:,1]/idx[0,0]
    return nav,nav/np.r_[CAPITAL,nav[:-1]]-1

def stats(book,p,period,c,scenario):
    index,ri=bench(p)
    nav=np.column_stack([book['nav'],index])
    r=np.column_stack([book['net'],ri])
    vol=r.std(0,ddof=1)*np.sqrt(252)
    draw=1-nav/np.maximum.accumulate(np.maximum(CAPITAL,nav),0)
    out=dict(period=period,cohort=c,scenario=scenario,strategy=NAMES+['VNINDEX'],sessions=len(r),
             end_nav=nav[-1],net_pct=100*(nav[-1]/CAPITAL-1),vol_pct=100*vol,
             sharpe=np.divide(r.mean(0)*252,vol,out=np.full_like(vol,np.nan),where=vol>1e-12),
             max_dd_pct=100*draw.max(0),vs_index_pp=100*(nav[-1]-index[-1])/CAPITAL,
             tracking_error_pct=100*(r-ri[:,None]).std(0,ddof=1)*np.sqrt(252))
    for k,v in [('fee_vnd',book['fee'].sum(0)),('daily_turnover_pct',100*book['turnover'].mean(0)),
                ('mean_cash_pct',book['cash_pct'].mean(0)),('max_open_pct',100*book['max_weight'].max(0)),
                ('stale_end_vnd',book['stale_vnd'][-1]),('limited_days',book['hit_limit'].sum(0)),
                ('overnight_vnd',book['overnight_vnd'].sum(0)),('intraday_vnd',book['intraday_vnd'].sum(0))]:
        out[k]=np.r_[v,np.nan]
    return pd.DataFrame(out)

def save_daily(folder,p,b,m):
    folder.mkdir(exist_ok=True)
    axes=pd.MultiIndex.from_product([p['dates'],NAMES],names=['date','strategy'])
    daily=pd.DataFrame({k:v.ravel() for k,v in b.items() if v.ndim==2},index=axes)
    daily['drawdown_pct']=100*(b['nav']/np.maximum.accumulate(np.maximum(CAPITAL,b['nav']),0)-1).ravel()
    daily['VNINDEX_nav']=np.repeat(bench(p)[0],len(NAMES))
    daily.to_csv(folder/'daily.csv',float_format='%.12g')
    np.savez_compressed(folder/'ledger.npz',dates=p['dates'],tickers=p['tickers'],strategies=np.asarray(NAMES),
        targets=b['targets'],open_weights=b['weights'],trades_vnd=b['trades'],forecast_risk=m['risk'],
        volatility_sources=np.asarray(BASE),methods=np.asarray(['VT','MV','RP','COST']),
        min_variance_residual=m['error'],risk_share_deviation=m['rp_dev'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(3,1,figsize=(11,8),sharex=True)
    d=pd.to_datetime(p['dates'])
    ax[0].plot(d,bench(p)[0]/1e6,label='VNINDEX',color='#7c8796',ls='--')
    for s,color in zip(['P1','P6','P6_VT','P1_COST','P2_COST','P6_COST'],['#425c99','#cc6635','#57a3c3','#8869ae','#d2a031','#00755d']):
        i=NAMES.index(s)
        for a,x in zip(ax,[b['nav'][:,i]/1e6,daily.xs(s,level=1).drawdown_pct,b['cash_pct'][:,i]]):
            a.plot(d,x,label=s,color=color,lw=2 if s=='P6_COST' else 1.2)
    ax[0].legend(ncol=4,fontsize=9)
    for a,label in zip(ax,['NAV (triệu VND)','Sụt giảm (%)','Tiền mặt (%)']):
        a.set_ylabel(label);a.grid(alpha=.2)
    fig.suptitle(folder.name+'  ·  10 bps / chiều  ·  Mô phỏng',weight='bold')
    fig.tight_layout()
    fig.savefig(folder/'risk.png',dpi=125)
    plt.close(fig)

def anchors(old,report,period,c):
    ref=old[(old.cohort==c)&(old.year==int(period))].set_index('strategy').loc[NAMES[:5]]
    got=report.set_index('strategy').loc[NAMES[:5]]
    for k,k2 in [('end_nav','end_nav'),('fee_vnd','fee_vnd'),('volatility_pct','vol_pct'),('drawdown_pct','max_dd_pct')]:
        np.testing.assert_allclose(ref[k],got[k2],rtol=2e-7,atol=.001 if k.endswith('vnd') or k=='end_nav' else 1e-6)

def run(work,output,inputs,draws=5000,fixture=None):
    data=load((work/'data.npz').read_bytes())
    out=work/'results'
    out.mkdir()
    coverage=audit(data,out)
    old=pd.read_csv(io.StringIO(data['e_anchor'].item()))
    reports=[];tests=[];checks=[];fixed={};diagnostics=[]
    def evaluate(p,c,period,constant,alt=False):
        print('F2–F3',c,period,'VNDIRECT' if alt else 'base',flush=True)
        plan=design(p)
        diagnostics.append(dict(cohort=c,period=period,source='VNDIRECT' if alt else 'base',
            fixed_equity=constant,max_mv_residual=plan['error'].max(),max_rp_deviation=plan['rp_dev'].max()))
        for name,settings in ({'vndirect':{}} if alt else SCENARIOS).items():
            main=name=='main'
            b=simulate(p,plan,constant,detail=main,**settings)
            df=stats(b,p,period,c,name)
            reports.append(df)
            if main:
                if period!='forward' and fixture is None:
                    anchors(old,df,period,c)
                    checks.append(c+'_'+period)
                save_daily(out/(c+'_'+period),p,b,plan)
                tests.append(compare(b['net'],period,c,draws))
        return float(np.minimum(1,TARGET/plan['risk'][:,0,3]).mean())
    for c in ('preperiod','study'):
        constant=.6
        for year in (2025,2026):
            p=panel(data,c,year)
            if fixture is not None:p=fixture(p)
            avg=evaluate(p,c,str(year),constant)
            evaluate(dict(p,bars=p['other']),c,str(year),constant,True)
            if year==2025:constant=fixed[c]=avg
    if fixture is None:assert len(checks)==4
    status='PENDING_126_SESSIONS'
    try:
        future=prepare(inputs,out,data['preperiod_2026_tickers'])
    except Exception as e:
        status='REJECTED_FORWARD_INPUT'
        (out/'forward_error.txt').write_text(type(e).__name__+' '+str(e))
        future=None
    if future is not None:
        evaluate(future,'preperiod','forward',fixed['preperiod'])
        status='SCORED_126_VERIFY_RECEIPTS'
    full=pd.concat(reports,ignore_index=True)
    assert not full.duplicated(['period','cohort','scenario','strategy']).any()
    assert len(full)==(4*(len(SCENARIOS)+1)+int(future is not None)*len(SCENARIOS))*(len(NAMES)+1)
    main=full[full.scenario=='main']
    tests=pd.concat(tests,ignore_index=True)
    tests['p_holm']=tests.groupby(['period','block']).p.transform(holm)
    tests['favorable']=(tests.p_holm<.05)&np.where(tests.metric=='volatility',tests.delta_pp<0,tests.delta_pp>0)
    diag=pd.DataFrame(diagnostics)
    assert np.isfinite(full[['end_nav','net_pct','vol_pct','max_dd_pct']]).all().all()
    for name,frame in [('comparison',main),('scenarios',full),('tests',tests),('optimization',diag)]:
        frame.to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
    # All conditions are diagnostics only. This cannot change production model routing.
    screen=[]
    for (period,c),frame in full.groupby(['period','cohort']):
        pivot=frame.pivot(index='scenario',columns='strategy',values='vol_pct')
        for s,base in PAIRS:
            pair=tests[(tests.period==period)&(tests.cohort==c)&(tests.block==10)&(tests.strategy==s)&(tests.baseline==base)]
            risk=pair[pair.metric=='volatility'].iloc[0]
            gain=pair[pair.metric=='return'].iloc[0]
            diff=pivot[s]-pivot[base]
            screen.append(dict(period=period,cohort=c,strategy=s,baseline=base,delta_vol_pp=risk.delta_pp,
                delta_return_pp=gain.delta_pp,vol_p_holm=risk.p_holm,return_p_holm=gain.p_holm,
                lower_vol_scenarios=int((diff<0).sum()),total=len(diff),
                passes=bool(risk.favorable and gain.delta_pp>=0 and (diff<0).all())))
    pd.DataFrame(screen).to_csv(out/'screen.csv',index=False)
    verdict=dict(history='EXPLORATORY_ONLY',live_deployment=False,forward=status,
        fixed_2026=fixed,reference_checks=checks,mv_convergence_warning=bool(diag.max_mv_residual.max()>1e-4),
        price_review_required=True)
    (out/'decision.json').write_text(json.dumps(verdict,indent=2))
    (out/'dashboard.json').write_text(json.dumps(dict(schema='vie-risk-1',decision=verdict,
          rows=json.loads(full.to_json(orient='records',double_precision=10))),allow_nan=False))
    config=dict(input_sha256=sha((work/'data.npz').read_bytes()),numpy=np.__version__,pandas=pd.__version__,
                strategies=NAMES,initial=CAPITAL,target=TARGET,settings=SCENARIOS,bootstrap=draws,seed=42,
                comparisons=PAIRS,price_anchor_rows=len(checks)*5,simulated=fixture is not None)
    (out/'protocol.json').write_text(json.dumps(config,indent=2))
    for name in FILES:(out/name).write_bytes((work/name).read_bytes())
    manifest={f.relative_to(out).as_posix():sha(f.read_bytes()) for f in sorted(out.rglob('*')) if f.is_file()}
    tmp=output.with_suffix('.tmp')
    with ZipFile(tmp,'w',ZIP_DEFLATED,compresslevel=2) as z:
        for name in manifest:z.write(out/name,name)
        z.writestr('checksums.json',json.dumps(manifest,indent=2))
    with ZipFile(tmp) as z:
        assert z.testzip() is None
        for n,h in manifest.items():assert sha(z.read(n))==h
    tmp.replace(output)
    print('F4',verdict,flush=True)

if __name__=='__main__':run(Path.cwd(),Path(sys.argv[1]),Path('/kaggle/input'))
