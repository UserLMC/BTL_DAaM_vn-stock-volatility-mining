"""Run independent portfolios. No selection across cost scenarios or test periods."""
import hashlib,json,sys
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import pandas as pd
from engine import (STRATEGIES,LABELS,COHORTS,YEARS,CAPITAL,CAP,FLOOR,FEES,BASIS,ANNUAL,
                    read_panel,fixed_factor,signals,simulate)
from evaluation import metrics,drawdown,paired,corrections,break_even,decisions

SCENARIOS=[(f,b,d,None) for f in ['daily','weekly'] for b in FEES for d in (0,1)]+[('daily',BASIS,0,.01)]

def inspect_inputs(data):
    info=[]
    for c in COHORTS:
        old=read_panel(data,c,2025)
        prior=fixed_factor(old['pred'],old['count'])
        assert abs(prior-{'preperiod':1.018121349,'study':1.008940456}[c])<1e-8
        for y in YEARS:
            a=read_panel(data,c,y)
            d=a['dates']
            assert np.array_equal(a['tickers'],old['tickers']) and len(set(a['tickers']))==30
            assert (d[1:]>d[:-1]).all() and all(s.startswith(str(y)) for s in d)
            assert len(d)==(212 if y==2025 else 233)
            assert a['bars'].shape==(len(d)+23,30,5) and a['pred'].shape==(3,len(d),30)
            assert a['count'].shape==(len(d),30) and (a['count']>=0).all()
            bars=a['bars'][23:]
            miss=np.isnan(bars[:,:,0])
            assert (np.isfinite(bars).all(2)|np.isnan(bars).all(2)).all()
            assert (bars[~miss]>0).all()
            assert miss.sum()==(0 if y==2025 else {'preperiod':7,'study':4}[c])
            sig=signals(a,y,prior)
            assert np.allclose(sig['target'][:,0],1/30)
            prev=np.vstack([sig['prev'],pd.DataFrame(bars[:,:,3]).ffill().values[:-1]])
            info.append(dict(cohort=c,year=y,start=d[0],end=d[-1],sessions=len(d),tickers=30,
                             missing=int(miss.sum()),fresh=int((a['count']>0).sum()),
                             overnight_gap_above_10pct=int((abs(bars[:,:,0]/prev-1)>.1+1e-12).sum()),
                             p7_2026_factor=prior if y==2026 else np.nan))
    return pd.DataFrame(info)

def details(dest,panel,sig,book):
    dest.mkdir(parents=True,exist_ok=True)
    dates=panel['dates']
    keys=pd.MultiIndex.from_product([dates,STRATEGIES],names=['date','strategy']).to_frame(index=False)
    for k,v in book.items():
        if v.ndim==2:keys[k]=v.ravel()
    keys['drawdown']=drawdown(book['nav']).ravel()
    keys.to_csv(dest/'daily.csv',index=False,float_format='%.12g')
    np.savez_compressed(dest/'positions.npz',dates=dates,tickers=panel['tickers'],strategies=np.array(STRATEGIES),
        open_weights=book['weights'],target=sig['target'],trades_vnd=book['trades'],adv20=sig['adv'],
        fixed_factor=sig['factor'],events=panel['count'],available=np.isfinite(panel['bars'][23:,:,0]))
    prices=panel['bars'][23:]
    prev=np.vstack([sig['prev'],pd.DataFrame(prices[:,:,3]).ffill().values[:-1]])
    gap=prices[:,:,0]/prev-1
    large=np.abs(gap)>.1+1e-12
    flag=np.isnan(gap)|large|(prices[:,:,1]==prices[:,:,2])
    day,stock=np.where(flag)
    pd.DataFrame(dict(date=dates[day],ticker=panel['tickers'][stock],open=prices[day,stock,0],
        previous_mark=prev[day,stock],gap_pct=gap[day,stock]*100,large_gap=large[day,stock],missing=np.isnan(prices[day,stock,0]),
        flat=prices[day,stock,1]==prices[day,stock,2])).to_csv(dest/'price_flags.csv',index=False)
    # Reconcile P&L from pre-open holdings, fills and intraday moves before reporting flagged rows.
    move=np.nan_to_num(prices[:,:,3]/prices[:,:,0]-1,nan=0.)
    held=book['weights']*(book['nav']/(1+book['intraday']))[:,:,None]
    before=np.zeros_like(held)
    before[1:]=held[:-1]*(1+move[:-1,None,:])
    overnight=before*np.nan_to_num(gap,nan=0.)[:,None,:]
    intra=held*move[:,None,:]
    fees=np.abs(book['trades'])*BASIS/10000.
    pnl=overnight+intra-fees
    changes=np.diff(book['nav'],axis=0,prepend=np.full((1,len(STRATEGIES)),CAPITAL))
    np.testing.assert_allclose(pnl.sum(2),changes,rtol=1e-10,atol=1e-4)
    i,j,k=np.where(np.broadcast_to(flag[:,None,:],held.shape))
    pd.DataFrame(dict(date=dates[i],ticker=panel['tickers'][k],strategy=np.array(STRATEGIES)[j],
        previous_vnd=before[i,j,k],trade_vnd=book['trades'][i,j,k],after_trade_vnd=held[i,j,k],
        overnight_vnd=overnight[i,j,k],intraday_vnd=intra[i,j,k],fee_vnd=fees[i,j,k],
        net_pnl_vnd=pnl[i,j,k])).to_csv(dest/'flagged_pnl.csv',index=False,float_format='%.12g')
    by_month=keys.assign(month=keys.date.str[:7]).groupby(['month','strategy'],as_index=False).agg(
        net_pct=('net',lambda x:100*((1+x).prod()-1)),gross_pct=('gross',lambda x:100*((1+x).prod()-1)),
        costs=('fee','sum'),turnover=('turnover','sum'))
    by_month.to_csv(dest/'monthly.csv',index=False)
    plot(dest,dates,book)

def plot(dest,dates,book):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(3,1,figsize=(12,9),sharex=True,gridspec_kw={'height_ratios':[2,1,1]})
    ax,bx,cx=axs
    palette=['#888e9b','#a67538','#314967','#b45976','#8458bb','#de8720','#007764','#2585c5']
    days=pd.to_datetime(dates)
    dd=drawdown(book['nav'])
    for i,(name,color) in enumerate(zip(LABELS,palette)):
        style=dict(color=color,lw=2.3 if i==6 else 1.15,zorder=10 if i==6 else 2)
        ax.plot(days,book['nav'][:,i]/1e6,label=STRATEGIES[i]+' · '+name,**style)
        bx.plot(days,dd[:,i]*100,**style)
    for i in [2,5,7]:
        cx.plot(days,(book['nav'][:,6]/book['nav'][:,i]-1)*100,color=palette[i],label='P6 / '+STRATEGIES[i]+' − 1')
    cx.axhline(0,color='#999999',lw=.8)
    cx.legend(ncol=3,fontsize=9)
    for axis,label in zip(axs,['NAV sau phí (triệu VND)','Sụt giảm (%)','Chênh NAV (%)']):
        axis.set_ylabel(label)
        axis.grid(alpha=.19)
        axis.spines[['top','right']].set_visible(False)
    ax.legend(ncol=4,fontsize=9,loc='lower left',bbox_to_anchor=(0,1.02))
    fig.suptitle(dest.name+'  •  Hằng ngày, 10 bps mỗi chiều',fontweight='bold')
    fig.tight_layout(rect=[0,0,1,.96])
    fig.savefig(dest/'nav.png',dpi=145)
    plt.close(fig)

def run_panel(folder,c,year,panel,prior,draws=5000):
    sig=signals(panel,year,prior)
    all_metrics=[]; tests=[]
    for f,b,d,limit in SCENARIOS:
        main=(f,b,d,limit)==('daily',BASIS,0,None)
        book=simulate(panel,sig,f,b,d,limit,main)
        met=metrics(book).assign(cohort=c,year=year,frequency=f,bps=b,delay=d,
            liquidity='unlimited' if limit is None else '1pct_ADV20')
        all_metrics.append(met)
        if main:
            details(folder/f'{c}_{year}',panel,sig,book)
            for block in [5,10,20]:
                tests.append(paired(book['net'],c,year,block,draws=draws))
    return pd.concat(all_metrics,ignore_index=True),pd.concat(tests,ignore_index=True)

def summarize(out,tables,stats):
    summary=pd.concat(tables,ignore_index=True)
    tests=corrections(pd.concat(stats,ignore_index=True))
    assert not summary.duplicated(['cohort','year','strategy','frequency','bps','delay','liquidity']).any()
    assert len(summary)==len(SCENARIOS)*4*8 and len(tests)==36
    screen=decisions(summary,tests)
    basic=summary[(summary.frequency=='daily')&(summary.bps==BASIS)&(summary.delay==0)&(summary.liquidity=='unlimited')].copy()
    assert len(basic)==32 and len(screen)==6
    assert np.isfinite(summary[['net_return_pct','volatility_pct','drawdown_pct','fee_vnd']]).all().all()
    assert (summary.fee_vnd>=0).all() and (summary[summary.bps==0].fee_vnd==0).all()
    basecols=['year','cohort','strategy','name','net_return_pct','volatility_pct','sharpe','drawdown_pct','turnover_daily_pct']
    for name,df in [('comparison',basic),('all_scenarios',summary),('paired',tests[tests.family=='primary_2026']),
                    ('all_tests',tests),('screen',screen),('break_even',break_even(summary))]:
        df.to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
    primary=screen[screen.cohort=='preperiod']
    verdict='CANDIDATE_FOR_FORWARD_TEST' if primary.passes_screen.all() else 'RETAIN_CONTROLS'
    (out/'decision.json').write_text(json.dumps(dict(verdict=verdict,primary='preperiod',year=2026,
        passed=int(primary.passes_screen.sum()),comparisons=3,live_deployment=False),indent=2))
    print(basic[basecols].round(5).to_string(index=False))
    print(screen.round(6).to_string(index=False))
    print('E4',verdict,flush=True)

def finish(work,out,target):
    for name in ['engine.py','evaluation.py','workflow.py','README.md']:
        dest=out/name if name.endswith('.md') else out/'code'/name
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes((work/name).read_bytes())
    digests={p.relative_to(out).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob('*'))
             if p.is_file() and p.name!='checksums.json'}
    with ZipFile(target.with_suffix('.tmp'),'w',ZIP_DEFLATED,compresslevel=2) as z:
        for name in digests:z.write(out/name,name)
        z.writestr('checksums.json',json.dumps(digests,indent=2))
    with ZipFile(target.with_suffix('.tmp')) as z:
        assert z.testzip() is None
        for name,h in digests.items():assert hashlib.sha256(z.read(name)).hexdigest()==h
        assert len(z.read('comparison.csv').splitlines())==33 and len(z.read('paired.csv').splitlines())==7
        assert sum(k.endswith('positions.npz') for k in digests)==4
    target.with_suffix('.tmp').replace(target)

def main(work):
    out=work/'results'
    out.mkdir(exist_ok=True)
    pd.DataFrame(columns=['session','cohort','ticker','source_version','published_at_utc','received_at_utc',
        'forecast_at_utc','open_at_utc','forecast_sha256','fresh_count','M0','M1','U-P','Gate-M1','Gate-U-P',
        'corporate_action_checked','tradable','execution_price','filled_units','cost_vnd']).to_csv(
            out/'forward_log_template.csv',index=False)
    with np.load(work/'panels.npz',allow_pickle=False) as data:
        coverage=inspect_inputs(data)
        coverage.to_csv(out/'coverage.csv',index=False)
        print(coverage.to_string(index=False))
        protocol=dict(amount=CAPITAL,cap=CAP,vol_floor=FLOOR,bps=FEES,primary_fee=BASIS,annualization=ANNUAL,
            scenarios=SCENARIOS,sources=json.loads(data['sources'].item()),numpy=np.__version__,pandas=pd.__version__,
            input_sha256=hashlib.sha256((work/'panels.npz').read_bytes()).hexdigest(),
            primary='preperiod, 2026, daily, no delay, 10 bps each way; annualized net volatility',
            controls=['P2','P5','P7'],adjustment='Holm over 6 contrasts in 2026; 5000 circular blocks of length 10, seed 42')
        (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
        tables=[]; tests=[]
        for c in COHORTS:
            old=read_panel(data,c,2025)
            prior=fixed_factor(old['pred'],old['count'])
            for year in YEARS:
                print('E2–E3',c,year,'·',len(SCENARIOS),'scenarios × 8 strategies',flush=True)
                s,t=run_panel(out,c,year,read_panel(data,c,year),prior)
                tables.append(s);tests.append(t)
    summarize(out,tables,tests)
    finish(work,out,Path('/kaggle/working/VieVolatility-Portfolio-Results.zip'))

if __name__=='__main__':main(Path(__file__).resolve().parent)
