"""Offline study. No checkpoint or model execution."""
import hashlib,io,json,sys
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import pandas as pd
from prices import load,history,cap_weights
from design import plan,forecast,CANDIDATE,TARGET
from execute import simulate,SCENARIOS,FORWARD
from metrics import stats,paired,attribution,bridge,holm,PAIRS,QPAIRS,MARGIN
from report import daily,conclude
from forward import prepare
FILES=['engine.py','prices.py','design.py','execute.py','metrics.py','forward.py','report.py','run.py','README.md']
def sha(buf):return hashlib.sha256(buf).hexdigest()

def check_f(d,p,table,c,y):
    old=pd.read_csv(io.StringIO(d['anchors'].item()))
    old=old[(old.cohort==c)&(old.period==int(y))].set_index('strategy')
    a=table.set_index('strategy')
    checked=[]
    for s in ['P0','P1','P2','P4','P6','P6_FIXED','P6_VT','VNINDEX']:
        new='P6_FVT' if s=='P6_VT' else s
        for k in ['end_nav','net_pct','vol_pct','max_dd_pct','fee_vnd']:
            if s=='VNINDEX' and k=='fee_vnd':continue
            diff=a.at[new,k]-old.at[s,k]
            assert abs(diff)<(.05 if k in ('fee_vnd','end_nav') else 1e-6),(c,y,s,k,diff)
            checked.append(dict(strategy=s,metric=k,difference=diff))
    # Buy and hold independently valued with one entry fee.
    px=p['bars'][23:]
    assert np.isfinite(px[0,:,0]).all()
    last=pd.DataFrame(px[:,:,3]).ffill().to_numpy()[-1]
    ref=100*((last/px[0,:,0]).mean()/1.001-1)
    assert abs(a.net_pct.BUY_HOLD-ref)<1e-7
    checked.append(dict(strategy='BUY_HOLD',metric='net_pct',difference=a.net_pct.BUY_HOLD-ref))
    return pd.DataFrame(checked)

def run(work,output,inputs,draws=5000,fixture=None):
    raw=(work/'data.npz').read_bytes()
    data=load(raw)
    out=work/'results'
    out.mkdir()
    try:
        cap=cap_weights(inputs,out,data)
        capstatus='LAGGED_USER_SNAPSHOTS' if cap is not None else 'UNAVAILABLE_NO_HISTORICAL_CAP'
    except Exception as e:
        cap=None
        capstatus='REJECTED_CAP_INPUT'
        (out/'cap_error.txt').write_text(repr(e))
    fixed=json.loads(data['fixed'].item())
    frames={k:[] for k in ['scenarios','tests','forecast','attribution','bridge','checks','calibration']}
    def evaluate(p,c,y,ratio):
        print('G1–G3',c,y,len(p['dates']),flush=True)
        def add(key,frame,**tags):frames[key].append(frame.assign(period=y,cohort=c,**tags))
        q,loss=forecast(p)
        add('forecast',q)
        if y=='2026' and fixture is None:
            old=pd.read_csv(io.StringIO(data['d5'].item()))
            ref=old[old.cohort==c].set_index('variant').loc[['M0','M1','U-P','Gate-M1','Gate-U-P'],'qlike']
            diff=q[q.subset=='all'].qlike.to_numpy()-ref.to_numpy()
            assert abs(diff).max()<1e-7,diff
            add('checks',pd.DataFrame(dict(strategy=ref.index,metric='qlike',difference=diff)))
        m=plan(p)
        path=out/(c+'_'+y)
        for name in (FORWARD if y=='forward' else SCENARIOS):
            cfg=SCENARIOS[name]
            panel=dict(p,bars=p['other']) if name=='vndirect' else p
            alt=plan(panel) if name=='vndirect' else m
            names,b,budget=simulate(panel,alt,ratio,detail=name=='main',**cfg)
            table,net=stats(panel,names,b,cfg)
            add('scenarios',table,scenario=name)
            add('attribution',attribution(table),scenario=name)
            if name=='main':
                main=table
                if y!='forward' and fixture is None:add('checks',check_f(data,p,main,c,y))
                daily(path,p,names,b,m,budget,net,loss)
                add('tests',paired(net,loss,draws))
                add('calibration',pd.DataFrame(dict(date=p['dates'],old=m['old'][:,5],ewma=m['ew'][:,5],
                    scale=m['scale'][:,5],downside=m['stress'],guard=m['guard'],new=m['risk'][:,5],
                    budget=budget[:,5],realized=m['realized'][:,5])))
            if name=='free':add('bridge',pd.DataFrame([bridge(main,table)]))
            if name in ('settled','lots100','lots1000'):
                net.to_csv(path/(name+'_returns.csv'),index_label='date')
    for c in ('preperiod','study'):
        for y in (2025,2026):
            p=history(data,c,y)
            if cap is not None:p['cap']=cap.loc[p['full'][22:-1],p['tickers']].to_numpy(float)
            if fixture is not None:p=fixture(p)
            evaluate(p,c,str(y),.6 if y==2025 else fixed[c])
    status='PENDING_126_SESSIONS'
    try:future=prepare(inputs,out,data['preperiod_2026_tickers'])
    except Exception as e:
        future=None
        status='REJECTED_FORWARD_INPUT'
        (out/'forward_error.txt').write_text(repr(e))
    if future is not None:
        future['icb']=data['preperiod_icb']
        evaluate(future,'preperiod','forward',fixed['preperiod'])
        status='SCORED_126_VERIFY_RECEIPTS'
    tables={k:pd.concat(v,ignore_index=True) for k,v in frames.items() if v}
    if fixture is None:
        assert len(tables['checks'])==170
        assert len(tables['scenarios'])==4*len(SCENARIOS)*(43+int(cap is not None))+int(future is not None)*len(FORWARD)*43
    full=tables['scenarios']
    tests=tables['tests']
    tests['p_holm']=tests.groupby(['period','block']).p.transform(holm)
    assert np.isfinite(tests[['p','p_holm','delta','lo95','hi95']]).all().all()
    assert np.isfinite(full[['end_nav','net_pct','vol_pct','max_dd_pct','rolling_mae_pp']]).all().all()
    assert not full.duplicated(['period','cohort','strategy','scenario']).any()
    tables['comparison']=full[full.scenario=='main']
    tables['F_anchors']=pd.read_csv(io.StringIO(data['anchors'].item()))
    for name,df in tables.items():df.to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
    conclude(out,full,tables['forecast'],tests,status,capstatus,fixture is not None)
    config=dict(input_sha256=sha(raw),f_input=data['f_sha'].item(),f_comparison=data['results_sha'].item(),
        numpy=np.__version__,pandas=pd.__version__,scenarios=SCENARIOS,forward_scenarios=FORWARD,
        fixed_2026=fixed,target=TARGET,seed=42,bootstrap=draws,main_block=10,margin_pp=MARGIN,
        comparisons=PAIRS,forecast_pairs=QPAIRS,candidate=CANDIDATE,simulated=fixture is not None,
        sources={k:json.loads(data[k].item()) for k in ['references','sources','index_sources']})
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
    print('G4',status,capstatus,output,flush=True)

if __name__=='__main__':run(Path.cwd(),Path(sys.argv[1]),Path('/kaggle/input'))
