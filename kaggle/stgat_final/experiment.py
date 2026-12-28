"""Expanding windows, then a separate refit after locking all validation choices."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from architecture import FullMultimodalSTGAT
from core import DATA,OUT
from features import events,rms
from features import WIDTH,NAMES,SEEDS,choose,boundaries,daily

def require_gpu():
    if not Path('/kaggle/input').is_dir() or not torch.cuda.is_available():
        raise RuntimeError('Kaggle CUDA required')

def market_data(cohort):
    def load(fname):return torch.load(DATA/cohort/fname,map_location='cpu',weights_only=True)
    market=load('market_tensors.pt')
    graph=load('graph_adj_tensors_v2.pt')
    for k in ['tickers','dates','sectors','icb_codes']:assert market[k]==graph[k]
    dates=np.asarray(market['dates'])
    cal=pd.Index(pd.read_csv(DATA/cohort/'trading_calendar.csv').trading_date)
    pos=cal.get_indexer(dates)
    assert (pos>0).all() and len(market['tickers'])==30
    source=cal[pos-1].to_numpy(dtype=str)
    first,folds=boundaries(dates,source)
    assert folds[-1][1]-first==201 and [b-a for a,b in folds]==[42,43,37]
    assert len(dates)-folds[-1][1]==212
    assert market['X_raw'].shape[:2]==market['observed'].shape==market['y'].shape==(len(dates),30)
    assert {'vol_lag1','vol_ma5','vol_ma22'}<=set(market['feature_names'])
    adj=graph['A_static'].float()
    assert (adj>=0).all() and torch.allclose(adj.sum(1),torch.ones(len(adj)),atol=1e-5)
    return market,adj,dates,source,first,folds,cal

def prepare(cohort):
    market,adj,dates,source,first,folds,cal=market_data(cohort)
    articles=pd.read_parquet(OUT/'signals.parquet')
    audit=events(articles[articles[cohort]],cal)
    audit[['id','ticker','day','modified','available','late','source_day','forecast_day','status',
           'has_article','has_document']].to_csv(OUT/cohort/'events.csv',index=False)
    used=audit[audit.status=='used']
    assert (dates[pd.Index(source).get_indexer(used.source_day)]==used.forecast_day).all()
    print(cohort,audit.status.value_counts().to_dict(),flush=True)
    matrix=daily(used,source,market['tickers'])
    assert (matrix[0]==0).all()
    assert len(used)=={'study':5349,'preperiod':5126}[cohort]
    return market,adj,dates,source,first,folds,matrix

def fit(block,first,end,stop,dest,locked=None):
    require_gpu()
    market,adj,dates,source,_,_,matrix=block
    train=slice(first,end)
    x=market['X_raw'][:stop].float().cuda()
    y=market['y'][:stop].float().cuda()
    observed=market['observed'][:stop].bool().cuda()
    adj=adj.cuda().expand(stop,-1,-1)
    scale=y[train][observed[train]].mean()
    assert scale>0 and torch.isfinite(y[observed]).all() and observed[first:stop].any(1).all() and torch.isfinite(x).all()
    har=x[:,:,[market['feature_names'].index(k) for k in ('vol_lag1','vol_ma5','vol_ma22')]]/scale
    scaler={}
    def norm(dim,key):
        mu=x[train].mean(dim=dim,keepdim=True)
        sd=x[train].std(dim=dim,unbiased=False,keepdim=True)
        sd=torch.where(sd<1e-6,1.,sd)
        scaler[key]=(mu.cpu(),sd.cpu())
        return (x-mu)/sd
    price=torch.cat([norm(0,'stock'),norm((0,1),'global')],-1)
    results=[]
    period=torch.arange(end,stop,device='cuda')
    for j,name in enumerate(NAMES):
        factor=rms(matrix[j],first,end)
        signal=torch.from_numpy(matrix[j,:stop]/factor).cuda()
        win=torch.cat([price,signal],-1).unfold(0,10,1).permute(0,1,3,2)
        for seed in SEEDS:
            torch.manual_seed(seed)
            model=FullMultimodalSTGAT(price.shape[-1],len(market['tickers'])).cuda()
            opt=torch.optim.Adam(model.parameters(),lr=.003,weight_decay=.0001)
            def forward(ix):return model(win[ix-9],adj[ix],har[ix])
            limit=40 if locked is None else int(locked[name])
            assert 1<=limit<=40
            for epoch in range(1,limit+1):
                model.train()
                for ix in (torch.randperm(end-first,device='cuda')+first).split(32):
                    opt.zero_grad(set_to_none=True)
                    valid=observed[ix]
                    target=y[ix][valid]/scale
                    output=forward(ix)[valid]
                    ratio=(target.clamp_min(1e-6/scale)/output.clamp_min(1e-6/scale)).square()
                    loss=(target-output).square().mean()+.04*(ratio-ratio.log()-1).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                    opt.step()
                if locked is not None and epoch!=limit:continue
                model.eval()
                with torch.no_grad():
                    pred=forward(period)*scale
                    ok=observed[period]
                    actual=y[period]
                    ratio=(actual[ok].double().clamp_min(1e-6)/pred[ok].double().clamp_min(1e-6)).square()
                    err=actual[ok].double()-pred[ok].double()
                    q,r,m=torch.stack([(ratio-ratio.log()-1).mean(),err.square().mean().sqrt(),err.abs().mean()]).tolist()
                    if not np.isfinite([q,r,m]).all():raise ValueError('Non-finite forecast')
                    results.append(dict(seed=seed,variant=name,epoch=epoch,qlike=q,rmse=r,mae=m))
            if locked is not None:
                stem=f'{name}_{seed}'
                torch.save(dict(state={k:v.cpu() for k,v in model.state_dict().items()},seed=seed,epoch=limit,
                    scale=scale.item(),scaler=scaler,tickers=market['tickers'],variant=name,price_dim=price.shape[-1],
                    news_dim=WIDTH,news_rms=torch.from_numpy(factor),feature_names=market['feature_names'],train_end=str(dates[end-1]),seq_len=10),
                    dest/(stem+'.pt'))
                frame=pd.MultiIndex.from_product([dates[end:stop],market['tickers']],names=['date','ticker']).to_frame(index=False)
                frame=frame.assign(actual=actual.cpu().numpy().ravel(),forecast=pred.cpu().numpy().ravel())
                frame[ok.cpu().numpy().ravel()].to_parquet(dest/(stem+'.parquet'),index=False)
        print(dest.name,dates[end],name,limit,'epochs',flush=True)
    return pd.DataFrame(results)

def run(cohort,phase):
    require_gpu()
    assert torch.cuda.device_count()==1
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    dest=OUT/cohort
    dest.mkdir(exist_ok=True)
    if phase=='check':
        market,adj,dates,source,first,folds,cal=market_data(cohort)
        width=2*market['X_raw'].shape[-1]
        with torch.no_grad():
            model=FullMultimodalSTGAT(width,30).cuda().eval()
            x=torch.zeros(2,30,10,width+WIDTH,device='cuda')
            y=model(x,adj.cuda().expand(2,-1,-1),torch.zeros(2,30,3,device='cuda'))
            assert y.shape==(2,30) and torch.isfinite(y).all()
        print(cohort,'GPU OK',dates[first],dates[folds[-1][1]])
        return
    block=prepare(cohort)
    market,_,dates,source,first,folds,matrix=block
    test=folds[-1][1]
    if phase=='cv':
        np.savez_compressed(dest/'daily.npz',data=matrix,dates=dates,source=source,
                            tickers=np.array(market['tickers']),variants=np.array(NAMES))
        history=[]
        scales={}
        for fold,(end,stop) in enumerate(folds):
            print(cohort,fold,'train',dates[first],dates[end-1],'val',dates[end],dates[stop-1],flush=True)
            path=dest/f'fold_{fold}.csv'
            scales[f'fold_{fold}']=np.stack([rms(x,first,end) for x in matrix])
            if path.exists():
                result=pd.read_csv(path)
            else:
                result=fit(block,first,end,stop,dest)
                result.to_csv(path.with_suffix('.tmp'),index=False)
                path.with_suffix('.tmp').replace(path)
            history.append(result.assign(fold=fold,train_start=dates[first],train_end=dates[end-1],
                                        val_start=dates[end],val_end=dates[stop-1]))
        np.savez(dest/'train_rms.npz',variants=np.array(NAMES),**scales)
        hist=pd.concat(history,ignore_index=True)
        hist.to_csv(dest/'validation_history.csv',index=False)
        choice=choose(pd.read_csv(dest/'validation_history.csv'))
        choice.to_csv(dest/'validation_ranking.csv',index=False)
        print(choice.to_string(index=False))
    elif phase=='test':
        decision=json.loads((OUT/'locked.json').read_text())[cohort]
        assert hashlib.sha256((dest/'validation_ranking.csv').read_bytes()).hexdigest()==decision['digest']
        assert np.array_equal(np.load(dest/'daily.npz')['data'],matrix)
        results=fit(block,first,test,len(dates),dest,decision['epochs'])
        results.to_csv(dest/'test_by_seed.csv',index=False)
    else:raise ValueError(phase)
if __name__=='__main__':run(*sys.argv[1:])
