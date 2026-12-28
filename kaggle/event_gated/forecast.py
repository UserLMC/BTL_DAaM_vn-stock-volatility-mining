"""D4. Frozen ST-GAT ensemble. Run once per cohort on a dedicated GPU."""
import sys,json
import numpy as np
import pandas as pd
import torch
from architecture import FullMultimodalSTGAT
from core import DATA,OUT,COHORTS,Path
from panel import market,daily,combine,FEATURES,BASELINES

def gpu():
    if not Path('/kaggle/input').is_dir() or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Cần một GPU Kaggle riêng cho mỗi tiến trình')

def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)

@torch.no_grad()
def apply_checkpoint(ck,x,adj,news):
    gpu()
    assert x.shape==(len(news),30,5) and news.shape[1:]==(30,58)
    assert ck['feature_names']==FEATURES and ck['seq_len']==10 and ck['price_dim']==10 and ck['news_dim']==58
    model=FullMultimodalSTGAT(10,30)
    model.load_state_dict(ck['state'],strict=True)
    model.cuda().eval().requires_grad_(False)
    scale=ck['scale']
    assert scale>0 and (ck['news_rms']>0).all()
    price=[]
    for name in ['stock','global']:
        mu,sd=ck['scaler'][name]
        assert (sd>0).all()
        price.append((x-mu.cuda())/sd.cuda())
    # Match the original float32 normalization order.
    feat=torch.from_numpy(news/ck['news_rms'].numpy()).cuda()
    win=torch.cat([*price,feat],-1).unfold(0,10,1).permute(0,1,3,2).contiguous()
    result=model(win,adj.expand(len(win),-1,-1),x[9:,:,:3]/scale)*scale
    assert torch.isfinite(result).all() and (result>0).all()
    return result.cpu().numpy()

def run(cohort,mode):
    gpu()
    assert cohort in COHORTS and mode in ['replay','predict']
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    folder=DATA/cohort
    dest=OUT/cohort
    dest.mkdir(exist_ok=True)
    plan=json.loads((DATA/'protocol.json').read_text())
    decision=json.loads((DATA/'locked.json').read_text())[cohort]
    graph=load(folder/'graph_adj_tensors_v2.pt')
    adj=graph['A_static'].float().cuda()
    assert adj.shape==(30,30) and (adj>=0).all() and torch.allclose(adj.sum(1),torch.ones(30,device='cuda'),atol=1e-5)
    tickers=graph['tickers']
    with np.load(folder/'replay.npz') as r:
        assert r['tickers'].tolist()==tickers
        if mode=='replay':
            prior=load(folder/'market_tensors.pt')
            assert prior['tickers']==tickers and prior['feature_names']==FEATURES
            assert np.array_equal(prior['dates'][-212:],r['dates'])
            x=prior['X_raw'][-221:].float().cuda()
            news=r['daily']
            reference=r['reference']
            counts=np.rint(np.expm1(news[1,9:,:,0])).astype(int)
    if mode=='predict':
        assert (dest/'replay.csv').is_file()
        calendar=json.loads((DATA/'calendar.json').read_text())
        dates=[d for d in calendar if plan['news_start']<=d<=plan['snapshot_end']]
        assert len(dates)>plan['warmup_sessions']==10
        bars=pd.read_parquet(DATA/'bars.parquet')
        features,y,observed=market(bars,calendar,tickers)
        start=calendar.index(dates[0])
        # Shift one further row for the news lag. First target is session 11.
        x=torch.from_numpy(features[start+1:]).cuda()
        assert torch.isfinite(x).all()
        events=pd.read_parquet(OUT/'event_probabilities.parquet')
        news,counts=daily(events,dates[1:],tickers)
        counts=counts[9:]
        dates=dates[10:]
        assert dates==calendar[-len(dates):]
    pred=[]; audit=[]
    for j,v in enumerate(BASELINES):
        one=[]
        for i,seed in enumerate(plan['seeds']):
            ck=load(folder/f'{v}_{seed}.pt')
            assert ck['tickers']==tickers and ck['train_end']=='2025-02-28'
            assert (ck['variant'],ck['seed'],ck['epoch'])==(v,seed,decision['epochs'][v])
            forecast=apply_checkpoint(ck,x,adj,news[j])
            if mode=='replay':
                diff=np.abs(forecast-reference[j,i])
                audit.append(dict(variant=v,seed=seed,n=diff.size,max_error=diff.max(),mae=diff.mean()))
                np.testing.assert_allclose(forecast,reference[j,i],rtol=2e-4,atol=2e-6)
            one.append(forecast)
        pred.append(one)
        print(cohort,mode,v,'5/5',flush=True)
    pred=np.asarray(pred)
    fused=combine(pred,counts)
    if mode=='replay':
        pd.DataFrame(audit).to_csv(dest/'replay.csv',index=False)
        np.testing.assert_allclose(fused,combine(reference,counts),rtol=2e-4,atol=2e-6)
        return
    idx=pd.MultiIndex.from_product([dates,tickers],names=['date','ticker'])
    d=idx.to_frame(index=False)
    d['observed']=observed[-len(dates):].ravel()
    d['actual']=np.where(d.observed,y[-len(dates):].ravel(),np.nan)
    d['new_events']=counts.ravel()
    d['news_session']=np.repeat(calendar[-len(dates)-1:-1],30)
    for name,arr in zip(plan['variants'],fused):d[name]=arr.ravel()
    d.to_parquet(dest/'predictions.parquet',index=False)
    np.savez_compressed(dest/'members.npz',pred=pred,seeds=np.array(plan['seeds']),dates=np.array(dates),
                        tickers=np.asarray(tickers),variants=np.array(BASELINES),counts=counts)

if __name__=='__main__':run(*sys.argv[1:])
