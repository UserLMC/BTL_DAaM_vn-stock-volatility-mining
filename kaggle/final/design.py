"""Common weights, model-free budget and lag-only volatility calibration."""
import numpy as np
import pandas as pd
from engine import capped,lagged,CAP,FLOOR

BASE=['P'+str(j) for j in range(1,7)]
TARGET=.15
CANDIDATE='P6_COST'

def predictions(p):
    m0,m1,u=p['pred']
    event=p['count']>0
    return np.stack([m0,m1,u,np.where(event,m1,m0),np.where(event,u,m0)],1)

def forecast(p):
    o,h,l,c,_=p['bars'][23:].transpose(2,0,1)
    y=np.sqrt(np.maximum(0,.5*np.log(h/l)**2-(2*np.log(2)-1)*np.log(c/o)**2)).astype('f4').astype(float)
    pred=predictions(p)
    ratio=(np.maximum(y[:,None],1e-6)/np.maximum(pred,1e-6))**2
    loss=ratio-1-np.log(ratio)
    assert np.isfinite(y).any(1).all()
    rows=[]
    for label,idx in [('all',np.isfinite(y)),('fresh',np.isfinite(y)&(p['count']>0)),
                      ('quiet',np.isfinite(y)&(p['count']==0))]:
        if not idx.any():continue
        for i,s in enumerate(BASE[1:]):
            e=(pred[:,i]-y)[idx]
            rows.append(dict(strategy=s,subset=label,observations=idx.sum(),qlike=loss[:,i][idx].mean(),
                             rmse=np.sqrt(np.mean(e**2)),mae=np.mean(abs(e))))
    return pd.DataFrame(rows),np.nanmean(loss,2)

def correlation(r,w):
    centered=r-np.einsum('tnj,n->tj',r,w)[:,None,:]
    u=centered*np.sqrt(w)[None,:,None]
    u/=np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1e-12)
    corr=.75*(u.transpose(0,2,1)@u)
    idx=np.arange(30)
    corr[:,idx,idx]=1
    return corr

def plan(p):
    bars=p['bars']
    hv,adv,prev=lagged(bars)
    n=len(hv)
    sig=np.maximum(np.concatenate([hv[:,None,:],predictions(p)],axis=1),FLOOR)
    raw=np.concatenate([np.ones((n,1,30)),sig**-2],axis=1)
    ones=np.ones(n*7)
    w=capped(raw.reshape(-1,30),np.ones(30,bool),ones,ones).reshape(n,7,30)
    close=pd.DataFrame(bars[:,:,3]).ffill().to_numpy()
    prices=np.where(np.isfinite(bars[1:,:,0]),bars[1:,:,0],close[:-1])
    g=np.log(prices/close[:-1])
    logret=np.diff(np.log(close),axis=0)
    win=np.arange(n)[:,None]+np.arange(22)
    r=logret[win]
    decay=.94**np.arange(21,-1,-1)
    decay/=decay.sum()
    def risk(weights):
        std=sig.copy()
        gap2=np.einsum('tij,i->tj',g[win]**2,weights)
        std[:,1:]=np.sqrt(std[:,1:]**2+gap2[:,None,:])
        u=std*w[:,1:]
        return np.sqrt(np.einsum('tki,tij,tkj->tk',u,correlation(r,weights),u)*252)
    old=risk(np.ones(22)/22)
    ew=risk(decay)
    # Update only after a realized close. Calibration uses previous sleeve returns.
    realized=np.einsum('tki,ti->tk',w[:,1:],logret[22:])
    num=pd.DataFrame(252*realized**2).rolling(42,min_periods=15).mean().shift(1)
    den=pd.DataFrame(ew**2).rolling(42,min_periods=15).mean().shift(1)
    scale=np.sqrt(num/den).clip(.75,1.5).fillna(1.).to_numpy()
    basket=np.mean(np.expm1(logret),axis=1)
    recent=basket[win]
    variance=recent**2@decay
    downside=(recent.clip(max=0)**2@decay)/np.maximum(1e-16,variance)
    stress=1+.25*np.maximum(0,2*downside-1)
    wealth=np.r_[1.,np.cumprod(1+basket)][22:-1]
    dd=1-wealth/np.maximum.accumulate(wealth)
    guard=np.clip(1-2*(dd-.08),.65,1)
    risk_new=ew*scale*stress[:,None]
    assert np.isfinite(risk_new).all() and (risk_new>0).all()
    return dict(raw=raw,w=w,adv=adv,prev=prev,old=old,ew=ew,scale=scale,stress=stress,guard=guard,
                risk=risk_new,realized=realized)

def targets(p,m,fixed,target=TARGET):
    w=m['w']
    b=np.minimum(1,target/m['risk'])*m['guard'][:,None]
    smooth=b.copy()
    for t in range(1,len(b)):
        last=smooth[t-1]
        smooth[t]=last+np.where(b[t]<last,.5,.15)*(b[t]-last)
    a={s:w[:,i] for i,s in enumerate(['P0']+BASE)}
    a['BUY_HOLD']=w[:,0]
    labels,ids,counts=np.unique(p['icb'],return_inverse=True,return_counts=True)
    a['SECTOR']=np.broadcast_to(1/(len(labels)*counts[ids.ravel()]),w[:,0].shape)
    if 'cap' in p:a['CAP_WEIGHT']=p['cap']/p['cap'].sum(1,keepdims=True)
    a['CASH']=np.zeros_like(w[:,0])
    for j,s in enumerate(BASE):
        a[s+'_FIXED']=a[s]*fixed
        a[s+'_SHARED']=a[s]*smooth[:,0,None]
        a[s+'_FVT']=a[s]*np.minimum(1,target/m['old'][:,j,None])
        a[s+'_VT']=a[s]*smooth[:,j,None]
        a[s+'_COST']=a[s+'_VT']
    a['P6_B5_COST']=a['P6']*smooth[:,4,None]
    a['P5_B6_COST']=a['P5']*smooth[:,5,None]
    weights=np.stack(list(a.values()),1)
    assert np.isfinite(weights).all() and weights.min()>=0 and weights.sum(2).max()<=1+1e-10
    for j,name in enumerate(a):
        if name!='CAP_WEIGHT':assert weights[:,j].max()<=CAP+1e-10
    return list(a),weights,smooth
