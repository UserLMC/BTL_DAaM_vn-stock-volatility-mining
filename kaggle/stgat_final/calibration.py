"""Compare frozen predictions and tune two temperatures per head using NLP Validation only."""
import numpy as np
import pandas as pd
from core import DATA,OUT,ASPECTS,LEVELS,NLP,START

def dist(z,t=1.):
    z=z.astype(float)/t
    e=np.exp(z-z.max(-1,keepdims=True))
    return e/e.sum(-1,keepdims=True)

def calibrate(z,indices,y):
    assert z.shape[1:]==(8,6) and np.isfinite(z).all()
    stats=[]
    values=[]
    for task,x,labels,valid in [
        ('presence',np.stack([np.zeros_like(z[:,:,0]),z[:,:,0]],-1),(y>0).astype(int),y>=0),
        ('sentiment',z[:,:,1:],y-1,y>0)]:
        xx=x[indices][valid]
        yy=labels[valid]
        assert len(yy)>0
        truth=np.eye(x.shape[-1])[yy]
        def metrics(t):
            p=dist(xx,t)
            return -np.log(p[np.arange(len(p)),yy].clip(1e-12)).mean(),((p-truth)**2).sum(-1).mean()
        t=min([1.,.5,.75,1.25,1.5,2.,2.5,3.,4.],key=lambda t:metrics(t)[0])
        before,b0=metrics(1.)
        after,b1=metrics(t)
        stats.append(dict(task=task,temperature=t,cells=len(yy),nll_raw=before,nll=after,brier_raw=b0,brier=b1))
        values.append(dist(x,t))
    p,q=values[0][:,:,1],values[1]
    return p[...,None]*q,stats

def signals(joint):
    v=np.arange(-2,3)/2
    assert np.isfinite(joint).all() and (joint>=0).all() and joint.sum(-1).max()<=1+1e-6
    return dict(p=joint.sum(-1),s=joint@v,i=joint@abs(v))

def run():
    rows=pd.read_parquet(DATA/'articles.parquet').set_index('id',verify_integrity=True)
    with np.load(OUT/'raw_0.npz') as a,np.load(OUT/'raw_1.npz') as b:
        assert set(a.files)==set(b.files)
        merged={k:np.concatenate([a[k],b[k]]) for k in a.files if not k.endswith('_threshold')}
        thresholds={k:float(a[k].item()) for k in a.files if k.endswith('_threshold')}
        assert all(b[k].item()==v for k,v in thresholds.items())
    ids=merged.pop('id')
    assert len(set(ids))==len(ids)==len(rows) and set(ids)==set(rows.index)
    rows=rows.loc[ids].copy()
    rows[['has_title','has_article','has_document']]=merged.pop('windows')
    assert rows.has_title.all() and (rows.calibration==(rows.day<START)).all()
    refs={}
    for view,n in [('title',121),('context',250)]:
        ref=pd.read_csv(DATA/'calibration'/f'{view}.csv',dtype=str,keep_default_na=False)
        assert len(ref)==ref.id.nunique()==n and rows.loc[ref.id].calibration.all()
        y=np.array([[LEVELS.index(v) if v!='Uncertain' else -1 for v in line] for line in ref[ASPECTS].values])
        refs[view]=(rows.index.get_indexer(ref.id),y)
    checks,stats,joints=[],[],{}
    for tag in ['C',*NLP]:
        if tag=='C':
            ref=pd.read_csv(DATA/'C/replay.csv',dtype=str,keep_default_na=False)
            saved={'id':ref.id.values,'title':np.array([[LEVELS.index(v) for v in line] for line in ref[ASPECTS].values])}
        else:
            with np.load(DATA/tag/'replay.npz') as f:saved={k:f[k] for k in f.files}
        loc=rows.index.get_indexer(saved['id'])
        assert min(loc)>=0 and len(loc)==(121 if tag=='C' else 1100)
        for view in (['title'] if tag=='C' else ['title','context']):
            key=tag+'_'+view
            z=merged[key]
            p=1/(1+np.exp(-z[loc,:,0].astype(float)))
            pred=(p>=thresholds[tag+'_threshold'])*(1+z[loc,:,1:].argmax(-1))
            match=(saved[view]==pred).mean()
            drift=np.abs(saved[view+'_presence']-p).mean() if tag!='C' else None
            checks.append(dict(name=key,articles=len(loc),exact=match,mean_absolute_drift=drift))
            joint,info=calibrate(z,*refs[view])
            stats.extend(dict(name=key,**s) for s in info)
            joints.setdefault(tag[0]+'_'+view,[]).append(joint)
    pd.DataFrame(checks).to_csv(OUT/'replay.csv',index=False)
    print(pd.DataFrame(checks).to_string(index=False))
    for row in checks:
        if row['exact']<.995 or (row['mean_absolute_drift'] or 0)>.002:
            raise ValueError('Sai lệch replay vượt ngưỡng FP16 '+str(row))
    pd.DataFrame(stats).to_csv(OUT/'calibration.csv',index=False)
    output,cols={},{}
    for key,arrays in joints.items():
        assert len(arrays)==(1 if key.startswith('C') else 3)
        joint=np.mean(arrays,axis=0)
        output[key]=joint.astype('float32')
        for kind,arr in signals(joint).items():
            for i in range(8):cols[f'{key}_{kind}{i}']=arr[:,i].astype('float32')
    np.savez_compressed(OUT/'joint.npz',id=ids,aspects=np.array(ASPECTS),levels=np.array(LEVELS[1:]),**output)
    frame=pd.concat([rows,pd.DataFrame(cols,index=rows.index)],axis=1).reset_index()
    frame[~frame.calibration].to_parquet(OUT/'signals.parquet',index=False)

if __name__=='__main__':run()
