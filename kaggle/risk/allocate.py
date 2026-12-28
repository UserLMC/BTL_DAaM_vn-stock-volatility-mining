"""Lagged covariance, long-only allocations and continuous cash budgets."""
import numpy as np
import pandas as pd
from engine import CAP, FLOOR, CAPITAL, capped, lagged, schedule, orders

BASE=['P1','P2','P4','P6']
METHODS=['VT','MV','RP','COST']
NAMES=['P0',*BASE]+[s+'_'+k for k in METHODS for s in BASE]+['P1_MATCH','P2_MATCH','P6_FIXED','CASH']
COST_IDS=[NAMES.index(s+'_COST') for s in BASE]
TARGET=.15

def capped_simplex(x):
    # Solve sum(clip(x-lambda,0,CAP))=1 at sorted breakpoints, independently per row.
    stops=np.concatenate((x,x-CAP),axis=1)
    order=np.argsort(-stops,axis=1)
    vals=np.take_along_axis(stops,order,axis=1)
    slope=np.cumsum(np.where(order<x.shape[1],1,-1),axis=1)
    mass=np.cumsum(-np.diff(vals,axis=1)*slope[:,:-1],axis=1)
    i=np.arange(len(x))
    k=np.argmax(mass>=1.,axis=1)
    threshold=vals[i,k+1]+(mass[i,k]-1.)/np.maximum(1,slope[i,k])
    return np.clip(x-threshold[:,None],0,CAP)

def optimize(S):
    # Batch accelerated projected gradient for minimum variance.
    def prod(x):return np.einsum('ijk,ik->ij',S,x)
    L=np.abs(S).sum(2).max(1,keepdims=True)
    x=np.full(S.shape[:2],1/S.shape[1])
    z=x.copy()
    for k in range(180):
        nxt=capped_simplex(z-prod(z)/L)
        z=nxt+k/(k+3)*(nxt-x)
        x=nxt
    residual=abs(capped_simplex(x-prod(x)/L)-x).max(1)
    # Coordinate descent on .5*w'Sw - sum(log w) gives equal risk contributions.
    w=1/np.sqrt(np.diagonal(S,axis1=1,axis2=2))
    for k in range(80):
        for j in range(w.shape[1]):
            a=S[:,j,j]
            b=(S[:,j,:]*w).sum(1)-a*w[:,j]
            w[:,j]=2/(np.sqrt(b*b+4*a)+b)
        if np.max(abs(w*prod(w)-1))<1e-7:break
    rp=capped(w,np.ones(w.shape[1],bool),np.ones(len(w)),np.ones(len(w)))
    rc=rp*prod(rp)
    discrepancy=abs(rc/rc.sum(1,keepdims=True)-1/w.shape[1]).max(1)
    return x,rp,residual,discrepancy

def design(panel):
    bars=panel['bars']
    n=len(panel['dates'])
    hist,adv,prev=lagged(bars)
    close=pd.DataFrame(bars[:,:,3]).ffill().to_numpy()
    logret=np.diff(np.log(close),axis=0)
    gap=np.log(np.where(np.isfinite(bars[1:,:,0]),bars[1:,:,0],close[:-1])/close[:-1])
    windows=np.arange(n)[:,None]+np.arange(22)
    r=logret[windows]
    r=r-r.mean(1,keepdims=True)
    unit=r/np.maximum(np.linalg.norm(r,axis=1,keepdims=True),1e-12)
    corr=.75*(unit.transpose(0,2,1)@unit)
    diag=np.arange(30)
    corr[:,diag,diag]=1.
    p=panel['pred']
    daily=np.stack([hist,p[0],p[2],np.where(panel['count']>0,p[2],p[0])],1)
    daily=np.maximum(daily,FLOOR)
    raw=np.concatenate([np.ones((n,1,30)),daily**-2],axis=1)
    iv=capped(raw.reshape(-1,30),np.ones(30,bool),np.ones(n*5),np.ones(n*5)).reshape(n,5,30)
    std=daily.copy()
    std[:,1:]=np.sqrt(std[:,1:]**2+np.mean(gap[windows]**2,axis=1)[:,None,:])
    cov=corr[:,None,:,:]*std[:,:,:,None]*std[:,:,None,:]
    mv,rp,err,dev=optimize(cov.reshape(-1,30,30))
    mv=mv.reshape(n,4,30);rp=rp.reshape(n,4,30)
    mix=np.stack([iv[:,1:],mv,rp,mv],axis=1)
    risk=np.sqrt(252*np.einsum('nmki,nkij,nmkj->nmk',mix,cov,mix))
    assert np.isfinite(risk).all() and (risk>0).all()
    np.testing.assert_allclose(mix.sum(-1),1,atol=1e-9)
    assert np.min(mix)>=0 and np.max(mix)<=CAP+1e-9
    return dict(mix=mix,risk=risk,iv=iv,raw=raw,adv=adv,prev=prev,
                error=err.reshape(n,4),rp_dev=dev.reshape(n,4))

def targets(plan,fixed,target=TARGET):
    assert 0<=fixed<=1 and target>0
    budgets=np.minimum(1,target/plan['risk'])
    blend=plan['mix']*budgets[:,:,:,None]
    iv=plan['iv']
    controls=iv[:,[1,2]]*budgets[:,0,3,None,None]
    w=np.concatenate([iv,blend.reshape(len(iv),-1,30),controls,
                      iv[:,4:5]*fixed,np.zeros_like(iv[:,:1])],axis=1)
    assert w.shape[1]==len(NAMES) and w.sum(2).max()<=1+1e-8 and w.min()>=0
    return w

def cash_orders(current,nav,target,valid,rate,limit,initial):
    # Desired cash remains uninvested. A frozen overweight may reduce the liquid budget.
    locked=current[:,~valid].sum(1)
    fee=np.zeros_like(nav)
    ids=np.asarray(COST_IDS)-5
    for it in range(12):
        room=np.maximum(0,(nav-fee)*target.sum(1)-locked)
        wanted=target*(nav-fee)[:,None]*valid
        wanted*=np.minimum(1,room/np.maximum(wanted.sum(1),1e-20))[:,None]
        delta=(wanted-current)*valid
        if not initial:
            # Use the pre-fee line minimizer, then reconcile the execution budget.
            direction=delta[ids]/nav[ids,None]
            size=abs(direction).sum(1)
            if it==0:
                a=np.clip(1-rate*size/np.maximum((direction**2).sum(1),1e-20),0,1)
                a=np.where(size<.02,0,a)
            delta[ids]*=np.minimum(a,.10/np.maximum(size,1e-20))[:,None]
        if limit is not None:delta=np.clip(delta,-limit,limit)
        buys=delta.clip(min=0); sells=(-delta).clip(min=0)
        available=(nav-current.sum(1)+(1-rate)*sells.sum(1)).clip(min=0)
        buys*=np.minimum(1,available/np.maximum(1e-20,buys.sum(1)*(1+rate)))[:,None]
        trade=buys-sells
        new=rate*abs(trade).sum(1)
        if abs(new-fee).max()<1e-5:break
        fee=new
    else:raise ArithmeticError('Cash and fee reconciliation failed')
    position=current+trade
    cash=nav-new-position.sum(1)
    assert position.min()>-1e-4 and cash.min()>-1e-4
    return position.clip(min=0),cash.clip(min=0),trade,new

def simulate(panel,plan,fixed,bps=10,freq='daily',delay=0,adv=False,target=TARGET,detail=False):
    rate=bps/10000
    dates=panel['dates']
    w=targets(plan,fixed,target)
    trigger=schedule(dates,freq,delay)
    n=len(NAMES)
    prev=plan['prev']
    cash=np.full(n,CAPITAL)
    pos=np.zeros((n,30))
    data={k:np.zeros((len(dates),n)) for k in ('nav','net','fee','turnover','cash_pct','stale_vnd','max_weight',
          'overnight_vnd','intraday_vnd','goal_pct','hit_limit')}
    if detail:
        data.update(weights=np.zeros_like(w),trades=np.zeros_like(w),targets=w)
    first=True
    for day,bar in enumerate(panel['bars'][23:]):
        valid=np.isfinite(bar[:,0])
        op=np.where(valid,bar[:,0],prev)
        cl=np.where(valid,bar[:,3],prev)
        prior=cash+pos.sum(1)
        current=pos*(op/prev)
        nav=cash+current.sum(1)
        trade=np.zeros_like(pos);fee=np.zeros(n);hit=np.zeros(n)
        position=current
        if trigger[day]:
            j=day-delay
            limit=.01*plan['adv'][day] if adv else None
            base=orders(current[:5],nav[:5],w[j,:5],plan['raw'][j],valid,rate,limit)
            extra=cash_orders(current[5:],nav[5:],w[j,5:],valid,rate,limit,first)
            position,cash,trade,fee=[np.concatenate([x,y]) for x,y in zip(base,extra)]
            if not first:assert (abs(trade[COST_IDS]).sum(1)/nav[COST_IDS]<=.10000001).all()
            if adv:
                assert (abs(trade)<=limit+1e-5).all()
                hit=((abs(trade)>0)&(abs(trade)>=limit-1e-5)).any(1)
            first=False
        post=position.sum(1)+cash
        assert (abs(post+fee-nav)<.001).all() and not trade[:,~valid].any()
        assert (abs(abs(trade).sum(1)*rate-fee)<1e-5).all()
        pos=position*(cl/op)
        end=pos.sum(1)+cash
        assert end.min()>0
        values=[end,end/prior-1,fee,abs(trade).sum(1)/nav,100*cash/post,position[:,~valid].sum(1),
                position.max(1)/post,nav-prior,end-post,100*w[max(0,day-delay)].sum(1),hit]
        for k,v in zip(data,values):data[k][day]=v
        if detail:
            data['weights'][day]=position/post[:,None]
            data['trades'][day]=trade
        prev=cl
    np.testing.assert_allclose(data['nav'],CAPITAL*np.cumprod(1+data['net'],0),rtol=1e-9)
    np.testing.assert_allclose(data['nav'][-1],CAPITAL+(data['overnight_vnd']+data['intraday_vnd']-data['fee']).sum(0),atol=.01,rtol=0)
    assert np.all(data['nav'][:,-1]==CAPITAL)
    return data
