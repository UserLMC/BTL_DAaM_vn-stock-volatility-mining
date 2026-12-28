"""E1-E2. All decisions use saved pre-open forecasts or strictly lagged information."""
import numpy as np
import pandas as pd

STRATEGIES=['P0','P1','P2','P3','P4','P5','P6','P7']
LABELS=['Equal weight','Historical 22','M0','M1','U-P','Gate-M1','Gate-U-P','Fixed event']
COHORTS=['preperiod','study']
YEARS=[2025,2026]
CAPITAL=100_000_000.
FLOOR=.003
CAP=.10
FEES=[0,5,10,20,30]
BASIS=10
ANNUAL=252
CONTRASTS=['P2','P5','P7']

def read_panel(data,c,year):
    return {k:data[f'{c}_{year}_{k}'] for k in ['dates','tickers','bars','pred','count']}

def lagged(bars):
    # A stale mark for missing prices is never an execution price.
    close=pd.DataFrame(bars[:,:,3]).ffill()
    assert close.notna().all().all()
    hv=np.log(close).diff().rolling(22,min_periods=22).std(ddof=1).shift(1).values[23:]
    traded=pd.DataFrame(np.nan_to_num(bars[:,:,3]*bars[:,:,4],nan=0.))
    adv=traded.rolling(20).mean().shift(1).values[23:]
    assert np.isfinite(hv).all() and np.isfinite(adv).all()
    return hv,adv,close.values[22]

def fixed_factor(pred,count):
    mask=count>0
    assert mask.any()
    return float((pred[2]/pred[0])[mask].mean())

def signals(panel,year,prior):
    hv,adv,prev=lagged(panel['bars'])
    p=panel['pred']
    assert np.isfinite(p).all() and (p>0).all()
    fresh=panel['count']>0
    if year==2025:
        # At date t the ratio includes only previous sessions. Fall back to M0 until then.
        numerator=np.cumsum(np.where(fresh,p[2]/p[0],0.).sum(1))
        denom=np.cumsum(fresh.sum(1))
        factor=np.r_[1.,np.divide(numerator,denom,out=np.ones_like(numerator),where=denom>0)[:-1]]
    else:
        assert year==2026 and np.isfinite(prior) and prior>0
        factor=np.full(len(hv),prior)
    sigma=np.stack([np.ones_like(hv),hv,p[0],p[1],p[2],np.where(fresh,p[1],p[0]),
                    np.where(fresh,p[2],p[0]),p[0]*np.where(fresh,factor[:,None],1.)],axis=1)
    raw=1./np.maximum(sigma,FLOOR)**2
    target=capped(raw.reshape(-1,raw.shape[-1]),np.ones(raw.shape[-1],bool),
                  np.ones(raw.shape[0]*raw.shape[1]),np.ones(raw.shape[0]*raw.shape[1])).reshape(raw.shape)
    np.testing.assert_allclose(target.sum(-1),1,atol=1e-10)
    assert target.max()<=CAP+1e-10 and (target>=0).all()
    return dict(raw=raw,target=target,factor=factor,adv=adv,prev=prev)

def capped(raw,tradable,budget,nav):
    """Redistribute excess over the cap among eligible names, leave unallocatable cash."""
    x=np.where(tradable,raw,0.)
    room=CAP*nav[:,None]
    left=np.maximum(budget,0.)[:,None]
    allocated=np.zeros_like(x)
    for _ in range(x.shape[1]+1):
        share=left*x/np.maximum(x.sum(1,keepdims=True),1e-30)
        hits=share>room
        if not hits.any():return allocated+share
        allocated+=hits*room
        left=np.maximum(0.,left-hits.sum(1,keepdims=True)*room)
        x=np.where(hits,0.,x)
    raise ArithmeticError('Cap allocation failed')

def orders(current,nav,target,raw,tradable,rate,limit=None):
    """Solve post-fee target value. Sell first, then scale buys to available cash."""
    locked=np.where(tradable,0.,current)
    frozen=locked.sum(axis=1)
    liquid=tradable.all()
    cost=np.zeros_like(nav)
    for _ in range(9):
        after=nav-cost
        desired=target*after[:,None] if liquid else locked+capped(raw,tradable,after-frozen,after)
        trade=np.where(tradable,desired-current,0.)
        if limit is not None:
            trade=np.clip(trade,-limit,limit)
            sell=-np.minimum(trade,0.)
            buy=np.maximum(trade,0.)
            avail=np.maximum(0.,nav-current.sum(1)+sell.sum(1)*(1-rate))
            factor=np.minimum(1.,avail/np.maximum(buy.sum(1)*(1+rate),1e-30))
            trade=buy*factor[:,None]-sell
        actual=rate*np.abs(trade).sum(1)
        if np.max(np.abs(actual-cost))<1e-7:break
        cost=actual
    else:raise ArithmeticError('Fee calculation failed')
    positions=current+trade
    balance=nav-actual-positions.sum(1)
    assert np.all(balance>=-1e-5) and np.all(positions>=-1e-5)
    if limit is None:
        assert np.all(positions[:,tradable]<=CAP*(nav-actual)[:,None]+1e-5)
    return np.maximum(0.,positions),np.maximum(balance,0.),trade,actual

def schedule(dates,freq,delay):
    assert freq in ('daily','weekly') and delay in (0,1)
    weeks=pd.DatetimeIndex(dates).to_period('W-SUN')
    trigger=np.ones(len(dates),bool) if freq=='daily' else np.r_[True,weeks[1:]!=weeks[:-1]]
    # Decide on scheduled sessions, execute at the open after the stated delay.
    return np.r_[np.zeros(delay,bool),trigger][:len(dates)]

def simulate(panel,sig,freq,bps,delay=0,participation=None,detail=False):
    assert 0<=bps<=100 and (participation is None or 0<participation<=1)
    rate=bps/10000.
    dates=panel['dates']
    bars=panel['bars'][23:]
    active=schedule(dates,freq,delay)
    n=len(STRATEGIES)
    values=np.zeros((n,bars.shape[1]))
    cash=np.full(n,CAPITAL)
    last=sig['prev'].copy()
    fields=['nav','net','gross','overnight','intraday','turnover','fee','buy','sell','cash','max_weight','max_open_weight','stale_value','limited']
    result={k:np.zeros((len(dates),n)) for k in fields}
    if detail:
        result['weights']=np.empty((len(dates),n,len(last)))
        result['trades']=np.empty_like(result['weights'])
    for i,bar in enumerate(bars):
        valid=np.isfinite(bar[:,0])&(bar[:,0]>0)
        opening=np.where(valid,bar[:,0],last)
        closing=np.where(valid,bar[:,3],last)
        assert (opening>0).all() and (closing>0).all()
        before=cash+values.sum(1)
        current=values*(opening/last)
        nav=cash+current.sum(1)
        limited=np.zeros(n,bool)
        if active[i]:
            j=i-delay
            limit=None if participation is None else sig['adv'][i]*participation
            position,cash,trade,fee=orders(current,nav,sig['target'][j],sig['raw'][j],valid,rate,limit)
            if limit is not None:
                assert np.all(np.abs(trade)<=limit+1e-5)
                limited=((np.abs(trade)>=limit-1e-5)&(np.abs(trade)>1e-5)).any(1)
        else:
            position=current
            fee=np.zeros(n)
            trade=np.zeros_like(position)
        assert not trade[:,~valid].any()
        buys=np.maximum(trade,0.).sum(1)
        sells=-np.minimum(trade,0.).sum(1)
        post=cash+position.sum(1)
        assert np.max(abs(post+fee-nav))<1e-4 and np.max(abs(fee-(buys+sells)*rate))<1e-5
        values=position*(closing/opening)
        last=closing
        end=cash+values.sum(1)
        overnight=nav/before-1
        intra=end/post-1
        gross=(1+overnight)*(1+intra)-1
        items=[end,end/before-1,gross,overnight,intra,(buys+sells)/nav,fee,buys,sells,cash,
               values.max(1)/end,position.max(1)/post,position[:,~valid].sum(1),limited]
        for k,v in zip(fields,items):result[k][i]=v
        if detail:
            result['weights'][i]=position/post[:,None]
            result['trades'][i]=trade
    assert np.isfinite(result['net']).all() and (result['nav']>0).all()
    np.testing.assert_allclose(result['nav'],np.cumprod(1+result['net'],axis=0)*CAPITAL,rtol=1e-10)
    np.testing.assert_allclose(1+result['net'],(1+result['gross'])*(1-rate*result['turnover']),atol=1e-10)
    return result
