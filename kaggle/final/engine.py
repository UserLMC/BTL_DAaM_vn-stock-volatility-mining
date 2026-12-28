"""E1-E2. All decisions use saved pre-open forecasts or strictly lagged information."""
import numpy as np
import pandas as pd

CAPITAL=100_000_000.
FLOOR=.003
CAP=.10

def lagged(bars):
    # A stale mark for missing prices is never an execution price.
    close=pd.DataFrame(bars[:,:,3]).ffill()
    assert close.notna().all().all()
    hv=np.log(close).diff().rolling(22,min_periods=22).std(ddof=1).shift(1).values[23:]
    traded=pd.DataFrame(np.nan_to_num(bars[:,:,3]*bars[:,:,4],nan=0.))
    adv=traded.rolling(20).mean().shift(1).values[23:]
    assert np.isfinite(hv).all() and np.isfinite(adv).all()
    return hv,adv,close.values[22]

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

