"""Open-to-close accounting. Separate idealized fills from constrained stress runs."""
import numpy as np
from engine import orders,CAPITAL,CAP,schedule
from design import targets,TARGET

REAL=dict(buy=15,sell=25,slip=5,settle=True,limit=True)
SCENARIOS={'main':{},'free':dict(buy=0,sell=0),'fee30':dict(buy=30,sell=30),
           'weekly':dict(freq='weekly'),'delay1':dict(delay=1),'target10':dict(target=.1),
           'target20':dict(target=.2),'vndirect':{},'settled':REAL,
           'lots100':dict(**REAL,lot=100),'lots1000':dict(**REAL,lot=100,capital=1e9),
           'frac1000':dict(**REAL,capital=1e9),'slip15':dict(REAL,slip=15,lot=100)}
FORWARD=['main','free','weekly','settled','fee30']

def simulate(p,m,fixed,buy=10,sell=10,slip=0,settle=False,limit=False,lot=0,
             capital=CAPITAL,freq='daily',delay=0,target=TARGET,detail=False):
    names,w,budget=targets(p,m,fixed,target)
    n=len(names)
    a,b=(buy+slip)/1e4,(sell+slip)/1e4
    throttle=np.array([s.endswith('_COST') for s in names])
    capped=np.array([s not in ('BUY_HOLD','CAP_WEIGHT') for s in names])
    hold=names.index('BUY_HOLD')
    trigger=schedule(p['dates'],freq,delay)
    prev=m['prev']
    cash=np.full(n,float(capital))
    pos=np.zeros((n,30))
    locks=np.zeros((2,n,30))
    pending=np.zeros((3,n))
    fields='nav net fee slippage turnover cash_pct stale_vnd max_weight overnight_vnd intraday_vnd goal_pct cap_breach forced over_limit blocked pending_vnd'.split()
    book={k:np.zeros((len(trigger),n)) for k in fields}
    if detail:book.update(weights=np.zeros_like(w),trades=np.zeros_like(w),targets=w)
    for t,bar in enumerate(p['bars'][23:]):
        valid=np.isfinite(bar[:,0])
        op=np.where(valid,bar[:,0],prev)
        cl=np.where(valid,bar[:,3],prev)
        prior=cash+pos.sum(1)
        current=pos*(op/prev)
        locks*=op/prev
        nav=cash+current.sum(1)
        # Cash includes unsettled proceeds in NAV, but they cannot fund purchases.
        pending[t%3]=0
        spendable=np.maximum(0,cash-pending.sum(0))
        j=max(0,t-delay)
        initial=t==delay
        desired=w[j]*nav[:,None] if trigger[t] else current.copy()
        if not initial:desired[hold]=current[hold]
        change=(desired-current)*valid
        scale=np.ones(n)
        # During lockup the bought shares participate in returns but cannot be sold.
        unlocked=np.maximum(0,current-locks.sum(0))
        liquidity=.01*m['adv'][t] if limit else np.full(30,np.inf)
        unit=np.where(valid,p['raw_open'][t]*lot,1.) if lot else None
        allowed=np.minimum(unlocked,liquidity)*valid
        estimate=np.zeros(n)
        for it in range(14):
            after=nav-estimate
            want=w[j]*after[:,None] if trigger[t] else current.copy()
            if not initial:want[hold]=current[hold]
            if trigger[t] and not valid.all():
                room=(w[j].sum(1)*after-current[:,~valid].sum(1)).clip(min=0)
                want*=np.minimum(1,room/np.maximum(want[:,valid].sum(1),1e-20))[:,None]
                if not initial:want[hold]=current[hold]
            delta=(want-current)*valid
            if not initial:
                size=abs(delta).sum(1)/nav
                scale[throttle]=np.where(abs(change[throttle]).sum(1)/nav[throttle]<.02,0,np.minimum(1,.10/np.maximum(size[throttle],1e-20)))
            proposed=current+delta*scale[:,None]
            # Conservative fee envelope avoids a discontinuity at a lot boundary.
            ceiling=(nav*(1-2*max(a,b)) if lot else after)*CAP
            ceiling=np.where(capped,ceiling,np.inf)[:,None]
            needed=(current-ceiling).clip(min=0)
            sales=np.minimum((current-proposed).clip(min=0),allowed)
            if lot:
                sales=np.floor(sales/unit+1e-10)*unit
                forced_size=np.ceil(needed/unit-1e-10)*unit
                possible=np.floor(allowed/unit+1e-10)*unit
            else:forced_size,possible=needed,allowed
            forced=np.minimum(possible,forced_size)>sales+1e-5
            sales=np.maximum(sales,np.minimum(possible,forced_size))
            purchases=np.minimum((np.minimum(proposed,ceiling)-current).clip(min=0),liquidity)*valid
            available=spendable+(0 if settle else (1-b)*sales.sum(1))
            purchases*=np.minimum(1,available/np.maximum(purchases.sum(1)*(1+a),1e-20))[:,None]
            if lot:purchases=np.floor(purchases/unit+1e-10)*unit
            trade=purchases-sales
            fee=purchases.sum(1)*a+sales.sum(1)*b
            if lot or np.max(abs(fee-estimate))<1e-6:break
            estimate=fee
        else:raise ArithmeticError('Fee reconciliation')
        # Match the E/F 100% sleeves when a ticker cannot trade.
        if trigger[t] and not valid.all() and not (settle or limit or lot) and a==b:
            _,_,trade[:7],fee[:7]=orders(current[:7],nav[:7],w[j,:7],m['raw'][j],valid,a)
            purchases=trade.clip(min=0)
            sales=(-trade).clip(min=0)
        assert not trade[:,~valid].any() and (sales<=allowed+.001).all()
        assert (abs(trade)<=liquidity+.001).all()
        if lot:np.testing.assert_allclose(trade/unit,np.rint(trade/unit),atol=1e-7,rtol=0)
        assert (purchases.sum(1)*(1+a)<=spendable+(0 if settle else (1-b)*sales.sum(1))+.001).all()
        if settle:
            locks[t%2]=purchases
            pending[t%3]=(1-b)*sales.sum(1)
        position=current+trade
        cash=cash-trade.sum(1)-fee
        assert cash.min()>=-.001 and position.min()>=-.001 and (cash-pending.sum(0)).min()>=-.001
        cash=cash.clip(min=0)
        position=position.clip(min=0)
        post=cash+position.sum(1)
        assert np.max(abs(post+fee-nav))<.002
        breach=(position>post[:,None]*CAP+.001)&capped[:,None]
        if not (lot or settle or limit):assert not breach[:,valid].any()
        if settle:assert (locks.sum(0)<=position+.001).all()
        turnover=abs(trade).sum(1)/nav
        extra=(turnover>.1000001)&throttle&(t>delay)
        assert not (extra&~forced.any(1)).any()
        pos=position*(cl/op)
        locks*=cl/op
        end=cash+pos.sum(1)
        assert end.min()>0
        vals=[end,end/prior-1,fee,abs(trade).sum(1)*slip/1e4,turnover,100*cash/post,
              position[:,~valid].sum(1),position.max(1)/post,nav-prior,end-post,
              100*w[j].sum(1) if t>=delay else np.zeros(n),breach.any(1),forced.any(1),extra,
              ((-change>allowed+.001)&valid).any(1),pending.sum(0)]
        for key,v in zip(fields,vals):book[key][t]=v
        if detail:
            book['weights'][t]=position/post[:,None]
            book['trades'][t]=trade
        prev=cl
    np.testing.assert_allclose(book['nav'],capital*np.cumprod(1+book['net'],0),rtol=1e-9)
    np.testing.assert_allclose(book['nav'][-1],capital+(book['overnight_vnd']+book['intraday_vnd']-book['fee']).sum(0),rtol=0,atol=.01)
    assert (book['nav'][:,names.index('CASH')]==capital).all()
    assert not book['turnover'][delay+1:,hold].any()
    return names,book,budget
