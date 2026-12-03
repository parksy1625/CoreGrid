"""CoreGrid v5 research: causal, long-only spot simulation; no live orders."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import crypto_universal_10y as base

def simulate(opens, targets, fee=.0005, slip=.0005, initial=100000.):
    cash=float(initial)
    units=np.zeros(opens.shape[1])
    equity=[]; turnover=0.; orders=0
    for i in range(1,len(opens)):
        p=opens.iloc[i].to_numpy(float)
        valid=np.isfinite(p)&(p>0)
        if np.any((units>0)&~valid):
            raise ValueError("Missing executable price for held asset")
        px=np.where(valid,p,0.)
        nav=cash+units@px
        w=targets.iloc[i-1].to_numpy(float).copy()
        w=np.where(valid & np.isfinite(w),np.maximum(w,0),0)
        w/=max(1.,w.sum())
        desired=np.divide(nav*w,px,out=np.zeros_like(w),where=valid)
        sell=np.maximum(units-desired,0)
        cash+=sell@px*(1-slip)*(1-fee)
        units-=sell
        buy=np.maximum(desired-units,0)
        cost=buy@px*(1+slip)*(1+fee)
        buy*=min(1.,cash/cost) if cost>0 else 0.
        cash-=buy@px*(1+slip)*(1+fee)
        units+=buy
        turnover+=(sell+buy)@px
        orders+=int(np.count_nonzero(sell>1e-10)+np.count_nonzero(buy>1e-10))
        assert cash>=-1e-7 and np.all(units>=0)
        equity.append(cash+units@px)
    if len(equity):
        equity[-1]=cash+units@px*(1-slip)*(1-fee)
    e=np.array([initial]+equity)
    return dict(return_pct=float((e[-1]/initial-1)*100),mdd_pct=float(np.min(e/np.maximum.accumulate(e)-1)*100),final_equity=float(e[-1]),orders=orders,turnover=float(turnover))

def signals(close):
    ema=close.ewm(span=300,adjust=False,min_periods=300).mean()
    m24=close/close.shift(24)-1
    m72=close/close.shift(72)-1
    m7=close/close.shift(168)-1
    m30=close/close.shift(720)-1
    accel=m24-m72/3+.5*(m72-m7*72/168)
    score=(.35*m30+.25*m7+.15*m72+.10*m24+.15*accel).where((close>ema)&(ema>ema.shift(72)))
    rank=score.rank(axis=1,ascending=False,method="first")
    w=(rank<=2).astype(float)
    return w.div(w.sum(axis=1).clip(lower=1),axis=0)

def main():
    base.END=pd.Timestamp("2026-12-03",tz="UTC")
    base.CACHE=Path("v5_cache");base.CACHE.mkdir(exist_ok=True)
    data={s:base.fetch_symbol(s)[0] for s in base.SYMBOLS}
    o=pd.DataFrame({s:d.open for s,d in data.items()}).sort_index()
    c=pd.DataFrame({s:d.close for s,d in data.items()}).reindex(o.index)
    w=signals(c)
    out={}
    for name,start,end in [("historical","2018-01-01","2026-08-22"),("post_development","2026-08-22","2026-12-03")]:
        mask=(o.index>=pd.Timestamp(start,tz="UTC"))&(o.index<pd.Timestamp(end,tz="UTC"))
        for strategy,t in [("turbo_spot",w),("btc_hold",pd.DataFrame({s:float(s=="BTCUSDT") for s in o.columns},index=o.index)),("cash",w*0)]:
            out[name+"_"+strategy]=simulate(o.loc[mask],t.loc[mask])
    print(json.dumps(out,indent=2))
    Path("v5_results.json").write_text(json.dumps(out,indent=2))
if __name__=="__main__":
    main()
