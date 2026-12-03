"""V5.2: exposure caps, trailing exits, cooldown and rolling selection."""
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
import crypto_universal_10y as base
from crypto_v5_spot import signals

def run(O,C,W,interval,cap,stop,cool,fee=.001,slip=.0005):
    cash=100000.; units=np.zeros(O.shape[1]); highs=np.zeros_like(units); until=np.zeros(len(units),int)
    peak=cash; dd=0.; orders=0; halted=False
    for i in range(1,len(O)):
        valid=np.isfinite(O[i])&(O[i]>0)
        if np.any((units>0)&~valid): raise ValueError("Missing held open")
        p=np.where(valid,O[i],0.)
        prev=C[i-1]; held=units>0
        if np.any(held&~np.isfinite(prev)): raise ValueError("Missing held close")
        highs=np.where(held,np.maximum(highs,np.nan_to_num(prev)),0.)
        hit=held&(prev<highs*(1-stop))
        until[hit]=i+cool
        nav=cash+units@p
        if nav/peak-1<=-.18: halted=True
        current=units*p/nav
        target=current.copy()
        if i%interval==1%interval:
            target=np.where(valid,W[i-1]*cap,0.)
            if np.abs(target-current).sum()<.15*cap: target=current.copy()
        target[(until>i)|hit]=0
        if halted: target[:]=0
        if np.any(hit) or halted or i%interval==1%interval:
            desired=np.divide(nav*target,p,out=np.zeros_like(p),where=valid)
            sell=np.maximum(units-desired,0)
            cash+=sell@p*(1-slip)*(1-fee); units-=sell
            buy=np.maximum(desired-units,0)
            cost=buy@p*(1+slip)*(1+fee)
            buy*=min(1.,cash/cost) if cost else 0.
            cash-=buy@p*(1+slip)*(1+fee)
            highs=np.where((units<=1e-12)&(buy>0),p,highs)
            units+=buy
            orders+=int(np.count_nonzero(sell>1e-8)+np.count_nonzero(buy>1e-8))
        assert cash>=-1e-6 and np.all(units>=0)
        if np.any((units>0)&~np.isfinite(C[i])): raise ValueError("Missing held close")
        nav=cash+units@np.nan_to_num(C[i])
        peak=max(peak,nav); dd=min(dd,nav/peak-1)
        if nav/peak-1<=-.18: halted=True
    final=cash+units@np.nan_to_num(C[-1])*(1-slip)*(1-fee)
    return dict(return_pct=(final/100000-1)*100,mdd_pct=min(dd,final/peak-1)*100,orders=orders,halted=halted)

def main():
    base.END=pd.Timestamp("2026-12-03",tz="UTC")
    base.CACHE=Path("v5_cache");base.CACHE.mkdir(exist_ok=True)
    data={s:base.fetch_symbol(s)[0] for s in base.SYMBOLS}
    o=pd.DataFrame({s:d.open for s,d in data.items()}).sort_index()
    c=pd.DataFrame({s:d.close for s,d in data.items()}).reindex(o.index)
    btc=c.BTCUSDT; ema=btc.ewm(span=2400,min_periods=2400,adjust=False).mean()
    w=signals(c).mul((btc>ema).astype(float),axis=0)
    O=o.to_numpy(float); C=c.to_numpy(float); W=w.to_numpy(float)
    configs=list(itertools.product((12,24,48,72),(.1,.25,.5,.75,1.),(.05,.1,.15,.2),(24,72)))
    rows=[]; selected=[]
    def evaluate(start,end,cfg):
        mask=(o.index>=pd.Timestamp(start,tz="UTC"))&(o.index<pd.Timestamp(end,tz="UTC"))
        return run(O[mask],C[mask],W[mask],*cfg)
    for year in range(2021,2027):
        start=f"{year-3}-01-01"; split=f"{year}-01-01"; end=min(f"{year+1}-01-01","2026-12-03")
        candidates=[]
        for cfg in configs:
            r=evaluate(start,split,cfg)
            row=dict(year=year,interval=cfg[0],cap=cfg[1],stop=cfg[2],cool=cfg[3],**r)
            rows.append(row); candidates.append((cfg,r))
        for profile,limit,maxcap in [("stable",10,.25),("balanced",15,.5),("aggressive",20,1.)]:
            eligible=[(cfg,r) for cfg,r in candidates if cfg[1]<=maxcap and r["mdd_pct"]>=-limit and not r["halted"] and r["return_pct"]>0]
            if not eligible:
                selected.append(dict(year=year,profile=profile,config="cash",return_pct=0,mdd_pct=0,orders=0));continue
            cfg,r=max(eligible,key=lambda x:x[1]["return_pct"])
            test=evaluate(split,end,cfg)
            selected.append(dict(year=year,profile=profile,config=str(cfg),train_return=r["return_pct"],train_mdd=r["mdd_pct"],**test))
        print(year,"complete",flush=True)
    pd.DataFrame(rows).to_csv("v52_grid.csv",index=False)
    df=pd.DataFrame(selected);df.to_csv("v52_walkforward.csv",index=False)
    print(df.to_string(index=False))
    for profile,g in df.groupby("profile"):
        print(profile,"compounded annual fold returns",float(np.prod(1+g.return_pct/100)-1)*100,"worst fold MDD",g.mdd_pct.min())
if __name__=="__main__": main()
