"""Risk-control experiments. Research only, no live orders."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import crypto_universal_10y as base
from crypto_v5_spot import signals

def run(o,c,w,interval,band,fee=.0005,slip=.0005,initial=100000):
    cash=float(initial); units=np.zeros(o.shape[1]); peak=cash; mdd=0.; orders=0; turnover=0.; costs=0.
    O=o.to_numpy(float); C=c.to_numpy(float); W=w.to_numpy(float)
    for i in range(1,len(o)):
        p=O[i]; valid=np.isfinite(p)&(p>0)
        if np.any((units>0)&~valid): raise ValueError("Missing held price")
        p=np.where(valid,p,0.)
        nav=cash+units@p
        if i%interval==1%interval:
            target=np.where(valid,W[i-1],0.)
            current=units*p/nav
            if np.abs(target-current).sum()>=band:
                desired=np.divide(nav*target,p,out=np.zeros_like(p),where=valid)
                sell=np.maximum(units-desired,0)
                proceeds=sell@p
                cash+=proceeds*(1-slip)*(1-fee); units-=sell
                buy=np.maximum(desired-units,0)
                cost=buy@p*(1+slip)*(1+fee)
                buy*=min(1.,cash/cost) if cost else 0.
                spend=buy@p
                cash-=spend*(1+slip)*(1+fee); units+=buy
                turnover+=proceeds+spend
                costs+=proceeds*(1-(1-slip)*(1-fee))+spend*((1+slip)*(1+fee)-1)
                orders+=int(np.count_nonzero(sell>1e-8)+np.count_nonzero(buy>1e-8))
        assert cash>=-1e-6 and np.all(units>=0)
        mark=C[i]
        if np.any((units>0)&~np.isfinite(mark)): raise ValueError("Missing close")
        nav=cash+units@np.where(np.isfinite(mark),mark,0.)
        peak=max(peak,nav); mdd=min(mdd,nav/peak-1)
    final=cash+units@np.where(np.isfinite(C[-1]),C[-1],0.)*(1-slip)*(1-fee)
    mdd=min(mdd,final/peak-1)
    return dict(return_pct=(final/initial-1)*100,mdd_pct=mdd*100,orders=orders,turnover=turnover,costs=costs,final_equity=final)

def main():
    base.END=pd.Timestamp("2026-12-03",tz="UTC")
    base.CACHE=Path("v5_cache");base.CACHE.mkdir(exist_ok=True)
    data={s:base.fetch_symbol(s)[0] for s in base.SYMBOLS}
    o=pd.DataFrame({s:d.open for s,d in data.items()}).sort_index()
    c=pd.DataFrame({s:d.close for s,d in data.items()}).reindex(o.index)
    raw=signals(c)
    btc=c.BTCUSDT; ema=btc.ewm(span=24*100,min_periods=24*100,adjust=False).mean()
    regime=(btc>ema).astype(float)
    vol=c.pct_change(fill_method=None).rolling(168).std()*np.sqrt(8760)
    scale=(.5/vol).clip(0,1).fillna(0)
    variants={"base":raw,"regime":raw.mul(regime,axis=0),"vol":raw*scale,"combined":(raw*scale).mul(regime,axis=0)}
    rows=[]
    periods=[("development","2018-01-01","2023-01-01"),("validation","2023-01-01","2026-08-22"),("recent_seen","2026-08-22","2026-12-03")]
    for name,start,end in periods:
        mask=(o.index>=pd.Timestamp(start,tz="UTC"))&(o.index<pd.Timestamp(end,tz="UTC"))
        for strategy,w in variants.items():
            for interval in (4,12,24):
                for band in (.05,.15):
                    for fee in (.0005,.001,.003):
                        r=run(o.loc[mask],c.loc[mask],w.loc[mask],interval,band,fee)
                        rows.append(dict(period=name,strategy=strategy,interval=interval,band=band,fee=fee,**r))
        print(name,"complete",flush=True)
    df=pd.DataFrame(rows);df.to_csv("v51_results.csv",index=False)
    train=df[(df.period=="development")&(df.fee==.001)].copy()
    train["score"]=train.return_pct.clip(lower=-100)/100+2*train.mdd_pct/100
    safe=train[train.mdd_pct>=-20]
    chosen=(safe if len(safe) else train).sort_values("score",ascending=False).iloc[0]
    sel=df[(df.strategy==chosen.strategy)&(df.interval==chosen.interval)&(df.band==chosen.band)]
    print("Selected using development only:",chosen.to_dict())
    print(sel.to_json(orient="records"))
    print("Development candidates meeting 20% MDD:",len(safe))
if __name__=="__main__": main()
