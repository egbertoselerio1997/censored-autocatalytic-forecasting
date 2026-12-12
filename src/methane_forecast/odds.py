"""Shared odds kinetics and calibration for activity-adjusted continuation."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from .benchmark import OUT,folds,weights
from .reference import full_data

SUBSTRATES=("CEL","SA","SB","SC","SD")
PARAMS=("log_catalyst","log_blank_reserve","log_rate_floor","trend","log_spread")
START=np.array([3.9,0.,-2.,.3,-1.8])
LOWER=np.array([0.,-3.,-6.,0.,-4.])
UPPER=np.array([12.,3.,0.,2.,0.])
PLATEAU_START=np.array([320.,370,380,470,260])
PLATEAU_GRID=np.linspace(150,900,76)
EPS=1e-3
VARIANTS={
    "censored_odds":{},
    "odds_no_censoring":{"censor":False},
    "odds_no_floor":{"floor":False},
    "odds_no_trend":{"trend":False},
    "odds_first_order":{"autocatalytic":False},
    "odds_no_imputation":{"impute":False},
}


def flags(variant):
    return {"censor":True,"floor":True,"trend":True,"autocatalytic":True,"impute":True,**VARIANTS[variant]}


class Prefix:
    """Specific volumes per g feed VS and blank volumes per g inoculum VS at a/2, 3a/4 and a."""

    def __init__(self,d,impute_from=None):
        self.n=len(d)
        self.sub=np.array([SUBSTRATES.index(s) for s in d.substrate])
        self.y=d.gain.to_numpy() if 'gain' in d else None
        self.q=d.anchor.to_numpy()/d.feed_gvs.to_numpy()
        self.isr=d.inoc_gvs.to_numpy()/d.feed_gvs.to_numpy()
        self.h=d.h.to_numpy(); self.cell=d.a.to_numpy()/4
        blank=d[["b50","b75","b100"]].to_numpy().copy()
        missing=d.n_blank.to_numpy()==0
        if impute_from is not None:
            src=impute_from[~missing[impute_from]]
            rate=np.median(blank[src]/d.a.to_numpy()[src,None]*np.array([2,4/3,1.]),axis=0)
            blank[missing]=rate*d.a.to_numpy()[missing,None]*np.array([.5,.75,1.])
        b50,b75,b100=blank.T
        self.b100=b100
        self.z=self.q-self.isr*b100
        p4,p6=d.p4.to_numpy(),d.p6.to_numpy()
        self.c2=np.maximum(self.q*(1-p6)-self.isr*(b100-b75),0.)
        self.c1=np.maximum(self.q*(p6-p4)-self.isr*(b75-b50),0.)
        self.e2=np.maximum(b100-b75,0.); self.e1=np.maximum(b75-b50,0.)


def censored_median(plateau,z,spread):
    """Median of a lognormal plateau (median `plateau`, log-sd `spread`) conditioned on exceeding z."""
    zeta=(np.log(np.maximum(z,1e-6))-np.log(plateau))/spread
    q=np.clip((1+norm.cdf(zeta))/2,.5,1-1e-12)
    return plateau*np.exp(spread*norm.ppf(q))


def continuation(R,u,c2,c1,h,cell,trend=0.,floor=None):
    """Logistic-odds increment over h for reserve R and converted-plus-catalyst mass u (u=inf: first order)."""
    R=np.maximum(R,EPS)
    first=np.isinf(u)
    with np.errstate(invalid="ignore",divide="ignore"):
        u=np.where(first,1.,np.maximum(u,EPS))
        u2=np.maximum(u-c2,EPS); u1=np.maximum(u2-c1,EPS)
        late=np.log((R+c2)/R)+np.where(first,0.,np.log(u/u2))
        early=np.log((R+c2+c1)/(R+c2))+np.where(first,0.,np.log(u2/u1))
        if trend:
            ratio=np.where((late>1e-9)&(early>1e-9),np.log(np.maximum(late,1e-12)/np.maximum(early,1e-12)),0.)
            late=late*np.exp(trend*np.clip(ratio,-3,3))
    if floor is not None: late=np.maximum(late,floor*cell)
    lam=late*h/cell
    odds=np.where(first,0.,R/u)
    return R*-np.expm1(-lam)/(1+odds*np.exp(-lam))


def forecast(theta,plateau,p,opt,parts=False):
    theta=np.clip(theta,LOWER,UPPER)
    lc,lb,lf,gt,ls=theta
    B=plateau[p.sub] if len(plateau)==len(SUBSTRATES) else np.maximum(plateau,p.z*1.0001)
    if opt["censor"]: B=censored_median(B,p.z,np.exp(ls))
    u=p.z+np.exp(lc) if opt["autocatalytic"] else np.full(p.n,np.inf)
    sub=continuation(B-p.z,u,p.c2,p.c1,p.h,p.cell,gt if opt["trend"] else 0.,np.exp(lf) if opt["floor"] else None)
    blank=p.isr*continuation(np.exp(lb)*p.b100,np.full(p.n,np.inf),p.e2,p.e1,p.h,p.cell)
    pred=np.maximum(0.,(sub+blank)/p.q)
    return (pred,sub/p.q,blank/p.q) if parts else pred


def free_mask(opt):
    return np.array([opt["autocatalytic"],True,opt["floor"],opt["trend"],opt["censor"]])


def fit(d,variant,i,rounds=4,oracle=None,training_weight=None):
    opt=flags(variant)
    if oracle is not None: opt["censor"]=False
    p=Prefix(d,i if opt["impute"] else None)
    w=weights(d.iloc[i]) if training_weight is None else np.asarray(training_weight,float)
    if w.shape!=(len(i),) or not np.isfinite(w).all() or np.any(w<0) or w.sum()<=0:
        raise ValueError("Invalid training-loss weights")
    w=w/w.sum()
    theta=START.copy(); plateau=PLATEAU_START.copy() if oracle is None else oracle; free=free_mask(opt)
    if not opt["trend"]: theta[3]=0.
    def objective(t):
        return np.sum(w*abs(forecast(t,plateau,p,opt)[i]-p.y[i]))
    for _ in range(rounds):
        for s in range(len(SUBSTRATES) if oracle is None else 0):
            m=p.sub[i]==s
            if not m.any(): continue
            errs=[]
            for b in PLATEAU_GRID:
                trial=plateau.copy(); trial[s]=b
                errs.append(np.sum(w[m]*abs(forecast(theta,trial,p,opt)[i[m]]-p.y[i[m]])))
            plateau[s]=PLATEAU_GRID[int(np.argmin(errs))]
        def reduced(v):
            t=theta.copy(); t[free]=v
            return objective(t)
        theta[free]=minimize(reduced,theta[free],method="Nelder-Mead",
                             options={"xatol":1e-3,"fatol":1e-7,"maxiter":2000}).x
    theta=np.clip(theta,LOWER,UPPER)
    return theta,plateau,p,opt,objective(theta)


def outer_job(args):
    variant,fold=args
    d=full_data(); held=folds(d.lab,5)[fold]
    i=np.flatnonzero(~held); j=np.flatnonzero(held)
    theta,plateau,p,opt,obj=fit(d,variant,i)
    pred,sub,blank=forecast(theta,plateau,p,opt,parts=True)
    rows=d.iloc[j][["bottle","test_id","lab","study","substrate","anchor","gain"]].assign(
        model=variant,fold=fold,pred=pred[j],substrate_part=sub[j],blank_part=blank[j])
    setting={"model":variant,"fold":fold,**dict(zip(PARAMS,theta)),
             **{f"plateau_{s}":b for s,b in zip(SUBSTRATES,plateau)},"training_loss":obj}
    return rows,setting


def inner_job(args):
    variant,fold,inner=args
    d=full_data(); held=folds(d.lab,5)[fold]
    i=np.flatnonzero(~held)
    sub=folds(d.lab.iloc[i].to_numpy(),4)[inner]
    ti,vi=i[~sub],i[sub]
    theta,plateau,p,opt,_=fit(d,variant,ti)
    pred=forecast(theta,plateau,p,opt)
    return d.iloc[vi][["bottle","test_id","lab","study","substrate","gain"]].assign(
        model=variant,fold=fold,inner=inner,pred=pred[vi])


def run(workers=12):
    outer=[(v,f) for v in VARIANTS for f in range(5)]
    inner=[(v,f,k) for v in VARIANTS for f in range(5) for k in range(4)]
    with ProcessPoolExecutor(workers) as pool:
        done=list(pool.map(outer_job,outer))
        nested=pd.concat(pool.map(inner_job,inner),ignore_index=True)
    pred=pd.concat([r for r,_ in done],ignore_index=True)
    settings=pd.DataFrame([s for _,s in done])
    from .benchmark import losses
    choice=[]
    for (fold,variant),g in nested.groupby(["fold","model"]):
        choice.append((fold,variant,losses(g).mean().item()))
    choice=pd.DataFrame(choice,columns=["fold","model","inner_loss"])
    best=choice.loc[choice.groupby("fold").inner_loss.idxmin()]
    pick=pd.concat([pred[(pred.model==r.model)&(pred.fold==r.fold)] for r in best.itertuples()]).assign(model="odds_nested_choice")
    pd.concat([pred,pick],ignore_index=True).to_csv(OUT/"odds_predictions.csv",index=False)
    settings.to_csv(OUT/"odds_settings.csv",index=False)
    choice.assign(selected=choice.index.isin(best.index)).to_csv(OUT/"odds_inner_selection.csv",index=False)
    print(losses(pd.concat([pred,pick])).mean().round(4).to_string())
    print(best.to_string(index=False))


def size_job(args):
    variant,fold,n=args
    import hashlib
    d=full_data(); labs=d.lab.to_numpy(); held=folds(labs,5)[fold]
    i=np.flatnonzero(~held); j=np.flatnonzero(held)
    order=sorted(set(labs[i]),key=lambda v:hashlib.sha256(f"size:{v}".encode()).digest())
    i=i[np.isin(labs[i],order[:n])]
    theta,plateau,p,opt,_=fit(d,variant,i)
    return d.iloc[j][["bottle","test_id","lab","study","substrate","gain"]].assign(
        model=variant,fold=fold,training_labs=n,pred=forecast(theta,plateau,p,opt)[j])


def oracle_job(args):
    fold,plateau=args
    d=full_data(); held=folds(d.lab,5)[fold]
    i=np.flatnonzero(~held); j=np.flatnonzero(held)
    theta,B,p,opt,_=fit(d,"censored_odds",i,oracle=plateau)
    return d.iloc[j][["bottle","test_id","lab","study","substrate","gain"]].assign(
        model="oracle_test_plateau",fold=fold,pred=forecast(theta,B,p,opt)[j])


def realised_plateau(d):
    """Diagnostic only: blank-corrected final specific yield of each development test and substrate."""
    import csv
    from io import TextIOWrapper
    import truststore
    from .audit_datasets import BASE,HASHES,fetch,verified
    truststore.inject_into_ssl()
    meta=pd.read_csv(verified(fetch(BASE+"bottles.csv"),HASHES["bottles.csv"]))
    meta=meta[meta["test.id"].isin(set(d.test_id))]
    allowed=set(meta["bottle.id"])
    rows=[]
    with TextIOWrapper(verified(fetch(BASE+"biogas.csv"),HASHES["biogas.csv"]),encoding="utf-8") as src:
        for r in csv.DictReader(src):
            if int(r["bottle.id"]) in allowed and r["cvCH4"] not in ("","NA"):
                rows.append((int(r["bottle.id"]),float(r["time.d"]),float(r["cvCH4"])))
    bg=pd.DataFrame(rows,columns=["bottle.id","time","v"]).merge(
        meta[["test.id","bottle.id","substrate","m.inoc.vs","m.sub.vs"]],on="bottle.id")
    bg["day"]=bg.time.round().astype(int)
    blank=(bg[bg.substrate=="BK"].assign(bs=lambda x:x.v/x["m.inoc.vs"])
           .groupby(["test.id","day"]).bs.mean().rename("bs").reset_index())
    net=bg[bg.substrate!="BK"].merge(blank,on=["test.id","day"],how="left")
    net["net"]=(net.v-net["m.inoc.vs"]*net.bs)/net["m.sub.vs"]
    last=net.dropna(subset=["net"]).sort_values("day").groupby("bottle.id").tail(1)
    fin=last.groupby(["test.id","substrate"]).agg(plateau=("net","median"),final_day=("day","median")).reset_index()
    out=d[["test_id","substrate"]].merge(fin,left_on=["test_id","substrate"],right_on=["test.id","substrate"],how="left")
    if out.plateau.isna().any(): raise ValueError("Missing realised plateau")
    return out.plateau.to_numpy(),out.final_day.to_numpy()


def matched_trees():
    """Loading ExtraTrees given, in addition, the exact net and blank cells read by the odds model."""
    from .inventory import InventoryBench,inventory_grid
    from .benchmark import ROOT
    base=pd.read_csv(OUT/"development_features.csv").merge(pd.read_csv(ROOT/"data/development_loading.csv"),
                                                           on="bottle",validate="one_to_one")
    bench=InventoryBench(base); d=bench.d; q,isr=bench.q,bench.isr
    c2=np.maximum(q*(1-d.p6)-isr*(d.b100-d.b75),0.); c1=np.maximum(q*(d.p6-d.p4)-isr*(d.b75-d.b50),0.)
    e2=isr*np.maximum(d.b100-d.b75,0.); e1=isr*np.maximum(d.b75-d.b50,0.)
    bench.raw=np.column_stack([bench.raw,c2,c1,e2,e1,c2/q,c1/q])
    p,_=bench.crossfit({"loaded_extra_trees":inventory_grid()["loaded_extra_trees"]})
    p.assign(model="matched_extra_trees").to_csv(OUT/"odds_matched_trees_predictions.csv",index=False)


def diagnostics(workers=12):
    from .inventory import InventoryBench,inventory_grid
    from .benchmark import ROOT
    matched_trees()
    d=full_data()
    plateau,final_day=realised_plateau(d)
    jobs=[("censored_odds",f,n) for f in range(5) for n in (5,10)]
    with ProcessPoolExecutor(workers) as pool:
        size=pd.concat(pool.map(size_job,jobs),ignore_index=True)
        oracle=pd.concat(pool.map(oracle_job,[(f,plateau) for f in range(5)]),ignore_index=True)
    base=pd.read_csv(OUT/"development_features.csv").merge(pd.read_csv(ROOT/"data/development_loading.csv"),
                                                           on="bottle",validate="one_to_one")
    bench=InventoryBench(base)
    trees=[]
    for n in (5,10):
        p,_=bench.crossfit({"loaded_extra_trees":inventory_grid()["loaded_extra_trees"]},train_limit=n)
        trees.append(p.assign(training_labs=n))
    pd.concat([size,*trees],ignore_index=True).to_csv(OUT/"odds_size_predictions.csv",index=False)
    oracle.to_csv(OUT/"odds_oracle_predictions.csv",index=False)
    print("realised plateau final day median",np.median(final_day))


if __name__=="__main__":
    import sys
    diagnostics() if "diagnostics" in sys.argv else run()
