"""A substrate/catalyst resistance law with an exactly invertible reaction clock."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import odds
from .benchmark import OUT,folds,losses,weights
from .reference import full_data
from .reserve_update import conditional_plateaus

DEST=OUT/"round3"


def resistance_increment(R,u,c2,c1,h,cell,eta,trend=0.,floor=None):
    R=np.maximum(R,odds.EPS);u=np.maximum(u,odds.EPS)
    old=np.maximum(u-c2,odds.EPS);older=np.maximum(old-c1,odds.EPS)
    late=np.log1p(c2/R)+eta*np.log(u/old)
    early=np.log1p(c1/(R+c2))+eta*np.log(old/older)
    if trend:
        ratio=np.where((late>1e-9)&(early>1e-9),np.log(np.maximum(late,1e-12)/np.maximum(early,1e-12)),0.)
        late*=np.exp(trend*np.clip(ratio,-3,3))
    if floor is not None: late=np.maximum(late,floor*cell)
    target=late*h/cell
    lo=np.zeros_like(R);hi=np.ones_like(R)
    # The reaction clock is strictly increasing in the fraction of reserve consumed.
    for _ in range(38):
        f=(lo+hi)/2
        clock=-np.log1p(-f)+eta*np.log1p(R*f/u)
        lo=np.where(clock<target,f,lo)
        hi=np.where(clock<target,hi,f)
    return R*(lo+hi)/2


def predict(theta,plateau,p):
    base=np.clip(theta[:5],odds.LOWER,odds.UPPER)
    lc,lb,lf,gt,ls=base
    shape=np.exp(np.clip(theta[5:],-3,3))
    eta=shape[p.sub] if len(shape)==5 else shape[0]
    B=conditional_plateaus(plateau[p.sub],p.z,np.exp(ls),np.array([.5]))[:,0]
    sub=resistance_increment(B-p.z,p.z+np.exp(lc),p.c2,p.c1,p.h,p.cell,eta,gt,np.exp(lf))
    blank=p.isr*odds.continuation(np.exp(lb)*p.b100,np.full(p.n,np.inf),p.e2,p.e1,p.h,p.cell)
    return np.maximum(0.,(sub+blank)/p.q)


def fit(d,i,name,rounds=4):
    n=5 if name=="feed_resistance" else 1
    p=odds.Prefix(d,i)
    theta=np.r_[odds.START,np.zeros(n)]
    lo=np.r_[odds.LOWER,[-3.]*n];hi=np.r_[odds.UPPER,[3.]*n]
    B=odds.PLATEAU_START.copy()
    w=weights(d.iloc[i]);w=w/w.sum()
    def objective(t,cap):
        return np.sum(w*abs(predict(t,cap,p)[i]-p.y[i]))
    iterations=0
    for _ in range(rounds):
        for s in range(5):
            risks=[]
            for cap in odds.PLATEAU_GRID:
                b=B.copy();b[s]=cap
                risks.append(objective(theta,b))
            B[s]=odds.PLATEAU_GRID[np.argmin(risks)]
        solution=minimize(lambda t:objective(t,B),theta,method="Nelder-Mead",bounds=list(zip(lo,hi)),
                          options={"xatol":1e-3,"fatol":1e-7,"maxiter":4000})
        if not solution.success: raise RuntimeError(f"{name} did not converge: {solution.message}")
        theta=solution.x;iterations+=solution.nit
    return theta,B,p,objective(theta,B),iterations


def run(names):
    DEST.mkdir(exist_ok=True);d=full_data()
    for name in names:
        start=perf_counter();rows=[];settings=[]
        for fold,held in enumerate(folds(d.lab,5)):
            i=np.flatnonzero(~held);j=np.flatnonzero(held)
            theta,B,p,loss,nit=fit(d,i,name)
            pred=predict(theta,B,p)
            rows.append(d.iloc[j][["bottle","test_id","lab","study","substrate","anchor","gain"]].assign(
                model=name,fold=fold,pred=pred[j]))
            settings.append(dict(model=name,fold=fold,theta=str(tuple(theta.tolist())),plateau=str(tuple(B.tolist())),
                                 training_loss=loss,iterations=nit))
            print(name,fold,loss,theta[5:],flush=True)
        pred=pd.concat(rows,ignore_index=True)
        pred.to_csv(DEST/f"{name}_predictions.csv",index=False)
        pd.DataFrame(settings).to_csv(DEST/f"{name}_settings.csv",index=False)
        print(f"{name}: {losses(pred).mean().item():.6f}; {perf_counter()-start:.1f}s",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("models",nargs="*",default=["resistance_odds","feed_resistance"])
    args=parser.parse_args()
    if set(args.models)-{"resistance_odds","feed_resistance"}: parser.error("Unknown model")
    run(args.models)
