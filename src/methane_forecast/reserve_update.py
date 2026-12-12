"""Condition a population reserve on observed log-odds curvature before forecasting."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtri_exp

from . import odds
from .benchmark import OUT, folds, losses, weights
from .reference import full_data

DEST=OUT/"round3"
PARAMS=(*odds.PARAMS,"log_curvature_sd","curvature_mean")
LOW=np.r_[odds.LOWER,-3.,-2.]
HIGH=np.r_[odds.UPPER,2.,2.]
START=np.r_[odds.START,-.3,0.]
NODES=(np.arange(21)+.5)/21


def conditional_plateaus(median,z,spread,nodes):
    cut=(np.log(np.maximum(z,1e-6))-np.log(median))/spread
    tail=log_ndtr(-cut)
    normal=-ndtri_exp(tail[:,None]+np.log1p(-nodes)[None,:])
    return median[:,None]*np.exp(spread*normal)


def curvature_forecast(theta,plateau,p,condition=True,center=True,return_plateau=False):
    theta=np.clip(theta,LOW,HIGH)
    lc,lb,lf,gt,ls,lt,mu=theta
    if not center: mu=0.
    B=conditional_plateaus(plateau[p.sub],p.z,np.exp(ls),NODES)
    u=np.maximum(p.z+np.exp(lc),odds.EPS)
    R=np.maximum(B-p.z[:,None],odds.EPS)
    u2=np.maximum(u-p.c2,odds.EPS);u1=np.maximum(u2-p.c1,odds.EPS)
    late=np.log1p(p.c2[:,None]/R)+np.log(u/u2)[:,None]
    early=np.log1p(p.c1[:,None]/(R+p.c2[:,None]))+np.log(u2/u1)[:,None]
    valid=(late>1e-9)&(early>1e-9)
    curvature=np.log(np.maximum(late,1e-9)/np.maximum(early,1e-9))
    logw=-.5*((curvature-mu)/np.exp(lt))**2 if condition else np.zeros_like(B)
    logw=np.where(valid,logw,0.)
    w=np.exp(logw-logw.max(axis=1,keepdims=True))
    w/=w.sum(axis=1,keepdims=True)
    # Interpolate the conditional median in prior-quantile coordinates instead of snapping to a node.
    locations=np.cumsum(w,axis=1)-w/2
    uq=np.array([np.interp(.5,c,NODES) for c in locations])
    cut=(np.log(np.maximum(p.z,1e-6))-np.log(plateau[p.sub]))/np.exp(ls)
    median=plateau[p.sub]*np.exp(np.exp(ls)*-ndtri_exp(log_ndtr(-cut)+np.log1p(-uq)))
    sub=odds.continuation(median-p.z,u,p.c2,p.c1,p.h,p.cell,gt,np.exp(lf))
    blank=p.isr*odds.continuation(np.exp(lb)*p.b100,np.full(p.n,np.inf),p.e2,p.e1,p.h,p.cell)
    pred=np.maximum(0.,(sub+blank)/p.q)
    return (pred,median) if return_plateau else pred


def fit(d,i,name,rounds=4):
    p=odds.Prefix(d,i)
    condition=name!="stable_prior_odds"
    center=name=="curvature_odds"
    theta=START.copy(); plateau=odds.PLATEAU_START.copy()
    w=weights(d.iloc[i]);w=w/w.sum()
    free=np.r_[np.ones(5,dtype=bool),condition,center]
    def objective(t,B):
        return np.sum(w*abs(curvature_forecast(t,B,p,condition,center)[i]-p.y[i]))
    reports=[]
    for _ in range(rounds):
        for s in range(len(plateau)):
            choices=[]
            for b in odds.PLATEAU_GRID:
                B=plateau.copy();B[s]=b
                choices.append(objective(theta,B))
            plateau[s]=odds.PLATEAU_GRID[np.argmin(choices)]
        def fun(x):
            t=theta.copy();t[free]=x
            return objective(t,plateau)
        solution=minimize(fun,theta[free],method="Nelder-Mead",bounds=list(zip(LOW[free],HIGH[free])),
                          options={"xatol":1e-3,"fatol":1e-7,"maxiter":2500})
        if not solution.success:
            raise RuntimeError(f"{name} optimizer failed: {solution.message}")
        theta[free]=solution.x
        reports.append(solution.nit)
    return theta,plateau,p,objective(theta,plateau),sum(reports)


def run(names):
    DEST.mkdir(exist_ok=True)
    d=full_data()
    for name in names:
        rows=[];settings=[];start=perf_counter()
        for fold,held in enumerate(folds(d.lab,5)):
            i=np.flatnonzero(~held);j=np.flatnonzero(held)
            theta,B,p,loss,nit=fit(d,i,name)
            pred,median=curvature_forecast(theta,B,p,name!="stable_prior_odds",name=="curvature_odds",True)
            rows.append(d.iloc[j][["bottle","test_id","lab","study","substrate","anchor","gain"]].assign(
                model=name,fold=fold,pred=pred[j],conditional_plateau=median[j]))
            settings.append(dict(model=name,fold=fold,**dict(zip(PARAMS,theta)),
                                 **dict(zip(["plateau_"+s for s in odds.SUBSTRATES],B)),
                                 training_loss=loss,iterations=nit))
            print(name,fold,loss,flush=True)
        pred=pd.concat(rows,ignore_index=True)
        pred.to_csv(DEST/f"{name}_predictions.csv",index=False)
        pd.DataFrame(settings).to_csv(DEST/f"{name}_settings.csv",index=False)
        print(f"{name}: {losses(pred).mean().item():.6f}; {perf_counter()-start:.1f}s",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("models",nargs="*",default=["curvature_odds","curvature_centered","stable_prior_odds"])
    args=parser.parse_args()
    if set(args.models)-{"curvature_odds","curvature_centered","stable_prior_odds"}:
        parser.error("Unknown reserve model")
    run(args.models)
