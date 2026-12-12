"""Assay registration and loss-matched specific-increment forecasts on the development cohort."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import SplineTransformer

from .benchmark import ROOT, OUT, grid, losses, weights
from .reference import ReferenceBench, full_data

DEST=OUT/"round3"
FEEDS=("CEL","SA","SB","SC","SD")
FRACTIONS=np.array([.25,.5,.75,1.])


def panels(d, readings):
    prefix=readings[readings.role=="prefix"]
    curves={b:(g.day.to_numpy(),g.gross_methane_ml.to_numpy())
            for b,g in prefix.sort_values("day").groupby("bottle")}
    result=np.full((len(d),len(FEEDS),len(FRACTIONS)),np.nan)
    loading=np.full((len(d),len(FEEDS)),np.nan)
    counts=np.zeros((len(d),len(FEEDS)))
    for k,r in enumerate(d.itertuples()):
        for f,sub in enumerate(FEEDS):
            candidates=d[(d.test_id==r.test_id)&(d.substrate==sub)]
            yields=[];ratios=[]
            for other in candidates.itertuples():
                t,v=curves[other.bottle]
                available=t<=r.a
                if available.sum()<2 or t[available][-1]<.75*r.a:
                    continue
                net=(np.interp(FRACTIONS*r.a,t[available],v[available])/other.feed_gvs
                     -other.inoc_gvs/other.feed_gvs*np.interp(FRACTIONS,[0.,.5,.75,1.],
                                                            [0.,r.b50,r.b75,r.b100]))
                yields.append(net)
                ratios.append(other.inoc_gvs/other.feed_gvs)
            if yields:
                result[k,f]=np.median(yields,axis=0)
                loading[k,f]=np.median(ratios)
                counts[k,f]=len(yields)
    return result,loading,counts


def families():
    return {
        "panel_clock":[(1,1,n) for n in (1,4,12)],
        "single_clock":[(1,0,n) for n in (1,4,12)],
        "panel_fixed_clock":[(0,1,n) for n in (1,4,12)],
        "specific_trees":[(leaf,log) for leaf in (2,8,24) for log in (0,1)],
        "specific_boost":[(depth,loss) for depth in (3,5) for loss in ("MAE","RMSE")],
        "panel_trees":grid()["extra_trees"],
        "panel_boost":grid()["catboost"],
        "panel_specific_trees":[(leaf,log) for leaf in (2,8,24) for log in (0,1)],
        "panel_specific_boost":[(depth,loss) for depth in (3,5) for loss in ("MAE","RMSE")],
        "specific_spline":[(knots,pen,interact) for knots in (3,5) for pen in (.001,.01,.1)
                           for interact in (0,1)],
    }


class PanelBench(ReferenceBench):
    def __init__(self,d,readings=None):
        super().__init__(d)
        if readings is None: readings=pd.read_csv(ROOT/"data/development_readings.csv")
        self.panel,self.loading,self.panel_count=panels(self.d,readings)
        context=np.column_stack([self.panel.reshape(len(d),-1),self.loading,self.panel_count,
                                self.panel[:,:,-1]/self.q[:,None]])
        self.standard_raw=self.raw.copy()
        self.panel_raw=np.column_stack([self.raw,np.nan_to_num(context,nan=0.)])
        rates=np.maximum(0,(1-self.d.p6.to_numpy())*4*self.q/self.d.a)
        self.simple=np.column_stack([np.log(self.q/350),np.log(self.isr),
                                     np.log(.1+rates),self.d.p4,self.d.p6,
                                     self.b/self.q,self.cur/350])
        self.simple=np.nan_to_num(self.simple,nan=0.)
        self.registration_cache={}
        self.pair_cache={}
        self._prepare_donors(readings)

    def _prepare_donors(self,readings):
        curves={b:(r.day.to_numpy(),r.gross_methane_ml.to_numpy()) for b,r in
                readings.sort_values("day").groupby("bottle")}
        self.donor_curves={}
        for test,rows in self.d.groupby("test_id"):
            channels={}
            for sub,g in rows.groupby("substrate"):
                channels[sub]=[(curves[r.bottle][0],curves[r.bottle][1]/r.feed_gvs,
                                r.inoc_gvs/r.feed_gvs,r.a,r.b50,r.b75,r.b100)
                               for r in g.itertuples()]
            self.donor_curves[test]=channels

    def donor(self,test,sub,times):
        values=[]
        for t,v,isr,a,b50,b75,b100 in self.donor_curves[test].get(sub,[]):
            if times[-1]>t[-1]+1e-10: continue
            blank=np.interp(np.minimum(times,a),[0,.5*a,.75*a,a],[0,b50,b75,b100])
            blank+=np.maximum(0,times-a)*(b100-b50)/(.5*a)
            values.append(np.interp(times,t,v)-isr*blank)
        return np.median(values,axis=0) if values else None

    def pair(self,a,test,clock,shared):
        key=(a,test,clock,shared)
        if key in self.pair_cache: return self.pair_cache[key]
        r=self.d.iloc[a]
        choices=[]
        for speed in ((.35,.5,.7,1.,1.4) if clock else (1.,)):
            if not clock:
                endpoints=[v[0][-1] for v in self.donor_curves[test].get(r.substrate,[])]
                if not endpoints: continue
                speed=min(speed,max(endpoints)/(r.a+r.h))
            target=self.donor(test,r.substrate,np.r_[FRACTIONS*r.a,r.a+r.h]*speed)
            if target is None: continue
            observed=[];predicted=[]
            for sub in (FEEDS if shared else (r.substrate,)):
                obs=self.panel[a,FEEDS.index(sub)]
                if not np.isfinite(obs).all(): continue
                pred=self.donor(test,sub,FRACTIONS*r.a*speed)
                if pred is None: continue
                scale=max(10.,abs(obs[-1]))
                observed.extend(obs/scale);predicted.extend(pred/scale)
            if not observed: continue
            obs=np.asarray(observed);pred=np.asarray(predicted)
            mult=np.clip(np.dot(obs,pred)/max(np.dot(pred,pred),1e-10),.1,10.)
            err=np.mean((obs-mult*pred)**2)+.02*np.log(mult)**2
            out=max(0.,(mult*(target[-1]-target[-2])+self.blankrate[a]*r.h)/self.q[a])
            choices.append((err,out))
        result=min(choices) if choices else None
        self.pair_cache[key]=result
        return result

    def registered(self,i,j,clock,shared,n):
        key=(tuple(i),tuple(j),clock,shared)
        if key not in self.registration_cache:
            train=self.d.iloc[i]
            tests=train.groupby("test_id").lab.first()
            if set(self.d.lab.iloc[j])&set(train.lab): raise ValueError("Donor laboratory leakage")
            records=[]
            for a in j:
                fits=[]
                for test,lab in tests.items():
                    val=self.pair(a,test,clock,shared)
                    if val is not None: fits.append((lab,*val))
                if not fits: raise ValueError(f"No registered donor for bottle {self.d.bottle.iloc[a]}")
                f=pd.DataFrame(fits,columns=["lab","error","pred"]).sort_values("error").drop_duplicates("lab")
                records.append(f.pred.to_numpy())
            self.registration_cache[key]=records
        return np.array([np.median(v[:n]) for v in self.registration_cache[key]])

    def predict(self,name,p,i,j):
        if name in ("panel_clock","single_clock","panel_fixed_clock"):
            return self.registered(i,j,*p)
        self.raw=self.panel_raw if name.startswith("panel_") else self.standard_raw
        if name in ("panel_trees","panel_boost"):
            return super().predict("ref_"+("extra_trees" if name=="panel_trees" else "catboost"),p,i,j)
        if name=="specific_spline":
            knots,pen,interact=p
            spline=SplineTransformer(n_knots=knots,degree=2,include_bias=False,extrapolation="linear")
            X=spline.fit_transform(self.simple[i]);Z=spline.transform(self.simple[j])
            sub=self.d.substrate.to_numpy();labels=np.unique(sub[i])
            ci=(sub[i,None]==labels).astype(float);cj=(sub[j,None]==labels).astype(float)
            if interact:
                X=np.column_stack([X,(X[:,:,None]*ci[:,None,:]).reshape(len(i),-1)])
                Z=np.column_stack([Z,(Z[:,:,None]*cj[:,None,:]).reshape(len(j),-1)])
            X=np.column_stack([X,ci]);Z=np.column_stack([Z,cj])
            fit=QuantileRegressor(quantile=.5,alpha=pen,solver="highs").fit(
                X,self.y[i]*self.q[i]/350,sample_weight=weights(self.d.iloc[i])*350/self.q[i])
            return np.maximum(0.,fit.predict(Z)*350/self.q[j])
        if name in ("specific_trees","panel_specific_trees","specific_boost","panel_specific_boost"):
            X,Z=self.design(i,j)
            amount=self.y[i]*self.q[i]/350
            w=weights(self.d.iloc[i])
            if name.endswith("trees"):
                leaf,log=p
                model=ExtraTreesRegressor(n_estimators=160,min_samples_leaf=leaf,n_jobs=1,random_state=2026)
                target=np.log1p(amount) if log else amount
                w=w*(350/self.q[i])**2
                out=model.fit(X,target,sample_weight=w/w.mean()).predict(Z)
                out=np.expm1(out) if log else out
            else:
                depth,loss=p
                w=w*(350/self.q[i])**(1 if loss=="MAE" else 2)
                model=CatBoostRegressor(iterations=160,depth=depth,learning_rate=.05,loss_function=loss,
                                        thread_count=1,random_seed=2026,verbose=False,allow_writing_files=False)
                out=model.fit(X,amount,sample_weight=w/w.mean()).predict(Z)
            return np.maximum(0.,out*350/self.q[j])
        raise ValueError(name)


def run(selected):
    DEST.mkdir(exist_ok=True)
    model=PanelBench(full_data())
    for name,options in families().items():
        if selected and name not in selected: continue
        start=perf_counter()
        pred,setting=model.crossfit({name:options})
        pred.to_csv(DEST/f"{name}_predictions.csv",index=False)
        setting.to_csv(DEST/f"{name}_settings.csv",index=False)
        print(f"{name}: {losses(pred).mean().item():.6f}; {perf_counter()-start:.1f}s",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("models",nargs="*")
    args=parser.parse_args()
    if set(args.models)-set(families()): parser.error("Unknown model")
    run(args.models)
