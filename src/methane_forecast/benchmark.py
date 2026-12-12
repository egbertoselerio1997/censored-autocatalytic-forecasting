"""Laboratory-grouped development benchmark for reported first-week methane curves."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.optimize import least_squares
from scipy.special import expit
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results"
ALPHAS = (.25, .375, .5)
PORTABLE_FIELDS = (*[f"p{i}" for i in range(8)], "a", "h", "gap", "count", "log_anchor", "recent",
                   "first_order", "gompertz", *[f"{s}{k}" for k in range(3) for s in ("lo","hi","tan")])


def bracket(time, vol, end, alpha):
    a, A = time[-1], vol[-1]
    h = end - a
    if not (a > 0 and A > 0 and h > 0 and 0 < alpha <= .5):
        raise ValueError("Invalid origin, horizon, or window fraction")
    m = int(np.ceil(h / (alpha * a) - 1e-12))
    width = h/m
    x, y = np.interp([a-2*width, a-width], time, vol)
    d, s = max(0., (y-x)/A), max(0., (A-y)/A)
    tangent = m*s
    if s > d:
        return tangent, tangent + (s-d)*m*(m+1)/2, True, tangent
    q = s/d if d else 0.
    return d*sum(q**j for j in range(2, m+2)), tangent, False, tangent


def kinetic(time, vol, end, family):
    a, A = time[-1], vol[-1]
    # Fixed-grid residuals prevent more densely recorded parts from dominating the fit.
    u = np.linspace(0, 1, 17)
    prefix = (np.interp(a*u, time, vol)-vol[0])/A
    def curve(t, par):
        cap, k = par[:2]
        if family == "first_order":
            return -cap*np.expm1(-k*t)
        loc = par[2]
        if family == "logistic":
            return cap*(expit(k*(t-loc))-expit(-k*loc))
        def sigmoid(v):
            return np.exp(-np.exp(np.clip(-k*(v-loc), -40, 40)))
        return cap*(sigmoid(t)-sigmoid(0))
    if family == "first_order":
        starts, bounds = [(2., .7)], ([.0001, .001], [100., 40.])
    else:
        starts, bounds = [(2., 2., c) for c in (.15, .85)], ([.0001,.05,-2.], [100.,40.,3.])
    fits = [least_squares(lambda p: curve(u,p)-prefix, p, bounds=bounds, max_nfev=500)
            for p in starts]
    converged = [f for f in fits if f.success]
    if not converged:
        # Continue from the same prefix-only fits on difficult, nearly flat curves.
        retries = [least_squares(lambda p: curve(u,p)-prefix, f.x, bounds=bounds,
                                 max_nfev=5000) for f in fits]
        converged = [f for f in retries if f.success]
    if not converged:
        raise RuntimeError(f"No {family} fit converged")
    par = min(converged, key=lambda fit: fit.cost).x
    return max(0., curve(end/a, par)-curve(1., par))


def features(time, vol, end):
    time, vol = np.asarray(time), np.asarray(vol)
    if (time[0] != 0 or np.any(np.diff(time)<=0) or not np.isfinite(vol).all()
            or not np.isfinite(time).all() or vol[-1] <= 0):
        raise ValueError("A finite prefix with measured day zero and positive anchor is required")
    a,A = time[-1],vol[-1]
    frac = np.interp(a*np.arange(9)/8,time,vol)/A
    f = {f"p{i}":v for i,v in enumerate(frac[:-1])}
    f.update(a=a,h=end-a, count=np.log(len(time)), gap=time[-1]-time[-2],
             log_anchor=np.log(A), recent=max(0.,(end-a)*(vol[-1]-vol[-2])/(time[-1]-time[-2])/A))
    for k, alpha in enumerate(ALPHAS):
        l,u,acc,tan = bracket(time,vol,end,alpha)
        f.update({f"lo{k}":l, f"hi{k}":u, f"acc{k}":float(acc), f"tan{k}":tan})
    for name in ("first_order","gompertz"):
        f[name] = kinetic(time, vol, end, name)
    return f


def dataset(partition="development", readings=None):
    c = pd.read_csv(ROOT/"data/archive_cohort.csv").query("partition == @partition").set_index("bottle")
    r = pd.read_csv(ROOT/"data/development_readings.csv") if readings is None else readings
    if set(c.index)!=set(r.bottle) or c.lab.nunique()!={"development":22,"reserved":12}[partition]:
        raise ValueError("Cohort mismatch")
    rows = []
    for b,g in r.groupby("bottle"):
        info = c.loc[b]
        p = g[g.role=="prefix"].sort_values("day")
        t = g[g.role=="target"]
        if len(t)!=1 or p.day.max()!=info.anchor_day or t.day.iloc[0]!=info.target_day or p.day.max()>7:
            raise ValueError(f"Bad experiment keys for bottle {b}")
        v = p.gross_methane_ml.to_numpy()
        if v[-1]<=0:
            raise ValueError(f"Undefined fractional target for bottle {b}")
        time = p.day.to_numpy()
        carried = time[0] > 0 and partition == "reserved"
        if carried:
            time, v = np.r_[0., time], np.r_[v[0], v]
        f = features(time, v, info.target_day)
        if partition == "reserved":
            f["carried_origin"] = carried
            f["logistic"] = kinetic(time, v, info.target_day, "logistic")
        rows.append(dict(**info.to_dict(),bottle=b,anchor=v[-1],gain=t.gross_methane_ml.iloc[0]/v[-1]-1,**f))
    return pd.DataFrame(rows)


def weights(d):
    labtests = d.groupby("lab").test_id.transform("nunique")
    recipes = d.groupby(["lab","test_id"]).substrate.transform("nunique")
    bottles = d.groupby(["lab","test_id","substrate"]).bottle.transform("size")
    return (1/(labtests*recipes*bottles)).to_numpy()


def wmedian(x, w):
    order = np.argsort(x,kind="stable")
    return np.asarray(x)[order[np.searchsorted(np.cumsum(w[order]), .5*w.sum())]]


def folds(labs, n):
    ids = sorted(set(labs),key=lambda lab: hashlib.sha256(f"curve-fold:{lab}".encode()).digest())
    return [np.isin(labs,ids[i::n]) for i in range(n)]


def grid():
    return {
        "persistence":[()], "last_secant":[()], "first_order":[()], "gompertz":[()],
        "substrate_median":[()], "tangent":[(k,) for k in range(3)],
        "single_decay":[(k,) for k in range(3)], "upper_bound":[(k,) for k in range(3)],
        "moment_bridge":[(k,) for k in range(3)], "bridge_no_accel":[(k,) for k in range(3)],
        "duration_transfer":[(k,n,c) for k in range(3) for n in (4,12,32) for c in (0,1)],
        "direct_analog":[(0,n,c) for n in (4,12,32) for c in (0,1)],
        "ridge":[(a,log) for a in (.01,.1,1.,10.) for log in (0,1)],
        "extra_trees":[(leaf,log) for leaf in (2,8,24) for log in (0,1)],
        "xgboost":[(depth,log) for depth in (2,4,6) for log in (0,1)],
        "catboost":[(depth,log) for depth in (3,5) for log in (0,1)],
    }


class Bench:
    def __init__(self, d):
        self.d=d.reset_index(drop=True)
        self.y=self.d.gain.to_numpy()
        self.raw=self.d[list(PORTABLE_FIELDS)].to_numpy()
        self.cat=self.d[["substrate","method.biogas","method.comp"]].fillna("unspecified").to_numpy(str)

    def design(self,i,j):
        codes=[np.unique(self.cat[i,k]) for k in range(self.cat.shape[1])]
        def x(rows):
            return np.column_stack([self.raw[rows], *[(self.cat[rows,k,None]==v).astype(float)
                                                     for k,v in enumerate(codes)]])
        return x(i),x(j)

    def predict(self,name,p,i,j):
        d,y=self.d,self.y
        w=weights(d.iloc[i])
        def val(key,idx):
            return d[key].to_numpy()[idx]
        if name=="persistence": return np.zeros(len(j))
        if name in ("first_order","gompertz","last_secant"):
            return val("recent" if name=="last_secant" else name,j)
        if name=="substrate_median":
            return np.array([wmedian(y[i][m],w[m]) if m.any() else wmedian(y[i],w)
                for s in val("substrate",j) for m in [val("substrate",i)==s]])
        if name in ("tangent","single_decay","upper_bound","moment_bridge","bridge_no_accel"):
            k,=p
            lo,hi,acc=[d[f"{s}{k}"].to_numpy() for s in ("lo","hi","acc")]
            if name=="tangent": return val(f"tan{k}",j)
            if name=="single_decay": return lo[j]
            if name=="upper_bound": return hi[j]
            width=hi-lo
            pred=lo[j].copy()
            for regime in (0,1):
                mask=(acc[i]==regime)&(width[i]>1e-12)
                if mask.any() and (name!="bridge_no_accel" or regime==0):
                    ii=i[mask]
                    theta=np.clip(wmedian((y[ii]-lo[ii])/width[ii],w[mask]*width[ii]),0,1)
                    pred+=theta*width[j]*(acc[j]==regime)
            return pred
        if name in ("duration_transfer","direct_analog"):
            k,n,chem=p
            shape=d[[f"p{i}" for i in range(1,8)]].to_numpy()
            dist=np.mean((shape[j,None]-shape[i][None,:])**2,axis=2)
            dist+=.04*((val("h",j)[:,None]/val("a",j)[:,None])-(val("h",i)/val("a",i)))**2
            if chem: dist+=.04*(val("substrate",j)[:,None]!=val("substrate",i))
            scale=(.9*d[f"tan{k}"]+.1*d.h/d.a).to_numpy() if name=="duration_transfer" else np.ones(len(d))
            # One nearest bottle per training lab prevents a replicate-rich lab filling the neighborhood.
            groups=[np.flatnonzero(val("lab",i)==lab) for lab in np.unique(val("lab",i))]
            nearest=np.column_stack([g[dist[:,g].argmin(axis=1)] for g in groups])
            dd=np.take_along_axis(dist,nearest,axis=1)
            n=min(n,len(groups))
            ix=np.take_along_axis(nearest,np.argsort(dd,axis=1)[:,:n],axis=1)
            return np.maximum(0.,scale[j]*np.median((y[i]/scale[i])[ix],axis=1))
        X,Z=self.design(i,j)
        a,log=p
        target=np.log1p(y[i]) if log else y[i]
        w=w/w.mean()
        if name=="ridge":
            scaler=StandardScaler().fit(X,sample_weight=w)
            model=Ridge(alpha=len(i)*a).fit(scaler.transform(X),target,sample_weight=w)
            out=model.predict(scaler.transform(Z))
        else:
            if name=="extra_trees":
                model=ExtraTreesRegressor(n_estimators=160,min_samples_leaf=a,n_jobs=1,random_state=2026)
            elif name=="xgboost":
                model=XGBRegressor(n_estimators=160,max_depth=a,learning_rate=.05,tree_method="hist",
                                   n_jobs=1,random_state=2026)
            elif name=="catboost":
                model=CatBoostRegressor(iterations=160,depth=a,learning_rate=.05,thread_count=1,
                                        verbose=False,allow_writing_files=False,random_seed=2026)
            else: raise ValueError(name)
            out=model.fit(X,target,sample_weight=w).predict(Z)
        return np.maximum(0.,np.expm1(out) if log else out)

    def crossfit(self, families, train_limit=None):
        rows=[]; settings=[]
        labs=self.d.lab.to_numpy()
        for fold,held in enumerate(folds(labs,5)):
            train=np.flatnonzero(~held); test=np.flatnonzero(held)
            if train_limit is not None:
                order=sorted(set(labs[train]),key=lambda v:hashlib.sha256(f"size:{v}".encode()).digest())
                train=train[np.isin(labs[train],order[:train_limit])]
            inner=[(train[~m],train[m]) for m in folds(labs[train],4)]
            for name,options in families.items():
                def risk(p):
                    err=[];ws=[]
                    for ix,jx in inner:
                        err.extend(abs(self.predict(name,p,ix,jx)-self.y[jx]));ws.extend(weights(self.d.iloc[jx]))
                    return np.average(err,weights=ws)
                best=min(options,key=risk) if len(options)>1 else options[0]
                pred=self.predict(name,best,train,test)
                if not np.isfinite(pred).all(): raise ValueError(f"Nonfinite {name} forecast")
                settings.append((fold,name,str(best),len(set(labs[train]))))
                rows.append(self.d.iloc[test][["bottle","test_id","lab","study","substrate","anchor","gain"]]
                            .assign(fold=fold,model=name,pred=pred))
        return pd.concat(rows,ignore_index=True),pd.DataFrame(settings,columns=["fold","model","setting","n_labs"])


def run():
    OUT.mkdir(exist_ok=True)
    d=dataset()
    d.to_csv(OUT/"development_features.csv",index=False)
    pred,settings=Bench(d).crossfit(grid())
    pred.to_csv(OUT/"predictions.csv",index=False);settings.to_csv(OUT/"settings.csv",index=False)
    print(losses(pred).mean().sort_values().to_string())


def losses(pred):
    df=pred.assign(error=abs(pred.pred-pred.gain))
    return (df.groupby(["model","lab","test_id","substrate"]).error.mean()
            .groupby(["model","lab","test_id"]).mean().groupby(["model","lab"]).mean().unstack("model"))


if __name__=="__main__":
    run()
