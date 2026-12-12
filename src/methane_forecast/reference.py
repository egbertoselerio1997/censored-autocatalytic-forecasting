"""Use co-run cellulose prefixes as local standards in a two-balance forecast."""

import numpy as np
import pandas as pd
import truststore

from .audit_datasets import BASE,HASHES,fetch,verified
from .benchmark import OUT,ROOT,grid,losses
from .inventory import InventoryBench,balance,prefix_volumes


def prepare_reference():
    truststore.inject_into_ssl()
    c=pd.read_csv(ROOT/"data/archive_cohort.csv").query("partition=='development'").merge(
        pd.read_csv(ROOT/"data/development_loading.csv"),on="bottle",validate="one_to_one")
    meta=pd.read_csv(verified(fetch(BASE+"bottles.csv"),HASHES["bottles.csv"]))
    ref=meta[(meta.substrate=="CEL")&meta["test.id"].isin(c.test_id)]
    raw=prefix_volumes(ref["bottle.id"]).merge(ref,on="bottle.id",validate="many_to_one")
    lib={k:[(b,g["time.d"].to_numpy(),g.cvCH4.to_numpy(),g["m.sub.vs"].iloc[0],g["m.inoc.vs"].iloc[0])
            for b,g in v.sort_values("time.d").groupby("bottle.id")] for k,v in raw.groupby("test.id")}
    rows=[]
    for r in c.itertuples():
        a=r.anchor_day; samples=[]
        for b,t,y,s,m in lib.get(r.test_id,[]):
            valid=t<=a
            if b==r.bottle or valid.sum()<2 or not (s>0 and t[valid][0]<=a/2 and t[valid][-1]>=.75*a):
                continue
            vals=(np.interp(a*np.array([.5,.75,1.]),t[valid],y[valid])-m*np.array([r.b50,r.b75,r.b100]))/s
            if vals[-1]>0: samples.append(vals)
        # A missing standard is explicitly uncalibrated (unit multiplier in transport).
        vals=np.median(samples,axis=0) if samples else np.full(3,np.nan)
        rows.append((r.bottle,len(samples),*vals))
    return pd.DataFrame(rows,columns=["bottle","n_reference","c50","c75","c100"])


def standard_grid():
    return {
        "standard_transport":[(r,e,n) for r in (0.,.3,.7,1.) for e in (0.,.5,1.) for n in (4,32)],
        "standard_current":[(r,0.,n) for r in (0.,.3,.7,1.) for n in (4,32)],
        "standard_terminal":[(0.,e,n) for e in (0.,.5,1.) for n in (4,32)],
        "standard_gain":[(1.,e,n) for e in (0.,.5,1.) for n in (4,32)],
        **{"ref_"+k:grid()[k] for k in ("extra_trees","ridge","catboost","xgboost")},
        "ratio_ridge":grid()["ridge"], "ratio_boost":grid()["catboost"],
    }


class ReferenceBench(InventoryBench):
    def __init__(self,d):
        super().__init__(d)
        self.has=d.n_reference.to_numpy()>0
        h=d.h.to_numpy()
        self.cur=d.c100.to_numpy()
        self.drift=np.maximum(0,(d.c100-d.c50).to_numpy()*2*h/d.a.to_numpy())
        self.refs={}
        X=np.column_stack([self.cur,self.drift,d.c50,d.c75,d.n_reference,
                           (self.q-self.b)/self.cur,self.cur/self.q,self.drift/self.q])
        self.raw=np.column_stack([self.raw,np.nan_to_num(X,nan=0.)])

    def reference_fields(self,i,j,e):
        key=(tuple(i),tuple(j),e)
        if key in self.refs: return self.refs[key]
        d=self.d
        u=self.cur+e*self.drift
        ref=u.copy()
        # Missing standards use the training median, never a validation or test outcome.
        center=np.median(u[i][self.has[i]])
        if not np.isfinite(center) or center<=0: raise ValueError("No positive reference scale in training")
        ref[~self.has]=center
        z=(self.q-self.b)/ref
        h=d.h.to_numpy()
        delta=(self.q[i]*self.y[i]-self.blankrate[i]*h[i])/ref[i]
        shape=d[[f"p{k}" for k in range(1,8)]].to_numpy()
        dist=np.mean((shape[j,None]-shape[i][None,:])**2,axis=2)+(z[j,None]-z[i][None,:])**2
        sub=d.substrate.to_numpy();labs=d.lab.to_numpy()
        nb=[]
        for k,target in enumerate(j):
            pool=np.flatnonzero(sub[i]==sub[target])
            if not len(pool): pool=np.arange(len(i))
            found=[]
            for lab in np.unique(labs[i[pool]]):
                v=pool[labs[i[pool]]==lab];found.append(v[np.argmin(dist[k,v])])
            nb.append(np.array(found)[np.argsort(dist[k,found])])
        res=(ref,z,delta,nb);self.refs[key]=res
        return res

    def predict(self,name,p,i,j):
        if name.startswith("ref_"):
            return super().predict("loaded_"+name.removeprefix("ref_"),p,i,j)
        if name in ("ratio_ridge","ratio_boost"):
            ref,z,_,_=self.reference_fields(i,j,.5);h=self.d.h.to_numpy()
            y=self.y
            try:
                self.y=np.full_like(y,np.nan)
                self.y[i]=np.maximum(0.,z[i]+(self.q[i]*y[i]-self.blankrate[i]*h[i])/ref[i])
                terminal=super().predict("loaded_"+("ridge" if name=="ratio_ridge" else "catboost"),p,i,j)
            finally: self.y=y
            return np.maximum(0.,((terminal-z[j])*ref[j]+self.blankrate[j]*h[j])/self.q[j])
        if name not in ("standard_transport","standard_current","standard_terminal","standard_gain"):
            return super().predict(name,p,i,j)
        r,e,n=p
        ref,z,delta,nb=self.reference_fields(i,j,e)
        h=self.d.h.to_numpy()
        length=min(n,max(map(len,nb)))
        inds=np.array([np.pad(v[:length],(0,max(0,length-len(v))),mode="edge") for v in nb])
        valid=np.array([np.arange(length)<len(v) for v in nb])
        trans=balance(z[j,None],z[i[inds]],delta[inds],h[j,None],h[i[inds]],r)
        return np.maximum(0.,(np.nanmedian(np.where(valid,trans,np.nan),axis=1)*ref[j]
                              +self.blankrate[j]*h[j])/self.q[j])


def full_data():
    d=pd.read_csv(OUT/"development_features.csv")
    for stem in ("loading","reference"):
        d=d.merge(pd.read_csv(ROOT/f"data/development_{stem}.csv"),on="bottle",validate="one_to_one")
    if len(d)!=664: raise ValueError("Additional measurements changed the evaluation cohort")
    return d


def run():
    path=ROOT/"data/development_reference.csv"
    if not path.exists(): prepare_reference().to_csv(path,index=False)
    d=full_data()
    print(f"Usable co-run cellulose standard: {(d.n_reference>0).sum()} of {len(d)}")
    pred,s=ReferenceBench(d).crossfit(standard_grid())
    pred.to_csv(OUT/"reference_predictions.csv",index=False);s.to_csv(OUT/"reference_settings.csv",index=False)
    print(losses(pred).mean().sort_values().to_string())


if __name__=="__main__":
    run()
