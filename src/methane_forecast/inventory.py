"""Transfer a substrate-normalized methane balance across laboratory assays."""

import csv
from io import StringIO, TextIOWrapper

import numpy as np
import pandas as pd
import truststore

from .audit_datasets import BASE, HASHES, fetch, verified
from .benchmark import Bench, OUT, ROOT, grid, losses


def prefix_volumes(bottle_ids):
    allowed=set(bottle_ids)
    selected=StringIO()
    writer=csv.writer(selected)
    writer.writerow(["bottle.id","time.d","cvCH4"])
    with TextIOWrapper(verified(fetch(BASE+"biogas.csv"),HASHES["biogas.csv"]),encoding="utf-8") as src:
        for r in csv.DictReader(src):
            if int(r["bottle.id"]) in allowed and float(r["time.d"])<=7:
                writer.writerow([r["bottle.id"],r["time.d"],r["cvCH4"]])
    selected.seek(0)
    return pd.read_csv(selected)


def prepare_loading(partition="development"):
    truststore.inject_into_ssl()
    cohort=pd.read_csv(ROOT/"data/archive_cohort.csv").query("partition == @partition")
    def load(f,cols):
        return pd.read_csv(verified(fetch(BASE+f),HASHES[f]),usecols=cols)
    meta=load("bottles.csv",["test.id","bottle.id","substrate","m.inoc.vs","m.sub.vs"])
    meta=meta[meta["test.id"].isin(cohort.test_id)]
    blanks=meta[meta.substrate=="BK"]
    v=prefix_volumes(blanks["bottle.id"])
    v=v.merge(blanks,on="bottle.id",validate="many_to_one")
    blank_lib={key:[(z["time.d"].to_numpy(),(z.cvCH4/z["m.inoc.vs"]).to_numpy())
               for _,z in group.sort_values("time.d").groupby("bottle.id")]
               for key,group in v.groupby("test.id")}
    joined=cohort.merge(meta,left_on=["bottle","test_id","substrate"],
                        right_on=["bottle.id","test.id","substrate"],validate="one_to_one")
    if len(joined)!=len(cohort) or not (joined[["m.sub.vs","m.inoc.vs"]]>0).all().all():
        raise ValueError("Missing or nonpositive loading in the cohort")
    rows=[]
    for _,r in joined.iterrows():
        a=r.anchor_day
        prefix=[]
        for t,y in blank_lib.get(r.test_id,[]):
            valid=t<=a
            if valid.sum()>=2 and t[valid][0]<=a/2 and t[valid][-1]>=a/2:
                prefix.append(np.interp(a*np.array([.5,.75,1.]),t[valid],y[valid]))
        correction=np.median(prefix,axis=0) if prefix else np.zeros(3)
        rows.append((r.bottle,r["m.sub.vs"],r["m.inoc.vs"],len(prefix),*correction))
    data=pd.DataFrame(rows,columns=["bottle","feed_gvs","inoc_gvs","n_blank","b50","b75","b100"])
    print(f"No eligible blank; gross-balance branch: {int((data.n_blank==0).sum())} bottles")
    return data


def balance(z_i,z_j,delta_j,h_i,h_j,retention,catchup=True):
    """Transport a donor displacement under a common first-order relaxation."""
    retention=np.asarray(retention,float)
    if np.any((retention<0)|(retention>1)) or np.any(h_i<=0) or np.any(h_j<=0):
        raise ValueError("Invalid retention or horizon")
    with np.errstate(divide="ignore"):
        rate=np.log(retention)/7.
    pi=-np.expm1(h_i*rate)
    pj=-np.expm1(h_j*rate)
    ratio=np.broadcast_to(h_i/h_j,np.broadcast_shapes(pi.shape,pj.shape)).copy()
    np.divide(pi,pj,out=ratio,where=pj>0)
    return ratio*delta_j+(pi*(z_j-z_i) if catchup else 0.)


def inventory_grid():
    return {
        "stock_transport":[(r,m,n) for r in (0.,.3,.7,1.) for m in (0.,.5,1.) for n in (4,32)],
        "fixed_retention":[(r,0.,n) for r in (0.,.3,.7,1.) for n in (4,32)],
        "no_catchup":[(r,m,n) for r in (0.,.3,.7,1.) for m in (0.,1.) for n in (4,32)],
        "no_blank":[(r,m,n) for r in (0.,.3,.7,1.) for m in (0.,.5,1.) for n in (4,32)],
        "end_yield":[(0.,0.,n) for n in (4,32)], "yield_gain":[(1.,0.,n) for n in (4,32)],
        **{"loaded_"+k:grid()[k] for k in ("extra_trees","ridge","catboost","xgboost")},
        "terminal_ridge":grid()["ridge"],
    }


class InventoryBench(Bench):
    def __init__(self,d):
        super().__init__(d)
        d=self.d
        self.q=(d.anchor/d.feed_gvs).to_numpy()
        self.isr=(d.inoc_gvs/d.feed_gvs).to_numpy()
        self.b=(d.inoc_gvs*d.b100/d.feed_gvs).to_numpy()
        self.blankrate=(d.inoc_gvs/d.feed_gvs*(d.b100-d.b50)/(d.a/2)).to_numpy()
        self.raw=np.column_stack([self.raw,self.q,self.isr,self.b,self.blankrate,d.n_blank,
                                 d.feed_gvs,d.inoc_gvs,self.q-self.b])
        self.matrices={}

    def pair_fields(self,i,j,use_blank):
        key=(tuple(i),tuple(j),use_blank)
        if key in self.matrices: return self.matrices[key]
        d=self.d
        h=d.h.to_numpy()
        z=self.q-self.b if use_blank else self.q
        br=self.blankrate if use_blank else np.zeros(len(d))
        delta=self.q[i]*self.y[i]-h[i]*br[i]
        s1=self.q*(d.p6-d.p4).to_numpy()
        s2=self.q*(1.-d.p6).to_numpy()
        if use_blank:
            s1-=self.isr*(d.b75-d.b50).to_numpy()
            s2-=self.isr*(d.b100-d.b75).to_numpy()
        ratio=np.ones(len(d))
        np.divide(s2,s1,out=ratio,where=s1>1e-8)
        rr=np.clip(ratio,0,1)**(28/d.a.to_numpy())
        shape=d[[f"p{k}" for k in range(1,8)]].to_numpy()
        dist=np.mean((shape[j,None]-shape[i][None,:])**2,axis=2)
        dist+=((z[j,None]-z[i][None,:])/350.)**2
        labels=d.substrate.to_numpy();labs=d.lab.to_numpy()
        neighbors=[]
        for k,target in enumerate(j):
            allowed=np.flatnonzero(labels[i]==labels[target])
            if not len(allowed):
                allowed=np.arange(len(i))
            found=[]
            for lab in np.unique(labs[i[allowed]]):
                within=allowed[labs[i[allowed]]==lab]
                found.append(within[np.argmin(dist[k,within])])
            neighbors.append(np.array(found)[np.argsort(dist[k,found])])
        result=(h,z,br,delta,rr,neighbors)
        self.matrices[key]=result
        return result

    def predict(self,name,p,i,j):
        if name.startswith("loaded_"):
            return super().predict(name.removeprefix("loaded_"),p,i,j)
        if name=="terminal_ridge":
            # A common unit for this endpoint comparator is mL per g feed VS.
            scale=350.
            y=self.y
            try:
                self.y=np.full_like(y,np.nan)
                self.y[i]=(1+y[i])*self.q[i]/scale
                endpoint=super().predict("ridge",p,i,j)*scale
            finally:
                self.y=y
            return np.maximum(0.,endpoint/self.q[j]-1)
        if name not in ("stock_transport","no_blank","no_catchup","fixed_retention","end_yield","yield_gain"):
            return super().predict(name,p,i,j)
        rho,mix,n=p
        h,z,br,delta,rr,nb=self.pair_fields(i,j,name!="no_blank")
        # Padded indices repeat only for vectorization; masked entries carry no median mass.
        length=min(n,max(map(len,nb)))
        inds=np.array([np.pad(v[:length],(0,max(0,length-len(v))),mode="edge") for v in nb])
        valid=np.array([np.arange(length)<len(v) for v in nb])
        r=(1-mix)*rho+mix*rr[i[inds]]
        trans=balance(z[j,None],z[i[inds]],delta[inds],h[j,None],h[i[inds]],r,name!="no_catchup")
        return np.maximum(0.,(np.nanmedian(np.where(valid,trans,np.nan),axis=1)+br[j]*h[j])/self.q[j])


def run():
    path=ROOT/"data/development_loading.csv"
    if not path.exists():
        prepare_loading().to_csv(path,index=False)
    d=pd.read_csv(OUT/"development_features.csv").merge(pd.read_csv(path),on="bottle",validate="one_to_one")
    if len(d)!=664: raise ValueError("Loading changed the outer cohort")
    p,s=InventoryBench(d).crossfit(inventory_grid())
    p.to_csv(OUT/"inventory_predictions.csv",index=False);s.to_csv(OUT/"inventory_settings.csv",index=False)
    print(losses(p).mean().sort_values().to_string())


if __name__=="__main__":
    run()
