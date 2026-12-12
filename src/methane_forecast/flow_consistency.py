"""Train the existing odds law against additional measured, within-prefix displacements."""

from time import perf_counter

import numpy as np
import pandas as pd
import truststore

from . import odds
from .audit_datasets import BASE,HASHES,fetch,verified
from .benchmark import ROOT,OUT,features,weights,folds,losses
from .inventory import prefix_volumes
from .reference import full_data

DEST=OUT/"round3"
ALPHAS=(0.,.1,.3,1.)


def auxiliary_data(d):
    cache=DEST/"auxiliary_features.csv"
    if cache.exists(): return pd.read_csv(cache)
    truststore.inject_into_ssl()
    meta=pd.read_csv(verified(fetch(BASE+"bottles.csv"),HASHES["bottles.csv"]))
    blanks=meta[(meta.substrate=="BK")&meta["test.id"].isin(d.test_id)]
    raw=prefix_volumes(blanks["bottle.id"]).merge(blanks,on="bottle.id",validate="many_to_one")
    library={test:[(b["time.d"].to_numpy(),(b.cvCH4/b["m.inoc.vs"]).to_numpy())
                   for _,b in g.sort_values("time.d").groupby("bottle.id")]
             for test,g in raw.groupby("test.id")}
    r=pd.read_csv(ROOT/"data/development_readings.csv").query("role=='prefix'")
    curves={b:g.sort_values("day") for b,g in r.groupby("bottle")}
    rows=[]
    for record in d.itertuples():
        curve=curves[record.bottle]
        seen=set()
        for cutoff in (4.,5.5):
            pre=curve[curve.day<=cutoff]
            if len(pre[pre.day>0])<3: continue
            t=pre.day.to_numpy();v=pre.gross_methane_ml.to_numpy()
            a=t[-1]
            if a in seen or v[-1]<=0 or a>=record.a: continue
            seen.add(a)
            blank=[]
            for bt,bv in library.get(record.test_id,[]):
                available=bt<=a
                if available.sum()>=2 and bt[available][0]<=a/2<=bt[available][-1]:
                    blank.append(np.interp(a*np.array([.5,.75,1.]),bt[available],bv[available]))
            correction=np.median(blank,axis=0) if blank else np.zeros(3)
            row=d.iloc[record.Index].to_dict()
            row.update(features(t,v,record.a))
            row.update(anchor=v[-1],gain=record.anchor/v[-1]-1,n_blank=len(blank),
                       b50=correction[0],b75=correction[1],b100=correction[2],source="prefix")
            # Reference cells at the original anchor are not available at this earlier origin.
            row.update(n_reference=0,c50=np.nan,c75=np.nan,c100=np.nan)
            rows.append(row)
    result=pd.DataFrame(rows)
    result.to_csv(cache,index=False)
    print(f"Auxiliary measured forecasts: {len(result)} from {result.lab.nunique()} laboratories",flush=True)
    return result


def fit_augmented(main,aux,train,alpha):
    d=pd.concat([main.assign(source="main"),aux],ignore_index=True)
    extra=np.flatnonzero(d.index.to_numpy()>=len(main))
    extra=extra[d.lab.iloc[extra].isin(set(main.lab.iloc[train]))]
    i=np.r_[train,extra] if alpha else train
    w=np.r_[weights(main.iloc[train]),alpha*weights(d.iloc[extra])] if alpha else weights(main.iloc[train])
    # Auxiliary rows do not get extra votes in the training-only blank imputation.
    missing=d.n_blank==0
    donors=np.asarray(train)[~missing.iloc[train].to_numpy()]
    for key,fraction in (("b50",.5),("b75",.75),("b100",1.)):
        rate=np.median(d[key].iloc[donors]/d.a.iloc[donors]/fraction)
        d.loc[missing,key]=rate*d.loc[missing,"a"]*fraction
    d.loc[missing,"n_blank"]=1
    return odds.fit(d,"censored_odds",i,training_weight=w)


def run():
    DEST.mkdir(exist_ok=True);d=full_data();aux=auxiliary_data(d)
    output=[];records=[];timing=perf_counter()
    for fold,held in enumerate(folds(d.lab,5)):
        train=np.flatnonzero(~held);test=np.flatnonzero(held)
        inner=[]
        for alpha in ALPHAS:
            parts=[]
            for m in folds(d.lab.iloc[train],4):
                ti,vi=train[~m],train[m]
                theta,B,p,opt,_=fit_augmented(d,aux,ti,alpha)
                f=odds.forecast(theta,B,p,opt)
                parts.append(d.iloc[vi][["bottle","lab","test_id","substrate","gain"]].assign(
                    model="flow",pred=f[vi]))
            risk=losses(pd.concat(parts)).mean().item()
            theta,B,p,opt,train_loss=fit_augmented(d,aux,train,alpha)
            pred=odds.forecast(theta,B,p,opt)[test]
            name=f"flow_weight_{alpha:g}"
            rows=d.iloc[test][["bottle","test_id","lab","study","substrate","anchor","gain"]].assign(
                model=name,fold=fold,pred=pred)
            output.append(rows);inner.append((risk,alpha,rows))
            records.append(dict(model=name,fold=fold,alpha=alpha,inner_loss=risk,training_loss=train_loss,
                                theta=str(tuple(theta.tolist())),plateau=str(tuple(B.tolist()))))
        _,alpha,best=min(inner,key=lambda v:v[:2])
        output.append(best.assign(model="flow_nested"))
        print(f"fold {fold} selected auxiliary weight {alpha}",flush=True)
    allp=pd.concat(output,ignore_index=True)
    for name,p in allp.groupby("model"):
        p.to_csv(DEST/f"{name}_predictions.csv",index=False)
    pd.DataFrame(records).to_csv(DEST/"flow_settings.csv",index=False)
    print(losses(allp).mean().to_string(),flush=True)
    print(f"Completed flow-consistency comparison in {perf_counter()-timing:.1f}s",flush=True)


if __name__=="__main__":
    run()
