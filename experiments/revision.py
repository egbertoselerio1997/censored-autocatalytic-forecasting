"""Exploratory transfer diagnostics. Optional reconstruction of the design search."""
import hashlib
from pathlib import Path
from scipy.stats import t

from experiments.revised_odds import revised
from experiments.reference_check import score as reference_score

import numpy as np
import pandas as pd
import truststore

from methane_forecast import odds, global_archive
from methane_forecast.audit_datasets import archive
from methane_forecast.benchmark import OUT, ROOT, dataset, folds, weights
from methane_forecast.inventory import prepare_loading

DEST = OUT / "revision"
BASE = "censored_odds"
TREES = "loaded_extra_trees"


def inputs():
    truststore.inject_into_ssl()
    DEST.mkdir(exist_ok=True)
    dev = pd.read_csv(OUT/"development_features.csv").merge(
        pd.read_csv(ROOT/"data/development_loading.csv"), on="bottle", validate="one_to_one")
    targets = {}
    for sample in ["global", "holdout"]:
        if sample == "global":
            d, _ = global_archive.load_prefixes(*global_archive.source())
            observed = pd.read_csv(OUT/sample/"predictions.csv").query("model==@BASE")
            d = d.merge(observed[["bottle","gain"]], on="bottle", validate="one_to_one")
        else:
            d = dataset("reserved", archive("reserved")[1]).merge(
                prepare_loading("reserved"), on="bottle", validate="one_to_one")
        f = pd.read_csv(OUT/sample/"forecasts.csv")
        d = d.merge(f[["bottle", BASE, TREES]], on="bottle", validate="one_to_one")
        if len(d)!=len(f) or set(dev.lab) & set(d.lab):
            raise ValueError("Missing test rows or overlapping training labs")
        targets[sample] = d
    return dev, targets


def variants(d, train, params):
    x = pd.concat([train, d.drop(columns=['gain'])], ignore_index=True)
    p = odds.Prefix(x, np.arange(len(train)))
    j = slice(len(train),None)
    lc, lb, lf, trend, ls = params[:5]
    B = params[5:][p.sub]
    R = odds.censored_median(B,p.z,np.exp(ls))-p.z
    u = p.z+np.exp(lc)
    a,b = p.c1,p.c2
    blank = p.isr * odds.continuation(np.exp(lb)*p.b100,np.full(len(x),np.inf),p.e2,p.e1,p.h,p.cell)
    def calc(r=R, g=trend, c=u, floor=np.exp(lf)):
        return (odds.continuation(r,c,b,a,p.h,p.cell,g,floor)+blank)/p.q
    out = d.copy()
    out["net"]=p.z[j]
    out["reserve"]=R[j]
    out["blank"]=blank[j]/p.q[j]
    out["late"]=b[j]
    out["early"]=a[j]
    out["stock"]=u[j]
    out[BASE]=calc()[j]
    gross = np.maximum(0,1-x.p6.to_numpy())*p.h/p.cell
    def safe(y):
        return np.where(u<=0,gross,y)[j]
    out["domain"]=safe(calc())
    out["earlier"]=np.where(u<=a+b,gross,calc())[j]
    out["no_trend_invalid"]=safe(np.where(u<=a+b,calc(g=0),calc()))
    for k in (.25,.5,.75,1.,1.5,2.):
        out[f"reserve{k}"]=safe(calc(np.maximum(R,k*b)))
        out[f"smooth{k}"]=safe(calc(np.hypot(R,k*b)))
        out[f"trend{k}"]=safe(calc(g=k*trend))
        out[f"floor{k}"]=safe(calc(floor=k*np.exp(lf)))
        out[f"cat{k}"]=safe(calc(c=p.z+k*np.exp(lc)))
        out[f"spread{k}"]=safe(calc(odds.censored_median(B,p.z,k*np.exp(ls))-p.z))
        out[f"dynamic{k}"]=safe(calc(np.maximum(R,k*b*np.minimum(2,b/np.maximum(a,.001)))))
        out[f"add{k}"]=safe(calc(R+k*b))
    r=np.hypot(R,.5*b)
    for k in (.25,.5,.75,1.,1.5,2.):
        out[f"combo{k}"]=safe(calc(r,g=trend*k))
        out[f"fixed{k}"]=safe(calc(r,g=k))
        out[f"damped{k}"]=safe(np.minimum(calc(r),calc(r,g=trend*k)))
        out[f"slow{k}"]=safe(np.maximum(calc(r),calc(r,g=trend*k)))
        out[f"weighted{k}"]=safe(calc(np.hypot(R,.5*b*np.minimum(2,b/np.maximum(a,.001))**k)))
    out["fallback"] = revised(params[:5],params[5:],p,x.first_order,activity=0,acceleration=1)[j]
    out["activity"] = revised(params[:5],params[5:],p,x.first_order,acceleration=1)[j]
    out["revised"] = revised(params[:5],params[5:],p,x.first_order)[j]
    out["constant_trend"] = np.where(u<=a+b,x.first_order,calc(r,g=.5))[j]
    out["invalid"] = (u<=a+b)[j]
    return out


def evaluate(dev, targets, params):
    parts=[]
    for held,fit in zip(folds(dev.lab,5),params[:5],strict=True):
        parts.append(variants(dev[held],dev[~held],fit))
    samples={"development":pd.concat(parts)}
    for name in ("holdout","global"):
        d=targets[name]
        samples[name]=variants(d,dev,params[-1])
        np.testing.assert_allclose(samples[name][BASE], d[BASE], atol=1e-10)
    return samples


def lab_errors(d, models, volume=False):
    err = d[models].sub(d.gain,axis=0).abs()
    w = weights(d)
    if volume:
        w = w*d.anchor.to_numpy()
    return err.mul(w,axis=0).groupby(d.lab).sum()


def summarize(samples):
    results, comparisons, laboratories = [], [], []
    for sample,d in samples.items():
        models = [BASE,"revised"]
        if TREES in d:
            models.append(TREES)
        if sample!="reference":
            models += ["fallback","activity","constant_trend"]
            trial = [BASE,*d.columns[d.columns.get_loc("domain"):d.columns.get_loc("invalid")]]
            lab_errors(d,trial).mean().rename("mae").to_csv(DEST/f"{sample}_search.csv")
            d[["lab","test_id","substrate","bottle","anchor","gain","net","stock","reserve",
               "early","late","blank","invalid","first_order",*models]].to_csv(
                DEST/f"{sample}_diagnostics.csv",index=False)
        groups = [("overall",d), *d.groupby("substrate")]
        if sample in ("global","reference"):
            groups.extend((f"round {k}",g) for k,g in d.groupby("study"))
        if sample=="global":
            valid = d[~d.invalid]
            groups.extend([("late exceeds reserve",valid[valid.late>valid.reserve]),
                           ("late within reserve",valid[valid.late<=valid.reserve])])
            groups.extend([("valid bottles",d[~d.invalid]),("omit E03",d[d.lab!="E03"]),
                           ("omit E03 and E17",d[~d.lab.isin(["E03","E17"])]),
                           ("omit E03 E17 E22",d[~d.lab.isin(["E03","E17","E22"])])])
        for group,g in groups:
            lab = lab_errors(g,models)
            ml = lab_errors(g,models,True)
            if group=="overall":
                laboratories.append(lab.reset_index().assign(sample=sample))
            for model in models:
                results.append(dict(sample=sample,group=group,model=model,labs=len(lab),bottles=len(g),
                                    bias=np.average(g[model]-g.gain,weights=weights(g)),
                                    mae=lab[model].mean(),median=lab[model].median(),ml=ml[model].mean()))
            for baseline in [BASE,TREES]:
                if baseline not in lab:
                    continue
                diff = lab.revised-lab[baseline]
                half = t.ppf(.975,len(diff)-1)*diff.sem()
                drop = (diff.sum()-diff)/(len(diff)-1)
                comparisons.append(dict(sample=sample,group=group,baseline=baseline,wins=(diff<0).sum(),
                                        difference=diff.mean(),low=diff.mean()-half,high=diff.mean()+half,
                                        reduction=-diff.mean()/lab[baseline].mean(),delete_min=drop.min(),
                                        delete_max=drop.max()))
    pd.concat(laboratories).to_csv(DEST/"labs.csv",index=False)
    summary=pd.DataFrame(results)
    summary.to_csv(DEST/"summary.csv",index=False)
    pd.DataFrame(comparisons).to_csv(DEST/"paired.csv",index=False)
    print(summary.query("group=='overall'").round(5).to_string(index=False))


def run():
    dev, targets = inputs()
    params = []
    for held in folds(dev.lab,5)+[np.zeros(len(dev),bool)]:
        theta, plateau, *_ = odds.fit(dev,BASE,np.flatnonzero(~held))
        params.append(np.r_[theta,plateau])
    np.savetxt(DEST/"fits.txt",params)
    samples = evaluate(dev,targets,params)
    folder = DEST/"reference"
    if (folder/"scored.csv").is_file():
        hashes = pd.read_csv(folder/"hashes.csv",index_col=0).iloc[:,0]
        for name, digest in hashes.items():
            path = folder/name if name=="forecasts.csv" else Path(__file__).with_name(name)
            if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError(f"Reference check input changed: {name}")
        forecasts = pd.read_csv(folder/"forecasts.csv")
        scored = pd.read_csv(folder/"scored.csv")
        pd.testing.assert_frame_equal(forecasts,scored[forecasts.columns])
        np.testing.assert_allclose(scored.gain,scored.volume/scored.anchor-1)
        samples["reference"] = scored
    else:
        samples["reference"] = reference_score(dev)
    summarize(samples)


if __name__=="__main__":
    run()
