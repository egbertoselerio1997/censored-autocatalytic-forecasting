"""Audit the common prediction panel and generate all manuscript evidence."""
import numpy as np
import pandas as pd
from scipy.stats import t

from experiments.study import ABLATIONS, DEST, MODEL, MODELS
from methane_forecast.benchmark import weights
from .make_figures import BASIS

SAMPLES = {"development":("Development",664,22), "holdout":("Holdout",437,12),
           "global":("Evaluation",183,23), "reference":("Reference",69,6)}
METHODS = dict(zip(MODELS, ("Activity-adjusted odds","Ridge","ExtraTrees","XGBoost",
    "CatBoost (squared loss)","ExtraTrees + net features","CatBoost (absolute loss)",
    "Logistic","Persistence","Last slope","Class median","First order","Gompertz"),strict=True))
TREES = "loaded_extra_trees"
MATCHED = "matched_extra_trees"


def errors(d, volume=False):
    columns = [*MODELS,*ABLATIONS]
    w = weights(d)
    if volume:
        w = w*d.anchor.to_numpy()
    return d[columns].sub(d.gain,axis=0).abs().mul(w,axis=0).groupby(d.lab).sum()


def run():
    BASIS.mkdir(exist_ok=True)
    tables = {}
    labs, volumes, values, pairs, subsets = {}, {}, {}, [], []
    for key,(label,n,count) in SAMPLES.items():
        d = pd.read_csv(DEST/f"{key}.csv")
        preds = d[[*MODELS,*ABLATIONS]]
        if (len(d)!=n or d.bottle.nunique()!=n or d.lab.nunique()!=count or
                not np.isfinite(preds).all().all() or (preds<0).any().any() or
                not np.isfinite(d.gain).all() or not (d.anchor>0).all()):
            raise ValueError(f"Incomplete common sample for {key}")
        lab = labs[key] = errors(d)
        volumes[key] = errors(d,True)
        for comparator in (TREES,MATCHED):
            delta = lab[MODEL]-lab[comparator]
            half = t.ppf(.975,count-1)*delta.sem()
            pairs.append([label,"ExtraTrees" if comparator==TREES else "Augmented",
                          f"{delta.mean():.4f}",f"{delta.mean()-half:.4f}",f"{delta.mean()+half:.4f}",
                          f"{(delta<0).sum()}/{count}"])
        for model,tag in ((MODEL,"Odds"),(TREES,"Trees")):
            values[label+tag]=f"{lab[model].mean():.5f}"
        if key in ("global","reference"):
            for subset,g in [("Cellulose",d[d.substrate=="CEL"]),("Straw",d[d.substrate=="SD"]),
                             ("Round 1",d[d.study==1]),("Round 2",d[d.study==2])]:
                loss = errors(g)
                subsets.append([label,subset,str(len(loss)),str(len(g)),
                                *[f"{loss[m].mean():.4f}" for m in (MODEL,TREES,MATCHED)]])
        if key=="global":
            if set(d.loc[d.fallback,"lab"])!={"E03","E17"} or d.fallback.sum()!=6:
                raise ValueError("Review branch diagnostics")
            for name,omit in [("Two",["E03","E17"]),("Three",["E03","E17","E22"])]:
                for m,tag in [(MODEL,"Odds"),(TREES,"Trees")]:
                    values["Omit"+name+tag]=f"{lab.drop(omit)[m].mean():.4f}"
        print(label, "fallback",d.fallback.sum(),"tests",d.groupby(["lab","test_id"]).ngroups)
    if not set(labs["development"].index).isdisjoint(labs["holdout"].index):
        raise ValueError("Overlapping European laboratories")
    for tag,frames,fmt in (("panel",labs,".5f"),("volume",volumes,".1f")):
        tables[tag] = [[name,*[format(v[m].mean(),fmt) for v in frames.values()]] for m,name in METHODS.items()]
    tables["restrictions"] = [[name,*[f"{v[m].mean():.5f}" for v in labs.values()]]
        for m,name in [(MODEL,"Activity-adjusted odds"),("no_activity","No activity adjustment"),
                       ("symmetric","Symmetric trend"),("no_fallback","Numerical clipping only")]]
    tables["paired"],tables["subsets"] = pairs,subsets
    tables["distribution"] = []
    for k,(label,_,_) in SAMPLES.items():
        d = pd.read_csv(DEST/f"{k}.csv")
        tables["distribution"].append([label,*[f"{labs[k][m].median():.4f}" for m in (MODEL,TREES)],
            *[f"{np.average(d[m]-d.gain,weights=weights(d)):.4f}" for m in (MODEL,TREES)]])
    pd.concat(labs,names=["sample","lab"]).to_csv(BASIS/"laboratories.csv")
    rows = [(tag,i,j,v) for tag,lines in tables.items() for i,line in enumerate(lines,1)
            for j,v in enumerate(line,1)]
    pd.DataFrame(rows,columns=["table","row","column","value"]).to_csv(BASIS/"table_cells.csv",index=False)
    pd.Series(values,name="value").rename_axis("name").to_csv(BASIS/"quoted_values.csv")
    fit = pd.read_csv(DEST/"settings.csv").set_index("model").loc["censored_odds"].dropna()
    fit.rename_axis("parameter").to_csv(BASIS/"calibration.csv",header=["value"])
    cv = pd.read_csv(DEST/"development.csv")
    cv[["lab","fold"]].drop_duplicates().sort_values("lab").to_csv(BASIS/"folds.csv",index=False)
    for tag,lines in tables.items():
        print(tag)
        for line in lines:
            print(*line)


if __name__=="__main__":
    run()
