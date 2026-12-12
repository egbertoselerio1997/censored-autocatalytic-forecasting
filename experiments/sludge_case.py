"""Apply the development-trained portable algorithms to a previously explored sludge study."""

import hashlib
from io import BytesIO

import numpy as np
import pandas as pd
import truststore

from methane_forecast.audit_datasets import fetch,qualify
from methane_forecast.benchmark import Bench,OUT,ROOT,features,folds,grid,weights


def source():
    path=ROOT/"data/prior_sludge_readings.csv"
    if path.exists(): return pd.read_csv(path)
    truststore.inject_into_ssl()
    b=fetch("https://zenodo.org/api/records/19136630/files/Experiment%20data.xlsx/content")
    if hashlib.md5(b).hexdigest()!="5e2596fcbe13c82ebf5660e3b9b7fdd8":
        raise ValueError("Mixed-sludge source checksum mismatch")
    sheet=pd.read_excel(BytesIO(b),sheet_name="Daily data",header=None)
    rows=[]
    for k in range(16):
        c=chr(65+k)
        for day,y in sheet.iloc[5:,[2,4+15*k+13]].itertuples(index=False,name=None):
            if pd.notna(day) and pd.notna(y): rows.append((c,float(day),float(y)))
    raw=pd.DataFrame(rows,columns=["bottle","day","methane_ml"])
    elig=qualify(raw).reset_index()
    dates=raw.merge(elig,on="bottle",validate="many_to_one")
    out=dates[(dates.day<=7)|(dates.target_day==dates.day)][["bottle","day","methane_ml"]]
    out.to_csv(path,index=False)
    return out


def run():
    study=source()
    archive=pd.read_csv(OUT/"development_features.csv")
    rows=[]; settings=[]
    for fill in ("zero","first_reading"):
        external=[]
        for bottle,g in study.groupby("bottle"):
            p=g[g.day<=7].sort_values("day")
            t=g[g.day>7]
            if len(t)!=1: raise ValueError("Expected one target per condition")
            a=p.methane_ml.iloc[-1]; h=t.day.iloc[0];y=t.methane_ml.iloc[0]
            v=np.r_[0 if fill=="zero" else p.methane_ml.iloc[0],p.methane_ml]
            f=features(np.r_[0,p.day],v,h)
            external.append(dict(bottle=bottle,test_id=-1,lab=-1,study="sludge",substrate="mixed-sludge",
                                 anchor=a,gain=y/a-1,**{"method.biogas":None,"method.comp":None},**f))
        d=pd.concat([archive,pd.DataFrame(external)],ignore_index=True)
        bench=Bench(d);train=np.arange(len(archive));j=np.arange(len(archive),len(d))
        splits=[(train[~m],train[m]) for m in folds(archive.lab,4)]
        for name,options in grid().items():
            def risk(opt):
                err=[];ws=[]
                for it,iv in splits:
                    err.extend(abs(bench.predict(name,opt,it,iv)-bench.y[iv]));ws.extend(weights(d.iloc[iv]))
                return np.average(err,weights=ws)
            if fill=="zero":
                opt=min(options,key=risk) if len(options)>1 else options[0]
                settings.append((name,opt))
            else: opt=dict(settings)[name]
            f=bench.predict(name,opt,train,j)
            rows.append(d.iloc[j][["bottle","anchor","gain"]].assign(model=name,pred=f,origin_fill=fill))
    out=pd.concat(rows)
    out.to_csv(OUT/"sludge_predictions.csv",index=False)
    pd.DataFrame(settings,columns=["model","setting"]).to_csv(OUT/"sludge_settings.csv",index=False)
    print(out.assign(error=abs(out.pred-out.gain)).groupby(["model","origin_fill"]).error.mean().unstack())


if __name__=="__main__":
    run()
