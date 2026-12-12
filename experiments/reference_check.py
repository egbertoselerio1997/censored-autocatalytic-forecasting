"""Supplementary reference-laboratory check, separate from the original transfer."""
import hashlib
from pathlib import Path

import truststore
import numpy as np
import pandas as pd

from experiments.global_transfer import fit_and_forecast
from experiments.revised_odds import revised
from methane_forecast import global_archive as archive, odds
from methane_forecast.audit_datasets import qualify, verified, fetch
from methane_forecast.benchmark import OUT, features, kinetic

DEST = OUT/"revision"


def prefixes(setup, blob, group):
    _, timing = archive.schedule(setup, blob)
    schedule = qualify(timing.rename(columns={"bottle_id":"bottle", "time_d":"day"}))
    roster = setup.merge(schedule, left_on="bottle_id", right_index=True, validate="one_to_one")
    roster = roster[roster.lab_id.str.startswith(group) & roster.substrate.isin(archive.FEEDS)]
    # Restrict every curve to the first week before converting methane fields.
    data = archive.readings(blob, lambda b,t: t<=7)
    curves = {b:g.sort_values("day")[["day","volume"]].to_numpy().T
              for b,g in data.groupby("bottle")}
    blanks = setup[setup.substrate=="Blank"].groupby(["lab_id","test","set","file_id"])
    rows = []
    for r in roster.sort_values("bottle_id").itertuples():
        t, v = curves[r.bottle_id]
        if t[-1]!=r.anchor_day or sum(t>0)<3 or v[-1]<=0:
            raise ValueError(f"Unusable prefix for {r.bottle_id}")
        carried = t[0] > 0
        if carried:
            t, v = np.r_[0.,t], np.r_[v[0],v]
        a = t[-1]
        cells = []
        key = (r.lab_id,r.test,r.set,r.file_id)
        if key in blanks.groups:
            for b in blanks.get_group(key).itertuples():
                if b.bottle_id not in curves:
                    continue
                tb, vb = curves[b.bottle_id]
                tb, vb = tb[tb<=a], vb[tb<=a]
                if len(tb)>=2 and tb[0]<=a/2<=tb[-1]:
                    cells.append(np.interp(a*np.array([.5,.75,1.]),tb,vb)/(b.mass_inoc*b.c_vs_inoc))
        mid, late, end = np.median(cells,axis=0) if cells else np.zeros(3)
        rows.append(dict(bottle=r.bottle_id,lab=r.lab_id,test_id=r.test,study=r.test,
                         substrate=archive.FEEDS[r.substrate],file_id=r.file_id,anchor=v[-1],
                         target_day=r.target_day,feed_gvs=r.mass_sub*r.c_vs_sub_m,
                         inoc_gvs=r.mass_inoc*r.c_vs_inoc,n_blank=len(cells),b50=mid,b75=late,
                         b100=end,carried_origin=carried,logistic=kinetic(t,v,r.target_day,"logistic"),
                         **features(t,v,r.target_day)))
    return pd.DataFrame(rows)


def score(dev):
    folder = DEST/"reference"
    folder.mkdir(exist_ok=True)
    truststore.inject_into_ssl()
    setup = pd.read_csv(verified(fetch(archive.BASE+"setup.csv"),archive.SETUP_SHA))
    cache = DEST/"gas.csv"
    blob = cache.read_bytes() if cache.exists() else fetch(archive.BASE+"biogas.csv")
    verified(blob,archive.GAS_SHA)
    original, _ = archive.load_prefixes(setup,blob)
    pd.testing.assert_frame_equal(original,prefixes(setup,blob,"E"),check_like=True)
    target = prefixes(setup,blob,"R")
    forecasts, fits = fit_and_forecast(dev,target)
    pd.testing.assert_frame_equal(fits,pd.read_csv(OUT/"global/fits.csv"),check_dtype=False)
    fit = fits.set_index("model").loc["censored_odds"]
    data = pd.concat([dev,target],ignore_index=True)
    p = odds.Prefix(data,np.arange(len(dev)))
    forecasts["revised"] = revised(fit[list(odds.PARAMS)].to_numpy(float),
                                   fit[list(odds.SUBSTRATES)].to_numpy(float),p,
                                   data.first_order)[len(dev):]
    path = folder/"forecasts.csv"
    forecasts.to_csv(path,index=False)
    files = [path,Path(__file__),Path(__file__).with_name("revised_odds.py"),
             Path(__file__).with_name("revision_protocol.md")]
    pd.Series({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}).to_csv(folder/"hashes.csv")
    actual = archive.observed_targets(blob,forecasts)
    scored = forecasts.merge(actual,on="bottle",how="left",validate="one_to_one")
    if scored.volume.isna().any() or not (scored.day==scored.target_day).all():
        raise ValueError("Missing reference endpoints")
    scored["gain"] = scored.volume/scored.anchor-1
    scored.to_csv(folder/"scored.csv",index=False)
    return scored
