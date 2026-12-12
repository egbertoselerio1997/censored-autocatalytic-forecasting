"""Paired evaluation of activity-adjusted odds continuation and 12 benchmarks."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from experiments.global_transfer import (ABSOLUTE, FIXED, LOADING, MATCHED, KEYS,
                                         fit_and_forecast)
from methane_forecast import activity, odds
from methane_forecast.benchmark import OUT, ROOT, folds, kinetic, weights

DEST = OUT / "study"
MODEL = "activity_odds"
COMPARATORS = (*LOADING, MATCHED, ABSOLUTE, "logistic", *FIXED)
MODELS = (MODEL, *COMPARATORS)
ABLATIONS = ("no_activity", "symmetric", "no_fallback")
FIELDS = ["bottle","lab","test_id","study","substrate","anchor","gain"]


def training_data():
    d = pd.read_csv(OUT/"development_features.csv").merge(
        pd.read_csv(ROOT/"data/development_loading.csv"),on="bottle",validate="one_to_one")
    if len(d)!=664 or d.lab.nunique()!=22:
        raise ValueError("Incomplete development records")
    return d


def apply_model(train, target, fits):
    if "gain" in target or set(train.lab.astype(str)) & set(target.lab.astype(str)):
        raise ValueError("Test labels or overlapping labs")
    data = pd.concat([train.drop(columns="gain"),target],ignore_index=True)
    p = odds.Prefix(data,np.arange(len(train)))
    row = fits.set_index("model").loc["censored_odds"]
    theta = row[list(odds.PARAMS)].to_numpy(float)
    plateau = row[list(odds.SUBSTRATES)].to_numpy(float)
    j = slice(len(train),None)
    args = (theta, plateau, p, data.first_order)
    y = activity.forecast(*args)
    invalid = p.z+np.exp(theta[0]) <= p.c1+p.c2
    # Numerical clipping is a diagnostic only. It is never used for deployment.
    clipped = activity.forecast(*args, guard=False)
    return pd.DataFrame({
        "bottle":target.bottle.to_numpy(), MODEL:y[j], "fallback":invalid[j],
        "no_activity":activity.forecast(*args,activity=0)[j],
        "symmetric":activity.forecast(*args,acceleration=1)[j],
        "no_fallback":np.where(invalid,clipped,y)[j],
    })


def development_fold(k):
    dev = training_data()
    held = folds(dev.lab,5)[k]
    train, test = dev[~held].reset_index(drop=True), dev[held].copy()
    readings = pd.read_csv(ROOT/"data/development_readings.csv")
    curves = readings[readings.role=="prefix"].groupby("bottle")
    def logistic(b, end):
        g = curves.get_group(b).sort_values("day")
        return kinetic(g.day.to_numpy(),g.gross_methane_ml.to_numpy(),end,"logistic")
    test["logistic"] = [logistic(b,t) for b,t in zip(test.bottle,test.target_day)]
    target = test.drop(columns="gain").assign(file_id=test.test_id,carried_origin=False)
    forecasts, fits = fit_and_forecast(train,target,restrictions=False)
    predictions = apply_model(train,target,fits)
    predictions = predictions.merge(forecasts[["bottle",*COMPARATORS]],on="bottle",validate="one_to_one")
    fits[fits.model.isin([*COMPARATORS,"censored_odds"])].to_csv(DEST/f"settings_{k}.csv",index=False)
    return test[FIELDS].merge(predictions,on="bottle",validate="one_to_one").assign(fold=k)


def cross_validate():
    DEST.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        cv = pd.concat(pool.map(development_fold,range(5)),ignore_index=True)
    cv.to_csv(DEST/"development.csv",index=False)
    print(cv[list(MODELS)].sub(cv.gain,axis=0).abs().mul(weights(cv),axis=0).groupby(cv.lab).sum().mean())


def transfer():
    """Fit once for all evaluation cohorts, keeping batch identifiers distinct."""
    import truststore
    from methane_forecast import global_archive
    from methane_forecast.audit_datasets import archive
    from methane_forecast.benchmark import dataset
    from methane_forecast.inventory import prepare_loading

    truststore.inject_into_ssl()
    DEST.mkdir(parents=True,exist_ok=True)
    dev = training_data()
    roster, readings = archive("reserved")
    pd.testing.assert_frame_equal(roster.reset_index(drop=True),pd.read_csv(ROOT/"data/archive_cohort.csv"))
    held = dataset("reserved",readings).merge(prepare_loading("reserved"),on="bottle",validate="one_to_one")
    held["file_id"] = held.test_id
    targets = {"holdout":held.drop(columns="gain")}
    setup, blob = global_archive.source()
    for name, group in (("global","E"),("reference","R")):
        targets[name], excluded = global_archive.load_prefixes(setup,blob,group)
        if not excluded.empty:
            raise ValueError(f"Unexpected exclusions for {name}")
    combined = pd.concat([d.assign(bottle=name+"-"+d.bottle.astype(str)) for name,d in targets.items()],
                         ignore_index=True)
    forecasts, fits = fit_and_forecast(dev,combined,restrictions=False)
    predicted = apply_model(dev,combined,fits).merge(forecasts[[*KEYS,*COMPARATORS]],
                                                    on="bottle",validate="one_to_one")
    predicted.to_csv(DEST/"forecasts.csv",index=False)
    fits.to_csv(DEST/"settings.csv",index=False)
    for name,d in targets.items():
        part = predicted[predicted.bottle.str.startswith(name+"-")].copy()
        part["bottle"] = part.bottle.str.split("-").str[-1].astype(int)
        if name=="holdout":
            scored = part.merge(held[["bottle","gain"]],on="bottle",validate="one_to_one")
        else:
            actual = global_archive.observed_targets(blob,d)
            scored = part.merge(actual,on="bottle",validate="one_to_one")
            np.testing.assert_array_equal(scored.day,scored.target_day)
            scored["gain"] = scored.volume/scored.anchor-1
        if len(scored)!=len(d) or not np.isfinite(scored.gain).all():
            raise ValueError("Incomplete test scores")
        scored.to_csv(DEST/f"{name}.csv",index=False)
        print(name,len(scored),scored.fallback.sum())
