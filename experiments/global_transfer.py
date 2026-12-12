"""Freeze original-archive models and forecasts, then release only selected new targets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from methane_forecast import global_archive, odds
from methane_forecast.benchmark import OUT, ROOT, folds, losses, weights
from methane_forecast.inventory import InventoryBench, inventory_grid
from experiments.benchmark_checks import CheckBench, check_grid

DEST = OUT / "global"
KEYS = ["bottle", "lab", "test_id", "study", "substrate", "file_id", "anchor", "target_day",
        "n_blank", "carried_origin"]
FIXED = ("persistence", "last_secant", "substrate_median", "first_order", "gompertz")
LOADING = ("loaded_ridge", "loaded_extra_trees", "loaded_xgboost", "loaded_catboost")
MATCHED = "matched_extra_trees"
ABSOLUTE = "absolute_boost"
PRIMARY = "loaded_extra_trees"
CANDIDATE = "censored_odds"
MODELS = (*odds.VARIANTS, *FIXED, "logistic", *LOADING, MATCHED, ABSOLUTE)
LOCKED = ("forecasts.csv", "fits.csv", "prefix_exclusions.csv")
TRAIN = (OUT / "development_features.csv", ROOT / "data/development_loading.csv",
         ROOT / "data/archive_cohort.csv")
PROTOCOL = ROOT / "RESEARCH_PLAN.md"


class TransferBench(InventoryBench):
    def design(self, i, j):
        X, Z = super().design(i, j)
        varies = np.ptp(X, axis=0) > 0
        return X[:, varies], Z[:, varies]


class MatchedBench(TransferBench):
    def design(self, i, j):
        X, Z = super().design(i, j)
        p = odds.Prefix(self.d, i)
        v = np.column_stack([p.z, p.c1, p.c2, p.e2, p.b100])
        return np.column_stack([X, v[i]]), np.column_stack([Z, v[j]])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def implementation():
    paths = (Path(__file__), *sorted(Path(odds.__file__).parent.glob("*.py")),
             Path(*CheckBench.__module__.split(".")).with_suffix(".py"))
    return {str(p.name): digest(p if p.is_absolute() else ROOT / p) for p in paths}


def fit_and_forecast(dev, target):
    dev, target = dev.copy(), target.copy()
    if set(dev.lab.astype(str)) & set(target.lab.astype(str)) or "gain" in target:
        raise ValueError("Transfer features must not contain any target labels or training-group IDs")
    for d in (dev, target):
        d[["method.biogas", "method.comp"]] = "unspecified"
    data = pd.concat([dev, target], ignore_index=True)
    data["lab"] = data.lab.astype(str)
    i, j = np.arange(len(dev)), np.arange(len(dev), len(data))
    prediction = target[KEYS].copy()
    prediction["logistic"] = target.logistic.to_numpy()
    settings = [dict(model="logistic", setting="bottle-local prefix fit")]
    for name in odds.VARIANTS:
        theta, plateau, _, opt, error = odds.fit(dev, name, i)
        p = odds.Prefix(data, i if opt["impute"] else None)
        prediction[name] = odds.forecast(theta, plateau, p, opt)[j]
        settings.append(dict(model=name, fit_loss=error, training_validation_mae=None,
                             **dict(zip(odds.PARAMS, theta)), **dict(zip(odds.SUBSTRATES, plateau))))
    grids = inventory_grid()
    bench = TransferBench(data)
    inner = [(i[~m], i[m]) for m in folds(data.lab.iloc[i], 4)]
    for name in (*FIXED, *LOADING, MATCHED, ABSOLUTE):
        if name == MATCHED:
            model, key, options = MatchedBench(data), PRIMARY, grids[PRIMARY]
        elif name == ABSOLUTE:
            model, key, options = CheckBench(data), name, check_grid()[name]
        else:
            model, key, options = bench, name, grids.get(name, [()])
        def risk(p):
            errors = [abs(model.predict(key, p, a, b)-model.y[b]) for a, b in inner]
            return np.average(np.concatenate(errors),
                              weights=np.concatenate([weights(data.iloc[b]) for _, b in inner]))
        value, option = min(((risk(p), p) for p in options), key=lambda r: r[0])
        prediction[name] = model.predict(key, option, i, j)
        settings.append(dict(model=name, setting=repr(option), training_validation_mae=value))
    pred = prediction[list(MODELS)]
    if not np.isfinite(pred).all().all() or (pred < 0).any().any():
        raise ValueError("Incomplete or negative locked forecasts")
    return prediction, pd.DataFrame(settings)


def freeze():
    manifest = DEST / "lock.json"
    if manifest.exists():
        raise FileExistsError("The transfer was already frozen; use the immutable locked files")
    dev = pd.read_csv(TRAIN[0]).merge(pd.read_csv(TRAIN[1]), on="bottle", validate="one_to_one")
    roster = pd.read_csv(TRAIN[2]).query("partition == 'development'")
    pd.testing.assert_frame_equal(dev[["bottle", "lab", "test_id", "substrate"]].sort_values("bottle").reset_index(drop=True),
                                  roster[["bottle", "lab", "test_id", "substrate"]].sort_values("bottle").reset_index(drop=True))
    if len(dev) != 664 or dev.lab.nunique() != 22:
        raise ValueError("The transfer fit must use all and only the original development laboratories")
    setup, blob = global_archive.source()
    features, excluded = global_archive.load_prefixes(setup, blob)
    pred, settings = fit_and_forecast(dev, features)
    DEST.mkdir(parents=True, exist_ok=True)
    for df, file in zip((pred, settings, excluded), LOCKED, strict=True):
        df.to_csv(DEST/file, index=False)
    record = dict(archive=global_archive.REV, protocol_sha256=digest(PROTOCOL),
                  implementation=implementation(), training={p.name: digest(p) for p in TRAIN},
                  locked={name: digest(DEST/name) for name in LOCKED})
    manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="ascii")
    print(f"Frozen {len(pred)} forecasts per model for {pred.lab.nunique()} laboratories without target values")


def paired_tables(data):
    flags = [("All evaluated", data), ("Cellulose", data.query("substrate == 'CEL'")),
             ("Wheat straw", data.query("substrate == 'SD'")),
             ("Round 1", data.query("study == 1")), ("Round 2", data.query("study == 2"))]
    rows, strata_labs = [], []
    for group, g in flags:
        lab = losses(g)
        ml = losses(g.assign(pred=g.pred*g.anchor, gain=g.gain*g.anchor))
        if len(lab) < 2 or lab.isna().any().any() or set(lab.columns) != set(MODELS):
            raise ValueError(f"Unpaired forecasts for {group}")
        strata_labs.append(lab.reset_index().assign(group=group))
        for name in MODELS:
            difference = lab[CANDIDATE]-lab[name]
            contrast = lab[CANDIDATE]-.9*lab[name]
            n = len(lab)
            rows.append(dict(group=group, model=name, labs=n, bottles=g.bottle.nunique(),
                             lab_mae=lab[name].mean(), ml_mae=ml[name].mean(), lab_median=lab[name].median(),
                             odds_wins=(difference < 0).sum(), improvement=1-lab[CANDIDATE].mean()/lab[name].mean(),
                             margin_mean=contrast.mean(), margin_upper=contrast.mean()+t.ppf(.95, n-1)*contrast.std()/np.sqrt(n)))
    return pd.DataFrame(rows), pd.concat(strata_labs, ignore_index=True)


def score():
    record = json.loads((DEST/"lock.json").read_text(encoding="ascii"))
    if (record["archive"] != global_archive.REV or record["protocol_sha256"] != digest(PROTOCOL)
            or record["implementation"] != implementation()
            or record["training"] != {p.name: digest(p) for p in TRAIN}
            or record["locked"] != {name: digest(DEST/name) for name in LOCKED}):
        raise ValueError("The transfer protocol, training evidence, implementation or forecasts differ from the lock")
    predicted = pd.read_csv(DEST/"forecasts.csv")
    _, blob = global_archive.source()
    observed = global_archive.observed_targets(blob, predicted)
    joined = predicted.merge(observed, on="bottle", how="left", validate="one_to_one")
    missing = joined[joined.volume.isna()][["bottle", "lab", "study", "substrate"]].assign(reason="missing target")
    excluded = pd.concat([pd.read_csv(DEST/"prefix_exclusions.csv"), missing], ignore_index=True)
    keep = joined.dropna(subset=["volume"]).copy()
    np.testing.assert_array_equal(keep.day, keep.target_day)
    keep["gain"] = keep.volume/keep.anchor - 1
    scored = keep.melt(id_vars=[*KEYS, "gain"], value_vars=MODELS, var_name="model", value_name="pred")
    summary, labs = paired_tables(scored)
    for df, file in [(scored,"predictions"), (excluded,"exclusions"), (summary,"scores"), (labs,"lab_errors")]:
        df.to_csv(DEST/f"{file}.csv", index=False)
    print(summary.query("group == 'All evaluated'").sort_values("lab_mae").round(5).to_string(index=False))
    print(f"{len(keep)} paired bottles; {len(excluded)} exclusions; {(keep.n_blank==0).sum()} without a same-file blank; "
          f"{keep.carried_origin.sum()} carried origins")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score"])
    stage = parser.parse_args().stage
    (freeze if stage == "freeze" else score)()
