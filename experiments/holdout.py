"""Evaluate the transfer panel on the original laboratory holdout."""
import numpy as np
import pandas as pd
import truststore
from scipy.stats import t

from experiments.global_transfer import CANDIDATE, MODELS, PRIMARY, fit_and_forecast
from methane_forecast.audit_datasets import archive
from methane_forecast.benchmark import OUT, ROOT, dataset, losses
from methane_forecast.inventory import prepare_loading

DEST = OUT / "holdout"


def paired_interval(labs):
    d = labs[CANDIDATE] - labs[PRIMARY]
    half = t.ppf(.975, len(d)-1) * d.sem()
    return d.mean(), d.mean()-half, d.mean()+half


def evaluate():
    truststore.inject_into_ssl()
    DEST.mkdir(parents=True, exist_ok=True)
    path = OUT / "development_features.csv"
    if not path.exists():
        dataset().to_csv(path, index=False)
    dev = pd.read_csv(path).merge(pd.read_csv(ROOT / "data/development_loading.csv"),
                                  on="bottle", validate="one_to_one")
    roster, readings = archive("reserved")
    pd.testing.assert_frame_equal(roster.reset_index(drop=True), pd.read_csv(ROOT / "data/archive_cohort.csv"))
    held = dataset("reserved", readings).merge(prepare_loading("reserved"), on="bottle", validate="one_to_one")
    if len(dev) != 664 or dev.lab.nunique() != 22 or len(held) != 437 or held.test_id.nunique() != 38:
        raise ValueError("Incomplete laboratory split")
    observed = held[["bottle", "gain"]]
    target = held.drop(columns="gain").assign(file_id=held.test_id)
    pred, fits = fit_and_forecast(dev, target)
    pred.to_csv(DEST / "forecasts.csv", index=False)
    fits.to_csv(DEST / "fits.csv", index=False)
    joined = pred.merge(observed, on="bottle", validate="one_to_one")
    scored = joined.melt(id_vars=["lab","test_id","substrate","bottle","anchor","gain"],
                         value_vars=MODELS, var_name="model", value_name="pred")
    scored.to_csv(DEST / "predictions.csv", index=False)
    labs = losses(scored)
    ml = losses(scored.assign(pred=scored.pred*scored.anchor, gain=scored.gain*scored.anchor))
    if labs.shape != (12, len(MODELS)) or not np.isfinite(labs).all().all():
        raise ValueError("Incomplete holdout comparison")
    scores = pd.DataFrame(dict(mae=labs.mean(), median=labs.median(), ml=ml.mean(),
                               wins=labs.gt(labs[CANDIDATE], axis=0).sum()))
    labs.to_csv(DEST / "labs.csv")
    scores.to_csv(DEST / "scores.csv")
    print(scores.sort_values("mae"), paired_interval(labs))


if __name__ == "__main__":
    evaluate()
