"""Check the paired analysis and separation of the two laboratory samples."""
import unittest

import numpy as np
import pandas as pd

from experiments.global_transfer import fit_and_forecast
from experiments.holdout import CANDIDATE, DEST, MODELS, PRIMARY, paired_interval
from methane_forecast.benchmark import ROOT, losses


class HoldoutTests(unittest.TestCase):
    def test_interval_uses_laboratory_pairs(self):
        labs = pd.DataFrame({CANDIDATE: [1., 3., 2.], PRIMARY: [2., 2., 2.]})
        mean, low, high = paired_interval(labs)
        self.assertEqual(mean, 0.)
        self.assertAlmostEqual(high, 4.30265273 / np.sqrt(3))
        self.assertAlmostEqual(low, -high)

    def test_fitting_rejects_test_labels_and_overlapping_laboratories(self):
        dev = pd.DataFrame({"lab": [1], "gain": [.2]})
        for target in [dev.assign(lab=2), dev.drop(columns="gain")]:
            with self.assertRaisesRegex(ValueError, "target labels"):
                fit_and_forecast(dev, target)

    def test_complete_paired_forecasts(self):
        if not (DEST / "predictions.csv").is_file():
            self.skipTest("Run experiments.holdout to check all laboratory forecasts")
        roster = pd.read_csv(ROOT / "data/archive_cohort.csv").query("partition=='reserved'")
        scored = pd.read_csv(DEST / "predictions.csv")
        self.assertFalse(scored.duplicated(["bottle", "model"]).any())
        self.assertEqual(set(scored.model), set(MODELS))
        self.assertEqual(len(scored), 437 * len(MODELS))
        self.assertTrue(np.isfinite(scored[["pred", "gain"]]).all().all())
        self.assertTrue((scored.groupby("bottle").gain.nunique() == 1).all())
        keys = ["bottle", "lab", "test_id", "substrate"]
        for _, group in scored.groupby("model"):
            pd.testing.assert_frame_equal(group[keys].sort_values("bottle").reset_index(drop=True),
                                          roster[keys].sort_values("bottle").reset_index(drop=True))
        labs = losses(scored)
        saved = pd.read_csv(DEST / "labs.csv", index_col="lab")
        pd.testing.assert_frame_equal(labs, saved.rename_axis(columns="model"))
        self.assertEqual(len(labs), 12)
