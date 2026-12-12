import unittest

import pandas as pd

from methane_forecast.audit_datasets import OUT, qualify


class CohortTests(unittest.TestCase):
    def test_schedule_uses_only_the_prefix_and_a_real_target(self):
        schedules = {
            "ok": [0, 2, 5, 6, 8, 13, 15],
            "late_anchor": [1, 2, 7.1, 14],
            "stale_anchor": [1, 2, 4, 14],
            "no_target": [1, 2, 6, 12, 16],
        }
        keys = [(b, t) for b, times in schedules.items() for t in times]
        result = qualify(pd.DataFrame(keys, columns=["bottle", "day"]))
        self.assertEqual(list(result.index), ["ok"])
        self.assertEqual(list(result.loc["ok"]), [3, 6, 13])

    def test_release_separates_all_units_and_contains_only_permitted_readings(self):
        if not all((OUT/name).exists() for name in ("archive_cohort.csv","development_readings.csv")):
            self.skipTest("Run scripts.acquire to exercise the pinned release")
        c = pd.read_csv(OUT / "archive_cohort.csv")
        d = pd.read_csv(OUT / "development_readings.csv")
        dev, reserved = (c[c.partition == label] for label in ["development", "reserved"])
        for key in ["lab", "test_id", "bottle"]:
            self.assertTrue(set(dev[key]).isdisjoint(reserved[key]))
        self.assertEqual((dev.lab.nunique(), reserved.lab.nunique()), (22, 12))
        p = d[d.role == "prefix"]
        t = d[d.role == "target"]
        self.assertEqual(set(d.role), {"prefix", "target"})
        self.assertEqual(set(p.bottle), set(dev.bottle))
        self.assertTrue((p.day <= 7).all())
        self.assertTrue(t.bottle.is_unique)
        expected = dev.set_index("bottle").target_day.sort_index()
        pd.testing.assert_series_equal(t.set_index("bottle").day.sort_index(), expected, check_names=False)
    def test_archive_inventory_does_not_export_external_responses(self):
        names=("external_schedule","sludge_schedule")
        if not all((OUT/(name+".csv")).exists() for name in names):
            self.skipTest("Run methane_forecast.audit_datasets to exercise historical schedule acquisition")
        for name in names:
            manifest = pd.read_csv(OUT / (name + ".csv"))
            self.assertLessEqual(set(manifest), {"condition", "bottle", "n_positive_prefix",
                                                "anchor_day", "target_day"})
            self.assertTrue(manifest.target_day.between(13, 15).all())


if __name__ == "__main__":
    unittest.main()
