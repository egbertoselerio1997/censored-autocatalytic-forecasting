import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiments.revised_odds import revised
from experiments.revision import BASE, DEST, lab_errors
from methane_forecast import odds


class RevisionTests(unittest.TestCase):
    def setUp(self):
        self.theta = np.array([0., 0., -2., .8, -2.])
        self.plateau = np.full(5, 320.)
        self.p = SimpleNamespace(n=5, sub=np.zeros(5,dtype=int), z=np.array([-2.,9.,10.,150.,150.]),
                                 c1=np.array([0.,5.,5.,5.,50.]), c2=np.array([0.,5.,5.,30.,5.]),
                                 cell=np.full(5,1.75), h=np.full(5,7.), q=np.full(5,200.),
                                 isr=np.ones(5), b100=np.full(5,10.), e1=np.ones(5), e2=np.ones(5))
        self.first = np.full(5,.123)

    def test_domain_includes_earlier_cell_and_exact_boundary(self):
        y = revised(self.theta,self.plateau,self.p,self.first,activity=0,acceleration=1)
        np.testing.assert_array_equal(y[:2],self.first[:2])
        original = odds.forecast(self.theta,self.plateau,self.p,odds.flags(BASE))
        np.testing.assert_allclose(y[2:],original[2:])
        self.assertTrue((y[2:]!=self.first[2:]).all())

    def test_only_accelerating_forecast_is_damped(self):
        full = revised(self.theta,self.plateau,self.p,self.first,acceleration=1)
        y = revised(self.theta,self.plateau,self.p,self.first)
        self.assertLess(y[3],full[3])
        self.assertEqual(y[4],full[4])

    def test_all_pairs_and_domain_counts(self):
        if not (DEST/"global_diagnostics.csv").exists():
            self.skipTest("Run experiments.revision for campaign diagnostics")
        for name,n,l,invalid in [("development",664,22,0),("holdout",437,12,0),("global",183,23,6)]:
            d = pd.read_csv(DEST/f"{name}_diagnostics.csv")
            self.assertEqual((len(d),d.bottle.nunique(),d.lab.nunique(),d.invalid.sum()),(n,n,l,invalid))
            self.assertTrue(np.isfinite(d.revised).all())
            np.testing.assert_allclose(d.revised[d.invalid],d.first_order[d.invalid])
            np.testing.assert_allclose(d.fallback[~d.invalid],d[BASE][~d.invalid])
            errors = lab_errors(d,["revised"])
            saved = pd.read_csv(DEST/"labs.csv").query("sample==@name")
            np.testing.assert_allclose(errors.revised,saved.revised)


if __name__=="__main__":
    unittest.main()
