import unittest

import numpy as np
import pandas as pd

from methane_forecast import odds
from methane_forecast.panel_forecasts import panels
from methane_forecast.reserve_update import conditional_plateaus,curvature_forecast
from methane_forecast.resistance_odds import resistance_increment


def prefixes():
    return pd.DataFrame(dict(
        substrate=["CEL","SD","SC"], gain=[.4,.3,.2], anchor=[160.,210.,540.],
        feed_gvs=[1.,1.2,1.], inoc_gvs=[2.,3.,2.], a=[7.,6.,5.], h=[7.,8.,9.],
        n_blank=[1,0,1], b50=[2.,0.,4.], b75=[3.,0.,5.], b100=[4.,0.,7.],
        p4=[.3,.4,.8], p6=[.65,.75,.9],
    ))


class ThirdStageModels(unittest.TestCase):
    def test_extreme_conditioning_preserves_finite_positive_reserve(self):
        z=np.array([1.,300.,600.,10000.])
        b=conditional_plateaus(np.full(4,320.),z,.1,np.array([.1,.5,.9]))
        self.assertTrue(np.isfinite(b).all())
        self.assertTrue((b>z[:,None]).all())
        self.assertTrue((np.diff(b,axis=1)>0).all())

    def test_no_curvature_update_reproduces_the_original_odds_model(self):
        p=odds.Prefix(prefixes(),np.arange(2))
        actual=curvature_forecast(np.r_[odds.START,-.3,0.],odds.PLATEAU_START,p,False,False)
        expected=odds.forecast(odds.START,odds.PLATEAU_START,p,odds.flags("censored_odds"))
        np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-10)

    def test_resistance_clock_and_classical_limits(self):
        R=np.array([1.,10.,300.]);u=np.array([100.,30.,80.])
        c2=np.array([.1,2.,4.]);c1=.8*c2
        h=np.array([6.,7.,9.]);cell=np.array([1.5,1.7,1.4])
        for eta in (0.,.2,1.,2.,5.):
            with self.subTest(eta=eta):
                D=resistance_increment(R,u,c2,c1,h,cell,eta)
                lhs=-np.log1p(-D/R)+eta*np.log1p(D/u)
                rhs=(np.log1p(c2/R)+eta*np.log(u/(u-c2)))*h/cell
                np.testing.assert_allclose(lhs,rhs,atol=1e-8)
                if eta in (0.,1.):
                    expected=odds.continuation(R,u if eta else np.full(3,np.inf),c2,c1,h,cell)
                    np.testing.assert_allclose(D,expected,atol=1e-8)

    def test_panel_never_uses_a_later_companion_reading(self):
        d=pd.DataFrame(dict(bottle=[1,2],test_id=[1,1],substrate=["CEL","SC"],a=[5.,7.],
                            feed_gvs=[1.,1.],inoc_gvs=[1.,1.],b50=[0.,0.],b75=[0.,0.],b100=[0.,0.]))
        records=pd.DataFrame([(b,t,float(t*t),"prefix" if t<=7 else "target")
                              for b in (1,2) for t in (0,1,2,4,5,6,7,14)],
                             columns=["bottle","day","gross_methane_ml","role"])
        first=panels(d,records)
        changed=records.copy()
        changed.loc[changed.day>5,"gross_methane_ml"]=1e9
        second=panels(d,changed)
        for expected,actual in zip(first,second):
            np.testing.assert_array_equal(expected[0],actual[0])

    def test_custom_training_weights_reject_invalid_shape(self):
        with self.assertRaisesRegex(ValueError,"training-loss weights"):
            odds.fit(prefixes(),"censored_odds",np.arange(2),training_weight=np.ones(1))


if __name__=="__main__":
    unittest.main()
