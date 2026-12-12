import unittest

import numpy as np
import pandas as pd

from methane_forecast.benchmark import OUT, ROOT, bracket, folds, weights
from methane_forecast.inventory import balance
from methane_forecast.elasticity import ElasticBench
from methane_forecast.odds import censored_median,continuation,fit,forecast
from methane_forecast.reference import full_data

CACHE_READY = (OUT/"development_features.csv").exists() and all(
    (ROOT/"data"/f"development_{name}.csv").exists() for name in ("loading","reference"))


class PhysicalForecasts(unittest.TestCase):
    def test_exact_single_decay_and_multi_pool_bracket(self):
        t=np.arange(0.,15.,.5)
        one=-np.expm1(-.31*t)
        for curve,single in ((one,True),(one-2*np.expm1(-.03*t),False)):
            end=curve[t==14].item()/curve[t==7].item()-1
            lo,hi,acc,_=bracket(t[t<=7],curve[t<=7],14,.5)
            self.assertFalse(acc)
            if single: self.assertAlmostEqual(lo,end)
            else: self.assertLess(lo,end)
            self.assertLess(end,hi)

    def test_transfer_for_unequal_horizons_and_endpoint_limits(self):
        cap,k=320.,.23
        zi,zj,hi,hj=110.,160.,7.3,6.1
        dj=(cap-zj)*(-np.expm1(-k*hj))
        pred=balance(zi,zj,dj,hi,hj,np.exp(-7*k))
        self.assertAlmostEqual(pred,(cap-zi)*(-np.expm1(-k*hi)))
        self.assertAlmostEqual(balance(zi,zj,dj,hi,hj,1.),dj*hi/hj)
        self.assertAlmostEqual(balance(zi,zj,dj,hi,hj,0.),dj+zj-zi)
        self.assertAlmostEqual(balance(zi,zj,dj,hi,hj,1-1e-14),dj*hi/hj,places=10)

    def test_substrate_and_lab_weights_do_not_count_replicates_as_labs(self):
        d=pd.DataFrame({"lab":[1,1,1,1,2],"test_id":[1,1,1,2,3],
                        "substrate":["A","A","B","A","B"],"bottle":[1,2,3,4,5]})
        np.testing.assert_allclose(weights(d),[.125,.125,.25,.5,1.])
        masks=folds(d.lab,2)
        self.assertTrue(np.all(np.sum(masks,axis=0)==1))
        for m in masks: self.assertTrue(set(d.lab[m]).isdisjoint(d.lab[~m]))

    @unittest.skipUnless(CACHE_READY,"Run the original grouped benchmark to obtain the development feature cache")
    def test_candidate_predictions_do_not_require_target_laboratory_labels(self):
        d=full_data()
        held=folds(d.lab,5)[0]
        i,j=np.flatnonzero(~held),np.flatnonzero(held)
        blind=d.copy()
        blind.loc[held,"gain"]=np.nan
        original,masked=ElasticBench(d),ElasticBench(blind)
        for name,setting in (("moment_bridge",(0,)),("duration_transfer",(0,4,0)),
                             ("stock_transport",(.3,.5,4)),("standard_transport",(.3,.5,4)),
                             ("elastic_gain",(1.,1.,.5))):
            with self.subTest(model=name):
                pred=original.predict(name,setting,i,j)
                self.assertTrue(np.all(np.isfinite(pred)))
                np.testing.assert_array_equal(masked.predict(name,setting,i,j),pred)


class OddsContinuation(unittest.TestCase):
    def logistic(self,t,B,c,k):
        M=B+c
        return M/(1+(B/c)*np.exp(-k*t))-c

    def test_exact_logistic_and_first_order_recovery(self):
        B,c,k,a,h=300.,40.,.45,6.,7.5
        z=self.logistic(np.array([a/2,.75*a,a,a+h]),B,c,k)
        inc=continuation(np.array([B-z[2]]),np.array([z[2]+c]),np.array([z[2]-z[1]]),np.array([z[1]-z[0]]),
                         np.array([h]),np.array([a/4]),trend=.8,floor=.5*k)
        self.assertAlmostEqual(inc.item(),z[3]-z[2],places=9)
        e=B*-np.expm1(-k*np.array([a/2,.75*a,a,a+h]))
        first=continuation(np.array([B-e[2]]),np.array([np.inf]),np.array([e[2]-e[1]]),np.array([e[1]-e[0]]),
                           np.array([h]),np.array([a/4]))
        self.assertAlmostEqual(first.item(),e[3]-e[2],places=9)
        far=continuation(np.array([B-e[2]]),np.array([e[2]+1e12]),np.array([e[2]-e[1]]),np.array([e[1]-e[0]]),
                         np.array([h]),np.array([a/4]))
        self.assertAlmostEqual(far.item(),first.item(),places=6)

    def test_censored_plateau_median(self):
        rng=np.random.default_rng(3)
        draws=300*np.exp(.2*rng.standard_normal(2_000_000))
        for z in (150.,300.,380.):
            self.assertAlmostEqual(censored_median(300.,z,.2)/np.median(draws[draws>z]),1.,places=2)
        self.assertAlmostEqual(censored_median(300.,1.,.2),300.,places=6)

    def test_trend_free_increment_is_monotone_in_reserve(self):
        rng=np.random.default_rng(5)
        n=20000
        u=rng.uniform(1,500,n); c2=u*rng.uniform(0,.95,n); c1=rng.uniform(0,200,n)
        h=rng.uniform(1,12,n); cell=h/rng.uniform(1,8,n)
        R=rng.uniform(.01,800,n)
        for floor in (None,.05):
            lo=continuation(R,u,c2,c1,h,cell,floor=floor)
            hi=continuation(R*1.01,u,c2,c1,h,cell,floor=floor)
            self.assertGreaterEqual((hi-lo).min(),-1e-10)

    def test_trend_free_increment_has_finite_large_reserve_ceiling(self):
        u, last, h, cell = 80., 5., 7., 1.75
        for floor in (0.,.135):
            with self.subTest(floor=floor):
                ceiling=u*np.expm1(max(-h/cell*np.log1p(-last/u),floor*h))
                increments=continuation(np.array([1e3,1e6,1e10]),u,last,4.,h,cell,floor=floor)
                self.assertTrue((increments<ceiling).all())
                self.assertAlmostEqual(increments[-1],ceiling,places=5)

    @unittest.skipUnless(CACHE_READY,"Run the original grouped benchmark to obtain the development feature cache")
    def test_odds_forecast_ignores_target_laboratory_labels(self):
        d=full_data()
        held=folds(d.lab,5)[0]
        i,j=np.flatnonzero(~held),np.flatnonzero(held)
        blind=d.copy()
        blind.loc[held,"gain"]=np.nan
        out=[]
        for data in (d,blind):
            theta,plateau,p,opt,_=fit(data,"censored_odds",i,rounds=1)
            out.append(forecast(theta,plateau,p,opt)[j])
        self.assertTrue(np.all(np.isfinite(out[0])))
        np.testing.assert_array_equal(out[0],out[1])


if __name__=="__main__":
    unittest.main()
