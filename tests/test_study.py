"""The AAOC paper and replay must use the same cohorts, forecasts and weights."""
import unittest

import numpy as np
import pandas as pd

from experiments.study import DEST, MODEL, MODELS, ABLATIONS, apply_model
from manuscript.export_data import BASIS, SAMPLES, errors
from manuscript.make_figures import table_rows
from methane_forecast.benchmark import folds
from methane_forecast.activity import forecast
from experiments.revised_odds import revised
from methane_forecast import odds


class StudyTests(unittest.TestCase):
    def test_article_panel(self):
        labs = pd.read_csv(BASIS/"laboratories.csv",dtype={"lab":str})
        self.assertFalse(labs.duplicated(["sample","lab"]).any())
        rows = table_rows()["panel"]
        self.assertEqual(len(rows),len(MODELS))
        for sample,(_,_,n) in SAMPLES.items():
            g = labs[labs["sample"]==sample]
            self.assertEqual(len(g),n)
            cols = [*MODELS,*ABLATIONS]
            self.assertTrue(np.isfinite(g[cols]).all().all())
            self.assertTrue((g[cols]>=0).all().all())
        for name,line in zip(MODELS,rows,strict=True):
            expected = [f"{labs.loc[labs['sample']==s,name].mean():.5f}" for s in SAMPLES]
            self.assertIn(" & ".join(expected),line)

    def test_model_does_not_need_outcomes(self):
        d = pd.DataFrame(dict(substrate=["CEL","SD"],anchor=[60.,200.],feed_gvs=[1.,1.],
                              inoc_gvs=[2.,2.],h=[7.,7.],a=[7.,7.],n_blank=[2,2],
                              b50=[40.,4.],b75=[60.,8.],b100=[70.,10.],
                              p4=[.9,.6],p6=[.99,.77]))
        p = odds.Prefix(d)
        self.assertIsNone(p.y)
        args = (odds.START,odds.PLATEAU_START,p,[.03,.25])
        y = forecast(*args)
        self.assertEqual(y[0],.03)
        self.assertNotEqual(y[1],.25)
        np.testing.assert_allclose(y,revised(*args))
        train = pd.DataFrame({"lab":[1]})
        for target in [train, pd.DataFrame({"lab":[2],"gain":[.01]})]:
            with self.assertRaises(ValueError):
                apply_model(train,target,None)

    def test_replayed_evidence(self):
        if not (DEST/"reference.csv").exists():
            self.skipTest("Run experiments.reproduce to audit raw predictions")
        labs = pd.read_csv(BASIS/"laboratories.csv",dtype={"lab":str})
        for sample,(_,n,_) in SAMPLES.items():
            d = pd.read_csv(DEST/f"{sample}.csv")
            self.assertEqual(len(d),n)
            self.assertEqual(d.bottle.nunique(),n)
            if sample=="development":
                for k,mask in enumerate(folds(d.lab,5)):
                    np.testing.assert_array_equal(d.fold==k,mask)
            self.assertEqual(d.fallback.sum(),6 if sample=="global" else 0)
            got = errors(d)
            got.index = got.index.astype(str)
            saved = labs[labs["sample"]==sample].set_index("lab")
            pd.testing.assert_frame_equal(got.sort_index(),saved[got.columns].sort_index())

    def test_reference_artifacts(self):
        import hashlib
        folder = BASIS.parents[1]/"experiments"/"revision_results"
        hashes = pd.read_csv(folder/"reference_hashes.csv",index_col=0).iloc[:,0]
        for name,expected in hashes.items():
            path = folder/name if name=="forecasts.csv" else folder.parent/name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),expected)
        if (DEST/"reference.csv").exists():
            archived = pd.read_csv(folder/"forecasts.csv").set_index("bottle").sort_index()
            replay = pd.read_csv(DEST/"reference.csv").set_index("bottle").sort_index()
            pd.testing.assert_index_equal(archived.index,replay.index)
            np.testing.assert_allclose(archived.revised,replay[MODEL],atol=1e-12,rtol=0)
            np.testing.assert_allclose(archived[list(MODELS[1:])],replay[list(MODELS[1:])],atol=1e-12,rtol=0)
