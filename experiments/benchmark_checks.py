"""Fit two strong comparator checks and replay selected ExtraTrees settings by feature block."""

import ast
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from methane_forecast.benchmark import OUT,PORTABLE_FIELDS,grid,weights,folds,losses
from methane_forecast.inventory import InventoryBench
from methane_forecast.reference import full_data


def check_grid():
    return {"plain_loaded_trees":grid()["extra_trees"],"absolute_boost":grid()["catboost"]}


class CheckBench(InventoryBench):
    def predict(self,name,p,i,j):
        if name=="absolute_boost":
            X,Z=self.design(i,j); depth,log=p
            w=weights(self.d.iloc[i]); y=self.y[i]
            model=CatBoostRegressor(iterations=160,depth=depth,learning_rate=.05,loss_function="MAE",
                                    thread_count=1,random_seed=2026,verbose=False,allow_writing_files=False)
            pred=model.fit(X,np.log1p(y) if log else y,sample_weight=w/w.mean()).predict(Z)
            return np.maximum(0.,np.expm1(pred) if log else pred)
        if name=="plain_loaded_trees":
            raw=self.raw
            try:
                # The first 14 columns are observed prefix summaries. The 8 final columns are loading/blank data.
                self.raw=np.column_stack([raw[:,:14],raw[:,-8:]])
                return super().predict("loaded_extra_trees",p,i,j)
            finally: self.raw=raw
        return super().predict(name,p,i,j)


def replay_tree(d):
    model=CheckBench(d)
    settings=pd.read_csv(OUT/"inventory_settings.csv").query("model=='loaded_extra_trees'")
    reference=pd.read_csv(OUT/"inventory_predictions.csv").query("model=='loaded_extra_trees'").set_index("bottle")
    raw=model.raw; rows=[]
    bound_cols=[PORTABLE_FIELDS.index(f"{side}{k}") for k in range(3) for side in ("lo","hi")]
    fitted_cols=[PORTABLE_FIELDS.index(name) for name in ("first_order","gompertz")]
    for k,m in enumerate(folds(d.lab,5)):
        i=np.flatnonzero(~m);j=np.flatnonzero(m);cfg=ast.literal_eval(settings[settings.fold==k].setting.item())
        for label,X in [("full",raw),("no_kinetic",np.column_stack([raw[:,:14],raw[:,-8:]])),
                        ("no_bounds",np.delete(raw,bound_cols,axis=1)),("no_fitted_curves",np.delete(raw,fitted_cols,axis=1)),
                        ("no_blank",np.column_stack([raw[:,:-8],model.q,model.isr,d.feed_gvs,d.inoc_gvs])),
                        ("no_loading_or_blank",raw[:,:-8])]:
            model.raw=X
            f=model.predict("loaded_extra_trees",cfg,i,j)
            if label=="full": np.testing.assert_allclose(f,reference.loc[d.bottle.iloc[j]].pred,atol=1e-10)
            rows.append(d.iloc[j][["lab","test_id","substrate","bottle","gain"]].assign(model=label,pred=f))
    out=pd.concat(rows);out.to_csv(OUT/"tree_replay.csv",index=False)
    print(losses(out).mean().to_string())


def run():
    d=full_data()
    p,s=CheckBench(d).crossfit(check_grid())
    p.to_csv(OUT/"check_predictions.csv",index=False); s.to_csv(OUT/"check_settings.csv",index=False)
    print(losses(p).mean().to_string())
    replay_tree(d)


if __name__=="__main__":
    run()
