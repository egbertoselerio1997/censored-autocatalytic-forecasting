"""Fit fractional gain between the absolute-inventory and relative-rate limits."""

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor

from .benchmark import OUT,weights,wmedian,losses
from .reference import ReferenceBench,full_data


def elasticity_grid():
    settings=[(g,b,e) for g in (0.,.5,1.) for b in (0.,.5,1.) for e in (0.,.5,1.)]
    return {"elastic_gain":settings,"elastic_no_loading":[v for v in settings if v[0]==v[2]==0],
            "elastic_no_rate":[v for v in settings if v[1]==0],"elastic_no_standard":[v for v in settings if v[2]==0],
            "log_lad":[(a,) for a in (.0001,.01,.1)]}


class ElasticBench(ReferenceBench):
    def predict(self,name,p,i,j):
        if name not in elasticity_grid(): return super().predict(name,p,i,j)
        d=self.d
        h=(d.h/d.a).to_numpy()
        speed=.1+.9*np.maximum(0.,4*(1-d.p6.to_numpy()))
        center=np.median(self.cur[i][self.has[i]])
        ref=np.where(self.has,self.cur/center,1.)
        w=weights(d.iloc[i])
        sub=d.substrate.to_numpy()
        if name=="log_lad":
            # The intercept absorbs the arbitrary specific-volume unit in log space.
            X=np.column_stack([np.log(self.q/350),np.log(speed),np.log(ref),
                               sub[:,None]==np.unique(sub[i])])
            fit=QuantileRegressor(quantile=.5,alpha=p[0],solver="highs").fit(
                X[i],np.log((self.y[i]+.005)/h[i]),sample_weight=w)
            return np.maximum(0,h[j]*np.exp(fit.predict(X[j]))-.005)
        g,b,e=p
        scale=h*speed**b*(350*ref**e/self.q)**g
        coef={s:wmedian(self.y[i][m]/scale[i][m],w[m]*scale[i][m])
              for s in np.unique(sub[i]) for m in [sub[i]==s]}
        pooled=wmedian(self.y[i]/scale[i],w*scale[i])
        return scale[j]*np.array([coef.get(s,pooled) for s in sub[j]])


if __name__=="__main__":
    p,s=ElasticBench(full_data()).crossfit(elasticity_grid())
    p.to_csv(OUT/"elastic_predictions.csv",index=False); s.to_csv(OUT/"elastic_settings.csv",index=False)
    print(losses(p).mean().sort_values().to_string())
