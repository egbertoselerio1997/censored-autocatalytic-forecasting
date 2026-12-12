"""Repeat selected nested comparisons with fewer entire development laboratories."""

import pandas as pd

from methane_forecast.benchmark import OUT
from methane_forecast.reference import ReferenceBench, full_data, standard_grid


def run():
    bench=ReferenceBench(full_data())
    options=standard_grid()
    families={name:options[name] for name in ("standard_transport","standard_terminal","ref_extra_trees")}
    rows=[];settings=[]
    for n in (5,10):
        p,s=bench.crossfit(families,train_limit=n)
        rows.append(p.assign(training_labs=n))
        settings.append(s.assign(training_labs=n))
    pd.concat(rows).to_csv(OUT/"size_predictions.csv",index=False)
    pd.concat(settings).to_csv(OUT/"size_settings.csv",index=False)


if __name__=="__main__":
    run()
