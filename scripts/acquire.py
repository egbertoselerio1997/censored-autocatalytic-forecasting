"""Rebuild the original development inputs without exporting reserved methane."""

import argparse

import truststore

from methane_forecast.audit_datasets import OUT, archive
from methane_forecast.inventory import prepare_loading
from methane_forecast.reference import prepare_reference


def acquire(refresh=False):
    truststore.inject_into_ssl()
    OUT.mkdir(parents=True,exist_ok=True)
    cohort, readings = (OUT/f"{name}.csv" for name in ("archive_cohort","development_readings"))
    if refresh or not (cohort.exists() and readings.exists()):
        roster, development = archive()
        roster.to_csv(cohort,index=False)
        development.to_csv(readings,index=False)
    for name, build in (("loading",prepare_loading),("reference",prepare_reference)):
        target=OUT/f"development_{name}.csv"
        if refresh or not target.exists():
            build().to_csv(target,index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh",action="store_true",help="Refresh inferred values from the pinned source")
    acquire(parser.parse_args().refresh)
