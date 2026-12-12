"""Run the original grouped benchmarks and the declared later-campaign comparison."""

import subprocess
import sys

from experiments.global_transfer import DEST
from methane_forecast.benchmark import ROOT
from scripts.acquire import acquire

STAGES = (
    "methane_forecast.benchmark",
    "methane_forecast.inventory",
    "methane_forecast.reference",
    "methane_forecast.elasticity",
    "experiments.learning_curve",
    "experiments.sludge_case",
    "experiments.benchmark_checks",
    "methane_forecast.odds",
    ("methane_forecast.odds", "diagnostics"),
    "methane_forecast.panel_forecasts",
    "methane_forecast.reserve_update",
    "methane_forecast.resistance_odds",
    "methane_forecast.flow_consistency",
)


def invoke(stage):
    args = (stage,) if isinstance(stage,str) else stage
    subprocess.run([sys.executable,"-B","-m",*args],cwd=ROOT,check=True)


def run():
    if (DEST/"lock.json").exists():
        raise FileExistsError("Use a fresh checkout for end-to-end reproduction; preserve the existing transfer lock")
    acquire()
    for stage in STAGES:
        invoke(stage)
    invoke(("experiments.global_transfer","freeze"))
    invoke(("experiments.global_transfer","score"))
    invoke("manuscript.export_data")


if __name__=="__main__":
    run()
