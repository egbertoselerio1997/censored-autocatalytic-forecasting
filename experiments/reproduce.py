"""Rebuild the AAOC study from pinned archives and verify the article."""
from experiments import study
from methane_forecast.benchmark import dataset
from scripts.acquire import acquire


def run():
    acquire(refresh=True)
    study.DEST.mkdir(parents=True, exist_ok=True)
    dataset().to_csv(study.OUT/"development_features.csv", index=False)
    study.cross_validate()
    study.transfer()
    from manuscript import export_data, render
    export_data.run()
    render.run()


if __name__ == "__main__":
    run()
