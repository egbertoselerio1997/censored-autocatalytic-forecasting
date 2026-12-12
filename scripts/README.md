# Acquisition

The [European loader](acquire.py) writes the schedule roster, development readings and loading summaries.
Use `uv run --locked python -m scripts.acquire --refresh` to refresh those files. The
[study runner](../experiments/study.py) constructs the held-out inputs separately and uses the
[global loader](../src/methane_forecast/global_archive.py) for evaluation and reference laboratories.
The loaders verify pinned source hashes. See [source attribution](../README.md#data-and-attribution).
