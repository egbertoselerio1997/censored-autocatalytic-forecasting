# Acquisition

[acquire.py](acquire.py) verifies the pinned older interlaboratory source and writes the schedule cohort, development methane readings and development-only loading and blank summaries. `--refresh` rebuilds those local files. It does not export reserved outcome volumes.

The [global archive loader](../src/methane_forecast/global_archive.py) checks source hashes and parses only permitted prefix or target values. The [transfer runner](../experiments/global_transfer.py) calls it separately during freeze and scoring. [Data attribution](../data/README.md) lists source licenses.
