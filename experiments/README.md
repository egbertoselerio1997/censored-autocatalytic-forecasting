# Experiments

Run the [complete reproduction](reproduce.py) from the root with `uv run --locked python -m experiments.reproduce`.
The pinned input files and bottle-level results are regenerated locally. A complete run replaces
derived study outputs. It leaves the historical transfer lock and reference records alone.

1. [Acquisition](../scripts/acquire.py) downloads and verifies the European sources. The benchmark module constructs development features.
2. [Study](study.py) cross-validates AAOC and all 12 comparators with whole-laboratory folds. It uses the same calibration and regression search on all development data to forecast the other three groups. The later campaign uses separate E and R identifiers. Cohort-prefixed bottle IDs prevent collisions between archives.
3. The study saves fold-specific settings, all-development settings, forecasts and four scored datasets in `results/study/`. It does not mix responses across cohorts.
4. [Export](../manuscript/export_data.py) checks sample counts, completeness and laboratory separation and generates numerical evidence. [Render](../manuscript/render.py) regenerates the article and checks every table row in the PDF.

The [model](../src/methane_forecast/activity.py) takes a calibrated parameter vector, class medians,
prefix summaries and the gross first-order forecast. The [calibration and rate routines](../src/methane_forecast/odds.py)
are shared with diagnostic experiments. [Global transfer](global_transfer.py) supplies comparator tuning,
including the net-feature ExtraTrees control, and [benchmark checks](benchmark_checks.py) supplies absolute-loss CatBoost.

## Design provenance

The [exploration record](revision_results/README.md) documents how design choices were made and why the
two main transfer samples are exploratory. Its development benchmark used a different feature panel.
Use the article tables for the common 13-method comparison. The archived reference code, protocol and
original file hashes are retained to audit the choice made before reference outcomes were extracted.
The standalone learning-curve, sludge, panel, resistance and other research modules are optional
diagnostics. None is needed for the article build.
