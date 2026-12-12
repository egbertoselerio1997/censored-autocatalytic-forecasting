# Activity-adjusted odds continuation for forecasting cumulative production across sites

**Egberto F. Selerio Jr.** ? University of San Carlos, Cebu City, Philippines

[Article PDF](manuscript/manuscript.pdf) ? [LaTeX source](manuscript/manuscript.tex) ? [Graphical abstract](manuscript/graphical_abstract.pdf) ? [Zenodo collection](https://doi.org/10.5281/zenodo.25121366)

Activity-adjusted odds continuation (AAOC) forecasts the next increment of a saturating process using repeated batches from known material classes. It combines a class-level capacity distribution with a rate inferred from the batch's recent production. This repository implements the framework for methane production in batch digestion assays. The target is additional measured methane near day 14 given observations through day 7. The study does not estimate certified ultimate methane potential.

## Model

For cumulative output $V$ at origin $a$ and horizon $h$, forecast fractional gain $g=V(a+h)/V(a)-1$. Let $z$ denote net specific output, $c$ a catalytic stock and $v_1,v_2$ the two latest nonnegative net increments, in time order.

1. Estimate a capacity distribution for each class and condition it on exceeding $z$. Call the residual capacity at its conditional median $R_0$.
2. If $z+c$ is no greater than $v_1+v_2$, use a first-order fit to the gross production prefix. Otherwise use the adjusted reserve $R=\sqrt{R_0^2+(0.5v_2)^2}$.
3. Compute two consecutive log-odds decrements. Multiply the fitted trend exponent by 0.75 for acceleration, retaining the full exponent for deceleration. Apply a minimum rate and project the net increment forward.
4. Add the separately projected background on the net branch and divide by the gross anchor in specific units.

[activity.py](src/methane_forecast/activity.py) implements the forecast, [odds.py](src/methane_forecast/odds.py) supplies calibration and kinetic primitives, and [study.py](experiments/study.py) applies the method and 12 comparators to the same eligible records. The five shared calibration parameters and five class medians are fitted on development laboratories. The two additional coefficients are empirical design choices. The methane adapter fixes the five feed codes and VS-based units. Other applications require appropriate classes, scales, calibration and testing.

## Results

Laboratory-balanced mean absolute error in fractional gain is lower for more accurate forecasts.

| Sample | Laboratories | Bottles | AAOC | ExtraTrees | ExtraTrees with net features | XGBoost | CatBoost, squared loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| European grouped development | 22 | 664 | 0.14093 | 0.19721 | 0.18613 | 0.20289 | 0.20410 |
| European holdout | 12 | 437 | 0.08244 | 0.10629 | 0.10880 | 0.13446 | 0.11594 |
| Global evaluation | 23 | 183 | 0.13889 | 0.18653 | 0.20453 | 0.20359 | 0.24355 |
| Global reference | 6 | 69 | 0.04917 | 0.06738 | 0.05230 | 0.05945 | 0.07395 |

The European holdout and global evaluation responses were excluded from fitting but informed structural decisions. The reference predictions were recorded before extracting their targets. Those laboratories belong to the global campaign and may overlap earlier institutions. AAOC has the lowest mean MAE in all four samples. ExtraTrees has a lower median laboratory error and a lower wheat-straw MAE in the global evaluation sample. These retrospective results do not establish universal superiority, equivalence or operational readiness.

See the [evaluation specification](RESEARCH_PLAN.md), [laboratory errors](manuscript/data/laboratories.csv) and [article tables](manuscript/data/table_cells.csv).

## Reproduction

Install a current version of [uv](https://docs.astral.sh/uv/) with Python 3.14.5 support and either pdfLaTeX with the Elsevier article class or Tectonic. From the repository root, install the locked environment and rebuild the PDF offline from the supplied evidence.

```powershell
uv sync --locked
uv run --locked python -m manuscript.render
```

To download the pinned archives, refit all models, recompute all manuscript evidence and compile the article, run the full pipeline. Raw records and bottle-level outputs stay in local ignored directories.

```powershell
uv run --locked python -m experiments.reproduce
uv run --locked python -m unittest discover -s tests -v
```

The [experiment guide](experiments/README.md) explains stages and outputs. The [article guide](manuscript/README.md) describes figure generation, numerical checks and the submission bundle.

## Data and attribution

- European measurements from Hafner et al., [Cleaner Chemical Engineering 4, 100065](https://doi.org/10.1016/j.clce.2022.100065). [Pinned archive](https://github.com/sashahafner/BMP-kinetics-paper-2022/tree/55715f3be465802ded0b35ebb34ea5e0525107fe) and [MIT notice](https://github.com/sashahafner/BMP-kinetics-paper-2022/blob/55715f3be465802ded0b35ebb34ea5e0525107fe/LICENSE).
- Global measurements from Hafner et al., [Bioresource Technology 446, 134136](https://doi.org/10.1016/j.biortech.2026.134136). [Pinned archive](https://github.com/AU-BCE-EE/Hafner-2026-IL-BMP/tree/a4e3dc1a6fdadc3339dc3b49271d7790e5c51c93) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The study selects eligible observations, derives features and reports aggregated errors.

The work was funded by the Department of Science and Technology of the Philippines through the Engineering Research and Development for Technology scholarship awarded to Egberto F. Selerio Jr. at the University of San Carlos.
