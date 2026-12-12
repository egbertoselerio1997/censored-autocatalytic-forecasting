# Censored autocatalytic forecasting of second-week methane in batch digestion assays

This repository contains a forecasting model, data acquisition scripts and benchmark runners for early methane
forecasting in batch digestion assays. The model predicts the additional measured methane near day 14 from
readings available through day 7. It does not predict ultimate biochemical methane potential (BMP).

## Interpretation of the study

The proposed model improves on the tested competitors in exploratory development, but its advantage does not pass
the prespecified screen for opening the original laboratory reserve. A later campaign gives a near tie with
loading-informed ExtraTrees and a lower error than bottle-local logistic fitting. The results do not establish
state-of-the-art superiority or equivalence to ExtraTrees.

The later campaign contains new assay records, but the evaluation laboratories are anonymous. Institutional
nonoverlap with the original archive cannot be established. Actual target schedules and finalized gas-volume
corrections may not have been available at forecast time, so the comparisons are retrospective forecast emulations.
The model has not been independently validated on municipal wastewater sludge.

## Model overview

The censored autocatalytic odds continuation predicts the fractional gain

$$
g=\frac{V(t)-V(a)}{V(a)},
$$

where \(V(a)>0\) is gross cumulative methane at the first-week anchor and \(V(t)\) is the measured volume near
day 14. Multiplying the predicted gain by \(V(a)\) gives the predicted additional volume. This gain is not a
percentage of ultimate BMP.

The model separates the blank-adjusted substrate yield from inoculum background production. It combines the recent
net production rate of the bottle with a feed-specific pooled plateau. Its net kinetic relation is

$$
\frac{dz}{dt}=\kappa(B-z)(z+c),
$$

where \(z\) is net specific methane, \(B\) is an effective plateau and \(c\) is a catalytic stock. The ratio
\((B-z)/(z+c)\) declines exponentially under this relation. Given the plateau and catalyst, the last measured
prefix cell identifies the local rate in closed form. The forecast adds a rate trend and floor, continues the blank
with a first-order law and combines the two increments on the gross scale.

The effective plateau is the median of a lognormal population conditioned to exceed the net yield already observed.
Five shared constants and five feed-specific plateaus are fitted by hierarchical weighted absolute error. The fitted
plateaus are forecasting parameters, not estimates of ultimate BMP. The transformed kinetic law is classical
logistic growth; the methodological contribution is the observation-constrained pooled reserve and local-rate
forecasting procedure, not a new growth law.

The trend-free increment is nondecreasing in the plateau and yields a median under the forecast distribution induced
by plateau uncertainty alone. That result does not guarantee a predictive median for the fitted trend-adjusted model
or for the observed target. [FINAL_MODEL.md](FINAL_MODEL.md) gives the equations, estimation algorithm, assumptions
and scope of the theoretical results. [odds.py](src/methane_forecast/odds.py) implements the model and restrictions.

| Model configuration | Code label | Change from the full model |
| --- | --- | --- |
| Censored odds continuation | `censored_odds` | Full ten-parameter forecast |
| Without plateau censoring | `odds_no_censoring` | Removes conditioning of the pooled plateau |
| Without rate floor | `odds_no_floor` | Removes the minimum local rate |
| Without rate trend | `odds_no_trend` | Removes the recent rate-change adjustment |
| First-order limit | `odds_first_order` | Removes the catalytic growth component |
| Without blank imputation | `odds_no_imputation` | Removes training-based imputation for missing eligible blanks |

The matched restrictions are refitted rather than evaluated by deleting a term from the full fit. The comparison
therefore measures the effect of each restriction together with refitting, not an isolated causal effect.

## Case studies and data licences

| Record | Study role | Source and licence |
| --- | --- | --- |
| European interlaboratory BMP archive | Development uses 664 eligible bottles in 69 tests from 22 laboratories. An additional 437 bottles from 12 laboratories remain reserved and unscored. | Hafner et al., [Cleaner Chemical Engineering 4, 100065](https://doi.org/10.1016/j.clce.2022.100065); pinned [archive](https://github.com/sashahafner/BMP-kinetics-paper-2022/tree/55715f3be465802ded0b35ebb34ea5e0525107fe) and [MIT notice](data/Hafner-LICENSE.txt) |
| Later global BMP campaign | Frozen transfer uses 183 cellulose and wheat-straw bottles from 23 anonymous evaluation laboratories and 39 laboratory-rounds. | Hafner et al., [Bioresource Technology 446, 134136](https://doi.org/10.1016/j.biortech.2026.134136); pinned [archive](https://github.com/AU-BCE-EE/Hafner-2026-IL-BMP/tree/a4e3dc1a6fdadc3339dc3b49271d7790e5c51c93), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Mixed-sludge experiment | Seven condition means support an exploratory comparison of portable earlier models. They do not validate the final odds model. | Mompó-Curell et al., [Journal of Water Process Engineering 80, 109160](https://doi.org/10.1016/j.jwpe.2025.109160); [dataset](https://doi.org/10.5281/zenodo.19136630), CC BY 4.0 |

The acquisition and global loader verify pinned source files. The [data attribution](data/README.md) lists
the sources, licences and uses.

## Evaluation protocol

An eligible nonblank bottle has at least three distinct positive observation times by its last reading on days 5–7.
The target is the actual reading closest to day 14 within days 13–15; ties use the earlier reading. Prefix
interpolation uses no later readings, and every forecast uses the same positive-anchor targets. The primary metric
is absolute fractional-gain error, averaged over bottles within feed, feeds within test, tests within laboratory
and laboratories equally. Gross-volume MAE is secondary.

| Comparison | Fitting and selection | Evaluation |
| --- | --- | --- |
| Original development | Nested laboratory-grouped tuning on the 22 development laboratories | Five outer groups of whole laboratories; 664 common bottles |
| Original reserve | Prespecified 10% improvement and projected precision screen | Not opened because the screen failed |
| Later-campaign transfer | Candidate, restrictions and comparator settings fitted using only the original development laboratories | Predictions and settings frozen before parsing the selected later targets; 183 bottles in 23 laboratories |
| Mixed sludge | Portable earlier-model settings selected without sludge targets | Seven condition means, reported separately under two origin conventions |

The development folds informed repeated model design, so their scores are exploratory rather than confirmatory.
The later transfer excludes reference laboratories and unfamiliar feeds by protocol. It uses laboratory as the
unit of comparison, source round as the within-laboratory test, and same-file blanks. The
[evaluation protocol](RESEARCH_PLAN.md) states the complete sampling, weighting, screening and lock rules. The
transfer runner hashes this file into its pre-outcome lock, so it is part of the reproducible pipeline.

## Main results

The table reports laboratory-balanced mean absolute fractional-gain error; lower is better. The later comparison
uses the same 183 targets for every model.

| Model or matched restriction | Development, 22 labs | Later campaign, 23 labs |
| --- | ---: | ---: |
| Censored odds continuation | 0.1441 | 0.18652 |
| Loading-informed ExtraTrees | 0.1893 | 0.18653 |
| Without plateau censoring | 0.1536 | 0.1958 |
| First-order limit, without catalyst | 0.2297 | 0.2404 |
| Without blank imputation | 0.1634 | 0.1824 |
| Bottle-local logistic fit | — | 0.3768 |

The odds model reduces development error by 23.9% relative to ExtraTrees and wins at 15 of 22 laboratories.
The improvement concentrates in a few difficult laboratories, and the projected one-sided upper value for the
prespecified 10% contrast is positive. All five matched restrictions worsen development error. The later campaign
does not reproduce every ablation ranking; the no-imputation refit performs better there even though its bottles
have eligible blanks.

The later odds and ExtraTrees scores differ by less than 0.00002. The odds model wins at 13 of 23 laboratories and
has gross-volume MAE of 135.6 mL against 141.0 mL. Its descriptive one-sided upper limit for the paired 10% contrast
is +0.04699. Cellulose and wheat-straw results differ in direction.

## Repository layout

```text
.
├── pyproject.toml, uv.lock, .python-version   locked Python environment
├── RESEARCH_PLAN.md         evaluation protocol hashed by the transfer lock
├── FINAL_MODEL.md           governing equations, derivations and model results
├── data/                    source attribution and licence
├── scripts/                 pinned original-archive acquisition
├── src/methane_forecast/    model, loaders, comparators and development redesigns
├── experiments/             benchmark orchestration and locked transfer
└── tests/                   numerical, cohort and leakage checks
```

The [experiment guide](experiments/README.md) lists individual stages.

## Requirements

- Python 3.14.5 and [uv](https://docs.astral.sh/uv/). The lockfile fixes the Python dependencies.
- Network access and additional local storage for full source-data reproduction.

## Full reproduction

Run the full pipeline in a fresh checkout. The command downloads the pinned public sources, rebuilds development
inputs, runs the benchmark and redesign stages, freezes later-campaign predictions before target parsing, scores
the fixed comparison.

```powershell
uv sync --locked
uv run --locked python -B -m experiments.reproduce
```

The full comparison can take substantial time. The runner refuses to overwrite an
existing transfer lock; preserve that lock and use a fresh checkout for a new end-to-end run. The original
12-laboratory reserve and previously qualified external cases are not scored. A new run creates its own
pre-outcome lock rather than replacing the historical provenance.

The [stage-by-stage guide](experiments/README.md) lists the modules in dependency order.

## Tests and reproducibility

```powershell
uv run --locked python -B -m unittest discover -s tests -v
```

The tests cover kinetic limits, censored-plateau calculations, hierarchical weighting, blank isolation, future
response parsing and transfer-lock integrity. Tests that require reproduced archive caches skip until their inputs
exist. The local suite passed all 20 tests. Floating-point results
may vary in the last digits across library builds and platforms. The third-stage forecasts matched the archived
values within absolute and relative tolerances of `1e-11`.
