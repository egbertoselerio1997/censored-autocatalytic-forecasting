# Design exploration record

This record preserves the exploratory analyses underlying AAOC. The [article](../../manuscript/manuscript.tex) reports the common benchmark panel. Its development comparators use the same input policy across cohorts. The exploratory development ExtraTrees score below used additional method indicators.

The largest correctable failure was applying a net methane model where its logarithms were undefined. Six cellulose bottles at two laboratories accounted for 68% of the reduction in later-campaign mean absolute error (MAE) achieved by the revision. The remaining improvement came from using recent production to adjust remaining capacity and reducing the response to acceleration.

## Results

Each score averages absolute fractional gain errors across bottles within feed, feeds within test, tests within laboratory and finally laboratories. Lower values are better. The original development score uses five grouped folds. Both test sets used the same 22-laboratory training fit. No test labels entered fitting. Design decisions used the results of all three samples.

| Sample | Labs | Bottles | Original | Revised | Loading ExtraTrees | Revised wins over original |
|---|---:|---:|---:|---:|---:|---:|
| Development | 22 | 664 | 0.14407 | 0.14093 | 0.1893 | 10 |
| Original holdout | 12 | 437 | 0.08261 | 0.08244 | 0.10629 | 8 |
| Later evaluation | 23 | 183 | 0.18652 | 0.13889 | 0.18653 | 17 |
| Later reference | 6 | 69 | 0.06876 | 0.04917 | 0.06738 | 5 |

The development ExtraTrees score comes from the original benchmark, which included method indicators. Both test sets and the reference check omit those indicators. The development odds fits were recomputed. The unmodified odds forecasts were checked against the stored test predictions.

## Failure analysis and specification

1. **Blank correction can invalidate the rate estimate.** Write $u=z+c$ for net specific methane plus catalyst and $\nu_1,\nu_2$ for the earlier and later nonnegative net increments. The earliest log-odds term requires $u-\nu_2-\nu_1>0$. The original implementation replaced nonpositive terms by a small constant. This kept the arithmetic finite even when the assumed trajectory was impossible. No development or holdout bottle violated this condition. Six later evaluation bottles did, all in round two.

   At E03 the estimated blank exceeded gross methane. The mean forecast of 1.239 came entirely from blank continuation, compared with 0.030 observed. At E17 the anchor stock was positive, but reconstructing the earlier stock gave negative values in all three bottles. The mean forecast was 1.106 against 0.810 observed. These inconsistencies do not establish which measurements, if any, were wrong. For these six bottles, use the existing first-order fit to the gross prefix without a separate blank extrapolation. Its mean forecasts were 0.019 and 0.793 respectively. No bottles were removed. The fallback entails a nonlinear prefix fit and a possible discontinuity at the boundary.

2. **The pooled reserve sometimes limits forecasts during active production.** In 47 of 177 mathematically valid later bottles (46 cellulose), the most recent net increment exceeded the original estimated reserve $R$. Their laboratory-balanced signed error was ?0.129, compared with ?0.005 for the other 130. Replace $R$ in both rate estimation and continuation by

   $$R_{\mathrm{adj}}=\sqrt{R^2+(0.5\nu_2)^2}.$$

   This adjustment is small when the recent increment is small relative to the reserve. It reduces the magnitude of signed error in the 47 bottles to 0.088. The original conditioned-plateau median result does not imply optimality of this adjusted reserve.

3. **Accelerating curves can overshoot.** Multiply the fitted trend exponent by 0.75 only when the latest estimated log-odds rate exceeds the preceding one. Retain the original floor and deceleration rule. At E22 in round one the cellulose mean fell from 4.272 with the reserve adjustment alone to 3.744, closer to the observed 3.374. The gain from damping is concentrated at E22. E20 remains a large error and worsens slightly.

The ten original estimates remain unchanged. The factors 0.5 and 0.75 are additional design choices informed by retrospective comparisons. The fallback uses an existing comparator. The revision is therefore a hybrid, and the ten fitted constants alone no longer describe its full complexity.

| Cumulative changes | Development | Holdout | Later evaluation |
|---|---:|---:|---:|
| Original | 0.14407 | 0.08261 | 0.18652 |
| First-order fallback | 0.14407 | 0.08261 | 0.15398 |
| Also adjust the reserve | 0.14142 | 0.08215 | 0.14476 |
| Also damp acceleration | 0.14093 | 0.08244 | 0.13889 |

These changes are order-dependent. A fixed exponent of 0.5 with the same fallback and reserve gave slightly lower errors on the holdout (0.08043) and later evaluation (0.13628). It gave higher development error (0.14169) and worse later wheat-straw performance (0.14205). We chose the asymmetric adjustment for its balance across development and feeds before scoring reference outcomes.

## Limits of the improvement

| Later evaluation subset | Original | Revised | ExtraTrees |
|---|---:|---:|---:|
| Cellulose | 0.19912 | 0.14309 | 0.22095 |
| Wheat straw | 0.13241 | 0.13093 | 0.12381 |
| Round one | 0.17141 | 0.15281 | 0.19817 |
| Round two, cellulose only | 0.23542 | 0.13018 | 0.20584 |
| Excluding E03 and E17 | 0.16380 | 0.14723 | 0.15860 |
| Excluding E03, E17 and E22 | 0.15507 | 0.14596 | 0.14238 |

The later evaluation volume MAE fell from 135.6 to 98.0 mL. Signed fractional error became more negative, moving from ?0.0235 to ?0.0482. The revision wins at 13 of 23 laboratories against ExtraTrees, which retains a lower median laboratory error (0.07465 versus 0.08444). Removing the three influential laboratories reverses the mean ranking against ExtraTrees. These deletions describe sensitivity only. Every primary score retains all eligible bottles.

The paired mean difference against the original on the later evaluation was ?0.04763 with a descriptive 95% Student interval of ?0.10303 to +0.00777. Against ExtraTrees it was ?0.04765 with an interval of ?0.12029 to +0.02500. These intervals use laboratory differences and do not adjust for model exploration. Development folds also share training data. Treat the small holdout change as negligible.

The [reference protocol](../revision_protocol.md) and [implementation](../revised_odds.py) were fixed before extracting the 69 reference outcomes. The comparison used distinct records in the same later campaign. Reference laboratories were experienced and may overlap earlier institutions. The six-laboratory interval against the original spans ?0.0494 to +0.0103. This supports further testing but does not establish general superiority.

**Recommendation.** Use the revised specification for the next external evaluation. Preserve the original locked comparison in the paper and label these results exploratory if included. The case for guarding the mathematical domain is stronger than the case for either exact coefficient. Wheat straw and residual underprediction remain unresolved.

## Reproduction and evidence

To reproduce this optional search after the [main study](../../README.md#reproduction), use a checkout without an existing historical transfer lock and run the commands below.

    uv run --locked python -m experiments.holdout
    uv run --locked python -m experiments.global_transfer freeze
    uv run --locked python -m experiments.global_transfer score
    uv run --locked python -m experiments.revision

The runner writes bottle diagnostics, parameters, reference forecasts and scores under results/revision/. The reference loader verifies its features against the original evaluation loader on all 183 bottles before evaluating the R laboratories. Existing reference forecasts are checked by hash on reruns.

- [Scores](summary.csv), [paired differences](paired.csv) and [laboratory errors](labs.csv) report all primary comparisons. Differences are revised minus comparator. Bias is forecast minus observed gain. The [reference hashes](reference_hashes.csv) identify the archived [reference forecasts](forecasts.csv) and three files in the parent directory. The revised column is AAOC. The forecasts include anchor summaries and omit the target outcomes.
- [Development](development_search.csv), [holdout](holdout_search.csv) and [later evaluation](global_search.csv) contain the complete exploratory sweeps, including repeated controls. Early variants use a gross last-quarter secant at nonpositive anchor stock. The final fallback handles the entire two-cell domain. The [runner](../revision.py) defines all variants, including reserve, floor, spread, catalyst, trend and coupled changes.
- Source measurements come from the [European archive](https://github.com/sashahafner/BMP-kinetics-paper-2022/tree/55715f3be465802ded0b35ebb34ea5e0525107fe) and [global archive](https://github.com/AU-BCE-EE/Hafner-2026-IL-BMP/tree/a4e3dc1a6fdadc3339dc3b49271d7790e5c51c93). The global data are attributed to Hafner et al. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Tables here are derived analyses.
