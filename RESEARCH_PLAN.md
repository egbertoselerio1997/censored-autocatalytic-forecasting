# AAOC evaluation specification

This is a description of the completed analysis. It is not a preregistration.

## Cohorts and eligible observations

Use the pinned European and global archives cited in the [project guide](README.md#data-and-attribution).
Require three distinct positive observation times through day 7, an anchor on days 5?7 with positive
gross output and a measurement on days 13?15 nearest day 14, choosing the earlier reading on ties.
Linearly interpolate the first-week record, carrying the first value back to a missing origin. Use only
blank data through the target anchor. Match global blanks by laboratory, round, set and submission.

Assign European laboratories by the original hash split. Use 22 for calibration and 12 for the holdout.
For the global campaign use cellulose and wheat straw. Keep E and R laboratories separate.
The study uses all eligible records. The holdout evaluation was added after development. Its errors
and the evaluation laboratory errors informed choices of structure and coefficients. Only the 22
development laboratories supply fitted parameters, blank imputations and comparator tuning.
The [reference specification](experiments/revision_protocol.md) and [reference hashes](experiments/revision_results/reference_hashes.csv)
document the rule fixed before reference scoring. Those sites may overlap earlier institutions.

## Estimation and assessment

Use five laboratory folds in development and four inner laboratory folds to tune the regression
models. Refit on the full development group for the other three samples. Apply the same predictors,
including measurement-method omission, in every cohort. Fit one median per class and five shared
parameters using the working loss in the article. Apply the activity adjustment (0.5), positive
trend attenuation (0.75) and strict two-interval domain check. Report the deployed AAOC forecast,
12 comparators and three one-component restrictions evaluated at the same calibration.

Use absolute fractional gain error with equal weighting by bottle within class, class within test,
test within laboratory and laboratory within cohort. Repeat for mL error. Compare paired laboratory
differences against both ExtraTrees configurations with descriptive two-sided Student intervals
using n?1 degrees of freedom. A negative difference favours AAOC. Recompute weights within subgroups.
Laboratory omissions in the sensitivity analysis do not change the main sample.
