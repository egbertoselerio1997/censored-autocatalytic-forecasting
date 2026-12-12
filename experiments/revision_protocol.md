# Exploratory revision and reference comparison

The working revision is experiments.revised_odds.revised with activity 0.5 and
acceleration 0.75. Retain the ten original parameters and existing blank rules.
Use the gross first-order prefix fit when z+c is no greater than the sum of
the two nonnegative net increments. Use the root sum of squares of the pooled
reserve and half the most recent increment, and multiply the positive log-rate
trend by 0.75 elsewhere. This version favored development MAE and avoided a
larger straw loss with a constant trend. The development, original holdout and
later evaluation results all informed exploration.

Separately assess all R-prefixed laboratories in the later archive on the same
two feeds and schedule, with the same prefix, loading and blank conventions.
Use the same fitted models and equal laboratory weights. Save predictions
before parsing the corresponding outcomes. Compare revised, unmodified and
loading ExtraTrees MAE and report every eligible laboratory. Do not tune on
these outcomes. These are experienced reference laboratories and may overlap
the original campaign. They are a supplementary stress test only.
