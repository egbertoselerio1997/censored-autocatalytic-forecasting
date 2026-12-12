# Experiments

[reproduce.py](reproduce.py) runs development fits in dependency order, then forecasts and scores the fixed later campaign. Run individual modules from the project root with `uv run --locked python -B -m <module>`.

| Stage | Modules in execution order |
| --- | --- |
| Development inputs | `scripts.acquire` |
| Original comparison | `methane_forecast.benchmark`, `methane_forecast.inventory`, `methane_forecast.reference`, `methane_forecast.elasticity`, `experiments.learning_curve`, `experiments.sludge_case`, `experiments.benchmark_checks` |
| Odds comparison | `methane_forecast.odds`, then `methane_forecast.odds diagnostics` |
| Additional development redesigns | `methane_forecast.panel_forecasts`, `methane_forecast.reserve_update`, `methane_forecast.resistance_odds`, `methane_forecast.flow_consistency` |
| Frozen transfer | `experiments.global_transfer freeze`, then `experiments.global_transfer score` |
| Article evidence | `manuscript.export_data`, then `manuscript.render` |

[global_transfer.py](global_transfer.py) hashes the protocol, training evidence, implementation, forecast rows and fitted settings before score release. Each run scores only explicitly selected target pairs. A fresh reproduction generates its own lock; it cannot overwrite an existing freeze. The original holdout is not part of any runner. [RESEARCH_PLAN.md](../RESEARCH_PLAN.md) records the exact sampling and inference rules.
