# Weighted alert burden and policy transfer

We replayed six alert policies on hourly scores. The policies were hourly thresholding, four- and eight-hour cooldowns, two- and three-hour confirmation, and two-hour confirmation with an eight-hour cooldown. Confirmation requires consecutive observed above-threshold hours and resets at gaps or a new stay. A cooldown allows a new alert at the boundary and starts again only when an alert is emitted.

This file specifies the score and selection procedure. Results for all models are in [weighted_alert_policies/README.md](weighted_alert_policies/README.md).

## Score and selection

Cost per 100 observed patient-days is 100 times the sum of the weighted components divided by observed patient-days.

- False alerts have weight 1. These are alerts in nonseptic stays or outside the six-hour window ending at estimated onset. The output separates premature and late alerts.
- Each septic stay without a timely alert counts as one missed case. The missed-case weight ranges over 1, 5, 10, 20, 50, 100, and 200. Because false alerts are counted per emitted alert and missed cases once per stay, this weight is the number of false alerts accepted per additional septic case detected. The default is 50 (see [weighted_alert_policies/README.md](weighted_alert_policies/README.md#choice-of-weights)).
- For detected stays with usable onset timing, warning shortfall is (6 − hours of warning from the first timely alert) / 6. Its weight ranges over 0, 1, and 2 (default 1).
- Each alert within eight hours of the previous emitted alert in the same stay adds one repeat interruption. Its marginal weight ranges over 0, 0.5, and 1 (default 0.5). A repeat can also carry the false-alert penalty.

The Phase 1 literature review motivates the components. Wong et al. describe high volumes of evaluation and missed cases. Miller et al. discuss actionability. Adams et al. link rapid clinician confirmation to outcomes in an observational cohort, and the 2026 multicenter Epic validation tests eight-hour silencing and reports the number of patients evaluated per sepsis case. The numeric weights represent sensitivity scenarios. See [the Phase 1 literature review](../../phase1/alert_fatigue_review.md).

Thresholds come from source validation score quantiles, with all-alert and no-alert endpoints. For each weight combination we select separately from hourly thresholding and from all policies. We report selections within each model and pooled across model variants. All source-selected settings are applied unchanged to the internal test set and the external hospital. The external grid minimum uses the same candidates, so a positive gap measures transfer loss relative to this finite grid.

Onset is estimated as the first positive Challenge label plus six hours. If that label is positive at entry, onset timing may be left-censored. The primary analysis includes these stays in detection and excludes them from lead-time summaries and warning shortfall. The sensitivity run also excludes them from false- and missed-alert terms while retaining their contributions to volume and repeats. The replay estimates potential interruptions and does not observe clinician fatigue.

## Reproduce

Run from the repository root with NumPy and pandas. Parquet input also requires PyArrow. The script evaluates every finite score column beginning with `prob_`, including the winner's transformed utility scores. Those scores can be thresholded without interpreting them as calibrated probabilities.

```bash
python cph100-phase2-eval/src/eval_alert_policies.py out/predictions.parquet cph100-phase2-eval/phase2/weighted_alert_policies/source_A_primary
python cph100-phase2-eval/src/eval_alert_policies.py out/predictions.parquet cph100-phase2-eval/phase2/weighted_alert_policies/source_A_excluding_entry_positive --exclude-entry-positive
python cph100-phase2-eval/src/eval_alert_policies.py out_trainB/predictions.parquet cph100-phase2-eval/phase2/weighted_alert_policies/source_B_primary --source B
python cph100-phase2-eval/src/eval_alert_policies.py out_trainB/predictions.parquet cph100-phase2-eval/phase2/weighted_alert_policies/source_B_excluding_entry_positive --source B --exclude-entry-positive
```

Each run produces a policy grid, a default scenario table, and a sensitivity table covering all 63 weight combinations. Adding `--from-grid` and passing a saved `policy_grid.csv` instead of predictions reruns only the selection step, which is enough when only the weights change.
