# Weighted alert burden and policy transfer

We replayed six alert policies on hourly scores. The policies were hourly thresholding, four- and eight-hour cooldowns, two- and three-hour confirmation, and two-hour confirmation with an eight-hour cooldown. Confirmation requires consecutive observed above-threshold hours and resets at gaps or a new stay. A cooldown allows a new alert at the boundary and starts again only when an alert is emitted.

## Results for the histogram gradient-boosted baseline

The default scenario weights missed cases at 10, warning shortfall at 1, and repeat alerts at 0.5, in units of one false alert. The models compared here are the two scikit-learn histogram gradient-boosting variants from Phase 1.

| Selection on A validation | A test cost | B cost | A test sensitivity | B sensitivity | A test alerts/day | B alerts/day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hourly thresholding, no alerts selected | 55.25 | 35.97 | 0.0% | 0.0% | 0 | 0 |
| Two consecutive hours plus eight-hour cooldown, threshold 0.14392 | 54.50 | 37.00 | 22.0% | 13.7% | 0.119 | 0.062 |

The selected suppression policy had a median warning of three hours among detected stays with usable timing at both hospitals. On B, its cost exceeded the best grid setting by 1.72 units per 100 patient-days. The retrospective B grid minimum was 35.28 and used the model without measurement-pattern features, an eight-hour cooldown, and threshold 0.34720. B labels were used solely for this retrospective comparison. Because case prevalence differs, compare policies within a hospital and use the B cost gap to assess transfer.

Across 36 weight scenarios, A validation consistently selected a suppression rule when all policies were available, but the preferred rule varied. On B, the rule selected from the larger policy set lowered cost in 13 scenarios and raised it in 23 compared with independently tuning hourly thresholding on A validation. The directional count was unchanged when we excluded stays with a positive first-hour label from timing-dependent penalties. Under the default weights, hourly thresholding selected no alerts because the cost of frequent alerts outweighed the benefit assigned to the additional cases detected. Zero sensitivity makes this an informative reference point for the cost assumptions.

## Score and selection

Cost per 100 observed patient-days is 100 times the sum of the weighted components divided by observed patient-days.

- False alerts have weight 1. These are alerts in nonseptic stays or outside the six-hour window ending at estimated onset. The output separates premature and late alerts.
- Each septic stay without a timely alert counts as one missed case. The missed-case weight ranges over 1, 5, 10, and 20.
- For detected stays with usable onset timing, warning shortfall is (6 − hours of warning from the first timely alert) / 6. Its weight ranges over 0, 1, and 2.
- Each alert within eight hours of the previous emitted alert in the same stay adds one repeat interruption. Its marginal weight ranges over 0, 0.5, and 1. A repeat can also carry the false-alert penalty.

The Phase 1 literature review motivates the components. Wong et al. describe high volumes of evaluation and missed cases. Miller et al. discuss actionability. Adams et al. link rapid clinician confirmation to outcomes in an observational cohort, and the 2026 multicenter Epic validation tests eight-hour silencing. The numeric weights represent sensitivity scenarios. See [the Phase 1 literature review](../phase1/alert_fatigue_review.md).

Thresholds come from source validation score quantiles, with all-alert and no-alert endpoints. For each weight combination we select separately from hourly thresholding and from all policies. We report selections within each model and pooled across model variants. All source-selected settings are applied unchanged to the internal test set and the external hospital. The external grid minimum uses the same candidates, so a positive gap measures transfer loss relative to this finite grid.

Onset is estimated as the first positive Challenge label plus six hours. If that label is positive at entry, onset timing may be left-censored. The primary analysis includes these stays in detection and excludes them from lead-time summaries and warning shortfall. The sensitivity run also excludes them from false- and missed-alert terms while retaining their contributions to volume and repeats. The replay estimates potential interruptions and does not observe clinician fatigue.

## Reproduce

Run from the repository root with NumPy and pandas. Parquet input also requires PyArrow. The script evaluates every finite score column beginning with `prob_`, including the winner's transformed utility scores. Those scores can be thresholded without interpreting them as calibrated probabilities.

```bash
python src/eval_alert_policies.py out/predictions.parquet phase2/alert_policy_A_to_B
python src/eval_alert_policies.py out/predictions.parquet phase2/alert_policy_A_to_B_excluding_entry --exclude-entry-positive
python src/eval_alert_policies.py out_trainB/predictions.parquet phase2/alert_policy_B_to_A --source B
```

For the scikit-learn baseline, supply its generated `predictions.csv.gz` instead. Each run produces a policy grid, a default scenario table, and a sensitivity table covering all 36 weight combinations. The included numerical results are for the two histogram gradient-boosted variants.
