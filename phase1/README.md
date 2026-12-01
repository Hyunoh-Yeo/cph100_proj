# Phase 1 · Sepsis alert burden and lead time

How does the tradeoff between alert volume and timely sepsis detection change when a threshold selected at one hospital is transferred to another?

Each model's threshold is chosen to maximize Challenge utility on A validation and applied unchanged to A test and B. With that fixed threshold, the LightGBM models fire far fewer alerts in B and miss more cases, while the GRU models keep most of their sensitivity in B at the cost of more alerts and lower PPV.

## Results at the selected threshold

| Model | Variant | Split | Threshold | Case sensitivity | Alert PPV | Alerts per patient-day | Median lead time | Challenge utility |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LightGBM | Full | A test | 0.0248 | 75.1% | 5.43% | 4.42 | 6 h | 0.413 |
| LightGBM | Full | B | 0.0248 | 56.0% | 4.28% | 2.52 | 6 h | 0.260 |
| LightGBM | No measurement-pattern features | A test | 0.0262 | 69.6% | 5.26% | 4.21 | 6 h | 0.371 |
| LightGBM | No measurement-pattern features | B | 0.0262 | 60.2% | 4.30% | 2.80 | 6 h | 0.293 |
| GRU | Full | A test | 0.0446 | 77.3% | 4.32% | 5.80 | 6 h | 0.362 |
| GRU | Full | B | 0.0446 | 70.0% | 3.22% | 4.11 | 6 h | 0.214 |
| GRU | No measurement-pattern features | A test | 0.0448 | 73.3% | 4.23% | 5.21 | 6 h | 0.304 |
| GRU | No measurement-pattern features | B | 0.0448 | 73.5% | 2.90% | 4.63 | 6 h | 0.178 |

For LightGBM with all features, moving from A test to B cut alert volume by about 43% (4.42 to 2.52 per patient-day) and timely case detection by 19 percentage points. In the tradeoff plots the A test and B sensitivity curves nearly overlap at low alert volume, so most of that drop comes from the fixed threshold landing at a lower-volume point on B's curve rather than from worse ranking in B. The GRU models move much less along the curve, keeping sensitivity at 70 to 74% in B but with the lowest alert PPV. Challenge utility ranks LightGBM above GRU in B even though the GRU detects more cases there, which is exactly the kind of tradeoff a single score hides.

Median lead time is 6 hours in every row because the timeliness window ends six hours before onset (see the definitions below), so it does not yet separate the models. A test contained 273 septic stays out of 3,051 and B contained 1,142 out of 20,000. Differences in prevalence and case mix can influence these comparisons.

## Reverse direction: train on B, test on A

To check whether this is specific to moving from A to B, every model was also trained and tuned on hospital B (70/15/15 split, seed 0) and applied unchanged to all of hospital A.

| Model | Variant | Split | Threshold | Case sensitivity | Alert PPV | Alerts per patient-day | Challenge utility |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| LightGBM | Full | B test | 0.0175 | 84.3% | 4.19% | 3.41 | 0.374 |
| LightGBM | Full | A | 0.0175 | 86.3% | 3.15% | 8.75 | 0.283 |
| LightGBM | No measurement-pattern features | B test | 0.0201 | 80.0% | 4.12% | 3.26 | 0.350 |
| LightGBM | No measurement-pattern features | A | 0.0201 | 84.7% | 3.06% | 9.00 | 0.265 |
| GRU | Full | B test | 0.0292 | 78.6% | 4.26% | 2.87 | 0.344 |
| GRU | Full | A | 0.0292 | 80.2% | 2.89% | 8.48 | 0.219 |
| GRU | No measurement-pattern features | B test | 0.0480 | 66.4% | 3.49% | 2.98 | 0.255 |
| GRU | No measurement-pattern features | A | 0.0480 | 73.0% | 3.72% | 5.75 | 0.280 |

The failure flips with the direction. A threshold tuned on A goes quiet in B (fewer alerts, more missed cases), while a threshold tuned on B gets loud in A, roughly 2.5 times as many alerts per patient-day for LightGBM with sensitivity about unchanged. In both directions the fixed threshold does not carry its operating point to the other hospital, and the direction decides whether the cost shows up as missed cases or as extra alerts. Hospital A has a higher sepsis rate than B (8.8% versus 5.7% of stays), which is consistent with A patients scoring higher overall.

Removing measurement-pattern features does not help in this direction. LightGBM without them reaches AUROC 0.756 on A against 0.763 with them, so the gain seen when moving from A to B does not replicate from B to A. B test has only 140 septic stays out of 3,000, so the B test rows are noisier than the A test rows above.

Full results are in [results_trainB/](results_trainB/), with the same files as `results/`.

## Results and supporting analysis

- [Selected thresholds and metrics](results/selected_thresholds.csv)
- [Full threshold sweep](results/threshold_sweep.csv)
- [Hourly discrimination and Challenge utility](results/model_metrics.csv)
- Tradeoff plots for [LightGBM full](results/prob_lgbm_full_tradeoffs.png), [LightGBM without measurement patterns](results/prob_lgbm_no_pattern_tradeoffs.png), [GRU full](results/prob_gru_full_tradeoffs.png) and [GRU without measurement patterns](results/prob_gru_no_pattern_tradeoffs.png)
- [Alert-fatigue literature review and candidate Phase 2 cost weights](alert_fatigue_review.md)

## Reproduce

Follow the setup in the top-level README (environment, data in `data/training_setA/` and `data/training_setB/`), then run from the repository root.

```bash
python src/prepare_data.py
python src/train.py
python src/eval_phase1.py out/predictions.parquet phase1/results
cp out/metrics.csv phase1/results/model_metrics.csv

# reverse direction
python src/train.py --train-hospital B
python src/eval_phase1.py out_trainB/predictions.parquet phase1/results_trainB
cp out_trainB/metrics.csv phase1/results_trainB/model_metrics.csv
```

`src/train.py` trains LightGBM and the GRU, each with and without measurement-pattern features, on the same features, patient-level splits and Challenge utility. Hospital A supplies training and validation data. Evaluation uses a separate Hospital A test split and all of Hospital B. `src/eval_phase1.py` evaluates every `prob_` column in the prediction file.

`src/train_phase1_sklearn.py` is an earlier test run with a scikit-learn histogram gradient-boosted model. It rewrites `out/predictions.csv.gz` with only its own columns, so run `src/train.py` again afterwards if you use it.

## Metric definitions

- One emitted alert per stay-hour when the predicted score meets the threshold. The sweep includes all-alert and no-alert endpoints.
- A timely alert falls between six hours before the estimated onset and onset itself, inclusive. Estimate onset as the first positive Challenge label hour plus six.
- Case sensitivity is the share of septic stays with at least one timely alert. Alert PPV is the share of emitted alerts that are timely. The false alert fraction is one minus alert PPV when at least one alert fires.
- Alert burden is emitted alerts per 24 observed ICU patient-hours. It measures potential alerts per occupied bed-day under continuous monitoring. It does not estimate interruptions per clinician shift.
- Lead time is onset minus the first timely alert hour, so larger values indicate earlier warning. The median is conditional on detection and excludes stays positive at entry because the start of the positive label sequence may be left-censored. The sweep also reports case sensitivity with those stays excluded.
- Each model variant selects one threshold by maximizing the repository's Challenge utility over its validation grid. The threshold is fixed for the test split of the training hospital and for the other hospital. The official utility uses a different timing window from our timeliness metrics.
- Because the Challenge label remains positive after onset, reported AUROC and AUPRC are hourly Challenge-label metrics. The policy evaluation separately requires an alert in the pre-onset window.
