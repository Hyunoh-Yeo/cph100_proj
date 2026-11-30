# Phase 1 · Sepsis alert burden and lead time

How does the tradeoff between alert volume and timely sepsis detection change when a threshold selected at one hospital is transferred to another?

At the validation-selected threshold for the full model, Hospital B generated 46% fewer alerts per patient-day than Hospital A test and detected 16.4 percentage points fewer sepsis cases within the six-hour window.

## Results at the selected threshold

| Variant | Split | Threshold | Case sensitivity | Alert PPV | Alerts per patient-day | Median lead time | Challenge utility |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | A test | 0.02589 | 72.5% | 5.14% | 4.50 | 6 h | 0.386 |
| Full | B | 0.02589 | 56.1% | 4.39% | 2.45 | 6 h | 0.265 |
| No measurement-pattern features | A test | 0.02085 | 75.1% | 4.54% | 5.37 | 6 h | 0.365 |
| No measurement-pattern features | B | 0.02085 | 63.7% | 3.43% | 3.60 | 6 h | 0.235 |

At the full model's validation-selected threshold, moving from A test to B reduced hourly alert volume by about 46% and reduced timely case detection by 16.4 percentage points. Median lead time stayed at the six-hour ceiling among cases included in the timing analysis. The higher B sensitivity of the variant without measurement patterns came with higher alert volume, lower alert PPV, and lower utility at that variant's separately selected threshold. That comparison reflects both a feature change and a change in operating threshold. A test contained 273 septic stays out of 3,051 and B contained 1,142 out of 20,000. Differences in prevalence and case mix can influence these comparisons.

## Results and supporting analysis

- [Selected thresholds and metrics](results/selected_thresholds.csv)
- [Full threshold sweep](results/threshold_sweep.csv)
- [Hourly discrimination and Challenge utility](results/model_metrics.csv)
- [Full-model tradeoffs](results/prob_histgb_full_tradeoffs.png) and [tradeoffs without measurement-pattern features](results/prob_histgb_no_pattern_tradeoffs.png)
- [Alert-fatigue literature review and candidate Phase 2 cost weights](alert_fatigue_review.md)

## Reproduce

Place the extracted PhysioNet training sets under `data/training_setA/` and `data/training_setB/` and run from the repository root. This analysis uses scikit-learn 1.7.2, NumPy, pandas, and Matplotlib.

```bash
OMP_NUM_THREADS=6 python src/train_phase1_sklearn.py
python src/eval_phase1.py out/predictions.csv.gz out/phase1
```

The baseline is a scikit-learn histogram gradient-boosted classifier, fitted with and without measurement-pattern features. Both variants use the same repository feature engineering, patient-level splits, and Challenge utility. Hospital A supplies training and validation data. Evaluation uses a separate Hospital A test split and all of Hospital B. The evaluation script also accepts the repository’s LightGBM and GRU prediction exports. Hourly predictions are generated under `out/`.

## Metric definitions

- One emitted alert per stay-hour when the predicted score meets the threshold. The sweep includes all-alert and no-alert endpoints.
- A timely alert falls between six hours before the estimated onset and onset itself, inclusive. Estimate onset as the first positive Challenge label hour plus six.
- Case sensitivity is the share of septic stays with at least one timely alert. Alert PPV is the share of emitted alerts that are timely. The false alert fraction is one minus alert PPV when at least one alert fires.
- Alert burden is emitted alerts per 24 observed ICU patient-hours. It measures potential alerts per occupied bed-day under continuous monitoring. It does not estimate interruptions per clinician shift.
- Lead time is onset minus the first timely alert hour, so larger values indicate earlier warning. The median is conditional on detection and excludes stays positive at entry because the start of the positive label sequence may be left-censored. The sweep also reports case sensitivity with those stays excluded.
- Each model variant selects one threshold by maximizing the repository's Challenge utility over its validation grid. The threshold is fixed for A test and B. The official utility uses a different timing window from our timeliness metrics.
- Because the Challenge label remains positive after onset, reported AUROC and AUPRC are hourly Challenge-label metrics. The policy evaluation separately requires an alert in the pre-onset window.
