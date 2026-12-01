# Phase 2 · Recalibrating thresholds at a new hospital, and cost-sensitive training

Phase 1 showed that a threshold chosen at one hospital lands at a different operating point at the other one. Moving from A to B the models go quiet and miss more cases, and moving from B to A they get loud. This folder tests two ways one might try to fix that.

## 1. Label-free threshold recalibration

A new site has patient data from the first day but no sepsis labels yet. `src/eval_recalibration.py` compares three ways of setting the threshold at the external hospital.

* `fixed` keeps the threshold tuned on the training hospital's validation split (the Phase 1 setting).
* `rate_match` needs no labels. It picks the threshold that gives the external hospital the same hourly alert rate the fixed threshold gave on the training hospital's validation split.
* `oracle` picks the threshold that maximizes Challenge utility using the external hospital's labels. A new site would not have these, so it serves as a reference point.

External stays are split in half (seed 0). One half is used only to pick the `rate_match` and `oracle` thresholds, and all three are compared on the other half.

| Direction | Model | Split | Policy | Case sensitivity | Alert PPV | Alerts per patient-day | Challenge utility |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| A to B | lgbm_full | A_test | fixed | 75.1% | 5.43% | 4.42 | 0.413 |
| A to B | lgbm_full | B (eval half) | fixed | 56.8% | 3.99% | 2.56 | 0.247 |
| A to B | lgbm_full | B (eval half) | rate_match | 71.9% | 2.88% | 4.66 | 0.194 |
| A to B | lgbm_full | B (eval half) | oracle | 55.5% | 4.09% | 2.44 | 0.246 |
| A to B | gru_full | A_test | fixed | 77.3% | 4.32% | 5.80 | 0.362 |
| A to B | gru_full | B (eval half) | fixed | 70.9% | 3.07% | 4.18 | 0.207 |
| A to B | gru_full | B (eval half) | rate_match | 79.1% | 2.50% | 5.98 | 0.129 |
| A to B | gru_full | B (eval half) | oracle | 63.6% | 3.73% | 2.93 | 0.233 |
| A to B | winner_full | A_test | fixed | 68.5% | 4.90% | 4.55 | 0.376 |
| A to B | winner_full | B (eval half) | fixed | 62.6% | 4.27% | 2.64 | 0.306 |
| A to B | winner_full | B (eval half) | rate_match | 78.7% | 3.06% | 4.74 | 0.243 |
| A to B | winner_full | B (eval half) | oracle | 68.3% | 3.80% | 3.23 | 0.299 |
| B to A | lgbm_full | B_test | fixed | 84.3% | 4.19% | 3.41 | 0.374 |
| B to A | lgbm_full | A (eval half) | fixed | 85.7% | 3.11% | 8.82 | 0.277 |
| B to A | lgbm_full | A (eval half) | rate_match | 65.5% | 4.37% | 3.84 | 0.282 |
| B to A | lgbm_full | A (eval half) | oracle | 79.2% | 3.52% | 6.75 | 0.298 |
| B to A | gru_full | B_test | fixed | 78.6% | 4.26% | 2.87 | 0.344 |
| B to A | gru_full | A (eval half) | fixed | 79.8% | 2.88% | 8.46 | 0.219 |
| B to A | gru_full | A (eval half) | rate_match | 45.4% | 3.87% | 3.11 | 0.183 |
| B to A | gru_full | A (eval half) | oracle | 71.0% | 3.12% | 6.53 | 0.224 |
| B to A | winner_full | B_test | fixed | 76.4% | 3.91% | 3.02 | 0.341 |
| B to A | winner_full | A (eval half) | fixed | 88.2% | 2.82% | 10.16 | 0.251 |
| B to A | winner_full | A (eval half) | rate_match | 55.6% | 4.43% | 3.39 | 0.260 |
| B to A | winner_full | A (eval half) | oracle | 71.0% | 3.66% | 5.51 | 0.283 |

Matching the alert rate works as intended for alert volume. In both directions and for every model it brings alerts per patient-day back near the training hospital's level without any labels. What it cannot do is hold everything else fixed at the same time, because the two hospitals have different sepsis rates. Going to the lower-prevalence hospital B, keeping the alert budget recovers most of the lost sensitivity but lowers PPV. Going to the higher-prevalence hospital A, it removes the flood of alerts and raises PPV but misses more cases.

The utility-optimal threshold at the new site sits between the two policies and moves differently by direction. From A to B it stays at a low alert volume (2.4 to 3.2 per patient-day), well below the rate-matched level, so by the Challenge's own weights accepting lower sensitivity is the preferred trade at a lower-prevalence site. From B to A it cuts the fixed threshold's alerts by roughly a quarter to a half, not all the way back to B's level. Which policy a hospital should use therefore depends on whether it wants to hold its alert budget, its sensitivity, or the utility weights constant, which is the question the weighted alert-burden score is meant to make explicit.

All prediction columns, including the cost-sensitive models below, are in [recalibration_A_to_B.csv](recalibration_A_to_B.csv) and [recalibration_B_to_A.csv](recalibration_B_to_A.csv).

## 2. Cost-sensitive training

`lgbm_w5`, `lgbm_w10` and `lgbm_w20` are LightGBM trained with positive (sepsis-hour) weights of 5, 10 and 20 relative to a negative hour, using the same features and splits. Their Phase 1 metrics are in `phase1/results/` and `phase1/results_trainB/` next to the other models.

| Model | A test AUROC | B AUROC | A test sensitivity | B sensitivity | A test alerts/day | B alerts/day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lgbm (weight 1) | 0.807 | 0.760 | 75.1% | 56.0% | 4.42 | 2.52 |
| lgbm_w5 | 0.805 | 0.751 | 78.8% | 56.9% | 4.98 | 2.61 |
| lgbm_w10 | 0.803 | 0.761 | 79.1% | 60.2% | 5.44 | 2.98 |
| lgbm_w20 | 0.793 | 0.766 | 81.7% | 62.7% | 6.07 | 3.23 |

(all with full features, threshold tuned on A validation)

Up-weighting missed cases barely changes discrimination and mostly moves each model along the same tradeoff curve, with a bit more sensitivity paid for with more alerts. The 19 to 22 point sensitivity drop from A test to B is still there at every weight. In the B to A direction the heavier weights soften the alert flood somewhat (8.75 alerts per patient-day for weight 1 against 5.63 for weight 20) because the utility-tuned threshold changes with the weight, but the direction-dependent shift remains.

## Reproduce

```bash
python src/train.py --models lgbm_w5 lgbm_w10 lgbm_w20
python src/train.py --models lgbm_w5 lgbm_w10 lgbm_w20 --train-hospital B
python src/eval_recalibration.py out/predictions.parquet phase2/recalibration_A_to_B.csv
python src/eval_recalibration.py out_trainB/predictions.parquet phase2/recalibration_B_to_A.csv
```

The recalibration script uses the fixed timeliness definitions of `src/eval_phase1.py`, so median lead time is still capped at six hours here.
