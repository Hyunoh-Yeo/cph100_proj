# Weighted alert burden and policy transfer

The evaluation compares 12 variants of LightGBM, cost-sensitive LightGBM, GRU, and the PhysioNet Challenge winner reimplementation. Six alert policies are replayed over hourly scores in both hospital transfer directions. Each source validation set selects the model variant, threshold, and policy. The selected settings are then applied unchanged to the source test set and the external hospital.

## Default cost scenario

The cost is per 100 observed patient-days. The default scenario assigns weights of 1 per false alert, 10 per missed case, 1 per full six-hour warning shortfall, and 0.5 per repeat interruption. Sensitivity is the share of septic stays with a timely alert. Warning is the median among detected stays with usable timing.

| Source | Test set | Selection | Model | Threshold | Cost | Sensitivity | Alert PPV | Alerts/day | Warning |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | A_test | hourly | lgbm_w5_full | 0.81433 | 55.30 | 0.0% | 0.0% | 0.000 | — |
| A | B | hourly | lgbm_w5_full | 0.81433 | 35.98 | 0.1% | 33.3% | 0.000 | 6 h |
| A | A_test | cooldown_8h | lgbm_w10_full | 0.65101 | 54.28 | 13.6% | 10.9% | 0.068 | 2 h |
| A | B | cooldown_8h | lgbm_w10_full | 0.65101 | 35.72 | 9.4% | 10.3% | 0.033 | 2 h |
| B | B_test | hourly | lgbm_full | 0.90924 | 29.53 | 0.0% | — | 0.000 | — |
| B | A | hourly | lgbm_full | 0.90924 | 54.38 | 0.0% | 0.0% | 0.000 | — |
| B | B_test | cooldown_8h | lgbm_full | 0.21973 | 27.28 | 23.6% | 13.8% | 0.050 | 3 h |
| B | A | cooldown_8h | lgbm_full | 0.21973 | 57.91 | 20.8% | 7.4% | 0.154 | 2.5 h |

For A→B, the source-selected policy was 0.32 cost units above the retrospective external grid minimum (35.40). The external minimum used `lgbm_w20_no_pattern` with `cooldown_8h` at threshold 0.81302.

For B→A, the source-selected policy was 5.12 cost units above the retrospective external grid minimum (52.80). The external minimum used `winner_no_pattern` with `cooldown_8h` at threshold 0.56708.

The external minimum uses external labels retrospectively and searches the same source-defined candidate grid. Very low alert rates can minimize the default score while detecting few cases. Interpret every cost alongside sensitivity and burden.

## Sensitivity to scenario weights

Counts show whether expanding the source validation search from hourly thresholding to all six policies lowered external cost.

| Transfer | Cohort definition | Lower | Tie | Higher |
| --- | --- | ---: | ---: | ---: |
| A→B | Primary | 21 | 3 | 12 |
| A→B | Entry-positive sensitivity check | 21 | 3 | 12 |
| B→A | Primary | 21 | 0 | 15 |
| B→A | Entry-positive sensitivity check | 27 | 0 | 9 |

## Methods and reproduction

The [Phase 2 evaluation specification](../../cph100-phase2-eval/phase2/alert_policy_evaluation.md) defines the timing window, score components, and policy rules. The 36 scenarios vary missed-case, warning, and repeat-alert weights. The sensitivity check removes timing-dependent penalties for stays with a positive label at the first observed hour while keeping their volume and repeat burden. Each results folder contains the complete candidate grid, default scenario, and sensitivity table.

Results use seed 0 on repository revision `b908b1d`. The winner model uses the interpreted iisignature log-signature method for ARM macOS compatibility. The [compatibility patch](winner_arm64.patch) records the two-line change. The winner uses transformed utility scores as ranking scores. Percentages and costs in this report are rounded.

With the repository environment and both PhysioNet training sets available, generate and evaluate predictions from the repository root.

```bash
python src/prepare_data.py
python src/train.py --train-hospital A
python src/train.py --train-hospital B
for source_site in A B; do
  prediction_dir=out
  if [ "$source_site" = B ]; then prediction_dir=out_trainB; fi
  python cph100-phase2-eval/src/eval_alert_policies.py "$prediction_dir/predictions.parquet" "phase2/weighted_alert_policies/source_${source_site}_primary" --source "$source_site"
  python cph100-phase2-eval/src/eval_alert_policies.py "$prediction_dir/predictions.parquet" "phase2/weighted_alert_policies/source_${source_site}_excluding_entry_positive" --source "$source_site" --exclude-entry-positive
done
```
