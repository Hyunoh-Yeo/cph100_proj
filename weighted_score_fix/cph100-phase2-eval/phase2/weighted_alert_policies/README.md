# Weighted alert burden and policy transfer

The evaluation compares 12 variants of LightGBM, cost-sensitive LightGBM, GRU, and the PhysioNet Challenge winner reimplementation. Six alert policies are replayed over hourly scores in both hospital transfer directions. Each source validation set selects the model variant, threshold, and policy. The selected settings are then applied unchanged to the source test set and the external hospital.

## Choice of weights

All weights are in units of one false alert. False alerts are counted per emitted alert, and a missed case is counted once per septic stay, so the missed-case weight is the number of false alerts a hospital would accept to catch one more septic patient. At the alert PPV of these models (about 3 to 5% for hourly alerting), each detected case already costs roughly 20 or more false alerts. With missed-case weights of 20 or less, the cost-minimizing policy therefore alerts on almost nobody (0 to 24% sensitivity at the earlier default weight of 10).

Deployed systems accept a higher exchange rate. In the 2026 prospective multicenter validation of Epic's updated sepsis model, 21 to 35 patients had to be evaluated per sepsis case at a 12-hour horizon (4 to 8 over the whole hospitalization). The grid therefore extends the missed-case weight to 50, 100 and 200, and the default uses 50. These remain scenario weights rather than estimated exchange rates, and the full grid from 1 to 200 is reported.

## Default cost scenario

The cost is per 100 observed patient-days. The default scenario assigns weights of 1 per false alert, 50 per missed case, 1 per full six-hour warning shortfall, and 0.5 per repeat interruption. Sensitivity is the share of septic stays with a timely alert. Warning is the median among detected stays with usable timing. "Hourly only" selects from hourly thresholding alone, and "All policies" also allows cooldown and confirmation rules.

| Source | Test set | Selection | Model | Policy | Threshold | Cost | Sensitivity | Alert PPV | Alerts/day | Warning |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | A_test | Hourly only | lgbm_w20_full | hourly | 0.73253 | 261.01 | 18.3% | 14.2% | 0.272 | 5 h |
| A | B | Hourly only | lgbm_w20_full | hourly | 0.73253 | 178.86 | 9.3% | 9.0% | 0.116 | 5 h |
| A | A_test | All policies | lgbm_w5_full | cooldown_8h | 0.10220 | 183.40 | 62.3% | 4.2% | 0.810 | 3 h |
| A | B | All policies | lgbm_w5_full | cooldown_8h | 0.10220 | 138.78 | 47.4% | 3.8% | 0.451 | 3 h |
| B | B_test | Hourly only | lgbm_w5_full | hourly | 0.52792 | 140.25 | 22.9% | 11.5% | 0.199 | 5 h |
| B | A | Hourly only | lgbm_w5_full | hourly | 0.52792 | 276.77 | 24.2% | 9.1% | 0.529 | 5 h |
| B | B_test | All policies | lgbm_full | consecutive_2h_cooldown_8h | 0.01809 | 93.72 | 70.0% | 4.1% | 0.507 | 3 h |
| B | A | All policies | lgbm_full | consecutive_2h_cooldown_8h | 0.01809 | 213.75 | 68.0% | 2.9% | 1.290 | 3 h |

Allowing suppression changes the operating point more than the choice of model does. Hourly thresholding still detects only 9 to 24% of cases at the default weights, because every repeated hourly alert adds a false alert and a repeat penalty. Cooldown and confirmation rules reach 62 to 70% sensitivity at the source with 0.5 to 0.8 alerts per patient-day, compared with 2.9 to 5.8 alerts per patient-day for the Phase 1 utility-tuned hourly thresholds, which reach 71 to 84% sensitivity at the source.

The transfer failure from Phase 1 remains under the weighted score. From A to B the selected policy goes quiet, with sensitivity falling from 62.3% to 47.4% and alerts from 0.81 to 0.45 per patient-day. From B to A it gets louder, with alerts rising from 0.51 to 1.29 per patient-day at about the same sensitivity.

For A→B, the source-selected policy (all policies) was 12.28 cost units above the retrospective external grid minimum (126.50), which used `winner_full` with `cooldown_8h` at threshold 0.49732. For B→A, it was 20.54 units above the external minimum (193.20), which used `winner_no_pattern` with `cooldown_8h` at threshold 0.51166.

The external minimum uses external labels retrospectively and searches the same source-defined candidate grid. Because case prevalence differs between hospitals, compare costs within a hospital and use the gap to the external minimum to assess transfer. Interpret every cost alongside sensitivity and burden.

At a missed-case weight of 100 (other weights at default), A validation selects `winner_full` with `cooldown_8h`, giving 72.2% sensitivity at 1.22 alerts per patient-day on A test and 67.0% at 0.81 on B. B validation keeps the same policy as at weight 50. All selections are in `weight_sensitivity.csv`.

## Sensitivity to scenario weights

Counts show whether expanding the source validation search from hourly thresholding to all six policies lowered external cost. Each band covers every combination of warning weight (0, 1, 2) and repeat weight (0, 0.5, 1), giving 36 scenarios for missed-case weights 1 to 20 and 27 for 50 to 200.

| Transfer | Cohort definition | Missed-case weights | Lower | Tie | Higher |
| --- | --- | --- | ---: | ---: | ---: |
| A→B | Primary | 1, 5, 10, 20 | 21 | 3 | 12 |
| A→B | Primary | 50, 100, 200 | 27 | 0 | 0 |
| A→B | Entry-positive sensitivity check | 1, 5, 10, 20 | 21 | 3 | 12 |
| A→B | Entry-positive sensitivity check | 50, 100, 200 | 27 | 0 | 0 |
| B→A | Primary | 1, 5, 10, 20 | 21 | 0 | 15 |
| B→A | Primary | 50, 100, 200 | 27 | 0 | 0 |
| B→A | Entry-positive sensitivity check | 1, 5, 10, 20 | 27 | 0 | 9 |
| B→A | Entry-positive sensitivity check | 50, 100, 200 | 27 | 0 | 0 |

At missed-case weights of 1 to 20 both searches select policies that detect few cases (at most 44% sensitivity), and the comparison is mixed. Once missing a case is weighted in the range implied by deployed systems, the policies selected with suppression transfer at lower external cost in every scenario and both directions.

An eight-hour cooldown produces no repeat alerts by construction, since repeats are defined as alerts within eight hours of the previous one. Any positive repeat weight therefore favors it directly. Alerts after the estimated onset count as false alerts in this score, unlike the Challenge utility, which still gives them some credit.

## Methods and reproduction

The [Phase 2 evaluation specification](../alert_policy_evaluation.md) defines the timing window, score components, and policy rules. The 63 scenarios vary missed-case weights (1, 5, 10, 20, 50, 100, 200), warning weights (0, 1, 2), and repeat-alert weights (0, 0.5, 1). The sensitivity check removes timing-dependent penalties for stays with a positive label at the first observed hour while keeping their volume and repeat burden. Each results folder contains the complete candidate grid, default scenario, and sensitivity table.

Results use seed 0 on repository revision `b908b1d`. The winner model uses the interpreted iisignature log-signature method for ARM macOS compatibility. The [compatibility patch](winner_arm64.patch) records the two-line change. The winner uses transformed utility scores as ranking scores. Percentages and costs in this report are rounded.

The candidate grids (`policy_grid.csv`) do not depend on the weights. The weight scenarios were added by rerunning only the selection step on the saved grids, and the 36 original scenarios reproduce the earlier results exactly. From the repository root:

```bash
for source_site in A B; do
  for cohort in primary excluding_entry_positive; do
    flag=""
    if [ "$cohort" = excluding_entry_positive ]; then flag="--exclude-entry-positive"; fi
    dir="cph100-phase2-eval/phase2/weighted_alert_policies/source_${source_site}_${cohort}"
    python cph100-phase2-eval/src/eval_alert_policies.py "$dir/policy_grid.csv" "$dir" --source "$source_site" $flag --from-grid
  done
done
```

To rebuild everything from the PhysioNet training sets, generate predictions and evaluate them.

```bash
python src/prepare_data.py
python src/train.py --train-hospital A
python src/train.py --train-hospital B
for source_site in A B; do
  prediction_dir=out
  if [ "$source_site" = B ]; then prediction_dir=out_trainB; fi
  out_dir="cph100-phase2-eval/phase2/weighted_alert_policies/source_${source_site}"
  python cph100-phase2-eval/src/eval_alert_policies.py "$prediction_dir/predictions.parquet" "${out_dir}_primary" --source "$source_site"
  python cph100-phase2-eval/src/eval_alert_policies.py "$prediction_dir/predictions.parquet" "${out_dir}_excluding_entry_positive" --source "$source_site" --exclude-entry-positive
done
```
