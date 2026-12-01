"""Label-free threshold recalibration at the external hospital.

When a model trained at one hospital is deployed at another, the new site has patient data
from day one but no sepsis labels yet. This script compares three ways of setting the alert
threshold at the external hospital.

    fixed       threshold tuned on <H>_val and applied unchanged (what Phase 1 evaluates)
    rate_match  label-free: threshold chosen so that the hourly alert rate on unlabeled
                external data equals the alert rate the fixed threshold gave on <H>_val
    oracle      threshold that maximizes Challenge utility on labeled external data
                (an upper bound, since a new site would not have these labels)

External stays are split 50/50 (seed 0) into a calibration half, used only to pick the
rate_match and oracle thresholds, and an evaluation half, where all three are compared.

    python src/eval_recalibration.py out/predictions.parquet phase2/recalibration_A_to_B.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eval_phase1 import split_roles, sweep_split
from utility import best_threshold, utility_components

KEEP = ["threshold", "case_sensitivity", "alert_ppv", "alerts_per_patient_day",
        "flagged_stays_per_detected_case", "median_lead_hours", "challenge_utility"]


def metrics_at(df, column, threshold):
    row = next(sweep_split(df, column, [threshold], threshold))
    return {k: row[k] for k in KEEP}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("predictions", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = (pd.read_parquet(args.predictions) if args.predictions.suffix == ".parquet"
            else pd.read_csv(args.predictions))
    val_name, test_name, ext_name = split_roles(data.split.unique())
    val, test, ext = (data[data.split == s] for s in (val_name, test_name, ext_name))

    ext_ids = ext.patient_id.unique()
    cal_ids = set(np.random.default_rng(args.seed).permutation(ext_ids)[:len(ext_ids) // 2])
    is_cal = ext.patient_id.isin(cal_ids)
    ext_cal, ext_eval = ext[is_cal], ext[~is_cal]

    rows = []
    for column in [c for c in data.columns if c.startswith("prob_")]:
        p_val = val[column].to_numpy()
        fixed, _ = best_threshold(p_val, *utility_components(val.t, val.onset_t))
        alert_rate = np.mean(p_val >= fixed)
        rate_match = float(np.quantile(ext_cal[column].to_numpy(), 1 - alert_rate))
        oracle, _ = best_threshold(ext_cal[column].to_numpy(),
                                   *utility_components(ext_cal.t, ext_cal.onset_t))

        base = {"prediction_column": column, "direction": f"{val_name[0]}_to_{ext_name}"}
        rows.append({**base, "split": test_name, "policy": "fixed", **metrics_at(test, column, fixed)})
        for policy, thr in [("fixed", fixed), ("rate_match", rate_match), ("oracle", oracle)]:
            rows.append({**base, "split": f"{ext_name}_eval_half", "policy": policy,
                         **metrics_at(ext_eval, column, thr)})

    table = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    show = table.copy()
    for c in ["case_sensitivity", "alert_ppv"]:
        show[c] = (100 * show[c]).round(1)
    print(show[["prediction_column", "split", "policy", "case_sensitivity", "alert_ppv",
                "alerts_per_patient_day", "challenge_utility"]].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
