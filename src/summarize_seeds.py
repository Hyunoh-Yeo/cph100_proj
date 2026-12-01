"""Summarize results across seeds (each seed changes the patient split and model init).

For every seed, direction and model, the threshold is tuned on the training hospital's
validation split and applied unchanged to its test split and to the other hospital, exactly
as in eval_phase1.py. The script reports each seed, the mean and standard deviation, and the
change from the test split to the other hospital (computed within each seed).

Expected folders (made by src/train.py):
    out/, out_trainB/                    seed 0
    out_seed<n>/, out_trainB_seed<n>/    other seeds

    python src/summarize_seeds.py --seeds 0 1 2 3 4 --out phase2/seeds
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eval_phase1 import split_roles, sweep_split
from utility import best_threshold, utility_components

METRICS = ["auroc", "challenge_utility", "case_sensitivity", "alert_ppv",
           "alerts_per_patient_day", "alert_active_at_onset", "median_sustained_lead_hours"]


def folder(direction, seed):
    base = "out" if direction == "A_to_B" else "out_trainB"
    return Path(base if seed == 0 else f"{base}_seed{seed}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+", default=["lgbm", "gru", "winner"])
    ap.add_argument("--out", type=Path, default=Path("phase2/seeds"))
    args = ap.parse_args()

    rows = []
    for direction in ["A_to_B", "B_to_A"]:
        for seed in args.seeds:
            d = folder(direction, seed)
            pred = pd.read_parquet(d / "predictions.parquet")
            auroc = pd.read_csv(d / "metrics.csv")
            val_name, test_name, ext_name = split_roles(pred.split.unique())
            val = pred[pred.split == val_name]
            for model in args.models:
                for variant in ["full", "no_pattern"]:
                    col = f"prob_{model}_{variant}"
                    if col not in pred:
                        continue
                    thr, _ = best_threshold(val[col].to_numpy(),
                                            *utility_components(val.t, val.onset_t))
                    for role, split in [("test", test_name), ("external", ext_name)]:
                        r = next(sweep_split(pred[pred.split == split], col, [thr], thr))
                        a = auroc[(auroc.model == model) & (auroc.variant == variant)
                                  & (auroc.split == split)].auroc.iloc[0]
                        rows.append({"direction": direction, "seed": seed, "model": model,
                                     "variant": variant, "role": role, "split": split,
                                     "auroc": a, **{m: r[m] for m in METRICS if m != "auroc"}})
            print(f"{direction} seed {seed} done", flush=True)

    per_seed = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(args.out / "per_seed.csv", index=False)

    keys = ["direction", "model", "variant", "role"]
    summary = per_seed.groupby(keys)[METRICS].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(args.out / "summary.csv", index=False)

    wide = per_seed.pivot_table(index=["direction", "model", "variant", "seed"], columns="role",
                                values=METRICS)
    change = pd.DataFrame({m: wide[(m, "external")] - wide[(m, "test")] for m in METRICS})
    change = change.groupby(["direction", "model", "variant"]).agg(["mean", "std"])
    change.columns = [f"{m}_change_{s}" for m, s in change.columns]
    change = change.reset_index()
    change.to_csv(args.out / "transfer_change.csv", index=False)

    show = summary[keys + ["auroc_mean", "auroc_std", "case_sensitivity_mean", "case_sensitivity_std",
                           "alerts_per_patient_day_mean", "alerts_per_patient_day_std"]]
    print(show.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
