"""Hourly alerting vs. an 8-hour cooldown at the same threshold, across seeds.

For each seed and transfer direction, pick the hourly threshold with the lowest
alert volume that reaches at least 50% timely sensitivity on source validation,
then apply that threshold with hourly alerting and with an 8-hour cooldown to the
source test split and the other hospital. Uses the Cohort class from
eval_alert_policies.py so the alert and metric definitions match Phase 2.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for candidate in (HERE, HERE.parent / "weighted_score_fix" / "cph100-phase2-eval" / "src",
                  HERE.parent / "cph100-phase2-eval" / "src"):
    if (candidate / "eval_alert_policies.py").exists():
        sys.path.insert(0, str(candidate))
        break
from eval_alert_policies import Cohort  # noqa: E402

MODEL = "prob_lgbm_full"
MIN_SENS = 0.5
QUANTILES = np.r_[0, .25, .5, np.linspace(.6, .99, 40), .995, .999, 1]


def run(pred_path, source):
    data = pd.read_parquet(pred_path, columns=["patient_id", "t", "label", "split", "onset_t", MODEL])
    data = data.sort_values(["patient_id", "t"])
    other = "B" if source == "A" else "A"
    frames = dict(tuple(data.groupby("split")))
    cohorts = {k: Cohort(f, exclude_entry_positive=False) for k, f in frames.items()}
    val = f"{source}_val"
    thresholds = np.unique(np.quantile(frames[val][MODEL], QUANTILES))
    best = None
    for th in thresholds:
        m = cohorts[val].metrics(cohorts[val].alerts(frames[val][MODEL].to_numpy() >= th, 1, 1))
        if m["sensitivity"] >= MIN_SENS and (best is None or m["alerts"] < best[1]):
            best = (th, m["alerts"])
    th = best[0]
    rows = []
    for split in (f"{source}_test", other):
        pos = frames[split][MODEL].to_numpy() >= th
        for policy, cooldown in (("hourly", 1), ("cooldown_8h", 8)):
            m = cohorts[split].metrics(cohorts[split].alerts(pos, 1, cooldown))
            rows.append(dict(direction=f"{source}_to_{other}", split=split,
                             role="test" if split.endswith("test") else "external",
                             policy=policy, threshold=th, **m))
    return rows


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    rows = []
    for seed in range(5):
        for source, prefix in (("A", "out"), ("B", "out_trainB")):
            folder = root / (prefix if seed == 0 else f"{prefix}_seed{seed}")
            for r in run(folder / "predictions.parquet", source):
                rows.append(dict(seed=seed, **r))
    per_seed = pd.DataFrame(rows)
    out = root / "phase2" / "cooldown"
    out.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(out / "per_seed.csv", index=False)
    cols = ["alerts_per_patient_day", "sensitivity", "ppv", "median_warning_hours"]
    summary = per_seed.groupby(["direction", "role", "policy"])[cols].agg(["mean", "std"])
    summary.to_csv(out / "summary.csv")
    wide = per_seed.pivot_table(index=["seed", "direction", "role"], columns="policy",
                                values=["alerts_per_patient_day", "sensitivity"])
    change = pd.DataFrame({
        "alert_reduction": 1 - wide[("alerts_per_patient_day", "cooldown_8h")]
        / wide[("alerts_per_patient_day", "hourly")],
        "sensitivity_change_points": 100 * (wide[("sensitivity", "cooldown_8h")]
                                            - wide[("sensitivity", "hourly")]),
    })
    change.groupby(["direction", "role"]).agg(["mean", "std"]).to_csv(out / "change.csv")
    pd.set_option("display.width", 200)
    print(summary.round(3))
    print(change.groupby(["direction", "role"]).agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()
