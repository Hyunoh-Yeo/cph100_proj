"""Naive SIRS baseline that needs no training.

Counts SIRS criteria every hour from causally forward-filled values and alerts when
at least two (or three) are met. Evaluated on every stay of each hospital with the
same alert and metric definitions as the Phase 2 alert-policy evaluation.
Writes phase2/sirs_baseline.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for candidate in (HERE, HERE.parent / "weighted_score_fix" / "cph100-phase2-eval" / "src",
                  HERE.parent / "cph100-phase2-eval" / "src"):
    if (candidate / "eval_alert_policies.py").exists():
        sys.path.insert(0, str(candidate))
        break
from eval_alert_policies import Cohort  # noqa: E402
from utility import normalized_utility, utility_components  # noqa: E402


def sirs_count(frame):
    f = frame.groupby("patient_id")[["Temp", "HR", "Resp", "PaCO2", "WBC"]].ffill()
    return (((f.Temp > 38) | (f.Temp < 36)).astype(int)
            + (f.HR > 90).astype(int)
            + ((f.Resp > 20) | (f.PaCO2 < 32)).astype(int)
            + ((f.WBC > 12) | (f.WBC < 4)).astype(int)).to_numpy()


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    data = pd.read_parquet(root / "data" / "all.parquet").sort_values(["patient_id", "t"])
    onset = data[data.SepsisLabel == 1].groupby("patient_id").t.min() + 6
    data["onset_t"] = data.patient_id.map(onset)
    data["label"] = data.SepsisLabel
    data["sirs"] = sirs_count(data)
    rows = []
    for hospital, frame in data.groupby("hospital"):
        cohort = Cohort(frame, exclude_entry_positive=False)
        u_pos, u_neg, best = utility_components(frame.t, frame.onset_t)
        auroc = roc_auc_score(frame.label, frame.sirs)
        for k in (2, 3):
            positive = frame.sirs.to_numpy() >= k
            utility = normalized_utility(positive, u_pos, u_neg, best)
            for policy, cooldown in (("hourly", 1), ("cooldown_8h", 8)):
                m = cohort.metrics(cohort.alerts(positive, 1, cooldown))
                rows.append(dict(hospital=hospital, rule=f"sirs>={k}", policy=policy,
                                 auroc=auroc, challenge_utility=utility, **m))
    out = pd.DataFrame(rows)
    out.to_csv(root / "phase2" / "sirs_baseline.csv", index=False)
    print(out[["hospital", "rule", "policy", "auroc", "challenge_utility",
               "alerts_per_patient_day", "sensitivity", "ppv",
               "median_warning_hours"]].round(3).to_string())


if __name__ == "__main__":
    main()
