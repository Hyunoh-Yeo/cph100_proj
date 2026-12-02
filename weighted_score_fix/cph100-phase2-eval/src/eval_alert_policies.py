"""Compare sepsis alert policies under explicit cost scenarios."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

POLICIES = {"hourly": (1, 1), "cooldown_4h": (1, 4),
            "cooldown_8h": (1, 8), "consecutive_2h": (2, 1),
            "consecutive_3h": (3, 1), "consecutive_2h_cooldown_8h": (2, 8)}
# Weights are in units of one false (hourly) alert. Missed cases are counted once per stay,
# so the missed-case weight is the number of false alerts accepted per extra septic case caught.
# Weights of 20 or less select policies that almost never alert because each detected case
# costs about 20 or more hourly false alerts at the observed PPV. The 2026 prospective
# validation of Epic's updated sepsis model reports 21 to 35 patients evaluated per sepsis case
# at a 12-hour horizon, so the default uses 50 and the grid extends to 200.
DEFAULT = (50, 1, 0.5)
WEIGHTS = list(product((1, 5, 10, 20, 50, 100, 200), (0, 1, 2), (0, 0.5, 1)))


class Cohort:
    def __init__(self, frame, exclude_entry_positive):
        self.hour = frame.t.to_numpy(dtype=int)
        self.stay, ids = pd.factorize(frame.patient_id)
        self.size = len(ids)
        self.starts = np.flatnonzero(np.r_[True, np.diff(self.stay) != 0])
        self.onset = frame.onset_t.to_numpy(dtype=float)[self.starts]
        self.septic = np.isfinite(self.onset)
        self.entry_positive = frame.label.to_numpy()[self.starts] == 1
        self.eligible = self.septic.copy()
        if exclude_entry_positive:
            self.eligible &= ~self.entry_positive
        self.lead = self.onset[self.stay] - self.hour
        self.days = len(frame) / 24
        self.adjacent = (np.diff(self.stay) == 0) & (np.diff(self.hour) == 1)
        self.exclude_entry_positive = exclude_entry_positive

    def alerts(self, positive, consecutive, cooldown):
        qualified = positive.copy()
        for offset in range(1, consecutive):
            qualified[offset:] &= positive[:-offset]
            qualified[offset:] &= self.adjacent[:len(positive) - offset]
            qualified[:offset] = False
        candidates = np.flatnonzero(qualified)
        if cooldown == 1 or not len(candidates):
            return candidates
        stays = self.stay[candidates]
        # Each pass takes the next eligible alert for every currently active stay.
        times = self.hour[candidates] + (
            stays * (int(self.hour.max()) + cooldown + 1))
        active = np.flatnonzero(np.r_[True, np.diff(stays) != 0])
        batches = []
        while active.size:
            batches.append(active)
            next_alert = np.searchsorted(times, times[active] + cooldown)
            within = next_alert < len(stays)
            next_alert, previous = next_alert[within], active[within]
            active = next_alert[stays[next_alert] == stays[previous]]
        return candidates[np.sort(np.concatenate(batches))]

    def metrics(self, alerts):
        stays, leads = self.stay[alerts], self.lead[alerts]
        scored = (~self.entry_positive[stays] if self.exclude_entry_positive
                  else np.ones(len(stays), dtype=bool))
        timely = scored & (leads >= 0) & (leads <= 6)
        best_lead = np.full(self.size, -np.inf)
        np.maximum.at(best_lead, stays[timely], leads[timely])
        detected = np.isfinite(best_lead)
        repeat = (np.diff(stays) == 0) & (np.diff(self.hour[alerts]) < 8)
        n_cases = int(self.eligible.sum())
        n_found = int(detected.sum())
        nonseptic = int(np.isnan(leads).sum())
        too_early = int((scored & (leads > 6)).sum())
        late = int((scored & (leads < 0)).sum())
        lead_eval = detected & ~self.entry_positive
        return dict(patient_days=self.days, eligible_cases=n_cases,
                    alerts=len(alerts), scored_alerts=int(scored.sum()),
                    false_alerts=nonseptic + too_early + late,
                    nonseptic_alerts=nonseptic, premature_alerts=too_early, late_alerts=late,
                    repeat_alerts=int(repeat.sum()), detected_cases=n_found,
                    missed_cases=n_cases - n_found,
                    lead_shortfall=float(((6 - best_lead[lead_eval]) / 6).sum()),
                    alerts_per_patient_day=len(alerts) / self.days,
                    sensitivity=n_found / n_cases if n_cases else np.nan,
                    ppv=int(timely.sum()) / scored.sum() if scored.any() else np.nan,
                    median_warning_hours=np.median(best_lead[lead_eval]) if lead_eval.any() else np.nan,
                    warning_sample_size=int(lead_eval.sum()))


def choose(grid, by_key, validation, internal, external):
    components = ["false_alerts", "missed_cases", "lead_shortfall", "repeat_alerts"]
    results = []
    for weights in WEIGHTS:
        costs = grid[components].mul((1, *weights)).sum(axis=1)
        scored = grid.assign(cost=100 * costs / grid.patient_days)
        for model in ["all_models", *grid.model.unique()]:
            subset = scored if model == "all_models" else scored[scored.model == model]
            for policy_set in ("threshold_only", "all_policies"):
                eligible = subset[subset.policy == "hourly"] if policy_set == "threshold_only" else subset
                ranked = eligible.sort_values(["cost", "alerts", "model", "policy", "threshold"])
                src = ranked[ranked.split == validation].iloc[0]
                oracle = ranked[ranked.split == external].iloc[0]
                for split in (validation, internal, external):
                    row = by_key.loc[(src.model, src.policy, src.threshold, split)]
                    cost = 100 * row[components].mul((1, *weights)).sum() / row.patient_days
                    results.append(dict(model_scope=model, policy_set=policy_set, split=split,
                                        missed_weight=weights[0], lead_weight=weights[1],
                                        repeat_weight=weights[2], selected_model=src.model,
                                        policy=src.policy, threshold=src.threshold, cost=cost,
                                        external_grid_minimum=oracle.cost if split == external else np.nan,
                                        external_grid_excess=cost - oracle.cost if split == external else np.nan,
                                        external_best_model=oracle.model if split == external else "",
                                        external_best_policy=oracle.policy if split == external else "",
                                        external_best_threshold=oracle.threshold if split == external else np.nan,
                                        **row.to_dict()))
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", choices=("A", "B"), default="A")
    parser.add_argument("--exclude-entry-positive", action="store_true")
    parser.add_argument("--from-grid", action="store_true",
                        help="treat the first argument as a saved policy_grid.csv and only rerun selection")
    args = parser.parse_args()
    val, test = f"{args.source}_val", f"{args.source}_test"
    external = "B" if args.source == "A" else "A"
    if args.from_grid:
        grid = pd.read_csv(args.predictions)
        if set(grid.split) != {val, test, external}:
            raise ValueError(f"Expected grid splits {val}, {test} and {external}")
        write_outputs(grid, args.output, val, test, external, write_grid=False)
        return
    data = (pd.read_parquet(args.predictions) if args.predictions.suffix == ".parquet"
            else pd.read_csv(args.predictions))
    required = ["patient_id", "t", "label", "split", "onset_t"]
    models = [name for name in data if name.startswith("prob_")]
    if (not set(required).issubset(data) or not models
            or set(data.split) != {val, test, external}
            or data[["patient_id", "t", "label"]].isna().any().any()
            or (data.t % 1 != 0).any() or not data.label.isin([0, 1]).all()
            or data.duplicated(["patient_id", "t"]).any()
            or data.groupby("patient_id").split.nunique().max() != 1
            or data.groupby("patient_id").onset_t.nunique(dropna=False).max() != 1
            or not np.isfinite(data[models].to_numpy()).all()):
        raise ValueError("Expected complete model scores, disjoint hospital splits and unique stay-hours")
    data = data.sort_values(["patient_id", "t"])
    frames = dict(tuple(data.groupby("split")))
    cohorts = {key: Cohort(frame, args.exclude_entry_positive) for key, frame in frames.items()}
    rows = []
    quantiles = np.r_[0, .25, .5, np.linspace(.6, .99, 40), .995, .999, 1]
    for model in models:
        thresholds = np.unique(np.r_[-np.inf, np.quantile(frames[val][model], quantiles), np.inf])
        for split, frame in frames.items():
            cohort = cohorts[split]
            scores = frame[model].to_numpy()
            for threshold in thresholds:
                positive = scores >= threshold
                for policy, (consecutive, cooldown) in POLICIES.items():
                    alerts = cohort.alerts(positive, consecutive, cooldown)
                    rows.append(dict(model=model, threshold=threshold, split=split, policy=policy,
                                     **cohort.metrics(alerts)))
        print(f"Evaluated {model}", flush=True)

    write_outputs(pd.DataFrame(rows), args.output, val, test, external)


def write_outputs(grid, output, val, test, external, write_grid=True):
    lookup = grid.set_index(["model", "policy", "threshold", "split"])
    selection = choose(grid, lookup, val, test, external)
    default = selection[
        (selection.missed_weight == DEFAULT[0]) &
        (selection.lead_weight == DEFAULT[1]) &
        (selection.repeat_weight == DEFAULT[2])]
    output.mkdir(parents=True, exist_ok=True)
    if write_grid:
        grid.to_csv(output / "policy_grid.csv", index=False)
    selection.to_csv(output / "weight_sensitivity.csv", index=False)
    default.to_csv(output / "default_scenario.csv", index=False)
    print(default[(default.model_scope == "all_models") & (default.split != val)][
        ["policy_set", "split", "selected_model", "policy", "threshold", "cost",
         "sensitivity", "ppv", "alerts_per_patient_day", "external_grid_excess"]].to_string(index=False))


if __name__ == "__main__":
    main()
