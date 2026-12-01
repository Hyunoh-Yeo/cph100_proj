"""Evaluate hourly alerts and hospital transfer from the shared prediction export."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utility import best_threshold, normalized_utility, utility_components

EARLY_WINDOW = 24  # longest sustained warning before onset that is counted, in hours


def sweep_split(data, column, thresholds, selected):
    probability = data[column].to_numpy()
    hour = data.t.to_numpy()
    onset = data.onset_t.to_numpy(dtype=float)
    stay, ids = pd.factorize(data.patient_id)
    septic = np.isfinite(onset)
    lead = onset - hour
    useful = septic & (lead >= 0) & (lead <= 6)
    first_hour_positive = np.zeros(len(ids), dtype=bool)
    first_hour_positive[stay[(hour == 0) & (data.label.to_numpy() == 1)]] = True
    n_cases = len(np.unique(stay[septic]))
    n_uncensored = n_cases - first_hour_positive.sum()
    utility = utility_components(hour, onset)
    # Sustained warning before onset. For each septic stay not positive at the first hour,
    # look at the last observed hour at or before onset. If an alert is active there, the
    # sustained lead time is how many hours that alert had been firing without a break
    # (capped at EARLY_WINDOW). A single stray alert earlier in the stay does not count.
    onset_by_stay = np.full(len(ids), np.nan)
    onset_by_stay[stay] = onset
    eligible = np.isfinite(onset_by_stay) & ~first_hour_positive
    window_rows = septic & (lead >= 0) & (lead <= EARLY_WINDOW) & eligible[stay]
    last_hour = np.full(len(ids), -1.0)
    np.maximum.at(last_hour, stay[window_rows], hour[window_rows])
    first_hour = np.full(len(ids), np.inf)
    np.minimum.at(first_hour, stay[window_rows], hour[window_rows])
    is_last = window_rows & (hour == last_hour[stay])
    n_early_eligible = eligible.sum()
    for threshold in thresholds:
        fired = probability >= threshold
        timely = fired & useful
        first = np.full(len(ids), np.inf)
        np.minimum.at(first, stay[timely], hour[timely])
        detected = np.isfinite(first)
        valid_timing = timely & ~first_hour_positive[stay]
        first_rows = valid_timing & (hour == first[stay])
        n_fired = fired.sum()
        flagged = len(np.unique(stay[fired]))
        active = np.zeros(len(ids), dtype=bool)
        active[stay[is_last & fired]] = True
        last_off = np.full(len(ids), -np.inf)
        off = window_rows & ~fired
        np.maximum.at(last_off, stay[off], hour[off])
        run_start = np.where(np.isfinite(last_off), last_off + 1, first_hour)
        sustained = onset_by_stay[active] - run_start[active]
        yield dict(
            threshold=threshold, selected_on_val=threshold == selected,
            stays=len(ids), septic_stays=n_cases, first_hour_positive_cases=first_hour_positive.sum(),
            patient_hours=len(data), alerts=n_fired, timely_alerts=timely.sum(),
            flagged_stays=flagged, early_detected_cases=detected.sum(),
            case_sensitivity=detected.sum() / n_cases if n_cases else np.nan,
            case_sensitivity_excluding_first_hour_positive=(
                (detected & ~first_hour_positive).sum() / n_uncensored if n_uncensored else np.nan),
            alert_ppv=timely.sum() / n_fired if n_fired else np.nan,
            false_alert_fraction=(n_fired - timely.sum()) / n_fired if n_fired else np.nan,
            alerts_per_patient_day=24 * n_fired / len(data),
            flagged_stays_per_detected_case=flagged / detected.sum() if detected.any() else np.nan,
            median_lead_hours=np.median(lead[first_rows]) if first_rows.any() else np.nan,
            lead_time_sample_size=first_rows.sum(),
            alert_active_at_onset=active.sum() / n_early_eligible if n_early_eligible else np.nan,
            median_sustained_lead_hours=np.median(sustained) if active.any() else np.nan,
            challenge_utility=normalized_utility(fired, *utility),
        )


def split_roles(splits):
    """Return (validation, test, external) split names, e.g. (A_val, A_test, B)."""
    splits = set(splits)
    val = [s for s in splits if s.endswith("_val")]
    test = [s for s in splits if s.endswith("_test")]
    ext = [s for s in splits if "_" not in s]
    if len(splits) != 3 or len(val) != 1 or len(test) != 1 or len(ext) != 1:
        raise ValueError(f"Expected <H>_val, <H>_test and one external hospital, got {sorted(splits)}")
    return val[0], test[0], ext[0]


def plot_curves(results, folder):
    panels = [("case_sensitivity", "Case sensitivity"),
              ("alert_ppv", "Alert PPV"),
              ("median_sustained_lead_hours", "Median sustained warning (hours)")]
    _, test_split, ext_split = split_roles(results.split.unique())
    for model, subset in results.groupby("prediction_column"):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
        for ax, (field, label) in zip(axes, panels):
            for split in (test_split, ext_split):
                curve = subset[subset.split == split].sort_values("alerts_per_patient_day")
                point = curve[curve.selected_on_val]
                line, = ax.plot(curve.alerts_per_patient_day, curve[field], label=split)
                ax.scatter(point.alerts_per_patient_day, point[field], color=line.get_color(), zorder=3)
            ax.set(xlabel="Alerts per patient-day", ylabel=label, xlim=(0, 12))
            ax.grid(alpha=0.20)
        axes[0].legend(title="Evaluation split")
        fig.suptitle(model.removeprefix("prob_") + f"  |  Dots mark the threshold selected on {test_split[0]} validation")
        fig.savefig(folder / (model + "_tradeoffs.png"), dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = (pd.read_parquet(args.predictions) if args.predictions.suffix == ".parquet"
            else pd.read_csv(args.predictions))
    val_split, _, _ = split_roles(data.split.unique())
    if (data.duplicated(["patient_id", "t"]).any()
            or data.groupby("patient_id").split.nunique().max() != 1):
        raise ValueError("Expected unique stay-hours and disjoint validation, test and external splits")
    columns = [column for column in data if column.startswith("prob_")]
    if not columns or not data[columns].apply(lambda col: col.between(0, 1).all()).all():
        raise ValueError("Expected complete probability columns with values in [0, 1]")

    all_rows = []
    validation = data[data.split == val_split]
    for column in columns:
        p = validation[column].to_numpy()
        selected, _ = best_threshold(p, *utility_components(validation.t, validation.onset_t))
        quantiles = np.r_[np.linspace(0, 0.99, 100), 0.995, 0.999, 1]
        thresholds = np.unique(np.r_[0, np.quantile(p, quantiles), selected, np.inf])
        for split, rows in data.groupby("split", sort=False):
            all_rows.extend(dict(split=split, prediction_column=column, **row)
                            for row in sweep_split(rows, column, thresholds, selected))
    result = pd.DataFrame(all_rows)
    args.output.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output / "threshold_sweep.csv", index=False)
    selected_rows = result[result.selected_on_val]
    selected_rows.to_csv(args.output / "selected_thresholds.csv", index=False)
    plot_curves(result, args.output)
    print(selected_rows[["prediction_column", "split", "threshold", "case_sensitivity",
                         "alert_ppv", "alerts_per_patient_day", "median_lead_hours",
                         "challenge_utility"]].to_string(index=False))


if __name__ == "__main__":
    main()
