"""Train a histogram gradient-boosted baseline using the repository's features and splits."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from train import assign_splits, build_features, evaluate, utility_components


def main():
    frames = []
    for name in sorted(glob.glob("data/training_set*/*.psv")):
        frame = pd.read_csv(name, sep="|", dtype=np.float32)
        frame["patient_id"] = Path(name).stem
        frame["hospital"] = Path(name).parent.name[-1]
        frame["t"] = np.arange(len(frame), dtype=np.int32)
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    del frames
    first_positive = data.loc[data.SepsisLabel.eq(1)].groupby("patient_id").t.min()
    data["onset_t"] = data.patient_id.map(first_positive + 6)
    data["split"] = assign_splits(data)
    print(data.groupby("split").patient_id.nunique(), flush=True)
    features, groups = build_features(data)
    y = data.SepsisLabel.to_numpy()
    rows = {s: data.split.eq(s).to_numpy() for s in ("A_train", "A_val", "A_test", "B")}
    held_out = ~rows["A_train"]
    pred = data.loc[held_out, ["patient_id", "hospital", "split", "t", "ICULOS",
                               "SepsisLabel", "onset_t"]].rename(
        columns={"ICULOS": "iculos", "SepsisLabel": "label"})
    utility = utility_components(data.t, data.onset_t)
    del data
    output = Path("out")
    output.mkdir(exist_ok=True)
    metrics = []
    variants = {"no_pattern": features.columns.difference(groups["pattern"], sort=False),
                "full": features.columns}
    for variant, columns in variants.items():
        x = features.loc[:, columns].to_numpy()
        train, val = rows["A_train"], rows["A_val"]
        model = HistGradientBoostingClassifier(
            learning_rate=0.1, max_iter=100, max_leaf_nodes=31, min_samples_leaf=200,
            l2_regularization=1.0, early_stopping=True, scoring="roc_auc",
            n_iter_no_change=12, random_state=0,
        )
        model.fit(x[train], y[train], X_val=x[val], y_val=y[val])
        p = np.full(len(y), np.nan)
        p[held_out] = model.predict_proba(x[held_out])[:, 1].astype(np.float32)
        pred["prob_histgb_" + variant] = p[held_out]
        metrics += [{"model": "histgb", "variant": variant, **entry}
                    for entry in evaluate(p, y, rows, *utility)]
        print(pd.DataFrame(metrics).tail(3).to_string(index=False), flush=True)
        pd.DataFrame(metrics).to_csv(output / "model_metrics.csv", index=False)
        pred.to_csv(output / "predictions.csv.gz", index=False)
        del x


if __name__ == "__main__":
    main()
