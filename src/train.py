"""Train, evaluate and export every model in src/models on the same split and features.

    python src/train.py                    # all models in models.AVAILABLE
    python src/train.py --models lgbm      # only some models; other models' results are kept
    python src/train.py --subset 3000      # quick test on 3,000 stays, writes to out_test/
    python src/train.py --train-hospital B # reverse direction: train on B, test on A (out_trainB/)
    python src/train.py --seed 1           # another split and model seed (out_seed1/)

Each model is trained twice:
    full        all features
    no_pattern  without the measurement-pattern features (measured / hrs_since)

The training hospital (A by default) is split by patient 70/15/15 (--seed, default 0) into
<H>_train, <H>_val and <H>_test. The other hospital is never used for training or tuning.
The decision threshold is chosen to maximize utility on <H>_val and applied unchanged to
<H>_test and the other hospital.

Outputs
    out/predictions.parquet, .csv.gz   one row per patient-hour (A_val, A_test, B),
                                       one prob_<model>_<variant> column per model
    out/metrics.csv, .json             AUROC, AUPRC, utility per model, variant and split
    out/importance_lgbm_<variant>.csv  LightGBM gain importance
    checkpoints/<model>_<variant>.*    saved models
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from features import build_features  # noqa: E402
from models import AVAILABLE, get_model  # noqa: E402
from utility import best_threshold, normalized_utility, utility_components  # noqa: E402

SEED = 0
SPLITS = ["A_val", "A_test", "B"]  # default direction; see split_names()


def split_names(train_hospital="A"):
    """(train, val, test, external) split labels for a training hospital."""
    other = "B" if train_hospital == "A" else "A"
    h = train_hospital
    return f"{h}_train", f"{h}_val", f"{h}_test", other
KEYS = ["patient_id", "t"]


def assign_splits(data, seed=SEED, train_hospital="A"):
    tr, va, te, ext = split_names(train_hospital)
    ids = np.random.default_rng(seed).permutation(
        data.loc[data.hospital == train_hospital, "patient_id"].unique())
    n_tr, n_va = int(0.70 * len(ids)), int(0.15 * len(ids))
    split = {p: tr for p in ids[:n_tr]}
    split.update({p: va for p in ids[n_tr:n_tr + n_va]})
    split.update({p: te for p in ids[n_tr + n_va:]})
    return data.patient_id.map(split).fillna(ext)


def load_data(subset, train_hospital="A", seed=SEED):
    data = pd.read_parquet("data/all.parquet")
    if subset:
        ids = pd.Series(data.patient_id.unique()).sample(subset, random_state=SEED)
        data = data[data.patient_id.isin(ids)].reset_index(drop=True)
    first_pos = data[data.SepsisLabel == 1].groupby("patient_id")["t"].min()
    data["onset_t"] = data.patient_id.map(first_pos + 6)  # label leads onset by 6h
    data["split"] = assign_splits(data, seed=seed, train_hospital=train_hospital)
    return data


def evaluate(p_full, y, rows, u_pos, u_neg, best, splits=SPLITS):
    """p_full has one probability per row of the data (NaN for training rows).
    splits = (val, test, external); the threshold is tuned on the first one."""
    k = rows[splits[0]]
    thr, _ = best_threshold(p_full[k], u_pos[k], u_neg[k], best[k])
    out = []
    for s in splits:
        k = rows[s]
        out.append({
            "split": s,
            "auroc": roc_auc_score(y[k], p_full[k]),
            "auprc": average_precision_score(y[k], p_full[k]),
            "threshold_from_val": thr,
            "utility_at_val_threshold": normalized_utility(p_full[k] >= thr, u_pos[k], u_neg[k], best[k]),
            "utility_at_own_best_threshold": best_threshold(p_full[k], u_pos[k], u_neg[k], best[k])[1],
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=AVAILABLE, choices=AVAILABLE)
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--train-hospital", choices=["A", "B"], default="A")
    ap.add_argument("--seed", type=int, default=SEED,
                    help="changes the patient split and model initialization; non-zero seeds "
                         "write to <out>_seed<n>/")
    args = ap.parse_args()
    suffix = ("" if args.train_hospital == "A" else "_trainB") + \
        ("" if args.seed == SEED else f"_seed{args.seed}")
    out_dir = ("out" if args.subset is None else "out_test") + suffix
    ckpt_dir = ("checkpoints" + suffix if args.subset is None
                else os.path.join(out_dir, "checkpoints"))
    tr_name, va_name, te_name, ext_name = split_names(args.train_hospital)
    splits = [va_name, te_name, ext_name]
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    t0 = time.time()
    data = load_data(args.subset, args.train_hospital, args.seed)
    print(data.groupby("split").patient_id.nunique().to_string())
    X_df, groups = build_features(data)
    y = data.SepsisLabel.to_numpy()
    stay = data.patient_id.factorize()[0]
    rows = {s: (data.split == s).to_numpy() for s in [tr_name] + splits}
    eval_rows = ~rows[tr_name]
    u_pos, u_neg, best = utility_components(data.t, data.onset_t)
    print(f"{X_df.shape[1]} features ({time.time() - t0:.0f}s)")

    variants = {
        "full": list(X_df.columns),
        "no_pattern": [c for c in X_df.columns if c not in groups["pattern"]],
    }

    utility_gain = (u_pos - u_neg).astype(np.float32)
    probs, metrics = {}, []
    for model_name in args.models:
        Model = get_model(model_name)
        model_X, model_variants = X_df, variants
        if hasattr(Model, "build_features"):  # model brings its own features
            model_X, model_groups = Model.build_features(data)
            model_variants = {
                "full": list(model_X.columns),
                "no_pattern": [c for c in model_X.columns if c not in model_groups["pattern"]],
            }
            print(f"{model_name}: {model_X.shape[1]} own features ({time.time() - t0:.0f}s)")
        y_fit = utility_gain if getattr(Model, "target", "label") == "utility" else y
        for variant, cols in model_variants.items():
            print(f"\n{model_name} / {variant} ({len(cols)} features)")
            X = model_X[cols].to_numpy()
            model = Model(seed=args.seed).fit(X, y_fit, stay, rows[tr_name], rows[va_name])
            model.save(os.path.join(ckpt_dir, f"{model_name}_{variant}{Model.file_ext}"))
            if hasattr(model, "feature_importance"):
                pd.Series(model.feature_importance(), index=cols).sort_values(ascending=False) \
                    .to_csv(f"{out_dir}/importance_{model_name}_{variant}.csv", header=["gain"])

            p = np.full(len(data), np.nan)
            p[eval_rows] = model.predict(X, stay, eval_rows)
            probs[f"prob_{model_name}_{variant}"] = p
            for r in evaluate(p, y, rows, u_pos, u_neg, best, splits):
                metrics.append({"model": model_name, "variant": variant, **r})
            print(f"  done ({time.time() - t0:.0f}s)")

    # merge with results of models that were not rerun this time
    pred = data.loc[eval_rows, ["patient_id", "hospital", "split", "t", "ICULOS",
                                "SepsisLabel", "onset_t"]].rename(
        columns={"ICULOS": "iculos", "SepsisLabel": "label"}).reset_index(drop=True)
    for col, p in probs.items():
        pred[col] = p[eval_rows].astype(np.float32)
    table = pd.DataFrame(metrics)
    old_pred_path, old_metrics_path = f"{out_dir}/predictions.parquet", f"{out_dir}/metrics.csv"
    if os.path.exists(old_pred_path) and os.path.exists(old_metrics_path):
        old = pd.read_parquet(old_pred_path)
        keep_cols = [c for c in old.columns if c.startswith("prob_") and c not in pred.columns]
        if keep_cols:
            pred = pred.merge(old[KEYS + keep_cols], on=KEYS, how="left", validate="one_to_one")
        old_m = pd.read_csv(old_metrics_path)
        if "model" in old_m.columns:
            table = pd.concat([old_m[~old_m.model.isin(args.models)], table], ignore_index=True)

    table.to_csv(old_metrics_path, index=False)
    with open(f"{out_dir}/metrics.json", "w") as f:
        json.dump(table.to_dict(orient="records"), f, indent=2)
    pred.to_parquet(old_pred_path, index=False)
    pred.to_csv(f"{out_dir}/predictions.csv.gz", index=False)

    show = table[["model", "variant", "split", "auroc", "auprc", "utility_at_val_threshold",
                  "utility_at_own_best_threshold"]]
    print("\n" + show.to_string(index=False, float_format="%.3f"))
    print(f"\nwrote {len(pred)} prediction rows to {out_dir}/ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
