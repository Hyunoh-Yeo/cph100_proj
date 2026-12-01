"""Reimplementation of the PhysioNet/CinC 2019 Challenge winning entry
("Can I get your signature?", Morrill et al.), following the authors' released code at
https://github.com/jambo6/sepsis_competition_physionet_2019 (train_challenge_submission.py).

What is reproduced
    * Features: 8h measurement counts of every lab and Temp, forward fill of all variables,
      ShockIndex (HR/SBP), PartialSOFA, BUN/Creatinine, 2nd and 3rd moments of each vital over
      7h, 6h max and min of each vital, and depth-3 log-signatures of the lead-lag transform of
      BUN/CR, PartialSOFA, MAP, HR and SBP over a 7h window.
    * Target: LightGBM regression on the per-hour utility gain of predicting 1 instead of 0
      (u_pos - u_neg from utility.py), the same "utility score" label the authors trained on.

What differs from the original
    * Log-signatures are computed with iisignature, since the original library (signatory
      1.2.0 for PyTorch 1.4) does not install on current Python or Apple silicon. Both use a
      Lyndon-word basis for the log-signature.
    * The authors' tuned LightGBM parameters are not in their repository, so standard
      parameters with early stopping are used.
    * Training follows our split (one hospital, 70/15/15) instead of their 5-fold CV on all data.

The model outputs a predicted utility gain, not a probability. predict() passes it through a
logistic function so that the output lies in (0, 1) for the shared evaluation code. That
transform is monotone, so rankings, AUROC and threshold sweeps are unchanged, but the values
should not be read as calibrated probabilities.
"""
import warnings

import iisignature
import lightgbm as lgb
import numpy as np
import pandas as pd

from features import LABS, VITALS

STATIC = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
SIG_VARS = ["BUN/CR", "PartialSOFA", "MAP", "HR", "SBP"]
SIG_WINDOW, SIG_DEPTH = 7, 3
_SIG_PREP = iisignature.prepare(2, SIG_DEPTH)

DEFAULT_PARAMS = dict(
    objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
    metric="l2", verbose=-1,
)


def _lagged(values, stay_start_t, k):
    """values shifted back k hours within each stay, NaN before the stay starts."""
    out = np.full_like(values, np.nan)
    if k == 0:
        return values.copy()
    out[k:] = values[:-k]
    out[stay_start_t < k] = np.nan
    return out


def _window(values, t, w):
    """(rows, w) array of the last w hours, oldest first, NaN-padded at the start of a stay."""
    return np.stack([_lagged(values, t, k) for k in range(w - 1, -1, -1)], axis=1)


def partial_sofa(df):
    """Partial SOFA from the variables available in the data (authors' derived_features.py)."""
    sofa = np.zeros(len(df))
    plt, bil, mp, cr = (df[c].to_numpy() for c in ["Platelets", "Bilirubin_total", "MAP", "Creatinine"])
    with np.errstate(invalid="ignore"):
        sofa += np.select([(plt >= 100) & (plt < 150), (plt >= 50) & (plt < 100),
                           (plt >= 20) & (plt < 50), plt < 20], [1, 2, 3, 4], 0)
        sofa += np.select([(bil >= 1.2) & (bil <= 1.9), (bil > 1.9) & (bil <= 5.9),
                           (bil > 5.9) & (bil <= 11.9), bil > 11.9], [1, 2, 3, 4], 0)
        sofa += np.where(mp < 70, 1, 0)
        sofa += np.select([(cr >= 1.2) & (cr <= 1.9), (cr > 1.9) & (cr <= 3.4),
                           (cr > 3.4) & (cr <= 4.9), cr > 4.9], [1, 2, 3, 4], 0)
    return sofa


def leadlag_logsig(win):
    """Depth-3 log-signature of the lead-lag path of each row of win (rows, w).
    Rows with any NaN (start of a stay) give NaN, as in the original code."""
    out = np.full((len(win), iisignature.logsiglength(2, SIG_DEPTH)), np.nan)
    ok = ~np.isnan(win).any(axis=1)
    x = win[ok]
    rep = np.repeat(x, 2, axis=1)                       # x0 x0 x1 x1 ... x6 x6
    path = np.stack([rep[:, 1:], rep[:, :-1]], axis=2)  # (lead, lag), length 2w-1
    for i in range(0, len(path), 200_000):
        out[np.flatnonzero(ok)[i:i + 200_000]] = iisignature.logsig(path[i:i + 200_000], _SIG_PREP)
    return out


class WinnerModel:
    """Same interface as the other models; see src/models/__init__.py."""

    name = "winner"
    file_ext = ".txt"
    target = "utility"  # train.py passes the per-hour utility gain as y

    def __init__(self, seed=0, num_boost_round=3000, early_stopping=100, **params):
        self.params = {**DEFAULT_PARAMS, **params, "seed": seed}
        self.num_boost_round = num_boost_round
        self.early_stopping = early_stopping
        self.booster = None

    @staticmethod
    def build_features(data):
        """Returns (X, groups) like features.build_features, with this model's own features.
        groups["pattern"] holds the 8h measurement counts, which describe how often a hospital
        orders tests, so the no_pattern variant drops them."""
        pid = data["patient_id"]
        t = data["t"].to_numpy()
        cols, groups = {}, {"pattern": []}

        for v in LABS + ["Temp"]:
            measured = data[v].notna().astype(np.float32)
            name = f"{v}_count8"
            cols[name] = measured.groupby(pid, sort=False).rolling(8, min_periods=1).sum() \
                .reset_index(level=0, drop=True).sort_index().to_numpy(np.float32)
            groups["pattern"].append(name)

        ff = data[VITALS + LABS + STATIC].groupby(pid, sort=False).ffill()
        for c in ff.columns:
            cols[c] = ff[c].to_numpy(np.float32)

        with np.errstate(divide="ignore", invalid="ignore"):
            cols["ShockIndex"] = (ff["HR"] / ff["SBP"]).to_numpy(np.float32)
            cols["BUN/CR"] = (ff["BUN"] / ff["Creatinine"]).to_numpy(np.float32)
        cols["PartialSOFA"] = partial_sofa(ff).astype(np.float32)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for v in VITALS:
                win = _window(ff[v].to_numpy(np.float64), t, 7)
                # 1/(n-1)-scaled 2nd and 3rd central moments; like the original torch code, the
                # result is NaN whenever the 7h window has a missing value (start of a stay or
                # before the first measurement)
                centered = win - win.mean(axis=1, keepdims=True)
                cols[f"{v}_moment2"] = ((centered ** 2).sum(axis=1) / 6).astype(np.float32)
                cols[f"{v}_moment3"] = ((centered ** 3).sum(axis=1) / 6).astype(np.float32)
            for v in VITALS:
                win = _window(ff[v].to_numpy(np.float64), t, 6)
                bad = np.isnan(win).any(axis=1)   # torch max/min propagate NaN
                cols[f"{v}_max6"] = np.where(bad, np.nan, np.nanmax(win, axis=1)).astype(np.float32)
                cols[f"{v}_min6"] = np.where(bad, np.nan, np.nanmin(win, axis=1)).astype(np.float32)

        for v in SIG_VARS:
            values = np.nan_to_num(np.asarray(cols[v], dtype=np.float64), nan=0.0,
                                   posinf=0.0, neginf=0.0)  # original fills NaN with 0
            sig = leadlag_logsig(_window(values, t, SIG_WINDOW))
            for j in range(sig.shape[1]):
                cols[f"{v}_logsig{j}"] = sig[:, j].astype(np.float32)

        X = pd.DataFrame(cols)
        X = X.replace([np.inf, -np.inf], np.nan)
        return X, groups

    def fit(self, X, y, stay, train_rows, val_rows):
        dtrain = lgb.Dataset(X[train_rows], y[train_rows])
        dval = lgb.Dataset(X[val_rows], y[val_rows], reference=dtrain)
        self.booster = lgb.train(
            self.params, dtrain, num_boost_round=self.num_boost_round, valid_sets=[dval],
            callbacks=[lgb.early_stopping(self.early_stopping, verbose=False)])
        print(f"  winner best iteration {self.booster.best_iteration}")
        return self

    def predict(self, X, stay, rows):
        gain = self.booster.predict(X[rows], num_iteration=self.booster.best_iteration)
        return 1.0 / (1.0 + np.exp(-gain))

    def feature_importance(self):
        return self.booster.feature_importance("gain")

    def save(self, path):
        self.booster.save_model(path, num_iteration=self.booster.best_iteration)

    @classmethod
    def load(cls, path):
        m = cls()
        m.booster = lgb.Booster(model_file=path)
        return m
