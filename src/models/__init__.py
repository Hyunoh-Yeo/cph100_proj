"""Model classes. Each one has fit(X, y, stay, train_rows, val_rows), predict(X, stay, rows),
save(path) and load(path), so train.py can treat them the same way.

To add a model, write a class with that interface in a new file and register it below.
Optional class attributes:
    build_features(data) -> (X, groups)   use the model's own features instead of features.py
    target = "utility"                   train on the per-hour utility gain instead of the label
Imports are lazy so LightGBM runs work without PyTorch installed.
"""


COST_WEIGHTS = [5, 10, 20]  # missed-case (positive) weight relative to a false alarm


def get_model(name):
    if name.startswith("lgbm_w"):  # cost-sensitive LightGBM, e.g. lgbm_w10
        from .lgbm import LGBMModel
        weight = float(name[len("lgbm_w"):])

        class WeightedLGBM(LGBMModel):
            def __init__(self, seed=0, **params):
                super().__init__(seed=seed, scale_pos_weight=weight, **params)

        WeightedLGBM.name = name
        return WeightedLGBM
    if name == "lgbm":
        from .lgbm import LGBMModel
        return LGBMModel
    if name == "gru":
        from .gru import GRUModel
        return GRUModel
    if name == "winner":
        from .winner import WinnerModel
        return WinnerModel
    raise ValueError(f"unknown model {name!r}")


AVAILABLE = ["lgbm", "gru", "winner"] + [f"lgbm_w{w}" for w in COST_WEIGHTS]
