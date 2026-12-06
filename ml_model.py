"""Part 6: feature-based gradient boosting (XGBoost) with a feature-group ablation.

XGBoost is used when installed (it is pre-installed on Google Colab). Elsewhere the code falls
back to scikit-learn's HistGradientBoostingRegressor, a very similar histogram-based algorithm,
so the pipeline still runs.
"""
import time

import numpy as np
import pandas as pd

import config
from evaluation import FORECAST_COLUMNS, accuracy
from features import FEATURE_GROUPS, FEATURE_SETS

ORIGIN_STEP_HOURS = 6   # training origins every 6 hours (00, 06, 12, 18); test origins are midnights

try:
    from xgboost import XGBRegressor
    BACKEND = "xgboost"
except ImportError:                                            # pragma: no cover
    from sklearn.ensemble import HistGradientBoostingRegressor
    BACKEND = "sklearn-hist-gradient-boosting"


def _gpu_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def make_model(params: dict = None):
    """Gradient-boosted trees with early stopping on the validation weeks."""
    p = {"max_depth": 6, "learning_rate": 0.05, "min_child_weight": 10, "subsample": 0.8, "colsample_bytree": 0.8}
    p.update(params or {})
    if BACKEND == "xgboost":
        return XGBRegressor(n_estimators=2000, early_stopping_rounds=100, tree_method="hist",
                            device="cuda" if _gpu_available() else "cpu", random_state=config.RANDOM_STATE,
                            n_jobs=-1, eval_metric="rmse", **p)
    return HistGradientBoostingRegressor(max_iter=1000, learning_rate=p["learning_rate"], max_depth=p["max_depth"],
                                         min_samples_leaf=int(p["min_child_weight"]) * 2, early_stopping=True,
                                         validation_fraction=0.1, n_iter_no_change=50,
                                         random_state=config.RANDOM_STATE)


def split_rows(table: pd.DataFrame, origins):
    """Training rows: target before the test period, origins every ORIGIN_STEP_HOURS hours.
    The last ML_VALIDATION_DAYS of training targets form the validation set (early stopping,
    tuning, permutation importance). Test rows: the 14 midnight origins x 24 horizons."""
    test_start = origins[0]
    val_start = test_start - pd.Timedelta(days=config.ML_VALIDATION_DAYS)
    train_pool = table[(table["timestamp"] < test_start) & (table["origin"].dt.hour % ORIGIN_STEP_HOURS == 0)]
    train = train_pool[train_pool["timestamp"] < val_start]
    valid = train_pool[train_pool["timestamp"] >= val_start]
    test = table[table["origin"].isin(origins)].sort_values(["origin", "h"])
    return train, valid, test


def fit(train: pd.DataFrame, valid: pd.DataFrame, features: list, params: dict = None):
    model = make_model(params)
    if BACKEND == "xgboost":
        model.fit(train[features], train["target"], eval_set=[(valid[features], valid["target"])], verbose=False)
    else:
        model.fit(pd.concat([train[features], valid[features]]), pd.concat([train["target"], valid["target"]]))
    return model


def tune(train, valid, features, n_trials: int = 8, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Small random search over tree settings, scored by validation RMSE (test data never used)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_trials):
        params = {"max_depth": int(rng.integers(3, 9)), "learning_rate": float(rng.choice([0.02, 0.05, 0.1])),
                  "min_child_weight": int(rng.choice([1, 5, 10, 30, 60])),
                  "subsample": float(rng.choice([0.7, 0.85, 1.0])), "colsample_bytree": float(rng.choice([0.6, 0.8, 1.0]))}
        start = time.time()
        model = fit(train, valid, features, params)
        rmse = np.sqrt(np.mean((valid["target"] - model.predict(valid[features])) ** 2))
        rows.append({**params, "val_rmse": round(float(rmse), 5), "seconds": round(time.time() - start, 1)})
        print(f"  trial {i + 1}/{n_trials}: validation RMSE {rmse:.4f}")
    return pd.DataFrame(rows).sort_values("val_rmse").reset_index(drop=True)


def predictions_frame(model, test: pd.DataFrame, features: list, name: str) -> pd.DataFrame:
    out = pd.DataFrame({"model": name, "origin": test["origin"].to_numpy(), "timestamp": test["timestamp"].to_numpy(),
                        "h": test["h"].to_numpy(), "y_true": test["target"].to_numpy(),
                        "y_pred": model.predict(test[features]), "lower": np.nan, "upper": np.nan})
    return out[FORECAST_COLUMNS]


def group_permutation_importance(model, valid: pd.DataFrame, features: list, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Shuffle all columns of one feature group together and measure how much the validation
    RMSE rises. A bigger rise means the model relies more on that group."""
    rng = np.random.default_rng(seed)
    base = np.sqrt(np.mean((valid["target"] - model.predict(valid[features])) ** 2))
    rows = []
    for group, cols in FEATURE_GROUPS.items():
        cols = [c for c in cols if c in features]
        if not cols:
            continue
        shuffled = valid[features].copy()
        order = rng.permutation(len(shuffled))
        shuffled[cols] = shuffled[cols].to_numpy()[order]
        rmse = np.sqrt(np.mean((valid["target"] - model.predict(shuffled)) ** 2))
        rows.append({"feature_group": group, "rmse_increase": round(float(rmse - base), 5)})
    return pd.DataFrame(rows).sort_values("rmse_increase", ascending=False).reset_index(drop=True)


def run_ml(table: pd.DataFrame, origins, scale: float, n_trials: int = 8):
    """Tune on the full true-forecast feature set, then run the cumulative ablation with the same
    settings. Returns (forecasts for the main models, ablation table, tuning table, importance table)."""
    train, valid, test = split_rows(table, origins)
    print(f"Backend: {BACKEND} | rows: train {len(train):,}, validation {len(valid):,}, test {len(test):,}")
    full_true = FEATURE_SETS["+ lagged covariates (full true forecast)"]
    tuning = tune(train, valid, full_true, n_trials=n_trials)
    best = tuning.iloc[0][["max_depth", "learning_rate", "min_child_weight", "subsample", "colsample_bytree"]].to_dict()
    best["max_depth"], best["min_child_weight"] = int(best["max_depth"]), int(best["min_child_weight"])

    ablation_rows, forecasts, models = [], [], {}
    for set_name, features in FEATURE_SETS.items():
        model = fit(train, valid, features, best)
        pred = predictions_frame(model, test, features, set_name)
        m = accuracy(pred["y_true"], pred["y_pred"], scale)
        ablation_rows.append({"feature_set": set_name, "n_features": len(features), **{k: round(v, 4) for k, v in m.items()}})
        models[set_name] = (model, features)
        print(f"  {set_name:<44} RMSE {m['RMSE']:.4f}  MAE {m['MAE']:.4f}")
    ablation = pd.DataFrame(ablation_rows)

    main_model, main_feats = models["+ lagged covariates (full true forecast)"]
    cond_model, cond_feats = models["+ actual future covariates (conditional)"]
    forecasts = pd.concat([predictions_frame(main_model, test, main_feats, "XGBoost"),
                           predictions_frame(cond_model, test, cond_feats, "XGBoost conditional (actual future covariates)")],
                          ignore_index=True)
    importance = group_permutation_importance(main_model, valid, main_feats)
    return forecasts, ablation, tuning, importance, {"best_params": best, "backend": BACKEND,
                                                      "train_rows": len(train), "validation_rows": len(valid)}
