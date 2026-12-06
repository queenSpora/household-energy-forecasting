"""Parts 2 and 8: the forecasting set-up (rolling origins) and the accuracy metrics.

Every model produces the same long table of forecasts, with one row per forecast hour:
    model | origin | timestamp | h | y_true | y_pred | lower | upper
so all models are scored by the same code.
"""
import numpy as np
import pandas as pd

import config

FORECAST_COLUMNS = ["model", "origin", "timestamp", "h", "y_true", "y_pred", "lower", "upper"]


def forecast_frame(model: str, origin: pd.Timestamp, y_true: pd.Series, y_pred, lower=None, upper=None) -> pd.DataFrame:
    """Package one 24-hour forecast in the shared format."""
    n = len(y_true)
    return pd.DataFrame({"model": model, "origin": origin, "timestamp": y_true.index, "h": np.arange(1, n + 1),
                         "y_true": y_true.to_numpy(), "y_pred": np.asarray(y_pred, dtype=float),
                         "lower": np.nan if lower is None else np.asarray(lower, dtype=float),
                         "upper": np.nan if upper is None else np.asarray(upper, dtype=float)})


def history_before(series: pd.Series, origin: pd.Timestamp) -> pd.Series:
    """Everything strictly before the forecast origin: the only data a model may use."""
    return series.loc[:origin - pd.Timedelta(hours=1)]


def target_window(series: pd.Series, origin: pd.Timestamp, horizon: int = config.HORIZON) -> pd.Series:
    """The `horizon` actual values starting at the origin (used only for scoring)."""
    return series.loc[origin: origin + pd.Timedelta(hours=horizon - 1)]


def mase_scale(train: pd.Series, m: int = config.SEASON_DAY) -> float:
    """In-sample MAE of the daily seasonal naive method on the training data (Hyndman & Koehler, 2006).
    MASE below 1 means a model beats that simple benchmark."""
    return float(np.mean(np.abs(train.to_numpy()[m:] - train.to_numpy()[:-m])))


def accuracy(y_true, y_pred, scale: float, lower=None, upper=None) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_true - y_pred
    out = {"MAE": np.mean(np.abs(err)), "RMSE": np.sqrt(np.mean(err ** 2)),
           "MAPE_%": 100 * np.mean(np.abs(err) / np.abs(y_true)),
           "MASE": np.mean(np.abs(err)) / scale, "Bias": np.mean(-err)}   # bias > 0: over-forecasting
    if lower is not None and not np.all(np.isnan(lower)):
        out["Interval_coverage_%"] = 100 * np.mean((y_true >= lower) & (y_true <= upper))
    return out


def evaluate(forecasts: pd.DataFrame, scale: float, benchmark_models: list = None) -> pd.DataFrame:
    """One row of metrics per model, plus each model's skill against the strongest benchmark:
    skill = 1 - RMSE_model / RMSE_best_benchmark (positive = better than the benchmark)."""
    rows = []
    for model, part in forecasts.groupby("model", sort=False):
        m = accuracy(part["y_true"], part["y_pred"], scale, part["lower"].to_numpy(), part["upper"].to_numpy())
        rows.append({"model": model, "forecasts": len(part), **m})
    table = pd.DataFrame(rows)
    if benchmark_models:
        bench = table[table["model"].isin(benchmark_models)]
        best = bench.loc[bench["RMSE"].idxmin(), "model"]
        best_rmse = bench["RMSE"].min()
        table["skill_vs_best_benchmark_%"] = 100 * (1 - table["RMSE"] / best_rmse)
        table.attrs["best_benchmark"] = best
    return table.round(4)


def error_by_horizon(forecasts: pd.DataFrame) -> pd.DataFrame:
    """MAE for each step ahead (1..24 h) and model: does accuracy fall with the horizon?"""
    err = forecasts.assign(abs_err=(forecasts["y_true"] - forecasts["y_pred"]).abs())
    return err.pivot_table(index="h", columns="model", values="abs_err", aggfunc="mean").round(4)


# Short column names for the wide forecast file (outputs/forecasts/all_forecasts.csv)
WIDE_NAMES = {"Mean": "mean", "Naive": "naive", "Seasonal naive (daily)": "seasonal_naive_daily",
              "Seasonal naive (weekly)": "seasonal_naive_weekly", "Drift": "drift", "SARIMA": "sarima",
              "SARIMAX (calendar + lagged covariates)": "sarimax",
              "SARIMAX conditional (actual future covariates)": "sarimax_conditional",
              "XGBoost": "feature_model", "XGBoost conditional (actual future covariates)": "feature_model_conditional",
              "Chronos-Bolt": "foundation_model"}


def to_wide(forecasts: pd.DataFrame) -> pd.DataFrame:
    """One row per forecast hour: timestamp, origin, h, actual, then one column per model."""
    wide = forecasts.pivot_table(index=["timestamp", "origin", "h"], columns="model", values="y_pred")
    wide = wide.rename(columns=WIDE_NAMES)
    order = [c for c in WIDE_NAMES.values() if c in wide.columns]
    actual = forecasts.drop_duplicates(["timestamp", "origin"]).set_index(["timestamp", "origin", "h"])["y_true"]
    return wide[order].assign(actual=actual).reset_index()[["timestamp", "origin", "h", "actual"] + order]
