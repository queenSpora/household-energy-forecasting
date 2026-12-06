"""Part 5: features for the machine-learning model, built so that nothing from the future leaks in.

Forecast set-up ("direct" multi-horizon): at origin T (midnight) we predict the target at
T + h - 1 for h = 1..24. One model is trained on all horizons together, with `h` as a feature.
For a row whose target hour is t and horizon is h, the origin is T = t - h + 1, so the last
observed hour is T - 1 = t - h. Every "past" feature is therefore shifted by at least h hours.
"""
import numpy as np
import pandas as pd

import config

FEATURE_GROUPS = {
    "time": ["h", "hour", "dayofweek", "is_weekend", "month", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
             "month_sin", "month_cos"],
    "lags": ["lag_last", "lag_last_2", "lag_last_3", "same_hour_yesterday", "same_hour_last_week"],
    "rolling": ["mean_last_24h", "std_last_24h", "max_last_24h", "mean_last_168h", "same_hour_mean_last_7d"],
    "covariates_lagged": ["Global_reactive_power_last", "Voltage_last", "Global_intensity_last",
                          "Global_reactive_power_mean_24h", "Voltage_mean_24h", "Sub_metering_1_mean_24h",
                          "Sub_metering_2_mean_24h", "Sub_metering_3_mean_24h", "Sub_metering_other_mean_24h"],
    # Leakage demonstration only: actual covariate values at the target hour (unknown at the origin)
    "covariates_future": ["Global_reactive_power_future", "Voltage_future", "Global_intensity_future"],
}

# Cumulative feature sets for the ablation in Part 5 / question 3
FEATURE_SETS = {
    "time only": FEATURE_GROUPS["time"],
    "+ lags": FEATURE_GROUPS["time"] + FEATURE_GROUPS["lags"],
    "+ rolling windows": FEATURE_GROUPS["time"] + FEATURE_GROUPS["lags"] + FEATURE_GROUPS["rolling"],
    "+ lagged covariates (full true forecast)": (FEATURE_GROUPS["time"] + FEATURE_GROUPS["lags"]
                                                 + FEATURE_GROUPS["rolling"] + FEATURE_GROUPS["covariates_lagged"]),
    "+ actual future covariates (conditional)": (FEATURE_GROUPS["time"] + FEATURE_GROUPS["lags"]
                                                 + FEATURE_GROUPS["rolling"] + FEATURE_GROUPS["covariates_lagged"]
                                                 + FEATURE_GROUPS["covariates_future"]),
}


def _rows_for_horizon(hourly: pd.DataFrame, h: int) -> pd.DataFrame:
    """Feature rows for every target hour t at one horizon h (origin = t - h + 1)."""
    y = hourly[config.TARGET]
    idx = hourly.index
    f = pd.DataFrame(index=idx)
    f["target"] = y
    f["h"] = h
    f["origin"] = idx - pd.to_timedelta(h - 1, unit="h")
    # time of the TARGET hour: known in advance
    f["hour"] = idx.hour
    f["dayofweek"] = idx.dayofweek
    f["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    f["month"] = idx.month
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * idx.hour / 24), np.cos(2 * np.pi * idx.hour / 24)
    f["dow_sin"], f["dow_cos"] = np.sin(2 * np.pi * idx.dayofweek / 7), np.cos(2 * np.pi * idx.dayofweek / 7)
    f["month_sin"], f["month_cos"] = np.sin(2 * np.pi * idx.month / 12), np.cos(2 * np.pi * idx.month / 12)
    # lags: last observed hours before the origin, and the same hour one day / one week earlier
    f["lag_last"] = y.shift(h)
    f["lag_last_2"] = y.shift(h + 1)
    f["lag_last_3"] = y.shift(h + 2)
    f["same_hour_yesterday"] = y.shift(24)            # t - 24 <= T - 1 because h <= 24
    f["same_hour_last_week"] = y.shift(168)
    # rolling windows ending at the last observed hour (T - 1)
    f["mean_last_24h"] = y.rolling(24).mean().shift(h)
    f["std_last_24h"] = y.rolling(24).std().shift(h)
    f["max_last_24h"] = y.rolling(24).max().shift(h)
    f["mean_last_168h"] = y.rolling(168).mean().shift(h)
    same_hour = pd.concat([y.shift(24 * k) for k in range(1, 8)], axis=1)
    f["same_hour_mean_last_7d"] = same_hour.mean(axis=1)
    # other measured variables, only as they were before the origin
    for col in config.COVARIATES:
        f[f"{col}_last"] = hourly[col].shift(h)
    for col in ["Global_reactive_power", "Voltage"] + config.SUB_METERS + ["Sub_metering_other"]:
        f[f"{col}_mean_24h"] = hourly[col].rolling(24).mean().shift(h)
    # leakage demonstration: the covariates at the target hour itself
    for col in config.COVARIATES:
        f[f"{col}_future"] = hourly[col]
    return f


def build_feature_table(hourly: pd.DataFrame, horizon: int = config.HORIZON) -> pd.DataFrame:
    """Stack the rows for h = 1..horizon into one table (about 24 rows per hour of data)."""
    table = pd.concat([_rows_for_horizon(hourly, h) for h in range(1, horizon + 1)])
    table.index.name = "timestamp"
    return table.dropna().reset_index()


def check_no_leakage(table: pd.DataFrame, hourly: pd.DataFrame, n_checks: int = 200, seed: int = 0) -> bool:
    """Spot check: for random rows, recompute 'lag_last' and 'mean_last_24h' from data strictly
    before the origin and confirm they match. Returns True if all checks pass."""
    y = hourly[config.TARGET]
    rows = table.sample(min(n_checks, len(table)), random_state=seed)
    for _, r in rows.iterrows():
        past = y.loc[:r["origin"] - pd.Timedelta(hours=1)]
        if not np.isclose(past.iloc[-1], r["lag_last"]) or not np.isclose(past.iloc[-24:].mean(), r["mean_last_24h"]):
            return False
    return True
