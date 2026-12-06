"""Features never use future target values, and the processed data has no gaps."""
import numpy as np
import pandas as pd

import data, features


def test_lag_features_do_not_use_future_target_values(hourly):
    table = features.build_feature_table(hourly)
    assert features.check_no_leakage(table, hourly, n_checks=100)
    row = table[table["h"] == 24].iloc[0]                       # hardest case: longest horizon
    assert row["origin"] == row["timestamp"] - pd.Timedelta(hours=23)
    # the most recent lag at horizon 24 is 24 hours before the target hour
    y = hourly["Global_active_power"]
    assert np.isclose(row["lag_last"], y.loc[row["timestamp"] - pd.Timedelta(hours=24)])


def test_processed_dataset_has_no_missing_target_values(hourly):
    broken = hourly.copy()
    broken.iloc[100:102] = np.nan                               # short gap -> interpolation
    broken.iloc[500:600] = np.nan                               # long gap -> same hour last week
    filled, mask = data.fill_gaps(broken)
    assert filled["Global_active_power"].isna().sum() == 0 and mask.sum() == 102
    assert np.isclose(filled.iloc[550, 0], filled.iloc[550 - 168, 0])
