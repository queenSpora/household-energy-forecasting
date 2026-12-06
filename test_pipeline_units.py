"""Unit tests for the parts of the pipeline that must be exactly right.

Run with:  python -m pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import benchmarks, data, evaluation, features  # noqa: E402


@pytest.fixture
def hourly():
    """Ten weeks of hourly data with a daily cycle and the covariates the code expects."""
    idx = pd.date_range("2010-01-01", periods=24 * 70, freq="h")
    rng = np.random.default_rng(0)
    y = 1 + 0.5 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 0.05, len(idx))
    df = pd.DataFrame({"Global_active_power": y, "Global_reactive_power": 0.1, "Voltage": 240.0,
                       "Global_intensity": y * 1000 / 240, "Sub_metering_1": 1.0, "Sub_metering_2": 1.0,
                       "Sub_metering_3": 5.0, "Sub_metering_other": 3.0}, index=idx)
    return df


def test_seasonal_naive_uses_value_one_season_back():
    history = np.arange(48, dtype=float)                 # values 0..47
    assert np.array_equal(benchmarks.seasonal_naive_forecast(history, 3, 24), [24.0, 25.0, 26.0])


def test_naive_drift_and_mean():
    history = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.allclose(benchmarks.naive_forecast(history, 2), [4, 4])
    assert np.allclose(benchmarks.drift_forecast(history, 2), [5, 6])
    assert np.allclose(benchmarks.mean_forecast(history, 2), [2.5, 2.5])


def test_metrics_on_a_known_case():
    m = evaluation.accuracy([1, 2, 3], [1, 2, 5], scale=1.0)
    assert np.isclose(m["MAE"], 2 / 3) and np.isclose(m["RMSE"], np.sqrt(4 / 3)) and np.isclose(m["Bias"], 2 / 3)


def test_origins_are_complete_midnights(hourly):
    origins = data.last_complete_days(hourly.index, n_days=14)
    assert len(origins) == 14 and all(o.hour == 0 for o in origins)
    assert origins[-1] + pd.Timedelta(hours=23) <= hourly.index.max()


def test_history_never_includes_the_origin(hourly):
    origin = pd.Timestamp("2010-02-01")
    assert evaluation.history_before(hourly["Global_active_power"], origin).index.max() < origin


def test_features_use_only_data_before_the_origin(hourly):
    table = features.build_feature_table(hourly)
    assert features.check_no_leakage(table, hourly, n_checks=100)
    row = table[(table["h"] == 24)].iloc[0]                 # the hardest case: longest horizon
    assert row["origin"] == row["timestamp"] - pd.Timedelta(hours=23)


def test_gap_filling_marks_and_fills_missing_hours(hourly):
    broken = hourly.copy()
    broken.iloc[100:102] = np.nan                            # short gap -> interpolation
    broken.iloc[500:600] = np.nan                            # long gap -> same hour last week
    filled, mask = data.fill_gaps(broken)
    assert filled.isna().sum().sum() == 0 and mask.sum() == 102
    assert np.isclose(filled.iloc[550, 0], filled.iloc[550 - 168, 0])
