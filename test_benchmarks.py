"""Benchmark forecasts: correct values and forecast lengths."""
import numpy as np
import pandas as pd

import config, data
import benchmarks


def test_seasonal_naive_uses_value_one_season_back():
    history = np.arange(48, dtype=float)                       # values 0..47
    assert np.array_equal(benchmarks.seasonal_naive_forecast(history, 3, 24), [24.0, 25.0, 26.0])


def test_naive_drift_and_mean():
    history = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.allclose(benchmarks.naive_forecast(history, 2), [4, 4])
    assert np.allclose(benchmarks.drift_forecast(history, 2), [5, 6])
    assert np.allclose(benchmarks.mean_forecast(history, 2), [2.5, 2.5])


def test_forecast_lengths_match_the_test_period(hourly):
    origins = data.last_complete_days(hourly.index)
    fc = benchmarks.run_benchmarks(hourly["Global_active_power"], origins)
    expected = config.TEST_DAYS * config.HORIZON
    assert all(len(part) == expected for _, part in fc.groupby("model"))
    assert fc.groupby("origin").size().eq(config.HORIZON * len(benchmarks.BENCHMARKS)).all()
