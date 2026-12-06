"""Metrics and the forecast set-up."""
import numpy as np
import pandas as pd

import data, evaluation


def test_mase_is_zero_for_a_perfect_forecast():
    y = np.array([1.0, 2.0, 3.0])
    assert evaluation.accuracy(y, y, scale=0.5)["MASE"] == 0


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
