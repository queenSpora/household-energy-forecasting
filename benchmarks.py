"""Part 3: benchmark forecasts (Hyndman & Athanasopoulos, Forecasting: Principles and Practice, ch. 5).

Each function takes the history before the origin and returns `h` forecasts.
"""
import numpy as np
import pandas as pd

import config
from evaluation import forecast_frame, history_before, target_window


def mean_forecast(history: np.ndarray, h: int) -> np.ndarray:
    """Every future hour equals the average of all past hours."""
    return np.full(h, history.mean())


def naive_forecast(history: np.ndarray, h: int) -> np.ndarray:
    """Every future hour equals the last observed hour."""
    return np.full(h, history[-1])


def seasonal_naive_forecast(history: np.ndarray, h: int, m: int) -> np.ndarray:
    """Each future hour equals the value one season earlier (m=24: same hour yesterday;
    m=168: same hour last week). For h > m the last season is repeated."""
    steps = np.arange(1, h + 1)
    k = (steps - 1) // m + 1                        # number of whole seasons to go back
    return history[len(history) + steps - k * m - 1]


def drift_forecast(history: np.ndarray, h: int) -> np.ndarray:
    """Straight line from the first to the last observation, extended h steps."""
    slope = (history[-1] - history[0]) / (len(history) - 1)
    return history[-1] + slope * np.arange(1, h + 1)


BENCHMARKS = {
    "Mean": mean_forecast,
    "Naive": naive_forecast,
    "Seasonal naive (daily)": lambda y, h: seasonal_naive_forecast(y, h, config.SEASON_DAY),
    "Seasonal naive (weekly)": lambda y, h: seasonal_naive_forecast(y, h, config.SEASON_WEEK),
    "Drift": drift_forecast,
}


def run_benchmarks(series: pd.Series, origins, horizon: int = config.HORIZON) -> pd.DataFrame:
    """All benchmark forecasts for every origin, in the shared forecast format."""
    frames = []
    for origin in origins:
        history = history_before(series, origin).to_numpy()
        truth = target_window(series, origin, horizon)
        for name, method in BENCHMARKS.items():
            frames.append(forecast_frame(name, origin, truth, method(history, horizon)))
    return pd.concat(frames, ignore_index=True)
