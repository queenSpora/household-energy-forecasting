"""Shared test set-up: make the code importable and provide a small hourly dataset."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture
def hourly():
    """Ten weeks of hourly data with a daily cycle and the columns the pipeline expects."""
    idx = pd.date_range("2010-01-01", periods=24 * 70, freq="h")
    rng = np.random.default_rng(0)
    y = 1 + 0.5 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 0.05, len(idx))
    return pd.DataFrame({"Global_active_power": y, "Global_reactive_power": 0.1, "Voltage": 240.0,
                         "Global_intensity": y * 1000 / 240, "Sub_metering_1": 1.0, "Sub_metering_2": 1.0,
                         "Sub_metering_3": 5.0, "Sub_metering_other": 3.0}, index=idx)
