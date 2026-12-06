"""Part 1: exploratory analysis, time-series components and stationarity tests."""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller, kpss

import config
from plots import save_figure

TARGET_LABEL = "Global active power (kW)"


def plot_overview(hourly: pd.DataFrame, filled: pd.Series, name: str = "01_series_overview"):
    """Whole series (hourly and daily mean) and one example fortnight."""
    y = hourly[config.TARGET]
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5))
    axes[0].plot(y.index, y, lw=0.3, color="#9DC3E6", label="hourly mean")
    axes[0].plot(y.resample("D").mean(), lw=1.0, color="#1F4E79", label="daily mean")
    axes[0].plot(y.resample("30D").mean(), lw=2.0, color="#C55A11", label="30-day mean")
    gaps = y[filled]
    axes[0].scatter(gaps.index, np.full(len(gaps), y.min() * 0.6), s=2, color="red", label="filled hours")
    axes[0].set_ylabel(TARGET_LABEL); axes[0].legend(loc="upper right", ncol=4, fontsize=8)
    axes[0].set_title(f"Household electricity demand, {y.index[0]:%b %Y} - {y.index[-1]:%b %Y}")
    two_weeks = y.loc[y.index[-1] - pd.Timedelta(days=13):]
    axes[1].plot(two_weeks.index, two_weeks, color="#1F4E79", lw=1)
    axes[1].set_ylabel(TARGET_LABEL); axes[1].set_title("Last 14 days: a clear daily cycle")
    return save_figure(fig, name)


def plot_seasonal_profiles(hourly: pd.DataFrame, name: str = "02_seasonal_profiles"):
    """Average demand by hour of day (weekday vs weekend), by day of week and by month."""
    y = hourly[config.TARGET]
    frame = pd.DataFrame({"y": y, "hour": y.index.hour, "dow": y.index.dayofweek,
                          "month": y.index.month, "weekend": y.index.dayofweek >= 5})
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for flag, label, color in [(False, "weekday", "#1F4E79"), (True, "weekend", "#C55A11")]:
        profile = frame[frame["weekend"] == flag].groupby("hour")["y"].mean()
        axes[0].plot(profile.index, profile, marker="o", ms=3, label=label, color=color)
    axes[0].set_xlabel("Hour of day"); axes[0].set_ylabel(TARGET_LABEL)
    axes[0].set_title("Daily profile"); axes[0].legend()
    frame.groupby("dow")["y"].mean().plot.bar(ax=axes[1], color="#2E75B6")
    axes[1].set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], rotation=0)
    axes[1].set_xlabel(""); axes[1].set_title("Day of week")
    frame.groupby("month")["y"].mean().plot.bar(ax=axes[2], color="#2E75B6")
    axes[2].set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"], rotation=0)
    axes[2].set_xlabel(""); axes[2].set_title("Month (yearly cycle)")
    return save_figure(fig, name)


def decompose(hourly: pd.DataFrame, days: int = 28, name: str = "03_decomposition"):
    """Split the last `days` days into trend, daily season, weekly season and remainder
    (MSTL with periods 24 and 168; falls back to STL with period 24 on old statsmodels)."""
    y = hourly[config.TARGET].iloc[-days * 24:]
    try:
        from statsmodels.tsa.seasonal import MSTL
        result = MSTL(y, periods=(config.SEASON_DAY, config.SEASON_WEEK)).fit()
        seasonal = result.seasonal
        parts = {"Observed": y, "Trend": result.trend}
        if isinstance(seasonal, pd.DataFrame):
            for col in seasonal.columns:
                parts[f"Season ({col.split('_')[-1]} h)"] = seasonal[col]
        else:
            parts["Seasonal"] = seasonal
        parts["Remainder"] = result.resid
    except ImportError:
        from statsmodels.tsa.seasonal import STL
        result = STL(y, period=config.SEASON_DAY).fit()
        parts = {"Observed": y, "Trend": result.trend, "Season (24 h)": result.seasonal, "Remainder": result.resid}
    fig, axes = plt.subplots(len(parts), 1, figsize=(12, 1.8 * len(parts)), sharex=True)
    for ax, (label, series) in zip(axes, parts.items()):
        ax.plot(series.index, series, lw=0.8, color="#1F4E79")
        ax.set_ylabel(label, fontsize=8)
    axes[0].set_title(f"Decomposition of the last {days} days (kW)")
    strength = {}
    remainder = parts["Remainder"]
    for label, series in parts.items():
        if label.startswith("Season"):
            # strength of seasonality (Hyndman & Athanasopoulos): 1 - Var(R) / Var(S + R)
            strength[label] = round(max(0.0, 1 - remainder.var() / (series + remainder).var()), 3)
    return save_figure(fig, name), strength


def plot_acf_pacf(series: pd.Series, title: str, name: str, lags: int = 200):
    """ACF and PACF side by side, up to `lags` hours (covers the weekly lag of 168)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))
    plot_acf(series.dropna(), lags=lags, ax=axes[0], markersize=2)
    plot_pacf(series.dropna(), lags=min(lags, 72), ax=axes[1], markersize=2, method="ywm")
    axes[0].set_title(f"ACF: {title}"); axes[1].set_title(f"PACF: {title}")
    for ax in axes:
        ax.set_xlabel("Lag (hours)")
        for lag in (24, 48, 168):
            if lag <= ax.get_xlim()[1]:
                ax.axvline(lag, color="#C55A11", lw=0.6, ls="--")
    return save_figure(fig, name)


def stationarity_tests(series: pd.Series, label: str) -> dict:
    """ADF (null: unit root, non-stationary) and KPSS (null: stationary).
    A series looks stationary when ADF rejects (p < 0.05) and KPSS does not (p > 0.05)."""
    s = series.dropna()
    adf_stat, adf_p, adf_lags, *_ = adfuller(s, autolag="AIC")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # KPSS warns when p is outside its table
        kpss_stat, kpss_p, *_ = kpss(s, regression="c", nlags="auto")
    return {"series": label, "adf_statistic": round(adf_stat, 3), "adf_p_value": round(adf_p, 4),
            "adf_lags": int(adf_lags), "kpss_statistic": round(kpss_stat, 3), "kpss_p_value": round(kpss_p, 4),
            "stationary_by_both": bool(adf_p < 0.05 and kpss_p > 0.05)}


def differencing_table(hourly: pd.DataFrame, last_days: int = config.SARIMA_TRAIN_DAYS) -> pd.DataFrame:
    """Run both tests on the raw series and after each kind of differencing.

    Uses the same window as the SARIMA fit, so the tests inform the choice of d and D."""
    y = hourly[config.TARGET].iloc[-(last_days + config.TEST_DAYS) * 24:-config.TEST_DAYS * 24]
    variants = {"raw": y,
                "first difference (d=1)": y.diff(),
                "seasonal difference (D=1, s=24)": y.diff(config.SEASON_DAY),
                "both (d=1, D=1)": y.diff(config.SEASON_DAY).diff()}
    return pd.DataFrame([stationarity_tests(s, label) for label, s in variants.items()])
