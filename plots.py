"""Shared plotting helpers: one style, readable labels, every figure saved at 200 dpi."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8})

# fixed colour per model so a model looks the same in every figure
MODEL_COLORS = {"Mean": "#BFBFBF", "Naive": "#7F7F7F", "Drift": "#A5A5A5",
                "Seasonal naive (daily)": "#F4B183", "Seasonal naive (weekly)": "#C55A11",
                "SARIMA": "#2E75B6", "SARIMAX (calendar + lagged covariates)": "#1F4E79",
                "SARIMAX conditional (actual future covariates)": "#9DC3E6",
                "XGBoost": "#548235", "XGBoost conditional (actual future covariates)": "#A9D18E",
                "Chronos-Bolt": "#7030A0"}


def color_for(model: str) -> str:
    return MODEL_COLORS.get(model, "#404040")


def save_figure(fig, name: str):
    """Save to outputs/figures/<name>.png and return the figure (so notebooks display it)."""
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    return fig


def plot_forecasts(actual: pd.Series, forecasts: pd.DataFrame, models: list, title: str, name: str,
                   show_interval_for: str = None):
    """Actual demand over the test period with each model's 24-hour forecasts overlaid.

    Each day's forecast is drawn as its own segment, because it was made at that day's midnight.
    """
    start = forecasts["timestamp"].min() - pd.Timedelta(days=1)
    fig, ax = plt.subplots(figsize=(13, 4.2))
    window = actual.loc[start:forecasts["timestamp"].max()]
    ax.plot(window.index, window, color="black", lw=1.3, label="actual")
    for model in models:
        part = forecasts[forecasts["model"] == model]
        for i, (_, day) in enumerate(part.groupby("origin")):
            ax.plot(day["timestamp"], day["y_pred"], color=color_for(model), lw=1.1,
                    label=model if i == 0 else None)
            if model == show_interval_for and day["lower"].notna().any():
                ax.fill_between(day["timestamp"], day["lower"], day["upper"], color=color_for(model),
                                alpha=0.18, lw=0, label="95% interval" if i == 0 else None)
    ax.set_ylabel("Global active power (kW)"); ax.set_title(title)
    ax.legend(loc="upper left", ncol=min(4, len(models) + 1))
    return save_figure(fig, name)


def plot_last_day(actual: pd.Series, forecasts: pd.DataFrame, models: list, name: str):
    """Zoom on the final test day: every model's forecast against what really happened."""
    last_origin = forecasts["origin"].max()
    day = forecasts[forecasts["origin"] == last_origin]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    truth = actual.loc[last_origin - pd.Timedelta(hours=24): last_origin + pd.Timedelta(hours=23)]
    ax.plot(truth.index, truth, color="black", lw=2, label="actual")
    ax.axvline(last_origin, color="grey", ls=":", lw=1)
    ax.text(last_origin, ax.get_ylim()[1] * 0.97, " forecast origin", fontsize=8, va="top")
    for model in models:
        part = day[day["model"] == model]
        ax.plot(part["timestamp"], part["y_pred"], color=color_for(model), lw=1.4, label=model)
        if part["lower"].notna().any():
            ax.fill_between(part["timestamp"], part["lower"], part["upper"], color=color_for(model), alpha=0.12, lw=0)
    ax.set_ylabel("Global active power (kW)")
    ax.set_title(f"Final 24-hour forecast from {last_origin:%d %b %Y %H:%M} vs actual demand")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8, ncol=3, frameon=False)
    return save_figure(fig, name)


def plot_metric_bars(table: pd.DataFrame, name: str, reference_model: str = None):
    """Test RMSE and MAE per model, sorted best to worst, with the strongest benchmark marked."""
    t = table.sort_values("RMSE")
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * len(t) + 1.5))
    for ax, metric in zip(axes, ["RMSE", "MAE"]):
        ax.barh(t["model"], t[metric], color=[color_for(m) for m in t["model"]])
        for y, v in enumerate(t[metric]):
            ax.text(v, y, f" {v:.3f}", va="center", fontsize=8)
        if reference_model in set(t["model"]):
            ax.axvline(t.loc[t["model"] == reference_model, metric].iloc[0], color="#C00000", ls="--", lw=1,
                       label=f"strongest benchmark ({reference_model})")
            ax.legend(loc="lower right")
        ax.invert_yaxis(); ax.set_xlabel(f"{metric} (kW)"); ax.set_title(f"Test {metric}, 14 x 24-hour forecasts")
    axes[1].set_yticklabels([])
    return save_figure(fig, name)


def plot_error_by_hour(forecasts: pd.DataFrame, models: list, name: str):
    """Mean absolute error for each hour of the day: where in the day do models struggle?"""
    fig, ax = plt.subplots(figsize=(10, 4))
    for model in models:
        part = forecasts[forecasts["model"] == model]
        err = (part["y_true"] - part["y_pred"]).abs().groupby(part["timestamp"].dt.hour).mean()
        ax.plot(err.index, err, marker="o", ms=3, color=color_for(model), label=model)
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Mean absolute error (kW)")
    ax.set_title("Forecast error by hour of day (test period)"); ax.legend(fontsize=7)
    return save_figure(fig, name)


def plot_error_distributions(forecasts: pd.DataFrame, models: list, name: str):
    """Histogram of forecast errors (actual - forecast) per model; shows bias and spread."""
    fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, model in zip(axes, models):
        part = forecasts[forecasts["model"] == model]
        err = part["y_true"] - part["y_pred"]
        ax.hist(err, bins=30, color=color_for(model), alpha=0.85)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"{model}\nmean error {err.mean():+.3f} kW", fontsize=8)
        ax.set_xlabel("Error (kW)")
    axes[0].set_ylabel("Count of forecast hours")
    return save_figure(fig, name)


def plot_forecast_panels(actual: pd.Series, forecasts: pd.DataFrame, models: list, name: str, ncols: int = 2):
    """Final overview: one small panel per model, each showing its 14 daily forecasts against
    the actual demand, on the same axes so the models can be compared at a glance."""
    nrows = int(np.ceil(len(models) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 2.6 * nrows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    window = actual.loc[forecasts["timestamp"].min(): forecasts["timestamp"].max()]
    for ax, model in zip(axes, models):
        part = forecasts[forecasts["model"] == model]
        ax.plot(window.index, window, color="black", lw=0.9, label="actual")
        for i, (_, day) in enumerate(part.groupby("origin")):
            ax.plot(day["timestamp"], day["y_pred"], color=color_for(model), lw=1.0, label="forecast" if i == 0 else None)
            if day["lower"].notna().any():
                ax.fill_between(day["timestamp"], day["lower"], day["upper"], color=color_for(model), alpha=0.15, lw=0)
        rmse = np.sqrt(np.mean((part["y_true"] - part["y_pred"]) ** 2))
        ax.set_title(f"{model}  (RMSE {rmse:.3f} kW)", fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
    for ax in axes[len(models):]:
        ax.axis("off")
    for ax in axes[::ncols]:
        ax.set_ylabel("kW")
    axes[0].legend(loc="upper left", fontsize=7)
    fig.suptitle("All models: 24-hour forecasts from each of the last 14 midnights vs actual demand", y=1.0)
    return save_figure(fig, name)
