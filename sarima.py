"""Part 4 (and the SARIMAX side of Part 5): seasonal ARIMA with an AIC grid search.

Design choices (explained in the report):
* SARIMA is fitted on the 8 weeks before the test period. Hourly data with a 24-hour season
  makes each fit slow, and 8 weeks is enough to learn the daily pattern; older data mainly
  adds seasonal drift (winter vs summer) that a single SARIMA cannot represent anyway.
* The (p, d, q) grid required by the brief (p 0-6, d 0-2, q 0-6, 147 models) is searched with
  the seasonal part fixed at (0, 1, 1, 24); the best order then gets a small search over the
  seasonal P and Q. Searching all seven parameters together would need 1,000+ slow fits.
* Caveat: AIC values are only strictly comparable between models with the same differencing,
  because differencing changes the data the likelihood is computed on.
* At each forecast origin the already-fitted parameters are re-applied to the latest 8 weeks
  (`results.apply`), so the model is not re-estimated on test data.
"""
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX

import config
from evaluation import forecast_frame, target_window
from plots import save_figure


# ------------------------------------------------------------------------- fitting
def fit_sarimax(y: pd.Series, order, seasonal_order, exog=None, maxiter: int = config.SARIMA_MAXITER):
    """Fit one (S)ARIMA(X) model; warnings about convergence are silenced and recorded instead."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(y, exog=exog, order=order, seasonal_order=seasonal_order,
                        enforce_stationarity=False, enforce_invertibility=False)
        return model.fit(disp=False, method="lbfgs", maxiter=maxiter)


def _grid_point(y, order, seasonal_order):
    start = time.time()
    try:
        res = fit_sarimax(y, order, seasonal_order)
        return {"p": order[0], "d": order[1], "q": order[2], "seasonal_order": str(seasonal_order),
                "aic": res.aic, "bic": res.bic, "converged": bool(res.mle_retvals.get("converged", False)),
                "seconds": round(time.time() - start, 1)}
    except Exception as exc:                                  # e.g. numerical failure
        return {"p": order[0], "d": order[1], "q": order[2], "seasonal_order": str(seasonal_order),
                "aic": np.nan, "bic": np.nan, "converged": False, "seconds": round(time.time() - start, 1),
                "error": str(exc)[:80]}


def grid_search(y: pd.Series, p_values=config.SARIMA_P, d_values=config.SARIMA_D, q_values=config.SARIMA_Q,
                seasonal_order=config.SARIMA_SEASONAL, cache_file=None, n_jobs: int = -1) -> pd.DataFrame:
    """Fit every (p, d, q) combination and return them sorted by AIC (lowest = best).

    Results are cached to `cache_file`, so re-running the pipeline does not repeat the
    search. Fits run in parallel on all CPU cores when joblib is available.
    """
    if cache_file is not None and cache_file.exists():
        cached = pd.read_csv(cache_file)
        print(f"Loaded {len(cached)} cached grid results from {cache_file.name}")
        return cached
    orders = [(p, d, q) for p in p_values for d in d_values for q in q_values]
    print(f"Fitting {len(orders)} SARIMA models with seasonal order {seasonal_order} ...")
    start = time.time()
    try:
        from joblib import Parallel, delayed
        rows = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_grid_point)(y, o, seasonal_order) for o in orders)
    except ImportError:
        rows = [_grid_point(y, o, seasonal_order) for o in orders]
    table = pd.DataFrame(rows).sort_values("aic").reset_index(drop=True)
    print(f"Grid search finished in {(time.time() - start) / 60:.1f} minutes")
    if cache_file is not None:
        table.to_csv(cache_file, index=False)
    return table


def select_seasonal(y: pd.Series, order, candidates=config.SARIMA_SEASONAL_CANDIDATES) -> pd.DataFrame:
    """For the best (p, d, q), compare the seasonal (P, D, Q, 24) candidates by AIC."""
    rows = [_grid_point(y, order, s) for s in candidates]
    return pd.DataFrame(rows).sort_values("aic").reset_index(drop=True)


# --------------------------------------------------------------------- exogenous data
def calendar_and_lagged_exog(hourly: pd.DataFrame) -> pd.DataFrame:
    """Exogenous variables that ARE known at a forecast origin (a true forecast):
    weekend flag, and covariates from 24 hours earlier (for any forecast hour t <= origin + 23,
    the value at t - 24 is already observed)."""
    return pd.DataFrame({"is_weekend": (hourly.index.dayofweek >= 5).astype(float),
                         "Voltage_lag24": hourly["Voltage"].shift(24),
                         "Global_reactive_power_lag24": hourly["Global_reactive_power"].shift(24)},
                        index=hourly.index)


def actual_covariates_exog(hourly: pd.DataFrame) -> pd.DataFrame:
    """The measured covariates at the SAME hour as the target. In the test period these are
    future values, unknown at the origin, so forecasts using them are conditional forecasts."""
    return hourly[config.COVARIATES].copy()


def _standardise(exog: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    mu, sd = reference.mean(), reference.std().replace(0, 1)
    return (exog - mu) / sd


# -------------------------------------------------------------------- diagnostics
def residual_diagnostics(results, name: str, burn_in: int):
    """Residual checks: time plot, histogram with normal curve, Q-Q plot and ACF, plus the
    Ljung-Box test (null: no autocorrelation left in the residuals)."""
    resid = pd.Series(results.resid).iloc[burn_in:]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    axes[0, 0].plot(resid.index, resid, lw=0.6, color="#1F4E79")
    axes[0, 0].axhline(0, color="black", lw=0.6); axes[0, 0].set_title("Residuals over time"); axes[0, 0].set_ylabel("kW")
    axes[0, 1].hist(resid, bins=50, density=True, color="#9DC3E6")
    grid = np.linspace(resid.min(), resid.max(), 200)
    axes[0, 1].plot(grid, stats.norm.pdf(grid, resid.mean(), resid.std()), color="#C00000", label="normal")
    axes[0, 1].set_title("Residual distribution"); axes[0, 1].legend(); axes[0, 1].set_xlabel("kW")
    stats.probplot(resid, dist="norm", plot=axes[1, 0]); axes[1, 0].set_title("Normal Q-Q plot")
    plot_acf(resid, lags=72, ax=axes[1, 1], markersize=2); axes[1, 1].set_title("ACF of residuals")
    axes[1, 1].set_xlabel("Lag (hours)")
    ljung = acorr_ljungbox(resid, lags=[24, 48], return_df=True)
    summary = {"ljung_box_p_lag24": float(ljung["lb_pvalue"].iloc[0]),
               "ljung_box_p_lag48": float(ljung["lb_pvalue"].iloc[1]),
               "residual_skew": float(stats.skew(resid)), "residual_excess_kurtosis": float(stats.kurtosis(resid)),
               "shapiro_p_first_5000": float(stats.shapiro(resid.iloc[:5000]).pvalue)}
    return save_figure(fig, name), summary


# ----------------------------------------------------------------------- forecasts
def rolling_forecasts(results, series: pd.Series, origins, model_name: str, exog: pd.DataFrame = None,
                      exog_reference: pd.DataFrame = None, window_hours: int = config.SARIMA_TRAIN_DAYS * 24,
                      horizon: int = config.HORIZON, alpha: float = config.INTERVAL_ALPHA) -> pd.DataFrame:
    """24-hour forecasts with prediction intervals from each origin, re-using the fitted
    parameters on the most recent `window_hours` of data (no refitting on test data)."""
    frames = []
    for origin in origins:
        start = origin - pd.Timedelta(hours=window_hours)
        window = series.loc[start: origin - pd.Timedelta(hours=1)].asfreq("h")
        future_index = pd.date_range(origin, periods=horizon, freq="h")
        exog_window = exog_future = None
        if exog is not None:
            scaled = _standardise(exog, exog_reference)
            exog_window = scaled.loc[window.index]
            exog_future = scaled.loc[future_index].to_numpy()
        updated = results.apply(window, exog=exog_window, refit=False)
        frame = updated.get_forecast(steps=horizon, exog=exog_future).summary_frame(alpha=alpha)
        frames.append(forecast_frame(model_name, origin, target_window(series, origin, horizon),
                                     frame["mean"], frame["mean_ci_lower"], frame["mean_ci_upper"]))
    return pd.concat(frames, ignore_index=True)


def run_sarima_family(hourly: pd.DataFrame, origins, grid_cache=None, quick: bool = False):
    """The full Part 4 workflow, returning (forecasts, information dict, figures dict)."""
    y = hourly[config.TARGET].asfreq("h")
    test_start = origins[0]
    train = y.loc[test_start - pd.Timedelta(days=config.SARIMA_TRAIN_DAYS): test_start - pd.Timedelta(hours=1)]

    if quick:   # small grid for fast checks of the code; the real run uses the full brief grid
        grid = grid_search(train, range(0, 2), range(0, 2), range(0, 2), cache_file=None)
    else:
        grid = grid_search(train, cache_file=grid_cache)
    best = grid.dropna(subset=["aic"]).iloc[0]
    order = (int(best["p"]), int(best["d"]), int(best["q"]))
    seasonal_table = select_seasonal(train, order)
    seasonal_order = tuple(int(x) for x in seasonal_table.iloc[0]["seasonal_order"].strip("()").split(","))
    print(f"Best order {order}, seasonal order {seasonal_order}")

    burn_in = order[1] + seasonal_order[1] * seasonal_order[3]
    sarima = fit_sarimax(train, order, seasonal_order)
    diag_fig, diag = residual_diagnostics(sarima, "06_sarima_residuals", burn_in)

    exog_true = calendar_and_lagged_exog(hourly)
    exog_cond = actual_covariates_exog(hourly)
    ref_true, ref_cond = exog_true.loc[train.index], exog_cond.loc[train.index]
    sarimax_true = fit_sarimax(train, order, seasonal_order, exog=_standardise(ref_true, ref_true))
    sarimax_cond = fit_sarimax(train, order, seasonal_order, exog=_standardise(ref_cond, ref_cond))

    forecasts = pd.concat([
        rolling_forecasts(sarima, y, origins, "SARIMA"),
        rolling_forecasts(sarimax_true, y, origins, "SARIMAX (calendar + lagged covariates)", exog_true, ref_true),
        rolling_forecasts(sarimax_cond, y, origins, "SARIMAX conditional (actual future covariates)", exog_cond, ref_cond),
    ], ignore_index=True)

    info = {"train_start": str(train.index[0]), "train_end": str(train.index[-1]), "train_hours": len(train),
            "order": order, "seasonal_order": seasonal_order, "grid_models_fitted": int(len(grid)),
            "grid_models_converged": int(grid["converged"].sum()),
            "aic": {"SARIMA": sarima.aic, "SARIMAX (calendar + lagged covariates)": sarimax_true.aic,
                    "SARIMAX conditional (actual future covariates)": sarimax_cond.aic},
            "exog_coefficients_true": {k: float(v) for k, v in sarimax_true.params.items() if k in ref_true.columns},
            "exog_coefficients_conditional": {k: float(v) for k, v in sarimax_cond.params.items() if k in ref_cond.columns},
            **diag}
    return forecasts, info, {"grid": grid, "seasonal": seasonal_table, "model": sarima, "diagnostics_figure": diag_fig}
