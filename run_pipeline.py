"""The full analysis, from raw data to forecasts, metrics and figures.

    python run_pipeline.py                 # full run (as in the report)
    python run_pipeline.py --quick         # small SARIMA grid and 2 tuning trials, to check the code
    python run_pipeline.py --skip-chronos  # skip the foundation model

Outputs: outputs/forecasts/all_forecasts.csv, outputs/metrics/*.csv, outputs/figures/*.png
and outputs/results_summary.json.
"""
import argparse
import json
import time

import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # run from any folder

import benchmarks, config, data, eda, evaluation, features, ml_model, plots, sarima  # noqa: E402

BENCHMARK_MODELS = list(benchmarks.BENCHMARKS)
TRUE_FORECAST_MODELS = BENCHMARK_MODELS + ["SARIMA", "SARIMAX (calendar + lagged covariates)", "XGBoost", "Chronos-Bolt"]
CONDITIONAL_MODELS = ["SARIMAX conditional (actual future covariates)", "XGBoost conditional (actual future covariates)"]


def section(title: str):
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


def main(args):
    config.ensure_output_dirs()
    timings = {}
    T = config.TABLE_DIR

    # ---------------------------------------------------------------- Part 1: data and EDA
    section("Part 1: data preparation and exploratory analysis")
    hourly, filled, missing = data.load_hourly(args.data_path)
    print(json.dumps(missing, indent=2))
    y = hourly[config.TARGET]
    eda.plot_overview(hourly, filled)
    eda.plot_seasonal_profiles(hourly)
    _, strength = eda.decompose(hourly)
    eda.plot_acf_pacf(y.iloc[-24 * 70:], "hourly demand (last 10 weeks)", "04_acf_pacf_raw")
    eda.plot_acf_pacf(y.iloc[-24 * 70:].diff(24).diff(), "after d=1 and D=1 (s=24)", "05_acf_pacf_differenced")
    tests = pd.concat([pd.DataFrame([eda.stationarity_tests(y, "raw, full series")]),
                       eda.differencing_table(hourly)], ignore_index=True)
    tests.to_csv(T / "stationarity_tests.csv", index=False)
    print(tests.to_string(index=False))
    print("Strength of seasonality:", strength)

    # ---------------------------------------------------------------- Part 2: problem definition
    section("Part 2: forecasting problem")
    origins = data.last_complete_days(hourly.index)
    train_all = y.loc[:origins[0] - pd.Timedelta(hours=1)]
    scale = evaluation.mase_scale(train_all)
    problem = {"target": f"{config.TARGET} (hourly mean, kW)", "horizon_hours": config.HORIZON,
               "test_period": f"{origins[0]} to {origins[-1] + pd.Timedelta(hours=23)}",
               "forecast_origins": len(origins), "forecasts_per_model": len(origins) * config.HORIZON,
               "training_data": f"{train_all.index[0]} to {train_all.index[-1]} ({len(train_all):,} hours)",
               "mase_scale_daily_seasonal_naive_kW": round(scale, 4),
               "metrics": ["MAE", "RMSE", "MAPE", "MASE", "bias", "interval coverage"]}
    print(json.dumps(problem, indent=2))

    # ---------------------------------------------------------------- Part 3: benchmarks
    section("Part 3: benchmark models")
    start = time.time()
    all_forecasts = [benchmarks.run_benchmarks(y, origins)]
    timings["benchmarks"] = time.time() - start

    # ---------------------------------------------------------------- Part 4: SARIMA(X)
    section("Part 4: SARIMA / SARIMAX")
    start = time.time()
    sarima_fc, sarima_info, sarima_extra = sarima.run_sarima_family(
        hourly, origins, grid_cache=None if args.quick else T / "sarima_grid_search.csv", quick=args.quick)
    timings["SARIMA (grid search + fits)"] = time.time() - start
    sarima_extra["grid"].to_csv(T / "sarima_grid_search.csv", index=False)
    sarima_extra["seasonal"].to_csv(T / "sarima_seasonal_selection.csv", index=False)
    all_forecasts.append(sarima_fc)

    # ---------------------------------------------------------------- Parts 5-6: features and ML
    section("Parts 5-6: feature engineering and XGBoost")
    start = time.time()
    table = features.build_feature_table(hourly)
    leakage_ok = features.check_no_leakage(table, hourly)
    print(f"Feature table: {len(table):,} rows | leakage spot-check passed: {leakage_ok}")
    ml_fc, ablation, tuning, importance, ml_info = ml_model.run_ml(table, origins, scale, n_trials=2 if args.quick else 8)
    timings["XGBoost (features + tuning + ablation)"] = time.time() - start
    ablation.to_csv(T / "xgboost_feature_ablation.csv", index=False)
    tuning.to_csv(T / "xgboost_tuning.csv", index=False)
    importance.to_csv(T / "xgboost_group_importance.csv", index=False)
    all_forecasts.append(ml_fc)

    # ---------------------------------------------------------------- Part 7: foundation model
    section("Part 7: Chronos-Bolt foundation model")
    chronos_status = "skipped (--skip-chronos)"
    if not args.skip_chronos:
        try:
            import foundation
            start = time.time()
            all_forecasts.append(foundation.chronos_forecasts(y, origins))
            timings["Chronos-Bolt (load + 14 forecasts)"] = time.time() - start
            chronos_status = "ok"
        except Exception as exc:          # keep the rest of the pipeline running
            chronos_status = f"failed: {type(exc).__name__}: {exc}"
            print(f"Chronos step did not run: {chronos_status}")

    # ---------------------------------------------------------------- Part 8: evaluation
    section("Part 8: evaluation")
    forecasts = pd.concat(all_forecasts, ignore_index=True)
    evaluation.to_wide(forecasts).to_csv(config.FORECAST_DIR / "all_forecasts.csv", index=False)
    forecasts.to_csv(config.FORECAST_DIR / "all_forecasts_long.csv", index=False)   # with prediction intervals
    results = evaluation.evaluate(forecasts, scale, BENCHMARK_MODELS)
    best_benchmark = results.attrs["best_benchmark"]
    results = results.sort_values("RMSE").reset_index(drop=True)
    results.to_csv(T / "model_comparison.csv", index=False)
    print(results.to_string(index=False))
    evaluation.error_by_horizon(forecasts).to_csv(T / "mae_by_horizon.csv")

    present = set(forecasts["model"])
    true_models = [m for m in TRUE_FORECAST_MODELS if m in present]
    advanced = [m for m in ["SARIMA", "SARIMAX (calendar + lagged covariates)", "XGBoost", "Chronos-Bolt"] if m in present]
    plots.plot_forecasts(y, forecasts, BENCHMARK_MODELS, "Benchmark forecasts over the 14-day test period", "07_benchmark_forecasts")
    plots.plot_forecasts(y, forecasts, ["SARIMA"], "SARIMA forecasts with 95% prediction intervals", "08_sarima_forecasts",
                         show_interval_for="SARIMA")
    plots.plot_forecasts(y, forecasts, [best_benchmark] + [m for m in advanced if m != "SARIMA"],
                         "Advanced models vs the strongest benchmark", "09_advanced_forecasts")
    plots.plot_forecast_panels(y, forecasts, true_models, "10_all_model_forecasts")
    plots.plot_last_day(y, forecasts, [best_benchmark] + advanced, "11_final_day_forecast")
    plots.plot_metric_bars(results, "12_model_comparison_metrics", reference_model=best_benchmark)
    plots.plot_error_by_hour(forecasts, [best_benchmark] + advanced, "13_error_by_hour")
    plots.plot_error_distributions(forecasts, [best_benchmark] + advanced, "14_error_distributions")

    # ---------------------------------------------------------------- Part 9: numbers for the questions
    section("Part 9: summary for the report questions")
    rmse = results.set_index("model")["RMSE"]
    summary = {
        "data": missing, "problem": problem, "seasonality_strength": strength,
        "stationarity": tests.to_dict("records"),
        "Q1_benchmark_rmse": {m: float(rmse[m]) for m in BENCHMARK_MODELS}, "Q1_best_benchmark": best_benchmark,
        "Q2_sarima": {k: (list(v) if isinstance(v, tuple) else v) for k, v in sarima_info.items()},
        "Q3_feature_ablation": ablation.to_dict("records"), "Q3_group_importance": importance.to_dict("records"),
        "Q3_ml_settings": ml_info, "Q3_leakage_check_passed": bool(leakage_ok),
        "Q4_chronos_status": chronos_status,
        "Q5_true_vs_conditional_rmse": {m: float(rmse[m]) for m in CONDITIONAL_MODELS + ["SARIMAX (calendar + lagged covariates)", "XGBoost"] if m in rmse},
        "Q6_runtime_seconds": {k: round(v, 1) for k, v in timings.items()},
        "model_comparison": results.to_dict("records"),
    }
    with open(config.OUTPUT_DIR / "results_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Strongest benchmark: {best_benchmark}")
    print("Run times (s):", summary["Q6_runtime_seconds"])
    print(f"\nDone. Figures in {config.FIGURE_DIR}, forecasts in {config.FORECAST_DIR}, metrics in {config.METRICS_DIR}.")
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Household electricity demand forecasting pipeline")
    parser.add_argument("--data-path", default=None, help="path to household_power_consumption.txt (downloaded if omitted)")
    parser.add_argument("--quick", action="store_true", help="small SARIMA grid and 2 tuning trials (code check only)")
    parser.add_argument("--skip-chronos", action="store_true", help="skip the foundation model")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
