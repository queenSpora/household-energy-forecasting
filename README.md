# Household Power Consumption Forecasting

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/queenSpora/household-energy-forecasting/blob/main/Household_Energy_Forecasting.ipynb)

This repository contains a reproducible time-series forecasting pipeline for modelling and forecasting household electricity consumption.

The project uses the **UCI Individual Household Electric Power Consumption** dataset, which contains one-minute measurements of electric power consumption from a single household over almost four years.

It compares simple benchmark models, SARIMA/SARIMAX models, a feature-based machine-learning model (XGBoost) and a time-series foundation model (Chronos-Bolt).

## Project aim

The aim is to forecast short-term household electricity demand and evaluate whether more complex models improve on simple benchmark methods. The analysis answers these questions:

1. How well do simple benchmark models forecast household electricity demand?
2. Does a SARIMAX model improve on the benchmark forecasts?
3. Do additional measured variables and time-based features improve forecast accuracy?
4. Does a feature-based machine-learning model improve performance?
5. Does a time-series foundation model (Chronos-Bolt) provide additional benefit?
6. Which model would be most suitable for practical household energy forecasting?

## Dataset

[Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption), UCI Machine Learning Repository (Hébrail & Bérard, 2012). About 2 million one-minute measurements, December 2006 – November 2010. All timestamps are present but some measurements are missing (`?` in the raw file).

Original variables:

```text
Date, Time, Global_active_power, Global_reactive_power, Voltage, Global_intensity,
Sub_metering_1, Sub_metering_2, Sub_metering_3
```

Target variable: `Global_active_power`, the household global active power in kilowatts.

The data is downloaded automatically by the pipeline into `data/raw/` and is not committed to GitHub.

**Preparation** (`data.py`): the `Date` and `Time` columns are parsed into one timestamp; missing minutes are summarised; the minutes are averaged to **hourly** values (an hour needs at least 30 recorded minutes); remaining gaps are filled by linear interpolation for gaps of up to 3 hours and by the value from the same hour one week earlier for longer gaps. Filled hours are recorded and shown in the overview plot.

## Forecasting task

```text
Forecast household global active power over the next 24 hours.
```

```python
horizon = 24          # hourly data
test_days = 14        # the brief for this assignment sets the last 14 days as the test period
```

Every model forecasts 24 hours ahead from **midnight on each of the last 14 complete days** (14 forecast origins × 24 hours = 336 forecasts per model). At each origin a model may only use data from before midnight. Models are trained on data before the test period and are never refitted on test data. The test length is set in `config.py` (`TEST_DAYS`) and can be changed, for example to the 28 days suggested in the example README.

## Models

### 1. Benchmark models (`benchmarks.py`)

```text
Mean forecast
Naive forecast
Daily seasonal naive forecast   (same hour yesterday, lag 24)
Weekly seasonal naive forecast  (same hour last week, lag 168)
Drift forecast
```

### 2. SARIMA / SARIMAX (`sarima.py`)

* Fitted on the 8 weeks before the test period.
* **AIC grid search over all (p, d, q)** with p = 0–6, d = 0–2, q = 0–6 (147 models), with the seasonal part fixed at (0, 1, 1, 24); then the seasonal (P, D, Q, 24) candidates, including (1, 1, 1, 24), are compared for the best order.
* Residual diagnostics: residual plot, histogram, Q-Q plot, residual ACF and Ljung-Box test; 95% prediction intervals.
* Three versions:
  * target-only **SARIMA**;
  * **SARIMAX** with exogenous variables known at the forecast origin (weekend flag, and voltage and reactive power from 24 hours earlier): a true forecast;
  * **SARIMAX conditional**, using the realised `Global_reactive_power`, `Voltage` and `Global_intensity` at the forecast hour: a conditional forecast (see *Data leakage*).

### 3. Feature-based model (`ml_model.py`)

**XGBoost** (falls back to scikit-learn's `HistGradientBoostingRegressor` if XGBoost is not installed). One direct multi-horizon model predicts all 24 hours, with the horizon as a feature. Tree settings are tuned on the last 4 weeks of the training data. Feature groups are added one at a time (ablation), and the importance of each group is measured by group permutation.

### 4. Foundation model (`foundation.py`)

**Chronos-Bolt (small)** from Amazon, used **zero-shot** and **target-only**: at each origin it receives the last 1,024 hours of `Global_active_power` and returns quantile forecasts. It has no access to covariates and is not fine-tuned. The median is the point forecast and the 10–90% quantiles form an 80% interval.

## Feature sources

### Original measured variables

`Global_reactive_power`, `Voltage`, `Global_intensity`, `Sub_metering_1–3`, plus a derived variable for energy not covered by the sub-meters (`global_active_power × 1000/60 − sub_metering_1 − sub_metering_2 − sub_metering_3`, from the dataset description). Because these are measured at the same time as the target (`Global_intensity` is almost proportional to the target, and the sub-meters are components of it), they are used **only as past values**: the last observed hour and 24-hour means before the forecast origin.

### Time-based features (known in advance)

```text
h (horizon), hour, dayofweek, month, is_weekend, hour_sin, hour_cos, dow_sin, dow_cos, month_sin, month_cos
```

### Lag and rolling features

The last three observed hours, the same hour yesterday and last week, the mean, standard deviation and maximum of the last 24 hours, the 168-hour mean, and the same-hour mean over the last 7 days. For a target hour *t* at horizon *h*, every past feature is shifted by at least *h* hours, so it only uses data available at the origin. This is checked automatically (`features.check_no_leakage` and `test_features.py`).

## Repository structure

All files sit in the top folder, so the repository can be uploaded and run directly in Google Colab. Each module has one job, matching the structure suggested in the example README (`src/household_power/…`, `models/…`, `scripts/…`, `tests/…`):

```text
household-energy-forecasting/
│
├── README.md
├── requirements.txt
├── environment.yml
├── .gitignore
├── LICENSE
│
├── Household_Energy_Forecasting.ipynb   # notebook: walkthrough of every part, with all figures
├── run_pipeline.py                      # main entry point: runs every step in order
│
├── config.py          # all settings in one place
├── data.py            # download, parse, missing values, hourly resampling
├── eda.py             # plots, decomposition, ACF/PACF, ADF and KPSS tests
├── features.py        # leakage-free feature table
├── evaluation.py      # forecast set-up, metrics, comparison table
├── plots.py           # shared figure style and forecast plots
│
├── benchmarks.py      # model: mean, naive, seasonal naive, drift
├── sarima.py          # model: SARIMA / SARIMAX
├── ml_model.py        # model: feature-based XGBoost
├── foundation.py      # model: Chronos-Bolt
│
├── conftest.py               # test set-up
├── test_benchmarks.py        # tests
├── test_evaluation.py
├── test_features.py
├── test_pipeline_units.py
│
└── outputs/                  # created by the pipeline
    ├── figures/
    ├── forecasts/
    └── metrics/
```

## Installation

```bash
git clone https://github.com/queenSpora/household-energy-forecasting.git
cd household-energy-forecasting
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

or with conda: `conda env create -f environment.yml` and `conda activate household-power`.

**Google Colab:** click the badge at the top, choose Runtime → Change runtime type → **T4 GPU**, then Runtime → **Run all**. The first cell clones this repository and installs the requirements.

## Running the pipeline

```bash
python run_pipeline.py                 # full analysis, as in the report
python run_pipeline.py --quick         # quick code check (small SARIMA grid, 2 tuning trials)
python run_pipeline.py --skip-chronos  # without the foundation model
```

The pipeline:

1. downloads or loads the dataset;
2. parses the timestamp from the `Date` and `Time` columns;
3. handles missing values;
4. resamples the one-minute data to hourly averages;
5. runs the exploratory analysis and stationarity tests;
6. creates time, lag, rolling and measured-variable features;
7. splits the data into training and test periods;
8. fits the benchmark models;
9. fits the SARIMA/SARIMAX models;
10. fits the feature-based model;
11. runs the foundation model;
12. evaluates all forecasts and saves forecasts, metrics and plots.

The SARIMA grid search (147 seasonal models) is the slowest step. Its results are cached in `outputs/metrics/sarima_grid_search.csv`, so later runs skip it; delete that file to repeat the search.

Note for markers: the cached grid-search file is not included, so a full run repeats the SARIMA grid search, which takes about 1 hour on Colab. All results and figures are already shown in the saved notebook. For a fast check that the code runs end to end, use python run_pipeline.py --quick.

## Outputs

| File | Contents |
|---|---|
| `outputs/forecasts/all_forecasts.csv` | `timestamp`, `origin`, `h`, `actual` and one column per model: `mean`, `naive`, `seasonal_naive_daily`, `seasonal_naive_weekly`, `drift`, `sarima`, `sarimax`, `sarimax_conditional`, `feature_model`, `feature_model_conditional`, `foundation_model` |
| `outputs/forecasts/all_forecasts_long.csv` | the same forecasts in long format, with prediction intervals |
| `outputs/metrics/model_comparison.csv` | `model`, `MAE`, `RMSE`, `MAPE_%`, `MASE`, `Bias`, interval coverage, skill against the strongest benchmark |
| `outputs/metrics/*.csv` | stationarity tests, SARIMA grid search and seasonal selection, XGBoost tuning, feature ablation and group importance, MAE by horizon |
| `outputs/figures/*.png` | series overview, seasonal profiles, decomposition, ACF/PACF, SARIMA residual diagnostics, forecast comparisons, final-day forecast, metric comparison, error by hour, error distributions |
| `outputs/results_summary.json` | the numbers used to answer the six questions |

## Evaluation metrics

All models are evaluated on the same 336 test hours with **MAE, RMSE, MASE and Bias** (plus MAPE and prediction-interval coverage). MASE is scaled by the in-sample MAE of the daily seasonal naive method. Every model is compared against the **strongest benchmark** with a skill score: 1 − RMSE_model / RMSE_best benchmark.

## Data leakage

The following safeguards are in place:

* lag and rolling features use only values before the forecast origin;
* the train/test split is by time, and settings are tuned on validation weeks inside the training period, never on the test period;
* exogenous variables are standardised using training-period statistics only;
* future time-of-day and calendar variables are known in advance and are used freely;
* future measured electrical variables are **not** known in a real forecast. Models that use their realised test values are labelled **conditional forecasts** and reported separately from the true forecasts.

## Questions to answer

1. Which benchmark model is strongest, and what does this reveal about household electricity demand?
2. Does SARIMAX improve on the strongest benchmark?
3. Does the feature-based model improve when lag, rolling, time and measured electrical variables are added?
4. Does the foundation model outperform the simpler models?
5. Which covariates would genuinely be known at the forecast origin?
6. Which model would you recommend for practical household power forecasting, and why?

The answers are in the report; the numbers behind them are in `outputs/results_summary.json`.

## Tests

```bash
pytest
```

The tests check that forecast lengths match the test period, that MASE is zero for a perfect forecast, that lag features do not use future target values, and that the processed dataset has no missing target values.

## Good practice

Reusable code is in separate modules (one per task), the notebook is for explanation and results, and `run_pipeline.py` runs everything from the command line. Large raw data is not committed. The pipeline runs from a fresh clone. Random seeds are fixed (`RANDOM_STATE = 42`). Every advanced model is compared with the simple benchmarks, and the README and report state which covariates are known at the forecast origin.

## References

* Hébrail, G. and Bérard, A. (2012). *Individual Household Electric Power Consumption* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C58K54
* Hyndman, R.J. and Athanasopoulos, G. (2021). *Forecasting: Principles and Practice*, 3rd ed. OTexts. https://otexts.com/fpp3/
* Seabold, S. and Perktold, J. (2010). statsmodels: Econometric and statistical modeling with Python. *Proc. 9th Python in Science Conference*.
* Chen, T. and Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proc. KDD 2016*, 785–794.
* Ansari, A.F. et al. (2024). Chronos: Learning the language of time series. *Transactions on Machine Learning Research*.

## Licence

MIT – see `LICENSE`.
