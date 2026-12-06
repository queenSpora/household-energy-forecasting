"""Central settings for the household electricity forecasting pipeline.

Every module imports its constants from here, so a design choice (for example the
forecast horizon or the length of the test period) is changed in one place only.
"""
from pathlib import Path

# ----------------------------------------------------------------------------- data
DATA_URL = ("https://archive.ics.uci.edu/static/public/235/"
            "individual+household+electric+power+consumption.zip")
RAW_FILE_NAME = "household_power_consumption.txt"

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"            # downloaded data (not committed to GitHub)
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
FORECAST_DIR = OUTPUT_DIR / "forecasts"
METRICS_DIR = OUTPUT_DIR / "metrics"
TABLE_DIR = METRICS_DIR                              # all result tables (metrics, grid search, ablation)

TARGET = "Global_active_power"                       # household active power, kW
COVARIATES = ["Global_reactive_power", "Voltage", "Global_intensity"]
SUB_METERS = ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]

# Resampling: an hour is kept only if at least this many of its 60 minutes were recorded
MIN_MINUTES_PER_HOUR = 30
# Gaps of up to this many hours are filled by linear interpolation; longer gaps by the
# value from the same hour one week earlier (keeps the daily and weekly shape)
MAX_INTERPOLATION_HOURS = 3

# ----------------------------------------------------------------------- forecasting
HORIZON = 24                  # forecast 24 hours ahead (brief, Part 3)
TEST_DAYS = 14                # last 14 days are the test period (assignment brief, Part 6)
SEASON_DAY = 24               # daily season in hourly data
SEASON_WEEK = 168             # weekly season in hourly data
INTERVAL_ALPHA = 0.05         # 95% prediction intervals

# --------------------------------------------------------------------------- SARIMA
SARIMA_TRAIN_DAYS = 56        # fit SARIMA on the 8 weeks before the test period
SARIMA_P = range(0, 7)        # brief, Part 4: p = 0..6
SARIMA_D = range(0, 3)        #                d = 0..2
SARIMA_Q = range(0, 7)        #                q = 0..6
SARIMA_SEASONAL = (0, 1, 1, SEASON_DAY)   # seasonal part used during the (p, d, q) search
SARIMA_SEASONAL_CANDIDATES = [(P, 1, Q, SEASON_DAY) for P in (0, 1) for Q in (0, 1)]
SARIMA_MAXITER = 50

# ------------------------------------------------------------------ machine learning
RANDOM_STATE = 42
ML_VALIDATION_DAYS = 28       # last 4 weeks of training data used for early stopping / tuning

# ----------------------------------------------------------------- foundation model
CHRONOS_MODEL = "amazon/chronos-bolt-small"
CHRONOS_CONTEXT_HOURS = 1024  # hours of history given to the model at each forecast origin
CHRONOS_QUANTILES = (0.1, 0.5, 0.9)


def ensure_output_dirs():
    """Create the output folders if they do not exist yet."""
    for folder in (DATA_DIR, FIGURE_DIR, FORECAST_DIR, METRICS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
