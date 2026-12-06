"""Part 1: download, parse, clean and resample the UCI household power data."""
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import config


def download_data(url: str = config.DATA_URL, data_dir: Path = config.DATA_DIR) -> Path:
    """Download and unzip the UCI dataset once. Returns the path of the text file."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    txt_path = data_dir / config.RAW_FILE_NAME
    if txt_path.exists():
        print(f"Using cached data: {txt_path}")
        return txt_path
    print(f"Downloading {url} ...")
    with urllib.request.urlopen(url, timeout=120) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        zf.extract(config.RAW_FILE_NAME, data_dir)
    print(f"Saved {txt_path} ({txt_path.stat().st_size / 1e6:.0f} MB)")
    return txt_path


def load_raw(path: Path) -> pd.DataFrame:
    """Read the minute-level file.

    The file uses ';' as separator, '?' for missing readings, and separate day-first
    Date and Time columns, which are combined into one DatetimeIndex.
    """
    df = pd.read_csv(path, sep=";", na_values="?", low_memory=False)
    df.index = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    df.index.name = "datetime"
    df = df.drop(columns=["Date", "Time"]).astype(float).sort_index()
    return df[~df.index.duplicated(keep="first")]


def missing_summary(df: pd.DataFrame, column: str = config.TARGET) -> dict:
    """Describe the missing minutes: how many, what share, and the longest gap."""
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="min")
    is_missing = df[column].reindex(full_index).isna()
    run_id = (is_missing != is_missing.shift()).cumsum()
    runs = is_missing.groupby(run_id).agg(["first", "size"])
    gap_lengths = runs.loc[runs["first"], "size"]
    longest_start = None
    if len(gap_lengths):
        longest_run = gap_lengths.idxmax()
        longest_start = is_missing.index[(run_id == longest_run).to_numpy()][0]
    return {"start": str(df.index.min()), "end": str(df.index.max()),
            "minutes_expected": int(len(full_index)),
            "minutes_missing": int(is_missing.sum()),
            "share_missing_pct": round(100 * is_missing.mean(), 3),
            "number_of_gaps": int(len(gap_lengths)),
            "longest_gap_minutes": int(gap_lengths.max()) if len(gap_lengths) else 0,
            "longest_gap_hours": round(gap_lengths.max() / 60, 1) if len(gap_lengths) else 0.0,
            "longest_gap_start": str(longest_start)}


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Energy not covered by the three sub-meters, in watt-hours per minute.

    Defined in the UCI dataset description:
    global_active_power * 1000 / 60 - sub_metering_1 - sub_metering_2 - sub_metering_3.
    """
    df = df.copy()
    df["Sub_metering_other"] = df[config.TARGET] * 1000 / 60 - df[config.SUB_METERS].sum(axis=1, min_count=3)
    return df


def to_hourly(df: pd.DataFrame, min_minutes: int = config.MIN_MINUTES_PER_HOUR) -> pd.DataFrame:
    """Average the minutes in each hour. An hour with fewer than `min_minutes` valid
    readings is set to missing, so a mean of only a few minutes is never trusted."""
    resampled = df.resample("h")
    hourly = resampled.mean()
    counts = resampled.count()
    hourly = hourly.where(counts >= min_minutes)
    return hourly.asfreq("h")


def fill_gaps(hourly: pd.DataFrame, max_interp: int = config.MAX_INTERPOLATION_HOURS):
    """Fill missing hours and record which hours were filled.

    1. Short gaps (up to `max_interp` hours): linear interpolation in time.
    2. Longer gaps: the value from the same hour one week earlier (repeated if needed),
       which keeps the daily and weekly pattern instead of drawing a straight line
       through several days.
    Returns the filled frame and a boolean Series marking filled hours.
    """
    filled_mask = hourly[config.TARGET].isna()
    out = hourly.copy()
    # interpolate only inside gaps that are short enough
    gap_id = filled_mask.ne(filled_mask.shift()).cumsum()
    gap_len = filled_mask.groupby(gap_id).transform("sum")
    short = filled_mask & (gap_len <= max_interp)
    interpolated = out.interpolate(method="time", limit_area="inside")
    out.loc[short] = interpolated.loc[short]
    # same hour last week for the rest; repeat because a gap can be longer than a week
    for _ in range(10):
        still = out[config.TARGET].isna()
        if not still.any():
            break
        out.loc[still] = out.shift(config.SEASON_WEEK).loc[still]
    out = out.ffill().bfill()            # only touches the very first/last hours, if any
    return out, filled_mask


def load_hourly(data_path: Path = None) -> tuple:
    """Full Part 1 data step: download, parse, summarise, resample and fill.

    Returns (hourly DataFrame, filled-hour mask, missing-value summary dict).
    """
    path = Path(data_path) if data_path else download_data()
    raw = add_derived_columns(load_raw(path))
    summary = missing_summary(raw)
    hourly, filled = fill_gaps(to_hourly(raw))
    summary.update({"hours": int(len(hourly)), "hours_filled": int(filled.sum()),
                    "share_hours_filled_pct": round(100 * filled.mean(), 3)})
    return hourly, filled, summary


def last_complete_days(index: pd.DatetimeIndex, n_days: int = config.TEST_DAYS) -> pd.DatetimeIndex:
    """Midnight timestamps of the last `n_days` complete days in the index.

    These are the forecast origins: at each one, every model forecasts the next 24 hours
    using only data up to the hour before midnight.
    """
    midnights = index[(index.hour == 0)]
    complete = [m for m in midnights if m + pd.Timedelta(hours=config.HORIZON - 1) <= index.max()]
    return pd.DatetimeIndex(complete[-n_days:])
