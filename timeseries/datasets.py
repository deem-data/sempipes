"""Loaders for the three time-series benchmark tasks of Group E (Project 4).

Every loader returns a ``TSTask``: one pandas DataFrame in *long format* (one row per entity and
time step, sorted by entity then time), the name of the target column, and a boolean mask that
marks the test rows. Splits are always temporal or by entity, never random, so that no information
from the future (or from a test patient) can leak into training.

Downloads are cached as parquet files in ``timeseries/data_cache/`` (git-ignored).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).parent / "data_cache"


@dataclass
class TSTask:
    name: str
    df: pd.DataFrame  # long format: id column, time column, raw signal columns, target column
    id_col: str
    time_col: str
    target_col: str
    task_type: str  # "regression" or "classification"
    test_mask: pd.Series  # True for rows in the test split
    description: str  # short dataset description, passed to SemPipes
    target_description: str

    @property
    def feature_cols(self) -> list[str]:
        return [c for c in self.df.columns if c != self.target_col]

    def train_test(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return self.df[~self.test_mask].reset_index(drop=True), self.df[self.test_mask].reset_index(drop=True)


def _cached(name: str, build) -> pd.DataFrame:
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    df = build()
    df.to_parquet(path, index=False)
    return df


# --------------------------------------------------------------------------------------------------
# Weather (Open-Meteo archive API, no key needed)
# --------------------------------------------------------------------------------------------------

CITIES = {
    "Berlin": (52.52, 13.41),
    "Hamburg": (53.55, 9.99),
    "Munich": (48.14, 11.58),
    "Madrid": (40.42, -3.70),
    "Oslo": (59.91, 10.75),
}
WEATHER_VARS = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
    "pressure_msl_mean",
    "relative_humidity_2m_mean",
    "cloud_cover_mean",
]


def _get_json_with_retry(url: str, attempts: int = 6) -> dict:
    """The free Open-Meteo API rate-limits large requests (HTTP 429), so back off and retry."""
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as err:
            if err.code != 429 or attempt == attempts - 1:
                raise
            wait = 20 * (attempt + 1)
            print(f"Open-Meteo rate limit hit, retrying in {wait}s ...")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def _download_weather(start: str, end: str) -> pd.DataFrame:
    frames = []
    for city, (lat, lon) in CITIES.items():
        query = urllib.parse.urlencode(
            {
                "latitude": lat,
                "longitude": lon,
                "start_date": start,
                "end_date": end,
                "daily": ",".join(WEATHER_VARS),
                "timezone": "UTC",
            }
        )
        daily = _get_json_with_retry(f"https://archive-api.open-meteo.com/v1/archive?{query}")["daily"]
        frame = pd.DataFrame(daily).rename(columns={"time": "date"})
        frame.insert(0, "city", city)
        frames.append(frame)
        time.sleep(5)  # stay below the free-tier rate limit
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_weather(start: str = "2016-01-01", end: str = "2024-12-31", test_from: str = "2023-01-01") -> TSTask:
    """Regression: predict tomorrow's mean temperature per city from today's daily weather."""
    df = _cached(f"weather_{start}_{end}", lambda: _download_weather(start, end))
    df = df.sort_values(["city", "date"]).reset_index(drop=True)
    df["temp_mean_next_day"] = df.groupby("city")["temperature_2m_mean"].shift(-1)
    df = df.dropna(subset=["temp_mean_next_day"]).reset_index(drop=True)
    return TSTask(
        name="weather",
        df=df,
        id_col="city",
        time_col="date",
        target_col="temp_mean_next_day",
        task_type="regression",
        test_mask=df["date"] >= pd.Timestamp(test_from),
        description=(
            "Daily weather observations (Open-Meteo reanalysis) for five European cities, one row per city and day, "
            "sorted by city and date."
        ),
        target_description="mean 2m air temperature (deg C) in the same city on the following day",
    )


# --------------------------------------------------------------------------------------------------
# ECG (MIT-BIH Arrhythmia Database via PhysioNet)
# --------------------------------------------------------------------------------------------------

# Standard inter-patient split (de Chazal et al., 2004); paced records 102, 104, 107, 217 are excluded.
DS1_TRAIN = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2_TEST = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]
NORMAL_BEATS = {"N", "L", "R", "e", "j"}
ABNORMAL_BEATS = {"A", "a", "J", "S", "V", "E", "F"}
FS = 360  # Hz
WINDOW_BEFORE, WINDOW_AFTER, DOWNSAMPLE = 90, 162, 7  # 0.25 s before / 0.45 s after the R peak -> 36 samples


def _download_ecg(minutes: int) -> pd.DataFrame:
    import wfdb  # pylint: disable=import-outside-toplevel

    sampto = minutes * 60 * FS
    rows = []
    for record_id in DS1_TRAIN + DS2_TEST:
        record = wfdb.rdrecord(str(record_id), pn_dir="mitdb", sampto=sampto, channels=[0])
        ann = wfdb.rdann(str(record_id), "atr", pn_dir="mitdb", sampto=sampto)
        signal = record.p_signal[:, 0]
        for sample, symbol in zip(ann.sample, ann.symbol):
            if symbol not in NORMAL_BEATS | ABNORMAL_BEATS:
                continue
            lo, hi = sample - WINDOW_BEFORE, sample + WINDOW_AFTER
            if lo < 0 or hi > len(signal):
                continue
            window = signal[lo:hi:DOWNSAMPLE]
            row = {"record": f"r{record_id}", "r_peak_time_s": sample / FS, "symbol": symbol}
            row.update({f"w{i:02d}": float(v) for i, v in enumerate(window)})
            rows.append(row)
    return pd.DataFrame(rows)


def load_ecg(minutes: int = 10) -> TSTask:
    """Classification: is a heartbeat abnormal? Train on DS1 patients, test on unseen DS2 patients.

    One row per heartbeat with the R-peak time and a downsampled 0.7 s waveform window (w00..w35, mV).
    Classic RR-interval features are *not* precomputed, so a time-aware operator has to derive them.
    """
    df = _cached(f"ecg_mitdb_{minutes}min", lambda: _download_ecg(minutes))
    df = df.sort_values(["record", "r_peak_time_s"]).reset_index(drop=True)
    df["is_abnormal"] = (~df["symbol"].isin(NORMAL_BEATS)).astype(int)
    df = df.drop(columns=["symbol"])
    test_records = {f"r{r}" for r in DS2_TEST}
    return TSTask(
        name="ecg",
        df=df,
        id_col="record",
        time_col="r_peak_time_s",
        target_col="is_abnormal",
        task_type="classification",
        test_mask=df["record"].isin(test_records),
        description=(
            "Heartbeats from the MIT-BIH Arrhythmia ECG database (lead MLII, 360 Hz). One row per beat, sorted by "
            "patient record and time. r_peak_time_s is the time of the R peak within the recording; w00..w35 are the "
            "ECG voltage (mV) sampled every 7 samples from 0.25 s before to 0.45 s after the R peak."
        ),
        target_description="1 if the beat is an arrhythmic (supraventricular, ventricular or fusion) beat, 0 if normal",
    )


# --------------------------------------------------------------------------------------------------
# Stocks (S&P 500 constituents via Yahoo Finance)
# --------------------------------------------------------------------------------------------------

TICKERS = ["AAPL", "MSFT", "AMZN", "GOOGL", "JPM", "XOM", "JNJ", "PG", "NVDA", "WMT"]


def _download_stocks(start: str, end: str) -> pd.DataFrame:
    import yfinance as yf  # pylint: disable=import-outside-toplevel

    raw = yf.download(TICKERS, start=start, end=end, progress=False, auto_adjust=True)
    df = raw.stack(level="Ticker", future_stack=True).reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    return df[["ticker", "date", "open", "high", "low", "close", "volume"]].dropna()


def load_stocks(start: str = "2015-01-01", end: str = "2025-01-01", test_from: str = "2023-01-01") -> TSTask:
    """Classification: will the stock close higher tomorrow than today?"""
    df = _cached(f"stocks_{start}_{end}", lambda: _download_stocks(start, end))
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    next_close = df.groupby("ticker")["close"].shift(-1)
    df["up_next_day"] = (next_close > df["close"]).astype(int)
    df = df[next_close.notna()].reset_index(drop=True)
    return TSTask(
        name="stocks",
        df=df,
        id_col="ticker",
        time_col="date",
        target_col="up_next_day",
        task_type="classification",
        test_mask=df["date"] >= pd.Timestamp(test_from),
        description=(
            "Daily split-adjusted OHLCV prices of ten large S&P 500 stocks, one row per ticker and trading day, "
            "sorted by ticker and date."
        ),
        target_description="1 if the stock's close on the next trading day is higher than today's close",
    )


LOADERS = {"weather": load_weather, "ecg": load_ecg, "stocks": load_stocks}


if __name__ == "__main__":
    for task_name, loader in LOADERS.items():
        task = loader()
        train, test = task.train_test()
        target_stats = task.df[task.target_col].describe()[["mean", "std"]].round(3).to_dict()
        print(f"{task_name:8s} rows={len(task.df):6d} train={len(train):6d} test={len(test):6d} "
              f"cols={task.df.shape[1]} target={task.target_col} {target_stats}")
        print("   NaN cells:", int(task.df.isna().sum().sum()), "| test entities:", task.df.loc[task.test_mask, task.id_col].nunique())
