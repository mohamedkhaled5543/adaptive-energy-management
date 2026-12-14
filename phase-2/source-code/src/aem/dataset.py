"""Access to the processed hourly dataset and the day index (cached, read-only)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from aem.config import DAY_INDEX, PROCESSED_DATASET

TZ = "Europe/Berlin"
EXOGENOUS_COLUMNS = ["pv_kwh", "load_kwh", "spot_price_eur_per_mwh", "carbon_intensity_kg_per_kwh"]


@lru_cache(maxsize=4)
def load_hourly(path: str | Path = PROCESSED_DATASET) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} missing - run `python scripts/build_dataset.py` first")
    df = pd.read_csv(path, index_col="timestamp_utc")
    df.index = pd.to_datetime(df.index, utc=True)
    return df


@lru_cache(maxsize=4)
def load_day_index(path: str | Path = DAY_INDEX) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"local_date": str})


def day_bounds_utc(local_date: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """UTC [start, end) of a local calendar day (23, 24 or 25 hours)."""
    start = pd.Timestamp(local_date, tz=TZ)
    end = start + pd.DateOffset(days=1)
    return start.tz_convert("UTC"), end.tz_convert("UTC")


def window(start_utc: pd.Timestamp, n_hours: int, df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = load_hourly() if df is None else df
    start_utc = pd.Timestamp(start_utc)
    start_utc = start_utc.tz_localize("UTC") if start_utc.tz is None else start_utc.tz_convert("UTC")
    idx = pd.date_range(start_utc, periods=n_hours, freq="1h")
    missing = idx.difference(df.index)
    if len(missing):
        raise ValueError(f"window outside study period: {missing[:3].tolist()} ...")
    return df.loc[idx]
