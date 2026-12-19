"""Readers for the three raw data sources. Each returns an hourly, UTC-indexed frame.

Conventions (verified, see validation report):
* Index = start of the hourly interval, timezone-aware UTC.
* Energy columns are kWh delivered during [t, t + 1 h).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from aem.config import PROJECT_ROOT

RAW = PROJECT_ROOT / "data" / "raw"
OPSD_FILE = RAW / "opsd_household_data" / "household_data_60min_singleindex.csv"
EMBER_FILE = RAW / "ember_wholesale_prices" / "Germany.csv"
SMARD_FILE = RAW / "smard_generation" / "smard_actual_generation_DE_15min_2015-12_to_2018-02.csv"

HOUSEHOLD = "DE_KN_residential4"
METER_COLS = {"pv": f"{HOUSEHOLD}_pv", "grid_import": f"{HOUSEHOLD}_grid_import",
              "grid_export": f"{HOUSEHOLD}_grid_export"}

SMARD_RENAME = {
    "Biomass": "biomass", "Hydropower": "hydro", "Wind offshore": "wind_offshore",
    "Wind onshore": "wind_onshore", "Photovoltaics": "solar", "Other renewable": "other_renewable",
    "Nuclear": "nuclear", "Lignite": "lignite", "Hard coal": "hard_coal", "Fossil gas": "fossil_gas",
    "Hydro pumped storage": "pumped_storage", "Other conventional": "other_conventional",
}


def load_household(path: Path = OPSD_FILE, household: str = HOUSEHOLD) -> pd.DataFrame:
    """OPSD/CoSSMic household: hourly PV, grid import and grid export energy (kWh).

    ``household`` selects any CoSSMic residence with pv/grid_import/grid_export
    cumulative meters (residential3, residential4, residential6); the default
    preserves the original Phase 1 dataset exactly.

    The source columns are cumulative meter readings (kWh). In the 60-min file the value
    at ``utc_timestamp`` t is the last reading inside [t, t+1h) (OPSD processing notebook:
    ``resample('60min').last()``), so ``reading(t) - reading(t-1h)`` is the energy of the
    interval starting at t. This was confirmed against solar geometry (validation report).

    Returns columns: pv_kwh, grid_import_kwh, grid_export_kwh, and boolean
    ``<name>_interpolated`` flags taken from OPSD's ``interpolated`` marker column.
    """
    meter_cols = {"pv": f"{household}_pv", "grid_import": f"{household}_grid_import",
                  "grid_export": f"{household}_grid_export"}
    cols = ["utc_timestamp", "interpolated", *meter_cols.values()]
    df = pd.read_csv(path, usecols=cols, low_memory=False)
    df.index = pd.to_datetime(df.pop("utc_timestamp"), utc=True)
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("OPSD index not strictly increasing")
    # OPSD lists the names of interpolated columns, separated by " | ".
    flag_sets = df.pop("interpolated").fillna("").map(lambda s: {x.strip() for x in s.split("|") if x.strip()})
    out = pd.DataFrame(index=df.index)
    for name, col in meter_cols.items():
        cumulative = df[col]
        energy = cumulative.diff()
        if (energy < -1e-9).any():
            raise ValueError(f"cumulative meter {col} decreases")
        out[f"{name}_kwh"] = energy
        out[f"{name}_interpolated"] = flag_sets.map(lambda xs, c=col: c in xs).astype(bool)
    # an interval's energy is interpolated if either bounding reading was interpolated
    for name in meter_cols:
        f = out[f"{name}_interpolated"]
        out[f"{name}_interpolated"] = f | f.shift(1, fill_value=False)
    out.index.name = "timestamp_utc"
    return out


def load_ember_prices(path: Path = EMBER_FILE) -> pd.Series:
    """Ember hourly day-ahead price for Germany (EUR/MWh), UTC hour-start index."""
    df = pd.read_csv(path)
    if set(df["Country"]) != {"Germany"}:
        raise ValueError("unexpected country in Ember file")
    idx = pd.to_datetime(df["Datetime (UTC)"]).dt.tz_localize("UTC")
    s = pd.Series(df["Price (EUR/MWhe)"].to_numpy(dtype=float), index=idx, name="spot_price_eur_per_mwh")
    if s.index.has_duplicates or not s.index.is_monotonic_increasing:
        raise ValueError("Ember index not strictly increasing")
    s.index.name = "timestamp_utc"
    return s


def load_smard_generation(path: Path = SMARD_FILE) -> tuple[pd.DataFrame, pd.Series]:
    """SMARD 15-min net public generation by source (MWh per quarter hour) -> hourly MWh (UTC).

    SMARD's English export labels intervals in German local wall-clock time. On the
    autumn DST change the repeated 02:00-03:00 hour appears only once in the export; it is
    assigned to the first (CEST) occurrence and the missing second hour is filled by linear
    interpolation per source. Returns (hourly_generation_MWh, filled_flag).
    """
    df = pd.read_csv(path, sep=";", thousands=",", na_values=["-"])
    start = pd.to_datetime(df.pop("Start date"), format="%b %d, %Y %I:%M %p")
    df.pop("End date")
    df.columns = [SMARD_RENAME[c.split(" [")[0]] for c in df.columns]
    if df.isna().any().any():
        raise ValueError("SMARD subset contains missing values")
    local = pd.DatetimeIndex(start).tz_localize("Europe/Berlin", ambiguous=np.ones(len(start), dtype=bool),
                                                 nonexistent="raise")
    df.index = local.tz_convert("UTC")
    df = df.sort_index()
    if df.index.has_duplicates:
        raise ValueError("duplicate SMARD timestamps after localisation")
    full_q = pd.date_range(df.index.min(), df.index.max(), freq="15min", tz="UTC")
    df = df.reindex(full_q)
    filled = df.isna().any(axis=1)
    df = df.interpolate(method="time", limit=8)
    hourly = df.resample("1h").sum(min_count=4)
    filled_h = filled.resample("1h").max().astype(bool)
    hourly.index.name = "timestamp_utc"
    return hourly, filled_h.rename("ci_filled")
