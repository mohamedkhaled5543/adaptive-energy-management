"""Solar position (NOAA General Solar Position Calculations, Spencer 1971 series).

Used only for *validation*: checking that measured PV energy is time-aligned with the sun
(no time-zone / interval-labelling error). Accuracy of a few minutes is sufficient here.
Reference: NOAA Global Monitoring Division, "General Solar Position Calculations".
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _fractional_year(ts_utc: pd.DatetimeIndex) -> np.ndarray:
    doy = ts_utc.day_of_year.to_numpy()
    hour = ts_utc.hour.to_numpy() + ts_utc.minute.to_numpy() / 60 + ts_utc.second.to_numpy() / 3600
    days_in_year = np.where(ts_utc.is_leap_year, 366, 365)
    return 2 * np.pi / days_in_year * (doy - 1 + (hour - 12) / 24)


def equation_of_time_min(ts_utc: pd.DatetimeIndex) -> np.ndarray:
    g = _fractional_year(ts_utc)
    return 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                     - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))


def declination_rad(ts_utc: pd.DatetimeIndex) -> np.ndarray:
    g = _fractional_year(ts_utc)
    return (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))


def solar_elevation_deg(ts_utc: pd.DatetimeIndex, lat_deg: float, lon_deg: float) -> np.ndarray:
    """Solar elevation angle (degrees) at the given UTC instants."""
    ts_utc = pd.DatetimeIndex(ts_utc)
    if ts_utc.tz is None:
        raise ValueError("timestamps must be timezone-aware (UTC)")
    ts_utc = ts_utc.tz_convert("UTC")
    eot = equation_of_time_min(ts_utc)
    decl = declination_rad(ts_utc)
    minutes = ts_utc.hour.to_numpy() * 60 + ts_utc.minute.to_numpy() + ts_utc.second.to_numpy() / 60
    true_solar_time = minutes + eot + 4 * lon_deg
    hour_angle = np.deg2rad(true_solar_time / 4 - 180)
    lat = np.deg2rad(lat_deg)
    cos_zen = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(hour_angle)
    return 90 - np.rad2deg(np.arccos(np.clip(cos_zen, -1, 1)))


def solar_noon_utc_hours(dates: pd.DatetimeIndex, lon_deg: float) -> np.ndarray:
    """Solar noon in fractional UTC hours for each (UTC midnight) date."""
    noon_guess = pd.DatetimeIndex(dates).tz_convert("UTC").normalize() + pd.Timedelta(hours=12)
    return 12 - lon_deg / 15 - equation_of_time_min(noon_guess) / 60
