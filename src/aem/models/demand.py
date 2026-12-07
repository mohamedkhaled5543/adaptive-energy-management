"""Electricity demand model.

Household consumption is reconstructed from the three measured meters of residential4
(energy balance at the house connection, no battery in the original household):

    L(t) = E_pv(t) + E_import(t) - E_export(t)            [kWh per hour]

It includes all behind-the-meter loads (heat pump, EV charging, appliances). Demand is
treated as inflexible: the controller must serve it; any energy that cannot be supplied
is recorded as unmet load. A scale factor allows sensitivity studies.
"""
from __future__ import annotations

import numpy as np


class DemandModel:
    def __init__(self, load_kwh: np.ndarray, scale: float = 1.0):
        if scale < 0:
            raise ValueError("demand scale must be >= 0")
        load = np.asarray(load_kwh, dtype=float)
        if np.isnan(load).any() or (load < 0).any():
            raise ValueError("load series must be non-negative and complete (use valid days only)")
        self.scale = float(scale)
        self._series = load * self.scale

    def demand_kwh(self, t: int) -> float:
        return float(self._series[t])

    @property
    def series(self) -> np.ndarray:
        return self._series.copy()

    @staticmethod
    def derive_from_meters(pv_kwh: np.ndarray, import_kwh: np.ndarray, export_kwh: np.ndarray) -> np.ndarray:
        return np.asarray(pv_kwh) + np.asarray(import_kwh) - np.asarray(export_kwh)
