"""Solar PV generation model.

The household's own measured AC PV output (OPSD/CoSSMic residential4) is the generation
model: it already embeds irradiance, temperature, orientation, shading, inverter losses
and clipping of the real installation. A scale factor allows sizing studies.

    P_pv(t) = scale * E_pv_measured(t)        [kWh per hour]

Curtailment (voluntary by the controller, or forced by export limits) is applied by the
simulator's dispatch, never here.
"""
from __future__ import annotations

import numpy as np


class PVModel:
    def __init__(self, measured_kwh: np.ndarray, scale: float = 1.0):
        if scale < 0:
            raise ValueError("pv scale must be >= 0")
        measured = np.asarray(measured_kwh, dtype=float)
        if np.isnan(measured).any() or (measured < 0).any():
            raise ValueError("PV series must be non-negative and complete")
        self.scale = float(scale)
        self._series = measured * self.scale

    def generation_kwh(self, t: int) -> float:
        return float(self._series[t])

    @property
    def series(self) -> np.ndarray:
        return self._series.copy()

    @staticmethod
    def estimate_peak_kw(measured_kwh: np.ndarray) -> float:
        """Robust estimate of the system's peak AC output (99.9th percentile of hourly energy)."""
        return float(np.nanpercentile(measured_kwh, 99.9))
