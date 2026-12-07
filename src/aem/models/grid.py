"""Grid connection model: price signals, carbon intensity, connection limits, outages.

The grid is an infinite bus within the connection limits. Import is billed at the retail
price, export is remunerated at the export price, and imported energy carries the hourly
grid carbon intensity. During an outage, import and export are both zero.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aem.config import GridParams, TariffParams
from aem.data.tariff import export_price_eur_per_kwh, import_price_eur_per_kwh


@dataclass(frozen=True)
class GridSignals:
    import_price_eur_per_kwh: float
    export_price_eur_per_kwh: float
    carbon_intensity_kg_per_kwh: float
    available: bool


class GridModel:
    def __init__(self, params: GridParams, tariff: TariffParams, spot_eur_per_mwh: np.ndarray,
                 carbon_intensity_kg_per_kwh: np.ndarray, availability: np.ndarray | None = None):
        self.p = params
        self.tariff = tariff
        spot = np.asarray(spot_eur_per_mwh, dtype=float)
        ci = np.asarray(carbon_intensity_kg_per_kwh, dtype=float)
        if spot.shape != ci.shape or np.isnan(spot).any() or np.isnan(ci).any() or (ci < 0).any():
            raise ValueError("price / carbon-intensity series must be complete, same length, CI >= 0")
        self.spot = spot
        self.import_price = import_price_eur_per_kwh(spot, tariff)
        self.export_price = export_price_eur_per_kwh(spot, tariff)
        self.ci = ci
        self.available = np.ones_like(spot, dtype=bool) if availability is None else np.asarray(availability, bool)
        if self.available.shape != spot.shape:
            raise ValueError("availability mask has wrong length")

    def signals(self, t: int) -> GridSignals:
        return GridSignals(float(self.import_price[t]), float(self.export_price[t]), float(self.ci[t]),
                           bool(self.available[t]))

    def import_cap_kwh(self, t: int, dt: float = 1.0) -> float:
        return self.p.import_limit_kw * dt if self.available[t] else 0.0

    def export_cap_kwh(self, t: int, dt: float = 1.0) -> float:
        return self.p.export_limit_kw * dt if self.available[t] else 0.0
