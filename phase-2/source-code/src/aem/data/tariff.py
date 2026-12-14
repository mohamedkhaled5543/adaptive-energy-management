"""Retail import price and export remuneration.

dynamic_spot:  p_import(t) = (spot(t) [EUR/kWh] + sum(non-energy components)) * (1 + VAT)
flat:          p_import(t) = flat_price (BNetzA 2017 household average, incl. VAT)
eeg_fit:       p_export(t) = fixed EEG feed-in tariff
spot:          p_export(t) = spot(t)   (direct-marketing style; can be negative)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from aem.config import TariffParams


def import_price_eur_per_kwh(spot_eur_per_mwh: pd.Series | np.ndarray, t: TariffParams) -> np.ndarray:
    spot = np.asarray(spot_eur_per_mwh, dtype=float) / 1000.0
    if t.mode == "dynamic_spot":
        return (spot + t.net_adder_eur_per_kwh) * (1.0 + t.vat)
    return np.full_like(spot, t.flat_price_eur_per_kwh)


def export_price_eur_per_kwh(spot_eur_per_mwh: pd.Series | np.ndarray, t: TariffParams) -> np.ndarray:
    spot = np.asarray(spot_eur_per_mwh, dtype=float) / 1000.0
    if t.export_mode == "eeg_fit":
        return np.full_like(spot, t.feed_in_tariff_eur_per_kwh)
    return spot
