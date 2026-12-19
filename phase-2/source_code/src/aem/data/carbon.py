"""Hourly grid carbon intensity from the SMARD generation mix.

CI(t) = sum_f G_f(t) * EF_f / sum_all G(t)      [g CO2 / kWh]

* G_f: net public generation of fossil fuel f (lignite, hard coal, fossil gas) in hour t.
* EF_f: fuel-specific direct CO2 factor per kWh of electricity (UBA Climate Change 10/2019,
  Table 2, 2017 values).
* Non-fossil sources (incl. the national wind/solar/hydro/nuclear/biomass output) carry
  zero *direct* emissions and appear only in the denominator. They are not modelled as
  local generation in this project.
* "Other conventional" (mixed/unspecified fuels) has no UBA factor; by default it is
  allocated the same intensity as the rest of the mix ("proportional"), i.e. excluded from
  both numerator and denominator. A numeric value can be configured for sensitivity runs.
"""
from __future__ import annotations

import pandas as pd

FOSSIL = ("lignite", "hard_coal", "fossil_gas")


def carbon_intensity_g_per_kwh(gen_mwh: pd.DataFrame, factors: dict[str, float],
                               other_conventional_method: str | float = "proportional") -> pd.Series:
    missing = [f for f in FOSSIL if f not in factors]
    if missing:
        raise ValueError(f"missing emission factors: {missing}")
    numerator = sum(gen_mwh[f] * float(factors[f]) for f in FOSSIL)
    total = gen_mwh.sum(axis=1)
    if other_conventional_method == "proportional":
        denom = total - gen_mwh["other_conventional"]
    else:
        numerator = numerator + gen_mwh["other_conventional"] * float(other_conventional_method)
        denom = total
    if (denom <= 0).any():
        raise ValueError("non-positive generation total")
    return (numerator / denom).rename("carbon_intensity_g_per_kwh")
