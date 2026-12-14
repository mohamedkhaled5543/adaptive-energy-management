"""Fixed feature scales and causal projections of the public observation."""
import math

import numpy as np

from aem.simulator import OBSERVATION_KEYS

BATTERY = {
    "soc": 1.0, "battery_energy_kwh": 13.5, "battery_capacity_kwh": 13.5,
    "max_charge_kw": 5.0, "max_discharge_kw": 5.0,
}
TARIFF = {"import_price_eur_per_kwh": 0.45, "export_price_eur_per_kwh": 0.45}
LAG = {"pv_prev_kwh": 8.8, "load_prev_kwh": 5.6, "carbon_intensity_prev_kg_per_kwh": 0.65}
CALENDAR = {"hour_of_day": 24, "day_of_year": 366}
USED_KEYS = frozenset((*BATTERY, *TARIFF, *LAG, *CALENDAR, "grid_available", "t", "horizon"))
assert USED_KEYS <= set(OBSERVATION_KEYS)

LAG_FEATURES = tuple(name for key in LAG for name in (key, f"{key}_missing"))
FEATURE_GROUPS = {
    "battery_state": tuple(BATTERY),
    "tariff": tuple(TARIFF),
    "previous_hour": LAG_FEATURES,
}
CONTEXT = ("hour_of_day_sin", "hour_of_day_cos", "day_of_year_sin", "day_of_year_cos",
           "grid_available", "episode_progress")
FEATURES = {
    "battery": (*BATTERY, "import_price_eur_per_kwh", *LAG_FEATURES, *CONTEXT),
    "grid": ("soc", *TARIFF, *LAG_FEATURES, *CONTEXT),
    "critic": (*BATTERY, *TARIFF, *LAG_FEATURES, *CONTEXT),
}


def normalize(value, scale):
    if not math.isfinite(value):
        return 0.0
    return float(np.clip(value / scale, -2.0, 2.0))


def encode(raw):
    """Whitelist inputs before building actor and centralized critic vectors."""
    values = {key: normalize(raw[key], scale) for key, scale in (BATTERY | TARIFF | LAG).items()}
    for key in LAG:
        values[f"{key}_missing"] = float(not math.isfinite(raw[key]))
    for key, period in CALENDAR.items():
        phase = math.tau * raw[key] / period
        values[f"{key}_sin"], values[f"{key}_cos"] = math.sin(phase), math.cos(phase)
    values["episode_progress"] = raw["t"] / raw["horizon"]
    values["grid_available"] = float(raw["grid_available"])
    return {agent: np.asarray([values[key] for key in keys], dtype=np.float32)
            for agent, keys in FEATURES.items()}
