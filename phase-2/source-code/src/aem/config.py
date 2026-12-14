"""Configuration loading for the energy-system simulator.

All physical/economic parameters live in ``configs/system.yaml``; named scenarios live in
``configs/scenarios.yaml``. This module turns them into typed, validated dataclasses.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SYSTEM_CONFIG = PROJECT_ROOT / "configs" / "system.yaml"
DEFAULT_SCENARIO_CONFIG = PROJECT_ROOT / "configs" / "scenarios.yaml"
PROCESSED_DATASET = PROJECT_ROOT / "data" / "processed" / "aem_hourly_dataset.csv"
DAY_INDEX = PROJECT_ROOT / "data" / "processed" / "day_index.csv"


DEGRADATION_COST_METHODS = ("replacement_over_lifetime_throughput", "capacity_loss_value")


@dataclass(frozen=True)
class BatteryParams:
    usable_capacity_kwh: float = 13.5
    max_charge_kw: float = 5.0
    max_discharge_kw: float = 5.0
    round_trip_efficiency: float = 0.90
    soc_min: float = 0.0
    soc_max: float = 1.0
    self_discharge_per_hour: float = 0.0
    eol_capacity_fraction: float = 0.80
    warranty_throughput_kwh: float = 37800.0
    replacement_cost_eur_per_kwh: float = 1300.0
    allow_grid_charging: bool = True
    allow_battery_export: bool = False
    product: str = "Tesla Powerwall 2 AC"
    degradation_cost_method: str = "replacement_over_lifetime_throughput"
    eol_policy: str = "linear_extrapolation"
    minimum_operating_capacity_fraction: float = 0.01

    def __post_init__(self) -> None:
        if not 0.0 < self.round_trip_efficiency <= 1.0:
            raise ValueError("round_trip_efficiency must be in (0, 1]")
        if not 0.0 <= self.soc_min < self.soc_max <= 1.0:
            raise ValueError("require 0 <= soc_min < soc_max <= 1")
        if (not all(math.isfinite(v) for v in (self.usable_capacity_kwh, self.max_charge_kw,
                                               self.max_discharge_kw, self.warranty_throughput_kwh,
                                               self.replacement_cost_eur_per_kwh))
                or self.usable_capacity_kwh <= 0 or min(self.max_charge_kw, self.max_discharge_kw,
                                                        self.replacement_cost_eur_per_kwh) < 0):
            raise ValueError("capacity must be > 0 and power limits >= 0")
        if not 0.0 <= self.self_discharge_per_hour < 1.0:
            raise ValueError("self_discharge_per_hour must be in [0, 1)")
        if not 0.0 < self.eol_capacity_fraction < 1.0 or self.warranty_throughput_kwh <= 0:
            raise ValueError("invalid degradation parameters")
        if self.degradation_cost_method not in DEGRADATION_COST_METHODS:
            raise ValueError(f"degradation_cost_method must be one of {DEGRADATION_COST_METHODS}")
        if self.eol_policy not in {"linear_extrapolation", "retire_at_eol"}:
            raise ValueError("Unknown battery end-of-life policy")
        if not 0 < self.minimum_operating_capacity_fraction < self.eol_capacity_fraction:
            raise ValueError("Minimum operating capacity must be positive and below the warranty reference")

    @property
    def retirement_capacity_kwh(self) -> float:
        fraction = (self.eol_capacity_fraction if self.eol_policy == "retire_at_eol"
                    else self.minimum_operating_capacity_fraction)
        return fraction * self.usable_capacity_kwh

    @property
    def charge_efficiency(self) -> float:
        """One-way efficiency, symmetric split of the round-trip value."""
        return self.round_trip_efficiency ** 0.5

    @property
    def discharge_efficiency(self) -> float:
        return self.round_trip_efficiency ** 0.5

    @property
    def fade_kwh_per_kwh_throughput(self) -> float:
        """Usable-capacity loss per kWh of AC discharge throughput (linear warranty model)."""
        return (1.0 - self.eol_capacity_fraction) * self.usable_capacity_kwh / self.warranty_throughput_kwh

    @property
    def degradation_cost_eur_per_kwh_throughput(self) -> float:
        """Monetised wear per kWh of AC discharge, according to ``degradation_cost_method``.

        replacement_over_lifetime_throughput (default):
            C_rep * E_nom / L — spread the whole replacement cost over warranty throughput L
            (cycle-ageing cost convention). = 0.464 EUR/kWh with the default parameters.
        capacity_loss_value:
            C_rep * k_fade      — only the lost usable capacity is valued, at the new-battery
            price per kWh (value proportional to remaining capacity, no retirement threshold).
            = 0.093 EUR/kWh with the default parameters (= default x (1 - EOL fraction)).
        """
        if self.degradation_cost_method == "capacity_loss_value":
            return self.replacement_cost_eur_per_kwh * self.fade_kwh_per_kwh_throughput
        return self.replacement_cost_eur_per_kwh * self.usable_capacity_kwh / self.warranty_throughput_kwh


@dataclass(frozen=True)
class GridParams:
    import_limit_kw: float = 43.5
    export_limit_kw: float = 43.5
    outage_auto_backup: bool = True


@dataclass(frozen=True)
class TariffParams:
    mode: str = "dynamic_spot"
    vat: float = 0.19
    components_eur_per_kwh: dict[str, float] = field(default_factory=dict)
    flat_price_eur_per_kwh: float = 0.2986
    export_mode: str = "eeg_fit"
    feed_in_tariff_eur_per_kwh: float = 0.1230

    def __post_init__(self) -> None:
        if self.mode not in {"dynamic_spot", "flat"}:
            raise ValueError(f"unknown tariff mode {self.mode!r}")
        if self.export_mode not in {"eeg_fit", "spot"}:
            raise ValueError(f"unknown export mode {self.export_mode!r}")

    @property
    def net_adder_eur_per_kwh(self) -> float:
        return float(sum(self.components_eur_per_kwh.values()))


@dataclass(frozen=True)
class EmissionParams:
    emission_factors_g_per_kwh: dict[str, float] = field(default_factory=dict)
    other_conventional_method: Any = "proportional"


@dataclass(frozen=True)
class SystemConfig:
    site: dict[str, Any]
    step_hours: float
    pv_scale: float
    demand_scale: float
    battery: BatteryParams
    grid: GridParams
    tariff: TariffParams
    emissions: EmissionParams
    raw: dict[str, Any] = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SystemConfig":
        d = copy.deepcopy(d)
        if float(d["time"]["step_hours"]) != 1.0:
            raise ValueError("Only hourly steps are supported by the processed dataset.")
        return cls(
            site=d["site"],
            step_hours=float(d["time"]["step_hours"]),
            pv_scale=float(d["pv"]["scale"]),
            demand_scale=float(d["demand"]["scale"]),
            battery=BatteryParams(**d["battery"]),
            grid=GridParams(**d["grid"]),
            tariff=TariffParams(**d["tariff"]),
            emissions=EmissionParams(**d["emissions"]),
            raw=d,
        )


def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_system_config(path: str | Path = DEFAULT_SYSTEM_CONFIG, overrides: dict | None = None) -> SystemConfig:
    return SystemConfig.from_dict(deep_update(load_yaml(path), overrides or {}))
