"""Integrated PV-battery-grid-demand simulator (Person 1 deliverable).

One step = one hour. The controller sets a battery AC power set-point (and optional
grid-interaction switches); the simulator enforces every physical limit, dispatches the
remaining flows, and returns a full energy/cost/emission account of the hour.

Dispatch order inside a step (deterministic physics, not a control policy):
  1. PV available = PV * (1 - voluntary curtailment fraction)
  2. Battery set-point clipped to power limits, SOC limits, and source/sink rules
     (no grid charging if disallowed; battery energy never exported unless allowed)
  3. Net demand = load + charge - PV - discharge
       > 0  -> import up to connection limit (grid charging reduced first), rest = unmet load
       < 0  -> export up to limit if allowed (battery discharge reduced first), rest = curtailment
  4. Battery state update (efficiency, self-discharge, capacity fade)
  5. Accounting: costs, emissions, flow attribution, energy-balance residual

Energy balance identity checked every step (|residual| <= 1e-9 kWh):
  pv_used + import + discharge = load_served + charge + export
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from aem.config import SystemConfig, load_system_config
from aem.dataset import TZ, day_bounds_utc, window
from aem.models.battery import Battery
from aem.models.demand import DemandModel
from aem.models.grid import GridModel
from aem.models.pv import PVModel
from aem.models.provenance import BatteryProvenance

BALANCE_TOL_KWH = 1e-9
OUTAGE_CONTROL_MODES = ("agent", "auto_backup")

# Observation boundary (audit fix, Issue B). Keys an agent may use: information that a real
# controller has *before* the hour starts.
OBSERVATION_KEYS = (
    "t", "horizon", "timestamp_utc", "timestamp_local", "hour_of_day", "day_of_week", "month",
    "day_of_year", "is_weekend",
    "soc", "battery_energy_kwh", "battery_capacity_kwh", "max_charge_kw", "max_discharge_kw",
    "spot_price_eur_per_mwh", "import_price_eur_per_kwh", "export_price_eur_per_kwh", "grid_available",
    "pv_prev_kwh", "load_prev_kwh", "carbon_intensity_prev_kg_per_kwh",
)
# Current-hour actuals = perfect forecast. Only added to observations when the simulator is
# created with expose_oracle=True (an explicitly declared experiment); always available to
# evaluation code through EnergySystemSimulator.ground_truth().
ORACLE_KEYS = ("oracle_pv_kwh", "oracle_load_kwh", "oracle_carbon_intensity_kg_per_kwh")


@dataclass(frozen=True)
class ControlAction:
    """Control inputs for one hour.

    battery_power_kw   : requested AC battery power, + charge / - discharge [kW]
    pv_curtailment     : fraction of available PV deliberately curtailed [0, 1]
    allow_grid_charging: None -> system default; False forbids charging from grid this hour
    allow_export       : False forbids feeding surplus to the grid this hour (it is curtailed)
    """
    battery_power_kw: float = 0.0
    pv_curtailment: float = 0.0
    allow_grid_charging: bool | None = None
    allow_export: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.battery_power_kw):
            raise ValueError("battery_power_kw must be finite")
        if not (0.0 <= self.pv_curtailment <= 1.0):
            raise ValueError("pv_curtailment must be in [0, 1]")


@dataclass(frozen=True)
class StepResult:
    observation: dict[str, Any]
    flows: dict[str, float]
    done: bool
    info: dict[str, Any] = field(default_factory=dict)


class EnergySystemSimulator:
    """Hourly simulator over a contiguous window of the processed real-world dataset."""

    def __init__(self, config: SystemConfig | None = None, *, outage_mask_fn=None,
                 exogenous_transform=None, require_valid_days: bool = True, expose_oracle: bool = False,
                 outage_control: str | None = None, dataset=None):
        self.cfg = config or load_system_config()
        if outage_control is not None and outage_control not in OUTAGE_CONTROL_MODES:
            raise ValueError(f"Unknown outage control: {outage_control!r}")
        self.outage_control = (outage_control if outage_control is not None else
                               ("auto_backup" if self.cfg.grid.outage_auto_backup else "agent"))
        self.expose_oracle = bool(expose_oracle)       # perfect current-hour information in observe()
        self.dt = self.cfg.step_hours
        self._outage_mask_fn = outage_mask_fn          # f(index_utc) -> bool array (True = outage)
        self._transform = exogenous_transform          # f(DataFrame) -> DataFrame
        self.require_valid_days = require_valid_days
        self._dataset = dataset  # optional processed hourly frame (generalization households)
        self._t = 0
        self._horizon = 0
        self.history: list[dict[str, float]] = []

    # ------------------------------------------------------------------ episode control
    def reset(self, start: str | pd.Timestamp | None = None, *, local_date: str | None = None,
              horizon_hours: int | None = None, n_days: int = 1, initial_soc: float = 0.5,
              initial_capacity_kwh: float | None = None) -> dict[str, Any]:
        """Start an episode.

        Either ``local_date='YYYY-MM-DD'`` (episode = n_days whole local days, 23-25 h each)
        or ``start`` (UTC timestamp) together with ``horizon_hours``.
        """
        if local_date is not None:
            s, _ = day_bounds_utc(local_date)
            end_date = (pd.Timestamp(local_date) + pd.Timedelta(days=n_days)).strftime("%Y-%m-%d")
            e, _ = day_bounds_utc(end_date)
            start_utc, horizon = s, int((e - s) / pd.Timedelta(hours=1))
        else:
            if start is None or horizon_hours is None:
                raise ValueError("give local_date, or start and horizon_hours")
            start_utc, horizon = pd.Timestamp(start), int(horizon_hours)
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        data = (window(start_utc, horizon) if self._dataset is None
                else window(start_utc, horizon, self._dataset)).copy()
        if self.require_valid_days and not data["day_valid"].astype(bool).all():
            bad = sorted(set(data.loc[~data["day_valid"].astype(bool), "local_date"]))
            raise ValueError(f"episode touches invalid (quality-excluded) days: {bad}")
        if self._transform is not None:
            data = self._transform(data)
        self.data = data
        self.index = data.index
        self.pv = PVModel(data["pv_kwh"].to_numpy(), self.cfg.pv_scale)
        self.demand = DemandModel(data["load_kwh"].to_numpy(), self.cfg.demand_scale)
        outage = np.zeros(horizon, bool) if self._outage_mask_fn is None else np.asarray(self._outage_mask_fn(self.index))
        self.grid = GridModel(self.cfg.grid, self.cfg.tariff, data["spot_price_eur_per_mwh"].to_numpy(),
                              data["carbon_intensity_kg_per_kwh"].to_numpy(), availability=~outage)
        self.battery = Battery(self.cfg.battery, initial_soc=initial_soc, capacity_kwh=initial_capacity_kwh)
        self.provenance = BatteryProvenance(self.battery.state.energy_kwh)
        self._prev_realised = self._realised_hour_before(start_utc)
        self._t, self._horizon = 0, horizon
        self.history = []
        return self.observe()

    def _realised_hour_before(self, start_utc: pd.Timestamp) -> tuple[float, float, float]:
        """Realised PV, load and CI of the hour before the episode (known at t=0 in reality).

        Taken from the processed dataset if that hour exists and belongs to a valid day;
        otherwise NaN (no unreliable value is ever exposed).
        """
        nan = (float("nan"),) * 3
        try:
            row = (window(pd.Timestamp(start_utc) - pd.Timedelta(hours=1), 1)
                   if self._dataset is None else
                   window(pd.Timestamp(start_utc) - pd.Timedelta(hours=1), 1, self._dataset)).iloc[0]
        except ValueError:
            return nan
        vals = (row["pv_kwh"] * self.cfg.pv_scale, row["load_kwh"] * self.cfg.demand_scale,
                row["carbon_intensity_kg_per_kwh"])
        if not bool(row["day_valid"]) or not np.all(np.isfinite(vals)):
            return nan
        return tuple(float(v) for v in vals)

    @property
    def t(self) -> int:
        return self._t

    @property
    def horizon(self) -> int:
        return self._horizon

    @property
    def done(self) -> bool:
        return self._t >= self._horizon

    # ------------------------------------------------------------------ observation
    def observe(self) -> dict[str, Any]:
        """Information available *before* acting in hour t (see interface contract)."""
        t = min(self._t, self._horizon - 1)
        ts = self.index[t]
        loc = ts.tz_convert(TZ)
        sig = self.grid.signals(t)
        prev = t - 1
        obs: dict[str, Any] = {
            "t": self._t, "horizon": self._horizon, "timestamp_utc": ts, "timestamp_local": loc,
            "hour_of_day": loc.hour, "day_of_week": loc.day_of_week, "month": loc.month,
            "day_of_year": loc.day_of_year, "is_weekend": loc.day_of_week >= 5,
            # battery
            "soc": self.battery.soc, "battery_energy_kwh": self.battery.state.energy_kwh,
            "battery_capacity_kwh": self.battery.state.capacity_kwh,
            "max_charge_kw": self.battery.max_charge_kw(self.dt), "max_discharge_kw": self.battery.max_discharge_kw(self.dt),
            # known-ahead signals (day-ahead auction): current-hour prices
            "spot_price_eur_per_mwh": float(self.grid.spot[t]),
            "import_price_eur_per_kwh": sig.import_price_eur_per_kwh,
            "export_price_eur_per_kwh": sig.export_price_eur_per_kwh,
            "grid_available": sig.available,
            # realised in the previous hour (observable); at t=0 taken from the hour before the
            # episode when that hour is valid data, else NaN
            "pv_prev_kwh": self.pv.generation_kwh(prev) if prev >= 0 else self._prev_realised[0],
            "load_prev_kwh": self.demand.demand_kwh(prev) if prev >= 0 else self._prev_realised[1],
            "carbon_intensity_prev_kg_per_kwh": float(self.grid.ci[prev]) if prev >= 0 else self._prev_realised[2],
        }
        if self.expose_oracle:
            obs.update(self.ground_truth())
        return obs

    def ground_truth(self) -> dict[str, float]:
        """Actual PV, load and CI of the current hour t (ORACLE / evaluation-only information).

        Not part of the default observation. Use for diagnostics, evaluation, physically local
        real-time control emulation (reference_dispatch), or a declared perfect-forecast experiment.
        """
        t = min(self._t, self._horizon - 1)
        return {"oracle_pv_kwh": self.pv.generation_kwh(t), "oracle_load_kwh": self.demand.demand_kwh(t),
                "oracle_carbon_intensity_kg_per_kwh": float(self.grid.ci[t])}

    def known_prices_ahead(self, n_hours: int) -> np.ndarray:
        """Import prices for hours t..t+n-1 that are already published (NaN otherwise).

        Day-ahead auction results for day D+1 are published around 12:45 CET on day D, so at
        local hour h of day D prices are known until the end of D (h < 13) or D+1 (h >= 13).
        Values beyond the episode window are also NaN.
        """
        t = self._t
        loc = self.index[min(t, self._horizon - 1)].tz_convert(TZ)
        days_known = 1 if loc.hour < 13 else 2
        known_until = (loc.normalize() + pd.DateOffset(days=days_known)).tz_convert("UTC")
        out = np.full(n_hours, np.nan)
        for k in range(n_hours):
            j = t + k
            if j < self._horizon and self.index[j] < known_until:
                out[k] = self.grid.import_price[j]
        return out

    # ------------------------------------------------------------------ dynamics
    def step(self, action: ControlAction) -> StepResult:
        if self.done:
            raise RuntimeError("episode finished; call reset()")
        t, dt, b = self._t, self.dt, self.cfg.battery
        sig = self.grid.signals(t)
        pv_raw = self.pv.generation_kwh(t)
        load = self.demand.demand_kwh(t)
        notes: list[str] = []

        # 1. voluntary curtailment
        pv_avail = pv_raw * (1.0 - action.pv_curtailment)
        surplus0 = max(pv_avail - load, 0.0)
        deficit0 = max(load - pv_avail, 0.0)
        grid_charge_ok = (b.allow_grid_charging if action.allow_grid_charging is None else
                          (action.allow_grid_charging and b.allow_grid_charging)) and sig.available
        export_ok = action.allow_export and sig.available

        # 2. battery set-point -> feasible (charge, discharge)
        req = float(action.battery_power_kw)
        if not sig.available and self.outage_control == "auto_backup":
            req = surplus0 / dt if surplus0 > 0 else -deficit0 / dt
            notes.append("outage_auto_backup")
        c_max, d_max = self.battery.max_charge_kw(dt), self.battery.max_discharge_kw(dt)
        charge = discharge = 0.0
        if req > 0:
            charge = min(req, c_max)
            if not grid_charge_ok:
                charge = min(charge, surplus0 / dt)
        elif req < 0:
            discharge = min(-req, d_max)
            if not (b.allow_battery_export and sig.available):
                discharge = min(discharge, deficit0 / dt)
        if abs(charge - max(req, 0.0)) > 1e-12 or abs(discharge - max(-req, 0.0)) > 1e-12:
            notes.append("battery_setpoint_clipped")

        # 3. network balance
        e_c, e_d = charge * dt, discharge * dt
        net = load + e_c - pv_avail - e_d
        grid_import = grid_export = unmet = forced_curt = 0.0
        if net > 0:
            cap = self.grid.import_cap_kwh(t, dt)
            if net > cap and e_c > 0:                     # drop grid charging before shedding load
                red = min(e_c, net - cap)
                e_c -= red
                net -= red
                notes.append("charge_reduced_import_limit")
            grid_import = min(net, cap)
            unmet = net - grid_import
        elif net < 0:
            surplus = -net
            cap = self.grid.export_cap_kwh(t, dt) if export_ok else 0.0
            if surplus > cap and e_d > 0:                 # drop battery export before curtailing PV
                red = min(e_d, surplus - cap)
                e_d -= red
                surplus -= red
                notes.append("discharge_reduced_export_limit")
            grid_export = min(surplus, cap)
            forced_curt = surplus - grid_export
            if forced_curt > 1e-12:
                notes.append("forced_curtailment")
        pv_used = pv_avail - forced_curt

        # 4. battery update
        bres = self.battery.step(e_c / dt, e_d / dt, dt)

        # 5. accounting -------------------------------------------------------------
        load_served = load - unmet
        residual = (pv_used + grid_import + bres.discharge_kwh) - (load_served + bres.charge_kwh + grid_export)
        if abs(residual) > BALANCE_TOL_KWH:
            raise AssertionError(f"energy balance violated at t={t}: residual={residual:.3e} kWh")
        pv_to_load = min(pv_used, load_served)
        pv_to_batt = min(bres.charge_kwh, pv_used - pv_to_load)
        pv_to_grid = pv_used - pv_to_load - pv_to_batt
        batt_to_load = min(bres.discharge_kwh, load_served - pv_to_load)
        batt_to_grid = bres.discharge_kwh - batt_to_load
        grid_to_batt = bres.charge_kwh - pv_to_batt
        grid_to_load = load_served - pv_to_load - batt_to_load
        import_cost = grid_import * sig.import_price_eur_per_kwh
        export_rev = grid_export * sig.export_price_eur_per_kwh
        flows = {
            "pv_generation_kwh": pv_raw, "pv_available_kwh": pv_avail, "pv_used_kwh": pv_used,
            "pv_curtailed_voluntary_kwh": pv_raw - pv_avail, "pv_curtailed_forced_kwh": forced_curt,
            "pv_curtailed_kwh": pv_raw - pv_used,
            "load_kwh": load, "load_served_kwh": load_served, "unmet_load_kwh": unmet,
            "battery_power_requested_kw": float(action.battery_power_kw),
            "battery_power_applied_kw": (bres.charge_kwh - bres.discharge_kwh) / dt,
            "battery_charge_kwh": bres.charge_kwh, "battery_discharge_kwh": bres.discharge_kwh,
            "battery_conversion_loss_kwh": bres.conversion_loss_kwh, "battery_self_discharge_kwh": bres.self_discharge_kwh,
            "soc_before": bres.soc_before, "soc_after": bres.soc_after,
            "battery_energy_before_kwh": bres.energy_before_kwh, "battery_energy_after_kwh": bres.energy_after_kwh,
            "battery_capacity_kwh": bres.capacity_after_kwh, "battery_fade_kwh": bres.fade_kwh,
            "battery_cumulative_throughput_kwh": self.battery.state.throughput_kwh,
            "battery_equivalent_full_cycles": self.battery.equivalent_full_cycles,
            "grid_import_kwh": grid_import, "grid_export_kwh": grid_export, "grid_available": float(sig.available),
            "pv_to_load_kwh": pv_to_load, "pv_to_battery_kwh": pv_to_batt, "pv_to_grid_kwh": pv_to_grid,
            "battery_to_load_kwh": batt_to_load, "battery_to_grid_kwh": batt_to_grid,
            "grid_to_load_kwh": grid_to_load, "grid_to_battery_kwh": grid_to_batt,
            "spot_price_eur_per_mwh": float(self.grid.spot[t]),
            "import_price_eur_per_kwh": sig.import_price_eur_per_kwh,
            "export_price_eur_per_kwh": sig.export_price_eur_per_kwh,
            "import_cost_eur": import_cost, "export_revenue_eur": export_rev,
            "net_energy_cost_eur": import_cost - export_rev,
            "degradation_cost_eur": bres.discharge_kwh * b.degradation_cost_eur_per_kwh_throughput,
            "carbon_intensity_kg_per_kwh": sig.carbon_intensity_kg_per_kwh,
            "import_emissions_kg": grid_import * sig.carbon_intensity_kg_per_kwh,
            "export_displaced_emissions_kg": grid_export * sig.carbon_intensity_kg_per_kwh,
            "balance_residual_kwh": residual,
        }
        flows.update(self.provenance.account(
            bres, pv_charge_kwh=pv_to_batt, grid_charge_kwh=grid_to_batt,
            discharge_to_load_kwh=batt_to_load, charge_efficiency=b.charge_efficiency,
            discharge_efficiency=b.discharge_efficiency,
        ))
        flows["battery_retired"] = float(self.battery.retired)
        flows["battery_usable_ac_energy_kwh"] = self.battery.usable_ac_energy_kwh
        self.history.append({"timestamp_utc": self.index[t], **flows})
        self._t += 1
        return StepResult(observation=self.observe(), flows=flows, done=self.done,
                          info={"notes": notes, "timestamp_utc": self.index[t]})

    # ------------------------------------------------------------------ convenience
    def history_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.history).set_index("timestamp_utc") if self.history else pd.DataFrame()

    def run(self, policy, **reset_kwargs) -> pd.DataFrame:
        """Run a full episode with ``policy(sim, obs) -> ControlAction``; returns the history frame."""
        obs = self.reset(**reset_kwargs)
        while not self.done:
            obs = self.step(policy(self, obs)).observation
        return self.history_frame()
