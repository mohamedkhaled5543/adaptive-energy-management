"""Causal hourly rule and receding-horizon dispatch for the Stage B pilot."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd

from aem.dataset import TZ
from aem.simulator import ControlAction


@dataclass(frozen=True)
class Forecast:
    pv: np.ndarray
    load: np.ndarray
    emissions: np.ndarray
    import_price: np.ndarray
    available: np.ndarray


class CausalForecast:
    """Trailing training-only local-hour medians with short-lived lag corrections."""

    def __init__(self, hourly):
        eligible = hourly.loc[hourly.split.eq("train") & hourly.day_valid &
                              ~hourly.pv_interpolated & ~hourly.meter_interpolated & ~hourly.ci_filled]
        columns = ["pv_kwh", "load_kwh", "carbon_intensity_kg_per_kwh"]
        self.history = []
        for hour in range(24):
            rows = eligible.loc[eligible.hour_local.eq(hour), columns].sort_index()
            self.history.append((rows.index, rows.to_numpy(dtype=float)))

    def predict(self, public, posted_prices, outage_hours):
        timestamp = public["timestamp_utc"]
        offsets = pd.date_range(timestamp, periods=len(posted_prices), freq="h").tz_convert(TZ)
        lag = np.asarray([public["pv_prev_kwh"], public["load_prev_kwh"],
                          public["carbon_intensity_prev_kg_per_kwh"]])

        def profile(hour):
            index, values = self.history[hour]
            right = index.searchsorted(timestamp, side="left")
            if right:
                return np.median(values[max(0, right - 28):right], axis=0)
            return np.where(np.isfinite(lag), lag, [0.0, 0.5, 0.4])

        profiles = {hour: profile(hour) for hour in set(offsets.hour) |
                    {(timestamp - pd.Timedelta(hours=1)).tz_convert(TZ).hour}}
        previous_hour = (timestamp - pd.Timedelta(hours=1)).tz_convert(TZ).hour
        mean = np.stack([profiles[hour] for hour in offsets.hour])
        residual = np.where(np.isfinite(lag), lag - profiles[previous_hour], 0.0)
        adjusted = np.maximum(0.0, mean + np.exp(-0.7 * (np.arange(len(offsets)) + 1))[:, None] * residual)
        # A positive previous-hour PV residual should not create a nighttime generation forecast.
        adjusted[mean[:, 0] <= 1e-9, 0] = 0.0
        prices = np.asarray(posted_prices, dtype=float)
        prices = np.where(np.isfinite(prices), prices, public["import_price_eur_per_kwh"])
        available = np.ones(len(prices), dtype=bool)
        if not public["grid_available"]:
            available[:max(1, 5 - outage_hours)] = False
        return Forecast(*adjusted.T, prices, available)


def feasible_command(command, public, battery):
    connected = bool(public["grid_available"])
    return (
        isinstance(command, ControlAction)
        and -public["max_discharge_kw"] - 1e-9 <= command.battery_power_kw <= public["max_charge_kw"] + 1e-9
        and command.allow_grid_charging in (True, False)
        and (not command.allow_grid_charging or (connected and battery.allow_grid_charging))
        and (connected or (not command.allow_export and command.pv_curtailment == 0.0))
    )


def reserve_rule(public, forecast, config):
    """Use forecast surplus, a connected reserve target, and wear-aware discharge."""
    battery = config.battery
    connected = bool(public["grid_available"])
    reserve = 0.50 if 12 <= public["hour_of_day"] <= 20 else 0.35
    capacity = public["battery_capacity_kwh"]
    stored = public["battery_energy_kwh"]
    reserve_energy = capacity * np.clip(reserve, battery.soc_min, battery.soc_max)
    net = forecast.pv[0] - forecast.load[0]
    charge_limit, discharge_limit = public["max_charge_kw"], public["max_discharge_kw"]
    grid_charge = False
    if net > 0:
        power = min(net, charge_limit)
    elif not connected:
        power = -min(-net, discharge_limit)
    elif stored < reserve_energy and forecast.import_price[0] <= 0.25 and battery.allow_grid_charging:
        grid_charge = True
        power = min(charge_limit, (reserve_energy - stored) / battery.charge_efficiency)
    else:
        value = forecast.import_price[0] + 0.12 * forecast.emissions[0]
        wear = battery.degradation_cost_eur_per_kwh_throughput
        refill = float(np.min(forecast.import_price)) / battery.round_trip_efficiency
        surplus = max(stored - reserve_energy, 0.0) * battery.discharge_efficiency
        power = -min(-net, discharge_limit, surplus) if value > wear + refill else 0.0
    return ControlAction(float(power), allow_grid_charging=grid_charge, allow_export=connected)


def forecast_dispatch(energy, capacity, requested, grid_charge, pv, load, connected, config):
    """Project a vector of hourly candidate actions using the plant dispatch order."""
    battery = config.battery
    lower, upper = battery.soc_min * capacity, battery.soc_max * capacity
    after_loss = np.maximum(energy * (1 - battery.self_discharge_per_hour), lower)
    active = capacity > battery.retirement_capacity_kwh
    charge_cap = np.where(active, np.minimum(battery.max_charge_kw,
                                            (upper - after_loss) / battery.charge_efficiency), 0.0)
    discharge_cap = np.where(active, np.minimum.reduce([
        np.full_like(energy, battery.max_discharge_kw),
        (after_loss - lower) * battery.discharge_efficiency,
        (capacity - battery.retirement_capacity_kwh) / battery.fade_kwh_per_kwh_throughput,
    ]), 0.0)
    charge = np.minimum(np.maximum(requested, 0.0), charge_cap)
    can_charge_from_grid = grid_charge & connected & battery.allow_grid_charging
    charge = np.where(can_charge_from_grid, charge, np.minimum(charge, max(pv - load, 0.0)))
    discharge = np.minimum(np.maximum(-requested, 0.0), discharge_cap)
    if not (battery.allow_battery_export and connected):
        discharge = np.minimum(discharge, max(load - pv, 0.0))
    import_cap = config.grid.import_limit_kw if connected else 0.0
    export_cap = config.grid.export_limit_kw if connected else 0.0
    net = load + charge - pv - discharge
    charge_reduction = np.minimum(charge, np.maximum(net - import_cap, 0.0))
    discharge_reduction = np.minimum(discharge, np.maximum(-net - export_cap, 0.0))
    charge -= charge_reduction
    discharge -= discharge_reduction
    net += discharge_reduction - charge_reduction
    imported = np.clip(net, 0.0, import_cap)
    exported = np.clip(-net, 0.0, export_cap)
    unmet = np.maximum(net - imported, 0.0)
    curtailed = np.maximum(-net - exported, 0.0)
    faded_capacity = capacity - battery.fade_kwh_per_kwh_throughput * discharge
    next_energy = np.clip(after_loss + battery.charge_efficiency * charge - discharge / battery.discharge_efficiency,
                          lower, battery.soc_max * faded_capacity)
    return next_energy, faded_capacity, imported, exported, unmet, curtailed, discharge


def solve_mpc(public, forecast, config, *, beam_width=48, time_limit_seconds=0.10, wear_multiplier=1.0):
    """Search a quantized beam of feasible battery trajectories, applying only the first action."""
    deadline = perf_counter() + time_limit_seconds
    battery = config.battery
    capacity = np.array([public["battery_capacity_kwh"]])
    energy = np.array([public["battery_energy_kwh"]])
    first_power = objective = shortage = np.zeros(1)
    first_grid = np.zeros(1, dtype=bool)
    levels = np.array([0.0, -0.5, -1.0, 0.5, 1.0, 0.5, 1.0])
    charge_from_grid = np.array([False, False, False, False, False, True, True])
    initial_power = levels * np.where(levels < 0, public["max_discharge_kw"], public["max_charge_kw"])
    target = max(battery.soc_min, min(0.50, battery.soc_max))
    wear = wear_multiplier * battery.degradation_cost_eur_per_kwh_throughput
    for index, (pv, load, co2, price, online) in enumerate(zip(
        forecast.pv, forecast.load, forecast.emissions, forecast.import_price, forecast.available
    )):
        if perf_counter() >= deadline:
            raise TimeoutError("MPC search exceeded its budget")
        enabled = charge_from_grid & online & battery.allow_grid_charging
        power = initial_power if index == 0 else levels * np.where(
            levels < 0, battery.max_discharge_kw, battery.max_charge_kw)
        width = len(levels)
        grid = np.tile(enabled, len(energy))
        request = np.tile(power, len(energy))
        new_energy, new_capacity, imported, exported, unmet, curtailed, discharged = forecast_dispatch(
            np.repeat(energy, width), np.repeat(capacity, width), request, grid, pv, load, online, config)
        cost = np.repeat(objective, width) + (price + 0.12 * co2) * imported - (
            public["export_price_eur_per_kwh"] * exported) + wear * discharged + 0.03 * curtailed
        total_unmet = np.repeat(shortage, width) + unmet
        # The terminal inventory penalty is applied when ranking at the end of the horizon.
        terminal = 0.15 * np.maximum(target * new_capacity - new_energy, 0.0)
        rank = np.lexsort((cost + (terminal if index + 1 == len(forecast.pv) else 0), total_unmet.round(9)))
        bins = np.column_stack((np.rint(new_energy[rank] / 0.15), np.rint(new_capacity[rank] / 0.01)))
        _, locations = np.unique(bins, axis=0, return_index=True)
        keep = rank[np.sort(locations)[:beam_width]]
        first_power = (request if index == 0 else np.repeat(first_power, width))[keep]
        first_grid = (grid if index == 0 else np.repeat(first_grid, width))[keep]
        energy, capacity, objective, shortage = new_energy[keep], new_capacity[keep], cost[keep], total_unmet[keep]
    if perf_counter() >= deadline:
        raise TimeoutError("MPC search exceeded its budget")
    return ControlAction(float(first_power[0]), allow_grid_charging=bool(first_grid[0]),
                         allow_export=bool(public["grid_available"]))


def mpc_decision(public, forecast, config, solver=solve_mpc):
    """Return the command, solver status and isolated solver time in seconds."""
    started = perf_counter()
    try:
        action = solver(public, forecast, config)
    except TimeoutError:
        status = "timeout"
    except ArithmeticError:
        status = "numeric_error"
    else:
        if action is None:
            status = "no_solution"
        else:
            status = "solved" if feasible_command(action, public, config.battery) else "invalid_solution"
    elapsed = perf_counter() - started
    if status != "solved":
        action = reserve_rule(public, forecast, config)
    if not feasible_command(action, public, config.battery):
        raise AssertionError("Fallback violated the public battery or grid limits")
    return action, status, elapsed
