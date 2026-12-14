from dataclasses import replace
from math import nan

import pytest

from aem.config import load_system_config
from aem.rl.advanced_protocol import restricted
from aem.rl.environment import EnergyEnv
from aem.rl.reserve_recovery import ReserveRecovery
from aem.simulator import ControlAction


def public_state(soc, *, grid=True, pv=0.0, load=1.0):
    return {"soc": soc, "grid_available": grid, "battery_energy_kwh": soc * 13.5,
            "battery_capacity_kwh": 13.5, "max_charge_kw": 5.0, "max_discharge_kw": 5.0,
            "pv_prev_kwh": pv, "load_prev_kwh": load}


def test_connected_reserve_cap_and_island_release():
    plant = load_system_config()
    guard = ReserveRecovery(plant, 0.35, 0.50)
    discharge = ControlAction(-5, allow_grid_charging=False, allow_export=False)
    connected = guard.decide(discharge, public_state(0.40))
    assert connected.reason == "reserve_protection"
    assert connected.command.battery_power_kw == pytest.approx(-0.05 * 13.5 * plant.battery.discharge_efficiency)
    assert guard.decide(discharge, public_state(0.20, grid=False)).command == discharge


def test_grid_recovery_hysteresis_and_target():
    plant = load_system_config()
    guard = ReserveRecovery(plant, 0.35, 0.50)
    idle = ControlAction(allow_grid_charging=False)
    assert guard.decide(idle, public_state(0.349)).command.allow_grid_charging
    decision = guard.decide(idle, public_state(0.45))
    assert decision.reason == "grid_recovery"
    assert decision.command.battery_power_kw == pytest.approx(0.05 * 13.5 / plant.battery.charge_efficiency)
    assert guard.decide(idle, public_state(0.50)).command == idle
    assert guard.decide(idle, public_state(0.45)).command == idle


def test_causal_pv_preference_and_blocked_or_missing_supply():
    plant = load_system_config()
    idle = ControlAction(allow_grid_charging=False)
    no_grid = ReserveRecovery(replace(plant, battery=replace(plant.battery, allow_grid_charging=False)), 0.35, 0.50)
    assert no_grid.decide(idle, public_state(0.10)).command == idle
    solar = no_grid.decide(idle, public_state(0.10, pv=2, load=1))
    assert solar.command.battery_power_kw == pytest.approx(1.0)
    assert not solar.command.allow_grid_charging
    guard = ReserveRecovery(plant, 0.35, 0.50)
    assert guard.decide(idle, public_state(0.10, pv=nan, load=nan)).command == idle
    easy_charge = ControlAction(5.0, allow_grid_charging=True)
    assert guard.decide(easy_charge, public_state(0.10)).command == easy_charge


def test_grid_recovery_is_capped_by_lagged_import_headroom():
    plant = load_system_config()
    plant = replace(plant, grid=replace(plant.grid, import_limit_kw=2.0))
    guard = ReserveRecovery(plant, 0.35, 0.50)
    idle = ControlAction(allow_grid_charging=False, allow_export=False)
    limited = guard.decide(idle, public_state(0.10, load=1.75))
    assert limited.command.battery_power_kw == pytest.approx(0.25)
    assert limited.command.allow_grid_charging and not limited.command.allow_export


def test_development_plant_recovery_with_reserve_protection():
    day = "2016-01-25"
    scenario = restricted("guard", "validation", [day], initial_soc=0.10)
    env = EnergyEnv(scenario, full_blocks=True, outage_control="agent")
    env.reset(options={"start": day})
    guard = ReserveRecovery(env.system_config, 0.35, 0.50)
    idle = ControlAction(allow_grid_charging=False)
    public, _ = env.dispatch_observation(0)
    assert guard.decide(idle, public).command == idle
    env.step_dispatch(idle)
    public, _ = env.dispatch_observation(0)
    first = guard.decide(idle, public)
    assert first.reason == "grid_recovery"
    _, _, _, _, info = env.step_dispatch(first.command)
    assert info["flows"]["soc_after"] > 0.35
    public, _ = env.dispatch_observation(0)
    second = guard.decide(idle, public)
    _, _, _, _, info = env.step_dispatch(second.command)
    assert info["flows"]["soc_after"] == pytest.approx(0.50)
    public, _ = env.dispatch_observation(0)
    limited = guard.decide(ControlAction(-5.0, allow_grid_charging=False), public)
    _, _, _, _, info = env.step_dispatch(limited.command)
    assert info["flows"]["soc_after"] >= 0.35 - 1e-9
    assert abs(info["flows"]["balance_residual_kwh"]) <= 1e-9
