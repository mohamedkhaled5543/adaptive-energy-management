from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

import aem.simulator as simulator
from aem.config import BatteryParams
from aem.models.battery import Battery
from aem.models.provenance import BatteryProvenance, ORIGINS
from aem.rl.environment import EnergyEnv
from aem.rl.evaluation import rollout, summarize
from aem.rl.rewards import Reward
from aem.rl.training import CONFIG_PATH, input_checksums, validate_config
from aem.config import load_yaml
from aem.scenarios import load_scenario


def test_warranty_reference_is_not_a_physical_stop_by_default():
    params = BatteryParams(usable_capacity_kwh=10, max_discharge_kw=100, max_charge_kw=100,
                           round_trip_efficiency=1, warranty_throughput_kwh=8)
    battery = Battery(params, initial_soc=1)
    result = battery.step(0, 8)
    assert result.capacity_after_kwh == pytest.approx(8)
    assert not battery.retired
    assert battery.step(0, 1).capacity_after_kwh < 8
    retired = Battery(replace(params, eol_policy="retire_at_eol"), initial_soc=1)
    assert retired.step(0, retired.max_discharge_kw()).capacity_after_kwh == 8
    assert retired.retired and retired.max_charge_kw() == retired.max_discharge_kw() == 0
    assert retired.usable_ac_energy_kwh == 0
    assert Battery(retired.p, capacity_kwh=7).retired


def test_linear_extrapolation_retires_at_positive_safety_floor():
    params = BatteryParams(usable_capacity_kwh=10, max_discharge_kw=100, max_charge_kw=100,
                           round_trip_efficiency=1, warranty_throughput_kwh=4,
                           minimum_operating_capacity_fraction=0.5)
    battery = Battery(params, initial_soc=1, capacity_kwh=6)
    assert battery.max_discharge_kw() == pytest.approx(2)
    assert battery.step(0, 2).capacity_after_kwh == pytest.approx(5)
    assert battery.retired and battery.soc == pytest.approx(0.8)
    assert battery.step(0, 0).capacity_after_kwh == 5
    with pytest.raises(ValueError):
        battery.step(1, 0)
    with pytest.raises(ValueError):
        Battery(params, capacity_kwh=float("nan"))


def test_mixed_sources_preserve_efficiency_and_self_discharge():
    params = BatteryParams(self_discharge_per_hour=0.1)
    battery = Battery(params, initial_soc=0)
    ledger = BatteryProvenance(0)

    def account(result, pv, grid, load):
        flows = ledger.account(result, pv_charge_kwh=pv, grid_charge_kwh=grid,
                               discharge_to_load_kwh=load, charge_efficiency=params.charge_efficiency,
                               discharge_efficiency=params.discharge_efficiency)
        assert sum(ledger.stored.values()) == pytest.approx(result.energy_after_kwh)
        assert sum(flows[f"battery_{s}_loss_kwh"] for s in ORIGINS) == pytest.approx(
            result.conversion_loss_kwh + result.self_discharge_kwh)
        return flows

    result = battery.step(4, 0)
    flows = account(result, 1, 3, 0)
    assert flows["battery_pv_stored_kwh"] == pytest.approx(params.charge_efficiency)
    discharge = battery.max_discharge_kw()
    assert discharge == pytest.approx(4 * 0.9 * params.round_trip_efficiency)
    result = battery.step(0, discharge)
    flows = account(result, 0, 0, discharge * 0.75)
    assert flows["battery_pv_discharge_kwh"] == pytest.approx(discharge / 4)
    assert flows["battery_grid_to_load_kwh"] == pytest.approx(discharge * 0.75 * 0.75)
    assert flows["battery_unknown_discharge_kwh"] == 0


def test_capacity_spill_removes_unknown_inventory_proportionally():
    params = BatteryParams(usable_capacity_kwh=10, warranty_throughput_kwh=1,
                           round_trip_efficiency=1)
    battery = Battery(params, initial_soc=1)
    ledger = BatteryProvenance(10)
    result = battery.step(0, 1)
    flows = ledger.account(result, pv_charge_kwh=0, grid_charge_kwh=0,
                           discharge_to_load_kwh=1, charge_efficiency=1, discharge_efficiency=1)
    assert flows["battery_unknown_stored_kwh"] == pytest.approx(8)
    assert flows["battery_unknown_loss_kwh"] == pytest.approx(1)
    assert flows["battery_unknown_to_load_kwh"] == pytest.approx(1)


def test_autarky_uses_only_pv_origin_and_pools_demand(monkeypatch):
    real_window = simulator.window

    def window(start, hours):
        data = real_window(start, hours).copy()
        if hours > 1:
            data[["pv_kwh", "load_kwh"]] = 0.0
            data.loc[data.index[0], "pv_kwh"] = 1.0
            data.loc[data.index[1], "load_kwh"] = 1.8
        return data

    class MixedPolicy:
        def act(self, obs):
            # Start empty, charge from mixed PV and grid in hour 0 and empty the battery in hour 1.
            return {"battery": 4 if obs["battery"][-1] == 0 else 0, "grid": 2}

    monkeypatch.setattr(simulator, "window", window)
    env = EnergyEnv(replace(load_scenario("base_test"), initial_soc=0.0))
    start = next(iter(env.episodes))
    mixed = rollout(env, start, MixedPolicy())
    idle = rollout(env, start)
    params = env.system_config.battery
    one = summarize(mixed, params)
    assert one["energy_autarky"] == pytest.approx(0.2)
    assert one["grid_dependency_ratio"] == pytest.approx(0.8)
    assert one["direct_grid_complement_ratio"] == pytest.approx(1.0)
    idle = idle.copy()
    # Drop a zero-load hour to give the episodes differing durations.
    idle = idle.iloc[:-1]
    pooled = summarize(pd.concat([idle, mixed, mixed], ignore_index=True), params)
    assert pooled["energy_autarky"] == pytest.approx(0.2 * 2 / 3)
    assert pooled["pv_utilization_ratio"] == (pooled["pv_used_kwh"] / pooled["pv_generation_kwh"])
    assert summarize(mixed.iloc[2:], params)["energy_autarky"] is None
    damaged = mixed.copy()
    damaged.loc[0, "reward"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        summarize(damaged, params)


@pytest.mark.parametrize("component,key,value,expected", [
    ("operating_cost", "net_energy_cost_eur", -2, 2),
    ("emissions", "import_emissions_kg", 3, -0.36),
    ("unmet_load", "unmet_load_kwh", 0.2, -4),
    ("degradation", "degradation_cost_eur", 2, -2),
    ("curtailment", "pv_curtailed_voluntary_kwh", 2, -0.06),
    ("infeasibility", "battery_power_requested_kw", 5, -0.025),
])
def test_reward_terms_are_isolated(component, key, value, expected):
    reward = Reward.load()
    flows = dict.fromkeys(("net_energy_cost_eur", "import_emissions_kg", "unmet_load_kwh",
                           "degradation_cost_eur", "pv_curtailed_voluntary_kwh", "pv_curtailed_kwh",
                           "battery_power_requested_kw", "battery_power_applied_kw"), 0.0)
    flows[key] = value
    total, terms = reward.calculate(flows, [])
    assert total == pytest.approx(expected)
    assert terms[component] == pytest.approx(expected)
    if component == "infeasibility":
        assert reward.calculate(flows, ["outage_auto_backup"])[0] == 0
    if component == "curtailment":
        flows.update(pv_curtailed_voluntary_kwh=0, pv_curtailed_kwh=2)
        assert reward.calculate(flows, [])[0] == 0
        assert replace(reward, curtailment_basis="total").calculate(flows, [])[0] == pytest.approx(-0.06)


@pytest.mark.parametrize("soc,index,sign", [(0.1, 4, 1), (0.9, 0, -1)])
def test_terminal_inventory_settles_only_at_termination(soc, index, sign):
    env = EnergyEnv(replace(load_scenario("base_train"), initial_soc=soc))
    _, meta = env.reset(seed=1)
    initial = soc * env.system_config.battery.usable_capacity_kwh * env.system_config.battery.discharge_efficiency
    for t in range(meta["horizon"]):
        _, _, done, _, info = env.step({"battery": index, "grid": 2})
        term = info["reward_terms"]["terminal_inventory"]
        if done:
            assert term * sign > 0
            assert term == pytest.approx(0.12 * (info["flows"]["battery_usable_ac_energy_kwh"] - initial))
        else:
            assert term == 0


def test_scenario_episode_precedence_and_full_block_isolation():
    scenario = replace(load_scenario("base_train"), days_per_episode=3)
    allowed = set(scenario.days())
    for options, maximum in (({}, 3), ({"max_episode_days": 2}, 2), ({"full_blocks": True}, None)):
        env = EnergyEnv(scenario, **options)
        if maximum is not None:
            assert max(env.episodes.values()) == maximum
        else:
            assert max(env.episodes.values()) > 3
        dates = [(date.fromisoformat(start) + timedelta(days=index)).isoformat()
                 for start, days in env.episodes.items() for index in range(days)]
        assert len(dates) == len(allowed) and set(dates) == allowed
    with pytest.raises(ValueError):
        EnergyEnv(scenario, full_blocks=True, max_episode_days=2)
    env.reset(seed=17)
    with pytest.raises(ValueError, match="Invalid joint action"):
        env.step({"battery": 5, "grid": 0})


def test_training_config_and_dataset_fingerprints():
    config = load_yaml(CONFIG_PATH)
    validate_config(config)
    config["double_dqn"]["warmup"] = config["double_dqn"]["replay_size"] + 1
    with pytest.raises(ValueError, match="capacity"):
        validate_config(config)
    hashes = input_checksums()
    assert "data/processed/aem_hourly_dataset.csv" in hashes
    assert all(len(value) == 64 for value in hashes.values())
