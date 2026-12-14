from dataclasses import replace

import pytest

import aem.simulator as simulator
from aem.rl.environment import EnergyEnv
from aem.rl.evaluation import action_profile, evaluate_policy, heldout_scenarios, rollout
from aem.scenarios import load_scenario


@pytest.fixture
def island(monkeypatch):
    real_window = simulator.window

    def controlled_window(start, hours):
        data = real_window(start, hours).copy()
        if hours > 1:
            data[["pv_kwh", "load_kwh"]] = (0.0, 3.0)
            # At the second hour, provide 4 kWh of surplus solar after household demand.
            data.loc[data.index[1], "pv_kwh"] = 7.0
        return data

    monkeypatch.setattr(simulator, "window", controlled_window)
    return replace(load_scenario("outage_stress_test"), outage={"start_hour_local": 0, "duration_h": 24})


@pytest.mark.parametrize("index,applied,unmet", [(0, -3.0, 0.0), (1, -2.5, 0.5), (2, 0.0, 3.0), (4, 0.0, 3.0)])
def test_agent_setpoint_controls_islanded_dispatch(island, index, applied, unmet):
    env = EnergyEnv(island, outage_control="agent")
    initial, _ = env.reset(seed=17)
    _, _, _, _, info = env.step({"battery": index, "grid": 2})
    flows = info["flows"]
    assert initial["battery"].shape == (18,)
    assert "outage_auto_backup" not in info["notes"]
    assert flows["battery_power_applied_kw"] == pytest.approx(applied)
    assert flows["unmet_load_kwh"] == pytest.approx(unmet)
    assert flows["grid_import_kwh"] == flows["grid_export_kwh"] == 0.0
    assert info["reward_terms"]["unmet_load"] == pytest.approx(-20.0 * unmet)
    assert abs(flows["balance_residual_kwh"]) <= simulator.BALANCE_TOL_KWH


def test_island_charging_uses_only_surplus_pv_and_respects_soc(island):
    scenario = replace(island, initial_soc=0.95)
    env = EnergyEnv(scenario, outage_control="agent")
    env.reset(seed=17)
    env.step({"battery": 2, "grid": 2})
    _, _, _, _, info = env.step({"battery": 4, "grid": 2})
    flows = info["flows"]
    assert 0 < flows["battery_charge_kwh"] < 1
    assert flows["soc_after"] == pytest.approx(1.0)
    assert flows["grid_import_kwh"] == flows["grid_export_kwh"] == flows["grid_to_battery_kwh"] == 0
    assert flows["pv_to_battery_kwh"] == pytest.approx(flows["battery_charge_kwh"])
    assert flows["battery_pv_stored_kwh"] == pytest.approx(
        flows["pv_to_battery_kwh"] * env.system_config.battery.charge_efficiency)


def test_configured_and_explicit_backup_remain_available(island):
    for mode, variant, expected in ((None, island, "auto_backup"),
                                    ("auto_backup", replace(island, overrides={"grid": {"outage_auto_backup": False}}),
                                     "auto_backup"),
                                    (None, replace(island, overrides={"grid": {"outage_auto_backup": False}}), "agent")):
        env = EnergyEnv(variant, outage_control=mode)
        env.reset(seed=17)
        _, _, _, _, info = env.step_idle_reference()
        assert env.outage_control == expected
        assert ("outage_auto_backup" in info["notes"]) == (expected == "auto_backup")
        assert info["flows"]["unmet_load_kwh"] == (0.0 if expected == "auto_backup" else 3.0)
        assert info["flows"]["grid_import_kwh"] == info["flows"]["grid_export_kwh"] == 0.0


def test_retired_or_empty_battery_cannot_discharge_during_outage(island):
    cases = (replace(island, initial_soc=0.0),
             replace(island, initial_capacity_fraction=0.8,
                     overrides={"battery": {"eol_policy": "retire_at_eol"}}))
    for scenario in cases:
        env = EnergyEnv(scenario, outage_control="agent")
        env.reset(seed=17)
        _, _, _, _, info = env.step({"battery": 0, "grid": 2})
        assert info["flows"]["battery_discharge_kwh"] == 0.0
        assert info["flows"]["unmet_load_kwh"] == 3.0


def test_invalid_outage_control_is_rejected(island):
    with pytest.raises(ValueError, match="Unknown outage control"):
        EnergyEnv(island, outage_control="unsupported")


def test_all_stress_scenarios_keep_the_benchmark_calendar_held_out():
    expected = set(load_scenario("base_test").days())
    excluded = set(load_scenario("base_train").days()) | set(load_scenario("base_validation").days())
    scenarios = heldout_scenarios(all_heldout=True)
    assert len(scenarios) == 12
    assert {scenario.name for scenario in scenarios} >= {"flat_tariff_test", "spot_export_test", "pv_high_test",
                                                         "battery_reserve_test", "price_volatility_test"}
    assert excluded.intersection(load_scenario("chrono_test").days())
    for scenario in scenarios:
        assert set(scenario.days()) == expected
        assert not set(scenario.days()).intersection(excluded)


def test_action_profile_separates_selected_and_applied_outage_decisions(island):
    class AlwaysCharge:
        def act(self, observation):
            return {"battery": 4, "grid": 2}

    env = EnergyEnv(island, outage_control="agent")
    frame = rollout(env, next(iter(env.episodes)), AlwaysCharge())
    profile = action_profile(frame)
    assert {row["grid_status"] for row in profile} == {"outage"}
    counts = {(row["channel"], row["action"]): row["steps"] for row in profile}
    assert counts["battery", 4] == len(frame)
    assert counts["battery_applied", 2] == 1
    assert counts["battery_applied", 1] == len(frame) - 1


def test_benchmark_bill_pools_import_debits_and_export_revenues():
    env = EnergyEnv("base_test", outage_control="agent", full_blocks=True)
    blocks, summary = evaluate_policy(env, None, starts=list(env.episodes)[:2], include_billing=True)
    assert summary["import_cost_eur"] == pytest.approx(blocks["import_cost_eur"].sum())
    assert summary["export_revenue_eur"] == pytest.approx(blocks["export_revenue_eur"].sum())
    assert summary["net_energy_cost_eur"] == pytest.approx(summary["import_cost_eur"] - summary["export_revenue_eur"])
