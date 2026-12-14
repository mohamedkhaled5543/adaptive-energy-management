from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import aem.simulator as simulator
from aem.scenarios import load_scenario
from aem.rl.actions import ACTION_COUNTS, GRID_CATALOG, decode_actions
from aem.rl.environment import EnergyEnv
from aem.rl.observations import FEATURES, LAG, USED_KEYS, encode
from aem.rl.rewards import Reward


def test_gymnasium_contract():
    check_env(EnergyEnv("base_train"), skip_render_check=True)


def test_observation_bounds_dimensions_and_missingness():
    env = EnergyEnv("base_train")
    start = next(iter(env.episodes))
    observation, info = env.reset(options={"start": start})
    assert info["days"] >= 1
    assert env.observation_space.contains(observation)
    for key, names in FEATURES.items():
        assert len(names) == len(observation[key])
        for lag in LAG:
            assert observation[key][names.index(lag)] == 0
            assert observation[key][names.index(f"{lag}_missing")] == 1
    encoded, _, _, _, transitions = env.step({"battery": 2, "grid": 0})
    for lag, actual in zip(LAG, ("pv_generation_kwh", "load_kwh", "carbon_intensity_kg_per_kwh")):
        values = encoded["critic"]
        assert values[FEATURES["critic"].index(lag)] == pytest.approx(transitions["flows"][actual] / LAG[lag])
        assert values[FEATURES["critic"].index(f"{lag}_missing")] == 0


@pytest.mark.parametrize("index,power", [(0, -3.0), (1, -1.5), (2, 0), (3, 1.0), (4, 2.0)])
def test_battery_action_sign_and_limits(index, power):
    raw = {"max_charge_kw": 2.0, "max_discharge_kw": 3.0, "grid_available": True}
    assert decode_actions({"battery": index, "grid": 0}, raw).battery_power_kw == power


def test_grid_catalog_matches_supported_controls():
    raw = {"max_charge_kw": 2, "max_discharge_kw": 3, "grid_available": True}
    for index, (curtailment, grid_charge, export) in enumerate(GRID_CATALOG):
        action = decode_actions({"battery": 1, "grid": index}, raw)
        assert action.pv_curtailment == curtailment
        assert action.allow_grid_charging is grid_charge
        assert action.allow_export is export
    assert len(set(GRID_CATALOG)) == ACTION_COUNTS["grid"]


def test_joint_decisions_change_outcome_and_share_reward():
    env = EnergyEnv("base_train")
    start = next(iter(env.episodes))
    env.reset(options={"start": start})
    _, _, _, _, limited = env.step({"battery": 4, "grid": 0})
    env.reset(options={"start": start})
    _, reward, _, _, enabled = env.step({"battery": 4, "grid": 2})
    assert enabled["flows"]["grid_to_battery_kwh"] > limited["flows"]["grid_to_battery_kwh"]
    assert enabled["agent_rewards"] == {"battery": reward, "grid": reward}
    assert enabled["actions"] == {"battery": 4, "grid": 2}
    assert reward == sum(enabled["reward_terms"].values())
    assert enabled["reward_terms"]["degradation"] == -enabled["flows"]["degradation_cost_eur"]


def test_outage_reliability_and_energy_invariants():
    env = EnergyEnv("outage_stress_test")
    _, episode = env.reset(seed=42)
    env.action_space.seed(42)
    counts = 0
    prior = None
    for step in range(episode["horizon"]):
        _, reward, done, truncated, info = env.step(env.action_space.sample())
        f = info["flows"]
        assert not truncated and done == (step == episode["horizon"] - 1)
        assert abs(f["balance_residual_kwh"]) <= simulator.BALANCE_TOL_KWH
        assert 0 <= f["soc_after"] <= 1
        assert f["battery_charge_kwh"] * f["battery_discharge_kwh"] == 0
        assert f["grid_import_kwh"] * f["grid_export_kwh"] == 0
        if prior is not None:
            assert f["soc_before"] == prior["soc_after"]
            assert f["battery_capacity_kwh"] <= prior["battery_capacity_kwh"]
        prior = f
        if not f["grid_available"]:
            counts += 1
            assert f["grid_import_kwh"] == f["grid_export_kwh"] == info["control"]["pv_curtailment"] == 0
            assert "outage_auto_backup" in info["notes"]
            assert info["reward_terms"]["unmet_load"] == pytest.approx(-20 * f["unmet_load_kwh"])
            assert info["reward_terms"]["infeasibility"] == 0
        assert np.isfinite(reward)
    assert counts > 0
    with pytest.raises(RuntimeError):
        env.step({"battery": 2, "grid": 0})


def test_no_oracle_or_unapproved_inputs():
    assert USED_KEYS <= set(simulator.OBSERVATION_KEYS)
    assert not USED_KEYS.intersection(simulator.ORACLE_KEYS)
    env = EnergyEnv("base_train")
    env.reset(seed=42)
    assert not env._sim.expose_oracle
    raw = env._sim.observe()
    normal = encode(raw)
    altered = encode(raw | dict.fromkeys(simulator.ORACLE_KEYS, 1e9))
    for key in FEATURES:
        np.testing.assert_array_equal(normal[key], altered[key])


def test_mutating_unrealized_actuals_cannot_change_inputs(monkeypatch):
    real_window = simulator.window
    env = EnergyEnv("base_train", max_episode_days=3)
    start = next(iter(env.episodes))
    action = {"battery": 2, "grid": 0}
    initial, _ = env.reset(options={"start": start})
    after_first, _, _, _, _ = env.step(action)
    after_second, _, _, _, _ = env.step(action)

    def mutated_window(timestamp, n_hours):
        frame = real_window(timestamp, n_hours).copy()
        if n_hours > 1:
            for key in ("pv_kwh", "load_kwh", "carbon_intensity_kg_per_kwh"):
                frame.loc[frame.index[1:], key] += 0.4
        return frame

    monkeypatch.setattr(simulator, "window", mutated_window)
    changed_initial, _ = env.reset(options={"start": start})
    changed_first, _, _, _, _ = env.step(action)
    changed_second, _, _, _, _ = env.step(action)
    for key in FEATURES:
        np.testing.assert_array_equal(initial[key], changed_initial[key])
        np.testing.assert_array_equal(after_first[key], changed_first[key])
        assert not np.array_equal(after_second[key], changed_second[key])


def test_training_partitions_never_reach_other_splits_or_gaps():
    train = EnergyEnv("base_train", max_episode_days=7)
    days = set(load_scenario("base_train").days())
    blocked = set(load_scenario("base_validation").days()) | set(load_scenario("base_test").days())
    covered = []
    for start, count in train.episodes.items():
        covered += [(date.fromisoformat(start) + timedelta(days=i)).isoformat() for i in range(count)]
    assert days == set(covered) and len(days) == len(covered)
    assert not days.intersection(blocked)
    with pytest.raises(ValueError):
        train.reset(options={"start": min(blocked)})
    with pytest.raises(ValueError):
        EnergyEnv("base_test", training_outage={"start_hour_local": 17}, outage_probability=0.5)


def test_accounting_change_is_monetary_only():
    reward = Reward.load()
    alternate = replace(reward, degradation_method="replacement_over_lifetime_throughput")
    a, b = EnergyEnv("base_train", reward), EnergyEnv("base_train", alternate)
    a.reset(seed=1)
    b.reset(seed=1)
    for _ in range(20):
        _, _, _, _, info_a = a.step({"battery": 0, "grid": 0})
        _, _, _, _, info_b = b.step({"battery": 0, "grid": 0})
        flows_a, flows_b = info_a["flows"].copy(), info_b["flows"].copy()
        wear_a = flows_a.pop("degradation_cost_eur")
        wear_b = flows_b.pop("degradation_cost_eur")
        assert flows_a == flows_b
        assert wear_b == pytest.approx(wear_a * 5)


def test_reset_and_trajectory_reproducible():
    env = EnergyEnv("base_train", max_episode_days=3)
    runs = []
    for _ in range(2):
        initial, info = env.reset(seed=4)
        runs.append((initial, info, [env.step({"battery": 3, "grid": 2})[1:] for _ in range(10)]))
    for key in FEATURES:
        np.testing.assert_array_equal(runs[0][0][key], runs[1][0][key])
    assert runs[0][1:] == runs[1][1:]
