"""Integration tests of the simulator on real data: energy balance and physical constraints."""
import math

import numpy as np
import pandas as pd
import pytest

from aem import ControlAction, EnergySystemSimulator, load_scenario
from aem.config import load_system_config
from aem.reference_dispatch import idle_policy, self_consumption_policy

FLOW_KEYS_NONNEG = ["pv_generation_kwh", "pv_used_kwh", "pv_curtailed_kwh", "load_kwh", "load_served_kwh",
                    "unmet_load_kwh", "battery_charge_kwh", "battery_discharge_kwh", "grid_import_kwh",
                    "grid_export_kwh", "pv_to_load_kwh", "pv_to_battery_kwh", "pv_to_grid_kwh",
                    "battery_to_load_kwh", "battery_to_grid_kwh", "grid_to_load_kwh", "grid_to_battery_kwh"]


def random_policy(seed):
    rng = np.random.default_rng(seed)

    def pol(sim, obs):
        return ControlAction(battery_power_kw=float(rng.uniform(-8, 8)),
                             pv_curtailment=float(rng.choice([0.0, 0.0, 0.0, rng.uniform()])),
                             allow_grid_charging=bool(rng.random() < 0.7), allow_export=bool(rng.random() < 0.9))
    return pol


def check_invariants(h: pd.DataFrame, cfg):
    b = cfg.battery
    assert (h["balance_residual_kwh"].abs() <= 1e-9).all()
    for k in FLOW_KEYS_NONNEG:
        assert (h[k] >= -1e-12).all(), k
    # never simultaneous charge and discharge
    assert ((h["battery_charge_kwh"] > 1e-12) & (h["battery_discharge_kwh"] > 1e-12)).sum() == 0
    # never simultaneous import and export within the model step
    assert ((h["grid_import_kwh"] > 1e-12) & (h["grid_export_kwh"] > 1e-12)).sum() == 0
    # power limits (dt = 1 h)
    assert (h["battery_charge_kwh"] <= b.max_charge_kw + 1e-9).all()
    assert (h["battery_discharge_kwh"] <= b.max_discharge_kw + 1e-9).all()
    # SOC bounds
    assert (h["soc_after"] >= b.soc_min - 1e-9).all() and (h["soc_after"] <= b.soc_max + 1e-9).all()
    # flow attribution closes
    assert np.allclose(h["pv_to_load_kwh"] + h["pv_to_battery_kwh"] + h["pv_to_grid_kwh"], h["pv_used_kwh"], atol=1e-9)
    assert np.allclose(h["pv_to_load_kwh"] + h["battery_to_load_kwh"] + h["grid_to_load_kwh"], h["load_served_kwh"], atol=1e-9)
    assert np.allclose(h["pv_to_battery_kwh"] + h["grid_to_battery_kwh"], h["battery_charge_kwh"], atol=1e-9)
    assert np.allclose(h["grid_to_load_kwh"] + h["grid_to_battery_kwh"], h["grid_import_kwh"], atol=1e-9)
    assert np.allclose(h["pv_to_grid_kwh"] + h["battery_to_grid_kwh"], h["grid_export_kwh"], atol=1e-9)
    # SOC continuity
    assert np.allclose(h["soc_before"].iloc[1:].to_numpy(), h["soc_after"].iloc[:-1].to_numpy(), atol=1e-12)
    # economics consistent with flows
    assert np.allclose(h["import_cost_eur"], h["grid_import_kwh"] * h["import_price_eur_per_kwh"])
    assert np.allclose(h["import_emissions_kg"], h["grid_import_kwh"] * h["carbon_intensity_kg_per_kwh"])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_actions_respect_all_invariants(processed_ready, seed):
    sc = load_scenario("base_train")
    sim = sc.make_simulator()
    rng = np.random.default_rng(seed)
    for d in rng.choice(sc.episode_starts(), size=8, replace=False):
        sc.reset(sim, str(d), initial_soc=float(rng.uniform()))
        pol = random_policy(seed)
        while not sim.done:
            sim.step(pol(sim, sim.observe()))
        check_invariants(sim.history_frame(), sim.cfg)


def test_whole_dataset_battery_storage_energy_conservation(processed_ready):
    """Over a 7-day episode: PV + import = load + export + curtailment + losses + dSOC*E."""
    sc = load_scenario("weekly_train")
    sim = sc.make_simulator()
    h = sim.run(self_consumption_policy, local_date=sc.episode_starts()[10], n_days=7, initial_soc=0.3)
    check_invariants(h, sim.cfg)
    d_storage = h["battery_energy_after_kwh"].iloc[-1] - h["battery_energy_before_kwh"].iloc[0]
    lhs = h["pv_generation_kwh"].sum() + h["grid_import_kwh"].sum()
    rhs = (h["load_served_kwh"].sum() + h["grid_export_kwh"].sum() + h["pv_curtailed_kwh"].sum()
           + h["battery_conversion_loss_kwh"].sum() + h["battery_self_discharge_kwh"].sum() + d_storage)
    assert math.isclose(lhs, rhs, abs_tol=1e-7)


def test_idle_battery_reproduces_measured_net_exchange(processed_ready):
    sim = load_scenario("base_test").make_simulator()
    for d in load_scenario("base_test").days()[:20]:
        h = sim.run(idle_policy, local_date=d)
        meas = sim.data["grid_import_measured_kwh"] - sim.data["grid_export_measured_kwh"]
        model = h["grid_import_kwh"] - h["grid_export_kwh"]
        assert np.allclose(model.to_numpy(), meas.to_numpy(), atol=3.1e-3)  # 0.003 kWh load rounding tolerance
        assert (h["battery_charge_kwh"] == 0).all() and (h["battery_discharge_kwh"] == 0).all()


def test_self_consumption_never_increases_import(processed_ready):
    sc = load_scenario("base_validation")
    sim = sc.make_simulator()
    for d in sc.days()[:15]:
        idle = sim.run(idle_policy, local_date=d, initial_soc=0.0)["grid_import_kwh"].sum()
        sc_imp = sim.run(self_consumption_policy, local_date=d, initial_soc=0.0)["grid_import_kwh"].sum()
        assert sc_imp <= idle + 1e-9


def test_grid_charging_switch(processed_ready):
    sim = load_scenario("base_test").make_simulator()
    d = load_scenario("base_test").days()[0]
    sim.reset(local_date=d, initial_soc=0.2)
    r = sim.step(ControlAction(battery_power_kw=5.0, allow_grid_charging=False))   # night: no PV
    assert r.flows["pv_generation_kwh"] == 0 and r.flows["battery_charge_kwh"] == 0
    r = sim.step(ControlAction(battery_power_kw=5.0, allow_grid_charging=True))
    assert math.isclose(r.flows["battery_charge_kwh"], 5.0) and r.flows["grid_to_battery_kwh"] > 0


def test_battery_export_disabled_by_default(processed_ready):
    sim = load_scenario("base_test").make_simulator()
    sim.reset(local_date=load_scenario("base_test").days()[0], initial_soc=1.0)
    r = sim.step(ControlAction(battery_power_kw=-5.0))
    assert r.flows["battery_discharge_kwh"] <= r.flows["load_kwh"] + 1e-12
    assert r.flows["battery_to_grid_kwh"] == 0.0


def test_export_switch_forces_curtailment(processed_ready):
    sim = load_scenario("base_test").make_simulator()
    sim.reset(local_date="2017-06-14", initial_soc=1.0)
    while sim.observe()["hour_of_day"] != 13:
        sim.step(ControlAction())
    r = sim.step(ControlAction(battery_power_kw=0.0, allow_export=False))
    f = r.flows
    assert f["grid_export_kwh"] == 0.0
    assert math.isclose(f["pv_curtailed_forced_kwh"], max(f["pv_generation_kwh"] - f["load_kwh"], 0.0), abs_tol=1e-12)


def test_voluntary_curtailment(processed_ready):
    sim = load_scenario("base_test").make_simulator()
    sim.reset(local_date="2017-06-14", initial_soc=0.5)
    for _ in range(12):
        sim.step(ControlAction())
    r = sim.step(ControlAction(pv_curtailment=1.0))
    assert r.flows["pv_used_kwh"] == 0.0 and r.flows["pv_curtailed_voluntary_kwh"] == r.flows["pv_generation_kwh"]


def test_outage_serves_load_from_battery_and_records_unmet(processed_ready):
    sc = load_scenario("outage_stress_test")
    sim = sc.make_simulator()
    tot_unmet = 0.0
    for d in sc.days()[:30]:
        sc.reset(sim, d, initial_soc=0.0)
        while not sim.done:
            sim.step(ControlAction(battery_power_kw=0.0))
        h = sim.history_frame()
        check_invariants(h, sim.cfg)
        out = h["grid_available"] == 0
        assert out.sum() >= 3
        assert (h.loc[out, "grid_import_kwh"] == 0).all() and (h.loc[out, "grid_export_kwh"] == 0).all()
        tot_unmet += h["unmet_load_kwh"].sum()
        assert (h.loc[~out, "unmet_load_kwh"] == 0).all()
    assert tot_unmet > 0   # empty battery at start of the day -> some evening load cannot be served


def test_import_limit_binding_creates_unmet_load(processed_ready):
    cfg = load_system_config(overrides={"grid": {"import_limit_kw": 0.2}})
    sim = EnergySystemSimulator(cfg)
    h = sim.run(lambda s, o: ControlAction(battery_power_kw=5.0), local_date="2017-01-10", initial_soc=0.0)
    check_invariants(h, cfg)
    assert (h["grid_import_kwh"] <= 0.2 + 1e-12).all()
    assert h["unmet_load_kwh"].sum() > 0
    # grid charging is dropped before any load is shed
    assert (h.loc[h["unmet_load_kwh"] > 0, "grid_to_battery_kwh"] == 0).all()


def test_invalid_days_are_refused(processed_ready):
    from aem.dataset import load_day_index
    di = load_day_index()
    bad = di.loc[~di["valid"], "local_date"].iloc[0]
    with pytest.raises(ValueError):
        EnergySystemSimulator().reset(local_date=bad)


def test_dst_days_have_correct_length(processed_ready):
    sim = EnergySystemSimulator(require_valid_days=False)
    sim.reset(local_date="2017-03-26")
    assert sim.horizon == 23
    sim.reset(local_date="2017-10-29")
    assert sim.horizon == 25


def test_step_after_done_raises(processed_ready):
    sim = load_scenario("base_test").make_simulator()
    h = sim.run(idle_policy, local_date=load_scenario("base_test").days()[0])
    assert len(h) == sim.horizon
    with pytest.raises(RuntimeError):
        sim.step(ControlAction())


def test_action_validation():
    with pytest.raises(ValueError):
        ControlAction(pv_curtailment=1.5)
    with pytest.raises(ValueError):
        ControlAction(battery_power_kw=float("nan"))


def test_known_prices_respect_auction_publication(processed_ready):
    sim = load_scenario("weekly_train").make_simulator()
    start = load_scenario("weekly_train").episode_starts()[0]
    sim.reset(local_date=start, n_days=7)
    p = sim.known_prices_ahead(48)           # at 00:00 local: only today's 24 h are published
    assert np.isfinite(p[:24]).all() and np.isnan(p[24:]).all()
    for _ in range(14):
        sim.step(ControlAction())
    p = sim.known_prices_ahead(48)           # at 14:00 local: until end of tomorrow (34 h ahead)
    assert np.isfinite(p[:34]).all() and np.isnan(p[34:]).all()


def test_reset_is_deterministic(processed_ready):
    sc = load_scenario("base_train")
    sim = sc.make_simulator()
    d = sc.days()[5]
    a = sim.run(self_consumption_policy, local_date=d)
    b = sim.run(self_consumption_policy, local_date=d)
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------- audit regression tests
def test_default_observation_has_no_oracle_keys(processed_ready):
    """Issue B: the approved observation contains only information available before the hour."""
    from aem.simulator import OBSERVATION_KEYS, ORACLE_KEYS
    sc = load_scenario("base_train")
    sim = sc.make_simulator()
    obs = sc.reset(sim, sc.days()[3])
    assert set(obs) == set(OBSERVATION_KEYS)
    while not sim.done:
        res = sim.step(ControlAction(battery_power_kw=1.0))
        assert set(res.observation) == set(OBSERVATION_KEYS)
        assert not set(ORACLE_KEYS) & set(res.observation)
    assert not any(k.startswith("oracle") for k in obs)


def test_oracle_only_when_declared_and_matches_realised_flows(processed_ready):
    from aem.simulator import OBSERVATION_KEYS, ORACLE_KEYS
    sc = load_scenario("base_train")
    sim = sc.make_simulator(expose_oracle=True)
    obs = sc.reset(sim, sc.days()[3])
    assert set(obs) == set(OBSERVATION_KEYS) | set(ORACLE_KEYS)
    while not sim.done:
        gt = sim.ground_truth()
        f = sim.step(ControlAction()).flows
        assert gt["oracle_pv_kwh"] == f["pv_generation_kwh"] and gt["oracle_load_kwh"] == f["load_kwh"]
        assert gt["oracle_carbon_intensity_kg_per_kwh"] == f["carbon_intensity_kg_per_kwh"]


def test_observation_prev_values_are_strictly_past(processed_ready):
    """pv_prev/load_prev at step t equal the realised flows of step t-1 (never the current hour)."""
    sc = load_scenario("base_validation")
    sim = sc.make_simulator()
    sc.reset(sim, sc.days()[5])
    last = None
    while not sim.done:
        obs = sim.observe()
        if last is not None:
            assert obs["pv_prev_kwh"] == last["pv_generation_kwh"] and obs["load_prev_kwh"] == last["load_kwh"]
        last = sim.step(ControlAction()).flows


def test_prev_values_at_reset_use_valid_previous_hour_only(processed_ready):
    from aem.dataset import load_day_index, load_hourly
    di = load_day_index().set_index("local_date")
    h = load_hourly()
    dates = list(di.index)
    sim = EnergySystemSimulator()
    after_valid = next(d for i, d in enumerate(dates[1:], 1) if di.loc[d, "valid"] and di.loc[dates[i - 1], "valid"])
    after_invalid = next(d for i, d in enumerate(dates[1:], 1) if di.loc[d, "valid"] and not di.loc[dates[i - 1], "valid"])
    obs = sim.reset(local_date=after_valid)
    prev_row = h.loc[sim.index[0] - pd.Timedelta(hours=1)]
    assert obs["pv_prev_kwh"] == prev_row["pv_kwh"] and obs["load_prev_kwh"] == prev_row["load_kwh"]
    obs = sim.reset(local_date=after_invalid)
    assert math.isnan(obs["pv_prev_kwh"]) and math.isnan(obs["load_prev_kwh"])


def test_reference_policy_needs_no_oracle_observation(processed_ready):
    sim = load_scenario("base_test").make_simulator()
    h = sim.run(self_consumption_policy, local_date=load_scenario("base_test").days()[0], initial_soc=0.0)
    assert h["battery_discharge_kwh"].sum() > 0


def test_no_scenario_ever_yields_an_excluded_day(processed_ready):
    """Issue D: excluded days cannot reach training or evaluation through any scenario."""
    from aem import list_scenarios
    from aem.dataset import load_day_index
    di = load_day_index().set_index("local_date")
    for name in list_scenarios():
        sc = load_scenario(name)
        for start in sc.episode_starts():
            for k in range(sc.days_per_episode):
                d = (pd.Timestamp(start) + pd.Timedelta(days=k)).strftime("%Y-%m-%d")
                assert di.loc[d, "valid"], (name, d)
                assert di.loc[d, sc.split_column] == sc.split, (name, d)


def test_contiguous_blocks_partition_the_split(processed_ready):
    sc = load_scenario("base_test")
    blocks = sc.contiguous_blocks()
    flat = [d for b in blocks for d in b]
    assert flat == sc.days()
    for b in blocks:
        gaps = np.diff(pd.to_datetime(b)).astype("timedelta64[D]").astype(int)
        assert (gaps == 1).all()
    for a, b in zip(blocks[:-1], blocks[1:]):
        assert (pd.Timestamp(b[0]) - pd.Timestamp(a[-1])).days > 1
