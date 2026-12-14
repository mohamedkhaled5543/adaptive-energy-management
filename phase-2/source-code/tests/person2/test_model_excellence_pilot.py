from dataclasses import replace
from functools import partial

import numpy as np
import pytest

from aem.dataset import load_hourly
from aem.model_excellence import CausalForecast, forecast_dispatch, mpc_decision, reserve_rule, solve_mpc
from aem.rl.advanced_protocol import restricted
from aem.rl.environment import EnergyEnv
from aem.simulator import ControlAction

DAY = "2016-01-25"


def test_future_actuals_and_unposted_prices_cannot_change_decision():
    env = EnergyEnv(restricted("causality", "validation", [DAY, "2016-01-26"]), full_blocks=True,
                    outage_control="agent")
    env.reset(options={"start": DAY})
    env.step_dispatch(ControlAction())
    public, posted = env.dispatch_observation(36)
    assert np.isnan(posted[-1])
    hourly = load_hourly()
    prediction = CausalForecast(hourly).predict(public, posted, 0)
    solver = partial(solve_mpc, time_limit_seconds=5.0)
    first = mpc_decision(public, prediction, env.system_config, solver)
    assert first[1] == "solved"

    # Exclude the published portion of the tariff and leave the current availability signal intact.
    sim = env._normal_sim
    sim.pv._series[sim.t:] += 10
    sim.demand._series[sim.t:] += 10
    sim.grid.ci = sim.grid.ci.copy()
    sim.grid.ci[sim.t:] += 10
    sim.grid.available[sim.t + 1:] = False
    sim.grid.import_price[sim.t + 23:] += 10
    env._raw = sim.observe()
    distorted = hourly.copy()
    distorted.loc[distorted.index >= public["timestamp_utc"], ["pv_kwh", "load_kwh"]] += 10
    new_public, new_posted = env.dispatch_observation(36)
    new_prediction = CausalForecast(distorted).predict(new_public, new_posted, 0)
    for key in prediction.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(prediction, key), getattr(new_prediction, key))
    assert mpc_decision(new_public, new_prediction, env.system_config, solver)[:2] == first[:2]


@pytest.mark.parametrize("connected", (True, False))
@pytest.mark.parametrize("power, grid_charge", ((4.0, True), (4.0, False), (-4.0, False)))
def test_forecast_dispatch_matches_the_plant_for_identical_inputs(connected, power, grid_charge):
    scenario = restricted("projection", "validation", [DAY], initial_soc=0.45, initial_capacity_fraction=0.8,
                          overrides={"grid": {"import_limit_kw": 1.0, "export_limit_kw": 1.0},
                                     "battery": {"self_discharge_per_hour": 0.001}})
    if not connected:
        scenario = replace(scenario, outage={"start_hour_local": 0, "duration_h": 4})
    env = EnergyEnv(scenario, full_blocks=True, outage_control="agent")
    env.reset(options={"start": DAY})
    public, _ = env.dispatch_observation(1)
    # In this test only, provide perfect inputs to validate the forecast model against the plant.
    truth = env._normal_sim.ground_truth()
    predicted = forecast_dispatch(np.array([public["battery_energy_kwh"]]),
                                  np.array([public["battery_capacity_kwh"]]), np.array([power]),
                                  np.array([grid_charge]), truth["oracle_pv_kwh"], truth["oracle_load_kwh"],
                                  connected, env.system_config)
    _, _, _, _, info = env.step_dispatch(ControlAction(power, allow_grid_charging=grid_charge,
                                                       allow_export=connected))
    keys = ("battery_energy_after_kwh", "battery_capacity_kwh", "grid_import_kwh", "grid_export_kwh",
            "unmet_load_kwh", "pv_curtailed_kwh", "battery_discharge_kwh")
    np.testing.assert_allclose(np.concatenate(predicted), [info["flows"][key] for key in keys], atol=1e-9)


def test_repeated_timeout_fallback_matches_rule_in_an_outage():
    scenario = restricted("fallback", "validation", [DAY], outage={"start_hour_local": 0, "duration_h": 4})
    env = EnergyEnv(scenario, full_blocks=True, outage_control="agent")
    env.reset(options={"start": DAY})
    public, posted = env.dispatch_observation(12)
    forecast = CausalForecast(load_hourly()).predict(public, posted, 1)
    immediate_timeout = partial(solve_mpc, time_limit_seconds=0.0)
    first = mpc_decision(public, forecast, env.system_config, immediate_timeout)
    second = mpc_decision(public, forecast, env.system_config, immediate_timeout)
    assert first[:2] == second[:2] == (reserve_rule(public, forecast, env.system_config), "timeout")
    assert not first[0].allow_grid_charging and not first[0].allow_export
