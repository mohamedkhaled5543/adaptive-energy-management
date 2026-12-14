import pytest

from aem.config import PROJECT_ROOT
from aem.rl.advanced_protocol import restricted
from aem.rl.environment import EnergyEnv
from aem.simulator import ControlAction


@pytest.mark.parametrize(("power", "soc", "overrides", "outage", "cause"), [
    (4.0, 0.99, {}, None, "soc_limit_kw"),
    (4.0, 0.50, {"grid": {"import_limit_kw": 0.20}}, None, "grid_import_limit_kw"),
    (-4.0, 0.50, {"grid": {"export_limit_kw": 0.20}, "battery": {"allow_battery_export": True}},
     None, "grid_export_limit_kw"),
    (4.0, 0.50, {}, {"start_hour_local": 0, "duration_h": 4}, "island_source_sink_kw"),
])
def test_stage_c_adjustment_attribution_uses_the_actual_limiting_constraint(
    monkeypatch, power, soc, overrides, outage, cause
):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "scripts/person2"))
    from benchmark_stage_c import ADJUSTMENT_CAUSES, adjustment_attribution

    day = "2016-01-25"
    scenario = restricted("attribution", "validation", [day], initial_soc=soc, overrides=overrides, outage=outage)
    env = EnergyEnv(scenario, full_blocks=True, outage_control="agent")
    env.reset(options={"start": day})
    public, _ = env.dispatch_observation(0)
    command = ControlAction(power, allow_grid_charging=outage is None, allow_export=outage is None)
    _, _, _, _, info = env.step_dispatch(command)
    reasons = adjustment_attribution(public, info["flows"], command, env.system_config, info["notes"])
    assert reasons[cause] > 0
    assert all(reasons[key] == pytest.approx(0.0) for key in ADJUSTMENT_CAUSES if key != cause)
