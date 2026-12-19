"""Phase 3 tests: baselines, explanations, statistics, reproducibility."""
import hashlib

import numpy as np
import pytest

from aem.phase3.baselines import CausalHeuristicController, evaluate_dispatch_controller
from aem.phase3.explanations import rule_based_explanation
from aem.phase3.statistics import paired_bootstrap
from aem.rl.environment import EnergyEnv
from aem.rl.rewards import Reward
from aem.rl.training import input_checksums, input_checksums_match


def _observation(**overrides):
    observation = {
        "soc": 0.5, "max_charge_kw": 5.0, "max_discharge_kw": 5.0,
        "pv_prev_kwh": 0.0, "load_prev_kwh": 1.0,
        "import_price_eur_per_kwh": 0.30, "export_price_eur_per_kwh": 0.12,
        "grid_available": True, "hour_of_day": 18,
    }
    observation.update(overrides)
    return observation


def test_heuristic_discharges_during_outage_and_never_exports():
    control = CausalHeuristicController().decide(
        _observation(grid_available=False, pv_prev_kwh=0.0, load_prev_kwh=2.0), [])
    assert control.battery_power_kw < 0
    assert control.allow_export is False
    assert control.allow_grid_charging is False


def test_heuristic_charges_from_pv_surplus_without_grid_charging():
    control = CausalHeuristicController().decide(
        _observation(pv_prev_kwh=4.0, load_prev_kwh=1.0), [0.3] * 24)
    assert control.battery_power_kw > 0
    assert control.allow_grid_charging is False


def test_heuristic_grid_charges_only_at_cheap_published_price():
    controller = CausalHeuristicController()
    prices = list(np.linspace(0.20, 0.40, 24))
    cheap = controller.decide(_observation(import_price_eur_per_kwh=0.20), prices)
    expensive = controller.decide(
        _observation(import_price_eur_per_kwh=0.40, soc=0.9), prices)
    assert cheap.allow_grid_charging is True and cheap.battery_power_kw > 0
    assert expensive.allow_grid_charging is False


def test_heuristic_rollout_is_physically_consistent():
    env = EnergyEnv("outage_stress_test", Reward.load(), full_blocks=True, outage_control="agent")
    blocks, totals = evaluate_dispatch_controller(
        env, CausalHeuristicController(), starts=[sorted(env.episodes)[0]])
    assert totals["hours"] == blocks["hours"].sum() > 0
    assert totals["max_balance_residual_kwh"] <= 1e-9
    assert 0.0 <= totals["outage_served_fraction"] <= 1.0


def test_rule_based_explanation_covers_both_agents_and_margin():
    explanation = rule_based_explanation(
        _observation(grid_available=False), {"battery": 0, "grid": 2},
        {"battery": [2.0, 1.0, 0.0, -1.0, -2.0], "grid": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]})
    assert explanation["battery_decision"] == "max_discharge"
    assert explanation["score_margins"]["battery"] == pytest.approx(1.0)
    assert any("outage" in reason for reason in explanation["reasons"])
    assert "does not prove" in explanation["caveat"]


def test_paired_bootstrap_is_deterministic_and_brackets_mean():
    differences = [-3.0, -1.0, 0.5, 2.0, 4.0]
    first = paired_bootstrap(differences, resamples=2000)
    second = paired_bootstrap(differences, resamples=2000)
    assert first == second
    assert first["ci_low"] <= first["mean_difference"] <= first["ci_high"]
    assert first["pairs"] == 5


def test_input_checksums_accept_legacy_crlf_hashes():
    canonical = input_checksums()
    assert input_checksums_match(canonical)
    # A legacy Windows checkout hashed CRLF bytes; simulate by re-deriving one
    # variant from the canonical content of a config file.
    from aem.config import DEFAULT_SYSTEM_CONFIG, PROJECT_ROOT
    content = DEFAULT_SYSTEM_CONFIG.read_bytes().replace(b"\r\n", b"\n")
    legacy = dict(canonical)
    legacy[DEFAULT_SYSTEM_CONFIG.relative_to(PROJECT_ROOT).as_posix()] = hashlib.sha256(
        content.replace(b"\n", b"\r\n")).hexdigest()
    assert input_checksums_match(legacy)
    broken = dict(canonical)
    broken[next(iter(broken))] = "0" * 64
    assert not input_checksums_match(broken)


def test_mappo_separate_actor_critic_optimizers_update():
    import copy
    import numpy as np
    from aem.config import load_yaml
    from aem.rl.algorithms.mappo import MAPPO
    from aem.rl.observations import FEATURES
    from aem.rl.actions import AGENTS, ACTION_COUNTS
    config = load_yaml("configs/person2/final_optimization.yaml")
    config["mappo"].update(actor_lr=3e-4, critic_lr=1e-3, critic_loss="huber", value_weight=0.05)
    model = MAPPO(config)
    assert model.optimizer is None
    before = {k: v.detach().clone() for k, v in model.actors.state_dict().items()}
    rng = np.random.default_rng(0)
    count = 256
    batch = (
        {k: rng.normal(size=(count, len(FEATURES[k]))).astype(np.float32) for k in FEATURES},
        {k: rng.integers(0, ACTION_COUNTS[k], count) for k in AGENTS},
        {k: np.full(count, -1.5, dtype=np.float32) for k in AGENTS},
        rng.normal(size=count).astype(np.float32),
        rng.normal(size=count).astype(np.float32),
    )
    result = model.update(batch, rng)
    assert np.isfinite(list(result.values())).all()
    assert any(not np.allclose(before[k].numpy(), v.detach().numpy())
               for k, v in model.actors.state_dict().items())


def test_custom_outage_mask_and_household_loader():
    import numpy as np
    import pandas as pd
    from dataclasses import replace
    from aem.data.loaders import load_household
    from aem.scenarios import load_scenario
    base = load_scenario("base_test")
    scenario = replace(base, name="custom_mask",
                       outage_mask_fn=lambda idx: np.ones(len(idx), dtype=bool))
    sim = scenario.make_simulator(outage_control="agent")
    obs = sim.reset(local_date=sorted(base.days())[0], n_days=1)
    assert obs["grid_available"] is False or obs["grid_available"] == False
    frame = load_household(household="DE_KN_residential3")
    assert {"pv_kwh", "grid_import_kwh", "grid_export_kwh"} <= set(frame.columns)
    assert frame["pv_kwh"].notna().sum() > 1000
