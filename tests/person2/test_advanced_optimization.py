from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from aem.config import PROJECT_ROOT, load_yaml
from aem.rl import advanced_protocol
from aem.rl.advanced_protocol import TrainingEpisodes, date_partitions, reserved_panel, validation_environments
from aem.rl.checkpoints import load_checkpoint
from aem.rl.rewards import Reward
from aem.rl.training import train

PLAN = PROJECT_ROOT / "configs/person2/advanced_optimization_search.yaml"


def test_chronological_panels_disjoint_and_reproducible():
    plan = load_yaml(PLAN)
    days = date_partitions(plan)
    by_role = [set(values) for values in days.values()]
    assert [len(group) for group in by_role] == [112, 34, 28]
    assert set.union(*by_role) and sum(map(len, by_role)) == len(set.union(*by_role))
    assert max(days["train"]) < min(days["validation"])
    assert max(days["validation"]) < min(days["reserved"])
    settings = plan["reserved_synthetic_profile"]
    panel = reserved_panel(days["reserved"], settings)
    assert panel == reserved_panel(days["reserved"], settings)
    assert all(set(case.days()) <= set(days["reserved"]) for _, case in panel)
    assert all(6 <= case.outage["duration_h"] <= 8 for name, case in panel if name != "connected")
    assert all(case.initial_soc < .25 or case.initial_soc > .8 for name, case in panel if name != "connected")


def test_augmentation_preserves_date_sampling_and_uses_causal_observations():
    plan = load_yaml(PLAN)
    config = load_yaml(PROJECT_ROOT / plan["base_config"])
    days = date_partitions(plan)
    base = {"train_days": days["train"]}
    plain = TrainingEpisodes(config, Reward.load(), base)
    augmented = TrainingEpisodes(config, Reward.load(), base | {"augmentation": plan["training_augmentation"]})
    replay = TrainingEpisodes(config, Reward.load(), base | {"augmentation": plan["training_augmentation"]})
    starts = []
    for index in range(8):
        kwargs = {"seed": 101} if index == 0 else {}
        _, nominal = plain.reset(**kwargs)
        observation, info = augmented.reset(**kwargs)
        again, reference = replay.reset(**kwargs)
        assert info == reference
        assert info["start"] == nominal["start"]
        assert info["start"] in days["train"]
        assert info["synthetic_outage"] == nominal["synthetic_outage"]
        assert augmented.active.scenario == replay.active.scenario
        assert not augmented.active._sim.expose_oracle
        for key in observation:
            np.testing.assert_array_equal(observation[key], again[key])
        starts.append(info["start"])
    assert len(set(starts)) > 1
    validation = validation_environments(config, Reward.load(), days["validation"])
    assert {start for env in validation for start in env.episodes} <= set(days["validation"])


def test_evening_jitter_changes_only_training_outage_start():
    plan = load_yaml(PLAN)
    config = load_yaml(PROJECT_ROOT / plan["base_config"])
    days = date_partitions(plan)
    reward = Reward.load()
    protocol = {"train_days": days["train"]}
    control = TrainingEpisodes(config, reward, protocol | {"outage_start_hours": [17]})
    challenger = TrainingEpisodes(config, reward, protocol | {"outage_start_hours": [16, 17, 18]})
    observed = set()
    for index in range(48):
        kwargs = {"seed": 197} if index == 0 else {}
        _, fixed = control.reset(**kwargs)
        _, jittered = challenger.reset(**kwargs)
        fixed_hour = fixed.pop("outage_start_hour_local")
        hour = jittered.pop("outage_start_hour_local")
        assert fixed == jittered
        assert control.active.system_config == challenger.active.system_config
        if fixed["synthetic_outage"]:
            observed.add(hour)
            assert fixed_hour == 17
            nominal = control.active.scenario.outage
            assert challenger.active.scenario == replace(control.active.scenario,
                                                        outage=nominal | {"start_hour_local": hour})
            fixed_mask = control.active._sim.grid.available
            jittered_mask = challenger.active._sim.grid.available
            assert fixed_mask.sum() == jittered_mask.sum()
        else:
            assert fixed_hour is None and hour is None
            assert control.active.scenario == challenger.active.scenario
    assert observed == {16, 17, 18}


def test_patience_and_guard_keep_an_eligible_checkpoint(tmp_path, monkeypatch):
    plan = load_yaml(PLAN)
    config = load_yaml(PROJECT_ROOT / plan["base_config"])
    config.update(timesteps=16, validation_interval=4)
    days = date_partitions(plan)
    outcome = iter([(0.0, 0.8), (1.0, 0.7), (2.0, 0.7), (3.0, 0.7)])

    def fake_validation(model, envs):
        score, served_fraction = next(outcome)
        return {"outage_served_fraction": served_fraction}, score

    monkeypatch.setattr(advanced_protocol, "validation_score", fake_validation)
    torch.set_num_threads(1)
    protocol = {"train_days": list(days["train"]), "validation_days": list(days["validation"]),
                "minimum_outage_fraction": .79, "common_step": 8,
                "early_stopping": {"earliest_stop": 8, "patience_checks": 2,
                                   "minimum_reward_improvement_per_hour": .005}}
    _, run = train("double_dqn", config, Reward.load(), 101, tmp_path, protocol=protocol)
    assert run["steps"] == 12
    assert run["selected_step"] == 4
    assert load_checkpoint(run["checkpoint"])[1]["validation"]["reliability_eligible"]
    common = tmp_path / "checkpoints/double_dqn_seed101_common.pt"
    assert load_checkpoint(common)[1]["step"] == 8
    rows = pd.read_csv(tmp_path / "training_logs/double_dqn_seed101_episodes.csv")
    assert rows.hours.sum() == run["steps"]


def test_exact_sign_flip_and_finite_pairs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(PROJECT_ROOT / "scripts/person2")))
    from evaluate_advanced_optimization import sign_flip_p

    assert sign_flip_p([1] * 8) == 1 / 256
    assert sign_flip_p([0] * 8) == 1.0
    assert sign_flip_p([-1] * 8) == 1.0
    with pytest.raises(ValueError):
        sign_flip_p([np.nan, 1])


def test_confirmation_cannot_promote_a_reward_win_with_reliability_regression(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "scripts/person2"))
    from evaluate_advanced_optimization import ALGORITHMS, METRICS, confirmation

    plan = load_yaml(PLAN)
    rows, ranking, development = [], [], {}
    for algorithm in ALGORITHMS:
        development[algorithm] = {"development_guard_pass": True, "mean_reward_delta": 0.4}
        ranking.append({"algorithm": algorithm, "variant": "finalist", "reliability_pass": True,
                        "all_checkpoint_guards_pass": True, "mean_reward_delta": 0.4})
        for label in ("existing", "control", "finalist"):
            for seed in plan["stages"]["confirmation"]["seeds"]:
                row = dict.fromkeys(METRICS, 0.0)
                row.update(controller=f"{label}_{algorithm}", condition="joint_stress", seed=seed,
                           outage_served_fraction=0.8, outage_unmet_kwh=20.0, reward_per_hour=-1.0)
                if label == "finalist":
                    row["reward_per_hour"] = -0.6
                    if algorithm == "mappo" and seed == 101:
                        row.update(outage_served_fraction=0.76, outage_unmet_kwh=24.0)
                    else:
                        row.update(outage_served_fraction=0.82, outage_unmet_kwh=18.0)
                rows.append(row)
    gates, paired = confirmation(pd.DataFrame(rows), pd.DataFrame(ranking), development, plan)
    gates = gates.set_index("algorithm")
    assert len(paired) == 16 and gates.reserved_reward_pass.all()
    assert not gates.loc["mappo", "reserved_reliability_pass"]
    assert not gates.loc["mappo", "promote"]
    assert gates.loc["double_dqn", "promote"]
