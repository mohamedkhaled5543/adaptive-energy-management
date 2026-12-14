import json

import numpy as np
import pytest

from aem.rl.actions import ACTION_COUNTS
from aem.rl.environment import EnergyEnv
from aem.rl.evaluation import evaluate_policy, rollout, summarize
from aem.rl.observations import FEATURES
from aem.rl.xai import explain


class TestScorePolicy:
    __test__ = False

    def scores(self, agent, matrix):
        load = matrix[:, FEATURES[agent].index("load_prev_kwh")]
        scores = np.full((len(matrix), ACTION_COUNTS[agent]), -10.0)
        scores[:, 0] = 0.23 - load
        scores[:, -1] = load - 0.23
        return scores

    def act(self, obs):
        return {key: int(self.scores(key, value[None, :]).argmax()) for key, value in obs.items()}


def test_energy_summary_pooling_and_sensitivity():
    env = EnergyEnv("base_test")
    starts = list(env.episodes)[:2]
    blocks, totals = evaluate_policy(env, None, starts=starts)
    assert len(blocks) == 2
    assert totals["hours"] == blocks["hours"].sum()
    assert totals["net_energy_cost_eur"] == pytest.approx(blocks["net_energy_cost_eur"].sum())
    assert totals["served_energy_fraction"] == 1.0
    assert totals["battery_fade_kwh"] == 0.0
    frame = rollout(env, starts[0], TestScorePolicy())
    result = summarize(frame, env.system_config.battery)
    assert result["degradation_capacity_loss_value_eur"] == pytest.approx(result["degradation_cost_eur"])
    assert result["degradation_replacement_over_lifetime_throughput_eur"] == pytest.approx(
        result["degradation_cost_eur"] * 5)


def test_xai_counterfactual_actions_replay_and_support():
    env = EnergyEnv("base_test")
    decisions = []
    model = TestScorePolicy()
    evaluate_policy(env, model, starts=list(env.episodes)[:8],
                    on_decision=lambda obs, action: decisions.append((obs, action)))
    importance, examples = explain(model, decisions, algorithm="test_policy", seed=5)
    assert not importance.empty and not examples.empty
    assert importance["action_flip_rate"].dropna().between(0, 1).all()
    for row in examples.itertuples():
        names = FEATURES[row.agent]
        original = json.loads(row.original_observation)
        alternative = json.loads(row.alternative_observation)
        matrices = np.array([[item[key] for key in names] for item in (original, alternative)])
        assert model.scores(row.agent, matrices).argmax(axis=1).tolist() == [
            row.original_action, row.alternative_action]
        assert row.original_action != row.alternative_action
        assert original["grid_available"] == alternative["grid_available"]
        assert original["hour_of_day_sin"] == alternative["hour_of_day_sin"]
        changed = [key for key in names if original[key] != alternative[key]]
        donor = decisions[row.donor_index][0][row.agent]
        assert all(alternative[key] == donor[names.index(key)] for key in changed)
