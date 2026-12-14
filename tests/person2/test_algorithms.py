from dataclasses import asdict

import numpy as np
import pytest
import torch
from torch import nn

from aem.config import load_yaml
from aem.rl.actions import AGENTS
from aem.rl.algorithms.double_dqn import DoubleDQN, double_q_targets
from aem.rl.algorithms.mappo import MAPPO, clipped_policy_loss
from aem.rl.buffers import ReplayBuffer, RolloutBuffer, generalized_advantages
from aem.rl.checkpoints import ALGORITHMS, load_checkpoint, save_checkpoint
from aem.rl.environment import EnergyEnv
from aem.rl.observations import FEATURES
from aem.rl.rewards import Reward
from aem.rl.training import CONFIG_PATH, train


@pytest.fixture
def config():
    torch.set_num_threads(1)
    torch.manual_seed(28)
    return load_yaml(CONFIG_PATH)


def test_gae_bootstrap_and_termination():
    advantages, returns = generalized_advantages([1, 2, 3], np.array([0.5, 1, 2]), [False, True, False],
                                                  4, 0.9, 0.8)
    np.testing.assert_allclose(advantages, [2.12, 1, 4.6], atol=1e-6)
    np.testing.assert_allclose(returns, [2.62, 2, 6.6], atol=1e-6)


def test_clipped_policy_loss_and_gradient():
    log_prob = torch.tensor([1.5, 0.5, 1.1]).log().requires_grad_()
    loss = clipped_policy_loss(log_prob, torch.zeros(3), torch.tensor([2.0, -3.0, 1.0]), 0.2)
    assert loss.item() == pytest.approx(-(2.4 - 2.4 + 1.1) / 3)
    loss.backward()
    np.testing.assert_allclose(log_prob.grad.numpy(), [0.0, 0.0, -1.1 / 3], atol=1e-6)


def test_mappo_decisions_critic_and_finite_parameter_update(config):
    model = MAPPO(config)
    env = EnergyEnv("base_train", max_episode_days=2)
    start = next(start for start, days in env.episodes.items() if days == 2)
    state, _ = env.reset(seed=3, options={"start": start})
    before = {name: tensor.detach().clone() for name, tensor in model.named_parameters()}
    buffer = RolloutBuffer()
    for _ in range(32):
        action, log_prob, value = model.sample(state)
        next_state, reward, done, _, _ = env.step(action)
        buffer.append(state, action, reward, done, log_prob, value)
        state = next_state
    assert model.actors["battery"] is not model.actors["grid"]
    assert model.critic(model.tensor(state["critic"])).shape == (1,)
    batch = buffer.drain(model.value(state), 0.99, 0.95)
    metrics = model.update(batch, np.random.default_rng(4))
    assert all(np.isfinite(value) for value in metrics.values())
    assert len(buffer) == 0
    for prefix in ("critic", "actors.battery", "actors.grid"):
        assert any(not torch.equal(before[name], parameter)
                   for name, parameter in model.named_parameters() if name.startswith(prefix))


def test_double_targets_online_selects_target_evaluates():
    online = nn.Linear(1, 2)
    target = nn.Linear(1, 2)
    with torch.no_grad():
        online.weight.zero_()
        target.weight.zero_()
        online.bias.copy_(torch.tensor([4.0, 1.0]))
        target.bias.copy_(torch.tensor([2.0, 10.0]))
    targets = double_q_targets(online, target, torch.zeros(2, 1), torch.tensor([1.0, 3.0]),
                               torch.tensor([False, True]), 0.5)
    torch.testing.assert_close(targets, torch.tensor([2.0, 3.0]))
    assert not targets.requires_grad


def test_replay_wraparound_and_independent_target_updates(config):
    replay = ReplayBuffer(3)
    env = EnergyEnv("base_train")
    model = DoubleDQN(config)
    state, _ = env.reset(seed=3)
    for i in range(5):
        next_state, _, done, _, _ = env.step({"battery": 2, "grid": 0})
        replay.append(state, {"battery": 2, "grid": 0}, 5.0 + i, next_state, done)
        state = next_state
    batch = replay.sample(3, np.random.default_rng(0))
    assert len(replay) == 3 and sorted(batch[2]) == [7, 8, 9]
    output = model.update(batch)
    assert all(value > 0 for value in output.values())
    for key in AGENTS:
        assert not torch.equal(model.online[key][-1].weight, model.targets[key][-1].weight)
    model.update_targets()
    for key in AGENTS:
        torch.testing.assert_close(model.online[key][-1].weight, model.targets[key][-1].weight)


@pytest.mark.parametrize("algorithm", tuple(ALGORITHMS))
def test_checkpoint_round_trip_preserves_predictions(tmp_path, config, algorithm):
    model = ALGORITHMS[algorithm](config)
    observation, _ = EnergyEnv("base_train").reset(seed=2)
    checkpoint = tmp_path / "policy.pt"
    save_checkpoint(checkpoint, model, algorithm, config, asdict(Reward.load()), 5, 1024, {})
    loaded, payload = load_checkpoint(checkpoint)
    assert payload["step"] == 1024 and payload["seed"] == 5
    for key in AGENTS:
        np.testing.assert_array_equal(model.scores(key, observation[key]), loaded.scores(key, observation[key]))


def test_dueling_checkpoint_keeps_value_and_centered_advantages(tmp_path, config):
    config["double_dqn"]["architecture"] = "dueling"
    model = DoubleDQN(config)
    checkpoint = tmp_path / "dueling.pt"
    save_checkpoint(checkpoint, model, "double_dqn", config, asdict(Reward.load()), 17, 1, {})
    restored, _ = load_checkpoint(checkpoint)
    for key in AGENTS:
        states = torch.randn(4, len(FEATURES[key]))
        network = restored.online[key]
        torch.testing.assert_close(network(states).mean(dim=-1, keepdim=True), network.value(network.features(states)))
        torch.testing.assert_close(network(states), model.online[key](states))
        torch.testing.assert_close(network(states), restored.targets[key](states))


def test_huber_critic_limits_large_residual_gradient(config):
    config["mappo"]["critic_loss"] = "huber"
    model = MAPPO(config)
    prediction = torch.tensor([0.0, 0.0], requires_grad=True)
    model.value_loss(prediction, torch.tensor([0.5, 20.0])).backward()
    torch.testing.assert_close(prediction.grad, torch.tensor([-0.25, -0.5]))


@pytest.mark.parametrize("algorithm", tuple(ALGORITHMS))
def test_seeded_training_replays_parameter_updates(tmp_path, config, algorithm):
    config.update(timesteps=48, validation_interval=48)
    config["double_dqn"].update(warmup=16, batch_size=16)
    paths = [tmp_path / "first", tmp_path / "second"]
    results = [train(algorithm, config, Reward.load(), 17, path, smoke=True) for path in paths]
    models = [load_checkpoint(run["checkpoint"])[0] for _, run in results]
    for key, value in models[0].state_dict().items():
        torch.testing.assert_close(value, models[1].state_dict()[key], rtol=0, atol=0)
    assert results[0][1]["validation_score"] == results[1][1]["validation_score"]
