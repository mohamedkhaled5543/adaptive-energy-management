"""Two independent online/target network pairs learning from a common reward."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn.functional import smooth_l1_loss

from ..actions import ACTION_COUNTS, AGENTS
from ..observations import FEATURES
from .networks import DuelingQNetwork, mlp


@torch.no_grad()
def double_q_targets(online, target, next_states, rewards, dones, gamma):
    actions = online(next_states).argmax(dim=1, keepdim=True)
    future = target(next_states).gather(1, actions).squeeze(1)
    return rewards + gamma * (~dones) * future


class DoubleDQN(nn.Module):
    def __init__(self, config, device="cpu"):
        super().__init__()
        self.h = config["double_dqn"]
        self.device = torch.device(device)
        width = config["hidden_width"]
        network = {"standard": mlp, "dueling": DuelingQNetwork}[self.h.get("architecture", "standard")]
        self.online = nn.ModuleDict({key: network(len(FEATURES[key]), width, ACTION_COUNTS[key])
                                     for key in AGENTS})
        self.targets = deepcopy(self.online).requires_grad_(False)
        self.to(self.device)
        self.optimizers = {key: torch.optim.Adam(self.online[key].parameters(), lr=self.h["lr"])
                           for key in AGENTS}
        self.gamma = config["gamma"]
        self.gradient_clip = config["gradient_clip"]

    def tensor(self, array, dtype=torch.float32):
        return torch.as_tensor(array, dtype=dtype, device=self.device)

    @torch.no_grad()
    def scores(self, agent, inputs):
        return self.online[agent](self.tensor(inputs)).cpu().numpy()

    def act(self, observation, *, epsilon=0.0, rng=None):
        return {key: int(rng.integers(ACTION_COUNTS[key])) if epsilon and rng.random() < epsilon
                else int(self.scores(key, observation[key]).argmax()) for key in AGENTS}

    def update_targets(self):
        self.targets.load_state_dict(self.online.state_dict())

    def update(self, batch, *, diagnostics=False):
        states, actions, rewards, next_states, dones = batch
        rewards, dones = self.tensor(rewards), self.tensor(dones, torch.bool)
        losses = {}
        for key in AGENTS:
            prediction = self.online[key](self.tensor(states[key])).gather(
                1, self.tensor(actions[key], torch.long).unsqueeze(1)).squeeze(1)
            target = double_q_targets(self.online[key], self.targets[key], self.tensor(next_states[key]),
                                      rewards, dones, self.gamma)
            loss = smooth_l1_loss(prediction, target)
            optimizer = self.optimizers[key]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(self.online[key].parameters(), self.gradient_clip,
                                           error_if_nonfinite=True)
            optimizer.step()
            losses[f"{key}_loss"] = float(loss.item())
            if diagnostics:
                prediction = prediction.detach()
                metrics = torch.stack((prediction.abs().mean(), prediction.abs().max(), target.abs().mean(),
                                       (target - prediction).abs().mean(), norm)).cpu().tolist()
                losses.update({f"{key}_{name}": value for name, value in zip(
                    ("chosen_q_abs_mean", "chosen_q_abs_max", "target_abs_mean", "td_abs_mean",
                     "gradient_norm"), metrics)})
        return losses
