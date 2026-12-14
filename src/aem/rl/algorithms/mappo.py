"""Multi-agent PPO with decentralized actors and one centralized critic."""
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn.functional import huber_loss, mse_loss

from ..actions import ACTION_COUNTS, AGENTS
from ..observations import FEATURES
from .networks import mlp


def clipped_policy_loss(log_prob, old_log_prob, advantages, clip):
    ratio = (log_prob - old_log_prob).exp()
    clipped = ratio.clamp(1.0 - clip, 1.0 + clip)
    return -torch.minimum(ratio * advantages, clipped * advantages).mean()


class MAPPO(nn.Module):
    def __init__(self, config, device="cpu"):
        super().__init__()
        self.h = config["mappo"]
        self.device = torch.device(device)
        width = config["hidden_width"]
        self.actors = nn.ModuleDict({key: mlp(len(FEATURES[key]), width, ACTION_COUNTS[key])
                                     for key in AGENTS})
        self.critic = mlp(len(FEATURES["critic"]), width, 1)
        for actor in self.actors.values():
            nn.init.orthogonal_(actor[-1].weight, gain=0.01)
            nn.init.zeros_(actor[-1].bias)
        self.to(self.device)
        # Optional separate actor/critic optimizers. The original single-optimizer
        # configuration remains the default for checkpoint compatibility. Separate
        # optimizers prevent the large critic loss (returns include a 20/kWh unmet
        # penalty) from dominating the shared gradient clipping budget and
        # starving the actors, which the Phase 3 audit found in the original runs
        # (actor entropy stayed near its maximum for all of training).
        if "actor_lr" in self.h or "critic_lr" in self.h:
            self.actor_optimizer = torch.optim.Adam(
                self.actors.parameters(), lr=self.h.get("actor_lr", self.h["lr"]))
            self.critic_optimizer = torch.optim.Adam(
                self.critic.parameters(), lr=self.h.get("critic_lr", self.h["lr"]))
            self.optimizer = None
        else:
            self.optimizer = torch.optim.Adam(self.parameters(), lr=self.h["lr"])
            self.actor_optimizer = self.critic_optimizer = None
        self.gradient_clip = config["gradient_clip"]
        self.value_loss = {"mse": mse_loss, "huber": huber_loss}[self.h.get("critic_loss", "mse")]

    def tensor(self, array, dtype=torch.float32):
        return torch.as_tensor(array, dtype=dtype, device=self.device)

    @torch.no_grad()
    def scores(self, agent, inputs):
        return self.actors[agent](self.tensor(inputs)).cpu().numpy()

    @torch.no_grad()
    def act(self, observation):
        return {key: int(self.scores(key, observation[key]).argmax()) for key in AGENTS}

    @torch.no_grad()
    def sample(self, observation):
        actions, log_probs = {}, {}
        for key in AGENTS:
            distribution = Categorical(logits=self.actors[key](self.tensor(observation[key])))
            action = distribution.sample()
            actions[key] = int(action.item())
            log_probs[key] = float(distribution.log_prob(action).item())
        return actions, log_probs, self.value(observation)

    @torch.no_grad()
    def value(self, observation):
        return float(self.critic(self.tensor(observation["critic"])).item())

    def update(self, batch, rng, *, detailed=False):
        obs, actions, log_probs, advantages, returns = batch
        obs = {key: self.tensor(value) for key, value in obs.items()}
        actions = {key: self.tensor(value, torch.long) for key, value in actions.items()}
        log_probs = {key: self.tensor(value) for key, value in log_probs.items()}
        advantages, returns = self.tensor(advantages), self.tensor(returns)
        if detailed:
            old_value_errors = advantages
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        count = len(advantages)
        names = ("policy_loss", "value_loss", "entropy", "gradient_norm",
                 "battery_policy_loss", "grid_policy_loss", "battery_entropy", "grid_entropy")
        totals = torch.zeros(len(names), device=self.device)
        extra = torch.zeros(6, device=self.device) if detailed else None
        samples = 0
        for _ in range(self.h["epochs"]):
            permutation = rng.permutation(count)
            for start in range(0, count, self.h["batch_size"]):
                indices = self.tensor(permutation[start:start + self.h["batch_size"]], torch.long)
                policy_losses, entropies, log_ratios = [], [], []
                for key in AGENTS:
                    dist = Categorical(logits=self.actors[key](obs[key][indices]))
                    new_log_prob = dist.log_prob(actions[key][indices])
                    policy_losses.append(clipped_policy_loss(
                        new_log_prob, log_probs[key][indices],
                        advantages[indices], self.h["clip"]))
                    entropies.append(dist.entropy().mean())
                    if detailed:
                        log_ratios.append(new_log_prob.detach() - log_probs[key][indices])
                policy_loss = torch.stack(policy_losses).mean()
                entropy = torch.stack(entropies).mean()
                values = self.critic(obs["critic"][indices]).squeeze(-1)
                value_loss = self.value_loss(values, returns[indices])
                loss = policy_loss + self.h["value_weight"] * value_loss - self.h["entropy"] * entropy
                optimizers = ((self.optimizer,) if self.optimizer is not None
                              else (self.actor_optimizer, self.critic_optimizer))
                for optimizer in optimizers:
                    optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if detailed:
                    actor_norm, critic_norm = (
                        torch.linalg.vector_norm(torch.stack([parameter.grad.detach().norm() for parameter in module.parameters()]))
                        for module in (self.actors, self.critic)
                    )
                    ratios = [value.exp() for value in log_ratios]
                    kl = [(ratio - 1 - log_ratio).mean() for ratio, log_ratio in zip(ratios, log_ratios)]
                    clip_fraction = [(ratio.sub(1).abs() > self.h["clip"]).float().mean() for ratio in ratios]
                    extra += len(indices) * torch.stack((actor_norm, critic_norm, *kl, *clip_fraction))
                if self.optimizer is not None:
                    gradient_norm = nn.utils.clip_grad_norm_(
                        self.parameters(), self.gradient_clip, error_if_nonfinite=True)
                else:
                    actor_norm = nn.utils.clip_grad_norm_(
                        self.actors.parameters(), self.gradient_clip, error_if_nonfinite=True)
                    critic_norm = nn.utils.clip_grad_norm_(
                        self.critic.parameters(), self.gradient_clip, error_if_nonfinite=True)
                    gradient_norm = torch.sqrt(actor_norm ** 2 + critic_norm ** 2)
                for optimizer in optimizers:
                    optimizer.step()
                totals += len(indices) * torch.stack(
                    (policy_loss, value_loss, entropy, gradient_norm, *policy_losses, *entropies)).detach()
                samples += len(indices)
        result = dict(zip(names, (totals / samples).cpu().tolist()))
        if detailed:
            result.update(zip(("actor_gradient_norm", "critic_gradient_norm", "battery_approx_kl",
                               "grid_approx_kl", "battery_clip_fraction", "grid_clip_fraction"),
                              (extra / samples).cpu().tolist()))
            with torch.no_grad():
                return_variance = returns.var(unbiased=False).item()
                if return_variance > 1e-8:
                    new_errors = returns - self.critic(obs["critic"]).squeeze(-1)
                    result["explained_variance_before"] = 1 - old_value_errors.var(unbiased=False).item() / return_variance
                    result["explained_variance_after"] = 1 - new_errors.var(unbiased=False).item() / return_variance
        return result
