"""On-policy rollouts and a fixed-size joint replay buffer."""
import numpy as np

from .actions import AGENTS
from .observations import FEATURES


def generalized_advantages(rewards, values, terminated, bootstrap, gamma, lam):
    advantages = np.empty_like(values, dtype=np.float32)
    next_value, carry = bootstrap, 0.0
    for i in range(len(values) - 1, -1, -1):
        continuation = 1.0 - float(terminated[i])
        delta = rewards[i] + gamma * continuation * next_value - values[i]
        carry = delta + gamma * lam * continuation * carry
        advantages[i] = carry
        next_value = values[i]
    return advantages, advantages + values


class RolloutBuffer:
    def __init__(self):
        self.transitions = []

    def append(self, observation, action, reward, done, log_prob, value):
        self.transitions.append((observation, action, reward, done, log_prob, value))

    def drain(self, bootstrap, gamma, lam):
        observations, actions, rewards, dones, log_probs, values = zip(*self.transitions)
        self.transitions.clear()
        advantages, returns = generalized_advantages(rewards, np.asarray(values, dtype=np.float32),
                                                       dones, bootstrap, gamma, lam)
        return ({key: np.stack([obs[key] for obs in observations]) for key in FEATURES},
                {key: np.array([act[key] for act in actions]) for key in AGENTS},
                {key: np.array([prob[key] for prob in log_probs]) for key in AGENTS},
                advantages, returns)

    def __len__(self):
        return len(self.transitions)


class ReplayBuffer:
    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("Replay capacity must be positive")
        self.capacity, self.cursor, self.size = capacity, 0, 0
        self.states = {key: np.empty((capacity, len(FEATURES[key])), dtype=np.float32) for key in AGENTS}
        self.next_states = {key: np.empty_like(value) for key, value in self.states.items()}
        self.actions = {key: np.empty(capacity, dtype=np.int64) for key in AGENTS}
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.dones = np.empty(capacity, dtype=bool)

    def append(self, state, action, reward, next_state, done):
        i = self.cursor
        for key in AGENTS:
            self.states[key][i] = state[key]
            self.next_states[key][i] = next_state[key]
            self.actions[key][i] = action[key]
        self.rewards[i], self.dones[i] = reward, done
        self.cursor = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, count, rng):
        indices = rng.choice(self.size, size=count, replace=False)
        return ({key: self.states[key][indices] for key in AGENTS},
                {key: self.actions[key][indices] for key in AGENTS}, self.rewards[indices],
                {key: self.next_states[key][indices] for key in AGENTS}, self.dones[indices])

    def __len__(self):
        return self.size
