"""Feed-forward networks for decentralized actors and value estimators."""
from torch import nn


def mlp(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.Tanh(),
                         nn.Linear(width, width), nn.Tanh(), nn.Linear(width, outputs))


class DuelingQNetwork(nn.Module):
    """Shared features with separate state-value and centered action-advantage heads."""

    def __init__(self, inputs, width, outputs):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(inputs, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh())
        self.value = nn.Linear(width, 1)
        self.advantage = nn.Linear(width, outputs)

    def forward(self, inputs):
        features = self.features(inputs)
        advantage = self.advantage(features)
        return self.value(features) + (advantage - advantage.mean(dim=-1, keepdim=True))
