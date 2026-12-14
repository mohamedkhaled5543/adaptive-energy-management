"""Versioned, device-independent model selection checkpoints."""
from pathlib import Path

import torch

from .algorithms.double_dqn import DoubleDQN
from .algorithms.mappo import MAPPO

ALGORITHMS = {"mappo": MAPPO, "double_dqn": DoubleDQN}
FORMAT_VERSION = 2


def save_checkpoint(path, model, algorithm, config, reward_config, seed, step, validation, *, experiment=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    payload = {"version": FORMAT_VERSION, "algorithm": algorithm, "config": config,
               "reward_config": reward_config, "seed": seed, "step": step,
               "validation": validation, "experiment": experiment, "model": model.state_dict()}
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path, device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload["version"] not in (1, FORMAT_VERSION):
        raise ValueError("Unsupported Phase 2 checkpoint format")
    model = ALGORITHMS[payload["algorithm"]](payload["config"], device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, {key: value for key, value in payload.items() if key != "model"}
