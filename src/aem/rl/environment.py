"""Gymnasium environment with a shared transition and cooperative reward."""
from dataclasses import asdict, replace
from datetime import date, timedelta

import gymnasium as gym
import numpy as np

from aem.config import deep_update
from aem.scenarios import Scenario, load_scenario
from aem.simulator import OBSERVATION_KEYS, ORACLE_KEYS, ControlAction
from .actions import ACTION_COUNTS, AGENTS, decode_actions
from .observations import FEATURES, LAG, encode
from .rewards import Reward


class EnergyEnv(gym.Env):
    """Policies receive their own vectors. Post-action accounting is in Gymnasium info."""

    metadata = {"render_modes": []}

    def __init__(self, scenario: str | Scenario, reward: Reward | None = None, *,
                 max_episode_days: int | None = None, full_blocks: bool = False,
                 training_outage=None, outage_probability=0.0, outage_control: str | None = None):
        self.scenario = load_scenario(scenario) if isinstance(scenario, str) else scenario
        self.reward = reward if reward is not None else Reward.load()
        self.scenario = replace(self.scenario, overrides=deep_update(self.scenario.overrides, {
            "battery": {"degradation_cost_method": self.reward.degradation_method},
        }))
        if max_episode_days is not None and max_episode_days <= 0:
            raise ValueError("max_episode_days must be positive")
        if full_blocks and max_episode_days is not None:
            raise ValueError("Choose either full blocks or an explicit episode length")
        if not 0 <= outage_probability <= 1 or (outage_probability and
                (training_outage is None or self.scenario.split != "train")):
            raise ValueError("Random outage augmentation requires a training split and an outage schedule")
        self.outage_probability = outage_probability
        self._normal_sim = self.scenario.make_simulator(expose_oracle=False, outage_control=outage_control)
        self._outage_sim = (replace(self.scenario, outage=training_outage).make_simulator(
                            expose_oracle=False, outage_control=outage_control)
                            if outage_probability else None)
        self._sim = self._normal_sim
        self._days = frozenset(self.scenario.days())
        self._episodes = {}
        for block in self.scenario.contiguous_blocks():
            size = len(block) if full_blocks else (max_episode_days or self.scenario.days_per_episode)
            for index in range(0, len(block), size):
                self._episodes[block[index]] = min(size, len(block) - index)
        if not self._episodes:
            raise ValueError("Scenario has no eligible episodes")
        self.action_space = gym.spaces.Dict({agent: gym.spaces.Discrete(count)
                                             for agent, count in ACTION_COUNTS.items()})
        self.observation_space = gym.spaces.Dict({
            agent: gym.spaces.Box(-2.0, 2.0, (len(keys),), dtype=np.float32)
            for agent, keys in FEATURES.items()
        })
        self._raw = None

    @property
    def episodes(self):
        return dict(self._episodes)

    @property
    def system_config(self):
        return self._normal_sim.cfg

    @property
    def simulator(self):
        """Active simulator, for labelled real-time reference controllers only.

        Learned policies never receive this object; they act on the causal
        observation vectors returned by reset()/step().
        """
        return self._sim

    @property
    def outage_control(self):
        return self._normal_sim.outage_control

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        start = (options or {}).get("start")
        if start is None:
            start = self.np_random.choice(tuple(self._episodes)).item()
        if start not in self._episodes:
            raise ValueError(f"Start {start!r} is outside the configured episode partition")
        self._sim = (self._outage_sim if self._outage_sim is not None
                     and self.np_random.random() < self.outage_probability else self._normal_sim)
        nominal = self.system_config.battery.usable_capacity_kwh
        self._raw = self._sim.reset(local_date=start, n_days=self._episodes[start],
                                    initial_soc=self.scenario.initial_soc,
                                    initial_capacity_kwh=self.scenario.initial_capacity_fraction * nominal)
        self._initial_usable = self._sim.battery.usable_ac_energy_kwh
        previous_day = (date.fromisoformat(start) - timedelta(days=1)).isoformat()
        if previous_day not in self._days:
            self._raw.update(dict.fromkeys(LAG, float("nan")))
        return self._encode(), {"start": start, "days": self._episodes[start], "horizon": self._sim.horizon,
                                "synthetic_outage": bool(self.scenario.outage) or self._sim is self._outage_sim}

    def _encode(self):
        if set(ORACLE_KEYS).intersection(self._raw):
            raise RuntimeError("Oracle observations are prohibited")
        return encode(self._raw)

    def step(self, action):
        if self._raw is None or self._sim.done:
            raise RuntimeError("Reset required before stepping")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid joint action: {action!r}")
        return self._transition(decode_actions(action, self._raw), {key: int(action[key]) for key in AGENTS})

    def step_idle_reference(self):
        """Evaluate the Person 1 information-matched idle reference."""
        from aem.reference_dispatch import idle_policy
        if self._raw is None or self._sim.done:
            raise RuntimeError("Reset required before stepping")
        return self._transition(idle_policy(self._sim, self._raw), None)

    def dispatch_observation(self, horizon):
        """Copy public hourly signals and already published prices for a classical controller."""
        if self._raw is None or self._sim.done:
            raise RuntimeError("An active episode is required")
        return ({key: self._raw[key] for key in OBSERVATION_KEYS},
                tuple(self._sim.known_prices_ahead(horizon)))

    def step_dispatch(self, control):
        """Apply a classical controller command through the same plant and reward."""
        if self._raw is None or self._sim.done:
            raise RuntimeError("An active episode is required")
        if not isinstance(control, ControlAction):
            raise TypeError("Expected a ControlAction")
        return self._transition(control, None)

    def _transition(self, control, selected_actions):
        result = self._sim.step(control)
        flows = result.flows
        delta = flows["battery_usable_ac_energy_kwh"] - self._initial_usable if result.done else 0.0
        reward, terms = self.reward.calculate(flows, result.info["notes"],
                                              terminal_inventory_delta_ac_kwh=delta)
        self._raw = result.observation
        return self._encode(), reward, result.done, False, {
            **result.info, "flows": flows, "control": asdict(control), "actions": selected_actions,
            "reward_terms": terms, "agent_rewards": dict.fromkeys(AGENTS, reward),
        }
