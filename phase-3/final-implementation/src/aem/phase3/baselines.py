"""Transparent non-learning baselines for the Phase 3 final evaluation.

Two references are provided, with deliberately different information sets:

* ``CausalHeuristicController`` uses only information available before the
  hour (previous-hour PV/load, battery state, grid availability and already
  published day-ahead prices) -- the same causal boundary as the RL agents.
* The self-consumption rule in :mod:`aem.reference_dispatch` reacts to the
  current-hour net load, as a local inverter measuring the house bus in real
  time does.  It is an information-advantaged reference and is labelled as
  such wherever it is reported; it is not a fair RL comparator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from aem.rl.evaluation import summarize
from aem.simulator import ControlAction


@dataclass(frozen=True)
class CausalHeuristicController:
    """Reserve-aware, price-aware rule using only causal information.

    Rules, in priority order:
    1. Outage: discharge to cover the expected deficit (previous-hour load
       minus previous-hour PV), or charge from an expected PV surplus.
    2. Expected PV surplus: charge from PV only (no grid charging).
    3. Cheap published price (bottom quartile of known prices ahead) and
       SOC below ``grid_charge_soc_cap``: charge from the grid.
    4. Expensive published price (top quartile) and SOC above
       ``reserve_soc``: discharge to cover the expected deficit.
    5. Otherwise idle.  Export is always allowed; PV is never curtailed.
    """

    reserve_soc: float = 0.35
    grid_charge_soc_cap: float = 0.80
    surplus_threshold_kwh: float = 0.20
    price_horizon_hours: int = 24

    def decide(self, observation: dict, known_prices_ahead) -> ControlAction:
        soc = float(observation["soc"])
        max_charge = float(observation["max_charge_kw"])
        max_discharge = float(observation["max_discharge_kw"])
        pv_prev = observation.get("pv_prev_kwh", float("nan"))
        load_prev = observation.get("load_prev_kwh", float("nan"))
        pv_prev = 0.0 if pv_prev is None or not math.isfinite(pv_prev) else float(pv_prev)
        load_prev = 0.5 if load_prev is None or not math.isfinite(load_prev) else float(load_prev)
        expected_surplus = pv_prev - load_prev
        expected_deficit = max(load_prev - pv_prev, 0.0)

        if not observation["grid_available"]:
            if expected_surplus > self.surplus_threshold_kwh:
                return ControlAction(battery_power_kw=min(expected_surplus, max_charge),
                                     allow_grid_charging=False, allow_export=False)
            return ControlAction(battery_power_kw=-min(max(expected_deficit, 0.5), max_discharge),
                                 allow_grid_charging=False, allow_export=False)

        if expected_surplus > self.surplus_threshold_kwh and max_charge > 0:
            return ControlAction(battery_power_kw=min(expected_surplus, max_charge),
                                 allow_grid_charging=False, allow_export=True)

        price = float(observation["import_price_eur_per_kwh"])
        known = np.asarray([p for p in known_prices_ahead if p is not None and math.isfinite(p)],
                           dtype=float)
        if known.size >= 4:
            cheap, expensive = np.quantile(known, [0.25, 0.75])
        else:
            cheap = expensive = price

        if price <= cheap and soc < self.grid_charge_soc_cap and max_charge > 0:
            return ControlAction(battery_power_kw=0.5 * max_charge,
                                 allow_grid_charging=True, allow_export=True)
        if price >= expensive and soc > self.reserve_soc and expected_deficit > 0:
            return ControlAction(battery_power_kw=-min(expected_deficit, max_discharge),
                                 allow_grid_charging=False, allow_export=True)
        return ControlAction(battery_power_kw=0.0, allow_grid_charging=False, allow_export=True)


def evaluate_dispatch_controller(env, controller, *, starts=None):
    """Roll a classical controller through every episode block of ``env``.

    ``controller`` must expose ``decide(observation, known_prices_ahead)``.
    Returns ``(per_block_frame, pooled_summary)`` using exactly the same
    accounting as the learned-policy evaluation.
    """
    starts = list(env.episodes) if starts is None else starts
    if not starts:
        raise ValueError("Evaluation needs at least one episode")
    frames, blocks = [], []
    for start in starts:
        env.reset(options={"start": start})
        rows, done = [], False
        while not done:
            observation, prices = env.dispatch_observation(controller.price_horizon_hours
                                                          if hasattr(controller, "price_horizon_hours")
                                                          else 24)
            control = controller.decide(observation, prices)
            _, reward, done, _, info = env.step_dispatch(control)
            rows.append({**info["flows"], **info["control"], "reward": reward,
                         "timestamp_utc": info["timestamp_utc"],
                         "battery_action": None, "grid_action": None,
                         "notes": "|".join(info["notes"]),
                         **{f"reward_{key}": value for key, value in info["reward_terms"].items()}})
        frame = pd.DataFrame(rows)
        frames.append(frame)
        blocks.append({"start": start, "days": env.episodes[start],
                       **summarize(frame, env.system_config.battery, include_billing=True)})
    combined = pd.concat(frames, ignore_index=True)
    return pd.DataFrame(blocks), summarize(combined, env.system_config.battery, include_billing=True)


def evaluate_self_consumption(env, *, starts=None):
    """Roll the real-time self-consumption reference through ``env``.

    This controller reads current-hour net load through the simulator, as a
    local inverter does.  It is reported only as an information-advantaged
    reference, never as an information-matched comparator for the RL agents.
    """
    from aem.reference_dispatch import self_consumption_policy

    starts = list(env.episodes) if starts is None else starts
    if not starts:
        raise ValueError("Evaluation needs at least one episode")
    frames, blocks = [], []
    for start in starts:
        observation, _ = env.reset(options={"start": start})
        rows, done = [], False
        while not done:
            control = self_consumption_policy(env.simulator, observation)
            observation, reward, done, _, info = env.step_dispatch(control)
            rows.append({**info["flows"], **info["control"], "reward": reward,
                         "timestamp_utc": info["timestamp_utc"],
                         "battery_action": None, "grid_action": None,
                         "notes": "|".join(info["notes"]),
                         **{f"reward_{key}": value for key, value in info["reward_terms"].items()}})
        frame = pd.DataFrame(rows)
        frames.append(frame)
        blocks.append({"start": start, "days": env.episodes[start],
                       **summarize(frame, env.system_config.battery, include_billing=True)})
    combined = pd.concat(frames, ignore_index=True)
    return pd.DataFrame(blocks), summarize(combined, env.system_config.battery, include_billing=True)
