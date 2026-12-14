"""Behavioral explanations using observed, context-matched feature substitutions."""
import json

import numpy as np
import pandas as pd

from .actions import ACTION_COUNTS, AGENTS, action_label
from .observations import FEATURES, FEATURE_GROUPS


def _action_direction(agent, action):
    if agent == "grid":
        return "grid"
    if action < 2:
        return "discharge"
    return "idle" if action == 2 else "charge"


def _candidate_sets(matrix, keys, row, changed, limit):
    """Keep hour/grid status fixed and use nearby seasons and unchanged features."""
    cols = {key: i for i, key in enumerate(keys)}
    hour = [cols["hour_of_day_sin"], cols["hour_of_day_cos"]]
    season = [cols["day_of_year_sin"], cols["day_of_year_cos"]]
    grid = cols["grid_available"]
    point = matrix[row]
    different = np.any(matrix[:, changed] != point[changed], axis=1)
    same_hour = np.all(matrix[:, hour] == point[hour], axis=1)
    seasonal_distance = np.linalg.norm(matrix[:, season] - point[season], axis=1)
    # A unit-circle chord of 1 corresponds to about two calendar months.
    matches = np.flatnonzero(different & same_hour & (matrix[:, grid] == point[grid]) &
                             (seasonal_distance <= 1.0))
    kept = np.setdiff1d(np.arange(len(keys)), changed)
    distance = np.linalg.norm(matrix[np.ix_(matches, kept)] - point[kept], axis=1)
    matches = matches[np.argsort(distance, kind="stable")[:limit]]
    candidates = np.repeat(point[None, :], len(matches), axis=0)
    candidates[:, changed] = matrix[np.ix_(matches, changed)]
    return candidates, matches


def explain(model, decisions, *, algorithm, seed, samples_per_direction=64, neighbors=24,
            examples_per_direction=8):
    """Explain greedy actions logged on actual base-test trajectories."""
    if not decisions:
        raise ValueError("XAI requires decisions from a trained policy rollout")
    rng = np.random.default_rng(seed)
    importance, examples = [], []
    for agent in AGENTS:
        keys = FEATURES[agent]
        matrix = np.stack([obs[agent] for obs, _ in decisions])
        actions = np.array([action[agent] for _, action in decisions])
        directions = np.array([_action_direction(agent, action) for action in actions])
        expected = ("charge", "discharge", "idle") if agent == "battery" else ("grid",)
        groups = {group: [keys.index(key) for key in names if key in keys]
                  for group, names in FEATURE_GROUPS.items()}
        for direction in expected:
            eligible = np.flatnonzero(directions == direction)
            subset = rng.choice(eligible, size=min(samples_per_direction, len(eligible)), replace=False)
            point_scores = model.scores(agent, matrix[subset]) if len(subset) else np.empty(
                (0, ACTION_COUNTS[agent]))
            if not np.array_equal(point_scores.argmax(axis=1), actions[subset]):
                raise RuntimeError("Logged decision disagrees with model replay")
            outcomes = {group: [] for group in groups}
            flips = []
            for row, original_scores in zip(subset, point_scores):
                original = actions[row]
                options = []
                for group, changed in groups.items():
                    candidates, donors = _candidate_sets(matrix, keys, row, changed, neighbors)
                    if not len(candidates):
                        continue
                    scores = model.scores(agent, candidates)
                    alternative = scores.argmax(axis=1)
                    alters = alternative != original
                    # Original-action margin against its best competitor.
                    rivals = np.arange(scores.shape[1]) != original
                    margin = original_scores[original] - original_scores[rivals].max()
                    new_margin = scores[:, original] - scores[:, rivals].max(axis=1)
                    outcomes[group].append((float(alters.mean()), float(np.abs(new_margin - margin).mean()),
                                            len(candidates)))
                    distances = np.linalg.norm(candidates[:, changed] - matrix[row, changed], axis=1)
                    for i in np.flatnonzero(alters):
                        options.append((float(distances[i]), group, candidates[i], int(alternative[i]),
                                        int(donors[i]), float(margin), float(new_margin[i])))
                if options:
                    distance, group, alternative_obs, alternative, donor, margin, new_margin = min(
                        options, key=lambda item: item[0])
                    original_obs = dict(zip(keys, matrix[row].astype(float).tolist()))
                    alternative_obs = dict(zip(keys, alternative_obs.astype(float).tolist()))
                    flips.append({"algorithm": algorithm, "seed": seed, "agent": agent,
                                  "direction": direction, "decision_index": int(row), "donor_index": donor,
                                  "changed_group": group, "normalized_l2": distance,
                                  "original_action": int(original), "alternative_action": alternative,
                                  "original_decision": action_label(agent, original),
                                  "alternative_decision": action_label(agent, alternative),
                                  "original_margin": margin, "alternative_margin": new_margin,
                                  "original_observation": json.dumps(original_obs),
                                  "alternative_observation": json.dumps(alternative_obs)})
            for group, results in outcomes.items():
                importance.append({
                    "algorithm": algorithm, "seed": seed, "agent": agent, "direction": direction,
                    "feature_group": group, "features": "|".join(keys[i] for i in groups[group]),
                    "rollout_decisions": len(eligible), "sampled_decisions": len(subset),
                    "decisions_with_candidates": len(results),
                    "candidate_pairs": sum(item[2] for item in results),
                    "action_flip_rate": float(np.mean([item[0] for item in results])) if results else None,
                    "mean_absolute_margin_change": float(np.mean([item[1] for item in results])) if results else None,
                    "decisions_with_any_counterfactual": len(flips),
                })
            examples.extend(sorted(flips, key=lambda item: item["normalized_l2"])[:examples_per_direction])
    return pd.DataFrame(importance), pd.DataFrame(examples, columns=(
        "algorithm", "seed", "agent", "direction", "decision_index", "donor_index", "changed_group",
        "normalized_l2", "original_action", "alternative_action", "original_decision",
        "alternative_decision", "original_margin", "alternative_margin", "original_observation",
        "alternative_observation",
    ))
