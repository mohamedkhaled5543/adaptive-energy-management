"""Strengthened XAI for the final policies: per-feature context-matched
substitution importance, nearest counterfactuals, and rule-based explanations
of actual decisions (before / during / after a synthetic outage)."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from aem.phase3.explanations import rule_based_explanation
from aem.rl.actions import AGENTS, action_label
from aem.rl.checkpoints import load_checkpoint
from aem.rl.environment import EnergyEnv
from aem.rl.observations import FEATURES
from aem.rl.rewards import Reward
from aem.rl.xai import _candidate_sets
from run_improvement_evaluation import final_mappo_paths, OUT, ORIGINAL


def collect_decisions(model, scenario_name, reward):
    env = EnergyEnv(scenario_name, reward, full_blocks=True, outage_control="agent")
    decisions = []
    for start in sorted(env.episodes):
        observation, _ = env.reset(options={"start": start})
        done = False
        while not done:
            raw, _ = env.dispatch_observation(24)
            action = model.act({k: observation[k] for k in AGENTS})
            decisions.append((observation, action, raw, scenario_name))
            observation, _, done, _, _ = env.step(action)
    return decisions


def per_feature_importance(model, decisions, algorithm, seed, samples=160, neighbors=16):
    rng = np.random.default_rng(seed)
    rows, counterfactuals = [], []
    for agent in AGENTS:
        keys = FEATURES[agent]
        matrix = np.stack([d[0][agent] for d in decisions])
        actions = np.array([d[1][agent] for d in decisions])
        grid_col = keys.index("grid_available")
        # Stratify: half connected, half outage decisions where available.
        chosen = []
        for value in (1.0, 0.0):
            eligible = np.flatnonzero(matrix[:, grid_col] == value)
            take = min(samples // 2, len(eligible))
            if take:
                chosen.extend(rng.choice(eligible, size=take, replace=False).tolist())
        subset = np.array(chosen)
        point_scores = model.scores(agent, matrix[subset])
        assert np.array_equal(point_scores.argmax(axis=1), actions[subset])
        for feature_index, feature in enumerate(keys):
            flips, margin_changes, pairs = [], [], 0
            for row, original_scores in zip(subset, point_scores):
                candidates, donors = _candidate_sets(matrix, keys, row, [feature_index], neighbors)
                if not len(candidates):
                    continue
                scores = model.scores(agent, candidates)
                alternative = scores.argmax(axis=1)
                original = actions[row]
                rivals = np.arange(scores.shape[1]) != original
                margin = original_scores[original] - original_scores[rivals].max()
                new_margin = scores[:, original] - scores[:, rivals].max(axis=1)
                flips.append(float((alternative != original).mean()))
                margin_changes.append(float(np.abs(new_margin - margin).mean()))
                pairs += len(candidates)
                distances = np.abs(candidates[:, feature_index] - matrix[row, feature_index])
                flipped = np.flatnonzero(alternative != original)
                if len(flipped):
                    i = flipped[np.argmin(distances[flipped])]
                    counterfactuals.append({
                        "algorithm": algorithm, "seed": seed, "agent": agent,
                        "feature": feature, "decision_index": int(row),
                        "scenario": decisions[row][3],
                        "grid_available": float(matrix[row, grid_col]),
                        "original_value_normalized": float(matrix[row, feature_index]),
                        "counterfactual_value_normalized": float(candidates[i, feature_index]),
                        "normalized_distance": float(distances[i]),
                        "original_decision": action_label(agent, int(original)),
                        "alternative_decision": action_label(agent, int(alternative[i])),
                        "original_margin": float(margin),
                        "alternative_margin": float(new_margin[i]),
                    })
            rows.append({"algorithm": algorithm, "seed": seed, "agent": agent,
                         "feature": feature, "sampled_decisions": len(subset),
                         "candidate_pairs": pairs,
                         "action_flip_rate": float(np.mean(flips)) if flips else None,
                         "mean_absolute_margin_change": (float(np.mean(margin_changes))
                                                         if margin_changes else None)})
    # Keep the nearest counterfactual per algorithm/agent/feature.
    cf = pd.DataFrame(counterfactuals)
    if len(cf):
        cf = (cf.sort_values("normalized_distance")
                .groupby(["algorithm", "agent", "feature"], as_index=False).first())
    return pd.DataFrame(rows), cf


def worked_examples(model, algorithm, reward):
    """Actual decisions at 16:00 (before), 17:00/19:00 (during), 21:00 (after)."""
    env = EnergyEnv("outage_stress_test", reward, full_blocks=True, outage_control="agent")
    start = sorted(env.episodes)[len(env.episodes) // 2]
    observation, _ = env.reset(options={"start": start})
    examples, done = [], False
    while not done:
        raw, _ = env.dispatch_observation(24)
        action = model.act({k: observation[k] for k in AGENTS})
        if raw["hour_of_day"] in (12, 16, 17, 19, 20, 21):
            scores = {k: model.scores(k, observation[k]).tolist() for k in AGENTS}
            examples.append({"algorithm": algorithm, "episode_start": start,
                             "timestamp_local": str(raw["timestamp_local"]),
                             **rule_based_explanation(raw, action, scores)})
        observation, _, done, _, _ = env.step(action)
    return examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mappo-package", required=True)
    args = parser.parse_args()
    reward = Reward.load()
    models = {
        "final_mappo": load_checkpoint(final_mappo_paths(args.mappo_package)[17])[0],
        "final_double_dqn": load_checkpoint(ORIGINAL / "double_dqn_seed17.pt")[0],
        "original_mappo": load_checkpoint(ORIGINAL / "mappo_seed17.pt")[0],
    }
    importance_frames, cf_frames, examples = [], [], []
    for name, model in models.items():
        decisions = (collect_decisions(model, "base_test", reward)
                     + collect_decisions(model, "outage_stress_test", reward))
        importance, cf = per_feature_importance(model, decisions, name, seed=17)
        importance_frames.append(importance)
        cf_frames.append(cf)
        examples.extend(worked_examples(model, name, reward))
        print(name, "decisions", len(decisions), "counterfactuals", len(cf), flush=True)
    importance = pd.concat(importance_frames, ignore_index=True)
    importance.to_csv(OUT / "xai_per_feature_importance.csv", index=False)
    pd.concat(cf_frames, ignore_index=True).to_csv(OUT / "xai_counterfactuals.csv", index=False)
    (OUT / "xai_worked_examples.json").write_text(json.dumps(examples, indent=2, default=str) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True)
    for ax, agent in zip(axes, AGENTS):
        subset = importance[importance.agent == agent]
        pivot = subset.pivot(index="feature", columns="algorithm", values="action_flip_rate")
        pivot = pivot.loc[pivot.max(axis=1).sort_values().index]
        pivot.plot.barh(ax=ax, width=0.75)
        ax.set_title(f"{agent} agent: per-feature action flip rate")
        ax.set_xlabel("flip rate under context-matched substitution")
        ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "figures_xai_per_feature.png", dpi=160)
    print("done")


if __name__ == "__main__":
    main()
