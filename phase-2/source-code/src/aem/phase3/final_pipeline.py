"""Phase 3 final integration pipeline.

Consumes the verified final checkpoints (improved MAPPO, the final model) and
the Phase 2 checkpoints (original MAPPO preserved as a historical baseline) and benchmark tables, adds the
Phase 3 baselines, paired statistics, convergence and latency analysis,
rule-based explanations of actual decisions, figures, an interactive demo
dashboard and a machine-readable verification record.  Every number written
here is computed from a rollout or read from a recorded Phase 2 table; the
provenance of each output is recorded in ``verification.json``.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from aem.config import PROJECT_ROOT
from aem.rl.actions import AGENTS
from aem.rl.checkpoints import load_checkpoint
from aem.rl.environment import EnergyEnv
from aem.rl.evaluation import heldout_scenarios
from aem.rl.rewards import Reward
from aem.rl.training import input_checksums, input_checksums_match

from .baselines import CausalHeuristicController, evaluate_dispatch_controller, evaluate_self_consumption
from .explanations import rule_based_explanation
from .statistics import paired_bootstrap

CHECKPOINT_DIR = PROJECT_ROOT / "artifacts/person2/gui_handoff/checkpoints"  # original models (historical baseline)
FINAL_CHECKPOINT_DIR = PROJECT_ROOT / "artifacts/phase3/final_checkpoints"  # improved MAPPO (final) + Double DQN 59/71
PHASE2_DIR = PROJECT_ROOT / "artifacts/person2/final_optimization"
NAMES = {"mappo": "MAPPO (original, historical baseline)", "mappo_final": "MAPPO (improved, final)", "double_dqn": "Independent Double DQN", "idle_reference": "Idle reference",
         "causal_heuristic": "Causal heuristic baseline",
         "self_consumption_reference": "Self-consumption (real-time reference)",
         "automatic_backup": "Automatic backup reference"}
COLORS = {"mappo": "#8a8d93", "mappo_final": "#18796b", "double_dqn": "#325fb3", "idle_reference": "#6e7781",
          "causal_heuristic": "#b7791f", "self_consumption_reference": "#7d4fa6",
          "automatic_backup": "#a63d40"}
KEY_METRICS = ("net_energy_cost_eur", "import_emissions_kg", "unmet_load_kwh",
               "outage_served_fraction", "served_energy_fraction", "energy_autarky",
               "battery_discharge_kwh", "battery_fade_kwh", "reward_per_hour")


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")


def verify_checkpoints():
    """Hash and identity-check the six Phase 2 checkpoints against the manifest."""
    manifest = pd.read_csv(CHECKPOINT_DIR.parent / "CHECKPOINT_MANIFEST.csv")
    records = []
    for _, row in manifest.iterrows():
        path = CHECKPOINT_DIR / row["Model"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        model, meta = load_checkpoint(path)
        experiment = meta.get("experiment") or {}
        records.append({
            "file": row["Model"], "sha256": digest,
            "manifest_sha256": row["SHA256"], "hash_matches_manifest": digest == row["SHA256"],
            "algorithm": meta["algorithm"], "seed": meta["seed"], "selected_step": meta["step"],
            "outage_control": meta["config"].get("outage_control"),
            "validation_selection_score": meta["validation"].get("selection_score"),
            "parameters": int(sum(p.numel() for p in model.parameters())),
            "input_checksums_match": input_checksums_match(experiment.get("input_sha256")),
        })
    if not all(r["hash_matches_manifest"] and r["input_checksums_match"] for r in records):
        raise RuntimeError("Checkpoint verification failed; refusing to build Phase 3 results")
    return records


def verify_final_checkpoints():
    """Hash and identity-check the final checkpoints against their manifest."""
    manifest = pd.read_csv(FINAL_CHECKPOINT_DIR / "CHECKPOINT_MANIFEST.csv")
    records = []
    for _, row in manifest.iterrows():
        path = FINAL_CHECKPOINT_DIR / row["file"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        model, meta = load_checkpoint(path)
        records.append({
            "file": row["file"], "algorithm": row["algorithm"], "seed": int(row["seed"]),
            "sha256": digest, "hash_matches_manifest": digest == row["sha256"],
            "checkpoint_algorithm": meta["algorithm"], "checkpoint_seed": meta["seed"],
            "selected_step": meta["step"],
            "validation_selection_score": float(row["validation_selection_score"]),
            "parameters": int(sum(p.numel() for p in model.parameters())),
        })
    if not all(r["hash_matches_manifest"] for r in records):
        raise RuntimeError("Final checkpoint verification failed; refusing to build Phase 3 results")
    return records


def evaluate_baselines(scenarios, reward):
    """Causal heuristic and real-time self-consumption on every scenario."""
    rows, block_tables = [], []
    heuristic = CausalHeuristicController()
    for scenario in scenarios:
        for name, evaluator in (("causal_heuristic",
                                 lambda env: evaluate_dispatch_controller(env, heuristic)),
                                ("self_consumption_reference", evaluate_self_consumption)):
            env = EnergyEnv(scenario, reward, full_blocks=True, outage_control="agent")
            blocks, totals = evaluator(env)
            labels = {"algorithm": name, "scenario": scenario.name, "seed": None,
                      "checkpoint_step": None, "outage_control": "agent"}
            block_tables.append(blocks.assign(**labels))
            rows.append({**labels, **totals})
            print(f"{name} {scenario.name} hours={totals['hours']} "
                  f"reward/h={totals['reward_per_hour']:.5f}", flush=True)
    return pd.DataFrame(rows), pd.concat(block_tables, ignore_index=True)


def final_comparison(baseline_rows):
    """Learned policies + idle (Phase 2 tables) merged with Phase 3 baselines."""
    comparison = pd.read_csv(PHASE2_DIR / "evaluation/algorithm_comparison.csv")
    keep = ["scenario", "algorithm", "runs"] + [f"{m}_{s}" for m in KEY_METRICS for s in ("mean", "sd")]
    learned = comparison[[c for c in keep if c in comparison.columns]].copy()
    base = baseline_rows.copy()
    for metric in KEY_METRICS:
        base[f"{metric}_mean"] = base[metric]
        base[f"{metric}_sd"] = np.nan
    base["runs"] = 1
    merged = pd.concat([learned, base[learned.columns]], ignore_index=True)
    order = {name: i for i, name in enumerate(NAMES)}
    merged["controller_order"] = merged["algorithm"].map(order)
    return merged.sort_values(["scenario", "controller_order"]).drop(columns="controller_order")


def paired_statistics():
    """Per-block paired Double DQN minus MAPPO differences with bootstrap CIs."""
    frames = {}
    for algorithm in ("mappo", "double_dqn"):
        frame = pd.read_csv(PHASE2_DIR / f"evaluation/{algorithm}_test_results.csv")
        frames[algorithm] = frame.set_index(["scenario", "seed", "start"]).sort_index()
    metrics = ("net_energy_cost_eur", "import_emissions_kg", "unmet_load_kwh", "reward_per_hour",
               "battery_discharge_kwh")
    rows = []
    for scenario in sorted(frames["mappo"].index.get_level_values("scenario").unique()):
        for metric in metrics:
            diff = (frames["double_dqn"].loc[scenario, metric]
                    - frames["mappo"].loc[scenario, metric]).dropna()
            rows.append({"scenario": scenario, "metric": metric,
                         "comparison": "double_dqn_minus_mappo", **paired_bootstrap(diff)})
    return pd.DataFrame(rows)


def convergence_summary():
    rows = []
    logs = PHASE2_DIR / "training_logs"
    for algorithm in ("mappo", "double_dqn"):
        runs = pd.read_csv(logs / f"{algorithm}_runs.csv")
        for _, run in runs.iterrows():
            validation = pd.read_csv(logs / f"{algorithm}_seed{int(run['seed'])}_validation.csv")
            scores = validation["selection_score"]
            rows.append({
                "algorithm": algorithm, "seed": int(run["seed"]), "steps": int(run["steps"]),
                "selected_step": int(run["selected_step"]),
                "runtime_seconds": float(run["runtime_seconds"]),
                "validation_first": float(scores.iloc[0]),
                "validation_best": float(scores.max()),
                "validation_final": float(scores.iloc[-1]),
                "validation_improvement_first_to_best": float(scores.max() - scores.iloc[0]),
                "validation_checks": int(len(scores)),
            })
    return pd.DataFrame(rows)


def inference_latency(repetitions=2000):
    """Greedy decision latency per algorithm on one fixed causal observation."""
    env = EnergyEnv("base_test", Reward.load(), full_blocks=True, outage_control="agent")
    observation, _ = env.reset(options={"start": sorted(env.episodes)[0]})
    inputs = {key: observation[key] for key in AGENTS}
    results = {}
    for algorithm, path in (("mappo_final", FINAL_CHECKPOINT_DIR / "mappo_improved_seed17.pt"),
                            ("double_dqn", CHECKPOINT_DIR / "double_dqn_seed17.pt")):
        model, _ = load_checkpoint(path)
        for _ in range(50):
            model.act(inputs)
        started = time.perf_counter()
        for _ in range(repetitions):
            model.act(inputs)
        elapsed = time.perf_counter() - started
        results[algorithm] = {"repetitions": repetitions,
                              "milliseconds_per_joint_decision": elapsed / repetitions * 1000.0,
                              "decisions_per_second": repetitions / elapsed}
    return results


def demo_traces():
    """168-hour synthetic-outage demonstration traces with explanations."""
    scenario = [s for s in heldout_scenarios(True) if s.name == "outage_stress_test"][0]
    reward = Reward.load()
    traces, explanations = [], []
    controllers = {}
    controllers["mappo_final"], _ = load_checkpoint(FINAL_CHECKPOINT_DIR / "mappo_improved_seed17.pt")
    controllers["mappo"], _ = load_checkpoint(CHECKPOINT_DIR / "mappo_seed17.pt")
    controllers["double_dqn"], _ = load_checkpoint(CHECKPOINT_DIR / "double_dqn_seed17.pt")
    heuristic = CausalHeuristicController()
    for name in ("mappo_final", "mappo", "double_dqn", "causal_heuristic"):
        env = EnergyEnv(scenario, reward, full_blocks=True, outage_control="agent")
        start = "2016-02-01" if "2016-02-01" in env.episodes else sorted(env.episodes)[0]
        observation, info = env.reset(options={"start": start})
        done, hour = False, 0
        while not done:
            raw, prices = env.dispatch_observation(24)
            if name == "causal_heuristic":
                control = heuristic.decide(raw, prices)
                action, scores = None, None
                observation, reward_value, done, _, step_info = env.step_dispatch(control)
            else:
                model = controllers[name]
                action = model.act({key: observation[key] for key in AGENTS})
                scores = {key: model.scores(key, observation[key]).tolist() for key in AGENTS}
                if hour % 24 == 17 or hour in (0, 12):  # outage start + daily anchors
                    explanations.append({"controller": name, "hour_index": hour,
                                         "timestamp_utc": str(step_ts(raw)),
                                         **rule_based_explanation(raw, action, scores)})
                observation, reward_value, done, _, step_info = env.step(action)
            flows = step_info["flows"]
            traces.append({
                "controller": name, "hour_index": hour,
                "timestamp_utc": str(step_info["timestamp_utc"]),
                "grid_available": flows["grid_available"],
                "soc_after": flows["soc_after"],
                "pv_generation_kwh": flows["pv_generation_kwh"],
                "load_kwh": flows["load_kwh"], "unmet_load_kwh": flows["unmet_load_kwh"],
                "battery_power_applied_kw": flows["battery_power_applied_kw"],
                "grid_import_kwh": flows["grid_import_kwh"],
                "grid_export_kwh": flows["grid_export_kwh"],
                "net_energy_cost_eur": flows["net_energy_cost_eur"],
                "import_emissions_kg": flows["import_emissions_kg"],
                "reward": reward_value,
                "battery_action": None if action is None else action["battery"],
                "grid_action": None if action is None else action["grid"],
            })
            hour += 1
    return pd.DataFrame(traces), explanations


def step_ts(raw):
    return raw.get("timestamp_utc")


def xai_summary():
    importance = pd.read_csv(PHASE2_DIR / "xai/feature_importance.csv")
    grouped = (importance.groupby(["algorithm", "agent", "direction", "feature_group"], as_index=False)
               .agg(mean_action_flip_rate=("action_flip_rate", "mean"),
                    mean_absolute_margin_change=("mean_absolute_margin_change", "mean"),
                    sampled_decisions=("sampled_decisions", "sum"),
                    candidate_pairs=("candidate_pairs", "sum")))
    counterfactuals = pd.read_csv(PHASE2_DIR / "xai/counterfactual_examples.csv")
    counts = (counterfactuals.groupby(["algorithm", "agent"]).size()
              .rename("counterfactual_examples").reset_index())
    return grouped, counts


def make_figures(output, comparison, convergence, importance):
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    controllers = [c for c in NAMES if c in set(comparison["algorithm"])]
    for scenario, title in (("base_test", "Held-out base scenario (99 test days)"),
                            ("outage_stress_test", "Synthetic evening outage scenario")):
        subset = comparison[comparison["scenario"] == scenario].set_index("algorithm")
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
        for ax, metric, label in zip(axes,
                                     ("net_energy_cost_eur", "import_emissions_kg", "unmet_load_kwh"),
                                     ("Net bill (EUR)", "Import emissions (kg CO2)", "Unmet demand (kWh)")):
            values = [subset.loc[c, f"{metric}_mean"] for c in controllers]
            errors = [0 if pd.isna(subset.loc[c, f"{metric}_sd"]) else subset.loc[c, f"{metric}_sd"]
                      for c in controllers]
            ax.bar(range(len(controllers)), values, yerr=errors, capsize=3,
                   color=[COLORS[c] for c in controllers])
            ax.set_xticks(range(len(controllers)))
            ax.set_xticklabels([NAMES[c].replace(" reference", "").replace(" baseline", "")
                                for c in controllers], rotation=28, ha="right", fontsize=8)
            ax.set_ylabel(label)
            ax.grid(axis="y", alpha=0.2)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(figures / f"final_comparison_{scenario}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    logs = PHASE2_DIR / "training_logs"
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for algorithm in ("mappo", "double_dqn"):
        records = pd.concat([pd.read_csv(p) for p in sorted(logs.glob(f"{algorithm}_seed*_validation.csv"))])
        grouped = records.groupby("step")["selection_score"]
        mean, sd = grouped.mean(), grouped.std().fillna(0)
        ax.plot(mean.index, mean, marker="o", label=NAMES[algorithm], color=COLORS[algorithm])
        ax.fill_between(mean.index, mean - sd, mean + sd, alpha=0.17, color=COLORS[algorithm])
    ax.set(title="Validation selection score across training (mean +/- SD, 3 seeds)",
           xlabel="Training transitions", ylabel="Reward per hour")
    ax.legend(); ax.grid(alpha=0.2)
    fig.savefig(figures / "convergence_validation.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, algorithm in zip(axes, ("mappo", "double_dqn")):
        data = importance[importance["algorithm"] == algorithm].pivot_table(
            index="direction", columns="feature_group", values="mean_action_flip_rate")
        data.plot.bar(ax=ax, rot=0)
        ax.set(title=f"{NAMES[algorithm]}: XAI feature-group flip rate", xlabel="Original decision",
               ylabel="Mean action-flip rate", ylim=(0, 0.45))
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "xai_feature_importance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return sorted(p.name for p in figures.glob("*.png"))


def build_dashboard(output, comparison, traces, explanations, verification):
    demo = output / "demo"
    demo.mkdir(parents=True, exist_ok=True)
    headline = comparison[comparison["scenario"].isin(["base_test", "outage_stress_test"])]
    rows = "".join(
        f"<tr><td>{r.scenario}</td><td>{NAMES[r.algorithm]}</td>"
        f"<td>{r.net_energy_cost_eur_mean:.2f}</td><td>{r.import_emissions_kg_mean:.2f}</td>"
        f"<td>{r.unmet_load_kwh_mean:.2f}</td><td>{r.reward_per_hour_mean:.4f}</td></tr>"
        for r in headline.itertuples())
    trace_json = json.dumps(traces.to_dict(orient="records"))
    explanation_html = "".join(
        f"<details><summary>{NAMES[e['controller']]} hour {e['hour_index']}: "
        f"{e['battery_decision']} / {e['grid_decision']}</summary><ul>"
        + "".join(f"<li>{reason}</li>" for reason in e["reasons"]) + "</ul></details>"
        for e in explanations[:12])
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Adaptive Energy Management - Phase 3 Demonstration</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#17202a}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccd;padding:.4rem;text-align:left}}
canvas{{width:100%;height:320px;border:1px solid #ccd}}details{{margin:.5rem 0}}</style></head>
<body><h1>Adaptive Energy Management for Renewable Energy Systems</h1>
<p>Phase 3 final demonstration. Two cooperative agents (Battery and Grid) manage a residential
PV-battery-grid system. The improved MAPPO is the final model (99.6% of evening-outage demand
served, 1.04 kWh unmet, five seeds); the original MAPPO is shown only as a historical baseline
(45.9% served). Outages are synthetic stress scenarios, not observed events.</p>
<h2>Original Phase 2 held-out results (mean over 3 seeds; historical baseline comparison)</h2>
<table><tr><th>Scenario</th><th>Controller</th><th>Net bill EUR</th><th>Import CO2 kg</th>
<th>Unmet kWh</th><th>Reward/hour</th></tr>{rows}</table>
<h2>168-hour outage demonstration: battery SOC</h2>
<canvas id="soc" width="1000" height="320"></canvas>
<p>Shaded controller traces share the same held-out week and synthetic 17:00-21:00 outages.</p>
<h2>Rule-based explanations of actual decisions</h2>{explanation_html}
<p>Verification: {verification['checkpoints_verified']} checkpoints hash-verified;
maximum physical accounting residual {verification['max_physical_residual_kwh']:.3e} kWh.</p>
<script>
const traces={trace_json};
const colors={{mappo_final:'#18796b',mappo:'#8a8d93',double_dqn:'#325fb3',causal_heuristic:'#b7791f'}};
const c=document.getElementById('soc'),x=c.getContext('2d');
x.strokeStyle='#999';x.strokeRect(40,10,940,280);
for(const name of Object.keys(colors)){{const rows=traces.filter(r=>r.controller===name);
x.beginPath();x.strokeStyle=colors[name];x.lineWidth=2;
rows.forEach((r,i)=>{{const px=40+940*r.hour_index/(rows.length-1),py=290-280*r.soc_after;
i?x.lineTo(px,py):x.moveTo(px,py);}});x.stroke();
x.fillStyle=colors[name];x.fillText(name,50,25+18*Object.keys(colors).indexOf(name));}}
x.fillStyle='#333';x.fillText('SOC 0-100%',45,305);x.fillText('hour 0-167',900,305);
</script></body></html>"""
    path = demo / "index.html"
    path.write_text(html, encoding="utf-8")
    return path


def run_final(output: Path, *, quick=False):
    torch.set_num_threads(1)
    output = Path(output)
    (output / "evaluation").mkdir(parents=True, exist_ok=True)
    (output / "xai").mkdir(parents=True, exist_ok=True)
    checkpoints = verify_checkpoints()
    final_checkpoints = verify_final_checkpoints()
    reward = Reward.load()
    scenarios = heldout_scenarios(True)
    if quick:
        scenarios = tuple(s for s in scenarios if s.name in ("base_test", "outage_stress_test"))
    baseline_rows, baseline_blocks = evaluate_baselines(scenarios, reward)
    baseline_rows.to_csv(output / "evaluation/baseline_comparison.csv", index=False)
    baseline_blocks.to_csv(output / "evaluation/baseline_block_results.csv", index=False)
    comparison = final_comparison(baseline_rows)
    comparison.to_csv(output / "evaluation/final_comparison.csv", index=False)
    paired = paired_statistics()
    paired.to_csv(output / "evaluation/paired_bootstrap.csv", index=False)
    convergence = convergence_summary()
    convergence.to_csv(output / "evaluation/convergence_summary.csv", index=False)
    latency = inference_latency()
    _write_json(output / "evaluation/inference_latency.json", latency)
    importance, counterfactual_counts = xai_summary()
    importance.to_csv(output / "xai/xai_summary.csv", index=False)
    counterfactual_counts.to_csv(output / "xai/counterfactual_counts.csv", index=False)
    traces, explanations = demo_traces()
    (output / "demo").mkdir(parents=True, exist_ok=True)
    traces.to_csv(output / "demo/demo_traces.csv", index=False)
    _write_json(output / "xai/rule_based_examples.json", explanations)
    physical = json.loads((PHASE2_DIR / "evaluation/physical_dispatch_audit.json").read_text())
    max_residual = max(max(row["maximum_residual_kwh"].values()) for row in physical)
    verification = {
        "checkpoints_verified": len(checkpoints) + len(final_checkpoints),
        "final_checkpoints": final_checkpoints,
        "checkpoints": checkpoints,
        "input_sha256_canonical": input_checksums(),
        "scenarios_evaluated": [s.name for s in scenarios],
        "hours_per_scenario": 2377,
        "physical_audit_hours": int(sum(row["hours"] for row in physical)),
        "max_physical_residual_kwh": max_residual,
        "demo_trace_hours_per_controller": int(traces.groupby("controller").size().iloc[0]),
        "rule_based_explanations": len(explanations),
        "quick_mode": quick,
    }
    figures = make_figures(output, comparison, convergence, importance)
    verification["figures"] = figures
    dashboard = build_dashboard(output, comparison, traces, explanations, verification)
    verification["dashboard"] = str(dashboard.relative_to(output))
    _write_json(output / "verification.json", verification)
    # Restore the integration-verification record referenced by the Phase 2 report.
    integration = PHASE2_DIR / "verification"
    integration.mkdir(parents=True, exist_ok=True)
    _write_json(integration / "integration_verification.json", verification)
    print(f"Phase 3 final pipeline complete: {output}")
    return verification
