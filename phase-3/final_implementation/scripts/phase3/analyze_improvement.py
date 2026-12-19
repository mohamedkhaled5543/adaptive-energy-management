"""Aggregate improvement-round evidence: experiment table, paired statistics,
figures, and the markdown improvement report. All numbers are read from the
recorded CSV/JSON artifacts; nothing is recomputed from test for selection."""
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aem.phase3.statistics import paired_bootstrap
from run_improvement_evaluation import OUT

REPORT = ROOT / "reports/phase3/improvement/IMPROVEMENT_REPORT.md"
NAMES = {"original_mappo": "MAPPO (original)", "final_mappo": "MAPPO (improved)",
         "original_double_dqn": "Double DQN (original 3 seeds)",
         "final_double_dqn": "Double DQN (5 seeds)",
         "idle_reference": "Idle", "causal_heuristic": "Causal heuristic",
         "self_consumption_reference": "Self-consumption (real-time ref.)"}


def experiment_table():
    rows = []
    for path in sorted(OUT.rglob("summary.json")):
        row = json.loads(path.read_text())
        row["stage"] = path.relative_to(OUT).parts[0]
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "all_training_runs.csv", index=False)
    return frame


def paired_stats(blocks):
    rows = []
    comparisons = (("final_mappo", "original_mappo"), ("final_double_dqn", "final_mappo"),
                   ("final_mappo", "causal_heuristic"), ("final_double_dqn", "causal_heuristic"))
    metrics = ("net_energy_cost_eur", "import_emissions_kg", "unmet_load_kwh",
               "reward_per_hour", "battery_discharge_kwh")
    for scenario in sorted(blocks.scenario.unique()):
        subset = blocks[blocks.scenario == scenario]
        for left, right in comparisons:
            a = subset[subset.controller == left]
            b = subset[subset.controller == right]
            if a.empty or b.empty:
                continue
            # Pair by seed when both have seeds, else broadcast the single baseline.
            if a.seed.notna().all() and b.seed.notna().all():
                merged = a.merge(b, on=["scenario", "seed", "start"], suffixes=("_a", "_b"))
            else:
                merged = a.merge(b, on=["scenario", "start"], suffixes=("_a", "_b"))
            for metric in metrics:
                diff = merged[f"{metric}_a"] - merged[f"{metric}_b"]
                rows.append({"scenario": scenario, "comparison": f"{left}_minus_{right}",
                             "metric": metric, **paired_bootstrap(diff)})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "paired_bootstrap_improvement.csv", index=False)
    return frame


def fmt(value, digits=2):
    return "—" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{value:.{digits}f}"


def comparison_table(summary, scenario):
    subset = summary[summary.scenario == scenario].set_index("controller")
    lines = ["| Controller | Runs | Net bill EUR | CO2 kg | Unmet kWh | Outage served | Reward/h | Discharge kWh |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for controller in NAMES:
        if controller not in subset.index:
            continue
        r = subset.loc[controller]
        lines.append(
            f"| {NAMES[controller]} | {int(r['runs'])} | {fmt(r.net_energy_cost_eur_mean)} ± {fmt(r.net_energy_cost_eur_sd)} "
            f"| {fmt(r.import_emissions_kg_mean,1)} ± {fmt(r.import_emissions_kg_sd,1)} "
            f"| {fmt(r.unmet_load_kwh_mean)} ± {fmt(r.unmet_load_kwh_sd)} "
            f"| {fmt(100*r.outage_served_fraction_mean,1) if pd.notna(r.outage_served_fraction_mean) else '—'}% "
            f"| {fmt(r.reward_per_hour_mean,4)} ± {fmt(r.reward_per_hour_sd,4)} "
            f"| {fmt(r.battery_discharge_kwh_mean,1)} |")
    return "\n".join(lines)


def figures(experiments, robustness, generalization, ablation):
    fig, ax = plt.subplots(figsize=(10, 4.6))
    screen = experiments[experiments.stage.isin(["mappo_screen", "mappo_screen2", "mappo_confirm"])]
    grouped = (screen.groupby(["stage", "label"]).validation_best.agg(["mean", "std"]).reset_index())
    grouped = grouped.sort_values("mean")
    ax.barh([f"{r.label} ({r.stage})" for r in grouped.itertuples()], grouped["mean"],
            xerr=grouped["std"].fillna(0), capsize=3, color="#18796b")
    ax.set_xlabel("Mean best validation selection score (higher is better)")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout(); fig.savefig(OUT / "figures_mappo_experiments.png", dpi=160); plt.close(fig)

    outage = robustness[robustness.scenario.str.contains("outage")].copy()
    pivot = outage.pivot(index="scenario", columns="controller",
                         values="outage_served_fraction_mean") * 100
    keep = [c for c in ("final_mappo", "final_double_dqn", "original_mappo",
                        "causal_heuristic", "idle_reference") if c in pivot]
    fig, ax = plt.subplots(figsize=(11, 6))
    pivot[keep].plot.barh(ax=ax, width=0.75)
    ax.set_xlabel("Outage demand served (%)"); ax.grid(axis="x", alpha=0.2)
    fig.tight_layout(); fig.savefig(OUT / "figures_robustness_outage.png", dpi=160); plt.close(fig)

    if generalization is not None and len(generalization):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for ax, metric, label in zip(axes, ("net_energy_cost_eur_mean", "unmet_load_kwh_mean"),
                                     ("Net bill EUR", "Unmet kWh")):
            pivot = generalization.pivot(index="scenario", columns="controller", values=metric)
            pivot[[c for c in keep if c in pivot]].plot.barh(ax=ax, width=0.75)
            ax.set_xlabel(label); ax.grid(axis="x", alpha=0.2)
        fig.tight_layout(); fig.savefig(OUT / "figures_generalization.png", dpi=160); plt.close(fig)

    if ablation is not None and len(ablation):
        subset = ablation[ablation.scenario == "outage_stress_test"].set_index("variant")
        fig, ax = plt.subplots(figsize=(10, 4.6))
        ax.bar(subset.index, subset.unmet_load_kwh_mean,
               yerr=subset.unmet_load_kwh_std.fillna(0), capsize=3, color="#325fb3")
        ax.set_ylabel("Outage unmet demand (kWh, test, reported once)")
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout(); fig.savefig(OUT / "figures_ablation_outage.png", dpi=160); plt.close(fig)


def main():
    experiments = experiment_table()
    robustness = pd.read_csv(OUT / "robustness_summary.csv")
    blocks = pd.read_csv(OUT / "key_scenario_blocks.csv")
    paired = paired_stats(blocks)
    generalization = (pd.read_csv(OUT / "generalization_summary.csv")
                      if (OUT / "generalization_summary.csv").exists() else None)
    ablation = (pd.read_csv(OUT / "ablation_evaluation_summary.csv")
                if (OUT / "ablation_evaluation_summary.csv").exists() else None)
    figures(experiments, robustness, generalization, ablation)

    confirm = experiments[experiments.stage == "mappo_confirm"].groupby("label").validation_best.agg(["mean", "std", "count"])
    final_mappo = experiments[(experiments.label == "strong_epochs8_outage50")
                              & (experiments.timesteps == 131072)]
    lines = [
        "# Comprehensive improvement report",
        "",
        "Protocol: `PROTOCOL.md` in this folder (pre-registered, with two dated",
        "amendments made before any test use). Test data was never used for",
        "hyperparameter, checkpoint, or configuration selection. Original",
        "checkpoints and tables are preserved and reported alongside new results.",
        "",
        "## 1. MAPPO audit and improvement (validation only)",
        "",
        "Diagnosis: in the original runs actor entropy stayed near its maximum",
        "(battery 1.568/1.609, grid 2.068/2.079), policy loss was ~0, critic loss",
        "averaged 217.6 and pre-clip gradient norm 28.6 against a 0.5 clip. With",
        "one shared optimizer the critic dominated the clipping budget and the",
        "actors barely learned; the original actor learning rate (1e-4) and",
        "4 PPO epochs were also too weak for this reward scale.",
        "",
        "Fix (implementation only; task, agents, reward and evaluation unchanged):",
        "separate actor/critic optimizers with per-group clipping, Huber critic",
        "loss, value weight 0.05, actor LR 1e-3, critic LR 3e-4, entropy 0.005,",
        "rollout 1024, 8 epochs, and 50% synthetic-outage training augmentation.",
        "",
        "Confirmation at 131,072 steps, seeds 17/29/43 (validation selection score):",
        "",
    ]
    for label, row in confirm.iterrows():
        lines.append(f"- `{label}`: mean {row['mean']:.4f} ± {row['std']:.4f} (n={int(row['count'])})")
    lines += [
        "",
        f"Final MAPPO (5 seeds, 131,072 steps): validation mean "
        f"{final_mappo.validation_best.mean():.4f} ± {final_mappo.validation_best.std():.4f}. "
        "Original MAPPO validation mean was -0.818; original Double DQN -0.113.",
        "",
        "## 2. Final test comparison (evaluated once, after selection froze)",
        "",
        "### Base held-out scenario (99 test days)",
        "",
        comparison_table(robustness, "base_test"),
        "",
        "### Synthetic evening outage 17:00-21:00",
        "",
        comparison_table(robustness, "outage_stress_test"),
        "",
        "### Seeded random outage start and duration",
        "",
        comparison_table(robustness, "outage_random_start_duration_test"),
        "",
        "Mean ± SD across seeds; 95% CIs are in `robustness_summary.csv`, paired",
        "per-block bootstrap differences in `paired_bootstrap_improvement.csv`.",
        "Bootstrap intervals describe within-benchmark variability, not population",
        "generalization. Self-consumption is an information-advantaged real-time",
        "reference, not a fair RL comparator.",
        "",
        "## 3. Robustness",
        "",
        "Full table: `robustness_summary.csv` (fixed outages at 00/06/12/17/20h,",
        "durations 1/2/4/8h, seeded random start/duration, initial SOC 20/80%,",
        "aged battery, reserve SOC, PV 50/150%, load 70/130%, flat tariff, spot",
        "export, doubled price volatility, small/large battery, and a combined",
        "aged-battery + low-PV + high-load outage). Figure:",
        "`figures_robustness_outage.png`.",
        "",
    ]
    if ablation is not None:
        lines += ["## 4. Reward ablations (Double DQN, common 65,536-step budget, seeds 17/29)",
                  "",
                  "Policies were selected on validation under their variant reward and",
                  "re-evaluated under the original reward. Test rows are reported once",
                  "and were not used to choose the final policy.",
                  ""]
        for scenario in ("base_validation", "outage_validation", "base_test", "outage_stress_test"):
            subset = ablation[ablation.scenario == scenario].set_index("variant")
            lines += [f"### {scenario}", "",
                      "| Variant | Reward/h | Bill EUR | CO2 kg | Unmet kWh | Discharge kWh |",
                      "|---|---:|---:|---:|---:|---:|"]
            for variant, r in subset.iterrows():
                lines.append(f"| {variant} | {fmt(r.reward_per_hour_mean,4)} | {fmt(r.net_energy_cost_eur_mean)} "
                             f"| {fmt(r.import_emissions_kg_mean,1)} | {fmt(r.unmet_load_kwh_mean)} "
                             f"| {fmt(r.battery_discharge_kwh_mean,1)} |")
            lines.append("")
    if generalization is not None:
        lines += ["## 5. Generalization (zero-shot, no retraining)", "",
                  "CoSSMic residential3 and residential6 were built with the same",
                  "Phase 1 pipeline (own PV/import/export meters, same prices, carbon,",
                  "tariff and battery; household-specific quality filtering and split).",
                  "Configuration generalization (battery size/power, PV/load scale) is",
                  "in the robustness table.", ""]
        for scenario in sorted(generalization.scenario.unique()):
            lines += [f"### {scenario}", "", comparison_table(generalization, scenario), ""]
    lines += [
        "## 6. XAI and demo",
        "",
        "Per-feature context-matched substitution importance, nearest",
        "counterfactuals, and worked explanations of actual decisions:",
        "`xai_per_feature_importance.csv`, `xai_counterfactuals.csv`,",
        "`xai_worked_examples.json`, `figures_xai_per_feature.png`. Interactive",
        "dashboard: `Phase3_Demo_Dashboard.html` (controller/scenario switching,",
        "hour scrubber, SOC/flow chart, per-decision explanation).",
        "",
        "## 7. Limitations that remain",
        "",
        "- Outages are synthetic; random timing/duration reduces schedule",
        "  memorization but cannot replace real outage data.",
        "- Three households in one German region and period; no other climate,",
        "  tariff regime, or hardware was tested.",
        "- Five seeds improve, but do not eliminate, seed uncertainty.",
        "- Battery actions remain five discrete levels; no forecasting model.",
        "- Reward weights remain design choices; ablations quantify sensitivity.",
        "- Simulation results do not establish safety or optimality on hardware.",
        "",
    ]
    REPORT.write_text("\n".join(lines))
    print("wrote", REPORT)
    print(paired[paired.scenario.isin(["base_test", "outage_stress_test"])].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
