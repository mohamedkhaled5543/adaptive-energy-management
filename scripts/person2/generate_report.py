"""Render a compact Markdown benchmark directly from recorded experiment summaries."""
import argparse
import json
from pathlib import Path

from _common import ARTIFACT_PATH

NAMES = {"mappo": "MAPPO", "double_dqn": "Independent Double DQN", "idle_reference": "Idle reference"}


def metric(row, key, digits=2, *, percent=False):
    value, sd = row[f"{key}_mean"], row[f"{key}_sd"]
    if value is None:
        return "—"
    if percent:
        value *= 100
        sd = None if sd is None else sd * 100
    text = f"{value:.{digits}f}"
    if sd is not None:
        text += f" ± {sd:.{digits}f}"
    return text + ("%" if percent else "")


def render(summary, physical):
    lines = [
        "# Benchmark results", "",
        "Per-controller totals cover the entire held-out split for each scenario. Learned policies show",
        "three-seed mean ± sample SD for the standard run. The idle reference supplies one run.", "",
        "| Scenario | Controller | Net bill EUR | Import CO₂ kg | Unmet kWh | Served | PV autarky | PV utilization | Reward/hour |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["energy_performance"]:
        entries = (row["scenario"], NAMES[row["algorithm"]], metric(row, "net_energy_cost_eur"),
                   metric(row, "import_emissions_kg"), metric(row, "unmet_load_kwh"),
                   metric(row, "served_energy_fraction", percent=True),
                   metric(row, "energy_autarky", percent=True),
                   metric(row, "pv_utilization_ratio", percent=True), metric(row, "reward_per_hour", 4))
        lines.append("| " + " | ".join(entries) + " |")
    lines.extend(["", "## Paired differences", "",
                  "Entries are Double DQN minus MAPPO for the same scenario and seed.", "",
                  "| Scenario | Net bill EUR | Import CO₂ kg | Unmet kWh | Reward/hour |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for row in summary["paired_performance"]:
        entries = (row["scenario"], metric(row, "net_energy_cost_eur"), metric(row, "import_emissions_kg"),
                   metric(row, "unmet_load_kwh"), metric(row, "reward_per_hour", 4))
        lines.append("| " + " | ".join(entries) + " |")
    lines.extend(["", "## Independent physical audit", "",
                  "| Scenario | Audited hours | Outage hours | Maximum accounting residual kWh |",
                  "| --- | ---: | ---: | ---: |"])
    for row in physical:
        maximum = max(row["maximum_residual_kwh"].values())
        lines.append(f"| {row['scenario']} | {row['hours']} | {row['outage_hours']} | {maximum:.3e} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ARTIFACT_PATH)
    args = parser.parse_args()
    directory = args.output / "evaluation"
    summary = json.loads((directory / "evaluation_summary.json").read_text(encoding="utf-8"))
    physical = json.loads((directory / "physical_dispatch_audit.json").read_text(encoding="utf-8"))
    (directory / "benchmark_report.md").write_text(render(summary, physical), encoding="utf-8")


if __name__ == "__main__":
    main()
