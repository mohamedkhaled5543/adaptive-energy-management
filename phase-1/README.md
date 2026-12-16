# Phase 1 — Project Description and Team Information

**Topic 12: Adaptive Energy Management for Renewable Energy Systems.**
Investigate intelligent energy-storage and allocation strategies that reduce
operational costs and emissions while maintaining reliability under changing
energy conditions.

Phase 1 defines the problem, the objectives, and the roles of reinforcement
learning, multi-agent systems and explainable AI, and fixes the physical
system and data foundations the later phases build on.

## Deliverables

| Official requirement | Where it is |
| --- | --- |
| Project description: problem statement, objectives, expected outcomes | [Project plan](../docs/00_project_plan.md) |
| Role of RL, roles of MAS and XAI | [Project plan](../docs/00_project_plan.md), [engineering architecture](../docs/01_engineering_architecture.md) |
| Team information | [TEAM_INFORMATION.md](TEAM_INFORMATION.md) — six members with names, IDs and roles |
| System and data foundations | [Technical assumptions](../reports/person1/technical_assumptions.md), [data dictionary](../reports/person1/data_dictionary.md), [dataset selection](../reports/person1/dataset_selection_report.md) |
| Validation of the physical model and data | [Validation report](../reports/person1/validation_report.md), [independent audit](../reports/person1/final_independent_audit.md) |
| Interface contract handed to Phase 2 | [Person 2 interface contract](../reports/person1/person2_interface_contract.md) |

## System fixed in this phase

- Residential solar PV + battery + grid prosumer, measured CoSSMic/OPSD
  household `DE_KN_residential4` in Konstanz, Germany, 2016-2017.
- Hourly decisions; German day-ahead prices, 2017 tariff components and
  SMARD carbon-intensity estimates.
- Tesla Powerwall 2 AC model: 13.5 kWh usable, 5 kW charge/discharge,
  90% configured round-trip efficiency.
- 504 valid days after quality filtering: 305 training, 100 validation,
  99 held-out test days. Agents see causal information only.
- Outages are synthetic stress scenarios; the household data contains no
  real outage events.

Next: [Phase 2](../phase-2/README.md) builds the two-agent prototype.

## Contents of this folder

- `Adaptive_Energy_Management_Phase_1_Report.pdf` — the Phase 1 report.
- `TEAM_INFORMATION.md` — team names, student IDs and roles.
- `project-description/` — project plan, engineering architecture and the
  Person 1 data/system reports.
