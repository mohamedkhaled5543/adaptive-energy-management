# Phase 2 — Source Code, Implementation Report, Experimental Results, Demonstration

Phase 2 is the functional prototype: two cooperative agents, two implemented
RL algorithms, quantitative evaluation and XAI explanations of actual
decisions. This is the original configuration; the improved MAPPO that
replaces it as the final model is in [Phase 3](../phase-3/README.md), and
the original MAPPO is kept here as a historical baseline.

## The two agents

- **Battery Agent** — 18-feature local observation, five actions from
  maximum discharge to maximum charge; acts in connected and outage hours.
- **Grid Agent** — 15-feature local observation, eight combinations of PV
  curtailment, grid-charging permission and export permission; grid
  permissions are physically disabled during outages.
- Both agents share one cooperative reward: operating cost, imported
  emissions, unmet load, battery degradation, curtailment, infeasibility
  and a terminal inventory settlement. Definitions:
  Definitions are in the [Phase 2 final report](../reports/person2/PHASE2_FINAL_REPORT.md)
  and the [final report](../reports/phase3/FINAL_REPORT.md) §2; earlier design
  notes are preserved under `implementation-report/historical/`.

## The two RL algorithms

- **MAPPO** (original configuration) — two categorical actors with a
  centralized critic.
- **Independent Double DQN** — separate online/target Q-networks per agent.

  Both are documented and compared in the canonical
  [Phase 2 final report](../reports/person2/PHASE2_FINAL_REPORT.md) and
  [results](../reports/person2/PHASE2_RESULTS.md); earlier algorithm notes and
  audits are under `implementation-report/historical/`.

## Deliverables

| Official requirement | Where it is |
| --- | --- |
| Source code | [`src/aem/`](../src/aem), [`configs/`](../configs), [`scripts/person2/`](../scripts/person2), [`tests/`](../tests) |
| Implementation report | [Phase 2 final report](../reports/person2/PHASE2_FINAL_REPORT.md) (canonical; historical reports under `implementation-report/historical/`) |
| Experimental results and comparison | [Results](../reports/person2/PHASE2_RESULTS.md), artifacts in [`artifacts/person2/final_optimization/`](../artifacts/person2/final_optimization) |
| XAI (feature importance, counterfactuals, rule-based) | [XAI report](../reports/person2/xai_report.md) |
| Demonstration | [Demo guide](demonstration/PHASE_2_DEMO_GUIDE.md), checkpoints in [`artifacts/person2/gui_handoff/checkpoints/`](../artifacts/person2/gui_handoff/checkpoints) |
| Reproducibility and limitations | [Reproducibility](../reports/person2/PHASE2_REPRODUCIBILITY.md), [limitations](../reports/person2/PHASE2_LIMITATIONS.md), [rubric checklist](../reports/person2/PHASE_2_RUBRIC_CHECKLIST.md) |

## Headline result (original configuration, held-out test)

In the synthetic 17:00-21:00 outage the original MAPPO served only 45.9% of
outage demand (143.81 kWh unmet), while Double DQN served 93.7%. Diagnosing
and fixing that weakness is the core of [Phase 3](../phase-3/README.md).

## Contents of this folder

- `source-code/` — `src/`, `configs/`, `scripts/person2/`, `tests/`,
  requirements and data provenance. Note: this is the current code, which
  includes the Phase 3 additions, not a frozen Phase 2 snapshot.
- `implementation-report/` — the canonical Phase 2 reports (final report,
  results, XAI, reproducibility, limitations, rubric checklist), with
  superseded historical reports separated under `implementation-report/historical/`.
- `experimental-results/` — final optimization evaluation, figures data and
  XAI outputs.
- `demonstration/` — demo guide and checkpoint manifest. Checkpoint
  binaries (`.pt`) and figures (`.png`) are in the submission package;
  GitHub copies here are the text deliverables.
