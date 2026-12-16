# Reports Index — Canonical vs Historical

To avoid confusion during grading, this index marks which documents describe the
**final** system and which are preserved historical experiment records.

## Canonical (final system)

- `phase3/FINAL_REPORT.md` — complete final report for all three phases.
- `phase3/improvement/IMPROVEMENT_REPORT.md` + `PROTOCOL.md` — comprehensive improvement round: MAPPO fix, 5 seeds, robustness, ablations, generalization (canonical final numbers).
- `phase3/TRACEABILITY_MATRIX.md` — every official requirement mapped to evidence.
- `phase3/AUDIT_AND_FIXES.md` — audit findings, fixes and verification (14 Dec 2026).
- `phase3/REPRODUCIBILITY_AND_DEMO.md` — run, retrain, demo and submission instructions.
- `person2/PHASE2_FINAL_REPORT.md`, `PHASE2_RESULTS.md`, `PHASE2_REPRODUCIBILITY.md`,
  `PHASE2_LIMITATIONS.md` — final Phase 2 optimization (agent-controlled outages).
- `person1/` — data, simulator, assumptions and validation reports.
- `person2/xai_report.md` — XAI method description (numbers regenerated in
  `artifacts/person2/final_optimization/xai/` and summarized in the final report).

## Historical (preserved, superseded)

- `person2/PHASE_2_*.md`, `RESULTS_AND_COMPARISON.md`, `evaluation_report.md`,
  `implementation_report.md`, `training_report.md`, `testing_report.md`,
  `multi_agent_design.md`, `state_action_reward.md`, `architecture.md`,
  `mappo_documentation.md`, `double_dqn_documentation.md`,
  `phase2_completion_checklist.md`, `PORTFOLIO_SUMMARY.md` — earlier experiment with
  automatic outage backup. Some link to `artifacts/person2/engineering_audit/`, which
  is not part of the deliverable; treat their numbers as historical.
- `person2/optimization/`, `person2/optimization_round2/`, `person2/model_excellence/`
  — hyperparameter/robustness experiment records. Their conclusion (retain the archived
  policies) was superseded in Phase 3: the improved MAPPO is the final model and the
  archived original MAPPO is a historical baseline only.
- `person2/FINAL_TECHNICAL_AUDIT.md`, `IMPLEMENTATION_CHANGELOG.md` — engineering audit
  history leading to the final configuration.
