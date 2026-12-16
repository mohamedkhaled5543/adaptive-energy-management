# Phase 2 grading compliance matrix

The one-page grading PDF assigns 3 marks across six items. This matrix maps deliverables to code, tests and local evidence for grading.

| Official Phase 2 criterion | Marks | Implementation | Verification and evidence |
| --- | ---: | --- | --- |
| At least two agents | 0.5 | Separate Battery and Grid actor or Q-network instances, `algorithms/` | Network tests, six trained checkpoints and both demo commands |
| Roles and responsibilities | 0.5 | Battery setpoint and grid permissions/curtailment, `actions.py` | [Agent design](multi_agent_design.md), grid catalogue and setpoint tests |
| Interaction and decision-making | 0.5 | Joint control, shared reward and post-action accounting, `environment.py` | Joint-action integration, energy/outage tests and demo CSVs |
| First RL algorithm | 0.5 | MAPPO with centralized critic, rollout GAE and clipped actor updates | Numerical PPO and GAE tests, MAPPO logs, validation and learning curve |
| Second RL algorithm | 0.5 | Independent Double DQN with online selection and target evaluation | Target, replay and synchronization tests, Double DQN logs and learning curve |
| Two evaluation methods with results | 0.5 | Learning curves and simulator energy KPIs | Training logs, held-out block CSVs, seed comparison, summary JSON and plots |
| Additional submission requirement | — | Context-matched perturbation importance and counterfactuals | Trained decisions, `artifacts/person2/xai/`, XAI replay test and [method report](../../../reports/person2/xai_report.md) |

| Cross-cutting requirement | Evidence |
| --- | --- |
| Original baseline, integration and reproducibility | [Test report](testing_report.md) and seeded training |
| No future actuals and split isolation | Feature whitelist, masked cross-split lags, oracle/causality and split tests |
| Fair comparison | Identical held-out blocks, initial SOC/capacity, scenarios and reward; independent seed aggregation |
| Degradation sensitivity | Same executed trajectories priced under both published simulator conventions |
| Protection and local Git status | Existing tracked files have no diff; initial untracked rubric preserved |
| Separate Phase 2/3 submission document | Absent from the project. XAI scope follows the supplied brief |
