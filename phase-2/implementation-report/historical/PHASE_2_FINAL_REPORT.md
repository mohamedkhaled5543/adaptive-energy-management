# Adaptive Energy Management with Multi-Agent Reinforcement Learning

**Phase 2 final report** · 13 December 2026

## 1. Introduction and problem

Residential solar generation and household demand are time-varying. Storage can shift energy across hours, while grid exchange, emissions, losses, and battery wear change the value of dispatch. This project tests two cooperative reinforcement-learning controllers on hourly data for a German household with PV, a battery, and a grid connection. The objectives are to reduce operating cost and imported emissions while preserving reliable demand coverage.

The simulator uses OPSD/CoSSMic household data, Ember day-ahead prices, German tariffs and SMARD generation mix inputs. It models a 13.5 kWh, 5 kW AC-coupled battery at a configured 90% round-trip efficiency. Battery energy provenance distinguishes PV, grid, and unknown opening inventory. [Data sources](../../../data/raw/SOURCES.md)

## 2. Multi-agent architecture and interaction

The Battery Agent chooses one of five feasible charge/discharge setpoints from an 18-feature local observation. The Grid Agent has a 15-feature local observation and selects one of eight settings governing voluntary curtailment and grid charging/export permissions. Each decision is local. The environment combines them into one joint control, the simulator resolves physical dispatch, and a single cooperative reward is used by both. During synthetic outages, grid exchange is disabled, rooftop energy remains available and the inverter handles automatic storage backup.

Pre-action views include battery state, published tariffs, prior-hour realized inputs and known time or availability signals. The actors receive no oracle or realized future values. The Gymnasium adapter terminates at the end of the episode and rejects invalid joint actions. [Multi-agent audit and interaction diagram](PHASE_2_MULTI_AGENT_AUDIT.md) · [System architecture](../../../docs/01_engineering_architecture.md)

## 3. Reinforcement learning and network design

**MAPPO** uses separate categorical actor networks and a centralized critic. Actor shapes are 18→64→64→5 and 15→64→64→8. The critic maps 19 centralized features through two 64-unit hidden layers to one value. Generalized Advantage Estimation supplies the team advantage, while each actor uses its own behavior-policy probability ratio in the clipped objective. Greedy evaluation is decentralized. [MAPPO audit, equations and figure](PHASE_2_MAPPO_AUDIT.md)

**Independent Double DQN** uses separate trainable online networks and frozen target copies for each agent, with the same local input and output dimensions and two 64-unit tanh layers per network. The online network chooses the next action and the target network evaluates it. Joint replay provides aligned samples and the same reward. The agent losses and optimizers remain independent. [Double DQN audit, target equation and figure](PHASE_2_DOUBLE_DQN_AUDIT.md)

## 4. Reward engineering

The shared objective penalizes operating electricity cost, import emissions, unmet demand, monetized battery wear, voluntary PV curtailment, and infeasible setpoints. An unmet kWh contributes −20 reward units. The audited reward uses the capacity-loss valuation and reports both wear conventions during evaluation. Terminal inventory accounts for the change in deliverable stored energy at €0.12 per AC kWh before the operating-cost weight. Automatic backup is excluded from the setpoint mismatch term. [Resolved reward configuration](../../../artifacts/phase3/improvement/final/mappo/seed59/reward.yaml) · [Reward implementation](../../../src/aem/rl/rewards.py)

## 5. Experimental setup and two evaluation methods

Each CPU learner ran 32,768 transitions for seeds 17, 29 and 43. The 305 seasonal training days provide the training blocks. Snapshot selection uses 100 validation days under normal and synthetic-outage conditions. Both learned policies and a deterministic idle reference run identical held-out blocks covering 99 test days and 2,377 hours per scenario.

1. **Operational KPI evaluation** measures bill, imported CO₂, source-aware PV autarky, grid dependence, PV utilization, served and unmet demand, outage reliability and battery wear. It uses observed household data in the base simulator and explicit synthetic stress variations.
2. **Paired multi-seed evaluation** reports seed means, sample SDs and the Double DQN-minus-MAPPO difference for each matching training seed, with idle as a fixed operational comparator.

[Evaluation methodology and metric definitions](PHASE_2_EVALUATION_METHODOLOGY.md) · [Complete experiment protocol](../../../artifacts/person2/final_optimization/evaluation/evaluation_protocol.json)

## 6. Results and discussion

| Controller | Real-data base bill, EUR | Base import CO₂, kg | Base PV autarky | Synthetic outage unmet load, kWh |
| --- | ---: | ---: | ---: | ---: |
| Idle reference | −64.68 | 417.89 | 42.06% | 101.06 |
| MAPPO | −43.74 ± 22.43 | 443.62 ± 44.56 | 42.06% | 45.59 ± 51.25 |
| Double DQN | −65.81 ± 7.92 | 384.31 ± 31.34 | 44.16% | 21.05 ± 1.81 |

All policies served all base-test demand. Double DQN's €1.13 lower base bill than idle was reversed by the modeled battery wear under both cost conventions. Synthetic-outage results show reduced unmet demand for the learned policies on average and substantial MAPPO seed variation. The paired outage difference was −24.55 ± 49.72 kWh of unmet demand for Double DQN minus MAPPO. The separate physical audit preserved energy and source accounting across 16,639 scenario-hours.

The experiment covers one household, three training seeds, a fixed synthetic evening outage schedule, and a linear battery-wear model. It supports a descriptive comparison and leaves statistical significance and other-site generalization open. Reliability remains bounded by available PV and storage and learned dispatch can leave unmet demand during outages. Existing feature importance and counterfactuals are optional Phase 3 readiness.

[Results analysis and figures](PHASE_2_RESULTS_ANALYSIS.md) · [Machine-generated benchmark](../../../artifacts/person2/final_optimization/evaluation/benchmark_report.md)

## 7. Verification, reproduction, and conclusion

All 92 tests passed under warnings-as-errors. All six audited and six historical checkpoints loaded. Both audited demonstrations and the seven-scenario benchmark were replayed from the frozen weights. The replay matched the published operational tables, paired comparisons, demo tables and independent physical audit.

The two-agent system, MAPPO, Independent Double DQN, and both evaluation methods satisfy the six Phase 2 rubric criteria. The evidence supports academic submission. [Rubric checklist](../../../reports/person2/PHASE_2_RUBRIC_CHECKLIST.md)

From the project root, run the following to verify the tests and live policies. The reproduction guide contains exact commands for checkpoint-based evaluation, charts, and optional retraining.

```powershell
$AemPy = ".\.venv\Scripts\python.exe"
& $AemPy -m pytest -q -ra -W error
& $AemPy -W error scripts/person2/run_demo.py --algorithm mappo --seed 17
& $AemPy -W error scripts/person2/run_demo.py --algorithm double_dqn --seed 17
```

[Reproducibility guide](PHASE_2_REPRODUCIBILITY.md) · [Demonstration guide](PHASE_2_DEMO_GUIDE.md)
