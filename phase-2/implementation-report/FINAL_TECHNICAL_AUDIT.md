# Engineering audit

Baseline command from the project root was `.\.venv\Scripts\python.exe -m pytest -q -ra`. The unchanged suite returned **77 passed in 8.93 s**, with zero failures, skips, or reported warnings. Inspection covered the simulator and battery, processed split metadata, scenario configuration, rewards, observation and action adapters, network algorithms and buffers, scripts, checkpoint metadata, historical CSVs, validation artifacts, Person 1/2 reports and the complete one-page grading PDF. Historical artifacts are evidence for the previous experiment configuration.

| Finding | Correction and rationale |
| --- | --- |
| Autarky credited all storage discharge to local generation | The simulator now tracks PV, grid and unknown initial energy. New autarky is PV-origin supply divided by demand. The previous calculation remains available as direct-grid complement in schema 2. |
| Linear capacity loss extrapolated without a positive retirement condition | Default policy extrapolates past 80% and retires at 1% nominal capacity. The optional policy retires at 80%. Actions are constrained at the boundary and no replacement is simulated. |
| Environment ignored scenario episode length | An explicit day override takes precedence over scenario length. Full contiguous blocks require an explicit flag. Training keeps its seven-day cap and validation/final scoring explicitly use full blocks. |
| Reward charged both voluntary and forced PV curtailment | The new objective penalizes voluntary curtailment. Permission to export still affects the operating bill and the actual PV flows. Historical checkpoints default to the previous total-curtailment objective when reloaded. |
| Physical system and training used different degradation accounting without the resolved choice in every artifact | Reward YAML remains the source of truth for RL wear pricing. Source configuration retains replacement-throughput pricing for the simulator alone. Checkpoints, run logs and evaluation record the resolved choice. |
| CLI default reused historical experiment paths | Audited runs use a separate output root. Existing training or completed evaluation for the same output is rejected. Checkpoints carry input hashes, scenario, software, architecture, UTC training timestamp and objective. Version 1 remains readable. |
| Evaluation lacked paired differences, robustness coverage and a discharge origin ledger | Added paired seed differences and two additional operating conditions, aged capacity, and initial-SOC stress. Metrics pool summed loads, costs and emissions across blocks before forming ratios. |
| Existing measurements were insufficient to support policy convergence or guaranteed reliability | Comparison reports seed spread, observed reliability shortfalls and both wear conventions. No validation or test data is used for model updates. |

## Battery and physical accounting

The nominal parameters in the existing engineering model are 13.5 kWh, 5 kW AC in either direction and symmetric one-way efficiency of sqrt(0.9). Discharge throughput is AC-side. The linear fade slope is nominal capacity × (1 − 0.8) / 37,800 kWh. Thus a nominal fresh battery has 80% capacity after the configured warranty throughput, independent of the EOL policy selected. An aged battery starts with less remaining capacity to the retirement threshold. The 1% floor is a numerical and modeling choice for explicit retirement, not a validated prediction of long-term cell behavior. External operations cease at retirement and remaining stored energy is stranded. Self-discharge retains the existing BMS reserve protection. No new manufacturer performance claim is made.

On reset, stored DC energy has unknown origin. In a step, the ledger removes self-discharge and AC discharge divided by discharge efficiency in proportion to previous inventory, credits each measured AC charge source multiplied by charge efficiency, then applies any energy-capacity spill proportionally. Discharge to household load and export use the same mix. Every source is accounted for once. The physical audit checks AC and battery energy balances, source storage and losses, physical limits and outage restrictions without using the reward.

The primary objective uses capacity loss valued at €1,300/kWh of lost capacity under the existing linear model. The alternative allocates a nominal replacement cost across warranty throughput. The evaluation reprices identical trajectories under both conventions. Terminal inventory settles positive or negative changes only at the terminal step on the AC-deliverable basis, excluding reserve and retired capacity. It is a reward term and excluded from the operational bill. The emissions term is import-only, without an avoided-emissions credit for exports.

## RL and XAI

MAPPO retains two categorical actors with distinct local inputs and a centralized value function. GAE resets at terminal transitions and bootstraps at interior cuts. PPO uses each actor's own recorded likelihood ratio and clips both actor updates through the shared objective. Independent Double DQN keeps one online/target pair per agent. The online pair selects its own next actions and the matching target networks estimate their values. No policy weights or losses were replaced with third-party implementations.

The rubric assigns the explicit two-method XAI requirement to Phase 3. The existing perturbation and counterfactual code is retained as Phase 3 readiness. It evaluates actual greedy decisions and reports empty support for missing original-action categories.

## Verification

The final warning-as-error test run returned **92 passed in 9.32 s**, with zero failures or skips. Smoke training used 1,024 transitions per algorithm, saved both checkpoints, and completed checkpoint reload, held-out scoring, XAI and paired aggregation. The two practical runs used three seeds each. The final artifact audit checked 49 controller-scenario totals, 21 paired rows, every current and historical checkpoint, the 112 saved counterfactual action pairs and both 168-hour demonstration traces.

[Change log](IMPLEMENTATION_CHANGELOG.md) · [Reproducibility](REPRODUCIBILITY.md) · [Results](RESULTS_AND_COMPARISON.md)
