# Model Excellence · Stage A audit and evaluation design

## Executive assessment

The selected MAPPO and Independent Double DQN models are ready for a stronger simulation benchmark. Their competitiveness against a reserve-aware rule or causal MPC is still unmeasured. Historical MAPPO reduced the connected energy bill, while Double DQN served substantially more demand during outages. The evidence supports retaining both three-seed checkpoint sets for comparison. A deployment selection and further reinforcement-learning training should wait for the stronger baseline results.

The audit verified SHA256 digests and successfully loaded **40 checkpoints**, covering six Phase 2 originals, six selected models, and all 28 Round 2 experimental snapshots. Raw dataset digests match the dataset build record. The processed data and simulator inputs match the prior independent replay. All 111 repository tests passed with warnings treated as errors. The research training and new reserved rollout counts for Stage A are zero. Checkpoint inventory · Audit summary

## Current model performance

These historical seasonal totals cover 2,377 hours per controller and condition. Results for learned policies average seeds 17, 29 and 43. The deterministic idle policy has one value per condition.

| Controller | Connected net bill (€) | Evening outage reward/hour | Evening outage unmet (kWh) | Evening outage coverage |
| --- | ---: | ---: | ---: | ---: |
| Idle | −64.68 | −1.49358 | 179.79 | 32.42% |
| Selected MAPPO | −88.03 | −1.19657 | 143.81 | 45.94% |
| Selected Double DQN | −46.17 | −0.16100 | 16.68 | 93.73% |

The older combined stress panel produced mean coverage of **45.00%** for idle, **62.11%** for MAPPO, and **83.87%** for Double DQN. MAPPO's combined-stress unmet demand was **98.86 ± 57.24 kWh**, with a descriptive seed-level 95% t interval of **[−43.34, 241.06] kWh**. Double DQN recorded **42.08 ± 10.68 kWh**, with an interval of **[15.56, 68.61] kWh**. The negative MAPPO confidence bound is a property of the unbounded t approximation and indicates weak precision. Absolute unmet-demand observations are nonnegative. The previous randomized-evening experiment improved Double DQN against its matched refits on reserved stresses but still left **91.94 kWh** unmet, compared with **42.08 kWh** for the retained set. MAPPO’s variant also missed promotion. Historical KPI means, SDs and intervals · [Prior combined stresses](../optimization/FINAL_MODEL_COMPARISON.md) · [Randomized-evening results](../optimization_round2/RANDOMIZED_EVENING_OUTAGE_REPORT.md)

The signed historical differences reconcile with the underlying absolute records. The prior independent replay covered 28,524 hours with a maximum physical residual of (4.66 	imes 10^{-15}) kWh. This audit reused the historical hourly and block evidence, recomputed the KPI reconciliations, and verified the same input digests. Signed KPI trace · Historical physical audit

## Training stability

| Algorithm | Mean sampled training reward/hour, first → last 50 completed episodes | Mean greedy validation reward/hour, first → final | Selected steps across the three seeds |
| --- | ---: | ---: | --- |
| MAPPO | −0.4290 → −0.3378 | −0.86864 → −0.88426 | 81,920 / 114,688 / 16,384 |
| Double DQN | −0.4186 → −0.1158 | −0.67928 → −0.13915 | 131,072 / 114,688 / 131,072 |

- **MAPPO.** Seed 43 selected its first validation and then deteriorated by 0.186 reward/hour despite improving sampled training returns. Battery actor entropy fell from nearly 1.609 nats to 1.484–1.577 nats and the grid actor finished near its maximum at 2.042–2.066 nats. Logged peak joint pre-clip gradient norms were 82–115 against the 0.5 cap. Peak logged mean critic losses ranged from 863 to 1,162. Historical selected runs have joint gradients and per-agent policy losses, with no per-actor or critic norm decomposition. Later experiment logs contain those diagnostics and show that Huber loss shrank critic gradients without a consistent gain in greedy validation. The divergence supports a stability concern. Sampled training and greedy validation use different actions and different outage mixtures, so the gap alone cannot identify overfitting.
- **Double DQN.** Greedy validation improved from first to final on all three seeds, but seed 29 regressed by 0.07786 reward/hour from its peak. Epsilon reached 0.05 and replay filled. Final battery/grid mean absolute TD errors ranged from 0.35 to 0.65 across agents and seeds. Both algorithms spent only 3.94–4.41% of sampled training hours in an outage. Final exploration rates and finite losses provide little evidence about the diversity of useful outage actions or convergence under unseen conditions.

Training seeds represent independent refits. Scenario seeds define synthetic episode conditions and are shared across controllers. Start a future replication study with five fresh training seeds per algorithm at a fixed screening budget if the benchmark identifies a plausible gap worth addressing. Record per-agent entropy and KL, actor and critic gradient norms and explained variance, TD errors and replay outage share, realized actions, and fixed-budget validation trajectories. Per-seed log analysis · [Prior gradient and ablation evidence](../optimization_round2/ROUND2_FINAL_REPORT.md)

## Stronger baseline designs

Use one benchmark evaluator and one plant transition. The primary roster contains idle, one frozen SOC-reserve rule, one frozen causal MPC, and the six selected RL snapshots. Expose a copied causal observation view to classical controllers. The simulator instance, hourly arrays, undisclosed future outage mask, and `ground_truth()` stay inside the evaluator. The historical self-consumption rule reads realized current-hour net load and is unsuitable as the primary hourly rule. Both learned agents retain their original observation encoders and discrete action semantics. A bounded diagnostic should constrain the classical controllers to the RL setpoint/action catalog and current-tariff view to separate stronger policy logic from extra causal inputs and finer actuation.

- **Idle.** Use the current zero-battery reference under explicit `outage_control="agent"`. The system configuration defaults to automatic backup, which would silently dispatch the battery during outages and change the idle comparator.
- **SOC-reserve rule.** Use current SOC and feasible battery limits, lagged observations and a causal forecast of near-term net demand. Use a configurable reserve band, charge from predicted PV surplus before considering low-price grid charging, and discharge above reserve only when expected import savings clear modeled wear and conversion losses. Raise the desired reserve conservatively before evening or following explicit announced availability information in a separate diagnostic. During an observed outage, release the discretionary reserve to serve expected deficit or request PV-only charging during expected surplus. Grid permissions plus plant limits govern applied power. Evaluate up to four combinations of reserve band and grid-charging threshold on validation.
- **Causal MPC.** Start with a 12-hour receding horizon. Forecast load, PV and carbon intensity from already available lags and calendar profiles fit solely on eligible training data timestamped before the decision. Use a predeclared fallback when as-of training history is unavailable. For the deployable tier, consume only posted ahead import prices through the simulator’s publication boundary, with a causal forecast for unpublished slots. Use the configured fixed feed-in tariff. Represent expected future availability with a frozen persistence or restoration rule based on current status and elapsed observed outage time. At the next hour, observe state and solve again. The design uses SciPy/HiGHS mixed-integer linear programming as a candidate solver. Its time-limit and status outputs allow a bounded pilot to measure viable latency and fallback frequency. [SciPy MILP documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html)

The MPC forecast model should track AC energy balance, bounded import/export, mutually exclusive charge/discharge and import/export, usable SOC and capacity, efficiency, and modeled throughput fade. Prevent battery-origin export and grid exchange while islanded. Prioritize forecast shortfall lexicographically before minimizing net bill, emissions, wear and PV curtailment, with a soft terminal reserve to reduce horizon-end depletion. Apply only the first action through the common simulator. The plant remains authoritative for physical limits when forecasts differ from realized flows. Record solver latency, fallback use, requested versus applied power, and forecast error. If the solve times out or lacks a checked feasible solution, use the frozen reserve rule. Keep a perfect-information oracle outside the planned primary roster.

## Generalization and statistical design

The source contains 305 training days, 100 validation days and 99 historical test days across the seasonal split. The reserved-condition run uses the test calendar in 22 contiguous blocks, with no dates from the retained training or validation roles. The same historical calendar was previously scored, and this dataset represents one household from 2016–2017. The experiment can estimate generalization to newly locked synthetic conditions and seasonal variation on that household. Forward-time or cross-household generalization requires newly collected or separately sourced data. A chronological flag alone does not remove exposure from retained models trained on interleaved seasonal dates. Audited calendar blocks

- **Development conditions.** Use the original validation dates with connected, fixed evening, and existing development-stress conditions. Lock controller code, forecast construction, weights, versions, block IDs, and test scenario draws before scoring the reserved conditions. Use only validation to choose the rule and MPC configuration.
- **Reserved conditions.** Use connected and evening anchors, two alternative start times, two alternative durations, two opening SOC levels, aged capacity, reduced PV, higher demand, and two distinct compounded stresses. Draw the designated compounded timing per case and calendar block from the registered scenario seed. Materialize starts as local timestamps, convert to UTC and use elapsed-hour duration. Include consecutive-day outage windows without leaking the future schedule to dispatch. Handle windows at episode edges and daylight-saving offsets explicitly. Use identical dates, exogenous flows, initial state, tariffs, case draw and electrical constraints for every controller. Score season strata inside this same panel. Report direct factor contrasts relative to the evening reference and composite contrasts separately. Machine-readable proposed matrix
- **Causal checks.** Perturb unreleased future actual PV, load, emissions, outage flags and tariffs and require an identical current action for each controller. Fit forecast profiles without test rows and exclude flagged training readings where possible. The source audit found 98 flagged interpolated hours on historical test dates. Use a prespecified sensitivity analysis omitting interpolation-affected blocks. Report realized forecast errors and coverage separately from solver feasibility.
- **Statistics.** Report absolute KPI means and sample SDs across seeds or blocks, plus paired differences on matching cases. Bootstrap whole calendar blocks with all variants and controllers held together, stratifying by block season where supported and reporting sparsity. Recompute pooled ratios inside resamples and never replace a missing outage denominator with zero. Use 10,000 seeded replicates with percentile intervals and a paired standardized effect size (d_z) wherever paired SD is positive. Treat the three selected training seeds as a separate source of variation. Report each seed and its sensitivity interval separately from scenario uncertainty. A crossed seed/block bootstrap can illustrate combined uncertainty, with the three-seed limitation made explicit. Do not duplicate deterministic baselines into artificial training replicates. Limit formal claims to prespecified comparisons, using the existing confirmation threshold and adequate independent seeds if a promotion test is justified.

## Physical and multi-objective analysis

For every replay, independently recompute hourly AC and storage balances from flows, battery capacity change from throughput and retirement behavior, SOC and power bounds, mutually exclusive flows, grid capacity and outage isolation, supply origins, nonnegative unmet load and bounded PV utilization. Reconcile tariffs, import emissions and pooled totals against raw hourly outputs. Report raw and applied setpoints, opening and closing SOC/capacity, missing-ratio cases, and the maximum residual. Retain a failing trace and gate its controller out of production consideration.

Construct a Pareto comparison using net bill, imported CO₂, unmet kWh, capacity fade and total PV curtailment on matched cases. Report both wear valuation conventions and disaggregate voluntary and forced curtailment. Show reliability on its own axis and treat physical validity and acceptable outage reliability as eligibility gates before ranking economics. Re-score the same hourly flows under separately versioned evaluations with each objective weight halved or doubled in turn. Those re-scores measure preference changes for a fixed policy. A second analysis can freeze separate MPC objectives using validation and evaluate them as distinct candidates within an explicitly approved budget. Preserve `configs/person2/reward.yaml`. New Pareto rankings depend on the benchmark runs.

## Proposed execution and budget

| Stage | Proposed work | Allocation |
| --- | --- | ---: |
| A · complete | Checkpoint/data audit, saved KPI reconciliation, log analysis and benchmark design | 0 experimental training transitions |
| B | Implement causal controller view, constrained rule, MPC and leakage/physics tests. Profile the solver and verify timeouts and feasible fallback | ≤2,048 pilot controller-hours, including ≤512 MPC solves |
| C | Calibrate up to four rule and three MPC configurations on three validation conditions. Compare one frozen winner from each baseline family with idle and six retained policies | ≤100,758 controller-hours |
| D | Score the frozen nine-controller roster on 13 conditions × 2,377 hours; break out seasons and compound effects | 278,109 controller-hours |
| E | Analyze blocked paired differences, seed sensitivity, confidence intervals and effect sizes | Use C–D records |
| F | Compute Pareto fronts and fixed-policy reward-weight sensitivity | Use saved dispatch records |
| G | Review reliability, wear, performance against the strongest feasible controls and deployment evidence separately for MAPPO and Double DQN | No automatic promotion |

Stages B–D allocate at most **380,915 simulated controller-hours**, including at most **53,004 MPC solves**. Validation includes the main nine-controller comparisons and five additional rule/MPC configurations, with winning validation runs reused. The provisional estimate is **20–45 minutes on four local CPU workers**, excluding implementation. It assumes roughly 10–100 ms per MPC decision and several milliseconds per ordinary simulation step. The Stage B pilot must measure median and high-percentile latency and fallback frequency before fixing the wall-time estimate. The main program allocates **zero new RL training transitions**.

If the benchmark identifies a reliability or economics gap that a controlled refit could address, a five-seed replication for each algorithm at 65,536 steps would allocate **655,360 additional training transitions**. The prior 262,144-transition local study supports a rough **15–25 minute** four-worker estimate for training and validation, with any additional reserved rollouts budgeted separately. This replication is conditional on a review of Stages B–G.

## Candidate and deployment assessment

The retained **MAPPO** set warrants comparison on connected economics and source attribution, with outage coverage as its primary weakness. The retained **Double DQN** set is the strongest learned outage comparator on file, with cost and emissions trade-offs and a material shortfall under compounded stress. Evaluate each future challenger against the best eligible rule and MPC and against its own retained algorithm. Preserve the existing thresholds of +0.005 reward/hour in validation, zero permitted increase in mean outage unmet load, a one-point worst-seed coverage tolerance, a 5% relative mean fade limit, and the eight-seed reserved confirmation at one-sided p < 0.025. A deployment decision also needs evidence on backup behavior, worst-block unmet demand, and external data coverage. Stage A supports retaining both checkpoint sets for comparison.

## Reproduce Stage A

Run from the project root with the existing environment and a new output directory.

```powershell
$python = '.venv/Scripts/python.exe'
& $python -W error -m pytest -q
& $python -W error scripts/person2/audit_model_excellence.py --output artifacts/person2/model_excellence/stage_a_repeat1
```

The historical hourly replay can be reproduced independently using `scripts/person2/audit_optimization_round2.py --output` with a fresh directory. The proposed Stage B–G benchmark has no implementation or run command at this checkpoint.
