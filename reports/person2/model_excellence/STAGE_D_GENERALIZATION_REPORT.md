# Stage D · Generalization and reserved stress evaluation

## Executive assessment

**Double DQN had the strongest outage reliability on this reserved matrix.** It served 91.62% of outage demand and left less demand unmet than idle, the rule, and causal MPC in every outage case at the three-seed family level. Its pooled advantage over each traditional controller is supported by the predeclared, multiplicity-adjusted calendar-block analysis. Individual blocks still showed severe failures. **MAPPO improved outage service over idle and fell behind both stronger traditional controllers.** Causal MPC had the lowest operating bill and import emissions, alongside the highest battery fade. The comparison does not establish a single deployment winner, and no policy was promoted.

## Scope and frozen protocol

The evaluation compares idle, the SOC-reserve rule, standard causal MPC and all three selected seeds each of MAPPO and Independent Double DQN. It uses the Stage C primary roster and baseline settings. Neither Stage C wear-price diagnostic enters this test. The controller code and the data, reward, model and controller settings were fingerprinted before opening the reserved evaluation. No RL training or automatic promotion is part of Stage D. [Frozen protocol](../../../artifacts/person2/model_excellence/stage_d_generalization_2026-12-14/frozen_protocol.json)

The held-out calendar consists of 99 dates in 22 contiguous blocks from the seasonal test split, with zero overlap with the retained training or Stage C validation dates. This is a one-household dataset, and earlier project work evaluated this calendar. Stage D measures robustness to a locked condition matrix on previously held-out dates, including some reference cases used in earlier benchmarks. New raw observations, new households, and temporal forecasting generalization are outside the evidence of this run.

The 13 registered conditions were preserved. Stage D also preregistered high PV at 1.35× and low demand at 0.70× to cover both directions requested. The resulting allocation is 15 cases × 2,377 hours × nine policies = **320,895 controller-hours**. Conditions vary outage start, duration, opening SOC, aged capacity, PV, and demand, together with two compounded stresses and a connected anchor. In the compounded cases, the registered scenario RNG draws an outage hour per calendar block. Outages begin at a local timestamp and run in elapsed hours, including across midnight and daylight-saving changes. Intervals end at the block boundary if necessary. Forecasts see current availability and causal history, while future outage masks and actual load, PV, and emissions remain inside the evaluator. [Scenario and UTC outage manifest](../../../artifacts/person2/model_excellence/stage_d_generalization_2026-12-14/reserved_scenario_manifest.json)

## Statistical design

Paired differences use identical condition, dates, profiles, tariffs, initial states, and outage masks. For every controller family, per-block KPIs include means and sample SDs. Each RL family averages its three fixed snapshots within each matched block, while seed-specific outcomes and sample SDs remain separate. Costs, demand, emissions and throughput pool additive hourly flows. Fractional metrics use sums of their physical numerators and denominators. Battery throughput is AC charge plus AC discharge, with both components also reported. Seasonal strata use the season of the first date of each contiguous block, keeping the block intact for inference.

The 95% percentile intervals resample the 22 calendar blocks 10,000 times within season, carrying all cases and controllers together. Each draw recomputes pooled rates. The six primary comparisons are pooled unmet load for each retained RL family against each of the three traditional controllers. Their simultaneous intervals use a Bonferroni adjustment across those six comparisons. Other intervals are descriptive. These intervals estimate sensitivity to the sampled blocks conditional on the fixed policy roster and chosen cases. They do not establish across-household generalization or estimate the variability of future independent training runs.

## Full-panel operating results

All five rows pool the same 35,655 simulated hours per policy across the 15 cases. MAPPO and Double DQN are equally weighted means of their three fixed snapshots. Energy credit from exports can make a net operating bill negative. The net bill excludes battery degradation.

| Controller | Net bill (€) | Import CO₂ (kg) | Unmet load (kWh) | Outage coverage | Fade (kWh) | AC throughput (kWh) | PV use | Autarky | Mean decision (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Idle | −812.71 | 5,230.38 | 2,878.11 | 31.11% | 0.00000 | 0.00 | 90.12% | 41.05% | 0.31 |
| SOC-reserve rule | −439.68 | 5,225.20 | 1,383.24 | 66.89% | 0.10960 | 4,704.50 | 90.25% | 45.11% | 2.29 |
| Causal MPC | −1,423.11 | 3,365.29 | 1,295.61 | 68.99% | 0.38706 | 11,562.49 | 94.20% | 57.86% | 7.99 |
| MAPPO | −1,000.63 | 4,825.51 | 2,357.40 | 43.57% | 0.14671 | 3,113.80 | 90.12% | 41.82% | 0.72 |
| Independent Double DQN | 21.92 | 5,947.58 | 350.23 | 91.62% | 0.29071 | 9,864.19 | 89.29% | 46.99% | 0.72 |

All unmet demand occurred during outages. Compared with MPC, Double DQN left **945.38 kWh less** unmet demand and incurred **€1,445.03 more** in net operating cost and **2,582.29 kg more** imported CO₂. Its absolute fade was **0.09635 kWh lower**. MPC’s mean unmet-load advantage over the rule was **87.63 kWh**, with an unadjusted paired 95% interval of **[−245.22, +90.50] kWh** for MPC minus rule. That reliability comparison is inconclusive. [Pooled metrics by condition and season](../../../artifacts/person2/model_excellence/stage_d_generalization_2026-12-14/controller_metrics.csv) · [Operating cost and reliability figure](../../../artifacts/person2/model_excellence/stage_d_generalization_2026-12-14/figures/operating_cost_and_reliability.png)

## Paired evidence

For these six comparisons, a negative delta means the learned policy left less load unmet. The paired SD describes variability of the calendar-block differences. The simultaneous interval accounts for all six primary comparisons and is conditional on the frozen policies and benchmark.

| Learned policy minus reference | Unmet-load delta (kWh) | Paired block SD (kWh) | Simultaneous 95% interval (kWh) |
| --- | ---: | ---: | ---: |
| MAPPO − idle | −520.71 | 19.91 | [−752.84, −307.02] |
| MAPPO − SOC-reserve rule | +974.16 | 74.16 | [+391.52, +1,695.72] |
| MAPPO − causal MPC | +1,061.79 | 76.99 | [+299.54, +1,871.15] |
| Double DQN − idle | −2,527.88 | 134.27 | [−3,511.92, −1,737.64] |
| Double DQN − SOC-reserve rule | −1,033.01 | 79.61 | [−1,530.08, −549.46] |
| Double DQN − causal MPC | −945.38 | 93.63 | [−1,602.06, −419.89] |

[Full paired comparisons](../../../artifacts/person2/model_excellence/stage_d_generalization_2026-12-14/paired_comparisons.csv) · [Absolute means, SDs and confidence intervals](../../../artifacts/person2/model_excellence/stage_d_generalization_2026-12-14/confidence_intervals.csv) · [Matched calendar-block KPIs](../../../artifacts/person2/model_excellence/stage_d_generalization_2026-12-14/paired_calendar_blocks.csv)

## Generalization across conditions and seasons

The connected case supplied all demand for every policy. For the remaining cases, the table gives total unmet load in kWh. Case-level rankings are descriptive.

| Outage condition | Idle | Rule | MPC | MAPPO | Double DQN |
| --- | ---: | ---: | ---: | ---: | ---: |
| Evening reference | 179.79 | 78.70 | 68.32 | 143.81 | 16.68 |
| Midday start | 82.30 | 69.53 | 76.52 | 79.62 | 37.84 |
| Late start | 227.74 | 70.10 | 69.92 | 170.19 | 19.56 |
| Short duration | 78.45 | 33.40 | 34.46 | 62.75 | 7.82 |
| Long duration | 351.22 | 151.79 | 132.71 | 278.19 | 46.42 |
| Low initial SOC | 179.79 | 92.15 | 71.46 | 158.17 | 17.31 |
| High initial SOC | 179.79 | 74.22 | 66.17 | 129.44 | 16.69 |
| Aged battery | 179.79 | 83.50 | 73.55 | 149.36 | 5.12 |
| Weak PV | 189.63 | 91.78 | 90.26 | 150.49 | 18.64 |
| High PV | 173.42 | 67.37 | 60.68 | 140.07 | 17.30 |
| High demand | 241.06 | 123.79 | 115.34 | 199.97 | 28.58 |
| Low demand | 120.56 | 39.69 | 38.41 | 91.39 | 6.79 |
| Compounded low reserve | 450.09 | 265.64 | 268.69 | 396.86 | 91.03 |
| Compounded repeated outages | 244.48 | 141.58 | 129.12 | 207.09 | 20.45 |

Double DQN’s pooled outage coverage varied from **80.93% in winter-starting blocks** to **99.67% in summer-starting blocks**. MAPPO ranged from **10.96% to 84.59%** on those same strata. MPC ranged from **36.61% to 92.30%**, and the rule from **40.11% to 85.10%**. Double DQN left less load unmet than the other controllers in every outage case at the family level. Its larger shortfalls in the midday, long-duration and compounded low-reserve cases are relevant to reliability planning. MAPPO’s lower bill and emissions than the rule came with much less outage coverage, particularly in winter. [Scenario coverage figure](../../../artifacts/person2/model_excellence/stage_d_generalization_2026-12-14/figures/scenario_outage_coverage.png) · [Seasonal coverage figure](../../../artifacts/person2/model_excellence/stage_d_generalization_2026-12-14/figures/seasonal_coverage.png)

## Seeds and worst cases

| Policy | Seed 17 unmet (kWh) | Seed 29 unmet (kWh) | Seed 43 unmet (kWh) | Mean ± seed SD (kWh) |
| --- | ---: | ---: | ---: | ---: |
| MAPPO | 2,661.75 | 2,111.50 | 2,298.94 | 2,357.40 ± 279.75 |
| Double DQN | 327.79 | 479.25 | 243.65 | 350.23 ± 119.39 |

All three Double DQN snapshots individually left less aggregate demand unmet than the rule or MPC. The three seeds’ coverage ranged from **88.53% to 94.17%**. MAPPO’s coverage ranged from **36.29% to 49.46%**, and each seed finished behind the two stronger traditional controllers on aggregate unmet load.

The compounded low-reserve case had the most unmet demand for every controller family. Pooled coverage in that case was **80.33% Double DQN**, **42.60% rule**, **41.94% MPC**, **14.25% MAPPO**, and **2.75% idle**. It combined a low opening SOC, aged capacity, weak PV, high demand and seven-hour outages. Double DQN seed 29 served only **0.70%** of outage demand in the late-start block beginning **2017-01-16**, and its highest block-level unmet load was **68.64 kWh** in the long-duration case on that same block. MPC had **zero coverage** in one aged-battery block. Some MAPPO blocks also reached effectively zero outage coverage. These tail outcomes rule out inferring minimum service from pooled coverage. [Per-seed KPIs](../../../artifacts/person2/model_excellence/stage_d_generalization_2026-12-14/seed_metrics.csv) · [Per-seed condition KPIs](../../../artifacts/person2/model_excellence/stage_d_generalization_2026-12-14/seed_condition_metrics.csv) · [Worst cases and blocks](../../../artifacts/person2/model_excellence/stage_d_generalization_2026-12-14/worst_case_analysis.csv)

## Physical validity, runtime, and preservation

All **320,895 controller-hours** reconciled with the locked calendar, outage masks, exogenous profiles and opening states. There were **zero battery violations, zero grid violations, and zero infeasible commands**. The largest physical residual was **5.27 × 10⁻¹⁵ kWh**. MPC solved all **35,655** requests without fallback. Its solver mean and p95 were **5.71 ms and 8.01 ms**, while its full decision p95 was **10.90 ms**. The largest measured full decision took **123.68 ms** under concurrent execution. The logged maximum solver time was **25.97 ms**. The other controllers’ full decision p95s were **0.43 ms** for idle, **3.15 ms** for the rule, **1.01 ms** for MAPPO and **1.00 ms** for Double DQN.

Rollouts took approximately **4 minutes 10 seconds** on four workers, based on saved rollout timestamps. Seasonal post-processing initially failed by accessing the month attribute directly on a pandas Series. The corrected analysis took about **8 seconds** and used the full saved rollouts, with no repeated evaluation. All **43 targeted tests** passed, including the seasonal aggregation regression test, and the **40 protected checkpoints** matched their hashes before and after execution. No model weights, controller settings or reward weights were changed, and no training transitions were launched. [Latency distributions](../../../artifacts/person2/model_excellence/stage_d_generalization_2026-12-14/latency.csv) · [Completion and physical audit](../../../artifacts/person2/model_excellence/stage_d_generalization_2026-12-14/completed.json) · [Verified final hashes](../../../artifacts/person2/model_excellence/stage_d_generalization_2026-12-14/protected_sha256_after.json)

The evidence supports keeping Double DQN as the learned outage reference, and keeping MPC as the economic and emissions comparator. MAPPO remains a retained comparator with a weaker reliability profile. A deployment decision must account for the observed worst-block failures and evidence from additional households or a forward-time dataset. The Stage D run leaves all selected policies in place.

## Reproduce Stage D

Run from the project root with a fresh output directory. The tests exercise existing physics, causality, fallback, setpoint attribution, and the reserved interval generator without starting RL training.

```powershell
$python = '.venv/Scripts/python.exe'
$output = 'artifacts/person2/model_excellence/stage_d_generalization_repeat1'
& $python -W error -m pytest -q tests/person2/test_stage_d_windows.py tests/person2/test_stage_c_attribution.py tests/person2/test_model_excellence_pilot.py tests/person2/test_environment.py tests/person2/test_outage_control.py tests/person2/test_evaluation.py
& $python -W error scripts/person2/benchmark_stage_d.py --output $output --jobs 4
```

[Stage D additions](../../../configs/person2/model_excellence/stage_d_evaluation.yaml) · [Registered matrix](../../../artifacts/person2/model_excellence/benchmark_design.yaml)

The recovery command `scripts/person2/summarize_stage_d.py --existing-output` was used on the saved rollouts before any figures or summary tables had been produced. It did not evaluate policies again. [Raw hourly evaluation CSVs](../../../artifacts/person2/model_excellence/stage_d_generalization_2026-12-14/hourly/) · [Episode metrics](../../../artifacts/person2/model_excellence/stage_d_generalization_2026-12-14/episode_metrics.csv) · [Figures](../../../artifacts/person2/model_excellence/stage_d_generalization_2026-12-14/figures/)
