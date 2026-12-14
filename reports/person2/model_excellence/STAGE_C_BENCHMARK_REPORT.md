# Stage C · Full controller benchmark

## Decision

**Retain the six selected RL snapshots.** Standard causal MPC delivered the lowest operating bill and imported emissions, but served less outage demand than the SOC-reserve rule despite 3.57× its battery fade. The 5× MPC wear-price diagnostic improved outage coverage while reducing fade relative to standard MPC, at the expense of higher bills and emissions. The selected Double DQN set provided the strongest outage reliability on this validation panel. No controller was promoted.

## Protocol, budget, and physical checks

The benchmark used all 100 designated validation dates in 26 contiguous blocks, replayed under the existing connected, standard evening outage, and compounded development conditions. The exogenous timeline, tariffs, outage masks and opening battery state matched across the entire roster, checked by per-episode fingerprints. Each controller ran 7,197 hours. Nine primary policies represented idle, the Stage B SOC-reserve rule, the Stage B causal MPC, and all three seeds each of the retained MAPPO and Double DQN. Two additional MPC diagnostics multiplied only the optimizer’s internal battery-wear price by 2 or 5. The dispatch simulator, forecast method, settings of the primary controllers, physical costs and evaluation reward were held fixed.

The run consumed **79,167 controller-hours** of a **100,758-hour ceiling**, including 21,591 MPC decisions. Actual wall time was **91.49 seconds on four local workers**, including analysis and figure generation. Summed worker CPU time for the trajectories was 271.91 seconds. The run used zero RL training transitions and zero reserved rollout hours. All 40 protected hashes matched their Stage A inventory before and after execution.

Each rollout had independent accounting checks on SOC, power, battery fade, AC and storage balance, grid limits, outage isolation, and unmet demand and PV ratios. There were zero infeasible submitted commands and zero applied battery or grid violations. The maximum physical residual was **5.31 × 10⁻¹⁵ kWh**. The **40 targeted tests** covered causal forecasts and fallback, plus explicit attribution checks that exercised binding SOC and grid limits even though those limits did not trim a submitted setpoint in the production traces. [Execution manifest](../../../artifacts/person2/model_excellence/stage_c_benchmark_2026-12-14/manifest.json) · [Runtime and physical audit](../../../artifacts/person2/model_excellence/stage_c_benchmark_2026-12-14/completed.json) · [Verified final hashes](../../../artifacts/person2/model_excellence/stage_c_benchmark_2026-12-14/protected_sha256_after.json)

## Controller comparison

These are pooled validation KPIs per controller, averaged over the three retained snapshots for each RL family. Net operating bill excludes battery wear. All recorded unmet demand occurred during outages. Outage coverage, PV utilization and autarky use ratios of summed physical quantities. Latency includes reading the available observations and choosing a command under the four-worker benchmark load. Timing groups may have run under different levels of CPU contention.

| Controller | Net bill (€) | Import CO₂ (kg) | Unmet load (kWh) | Outage coverage | Fade (kWh) | PV utilization | Energy autarky | Mean decision (ms) | Adjusted setpoints |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Idle | 120.70 | 1,343.23 | 551.48 | 9.69% | 0.00000 | 96.86% | 34.90% | 0.28 | 0.00% |
| SOC-reserve rule | 208.83 | 1,341.30 | 234.23 | 61.64% | 0.02305 | 96.86% | 38.80% | 2.12 | 13.89% |
| Causal MPC | 3.96 | 939.10 | 266.90 | 56.29% | 0.08218 | 98.59% | 50.16% | 7.99 | 46.76% |
| MAPPO | 78.61 | 1,256.36 | 454.77 | 25.52% | 0.03022 | 96.86% | 35.42% | 0.76 | 27.02% |
| Double DQN | 299.72 | 1,483.33 | 49.37 | 91.92% | 0.06042 | 95.75% | 39.75% | 0.72 | 38.11% |

The standard MPC solver had mean / median / p95 / maximum latency of 5.73 / 5.65 / 7.86 / 28.85 ms. All three MPC arms finished with zero fallbacks. [Controller statistics](../../../artifacts/person2/model_excellence/stage_c_benchmark_2026-12-14/controller_statistics.csv) · [Latency distribution](../../../artifacts/person2/model_excellence/stage_c_benchmark_2026-12-14/runtime_summary.csv) · [Comparison figure](../../../artifacts/person2/model_excellence/stage_c_benchmark_2026-12-14/figures/controller_kpis.png)

## A · Where the simulator adjusted MPC setpoints

The diagnostic separates the BMS power/SOC check, realized source/sink check, and grid import/export interventions in the simulator’s order. It reconciles the sum of trimmed power against the change between each submitted and applied setpoint. The reconstructed pilot uses the saved commands and realized flows to recover limiter events. The full benchmark additionally records the simulator’s own notes and the estimated applied power already anticipated by the planner.

| Adjustment reason, hourly events | Stage B MPC | Stage B rule | Stage C MPC | Stage C rule |
| --- | ---: | ---: | ---: | ---: |
| All adjusted battery setpoints | 207 | 47 | 3,365 | 1,000 |
| Battery setpoint clipping, simulator first-stage event | 207 | 47 | 3,365 | 1,000 |
| Equipment power, SOC or retirement bounds | 0 | 0 | 0 | 0 |
| Connected PV-only charge request exceeds realized surplus | 26 | 22 | 765 | 664 |
| Connected discharge exceeds realized net load, with battery export prohibited | 136 | 0 | 2,020 | 21 |
| Outage source/sink limit | 45 | 25 | 580 | 315 |
| Grid import limit | 0 | 0 | 0 | 0 |
| Grid export limit or export permission | 0 | 0 | 0 | 0 |
| Automatic backup override or other intervention changing the battery setpoint | 0 | 0 | 0 | 0 |

Battery setpoint clipping is the parent event for the source/sink reasons, so the parent count should not be added to its subtypes. The zero SOC count refers to additional post-command adjustments. The controllers use BMS headroom when constructing commands, so SOC can constrain dispatch before the simulator receives a setpoint. Forced PV curtailment and unmet demand can still occur without changing the battery command.

The planner searches discrete requests such as half and full discharge. It scores the **projected feasible power** under its forecast, then passes the **original discrete request** to the simulator. Thus it can intentionally request capacity above the available local sink while expecting the plant to apply only a fraction. It anticipated a trim on **207/207** realized pilot MPC adjustments and **3,318/3,365 (98.6%)** of realized benchmark adjustments. The other 47 benchmark trims were absent from the forecast projection. In contrast, the rule directly sizes its request to its estimated surplus or deficit, so it anticipated none of its 1,000 actual trims. A future validation-only ablation should test sending the projected first-hour command and measure whether that reduces intervention without sacrificing resilience to forecast errors. The Stage C rollout used the original policy throughout. [Pilot reconciliation](../../../artifacts/person2/model_excellence/stage_c_benchmark_2026-12-14/stage_b_adjustment_reconciliation_summary.csv) · [Benchmark limiter counts](../../../artifacts/person2/model_excellence/stage_c_benchmark_2026-12-14/adjustment_reasons.csv) · [Forecast versus applied adjustments](../../../artifacts/person2/model_excellence/stage_c_benchmark_2026-12-14/forecast_adjustments.csv) · [Adjustment figure](../../../artifacts/person2/model_excellence/stage_c_benchmark_2026-12-14/figures/setpoint_adjustments.png)

## B · What the additional battery wear bought

Battery fade in this plant is proportional to AC discharge throughput. The Stage B MPC/rule fade ratio of 3.85 fell to **3.57** on Stage C. Standard MPC discharged **865.95 kWh connected and 284.58 kWh in outages**. The rule discharged **5.45 kWh connected and 317.25 kWh in outages**. Standard MPC therefore incurred the entire net wear increase through connected dispatch, partly offset by less discharge during outages. The connected cycling reduced the bill and imported emissions. Standard MPC left **32.67 kWh more** demand unmet than the rule, and the paired 95% interval was **[−8.02, +70.13] kWh**.

| Wear setting | Connected fade (kWh) | Outage fade (kWh) | Unmet load (kWh) | Coverage | Net bill (€) | Import CO₂ (kg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rule | 0.00039 | 0.02266 | 234.23 | 61.64% | 208.83 | 1,341.30 |
| Standard MPC | 0.06185 | 0.02033 | 266.90 | 56.29% | 3.96 | 939.10 |
| MPC, 2× internal wear price | 0.05574 | 0.02097 | 257.91 | 57.76% | 19.56 | 965.83 |
| MPC, 5× internal wear price | 0.00000 | 0.02657 | 179.47 | 70.61% | 157.34 | 1,343.23 |

The **5× diagnostic** eliminated connected discharge, reduced total fade **67.7%** versus standard MPC, and cut unmet load by **87.44 kWh** (paired 95% interval **[−125.50, −51.14]**). Against the rule, it cut unmet load by **54.77 kWh** with **0.00352 kWh** more fade, all during outages. It also gave up most of standard MPC’s bill and emissions advantage. Standard MPC’s bill advantage over the rule was about **€128.00** after capacity-loss wear, but would reverse to an approximately **€179.48 disadvantage** under the repository’s warranty-throughput wear valuation. This distinction matters for interpreting economic cycling. The 5× arm is evidence for reviewing a stronger reliability-focused MPC comparator, with its economics, fade and retained Double DQN coverage considered together. It remains a validation diagnostic. [Reliability versus fade figure](../../../artifacts/person2/model_excellence/stage_c_benchmark_2026-12-14/figures/reliability_and_battery_fade.png) · [Individual episode totals](../../../artifacts/person2/model_excellence/stage_c_benchmark_2026-12-14/episode_metrics.csv)

## D–E · Paired statistics and generalization limits

The paired intervals use 10,000 shared calendar-block bootstrap draws, stratified by the season of block start. All conditions and controller observations in a block are resampled together. Each ratio is recomputed from summed quantities in each draw. The pooled deltas below estimate the change across the full validation panel. The SD describes the spread of the 26 paired block deltas. For learned policies the analysis averages their three retained snapshots per block and is conditional on that roster. Seed-to-seed sample SDs for coverage were **7.39 percentage points for MAPPO** and **6.20 points for Double DQN**. These intervals describe calendar-block variability rather than the distribution of future retrains. They support exploratory comparisons within this household, without a significance claim across the full metric and controller family.

| Challenger minus reference | KPI | Pooled difference | Paired block SD | Paired 95% interval |
| --- | --- | ---: | ---: | ---: |
| Standard MPC − rule | Net operating bill (€) | −204.87 | 4.89 | [−252.06, −159.82] |
| Standard MPC − rule | Import emissions (kg) | −402.20 | 12.34 | [−519.49, −290.42] |
| Standard MPC − rule | Outage coverage (pp) | −5.35 | 11.93 | [−10.95, +1.40] |
| Standard MPC − rule | Fade (kWh) | +0.05913 | 0.00195 | [+0.04094, +0.07822] |
| Double DQN − standard MPC | Unmet load (kWh) | −217.54 | 15.77 | [−319.79, −130.46] |
| MAPPO − standard MPC | Unmet load (kWh) | +187.87 | 10.49 | [+101.33, +275.02] |

On the unchanged evening and compounded development cases respectively, standard MPC left **96.41 and 170.49 kWh** unmet, compared with **85.41 and 148.82 kWh** for the rule. Double DQN left **12.66 and 36.71 kWh** unmet. Every controller supplied all load on the connected condition. These are non-reserved development results from one household. Stage D, including any reserved-case performance estimate or shortlist selection, requires a separate review. [All paired differences, SDs and intervals](../../../artifacts/person2/model_excellence/stage_c_benchmark_2026-12-14/paired_statistics.csv) · [Individual paired blocks](../../../artifacts/person2/model_excellence/stage_c_benchmark_2026-12-14/paired_block_differences.csv) · [Retained seed variability](../../../artifacts/person2/model_excellence/stage_c_benchmark_2026-12-14/retained_seed_variability.csv)

## Reproduce Stage C

Run from the repository root using a new output directory. The final command explains historical pilot adjustments from its saved CSV without adding evaluation or training hours.

```powershell
$python = '.venv/Scripts/python.exe'
$output = 'artifacts/person2/model_excellence/stage_c_benchmark_repeat1'
& $python -W error -m pytest -q tests/person2/test_stage_c_attribution.py tests/person2/test_model_excellence_pilot.py tests/person2/test_environment.py tests/person2/test_outage_control.py tests/person2/test_evaluation.py
& $python -W error scripts/person2/benchmark_stage_c.py --output $output --jobs 4
& $python -W error scripts/person2/reconcile_stage_b_adjustments.py --output $output
```

[Registered Stage C configuration](../../../configs/person2/model_excellence/stage_c_benchmark.yaml) · [Raw hourly evaluation CSVs](../../../artifacts/person2/model_excellence/stage_c_benchmark_2026-12-14/hourly/) · [Figures](../../../artifacts/person2/model_excellence/stage_c_benchmark_2026-12-14/figures/)
