# Stage E · Double DQN Seed 29 failure investigation

## Finding

**Seed 29 reproduced 0.704445836% outage coverage because its battery policy depleted the available energy and rarely recharged while the grid was connected.** The battery started at 50% SOC, reached 100% before dawn on the first day, and was empty by the end of the 12:00 hour. The Grid agent continued to permit charging in many empty-battery hours. The Battery agent almost never requested it. The other two Double DQN seeds chose charging much more often on the same observed states and delivered 72.40% and 87.47% coverage on the same block.

The primary classification is **C, policy weakness**, expressed as **D, a generalization failure** in this cold-season, low-PV regime. The evidence establishes the dispatch mechanism and the failure in that regime. It cannot isolate the training mechanism that produced the behavior. No implementation or evaluation defect was found in the reproduced block.

## Exact reproduction and accounting

The replay loaded the selected checkpoint `artifacts/person2/final_optimization/checkpoints/double_dqn_seed29.pt` at training step **114,688**. It used the existing Stage D `late_start` case for the **16–22 January 2017** block in Europe/Berlin, with daily outages from **20:00 to midnight**. The block contains 168 hours and 28 outage hours. Opening SOC was 50% of 13.5 kWh. The schedule and exogenous inputs were taken from the saved Stage D manifest and checked against its per-episode fingerprint.

| Independent calculation | Result |
| --- | ---: |
| Total load in the 28 outage hours | 39.92500 kWh |
| Service from PV | 0.00000 kWh |
| Service from battery | 0.28125 kWh |
| Service from grid | 0.00000 kWh |
| Unmet demand | 39.64375 kWh |
| Coverage, sum of served demand divided by sum of demand | **0.704445836%** |

All six RL snapshots reproduced the saved actions, hourly flows and hourly rewards. The maximum difference in the common numeric fields was **0** at CSV precision. No infeasible submitted commands or physical violations occurred. The largest independent physical residual across the six replays was **2.00 × 10⁻¹⁵ kWh**. All 168 source hours were valid and unflagged for PV or meter interpolation, filled carbon intensity, or copied days. All 40 protected hashes matched before and after. The investigation generated no training transitions and replayed only this existing scenario block. [Replay results](../../../artifacts/person2/model_excellence/stage_e_failure_2026-12-14/seed_reproduction.csv) · [Data quality](../../../artifacts/person2/model_excellence/stage_e_failure_2026-12-14/failing_block_data_quality.csv) · [Scope and hashes](../../../artifacts/person2/model_excellence/stage_e_failure_2026-12-14/manifest.json) · [Final hashes](../../../artifacts/person2/model_excellence/stage_e_failure_2026-12-14/checkpoint_sha256_after.json)

## Hourly mechanism

All times below are local. Power signs follow the simulator convention, with positive values charging the battery. “Applied” incorporates battery headroom and the physical limit on discharging beyond the local deficit.

| Date and time | Battery and Grid decisions | Requested → applied battery power | Consequence |
| --- | --- | ---: | --- |
| 16 Jan, 01:00–02:00 | Maximum charge; Grid permits charging | +5.000 → +5.000 kW, then +2.115 → +2.115 kW | Imports 7.115 kWh for charging and reaches 100% SOC |
| 16 Jan, 07:00 | Maximum discharge; Grid permits charging | −5.000 → −3.242 kW | Supplies morning load and drops SOC to 74.69% |
| 16 Jan, 12:00 | Maximum discharge; Grid permits charging | −4.591 → −4.591 kW | Empties the battery. First-day connected discharge totals 12.807 kWh |
| 16 Jan, 13:00–19:00 | Idle in six hours and a discharge choice constrained to zero in the seventh | 0 → 0 kW | Enters the first outage empty; all 4.977 kWh of outage demand is unmet |
| 17–21 Jan | No connected charging action; Grid permits charging in 73 of 100 connected hours | No charging power | Remains empty throughout five more outages |
| 22 Jan, 15:00–19:00 | One maximum-charge decision, then four half-discharge choices | +5.000 kW charge, then 4.219 kWh of cumulative discharge | Charges to 35.14% SOC and enters the outage at 2.20% SOC |
| 22 Jan, 20:00 | Maximum discharge; current grid outage masks the Grid agent’s proposed permissions and curtailment | −0.28125 → −0.28125 kW | Supplies the week’s only 0.28125 kWh of outage demand |

Seed 29 chose maximum discharge in **all 28 outage hours**. In 27 hours the BMS discharge capability was zero because SOC was zero. The outage discharge delivered exactly the available one-step service in all 28 hours on its visited states. The physical energy shortfall preceded the outage action. The Grid agent proposed 25% curtailment, enabled grid charging and disabled export in all 28 outages. The common decoder set curtailment to zero and disabled both import and export permissions while disconnected. There was no PV to curtail during these outages.

When the battery was empty and the grid was connected, the Grid agent allowed charging in **86 of 123 hours**. The Battery agent chose charging in **one** of those 123 hours. Observed grid import never exceeded 6.645 kW against the 43.5 kW capacity. Battery discharge was clipped when it exceeded local demand, as intended under the configured prohibition on battery export. No network or BMS fault prevented recharge. [All 168 Seed 29 decisions, requested/applied flows and reward components](../../../artifacts/person2/model_excellence/stage_e_failure_2026-12-14/double_dqn_seed29_hourly.csv)

## Seed comparison and same-state evidence

All rows started at 50% SOC and faced exactly 39.925 kWh of outage demand over the week.

| Double DQN seed | First outage entry SOC | Connected charging | Connected discharge | Outage discharge | Unmet demand | Coverage | Battery fade |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 45.83% | 89.160 kWh | 51.905 kWh | 28.905 kWh | 11.020 kWh | 72.40% | 0.005772 kWh |
| 29 | 0.00% | 12.115 kWh | 17.026 kWh | 0.281 kWh | 39.644 kWh | 0.70% | 0.001236 kWh |
| 43 | 54.96% | 64.471 kWh | 29.507 kWh | 34.921 kWh | 5.004 kWh | 87.47% | 0.004602 kWh |

Seeds 17 and 43 requested positive charging power in 69 and 57 connected hours respectively, compared with **three** for Seed 29. Seed 29 selected a charge action in seven connected hours, but four were after reaching full SOC on 16 January, so their requested power was zero. Seed 17 also withheld discharge when it could have served part of some outages, and entered the 20 January outage at 0.55% SOC. Its higher weekly coverage does not indicate recovery on every day.

The frozen networks were evaluated without stepping the simulator on the same **123 connected, empty-battery observations** visited by Seed 29. This controls for the different battery state trajectories across seeds.

| Checkpoint scoring Seed 29’s observations | Battery chooses charge | Grid permits charging | Both choices coincide |
| --- | ---: | ---: | ---: |
| Seed 17 | 80 | 63 | 44 |
| Seed 29 | 1 | 86 | 1 |
| Seed 43 | 97 | 61 | 50 |

At **17:00 on 16 January**, with zero SOC and the grid still connected, Seed 29 ranked idle over maximum charge by **0.01738 Q units**. Seeds 17 and 43 chose maximum charge on that exact input. At 07:00, both peers preferred medium charge on Seed 29’s full-battery input while Seed 29 chose maximum discharge. A charging preference at full SOC would request zero applied power. The score comparisons identify a learned action-ranking difference. Their one-step counts do not predict the peers’ alternate trajectories or validate the numerical accuracy of any Q value. [Daily SOC and coverage](../../../artifacts/person2/model_excellence/stage_e_failure_2026-12-14/daily_outage_trace.csv) · [Per-agent scores on shared states](../../../artifacts/person2/model_excellence/stage_e_failure_2026-12-14/same_state_policy_scores.csv) · [Encoded Seed 29 inputs](../../../artifacts/person2/model_excellence/stage_e_failure_2026-12-14/seed29_encoded_observations.csv) · [SOC and shortfall figure](../../../artifacts/person2/model_excellence/stage_e_failure_2026-12-14/soc_and_unmet_load.png)

## Root-cause classification

| Classification | Assessment |
| --- | --- |
| **A · Implementation bug** | Unsupported in this block. The same checkpoint reproduced both agents’ decisions exactly and passed grid, SOC, power and balance checks. Battery clipping and outage overrides matched the specified controls. |
| **B · Evaluation or data issue** | Unsupported in this block. Hourly service from physical flows agrees with the pooled coverage denominator and numerator. The timestamps, outage mask and inputs match the saved run, and no hours are quality-flagged. |
| **C · Policy weakness** | Established. The Battery agent drained its reserve before the first outage and seldom charged when physically able and permitted. The Grid agent alone cannot create charging without a positive Battery command. The primary failure mechanism is reserve depletion followed by failure to recover. |
| **D · Generalization failure** | Established as an observed regime failure, with the individual effects of temperature, load and PV unresolved. Seed 29 left **0 kWh** unmet across the other 21 saved late-start blocks. The failing block averaged **0.273 kWh/day PV and 38.15 kWh/day demand**, compared with **10.95 and 28.76** respectively on training winter days. Both daily means fall within the observed marginal training ranges. Existing saved runs on the same dates gave Seed 29 only **5.73%** coverage under the nominal 17:00 schedule, **15.14%** under midday outages, and **3.17%** under long outages. The later start cannot explain the failure on its own. |
| **E · Training instability** | Plausible contributor, unproven cause. Only **3.94%** of Seed 29’s sampled training hours were islanded, with a fixed 17:00 four-hour schedule when an outage was active. Validation reward/hour peaked at **−0.09821** at the selected step and ended at **−0.17607**. The selected checkpoint’s nominal outage validation unmet demand was only **7.88 kWh** over its full validation panel. There is no saved per-transition replay distribution or matched intermediate-checkpoint test on this block to trace when the recharge ranking emerged. |

The encoder contains SOC, feasible charge/discharge power, current grid availability, local clock and lagged PV, demand and carbon. The Battery agent also sees current import price. It has no announced outage start, upcoming net-load forecast, or explicit reserve requirement. Those limits make preparation harder. They cannot explain the difference between these seeds on identical encoded states. The saved data permit a distinction between **known empty SOC** and **unknown future outage timing**.

Reward accounting also reconciles. Seed 29 incurred **−792.875** units from unserved energy alone, versus **−220.400** for Seed 17 and **−100.086** for Seed 43. The block’s lower bill (**€74.42** versus **€87.73** and **€87.52**) and lower modeled wear could not compensate. Operating cost, emissions, degradation, curtailment, infeasibility and terminal-inventory terms are recorded at every hour. The immediate shortfall penalty is strong once the outage arrives. The objective has no explicit connected-state reserve term, and the terminal-inventory term settles at episode end. This is a plausible credit-assignment problem for a delayed shortfall. The replay does not show that changing reward weights would resolve it. [Training weather comparison](../../../artifacts/person2/model_excellence/stage_e_failure_2026-12-14/training_weather_context.csv) · [Saved Stage D timing comparisons](../../../artifacts/person2/model_excellence/stage_e_failure_2026-12-14/same_block_saved_stage_d_context.csv) · [Training diagnostics](../../../artifacts/person2/model_excellence/stage_e_failure_2026-12-14/retained_training_diagnostics.csv)

## MAPPO comparison

MAPPO reproduced the same broad reserve failure on this block. **None of its three snapshots charged the battery at any point.** Seeds 17 and 29 spent essentially all opening inventory before the outages, giving **0.000000%** and **0.000074%** coverage. Seed 43 preserved its initial stock until outages and delivered **6.404 kWh**, or **16.04%** coverage, but never replenished it. The common low-PV regime exposed reserve depletion in multiple policies. Seed 43’s failure mode shows that preserving initial SOC alone cannot sustain repeated outages without recharge. [MAPPO seed and daily traces](../../../artifacts/person2/model_excellence/stage_e_failure_2026-12-14/seed_reproduction.csv)

## Corrective actions and training decision

1. **Make repeated-outage recovery a validation requirement.** Preregister a development-only matrix crossing low PV, high load, inherited empty SOC, and successive outages. Track SOC at first outage, the worst daily coverage, consecutive empty hours, and missed charging opportunities with both agents’ actions logged. Use this investigated block as a regression test for the known failure. Keep a fresh locked evaluation for any subsequent promotion claim.
2. **Test a causal reserve-and-recovery fallback on development data before refitting.** Give the fallback authority to coordinate both a battery charge command and grid charging permission when grid service has returned and usable SOC is below a predefined minimum. In connected operation, cap discretionary discharge at the reserve floor unless load supply requires it. Measure the reliability, operating bill, emissions and throughput trade-offs against the unmodified policies and SOC-reserve rule.
3. **Authorize a controlled training study only after reviewing the fallback and development diagnostics.** The repeated low-SOC behavior justifies investigating a recovery-focused curriculum, with winter low-PV episodes and varied outage timing under identical compute and several independent seeds. Isolate the changed component, keep the evaluation reward and deployment constraints fixed, log low-SOC replay coverage and policy margins, and compare worst-block service as well as mean reward. If the fallback already solves the failure at acceptable cost and wear, assess whether a refit adds value.

**No additional training was run.** This investigation supports a targeted development study. It provides no basis to promote a policy or to use the investigated block for hyperparameter selection.

## Reproduction

Run from the repository root with a fresh output directory. The command uses the exact saved Stage D windows and the six selected checkpoint files without expanding the evaluation matrix.

```powershell
& .venv/Scripts/python.exe -W error scripts/person2/investigate_stage_e.py --output artifacts/person2/model_excellence/stage_e_failure_repeat1
```
