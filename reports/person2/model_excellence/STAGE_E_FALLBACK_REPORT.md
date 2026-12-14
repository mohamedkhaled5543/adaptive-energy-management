# Stage E · Causal reserve and recovery fallback

## Decision

**The fallback improved pooled outage coverage for all six snapshots on development data.** Double DQN Seed 29 improved from **87.18% to 98.51%** on the winter late-start analogue, while its missed low-SOC charging opportunities fell from **88 to zero**. This addresses the observed recharge mechanism on development data. The original reserved failure block remains untested with the wrapper. Keep all selected models unchanged and review the higher operating costs, battery wear, and frequency of interventions before deployment or any refit.

## Scope and architecture

The experiment wraps each frozen selected policy’s two-agent command at the dispatch boundary. Original and fallback arms use the same checkpoint, encoded inputs, reward, plant, timestamps, tariffs, initial state and outage schedule. The wrapper runs after the Battery and Grid agents choose actions and before the simulator applies the command. Its recovery state starts fresh for every episode. It receives only the current public state and prior-hour PV and demand. It uses no forecast, current-hour realized PV or demand, or undisclosed outage schedule. [Fallback implementation](../../../src/aem/rl/reserve_recovery.py) · [Experiment settings](../../../configs/person2/model_excellence/stage_e_fallback.yaml)

- **Reserve protection.** While connected, cap discretionary discharge at the energy available above **35% SOC**, accounting for BMS limits, discharge efficiency and configured self-discharge. The threshold comes from the existing compounded development case’s opening SOC.
- **Recovery and hysteresis.** Enter recovery when connected SOC falls below 35% and leave at **50% SOC**, the existing connected development case’s opening SOC. The added request cannot exceed the charge needed to reach 50% or current BMS headroom. At or above the reserve with the recovery latch off, the guard does not add a charge request.
- **Source priority.** When the lagged load and PV signals indicate surplus, prefer PV-only recovery. Otherwise, if the plant permits grid charging, the guard may coordinate a positive Battery setpoint and enable the Grid permission up to estimated import headroom based on those measurements. Missing readings can delay supplemental recovery. An already adequate charge request passes through.
- **Islanded dispatch.** Release the discretionary reserve and pass through the original decoded command while the grid is unavailable. The fallback leaves the policy’s islanded discharge decisions in control. It does not change curtailment or export permissions, and actual source availability and connection limits are enforced by the simulator.

## Development comparison

The matched panel contains the 100 seasonal validation dates under all three Stage C development conditions. It adds a **four-hour, 20:00 local winter analogue** on the eligible winter validation dates. This analogue reproduces the late timing, with its own validation weather and demand. The 16–22 January 2017 failure block belongs to the reserved calendar and was excluded. The exact reserved failure has therefore not been retested with the wrapper. The original-policy arm is independently checked against the previously saved Stage C metrics on the three common conditions.

A **missed opportunity** is a connected hour below 35% SOC with realized PV or system-permitted grid headroom sufficient for a positive charge, but with zero charge applied. The audit uses realized flows only after the action. A paired count can fall because the guard charges in more eligible hours or because its battery spends less time below reserve. A **no-effect intervention** is a changed command that yields the same applied battery power as the original command would have produced from that same pre-step state and realized local flows. Counts of overrides in wholly connected episodes show reserve overhead when no outages occurred. They do not establish which decisions were false alarms at the time.

Each of the 12 arms ran **7,797 hours**, including **600 hours** on the winter analogue. Total execution was **93,564 controller-hours in 50.63 seconds** on four CPU workers. The original-policy replay reproduced Stage C matched inputs, operating cost, unmet demand, fade and reward/hour on the three shared conditions. Seed-specific paired intervals resample whole calendar blocks within season; both arms and all cases for a sampled block remain together. These intervals describe the development episodes for six fixed policies. [Run manifest](../../../artifacts/person2/model_excellence/stage_e_fallback_2026-12-14/manifest.json) · [Completion and physical checks](../../../artifacts/person2/model_excellence/stage_e_fallback_2026-12-14/completed.json)

## Before and after by seed

Each row pools the same four development conditions for both arms. Costs are net operating bills, excluding battery wear. Throughput is the sum of AC charge and discharge. Coverage pools served and total outage demand.

| Policy | Outage coverage, original → fallback | Unmet demand (kWh), original → fallback | Net bill change (€) | Battery fade (kWh), original → fallback | AC throughput (kWh), original → fallback |
| --- | ---: | ---: | ---: | ---: | ---: |
| Double DQN 17 | 84.09% → 99.08% | 112.57 → 6.52 | +63.78 | 0.06613 → 0.07160 | 2,256.58 → 2,480.25 |
| Double DQN 29 | 95.90% → 98.92% | 28.97 → 7.65 | +19.36 | 0.07533 → 0.07448 | 2,576.86 → 2,576.18 |
| Double DQN 43 | 94.24% → 99.23% | 40.72 → 5.48 | +36.29 | 0.07213 → 0.07505 | 2,419.78 → 2,553.69 |
| MAPPO 17 | 15.72% → 88.34% | 596.10 → 82.45 | +252.64 | 0.02880 → 0.07174 | 403.17 → 1,954.21 |
| MAPPO 29 | 28.48% → 85.32% | 505.88 → 103.83 | +188.42 | 0.05348 → 0.07975 | 1,396.62 → 2,358.86 |
| MAPPO 43 | 25.15% → 72.96% | 529.46 → 191.23 | +150.82 | 0.01477 → 0.03854 | 206.77 → 1,054.70 |

All six pooled reliability results improved. Across the 57 outage-bearing case/block pairs per seed, the fallback increased unmet demand in **three** pairs: **+0.019 kWh** for Double DQN 29 in an evening block and **+0.253 and +0.236 kWh** for MAPPO 43 in two compounded development blocks. Double DQN 17 and all three MAPPO snapshots exceeded 5% relative additional fade, while Double DQN 29 wore slightly less and Double DQN 43 rose 4.05%. Every bill increased. The larger MAPPO reliability gains required 49%–161% more modeled fade and €151–€253 more operating cost. The fallback therefore improved pooled outage service, with substantial economic and wear trade-offs for MAPPO.

[Absolute seed and arm metrics](../../../artifacts/person2/model_excellence/stage_e_fallback_2026-12-14/seed_arm_metrics.csv) · [Paired differences, block SDs and intervals](../../../artifacts/person2/model_excellence/stage_e_fallback_2026-12-14/paired_seed_differences.csv) · [Episode-level changes](../../../artifacts/person2/model_excellence/stage_e_fallback_2026-12-14/paired_episode_differences.csv) · [Reliability and wear figure](../../../artifacts/person2/model_excellence/stage_e_fallback_2026-12-14/figures/seed_reliability_and_wear.png)

## Seed 29 recovery mechanism

On the winter late-start analogue, Seed 29’s pooled unmet demand fell from **12.40 to 1.44 kWh**. Mean SOC during outages rose from **64.45% to 68.78%**. The original policy missed **88 of 98** connected low-SOC charging opportunities. The fallback missed **zero of two** on its visited trajectory. The drop in the denominator matters because the wrapper kept the battery out of the low-SOC state more often. On the hardest original-policy block in this analogue, beginning **9 January 2017**, coverage rose from **74.83% to 95.53%** and unmet demand fell from **8.11 to 1.44 kWh**. Across the analogue the bill rose **€3.78** and modeled fade rose **0.000063 kWh**.

Across all development conditions, Seed 29 missed **484 of 572** eligible opportunities in the original trajectory and **zero of 43** with the fallback. Coverage improved **3.01 percentage points**, the net bill rose **€19.36**, total throughput was nearly unchanged, and modeled capacity fade fell **1.13%**. The paired 95% interval for the coverage change was **[0.00, +6.06] percentage points**. The late analogue interval was **[0.00, +23.47] points**. The gains are observed development results, with uncertainty extending to zero because some resampled blocks contain no improvement. [Seed 29 SOC trajectory](../../../artifacts/person2/model_excellence/stage_e_fallback_2026-12-14/figures/seed29_development_soc.png) · [Hourly controller traces](../../../artifacts/person2/model_excellence/stage_e_fallback_2026-12-14/hourly/)

## Interventions, physical validity, and overhead

The fallback made **14,075 command interventions in 46,782 guarded hours (30.09%)**, including 13,171 reserve caps and 904 supplemental grid charges. There were no supplemental PV recovery interventions on these traces. The targeted tests exercised that branch. **6,831 interventions (48.53%)** had no effect on the applied battery setpoint under the same-state physical check. All of those were reserve caps. In connected-only episodes, the wrapper intervened 4,869 times and increased the operating bill on all six snapshots while reducing connected-case fade. That quantifies standby reserve overhead and exposes the broad activation of this fixed guard, particularly for MAPPO Seeds 17 and 29.

Across all six original arms there were **15,643 missed opportunities**. The guarded arms recorded **zero**, while still visiting 658 qualifying low-SOC hours. The guard leaves islanded dispatch unchanged, so preserving a reserve cannot guarantee that an islanded policy will use it before the outage ends. A lagged PV signal can also misclassify the next hour’s surplus. The guard may choose grid charging at an expensive hour to restore emergency inventory, since no tariff forecast is used to defer recovery.

The physical audit found **zero battery or grid violations** and **zero infeasible commands**. Its maximum residual was **5.31 × 10⁻¹⁵ kWh**. The simulator shed or limited charging as needed under realized plant constraints. **48 targeted and non-training regression tests passed**, including reserve cap/release, hysteresis, PV-only recovery, missing observations, import headroom and recovery through the shared environment. Mean decision latency ranged from **0.51 to 0.59 ms** in the guarded runs. Differences from the original policies were within about **0.013 ms** per seed in these concurrent timings. All 40 protected checkpoint hashes and the reward file hash matched before and after. The run used zero training transitions and zero reserved rollout hours.

[Intervention reasons and no-effect counts](../../../artifacts/person2/model_excellence/stage_e_fallback_2026-12-14/interventions.csv) · [Connected-only overhead](../../../artifacts/person2/model_excellence/stage_e_fallback_2026-12-14/connected_only_overhead.csv) · [Decision latency](../../../artifacts/person2/model_excellence/stage_e_fallback_2026-12-14/latency.csv) · [Verified final checkpoint hashes](../../../artifacts/person2/model_excellence/stage_e_fallback_2026-12-14/checkpoint_sha256_after.json)

## Remaining weaknesses and training decision

Keep the original selected policies and treat this fallback as a development comparator. The development results support the recharge mechanism identified in the failure investigation. They leave open how the wrapped policy behaves on the original reserved failure, how much reserve can be retained with less connected-hour interference, and whether extra cycling can be reduced without sacrificing outage service. The fallback’s state-dependent SOC changes also change the states visited by both agents. This experiment measures the net effect of the full guard and cannot attribute the reliability improvement separately to reserve protection versus supplemental recharge.

**A controlled refit is scientifically justified only as a follow-up against this fallback benchmark.** First compare reserve-only and recovery-only behavior on development data to identify which intervention drives the gains and costs. If large no-effect or all-connected interventions, or MAPPO’s additional wear, still make the wrapper unsuitable, test a prespecified reserve-and-recovery training intervention with fresh matched seeds and the same evaluation reward. Require improved worst-block outage service and explicit limits on operating cost and battery wear. The exact reserved failure remains outside configuration selection. No fallback or model was promoted in this experiment.

## Reproduction

Run from the project root with a fresh output directory. The test command excludes training fixtures.

```powershell
$python = '.venv/Scripts/python.exe'
& $python -W error -m pytest -q tests/person2/test_reserve_recovery.py tests/person2/test_stage_d_windows.py tests/person2/test_stage_c_attribution.py tests/person2/test_model_excellence_pilot.py tests/person2/test_environment.py tests/person2/test_outage_control.py tests/person2/test_evaluation.py
& $python -W error scripts/person2/run_stage_e_fallback.py --output artifacts/person2/model_excellence/stage_e_fallback_repeat1 --jobs 4
```
