# Stage E.2 · Reserve and recovery ablation

## Executive assessment

**Recovery drove most of the improvement in outage coverage and most of the additional battery wear.** Reserve protection alone improved pooled coverage for every seed and reduced fade, but left substantially more unmet demand than either recovery arm. Adding reserve protection to recovery kept most of the reliability improvement while reducing cost and fade, especially for MAPPO. It also reintroduced many no-effect interventions. The two small MAPPO regressions were reproduced by recovery alone. The Double DQN regression appeared only when the two components were combined.

For the next development review, use **combined Double DQN** as the reliability-focused comparator and **reserve-only MAPPO** as the conservative fallback comparator. The latter still has poor outage coverage. None of the four arms warrants promotion from this ablation.

## Design

All six retained snapshots run under four arms on the identical Stage E development calendar. This includes the connected, nominal evening outage, compounded development and winter late-start development cases. Each arm uses the same initial battery state, plant, reward, tariffs, realized load and PV, and outage mask. The chronology uses development data only. The reserved January 2017 failure block remains unopened.

| Arm | Connected reserve cap | Recovery and hysteresis | Islanded dispatch |
| --- | --- | --- | --- |
| A · Original | No wrapper | No wrapper | Original policy |
| B · Reserve only | Limit connected discharge to energy above 35% SOC | No supplemental charging | Original policy |
| C · Recovery only | Pass through discharge decisions | Below 35% SOC, recover to 50% using the existing causal logic | Original policy |
| D · Combined | The existing 35% cap | The existing 35%–50% recovery latch | Original policy |

The original combined implementation is untouched. The recovery-only adapter calls its existing recovery logic and discards decisions that are solely reserve caps. The reserve-only adapter applies the same discharge cap without entering recovery or requesting charging. The baseline and combined arm reproduce Stage E at the episode level. The fixed thresholds, feature inputs and original checkpoint configurations are shared across arms. [Configuration](../../../configs/person2/model_excellence/stage_e2_ablation.yaml) · [Implementation](../../../src/aem/rl/reserve_recovery_ablation.py)

## Statistical and intervention definitions

The paired analysis resamples entire calendar blocks within season, using the same 10,000 draws for all four arms in a comparison. It reports fixed-roster family estimates and separate estimates for each seed. The family estimates weight each of the three retained snapshots equally. Intervals quantify variation across the development blocks conditional on these snapshots and this household. Coverage and related ratios are recomputed from pooled numerators and denominators inside each draw. The factorial interaction is `D − B − C + A`, so a nonzero interaction means the two isolated changes do not simply add together.

An **intervention** changes the two-agent command. An **effective intervention** changes applied battery power relative to the unguarded command projected on that same pre-step state using the realized physical flows. The remainder is a **no-effect intervention**. Interventions in wholly connected episodes measure standby overhead under the tested conditions. A **missed charging opportunity** is a connected hour below 35% SOC with physically feasible charging and no actual charge. Counts depend on the visited battery states, so fewer opportunities can indicate that the policy avoided depletion. Realized flows are available only to the post-decision audit.

## Four-way comparison

Values are fixed-roster means per snapshot across the four development conditions. Throughput is AC charge plus AC discharge. Operating cost is the net electricity bill, excluding battery fade.

| Algorithm and arm | Outage coverage | Unmet demand (kWh) | Net bill (€) | Import CO₂ (kg) | Fade (kWh) | Throughput (kWh) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Double DQN · Original | 91.41% | 60.75 | 439.97 | 1,713.43 | 0.07120 | 2,417.74 |
| Double DQN · Reserve only | 92.80% | 50.94 | 446.11 | 1,724.17 | 0.06873 | 2,352.81 |
| Double DQN · Recovery only | 99.23% | 5.47 | 484.34 | 1,798.99 | 0.07850 | 2,681.80 |
| Double DQN · Combined | 99.07% | 6.55 | 479.78 | 1,790.14 | 0.07371 | 2,536.71 |
| MAPPO · Original | 23.12% | 543.81 | 194.69 | 1,459.50 | 0.03235 | 668.85 |
| MAPPO · Reserve only | 33.76% | 468.53 | 241.64 | 1,539.22 | 0.02373 | 507.33 |
| MAPPO · Recovery only | 83.36% | 117.69 | 444.06 | 1,855.23 | 0.15278 | 4,465.13 |
| MAPPO · Combined | 82.21% | 125.83 | 391.99 | 1,777.84 | 0.06334 | 1,789.26 |

[Full arm metrics, including throughput, SOC and charging opportunities](../../../artifacts/person2/model_excellence/stage_e2_ablation_2026-12-14/arm_metrics.csv) · [Coverage and fade by seed](../../../artifacts/person2/model_excellence/stage_e2_ablation_2026-12-14/figures/coverage_and_fade_by_seed.png)

### Paired component effects

Negative unmet-demand deltas favor the first named arm. The intervals below are descriptive paired calendar-block 95% intervals, with no multiplicity adjustment. The CSV includes per-seed and per-condition intervals, block means and standard deviations.

| Contrast | Double DQN unmet demand Δ (kWh) | MAPPO unmet demand Δ (kWh) |
| --- | ---: | ---: |
| Reserve only − original | −9.81 [−18.20, −2.90] | −75.28 [−91.41, −59.63] |
| Recovery only − original | −55.28 [−90.15, −22.85] | −426.13 [−529.14, −311.34] |
| Combined − original | −54.20 [−87.73, −22.65] | −417.98 [−521.78, −303.02] |
| Combined − recovery only | +1.08 [−0.43, +2.84] | +8.15 [+2.66, +12.72] |
| Factorial interaction | +10.89 [+3.53, +20.72] | +83.43 [+69.23, +97.47] |

Adding recovery to reserve-only removed another **44.39 kWh** of unmet demand for Double DQN and **342.70 kWh** for MAPPO. The positive interaction shows that the isolated reliability gains are subadditive on this panel. Both components can address the same shortfall, and they can also move the policy to different SOC and action trajectories.

Reserve-only reduced fade for **every seed**. Recovery-only increased fade for **every seed**. Adding the cap to recovery reduced family-mean fade by **0.00479 kWh** for Double DQN and **0.08944 kWh** for MAPPO, with paired intervals excluding zero. The MAPPO reduction was **58.5%** relative to recovery-only and saved **€52.07** per snapshot with **8.15 kWh** additional unmet demand. For Double DQN, the same change saved **€4.56** and reduced fade by **6.1%**. The paired reliability difference for Double DQN was inconclusive. [Paired factorial contrasts](../../../artifacts/person2/model_excellence/stage_e2_ablation_2026-12-14/paired_factorial_differences.csv)

## Seed-level results

| Snapshot | Original coverage | Reserve-only coverage | Recovery-only coverage | Combined coverage | Combined cost change (€) | Combined fade change (kWh) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Double DQN 17 | 84.09% | 85.97% | 99.07% | 99.08% | +63.78 | +0.00546 |
| Double DQN 29 | 95.90% | 97.70% | 99.35% | 98.92% | +19.36 | −0.00085 |
| Double DQN 43 | 94.24% | 94.72% | 99.26% | 99.23% | +36.29 | +0.00292 |
| MAPPO 17 | 15.72% | 32.31% | 89.84% | 88.34% | +252.64 | +0.04295 |
| MAPPO 29 | 28.48% | 41.89% | 87.63% | 85.32% | +188.42 | +0.02627 |
| MAPPO 43 | 25.15% | 27.07% | 72.61% | 72.96% | +150.82 | +0.02377 |

Both recovery arms materially improved pooled coverage for all six snapshots. For Double DQN 29 and Double DQN 43, the reserve-only unmet-load intervals touched zero. Its effectiveness varied across blocks even when its pooled direction was favorable. MAPPO 43 gained the least from reserve-only, **1.93 percentage points**, and improved substantially once recovery was enabled.

On Double DQN 29’s **winter late-start development analogue**, coverage was **87.18%, 95.18%, 99.23%, and 98.51%** in A–D order. Missed opportunities were **88, 35, 0, and 0**. Relative to original, recovery-only added **€6.47** and **0.00333 kWh** of fade on that analogue, compared with **€3.78** and **0.000063 kWh** for the combined arm. This compares recovery of the failure mechanism on development data. It does not measure either arm on the excluded January 2017 reserved failure.

## Intervention efficiency

| Arm | Command changes | Applied-power changes | No-effect changes | Effective share |
| --- | ---: | ---: | ---: | ---: |
| Original | 0 | 0 | 0 | — |
| Reserve only | 11,427 | 6,467 | 4,960 | 56.6% |
| Recovery only | 2,606 | 2,606 | 0 | 100% |
| Combined | 14,075 | 7,244 | 6,831 | 51.5% |

The arms each contain 46,782 controller-hours. Every counted no-effect change came from reserve protection. The simulator would already have applied the same power on that hour’s realized flows. Recovery-only made **5.57%** of commands intervention hours. Combined made **30.09%** intervention hours but needed only **904** supplemental grid charges, compared with **2,606** for recovery-only. A reserve cap therefore reduces dependence on recovery while adding frequent commands that the plant may already clip. Across all snapshots, missed opportunities fell from **15,643** in the original arm to **10,545** under reserve-only and **zero** under either recovery arm, measured on each arm’s own state trajectory.

Mean end-to-end decision time averaged **0.664 / 0.673 / 0.669 / 0.683 ms** across seeds in A–D order under the four-worker run. Recovery-only reuses the combined decision routine and suppresses only the cap result, so its observed latency includes the check for a reserve restriction. [Intervention audit by seed, condition and reason](../../../artifacts/person2/model_excellence/stage_e2_ablation_2026-12-14/intervention_efficiency.csv) · [Latency by arm and seed](../../../artifacts/person2/model_excellence/stage_e2_ablation_2026-12-14/latency.csv)

## The three previously observed regressions

The table gives additional unmet demand relative to original in each previously identified development episode. Both isolated arms improved the Double DQN event, while the two MAPPO events followed recovery and appeared unchanged in the combined arm.

| Development episode | Reserve-only Δ (kWh) | Recovery-only Δ (kWh) | Combined Δ (kWh) |
| --- | ---: | ---: | ---: |
| Double DQN 29, evening, block starting 9 Jan 2017 | −0.96159 | −1.57200 | +0.01865 |
| MAPPO 43, compounded, block starting 23 Jul 2016 | 0.00000 | +0.23575 | +0.23575 |
| MAPPO 43, compounded, block starting 26 Aug 2016 | 0.00000 | +0.25300 | +0.25300 |

- **Double DQN 29.** The regression occurred at 19:00 local on 15 January, after the fallback had handed control back to the Battery agent. The combined path had held SOC at exactly 35% ahead of the 17:00 outage. The original arm’s 16:00 grid charge brought it to 35.15%. At 19:00 both policies requested maximum discharge. The combined battery had slightly less energy and supplied 0.79135 kWh against 0.81000 kWh originally. The additional charging in both isolated paths before the outage led to higher entry SOC, at 42.66% for reserve-only and 50% for recovery-only.
- **MAPPO 43, July.** Recovery added 2.080 kWh of grid charge early on 23 July. At 01:00 on 24 July, recovery-only and combined entered the hour at 36.87% SOC and the unchanged actor chose idle. Original and reserve-only entered at 19.67% and chose discharge, serving the full 0.23575 kWh load in that hour. The difference arose in the policy response on the changed state during islanded pass-through.
- **MAPPO 43, August.** Recovery added 2.028 kWh earlier on 27 August. At 23:00, recovery-only and combined had 45.99% SOC and the actor chose idle. Original and reserve-only had 29.22% SOC and the actor served 0.253 kWh via discharge. Both episodes show that additional SOC does not guarantee additional service when islanded dispatch remains learned.

[Regression comparisons](../../../artifacts/person2/model_excellence/stage_e2_ablation_2026-12-14/prior_regressions_by_arm.csv) · [Hourly regression traces](../../../artifacts/person2/model_excellence/stage_e2_ablation_2026-12-14/prior_regressions_hourly.csv) · [Episode-level differences](../../../artifacts/person2/model_excellence/stage_e2_ablation_2026-12-14/paired_episodes.csv) · [Regression SOC figure](../../../artifacts/person2/model_excellence/stage_e2_ablation_2026-12-14/figures/prior_regression_soc.png)

## Recommendation and remaining risks

- **Double DQN.** Carry the **combined** configuration as the reliability-focused development comparator. It preserves nearly all of recovery-only’s improvement, costs less and wears less, although it changes more commands. Reserve-only is the cost- and wear-constrained alternative when a smaller reliability improvement is acceptable. The combined family-mean fade increase was **3.5%**, but Seed 17 exceeded the previous 5% wear screen at **8.3%**. The family mean alone should not clear a per-seed gate.
- **MAPPO.** Carry **reserve-only** as a conservative fallback comparator. It improves coverage and reduces fade at every seed, but its **33.76%** pooled coverage remains weak. Combined is the higher-reliability research comparator because it more than halves recovery-only fade at similar coverage. Its roughly **96%** family-mean fade increase and **€197** higher bill versus original preclude a favorable cost/wear assessment. Recovery also reproduced both islanded idle regressions.
- **Training.** These results justify designing a controlled development study of reliable islanded discharge, especially for MAPPO, with explicit coverage, wear and cost limits. For Double DQN, measure whether removing provably redundant cap requests can preserve the combined arm’s behavior before authorizing a refit. A future training study would need fresh seeds, fixed evaluation definitions, and separately locked holdout conditions. No new training is justified as an automatic next action.

## Physical validation and execution

All **187,128 controller-hours** were completed across 24 snapshot/arm runs. The original and combined arms matched Stage E on the overlapping physical KPI and intervention records. Paired input hashes matched for every episode. There were **zero infeasible commands and zero battery or grid violations**, with maximum physical residual **5.31 × 10⁻¹⁵ kWh**. All 40 protected checkpoints and the original reserve-and-recovery module matched their before/after hashes. **50 targeted regression and integration tests passed.**

Rollouts took approximately **107 seconds** on four workers, based on saved rollout timestamps. A missing plotting import interrupted the final figure generation. The figures were regenerated from the saved records with no repeated rollout. No training or reserved evaluation was run and no configuration was promoted. [Frozen inputs and scope](../../../artifacts/person2/model_excellence/stage_e2_ablation_2026-12-14/manifest.json) · [Completion and audit](../../../artifacts/person2/model_excellence/stage_e2_ablation_2026-12-14/completed.json) · [Verified checkpoints](../../../artifacts/person2/model_excellence/stage_e2_ablation_2026-12-14/protected_sha256_after.json) · [Raw hourly data](../../../artifacts/person2/model_excellence/stage_e2_ablation_2026-12-14/hourly/)

## Reproduction

Run from the repository root with a fresh output path. The test selection contains no training fixtures.

```powershell
$python = '.venv/Scripts/python.exe'
& $python -W error -m pytest -q tests/person2/test_reserve_recovery_ablation.py tests/person2/test_reserve_recovery.py tests/person2/test_stage_d_windows.py tests/person2/test_stage_c_attribution.py tests/person2/test_model_excellence_pilot.py tests/person2/test_environment.py tests/person2/test_outage_control.py tests/person2/test_evaluation.py
& $python -W error scripts/person2/run_stage_e2_ablation.py --output artifacts/person2/model_excellence/stage_e2_ablation_repeat1 --jobs 4
```
