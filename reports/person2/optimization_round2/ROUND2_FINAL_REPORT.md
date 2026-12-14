# Optimization Round 2

## Executive summary

**Retain both selected checkpoint sets.** Neither challenger passed the two-seed screen. MAPPO’s Huber critic reduced critic gradients and produced a small, inconsistent validation gain with higher wear. Dueling Double DQN reduced outage coverage on both seeds. Round 2 independently replayed 28,524 historical hours and reconciled the negative KPI examples as signed policy differences.

## Initial baseline

These are the retained checkpoints on the historical seasonal benchmark. Values are means ± sample SD across seeds 17, 29 and 43. Each checkpoint ran for 2,377 hours per condition.

| Algorithm and condition | Reward/hour | Net bill (€) | Import CO₂ (kg) | Unmet outage demand (kWh) | Outage coverage | PV utilization |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MAPPO, connected | 0.00536 ± 0.00388 | −88.03 ± 10.69 | 373.31 ± 20.43 | 0.00 | — | 100.00% |
| Double DQN, connected | −0.00783 ± 0.00116 | −46.17 ± 4.86 | 412.31 ± 10.13 | 0.00 | — | 98.75% |
| MAPPO, evening outage | −1.19657 ± 0.13107 | −101.16 ± 12.17 | 301.97 ± 17.66 | 143.81 ± 16.09 | 45.94% ± 6.05 pp | 91.40% |
| Double DQN, evening outage | −0.16100 ± 0.16633 | −31.32 ± 4.86 | 378.73 ± 11.96 | 16.68 ± 19.95 | 93.73% ± 7.50 pp | 90.60% |

The retained training logs report mean selected validation scores of −0.81823 for MAPPO and −0.11326 for Double DQN on their original validation protocol. Compare Round 2 arms using the matched control results collected on the same chronological development panel. [Replayed baseline](../../../artifacts/person2/optimization_round2/audit_2026-12-14/baseline_hourly_replay.csv) · [Prior baseline training diagnosis](../optimization/BASELINE_DIAGNOSIS.md)

## Problems and scope

The audit covered both algorithms, buffers, training and checkpoint selection, observation causality, dispatch and battery provenance, objectives, KPIs, dated partitions, scripts, tests and previous optimization artifacts. MAPPO’s large critic gradients and inconsistent greedy validation motivated a Huber critic ablation. Double DQN’s sparse outage exposure and the equivalence of some actions under physical constraints motivated a dueling head ablation. The historical seasonal split interleaves training and test dates. The data represent one household and permit short upstream interpolations.

The previous optimization already explored static learning rates, entropy and PPO clip settings, GAE, rollout cadence, network width, target-sync cadence, exploration, replay capacity and other optimizer settings. Combined training-only domain randomization missed reliability gates in both algorithms. Round 2 leaves the broad randomization and the common reward fixed for the two algorithm ablations. [Baseline diagnosis](BASELINE_DIAGNOSIS.md) · [Ranked experiment plan](EXPERIMENT_PLAN.md)

## Physical validation and tests

Reconstructed totals reconcile against the retained benchmark’s stored block and seed records. The audit also reconstructed both saved hourly demos and replayed 28,524 hours from six retained checkpoints, with a maximum residual of 4.66 × 10⁻¹⁵ kWh. Checks covered source accounting, AC and battery balances, SOC and limits, outage isolation, tariffs and imported emissions. The historical reserve tables were reconciled from their saved per-policy aggregates. The post-change suite passed all 110 tests with warnings treated as errors. [Audit artifacts](../../../artifacts/person2/optimization_round2/audit_2026-12-14/) · [Archive and retained hashes](../../../artifacts/person2/optimization_round2/checkpoint_sha256_manifest.csv)

## Configurations and reproducibility

The MAPPO control uses Adam at 0.0001, four PPO epochs, clip 0.2, GAE λ 0.95, entropy 0.03 and 2,048-step rollouts. The challenger replaces MSE with Huber critic loss at δ = 1 and retains the remaining settings. The Double DQN control uses Adam at 0.0003, width 64, 50,000-transition uniform replay, warmup 512 and target synchronization every 512 steps. The challenger adds a state-value head and centers action advantages while keeping width, replay, exploration and optimization settings fixed.

Each run preserves its resolved configuration, policy checkpoint and digest, training and validation logs, physical checks and single-thread CPU inference timing. Both algorithms use the same chronological date windows and fixed evaluation reward. [Experiment YAML](../../../configs/person2/optimization_round2/experiment.yaml)

## Experiments and training budget

| Stage | Trials | Transitions | Elapsed wall time | Checkpoint validation replay |
| --- | ---: | ---: | ---: | ---: |
| Smoke | 4 | 4,096 | 57 seconds with 2 workers | 9,780 hours |
| Screening | 8 | 65,536 | 157 seconds with 4 workers | 19,560 hours |
| Total | 12 | 69,632 | 215 seconds | 29,340 hours |

All experimental checkpoint replays passed physical validation, with residuals at most 2.32 × 10⁻¹⁵ kWh. Inference timings capture greedy action selection inside these CPU runs and include concurrent CPU load. [Smoke results](../../../artifacts/person2/optimization_round2/smoke_2026-12-14/results.csv) · [Screening results](../../../artifacts/person2/optimization_round2/screening_2026-12-14/results.csv)

## Ablations and promotion decision

Differences are challenger minus matched control. The ± values are sample SD across the two paired seeds. The small screen supports directional comparisons. Confidence intervals for confirmation require a larger independent seed sample.

| Challenger | Control reward/hour | Challenger reward/hour | Paired reward/hour change | Paired outage unmet change (kWh) | Worst coverage change | Mean fade change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MAPPO, Huber critic | −1.81138 | −1.80696 | +0.00442 ± 0.02910 | −0.48 ± 3.69 | −0.89 pp | +39.9% |
| Double DQN, dueling head | −1.17602 | −1.43031 | −0.25429 ± 0.14527 | +31.48 ± 18.05 | −18.43 pp | −25.6% |

- **MAPPO.** Huber passed both outage reliability thresholds. It missed the +0.005 reward/hour minimum and exceeded the 5% mean fade limit. Absolute mean fade rose from 0.00247 to 0.00346 kWh per validation replay. Bill and imported CO₂ fell by €4.03 and 6.53 kg on average, while throughput-based replacement wear rose by €6.41. Final minibatch-averaged critic gradient norms fell from 52.83 and 9.64 to 0.99 and 0.38. Final actor norms remained around 0.11–0.12, mean policy entropy around 1.844 nats, and per-agent approximate KL below 0.00026. Final post-update explained variance was about 0.001 for seed 17 in both arms and rose from 0.034 to 0.072 in seed 29. The improved seed-29 value fit accompanied a 0.01616 reward/hour decline and 2.13 kWh more unmet load on that seed.
- **Double DQN.** The dueling head failed the reward and both reliability criteria. It increased unmet outage demand by 44.24 and 18.71 kWh on the two seeds. Sampled replay contained about 6.35% and 5.12% outage transitions for the respective seeds in both arms. Final mean absolute TD error increased for both agents in both pairs. Mean PV utilization fell by 1.77 pp and action latency rose by about 0.33 ms in these concurrent runs.

[Matched differences and standard deviations](../../../artifacts/person2/optimization_round2/screening_2026-12-14/paired_screening_summary.csv) · [Per-seed differences](../../../artifacts/person2/optimization_round2/screening_2026-12-14/paired_screening_differences.csv) · [Gate results](../../../artifacts/person2/optimization_round2/screening_2026-12-14/screening_gates.csv) · [Screening comparison plot](../../../artifacts/person2/optimization_round2/screening_2026-12-14/screening_comparison.png)

## Generalization and next experiment

The screen tested first-half 2017 conditions after training on pre-2017 dates. MAPPO’s two seeds disagreed on the direction of the greedy validation effect even though its training reward/hour was almost identical between arms. This does not distinguish undertraining, policy sensitivity to deviations from the training outage schedule, and overfitting. Double DQN’s dueling variant worsened coverage on both development seeds. Fresh-seed confirmation and reserved stress evaluation were gated on a successful screen, and both challengers failed. The prior reserved results describe the retained policies and previous experiments only.

| Algorithm | Recommended checkpoints |
| --- | --- |
| MAPPO | `artifacts/person2/final_optimization/checkpoints/mappo_seed{17,29,43}.pt` |
| Independent Double DQN | `artifacts/person2/final_optimization/checkpoints/double_dqn_seed{17,29,43}.pt` |

Keep the existing retained configuration for both algorithms. Neither Round 2 arm earned a new selected checkpoint. Choosing a single seed from the historical held-out scores would condition selection on test outcomes.

The next experiment should vary only the training outage start hour in a narrow evening window, with duration, frequency, initial SOC, battery age, PV and load held fixed. Use four matched seeds per arm, two algorithms and 16,384 transitions per trial. The resulting ceiling is **262,144 transitions**. Based on the observed four-worker screen, budget **10–15 minutes of local CPU wall time** including validation and checkpoint replay. Confirm any winner on a fresh, locked synthetic panel and independent training seeds after reviewing that screen.

## Reproduction commands

Run from the project root with an activated project Python environment and a fresh suffix.

```powershell
$round2 = 'artifacts/person2/optimization_round2'
python -W error -m pytest -q
python scripts/person2/audit_optimization_round2.py --output "$round2/audit_repeat1"
python -W error scripts/person2/run_optimization_round2.py --stage smoke --audit-pass "$round2/audit_repeat1/audit_pass.json" --output "$round2/smoke_repeat1" --jobs 2
python -W error scripts/person2/run_optimization_round2.py --stage screening --audit-pass "$round2/audit_repeat1/audit_pass.json" --smoke-pass "$round2/smoke_repeat1/smoke_pass.json" --output "$round2/screening_repeat1" --jobs 4
```
