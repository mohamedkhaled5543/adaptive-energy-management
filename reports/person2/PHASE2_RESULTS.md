# Final Phase 2 optimization results

## Completed training and selection

Both algorithms completed 1,024-step smoke training, followed by 131,072 steps for each of seeds 17, 29 and 43. Each full run trained with direct battery authority during outages and the same shared reward. Concurrent single-thread CPU workers took about 385–386 seconds per MAPPO seed and 391–392 seconds per Double DQN seed, including scheduled validation.

| Algorithm | Selected step, seed 17 | Seed 29 | Seed 43 | First mean validation reward/hour | Final mean | Mean selected validation score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MAPPO | 81,920 | 114,688 | 16,384 | −0.869 | −0.884 | −0.818 |
| Independent Double DQN | 131,072 | 114,688 | 131,072 | −0.679 | −0.139 | −0.113 |

The validation criterion equally weights reward per hour in the normal and outage validation scenarios. It selects Independent Double DQN for this shared objective. Selection uses validation results only. MAPPO improved for seed 29 by the final snapshot, declined for seed 43, and changed little for seed 17. A negative reward under this signed, multi-term objective does not establish failure.

### Update and exploration diagnostics

- **MAPPO.** Each seed made 64 rollout updates. All recorded losses, entropy values and gradient norms were finite, with fail-on-nonfinite gradient clipping enabled. At the final update, battery entropy was 1.48–1.58 nats and grid entropy was 2.04–2.07 nats across seeds. The final critic MSE ranged from 15.26 to 427.66 and the mean pre-clip gradient norm from 10.16 to 39.56, indicating sharply different update scales. The last training interval showed realized battery discharge in 36.5–38.4% of sampled outage hours. Stochastic training action frequencies differ from greedy deployment frequencies.
- **Independent Double DQN.** Each seed made 32,641 replay updates. Replay reached 50,000 transitions, epsilon reached 0.05, and the 512-step synchronization schedule yielded 256 target copies over 131,072 steps. Final battery Huber loss ranged from 0.129 to 0.409 and grid Huber loss from 0.186 to 0.419. In those final batches, mean absolute selected Q-values ranged from 8.68 to 10.21 for Battery and 9.74 to 11.68 for Grid. These are finite optimization diagnostics, not proof of calibrated Q-values. Realized battery discharge covered 58.3–66.7% of outage hours in the last training interval.

[MAPPO diagnostics](../../artifacts/person2/final_optimization/figures/mappo_update_diagnostics.png) · [Double DQN diagnostics](../../artifacts/person2/final_optimization/figures/double_dqn_update_diagnostics.png) · [Per-seed diagnostic values](../../artifacts/person2/final_optimization/training_logs/training_diagnostics.csv) · [Per-interval training actions](../../artifacts/person2/final_optimization/training_logs/training_action_distributions.csv)

## Absolute held-out results

The base and standard outage cases each contain 2,377 hours. The standard outage case includes 396 disconnected hours and starts each block at 50% SOC. Learned-policy totals are three-seed means, with sample SD shown for bill, emissions, and unmet load. Idle uses the same agent-control mode and supplies one deterministic run.

| Case | Controller | Net bill, EUR | Import CO₂, kg | Unmet demand, kWh | Reward/hour |
| --- | --- | ---: | ---: | ---: | ---: |
| Base | Idle | −64.68 | 417.89 | 0.00 | +0.00611 |
| Base | MAPPO | −88.03 ± 10.69 | 373.31 ± 20.43 | 0.00 ± 0.00 | +0.00536 |
| Base | Double DQN | −46.17 ± 4.86 | 412.31 ± 10.13 | 0.00 ± 0.00 | −0.00783 |
| Outage | Idle | −85.68 | 334.70 | 179.79 | −1.49358 |
| Outage | MAPPO | −101.16 ± 12.17 | 301.97 ± 17.66 | 143.81 ± 16.09 | −1.19657 |
| Outage | Double DQN | −31.32 ± 4.86 | 378.74 ± 11.96 | 16.68 ± 19.95 | −0.16100 |

| Case | Controller | Cumulative reward | Served | Outage served | PV autarky | Grid dependency | PV utilization | Battery discharge, kWh | Capacity fade, kWh |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | Idle | +14.53 | 100.00% | — | 42.06% | 57.94% | 100.00% | 0.00 | 0.00000 |
| Base | MAPPO | +12.75 | 100.00% | — | 42.92% | 51.06% | 100.00% | 133.22 | 0.00952 |
| Base | Double DQN | −18.61 | 100.00% | — | 45.81% | 51.34% | 98.75% | 176.48 | 0.01261 |
| Outage | Idle | −3,550.25 | 88.25% | 32.42% | 42.06% | 46.19% | 91.40% | 0.00 | 0.00000 |
| Outage | MAPPO | −2,844.26 | 90.60% | 45.94% | 42.92% | 41.01% | 91.40% | 143.09 | 0.01022 |
| Outage | Double DQN | −382.69 | 98.91% | 93.73% | 48.47% | 46.32% | 90.60% | 281.32 | 0.02009 |

All three controllers served every base-test load. MAPPO's negative base bill reflects €241.50 of imports and €329.53 in export revenue. Idle imported €267.77 and received €332.45 for exports. The difference is a €23.36 lower net bill and 44.58 kg less import CO₂ for MAPPO. At capacity-loss pricing, its base bill plus wear was −€75.66 relative to idle's −€64.68. Under full replacement-throughput pricing it was −€26.18. Double DQN had the highest base PV autarky, with a higher base bill and more fade than MAPPO.

In the standard outage, Double DQN discharged 163.11 kWh during disconnected hours versus 35.98 kWh for MAPPO, and covered 93.73% of outage demand. Relative to agent-mode idle it reduced unmet demand by 163.11 kWh. The separate automatic-backup rule left 101.06 kWh unmet at 50% SOC. It used the legacy PV-following rule without anticipatory charging, so its value is diagnostic and excluded from pooled comparisons. MAPPO's favorable outage bill coincided with substantially more unserved demand than Double DQN. A cash-bill comparison alone omits that loss of service.

## Generalization across the compatible scenarios

Every controller served all demand in the connected aged-storage, high-demand, low/high-PV, reserve, flat-tariff, spot-export and price-volatility cases. Across all 12 tested variants, MAPPO had lower mean net operating bills and import emissions than Double DQN. These outcomes include reliability differences in the outage cases. Double DQN had the higher mean shared reward in all three outage SOC cases, while MAPPO had the higher mean shared reward among the learned agents in the connected scenarios.

| Synthetic outage initial SOC | Idle unmet kWh | MAPPO unmet kWh | Double DQN unmet kWh | Separate automatic-backup reference, unmet kWh |
| --- | ---: | ---: | ---: | ---: |
| 20% | 179.79 | 154.93 | 16.98 | 122.70 |
| 50% | 179.79 | 143.81 | 16.68 | 101.06 |
| 80% | 179.79 | 132.53 | 16.71 | 81.85 |

During connected base hours, realized discharge occurred in 19.83% of hours for MAPPO and 12.16% for Double DQN. In the standard outage it occurred in 20.54% of disconnected hours for MAPPO and 56.57% for Double DQN. These are counts of applied power, distinct from requested actions. The prior MAPPO models never discharged in the base test. Their unchanged replay under agent control also failed to discharge in the standard outage. The new MAPPO configuration improved utilization without matching Double DQN's learned outage response. Near-uniform final MAPPO training entropies, large critic-loss variation, and mixed greedy-validation outcomes indicate room to improve stability. Historical automatic backup masked how much battery dispatch came from the policy itself.

## Paired differences

**Current Double DQN minus current MAPPO**, matched by scenario and seed. Positive bill values mean a higher bill for Double DQN. Negative unmet demand means less unserved energy.

| Case | Net bill difference, EUR | Unmet demand difference, kWh | Reward/hour difference |
| --- | ---: | ---: | ---: |
| Base | +41.87 ± 10.57 | 0.00 ± 0.00 | −0.01319 ± 0.00338 |
| Outage | +69.84 ± 14.75 | −127.13 ± 31.34 | +1.03558 ± 0.25548 |

**Current minus previous policy**, matched by algorithm, seed and scenario. The previous checkpoints were replayed under the same agent-controlled outage mode; only their training history differs.

| Case | Algorithm | Mean bill change, EUR | Mean emissions change, kg CO₂ | Mean unmet demand change, kWh | Mean reward/hour change |
| --- | --- | ---: | ---: | ---: | ---: |
| Base | MAPPO | −44.30 | −70.31 | 0.00 | +0.00588 |
| Base | Double DQN | +19.64 | +28.00 | 0.00 | −0.00573 |
| Outage | MAPPO | −36.42 | −58.46 | −35.98 | +0.30364 |
| Outage | Double DQN | +45.35 | +60.51 | −114.99 | +0.94201 |

These comparisons combine changes in training budget and outage control with MAPPO's hyperparameter changes. They do not identify the effect of any individual setting.

[All absolute and paired results](../../artifacts/person2/final_optimization/evaluation/benchmark_report.md) · [Per-seed KPI and billing data](../../artifacts/person2/final_optimization/evaluation/seed_comparison.csv) · [Differences versus idle](../../artifacts/person2/final_optimization/evaluation/comparison_vs_idle.csv) · [Previous-policy comparison](../../artifacts/person2/final_optimization/evaluation/comparison_vs_previous_policies.csv) · [Automatic backup reference](../../artifacts/person2/final_optimization/evaluation/automatic_backup_reference.csv)
