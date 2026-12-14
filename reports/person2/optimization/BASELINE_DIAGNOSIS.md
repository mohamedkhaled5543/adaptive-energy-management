# Baseline diagnosis · 14 December 2026

The unchanged repository passed **103 tests in 14.37 s** with warnings treated as errors. The environment has Python 3.13.14 and CPU PyTorch 2.12.1+cpu. CUDA and Optuna were unavailable. The simulator, grid authority, battery provenance, reward, observations, action decoding, both update routines, trainer, checkpoint loader, and evaluation scripts were inspected. Only the separate diagnostic script and outputs were added during this stage. No training or new final evaluation ran.

## Existing optimized checkpoints, seeds 17, 29 and 43

| Algorithm | First validation reward/hour | Final validation reward/hour | Mean selected validation | First 50 training episodes, pooled hourly reward | Last 50 training episodes, pooled hourly reward | Applied outage discharge, first → last training interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MAPPO | −0.8686 | −0.8843 | −0.8182 | −0.4290 | −0.3378 | 30.59% → 37.17% |
| Independent Double DQN | −0.6793 | −0.1392 | −0.1132 | −0.4186 | −0.1158 | 32.00% → 62.41% |

Entries average matched seed-level statistics. Training rolls out sampled or epsilon-greedy actions over a mixed distribution. Validation uses greedy policies and its own fixed scenarios. The absolute training/validation gap is therefore not an overfitting measure.

### MAPPO

Validation failed to improve on average between the first and last checkpoints. Seed 43 peaked at 16,384 transitions and declined from −0.7571 to −0.9429. Seed 29 ended above its first validation value. This is evidence of unstable model selection and weak learned outage dispatch. It does not establish architectural underfitting or dataset memorization.

At the last update, Battery entropy was 1.48–1.58 nats against a five-action maximum of 1.61. Grid entropy was 2.04–2.07 against an eight-action maximum of 2.08. Insufficient global exploration is not the leading explanation. Critic MSE ranged from 15.26 to 427.66, and the mean pre-clip gradient norm from 10.16 to 39.56, versus a configured cap of 0.5. The shared clipping operation could allow large critic gradients to suppress actor steps. The audit identifies this as a hypothesis because separate actor/critic gradient norms and approximate KL are not in the archived telemetry.

### Independent Double DQN

Each seed improved its first-to-final validation score and epsilon reached 0.05. Replay reached 50,000 transitions. Final-batch Huber TD loss ranged from 0.129–0.409 for Battery and 0.186–0.419 for Grid. Mean absolute selected Q ranged from 8.68–10.21 and 9.74–11.68 respectively. The values and losses were finite, which is not a calibration or convergence test. Seed 29's best score was −0.0982 and its last was −0.1761. Learning progress is supported. Convergence and adequate exploration under out-of-distribution outages remain open.

### Reward and action interpretation

In the previously inspected benchmark, MAPPO reduced the base net bill by €23.36 relative to idle. Its larger synthetic-outage export credit accompanied 143.81 kWh of unmet load. This is a trade-off and warrants checking reliability before interpreting a negative bill. There is no verified reward implementation defect or hidden energy credit. An outage forces grid permissions off, so the grid action is logged but cannot affect islanded exchange. Selected battery actions can be clipped by energy constraints. The diagnostics use applied discharge, not just requested action IDs.

![Archived validation curves and validation-only outage diagnostic](../../../artifacts/person2/advanced_optimization/diagnostic_2026-12-14/baseline_diagnostic.png)

[Archived benchmark](../../../artifacts/person2/final_optimization/evaluation/benchmark_report.md) · [Per-seed learning diagnostics](../../../artifacts/person2/advanced_optimization/diagnostic_2026-12-14/baseline_learning_diagnostics.csv) · [Validation-only generalization probe](GENERALIZATION_REPORT.md)
