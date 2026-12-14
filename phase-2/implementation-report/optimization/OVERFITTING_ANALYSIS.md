# Overfitting and stability analysis · baseline

The existing MAPPO checkpoints were selected on validation, but the stored scores do not support stable continuation of training. Two training windows show mean sampled training reward improving from −0.4290 to −0.3378 per hour, while greedy validation moved from −0.8686 to −0.8843 on average. Seed 43 had its best checkpoint at the first validation. This is a divergence worth testing with fixed matched scenario panels, because sampled training rewards and greedy validation differ in action selection and outage mixture.

Double DQN improved first-to-last validation for all three seeds, while seed 29 dropped by 0.0779 reward/hour from its best checkpoint. There is no clear baseline evidence of global overfitting or convergence. The validation-only shift from evening to midday and late outages weakens performance even without model updates. That pattern is consistent with sensitivity to the familiar outage schedule. The probe's blocks were previously available for validation, so this is conditional stress evidence.

The approved experiment will contrast already implemented validation-only checkpoint selection with a predeclared patience rule, and will save both stopped-run and common-budget metrics. Selection and reliability guards will use validation only. A future test-condition panel is reserved outside the search, and fresh matched training seeds separate apparent screening wins from seed luck. The audit retains fixed reward terms. Entropy, target lag, and domain randomization are controlled experimental variables rather than assumptions that more updates are beneficial.

[Diagnostic learning statistics](../../../artifacts/person2/advanced_optimization/diagnostic_2026-12-14/baseline_learning_diagnostics.csv) · [Proposed stopping and confirmation rules](HYPERPARAMETER_EXPERIMENTS.md)

## Fresh-seed confirmation

The eight new training seeds per arm gave the following means across identical chronological validation panels.

| Algorithm | Arm | Selected checkpoint reward/hour | Common 32,768-step reward/hour | Runs stopped early | Checkpoints meeting per-seed guard |
| --- | --- | ---: | ---: | ---: | ---: |
| MAPPO | Refit control | −1.54618 | −1.65225 | 6 of 8 | 8 of 8 |
| MAPPO | Higher-rate challenger | −1.30903 | −1.72222 | 3 of 8 | 6 of 8 |
| Double DQN | Refit control | −1.02585 | −1.28599 | 2 of 8 | 8 of 8 |
| Double DQN | Wider challenger | −0.88266 | −1.26823 | 3 of 8 | 6 of 8 |

Checkpoint selection improved MAPPO's mean by 0.23715 reward/hour, but its common-budget comparison reversed the sign (−0.06997). Its worst seed lost 35.95 percentage points of outage service. The wider Double DQN improved mean selected validation reward by 0.14319, compared with 0.01776 at the common budget. Its worst seed lost 5.29 percentage points. Both exceeded the predeclared one-point bound. These results show why peak checkpoint scores alone are insufficient. They do not isolate overfitting from stopping-time differences, exploration dynamics or seed effects.

Early stopping cut confirmation from 2,097,152 to 1,761,280 transitions while retaining the common-budget checkpoints. The full three-stage search used 2,613,248 transitions, leaving 335,872 below the approved ceiling.

[Confirmation run records](../../../artifacts/person2/advanced_optimization/run_2026-12-14/confirmation/stage_summary.csv) · [Validation ranking](../../../artifacts/person2/advanced_optimization/run_2026-12-14/confirmation/validation_ranking.csv)
