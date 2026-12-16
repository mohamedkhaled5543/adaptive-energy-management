# Round 2 experiment design

## Controlled runs

The registered configuration fixes the retained architecture width, optimizer settings, reward weights, physical plant and date windows. Each challenger changes one component. Smoke uses one matched seed and 1,024 transitions per arm. Screening uses seeds 17 and 29 and 8,192 transitions per arm. Validation and comparison occur at the common budget. The ranking panel is connected, standard evening outage and compounded development stress. Prior and future reserved conditions stay outside model selection. [Registered settings](../../../../configs/person2/optimization_round2/experiment.yaml)

| Rank | Separate ablation | Expected benefit to test | Compute and implementation | Main risk |
| --- | --- | --- | --- | --- |
| 1 | MAPPO Huber critic, δ = 1 | Smaller critic gradients from large shortfalls leave more capacity for actor updates | Low. One loss change at fixed actor settings | Underweights rare events in value learning |
| 1 | Double DQN dueling head | Shared value estimation when battery limits or outages make actions equivalent | Low. One value head per agent at the same trunk width | Extra parameters and initialization can increase seed variance |
| 2 | One-factor outage onset randomization during training | Reduces dependence on the familiar evening clock | Low to medium. Reuse the training-only sampler and hold duration, SOC, age, PV and demand fixed | New empirical outage timing distribution may hurt the original benchmark |
| 2 | Double DQN stratified replay or PER with importance correction | More learning signal from rare islanding events | Medium. Change sampling only and log actual replay frequencies | High TD errors may overweight noisy outage transitions |
| 3 | Double DQN three-step returns | Earlier learning signal for reserve decisions | Medium. Flush returns at real episode endings and keep target mechanism fixed | Off-policy bootstrap bias and greater target variance |
| 3 | MAPPO split actor/critic clipping or PPO learning-rate decay | Improves actor update stability when critic gradients dominate | Low to medium, one factor at a time | A different effective step size may reproduce the prior fresh-seed failure |
| 4 | MAPPO entropy decay, value normalization, centralized critic variants and advantage normalization toggles | Tests exploration and scale sensitivity | Low to medium in separate arms. Existing advantage normalization is the control | Policy collapse or masking rare reliability errors |
| 4 | Double DQN soft updates, exploration decay, learning-rate decay, replay throughput, depth or feature scaling | Tests stale targets, under-exploration and compute efficiency | Low to medium. Prior static learning rate, target cadence, width, replay capacity and exploration runs already provide controls | Runtime-only gains can confound equal-wall-clock comparisons |
| 5 | Reward scaling, normalized training targets, terminal inventory and objective weights | Tests numerical conditioning and cost/CO₂/supply trade-offs | Low to medium with separate experimental reward YAMLs and a frozen evaluation reward | Training reward changes can hide physical deterioration |

The previous search already evaluated static MAPPO entropy, learning rate, PPO clip, GAE lambda, coupled rollout/update cadence, width and gradient cap, plus Double DQN static learning rate, replay size, warmup, target frequency, exploration, batch size and width. It also tested combined training-only randomization. Treat those runs as historical evidence and isolate factors such as rollout size and learning-rate scheduling in any follow-on. [Prior ablations](../optimization/HYPERPARAMETER_EXPERIMENTS.md)

## Advancement and confirmation

Screening requires a mean reward/hour gain of at least 0.005, no mean increase in unmet outage demand, no matched seed losing more than one percentage point of outage coverage, and no more than 5% mean fade increase. All checkpoint replays must pass electrical constraints. A passed screen allows budget review. Production promotion additionally requires fresh-seed replication, reproducible positive paired performance under a locked reserved panel, acceptable per-seed reliability and wear, and comparison to the retained policies in addition to matched refits. Two screening seeds support directional evidence and sample SD only. Use a fresh, fixed panel for a larger paired confirmation and report confidence intervals with the seed as the independent unit.
