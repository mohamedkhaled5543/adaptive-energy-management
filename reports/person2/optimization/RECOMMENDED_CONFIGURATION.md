# Recommended configuration

**Keep the archived MAPPO and Independent Double DQN configurations and checkpoint sets.** The higher learning rate for MAPPO and the wider network for Double DQN remain experimental. Both missed the predeclared reliability gates across fresh seeds. The reserved reward tests provided insufficient evidence of improvement.

| Setting | Existing MAPPO to retain | Existing Independent Double DQN to retain |
| --- | --- | --- |
| Network hidden width | 64 | 64 |
| Learning rate | 0.0001 | 0.0003 |
| Discount and gradient cap | 0.99 and 0.5 | 0.99 and 0.5 |
| Batch size | 128 | 128 |
| Additional settings | Entropy 0.03, clip 0.2, GAE λ 0.95, 2,048 rollout steps and four epochs | Replay capacity 50,000; warm-up 512; target update every 512 steps; epsilon 1.0 → 0.05 over 80% of the run |
| Outage authority | Agent-controlled | Agent-controlled |

For outage-sensitive analysis, use the archived Double DQN as the reference policy family. It had the strongest mean outage coverage in this reserved panel at 83.87%, with 42.08 kWh unmet. That performance still leaves real reliability risk. For connected economics, the earlier final-optimization benchmark favored MAPPO, and the reserved connected comparison shows trade-offs among net electricity cost, wear and emissions. Retain all three historical seeds for comparison rather than picking a seed by its reserved results.

The existing YAML and checkpoint files remain authoritative. This experiment supplies a chronological runner, reliability-guarded checkpoint selection, telemetry and archived negative results. The reserved-condition outcomes are now inspected. Future model selection requires a different reserved synthetic draw and preferably new real measurements or a separate household if observational generalization is the goal.

[Retained settings](../../../configs/person2/final_optimization.yaml) · [Retained checkpoint set](../../../artifacts/person2/final_optimization/checkpoints) · [Final comparison](FINAL_MODEL_COMPARISON.md) · [Reproduce all stages](HYPERPARAMETER_EXPERIMENTS.md)
