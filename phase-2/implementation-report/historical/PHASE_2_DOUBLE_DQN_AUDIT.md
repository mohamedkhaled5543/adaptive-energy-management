# Phase 2 Independent Double DQN audit

## Architecture and target

```mermaid
flowchart LR
    R["Replay · both local transitions and common reward"] --> O["Online Q network"]
    R --> T["Frozen target Q network for the same agent"]
    O --> A["Argmax next action"]
    A --> E["Evaluate that selected action via target Q"]
    T --> E
    E --> Y["Terminal-masked Bellman target"]
    O --> H["Huber regression on executed action"]
    Y --> H
    H --> U["Update online parameters · clip gradients"]
    U -->|"Hard copy every 512 steps"| T
```

The diagram applies independently to the Battery and Grid agents. The Battery online and target networks each map 18 inputs through two 64-unit tanh layers to five Q-values. The Grid networks use 15 inputs and eight outputs. Each online network has its own Adam optimizer. The two agents draw the same joint replay rows but access only their local state, action and next state plus the shared reward and terminal flag.

The target is y = r + γ(1−done) Q_target(s′, argmax_a Q_online(s′, a)). Thus the online network selects the next action and the frozen target network evaluates it. The terminal mask removes continuation. The tests force the online and target networks to prefer different actions and check the precise numerical target. Huber regression compares the recorded action's online value with y. Each update clips that agent's gradient norm to 0.5. Target synchronizations are hard copies with no target gradients.

| Setting | Value |
| --- | ---: |
| Replay capacity and warm-up | 50,000 and 512 transitions |
| Batch size and update cadence | 128 and every fourth environment step |
| Discount and learning rate | 0.99 and 0.0003 |
| Exploration | Linear ε from 1.0 to 0.05 over 80% of the training budget |
| Target synchronization | Every 512 environment steps |

Each seed ran 32,768 steps. The shared validation protocol selected step 24,576 for seeds 17 and 29, and 32,768 for seed 43. Evaluation uses greedy online inference. Tests verify replay replacement, the separate selection/evaluation networks, target copies, independently updated parameters, deterministic CPU short runs and checkpoint round trips. The audit found no defect requiring a change to Double DQN mathematics.

[Algorithm source](../../../src/aem/rl/algorithms/double_dqn.py) · [Replay buffer](../../../src/aem/rl/buffers.py) · [Algorithm tests](../../../tests/person2/test_algorithms.py) · [Run records](../../../artifacts/person2/final_optimization/training_logs/double_dqn_runs.csv)

![Independent Double DQN training curves from three saved seed logs](../../../artifacts/person2/final_optimization/figures/double_dqn_learning_curve.png)
