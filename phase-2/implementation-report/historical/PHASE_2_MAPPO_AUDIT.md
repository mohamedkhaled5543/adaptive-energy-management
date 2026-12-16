# Phase 2 MAPPO audit

## Architecture and data flow

```mermaid
flowchart LR
    OB["Battery observation · 18"] --> AB["Battery actor · 64 → 64 → 5"]
    OG["Grid observation · 15"] --> AG["Grid actor · 64 → 64 → 8"]
    OC["Central observation · 19"] --> C["Critic · 64 → 64 → 1"]
    AB --> Run["Sample two categorical actions and store log probabilities"]
    AG --> Run
    C --> GAE["Terminal-aware GAE and value targets"]
    Run --> PPO["Separate actor ratios and clipped losses"]
    GAE --> PPO
    GAE --> MSE["Critic squared error"]
```

The actors own distinct parameters and receive local observations. The centralized critic receives the 19-feature training view. Each network has two 64-unit tanh hidden layers. Actor outputs are logits for categorical sampling during training and greedy selection during evaluation.

## Mathematical checks

The trainer stores each sampled action and its behavior-policy log probability. The actor ratio is exp(new log probability − stored log probability) for that actor's action. The objective averages the two actor losses using the same normalized team advantage and PPO's minimum of the unclipped and clipped ratios times the advantage. The critic trains against stored value plus the unnormalized GAE advantage.

GAE uses the temporal difference residual r + γ(1−done)V(next) − V(current), and its recursive carry is multiplied by γλ(1−done). Intermediate rollout cuts bootstrap from the critic. Terminal transitions mask both bootstrapping and advantage carry. Minibatches are shuffled for four epochs. Adam updates both actors and the critic, with entropy regularization, value loss, and a 0.5 global gradient-norm cap.

| Setting | Value |
| --- | ---: |
| Discount and GAE λ | 0.99 and 0.95 |
| PPO ratio clip | 0.2 |
| Number of rollout steps before update | Up to 1,024 |
| Batch size and Adam learning rate | 128 and 0.0003 |
| Entropy and critic-loss coefficients | 0.015 and 0.5 |

## Training and evidence

Each seed ran 32,768 transitions. Greedy validation ran every 8,192 steps, scoring normal and synthetic-outage validation blocks. The best mean hourly reward selected step 24,576 for seeds 17 and 29, and step 32,768 for seed 43. Checkpoints preserve weights, network/reward configuration and training metadata. The loader recreates inference networks and supports both saved schema versions.

The numerical tests check clipped loss values and gradients and verify GAE through terminal and bootstrapped cuts. The optimizer test checks that both actors and the critic update, and checkpoint and deterministic short-run tests verify predictions and CPU repeatability. The audit found no defect requiring a change to MAPPO mathematics.

[MAPPO source](../../../src/aem/rl/algorithms/mappo.py) · [Training and validation loop](../../../src/aem/rl/training.py) · [Rollout buffer and GAE](../../../src/aem/rl/buffers.py) · [Algorithm tests](../../../tests/person2/test_algorithms.py) · [Run records](../../../artifacts/person2/final_optimization/training_logs/mappo_runs.csv)

![MAPPO training curves from three saved seed logs](../../../artifacts/person2/final_optimization/figures/mappo_learning_curve.png)
