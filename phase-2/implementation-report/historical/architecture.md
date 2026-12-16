# Phase 2 architecture

```mermaid
flowchart LR
  P[Person 1 simulator] -->|Public pre-action observation| E[Gymnasium EnergyEnv]
  E -->|Battery vector| B[Battery policy]
  E -->|Grid vector| G[Grid policy]
  E -->|Centralized vector| C[MAPPO training critic]
  B --> A[Joint ControlAction]
  G --> A
  A --> P
  P -->|Completed hourly flows| R[Shared reward and evaluation]
  R -->|Training feedback| B
  R -->|Training feedback| G
```

- `src/aem/rl/environment.py` owns the simulator adapter, episode boundaries, seeding and step return values.
- `observations.py`, `actions.py` and `rewards.py` define the shared interface for both learners.
- `algorithms/` contains separate PyTorch actor or Q-network instances for each agent. `buffers.py` contains MAPPO rollouts and Double DQN replay.
- `training.py` selects checkpoints using validation data. `checkpoints.py` stores architecture, state, reward, seed, step and validation metrics with the checkpoint.
- `evaluation.py` measures system outcomes, and `xai.py` explains logged greedy decisions. The command-line entry points live under `scripts/person2/`.

An episode is a run of whole consecutive Berlin calendar days from one split. A run can include a 23- or 25-hour day. The simulator retains SOC and capacity within a run and resets both at the next episode start. Training partitions each run into chunks of up to seven days and samples chunks with Gymnasium's seeded generator. Validation and final evaluation use complete contiguous blocks. This adapter derives its horizon from the actual block even when the Person 1 named scenario has a different default episode length.
