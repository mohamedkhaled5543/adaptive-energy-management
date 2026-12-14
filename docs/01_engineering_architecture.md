# Engineering architecture

## Environment and energy flow

```mermaid
flowchart LR
    Data[Measured PV, demand and grid signals] --> Sim[Hourly simulator]
    Sim -->|Causal observations| Env[Gymnasium adapter]
    Env -->|Battery vector| BA[Battery agent]
    Env -->|Grid vector| GA[Grid agent]
    BA -->|Signed setpoint| Joint[Joint control action]
    GA -->|Curtailment and grid permissions| Joint
    Joint --> Sim
    Sim -->|Completed flows| Reward[Shared reward]
    Sim -->|PV and grid charging shares| Ledger[DC provenance ledger]
    Ledger -->|PV, grid and unknown discharge| KPIs[Household supply and autarky]
    Sim --> KPIs
```

## Multi-agent learning

```mermaid
flowchart LR
    B[Battery local vector] --> BA[MAPPO Battery Actor]
    G[Grid local vector] --> GA[MAPPO Grid Actor]
    C[Union of causal features] --> V[Centralized critic]
    BA --> PPO[Per-actor PPO ratios]
    GA --> PPO
    V --> GAE[GAE and value targets]
    GAE --> PPO
    B --> BQ[Battery online Q selects action]
    G --> GQ[Grid online Q selects action]
    BQ --> BT[Battery target Q evaluates selection]
    GQ --> GT[Grid target Q evaluates selection]
    BT --> Replay[Independent Huber updates from shared-reward replay]
    GT --> Replay
```

## Training and research evaluation

```mermaid
flowchart LR
    Train[Train blocks] --> Updates[Seeded CPU updates]
    Updates --> Validate[Normal and outage validation]
    Validate --> Checkpoints[Selected checkpoints]
    Checkpoints --> Rollout[Greedy joint dispatch on each held-out scenario]
    Idle[Idle reference] --> Rollout
    Rollout --> Totals[Pooled energy totals and origin-aware ratios]
    Totals --> Stats[Seed means, sample SD and paired differences]
    Rollout --> XAI[Optional decision explanations]
    Test[Test scenarios] --> Physical[Separate physical audit with open-loop commands]
```

The official Phase 2 requirements cover the multi-agent system, two RL algorithms and at least two evaluation methods with results. The optional XAI methods support Phase 3 readiness.
