# Phase 2 multi-agent audit

## Interface and responsibilities

The Gymnasium adapter exposes a dictionary of two local actor observations and a centralized training observation. All are finite float32 vectors bounded by [-2, 2]. The action dictionary holds one discrete decision per actor. A simulator hour is the atomic transition.

| Participant | Available information | Decision responsibility |
| --- | --- | --- |
| Battery Agent | 18 features. SOC, battery energy and capacity, feasible charge and discharge limits, known import tariff, previous-hour PV/load/carbon plus missing flags, cyclical calendar and hour, grid availability and episode progress. | Five actions scale feasible AC power to full or half discharge, idle, half or full charge. Negative power means discharge. |
| Grid Agent | 15 features. SOC, known import and export tariffs, the same lag and calendar features, grid availability and episode progress. | Eight combinations of 0% or 25% voluntary curtailment, grid-charging permission, and export permission. |
| MAPPO critic | 19 features. Union of both causal views. | Learns a team value during MAPPO training. |

## Joint decision and feedback

```mermaid
flowchart TD
    S["Causal state at hour t"] --> B["Battery view · 18 features"]
    S --> G["Grid view · 15 features"]
    S --> C["Critic view · 19 features"]
    B --> BP["Battery policy · 5 actions"]
    G --> GP["Grid policy · 8 actions"]
    BP --> J["One joint ControlAction"]
    GP --> J
    J --> D["Simulator dispatch and energy accounting"]
    D --> R["One cooperative reward"]
    D --> N["Causal state at hour t+1"]
    C --> V["MAPPO centralized value training"]
    R --> V
```

The battery requests a signed setpoint and the grid action determines which sources and export channels are permitted. For example, the same charge request can produce grid charging with permission enabled and zero charging if it is disabled and PV surplus is zero. The simulator applies physics, source availability, and connection limits before reporting realized flows. Under synthetic outages the adapter preserves PV and blocks grid charging and export, and the inverter may override the battery request to support demand.

Both agents learn from one scalar reward. The reward penalizes operating cost, imported emissions, unmet demand, degradation, voluntary PV curtailment, and setpoint infeasibility. The automatic backup override is excluded from the infeasibility penalty. The terminal inventory adjustment values the change in AC-deliverable usable energy. Gymnasium reports natural block completion as termination with no truncation. Step calls after termination require reset. The environment rejects a joint action outside its declared space.

## Information boundary

Actor inputs are projections of an explicit simulator key whitelist. The adapter initializes the simulator with oracle exposure disabled, rejects oracle keys if present, masks lag features that cross split boundaries at reset, and passes only prior-hour actuals as lagged data. Same-hour tariffs are part of the day-ahead information set. Actual PV, load, and carbon intensity influence post-action reward and flows. The mutation test changes unrealized PV, load and carbon data and verifies unchanged inputs until the affected hour has completed. Episodes stay in contiguous valid blocks of one split.

## Verification

| Evidence | Location |
| --- | --- |
| Spaces, joint decoding, causal features and shared reward | [Environment](../../../src/aem/rl/environment.py), [observations](../../../src/aem/rl/observations.py), [actions](../../../src/aem/rl/actions.py), [reward](../../../src/aem/rl/rewards.py) |
| Gymnasium, action permissions, agent interaction, outage limits and future-data regression tests | [Environment tests](../../../tests/person2/test_environment.py) |
| Invalid action, terminal settlement and block-rule tests | [Engineering tests](../../../tests/person2/test_engineering_audit.py) |
| Executed joint actions and observed reward in two complete episodes | [Demo guide](PHASE_2_DEMO_GUIDE.md) |

[System and energy-flow diagrams](../../../docs/01_engineering_architecture.md)
