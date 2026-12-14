# Adaptive Energy Management with Multi-Agent Reinforcement Learning

A reproducible study of how two cooperative controllers manage a residential solar PV battery and grid connection. The controllers balance electricity bills, import emissions, battery wear and reliable supply while operating with information available before each hourly decision.

## System and data

The simulator uses measured PV and household meter data from OPSD/CoSSMic residential4 in Konstanz, Germany, during 2016–2017. It combines those measurements with Ember day-ahead prices, German tariff assumptions and SMARD generation-mix carbon estimates. The battery model represents a 13.5 kWh AC-coupled Tesla Powerwall 2, with 5 kW charge/discharge limits and 90% configured round-trip efficiency. Source documentation, assumptions and checksums are in [data/raw/SOURCES.md](data/raw/SOURCES.md) and [the Person 1 engineering report](reports/person1/technical_assumptions.md).

```mermaid
flowchart LR
    Obs[Causal hourly observations] --> Battery[Battery agent]
    Obs --> Grid[Grid agent]
    Battery --> Joint[Joint control action]
    Grid --> Joint
    Joint --> Sim[PV, battery and grid simulator]
    Sim --> Obs
    Sim --> Reward[Shared reward]
    Sim --> Ledger[PV, grid and unknown energy provenance]
    Ledger --> Results[Energy, cost and reliability metrics]
```

The Battery Agent chooses a feasible charge/discharge level, including during outages in the final benchmark. The Grid Agent selects export and grid-charging permissions and voluntary PV curtailment when the grid is available. MAPPO trains separate categorical actors with a centralized critic. Independent Double DQN trains two online/target Q-network pairs from shared-reward transitions. Both deploy decentralized greedy policies with the same observation boundary and action catalogue. Automatic battery backup remains available as a separate reference control mode.

The team reward accounts for the operating bill, imported emissions, unmet demand, battery degradation, voluntary curtailment, and the difference between requested and applied battery power outside automatic backup. Terminal inventory is settled on an AC-deliverable basis. The source ledger separates PV, grid and unknown reset energy, allowing the autarky metric to count only realized local PV supply. See the [architecture diagrams](docs/01_engineering_architecture.md) and [technical audit](reports/person2/FINAL_TECHNICAL_AUDIT.md).

## Evaluation and results

Each learner used three seeds and 131,072 steps per seed, with training and model selection confined to the seasonal training and validation splits. Both learned policies and idle were evaluated under the same agent-controlled dispatch rules on all 99 eligible test days across 12 seasonal scenarios. The evaluation reports pooled KPIs, paired results across seeds, a same-protocol replay of the previous policies, and a separate automatic backup reference.

All controllers served all base-test demand. MAPPO lowered the mean base operating bill to −€88.03 and imported emissions to 373.31 kg CO₂, versus −€64.68 and 417.89 kg for idle. Under the standard synthetic outage, Double DQN served 93.73% of outage demand and left 16.68 kWh unmet, versus 143.81 kWh for MAPPO and 179.79 kWh for idle. Double DQN had the better validation score for the shared objective. Negative bills represent net export credit.

[Final Phase 2 report](reports/person2/PHASE2_FINAL_REPORT.md) · [Numerical results](reports/person2/PHASE2_RESULTS.md) · [Complete benchmark table](artifacts/person2/final_optimization/evaluation/benchmark_report.md)

![Outage comparison by starting SOC](artifacts/person2/final_optimization/figures/outage_robustness.png)

[MAPPO learning curve](artifacts/person2/final_optimization/figures/mappo_learning_curve.png) · [Double DQN learning curve](artifacts/person2/final_optimization/figures/double_dqn_learning_curve.png) · [Validation stability](artifacts/person2/final_optimization/figures/training_stability.png) · [Action distributions](artifacts/person2/final_optimization/figures/action_distributions.png)

## Run locally

Use Python 3.13 and the project's virtual environment. From the repository root in PowerShell:

```powershell
$AemPython = ".\.venv\Scripts\python.exe"
& $AemPython -m pip install -r requirements-rl.txt
& $AemPython -m pytest -q -ra -W error
& $AemPython scripts/person2/run_demo.py --checkpoint artifacts/person2/final_optimization/checkpoints/mappo_seed17.pt
& $AemPython scripts/person2/run_demo.py --checkpoint artifacts/person2/final_optimization/checkpoints/double_dqn_seed17.pt
```

The demo loads a saved checkpoint and shows proposed actions, applied battery power, supply by source, reward, emissions and unmet demand during synthetic outages. The [reproducibility guide](reports/person2/PHASE2_REPRODUCIBILITY.md) includes commands for CPU training, checkpoint-only evaluation, charts and report generation.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/aem/` | Physical models, causal observation interface, controllers and RL algorithms |
| `configs/` | Physical assumptions, scenarios and training/reward settings |
| `data/` | Raw provenance, frozen processed data and split metadata |
| `scripts/person2/` | Train, demo, evaluate, compare, audit and report |
| `tests/` | Physical, causal-observation, reward, algorithm and integration tests |
| `artifacts/person2/final_optimization/` | Final agent-controlled checkpoints, training diagnostics and benchmarks |
| `artifacts/person2/engineering_audit/` | Preserved earlier experiment with automatic outage backup |
| `reports/person2/` | Technical audit, comparative findings, reproducibility and portfolio summary |

## Scope and limitations

Results cover one measured household. The outages are synthetic, initial battery energy has unknown origin, and the linear warranty-based fade model extrapolates beyond its documented reference under the default EOL policy. Learned policies can leave demand unmet when storage and PV cannot sustain an outage. Further research could test multiple households, random outage timing, validated aging curves and explicit reliability constraints. The optional perturbation and counterfactual explanations support Phase 3 readiness. Code is MIT-licensed and the underlying data retains the terms listed in the source record.
