# Engineering changes

- `src/aem/models/battery.py`, `config.py`, and `configs/system.yaml` define physical retirement, charge/discharge validity and explicit EOL options.
- `src/aem/models/provenance.py` and `src/aem/simulator.py` add origin-specific storage, discharge destinations and losses to post-action output. Actor inputs and physical dispatch channels retain their existing shapes.
- `src/aem/rl/environment.py` and `scenarios.py` enforce episode length and isolate contiguous split runs. `rewards.py` and `configs/person2/reward.yaml` resolve curtailment scope and use physically deliverable terminal inventory.
- `src/aem/rl/evaluation.py` distinguishes local PV supply, grid-origin supply and unknown initial inventory. `scripts/person2/evaluate.py`, `compare_algorithms.py` and `audit_dispatch.py` generate scenario results, paired comparisons and physical evidence.
- Training and checkpoint code records provenance and controls output reuse. Original weights, logs and comparison artifacts remain under `artifacts/person2/`. Current results use `artifacts/person2/engineering_audit/`.
- `tests/person2/test_engineering_audit.py` adds focused battery, reward, provenance, aggregation and scenario tests. The existing MAPPO optimizer test now explicitly requests the two-day episode it needs to collect 32 uninterrupted transitions.
- The new README, diagrams, results, audit, runbook and portfolio summary describe measured behavior and limitations. The earlier Person 1/2 documents remain historical records.
