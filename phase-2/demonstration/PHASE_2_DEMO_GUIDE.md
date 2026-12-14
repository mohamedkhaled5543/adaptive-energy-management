# Phase 2 live demonstration

Run the scripted demonstrations from the project root using the existing trained snapshots. Each command loads the seed-17 policy, resets one 168-hour held-out block starting 2016-02-01 in Berlin, and applies a clearly labeled synthetic evening outage. Both commands were rerun during closure and produced the same saved hourly tables.

```powershell
$AemPy = ".\.venv\Scripts\python.exe"
& $AemPy -W error scripts/person2/run_demo.py --algorithm mappo --seed 17 --scenario outage_stress_test --start 2016-02-01
& $AemPy -W error scripts/person2/run_demo.py --algorithm double_dqn --seed 17 --scenario outage_stress_test --start 2016-02-01
```

1. Read the header to verify the algorithm, seed, selected step 24,576, scenario and episode length.
2. On the first row, MAPPO proposes joint action (4, 1), a full charge request and a grid action that denies charging and export. The requested +5 kW becomes 0 kW. Double DQN proposes (2, 2), idle and a grid action permitting charging and export. Its applied battery power is 0 kW.
3. Follow the first outage, at 16:00 UTC or 17:00 Berlin time. Both traces show zero grid exchange, automatic battery discharge of about 0.53 kW, SOC falling from 100.0% to 95.9%, and a shared reward of approximately −0.049 for that hour.
4. Read the final bill, emissions, energy autarky, served fraction and unmet load. The one-block result complements the aggregate stress benchmark.

| Seed-17 demo | Operating bill, EUR | Import CO₂, kg | Cumulative reward | Unmet load, kWh | Outage hours |
| --- | ---: | ---: | ---: | ---: | ---: |
| MAPPO | 21.49 | 29.84 | −30.3274 | 0.00 | 28 |
| Independent Double DQN | 21.29 | 29.94 | −28.4746 | 0.00 | 28 |

Add `--all-hours` to print all decisions. The saved hourly traces include action IDs, requested and applied power, SOC, grid flows, provenance, realized reward and operational KPIs.

[Demo implementation](../../scripts/person2/run_demo.py) · [MAPPO trace](../../artifacts/person2/engineering_audit/evaluation/mappo_demo.csv) · [Double DQN trace](../../artifacts/person2/engineering_audit/evaluation/double_dqn_demo.csv)
