# Held-out evaluation report

Every controller ran the same 99 held-out days, 2,377 hourly steps per scenario, over complete contiguous blocks. Each block starts at 50% SOC and 13.5 kWh usable capacity. The synthetic outage case uses those same days with 396 outage hours. Energy and wear metrics use the simulator's accounting. A deterministic idle reference uses the available Person 1 controller, including automatic backup during outages. The Person 1 self-consumption dispatch reads same-hour ground truth for inverter emulation and is excluded from the information-matched comparison.

## Physical and operating results

The table shows three-seed means ± sample standard deviations. The idle controller supplies a single deterministic run. Negative bills represent net export revenue. Reward includes the terminal inventory settlement and all configured penalties.

| Scenario | Controller | Operating bill EUR | Import CO₂ kg | Unmet load kWh | Served fraction |
| --- | --- | ---: | ---: | ---: | ---: |
| Base | Idle reference | -64.68 | 417.89 | 0.00 | 100.00% |
| Base | MAPPO | -37.00 ± 24.18 | 462.90 ± 40.16 | 0.00 ± 0.00 | 100.00% |
| Base | Double DQN | -77.96 ± 10.00 | 367.09 ± 6.00 | 0.00 ± 0.00 | 100.00% |
| Outage | Idle reference | -85.68 | 334.70 | 101.06 | 93.39% |
| Outage | MAPPO | -24.98 ± 53.63 | 429.28 ± 85.95 | 33.69 ± 58.35 | 97.80% |
| Outage | Double DQN | -88.38 ± 19.83 | 297.22 ± 21.07 | 17.99 ± 8.07 | 98.82% |

Double DQN reduced base-test operating cost by €13.29 and import CO₂ by 50.80 kg relative to idle, while serving all load. The savings disappeared when battery wear was included under either convention. MAPPO had no policy-selected discharge in the base test and averaged a higher bill and import CO₂ than idle. In the outage test, MAPPO seeds 17 and 29 served all demand, while seed 43 reproduced the idle reference's 101.06 kWh of unmet load. Double DQN left 9.09–24.83 kWh unmet across seeds. A reliability penalty and outage backup improved reliability for several policies but supplied no universal guarantee of meeting essential load throughout an outage. Low outage-period bills can reflect less served energy and should be read alongside reliability.

Self-consumption is PV sent to load or the battery divided by total PV generation. PV utilization includes exported PV. Energy autarky is served load minus direct grid-to-load energy, divided by total demand. It measures direct grid dependence and can count battery discharge originally charged from the grid. The simulator does not trace storage energy by source. Per-block ratios with zero denominator are empty. Split totals are pooled before fractions are calculated.

## Battery degradation sensitivity

The same executed trajectories were repriced with each convention, holding all physical quantities fixed. This measures accounting sensitivity for saved policies and leaves retraining under alternate reward conventions outside this experiment.

| Scenario | Controller | Capacity loss kWh | Wear EUR, capacity value | Wear EUR, replacement throughput |
| --- | --- | ---: | ---: | ---: |
| Base | Idle reference | 0.00000 | 0.00 | 0.00 |
| Base | MAPPO | 0.00000 | 0.00 | 0.00 |
| Base | Double DQN | 0.01332 | 17.32 | 86.58 |
| Outage | Idle reference | 0.00562 | 7.31 | 36.55 |
| Outage | MAPPO | 0.01044 | 13.57 | 67.83 |
| Outage | Double DQN | 0.02391 | 31.09 | 155.44 |

For base Double DQN, bill plus wear was -€60.65 under the primary capacity convention and €8.62 under replacement throughput, versus -€64.68 for idle. The operating bill and physical fade were identical for either repricing. Outage wear includes inverter-driven discharge.

## Run and inspect

The [seed comparison](../../../artifacts/person2/evaluation/seed_comparison.csv) and [algorithm comparison](../../../artifacts/person2/evaluation/algorithm_comparison.csv) include grid import/export, PV, cost, carbon, reliability, wear and reward metrics with sample standard deviations. [Summary JSON](../../../artifacts/person2/evaluation/evaluation_summary.json) includes learning and energy outcomes. [Figures](../../../artifacts/person2/figures) contain two learning curves, validation stability and reward, operating cost, emissions, reliability, capacity fade and XAI comparisons.

The recorded demonstrations start on 2016-02-01. Each ran 168 hours and included 28 outage hours. Both seed-17 policies served all demand in this block. MAPPO recorded €26.64, 42.08 kg CO₂ and reward -34.60. Double DQN recorded €21.56, 30.18 kg CO₂ and reward -28.88. The per-hour CSVs under `artifacts/person2/evaluation/` show the requested and applied battery power, proposed joint indices and resolved grid controls.
