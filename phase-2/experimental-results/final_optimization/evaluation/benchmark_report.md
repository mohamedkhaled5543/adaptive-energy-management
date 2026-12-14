# Benchmark results

Per-controller totals cover the entire held-out split for each scenario. Learned policies show
three-seed mean ± sample SD for the standard run. The idle reference supplies one run.

| Scenario | Controller | Net bill EUR | Import CO₂ kg | Unmet kWh | Served | PV autarky | PV utilization | Reward/hour |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base_test | Independent Double DQN | -46.17 ± 4.86 | 412.31 ± 10.13 | 0.00 ± 0.00 | 100.00 ± 0.00% | 45.81 ± 1.56% | 98.75 ± 0.27% | -0.0078 ± 0.0012 |
| base_test | Idle reference | -64.68 | 417.89 | 0.00 | 100.00% | 42.06% | 100.00% | 0.0061 |
| base_test | MAPPO | -88.03 ± 10.69 | 373.31 ± 20.43 | 0.00 ± 0.00 | 100.00 ± 0.00% | 42.92 ± 1.50% | 100.00 ± 0.00% | 0.0054 ± 0.0039 |
| battery_aged_test | Independent Double DQN | -37.50 ± 9.24 | 441.16 ± 18.07 | 0.00 ± 0.00 | 100.00 ± 0.00% | 42.70 ± 2.01% | 98.78 ± 0.34% | -0.0052 ± 0.0008 |
| battery_aged_test | Idle reference | -64.68 | 417.89 | 0.00 | 100.00% | 42.06% | 100.00% | 0.0061 |
| battery_aged_test | MAPPO | -81.27 ± 10.48 | 386.18 ± 15.41 | 0.00 ± 0.00 | 100.00 ± 0.00% | 42.68 ± 1.08% | 100.00 ± 0.00% | 0.0040 ± 0.0063 |
| battery_reserve_test | Independent Double DQN | -50.16 ± 4.10 | 410.43 ± 10.57 | 0.00 ± 0.00 | 100.00 ± 0.00% | 45.11 ± 1.17% | 98.77 ± 0.29% | -0.0074 ± 0.0013 |
| battery_reserve_test | Idle reference | -64.68 | 417.89 | 0.00 | 100.00% | 42.06% | 100.00% | 0.0061 |
| battery_reserve_test | MAPPO | -84.03 ± 8.73 | 380.90 ± 16.88 | 0.00 ± 0.00 | 100.00 ± 0.00% | 42.72 ± 1.16% | 100.00 ± 0.00% | 0.0053 ± 0.0041 |
| flat_tariff_test | Independent Double DQN | -51.57 ± 8.71 | 406.58 ± 16.48 | 0.00 ± 0.00 | 100.00 ± 0.00% | 46.79 ± 1.32% | 98.75 ± 0.34% | -0.0051 ± 0.0025 |
| flat_tariff_test | Idle reference | -67.73 | 417.89 | 0.00 | 100.00% | 42.06% | 100.00% | 0.0074 |
| flat_tariff_test | MAPPO | -91.71 ± 10.84 | 373.89 ± 20.05 | 0.00 ± 0.00 | 100.00 ± 0.00% | 42.84 ± 1.36% | 100.00 ± 0.00% | 0.0070 ± 0.0037 |
| load_high_test | Independent Double DQN | 61.88 ± 8.53 | 548.53 ± 16.51 | 0.00 ± 0.00 | 100.00 ± 0.00% | 43.39 ± 1.17% | 98.84 ± 0.38% | -0.0614 ± 0.0024 |
| load_high_test | Idle reference | 45.52 | 558.24 | 0.00 | 100.00% | 40.23% | 100.00% | -0.0473 |
| load_high_test | MAPPO | 20.58 ± 10.72 | 510.51 ± 21.43 | 0.00 ± 0.00 | 100.00 ± 0.00% | 40.97 ± 1.27% | 100.00 ± 0.00% | -0.0478 ± 0.0048 |
| outage_high_soc_test | Independent Double DQN | -48.40 ± 0.15 | 363.13 ± 2.09 | 16.71 ± 19.93 | 98.91 ± 1.30% | 46.98 ± 1.35% | 90.58 ± 0.08% | -0.1575 ± 0.1647 |
| outage_high_soc_test | Idle reference | -85.68 | 334.70 | 179.79 | 88.25% | 42.06% | 91.40% | -1.4936 |
| outage_high_soc_test | MAPPO | -112.54 ± 15.90 | 285.22 ± 27.70 | 132.53 ± 15.48 | 91.34 ± 1.01% | 42.70 ± 1.12% | 91.40 ± 0.00% | -1.1015 ± 0.1278 |
| outage_low_soc_test | Independent Double DQN | -15.46 ± 5.76 | 394.70 ± 13.00 | 16.98 ± 19.71 | 98.89 ± 1.29% | 49.62 ± 1.45% | 90.59 ± 0.18% | -0.1670 ± 0.1640 |
| outage_low_soc_test | Idle reference | -85.68 | 334.70 | 179.79 | 88.25% | 42.06% | 91.40% | -1.4936 |
| outage_low_soc_test | MAPPO | -86.63 ± 14.95 | 326.09 ± 15.09 | 154.93 ± 18.83 | 89.87 ± 1.23% | 42.93 ± 1.52% | 91.40 ± 0.00% | -1.2905 ± 0.1496 |
| outage_stress_test | Independent Double DQN | -31.32 ± 4.86 | 378.74 ± 11.96 | 16.68 ± 19.95 | 98.91 ± 1.30% | 48.47 ± 1.38% | 90.60 ± 0.16% | -0.1610 ± 0.1663 |
| outage_stress_test | Idle reference | -85.68 | 334.70 | 179.79 | 88.25% | 42.06% | 91.40% | -1.4936 |
| outage_stress_test | MAPPO | -101.16 ± 12.17 | 301.97 ± 17.66 | 143.81 ± 16.09 | 90.60 ± 1.05% | 42.92 ± 1.50% | 91.40 ± 0.00% | -1.1966 ± 0.1311 |
| price_volatility_test | Independent Double DQN | -47.34 ± 3.46 | 414.72 ± 11.19 | 0.00 ± 0.00 | 100.00 ± 0.00% | 45.50 ± 1.29% | 98.71 ± 0.25% | -0.0079 ± 0.0015 |
| price_volatility_test | Idle reference | -63.46 | 417.89 | 0.00 | 100.00% | 42.06% | 100.00% | 0.0056 |
| price_volatility_test | MAPPO | -86.58 ± 10.38 | 373.34 ± 20.41 | 0.00 ± 0.00 | 100.00 ± 0.00% | 42.91 ± 1.48% | 100.00 ± 0.00% | 0.0048 ± 0.0040 |
| pv_high_test | Independent Double DQN | -261.74 ± 2.31 | 390.15 ± 5.23 | 0.00 ± 0.00 | 100.00 ± 0.00% | 48.96 ± 1.72% | 99.30 ± 0.24% | 0.0830 ± 0.0016 |
| pv_high_test | Idle reference | -276.15 | 403.91 | 0.00 | 100.00% | 44.28% | 100.00% | 0.0958 |
| pv_high_test | MAPPO | -300.20 ± 10.62 | 357.06 ± 22.48 | 0.00 ± 0.00 | 100.00 ± 0.00% | 45.31 ± 1.79% | 100.00 ± 0.00% | 0.0955 ± 0.0028 |
| pv_low_test | Independent Double DQN | 180.24 ± 13.72 | 467.57 ± 26.59 | 0.00 ± 0.00 | 100.00 ± 0.00% | 37.77 ± 1.26% | 97.61 ± 0.85% | -0.1071 ± 0.0040 |
| pv_low_test | Idle reference | 156.87 | 456.00 | 0.00 | 100.00% | 35.94% | 100.00% | -0.0890 |
| pv_low_test | MAPPO | 134.55 ± 11.31 | 415.41 ± 18.58 | 0.00 ± 0.00 | 100.00 ± 0.00% | 36.46 ± 0.90% | 100.00 ± 0.00% | -0.0906 ± 0.0058 |
| spot_export_test | Independent Double DQN | 187.29 ± 4.93 | 408.27 ± 13.55 | 0.00 ± 0.00 | 100.00 ± 0.00% | 45.89 ± 1.22% | 98.97 ± 0.20% | -0.1058 ± 0.0028 |
| spot_export_test | Idle reference | 189.79 | 417.89 | 0.00 | 100.00% | 42.06% | 100.00% | -0.1009 |
| spot_export_test | MAPPO | 164.39 ± 10.81 | 373.31 ± 20.43 | 0.00 ± 0.00 | 100.00 ± 0.00% | 42.92 ± 1.50% | 100.00 ± 0.00% | -0.1008 ± 0.0024 |

## Paired differences

Entries are Double DQN minus MAPPO for the same scenario and seed.

| Scenario | Net bill EUR | Import CO₂ kg | Unmet kWh | Reward/hour |
| --- | ---: | ---: | ---: | ---: |
| base_test | 41.87 ± 10.57 | 39.00 ± 29.88 | 0.00 ± 0.00 | -0.0132 ± 0.0034 |
| battery_aged_test | 43.78 ± 2.13 | 54.98 ± 6.93 | 0.00 ± 0.00 | -0.0093 ± 0.0070 |
| battery_reserve_test | 33.87 ± 9.81 | 29.54 ± 27.25 | 0.00 ± 0.00 | -0.0128 ± 0.0040 |
| flat_tariff_test | 40.13 ± 13.84 | 32.69 ± 35.46 | 0.00 ± 0.00 | -0.0120 ± 0.0014 |
| load_high_test | 41.30 ± 13.55 | 38.02 ± 37.13 | 0.00 ± 0.00 | -0.0136 ± 0.0029 |
| outage_high_soc_test | 64.15 ± 15.86 | 77.92 ± 26.12 | -115.83 ± 27.40 | 0.9440 ± 0.2249 |
| outage_low_soc_test | 71.17 ± 15.33 | 68.61 ± 25.67 | -137.94 ± 36.28 | 1.1234 ± 0.2927 |
| outage_stress_test | 69.84 ± 14.75 | 76.76 ± 29.42 | -127.13 ± 31.34 | 1.0356 ± 0.2555 |
| price_volatility_test | 39.24 ± 10.51 | 41.37 ± 30.73 | 0.00 ± 0.00 | -0.0127 ± 0.0039 |
| pv_high_test | 38.46 ± 10.01 | 33.09 ± 27.64 | 0.00 ± 0.00 | -0.0125 ± 0.0041 |
| pv_low_test | 45.69 ± 18.02 | 52.16 ± 42.42 | 0.00 ± 0.00 | -0.0166 ± 0.0030 |
| spot_export_test | 22.90 ± 14.57 | 34.96 ± 33.97 | 0.00 ± 0.00 | -0.0050 ± 0.0037 |

## Independent physical audit

| Scenario | Audited hours | Outage hours | Maximum accounting residual kWh |
| --- | ---: | ---: | ---: |
| base_test | 2377 | 0 | 3.898e-15 |
| outage_stress_test | 2377 | 396 | 3.898e-15 |
| load_high_test | 2377 | 0 | 3.775e-15 |
| pv_low_test | 2377 | 0 | 3.778e-15 |
| battery_aged_test | 2377 | 0 | 3.442e-15 |
| outage_low_soc_test | 2377 | 396 | 4.441e-15 |
| outage_high_soc_test | 2377 | 396 | 3.803e-15 |
| flat_tariff_test | 2377 | 0 | 3.898e-15 |
| spot_export_test | 2377 | 0 | 3.898e-15 |
| pv_high_test | 2377 | 0 | 3.661e-15 |
| battery_reserve_test | 2377 | 0 | 3.830e-15 |
| price_volatility_test | 2377 | 0 | 3.898e-15 |
