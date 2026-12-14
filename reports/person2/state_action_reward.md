# State, action and reward

## State

| Features | Scaling |
| --- | --- |
| SOC and grid availability | Unit interval |
| Battery energy and usable capacity | Divide by 13.5 kWh |
| Feasible charge and discharge | Divide by 5 kW |
| Published import and export tariff | Divide by €0.45/kWh |
| Previous-hour PV, load and carbon intensity | Divide by 8.8 kWh, 5.6 kWh and 0.65 kg/kWh |
| Local hour and day of year | Sine and cosine with periods 24 and 366 |
| Episode progress | Current step divided by actual horizon |

Scalar magnitudes are clipped to [-2, 2]. Lagged signals have individual missing flags. Missing values become zero with flag 1, including a reset following a day outside the current split. The Battery, Grid and Critic vectors have 18, 15 and 19 elements respectively. The critic gets the union and sees the same information boundary as the actors. Neither timestamps nor oracle fields enter the vectors. The observation encoder uses published current-hour tariffs and no look-ahead price vector. Realized flows are available in Gymnasium info after dispatch, and learning code supplies only encoded vectors to the actors.

## Actions

Battery IDs 0–4 scale the current feasible AC discharge or charge power by -1, -0.5, 0, +0.5, +1. Simulator dispatch additionally resolves power source, sink and connection restrictions using the actual hour after action selection.

| Grid ID | Voluntary PV curtailment | Grid charging permitted | Export permitted |
| --- | --- | --- | --- |
| 0 | 0% | No | Yes |
| 1 | 0% | No | No |
| 2 | 0% | Yes | Yes |
| 3 | 0% | Yes | No |
| 4 | 25% | No | Yes |
| 5 | 25% | No | No |
| 6 | 25% | Yes | Yes |
| 7 | 25% | Yes | No |

Actions stay in fixed discrete spaces. Known SOC limits scale the battery request and the same index can legitimately collapse to idle at a bound. In an outage all grid actions resolve to zero curtailment and closed grid permissions. The automatic inverter decides applied battery power in those hours and can still exhaust the available battery.

## Shared reward

Each hourly contribution is minus the simulator quantity times its configured weight divided by its scale, plus the terminal inventory settlement on the last step.

| Component | Measured quantity | Scale | Weight |
| --- | --- | --- | --- |
| Operating bill | Import cost minus PV export revenue (EUR) | 1 EUR | 1.0 |
| Import emissions | Direct import emissions (kg CO₂) | 1 kg | 0.12 |
| Reliability | Unmet household demand (kWh) | 1 kWh | 20.0 |
| Battery wear | Monetized capacity loss (EUR) | 1 EUR | 1.0 |
| Curtailment | PV curtailed (kWh) | 1 kWh | 0.03 |
| Feasibility | Absolute setpoint-to-applied power gap (kW) | 5 kW | 0.025 |

The infeasibility term excludes the inverter's automatic outage override. At termination €0.12 per AC-deliverable kWh credits final usable inventory and debits initial usable inventory. This compensates for free initial discharge and leftover energy at reset. The value is a fixed modeling choice and the reward's unmet-load term prioritizes reliability relative to tariff and wear.

The primary wear convention is `capacity_loss_value`, approximately €0.093 per AC kWh discharged. It prices incremental loss while allowing cycling to compete with energy savings. The replacement-throughput convention retires the battery at the warranty threshold and charges about €0.464 per AC kWh. Evaluation prices each realized trajectory using both conventions and reports capacity fade as a distinct physical quantity. The energy-bill KPI excludes both wear and the inventory settlement.
