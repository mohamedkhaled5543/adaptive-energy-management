# Cooperative agents

| Agent | Observes | Controls |
| --- | --- | --- |
| Battery | SOC, stored energy, capacity, power limits, published import tariff, recent PV/load/carbon, clock and availability | Signed AC setpoint for charge, discharge or idle |
| Grid | SOC, published import/export tariffs, recent PV/load/carbon, clock and availability | PV curtailment, permission to charge from the grid, permission to export |

Each policy chooses its own discrete action from its own observation. The environment combines both choices into one simulator command. The grid agent can restrict charging to PV surplus while the battery agent requests charge. Export permission and curtailment change usable PV and grid flows, which affect the applied battery action and the shared reward. Both agents receive the same scalar reward and see their own projection of the next state.

The grid channels are permissions and curtailment. The simulator dispatches actual import and export, applies the configured prohibition on battery exports, and drops grid charging before shedding load. During a grid outage the adapter preserves PV and the simulator's inverter automatically balances local PV and battery against household load. The log records both proposed action indices and applied power and flows, including automatic backup.

The learned battery decision affects reserves carried into the outage. Learning to preserve reserves helps reliability only insofar as the policy can infer outage risk from its causal inputs and training distribution. The synthetic test schedule is regular and there is no future outage schedule feature.
