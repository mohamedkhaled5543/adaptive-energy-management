# Portfolio summary

## GitHub description

A CPU-reproducible multi-agent reinforcement-learning benchmark for residential energy storage, using measured German household data, source-aware battery accounting, and held-out outage stress tests.

## LinkedIn draft

I audited and extended an adaptive energy management simulator for a residential PV and battery system. Two cooperative agents manage battery setpoints and grid decisions. I implemented and compared MAPPO and Independent Double DQN with three training seeds, held-out timelines and synthetic outage tests.

A key improvement was tracing the origin of energy in the battery. That prevents grid energy discharged later from being counted as locally generated solar supply. The simulator now reports electricity cost, emissions, reliability, battery wear and actual solar contribution separately. The results show why operating bills, lifecycle cost and outage coverage need to be compared together.

The project includes reproducible CPU instructions, a trained-policy demo, an independent physical audit and a portfolio-ready technical report. The [benchmark results](RESULTS_AND_COMPARISON.md) document the observed trade-offs and their limits.
