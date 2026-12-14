# Explanations of trained decisions

Both methods operate on the greedy decisions logged during the 2,377-hour base-test trajectory of each of the six selected checkpoints. Battery decisions are stratified by charge, discharge and idle. Each seed contributes up to 64 sampled states per available category. Grid decisions are sampled as one category.

## Feature importance

For each original decision, the analysis replaces one input group with the same group from an observed donor state, keeping the policy's other features fixed. Donors have the same local hour and grid availability and are within about two months of the source season on the cyclic calendar. Up to 24 neighbors are ranked by distance in the unchanged features. SOC, capacity, energy and limits travel together when present. Tariff inputs and the previous-hour meter values and missingness flags also travel together within their respective groups. The output includes per-seed action-flip rates, changes in the original action's score margin and counts of observed actions, sampled states and valid donor pairs.

| Policy and original action | Group with highest observed flip rate | Mean flip rate across eligible seeds |
| --- | --- | ---: |
| MAPPO charge | Battery state | 1.76% |
| MAPPO idle | Battery state | 14.97% |
| MAPPO grid | Battery state | 3.12% |
| Double DQN charge | Previous hour | 33.11% |
| Double DQN discharge | Battery state | 26.52% |
| Double DQN idle | Battery state | 20.43% |
| Double DQN grid | Previous hour | 20.30% |

MAPPO selected zero discharge actions in all three base-test trajectories. Its discharge rows report zero support and leave flip rates empty. Independent Double DQN selected discharge 544, 726 and 810 times, and provides real discharge explanations.

## Counterfactual decisions

For each sampled source state, the algorithm finds the lowest normalized L2-distance substitution among searched candidates that changes the trained policy's greedy choice. The CSV records the complete normalized observation before and after the change, action IDs and labels, original-action margins, changed input group and both source and donor indices. The export retains up to eight closest examples per seed and category.

The run produced 111 examples, with 15 from MAPPO and 96 from Double DQN. For Double DQN seed 17, one matched previous-hour substitution changed maximum discharge to medium discharge at a normalized distance of 0.0110, and a tariff substitution changed maximum charge to idle at distance 0.0419. A MAPPO seed-17 Grid decision changed from no curtailment and PV-only charging permission to 25% curtailment with grid charging allowed after a previous-hour substitution at distance 0.0168. Both grid actions allowed export.

These are model responses to observed group substitutions. A hybrid observation can be locally plausible without occurring on a reachable full trajectory. The method covers a limited neighborhood and does not establish global minimality, causality or the outcome of executing the alternative action. Score margins are in separate model units for logits and Q-values. The action-flip fraction is comparable as a behavioral statistic. Constant or absent action categories have limited explanatory support.

[Feature importance data](../../artifacts/person2/xai/feature_importance.csv) · [Counterfactual examples](../../artifacts/person2/xai/counterfactual_examples.csv) · [Feature importance plot](../../artifacts/person2/figures/feature_importance.png)
