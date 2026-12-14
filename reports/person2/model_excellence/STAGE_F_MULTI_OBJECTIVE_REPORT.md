# Stage F · Multi-objective and Pareto analysis

## Decision summary

**Standard MPC leads on operating cost and imported CO₂. Double DQN recovery-only leads on outage coverage. Double DQN combined is the reliability-first balanced candidate because it gives up only 0.14 percentage points of coverage while reducing cost, fade and throughput relative to recovery-only.** That trade-off comes with substantially more interventions. MAPPO reserve-only has the least modeled fade, with low outage coverage. MAPPO combined is the stronger reliability-focused MAPPO trade-off, although its worst development block still had zero outage coverage. No candidate was promoted.

## Matched cohorts and methods

The analysis used **215,916 saved hourly records**, with zero new simulation hours. The common cohort joins Stage C’s rule, standard MPC and both wear-price MPC arms with Stage E2’s eight RL family/arm candidates on the **same 7,197 hours per snapshot or deterministic policy**. These are the connected, evening-outage and compounded development conditions, with 26 calendar blocks. The independent winter late-start cohort uses **600 hours per snapshot**, with only the eight RL variants. The traditional controllers have no saved traces on that cohort and are excluded from its comparisons. The analysis verified the exogenous/initial-state fingerprint for every matched condition and block across both sources and reconciled raw costs, emissions, demand, fade, and PV/autarky ratios to the existing episode tables.

Each RL family pools its three fixed snapshots equally. Ratios use aggregate numerators and denominators. The paired estimates resample calendar blocks in common across controllers, stratified by season, with 10,000 draws. Published tables include per-block means and sample SDs, across-seed SD for the fixed RL roster, and paired percentile 95% intervals. The intervals describe these development blocks conditional on the retained snapshots. They are exploratory and unadjusted for multiple comparisons. The winter cohort has four calendar blocks, so its intervals have limited resolution.

Pareto dominance requires another controller to be at least as good on every objective in that comparison and strictly better on at least one. Costs, import emissions, unmet load, fade and throughput are minimized. PV utilization and autarky are maximized. Within each matched cohort, coverage and unmet load use the same outage demand denominator. Unmet load represents reliability on the frontiers without giving the same objective two votes. Bootstrap frontier membership reports the fraction of resampled panels on which a candidate remains non-dominated. It is a stability diagnostic rather than a significance probability.

## Common development cohort

Values are per controller or the mean per retained snapshot over the common 7,197 hours. The net electricity bill excludes battery wear. Lifetime comparisons use modeled capacity fade and AC throughput as proxies.

| Controller | Net bill (€) | Import CO₂ (kg) | Coverage | Unmet (kWh) | Fade (kWh) | Throughput (kWh) | PV use | Autarky |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAPPO original | 78.61 | 1,256.36 | 25.52% | 454.77 | 0.03022 | 639.11 | 96.86% | 35.42% |
| MAPPO reserve only | 121.10 | 1,328.24 | 35.49% | 393.89 | **0.02165** | **478.23** | 96.86% | 35.34% |
| MAPPO recovery only | 293.31 | 1,599.32 | 81.92% | 110.37 | 0.13155 | 3,864.73 | 96.86% | 35.47% |
| MAPPO combined | 247.83 | 1,531.27 | 80.62% | 118.31 | 0.05460 | 1,559.84 | 96.86% | 35.32% |
| Double DQN original | 299.72 | 1,483.33 | 91.92% | 49.37 | 0.06042 | 2,117.28 | 95.75% | 39.75% |
| Double DQN reserve only | 303.57 | 1,490.65 | 92.56% | 45.43 | 0.05835 | 2,063.51 | 95.75% | 39.53% |
| Double DQN recovery only | 336.88 | 1,556.07 | **99.15%** | **5.22** | 0.06578 | 2,319.87 | 95.75% | 39.00% |
| Double DQN combined | 333.85 | 1,549.95 | 99.01% | 6.07 | 0.06248 | 2,220.22 | 95.75% | 38.98% |
| SOC-reserve rule | 208.83 | 1,341.30 | 61.64% | 234.23 | 0.02305 | 1,052.19 | 96.86% | 38.80% |
| Standard MPC | **3.96** | **939.10** | 56.29% | 266.90 | 0.08218 | 2,441.83 | **98.59%** | **50.16%** |
| MPC, 2× internal wear price | 19.56 | 965.83 | 57.76% | 257.91 | 0.07671 | 2,294.62 | 98.52% | 48.84% |
| MPC, 5× internal wear price | 157.34 | 1,343.23 | 70.61% | 179.47 | 0.02657 | 772.33 | 98.09% | 39.19% |

The original MAPPO is cheap and relatively low-carbon among the learned policies, with substantial outage shortfall. Its reserve-only arm saves battery life at higher operating cost. Its recovery-only arm delivers the most outage service within MAPPO, and the combined arm retains most of that service with much less cycling. The original Double DQN supplies substantially more outage demand than the traditional comparators, at higher cost. Reserve-only improves original Double DQN modestly while reducing fade and throughput. Both recovery arms sharply improve its reliability.

The rule is a low-wear reference. Standard MPC buys cost and carbon savings through more cycling. The 2× wear setting gives up modest operating savings for small reliability and wear improvements. The 5× setting is a useful traditional compromise: it beats the rule on cost and coverage, with slightly higher capacity fade and imported emissions. Charging and discharge patterns affect the two wear measures differently, so a controller can have higher modeled discharge-based fade and lower combined AC throughput. [Full KPI, mean, SD and confidence-interval table](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/candidate_metrics.csv) · [Matched episode data](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/matched_episode_metrics.csv)

## Pareto frontiers

| Common-panel frontier | Dominated at the point estimates |
| --- | --- |
| A · Operating cost and reliability | Original and reserve-only MAPPO are dominated by standard MPC and 2× MPC. The rule is dominated by 5× MPC. The other nine are non-dominated. |
| B · Degradation and reliability | Original Double DQN is dominated by reserve-only Double DQN. Original MAPPO, recovery-only MAPPO, standard MPC and 2× MPC are also dominated. The seven remaining candidates are non-dominated. |
| C · Operating cost and emissions | Standard MPC dominates all other candidates on these two axes. |
| D · Overall | All 12 candidates are non-dominated on seven objectives. The four-objective sensitivity using cost, CO₂, unmet load and fade also keeps all 12. |

The all-objective front is too broad to make a selection by itself. Narrow fronts and an explicit decision rule better expose the trade-offs. For example, the four-objective front keeps the rule because its fade is lower than 5× MPC’s even though it loses the cost–reliability comparison. It keeps original MAPPO for its relatively low cost and emissions despite weaker outage service. Circles mark non-dominated candidates and crosses mark dominated ones. Lines guide the eye between tested candidates. Detailed output identifies every dominator and reports its bootstrap dominance fraction. [Dominance table](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/pareto_dominance.csv) · [Frontier membership and stability](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/pareto_membership.csv)

[Cost and reliability](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/figures/common_cost_reliability.png) · [Fade and reliability](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/figures/common_fade_reliability.png) · [Cost and CO₂](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/figures/common_cost_emissions.png) · [Overall frontier stability](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/figures/common_overall.png)

## Separate winter late-start cohort

| RL candidate | Coverage | Unmet (kWh) | Net bill (€) | Fade (kWh) |
| --- | ---: | ---: | ---: | ---: |
| MAPPO original | 7.91% | 89.05 | 116.08 | 0.00212 |
| MAPPO reserve only | 22.81% | 74.64 | 120.53 | 0.00208 |
| MAPPO recovery only | 92.43% | 7.32 | 150.75 | 0.02123 |
| MAPPO combined | 92.22% | 7.52 | 144.16 | 0.00874 |
| Double DQN original | 88.23% | 11.38 | 140.25 | 0.01078 |
| Double DQN reserve only | 94.30% | 5.51 | 142.54 | 0.01038 |
| Double DQN recovery only | 99.74% | 0.25 | 147.46 | 0.01272 |
| Double DQN combined | 99.50% | 0.48 | 145.93 | 0.01123 |

Recovery variants again lead on reliability. The combined Double DQN retains most of the recovery-only service with lower bill and fade. MAPPO combined is effectively tied with recovery-only on winter service at the point estimates and uses less than half its fade. In this RL-only cohort original MAPPO leads the cost–emissions frontier, and all eight candidates remain on the seven-objective frontier. [Winter cost and reliability](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/figures/winter_late_cost_reliability.png) · [Winter fade and reliability](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/figures/winter_late_fade_reliability.png) · [Winter cost and CO₂](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/figures/winter_late_cost_emissions.png) · [Winter overall frontier](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/figures/winter_late_overall.png)

## Safety layer and algorithm-specific evidence

| Common-cohort arm, three seeds pooled | Interventions | Changed applied power | No effect | Connected-only interventions | Mean absolute change on effective hours |
| --- | ---: | ---: | ---: | ---: | ---: |
| Double DQN reserve only | 1,217 | 233 | 984 | 460 | 0.79 kW |
| Double DQN recovery only | 237 | 237 | 0 | 26 | 3.20 kW |
| Double DQN combined | 1,399 | 359 | 1,040 | 460 | 1.94 kW |
| MAPPO reserve only | 9,382 | 5,590 | 3,792 | 4,409 | 0.54 kW |
| MAPPO recovery only | 2,025 | 2,025 | 0 | 623 | 3.56 kW |
| MAPPO combined | 11,480 | 5,997 | 5,483 | 4,409 | 1.12 kW |

The no-effect entries are command edits that produced the same applied battery power as the original action would have produced **from that same state**. They are redundant for realized battery dispatch. They do not identify causally suppressible edits: the plant clipping calculation uses realized within-hour demand and PV. Connected-only interventions are an exposure proxy for standby overhead, not evidence that a controller knew no outage would occur. Full-cohort costs and fade differences also reflect changes to later SOC and actions, so they cannot be assigned to individual interventions. [Intervention efficiency](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/intervention_efficiency.csv) · [Seed-level intervention audit](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/seed_intervention_efficiency.csv)

**MAPPO.** Recovery makes more energy available to serve outages. It also increases connected cycling when the original actor can spend that inventory before the next outage. On the common panel, recovery-only raises average fade from **0.03022 to 0.13155 kWh**, of which **0.07673 kWh of the increase** is connected-state fade, about 76%. The combined cap removes most of that connected fade while preserving similar outage service. Recovery-only and combined each have **236 islanded idle decisions with a measured load deficit and feasible discharge**, across roughly 2,265 eligible hours for each arm. Original MAPPO has **223 such decisions in 1,062 eligible hours**. The denominators change as the wrapper keeps more stored energy, so these conditional rates do not prove that recovery improves the actor’s islanded decision rule. The two previously traced Seed 43 development episodes show how recovery changes the observed SOC trajectory, after which the unchanged actor chooses idle despite sufficient stored energy. The wrapper passes through islanded decisions. The summed one-hour feasible-service bounds in the audit reuse the visited states and should not be interpreted as recoverable episode energy. [Idle audit by seed](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/mappo_island_idle_by_seed.csv) · [Idle audit by SOC band](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/mappo_island_idle_by_soc.csv) · [Saved regression traces](../../../artifacts/person2/model_excellence/stage_e2_ablation_2026-12-14/prior_regressions_hourly.csv)

**Double DQN.** Recovery-only removes **1,162** command changes and all **1,040** no-effect interventions relative to combined. It improves the pooled point estimate by **0.14 percentage points** of coverage, with paired 95% interval **[−0.08, +0.36] points**. It also costs **€3.03** more **[€1.13, €4.95]**, adds **6.12 kg CO₂** **[1.99, 10.31]**, raises fade by **0.00331 kWh** **[0.00191, 0.00508]**, and adds **99.64 kWh** throughput per snapshot. Combined itself costs **€34.13** more than original but serves **43.30 kWh** more outage demand, with a paired interval of **[18.23, 70.61] kWh** for the additional service. Recovery-only is the simpler reliability comparator on development data. The combined arm remains the better practical trade-off under the stated cost and wear priorities. The saved results do not establish a causal method for deleting no-effect reserve interventions while retaining combined’s economics. [Paired table](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/paired_comparisons.csv)

## Worst-case and seed checks

The pooled worst development condition for both Double DQN recovery arms was the standard evening condition, at **98.87%** coverage for recovery-only and **98.79%** for combined. At the snapshot/block level the minimum was **89.94%** for recovery-only (Seed 43, compounded development, 7 August 2017) and **90.04%** for combined (Seed 29, evening, 20 November 2017). Across the same common panel, combined’s three seed coverages were **98.93%, 98.98%, and 99.10%**. These values support stable development performance on this roster with remaining worst-block shortfalls.

The compounded development condition was worst for both MAPPO recovery arms, at **79.87%** for recovery-only and **78.34%** for combined. Both reached **0%** on Seed 43’s short 28 September 2016 block, with **1.488 kWh** total unmet. That small denominator matters when assessing the magnitude of the failure. [All seed-level metrics](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/seed_metrics.csv) · [Worst-case and worst-block tables](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/worst_cases.csv)

## Development recommendations

| Decision | Candidate | Basis |
| --- | --- | --- |
| Best economic controller | **Standard MPC** | Lowest net operating bill and import emissions on the common panel. Outage coverage is 56.29%. |
| Best outage-reliability controller | **Double DQN recovery-only** | Highest observed coverage at 99.15%. Its observed lead over combined is small, with the paired interval crossing zero. |
| Best battery-lifetime proxy | **MAPPO reserve-only** | Lowest modeled fade and AC throughput of the requested common-panel candidates. Coverage is 35.49%. For higher service with modest fade, compare 5× MPC. |
| Best balanced controller | **Double DQN combined** | Among candidates within one coverage point of the leader, it has the lowest operating bill, less fade and less throughput than recovery-only. The one-point margin is a decision convention, not a deployment gate. |
| Best MAPPO reliability/cost compromise | **MAPPO combined** | 80.62% coverage, with a €45.48 lower bill and 0.07695 kWh less fade than MAPPO recovery-only. Reserve-only remains the lower-wear option when its lower reliability is acceptable. Neither resolves the observed worst block. |
| Best Double DQN configuration | **Combined**, with recovery-only as the simpler comparator | Near-equal paired reliability at lower net bill, emissions and fade. The recommendation includes the added command churn. |

These are development recommendations for separately stated priorities. No controller has been promoted. The analysis used no training or simulation and did not read reserved result artifacts. The 40 checkpoint hashes and the original reward digest matched before and after execution. Both offline tests covering strict Pareto ordering, ties and maximized metrics passed. [Input and objective definitions](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/manifest.json) · [Completion and hashes](../../../artifacts/person2/model_excellence/stage_f_multi_objective_2026-12-14/completed.json)

## Reproduction

Run from the project root with a fresh output path.

```powershell
$python = '.venv/Scripts/python.exe'
& $python -W error -m pytest -q tests/person2/test_stage_f_pareto.py
& $python -W error scripts/person2/analyze_stage_f.py --output artifacts/person2/model_excellence/stage_f_multi_objective_repeat1
```
