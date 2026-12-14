# Stage B pilot report

## Decision and scope

**The causal MPC passed the development pilot’s solver and physical checks.** It completed 432 of 432 real solves, with no natural fallbacks and no battery or grid violations. All 72 injected-failure decisions matched the reserve rule exactly, including the applied dispatch and subsequent physical trajectory. The pilot stopped after the approved validation comparison. All 40 protected checkpoint hashes matched before and after execution. The run used zero RL training transitions and zero reserved scenario rollouts. [Pilot summary](../../../artifacts/person2/model_excellence/stage_b_pilot_2026-12-14/pilot_summary.json) · [Before hashes](../../../artifacts/person2/model_excellence/stage_b_pilot_2026-12-14/manifest.json) · [After hashes](../../../artifacts/person2/model_excellence/stage_b_pilot_2026-12-14/checkpoint_sha256_after.json)

## Implementation and matched conditions

The comparison covered the connected, standard evening outage, and existing compounded development conditions on two three-day validation blocks starting 25 January 2016 and 3 July 2017 in Europe/Berlin. Each controller ran the same six episodes for 432 hours, including 54 outage hours. Dedicated fault replays used one validation day in each condition, with one matched rule replay per fault episode. Total evaluation was 1,008 controller-hours, including the matched fault replays. The pilot made 432 real MPC solves and 72 injected fault calls, within the 512-decision budget. Episode-by-episode checks confirmed identical timestamps, PV, demand, availability, and tariffs across the primary controller pair. Both controllers used the same simulator, initial state, reward, and explicit agent-controlled outage mode. [Pilot configuration](../../../configs/person2/model_excellence/stage_b_pilot.yaml) · [Episode records](../../../artifacts/person2/model_excellence/stage_b_pilot_2026-12-14/episode_metrics.csv)

- **Information boundary.** The controller receives copied public observations and tariffs released at the simulated decision time. Load, PV, and carbon forecasts use prior, unflagged training-split records only, selected strictly before the decision, with decaying corrections from the previous observed hour. Unpublished import tariffs use price persistence. Future outage availability uses current status and observed outage elapsed time with a four-hour restoration assumption. The MPC never receives the held-back availability schedule or future actual profiles. Both controllers share the same forecast. One-hour forecast MAE on the matched panel was 0.340 kWh for PV and 0.302 kWh for demand.
- **SOC-reserve rule.** The rule requests charging when PV surplus is forecast and permits grid charging below the reserve target at low import prices. It compares the import benefit with modeled wear and recharge cost before discharging above the reserve. During observed outages it releases the discretionary reserve to meet forecast deficits, while grid charging and exports stay disabled.
- **MPC.** A 12-hour receding horizon uses NumPy beam search, with up to 48 retained states per stage and seven candidate commands for battery power and grid-charging permission. The forecast transition tracks AC dispatch, battery energy, usable capacity, modeled fade and converter efficiency. The controller ranks plans first by forecast unmet load, then by net operating cost, carbon, modeled wear, curtailment, and a terminal reserve penalty. Only the first command is applied. The plant enforces physical limits using realized flows. The Stage A design listed SciPy/HiGHS as a solver candidate. Stage B used the installed NumPy stack because SciPy was absent. The resulting optimizer is approximate and provides no global optimality certificate. [Controller implementation](../../../src/aem/model_excellence.py) · [Shared dispatch path](../../../src/aem/rl/environment.py)

## Runtime and computational overhead

Wall-clock measurements come from a serial pilot on the local Windows CPU. Solver time includes search and first-command validation. End-to-end decision time includes constructing the causal view, forecasting and choosing the command. Replay wall/CPU figures also include simulator execution and in-memory audit records. They exclude process startup and artifact serialization.

| Timing per decision | Calls | Mean (ms) | Median (ms) | p95 (ms) | Maximum (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MPC solver | 432 | 4.210 | 4.023 | 6.292 | 7.626 |
| MPC forecast | 432 | 1.715 | 1.604 | 2.418 | 3.001 |
| MPC end-to-end decision | 432 | 5.928 | 5.699 | 8.550 | 9.855 |
| Reserve rule forecast | 432 | 1.751 | 1.587 | 2.588 | 4.049 |
| Reserve rule end-to-end decision | 432 | 1.783 | 1.629 | 2.637 | 4.072 |

MPC added **4.145 ms** per decision on average and used **3.32×** the rule’s decision latency. Total replay wall time was **2.751 s** for MPC and **0.953 s** for the rule, or **2.89×** the rule. CPU times were 2.734 s and 0.969 s respectively. Each solve used a 100 ms cooperative deadline checked at horizon stage boundaries. The largest observed runtime was well inside that budget. This serial measurement gives a pilot profile and does not establish a hard real-time bound. [Raw timing and physical traces](../../../artifacts/person2/model_excellence/stage_b_pilot_2026-12-14/hourly_pilot.csv) · [Latency summary](../../../artifacts/person2/model_excellence/stage_b_pilot_2026-12-14/runtime_summary.csv)

## Solver and physical results

| Measure | SOC-reserve rule | Causal MPC |
| --- | ---: | ---: |
| Optimization failures | — | 0/432 (0%) |
| Natural fallback calls | — | 0/432 (0%) |
| Invalid optimizer proposals | — | 0/432 (0%) |
| Commands outside public BMS or grid permission limits | 0/432 (0%) | 0/432 (0%) |
| Requested setpoints adjusted by the simulator | 47/432 (10.88%) | 207/432 (47.92%) |
| Applied battery or SOC violations | 0/432 | 0/432 |
| Applied grid violations | 0/432 | 0/432 |
| Unmet outage load (kWh) | 3.994 | 0.434 |
| Outage coverage | 87.61% | 98.65% |
| Net operating bill (€) | −14.89 | −28.78 |
| Imported CO₂ (kg) | 59.00 | 31.07 |
| Capacity fade (kWh) | 0.001730 | 0.006654 |

The largest independently reconstructed AC imbalance was **4.44 × 10⁻¹⁶ kWh**. The largest battery storage residual was **0 kWh** at recorded precision. All checks were inside the (10^{-9}) kWh tolerance. Checks covered actual SOC, per-hour BMS limits, modeled capacity loss, grid import/export limits, outage isolation, and discharge or charging permissions. Independently reconstructed unmet demand and PV utilization reconciled with reported flows. A setpoint adjustment records the plant changing an otherwise admissible request under realized PV, demand, and dispatch rules. The high adjustment rate is a planning fidelity limitation and should remain visible in the benchmark.

MPC reduced unmet load, net bill and imported emissions on this small panel while producing **3.85×** the rule’s capacity fade. These outcomes describe two blocks and a single frozen configuration per controller. They establish neither a final performance ranking nor an estimate of reserve-condition generalization.

## Fallback, bugs, and limitations

The runner injected a timeout, a missing plan and an inadmissible command for 24 hours each. Every case took the reserve-rule fallback, and the compared hourly records matched the corresponding direct-rule trace exactly after excluding timing and solver status fields. Across all 72 fallback hours there were zero infeasible commands, zero battery or grid violations and nine ordinary plant setpoint adjustments. A separate test forced a real zero-deadline timeout twice from the same state and produced the same safe outage action both times. [Forced-fallback records](../../../artifacts/person2/model_excellence/stage_b_pilot_2026-12-14/forced_fallback_replays.csv)

The initial causality test attempted to modify a read-only simulator carbon array. The corrected fixture copies the array before perturbing it. With that fix, changing current and future realized profiles, unreleased prices, and future grid availability left the forecast and current MPC command unchanged. All **36 targeted tests** passed. No RL training tests were run. Remaining limitations include a small validation sample, a simple restoration assumption and forecast, beam pruning that can discard useful trajectories, frequent plant corrections, and no scaling measurement under four-worker contention.

## Full-benchmark runtime estimate and review boundary

The Stage C–D deployment-style plan allocates 378,867 controller-hours, including 52,492 MPC decisions. Substituting the measured replay rates of 6.37 ms per MPC hour and 2.20 ms per rule hour gives about **17.6 serial CPU minutes** for the planned mix. The practical estimate is **6–12 minutes with four local workers**, allowing for inference differences on the RL roster, replay and output overhead, contention, and variable solve time. This revises the Stage A solver estimate for the NumPy implementation. A four-worker measurement is still pending. This estimate excludes implementation, further training, and any additional investigations.

Stages C and D have not started. The results support reviewing the MPC for the benchmark, with the observed setpoint adjustment rate and fade trade-off carried forward as comparison metrics.

## Reproduce the pilot

Run from the repository root with the existing project environment and a fresh output directory.

```powershell
$python = '.venv/Scripts/python.exe'
& $python -W error -m pytest -q tests/person2/test_model_excellence_pilot.py tests/person2/test_environment.py tests/person2/test_outage_control.py tests/person2/test_evaluation.py
& $python -W error scripts/person2/run_model_excellence_pilot.py --output artifacts/person2/model_excellence/stage_b_pilot_repeat1
```
