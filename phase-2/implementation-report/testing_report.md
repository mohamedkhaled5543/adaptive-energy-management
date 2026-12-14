# Test evidence

Baseline command in the existing Windows Python 3.13.14 environment

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

```text
...................................................                      [100%]
51 passed in 4.30s
```

First combined run with the 26 Phase 2 test cases

```text
........................................................................ [ 93%]
.....                                                                    [100%]
77 passed in 12.17s
```

- `tests/person2/test_environment.py` covers Gymnasium compatibility, lag imputation and scaling, action decoding and interaction, shared reward, reproducibility, bounds, conservation and outage dispatch.
- Leakage tests exclude oracle fields and mutate current/future actual PV, demand and carbon intensity inside the simulator window. The same data can influence observations only after the first changed hour has finished. A split test enumerates every training episode date and checks it against the actual validation and test days.
- `tests/person2/test_algorithms.py` covers GAE, numerical PPO clipping, actor and critic updates, Double Q target selection/evaluation, replay, checkpoint round trips and bit-identical seeded CPU short-run parameters.
- `tests/person2/test_evaluation.py` checks aggregation, degradation repricing and XAI action flips and donor provenance. The final experimental XAI uses the trained checkpoint policies.

The original suite also verifies raw input checksums and physical validity.

The final audit reran the complete suite and the three original test modules separately. The recorded outcomes were `77 passed in 10.74s` and `51 passed in 3.64s`. The artifact audit verified the six checkpoints, identical test block membership across controllers within each scenario, both 168-hour demos, 111 action-changing counterfactuals, nine PNG figures and eleven reports.
