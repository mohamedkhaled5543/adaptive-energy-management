# Adaptive Energy Management for Renewable Energy Systems

Intelligent energy-storage and allocation for a residential **solar PV + battery + grid** prosumer, driven by real-world data (Konstanz, Germany, 2016–2017). Developed in three sequential stages:

| Stage | Owner | Status |
|---|---|---|
| 0 Planning | – | done — `docs/00_project_plan.md` |
| 1 Real-world data & physical simulator | Person 1 | **done** — `reports/person1/` |
| 2 Reinforcement learning & multi-agent system | Person 2 | not started |
| 3 Evaluation, XAI, final delivery | Person 3 | not started |

## Data (all real, all documented)
* **PV and household demand** — measured meters of CoSSMic household `DE_KN_residential4` (Open Power System Data, Household Data 2020-04-15).
* **Electricity price** — hourly day-ahead price DE-AT-LU (Ember, from ENTSO-E) + 2017 German retail tariff components and EEG feed-in tariff.
* **Grid carbon intensity** — hourly German generation mix (Bundesnetzagentur SMARD) × UBA fuel emission factors.
* **Battery** — Tesla Powerwall 2 AC datasheet and warranty.

See `data/raw/SOURCES.md` and `reports/person1/dataset_selection_report.md`.

## Quick start
```bash
python -m pip install -r requirements.txt
python scripts/build_dataset.py      # rebuild data/processed from data/raw (shipped prebuilt)
python -m pytest -q                  # 51 tests
python scripts/run_validation.py     # validation metrics + figures in reports/person1/
python scripts/audit_checks.py       # evidence for reports/person1/final_independent_audit.md
```
```python
import sys; sys.path.insert(0, "src")
from aem import load_scenario, ControlAction
sc = load_scenario("base_train"); sim = sc.make_simulator()
obs = sc.reset(sim, sc.episode_starts()[0])
while not sim.done:
    res = sim.step(ControlAction(battery_power_kw=0.0))
print(sim.history_frame()[["grid_import_kwh", "net_energy_cost_eur", "import_emissions_kg"]].sum())
```
Re-acquire raw data from source: `bash scripts/acquire_data.sh` (needs git and network access to github.com).

## Layout
```
configs/        system.yaml (all parameters, each labelled with its source) · scenarios.yaml
data/raw/       original files + SOURCES.md + SHA256SUMS
data/processed/ aem_hourly_dataset.csv · day_index.csv · build_metadata.json
src/aem/        data pipeline, physical models, simulator, scenarios
scripts/        acquisition, dataset build, validation
tests/          pytest suite
reports/person1/ dataset selection, implementation, data dictionary, assumptions, validation, Person 2 contract, completion report
docs/           Stage 0 plan
```

## Scope
Solar PV is the only local generation source. No wind generation, wind data, wind forecasting or hybrid systems are modelled (national wind output appears only inside the national generation total used for grid carbon intensity). No forecasting model is built.

## Licences
Code: MIT. Data: OPSD household data CC-BY-4.0; Ember data CC-BY-4.0; SMARD data © Bundesnetzagentur | SMARD.de, CC-BY-4.0.
