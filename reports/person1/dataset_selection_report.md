# Dataset Selection Report (Person 1)

## 1. Requirement

A physically consistent prosumer simulation needs, for the **same place and period**, at hourly resolution or better:

1. solar PV output (measured, or irradiance + a PV model),
2. household electricity demand,
3. the grid electricity price signal the household faces,
4. the grid carbon intensity,
5. battery specifications (from a datasheet; no field data needed).

Wind data of any kind is out of scope and is not used as a generation source.

## 2. Acquisition constraint encountered

From the project build environment, direct HTTPS access to most publishers was refused by the network policy (tested: data.open-power-system-data.org, smard.de, ember-energy.org, api.energy-charts.info, transparency.entsoe.eu, PVGIS/JRC, NREL, NASA POWER, Zenodo, Mendeley, Kaggle, HuggingFace, raw.githubusercontent.com — all HTTP 403 at the proxy). `github.com` was reachable via `git`. The selection therefore had to satisfy a second condition: **the original files must be obtainable through a version-controlled copy that can be verified against the original publisher.** Each mirror is pinned to a commit and each file was verified independently (Section 5).

## 3. Datasets investigated

| # | Candidate | Content | Obtained? | Decision |
|---|---|---|---|---|
| A | **OPSD Household Data 2020-04-15** (CoSSMic project, ISC Konstanz; CC-BY-4.0) | measured cumulative meters: PV, grid import, grid export, appliances; 11 sites in Konstanz, DE; 1/15/60 min; 2014-12 … 2019-05 | **Yes** (60-min CSV, 15.6 MB) | **Selected** – PV + demand |
| B | CityLearn Challenge 2022 dataset (UT Austin, MIT licence) | 17 homes, Fontana CA, measured load and PV (W/kW), weather, carbon intensity, TOU price; Aug 2016–Jul 2017 | **Yes** (full clone, inspected) | Rejected – see 4.2 |
| C | **Ember European Wholesale Electricity Price Data** (source ENTSO-E; CC-BY-4.0) | hourly day-ahead price, Germany, 2015-01 … 2026-02, UTC + local time | **Yes** | **Selected** – price signal |
| D | ENTSO-E day-ahead price CSVs per year (third-party repo `koivumat/elec-demo`) | same quantity as C | Located, not needed | Back-up for C |
| E | **SMARD "Actual generation"** (Bundesnetzagentur; 15 min; 12 source categories) | national net public generation mix, Germany, 2015-01 … 2026-01 | **Yes** (13 MB zstd) | **Selected** – carbon intensity |
| F | Hourly carbon-intensity datasets (Unnewehr et al. 2022 on Zenodo; Electricity Maps) | ready-made CI | Not reachable (Zenodo blocked; Electricity Maps free data starts 2021) | Not used |
| G | OPSD Time Series / Weather packages, PVGIS, NASA POWER, Open-Meteo | prices, irradiance | Hosts blocked | Not needed (A has measured PV) |
| H | Tesla Powerwall 2 AC datasheet + EMEA warranty | battery parameters | Read from publisher pages | **Selected** – battery spec |
| I | Tariff law / regulator sources (BNetzA Monitoringbericht 2017, KAV, EEG/KWKG/§19/Offshore/AbLaV levies 2017, EEG FiT Jan 2017) | retail tariff structure | Read from publisher/statutory pages | **Selected** – tariff |
| J | UBA Climate Change 10/2019 (fuel-specific CO2 factors of German power generation) | emission factors | Read | **Selected** – CI factors |
| K | RWTH ISEA Speichermonitoring 2018 | home-storage system price 2017 | Read | **Selected** – degradation monetisation |

## 4. Why this combination

### 4.1 Selected: Konstanz (DE), 2016–2017

* **Measured PV and demand from the same real house.** CoSSMic household `DE_KN_residential4` (urban residence with PV, heat pump and EV) has cumulative meters for PV, grid import and grid export from 2015-10 to 2018-02. Demand is recovered exactly from the meter balance (load = PV + import − export; the house had no battery). This avoids pairing a load profile from one place with an irradiance trace from another.
* **Geographic and temporal consistency.** Price (DE-AT-LU bidding zone), generation mix (Germany) and household (Konstanz, DE) share the same power system and period. Study period = local calendar years 2016 and 2017.
* **Authority.** OPSD is a peer-reviewed open-data platform (Wiese et al., 2019, Applied Energy) re-publishing CoSSMic field measurements; SMARD is operated by the German regulator (Bundesnetzagentur); Ember cleans ENTSO-E Transparency data.
* **Rich control problem.** Dynamic prices (incl. 97/147 negative-price hours in 2016/2017), a large daily carbon-intensity swing (median ~500 g/kWh at night vs ~380 g/kWh at noon) and a large PV surplus create genuine trade-offs between cost, emissions and self-consumption.
* **Solar is the only local renewable source.** No wind model, wind data or hybrid system is used. National wind output appears only inside the national generation total used as the denominator of grid carbon intensity (a property of the grid, not of the modelled system).

### 4.2 Rejected: CityLearn 2022

Downloaded and inspected (all 21 files). Strengths: one repository, measured load/PV. Rejected because:
* the weather file is not from the same period as the PV (daily irradiance vs PV correlation only 0.34 — consistent with typical-year weather), so irradiance cannot validate the PV;
* the carbon-intensity series peaks at midday (0.169–0.17 kg/kWh at 12–15 h), the opposite of CAISO's well-known solar-driven midday dip, and its source is not documented in the challenge paper;
* the price series is a modern utility TOU structure applied retrospectively, again without documented source.
Provenance of three of the five required signals could not be established, so it fails the "real-world origin" criterion.

## 5. Verification of the acquired files (levels stated precisely — revised by the final audit)

Verification levels used below: **(L1)** full-file SHA-256 of the local copy against the pinned mirror commit; **(L2)** sample-row matching against the original publisher; **(L3)** aggregate-statistic matching against independent publications; **(L4)** full-file checksum against the original publisher. **No file reached L4**: the publishers do not publish checksums (OPSD's `datapackage.json` lists none) and their hosts were not reachable from the build environment.

| File | Publisher → mirror (pinned) | L1 | L2 | L3 | Licence (checked) |
|---|---|---|---|---|---|
| `household_data_60min_singleindex.csv` | OPSD 2020-04-15 → `Menuka-Jeewantha/Solar_Forecast@6d42bee` | yes (`SHA256SUMS`) | 5 rows at two positions (2015-12-27 13–15 h, 2016-02-25 10–11 h), first ~80–100 characters each. The publisher's text was read through a web text-extraction tool (model-mediated), so this is a **sample-prefix match, not a byte-level comparison** | column list identical to OPSD README; size 15.6 MB vs "15 MB" published | CC-BY-4.0 (OPSD datapackage) |
| `Germany.csv.zst` (Ember hourly) | Ember → `PythonCharmers/EnergyData@c7bc739` | yes | none | 2016 mean 28.98 €/MWh (BNetzA: 28.98); 2017 mean 34.19 (Agora: 34.2); 2017 negative hours 147 (Agora: 146); no missing hours | CC-BY-4.0 (Ember site). Caution: ENTSO-E does not list day-ahead prices among its freely re-usable data; the exchanges own them. Acceptable for academic use with attribution. |
| `smard_actual_generation_DE_15min.csv.zst` | SMARD → same commit | yes | none | 2017 lignite 129.3 TWh vs ≈ 134 TWh (Fraunhofer ISE, net public); derived CI trend 2016→2017 −6.6 % vs UBA −7.1 % | CC-BY-4.0, attribution "Bundesnetzagentur \| SMARD.de" (SMARD data-use page) |

Mirror repositories are third-party repositories without their own data licence; redistribution rests on the publishers' CC-BY-4.0 licences. `scripts/acquire_data.sh` re-creates the raw folder from the pinned commits; `.gitattributes` keeps the files byte-identical on Windows clones.

What this means: the household data's identity with the publisher's file is supported but not proven; the price and generation files are supported by statistics only. A user with access to the publisher hosts should download the originals and compare SHA-256 with `data/raw/SHA256SUMS` (one command, no code change).

## 6. What each source contributes and its limitations

| Source | Contributes | Limitations (handled how) |
|---|---|---|
| OPSD/CoSSMic residential4 | hourly PV (kWh), derived demand (kWh), measured gross import/export | provider gap-filling: linear interpolation (flagged) and copies of prior days (**not** always flagged) → day-validity mask; 35 h of negative derived load → day excluded; one household only; PV kWp and orientation not published |
| Ember (ENTSO-E) | hourly day-ahead price €/MWh | Ember interpolates rare missing values; bidding zone DE-AT-LU until 2018-09 (study period fully inside) |
| SMARD | 15-min generation by 12 source categories → hourly CI | only public-grid net feed-in (no industrial own generation); "Other conventional" category redefined on 2017-01-01 (47 → 12 TWh/yr) → proportional allocation; autumn DST hour missing (2 h filled, flagged) |
| Datasheet/warranty | battery capacity, power, efficiency, fade | warranty is a lower bound on real performance; no temperature model |
| Regulation | tariff components, FiT | 2017 values applied to both years (documented simplification) |

## 7. Integration (summary; details in implementation report)

* All series converted to an hourly UTC index, interval-start convention (verified with solar geometry).
* Household cumulative meters → hourly energy by differencing; SMARD 15-min MWh summed to hours; Ember already hourly UTC.
* Study window: 2016-01-01 00:00 to 2018-01-01 00:00 Europe/Berlin = 17,544 hours.
* Day-level quality mask → 504 valid days; splits: 305 train / 100 validation / 99 test (seasonal weekly blocks), plus a chronological alternative (2016 → 2017).

## 8. Final decision

**Selected:** OPSD/CoSSMic `DE_KN_residential4` (PV + demand) + Ember/ENTSO-E day-ahead prices + SMARD generation mix with UBA factors (carbon intensity) + Tesla Powerwall 2 datasheet (battery) + German 2017 regulatory tariff components. This is the strongest combination that is (a) real-world measured, (b) co-located in one power system and period, (c) obtainable and verifiable, and (d) within the solar-only scope.

### Sources
* Open Power System Data (2020). Data Package Household Data, version 2020-04-15. https://data.open-power-system-data.org/household_data/2020-04-15/ (CC-BY-4.0). Processing: https://github.com/isc-konstanz/household_data
* Wiese, F. et al. (2019). Open Power System Data – Frictionless data for electricity system modelling. Applied Energy 236. arXiv:1812.10405
* Ember. European Wholesale Electricity Price Data (hourly). https://ember-energy.org/data/european-wholesale-electricity-price-data
* Bundesnetzagentur | SMARD.de. Actual generation (Realisierte Erzeugung). https://www.smard.de
* Umweltbundesamt (2019). Climate Change 10/2019: Entwicklung der spezifischen Kohlendioxid-Emissionen des deutschen Strommix 1990–2018.
* Nweye, K. et al. (2023). The CityLearn Challenge 2022. PMLR 220 (candidate B).
* Tesla Powerwall 2 AC datasheet (DE) and Powerwall Warranty EMEA Rev. 1.16.
* BNetzA/BKartA Monitoringbericht 2017; Konzessionsabgabenverordnung §2; netztransparenz.de levy values 2017.
* Agora Energiewende (2018). Die Energiewende im Stromsektor: Stand der Dinge 2017.
