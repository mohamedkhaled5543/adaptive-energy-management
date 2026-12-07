# Data Dictionary (Person 1)

Legend for **Origin**: M = measured, C = calculated from measured data, A = assumption/regulatory parameter, F = flag.

## 1. `data/processed/aem_hourly_dataset.csv` — 17,544 rows (one per hour, 2016-01-01 00:00 to 2017-12-31 23:00 Europe/Berlin)

| Column | Type | Unit | Origin | Description |
|---|---|---|---|---|
| `timestamp_utc` (index) | ISO-8601 string `YYYY-MM-DDTHH:MM:SSZ` | – | – | **Start** of the hourly interval, UTC. Every energy value covers [t, t+1 h). |
| `timestamp_local` | ISO-8601 with offset | – | C | Same instant in Europe/Berlin (CET/CEST). |
| `local_date` | `YYYY-MM-DD` | – | C | Local calendar day the hour belongs to (days have 23/24/25 h). |
| `hour_local` | int 0–23 | h | C | Local clock hour. |
| `pv_kwh` | float ≥ 0 | kWh | M (diff of cumulative meter) | AC PV generation of CoSSMic `DE_KN_residential4` during the hour. |
| `grid_import_measured_kwh` | float ≥ 0 | kWh | M | Energy imported from the grid (gross, meter). |
| `grid_export_measured_kwh` | float ≥ 0 | kWh | M | Energy exported to the grid (gross, meter). |
| `load_kwh_raw` | float | kWh | C | `pv + import − export` before any cleaning (can be negative where meters are inconsistent). |
| `load_kwh` | float ≥ 0 or NaN | kWh | C | Household demand. Values in [−0.003, 0) set to 0 (meter rounding); values < −0.003 set to NaN (day becomes invalid). |
| `spot_price_eur_per_mwh` | float | €/MWh | M | Day-ahead price, bidding zone DE-AT-LU (Ember/ENTSO-E). Can be negative. |
| `carbon_intensity_kg_per_kwh` | float > 0 | kg CO2/kWh | C | Direct CO2 intensity of German net public generation (SMARD mix × UBA factors). |
| `fossil_share` | float 0–1 | – | C | (lignite + hard coal + gas) / total SMARD generation. |
| `grid_total_generation_mwh` | float | MWh | M | Total SMARD net public generation in the hour (all 12 categories). |
| `pv_interpolated` | bool | – | F | OPSD marked one of the two PV readings bounding the interval as interpolated. |
| `meter_interpolated` | bool | – | F | Same for grid import or grid export. |
| `load_negative_raw` | bool | – | F | `load_kwh_raw < −0.003` (physically impossible → NaN). |
| `load_rounded_to_zero` | bool | – | F | `−0.003 ≤ load_kwh_raw < 0`, set to 0. |
| `ci_filled` | bool | – | F | SMARD hour reconstructed by interpolation (autumn DST hour; 2 hours in total). |
| `day_copied_from_prior` | bool | – | F | The local day's PV or meter profile is a copy of an earlier day (OPSD gap fill). |
| `split` | str | – | F | `train` / `validation` / `test` / `excluded` — default seasonal weekly blocks. |
| `split_chronological` | str | – | F | Alternative split: train 2016, validation 2017 days 1–7 of each month, test rest of 2017. |
| `day_valid` | bool | – | F | Day passes all quality rules. **Only valid days may be simulated.** |

## 2. `data/processed/day_index.csv` — 731 rows (one per local day)

| Column | Unit | Description |
|---|---|---|
| `local_date` | – | Local calendar day. |
| `n_hours` | h | 23, 24 or 25 (DST). |
| `valid` | bool | Passed all rules (see technical assumptions §2). |
| `reason` | str | `;`-separated reasons for exclusion: `interpolated_gap_<n>h`, `copied_from_prior_day`, `missing_or_negative_load`, `missing_values`, `incomplete_hours`. |
| `split`, `split_chronological` | str | As above. |
| `max_interpolated_run_h` | h | Longest run of consecutive interpolated hours. |
| `interpolated_hours` | h | Hours with any interpolation flag. |
| `copy_detail` | str | e.g. `pv=2017-11-22;grid_import_measured=2017-11-11` — source day of each copied series. |
| `pv_kwh`, `load_kwh` | kWh | Daily totals. |
| `mean_spot_eur_per_mwh` | €/MWh | Daily mean price. |
| `mean_ci_kg_per_kwh` | kg/kWh | Daily mean carbon intensity. |

## 3. `data/processed/build_metadata.json`

Study period, household id, row/day counts, split counts, quality thresholds, emission factors, and SHA-256 of the three raw inputs used for the build.

## 4. Raw files (`data/raw/`)

### 4.1 OPSD `household_data_60min_singleindex.csv` (columns used)
| Column | Unit | Meaning |
|---|---|---|
| `utc_timestamp` | `YYYY-MM-DDTHH:MM:SSZ` | start of the 60-min period (UTC) |
| `cet_cest_timestamp` | ISO with offset | same in local time (not used; recomputed) |
| `DE_KN_residential4_pv` | kWh (cumulative) | PV generation meter |
| `DE_KN_residential4_grid_import` | kWh (cumulative) | grid import meter |
| `DE_KN_residential4_grid_export` | kWh (cumulative) | grid export meter |
| `interpolated` | text, `" \| "`-separated | names of columns whose value at this timestamp was interpolated by OPSD |

### 4.2 Ember `Germany.csv`
`Country`, `ISO3 Code`, `Datetime (UTC)` (hour start), `Datetime (Local)`, `Price (EUR/MWhe)`.

### 4.3 SMARD `smard_actual_generation_DE_15min*.csv`
`;`-separated, thousands separator `,`, missing = `-`. `Start date`, `End date` (local wall-clock, format `Mon D, YYYY H:MM AM`), then MWh per quarter-hour for: Biomass, Hydropower, Wind offshore, Wind onshore, Photovoltaics, Other renewable, Nuclear, Lignite, Hard coal, Fossil gas, Hydro pumped storage, Other conventional. (Wind columns are used only inside the national total.)

## 5. Simulator outputs (`StepResult.flows`, all per one-hour step)

| Key | Unit | Meaning |
|---|---|---|
| `pv_generation_kwh` | kWh | PV available before any curtailment (= `pv_kwh × pv.scale`) |
| `pv_available_kwh` | kWh | after voluntary curtailment |
| `pv_used_kwh` | kWh | PV actually delivered to load/battery/grid |
| `pv_curtailed_voluntary_kwh`, `pv_curtailed_forced_kwh`, `pv_curtailed_kwh` | kWh | curtailment by controller / by limits / total |
| `load_kwh`, `load_served_kwh`, `unmet_load_kwh` | kWh | demand, served, not served |
| `battery_power_requested_kw`, `battery_power_applied_kw` | kW | set-point vs. physically applied (+charge, −discharge) |
| `battery_charge_kwh`, `battery_discharge_kwh` | kWh | AC energy into / out of the battery |
| `battery_conversion_loss_kwh`, `battery_self_discharge_kwh` | kWh | losses |
| `soc_before`, `soc_after` | – (0–1) | state of charge relative to current usable capacity |
| `battery_energy_before_kwh`, `battery_energy_after_kwh` | kWh | stored energy |
| `battery_capacity_kwh`, `battery_fade_kwh` | kWh | usable capacity after step; capacity lost in step |
| `battery_cumulative_throughput_kwh`, `battery_equivalent_full_cycles` | kWh, – | episode-cumulative discharge throughput / ÷ nominal capacity |
| `grid_import_kwh`, `grid_export_kwh` | kWh | exchange with the grid (hourly-netted) |
| `grid_available` | 0/1 | 0 during (synthetic) outages |
| `pv_to_load_kwh`, `pv_to_battery_kwh`, `pv_to_grid_kwh`, `battery_to_load_kwh`, `battery_to_grid_kwh`, `grid_to_load_kwh`, `grid_to_battery_kwh` | kWh | flow attribution (PV serves load first) |
| `spot_price_eur_per_mwh`, `import_price_eur_per_kwh`, `export_price_eur_per_kwh` | €/MWh, €/kWh | prices of the hour |
| `import_cost_eur`, `export_revenue_eur`, `net_energy_cost_eur` | € | energy bill components |
| `degradation_cost_eur` | € | monetised capacity fade (replacement value consumed) |
| `carbon_intensity_kg_per_kwh`, `import_emissions_kg`, `export_displaced_emissions_kg` | kg/kWh, kg | emissions accounting |
| `balance_residual_kwh` | kWh | energy-balance check (|x| ≤ 1e-9 enforced) |
