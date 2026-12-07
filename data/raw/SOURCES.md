# Raw data provenance

Files in this folder are exactly as acquired (or, for `*.csv` next to a `*.zst`, the unmodified decompressed content / a row subset copied verbatim). Checksums: `SHA256SUMS`. Re-acquire: `bash scripts/acquire_data.sh`.

| File | Publisher | Original location | Acquired from (pinned) | Licence |
|---|---|---|---|---|
| `opsd_household_data/household_data_60min_singleindex.csv` | Open Power System Data / ISC Konstanz (CoSSMic) | https://data.open-power-system-data.org/household_data/2020-04-15/ | github.com/Menuka-Jeewantha/Solar_Forecast @ 6d42bee16b9b71133be09cbedcbf9e2ed276040d | CC-BY-4.0 |
| `ember_wholesale_prices/Germany.csv.zst` (+ decompressed `Germany.csv`) | Ember (from ENTSO-E Transparency Platform) | https://ember-energy.org/data/european-wholesale-electricity-price-data | github.com/PythonCharmers/EnergyData @ c7bc73918e850b6d466068f7c701b1e688ea046e (`data_raw/hourly_prices/Germany.csv.zst`) | CC-BY-4.0 |
| `smard_generation/smard_actual_generation_DE_15min.csv.zst` | Bundesnetzagentur, SMARD.de | https://www.smard.de/en/downloadcenter/download-market-data | same commit (`data_raw/smard_actual_generation_DE_15min.csv.zst`) | CC-BY-4.0 (SMARD terms) |
| `smard_generation/smard_actual_generation_DE_15min_2015-12_to_2018-02.csv` | derived: verbatim row subset of the file above | `scripts/extract_smard_subset.py` | – | as above |

Acquisition date: 2026-12-07. Verification against the original publishers: `reports/person1/dataset_selection_report.md`, Section 5. Level reached: full-file checksum against the pinned mirror; against the publishers only sample-row (OPSD) and aggregate-statistic (all three) matching — no publisher checksum was available.

Attribution: "Open Power System Data. 2020. Data Package Household Data. Version 2020-04-15. https://data.open-power-system-data.org/household_data/2020-04-15/ (Primary data from various sources, for a complete list see URL)."; "Ember – European Wholesale Electricity Price Data"; "Bundesnetzagentur | SMARD.de".
