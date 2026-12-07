#!/usr/bin/env bash
# Re-acquire every raw data file used by the project and verify checksums.
#
# Why GitHub mirrors? The original hosts (data.open-power-system-data.org, smard.de,
# ember-energy.org) were not reachable from the project's build environment, while
# github.com was. Each mirror is pinned to an exact commit, and each file was checked
# against its original publisher (see reports/person1/dataset_selection_report.md):
#   * OPSD household data: sample-row prefixes matched against the original host (via a
#     text-extraction tool, so not a byte-level comparison);
#   * Ember prices: annual means / negative-hour counts match published market figures;
#   * SMARD generation: annual totals compared with official statistics.
# If you have direct access to the original hosts, you can download the originals
# instead (URLs below) and the pipeline will work unchanged.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

clone_at() {  # repo commit dest
  git clone -q --filter=blob:none --no-checkout "https://github.com/$1" "$TMP/$3"
  git -C "$TMP/$3" checkout -q "$2"
}

# 1) OPSD Household Data, version 2020-04-15 (CoSSMic, Konstanz), 60-min single-index CSV.
#    Original: https://data.open-power-system-data.org/household_data/2020-04-15/household_data_60min_singleindex.csv
clone_at Menuka-Jeewantha/Solar_Forecast 6d42bee16b9b71133be09cbedcbf9e2ed276040d opsd
cp "$TMP/opsd/household_data_60min_singleindex.csv" "$ROOT/data/raw/opsd_household_data/"

# 2) Ember European Wholesale Electricity Price Data, hourly, Germany (source: ENTSO-E).
#    Original: https://ember-energy.org/data/european-wholesale-electricity-price-data
# 3) SMARD (Bundesnetzagentur) Actual generation, Germany, 15-min, English export.
#    Original: https://www.smard.de/en/downloadcenter/download-market-data
clone_at PythonCharmers/EnergyData c7bc73918e850b6d466068f7c701b1e688ea046e pc
cp "$TMP/pc/data_raw/hourly_prices/Germany.csv.zst" "$ROOT/data/raw/ember_wholesale_prices/"
cp "$TMP/pc/data_raw/smard_actual_generation_DE_15min.csv.zst" "$ROOT/data/raw/smard_generation/"

# Decompressed working copies (unmodified content).
python3 - "$ROOT" <<'EOF'
import sys, pathlib, subprocess, shutil
root = pathlib.Path(sys.argv[1])
src = root / "data/raw/ember_wholesale_prices/Germany.csv.zst"
dst = root / "data/raw/ember_wholesale_prices/Germany.csv"
try:
    import zstandard
    dst.write_bytes(zstandard.ZstdDecompressor().decompress(src.read_bytes(), max_output_size=1 << 30))
except ImportError:
    js = "const z=require('zlib'),fs=require('fs');process.stdout.write(z.zstdDecompressSync(fs.readFileSync(process.argv[1])))"
    dst.write_bytes(subprocess.run([shutil.which("node"), "-e", js, str(src)], check=True, capture_output=True).stdout)
EOF
python3 "$ROOT/scripts/extract_smard_subset.py"

cd "$ROOT/data/raw" && sha256sum -c SHA256SUMS
echo "All raw files acquired and verified."
