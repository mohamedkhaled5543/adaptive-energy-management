"""Extract the study-period rows of the SMARD generation export, unmodified.

The acquired file ``smard_actual_generation_DE_15min.csv.zst`` (Bundesnetzagentur SMARD
export, 15-minute "Actual generation", Germany, 2015-01 .. 2026-01) is ~51 MB once
decompressed. This script decompresses it and keeps the header plus every row whose
``Start date`` falls in [2015-12-01, 2018-03-01) local time. Rows are copied verbatim
(no value is changed), so the subset is a byte-exact selection of original lines.

Decompression backends, tried in order:
  1. python ``zstandard`` package   (pip install zstandard)
  2. Node.js >= 22 built-in ``zlib.zstdDecompressSync``

Usage:
    python scripts/extract_smard_subset.py
"""
from __future__ import annotations

import datetime as dt
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/raw/smard_generation/smard_actual_generation_DE_15min.csv.zst"
DST = ROOT / "data/raw/smard_generation/smard_actual_generation_DE_15min_2015-12_to_2018-02.csv"
START = dt.datetime(2015, 12, 1)
END = dt.datetime(2018, 3, 1)


def _decompress(path: Path) -> bytes:
    try:
        import zstandard  # type: ignore

        return zstandard.ZstdDecompressor().decompress(path.read_bytes(), max_output_size=1 << 30)
    except ImportError:
        pass
    node = shutil.which("node")
    if node:
        js = (
            "const z=require('zlib'),fs=require('fs');"
            "process.stdout.write(z.zstdDecompressSync(fs.readFileSync(process.argv[1])));"
        )
        out = subprocess.run([node, "-e", js, str(path)], check=True, capture_output=True)
        return out.stdout
    raise RuntimeError("No zstd backend: install `zstandard` (pip) or Node.js >= 22.")


def main() -> int:
    text = _decompress(SRC).decode("utf-8")
    lines = text.splitlines(keepends=True)
    header, rows = lines[0], lines[1:]
    kept = [header]
    for line in rows:
        start = dt.datetime.strptime(line.split(";", 1)[0], "%b %d, %Y %I:%M %p")
        if START <= start < END:
            kept.append(line)
    DST.write_text("".join(kept), encoding="utf-8", newline="")  # verbatim: no newline translation
    print(f"wrote {DST.relative_to(ROOT)}: {len(kept) - 1} data rows (of {len(rows)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
