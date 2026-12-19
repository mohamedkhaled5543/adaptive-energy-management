"""Run the Phase 3 final integration pipeline.

Usage (from the repository root):
    python scripts/phase3/run_final.py                 # full 12-scenario run
    python scripts/phase3/run_final.py --quick         # base + outage only
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from aem.phase3.final_pipeline import run_final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/phase3")
    parser.add_argument("--quick", action="store_true",
                        help="Evaluate baselines on base + outage scenarios only")
    args = parser.parse_args()
    run_final(args.output, quick=args.quick)


if __name__ == "__main__":
    main()
