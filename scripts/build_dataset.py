"""Build data/processed/* from data/raw/*.  Usage:  python scripts/build_dataset.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aem.data.preprocess import build, write  # noqa: E402


def main() -> int:
    res = build()
    write(res)
    m = res.metadata
    print(f"hourly rows: {m['rows']}  days: {m['days_total']}  valid days: {m['days_valid']}")
    print("split counts:", m["split_counts"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
