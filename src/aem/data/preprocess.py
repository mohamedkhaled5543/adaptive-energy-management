"""Build the processed, model-ready hourly dataset from the raw files.

Output (data/processed/):
  aem_hourly_dataset.csv   one row per UTC hour of the study period (2016-2017 local time)
  day_index.csv            one row per local calendar day: validity, reason, split, totals
  build_metadata.json      input checksums, parameters, row counts

Nothing is silently filled:
  * OPSD's own interpolation flags are carried through;
  * negative derived load (physically impossible) is set to NaN and its day is invalid;
  * the only synthetic values are 2 SMARD hours at the autumn DST changes (flagged).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from aem.config import PROJECT_ROOT, load_system_config
from aem.data.carbon import FOSSIL, carbon_intensity_g_per_kwh
from aem.data.loaders import EMBER_FILE, OPSD_FILE, SMARD_FILE, load_ember_prices, load_household, \
    load_smard_generation

PROCESSED = PROJECT_ROOT / "data" / "processed"
TZ = "Europe/Berlin"
STUDY_START_LOCAL = "2016-01-01"
STUDY_END_LOCAL = "2018-01-01"   # exclusive
LOAD_ROUNDING_TOL_KWH = 0.003    # 3 meters x 0.001 kWh reading resolution
MAX_INTERPOLATED_RUN_H = 3


@dataclass(frozen=True)
class BuildResult:
    hourly: pd.DataFrame
    days: pd.DataFrame
    metadata: dict


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


COPY_MAX_LAG_DAYS = 28
COPY_TOL_KWH = 0.003
COPY_MIN_DAY_ENERGY_KWH = 0.5


def detect_copied_days(df: pd.DataFrame, column: str) -> dict[str, str]:
    """Days whose hourly profile repeats an earlier day (OPSD 'filled with data of prior days').

    OPSD documents that gaps are 'interpolated linearly, or filled with data of prior days';
    the latter is not always marked in its ``interpolated`` column. A day is a copy if every
    hourly value equals the same hour of one of the previous 28 days within 0.003 kWh
    (3 x meter resolution) and the day carries non-trivial energy. Returns {day: source_day}.
    """
    by_day = {d: g[column].to_numpy() for d, g in df.groupby("local_date", sort=True)}
    days = list(by_day)
    out: dict[str, str] = {}
    for i, d in enumerate(days):
        a = by_day[d]
        if np.isnan(a).any() or a.sum() < COPY_MIN_DAY_ENERGY_KWH:
            continue
        for j in range(i - 1, max(i - COPY_MAX_LAG_DAYS, 0) - 1, -1):
            b = by_day[days[j]]
            if len(b) == len(a) and not np.isnan(b).any() and np.max(np.abs(a - b)) < COPY_TOL_KWH:
                out[d] = days[j]
                break
    return out


def _max_true_run(flags: np.ndarray) -> int:
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


BLOCK_ANCHOR = pd.Timestamp("2016-01-04")          # first Monday of the study period
BLOCK_PATTERN = ("train", "train", "train", "validation", "test")


def assign_split_chronological(local_date: pd.Timestamp, valid: bool) -> str:
    """Year-ahead protocol: train = 2016, validation = 2017 days 1-7 of each month, test = rest of 2017."""
    if not valid:
        return "excluded"
    if local_date.year == 2016:
        return "train"
    return "validation" if local_date.day <= 7 else "test"


def assign_split_blocks(local_date: pd.Timestamp, valid: bool) -> str:
    """Default protocol: consecutive Monday-Sunday weeks cycle train,train,train,validation,test.

    Every split covers all seasons of both years; whole-week blocks limit leakage through
    day-to-day autocorrelation. 2016-01-01..03 (before the first Monday) go to train.
    """
    if not valid:
        return "excluded"
    block = (local_date - BLOCK_ANCHOR).days // 7
    return "train" if block < 0 else BLOCK_PATTERN[block % len(BLOCK_PATTERN)]


def build(system_config_path: Path | None = None, household: str = "DE_KN_residential4") -> BuildResult:
    cfg = load_system_config(system_config_path) if system_config_path else load_system_config()
    start = pd.Timestamp(STUDY_START_LOCAL, tz=TZ).tz_convert("UTC")
    end = pd.Timestamp(STUDY_END_LOCAL, tz=TZ).tz_convert("UTC")
    index = pd.date_range(start, end, freq="1h", inclusive="left", name="timestamp_utc")

    hh = load_household(household=household).reindex(index)
    prices = load_ember_prices().reindex(index)
    gen, ci_filled = load_smard_generation()
    gen, ci_filled = gen.reindex(index), ci_filled.reindex(index)

    ci = carbon_intensity_g_per_kwh(gen, cfg.emissions.emission_factors_g_per_kwh,
                                    cfg.emissions.other_conventional_method)

    df = pd.DataFrame(index=index)
    local = index.tz_convert(TZ)
    df["timestamp_local"] = local.strftime("%Y-%m-%dT%H:%M:%S%z")
    df["local_date"] = local.strftime("%Y-%m-%d")
    df["hour_local"] = local.hour
    df["pv_kwh"] = hh["pv_kwh"]
    df["grid_import_measured_kwh"] = hh["grid_import_kwh"]
    df["grid_export_measured_kwh"] = hh["grid_export_kwh"]
    load_raw = hh["pv_kwh"] + hh["grid_import_kwh"] - hh["grid_export_kwh"]
    df["load_kwh_raw"] = load_raw
    small_neg = (load_raw < 0) & (load_raw >= -LOAD_ROUNDING_TOL_KWH)
    neg = load_raw < -LOAD_ROUNDING_TOL_KWH
    load = load_raw.where(~small_neg, 0.0).where(~neg, np.nan)
    df["load_kwh"] = load
    df["spot_price_eur_per_mwh"] = prices
    df["carbon_intensity_kg_per_kwh"] = ci / 1000.0
    df["fossil_share"] = gen[list(FOSSIL)].sum(axis=1) / gen.sum(axis=1)
    df["grid_total_generation_mwh"] = gen.sum(axis=1)
    df["pv_interpolated"] = hh["pv_interpolated"].fillna(True).astype(bool)
    df["meter_interpolated"] = (hh["grid_import_interpolated"] | hh["grid_export_interpolated"]).fillna(True).astype(bool)
    df["load_negative_raw"] = neg.fillna(False).astype(bool)
    df["load_rounded_to_zero"] = small_neg.fillna(False).astype(bool)
    df["ci_filled"] = ci_filled.fillna(True).astype(bool)

    # ---- copied (gap-filled) days ------------------------------------------------------
    copies: dict[str, list[str]] = {}
    for col in ("pv_kwh", "grid_import_measured_kwh", "grid_export_measured_kwh"):
        for d, src in detect_copied_days(df, col).items():
            copies.setdefault(d, []).append(f"{col.replace('_kwh', '')}={src}")
    df["day_copied_from_prior"] = df["local_date"].isin(copies)

    # ---- day validity -------------------------------------------------------------
    rows = []
    for date, g in df.groupby("local_date", sort=True):
        reasons = []
        day_start = pd.Timestamp(date, tz=TZ)
        n_expected = int((day_start + pd.DateOffset(days=1) - day_start) / pd.Timedelta(hours=1))  # 23/24/25
        if len(g) != n_expected:
            reasons.append("incomplete_hours")
        core = g[["pv_kwh", "load_kwh", "spot_price_eur_per_mwh", "carbon_intensity_kg_per_kwh"]]
        if core.isna().any().any():
            reasons.append("missing_or_negative_load" if g["load_negative_raw"].any() else "missing_values")
        run = _max_true_run((g["pv_interpolated"] | g["meter_interpolated"]).to_numpy())
        if run > MAX_INTERPOLATED_RUN_H:
            reasons.append(f"interpolated_gap_{run}h")
        if date in copies:
            reasons.append("copied_from_prior_day")
        valid = not reasons
        ts = pd.Timestamp(date)
        rows.append({
            "local_date": date, "n_hours": len(g), "valid": valid, "reason": ";".join(reasons),
            "split": assign_split_blocks(ts, valid), "split_chronological": assign_split_chronological(ts, valid),
            "max_interpolated_run_h": run,
            "interpolated_hours": int((g["pv_interpolated"] | g["meter_interpolated"]).sum()),
            "copy_detail": ";".join(copies.get(date, [])),
            "pv_kwh": float(g["pv_kwh"].sum()), "load_kwh": float(g["load_kwh"].sum()),
            "mean_spot_eur_per_mwh": float(g["spot_price_eur_per_mwh"].mean()),
            "mean_ci_kg_per_kwh": float(g["carbon_intensity_kg_per_kwh"].mean()),
        })
    days = pd.DataFrame(rows)
    di = days.set_index("local_date")
    df["split"] = df["local_date"].map(di["split"])
    df["split_chronological"] = df["local_date"].map(di["split_chronological"])
    df["day_valid"] = df["split"] != "excluded"

    metadata = {
        "study_period_local": [STUDY_START_LOCAL, STUDY_END_LOCAL],
        "household": f"{household} (OPSD household_data 2020-04-15)",
        "rows": int(len(df)),
        "days_total": int(len(days)),
        "days_valid": int(days["valid"].sum()),
        "split_counts": days["split"].value_counts().to_dict(),
        "split_chronological_counts": days["split_chronological"].value_counts().to_dict(),
        "max_interpolated_run_h": MAX_INTERPOLATED_RUN_H,
        "load_rounding_tolerance_kwh": LOAD_ROUNDING_TOL_KWH,
        "emission_factors_g_per_kwh": cfg.emissions.emission_factors_g_per_kwh,
        "other_conventional_method": cfg.emissions.other_conventional_method,
        # POSIX-style relative paths so the metadata is identical on Windows and Linux (audit fix)
        "inputs_sha256": {p.relative_to(PROJECT_ROOT).as_posix(): _sha256(p) for p in (OPSD_FILE, EMBER_FILE, SMARD_FILE)},
    }
    return BuildResult(df, days, metadata)


def write(result: BuildResult, out_dir: Path = PROCESSED) -> None:
    """Write outputs with LF line endings on every OS (pandas/pathlib default to os.linesep,
    i.e. CRLF on Windows, which would change the files' bytes and their Git blobs)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hourly = result.hourly.copy()
    hourly.index = hourly.index.strftime("%Y-%m-%dT%H:%M:%SZ")
    hourly.to_csv(out_dir / "aem_hourly_dataset.csv", float_format="%.6f", lineterminator="\n")
    result.days.to_csv(out_dir / "day_index.csv", index=False, float_format="%.4f", lineterminator="\n")
    (out_dir / "build_metadata.json").write_text(json.dumps(result.metadata, indent=2), newline="\n")
