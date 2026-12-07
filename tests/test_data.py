"""Data integrity, provenance and alignment tests."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aem.config import PROJECT_ROOT, load_system_config
from aem.data.carbon import carbon_intensity_g_per_kwh
from aem.data.tariff import import_price_eur_per_kwh
from aem.dataset import load_day_index, load_hourly
from aem.validation.solar_geometry import solar_elevation_deg

RAW = PROJECT_ROOT / "data" / "raw"


def test_raw_checksums_match():
    for line in (RAW / "SHA256SUMS").read_text().splitlines():
        digest, rel = line.split()
        h = hashlib.sha256((RAW / rel).read_bytes()).hexdigest()
        assert h == digest, rel


def test_processed_covers_two_full_local_years(processed_ready):
    h = load_hourly()
    assert len(h) == 17544  # 366*24 + 365*24
    assert h.index.is_monotonic_increasing and not h.index.has_duplicates
    assert (h.index[1:] - h.index[:-1] == pd.Timedelta(hours=1)).all()
    assert h["local_date"].iloc[0] == "2016-01-01" and h["local_date"].iloc[-1] == "2017-12-31"


def test_valid_hours_complete_and_physical(processed_ready):
    h = load_hourly()
    v = h[h["day_valid"]]
    cols = ["pv_kwh", "load_kwh", "spot_price_eur_per_mwh", "carbon_intensity_kg_per_kwh"]
    assert not v[cols].isna().any().any()
    assert (v["pv_kwh"] >= 0).all() and (v["load_kwh"] >= 0).all()
    assert (v["pv_kwh"] < 12).all() and (v["load_kwh"] < 15).all()          # household scale
    assert v["carbon_intensity_kg_per_kwh"].between(0.05, 1.2).all()


def test_pv_aligned_with_sun(processed_ready):
    """No PV energy in hours that are fully dark at Konstanz (UTC alignment check)."""
    h = load_hourly()
    cfg = load_system_config()
    lat, lon = cfg.site["latitude_deg"], cfg.site["longitude_deg"]
    elev = np.max([solar_elevation_deg(h.index + pd.Timedelta(minutes=m), lat, lon) for m in range(0, 61, 5)], axis=0)
    dark_energy = h.loc[elev < -0.5, "pv_kwh"].sum()
    assert dark_energy / h["pv_kwh"].sum() < 1e-4


def test_splits_disjoint_and_seasonal(processed_ready):
    di = load_day_index()
    for col in ["split", "split_chronological"]:
        sets = {s: set(di.loc[di[col] == s, "local_date"]) for s in ["train", "validation", "test"]}
        assert not (sets["train"] & sets["test"]) and not (sets["train"] & sets["validation"])
        assert not (sets["validation"] & sets["test"])
        assert set(di.loc[~di["valid"], col]) == {"excluded"}
    for s in ("train", "validation", "test"):
        months = pd.to_datetime(di.loc[di["split"] == s, "local_date"]).dt.month.unique()
        assert len(months) >= 11, (s, sorted(months))  # every season represented


def test_carbon_intensity_formula():
    gen = pd.DataFrame({"lignite": [10.0], "hard_coal": [10.0], "fossil_gas": [10.0], "other_conventional": [10.0],
                        "solar": [60.0]})
    f = {"lignite": 1000, "hard_coal": 800, "fossil_gas": 400}
    prop = carbon_intensity_g_per_kwh(gen, f, "proportional").iloc[0]
    assert np.isclose(prop, (10000 + 8000 + 4000) / 90)
    num = carbon_intensity_g_per_kwh(gen, f, 500).iloc[0]
    assert np.isclose(num, (10000 + 8000 + 4000 + 5000) / 100)


def test_tariff_reproduces_regulator_average():
    """Dynamic tariff at the 2017 mean spot price equals the BNetzA 2017 average (29.86 ct/kWh)."""
    t = load_system_config().tariff
    p = import_price_eur_per_kwh(np.array([34.19]), t)[0]
    assert abs(p - 0.2986) < 5e-4


def test_no_copied_days_in_valid_set(processed_ready):
    """Days that OPSD gap-filled by copying an earlier day must never be simulated."""
    from aem.data.preprocess import detect_copied_days
    h = load_hourly()
    valid = h[h["day_valid"]]
    for col in ("pv_kwh", "grid_import_measured_kwh", "grid_export_measured_kwh"):
        copied = detect_copied_days(h, col)
        assert not (set(copied) & set(valid["local_date"])), col


def test_build_metadata_records_inputs(processed_ready):
    m = json.loads((PROJECT_ROOT / "data/processed/build_metadata.json").read_text())
    for rel, digest in m["inputs_sha256"].items():
        assert "\\" not in rel, "metadata paths must be POSIX-style (portable across OSes)"
        assert hashlib.sha256((PROJECT_ROOT / rel).read_bytes()).hexdigest() == digest


def test_dataset_writer_emits_lf_even_where_os_linesep_is_crlf(tmp_path, monkeypatch):
    """Regression (Windows): outputs must be byte-identical on every OS.

    pandas.DataFrame.to_csv defaults to os.linesep; on Windows that is CRLF, which made
    the staged CSV differ from the committed LF file on every line.
    """
    import os
    from aem.data.preprocess import BuildResult, write
    monkeypatch.setattr(os, "linesep", "\r\n")
    idx = pd.date_range("2017-01-01", periods=3, freq="1h", tz="UTC", name="timestamp_utc")
    hourly = pd.DataFrame({"pv_kwh": [0.0, 1.5, 2.25], "split": ["train"] * 3}, index=idx)
    days = pd.DataFrame({"local_date": ["2017-01-01"], "valid": [True]})
    write(BuildResult(hourly, days, {"rows": 3}), tmp_path)
    for name in ("aem_hourly_dataset.csv", "day_index.csv", "build_metadata.json"):
        data = (tmp_path / name).read_bytes()
        assert b"\r" not in data, name
        if name.endswith(".csv"):
            assert data.endswith(b"\n"), name
