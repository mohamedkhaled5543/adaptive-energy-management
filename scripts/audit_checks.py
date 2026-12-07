"""Reproducible evidence for the Person 1 final independent audit.

Writes reports/person1/audit_evidence.json. Usage:  python scripts/audit_checks.py
Every number quoted in reports/person1/final_independent_audit.md comes from this script.
"""
from __future__ import annotations

import hashlib
import re
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aem import load_scenario  # noqa: E402
from aem.config import load_system_config  # noqa: E402
from aem.data.preprocess import COPY_MAX_LAG_DAYS, build  # noqa: E402
from aem.data.tariff import import_price_eur_per_kwh  # noqa: E402
from aem.dataset import load_day_index, load_hourly  # noqa: E402
from aem.reference_dispatch import self_consumption_policy  # noqa: E402

OUT = ROOT / "reports" / "person1" / "audit_evidence.json"


def degradation(cfg) -> dict:
    b = cfg.battery
    from dataclasses import replace
    alt = replace(b, degradation_cost_method="capacity_loss_value")
    val = json.loads((ROOT / "reports/person1/validation_metrics.json").read_text())
    kpi = val["physics"]["kpi_all_valid_days"]["self_consumption_rule"]
    dis = kpi["battery_discharge_kwh"]
    saving = (val["physics"]["kpi_all_valid_days"]["idle"]["net_cost_eur"] - kpi["net_cost_eur"])
    return {
        "fade_kwh_per_kwh_discharged": b.fade_kwh_per_kwh_throughput,
        "cost_eur_per_kwh_replacement_over_lifetime_throughput": b.degradation_cost_eur_per_kwh_throughput,
        "cost_eur_per_kwh_capacity_loss_value": alt.degradation_cost_eur_per_kwh_throughput,
        "equivalent_full_cycles_to_eol": b.warranty_throughput_kwh / b.usable_capacity_kwh,
        "validation_discharge_kwh": dis,
        "expected_capacity_after_kwh": b.usable_capacity_kwh - dis * b.fade_kwh_per_kwh_throughput,
        "reported_capacity_after_kwh": kpi["capacity_after_all_valid_days_kwh"],
        "monetised_eur_replacement_method": dis * b.degradation_cost_eur_per_kwh_throughput,
        "monetised_eur_capacity_value_method": dis * alt.degradation_cost_eur_per_kwh_throughput,
        "reported_monetised_eur": kpi["monetised_degradation_eur"],
        "energy_cost_saving_vs_idle_eur": round(saving, 2),
        "self_consumption_spread_eur_per_kwh_2017_mean": None,  # filled below
        "cycles_per_year_self_consumption": kpi["equivalent_full_cycles_per_day"] * 365,
        "throughput_10y_kwh": kpi["equivalent_full_cycles_per_day"] * 365 * 10 * b.usable_capacity_kwh,
    }


def netting(h: pd.DataFrame, cfg) -> dict:
    v = h[h["day_valid"]]
    hidden = np.minimum(v["grid_import_measured_kwh"], v["grid_export_measured_kwh"])
    p_imp = import_price_eur_per_kwh(v["spot_price_eur_per_mwh"], cfg.tariff)
    fit = cfg.tariff.feed_in_tariff_eur_per_kwh
    return {
        "hours_valid": int(len(v)),
        "hours_with_import_and_export": int((hidden > 0).sum()),
        "hidden_gross_import_kwh": round(float(hidden.sum()), 1),
        "metered_import_kwh": round(float(v["grid_import_measured_kwh"].sum()), 1),
        "hidden_share_of_import": round(float(hidden.sum() / v["grid_import_measured_kwh"].sum()), 4),
        "bill_effect_if_unnetted_eur": round(float((hidden * (p_imp - fit)).sum()), 2),
        "hidden_emissions_kg": round(float((hidden * v["carbon_intensity_kg_per_kwh"]).sum()), 1),
    }


def seasonal(di: pd.DataFrame) -> dict:
    di = di.copy()
    di["month"] = pd.to_datetime(di["local_date"]).dt.month
    tab = di.pivot_table(index="month", columns="split", values="local_date", aggfunc="count", fill_value=0)
    return {"valid_days_per_month_by_split": {int(m): {k: int(v) for k, v in r.items()} for m, r in tab.iterrows()}}


def tariff_2016(cfg, h) -> dict:
    # Levies & taxes (net ct/kWh) per year, source: new-energie.de levy table (EEG, StromSt,
    # KWKG, par.19, Offshore, AbLaV). Network charges 2016 not re-sourced in this audit.
    lev2016 = 6.354 + 2.05 + 0.445 + 0.378 + 0.040 + 0.000
    lev2017 = 6.880 + 2.05 + 0.438 + 0.388 - 0.028 + 0.006
    d_gross_ct = (lev2016 - lev2017) * (1 + cfg.tariff.vat)
    v16 = h[(h["day_valid"]) & (h["local_date"].str.startswith("2016"))]
    p16 = import_price_eur_per_kwh(v16["spot_price_eur_per_mwh"], cfg.tariff)
    return {"levies_net_2016_ct": round(lev2016, 3), "levies_net_2017_ct": round(lev2017, 3),
            "gross_price_overstatement_2016_ct_per_kwh": round(-d_gross_ct, 3),
            "relative_overstatement_vs_mean_2016_import_price": round(float(-d_gross_ct / 100 / p16.mean()), 4)}


def exclusions_and_536(di: pd.DataFrame) -> dict:
    r = di.loc[~di["valid"], "reason"].fillna("")
    only_copy = r.str.fullmatch("copied_from_prior_day")
    return {
        "days_excluded": int((~di["valid"]).sum()),
        "excluded_with_interpolated_gap": int(r.str.contains("interpolated_gap").sum()),
        "excluded_with_copy": int(r.str.contains("copied").sum()),
        "excluded_with_negative_or_missing_load": int(r.str.contains("missing").sum()),
        "excluded_only_because_copied": int(only_copy.sum()),
        "valid_days_without_copy_rule": int(di["valid"].sum() + only_copy.sum()),
    }


def copy_detector_separation(h: pd.DataFrame) -> dict:
    """Minimum (over the previous 28 days) of the max hourly |difference|, per day and series."""
    out = {}
    for col in ("pv_kwh", "grid_import_measured_kwh", "grid_export_measured_kwh"):
        by = {d: g[col].to_numpy() for d, g in h.groupby("local_date")}
        days = list(by)
        mins = []
        for i, d in enumerate(days):
            a = by[d]
            if np.isnan(a).any() or a.sum() < 0.5:
                continue
            best = np.inf
            for j in range(max(i - COPY_MAX_LAG_DAYS, 0), i):
                b = by[days[j]]
                if len(b) == len(a) and not np.isnan(b).any():
                    best = min(best, float(np.max(np.abs(a - b))))
            mins.append(best)
        m = np.array(mins)
        m = m[np.isfinite(m)]
        flagged = m[m < 0.003]
        rest = m[m >= 0.003]
        out[col] = {"flagged": int(len(flagged)), "flagged_max_diff_kwh": float(flagged.max()) if len(flagged) else None,
                    "next_closest_unflagged_kwh": float(rest.min()), "unflagged_p01_kwh": float(np.percentile(rest, 1))}
    return out


def threshold_sensitivity() -> dict:
    import aem.data.preprocess as pp
    res = {}
    orig = pp.MAX_INTERPOLATED_RUN_H
    try:
        for k in (2, 3, 4, 6):
            pp.MAX_INTERPOLATED_RUN_H = k
            r = pp.build()
            res[f"max_run_{k}h"] = int(r.days["valid"].sum())
    finally:
        pp.MAX_INTERPOLATED_RUN_H = orig
    return res


def split_checks(di: pd.DataFrame) -> dict:
    v = di[di["valid"]].set_index("local_date")
    dates = pd.to_datetime(v.index)
    s = v["split"].to_numpy()
    adj = {}
    for target in ("validation", "test"):
        n = 0
        for i, d in enumerate(dates):
            if s[i] != target:
                continue
            for dd in (d - pd.Timedelta(days=1), d + pd.Timedelta(days=1)):
                key = dd.strftime("%Y-%m-%d")
                if key in v.index and v.loc[key, "split"] == "train":
                    n += 1
                    break
        adj[target] = n
    return {"days_with_train_neighbour": adj,
            "chronological_train_max_date": str(di.loc[di["split_chronological"] == "train", "local_date"].max()),
            "chronological_eval_min_date": str(di.loc[di["split_chronological"].isin(["validation", "test"]), "local_date"].min())}


def determinism() -> dict:
    a, b = build(), build()
    ha = hashlib.sha256(a.hourly.to_csv(lineterminator="\n").encode()).hexdigest()
    hb = hashlib.sha256(b.hourly.to_csv(lineterminator="\n").encode()).hexdigest()
    shipped = hashlib.sha256((ROOT / "data/processed/aem_hourly_dataset.csv").read_bytes()).hexdigest()
    return {"two_builds_identical": ha == hb, "processed_csv_sha256": shipped}


def gap_reset_sensitivity() -> dict:
    """Self-consumption rule over all valid days; SOC carried inside consecutive runs; three
    choices at the start of each run (after excluded gaps)."""
    di = load_day_index()
    days = sorted(di.loc[di["valid"], "local_date"])
    sim = load_scenario("base_train").make_simulator()
    res = {}
    for label in ("reset_soc_0", "reset_soc_0.5", "carry_across_gap"):
        prev, soc, cost, imp, n_reset = None, 0.0, 0.0, 0.0, 0
        for d in days:
            consecutive = prev is not None and (pd.Timestamp(d) - pd.Timestamp(prev)).days == 1
            if not consecutive:
                n_reset += 1
                if label == "reset_soc_0":
                    soc = 0.0
                elif label == "reset_soc_0.5":
                    soc = 0.5
            h = sim.run(self_consumption_policy, local_date=d, initial_soc=soc)
            soc, prev = float(h["soc_after"].iloc[-1]), d
            cost += h["net_energy_cost_eur"].sum()
            imp += h["grid_import_kwh"].sum()
        res[label] = {"net_cost_eur": round(cost, 2), "import_kwh": round(imp, 1), "run_starts": n_reset}
    return res


def wind_scope() -> dict:
    hits = []
    for p in list((ROOT / "src").rglob("*.py")) + list((ROOT / "configs").rglob("*.yaml")):
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\bwind(?!ow)", line, re.IGNORECASE):
                hits.append(f"{p.relative_to(ROOT).as_posix()}:{i}")
    cols = [c for c in load_hourly().columns if "wind" in c.lower()]
    return {"source_lines_mentioning_wind": hits, "processed_columns_with_wind": cols}


def main() -> int:
    cfg = load_system_config()
    h = load_hourly()
    di = load_day_index()
    ev = {
        "degradation": degradation(cfg),
        "netting": netting(h, cfg),
        "seasonal_coverage": seasonal(di),
        "tariff_2016": tariff_2016(cfg, h),
        "exclusions": exclusions_and_536(di),
        "copy_detector_separation": copy_detector_separation(h),
        "interpolation_threshold_sensitivity_valid_days": threshold_sensitivity(),
        "split": split_checks(di),
        "determinism": determinism(),
        "gap_reset_sensitivity": gap_reset_sensitivity(),
        "wind_scope": wind_scope(),
    }
    v = h[h["day_valid"] & h["local_date"].str.startswith("2017")]
    ev["degradation"]["self_consumption_spread_eur_per_kwh_2017_mean"] = round(
        float(import_price_eur_per_kwh(v["spot_price_eur_per_mwh"], cfg.tariff).mean() - cfg.tariff.feed_in_tariff_eur_per_kwh), 4)
    OUT.write_text(json.dumps(ev, indent=2, default=float), newline="\n")
    print(json.dumps(ev, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
