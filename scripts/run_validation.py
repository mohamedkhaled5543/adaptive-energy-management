"""Physical and data validation run (Person 1).

Writes reports/person1/validation_metrics.json and figures in reports/person1/figures/.
Usage:  python scripts/run_validation.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from aem import ControlAction, load_scenario  # noqa: E402
from aem.config import load_system_config  # noqa: E402
from aem.data.carbon import carbon_intensity_g_per_kwh  # noqa: E402
from aem.data.loaders import load_ember_prices, load_smard_generation  # noqa: E402
from aem.dataset import load_day_index, load_hourly  # noqa: E402
from aem.reference_dispatch import idle_policy, self_consumption_policy  # noqa: E402
from aem.validation.solar_geometry import solar_elevation_deg, solar_noon_utc_hours  # noqa: E402

OUT = ROOT / "reports" / "person1"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# reference palette (dataviz skill, light mode)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 10, "axes.titlecolor": INK, "legend.frameon": False,
    "lines.linewidth": 2.0, "figure.dpi": 130, "savefig.bbox": "tight",
})

PUBLISHED = {  # independent published references
    "spot_mean_2016_eur_per_mwh": 28.98,   # BNetzA/BKartA Monitoringbericht 2017 key findings (EPEX base 2016)
    "spot_mean_2017_eur_per_mwh": 34.2,    # Agora Energiewende, Die Energiewende im Stromsektor 2017
    "negative_hours_2017": 146,            # Agora Energiewende 2017
    "uba_co2_strommix_2016_g_per_kwh": 523,  # UBA Climate Change 10/2019, Tab. 1
    "uba_co2_strommix_2017_g_per_kwh": 486,
    "lignite_net_public_2017_twh": 134.0,   # Fraunhofer ISE, Stromerzeugung 2017 (approx.)
    "home_storage_mean_autarky": 0.57,      # RWTH ISEA Speichermonitoring 2018 (mean autarky of monitored systems)
}


def data_validation() -> dict:
    h = load_hourly()
    di = load_day_index()
    cfg = load_system_config()
    m: dict = {}
    # --- prices
    sp = load_ember_prices()
    for y in (2016, 2017):
        s = sp[str(y)]
        m[f"spot_mean_{y}"] = round(float(s.mean()), 2)
        m[f"spot_negative_hours_{y}"] = int((s < 0).sum())
        m[f"spot_hours_{y}"] = int(len(s))
    # --- generation mix / CI
    gen, filled = load_smard_generation()
    gen = gen["2016":"2017"]
    tot = gen.groupby(gen.index.year).sum() / 1e6
    m["smard_annual_twh"] = {int(y): {k: round(float(v), 2) for k, v in r.items()} for y, r in tot.iterrows()}
    f = cfg.emissions.emission_factors_g_per_kwh
    sens = {}
    for label, meth in [("proportional", "proportional"), ("as_gas_374", 374.0), ("as_hard_coal_815", 815.0)]:
        ci = carbon_intensity_g_per_kwh(gen, f, meth)
        g = gen.sum(axis=1)
        sens[label] = {int(y): round(float((ci[str(y)] * g[str(y)]).sum() / g[str(y)].sum()), 1) for y in (2016, 2017)}
    m["ci_generation_weighted_g_per_kwh"] = sens
    m["smard_filled_hours_study"] = int(filled["2016":"2017"].sum())
    # --- household
    for y in ("2016", "2017"):
        hy = h.loc[h["local_date"].str.startswith(y)]
        m[f"household_{y}"] = {
            "pv_kwh": round(float(hy["pv_kwh"].sum()), 1),
            "load_kwh_valid_hours": round(float(hy["load_kwh"].sum()), 1),
            "import_measured_kwh": round(float(hy["grid_import_measured_kwh"].sum()), 1),
            "export_measured_kwh": round(float(hy["grid_export_measured_kwh"].sum()), 1),
            "peak_pv_kwh_per_h": round(float(hy["pv_kwh"].max()), 3),
            "peak_load_kwh_per_h": round(float(hy["load_kwh"].max()), 3),
        }
    # simultaneous import & export inside the same metered hour (sub-hourly netting)
    both = (h["grid_import_measured_kwh"] > 0) & (h["grid_export_measured_kwh"] > 0)
    v = h[h["day_valid"]]
    bothv = (v["grid_import_measured_kwh"] > 0) & (v["grid_export_measured_kwh"] > 0)
    m["hours_with_import_and_export"] = int(both.sum())
    m["intra_hour_netting_share_of_import_valid_days"] = round(float(
        np.minimum(v.loc[bothv, "grid_import_measured_kwh"], v.loc[bothv, "grid_export_measured_kwh"]).sum()
        / v["grid_import_measured_kwh"].sum()), 4)
    # --- quality
    m["days"] = {"total": int(len(di)), "valid": int(di["valid"].sum()),
                 "split": di["split"].value_counts().to_dict(),
                 "split_chronological": di["split_chronological"].value_counts().to_dict(),
                 "exclusion_reasons": di.loc[~di["valid"], "reason"].str.split(";").explode()
                 .str.replace(r"_\d+h$", "", regex=True).value_counts().to_dict()}
    m["hours_flag_pv_interpolated"] = int(h["pv_interpolated"].sum())
    m["hours_flag_meter_interpolated"] = int(h["meter_interpolated"].sum())
    m["hours_load_negative_raw"] = int(h["load_negative_raw"].sum())
    m["hours_load_rounded_to_zero"] = int(h["load_rounded_to_zero"].sum())
    # --- PV vs sun
    lat, lon = cfg.site["latitude_deg"], cfg.site["longitude_deg"]
    elev = np.max([solar_elevation_deg(h.index + pd.Timedelta(minutes=k), lat, lon) for k in range(0, 61, 5)], axis=0)
    m["pv_energy_in_dark_hours_kwh"] = round(float(h.loc[elev < -0.5, "pv_kwh"].sum()), 3)
    m["pv_energy_total_kwh"] = round(float(h["pv_kwh"].sum()), 1)
    alt = h["pv_kwh"].shift(-1)  # alternative labelling [t-1, t)
    m["pv_energy_in_dark_hours_alt_labelling_kwh"] = round(float(alt[elev < -0.5].sum()), 3)
    e = h["pv_kwh"]
    mid = e.index.hour + 0.5
    daykey = e.index.normalize()
    centre = (e * mid).groupby(daykey).sum() / e.groupby(daykey).sum()
    noon = solar_noon_utc_hours(centre.index, lon)
    m["pv_centre_minus_solar_noon_min"] = round(float(np.nanmean(centre.to_numpy() - noon) * 60), 1)
    # cross-source: household PV vs national PV (daily)
    nat = gen["solar"].reindex(h.index)
    hv = h[h["day_valid"]]
    dd = pd.DataFrame({"hh": hv["pv_kwh"], "nat": nat.reindex(hv.index)}).groupby(hv["local_date"]).sum()
    m["corr_daily_household_pv_vs_national_pv"] = round(float(dd.corr().iloc[0, 1]), 3)
    hh_nat = pd.DataFrame({"hh": h["pv_kwh"], "nat": nat})
    m["corr_hourly_household_pv_vs_national_pv"] = round(float(hh_nat.corr().iloc[0, 1]), 3)
    m["published_reference"] = PUBLISHED
    return m, h, elev, dd


def physics_validation() -> dict:
    m: dict = {}
    cfg = load_system_config()
    # 1) idle battery vs measured meters, all valid days
    errs, imp_m, imp_s = [], 0.0, 0.0
    rows = []
    sc_all = load_scenario("base_train")
    sim = sc_all.make_simulator()
    all_days = sorted(load_day_index().query("valid")["local_date"])
    split_of = load_day_index().set_index("local_date")["split"]
    prev_day, soc, cap = None, 0.0, cfg.battery.usable_capacity_kwh
    for d in all_days:
        split = split_of[d]
        if True:
            hi = sim.run(idle_policy, local_date=d)
            meas = sim.data["grid_import_measured_kwh"] - sim.data["grid_export_measured_kwh"]
            errs.append(float(np.max(np.abs((hi["grid_import_kwh"] - hi["grid_export_kwh"]).to_numpy() - meas.to_numpy()))))
            imp_m += float(sim.data["grid_import_measured_kwh"].sum())
            imp_s += float(hi["grid_import_kwh"].sum())
            # SOC and capacity carried over when the previous calendar day was also simulated
            consecutive = prev_day is not None and (pd.Timestamp(d) - pd.Timestamp(prev_day)).days == 1
            if not consecutive:
                soc = 0.0
            hs = sim.run(self_consumption_policy, local_date=d, initial_soc=soc, initial_capacity_kwh=cap)
            soc, cap, prev_day = float(hs["soc_after"].iloc[-1]), sim.battery.state.capacity_kwh, d
            rows.append({"split": split, "date": d, "consecutive_with_previous": consecutive,
                         "sc_end_energy_kwh": float(hs["battery_energy_after_kwh"].iloc[-1]),
                         "sc_start_energy_kwh": float(hs["battery_energy_before_kwh"].iloc[0]),
                         **{f"idle_{k}": float(hi[k].sum()) for k in ("grid_import_kwh", "grid_export_kwh", "net_energy_cost_eur",
                                                                      "import_emissions_kg", "pv_to_load_kwh", "pv_to_battery_kwh",
                                                                      "grid_to_load_kwh", "pv_curtailed_kwh")},
                         **{f"sc_{k}": float(hs[k].sum()) for k in ("grid_import_kwh", "grid_export_kwh", "net_energy_cost_eur",
                                                                    "import_emissions_kg", "battery_discharge_kwh", "battery_conversion_loss_kwh",
                                                                    "degradation_cost_eur", "pv_generation_kwh", "load_kwh", "pv_to_load_kwh",
                                                                    "pv_to_battery_kwh", "battery_to_load_kwh", "grid_to_load_kwh",
                                                                    "pv_curtailed_kwh")},
                         "sc_max_residual": float(hs["balance_residual_kwh"].abs().max()),
                         "sc_soc_min": float(hs["soc_after"].min()), "sc_soc_max": float(hs["soc_after"].max()),
                         "sc_simultaneous": int(((hs["battery_charge_kwh"] > 1e-12) & (hs["battery_discharge_kwh"] > 1e-12)).sum())})
    r = pd.DataFrame(rows)
    m["idle_max_abs_net_exchange_error_kwh"] = round(max(errs), 6)
    m["idle_gross_import_sim_over_measured"] = round(imp_s / imp_m, 4)
    m["self_consumption_max_balance_residual_kwh"] = float(r["sc_max_residual"].max())
    m["self_consumption_soc_range"] = [round(float(r["sc_soc_min"].min()), 6), round(float(r["sc_soc_max"].max()), 6)]
    m["self_consumption_simultaneous_charge_discharge_hours"] = int(r["sc_simultaneous"].sum())
    s = r.sum(numeric_only=True)
    pv, load = s["sc_pv_generation_kwh"], s["sc_load_kwh"]
    m["kpi_all_valid_days"] = {
        "days": int(len(r)),
        "pv_kwh": round(pv, 1), "load_kwh": round(load, 1),
        "idle": {"import_kwh": round(s["idle_grid_import_kwh"], 1), "export_kwh": round(s["idle_grid_export_kwh"], 1),
                 "net_cost_eur": round(s["idle_net_energy_cost_eur"], 2), "emissions_kg": round(s["idle_import_emissions_kg"], 1),
                 "self_consumption_ratio": round((s["idle_pv_to_load_kwh"] + s["idle_pv_to_battery_kwh"]) / pv, 4),
                 "autarky": round(1 - s["idle_grid_to_load_kwh"] / load, 4),
                 "pv_curtailed_kwh": round(s["idle_pv_curtailed_kwh"], 3)},
        "self_consumption_rule": {"import_kwh": round(s["sc_grid_import_kwh"], 1), "export_kwh": round(s["sc_grid_export_kwh"], 1),
                                  "net_cost_eur": round(s["sc_net_energy_cost_eur"], 2), "emissions_kg": round(s["sc_import_emissions_kg"], 1),
                                  "self_consumption_ratio": round((s["sc_pv_to_load_kwh"] + s["sc_pv_to_battery_kwh"]) / pv, 4),
                                  "autarky": round(1 - s["sc_grid_to_load_kwh"] / load, 4),
                                  "pv_curtailed_kwh": round(s["sc_pv_curtailed_kwh"], 3),
                                  "battery_discharge_kwh": round(s["sc_battery_discharge_kwh"], 1),
                                  "equivalent_full_cycles_per_day": round(s["sc_battery_discharge_kwh"] / 13.5 / len(r), 3),
                                  "conversion_losses_kwh": round(s["sc_battery_conversion_loss_kwh"], 1),
                                  "monetised_degradation_eur": round(s["sc_degradation_cost_eur"], 2),
                                  "capacity_after_all_valid_days_kwh": round(cap, 4)},
        "kpi_definitions": {"self_consumption_ratio": "(pv_to_load + pv_to_battery) / pv_generation",
                            "autarky": "1 - grid_to_load / load", "net_cost": "import_cost - export_revenue (excludes degradation)"},
        "note": ("valid days simulated in date order; SOC and capacity carried over between consecutive "
                 "days, SOC reset to 0 after every gap of excluded days; KPIs over valid days only"),
        "segments_restarting_at_soc0": int((~r["consecutive_with_previous"]).sum()),
    }
    # independent daily episodes starting empty (the naive episodic set-up) for comparison
    naive = []
    for d in all_days:
        hs = sim.run(self_consumption_policy, local_date=d, initial_soc=0.0)
        naive.append((hs["net_energy_cost_eur"].sum(), hs["battery_energy_after_kwh"].iloc[-1]))
    naive = np.array(naive)
    m["kpi_all_valid_days"]["self_consumption_rule_independent_days_soc0"] = {
        "net_cost_eur": round(float(naive[:, 0].sum()), 2),
        "mean_energy_left_in_battery_at_midnight_kwh": round(float(naive[:, 1].mean()), 2),
        "note": "energy stored at the end of each daily episode is never used -> cost artefact",
    }
    # 2) measured round-trip efficiency through the simulator
    from aem.models.battery import Battery
    b = Battery(cfg.battery, initial_soc=0.0)
    inn = 0.0
    while b.max_charge_kw() > 1e-12:
        c = b.max_charge_kw(); b.step(c, 0.0); inn += c
    out = 0.0
    while b.max_discharge_kw() > 1e-12:
        d = b.max_discharge_kw(); b.step(0.0, d); out += d
    m["simulated_round_trip_efficiency"] = round(out / inn, 6)
    m["full_charge_hours_at_rated_power"] = round(inn / cfg.battery.max_charge_kw, 3)
    # 3) random-action stress: residual and bounds
    rng = np.random.default_rng(42)
    sc = load_scenario("weekly_train")
    sim = sc.make_simulator()
    worst, n = 0.0, 0
    for st in rng.choice(sc.episode_starts(), size=20, replace=False):
        sim.reset(local_date=str(st), n_days=7, initial_soc=float(rng.uniform()))
        while not sim.done:
            sim.step(ControlAction(battery_power_kw=float(rng.uniform(-10, 10)), pv_curtailment=float(rng.uniform() * (rng.random() < 0.2)),
                                   allow_grid_charging=bool(rng.random() < 0.7), allow_export=bool(rng.random() < 0.9)))
            n += 1
        hh = sim.history_frame()
        worst = max(worst, float(hh["balance_residual_kwh"].abs().max()))
    m["random_actions_steps"] = n
    m["random_actions_max_balance_residual_kwh"] = worst
    # 4) outage stress scenario with the self-consumption rule
    sc = load_scenario("outage_stress_test")
    sim = sc.make_simulator()
    tot_un, tot_out_load, days_un = 0.0, 0.0, 0
    for d in sc.days():
        sc.reset(sim, d)
        while not sim.done:
            sim.step(self_consumption_policy(sim, sim.observe()))
        hh = sim.history_frame()
        o = hh["grid_available"] == 0
        tot_un += hh["unmet_load_kwh"].sum(); tot_out_load += hh.loc[o, "load_kwh"].sum()
        days_un += int(hh["unmet_load_kwh"].sum() > 1e-9)
    m["outage_stress_self_consumption"] = {"days": len(sc.days()), "unmet_kwh": round(tot_un, 2),
                                           "load_during_outage_kwh": round(tot_out_load, 2),
                                           "served_fraction_during_outage": round(1 - tot_un / tot_out_load, 4),
                                           "days_with_unmet_load": days_un}
    return m, r


def figures(h: pd.DataFrame, elev: np.ndarray, dd: pd.DataFrame) -> None:
    # Fig 1: one real week of the four exogenous series (small multiples, no dual axis)
    wk = h.loc["2017-06-11 22:00":"2017-06-18 21:00"]
    t = wk.index.tz_convert("Europe/Berlin")
    fig, ax = plt.subplots(3, 1, figsize=(8, 6.2), sharex=True)
    ax[0].plot(t, wk["pv_kwh"], color=YELLOW, label="PV generation")
    ax[0].plot(t, wk["load_kwh"], color=BLUE, label="Household demand")
    ax[0].set_ylabel("kWh per hour"); ax[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=8)
    ax[0].set_title("Household PV and demand (measured, CoSSMic residential4)", loc="left")
    ax[1].plot(t, wk["spot_price_eur_per_mwh"], color=VIOLET)
    ax[1].set_ylabel("EUR/MWh"); ax[1].set_title("Day-ahead price DE-AT-LU (Ember / ENTSO-E)", loc="left")
    ax[2].plot(t, wk["carbon_intensity_kg_per_kwh"] * 1000, color=INK2)
    ax[2].set_ylabel("g CO2/kWh"); ax[2].set_title("Grid carbon intensity (derived from SMARD mix)", loc="left")
    for a in ax:
        a.axhline(0, color=AXIS, lw=0.8)
    fig.suptitle("Figure 1 - Real input data, 12-18 June 2017 (local time)", x=0.01, ha="left", color=INK, fontsize=11)
    fig.savefig(FIG / "fig1_example_week.png"); plt.close(fig)

    # Fig 2: PV timing vs sun - mean diurnal PV by season, UTC
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.2))
    seasons = {"Dec-Feb": [12, 1, 2], "Mar-May": [3, 4, 5], "Jun-Aug": [6, 7, 8], "Sep-Nov": [9, 10, 11]}
    cols = [BLUE, AQUA, ORANGE, VIOLET]
    for (name, months), c in zip(seasons.items(), cols):
        sel = h[h.index.month.isin(months)]
        prof = sel["pv_kwh"].groupby(sel.index.hour).mean()
        ax[0].plot(prof.index + 0.5, prof.values, color=c, label=name, marker="o", ms=3)
    ax[0].axvline(12 - 9.18 / 15, color=INK2, ls="--", lw=1)
    ax[0].text(16.5, 5.3, "dashed: mean solar noon", color=INK2, fontsize=8, ha="left")
    ax[0].set_xlabel("UTC hour (interval mid-point)"); ax[0].set_ylabel("mean kWh per hour")
    ax[0].set_title("Mean PV profile by season", loc="left"); ax[0].legend(fontsize=8, loc="upper left")
    ax[1].scatter(dd["nat"] / 1000, dd["hh"], s=8, color=BLUE, alpha=0.6, edgecolors="none")
    ax[1].set_xlabel("German national PV, GWh/day (SMARD)"); ax[1].set_ylabel("Household PV, kWh/day")
    ax[1].set_title("Household vs national PV (valid days)", loc="left")
    fig.suptitle("Figure 2 - Time alignment and cross-source consistency of PV", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "fig2_pv_alignment.png"); plt.close(fig)

    # Fig 3: data quality - valid days per month and split
    di = load_day_index()
    di["month"] = di["local_date"].str[:7]
    tab = di.pivot_table(index="month", columns="split", values="local_date", aggfunc="count", fill_value=0)
    order = [c for c in ["train", "validation", "test", "excluded"] if c in tab]
    colors = {"train": BLUE, "validation": AQUA, "test": ORANGE, "excluded": "#c2c2c2"}
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    bottom = np.zeros(len(tab))
    x = np.arange(len(tab))
    for s in order:
        ax.bar(x, tab[s].to_numpy(), bottom=bottom, color=colors[s], label=s, width=0.8, edgecolor="white", linewidth=1)
        bottom += tab[s].to_numpy()
    ax.set_xticks(x[::2]); ax.set_xticklabels(tab.index[::2], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("days"); ax.legend(ncol=4, loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    fig.suptitle("Figure 3 - Day validity and split assignment per month", x=0.01, y=1.06, ha="left", color=INK, fontsize=11)
    fig.savefig(FIG / "fig3_day_splits.png"); plt.close(fig)

    # Fig 4: one simulated day with the self-consumption rule
    sc = load_scenario("base_test")
    sim = sc.make_simulator()
    day = "2017-06-14" if "2017-06-14" in sc.days() else sc.days()[len(sc.days()) // 2]
    hs = sim.run(self_consumption_policy, local_date=day, initial_soc=0.2)
    t = hs.index.tz_convert("Europe/Berlin").hour
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax[0].bar(t, hs["pv_to_load_kwh"], color=YELLOW, label="PV to load", width=0.8)
    ax[0].bar(t, hs["pv_to_battery_kwh"], bottom=hs["pv_to_load_kwh"], color=GREEN, label="PV to battery", width=0.8)
    ax[0].bar(t, hs["pv_to_grid_kwh"], bottom=hs["pv_to_load_kwh"] + hs["pv_to_battery_kwh"], color=AQUA, label="PV to grid", width=0.8)
    ax[0].bar(t, -hs["battery_to_load_kwh"], color=VIOLET, label="Battery to load", width=0.8)
    ax[0].bar(t, -hs["grid_to_load_kwh"], bottom=-hs["battery_to_load_kwh"], color=RED, label="Grid to load", width=0.8)
    ax[0].axhline(0, color=AXIS, lw=0.8)
    ax[0].set_ylabel("kWh  (up: PV use, down: load supply)"); ax[0].legend(ncol=3, fontsize=8, loc="upper left")
    ax[0].set_title(f"Energy flows, {day} (self-consumption validation rule)", loc="left")
    ax[1].plot(t, hs["soc_after"], color=BLUE, marker="o", ms=3)
    ax[1].set_ylim(-0.05, 1.05); ax[1].set_ylabel("SOC (end of hour)"); ax[1].set_xlabel("local hour")
    fig.suptitle("Figure 4 - Simulator output for one real day", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "fig4_simulated_day.png"); plt.close(fig)

    # Fig 5: diurnal structure of price and CI (median, IQR) - why control matters
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.0))
    loc_h = h.index.tz_convert("Europe/Berlin").hour
    for a, col, c, lab, k in [(ax[0], "spot_price_eur_per_mwh", VIOLET, "EUR/MWh", 1), (ax[1], "carbon_intensity_kg_per_kwh", INK2, "g CO2/kWh", 1000)]:
        g = (h[col] * k).groupby(loc_h)
        q1, med, q3 = g.quantile(0.25), g.median(), g.quantile(0.75)
        a.fill_between(med.index, q1, q3, color=c, alpha=0.18, linewidth=0)
        a.plot(med.index, med, color=c)
        a.set_xlabel("local hour"); a.set_ylabel(lab)
    ax[0].set_title("Day-ahead price: median and IQR", loc="left"); ax[1].set_title("Carbon intensity: median and IQR", loc="left")
    fig.suptitle("Figure 5 - Diurnal structure of the grid signals, 2016-2017", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "fig5_grid_signals.png"); plt.close(fig)


def main() -> int:
    dm, h, elev, dd = data_validation()
    pm, per_day = physics_validation()
    figures(h, elev, dd)
    per_day.to_csv(OUT / "validation_per_day.csv", index=False, float_format="%.5f", lineterminator="\n")
    out = {"data": dm, "physics": pm}
    (OUT / "validation_metrics.json").write_text(json.dumps(out, indent=2, default=float), newline="\n")
    print(json.dumps(out, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
