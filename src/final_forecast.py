#!/usr/bin/env python3
"""
final_forecast.py - Part 7: forecast the next 13 weeks (Mon 30 Mar - Sun 28 Jun 2026), add 80% / 95% prediction
intervals, and turn it into a planning table.

RULES (written down before running):
  1. Model per segment = lowest mean MAPE over ALL FOUR backtest windows among sarima_fourier / prophet / lightgbm.
     (The Part-6 final exam is already reported and stays reported; it is now extra evidence for the choice.)
  2. Prediction intervals are EMPIRICAL, taken from the backtest errors of the chosen model:
        error  e = log(actual / forecast)                       (52 values per segment = 4 windows x 13 weeks)
        scale  s = root-mean-square of a segment's errors
        shape  z = e / s, pooled over all 60 segments; use its 2.5 / 10 / 90 / 97.5 percentiles
        band   = forecast * exp(s * z_percentile)
     Quarter totals use whole 13-week error blocks (so errors that move together are kept together).
  3. Calibration check: rebuild the bands from windows 1-3 only (with the Part-6 model choice) and count how many
     final-exam actuals fall inside the 80% / 95% bands. We report that number whatever it is.
  4. Priority tiers by forecast quarterly emissions:  A = biggest emitters that together make up 50%,
     B = the next ones up to 80%, C = the rest.   Flags: fast growth (energy vs same quarter last year > +8%),
     peak risk (95% upper peak week > 10% above last year's peak week), diesel lever (diesel > 25% of
     emissions), uncertain (80% band wider than 2x the median site).
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean_data as C  # noqa: E402
import models as M  # noqa: E402

ROOT = M.ROOT
PROC, OUT, CH = ROOT / "data/processed", ROOT / "outputs", ROOT / "charts"
CANDIDATES = ["sarima_fourier", "prophet", "lightgbm"]
QS = {"lo95": 0.025, "lo80": 0.10, "hi80": 0.90, "hi95": 0.975}
NORMAL_Z = {"lo95": -1.96, "lo80": -1.2816, "hi80": 1.2816, "hi95": 1.96}
UNIT = C.STD_UNIT


# ------------------------------------------------------------------------------------------ intervals
def error_table(bt, chosen, windows, meta):
    d = bt[bt["window"].isin(windows)]
    d = d[d["model"] == d["segment"].map(chosen)].copy()
    d["e"] = np.log(d["actual"] / d["forecast"])
    s = d.groupby("segment")["e"].apply(lambda x: np.sqrt(np.mean(x ** 2)))
    d["s"] = d["segment"].map(s)
    d["z"] = d["e"] / d["s"]
    d["metric"] = d["segment"].map(meta["metric"])
    return d


def z_percentiles(d):
    return {k: float(d["z"].quantile(q)) for k, q in QS.items()}


def band(point, s, zq):
    return {k: point * np.exp(s * zq[k]) for k in QS}


def calibration(bt, part6_choice, meta):
    d = error_table(bt, part6_choice, [1, 2, 3], meta)
    zq, s = z_percentiles(d), d.groupby("segment")["s"].first()
    w4 = bt[(bt["window"] == 4) & (bt["model"] == bt["segment"].map(part6_choice))].copy()
    w4["metric"] = w4["segment"].map(meta["metric"])
    b = band(w4["forecast"].values, w4["segment"].map(s).values, zq)
    w4["in80"] = (w4["actual"] >= b["lo80"]) & (w4["actual"] <= b["hi80"])
    w4["in95"] = (w4["actual"] >= b["lo95"]) & (w4["actual"] <= b["hi95"])
    out = w4.groupby("metric")[["in80", "in95"]].mean().mul(100)
    out.loc["ALL"] = w4[["in80", "in95"]].mean() * 100
    return out.round(1)


# ------------------------------------------------------------------------------------------ main
def main():
    OUT.mkdir(exist_ok=True)
    wide, meta = M.load_weekly()
    bt = pd.read_csv(PROC / "backtest_forecasts.csv", parse_dates=["week_start"])
    bm = pd.read_csv(PROC / "backtest_metrics.csv")

    # 1. final model choice ------------------------------------------------------------------------
    val = bm.groupby(["segment", "model"])["MAPE"].mean().unstack()
    chosen = val[CANDIDATES].idxmin(axis=1)
    part6 = pd.read_csv(PROC / "model_selection.csv", index_col=0)["chosen_model"]
    print("Model choice, all 4 windows:", chosen.value_counts().to_dict())
    print("   (Part 6 choice, windows 1-3 only:", part6.value_counts().to_dict(), ")")
    print("   segments whose model changed:", int((chosen != part6.reindex(chosen.index)).sum()))
    pd.DataFrame({"final_model": chosen, "part6_model": part6, **{f"MAPE_{c}": val[c] for c in val.columns}}) \
        .to_csv(PROC / "final_model_choice.csv")

    # 2. fit on all 104 weeks and forecast 13 weeks ---------------------------------------------------
    future = wide.index[-1] + pd.to_timedelta(7 * np.arange(1, M.HORIZON + 1), unit="D")
    cal = M.calendar_features(wide.index.append(future))
    fc = {name: fn(wide, future, cal=cal, meta=meta) for name, fn in M.MODELS.items()}
    point = pd.DataFrame({seg: fc[chosen[seg]][seg] for seg in wide.columns})

    # 3. calibration check -------------------------------------------------------------------------
    cal_tab = calibration(bt, part6, meta)
    print("\nCALIBRATION CHECK - bands built from windows 1-3, tested on the final exam (target 80 / 95):")
    print(cal_tab.to_string())
    cal_tab.to_csv(PROC / "interval_calibration_check.csv")

    # 4. final bands ----------------------------------------------------------------------------------
    d = error_table(bt, chosen, [1, 2, 3, 4], meta)
    zq, s = z_percentiles(d), d.groupby("segment")["s"].first()
    print("\nZ percentiles (pooled):", {k: round(v, 2) for k, v in zq.items()})
    rows = []
    last_year = wide.iloc[52:65]
    for seg in wide.columns:
        b = band(point[seg].values, s[seg], zq)
        for i, ws in enumerate(future):
            rows.append(dict(segment=seg, site_id=meta.loc[seg, "site_id"], metric=meta.loc[seg, "metric"],
                             unit=UNIT[meta.loc[seg, "metric"]], week_no=105 + i, week_start=ws.date(),
                             week_end=(ws + pd.Timedelta(days=6)).date(), model=chosen[seg],
                             forecast=point[seg].iloc[i], lo80=b["lo80"][i], hi80=b["hi80"][i],
                             lo95=b["lo95"][i], hi95=b["hi95"][i], last_year_same_week=last_year[seg].iloc[i]))
    weekly = pd.DataFrame(rows)
    num = ["forecast", "lo80", "hi80", "lo95", "hi95", "last_year_same_week"]
    weekly[num] = weekly[num].round(1)
    weekly.to_csv(OUT / "forecast_next_13_weeks.csv", index=False)

    # quarter totals with block bootstrap of whole 13-week error blocks, per metric
    blocks = {}
    for (seg, w), g in d.sort_values("h").groupby(["segment", "window"]):
        blocks.setdefault(meta.loc[seg, "metric"], []).append(g["z"].values)
    qrows = []
    for seg in wide.columns:
        metric = meta.loc[seg, "metric"]
        f = point[seg].values
        tot = np.array([(f * np.exp(s[seg] * z)).sum() for z in blocks[metric]])
        qrows.append(dict(segment=seg, site_id=meta.loc[seg, "site_id"], metric=metric, unit=UNIT[metric],
                          model=chosen[seg], forecast_total=f.sum(),
                          lo80=np.quantile(tot, .10), hi80=np.quantile(tot, .90),
                          lo95=np.quantile(tot, .025), hi95=np.quantile(tot, .975),
                          last_year_total=last_year[seg].sum()))
    q = pd.DataFrame(qrows)

    # company level (sum of the 15 sites), bands from the backtest errors of the summed forecasts
    chosen_bt = bt[bt["model"] == bt["segment"].map(chosen)].copy()
    chosen_bt["metric"] = chosen_bt["segment"].map(meta["metric"])
    comp_rows, comp_weekly = [], []
    for metric in ["energy_kwh", "water_kl", "diesel_l", "emissions_kg"]:
        g = chosen_bt[chosen_bt["metric"] == metric]
        wk = g.groupby(["window", "h"])[["forecast", "actual"]].sum()
        s_w = np.sqrt(np.mean(np.log(wk["actual"] / wk["forecast"]) ** 2))
        qt = g.groupby("window")[["forecast", "actual"]].sum()
        s_q = np.sqrt(np.mean(np.log(qt["actual"] / qt["forecast"]) ** 2))
        segs = [c for c in wide.columns if meta.loc[c, "metric"] == metric]
        pt = point[segs].sum(axis=1)
        comp_weekly.append(pd.DataFrame({"metric": metric, "week_start": future, "forecast": pt.values,
                                         **{k: pt.values * np.exp(s_w * NORMAL_Z[k]) for k in QS}}))
        tot = pt.sum()
        comp_rows.append(dict(segment=f"ALL|{metric}", site_id="ALL", metric=metric, unit=UNIT[metric],
                              model="sum of sites", forecast_total=tot,
                              **{k: tot * np.exp(s_q * NORMAL_Z[k]) for k in QS},
                              last_year_total=last_year[segs].sum().sum()))
        print(f"company {metric:13s} weekly error scale {100 * s_w:4.1f}%   quarter error scale {100 * s_q:4.1f}% "
              f"(from 4 quarters only)")
    comp_weekly = pd.concat(comp_weekly)
    qall = pd.concat([q, pd.DataFrame(comp_rows)], ignore_index=True)
    qall.loc[:, ["forecast_total", "lo80", "hi80", "lo95", "hi95", "last_year_total"]] = \
        qall[["forecast_total", "lo80", "hi80", "lo95", "hi95", "last_year_total"]].round(1)
    qall.to_csv(OUT / "forecast_quarter_totals.csv", index=False)

    # 5. planning table ---------------------------------------------------------------------------------
    plan = planning_table(q, weekly, wide, meta, point, last_year)
    plan.to_csv(OUT / "planning_table.csv", index=False)
    show = ["tier", "site_id", "site_name", "energy_q_mwh", "energy_yoy_%", "emissions_q_t", "emissions_share_%",
            "diesel_share_of_emissions_%", "peak_week_mwh", "peak_vs_last_year_%", "flags"]
    pd.set_option("display.width", 250)
    print("\nPLANNING TABLE\n", plan[show].to_string(index=False))

    make_charts(wide, meta, weekly, comp_weekly, qall, plan, future)
    print("\nfiles written to outputs/ and charts/")
    return plan


def planning_table(q, weekly, wide, meta, point, last_year):
    sites = pd.read_csv(ROOT / "data/raw/site_master.csv")
    eda = pd.read_csv(PROC / "eda_site_summary.csv")[["site_id", "summer_uplift_%"]]
    qi = q.set_index("segment")
    rows = []
    for sid in sites["site_id"]:
        e, em, di = qi.loc[f"{sid}|energy_kwh"], qi.loc[f"{sid}|emissions_kg"], qi.loc[f"{sid}|diesel_l"]
        w = weekly[weekly["segment"] == f"{sid}|energy_kwh"]
        pk = w.loc[w["forecast"].idxmax()]
        grid_t, diesel_t = e["forecast_total"] * C.EF_GRID, di["forecast_total"] * C.EF_DIESEL
        rows.append({
            "site_id": sid,
            "energy_q_mwh": e["forecast_total"] / 1e3,
            "energy_q_lo80_mwh": e["lo80"] / 1e3, "energy_q_hi80_mwh": e["hi80"] / 1e3,
            "energy_last_year_mwh": e["last_year_total"] / 1e3,
            "energy_yoy_%": 100 * (e["forecast_total"] / e["last_year_total"] - 1),
            "emissions_q_t": em["forecast_total"] / 1e3,
            "emissions_q_lo80_t": em["lo80"] / 1e3, "emissions_q_hi80_t": em["hi80"] / 1e3,
            "emissions_width80_%": 100 * (em["hi80"] - em["lo80"]) / em["forecast_total"],
            "diesel_q_litres": di["forecast_total"],
            "diesel_share_of_emissions_%": 100 * diesel_t / (grid_t + diesel_t),
            "peak_week_start": pk["week_start"], "peak_week_mwh": pk["forecast"] / 1e3,
            "peak_week_hi95_mwh": pk["hi95"] / 1e3,
            "last_year_peak_mwh": last_year[f"{sid}|energy_kwh"].max() / 1e3,
        })
    p = pd.DataFrame(rows).merge(sites[["site_id", "site_name", "site_type", "floor_area_sqm"]], on="site_id") \
        .merge(eda, on="site_id")
    p["peak_vs_last_year_%"] = 100 * (p["peak_week_mwh"] / p["last_year_peak_mwh"] - 1)
    p["emissions_share_%"] = 100 * p["emissions_q_t"] / p["emissions_q_t"].sum()
    p["emissions_kg_per_sqm"] = p["emissions_q_t"] * 1e3 / p["floor_area_sqm"]
    p = p.sort_values("emissions_q_t", ascending=False).reset_index(drop=True)
    before = p["emissions_share_%"].cumsum() - p["emissions_share_%"]
    p["tier"] = np.where(before < 50, "A", np.where(before < 80, "B", "C"))
    p["rank_emissions"] = np.arange(1, len(p) + 1)
    p["rank_energy"] = p["energy_q_mwh"].rank(ascending=False).astype(int)
    med_w = p["emissions_width80_%"].median()
    flags = []
    for _, r in p.iterrows():
        f = []
        if r["energy_yoy_%"] > 8: f.append("fast growth")
        if r["peak_week_hi95_mwh"] > 1.10 * r["last_year_peak_mwh"]: f.append("peak risk")
        if r["diesel_share_of_emissions_%"] > 25: f.append("diesel lever")
        if r["emissions_width80_%"] > 2 * med_w: f.append("uncertain")
        flags.append(", ".join(f))
    p["flags"] = flags
    return p


# ------------------------------------------------------------------------------------------ charts
def make_charts(wide, meta, weekly, comp_weekly, qall, plan, future):
    fmt = mdates.DateFormatter("%b %y")
    # chart 09: company level
    fig, ax = plt.subplots(2, 1, figsize=(13, 9))
    for a, metric, title, div in [(ax[0], "energy_kwh", "All 15 sites: weekly energy (GWh)", 1e6),
                                  (ax[1], "emissions_kg", "All 15 sites: weekly emissions (tonnes CO2e)", 1e3)]:
        segs = [c for c in wide.columns if meta.loc[c, "metric"] == metric]
        hist = wide[segs].sum(axis=1).iloc[52:]
        cw = comp_weekly[comp_weekly["metric"] == metric]
        ly = wide[segs].sum(axis=1).iloc[52:65]
        a.plot(hist.index, hist / div, color="k", lw=1.6, label="actual, Apr 2025 - Mar 2026")
        a.plot(future, ly.values / div, color="gray", ls=":", lw=2, label="same 13 weeks LAST year (what planners used)")
        a.fill_between(cw["week_start"], cw["lo95"] / div, cw["hi95"] / div, color="tab:blue", alpha=.15, label="95% range")
        a.fill_between(cw["week_start"], cw["lo80"] / div, cw["hi80"] / div, color="tab:blue", alpha=.3, label="80% range")
        a.plot(cw["week_start"], cw["forecast"] / div, color="tab:blue", lw=2.2, label="forecast Apr-Jun 2026")
        a.set_title(title, loc="left")
        a.xaxis.set_major_formatter(fmt)
        a.legend(fontsize=8, loc="lower left", ncol=2)
    fig.suptitle("Company-level forecast for the next quarter (13 weeks from 30 Mar 2026)", fontsize=12)
    plt.tight_layout()
    plt.savefig(CH / "09_final_forecast_company.png", dpi=110)
    plt.close()

    # chart 10: six biggest emitters
    top = plan["site_id"].head(6).tolist()
    fig, axs = plt.subplots(3, 2, figsize=(14, 11))
    for a, sid in zip(axs.ravel(), top):
        seg = f"{sid}|energy_kwh"
        w = weekly[weekly["segment"] == seg]
        ws = pd.to_datetime(w["week_start"])
        a.plot(wide.index[52:], wide[seg].iloc[52:] / 1e3, color="k", lw=1.3)
        a.plot(ws, w["last_year_same_week"] / 1e3, color="gray", ls=":", lw=1.8)
        a.fill_between(ws, w["lo95"] / 1e3, w["hi95"] / 1e3, color="tab:blue", alpha=.15)
        a.fill_between(ws, w["lo80"] / 1e3, w["hi80"] / 1e3, color="tab:blue", alpha=.3)
        a.plot(ws, w["forecast"] / 1e3, color="tab:blue", lw=2)
        nm = plan.loc[plan["site_id"] == sid, "site_name"].iloc[0]
        a.set_title(f"{sid} {nm} - energy (MWh/week), model: {w['model'].iloc[0]}", fontsize=9, loc="left")
        a.xaxis.set_major_formatter(fmt)
    fig.suptitle("Six biggest emitters: forecast with 80% / 95% ranges (grey dotted = same weeks last year)", fontsize=12)
    plt.tight_layout()
    plt.savefig(CH / "10_final_forecast_top_sites.png", dpi=110)
    plt.close()

    # chart 11: planning chart
    p = plan.iloc[::-1].reset_index(drop=True)
    grid_t = p["energy_q_mwh"] * 1e3 * C.EF_GRID / 1e3
    dies_t = p["diesel_q_litres"] * C.EF_DIESEL / 1e3
    scale = p["emissions_q_t"] / (grid_t + dies_t)                       # make the bars add up to the emissions forecast
    fig, a = plt.subplots(figsize=(12, 7.5))
    a.barh(p["site_id"] + " " + p["site_name"].str[:26], grid_t * scale, color="tab:blue", label="grid electricity")
    a.barh(p["site_id"] + " " + p["site_name"].str[:26], dies_t * scale, left=grid_t * scale, color="tab:brown",
           label="diesel")
    tcol = {"A": "tab:red", "B": "tab:orange", "C": "gray"}
    for i, r in p.iterrows():
        a.text(r["emissions_q_t"] + 15, i, f"Tier {r['tier']}   {r['emissions_share_%']:.0f}% of total   "
               f"energy vs last yr {round(r['energy_yoy_%']):+d}%".replace("-0%", "0%").replace("+0%", "0%"),
               va="center", fontsize=8, color=tcol[r["tier"]])
    a.set_xlim(0, p["emissions_q_t"].max() * 1.6)
    a.set_xlabel("forecast emissions, Apr-Jun 2026 (tonnes CO2e)")
    a.set_title("Where the emissions will be next quarter: target the Tier A sites first", loc="left")
    a.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(CH / "11_planning_priority_sites.png", dpi=110)
    plt.close()


if __name__ == "__main__":
    main()
