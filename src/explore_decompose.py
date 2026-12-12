#!/usr/bin/env python3
"""
explore_decompose.py - Part 4: understand the data before forecasting

What it does
  1. STL decomposition of total weekly energy  ->  trend + seasonality + leftover (residual)
  2. Festival (Diwali, Holi) effect per site: festival week vs normal weeks around it
  3. Summer (Apr-Jun) uplift per site: the quarter we must forecast vs the rest of the year
  4. Year-on-year growth per site
Outputs: charts/02..04 *.png and data/processed/eda_site_summary.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path("..")
W = pd.read_csv(ROOT / "data/processed/weekly_series_clean.csv", parse_dates=["week_start"])
SITES = pd.read_csv(ROOT / "data/raw/site_master.csv")
CH = ROOT / "charts"

# week (Monday) that contains each festival's main day
FESTIVALS = {
    "Diwali": ["2024-10-28", "2025-10-20"],     # Lakshmi Puja 1 Nov 2024 / 21 Oct 2025
    "Holi": ["2025-03-10", "2026-03-02"],       # Holi 14 Mar 2025 / 4 Mar 2026
}


def wide(metric):
    d = W[W.metric == metric].pivot(index="week_start", columns="site_id", values="value")
    return d.sort_index()


# ---------------------------------------------------------------------- 1. STL
def stl_total_energy():
    total = wide("energy_kwh").sum(axis=1) / 1e6                      # GWh per week
    # With only 2 yearly cycles, every week-of-year has just 2 data points. STL's default would draw a line
    # through them and memorise the data (residual = 0). seasonal_deg=0 makes it take their AVERAGE instead,
    # i.e. one yearly pattern shared by both years. What does not fit that pattern ends up in the residual.
    res = STL(total, period=52, seasonal=101, seasonal_deg=0, robust=True).fit()
    fig, ax = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    parts = [("Observed (GWh/week)", total), ("Trend", res.trend), ("Seasonal (yearly pattern)", res.seasonal),
             ("Residual (what trend + season can't explain)", res.resid)]
    for a, (t, s) in zip(ax, parts):
        a.plot(s.index, s.values, color="tab:blue")
        a.set_title(t, loc="left", fontsize=10)
    for fest, dates in FESTIVALS.items():
        for d in dates:
            for a in ax:
                a.axvline(pd.Timestamp(d), color="tab:red", ls="--", alpha=.5)
            ax[3].text(pd.Timestamp(d), ax[3].get_ylim()[1] * 0.8, fest, color="tab:red", fontsize=8, ha="center")
    ax[3].xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax[0].axvline(pd.Timestamp("2025-03-31"), color="gray", ls=":")
    ax[0].text(pd.Timestamp("2025-04-07"), total.max(), "<- hourly meter data starts", fontsize=8, va="top")
    fig.suptitle("STL decomposition: total weekly energy of all 15 sites", fontsize=12)
    plt.tight_layout()
    plt.savefig(CH / "02_decomposition_total_energy.png", dpi=110)
    plt.close()
    share = 1 - res.resid.var() / total.var()          # share of variation explained by trend + season
    return res, total, share


# ---------------------------------------------------------------------- 2. festivals
def festival_effects(metric="energy_kwh"):
    d = wide(metric)
    out = {}
    for fest, dates in FESTIVALS.items():
        effs = []
        for dt in dates:
            i = d.index.get_loc(pd.Timestamp(dt))
            near = [j for j in range(i - 4, i + 5) if j != i and 0 <= j < len(d)]   # up to 4 weeks each side
            around = d.iloc[near]
            effs.append(100 * (d.iloc[i] / around.median() - 1))
        out[fest] = pd.concat(effs, axis=1).mean(axis=1)          # average of the two years
    return pd.DataFrame(out)


# ---------------------------------------------------------------------- 3 & 4. summer, growth
def summer_uplift(metric="energy_kwh"):
    """Apr-Jun weekly average vs the rest of the year, using LAST year (FY24-25) only.
    Last year has no one-off jumps (this year S08 expanded and S07 was retrofitted), so it is the cleaner
    measure of how much the summer pushes each site's load."""
    d = wide(metric).iloc[:52]
    q = pd.Series(d.index.month.isin([4, 5, 6]) & ~((d.index.month == 6) & (d.index.day > 28)), index=d.index)
    return 100 * (d[q].mean() / d[~q].mean() - 1)


def yoy_growth(metric="energy_kwh"):
    d = wide(metric)
    return 100 * (d.iloc[52:].mean() / d.iloc[:52].mean() - 1)


def main():
    CH.mkdir(exist_ok=True)
    res, total, seas_share = stl_total_energy()
    fe = festival_effects("energy_kwh")
    sm = SITES.set_index("site_id")[["site_name", "site_type"]].copy()
    sm["energy_gwh_current_year"] = (wide("energy_kwh").iloc[52:].sum() / 1e6).round(2)
    sm["share_of_total_energy_%"] = (100 * sm["energy_gwh_current_year"] / sm["energy_gwh_current_year"].sum()).round(1)
    sm["summer_uplift_%"] = summer_uplift().round(1)
    sm["yoy_growth_%"] = yoy_growth().round(1)
    sm["diwali_week_effect_%"] = fe["Diwali"].round(1)
    sm["holi_week_effect_%"] = fe["Holi"].round(1)
    dz = wide("diesel_l")
    sm["diesel_weekly_cv"] = (dz.std() / dz.mean()).round(2)          # how jumpy diesel is
    sm["diesel_summer_uplift_%"] = summer_uplift("diesel_l").round(1)
    sm.reset_index().to_csv(ROOT / "data/processed/eda_site_summary.csv", index=False)

    # --- chart 3: festival effects by site
    order = sm.sort_values("diwali_week_effect_%").index
    fig, ax = plt.subplots(figsize=(10, 7))
    y = np.arange(len(order))
    ax.barh(y - 0.2, sm.loc[order, "diwali_week_effect_%"], 0.4, label="Diwali week", color="tab:orange")
    ax.barh(y + 0.2, sm.loc[order, "holi_week_effect_%"], 0.4, label="Holi week", color="tab:purple")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{s} {sm.loc[s, 'site_name']} ({sm.loc[s, 'site_type']})" for s in order], fontsize=8)
    ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel("% change in weekly energy vs normal weeks around the festival (average of 2 years)")
    ax.set_title("Festival effect on energy, by site")
    ax.legend()
    plt.tight_layout()
    plt.savefig(CH / "03_holiday_effects_energy.png", dpi=110)
    plt.close()

    # --- chart 4: summer uplift + growth
    order = sm.sort_values("summer_uplift_%").index
    fig, ax = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    y = np.arange(len(order))
    ax[0].barh(y, sm.loc[order, "summer_uplift_%"], color="tab:red")
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([f"{s} {sm.loc[s, 'site_name']}" for s in order], fontsize=8)
    ax[0].set_title("Summer push: Apr-Jun weekly energy vs rest of year (%), last year")
    ax[1].barh(y, sm.loc[order, "yoy_growth_%"], color="tab:blue")
    ax[1].set_title("This year vs last year: average weekly energy (%)")
    for a in ax:
        a.axvline(0, color="k", lw=.8)
    plt.tight_layout()
    plt.savefig(CH / "04_summer_uplift_and_growth.png", dpi=110)
    plt.close()

    print(sm.drop(columns=["site_name"]).to_string())
    print(f"\nSTL: trend + yearly season explain {100*seas_share:.0f}% of the variation in total weekly energy")
    return res, total, sm


if __name__ == "__main__":
    main()
