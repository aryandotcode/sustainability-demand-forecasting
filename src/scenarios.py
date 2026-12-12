#!/usr/bin/env python3
"""
scenarios.py - Part 8b (stretch): what if the electricity PRICE changes (or a discount "promotion" is run)?

HONEST LIMIT: in our data the electricity tariff never changes during the year (checked below), so a price
elasticity of demand CANNOT be estimated from it. We therefore use an ASSUMED range of elasticities and show a
sensitivity table instead of one made-up number. Treat the output as a "what-if", not a forecast.

Method:  demand multiplier = (1 + price change) ** elasticity          (constant-elasticity demand)
         energy and bill are recomputed for each site; emissions change only through grid electricity
         (diesel is left unchanged).   Base = the Part-7 forecast for 30 Mar - 28 Jun 2026.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean_data as C  # noqa: E402
import models as M  # noqa: E402

ROOT = M.ROOT
OUT, CH, RAW = ROOT / "outputs", ROOT / "charts", ROOT / "data/raw"
PRICE_CHANGES = [0.20, 0.10, -0.10]                       # +20%, +10% tariff rise; -10% = discount / promotion
ELASTICITIES = {"low response (-0.05)": -0.05, "medium (-0.15)": -0.15, "high response (-0.30)": -0.30}


def tariffs():
    inv = pd.read_csv(RAW / "monthly_invoices_raw.csv").sort_values("issue_date")
    inv = inv[inv["utility"] == "electricity"].drop_duplicates("invoice_id", keep="last")
    inv["rate"] = inv["amount_inr"] / inv["billed_qty"]
    spread = inv.groupby("site_id")["rate"].agg(lambda x: (x.max() - x.min()) / x.mean() * 100)
    print(f"electricity tariff per site: largest change over the 12 months = {spread.max():.2f}%  "
          f"-> the price never moved, so an elasticity cannot be estimated from this data")
    return inv.groupby("site_id").apply(lambda g: g["amount_inr"].sum() / g["billed_qty"].sum(), include_groups=False)


def main():
    q = pd.read_csv(OUT / "forecast_quarter_totals.csv")
    rate = tariffs()
    sites = q[(q["site_id"] != "ALL")].pivot(index="site_id", columns="metric", values="forecast_total")
    allq = q[q["site_id"] == "ALL"].set_index("metric")
    base = pd.DataFrame({"energy_kwh": sites["energy_kwh"], "diesel_l": sites["diesel_l"], "rate": rate})
    base["emissions_kg"] = sites["emissions_kg"]                          # the forecast emissions
    half80 = (allq.loc["energy_kwh", "hi80"] - allq.loc["energy_kwh", "lo80"]) / 2 / allq.loc["energy_kwh", "forecast_total"]
    print(f"company 80% forecast range for the quarter: +/-{100 * half80:.1f}% of energy")

    rows, site_rows = [], []
    for dp in [0.0] + PRICE_CHANGES:
        for name, eps in (ELASTICITIES.items() if dp != 0 else [("base", 0.0)]):
            mult = (1 + dp) ** eps
            e = base["energy_kwh"] * mult
            bill = (e * base["rate"] * (1 + dp)).sum()
            em = base["emissions_kg"] - (base["energy_kwh"] - e) * C.EF_GRID
            rows.append(dict(price_change_pct=100 * dp, elasticity=eps, assumption=name,
                             energy_gwh=e.sum() / 1e6, energy_change_pct=100 * (mult - 1),
                             emissions_kt=em.sum() / 1e6, emissions_change_t=(em.sum() - base["emissions_kg"].sum()) / 1e3,
                             bill_crore_inr=bill / 1e7,
                             bill_change_pct=100 * (bill / (base["energy_kwh"] * base["rate"]).sum() - 1)))
            for sid in base.index:
                site_rows.append(dict(site_id=sid, price_change_pct=100 * dp, elasticity=eps, energy_mwh=e[sid] / 1e3,
                                      energy_change_mwh=(e[sid] - base.loc[sid, "energy_kwh"]) / 1e3,
                                      emissions_change_t=-(base.loc[sid, "energy_kwh"] - e[sid]) * C.EF_GRID / 1e3))
    sc = pd.DataFrame(rows)
    sc.round(3).to_csv(OUT / "scenario_price_change.csv", index=False)
    pd.DataFrame(site_rows).round(3).to_csv(OUT / "scenario_price_change_by_site.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nCOMPANY, Apr-Jun 2026:")
    print(sc.round(2).to_string(index=False))

    # how big a price rise would a 5% emission cut need (price alone)?
    tot_e, tot_em = base["energy_kwh"].sum(), base["emissions_kg"].sum()
    need = 1 - 0.05 * tot_em / (tot_e * C.EF_GRID)
    print(f"\nTo cut TOTAL emissions by 5% through price alone, grid electricity must fall {100 * (1 - need):.1f}%, i.e.")
    for name, eps in ELASTICITIES.items():
        print(f"   elasticity {eps:+.2f}: tariff rise of about {100 * (need ** (1 / eps) - 1):.0f}%")
    print(f"diesel share of company emissions: {100 * (base['diesel_l'].sum() * C.EF_DIESEL) / tot_em:.1f}%")

    # chart 13
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    cols = {"low response (-0.05)": "#9ecae1", "medium (-0.15)": "#3182bd", "high response (-0.30)": "#08519c"}
    x = np.arange(len(PRICE_CHANGES))
    for a, key, label, band in [(ax[0], "energy_gwh", "change in quarterly energy (GWh)", half80 * tot_e / 1e6),
                                (ax[1], "emissions_change_t", "change in quarterly emissions (tonnes CO2e)", half80 * tot_em / 1e3)]:
        for k, (name, eps) in enumerate(ELASTICITIES.items()):
            v = [sc[(sc["price_change_pct"] == 100 * dp) & (sc["elasticity"] == eps)].iloc[0] for dp in PRICE_CHANGES]
            y = [r["energy_gwh"] - tot_e / 1e6 if key == "energy_gwh" else r[key] for r in v]
            a.bar(x + (k - 1) * .26, y, .26, color=cols[name], label=name, zorder=3)
        a.axhspan(-band, band, color="orange", alpha=.2, label="forecast 80% range (+/-)", zorder=0)
        a.axhline(0, color="k", lw=.8)
        a.set_xticks(x)
        a.set_xticklabels([f"{100 * d:+.0f}% price" for d in PRICE_CHANGES])
        a.set_ylabel(label)
    ax[0].legend(fontsize=8)
    fig.suptitle("What-if: electricity price change vs normal forecast uncertainty (assumed elasticities)", fontsize=12)
    plt.tight_layout()
    plt.savefig(CH / "13_scenario_price_change.png", dpi=110)
    plt.close()


if __name__ == "__main__":
    main()
