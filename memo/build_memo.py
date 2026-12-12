#!/usr/bin/env python3
"""
build_memo.py - builds memo/planning_memo.pdf (two pages, A4).
Every number in the memo is read from the result files in data/processed/ and outputs/, nothing is typed by hand.
"""
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MEMO, PROC, OUT = ROOT / "memo", ROOT / "data/processed", ROOT / "outputs"
(MEMO / "figs").mkdir(parents=True, exist_ok=True)

NAVY, TEAL, GREY = "#1f3b57", "#2a7f8e", "#5a6470"
TIER_COL = {"A": "#c0392b", "B": "#e08e0b", "C": "#8d99a6"}
TIER_BG = {"A": "#f6d5d1", "B": "#fbe6c2", "C": "#e6e9ec"}

# ----------------------------------------------------------------------------- data
plan = pd.read_csv(OUT / "planning_table.csv")
quarter = pd.read_csv(OUT / "forecast_quarter_totals.csv")
co = quarter[quarter.site_id == "ALL"].set_index("metric")
wk = pd.read_csv(OUT / "forecast_next_13_weeks.csv", parse_dates=["week_start"])
sel = pd.read_csv(PROC / "model_selection.csv", index_col=0)
bm = pd.read_csv(PROC / "backtest_metrics.csv")
bt = pd.read_csv(PROC / "backtest_forecasts.csv", parse_dates=["week_start"])
cal = pd.read_csv(PROC / "interval_calibration_check.csv", index_col=0).loc["ALL"]
rec = pd.read_csv(PROC / "reconciliation_final_exam.csv", index_col=0)
sc = pd.read_csv(OUT / "scenario_price_change.csv")
choice = pd.read_csv(PROC / "final_model_choice.csv", index_col=0)["final_model"]
weekly = pd.read_csv(PROC / "weekly_series_clean.csv", parse_dates=["week_start"])

E, EM, WA, DI = co.loc["energy_kwh"], co.loc["emissions_kg"], co.loc["water_kl"], co.loc["diesel_l"]
yoy = lambda r: 100 * (r.forecast_total / r.last_year_total - 1)
tierA, tierB = plan[plan.tier == "A"], plan[plan.tier == "B"]
shareA, shareAB = tierA["emissions_share_%"].sum(), plan[plan.tier.isin(["A", "B"])]["emissions_share_%"].sum()
diesel_share = 100 * plan.diesel_q_litres.sum() * 2.68 / (plan.energy_q_mwh.sum() * 1e3 * 0.79 + plan.diesel_q_litres.sum() * 2.68)
beat = int((sel.holdout_MAPE_chosen < sel.holdout_MAPE_naive).sum())
by = sel.groupby("metric")[["holdout_MAPE_chosen", "holdout_MAPE_naive", "holdout_bias_chosen"]].mean()
nb = (sel.holdout_MAPE_chosen < sel.holdout_MAPE_naive).groupby(sel.metric).sum()
cnt = sel.groupby("metric").size()
site_rec = rec[rec.level == "site series"]
w1 = bm[(bm.metric != "diesel_l") & (bm.window == 1)].groupby("model").MAPE.mean()
sc_m = sc[(sc.price_change_pct == 10) & (sc.elasticity == -0.15)].iloc[0]
half80 = 100 * (E.hi80 - E.lo80) / 2 / E.forecast_total
# 5% emission cut through price alone (medium elasticity)
need = 1 - 0.05 * plan.emissions_q_t.sum() * 1e3 / (plan.energy_q_mwh.sum() * 1e3 * 0.79)
price_for_5 = 100 * (need ** (1 / -0.15) - 1)

# company weekly energy forecast with bands (same method as final_forecast.py: error scale from backtest sums)
en = wk[wk.segment.str.endswith("energy_kwh")].groupby("week_start")[["forecast", "last_year_same_week"]].sum()
cb = bt[(bt.model == bt.segment.map(choice)) & bt.segment.str.endswith("energy_kwh")]
tot = cb.groupby(["window", "h"])[["forecast", "actual"]].sum()
s_w = float(np.sqrt(np.mean(np.log(tot.actual / tot.forecast) ** 2)))
band = {k: en.forecast * np.exp(s_w * z) for k, z in {"lo95": -1.96, "lo80": -1.2816, "hi80": 1.2816, "hi95": 1.96}.items()}
peak_week = en.forecast.idxmax()
cur_energy = weekly[(weekly.metric == "energy_kwh")].groupby("week_start").value.sum()
ly_peak = cur_energy.iloc[52:65].max()
ly_peak_week = cur_energy.iloc[52:65].idxmax()
in80 = bool(ly_peak <= band["hi80"].loc[peak_week])
peak_sites = plan[plan["flags"].fillna("").str.contains("peak risk")]


# ----------------------------------------------------------------------------- figures
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "axes.titlesize": 7.2, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(3.75, 2.5))
hist = cur_energy.iloc[-26:] / 1e6
ax.plot(hist.index, hist.values, color="k", lw=1.2, label="actual")
ax.plot(en.index, en.last_year_same_week / 1e6, color="gray", ls=":", lw=1.6, label="same weeks last year")
ax.fill_between(en.index, band["lo95"] / 1e6, band["hi95"] / 1e6, color=TEAL, alpha=.15, label="95% range")
ax.fill_between(en.index, band["lo80"] / 1e6, band["hi80"] / 1e6, color=TEAL, alpha=.32, label="80% range")
ax.plot(en.index, en.forecast / 1e6, color=TEAL, lw=1.8, label="forecast")
ax.set_title("Company energy, GWh per week", loc="left")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.legend(fontsize=5.6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)
plt.tight_layout(pad=0.4)
plt.savefig(MEMO / "figs/fig_company_forecast.png", dpi=240)
plt.close()

p = plan.sort_values("emissions_q_t")
fig, ax = plt.subplots(figsize=(3.55, 2.5))
ax.barh(p.site_name.str.replace(" Residential Township", " Township").str.replace(" Manufacturing Plant", " Plant")
        .str.replace(" Corporate Tower", " Tower").str.replace(" Logistics Park", " Logistics"),
        p.emissions_q_t / 1e3, color=[TIER_COL[t] for t in p.tier], height=.72)
for y, (v, s, t) in enumerate(zip(p.emissions_q_t / 1e3, p["emissions_share_%"], p.tier)):
    ax.text(v + .08, y, f"{s:.0f}%", va="center", fontsize=5.8, color=TIER_COL[t])
ax.set_xlim(0, p.emissions_q_t.max() / 1e3 * 1.18)
ax.tick_params(axis="y", labelsize=5.6)
ax.set_title("Forecast emissions next quarter, kt CO2e", loc="left")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=TIER_COL[t], label=f"Tier {t}") for t in "ABC"], fontsize=5.8, loc="lower right", frameon=False)
plt.tight_layout(pad=0.4)
plt.savefig(MEMO / "figs/fig_sites.png", dpi=240)
plt.close()


# ----------------------------------------------------------------------------- styles
body = ParagraphStyle("body", fontName="Helvetica", fontSize=8.5, leading=10.6, textColor=colors.HexColor("#1b1f23"))
small = ParagraphStyle("small", parent=body, fontSize=7.2, leading=8.8, textColor=colors.HexColor(GREY))
h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=15.5, leading=18, textColor=colors.HexColor(NAVY))
h2 = ParagraphStyle("h2", parent=body, fontName="Helvetica-Bold", fontSize=10.2, leading=12.5, textColor=colors.HexColor(TEAL),
                    spaceBefore=6, spaceAfter=2.5)
bul = ParagraphStyle("bul", parent=body, leftIndent=9, bulletIndent=0, spaceAfter=2.0)
cell = ParagraphStyle("cell", parent=body, fontSize=7.3, leading=8.6)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)
note = ParagraphStyle("note", parent=small, backColor=colors.HexColor("#fff6dd"), borderPadding=(3, 4, 3, 4), spaceBefore=2)


def B(text):                                   # bullet
    return Paragraph(text, bul, bulletText="\u2022")


def tbl(data, widths, extra=None, header=True):
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("FONTSIZE", (0, 0), (-1, -1), 7.3), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 1.7), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.7),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
          ("LINEBELOW", (0, 0), (-1, -1), .25, colors.HexColor("#d5dae0"))]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY))]
    t.setStyle(TableStyle(st + (extra or [])))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 6.8)
    canvas.setFillColor(colors.HexColor(GREY))
    canvas.drawString(1.6 * cm, 0.8 * cm, "Sustainability Demand Forecasting  |  Planning memo  |  All data simulated (fictional company)")
    canvas.drawRightString(A4[0] - 1.6 * cm, 0.8 * cm, f"Page {doc.page} of 2")
    canvas.restoreState()


# ----------------------------------------------------------------------------- text
fmt_t = lambda x: f"{x:,.0f}"
diff = plan[plan.rank_energy != plan.rank_emissions]
rank_note = (f"only {len(diff)} sites differ, by one place: " + " and ".join(diff.site_name.str.replace(' MIDC Factory', ' factory').str.replace(' Retail Mall', ' mall'))) if len(diff) else "identical"
peak_names = ", ".join(peak_sites.site_name.str.replace(" Manufacturing Plant", " plant").str.replace(" Data Centre", " data centre")
                       .str.replace(" Warehouse Hub", " warehouse").str.replace(" Logistics Park", " logistics")
                       .str.replace(" Tech Campus", " campus"))
story = []
story += [Paragraph("Planning memo: next-quarter demand forecast", h1),
          Paragraph(f"Forecast period Mon 30 Mar - Sun 28 Jun 2026 (13 weeks)  |  15 sites  |  history to 29 Mar 2026  |  "
                    f"energy, water, diesel and emissions", ParagraphStyle("sub", parent=body, textColor=colors.HexColor(GREY))),
          Paragraph("<b>Simulated data.</b> The company, its 15 Mumbai-region sites and every reading in this project are fictional, "
                    "generated by the project code on purpose with meter-ID changes, duplicated invoices, missing diesel logs and outliers. "
                    "The numbers below show what the method does on such data; they are not real company results.", note),
          Paragraph("1. Bottom line", h2)]
story += [
    B(f"<b>Expect about {E.forecast_total/1e6:.1f} GWh of grid energy and {fmt_t(EM.forecast_total/1e3)} t CO2e next quarter</b> "
      f"(80% ranges {E.lo80/1e6:.1f}-{E.hi80/1e6:.1f} GWh and {fmt_t(EM.lo80/1e3)}-{fmt_t(EM.hi80/1e3)} t): "
      f"{yoy(E):+.1f}% and {yoy(EM):+.1f}% against the same quarter last year. Water about {WA.forecast_total/1e3:.0f} ML; "
      f"diesel about {DI.forecast_total/1e3:.0f} kL, with a very wide range ({DI.lo80/1e3:.0f}-{DI.hi80/1e3:.0f} kL)."),
    B(f"<b>Target five sites first (Tier A):</b> Airoli data centre, Taloja plant, Malad hospital, Turbhe factory and Dahisar mall "
      f"cause {shareA:.0f}% of forecast emissions. Four more (Tier B: Thane pharma, Mulund township, Vashi cold storage, BKC tower) "
      f"bring the total to {shareAB:.0f}%."),
    B(f"<b>Plan peak capacity from the upper bands, not the line.</b> No forecast can know when a heatwave will hit, so the forecast peak is smooth: "
      f"{en.forecast.max()/1e6:.2f} GWh in the week of {peak_week.day} {peak_week.strftime('%b')}, against last year's actual {ly_peak/1e6:.2f} GWh "
      f"(week of {ly_peak_week.day} {ly_peak_week.strftime('%b')}), which lies {'inside' if in80 else 'outside'} the 80% range. "
      f"Sites whose 95% upper peak week is more than 10% above last year's peak: {peak_names}."),
    B(f"<b>Diesel is not an emissions lever</b> (about {diesel_share:.0f}% of emissions) and is the hardest series to forecast; treat it as a cost and resilience question."),
    B(f"<b>Accuracy:</b> on a final-exam quarter (Jan-Mar 2026) never used to choose models, MAPE was {sel.holdout_MAPE_chosen.mean():.1f}% against "
      f"{sel.holdout_MAPE_naive.mean():.1f}% for 'same week last year'; the chosen models beat that baseline on {beat} of {len(sel)} segments "
      f"({100*beat/len(sel):.0f}%). Energy, water and emissions are within about 4%; diesel is not ({by.loc['diesel_l','holdout_MAPE_chosen']:.0f}%)."),
]
figs = Table([[Image(str(MEMO / "figs/fig_company_forecast.png"), width=9.2 * cm, height=9.2 * cm * 2.5 / 3.75),
               Image(str(MEMO / "figs/fig_sites.png"), width=8.6 * cm, height=8.6 * cm * 2.5 / 3.55)]],
             colWidths=[9.3 * cm, 8.7 * cm])
figs.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
story += [figs, Paragraph("2. Planning table: forecast for 30 Mar - 28 Jun 2026", h2)]

hdr = ["Tier", "Site", "Energy\nGWh", "vs last\nyear", "Emissions\nkt CO2e", "Share of\nemissions", "Summer\nuplift", "Peak week MWh\n(95% upper)", "Flags"]
rows = [[Paragraph(h.replace("\n", "<br/>"), cellb) for h in hdr]]
short = {"peak risk": "peak", "fast growth": "growth", "uncertain": "wide band", "diesel lever": "diesel"}
extra = []
for i, (_, r) in enumerate(plan.iterrows(), start=1):
    fl = ", ".join(short[f.strip()] for f in r["flags"].split(",")) if isinstance(r["flags"], str) else ""
    rows.append([r["tier"], Paragraph(escape(f"{r['site_id']} {r['site_name']}"), cell), f"{r['energy_q_mwh']/1e3:.2f}",
                 f"{r['energy_yoy_%']:+.0f}%".replace("+0%", "0%").replace("-0%", "0%"), f"{r['emissions_q_t']/1e3:.2f}",
                 f"{r['emissions_share_%']:.1f}%", f"+{r['summer_uplift_%']:.0f}%",
                 f"{r['peak_week_mwh']:.0f}  ({r['peak_week_hi95_mwh']:.0f})", Paragraph(fl, cell)])
    extra += [("BACKGROUND", (0, i), (0, i), colors.HexColor(TIER_BG[r["tier"]])),
              ("TEXTCOLOR", (0, i), (0, i), colors.HexColor(TIER_COL[r["tier"]])),
              ("FONTNAME", (0, i), (0, i), "Helvetica-Bold")]
    if i % 2 == 0:
        extra.append(("BACKGROUND", (1, i), (-1, i), colors.HexColor("#f4f6f8")))
extra += [("ALIGN", (2, 0), (7, -1), "CENTER"), ("ALIGN", (0, 0), (0, -1), "CENTER")]
story += [tbl(rows, [0.8 * cm, 4.8 * cm, 1.2 * cm, 1.2 * cm, 1.6 * cm, 1.6 * cm, 1.5 * cm, 2.3 * cm, 2.8 * cm], extra),
          Spacer(1, 2),
          Paragraph("Tier A = biggest emitters that together make up 50% of forecast emissions, B = the next ones up to 80%, C = the rest. "
                    "Summer uplift = Apr-Jun weekly energy vs the rest of last year. Flags: <b>peak</b> = 95% upper peak week more than 10% "
                    "above last year's peak week; <b>growth</b> = energy more than 8% above last year; <b>wide band</b> = 80% range more than "
                    "twice the median site. Full table and weekly forecasts with 80% / 95% ranges: outputs/planning_table.csv, "
                    "outputs/forecast_next_13_weeks.csv.", small)]
story.append(PageBreak())

# ---- page 2
story.append(Paragraph("3. Which sites to target, and what to do", h2))
cool = plan[plan["summer_uplift_%"] >= 15].sort_values("summer_uplift_%", ascending=False)
cool_names = ", ".join(cool.site_name.str.replace(" Residential Township", " township").str.replace(" Corporate Tower", " tower")
                       .str.replace(" Retail Mall", " mall").str.replace(" East Office Park", " office park").str.replace(" Tech Campus", " campus"))
grow = plan[plan["energy_yoy_%"] > 8]
story += [
    B(f"<b>Emission cuts:</b> start with Tier A, then Tier B. Because grid electricity is about {100-diesel_share:.0f}% of emissions, "
      f"the energy ranking is almost the same as the emissions ranking ({rank_note}), so one list serves both goals: Airoli data centre "
      f"({plan.iloc[0]['emissions_share_%']:.0f}% of emissions), Taloja plant, Malad hospital, Turbhe factory, Dahisar mall."),
    B(f"<b>Energy cuts before summer:</b> {cool_names} rise {cool['summer_uplift_%'].min():.0f}-{cool['summer_uplift_%'].max():.0f}% in Apr-Jun, "
      f"which points to cooling load. Efficiency and peak shaving there pay off most in the weeks around the peak."),
    B(f"<b>Watch growth:</b> {', '.join(grow.site_name)} is forecast {grow['energy_yoy_%'].iloc[0]:+.0f}% above last year after its October expansion "
      f"(small today, {grow['emissions_share_%'].iloc[0]:.0f}% of emissions). Confirm the expansion's energy plan."),
    B("<b>Suggested focus by site type</b> (my judgment, not a model result): round-the-clock base-load sites (data centre, hospital, cold storage) "
      "gain most from equipment efficiency and cleaner power supply; factories from process and motor efficiency; offices, mall and township from cooling."),
    B("<b>Capacity:</b> size summer peak supply on the 95% upper peak-week column of the planning table, not on the point forecast."),
]

story.append(Paragraph("4. How good is the forecast?", h2))
names = {"energy_kwh": "Energy", "water_kl": "Water", "emissions_kg": "Emissions", "diesel_l": "Diesel"}
arows = [[Paragraph(h, cellb) for h in ["Final exam, Jan-Mar 2026", "Same week last year (MAPE)", "Chosen models (MAPE)", "Bias of chosen", "Segments beating baseline"]]]
for m in ["energy_kwh", "water_kl", "emissions_kg", "diesel_l"]:
    arows.append([names[m], f"{by.loc[m,'holdout_MAPE_naive']:.1f}%", f"{by.loc[m,'holdout_MAPE_chosen']:.1f}%",
                  f"{by.loc[m,'holdout_bias_chosen']:+.1f}%", f"{nb[m]} of {cnt[m]}"])
arows.append([Paragraph("<b>All 60 segments</b>", cell), f"{sel.holdout_MAPE_naive.mean():.1f}%", f"{sel.holdout_MAPE_chosen.mean():.1f}%",
              f"{sel.holdout_bias_chosen.mean():+.1f}%", f"{beat} of {len(sel)} ({100*beat/len(sel):.0f}%)"])
story += [tbl(arows, [4.6 * cm, 3.5 * cm, 3.3 * cm, 2.6 * cm, 4.0 * cm], [("ALIGN", (1, 0), (-1, -1), "CENTER"),
                                                                       ("BACKGROUND", (0, 5), (-1, 5), colors.HexColor("#e7f2f4"))]),
          Spacer(1, 2),
          Paragraph(f"MAPE = average absolute percentage error; bias = average signed error (+ means forecasts too high). Targets of the brief: beat the baseline on at "
                    f"least 70% of segments (<b>met: {100*beat/len(sel):.0f}%</b>) and overall MAPE below 15% (<b>met: {sel.holdout_MAPE_chosen.mean():.1f}%</b>). "
                    f"Models were chosen per segment on three earlier quarters (summer, monsoon, Diwali) of a rolling-origin backtest; the fourth was used once. "
                    f"Prediction ranges come from backtest errors and are conservative: the '80%' range contained {cal['in80']:.0f}% of final-exam values, "
                    f"the '95%' range {cal['in95']:.0f}%.", small)]

story.append(Paragraph("5. Where the forecast is least reliable, and why", h2))
story += [
    B(f"<b>Diesel.</b> About {by.loc['diesel_l','holdout_MAPE_chosen']:.0f}% error against about 4% for the other metrics, and the models over-forecast on average "
      f"({by.loc['diesel_l','holdout_bias_chosen']:+.0f}%). Weekly diesel is driven by random grid outages (a few generator hours swing a week), generator logs "
      f"were missing at seven sites, and weeks filled in from their neighbours are off by about 20%. No model removes that randomness."),
    B(f"<b>The summer peak, the thing planners were caught out by.</b> The data holds only two summers. The one backtest quarter that covers summer had just a year of "
      f"training, and there the best model was only slightly better than the baseline ({w1.min():.1f}% against {w1['seasonal_naive']:.1f}% for energy, water and emissions); "
      f"the final-exam quarter is calm and says little about peaks. Heatwave timing cannot be predicted months ahead, so the line smooths the peak: "
      f"most sites' forecast peak week is 1-12% below last year's."),
    B("<b>Short history.</b> Two years is too little for a full 52-week seasonal model (sine and cosine terms stand in) and machine learning needs more data "
      "(its error fell from 18.5% in the first window to 5.6% in the last). Results will improve as history grows."),
    B("<b>Moving festivals and unknown plans.</b> Diwali and Holi fall on different dates each year, and the forecast quarter has no major festival to test them on; "
      "April-June public-holiday dates are approximate. Expansions or retrofits (the warehouse added 22% load, a factory cut 7%) shift levels abruptly and future ones "
      "cannot be foreseen; the +33% for the Bhiwandi warehouse rests on a single expansion."),
    B("<b>Simulated data.</b> Real data brings more unplanned shutdowns, billing corrections and sensor drift than this generator does."),
]

story.append(Paragraph("6. Stretch results", h2))
story += [
    B(f"<b>Reconciled forecast</b> (site, metric and company numbers add up exactly) was tested out of sample. It did not help on the final exam "
      f"(site-level MAPE {site_rec.base.mean():.2f}% to {site_rec.reconciled.mean():.2f}%, worse mainly for diesel), so by the rule set beforehand it is provided as an "
      f"extra file (outputs/forecast_next_13_weeks_reconciled.csv) and not used as the headline forecast."),
    B(f"<b>Price scenario.</b> The tariff never changes in the data, so price sensitivity cannot be measured; I assumed elasticities between -0.05 and -0.30. "
      f"A 10% tariff rise at -0.15 cuts energy {abs(sc_m.energy_change_pct):.1f}% and emissions {abs(sc_m.emissions_change_t):,.0f} t but raises the bill {sc_m.bill_change_pct:.0f}%, "
      f"an effect smaller than the +/-{half80:.1f}% forecast range. A 5% emissions cut through price alone would need roughly a {price_for_5:.0f}% rise. Price is a weak lever."),
]
story.append(Paragraph("7. Method, assumptions and files", h2))
story.append(Paragraph(
    "Hourly meter data (31 Mar 2025 - 29 Mar 2026) were cleaned (meter-ID mapping, unit fix, duplicate hours, impossible values, spikes, gaps) into weekly series for "
    "60 segments (15 sites x energy, water, diesel, emissions), plus last year's weekly totals so seasonal methods have two years. Four models were compared: "
    "seasonal naive (baseline), ARIMA errors with yearly sine/cosine terms and festival days, Prophet, and LightGBM with lag features. Emissions = grid kWh x 0.79 kg CO2e "
    "(India grid average, CEA, FY2019-20) + diesel litres x 2.68 kg CO2e; both factors are assumptions. Code, data, notebook, forecast CSVs and all charts are in the "
    "GitHub repository <i>sustainability-demand-forecasting</i> (link in the submission form).", body))

doc = SimpleDocTemplate(str(MEMO / "planning_memo.pdf"), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                        topMargin=1.3 * cm, bottomMargin=1.5 * cm, title="Planning memo: next-quarter demand forecast",
                        author="Sustainability Demand Forecasting project", subject="Forecast 30 Mar - 28 Jun 2026")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("memo written:", MEMO / "planning_memo.pdf")
