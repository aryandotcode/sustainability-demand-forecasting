#!/usr/bin/env python3
"""
evaluate_backtest.py - Part 6b: measure accuracy, choose the best model per segment, take the final exam.

RULES (written down before looking at the final window):
  * Metrics: MAPE (average % error, lower is better) and bias (average signed % error: + = forecast too high).
  * Candidates for "best model per segment": sarima_fourier, prophet, lightgbm. The seasonal naive model is the
    BENCHMARK they must beat, not a candidate. (A second rule that also lets naive win is reported as well.)
  * The best model of a segment = lowest average MAPE over windows 1-3 ONLY.
  * Window 4 (weeks 92-104) is the final exam: chosen model vs seasonal naive.
  * Success: chosen models beat naive on >= 70% of segments AND overall MAPE on window 4 < 15%.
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
import models as M  # noqa: E402

ROOT = M.ROOT
PROC = ROOT / "data" / "processed"
CHARTS = ROOT / "charts"
CANDIDATES = ["sarima_fourier", "prophet", "lightgbm"]
ALL = ["seasonal_naive"] + CANDIDATES
COLORS = {"seasonal_naive": "gray", "sarima_fourier": "tab:green", "prophet": "tab:blue", "lightgbm": "tab:orange"}
WINDOW_LABELS = {1: "W1 Apr-Jun 25\n(summer peak)", 2: "W2 Jul-Sep 25\n(monsoon)", 3: "W3 Oct-Dec 25\n(Diwali)",
                 4: "W4 Jan-Mar 26\n(FINAL EXAM)"}


def load():
    f = pd.read_csv(PROC / "backtest_forecasts.csv", parse_dates=["week_start"])
    f["ape"] = (f["forecast"] - f["actual"]).abs() / f["actual"] * 100
    f["pe"] = (f["forecast"] - f["actual"]) / f["actual"] * 100
    _, meta = M.load_weekly()
    f["metric"] = f["segment"].map(meta["metric"])
    f["site_id"] = f["segment"].map(meta["site_id"])
    return f, meta


def main():
    f, meta = load()
    m = f.groupby(["model", "segment", "window", "metric"]).agg(MAPE=("ape", "mean"), bias=("pe", "mean")).reset_index()
    m.to_csv(PROC / "backtest_metrics.csv", index=False)

    # ---- 1. average accuracy per model and window --------------------------------------------------
    by_window = m.groupby(["model", "window"])["MAPE"].mean().unstack().loc[ALL]
    by_window_metric = m.groupby(["model", "metric", "window"])["MAPE"].mean().unstack()
    print("Overall MAPE (%) by model and window (all 60 segments):")
    print(by_window.round(1).to_string(), "\n")

    # ---- 2. choose best model per segment using windows 1-3 only ---------------------------------
    val = m[m["window"] <= 3].groupby(["segment", "model"])["MAPE"].mean().unstack()
    chosen = val[CANDIDATES].idxmin(axis=1).rename("chosen_model")
    chosen_safe = val[ALL].idxmin(axis=1).rename("chosen_model_naive_allowed")

    # ---- 3. final exam: window 4 -----------------------------------------------------------------
    ho = m[m["window"] == 4].pivot(index="segment", columns="model", values="MAPE")
    ho_bias = m[m["window"] == 4].pivot(index="segment", columns="model", values="bias")
    sel = pd.DataFrame({"chosen_model": chosen, "chosen_model_naive_allowed": chosen_safe})
    sel["metric"] = meta["metric"]
    sel["site_id"] = meta["site_id"]
    for c in ALL:
        sel[f"val_MAPE_{c}"] = val[c]
    sel["holdout_MAPE_naive"] = ho["seasonal_naive"]
    sel["holdout_MAPE_chosen"] = [ho.loc[s, c] for s, c in chosen.items()]
    sel["holdout_bias_chosen"] = [ho_bias.loc[s, c] for s, c in chosen.items()]
    sel["holdout_MAPE_chosen_naive_allowed"] = [ho.loc[s, c] for s, c in chosen_safe.items()]
    sel["beats_naive"] = sel["holdout_MAPE_chosen"] < sel["holdout_MAPE_naive"]
    sel["beats_naive_naive_allowed"] = sel["holdout_MAPE_chosen_naive_allowed"] < sel["holdout_MAPE_naive"]
    sel.to_csv(PROC / "model_selection.csv")

    print("Best model chosen per segment (windows 1-3):")
    print(pd.crosstab(sel["metric"], sel["chosen_model"]).to_string(), "\n")

    print("FINAL EXAM (window 4)")
    summary = {
        "overall MAPE: seasonal naive": sel["holdout_MAPE_naive"].mean(),
        "overall MAPE: chosen models": sel["holdout_MAPE_chosen"].mean(),
        "overall bias: chosen models": sel["holdout_bias_chosen"].mean(),
        "segments where chosen beats naive (%)": 100 * sel["beats_naive"].mean(),
        "segments where chosen beats naive, naive allowed as a choice (%)": 100 * sel["beats_naive_naive_allowed"].mean(),
        "overall MAPE, naive allowed as a choice": sel["holdout_MAPE_chosen_naive_allowed"].mean(),
    }
    for k, v in summary.items():
        print(f"  {k:70s} {v:6.1f}")
    for c in CANDIDATES:
        print(f"  (one model for everything) {c:15s} overall MAPE {ho[c].mean():5.1f}%   beats naive on "
              f"{100 * (ho[c] < ho['seasonal_naive']).mean():4.0f}% of segments")
    print()
    by_metric = sel.groupby("metric").agg(n=("beats_naive", "size"), naive_MAPE=("holdout_MAPE_naive", "mean"),
                                          chosen_MAPE=("holdout_MAPE_chosen", "mean"),
                                          chosen_bias=("holdout_bias_chosen", "mean"),
                                          pct_beats_naive=("beats_naive", lambda x: 100 * x.mean()))
    print(by_metric.round(1).to_string(), "\n")

    # company-level energy: add up the 15 sites' forecasts (chosen model) vs add up actuals
    w4 = f[(f["window"] == 4) & (f["metric"] == "energy_kwh")]
    tot_rows = []
    for name, picker in [("seasonal_naive", lambda s: "seasonal_naive"), ("chosen", lambda s: chosen[s])]:
        part = w4[[picker(s) == mm for s, mm in zip(w4["segment"], w4["model"])]]
        g = part.groupby("week_start")[["forecast", "actual"]].sum()
        tot_rows.append((name, (np.abs(g.forecast - g.actual) / g.actual * 100).mean(),
                         ((g.forecast - g.actual) / g.actual * 100).mean()))
    print("Total company energy, window 4 (sum of the 15 sites):")
    for n, a, b in tot_rows:
        print(f"  {n:15s} MAPE {a:4.1f}%   bias {b:+4.1f}%")

    pd.Series(summary).rename("value").to_csv(PROC / "backtest_summary.csv")
    by_window.to_csv(PROC / "backtest_mape_by_window.csv")
    by_metric.to_csv(PROC / "holdout_by_metric.csv")
    make_charts(f, m, sel, chosen, by_window_metric, meta)


# ============================================================================================ charts
def make_charts(f, m, sel, chosen, by_window_metric, meta):
    # --- chart 06: MAPE and bias by window and model -----------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    groups = [("energy, water, emissions (45 segments)", m["metric"] != "diesel_l"),
              ("diesel (15 segments)", m["metric"] == "diesel_l")]
    x = np.arange(4)
    for a, (title, mask) in zip(ax[:2], groups):
        for i, mod in enumerate(ALL):
            v = m[mask & (m["model"] == mod)].groupby("window")["MAPE"].mean().values
            a.bar(x + i * 0.2 - 0.3, v, 0.2, color=COLORS[mod], label=mod)
        a.set_xticks(x)
        a.set_xticklabels([WINDOW_LABELS[w] for w in range(1, 5)], fontsize=8)
        a.set_title(f"MAPE (%) - {title}", fontsize=10)
        a.legend(fontsize=8)
    for i, mod in enumerate(ALL):
        v = m[m["model"] == mod].groupby("window")["bias"].mean().values
        ax[2].bar(x + i * 0.2 - 0.3, v, 0.2, color=COLORS[mod], label=mod)
    ax[2].axhline(0, color="k", lw=.8)
    ax[2].set_xticks(x)
    ax[2].set_xticklabels([WINDOW_LABELS[w] for w in range(1, 5)], fontsize=8)
    ax[2].set_title("Bias (%) - all 60 segments (+ = forecast too high)", fontsize=10)
    fig.suptitle("Rolling-origin backtest: how wrong is each model, quarter by quarter?", fontsize=12)
    plt.tight_layout()
    plt.savefig(CHARTS / "06_backtest_mape_by_window.png", dpi=110)
    plt.close()

    # --- chart 07: chosen models + final exam scatter ---------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    ct = pd.crosstab(sel["metric"], sel["chosen_model"]).reindex(columns=CANDIDATES, fill_value=0)
    bottom = np.zeros(len(ct))
    for c in CANDIDATES:
        ax[0].bar(ct.index, ct[c], bottom=bottom, color=COLORS[c], label=c)
        bottom += ct[c].values
    ax[0].set_title("Which model was chosen? (15 segments per metric)")
    ax[0].set_ylim(0, 19)
    ax[0].legend(ncol=3, loc="upper center", fontsize=9)
    mcol = {"energy_kwh": "tab:red", "water_kl": "tab:cyan", "diesel_l": "tab:brown", "emissions_kg": "tab:green"}
    for met, g in sel.groupby("metric"):
        ax[1].scatter(g["holdout_MAPE_naive"], g["holdout_MAPE_chosen"], s=40, color=mcol[met], label=met, alpha=.8)
    lim = [0.8, max(sel["holdout_MAPE_naive"].max(), sel["holdout_MAPE_chosen"].max()) * 1.15]
    ax[1].plot(lim, lim, "k--", lw=1)
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlim(lim)
    ax[1].set_ylim(lim)
    ax[1].set_xlabel("final exam MAPE (%): seasonal naive")
    ax[1].set_ylabel("final exam MAPE (%): chosen model")
    ax[1].set_title("Final exam, one dot per segment: below the line = beats the baseline")
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(CHARTS / "07_best_model_and_final_exam.png", dpi=110)
    plt.close()

    # --- chart 08: actual vs forecasts across all four windows ---------------------------------------
    wide, _ = M.load_weekly()
    picks = [("S03|energy_kwh", "S03 BKC office tower - energy (MWh/week)", 1e3),
             ("S06|energy_kwh", "S06 Taloja factory - energy (MWh/week)", 1e3),
             ("S10|diesel_l", "S10 Kalyan logistics - diesel (litres/week)", 1)]
    fig, ax = plt.subplots(3, 1, figsize=(13, 11))
    for a, (seg, title, div) in zip(ax, picks):
        a.plot(wide.index, wide[seg] / div, color="k", lw=1.6, label="actual")
        for w in range(1, 5):
            for mod, ls, lw in [("seasonal_naive", ":", 1.6), (chosen[seg], "-", 2.0)]:
                g = f[(f["segment"] == seg) & (f["window"] == w) & (f["model"] == mod)]
                a.plot(g["week_start"], g["forecast"] / div, color=COLORS[mod], ls=ls, lw=lw,
                       label=(f"{mod}" + (" (chosen)" if mod == chosen[seg] else "")) if w == 1 else None)
        a.axvspan(wide.index[91], wide.index[-1] + pd.Timedelta(days=6), color="yellow", alpha=.12)
        a.text(wide.index[92], a.get_ylim()[1], " final exam", va="top", fontsize=8)
        a.set_title(title, loc="left")
        a.legend(fontsize=8, loc="lower left", ncol=3)
        a.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    fig.suptitle("Backtest: every 13-week forecast made from the end of weeks 52 / 65 / 78 / 91", fontsize=12)
    plt.tight_layout()
    plt.savefig(CHARTS / "08_backtest_actual_vs_forecast.png", dpi=110)
    plt.close()


if __name__ == "__main__":
    main()
