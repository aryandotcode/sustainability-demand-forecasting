#!/usr/bin/env python3
"""
reconcile.py - Part 8a (stretch): a RECONCILED forecast = every number adds up.

Two kinds of "adding up" are enforced at the same time:
   (1) sites -> company:   sum of the 15 site forecasts = company total forecast, for each metric
   (2) metrics -> emissions: site emissions = 0.79 x site energy + 2.68 x site diesel   (emission factors from clean_data.py)

How: we forecast the 4 company-total series ALSO with their own models (so there is a second opinion at the top
level), stack them with the 60 site series (64 series), and then move each week's 64 forecasts the smallest
possible (variance-weighted) distance until all 19 adding-up rules hold exactly:

        y_reconciled = y_base - W A' (A W A')^-1 A y_base          A = rules matrix (A y = 0), W = diag(variances)

A series we trust more (small past error) moves less. Variance of series i = (relative error scale_i x forecast_i)^2.

RULES (written down before running):
  * Out-of-sample test: models for the totals and all error scales come from backtest windows 1-3 only;
    the final exam (window 4) then compares BASE vs RECONCILED forecasts on the 60 site series.
  * Adopt the reconciled forecast as the headline forecast if its final-exam MAPE on the 60 site series is not worse
    than the base forecast by more than 0.1 percentage points (coherent numbers are worth that much). Otherwise the
    base forecast stays the headline and the reconciled file is an extra. Either way the numbers are reported.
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
import final_forecast as F  # noqa: E402
import models as M  # noqa: E402

ROOT = M.ROOT
PROC, OUT, CH = ROOT / "data/processed", ROOT / "outputs", ROOT / "charts"
METRICS = ["energy_kwh", "water_kl", "diesel_l", "emissions_kg"]
TOTAL = {m: f"ALL|{m}" for m in METRICS}
TOTAL_CANDIDATES = {"sarima_fourier": M.sarima_fourier, "prophet": M.prophet_model}   # (LightGBM needs many series)
ORIGINS = [52, 65, 78, 91]


def rules_matrix(cols):
    idx = {c: i for i, c in enumerate(cols)}
    rows = []
    for m in METRICS:                                           # (1) company total = sum of sites
        r = np.zeros(len(cols))
        r[idx[TOTAL[m]]] = 1
        for c in cols:
            if c.endswith("|" + m) and not c.startswith("ALL"):
                r[idx[c]] -= 1
        rows.append(r)
    for s in sorted({c.split("|")[0] for c in cols if not c.startswith("ALL")}):   # (2) emissions identity per site
        r = np.zeros(len(cols))
        r[idx[f"{s}|emissions_kg"]] = 1
        r[idx[f"{s}|energy_kwh"]] = -C.EF_GRID
        r[idx[f"{s}|diesel_l"]] = -C.EF_DIESEL
        rows.append(r)
    return np.array(rows)                                       # company emissions identity follows from these


def reconcile(yhat, scale, A):
    """yhat: (weeks x series) base forecasts; scale: relative error scale per series."""
    out = np.empty_like(yhat)
    for t in range(len(yhat)):
        y = yhat[t]
        w = (scale * y) ** 2
        AW = A * w
        out[t] = y - AW.T @ np.linalg.solve(AW @ A.T, A @ y)
    return out


def mape_cols(actual, pred):
    return (np.abs(pred - actual) / actual * 100).mean(axis=0)


def coherence_gap(frame, cols):
    """largest |rule violation| as % of the series it concerns."""
    A = rules_matrix(cols)
    return float(np.max(np.abs(frame @ A.T) / np.abs(frame[:, [cols.index(TOTAL['energy_kwh'])]]) * 100))


def total_forecasts(tot, origin, cal, which, fut=None):
    """Forecast the 4 total series from `origin` weeks of history with the models in `which`."""
    train = tot.iloc[:origin]
    fut = tot.index[origin:origin + M.HORIZON] if fut is None else fut
    return {name: M.MODELS[name](train, fut, cal=cal) for name in which}


def main():
    wide, meta = M.load_weekly()
    cal = M.calendar_features(wide.index.append(wide.index[-1] + pd.to_timedelta(7 * np.arange(1, 14), unit="D")))
    tot = pd.DataFrame({TOTAL[m]: wide[[c for c in wide.columns if c.endswith("|" + m)]].sum(axis=1) for m in METRICS})
    allw = pd.concat([wide, tot], axis=1)
    cols = list(allw.columns)
    A = rules_matrix(cols)
    print(f"series: {len(cols)}   adding-up rules: {len(A)}")
    print("max rule violation in the ACTUAL data (should be ~0):",
          f"{np.max(np.abs(allw.values @ A.T) / allw.values[:, [cols.index(TOTAL['energy_kwh'])]]):.1e}")

    bt = pd.read_csv(PROC / "backtest_forecasts.csv", parse_dates=["week_start"])
    part6 = pd.read_csv(PROC / "model_selection.csv", index_col=0)["chosen_model"]

    # ---- base forecasts of the totals for every backtest window (independent top-level models) -----------
    tot_bt = {}
    for o in ORIGINS:
        base = total_forecasts(tot, o, cal, list(TOTAL_CANDIDATES))
        act = tot.iloc[o:o + 13]
        for name, f in base.items():
            for c in tot.columns:
                tot_bt[(o, name, c)] = (f[c].values, act[c].values)
    tot_err = pd.DataFrame([dict(origin=o, model=n, series=c, mape=np.mean(np.abs(f - a) / a * 100),
                                 logerr=np.log(a / f)) for (o, n, c), (f, a) in tot_bt.items()])
    tot_val = tot_err[tot_err["origin"] < 91].groupby(["series", "model"])["mape"].mean().unstack()
    tot_choice_val = tot_val.idxmin(axis=1)                      # chosen on windows 1-3
    print("\ntotal-series models chosen on windows 1-3:", tot_choice_val.to_dict())

    # ---- error scales from windows 1-3 ----------------------------------------------------------------
    et = F.error_table(bt, part6, [1, 2, 3], meta)
    s_site = et.groupby("segment")["s"].first()
    s_tot = {}
    for c in tot.columns:
        e = np.concatenate([np.log(tot_bt[(o, tot_choice_val[c], c)][1] / tot_bt[(o, tot_choice_val[c], c)][0])
                            for o in ORIGINS[:3]])
        s_tot[c] = float(np.sqrt(np.mean(e ** 2)))
    scale = np.array([s_site[c] if c in s_site.index else s_tot[c] for c in cols])
    print("relative error scale of the total series (%):", {k: round(100 * v, 1) for k, v in s_tot.items()})

    # ---- FINAL EXAM: window 4, base vs reconciled ----------------------------------------------------------
    w4 = bt[(bt["window"] == 4) & (bt["model"] == bt["segment"].map(part6))]
    site_base = w4.pivot(index="week_start", columns="segment", values="forecast")[wide.columns]
    fut4 = site_base.index
    base_mat = pd.concat([site_base, pd.DataFrame({c: tot_bt[(91, tot_choice_val[c], c)][0] for c in tot.columns},
                                                  index=fut4)], axis=1)[cols].values
    actual4 = allw.iloc[91:104][cols].values
    rec = reconcile(base_mat, scale, A)
    gap_base = np.max(np.abs(base_mat @ A.T) / base_mat[:, [cols.index(TOTAL['energy_kwh'])]] * 100)
    gap_rec = np.max(np.abs(rec @ A.T) / rec[:, [cols.index(TOTAL['energy_kwh'])]] * 100)

    m_base, m_rec = mape_cols(actual4, base_mat), mape_cols(actual4, rec)
    res = pd.DataFrame({"series": cols, "base": m_base, "reconciled": m_rec})
    res["metric"] = [c.split("|")[1] for c in cols]
    res["level"] = ["company" if c.startswith("ALL") else "site" for c in cols]
    sites = res[res["level"] == "site"]
    print("\nFINAL EXAM (window 4) - MAPE %")
    print(f"  60 site series: base {sites['base'].mean():.2f}  reconciled {sites['reconciled'].mean():.2f}")
    print(sites.groupby("metric")[["base", "reconciled"]].mean().round(2).to_string())
    bu = np.array([site_base[[c for c in wide.columns if c.endswith('|' + m)]].sum(axis=1).values for m in METRICS]).T
    act_tot = tot.iloc[91:104][[TOTAL[m] for m in METRICS]].values
    comp = pd.DataFrame({
        "bottom-up (sum of sites)": mape_cols(act_tot, bu),
        "direct total model": [res.loc[res.series == TOTAL[m], "base"].iloc[0] for m in METRICS],
        "reconciled": [res.loc[res.series == TOTAL[m], "reconciled"].iloc[0] for m in METRICS]}, index=METRICS)
    print("\nCompany totals, MAPE %:\n", comp.round(2).to_string())
    print(f"\nbiggest rule violation, % of company energy: base {gap_base:.3f}   reconciled {gap_rec:.2e}")
    pd.concat([sites.groupby("metric")[["base", "reconciled"]].mean().assign(level="site series"),
               comp.rename(columns={"direct total model": "base"}).assign(level="company total")[["base", "reconciled", "level"]]
               .join(comp[["bottom-up (sum of sites)"]])]).to_csv(PROC / "reconciliation_final_exam.csv")
    adopt = bool(sites["reconciled"].mean() <= sites["base"].mean() + 0.1)
    print(f"\nRULE -> adopt reconciled as the headline forecast: {adopt}")

    # ---- FINAL forecast for the next 13 weeks -------------------------------------------------------------
    chosen_final = pd.read_csv(PROC / "final_model_choice.csv", index_col=0)["final_model"]
    wk = pd.read_csv(OUT / "forecast_next_13_weeks.csv", parse_dates=["week_start"])
    future = pd.DatetimeIndex(sorted(wk["week_start"].unique()))
    site_f = wk.pivot(index="week_start", columns="segment", values="forecast")[wide.columns]
    tot_val_all = tot_err.groupby(["series", "model"])["mape"].mean().unstack()
    tot_choice = tot_val_all.idxmin(axis=1)
    tf = total_forecasts(tot, 104, cal, list(TOTAL_CANDIDATES), fut=future)
    tot_f = pd.DataFrame({c: tf[tot_choice[c]][c].values for c in tot.columns}, index=future)
    s_site_all = F.error_table(bt, chosen_final, [1, 2, 3, 4], meta).groupby("segment")["s"].first()
    s_tot_all = {c: float(np.sqrt(np.mean(np.concatenate(
        [np.log(tot_bt[(o, tot_choice[c], c)][1] / tot_bt[(o, tot_choice[c], c)][0]) for o in ORIGINS]) ** 2)))
        for c in tot.columns}
    scale_all = np.array([s_site_all[c] if c in s_site_all.index else s_tot_all[c] for c in cols])
    base_f = pd.concat([site_f, tot_f], axis=1)[cols]
    rec_f = pd.DataFrame(reconcile(base_f.values, scale_all, A), index=future, columns=cols)
    chg = (rec_f / base_f - 1) * 100
    print("\nFINAL FORECAST: how much did reconciling move each series? (%)  max abs:",
          f"sites {chg[wide.columns].abs().values.max():.2f}, company totals {chg[tot.columns].abs().values.max():.2f}")
    print("company quarter totals, bottom-up vs direct vs reconciled (GWh / kt / ML / kL):")
    for m in METRICS:
        scale_u = 1e6 if m == "energy_kwh" else 1e6 if m == "emissions_kg" else 1e3
        bu_q = base_f[[c for c in wide.columns if c.endswith("|" + m)]].sum().sum()
        print(f"  {m:13s} bottom-up {bu_q / scale_u:8.2f}  direct {base_f[TOTAL[m]].sum() / scale_u:8.2f}  "
              f"reconciled {rec_f[TOTAL[m]].sum() / scale_u:8.2f}")

    # weekly file with bands (site bands keep their relative width; totals use their own backtest error scale)
    rows = []
    for c in cols:
        site = not c.startswith("ALL")
        for i, ws in enumerate(future):
            if site:
                b = wk[(wk["segment"] == c) & (wk["week_start"] == ws)].iloc[0]
                r = rec_f[c].iloc[i] / base_f[c].iloc[i]
                lo80, hi80, lo95, hi95 = b["lo80"] * r, b["hi80"] * r, b["lo95"] * r, b["hi95"] * r
            else:
                z = {"lo95": -1.96, "lo80": -1.2816, "hi80": 1.2816, "hi95": 1.96}
                lo80, hi80, lo95, hi95 = [rec_f[c].iloc[i] * np.exp(s_tot_all[c] * z[k]) for k in ("lo80", "hi80", "lo95", "hi95")]
            rows.append(dict(series=c, level="site" if site else "company", metric=c.split("|")[1],
                             week_start=ws.date(), base_forecast=base_f[c].iloc[i], reconciled_forecast=rec_f[c].iloc[i],
                             change_pct=chg[c].iloc[i], lo80=lo80, hi80=hi80, lo95=lo95, hi95=hi95))
    out = pd.DataFrame(rows).round(2)
    out.to_csv(OUT / "forecast_next_13_weeks_reconciled.csv", index=False)
    rec_f.to_csv(PROC / "reconciled_point_forecast.csv")

    # chart 12
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    g = sites.groupby("metric")[["base", "reconciled"]].mean().reindex(METRICS)
    x = np.arange(4)
    ax[0].bar(x - .2, g["base"], .4, color="gray", label="base (before)")
    ax[0].bar(x + .2, g["reconciled"], .4, color="tab:blue", label="reconciled")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(["energy", "water", "diesel", "emissions"])
    ax[0].set_title("Final exam MAPE (%): site series", loc="left")
    ax[0].legend()
    w = .27
    for k, (col, color) in enumerate([("bottom-up (sum of sites)", "tab:orange"), ("direct total model", "gray"),
                                      ("reconciled", "tab:blue")]):
        ax[1].bar(x + (k - 1) * w, comp[col], w, color=color, label=col)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(["energy", "water", "diesel", "emissions"])
    ax[1].set_title("Final exam MAPE (%): company totals", loc="left")
    ax[1].legend(fontsize=8)
    fig.suptitle("Reconciliation: does making the numbers add up cost (or add) accuracy?", fontsize=12)
    plt.tight_layout()
    plt.savefig(CH / "12_reconciliation_final_exam.png", dpi=110)
    plt.close()
    return adopt


if __name__ == "__main__":
    main()
