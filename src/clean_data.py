#!/usr/bin/env python3
"""
clean_data.py  -  Part 3: raw messy data  ->  clean weekly series (60 segments x 104 weeks)

Steps (each step is logged to data/processed/cleaning_log.csv):
  1. Map every meter_id to its site + metric using meter_register.csv (old & new meters -> one series)
  2. Convert units to one standard (water in kL, energy in kWh, diesel in litres)
  3. Remove duplicate hours (old + new meter reporting at the same time) - keep the NEW meter
  4. Mark impossible values as missing: negatives, zeros, empty readings
  5. Detect spikes (outliers) and mark them missing
  6. Put every series on a full hourly grid so gaps become visible; fill very short gaps
  7. Aggregate to Monday-start WEEKS; scale up weeks that are partly missing, and
     impute weeks that are mostly missing using the median of the 8 nearest valid weeks
  8. Add the prior-year weekly totals (FY24-25) in front -> 104 weeks per series
  9. Compute emissions  = energy x grid factor + diesel x diesel factor
 10. Check the result against the monthly invoices
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# ---- assumptions (written in the README / memo too) -------------------------------------
EF_GRID = 0.79      # kg CO2e per kWh  (India grid average, CEA CO2 Baseline Database, FY2019-20)
EF_DIESEL = 2.68    # kg CO2e per litre of diesel (commonly used standard value)
STD_UNIT = {"energy_kwh": "kWh", "water_kl": "kL", "diesel_l": "L", "emissions_kg": "kgCO2e"}
UNIT_FIX = {("water_kl", "L"): 1e-3}          # (metric, unit found) -> multiply by this to get standard
SPIKE_RATIO = 3.5                             # energy/water: value > 3.5 x typical for that hour of week
DIESEL_CAP_MULT = 1.5                         # diesel: value > 1.5 x the site's 99.5th percentile
MIN_COVERAGE = 0.70                           # a week needs >= 70% of its hours to be trusted
MAX_FILL_HOURS = 3                            # interpolate hourly gaps up to this length


def log_add(log, step, what, n):
    n = float(n) if isinstance(n, (float, np.floating)) else int(n)
    log.append({"step": step, "what": what, "count": n})
    print(f"  [{step}] {what}: {n:,}")


# ============================================================================== 1-5: hourly
def clean_hourly(raw, register, log):
    raw = raw.copy()
    raw["timestamp"] = pd.to_datetime(raw["timestamp"])
    log_add(log, 0, "raw rows", len(raw))

    # 1. meter ids -> site + metric ------------------------------------------------------
    reg = register.copy()
    known = reg.set_index("meter_id")[["site_id", "metric"]]
    chk = raw.join(known, on="meter_id", rsuffix="_reg")
    mismatch = (chk["site_id"] != chk["site_id_reg"]) | (chk["metric"] != chk["metric_reg"])
    log_add(log, 1, "distinct meter_ids in raw data", raw["meter_id"].nunique())
    log_add(log, 1, "distinct (site, metric) series after mapping", raw.groupby(["site_id", "metric"]).ngroups)
    log_add(log, 1, "rows whose meter_id does not match the register", mismatch.sum())
    raw["is_new_meter"] = raw["meter_id"].isin(reg.loc[reg["replaces_meter_id"].notna(), "meter_id"]).astype(int)

    # 2. units ----------------------------------------------------------------------------
    factor = pd.Series([UNIT_FIX.get((m, u), 1.0) for m, u in zip(raw["metric"], raw["unit"])], index=raw.index)
    log_add(log, 2, "rows converted to the standard unit (e.g. litres -> kL)", (factor != 1.0).sum())
    raw["value"] = raw["value"] * factor
    raw["unit"] = raw["metric"].map(STD_UNIT)

    # 3. duplicate hours (old and new meter overlap) --------------------------------------
    raw = raw.sort_values(["site_id", "metric", "timestamp", "is_new_meter"])
    before = len(raw)
    raw = raw.drop_duplicates(["site_id", "metric", "timestamp"], keep="last")
    log_add(log, 3, "duplicate hour rows removed (kept the new meter)", before - len(raw))

    # 4. impossible values -> missing ------------------------------------------------------
    log_add(log, 4, "negative readings set to missing", (raw["value"] < 0).sum())
    log_add(log, 4, "zero readings set to missing", (raw["value"] == 0).sum())
    log_add(log, 4, "empty readings already missing", raw["value"].isna().sum())
    raw.loc[raw["value"] <= 0, "value"] = np.nan

    # full hourly grid per series: absent rows become visible gaps
    grid = pd.date_range(raw["timestamp"].min().normalize(), periods=52 * 168, freq="h")
    series = {}
    for (sid, metric), g in raw.groupby(["site_id", "metric"]):
        series[(sid, metric)] = g.set_index("timestamp")["value"].reindex(grid)
    missing_rows = sum(s.isna().sum() for s in series.values())
    log_add(log, 4, "hours missing on the full grid (absent rows + empty + removed)", missing_rows)

    # 5. spikes -----------------------------------------------------------------------------
    n_spike = 0
    how = grid.dayofweek * 24 + grid.hour
    for (sid, metric), s in series.items():
        if metric == "diesel_l":
            # generator outages are REAL high values, so use a physical cap per site instead
            cap = DIESEL_CAP_MULT * s.quantile(0.995)
            bad = s > cap
        else:
            typical = s.groupby(how).transform("median")          # typical value for that hour of week
            bad = (s / typical) > SPIKE_RATIO
        n_spike += int(bad.sum())
        s[bad] = np.nan
    log_add(log, 5, "spikes set to missing", n_spike)

    # 6. fill only very short gaps --------------------------------------------------------
    filled = 0
    for key, s in series.items():
        before = s.isna().sum()
        series[key] = s.interpolate(limit=MAX_FILL_HOURS, limit_area="inside")
        filled += before - series[key].isna().sum()
    log_add(log, 6, f"hours filled by interpolation (gaps <= {MAX_FILL_HOURS} h)", filled)
    return series, grid


# ============================================================================== 7: weekly
def to_weekly(series, grid, log):
    weeks = grid.to_period("W-SUN").start_time            # Monday of each hour's week
    rows = []
    for (sid, metric), s in series.items():
        g = s.groupby(weeks)
        obs, total = g.count(), g.sum()
        cov = obs / 168.0
        value = np.where(cov >= MIN_COVERAGE, total / cov.replace(0, np.nan), np.nan)
        for w, v, c in zip(total.index, value, cov.values):
            rows.append((sid, metric, w, v, c))
    wk = pd.DataFrame(rows, columns=["site_id", "metric", "week_start", "value", "coverage"])
    wk["source"] = "meter"
    log_add(log, 7, "weekly values scaled up (week partly missing, coverage 70-99%)",
            ((wk["coverage"] < 0.9999) & wk["value"].notna()).sum())
    log_add(log, 7, "weekly values missing (coverage < 70%) -> to be imputed", wk["value"].isna().sum())
    return wk


def fill_weekly(df, log):
    """Fill NaN weeks in the 104-week table (52 prior-year + 52 current) per site/metric.
    Method: median of the 8 nearest valid weeks in the SAME year.
    (We tested 'same week of the other year x ratio' too: worse, because Diwali/Holi move between
     years and diesel outages are random. A local median is simple and robust.)"""
    df = df.sort_values(["site_id", "metric", "week_start"]).reset_index(drop=True)
    df["is_imputed"] = df["value"].isna()
    n_fill = n_lin = 0
    for (sid, metric), g in df.groupby(["site_id", "metric"]):
        v = g["value"].to_numpy(dtype=float).copy()
        orig = v.copy()
        for i in np.nonzero(np.isnan(orig))[0]:
            lo, hi = (0, 52) if i < 52 else (52, 104)
            cand = [j for j in range(lo, hi) if j != i and not np.isnan(orig[j])]
            if not cand:
                continue
            near = sorted(cand, key=lambda j: abs(j - i))[:8]
            v[i] = np.median(orig[near])
            n_fill += 1
        still = np.isnan(v)
        if still.any():                                   # fallback: straight line
            v = pd.Series(v).interpolate(limit_direction="both").to_numpy()
            n_lin += int(still.sum())
        df.loc[g.index, "value"] = v
    log_add(log, 7, "weeks imputed with the median of the 8 nearest valid weeks", n_fill)
    log_add(log, 7, "weeks imputed with straight-line fallback", n_lin)
    return df


# ============================================================================== 8-9
def build_weekly_table(raw_dir, log):
    raw_dir = Path(raw_dir)
    raw = pd.read_csv(raw_dir / "meter_readings_raw.csv.gz")
    register = pd.read_csv(raw_dir / "meter_register.csv")
    series, grid = clean_hourly(raw, register, log)
    cur = to_weekly(series, grid, log)

    prior = pd.read_csv(raw_dir / "prior_year_weekly_totals.csv", parse_dates=["week_start"])
    prior = prior[["site_id", "metric", "week_start", "value"]].assign(coverage=np.where(prior["value"].isna(), 0.0, 1.0),
                                                                       source="prior_year_billing")
    log_add(log, 8, "prior-year weekly values missing (to be imputed)", prior["value"].isna().sum())

    both = pd.concat([prior, cur], ignore_index=True)
    both = fill_weekly(both, log)

    # 9. emissions -----------------------------------------------------------------------
    p = both.pivot_table(index=["site_id", "week_start"], columns="metric", values="value").reset_index()
    flags = both.pivot_table(index=["site_id", "week_start"], columns="metric", values="is_imputed", aggfunc="max")
    em = p[["site_id", "week_start"]].copy()
    em["metric"] = "emissions_kg"
    em["value"] = p["energy_kwh"] * EF_GRID + p["diesel_l"] * EF_DIESEL
    em = em.merge((flags["energy_kwh"] | flags["diesel_l"]).rename("is_imputed").reset_index(),
                  on=["site_id", "week_start"])
    em["coverage"] = np.nan
    em["source"] = np.where(em["week_start"] < cur["week_start"].min(), "prior_year_billing", "meter")
    out = pd.concat([both, em], ignore_index=True)

    out["unit"] = out["metric"].map(STD_UNIT)
    out["segment"] = out["site_id"] + "|" + out["metric"]
    out = out.sort_values(["segment", "week_start"]).reset_index(drop=True)
    out["week_no"] = out.groupby("segment").cumcount() + 1
    out["value"] = out["value"].round(3)
    out["coverage"] = out["coverage"].round(3)
    cols = ["segment", "site_id", "metric", "week_no", "week_start", "value", "unit", "source",
            "coverage", "is_imputed"]
    log_add(log, 9, "segments in final table (site x metric)", out["segment"].nunique())
    log_add(log, 9, "weeks per segment", out.groupby("segment").size().iloc[0])
    log_add(log, 9, "weekly values that are imputed", out["is_imputed"].sum())
    return out[cols], series, grid


# ============================================================================== 10 invoices
def check_against_invoices(series, grid, raw_dir):
    """Compare monthly totals from the cleaned hourly series with the (de-duplicated) invoices."""
    inv = pd.read_csv(Path(raw_dir) / "monthly_invoices_raw.csv")
    inv = inv.sort_values("issue_date").drop_duplicates("invoice_id", keep="last")   # latest re-issue wins
    util = {"electricity": "energy_kwh", "water": "water_kl", "diesel": "diesel_l"}
    inv["metric"] = inv["utility"].map(util)
    per = pd.PeriodIndex(grid, freq="M")
    rows = []
    for (sid, metric), s in series.items():
        g = s.groupby(per)
        m = pd.DataFrame({"sum": g.sum(), "n": g.count(), "hours": g.size()})
        m["meter_qty"] = m["sum"] * m["hours"] / m["n"]                      # scale for missing hours
        m = m.reset_index().rename(columns={"index": "month"})
        m["billing_month"] = m.iloc[:, 0].astype(str)
        m["site_id"], m["metric"] = sid, metric
        rows.append(m[["site_id", "metric", "billing_month", "meter_qty"]])
    meter = pd.concat(rows)
    full_months = [str(p) for p in pd.period_range("2025-04", "2026-02", freq="M")]   # Mar-2026 is partial
    j = meter.merge(inv, on=["site_id", "metric", "billing_month"])
    j = j[j["billing_month"].isin(full_months)]
    j["pct_diff"] = 100 * (j["meter_qty"] - j["billed_qty"]) / j["billed_qty"]
    return j


# ============================================================================== main
def main(raw_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = []
    print("Cleaning ...")
    weekly, series, grid = build_weekly_table(raw_dir, log)
    weekly.to_csv(out_dir / "weekly_series_clean.csv", index=False)

    j = check_against_invoices(series, grid, raw_dir)
    summ = j.groupby("metric")["pct_diff"].agg(lambda x: x.abs().median())
    for m, v in summ.items():
        log_add(log, 10, f"invoice check: median |difference| in % for {m}", round(float(v), 2))
    pd.DataFrame(log).to_csv(out_dir / "cleaning_log.csv", index=False)
    j.to_csv(out_dir / "invoice_check.csv", index=False)
    print(f"\nWrote {len(weekly):,} weekly rows -> {out_dir / 'weekly_series_clean.csv'}")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent if "__file__" in globals() else Path("src")
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(here.parent / "data" / "raw"))
    ap.add_argument("--out", default=str(here.parent / "data" / "processed"))
    a = ap.parse_args()
    main(a.raw, a.out)
