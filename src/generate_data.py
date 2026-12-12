#!/usr/bin/env python3
"""
generate_data.py  -  Synthetic data for "Sustainability Demand Forecasting"

EVERYTHING HERE IS SIMULATED. The company, its 15 Mumbai-region sites and all
readings are fictional, created only for this internship project.

What this script writes to data/raw/ :
  site_master.csv               15 sites (name, area, type)
  meter_register.csv            every meter, incl. which new meter replaced which old one
  meter_readings_raw.csv.gz     ~390k hourly rows, FY2025-26 (52 weeks), deliberately messy
  monthly_invoices_raw.csv      monthly utility invoices, with duplicates / re-issues
  prior_year_weekly_totals.csv  FY2024-25 weekly totals from the old billing system
  holidays.csv                  festival / holiday calendar (Diwali, Holi, ...)

Why a prior-year weekly file?  With only 52 weeks of history you cannot run a
52-week seasonal-naive baseline, nor give SARIMA/ETS two full seasons. The story
says planners used "last year's numbers", so we give last year's WEEKLY totals.

Data-quality problems injected (to be fixed in the cleaning step):
  * meter replacements -> meter_id changes mid-year (some with 24h overlap = duplicate
    hours, some with a gap, one with a unit change L instead of kL)
  * missing diesel generator logs (rows absent or empty) for 7 sites
  * duplicated / re-issued monthly invoices
  * spikes, negative readings, zero and empty sensor dropouts
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2025
Y1_START = pd.Timestamp("2024-04-01")   # Monday - prior year (weekly totals only)
Y2_START = pd.Timestamp("2025-03-31")   # Monday - 52 weeks of hourly data
N_WEEKS = 52
METRICS = ["energy_kwh", "water_kl", "diesel_l"]
UNIT = {"energy_kwh": "kWh", "water_kl": "kL", "diesel_l": "L"}
METER_CODE = {"energy_kwh": "EM", "water_kl": "WM", "diesel_l": "FM"}

# ----------------------------------------------------------------------------
# 1. Sites.  peak_kwh = typical full-load hourly use, cool_k = extra kWh per hour
#    for every degC above 23 (cooling load), dg_base = steady diesel (fleet, boilers,
#    forklifts) litres/h, dg_lph = generator burn when running, growth = yearly growth.
# ----------------------------------------------------------------------------
SITES = pd.DataFrame(
    [
        ("S01", "Andheri East Office Park",   "Andheri East", "office",       520,  38,  4.5, 0.4,  90, 0.03, 18000, 2012, 1.0),
        ("S02", "Powai Tech Campus",          "Powai",        "office",       850,  65,  7.0, 0.6, 140, 0.05, 30000, 2015, 0.9),
        ("S03", "BKC Corporate Tower",        "BKC",          "office",      1100,  85,  9.0, 0.5, 180, 0.02, 40000, 2018, 0.8),
        ("S04", "Airoli Data Centre",         "Airoli",       "data_center", 2600, 140, 14.0, 1.5, 400, 0.08, 22000, 2019, 1.0),
        ("S05", "Vashi Cold Storage",         "Vashi",        "cold_storage", 950,  55,  3.5, 1.5, 120, 0.02, 15000, 2010, 1.1),
        ("S06", "Taloja Manufacturing Plant", "Taloja",       "factory",     2200,  70, 16.0, 28.0, 300, 0.04, 60000, 2008, 1.3),
        ("S07", "Turbhe MIDC Factory",        "Turbhe",       "factory",     1700,  50, 12.0, 22.0, 250, 0.01, 45000, 2005, 1.3),
        ("S08", "Bhiwandi Warehouse Hub",     "Bhiwandi",     "warehouse",    620,  30,  2.5, 14.0, 100, 0.06, 50000, 2016, 1.5),
        ("S09", "Thane Pharma Unit",          "Thane",        "factory",     1500,  60, 12.0, 20.0, 220, 0.03, 28000, 2011, 1.1),
        ("S10", "Kalyan Logistics Park",      "Kalyan",       "warehouse",    700,  32,  2.8, 12.0, 110, 0.04, 42000, 2017, 1.4),
        ("S11", "Panvel Solar O&M Base",      "Panvel",       "solar_om",     160,  10,  0.6, 4.0,   40, 0.00,  4000, 2020, 0.9),
        ("S12", "Dahisar Retail Mall",        "Dahisar",      "mall",        1450, 110,  9.0, 0.8, 220, 0.02, 55000, 2014, 1.0),
        ("S13", "Chembur R&D Lab",            "Chembur",      "lab",          720,  48,  6.0, 0.5, 130, 0.05, 12000, 2013, 1.0),
        ("S14", "Malad Hospital Campus",      "Malad",        "hospital",    1650,  75, 14.0, 2.0, 280, 0.03, 35000, 2009, 1.2),
        ("S15", "Mulund Residential Township", "Mulund",      "residential", 1250,  95, 20.0, 0.8, 200, 0.02, 70000, 2016, 1.0),
    ],
    columns=["site_id", "site_name", "area", "site_type", "peak_kwh", "cool_k", "water_kl",
             "dg_base", "dg_lph", "growth", "floor_area_sqm", "commissioned_year", "outage_mult"],
)

# Real-world steps: warehouse expansion (more load), factory efficiency retrofit (less load)
STEPS = {
    "S08": ("2025-10-01", 1.22, ["energy_kwh", "water_kl", "diesel_l"]),   # new bays opened
    "S07": ("2025-12-01", 0.93, ["energy_kwh"]),                           # LED + VFD retrofit
}


def day_curve(start, end, ramp=2):
    """0..1 curve over 24 hours: ramps up before `start`, ramps down after `end`."""
    h = np.arange(24)
    up = np.clip((h - (start - ramp)) / ramp, 0, 1)
    down = np.clip(((end + ramp) - h) / ramp, 0, 1)
    return np.minimum(up, down)


RES_CURVE = np.array([.35] * 6 + [.75] * 3 + [.5] * 8 + [.7] + [1.0] * 5 + [.6])   # 24 values
# (curve, night floor, Saturday multiplier, Sunday multiplier)
PROFILES = {
    "office":       (day_curve(8, 19),   .35, .50, .30),
    "data_center":  (np.ones(24),        .93, 1.0, 1.0),
    "cold_storage": (day_curve(7, 19),   .88, 1.0, 1.0),
    "factory":      (day_curve(6, 22, 1), .70, .85, .60),
    "warehouse":    (day_curve(7, 21),   .40, .80, .50),
    "solar_om":     (day_curve(8, 17),   .50, .50, .40),
    "mall":         (day_curve(10, 22),  .35, 1.25, 1.25),
    "lab":          (day_curve(8, 18),   .55, .40, .25),
    "hospital":     (day_curve(8, 20),   .85, 1.0, 1.0),
    "residential":  (RES_CURVE,          .00, 1.10, 1.15),
}

# ----------------------------------------------------------------------------
# 2. Holidays.  Diwali moved from 1 Nov (2024) to 21 Oct (2025), Holi from 14 Mar
#    (2025) to 4 Mar (2026): moving festivals are exactly why seasonal naive struggles.
#    Dates are approximate and only used for this simulation.
# ----------------------------------------------------------------------------
DIWALI_LAKSHMI = ["2024-11-01", "2025-10-21"]
HOLI = ["2025-03-14", "2026-03-04"]
GANESH_START = ["2024-09-07", "2025-08-27"]          # 11-day festival
PUBLIC = {
    "2024-04-09": "Gudi Padwa", "2024-04-11": "Eid-ul-Fitr", "2024-04-17": "Ram Navami",
    "2024-04-21": "Mahavir Jayanti", "2024-05-01": "Maharashtra Day", "2024-05-23": "Buddha Purnima",
    "2024-06-17": "Bakri Eid", "2024-07-17": "Muharram", "2024-08-15": "Independence Day",
    "2024-10-02": "Gandhi Jayanti", "2024-10-12": "Dussehra", "2024-11-15": "Guru Nanak Jayanti",
    "2024-12-25": "Christmas", "2025-01-26": "Republic Day", "2025-02-26": "Maha Shivratri",
    "2025-03-31": "Eid-ul-Fitr", "2025-04-06": "Ram Navami", "2025-04-10": "Mahavir Jayanti",
    "2025-04-14": "Ambedkar Jayanti", "2025-04-18": "Good Friday", "2025-05-01": "Maharashtra Day",
    "2025-05-12": "Buddha Purnima", "2025-06-07": "Bakri Eid", "2025-07-06": "Muharram",
    "2025-08-15": "Independence Day", "2025-10-02": "Dussehra", "2025-11-05": "Guru Nanak Jayanti",
    "2025-12-25": "Christmas", "2026-01-26": "Republic Day", "2026-02-15": "Maha Shivratri",
    "2026-03-19": "Gudi Padwa", "2026-03-21": "Eid-ul-Fitr",
}
# effect on a full-intensity day: (diwali, pre-diwali rush, holi, ganesh, public holiday)
TYPE_FX = {
    "office":       (0.60, 1.00, 0.65, 0.92, 0.70),
    "data_center":  (0.98, 1.00, 1.00, 1.00, 1.00),
    "cold_storage": (1.08, 1.10, 0.98, 1.00, 1.00),
    "factory":      (0.35, 1.05, 0.60, 0.95, 0.75),
    "warehouse":    (0.50, 1.25, 0.70, 0.95, 0.80),
    "solar_om":     (0.70, 1.00, 0.80, 1.00, 0.80),
    "mall":         (1.30, 1.20, 1.10, 1.10, 1.15),
    "lab":          (0.50, 1.00, 0.60, 0.95, 0.60),
    "hospital":     (1.00, 1.00, 1.00, 1.00, 1.00),
    "residential":  (1.15, 1.00, 1.05, 1.05, 1.02),
}


def holiday_intensity(days):
    """DataFrame (index = days) with 0..1 intensity for each holiday kind."""
    out = pd.DataFrame(0.0, index=days, columns=["diwali", "rush", "holi", "ganesh", "public"])
    for d in DIWALI_LAKSHMI:
        d = pd.Timestamp(d)
        for off, v in {-3: .25, -2: .4, -1: .8, 0: 1.0, 1: .9, 2: .7, 3: .3}.items():
            if d + pd.Timedelta(days=off) in out.index:
                out.loc[d + pd.Timedelta(days=off), "diwali"] = v
        for off in range(-14, -3):                      # shopping / dispatch rush
            if d + pd.Timedelta(days=off) in out.index:
                out.loc[d + pd.Timedelta(days=off), "rush"] = 1.0
    for d in HOLI:
        d = pd.Timestamp(d)
        for off, v in {-1: .5, 0: 1.0, 1: .35}.items():
            if d + pd.Timedelta(days=off) in out.index:
                out.loc[d + pd.Timedelta(days=off), "holi"] = v
    for d in GANESH_START:
        d = pd.Timestamp(d)
        for off in range(0, 11):
            if d + pd.Timedelta(days=off) in out.index:
                out.loc[d + pd.Timedelta(days=off), "ganesh"] = 0.9 if off in (0, 10) else 0.5
    for d in PUBLIC:
        if pd.Timestamp(d) in out.index:
            out.loc[pd.Timestamp(d), "public"] = 1.0
    return out


def build_holiday_calendar():
    rows = []
    for d in DIWALI_LAKSHMI:
        d = pd.Timestamp(d)
        for off in (-1, 0, 1, 2):
            rows.append((d + pd.Timedelta(days=off), "Diwali", "diwali"))
    for d in HOLI:
        d = pd.Timestamp(d)
        rows.append((d - pd.Timedelta(days=1), "Holika Dahan", "holi"))
        rows.append((d, "Holi", "holi"))
    for d in GANESH_START:
        d = pd.Timestamp(d)
        for off in range(0, 11):
            rows.append((d + pd.Timedelta(days=off), "Ganesh Chaturthi", "ganesh"))
    for d, name in PUBLIC.items():
        rows.append((pd.Timestamp(d), name, "public"))
    cal = pd.DataFrame(rows, columns=["date", "holiday", "kind"]).sort_values("date")
    return cal.assign(date=cal["date"].dt.strftime("%Y-%m-%d"))


# ----------------------------------------------------------------------------
# 3. Weather (Mumbai-like): hot & dry Apr-May with heatwaves, humid monsoon Jun-Sep
# ----------------------------------------------------------------------------
MONTH_T = np.array([24.5, 25.8, 28.2, 30.2, 31.0, 29.0, 27.6, 27.3, 27.8, 29.0, 27.6, 25.6])


def make_weather(days, day_pos, hour, rng):
    doy = days.dayofyear.values
    mids = np.array([15, 46, 75, 105, 136, 166, 196, 227, 258, 288, 319, 349])
    xs = np.r_[mids[-1] - 365, mids, mids[0] + 365]
    ys = np.r_[MONTH_T[-1], MONTH_T, MONTH_T[0]]
    t_day = np.interp(doy, xs, ys)
    ar = np.zeros(len(days))
    for i in range(1, len(days)):
        ar[i] = 0.7 * ar[i - 1] + rng.normal(0, 0.8)
    t_day = t_day + ar

    month = days.month.values
    heat_day = np.zeros(len(days), bool)
    spring = np.nonzero((month == 4) | (month == 5))[0]
    for _ in range(3):                                   # three heatwave episodes
        st = rng.choice(spring[:-8])
        length = rng.integers(4, 8)
        t_day[st:st + length] += rng.uniform(2.0, 3.5)
        heat_day[st:st + length] = True

    monsoon = ((month == 6) & (days.day.values >= 16)) | np.isin(month, [7, 8, 9])
    t_day = t_day + np.where(monsoon, 1.5, 0.0)          # humidity makes it "feel" hotter
    t_hour = t_day[day_pos] + 3.0 * np.sin(2 * np.pi * (hour - 9) / 24)
    return t_hour, heat_day, monsoon


def outage_hours(rng, days, heat_day, monsoon, mult):
    """Boolean array: hours when the site runs on its diesel generator (grid outage)."""
    run = np.zeros(len(days) * 24, bool)
    m, d = days.month.values, days.day.values
    summer = (m == 4) | (m == 5) | ((m == 6) & (d <= 15))
    lam = np.where(monsoon, 0.18, np.where(summer, 0.12, 0.05)) * np.where(heat_day, 2.5, 1.0) * mult
    counts = rng.poisson(lam)
    for di in np.nonzero(counts)[0]:
        for _ in range(counts[di]):
            st = di * 24 + rng.integers(0, 24)
            dur = min(1 + rng.poisson(2.0), 10)
            run[st:st + dur] = True
    return run


# ----------------------------------------------------------------------------
# 4. Simulate one year of CLEAN hourly series per (site, metric)
# ----------------------------------------------------------------------------
def simulate_year(start, seed):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=N_WEEKS * 168, freq="h")
    days = pd.DatetimeIndex(idx.normalize().unique())
    day_pos = np.repeat(np.arange(len(days)), 24)
    hour, dow = idx.hour.values, idx.dayofweek.values
    n = len(idx)
    years = np.asarray((idx - Y1_START) / pd.Timedelta(days=365), dtype=float)

    t_hour, heat_day, monsoon = make_weather(days, day_pos, hour, rng)
    inten = holiday_intensity(days)
    out = {}
    for s in SITES.itertuples():
        curve, floor, sat, sun = PROFILES[s.site_type]
        dmult = np.where(dow == 5, sat, np.where(dow == 6, sun, 1.0))
        level = floor + (1 - floor) * curve[hour] * dmult

        fx = TYPE_FX[s.site_type]
        hol_day = ((1 + inten["diwali"] * (fx[0] - 1)) * (1 + inten["rush"] * (fx[1] - 1)) *
                   (1 + inten["holi"] * (fx[2] - 1)) * (1 + inten["ganesh"] * (fx[3] - 1)) *
                   (1 + inten["public"] * (fx[4] - 1))).values
        hol = hol_day[day_pos]
        growth = 1 + s.growth * years
        dayf = np.exp(rng.normal(0, 0.03, len(days)))[day_pos]      # day-to-day operations
        run = outage_hours(rng, days, heat_day, monsoon, s.outage_mult)

        step = {m: np.ones(n) for m in METRICS}
        if s.site_id in STEPS:
            when, factor, mets = STEPS[s.site_id]
            for m in mets:
                step[m] = np.where(idx >= pd.Timestamp(when), factor, 1.0)

        # energy (grid import): base load + cooling load that rises with temperature
        cool_act = np.clip(0.4 + 0.6 * level, 0, 1.3)
        base = s.peak_kwh * level * hol * growth * dayf
        cool = s.cool_k * cool_act * np.maximum(0, t_hour - 23) * growth * (0.5 + 0.5 * hol)
        energy = (base + cool) * step["energy_kwh"] * np.exp(rng.normal(0, 0.035, n))
        energy = np.where(run, energy * 0.10, energy)                 # on DG -> little grid import

        # water: process + cooling towers, a bit more when hot
        water = (s.water_kl * (0.45 + 0.55 * level) * (1 + 0.05 * (t_hour - 28)) * hol * growth * dayf
                 * step["water_kl"] * np.exp(rng.normal(0, 0.06, n)))
        if s.site_type == "solar_om":                                 # weekly panel washing (Wed)
            dust = np.where(np.isin(idx.month, [3, 4, 5, 6]), 1.5, 1.0)
            water = water + ((dow == 2) & (hour >= 9) & (hour <= 11)) * 6.0 * dust

        # diesel: steady fleet/boiler use + weekly generator test + outage runs
        fleet = s.dg_base * (0.3 + 0.7 * level) * hol * dayf * np.clip(rng.normal(1, 0.15, n), 0.3, None)
        test = np.where((dow == 5) & (hour == 10), s.dg_lph * 0.5, 0.0)
        burn = np.where(run, s.dg_lph * (0.45 + 0.5 * level) * rng.normal(1, 0.08, n), 0.0)
        diesel = (fleet * step["diesel_l"]) + test + burn

        out[(s.site_id, "energy_kwh")] = energy
        out[(s.site_id, "water_kl")] = water
        out[(s.site_id, "diesel_l")] = diesel
    return idx, out


# ----------------------------------------------------------------------------
# 5. Make the data messy
# ----------------------------------------------------------------------------
SWAPS = [  # meter replacements: new meter id, how long old/new overlap (dup rows) or gap (no rows)
    dict(site="S02", metric="energy_kwh", at="2025-08-14 08:00", new_id="S02-EM-002", overlap_h=24, gap_h=0),
    dict(site="S03", metric="water_kl",   at="2025-07-02 11:00", new_id="SMX-4471",   overlap_h=0,  gap_h=18),
    dict(site="S06", metric="energy_kwh", at="2026-01-09 10:00", new_id="S06-EM-002", overlap_h=24, gap_h=0),
    dict(site="S07", metric="energy_kwh", at="2025-11-12 09:00", new_id="SMX-5188",   overlap_h=0,  gap_h=8),
    dict(site="S09", metric="water_kl",   at="2025-10-03 09:00", new_id="s09_wm_new", overlap_h=0,  gap_h=6,
         new_unit="L", scale=1000),                                   # new meter reports litres!
    dict(site="S11", metric="energy_kwh", at="2025-06-20 12:00", new_id="SMX-5120",   overlap_h=24, gap_h=0),
    dict(site="S12", metric="water_kl",   at="2026-02-10 10:00", new_id="SMX-6003",   overlap_h=24, gap_h=0),
    dict(site="S13", metric="diesel_l",   at="2025-12-01 00:00", new_id="S13-FM-002", overlap_h=0,  gap_h=30),
    dict(site="S15", metric="energy_kwh", at="2025-09-15 14:00", new_id="S15-EM-002", overlap_h=0,  gap_h=10),
]
DIESEL_GAPS = [  # missing diesel generator logs: rows vanish ("drop") or arrive empty ("nan")
    dict(site="S02", start="2025-12-10", days=7,  mode="nan"),
    dict(site="S04", start="2025-07-12", days=14, mode="drop"),
    dict(site="S05", start="2025-08-20", days=12, mode="drop"),
    dict(site="S06", start="2025-05-15", days=5,  mode="drop"),
    dict(site="S08", start="2025-09-03", days=9,  mode="nan"),
    dict(site="S10", start="2025-11-25", days=21, mode="drop"),
    dict(site="S14", start="2026-02-02", days=10, mode="nan"),
]


def apply_swap(df, sw, rng):
    at = pd.Timestamp(sw["at"])
    after = df["timestamp"] >= at
    new = df[after].copy()
    new["meter_id"] = sw["new_id"]
    if sw.get("scale"):
        new["value"] = new["value"] * sw["scale"]
        new["unit"] = sw["new_unit"]
    if sw["gap_h"]:
        new = new[new["timestamp"] >= at + pd.Timedelta(hours=sw["gap_h"])]
    parts = [df[~after], new]
    if sw["overlap_h"]:                                   # old meter keeps reporting for a day
        ov = df[(df["timestamp"] >= at) & (df["timestamp"] < at + pd.Timedelta(hours=sw["overlap_h"]))].copy()
        ov["value"] = ov["value"] * rng.normal(1.0, 0.01, len(ov))
        parts.append(ov)
    return pd.concat(parts, ignore_index=True)


def apply_gap(df, gp):
    start = pd.Timestamp(gp["start"])
    end = start + pd.Timedelta(days=gp["days"])
    inside = (df["timestamp"] >= start) & (df["timestamp"] < end)
    if gp["mode"] == "drop":
        return df[~inside]
    df = df.copy()
    df.loc[inside, "value"] = np.nan
    return df


def build_raw_readings(idx, truth, rng):
    frames = []
    for (sid, metric), arr in truth.items():
        df = pd.DataFrame({"timestamp": idx, "site_id": sid,
                           "meter_id": f"{sid}-{METER_CODE[metric]}-001",
                           "metric": metric, "value": arr, "unit": UNIT[metric]})
        for sw in SWAPS:
            if sw["site"] == sid and sw["metric"] == metric:
                df = apply_swap(df, sw, rng)
        if metric == "diesel_l":
            for gp in DIESEL_GAPS:
                if gp["site"] == sid:
                    df = apply_gap(df, gp)
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)

    n = len(raw)
    pos = rng.choice(n, 160, replace=False)                              # spikes x8..x15
    raw.loc[pos, "value"] = raw.loc[pos, "value"] * rng.uniform(8, 15, len(pos))
    pos = rng.choice(n, 40, replace=False)                               # negative glitches
    raw.loc[pos, "value"] = -raw.loc[pos, "value"].abs()
    ew = np.nonzero(raw["metric"].isin(["energy_kwh", "water_kl"]).values)[0]
    pos = rng.choice(ew, 120, replace=False)                             # zero dropouts
    raw.loc[pos, "value"] = 0.0
    pos = rng.choice(n, 120, replace=False)                              # empty readings
    raw.loc[pos, "value"] = np.nan

    raw = raw.sort_values(["timestamp", "site_id", "metric"]).reset_index(drop=True)
    raw["timestamp"] = raw["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    raw["value"] = raw["value"].round(3)
    return raw


def build_meter_register():
    rows = []
    for s in SITES.itertuples():
        for m in METRICS:
            old = f"{s.site_id}-{METER_CODE[m]}-001"
            sw = [x for x in SWAPS if x["site"] == s.site_id and x["metric"] == m]
            rows.append((s.site_id, m, old, "before 2025-03-31", sw[0]["at"][:10] if sw else "", ""))
            if sw:
                rows.append((s.site_id, m, sw[0]["new_id"], sw[0]["at"][:10], "", old))
    return pd.DataFrame(rows, columns=["site_id", "metric", "meter_id", "installed_on",
                                       "removed_on", "replaces_meter_id"])


# ----------------------------------------------------------------------------
# 6. Invoices (monthly, with duplicates) and prior-year weekly totals
# ----------------------------------------------------------------------------
TARIFF_KWH = {"factory": 8.4, "warehouse": 8.9, "cold_storage": 9.1, "data_center": 8.2, "solar_om": 8.0,
              "office": 11.4, "mall": 11.8, "lab": 9.8, "hospital": 9.6, "residential": 8.7}
UTILITY = {"energy_kwh": ("electricity", "ELEC"), "water_kl": ("water", "WATR"), "diesel_l": ("diesel", "DSL")}


def build_invoices(idx, truth, rng):
    months = pd.period_range("2025-04", "2026-03", freq="M")
    diesel_price = 92.0 + np.cumsum(rng.normal(0, 0.4, len(months)))
    per = pd.PeriodIndex(idx, freq="M")
    rows = []
    for (sid, metric), arr in truth.items():
        stype = SITES.loc[SITES.site_id == sid, "site_type"].iloc[0]
        monthly = pd.Series(arr, index=per).groupby(level=0).agg(["sum", "count"])
        for k, mth in enumerate(months):
            qty, hrs = monthly.loc[mth, "sum"], monthly.loc[mth, "count"]
            qty = qty * (mth.days_in_month * 24 / hrs) * rng.normal(1.0, 0.015)   # pro-rate part month
            rate = {"energy_kwh": TARIFF_KWH[stype],
                    "water_kl": 62.0 if stype == "factory" else 48.0,
                    "diesel_l": diesel_price[k]}[metric]
            util, code = UTILITY[metric]
            issue = (mth.to_timestamp(how="end").normalize() + pd.Timedelta(days=int(rng.integers(3, 9))))
            rows.append((f"INV-{sid}-{code}-{mth.strftime('%Y%m')}", sid, util, str(mth),
                         round(qty, 1), UNIT[metric], round(qty * rate, 0), issue.strftime("%Y-%m-%d")))
    inv = pd.DataFrame(rows, columns=["invoice_id", "site_id", "utility", "billing_month",
                                      "billed_qty", "unit", "amount_inr", "issue_date"])
    # duplicates: 2/3 exact copies, 1/3 re-issued (same invoice_id, slightly different qty)
    dup = inv.sample(frac=0.15, random_state=SEED).copy()
    reissue = dup.sample(frac=1 / 3, random_state=SEED + 1).index
    d2 = dup.copy()
    unit_rate = d2.loc[reissue, "amount_inr"] / d2.loc[reissue, "billed_qty"]
    d2.loc[reissue, "billed_qty"] = (d2.loc[reissue, "billed_qty"] * rng.normal(1.0, 0.015, len(reissue))).round(1)
    d2.loc[reissue, "amount_inr"] = (d2.loc[reissue, "billed_qty"] * unit_rate).round(0)   # amount follows the new qty
    d2.loc[reissue, "issue_date"] = (pd.to_datetime(d2.loc[reissue, "issue_date"]) +
                                     pd.Timedelta(days=9)).dt.strftime("%Y-%m-%d")
    inv = pd.concat([inv, d2], ignore_index=True).sample(frac=1, random_state=SEED + 2).reset_index(drop=True)
    return inv


def build_prior_year_weekly(idx1, truth1, rng):
    weeks = pd.date_range(Y1_START, periods=N_WEEKS, freq="7D")
    rows = []
    for (sid, metric), arr in truth1.items():
        wk = arr.reshape(N_WEEKS, 168).sum(axis=1) * rng.normal(1.0, 0.02, N_WEEKS)   # legacy-system noise
        for w, v in zip(weeks, wk):
            rows.append((w.strftime("%Y-%m-%d"), sid, metric, round(v, 2), UNIT[metric], "legacy_billing"))
    df = pd.DataFrame(rows, columns=["week_start", "site_id", "metric", "value", "unit", "source"])
    miss = rng.choice(len(df), 10, replace=False)                      # a few weeks never recorded
    df.loc[miss, "value"] = np.nan
    return df


# ----------------------------------------------------------------------------
def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    SITES[["site_id", "site_name", "area", "site_type", "floor_area_sqm", "commissioned_year"]] \
        .to_csv(out / "site_master.csv", index=False)
    build_holiday_calendar().to_csv(out / "holidays.csv", index=False)
    build_meter_register().to_csv(out / "meter_register.csv", index=False)

    idx1, truth1 = simulate_year(Y1_START, SEED + 1)
    build_prior_year_weekly(idx1, truth1, np.random.default_rng(SEED + 10)) \
        .to_csv(out / "prior_year_weekly_totals.csv", index=False)

    idx2, truth2 = simulate_year(Y2_START, SEED + 2)
    build_invoices(idx2, truth2, np.random.default_rng(SEED + 11)) \
        .to_csv(out / "monthly_invoices_raw.csv", index=False)
    raw = build_raw_readings(idx2, truth2, np.random.default_rng(SEED + 12))
    raw.to_csv(out / "meter_readings_raw.csv.gz", index=False, compression="gzip")

    print(f"meter_readings_raw rows : {len(raw):,}")
    print(f"files written to        : {out.resolve()}")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent if "__file__" in globals() else Path("src")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(here.parent / "data" / "raw"))
    main(ap.parse_args().out)
