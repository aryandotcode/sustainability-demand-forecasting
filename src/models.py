#!/usr/bin/env python3
"""
models.py - Part 5: four forecasting models behind ONE common interface.

Every model gets:   train   = DataFrame, rows = weeks (Monday dates), columns = segments (site|metric)
                    future  = DatetimeIndex of the next 13 Mondays
and returns:        DataFrame (13 weeks x segments) with POINT forecasts.
(Prediction intervals are added later from the backtest errors, the same way for every model.)

  1. seasonal_naive   "same week last year"            <- the baseline every other model must beat
  2. sarima_fourier   ARIMA errors + yearly sine/cosine waves + festival days (log scale)
  3. prophet          Facebook Prophet, yearly seasonality + festival-day regressors
  4. lightgbm         ONE machine-learning model for all segments, using lag features
"""
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path("..")
HORIZON = 13          # weeks to forecast = one quarter
SEASON = 52           # weeks in a year
HOL_COLS = ["diwali_days", "holi_days", "ganesh_days", "public_days"]
KIND_TO_COL = {"diwali": "diwali_days", "holi": "holi_days", "ganesh": "ganesh_days", "public": "public_days"}

for name in ("cmdstanpy", "prophet", "prophet.plot"):
    logging.getLogger(name).setLevel(logging.ERROR)
warnings.filterwarnings("ignore")


# ------------------------------------------------------------------------------ data helpers
def load_weekly(root=ROOT):
    """Return (wide, meta). wide: weeks x segments. meta: segment -> site_id, metric, site_type."""
    w = pd.read_csv(Path(root) / "data/processed/weekly_series_clean.csv", parse_dates=["week_start"])
    wide = w.pivot(index="week_start", columns="segment", values="value").sort_index()
    sites = pd.read_csv(Path(root) / "data/raw/site_master.csv")[["site_id", "site_type"]]
    meta = (w[["segment", "site_id", "metric"]].drop_duplicates().merge(sites, on="site_id")
            .set_index("segment").loc[wide.columns])
    return wide, meta


def calendar_features(index, root=ROOT, k=3):
    """Known-in-advance features for each week: festival days in that week + yearly sine/cosine waves."""
    hol = pd.read_csv(Path(root) / "data/raw/holidays.csv", parse_dates=["date"])
    fut = Path(root) / "data/raw/holidays_future.csv"          # approximate dates for the quarter we forecast
    if fut.exists():
        hol = pd.concat([hol, pd.read_csv(fut, parse_dates=["date"])], ignore_index=True)
    hol = hol.drop_duplicates(["date", "kind"])               # one day counts once
    cal = pd.DataFrame(0.0, index=pd.DatetimeIndex(index), columns=HOL_COLS)
    for kind, col in KIND_TO_COL.items():
        d = hol.loc[hol["kind"] == kind, "date"].values
        for ws in cal.index:
            cal.loc[ws, col] = ((d >= np.datetime64(ws)) & (d < np.datetime64(ws + pd.Timedelta(days=7)))).sum()
    phase = ((cal.index + pd.Timedelta(days=3)).dayofyear.values) / 365.25
    for j in range(1, k + 1):
        cal[f"sin{j}"] = np.sin(2 * np.pi * j * phase)
        cal[f"cos{j}"] = np.cos(2 * np.pi * j * phase)
    return cal


# ------------------------------------------------------------------------------ 1. seasonal naive
def seasonal_naive(train, future, **kw):
    """Forecast for week t = value of the same week one year (52 weeks) earlier."""
    n = len(train)
    out = {}
    for i in range(len(future)):
        out[future[i]] = train.iloc[n + i - SEASON].values
    return pd.DataFrame(out, index=train.columns).T


# ------------------------------------------------------------------------------ 2. SARIMA + Fourier
def sarima_fourier(train, future, cal, k=2, **kw):
    """ARIMA(1,0,0) errors + k yearly sine/cosine pairs + Diwali/Holi days, fitted on log(value).
    A textbook SARIMA with a 52-week season needs ~3+ years of data and we have 2, so the yearly season is
    carried by sine/cosine waves instead (the usual fix for long seasonal periods).
    Chosen on the practice windows (origins 52/65/78): a linear-trend term made it WORSE on short history
    (extrapolating a noisy slope), and so did extra festival columns, so both were dropped.
    Safety guard: a forecast that is not a number, or outside 0.3x-3x of the last 13 weeks, is replaced by
    the seasonal-naive forecast; how often that happens is stored in result.attrs['fallbacks']."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    fourier = [c for c in cal.columns if c[:3] in ("sin", "cos") and int(c[3:]) <= k]
    hol = ["diwali_days", "holi_days"]
    X = cal.loc[train.index, fourier + hol].copy()
    Xf = cal.loc[future, fourier + hol].copy()
    for c in hol:                                            # scale festival days to ~0..1 (helps the optimiser)
        X[c] /= 4
        Xf[c] /= 4
    keep = [c for c in X.columns if X[c].std() > 0]          # drop festival columns never seen in training
    fallback = seasonal_naive(train, future)
    out, n_fb = {}, 0
    for seg in train.columns:
        recent = train[seg].values[-13:].mean()
        try:
            r = SARIMAX(np.log(train[seg].values), exog=X[keep].values, order=(1, 0, 0), trend="c").fit(
                disp=False, maxiter=300)
            f = np.exp(r.forecast(len(future), exog=Xf[keep].values))
            ok = np.all(np.isfinite(f)) and np.all(f > 0.3 * recent) and np.all(f < 3 * recent)
        except Exception:
            ok = False
        if not ok:
            f, n_fb = fallback[seg].values, n_fb + 1
        out[seg] = f
    res = pd.DataFrame(out, index=future)
    res.attrs["fallbacks"] = n_fb
    return res


# ------------------------------------------------------------------------------ 3. Prophet
def prophet_model(train, future, cal, **kw):
    from prophet import Prophet
    for name in ("cmdstanpy", "prophet", "prophet.forecaster"):
        logging.getLogger(name).setLevel(logging.ERROR)
    fallback = seasonal_naive(train, future)
    out = {}
    for seg in train.columns:
        try:
            df = pd.DataFrame({"ds": train.index, "y": train[seg].values})
            keep = [c for c in HOL_COLS if cal.loc[train.index, c].std() > 0]
            for c in keep:
                df[c] = cal.loc[train.index, c].values
            m = Prophet(growth="linear", yearly_seasonality=3, weekly_seasonality=False, daily_seasonality=False,
                        seasonality_mode="multiplicative", changepoint_prior_scale=0.05, interval_width=0.8)
            for c in keep:
                m.add_regressor(c, mode="multiplicative", standardize=False, prior_scale=5.0)
            m.fit(df)
            fut = pd.DataFrame({"ds": future})
            for c in keep:
                fut[c] = cal.loc[future, c].values
            out[seg] = m.predict(fut)["yhat"].values
        except Exception:
            out[seg] = fallback[seg].values
    return pd.DataFrame(out, index=future)


# ------------------------------------------------------------------------------ 4. LightGBM (lag features)
LAG_FEATS = ["r0", "r1", "r2", "r3", "mean4", "cv13", "last_year", "h"]


def _features(y, t, h, level, cal_row, type_code, metric_code):
    """Features known at week t (position of last observed week) for target week t+h."""
    last_year = y[t + h - SEASON] / level if t + h - SEASON >= 0 else np.nan
    row = [y[t] / level, y[t - 1] / level, y[t - 2] / level, y[t - 3] / level,
           y[t - 3:t + 1].mean() / level, y[t - 12:t + 1].std() / level, last_year, h]
    return row + list(cal_row) + [type_code, metric_code]


def lightgbm_global(train, future, cal, meta, **kw):
    """One model for ALL segments. Everything is divided by the segment's recent 13-week average,
    so a 3 GWh site and a 300 L diesel segment look alike to the model.
    Features: the last few weeks, 'same week last year' (when it exists), festival days and
    yearly waves of the TARGET week, how far ahead (h), site type and metric."""
    import lightgbm as lgb
    cal_cols = HOL_COLS + [c for c in cal.columns if c[:3] in ("sin", "cos") and int(c[3:]) <= 2]
    types = {t: i for i, t in enumerate(sorted(meta["site_type"].unique()))}
    metrics = {m: i for i, m in enumerate(sorted(meta["metric"].unique()))}
    T = len(train)
    calv = cal[cal_cols]

    X, Y = [], []
    for seg in train.columns:
        y = train[seg].values
        tc, mc = types[meta.loc[seg, "site_type"]], metrics[meta.loc[seg, "metric"]]
        for t in range(12, T - 1):
            level = y[t - 12:t + 1].mean()
            for h in range(1, min(HORIZON, T - 1 - t) + 1):
                X.append(_features(y, t, h, level, calv.iloc[train.index.get_loc(train.index[t + h])].values, tc, mc))
                Y.append(y[t + h] / level)
    names = LAG_FEATS + cal_cols + ["site_type", "metric"]
    X = pd.DataFrame(X, columns=names)
    model = lgb.LGBMRegressor(objective="regression_l1", n_estimators=300, learning_rate=0.05, num_leaves=15,
                              min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              random_state=42, n_jobs=1, verbose=-1)
    model.fit(X, np.array(Y), categorical_feature=["site_type", "metric"])

    rows, keys = [], []
    for seg in train.columns:
        y = train[seg].values
        tc, mc = types[meta.loc[seg, "site_type"]], metrics[meta.loc[seg, "metric"]]
        t = T - 1
        level = y[t - 12:t + 1].mean()
        for h in range(1, len(future) + 1):
            rows.append(_features(y, t, h, level, calv.loc[future[h - 1]].values, tc, mc))
            keys.append((seg, h, level))
    P = pd.DataFrame(rows, columns=names)
    pred = model.predict(P)
    out = {}
    for (seg, h, level), p in zip(keys, pred):
        out.setdefault(seg, np.zeros(len(future)))[h - 1] = p * level
    return pd.DataFrame(out, index=future)[train.columns]


MODELS = {"seasonal_naive": seasonal_naive, "sarima_fourier": sarima_fourier,
          "prophet": prophet_model, "lightgbm": lightgbm_global}


# ------------------------------------------------------------------------------ metrics
def mape(actual, pred):
    return float(np.mean(np.abs((pred - actual) / actual)) * 100)


def bias_pct(actual, pred):
    """Average signed % error: + means the model forecasts too HIGH, - too LOW."""
    return float(np.mean((pred - actual) / actual) * 100)
