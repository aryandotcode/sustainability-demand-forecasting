#!/usr/bin/env python3
"""
backtest.py - Part 6a: rolling-origin backtest.

We pretend to stand at the end of week 52, 65, 78 and 91, forecast the NEXT 13 weeks with every model,
and then compare with what really happened. The training window grows each time ("expanding window").

   window 1: origin 52 -> test weeks  53-65   (Apr-Jun 2025, summer peak)
   window 2: origin 65 -> test weeks  66-78   (Jul-Sep 2025, monsoon)
   window 3: origin 78 -> test weeks  79-91   (Oct-Dec 2025, Diwali)
   window 4: origin 91 -> test weeks  92-104  (Jan-Mar 2026, Holi)  <- FINAL EXAM: never used for choosing models

Output: data/processed/backtest_forecasts.csv (one row per model x segment x test week).
The script saves after every (origin, model) and skips work already done, so it can simply be run again
if it stops because of the time budget.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import models as M  # noqa: E402

ROOT = M.ROOT
ORIGINS = [52, 65, 78, 91]
OUT = ROOT / "data" / "processed" / "backtest_forecasts.csv"


def main(budget_s=240):
    t_start = time.time()
    wide, meta = M.load_weekly()
    cal = M.calendar_features(wide.index)
    done = set()
    if OUT.exists():
        done = set(map(tuple, pd.read_csv(OUT, usecols=["origin", "model"]).drop_duplicates().values))
    for origin in ORIGINS:
        train, actual = wide.iloc[:origin], wide.iloc[origin:origin + M.HORIZON]
        for name, fn in M.MODELS.items():
            if (origin, name) in done:
                continue
            if time.time() - t_start > budget_s:
                print("time budget reached - run the script again to continue")
                return False
            t0 = time.time()
            f = fn(train, actual.index, cal=cal, meta=meta)
            long = (f.stack().rename("forecast").reset_index()
                    .rename(columns={"level_0": "week_start", "level_1": "segment"}))
            long.columns = ["week_start", "segment", "forecast"]
            long["actual"] = [actual.loc[w, s] for w, s in zip(long["week_start"], long["segment"])]
            long["h"] = long.groupby("segment").cumcount() + 1
            long["origin"], long["window"], long["model"] = origin, ORIGINS.index(origin) + 1, name
            long.to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            ape = (np.abs(long["forecast"] - long["actual"]) / long["actual"] * 100).mean()
            print(f"origin {origin:3d}  {name:15s} done in {time.time() - t_start:5.0f}s total   MAPE {ape:5.1f}%")
    print("ALL DONE")
    return True


if __name__ == "__main__":
    main()
