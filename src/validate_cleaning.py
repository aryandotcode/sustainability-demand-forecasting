#!/usr/bin/env python3
"""
validate_cleaning.py - "Did the cleaning get it right?"

Because the data is SIMULATED we still have the true, error-free values, so we can measure how close the
cleaned weekly series is to the truth. (With real company data this check would not be possible; there we
only have the invoice check done in clean_data.py.)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_data as g   # noqa: E402
import clean_data as c      # noqa: E402


def weekly_truth():
    out = {}
    for yr, (start, seed) in enumerate([(g.Y1_START, g.SEED + 1), (g.Y2_START, g.SEED + 2)]):
        _, t = g.simulate_year(start, seed)
        for (sid, m), arr in t.items():
            out.setdefault((sid, m), [None, None])[yr] = arr.reshape(52, 168).sum(1)
    res = {}
    for (sid, m), (a, b) in out.items():
        res[(sid, m)] = np.r_[a, b]
    for sid in g.SITES.site_id:
        res[(sid, "emissions_kg")] = (res[(sid, "energy_kwh")] * c.EF_GRID + res[(sid, "diesel_l")] * c.EF_DIESEL)
    return res


def main(processed="data/processed"):
    w = pd.read_csv(Path(processed) / "weekly_series_clean.csv")
    truth = weekly_truth()
    rows = []
    for (sid, m), tv in truth.items():
        seg = w[w["segment"] == f"{sid}|{m}"].sort_values("week_no")
        err = 100 * (seg["value"].to_numpy() - tv) / tv
        for k in range(104):
            rows.append((m, "current year" if k >= 52 else "prior year", bool(seg["is_imputed"].iloc[k]), err[k]))
    e = pd.DataFrame(rows, columns=["metric", "year", "imputed", "pct_err"])
    t = (e.groupby(["metric", "year", "imputed"])["pct_err"].agg(lambda x: x.abs().mean()).round(2)
         .rename("mean_abs_%_error").reset_index())
    print(t.to_string(index=False))
    t.to_csv(Path(processed) / "validation_vs_truth.csv", index=False)


if __name__ == "__main__":
    main()
