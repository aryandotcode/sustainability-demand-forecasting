# data/processed

Created by `src/clean_data.py` from `data/raw/` (all data is simulated).

| File | What it is |
|---|---|
| `weekly_series_clean.csv` | 60 segments (15 sites x energy_kwh, water_kl, diesel_l, emissions_kg) x 104 Monday-start weeks. Weeks 1-52 = FY24-25 (prior year, weekly totals), weeks 53-104 = FY25-26 (cleaned hourly meters). Columns: segment, site_id, metric, week_no, week_start, value, unit, source, coverage, is_imputed |
| `cleaning_log.csv` | How many rows / hours / weeks each cleaning step touched |
| `invoice_check.csv` | Monthly meter totals vs invoices (de-duplicated) after cleaning |
| `eda_site_summary.csv` | Per site: share of energy, summer (Apr-Jun) uplift, year-on-year growth, Diwali and Holi week effect, how jumpy diesel is |
| `backtest_forecasts.csv` | Every backtest forecast: 4 origins x 4 models x 60 segments x 13 weeks, with the actual value |
| `backtest_metrics.csv` | MAPE and bias per model, segment and window |
| `model_selection.csv` | Best model per segment (chosen on windows 1-3) and its final-exam (window 4) result vs seasonal naive |
| `backtest_summary.csv`, `backtest_mape_by_window.csv`, `holdout_by_metric.csv` | Headline numbers |
| `final_model_choice.csv` | Model chosen per segment for the final forecast (lowest mean MAPE over all 4 backtest windows) |
| `interval_calibration_check.csv` | How often final-exam actuals fell inside the 80% / 95% bands built from windows 1-3 |
| `reconciliation_final_exam.csv` | Final-exam MAPE of base vs reconciled forecasts (site series and company totals) |
| `reconciled_point_forecast.csv` | Reconciled weekly forecasts for all 64 series (60 sites x metrics + 4 company totals) |
| `validation_vs_truth.csv` | Cleaned weekly values vs the simulator's true values (possible only because data is simulated) |

Assumptions: grid emission factor 0.79 kg CO2e/kWh (CEA CO2 Baseline Database, FY2019-20 India average),
diesel 2.68 kg CO2e/litre. Emissions = energy x 0.79 + diesel litres x 2.68.
