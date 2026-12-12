# Data dictionary (all data is SIMULATED - fictional company, fictional sites)

Created by `src/generate_data.py` (fixed random seed, so it can be regenerated exactly).

| File | Rows | What it is |
|---|---|---|
| `meter_readings_raw.csv.gz` | ~392k | Hourly readings, 31 Mar 2025 - 29 Mar 2026 (52 weeks). Columns: timestamp, site_id, meter_id, metric (energy_kwh / water_kl / diesel_l), value, unit |
| `monthly_invoices_raw.csv` | 621 | Monthly utility invoices Apr 2025 - Mar 2026: invoice_id, site_id, utility, billing_month, billed_qty, unit, amount_inr, issue_date |
| `prior_year_weekly_totals.csv` | 2,340 | FY2024-25 weekly totals (Mon-start) from the old billing system, per site and metric |
| `meter_register.csv` | 54 | Every meter, and which new meter replaced which old one |
| `site_master.csv` | 15 | Site name, area, type, floor area |
| `holidays.csv` | - | Diwali, Holi, Ganesh Chaturthi and public holidays for both years (dates approximate) |

## Known data-quality problems (on purpose - to be fixed in the cleaning step)
- 9 meter replacements: meter_id changes mid-year; some have a 24 h overlap (duplicate hours), some a gap; one new water meter (S09) reports in litres instead of kL
- Missing diesel generator logs at 7 sites (rows absent or value empty)
- Monthly invoices duplicated (exact copies) or re-issued (same invoice_id, slightly different quantity)
- Spikes, negative values, zero and empty sensor dropouts

## Not in the raw data (computed later)
- Emissions (kg CO2e) = grid energy x grid emission factor + diesel litres x diesel emission factor
