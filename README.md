# SPY Elite

Research program — in-house only, NOT production, NOT in any nightly, NO email.

## How to run

```
cd "C:\BelSogno\JGR SPY Elite"
python run_nightly.py
```

One command. Refreshes Norgate bars, runs both long strategies at Dave Johnson's
settings (Mean Reversion 50 / Trend ORP 50, Bear Hunter long sleeve OFF), applies
the short leg (short below 200-day on MR sell, 8% stop, level-reading trend-gauge
cover), writes the family-set outputs under `outputs/` with a dated archive copy
of the key files, and appends a row to `live/live_ledger.csv`.

Open `outputs/daily_report.html` for the operator-facing report (headline figures
on 2000 / 2007 / 2012 / 2016 windows, annual table vs S&P 500 + the v1.0.0
comparison column, drawdown episodes, charts, next-session line with the short-
leg block). Open `outputs/audit_elite.html` for internals. Open
`outputs/tearsheet.html` for the short summary.

## Two series published every night

- **v1.1.0 (program)** — Dave Johnson 50/50 long sleeves + short leg.
- **v1.0.0 (comparison)** — Dave Johnson 50/50 long sleeves only, no short.

The v1.0.0 line is drawn as a thin dotted comparison on the equity and year
charts and is a separate column in `annual_returns.csv` and the daily report's
annual table.

## Standing version (spy-elite-v1.1.0, directive 098, 2026-12-05)

Dave Johnson's untouched 50 / 50 long sleeves + short leg below the 200-day with
an 8% stop. **Rule frozen 2026-12-05.** On 2007-latest Basis H, Norgate, 0 bp:
CAGR **+21.50%** / MaxDD **−9.89%** / Calmar 2.17. v1.0.0 comparison on the
same window: +17.81% / −10.84%. Headline widens at every window:

| Window | v1.1.0 | v1.0.0 |
|---|---|---|
| 2000 to latest | +20.77% / −9.89% | +16.92% / −10.84% |
| 2007 to latest | +21.50% / −9.89% | +17.81% / −10.84% |
| 2012 to latest | +17.09% / −9.89% | +15.84% / −10.20% |
| 2016 to latest | +19.83% / −9.89% | +17.71% / −10.20% |

Peak |long|+|short| = 100% at entry sizing (operator's rule 3). Cash never below
zero. Vendor trade counts on Norgate: 2,345 Trend ORP, 777 Mean Reversion, short
trades 112 (2007-latest). See `CHANGELOG.md` for the rule in plain words and
the 097 evidence.

**Rollback to v1.0.0:** see `ROLLBACK.md` — a one-line change to the `VERSION`
file turns the short leg off and every output + harness gate follows.

## Folder layout

- `run_nightly.py` — single operator command
- `publisher/` — clone of SPY Forecast V1 family code (charts_v88.py,
  daily_report.py, css.py) plus Elite-specific adapter (elite_adapter.py).
  Charts and HTML are produced entirely by this code; `run_nightly.py` has
  zero plotting calls.
- `tools/elite_harness.py` — 10 applicable gates (G01-G10); non-applicable
  gates listed in the harness output.
- `live/live_ledger.csv` + `live/archive/` — append-only ledger of every
  nightly's published instructions, filled in with next-day actuals; harness
  gate G09 fails if any earlier row changed. Freeze date: 2026-12-05.
- `VERSION`, `CHANGELOG.md`, `README.md`, `ROLLBACK.md`, `LOCKED.md`
- `outputs/` — family-set files, year panels, crisis panels, archive/.
- `_retired_v0.2/` — forensic reference only.

## Boundary

Vendor code (`elite_spy_system.py`) and vendor SPY bars stay in
`C:\BelSogno\SPYForecast\reference\ttm\elite\jeremy\Elite SPY Delivery\` and are
loaded from that path at run time. No vendor code or threshold list is copied
here (harness gates G07 and G10 enforce this). No balances, no dollar amounts.
No email, no git, no scheduled task, no orders placed; nothing leaves the
machine.
