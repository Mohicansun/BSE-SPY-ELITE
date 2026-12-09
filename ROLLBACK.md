# Rollback — SPY Elite v1.1.0 → v1.0.0

The standing version is `spy-elite-v1.1.0` (long sleeves + short leg below the
200-day, 8% stop). Rolling back to `spy-elite-v1.0.0` (long sleeves only, no
short) is a one-line change.

## The switch

`run_nightly.py` reads the file `VERSION` and turns the short leg ON iff that
file contains the string `v1.1` (case-sensitive). Everything else — the
publisher, the harness gates, the ledger — is unchanged. Switch OFF with:

```
# in CMD (Windows):
cd "C:\BelSogno\JGR SPY Elite"
ren VERSION VERSION.v1.1.0.bak
echo spy-elite-v1.0.0 (Dave Johnson settings, 50/50, no Bear Hunter) > VERSION
python run_nightly.py
```

The next nightly run writes v1.0.0 outputs (no short trades, no short columns,
short_leg_enabled=False in `harness_result.json`). G02 reproduces equity_H
against `retune/picks/1_dave/daily_results.csv` to 1e-6 relative.

## Verification after rollback

- `outputs/harness_result.json` -> `"short_leg_enabled": false`.
- `outputs/daily_results_elite.csv` -> `short_on` column is all False and
  `short_size_pct` all 0.
- `outputs/trade_log.csv` -> no rows with `strategy = "Short (SPY)"`.
- Headline (2007-latest) -> CAGR +17.81% / MaxDD −10.84% (within 0.02 pt of
  the standing v1.0 locked figures).

## Rolling forward again

Swap the two files back:

```
cd "C:\BelSogno\JGR SPY Elite"
del VERSION
ren VERSION.v1.1.0.bak VERSION
python run_nightly.py
```

v1.1.0 is back; the short leg resumes from its state at the latest bar.
