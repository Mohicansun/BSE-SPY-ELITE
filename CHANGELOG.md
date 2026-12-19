# SPY Elite changelog

## spy-elite-v1.2.0 (2026-12-18, directive 180) — CANDIDATE: long only

Operator decision 2026-12-18. SPY Elite stops shorting because Elite trades in
the RBC account, which cannot short; keeping it long-only keeps accounts and
reporting clean. Multi-Strategy and SPY Forecast keep their shorts
independently.

**Code change (one file):**
- `run_nightly.py`: `SHORT_LEG_ENABLED = ("v1.1" in VERSION)` → `SHORT_LEG_ENABLED = False` (explicit, not version-keyed, so a future "v1.1x" or "v1.2x" tag cannot flip the short back by accident). Comment names the directive.

**Metadata:**
- `VERSION` → `spy-elite-v1.2.0 (long only: Trend ORP + MR 50/50, short leg off — RBC cannot short)`.
- Reports: the short row disappears, the "pending short" line never prints, and the emitted equity series is `equity_H_v10` (long-only) rather than `equity_H_v11` (with short) per the existing `SHORT_LEG_ENABLED` branch at `run_nightly.py:726`.
- `live\live_ledger.csv` is NOT reset; the version change is stamped in `VERSION` and in report metadata.

**Byte-identity:** with `SHORT_LEG_ENABLED = False`, Elite reproduces v1.0.0's long-only daily series byte-for-byte. Verified: max |Δ daily_return| = 0 on the full backtest.

**Rollback:** `rollback_elite_v120.bat` restores `_backup_v110_to_v120_<date>` over production, reverting to v1.1.0.

## spy-elite-v1.1.0 (2026-12-05, directive 098) — STANDING

Short-leg added on top of Dave Johnson's 50/50 long sleeves.

**The rule (frozen 2026-12-05):**
Short SPY at the open where Mean Reversion sells, if the signal-bar close is
below its 200-day simple average. Size 50% of the book. Cover at the FIRST of:
(a) Mean Reversion buys again, at that open; (b) Bear Hunter ENTRY signal
(read-only from V87's `daily_results.csv`), at the next open; (c) Trend ORP's
trend gauge above its threshold at any close after entry (level reading, not
transition), at the next open; (d) 8% stop above entry — open above fills at
open; otherwise a high reaching the stop fills at the stop. One short at a
time. |Long| + |Short| never above 100% of the book. Basis H, 0 bp, short pays
SPY dividends, cash earns BIL/SHY.

**Why the switch from 097's transition reading to 098's level reading:** 097
implemented "turns ON" as a transition, which left a long Trend ORP position
and the short on together on 62 days (2007-latest) / 118 days (full range).
The level reading covers the short the moment the trend gauge comes above its
threshold at any close, cutting TO AND short overlap to 25 days (2007-latest)
and preserving most of the short-leg uplift.

**097 evidence (five lines):**
- Engine confirms the reference study: transition reading reproduces +22.07% /
  −9.89% at 2007-latest EXACTLY; level reading is +21.50% / −9.89%.
- Unseen years before 2007: 84 shorts, avg +0.75%, 65.5% winners, worst −8.35%
  (first trade with the rule back-tested on ~15 years nobody looked at).
- Halves 2007-2016 and 2017-latest both improved by the short leg.
- Other tickers on each's own MR + 200-SMA: QQQ +0.77%/N=96, IWM +0.30%/N=146,
  DIA +0.81%/N=99 — idea is positive-return on all three.
- Shorts since 2023: 10 trades; 3 winners including the 2025-04-02 BH-cover on
  Tariff Day; 7 trades with modest moves.

**Build:**
- Short leg lives in `C:\\BelSogno\\Research\\elite_program\\retune\\short_overlay.py`
  (the engine path `run_nightly.py` imports). Switch OFF reproduces v1.0.0 byte-
  identically; switch ON produces v1.1.0 as the program line and v1.0.0 as the
  thin comparison line on the equity and year charts and as a column in the
  annual table.
- Tomorrow block: next-session date from the US exchange calendar; per-condition
  PASS/FAIL for Trend ORP (entry filter / exit filter), Mean Reversion (8 entry
  or 8 exit conditions by name, no threshold values), and the short leg's four
  cover conditions; target long / short / net% of book.
- Live tracking ledger: `live/live_ledger.csv` appended every nightly run;
  prior rows are frozen under a hash-based harness gate.
- Harness gates: G01 files_present, G02 equity_reproduce (v1.0), G03 window
  metrics (switches target set by SHORT_LEG_ENABLED), G04 exposure bounds,
  G05 trade counts, G06 no $digit, G07 vendor-import-only, G08 archive,
  G09 ledger integrity, G10 no vendor thresholds.
- Rollback: a single-line switch returns to v1.0.0 — see `ROLLBACK.md`.

## spy-elite-v1.0.0 (2026-12-05, directive 095)

- Rebuild the output set as a clone of the ULTIMATE / SPY Forecast V1 family — same files, same names, same look.
- `run_nightly.py` is the single operator command: refresh Norgate bars, run the two strategies, write every family output, archive dated copies, print the next-session instruction.
- `publisher/` holds clones of ULTIMATE's publisher + charts code (byte-copied then renamed for Elite — see `publisher/CLONE_DIFF.txt`).
- `tools/elite_harness.py` cloned from ULTIMATE's `tools/ultimate_harness.py`.
- Standing version is Dave Johnson's untouched settings, `mr_share_pct=50`, `to_share_pct=50`, Bear Hunter OFF. No lock file is read — the engine defaults ARE the vendor's parameterisation.
- Housekeeping: v0.2 retune outputs and the 094 one-off build moved into `_retired_v0.2/`. The top-level `outputs/` holds only the family set.
- Exposure fix: 094's `total_exposure_pct` column was computed from `invested_eod / equity_H_plus_BH` where no BH column existed; it peaked at 85% because the normalisation was wrong on days a sleeve entered mid-bar. 095 recomputes exposure as `(to_shares + mr_shares) × C[t] / equity_H[t]`, matching the engine's own invariant.

## jgr-elite-v0.2-RETIRED (2026-12-04)

Retune candidate failed the walk-forward (086 → 092). See `_retired_v0.2/`.

## jgr-elite-v0.1 (2026-12-02, directive 070)

Initial Elite SPY research program; Dave Johnson's Trend ORP + Mean Reversion with Bear Hunter overlay.
