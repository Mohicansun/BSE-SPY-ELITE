# JGR SPY Elite — jgr-elite-v0.2 RETIRED (2026-12-04)

## RETIREMENT NOTICE (2026-12-04)

The **jgr-elite-v0.2-candidate** retune (`smooth_sized.json` 100/100 and `smooth_sized_100_90.json` 100/90) is **RETIRED**. The 3-fold anchored walk-forward (086 → 092) FAILED the pass marks at both locked sizes:

- Stitched blind 2016-latest, 100/100: CAGR +14.40% / MaxDD **−21.34%** vs locked +20.51% / −8.95% → **FAIL** (DD breach: 1.5× locked MaxDD = −13.43%).
- Stitched blind 2016-latest, 100/90: CAGR +13.86% / MaxDD **−19.95%** vs locked +19.37% / −8.05% → **FAIL** (DD breach: −12.08%).
- Dave Johnson's untouched settings at 50/50 beat fresh re-tuning on EVERY blind window: fold 1 Dave +16.15% vs fresh +7.23%; fold 2 Dave +21.13% vs fresh +10.98%; fold 3 Dave +17.42% vs fresh +14.23%.
- 093 top-20 Pareto review: **zero of 63 top-20 picks beat Dave on BOTH CAGR AND drawdown** on any fold's blind window at 50/50.

The tuning helps on the tune window (fold-1 tune Calmar 3.76 vs Dave 1.56) but does not generalise — the classic overfit pattern. The retune's tune-window edge does not transfer out of sample.

**The two lock files (`smooth_sized.json`, `smooth_sized_100_90.json`) and the pre-retirement output set remain in this folder for forensic reference only.** They are not to be used for trading.

## Standing BACKUP version

**Dave Johnson's untouched Elite SPY settings at 50/50 with no Bear Hunter** is the standing backup version. On 2007-latest Basis H, Norgate, 0 bp: CAGR +17.81% / MaxDD −10.84% / Calmar 1.64 / Sharpe 1.65. On 2000-latest: +16.93% / −10.84% / Calmar 1.56. Peak exposure 100.00%; cash never below zero. Vendor trade counts: 2342 Trend ORP + 766 MR on Dave's own bars; 2345 ORP + 777 MR on Norgate.

- Settings: the engine's `DEFAULT_SETTINGS` in `C:\BelSogno\Research\elite_program\retune\engine.py`, which is Dave Johnson's published parameterisation of Trend ORP + Mean Reversion (vendor module `elite_spy_system.py` in the delivery folder).
- Sizing: `mr_share_pct=50`, `to_share_pct=50` (dynamic 50/50, Dave's own rule).
- Bear Hunter: off.
- No lock file is written here for this backup — the vendor module IS the settings record, and the directive bars copying vendor code into this folder.

## Pre-retirement content (archived in place)

### Lock 1 — `smooth_sized.json` (100 / 100) — RETIRED
- Source: `stage1_E3` #38515 (Mean Reversion) + `stage1_E4` #20397 (Trend ORP), no Bear Hunter
- Sizing: `mr_share_pct=100, to_share_pct=100`
- SHA-256: `ae653432b175060c0fe90d36971c60ccac73fe04f5a0a6890506c45f78a04d58`
- 2007-latest (tune window extension): CAGR +20.79% / MaxDD −9.98% — **FAILED walk-forward**

### Lock 2 — `smooth_sized_100_90.json` (100 / 90) — RETIRED
- Source: same (E3 #38515 + E4 #20397), no Bear Hunter
- Sizing: `mr_share_pct=100, to_share_pct=90`
- SHA-256: `1836f9abd3e0de6284090bce3cf25a828e26e56d3e714acd79201ddeb503d1e7`
- 2007-latest: CAGR +19.85% / MaxDD −8.81% — **FAILED walk-forward**

## Verification references

- Retirement decision based on `elite_program/walkforward/wf_report_v2.json` (092) and `elite_program/walkforward/pareto/*` (093).
- Original lock reproduce: `elite_program/retune/part1_lock_verify.py`. Still PASSES on tune-window figures; those figures just don't carry forward.

## Boundary

Lock files hold settings only. Dave Johnson's vendor code (`elite_spy_system.py`) and vendor SPY bars live in `C:\BelSogno\SPYForecast\reference\ttm\elite\jeremy\Elite SPY Delivery\` — never copied here, never committed, never emailed.
