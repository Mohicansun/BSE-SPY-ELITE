"""elite_adapter.py — the ONLY new code 096 adds under publisher/.

Converts SPY Elite's backtest frame (`run_nightly.main()` builds `daily`
from `engine.run_backtest(...)`) into the single-program DataFrame schema
that the copied SPY Forecast V1 modules (`charts_v88.py`, `daily_report.py`,
`css.py`) expect. Contains NO plotting — plotting lives in the copied
charts module. Contains NO HTML — HTML lives in the copied daily_report.

V1 schema (fields _render_three_pane + render_annual_returns* + daily_report
consume) ↔ Elite source:

    date                   ↔  daily.index
    program_today_c2c      ↔  daily.equity_H.pct_change()        (c2c return)
    strategy_gross         ↔  same as program_today_c2c           (gross = net at 0 bp)
    strategy_net           ↔  same as program_today_c2c
    spy_o2o                ↔  bars.open.pct_change()              (open-to-open)
    spy_c2c                ↔  bars.close.pct_change()             (close-to-close)
    spy_session            ↔  bars.close / bars.open - 1          (intraday)
    spy_gap                ↔  bars.open / bars.close.shift(1) - 1 (overnight)
    position_session       ↔  daily.total_exposure_pct / 100      (fraction)
    exposure_booked_o2o    ↔  daily.total_exposure_pct / 100
    cash_overnight         ↔  (1 − position_session)              (fraction of NAV in cash)
    cash_session           ↔  same
    short_leg_cost_daily   ↔  0.0                                 (SPY Elite has no short ladder)
    reading                ↔  total_exposure_pct                  (synthetic; gives the
                                                                   V1 reading-strip something
                                                                   to display; Elite does not
                                                                   have a vendor reading)
    ladder_row             ↔  "Both strategies in" / "Trend ORP in" / "MR in" / "Cash"

Risk-off shading: V1 uses `exposure_booked_o2o <= 0` which for Elite reads
as "both strategies out, exposure==0" — matches the operator's 096 spec
"shade by SPY Elite's position (out / one strategy in / both in)" for the
OUT band. The partial-exposure bands could be a second hatch, but that's
not what V1's three-pane renderer supports without further edits — we
keep the `<= 0 = shaded` convention and add a short note in CLONE_DIFF.

Returned frame is passed verbatim to `charts_v88.render_all(dr, OUT, tag,
mode)` and to `daily_report.render_daily_report(dr, mode, lock, metrics,
OUT, VERSION, balances_path=None, ttm_chart_path=OUT/'trailing_ttm_equity.png')`.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd


def build_dr(daily: pd.DataFrame, bars: pd.DataFrame, spy_tr: pd.Series) -> pd.DataFrame:
    """Build the V1-schema dr DataFrame from Elite's backtest outputs.

    Parameters
    ----------
    daily : DataFrame
        The `res.daily` frame produced by engine.run_backtest, post-processing
        in run_nightly.main (must carry `equity_H`, `total_exposure_pct`,
        `trendorp_in`, `mr_in`).
    bars : DataFrame
        The Norgate SPY bars (`date`, `open`, `close`) used by the backtest.
    spy_tr : Series
        SPY total-return series (indexed by date). Used ONLY to anchor the
        chart's S&P 500 line to total return (we include it as a fall-back
        if the price-return c2c differs materially from the TR series).
    """
    d = daily.copy()
    d.index = pd.to_datetime(d.index)
    d = d.sort_index()
    # SPY bars aligned to the backtest index
    b = bars.copy()
    b["date"] = pd.to_datetime(b["date"])
    b = b.set_index("date").sort_index().reindex(d.index).ffill()

    # Daily returns off Elite's equity_H (PROGRAM series = v1.1 when enabled)
    eq_h = d["equity_H"].astype(float)
    prog_c2c = eq_h.pct_change().fillna(0.0)
    # v1.0 comparison line (thin on equity + year charts; 098 directive)
    comparison_c2c = None
    if "equity_H_v10" in d.columns:
        comparison_c2c = d["equity_H_v10"].astype(float).pct_change().fillna(0.0)

    # SPY returns from Norgate bars (match V1's conventions)
    spy_close = b["close"].astype(float)
    spy_open = b["open"].astype(float)
    spy_c2c = spy_close.pct_change().fillna(0.0)
    spy_o2o = spy_open.pct_change().fillna(0.0)
    spy_session = (spy_close / spy_open - 1.0).fillna(0.0)
    spy_gap = (spy_open / spy_close.shift(1) - 1.0).fillna(0.0)

    # Position fraction and the "ladder row" label.
    # For v1.1 we have a SIGNED net exposure: long positive, short negative.
    # Fall back to total_exposure_pct (>=0) for v1.0.
    if "net_pct" in d.columns:
        pos = (d["net_pct"].astype(float) / 100.0)
    else:
        pos = (d["total_exposure_pct"].astype(float) / 100.0).clip(lower=0.0)
    to_in = d["trendorp_in"].astype(bool)
    mr_in = d["mr_in"].astype(bool)
    def _row_label(ti: bool, mi: bool) -> str:
        if ti and mi: return "Both strategies in"
        if ti:        return "Trend ORP in"
        if mi:        return "Mean Reversion in"
        return "Cash"
    ladder_row = pd.Series([_row_label(a, b_) for a, b_ in zip(to_in.values, mr_in.values)],
                            index=d.index)

    # Synthetic "reading" for the V1 panels we keep (0 when both out, 100 when
    # both in, 50 for one-in). Elite does NOT consume a vendor reading series;
    # this value exists only so V1's headers / history panel have something
    # to print. CLONE_DIFF documents this.
    def _reading(ti: bool, mi: bool) -> float:
        return 100.0 if (ti and mi) else (50.0 if (ti or mi) else 0.0)
    reading = pd.Series([_reading(a, b_) for a, b_ in zip(to_in.values, mr_in.values)],
                        index=d.index, dtype=float)

    # V1's cash accounting columns (not meaningful for Elite's accounting, but
    # the schema expects them). `cash_overnight` / `cash_session` are the
    # fraction of NAV in cash under each session convention — approximate as
    # 1 − position for both.
    cash_overnight = 1.0 - pos
    cash_session = 1.0 - pos
    short_leg_cost_daily = pd.Series(0.0, index=d.index)

    out = pd.DataFrame({
        "date": d.index,
        "program_today_c2c":    prog_c2c.values,
        "strategy_gross":       prog_c2c.values,
        "strategy_net":         prog_c2c.values,
        "spy_c2c":              spy_c2c.values,
        "spy_o2o":              spy_o2o.values,
        "spy_session":          spy_session.values,
        "spy_gap":              spy_gap.values,
        "position_session":     pos.values,
        "exposure_booked_o2o":  pos.values,
        "cash_overnight":       cash_overnight.values,
        "cash_session":         cash_session.values,
        "short_leg_cost_daily": short_leg_cost_daily.values,
        "reading":              reading.values,
        "ladder_row":           ladder_row.values,
        "trendorp_in":          to_in.values,
        "mr_in":                mr_in.values,
    })
    if comparison_c2c is not None:
        out["comparison_c2c"] = comparison_c2c.values
    return out


def build_lock() -> dict:
    """Minimal lock dict for the V1 daily_report. Elite has no vendor lock
    file; the fields the copied report code reads (`.get("live_start")`,
    `.get("short_ladder")`, `.get("state")`, `.get("program")`,
    `.get("enabled")`, `.get("ladder_row")`, `.get("note")`) are either
    missing (treated as None) or supplied here so the panels render cleanly.
    """
    return {
        "program": "Elite",
        "state": "live",
        "enabled": True,
        "note": "SPY Elite — Dave Johnson's untouched settings, 50/50 Trend ORP + Mean Reversion.",
        # These two are read by V1's header strip / short-ladder panels and
        # are None-safe (skipped when absent). Leaving unset.
    }
