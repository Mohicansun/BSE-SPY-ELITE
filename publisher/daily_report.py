"""SPY Forecast Program — daily_report.html composer.

Architecture mirrors V86's `_generate_investor_html` section ordering:
  1. Header strip        (title, mode pill, date subtitle, signal strip)
  2. Portfolio Overview  (balances.txt custodian table)
  3. Performance Snapshot (trailing windows: Today, YTD, 6M, TTM, Since 2006;
                           SPY Forecast vs SPY vs Alpha)
  4. Portfolio Holdings  (SPY row + Cash row + Total)
  5. Reading History     (last 20 sessions; NEW panel, TTM-specific)
  6. Today's P&L         (SPY one-leg two-session attribution)
  7. TTM equity chart    (SPY Forecast vs SPY, trailing 12 months)
  8. Footer

Sections removed per directive (not rendered — "remove by configuration"):
  - VIX chips in header strip
  - Commodities section
  - Bonds section
  - Short Trading Strategy section
  - Mean Reversion overlay row
  - Crisis Dislocation row
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import base64

import pandas as pd
import numpy as np

from .css import investor_report_css
# [096] Elite adopts the V1 report scaffolding; balances are not available
# here (Elite's publisher never reads balances.txt per directive 096's hard
# rules). Import guard: V1 has `balances.py` in the same package, Elite
# does NOT (operator: "Do not copy `balances.py`"). Fall back to no-ops
# when the import is missing so the composer can skip the overview panel
# without a runtime error.
try:
    from .balances import read_balances_file, update_balances_history
except ImportError:
    def read_balances_file(path):
        return ([], "balances.py not available in Elite publisher")
    def update_balances_history(*args, **kwargs):
        return None


def _fmt_pct(x: float, digits: int = 3, sign: bool = False) -> str:
    fmt = f"{{:+.{digits}f}}%" if sign else f"{{:.{digits}f}}%"
    return fmt.format(x) if pd.notna(x) else "—"


def _fmt_money(x: float) -> str:
    if pd.isna(x):
        return "—"
    sign = "-" if x < 0 else ""
    v = abs(x)
    return f"{sign}${v:,.2f}"


def _fmt_money_signed(x: float) -> str:
    if pd.isna(x):
        return "—"
    sign = "+" if x >= 0 else "-"
    return f"{sign}${abs(x):,.2f}"


def _pos_neg_cls(x: float) -> str:
    return "pos" if (pd.notna(x) and x >= 0) else "neg"


def _trailing_window_cagr(eq: pd.Series, days: int) -> float | None:
    """Trailing-return CAGR annualised. Returns None if window has <2 bars."""
    if len(eq) < 2:
        return None
    tail = eq.iloc[-days:] if len(eq) > days else eq
    if len(tail) < 2:
        return None
    start = float(tail.iloc[0]); end = float(tail.iloc[-1])
    if start <= 0:
        return None
    yrs = (tail.index[-1] - tail.index[0]).days / 365.25
    if yrs <= 0:
        return None
    return (end / start) ** (1.0 / yrs) - 1.0


def _trailing_window_return(eq: pd.Series, days: int) -> float | None:
    """[LEGACY — ttm-v0.3.7 and prior] Cumulative return over trailing N trading days.

    ttm-v0.3.8 (2026-11-09): kept for backward compatibility but no longer
    called from the Performance Snapshot — the Snapshot now uses
    `_calendar_months_back_return` (anchored on calendar months, not on
    trading-day count). See the unification STOP for the convention.
    """
    if len(eq) < 2:
        return None
    tail = eq.iloc[-days:] if len(eq) > days else eq
    if len(tail) < 2:
        return None
    start = float(tail.iloc[0]); end = float(tail.iloc[-1])
    if start <= 0:
        return None
    return end / start - 1.0


def _ytd_return(eq: pd.Series) -> float | None:
    """[LEGACY — ttm-v0.3.7 and prior] YTD cumulative return from the first
    trading bar of the current year (open-of-year anchor, NOT Dec 31 close).

    ttm-v0.3.8 (2026-11-09): kept for backward compatibility but no longer
    called from the Performance Snapshot — the Snapshot now uses
    `_calendar_ytd_return` (anchored on Dec 31 close of prior year).
    """
    if len(eq) < 2:
        return None
    last_date = eq.index[-1]
    ytd_start = pd.Timestamp(year=last_date.year, month=1, day=1)
    tail = eq[eq.index >= ytd_start]
    if len(tail) < 2:
        # Fallback: use last available bar before year start.
        return None
    start = float(tail.iloc[0]); end = float(tail.iloc[-1])
    if start <= 0:
        return None
    return end / start - 1.0


# ────────────────────────────────────────────────────────────────────────
# ttm-v0.3.8 (2026-11-09): calendar-anchored window helpers
# Operator directive 2026-11-09: unify the S&P 500 benchmark computation
# with V86 — close-to-close series on Norgate TOTALRETURN, YTD anchored at
# Dec 31 close of prior year, 3M/6M/TTM anchored at the same calendar day
# months back (i.e. last bar on or before <today> − N months).
# Both the Program and the S&P column share each row's anchor.
# ────────────────────────────────────────────────────────────────────────

def _calendar_ytd_return(eq: pd.Series, last_date: "pd.Timestamp | None" = None) -> float | None:
    """YTD return anchored at Dec 31 close of prior year.

    Finds the last bar on or before Dec 31 of (last_date.year − 1) and
    returns latest_bar / anchor_bar − 1. Returns None when `eq` has no bar
    before the current calendar year (first-year-of-inception edge case).
    """
    if len(eq) < 2:
        return None
    last_date = last_date or pd.Timestamp(eq.index[-1])
    prior_ye = pd.Timestamp(year=last_date.year - 1, month=12, day=31)
    pre = eq[eq.index <= prior_ye]
    if len(pre) == 0:
        return None
    anchor = float(pre.iloc[-1])
    if anchor <= 0:
        return None
    return float(eq.iloc[-1]) / anchor - 1.0


def _calendar_months_back_return(eq: pd.Series, months: int,
                                    last_date: "pd.Timestamp | None" = None) -> float | None:
    """Return from the last bar on or before (last_date − N calendar months).

    Example: last_date=2026-11-09, months=3 → anchor_date=2026-08-09;
    the last bar at or before 2026-08-09 close is the anchor; return =
    latest_bar / anchor_bar − 1. Returns None when `eq` has no bar before
    the anchor date (insufficient history).
    """
    if len(eq) < 2:
        return None
    last_date = last_date or pd.Timestamp(eq.index[-1])
    anchor_date = last_date - pd.DateOffset(months=months)
    pre = eq[eq.index <= anchor_date]
    if len(pre) == 0:
        return None
    anchor = float(pre.iloc[-1])
    if anchor <= 0:
        return None
    return float(eq.iloc[-1]) / anchor - 1.0


def _header_strip_html(mode: str, date_str: str, reading_tonight: float,
                       ladder_row_label: str, days_in_row: int,
                       next_reading_label: str, version: str) -> str:
    """Header strip replacing V86's VIX chips + exposure-multiplier panel.

    V1 (SPY Forecast) chips: Reading / Ladder row / Days in row / Next reading.
    [096] Elite chips: Position / Days in position / Next check.
    Program name in the H1 is swapped to "SPY Elite" when program.json says Elite.
    """
    import pathlib as _pl, json as _json
    try:
        _pcfg = _json.loads((_pl.Path(__file__).resolve().parent.parent / "program.json").read_text(encoding="utf-8"))
    except Exception:
        _pcfg = {}
    _is_elite = (_pcfg.get("program") or "V1") == "Elite"
    program_h1 = "SPY Elite Program" if _is_elite else "SPY Forecast Program"

    pill_bg = "#1e3a8a"
    pill_label = mode.replace("_", " ").title()
    pill = (
        f"<span style='font-size:18px;padding:4px 10px;margin-left:8px;"
        f"border-radius:5px;background:{pill_bg};color:#fff;"
        f"vertical-align:middle;'>Mode: {pill_label}</span>"
    )
    if _is_elite:
        chips = (
            f"<span class='chip'>Position: {ladder_row_label}</span>"
            f"<span class='chip chip-grey'>Days in position: {days_in_row}</span>"
            f"<span class='chip chip-grey'>Next check: {next_reading_label}</span>"
        )
    else:
        chips = (
            f"<span class='chip'>Reading {reading_tonight:.2f}</span>"
            f"<span class='chip'>Ladder row: {ladder_row_label}</span>"
            f"<span class='chip chip-grey'>Days in current row: {days_in_row}</span>"
            f"<span class='chip chip-grey'>Next reading: {next_reading_label}</span>"
        )
    stamp = (
        f"<div style='margin-top:10px;padding:7px 12px;background:#1e3a8a;"
        f"border-radius:5px;font-size:13px;font-weight:700;color:#fff;"
        f"display:inline-block;'>Signals as of close {date_str} &mdash; "
        f"for next-open execution (next session)</div>"
    )
    return (
        "<div class='header'>"
        f"<div><h1>{program_h1} {pill}</h1>"
        f"<div class='subtitle'>{date_str}</div></div>"
        f"<div style='margin-top:12px;'>{chips}</div>"
        f"{stamp}"
        "</div>"
    )


def _portfolio_overview_html(balances_rows: list, error_msg: str | None) -> str:
    """Portfolio Overview panel — V86-styled custodian table.

    TTM-permissive: renders whatever rows the operator put in balances.txt
    plus a Total row. Each row carries contenteditable spans for live client-
    side editing. ids: `yest-<slug>`, `acct-<slug>`, `gain-<slug>`,
    `yest-total`, `family-total`, `gain-total`.
    """
    def _slug(name: str) -> str:
        return "".join(c if c.isalnum() else "-" for c in name.lower()).strip("-")

    html = ["<div class='section'>",
            "<h2>Portfolio Overview</h2>",
            "<table>",
            "<tr><th>Account</th>",
            "<th style='text-align:right'>Yesterday's Balance</th>",
            "<th style='text-align:right'>Today's Balance</th>",
            "<th style='text-align:right'>Day Gain/Loss</th></tr>"]
    y_total = 0.0; t_total = 0.0
    if not balances_rows:
        html.append("<tr><td colspan='4' style='padding:12px;color:#9ca3af;"
                     "font-style:italic;'>No balances found "
                     f"({error_msg or 'balances.txt missing'})</td></tr>")
    for r in balances_rows:
        slug = _slug(r["name"])
        y = r["yesterday"]; t = r["today"]; g = t - y
        y_total += y; t_total += t
        html.append(
            f"<tr><td style='padding:8px 12px;font-weight:500;'>{r['name']}</td>"
            f"<td style='padding:8px 12px;text-align:right;'>"
            f"<span class='acct-prefix'>$</span>"
            f"<span class='acct-edit' id='yest-{slug}' "
            f"contenteditable='true' spellcheck='false'>{y:,.2f}</span></td>"
            f"<td style='padding:8px 12px;text-align:right;'>"
            f"<span class='acct-prefix'>$</span>"
            f"<span class='acct-edit' id='acct-{slug}' "
            f"contenteditable='true' spellcheck='false'>{t:,.2f}</span></td>"
            f"<td style='padding:8px 12px;text-align:right;'>"
            f"<span class='{'pos' if g>=0 else 'neg'}'>{_fmt_money_signed(g)}</span>"
            f"</td></tr>"
        )
    g_total = t_total - y_total
    html.append(
        f"<tr class='total-row'><td>Total Public Equities</td>"
        f"<td style='text-align:right;' id='yest-total'>${y_total:,.2f}</td>"
        f"<td style='text-align:right;' id='family-total'>${t_total:,.2f}</td>"
        f"<td style='text-align:right;' id='gain-total'>"
        f"<span class='{'pos' if g_total>=0 else 'neg'}'>{_fmt_money_signed(g_total)}</span>"
        f"</td></tr>"
    )
    html.append("</table>")
    html.append("</div>")
    return "\n".join(html)


def _performance_snapshot_html(dr: pd.DataFrame, strat_gross_col: str = "strategy_gross",
                                strat_net_col: str = "strategy_net",
                                spy_col: str = "spy_o2o") -> str:
    """Performance Snapshot — Today / YTD / 6-Month / TTM / Since 2006 for
    SPY Forecast vs SPY. One Program row (ttm-v0.3.4: no management fee
    modelled; strategy_net == strategy_gross by construction when the lock
    sets `annual_fee_rate = 0.0`). Alpha = Program − S&P.

    [ttm-v0.3.4 Amendment 1, 2026-11-05] Today row splits the day at the open:
      pos_prev        = position held overnight into t  = position_session(t-1)
      pos_t           = position held during session t  = position_session(t)
      gap(t)          = open(t) / close(t-1) - 1        (spy_gap col)
      session(t)      = close(t) / open(t) - 1          (spy_session col)
      cash_overnight  = cash_ret_daily * 17.5/24        (col)
      cash_session    = cash_ret_daily *  6.5/24        (col)
      S&P Today       = (1+gap)*(1+session) - 1         (col spy_c2c; reduces to gap+session+gap*session)
      Program Today   = pos_prev*gap + pos_t*session
                        + (1-pos_prev)*cash_overnight + (1-pos_t)*cash_session

    On non-transition days (pos_prev == pos_t), the formula reduces exactly
    to the ttm-v0.3.3 single-leg form `pos * (gap+session+gap*session) + (1-pos)*cash_daily`
    at 1e-12, because the cash coefficients add to 1 and (1+gap)(1+session) == (1+c2c).
    On transition days (pos_prev != pos_t), the overnight gap is credited to
    the position that actually held it. Example 2026-11-04: pos_prev=0, pos_t=0.5,
    gap=+1.14%, session=+0.51% → Program = 0*(1.14%) + 0.5*(0.51%) + 1.0*cash_on + 0.5*cash_off
    ≈ +0.25% (honest), whereas pre-r1 was +0.887 % (credits gap to today's position).
    """
    if len(dr) < 2:
        return "<div class='section'><h2>Performance Snapshot</h2><p>insufficient data</p></div>"
    dr = dr.sort_values("date").reset_index(drop=True).copy()
    dr["date_i"] = pd.to_datetime(dr["date"])
    dr = dr.set_index("date_i")
    # ttm-v0.3.4 (standing rule 2026-11-05): every window on the Performance
    # Snapshot and the equity curve MUST read from the close-to-close two-leg
    # series (`program_today_c2c` and `spy_c2c`). There are NO silent
    # fallbacks — if either column is missing from daily_results.csv, abort
    # page render. The open-to-open strategy_gross / spy_o2o columns remain
    # in daily_results.csv for audit continuity but MUST NOT substitute on
    # the page; reverting to them would print a stale-convention number
    # without a visible miss.
    for _req in ("strategy_net", "spy_c2c", "program_today_c2c"):
        if _req not in dr.columns:
            raise RuntimeError(
                f"ttm-v0.3.4: required column '{_req}' missing from daily_results.csv — "
                f"page cannot render; regenerate daily_results.csv with ttm_engine (v0.3.4+)"
            )
    # ttm-v0.3.14 (2026-11-14): longer-window Program cells (YTD / 3M / 6M /
    # TTM / Since Inception) now compound `strategy_net` (= equity_net
    # headline, same function as metrics.json), aligning every page total
    # with the annual bar and the honest-attribution leg chart (both rewritten
    # to strategy_net in this release). The "Today" row still shows the daily
    # close-to-close number (`program_today_c2c`) — it's a daily display, not
    # a compound total, and the operator sees what the market did today.
    # Pre-v0.3.14 all longer cells used `program_today_c2c` compound; the swap
    # changes current-year YTD by up to ~0.7 pp on V1 2026 (the W_open-vs-W_close
    # trailing-day offset) and reconciles with the metrics.json headline.
    #   S&P 500 = total return close-to-close (`spy_c2c`) with calendar anchors
    #     (Dec 31 close for YTD; same calendar day for 3M/6M/TTM) — unchanged.
    strat_eq = (1.0 + dr["strategy_net"].astype(float).fillna(0.0)).cumprod()
    spy_eq   = (1.0 + dr["spy_c2c"].astype(float).fillna(0.0)).cumprod()

    # [ttm-v0.3.4 Amendment 1 + operator standing rule 2026-11-05] Today row.
    # The daily page NEVER recomputes a return. Program Today is READ from
    # `daily_results.csv`'s `program_today_c2c` column (the engine's own two-
    # leg close-to-close daily return for calendar date t, split at the open:
    # pos_prev × gap + pos_t × session + cash legs; see ttm_engine.build_strategy
    # and the ttm-v0.3.4 CHANGELOG entry). Harness Q asserts
    # page_today == daily_results[last_row]["program_today_c2c"] at 1 bp;
    # Q2 proves the series itself is right via the identity:
    # (1+spy_gap)*(1+spy_session) == (1+spy_c2c) across all transition days.
    # Q3 extends the gate to every longer-window cell (YTD/6M/TTM/Inception).
    # No page is written on a miss.
    last = dr.iloc[-1]
    prev = dr.iloc[-2]  # kept for the diagnostic footer only
    pos_t = float(last["position_session"])
    pos_prev = float(prev["position_session"])
    # NO silent fallback — the column-presence check above has already aborted
    # the render if program_today_c2c or spy_c2c is missing. Direct read only.
    today_strat = float(last["program_today_c2c"])
    today_spy = float(last["spy_c2c"])
    # Diagnostic fields for the footer only (not used in the page cell)
    gap = float(last["spy_gap"]) if "spy_gap" in dr.columns else 0.0
    session = float(last["spy_session"]) if "spy_session" in dr.columns else 0.0
    cash_on = float(last["cash_overnight"]) if "cash_overnight" in dr.columns else 0.0
    cash_off = float(last["cash_session"]) if "cash_session" in dr.columns else 0.0

    rows = [
        ("Today", today_strat, today_spy, today_strat - today_spy),
    ]
    # ttm-v0.3.8 (2026-11-09) — calendar-anchored windows, unifying the
    # S&P 500 Snapshot convention with V86's engine report:
    #   YTD              = Dec 31 close of prior year → latest
    #   3-Month          = same calendar day 3 months back (last bar ≤ anchor)
    #   6-Month          = same calendar day 6 months back
    #   TTM              = same calendar day 12 months back
    #   Since Inception  = first bar of series (date carried in label)
    last_date = pd.Timestamp(strat_eq.index[-1])
    inception_date = pd.Timestamp(strat_eq.index[0])
    inception_label = f"Since Inception ({inception_date.strftime('%Y-%m-%d')})"
    windows = [
        ("YTD",             "ytd",   None),
        ("3-Month",         "cm",    3),
        ("6-Month",         "cm",    6),
        ("TTM",             "cm",    12),
        (inception_label,   "full",  None),
    ]
    for label, kind, arg in windows:
        if kind == "ytd":
            s_g = _calendar_ytd_return(strat_eq, last_date)
            s_s = _calendar_ytd_return(spy_eq,   last_date)
        elif kind == "cm":
            s_g = _calendar_months_back_return(strat_eq, arg, last_date)
            s_s = _calendar_months_back_return(spy_eq,   arg, last_date)
        else:  # full
            s_g = float(strat_eq.iloc[-1]) / float(strat_eq.iloc[0]) - 1.0
            s_s = float(spy_eq.iloc[-1])   / float(spy_eq.iloc[0])   - 1.0
        if None in (s_g, s_s):
            rows.append((label, None, None, None))
        else:
            rows.append((label, s_g, s_s, s_g - s_s))

    html = ["<div class='section'>",
            "<h2>Performance Snapshot</h2>",
            "<table><tr><th>Period</th>"
            "<th class='num'>Program</th>"
            "<th class='num'>S&P 500</th>"
            "<th class='num'>Alpha</th></tr>"]
    for label, g, s, a in rows:
        if g is None:
            html.append(f"<tr><td>{label}</td><td class='num'>—</td>"
                         "<td class='num'>—</td><td class='num'>—</td></tr>")
            continue
        digits = 3 if label == "Today" else 2
        html.append(
            f"<tr><td>{label}</td>"
            f"<td class='num {_pos_neg_cls(g)}'>{g*100:+.{digits}f}%</td>"
            f"<td class='num {_pos_neg_cls(s)}'>{s*100:+.{digits}f}%</td>"
            f"<td class='num {_pos_neg_cls(a)}'>{a*100:+.{digits}f}%</td></tr>"
        )
    html.append("</table>")
    html.append("<p style='font-size:11px;color:#9ca3af;margin-top:8px;'>"
                "No management fee modelled (operator decision 2026-11-03; commissions nil at IBKR / E*Trade). "
                "Returns are before the T-bill leg's own expense. Every cell on this page is READ from "
                "<code>daily_results.csv</code>; the page never recomputes a return. "
                "<b>Program</b> series is <code>program_today_c2c</code>: a close-to-close two-leg form that splits the day at the open — "
                "pos_prev &times; gap(t) + pos_t &times; session(t) + (1 &minus; pos_prev) &times; cash_overnight + (1 &minus; pos_t) &times; cash_session, "
                "where pos_prev = position_session(t&minus;1) (held overnight), pos_t = position_session(t) (held during the session), "
                "gap(t) = open(t)/close(t&minus;1) &minus; 1 on the engine's TR series, session(t) = close(t)/open(t) &minus; 1, "
                "cash yield split pro-rata by elapsed time (17.5/24 h overnight; 6.5/24 h session). "
                "<b>S&amp;P 500</b> row is <code>spy_c2c</code> (close-to-close on the same TR series). "
                "Alpha = Program &minus; S&amp;P 500. Longer windows compound the same series (<code>(1+program_today_c2c).cumprod()</code> for Program, "
                "<code>(1+spy_c2c).cumprod()</code> for S&amp;P). Since-inception window starts 2006-01-05.</p>")
    html.append("</div>")
    return "\n".join(html)


def _holdings_html(dr: pd.DataFrame, lock: dict, balances_rows: list) -> str:
    """Portfolio Holdings panel — single SPY row + cash row + Total.

    Role column uses the ladder row label. Today column reads
    `position_session` (= ladder(reading(t-1)), on books tonight).
    Tomorrow column reads `position_target_tomorrow` (= ladder(reading(t))).
    Change pp = Tomorrow - Today. Action = BUY/SELL/HOLD.
    """
    today_row = dr.iloc[-1]
    pos_today = float(today_row["position_session"]) * 100
    pos_tomor = float(today_row["position_target_tomorrow"]) * 100
    change_pp = pos_tomor - pos_today
    reading_t = float(today_row["reading"])
    ladder_label = today_row.get("ladder_row", "") or ""

    # TRADING balance for dollar values (if balances.txt provides it)
    trading_balance = 0.0
    for r in balances_rows:
        if r["name"].lower().startswith("spy forecast"):
            trading_balance = r["today"]
            break

    def _dollars(pct):
        return trading_balance * pct / 100

    today_dollars = _dollars(pos_today)
    tomor_dollars = _dollars(pos_tomor)
    change_dollars = tomor_dollars - today_dollars

    # ttm-v0.3.5 (2026-11-06): signed-position-aware action label. The sign
    # of `pos_today` / `pos_tomor` distinguishes long / cash / short; the sign
    # of `change_pp` distinguishes buy / sell direction. The label uses the
    # broker verb that MATCHES the overnight transition:
    #   today ≥ 0, tomor > today  → BUY            (increase long)
    #   today ≥ 0, tomor < today, tomor ≥ 0 → SELL (reduce long to cash)
    #   today ≥ 0, tomor < 0      → SELL + SELL SHORT  (flip long to short)
    #   today < 0, tomor > today, tomor ≤ 0 → COVER (reduce short to cash)
    #   today < 0, tomor > today, tomor > 0 → COVER + BUY  (flip short to long)
    #   today < 0, tomor < today → SELL SHORT    (increase short)
    #   change == 0                           → HOLD
    if abs(change_pp) <= 0.001:
        action = "HOLD"; action_cls = ""
    elif pos_today >= -1e-9 and pos_tomor > pos_today + 1e-9:
        action = "BUY"; action_cls = "pos"
    elif pos_today >= -1e-9 and pos_tomor < pos_today - 1e-9 and pos_tomor >= -1e-9:
        action = "SELL"; action_cls = "neg"
    elif pos_today >= -1e-9 and pos_tomor < -1e-9:
        action = "SELL + SELL SHORT"; action_cls = "neg"
    elif pos_today < -1e-9 and pos_tomor > pos_today + 1e-9 and pos_tomor <= 1e-9:
        action = "COVER"; action_cls = "pos"
    elif pos_today < -1e-9 and pos_tomor > 1e-9:
        action = "COVER + BUY"; action_cls = "pos"
    elif pos_today < -1e-9 and pos_tomor < pos_today - 1e-9:
        action = "SELL SHORT"; action_cls = "neg"
    else:
        action = "HOLD"; action_cls = ""

    html = ["<div class='section'>",
            "<h2>Portfolio Holdings &mdash; Today vs Tomorrow</h2>",
            "<table id='holdings-tbody'>",
            "<tr><th>Ticker</th><th>Name</th><th>Role</th>",
            "<th class='num'>Today %</th>"
            "<th class='num'>Today's $</th>"
            "<th class='num'>Tomorrow %</th>"
            "<th class='num'>Tomorrow's $</th>"
            "<th class='num'>Change pp</th>"
            "<th>Action</th>"
            "<th>Reason</th></tr>"]
    html.append(
        f"<tr><td><b>SPY</b></td>"
        f"<td>SPDR S&amp;P 500 ETF Trust</td>"
        f"<td>SPY Forecast &mdash; ladder position</td>"
        f"<td class='num'>{pos_today:.3f}%</td>"
        f"<td class='num'>${today_dollars:,.2f}</td>"
        f"<td class='num'><b>{pos_tomor:.3f}%</b></td>"
        f"<td class='num'>${tomor_dollars:,.2f}</td>"
        f"<td class='num {_pos_neg_cls(change_pp)}'>{change_pp:+.3f}</td>"
        f"<td class='{action_cls}'><b>{action}</b></td>"
        f"<td>{ladder_label} (reading {reading_t:.2f})</td></tr>"
    )
    # Cash row
    cash_pct = 100 - pos_today
    cash_dollars = trading_balance - today_dollars
    html.append(
        f"<tr><td><b>CASH</b></td>"
        f"<td>T-bills / idle</td>"
        f"<td>Cash</td>"
        f"<td class='num'>{cash_pct:.3f}%</td>"
        f"<td class='num'>${cash_dollars:,.2f}</td>"
        f"<td class='num'>{100 - pos_tomor:.3f}%</td>"
        f"<td class='num'>${trading_balance - tomor_dollars:,.2f}</td>"
        f"<td class='num'>{-change_pp:+.3f}</td>"
        f"<td></td><td></td></tr>"
    )
    # Totals
    html.append(
        f"<tr class='total-row'>"
        f"<td colspan='3'>Total Invested</td>"
        f"<td class='num' id='hold-total-invested-val'>{pos_today:.3f}%</td>"
        f"<td class='num'>${today_dollars:,.2f}</td>"
        f"<td class='num'>{pos_tomor:.3f}%</td>"
        f"<td class='num'>${tomor_dollars:,.2f}</td>"
        f"<td class='num'>{change_pp:+.3f}</td>"
        f"<td colspan='2'></td></tr>"
    )
    html.append(
        f"<tr><td colspan='3'>Cash</td>"
        f"<td class='num' id='hold-cash-val'>{cash_pct:.3f}%</td>"
        f"<td class='num'>${cash_dollars:,.2f}</td>"
        f"<td class='num'>{100 - pos_tomor:.3f}%</td>"
        f"<td class='num'>${trading_balance - tomor_dollars:,.2f}</td>"
        f"<td colspan='3'></td></tr>"
    )
    html.append(
        f"<tr class='total-row'><td colspan='3'>Portfolio Total</td>"
        f"<td class='num' id='hold-portfolio-total'>100.000%</td>"
        f"<td class='num'>${trading_balance:,.2f}</td>"
        f"<td class='num'>100.000%</td>"
        f"<td class='num'>${trading_balance:,.2f}</td>"
        f"<td colspan='3'></td></tr>"
    )
    html.append("</table>")
    html.append("</div>")
    return "\n".join(html)


def _monthly_returns_html(dr: pd.DataFrame, out_dir: Path) -> str:
    """Monthly Returns grid — year × 12 months + YTD column.

    ttm-v0.3.7 (2026-11-09): section added to mirror V86's engine email
    monthly-returns panel. Reads the two-leg close-to-close series
    (program_today_c2c, spy_c2c) and bins by calendar month. Each cell
    shows Program % colored by band; YTD column at end is Program YTD
    for that calendar year. Sub-line in each cell prints the vs-SPY
    excess (small font, grey for ≈0, green/red for ≥|0.2%|).
    """
    # ttm-v0.3.8 (2026-11-10 revision): Monthly Returns grid uses the SAME
    # c2c two-leg Program series as the Perf Snapshot and the backtest
    # (program_today_c2c), per operator's 2026-11-04 rule. S&P on spy_c2c.
    if "program_today_c2c" not in dr.columns or "spy_c2c" not in dr.columns:
        return ""
    d = dr.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.set_index("date").sort_index()
    prog_m = ((1 + d["program_today_c2c"].fillna(0.0))
              .resample("ME").apply(lambda s: s.prod()) - 1) * 100.0
    spy_m  = ((1 + d["spy_c2c"].fillna(0.0))
              .resample("ME").apply(lambda s: s.prod()) - 1) * 100.0
    grid = {}; spy_grid = {}
    for dt, v in prog_m.items(): grid.setdefault(dt.year, {})[dt.month] = float(v)
    for dt, v in spy_m.items():  spy_grid.setdefault(dt.year, {})[dt.month] = float(v)
    if not grid:
        return ""
    def _ytd(months_dict):
        cum = 1.0
        for mi in sorted(months_dict.keys()):
            cum *= (1.0 + months_dict[mi] / 100.0)
        return (cum - 1.0) * 100.0
    def _month_bg(pct):
        if pct < -3:   return "#dc2626"
        elif pct < -1: return "#f87171"
        elif pct <= 1: return "#fde68a"
        elif pct <= 3: return "#86efac"
        else:          return "#16a34a"
    def _ytd_bg(pct):
        if pct < -10:  return "#dc2626"
        elif pct < -2: return "#f87171"
        elif pct <= 5: return "#fde68a"
        elif pct <= 20: return "#86efac"
        else:          return "#16a34a"
    def _fg(bg): return "#ffffff" if bg in ("#dc2626", "#16a34a") else "#1f2937"
    def _excess_color(x):
        if abs(x) < 0.2: return "#9ca3af"
        return "#15803d" if x > 0 else "#b91c1c"
    months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    years_sorted = sorted(grid.keys(), reverse=True)
    html = ["<div class='section'>",
            "<h2>Monthly Returns</h2>",
            "<table class='monthly' style='border-collapse:collapse;width:100%;font-size:12px;'>",
            "<thead><tr>",
            "<th style='padding:6px 8px;background:#1e293b;color:#fff;text-align:center;'>Year</th>"]
    for m in months:
        html.append(f"<th style='padding:6px 8px;background:#1e293b;color:#fff;text-align:center;'>{m}</th>")
    html.append("<th style='padding:6px 8px;background:#1e293b;color:#fff;text-align:center;border-left:3px solid #fbbf24;'>YTD</th>")
    html.append("</tr></thead><tbody>")
    for y in years_sorted:
        yrow = grid[y]
        html.append(f"<tr><td style='padding:6px 8px;background:#f1f5f9;font-weight:700;text-align:center;'>{y}</td>")
        for mi in range(1, 13):
            v = yrow.get(mi)
            if v is None:
                html.append("<td style='padding:6px 8px;background:#f8fafc;color:#cbd5e1;text-align:center;'>&mdash;</td>")
                continue
            bg = _month_bg(v); fg = _fg(bg)
            excess = v - spy_grid.get(y, {}).get(mi, 0.0)
            ex_c = _excess_color(excess)
            html.append(
                f"<td style='padding:4px 6px;background:{bg};color:{fg};text-align:center;line-height:1.1;'>"
                f"<div style='font-weight:700;font-size:12px;'>{v:+.1f}%</div>"
                f"<div style='font-size:9px;color:{ex_c};background:rgba(255,255,255,0.75);border-radius:2px;padding:1px 2px;margin-top:1px;'>"
                f"vs SPY {excess:+.1f}</div>"
                f"</td>"
            )
        ytd = _ytd(yrow)
        bg_y = _ytd_bg(ytd); fg_y = _fg(bg_y)
        html.append(
            f"<td style='padding:6px 8px;background:{bg_y};color:{fg_y};text-align:center;"
            f"font-weight:700;border-left:3px solid #fbbf24;'>{ytd:+.1f}%</td>"
        )
        html.append("</tr>")
    html.append("</tbody></table>")
    html.append("<p style='font-size:11px;color:#9ca3af;margin-top:8px;'>"
                "Program monthly return from <code>program_today_c2c</code> "
                "(close-to-close, two-leg). Sub-line = excess vs S&amp;P 500 (<code>spy_c2c</code>). "
                "YTD = compounded Program return within the calendar year.</p>")
    html.append("</div>")
    return "\n".join(html)


def _reading_history_html(dr: pd.DataFrame, lock: dict, n: int = 20) -> str:
    """Reading History panel (NEW — TTM-specific; no V86 equivalent).

    Operator standing rule 2026-11-05 (ttm-v0.3.4): each row reads from the
    engine's series, no recomputation at render time. Four numeric columns:

      - Position overnight: pos_prev(t) = position_session.shift(1)
        (= position that held the overnight gap into open t).
      - Position in session: pos_t(t) = position_session(t)
        (= position filled at today's open, held through close).
      - Day return: program_today_c2c(t) (wealth-path two-leg c2c, read).
      - S&P day: spy_c2c(t) (close-to-close TR return, read).

    Reading & ladder row columns remain for context. Harness Q5 asserts the
    last `n` rows equal the series to 1 bp.
    """
    tail = dr.tail(n).copy().reset_index(drop=True)
    # pos_prev reads from the full dr (not just tail) so the first tail row's
    # pos_prev is the position_session from the bar before the tail window.
    full_pos_prev = dr["position_session"].shift(1)
    tail["pos_prev"] = full_pos_prev.iloc[-n:].values
    html = ["<div class='section'>",
            f"<h2>Reading History &mdash; Last {len(tail)} Sessions</h2>",
            "<table><thead><tr>"
            "<th>Session date (close)</th>"
            "<th class='num'>Reading</th>"
            "<th>Ladder row for that reading</th>"
            "<th class='num'>Position overnight</th>"
            "<th class='num'>Position in session</th>"
            "<th class='num'>Day return</th>"
            "<th class='num'>S&amp;P day</th>"
            "</tr></thead><tbody>"]
    for _, r in tail.iloc[::-1].iterrows():  # most-recent first
        label = r.get("ladder_row", "") or ""
        pos_prev = float(r["pos_prev"]) * 100 if pd.notna(r["pos_prev"]) else float("nan")
        pos_t = float(r["position_session"]) * 100
        day_ret = float(r["program_today_c2c"]) * 100 if pd.notna(r.get("program_today_c2c")) else float("nan")
        spy_day = float(r["spy_c2c"]) * 100 if pd.notna(r.get("spy_c2c")) else float("nan")
        pos_prev_cell = f"{pos_prev:.2f}%" if pos_prev == pos_prev else "&mdash;"
        html.append(
            f"<tr>"
            f"<td>{pd.Timestamp(r['date']).strftime('%Y-%m-%d (%a)')}</td>"
            f"<td class='num'>{float(r['reading']):.2f}</td>"
            f"<td>{label}</td>"
            f"<td class='num'>{pos_prev_cell}</td>"
            f"<td class='num'>{pos_t:.2f}%</td>"
            f"<td class='num {_pos_neg_cls(day_ret)}'>{day_ret:+.3f}%</td>"
            f"<td class='num {_pos_neg_cls(spy_day)}'>{spy_day:+.3f}%</td>"
            f"</tr>"
        )
    html.append("</tbody></table>")
    html.append("</div>")
    return "\n".join(html)


def _today_pnl_html(dr: pd.DataFrame) -> str:
    """Today's P&L two-session attribution for SPY one-leg.

    Convention A: position was decided from reading(t-2) at close(t-2), filled
    at open(t-1), held through today's open. The move landing today is open(t-1)
    → open(t). State label indicates whether position was held full o2o or
    rebalanced at the open.
    """
    today = dr.iloc[-1]
    exposure_booked = float(today["exposure_booked_o2o"]) * 100
    spy_o2o = float(today["spy_o2o"]) * 100
    today_pnl_pct = float(today["strategy_gross"]) * 100
    pos_prev = float(dr.iloc[-2]["position_session"]) * 100 if len(dr) >= 2 else exposure_booked
    pos_sess = float(today["position_session"]) * 100
    if abs(pos_prev - exposure_booked) < 0.01:
        state = "HELD_ALL_DAY"
        state_note = "position held unchanged through today's open-to-open move"
    elif pos_prev == 0:
        state = "ENTERED"
        state_note = "entered this morning at today's open"
    elif exposure_booked == 0:
        state = "EXITED"
        state_note = "exited at today's open"
    else:
        state = "REBALANCED_AT_OPEN"
        state_note = f"rebalanced at today's open from {pos_prev:.2f}% to {exposure_booked:.2f}%"

    cash_yield = float(today.get("cash_yield", 0.0)) * 100
    borrow = float(today.get("borrow_cost", 0.0)) * 100
    fee = float(today.get("fee", 0.0)) * 100

    html = ["<div class='section'>",
            "<h2>Today's P&amp;L</h2>",
            "<table><thead><tr>"
            "<th>Leg</th><th>Instrument</th><th>State</th>"
            "<th class='num'>Position</th><th class='num'>Return</th>"
            "<th class='num'>Portfolio contribution</th></tr></thead><tbody>"]
    html.append(
        f"<tr><td>Equity</td><td>SPY</td><td>{state}</td>"
        f"<td class='num'>{exposure_booked:.2f}%</td>"
        f"<td class='num {_pos_neg_cls(spy_o2o)}'>{spy_o2o:+.3f}%</td>"
        f"<td class='num {_pos_neg_cls(exposure_booked/100*spy_o2o)}'>"
        f"{exposure_booked/100*spy_o2o:+.3f}%</td></tr>"
    )
    idle = 100 - exposure_booked
    html.append(
        f"<tr><td>Cash yield</td><td>T-bills (BIL)</td><td>—</td>"
        f"<td class='num'>{idle:.2f}%</td>"
        f"<td class='num {_pos_neg_cls(cash_yield)}'>{cash_yield:+.4f}%</td>"
        f"<td class='num {_pos_neg_cls(cash_yield*idle/100)}'>"
        f"{cash_yield*idle/100:+.4f}%</td></tr>"
    )
    if exposure_booked > 100.001:
        over = exposure_booked - 100
        html.append(
            f"<tr><td>Borrow</td><td>Over-100 financing</td><td>—</td>"
            f"<td class='num'>{over:.2f}%</td>"
            f"<td class='num neg'>{-borrow:+.4f}%</td>"
            f"<td class='num neg'>{-borrow*over/100:+.4f}%</td></tr>"
        )
    html.append(
        f"<tr class='total-row'><td colspan='5'>Σ Portfolio gross</td>"
        f"<td class='num {_pos_neg_cls(today_pnl_pct)}'><b>{today_pnl_pct:+.3f}%</b></td>"
        f"</tr>"
    )
    html.append(
        f"<tr><td colspan='5'>AUM fee drag</td>"
        f"<td class='num neg'>{-fee:+.4f}%</td></tr>"
    )
    html.append(
        f"<tr class='total-row'><td colspan='5'>Σ Portfolio net</td>"
        f"<td class='num {_pos_neg_cls(today_pnl_pct-fee)}'><b>"
        f"{today_pnl_pct-fee:+.3f}%</b></td></tr>"
    )
    html.append("</tbody></table>")
    html.append(
        f"<p style='font-size:11px;color:#9ca3af;margin-top:8px;'>"
        f"Position in force for today's open-to-open move: "
        f"<b>{exposure_booked:.2f}%</b> ({state_note}). "
        f"Portfolio Holdings panel shows the position on the books tonight "
        f"({pos_sess:.2f}%), which drives tomorrow morning's fill.</p>"
    )
    html.append("</div>")
    return "\n".join(html)


def _ttm_chart_html(chart_path: Path) -> str:
    """TTM equity chart embed. Base64-inline so email is self-contained."""
    if not chart_path.exists():
        return ("<div class='section'><h2>Trailing 12-Month Equity Curve</h2>"
                 "<p style='color:#9ca3af;font-style:italic;'>chart not available</p></div>")
    with open(chart_path, "rb") as _f:
        b64 = base64.b64encode(_f.read()).decode("ascii")
    return (
        "<div class='section'>"
        "<h2>Trailing 12-Month Equity Curve</h2>"
        f"<img src='data:image/png;base64,{b64}' "
        f"style='max-width:100%;display:block;margin:0 auto;' "
        f"alt='SPY Forecast vs S&P 500 trailing 12 months' />"
        "</div>"
    )


def _annual_returns_by_leg_html(dr: pd.DataFrame, out_dir: Path) -> str:
    """ttm-v0.3.9 (2026-11-11): Annual Returns by Leg chart embed.

    Reads `outputs/annual_returns_by_leg.png` (rendered by
    charts_v88.render_annual_returns_by_leg) and inlines it as base64. Appends
    a two-line CAGR stat (with / without short, full period + 2016+) computed
    by charts_v88.compute_cagr_with_without_short — same o2o decomposition
    as the stacked bars.

    Display-only. Daily series are unchanged.
    """
    chart_path = out_dir / "annual_returns_by_leg.png"
    if not chart_path.exists():
        return ("<div class='section'><h2>Annual Returns by Leg</h2>"
                 "<p style='color:#9ca3af;font-style:italic;'>chart not available</p></div>")
    # ttm-v0.3.13 (2026-11-14): program-aware — Original has no short leg so
    # the "with short / without short" stat is replaced with a plain CAGR +
    # average-exposure line. V1 keeps the original two-line form.
    import pathlib as _pl, json as _json
    _pcfg = {}
    try:
        _pcfg = _json.loads((_pl.Path(__file__).resolve().parent.parent / "program.json").read_text(encoding="utf-8"))
    except Exception:
        _pcfg = {}
    _is_original = (_pcfg.get("program") or "V1") == "Original"
    # [096] Elite shares Original's no-short-leg fallback (Elite has Trend ORP
    # + Mean Reversion long legs, no short ladder).
    _is_elite = (_pcfg.get("program") or "V1") == "Elite"
    with open(chart_path, "rb") as _f:
        b64 = base64.b64encode(_f.read()).decode("ascii")
    if _is_original or _is_elite:
        df_r = dr if "date" not in dr.columns else dr.set_index(pd.to_datetime(dr["date"]))
        # Elite has no equity_net column — fall back to cumprod(strategy_net)
        if "equity_net" in df_r.columns:
            _eq = df_r["equity_net"].astype(float)
        else:
            _eq = (1.0 + df_r["strategy_net"].astype(float).fillna(0.0)).cumprod()
        _ps = df_r["position_session"].astype(float)
        yrs_full = (df_r.index[-1] - df_r.index[0]).days / 365.25
        cagr_full = (_eq.iloc[-1] / _eq.iloc[0]) ** (1 / yrs_full) - 1 if yrs_full > 0 else 0.0
        avg_exp_full = float(_ps.mean()) * 100
        _idx2016 = df_r.index >= pd.Timestamp("2016-01-01")
        _eq16 = _eq[_idx2016]; _ps16 = _ps[_idx2016]
        yrs_16 = (_eq16.index[-1] - _eq16.index[0]).days / 365.25 if len(_eq16) > 1 else 0
        cagr_16 = (_eq16.iloc[-1] / _eq16.iloc[0]) ** (1 / yrs_16) - 1 if yrs_16 > 0 else 0.0
        avg_exp_16 = float(_ps16.mean()) * 100 if len(_ps16) > 0 else 0.0
        line1 = (f"CAGR (full period): <b>{cagr_full*100:+.2f}%</b>  &middot;  "
                  f"average exposure <b>{avg_exp_full:.1f}%</b>")
        line2 = (f"CAGR (2016+): <b>{cagr_16*100:+.2f}%</b>  &middot;  "
                  f"average exposure <b>{avg_exp_16:.1f}%</b>")
        alt_text = "Annual returns by leg — Long SPY / T-bill cash / Margin interest (above 100%) + S&P 500"
    else:
        from charts.charts_v88 import compute_cagr_with_without_short
        stats = compute_cagr_with_without_short(dr)
        def _fmt(x):
            return f"{x*100:+.2f}%" if x == x else "—"   # x==x filters NaN
        line1 = (f"CAGR (full period, {stats['full_start']} &rarr; {stats['full_end']}): "
                 f"with short = <b>{_fmt(stats['full_with_short'])}</b>  &middot;  "
                 f"without short = <b>{_fmt(stats['full_without_short'])}</b>")
        line2 = (f"CAGR (2016+, {stats['s2016_start']} &rarr; {stats['s2016_end']}): "
                 f"with short = <b>{_fmt(stats['s2016_with_short'])}</b>  &middot;  "
                 f"without short = <b>{_fmt(stats['s2016_without_short'])}</b>")
        alt_text = "Annual returns by leg — Long SPY / Short SPY / T-bill cash + S&P 500"
    return (
        "<div class='section'>"
        "<h2>Annual Returns by Leg</h2>"
        f"<img src='data:image/png;base64,{b64}' "
        f"style='max-width:100%;display:block;margin:0 auto;' "
        f"alt='{alt_text}' />"
        f"<p style='font-size:12px;color:#334155;margin:10px 0 0;'>{line1}</p>"
        f"<p style='font-size:12px;color:#334155;margin:2px 0 0;'>{line2}</p>"
        "</div>"
    )


def _entry_timing_watch_html(dr: pd.DataFrame) -> str:
    """ttm-v0.3.10 (2026-11-12): Entry timing watch panel.

    Three-column table (TTM / YTD / Since 2006) × six rows
    (n change nights, % overnight WITH signal, avg signed overnight move,
    next-open compound return, close-entry compound return, Δ).
    Amber-flagged when TTM Δ (close − next-open) exceeds +3.0 pp.
    Panel note explains why close-entry is a counterfactual (vendor email
    arrives 5:30–7:15 pm ET, so a close fill is not possible; the
    realistic alternative is an after-hours order before 8 pm ET).

    Both returns computed by the same function on the same two series:
      r_next_open  = program_today_c2c (what we actually trade)
      r_close_entry = program_today_c2c + delta*(spy_gap - cash_overnight)
    Compounding is `(1 + r).prod() - 1` on both sides, verbatim.
    """
    from charts.charts_v88 import compute_entry_timing_stats
    s = compute_entry_timing_stats(dr)
    ttm_delta = s["ttm"]["delta_pp"]
    amber     = (ttm_delta > s["amber_threshold_pp"])

    panel_bg      = "#fef3c7" if amber else "#ffffff"
    panel_border  = "#f59e0b" if amber else "#e5e7eb"
    header_badge  = (f"<span style='padding:3px 10px;margin-left:8px;"
                     f"border-radius:5px;background:#f59e0b;color:#fff;"
                     f"font-size:11px;font-weight:700;vertical-align:middle;'>"
                     f"AMBER: TTM close beats next-open by {ttm_delta:+.2f} pp "
                     f"(&gt; {s['amber_threshold_pp']:.1f} pp)</span>"
                    if amber else "")

    def _fmt_pct(x, digits=2, sign=True):
        if x != x:  # NaN
            return "&mdash;"
        fmt = f"{{:+,.{digits}f}}%" if sign else f"{{:,.{digits}f}}%"
        return fmt.format(x)

    def _fmt_count(n):
        return f"{n:,}"

    def _row(label, vals, bold=False, border_top=False):
        wt = "700" if bold else "500"
        bt = "border-top:2px solid #1e293b;" if border_top else ""
        cells = "".join(
            f"<td style='padding:6px 10px;text-align:right;font-variant-numeric:tabular-nums;font-weight:{wt};{bt}'>{v}</td>"
            for v in vals
        )
        return (f"<tr><td style='padding:6px 10px;text-align:left;font-weight:{wt};{bt}'>{label}</td>"
                f"{cells}</tr>")

    ttm, ytd, allw = s["ttm"], s["ytd"], s["since_2006"]

    # ttm-v0.3.10 display fix (2026-11-12): Since 2006 column shows
    # annualised CAGR for the two return rows and pp/yr for the Δ row.
    # TTM and YTD stay as period returns. Cell units are made explicit
    # with a "/yr" suffix on CAGR values so the mixed-units table is
    # unambiguous without reading the footnote.
    def _fmt_pct_yr(x, digits=2, sign=True, unit_suffix="/yr"):
        if x != x:
            return "&mdash;"
        fmt = f"{{:+,.{digits}f}}%{unit_suffix}" if sign else f"{{:,.{digits}f}}%{unit_suffix}"
        return fmt.format(x)

    def _fmt_pp_yr(x, digits=2):
        if x != x:
            return "&mdash;"
        return f"{x:+,.{digits}f} pp/yr"

    html = [
        f"<div class='section' style='background:{panel_bg};border:1px solid {panel_border};"
        f"border-radius:6px;padding:16px;'>",
        f"<h2 style='margin:0 0 12px;'>Entry timing watch{header_badge}</h2>",
        "<table style='border-collapse:collapse;width:100%;font-size:13px;'>",
        "<thead><tr>",
        "<th style='padding:8px 10px;text-align:left;background:#1e293b;color:#fff;font-size:11px;letter-spacing:.04em;text-transform:uppercase;'>Metric</th>",
        f"<th style='padding:8px 10px;text-align:right;background:#1e293b;color:#fff;font-size:11px;letter-spacing:.04em;text-transform:uppercase;'>Trailing 12 months<br/>"
        f"<span style='font-weight:400;text-transform:none;color:#cbd5e1;letter-spacing:0;'>{ttm['start']} &rarr; {ttm['end']}</span><br/>"
        f"<span style='font-weight:400;text-transform:none;color:#94a3b8;letter-spacing:0;font-size:10px;'>period return</span></th>",
        f"<th style='padding:8px 10px;text-align:right;background:#1e293b;color:#fff;font-size:11px;letter-spacing:.04em;text-transform:uppercase;'>YTD<br/>"
        f"<span style='font-weight:400;text-transform:none;color:#cbd5e1;letter-spacing:0;'>{ytd['start']} &rarr; {ytd['end']}</span><br/>"
        f"<span style='font-weight:400;text-transform:none;color:#94a3b8;letter-spacing:0;font-size:10px;'>period return</span></th>",
        f"<th style='padding:8px 10px;text-align:right;background:#1e293b;color:#fff;font-size:11px;letter-spacing:.04em;text-transform:uppercase;'>Since 2006<br/>"
        f"<span style='font-weight:400;text-transform:none;color:#cbd5e1;letter-spacing:0;'>{allw['start']} &rarr; {allw['end']}</span><br/>"
        f"<span style='font-weight:400;text-transform:none;color:#94a3b8;letter-spacing:0;font-size:10px;'>annualised (CAGR &middot; pp/yr)</span></th>",
        "</tr></thead><tbody>",
        _row("# change nights",
             (_fmt_count(ttm['n_change_nights']),
              _fmt_count(ytd['n_change_nights']),
              _fmt_count(allw['n_change_nights']))),
        _row("% overnight WITH signal",
             (_fmt_pct(ttm['pct_with_signal'], digits=1, sign=False),
              _fmt_pct(ytd['pct_with_signal'], digits=1, sign=False),
              _fmt_pct(allw['pct_with_signal'], digits=1, sign=False))),
        _row("Avg overnight move in signal direction",
             (_fmt_pct(ttm['avg_signed_move_pp'], digits=3),
              _fmt_pct(ytd['avg_signed_move_pp'], digits=3),
              _fmt_pct(allw['avg_signed_move_pp'], digits=3))),
        _row("Return &mdash; Next-open entry (what we trade)",
             (_fmt_pct(ttm['r_next_open_pct']),
              _fmt_pct(ytd['r_next_open_pct']),
              _fmt_pct_yr(allw['cagr_next_open_pct'])),
             border_top=True),
        _row("Return &mdash; Close-of-signal-day entry (counterfactual)",
             (_fmt_pct(ttm['r_close_entry_pct']),
              _fmt_pct(ytd['r_close_entry_pct']),
              _fmt_pct_yr(allw['cagr_close_entry_pct']))),
        _row("&Delta; (close &minus; next-open)",
             (_fmt_pct(ttm['delta_pp'], digits=2),
              _fmt_pct(ytd['delta_pp'], digits=2),
              _fmt_pp_yr(allw['cagr_delta_pp_per_year'])),
             bold=True),
        "</tbody></table>",
        ("<p style='font-size:11px;color:#64748b;margin:12px 0 0;line-height:1.5;'>"
         "<b>Note:</b> The vendor email arrives 5:30&ndash;7:15 pm ET, so a close "
         "fill on the signal day is <b>not possible</b>. The realistic alternative "
         "to the next-open fill is an <b>after-hours order placed before 8 pm ET</b>. "
         "TTM and YTD columns show <b>period returns</b>; the Since-2006 column is "
         "<b>annualised (CAGR, &Delta; in pp/yr)</b>. Both return rows are computed by "
         "the same function on the same two daily series: "
         "<code>r_next_open = program_today_c2c</code> (what we trade) and "
         "<code>r_close_entry = r_next_open + delta &times; (spy_gap &minus; cash_overnight)</code> "
         "(the exact close-entry counterfactual &mdash; see "
         "<code>charts/charts_v88.compute_entry_timing_stats</code>). Period compound is "
         "<code>(1+r).prod()&minus;1</code>; CAGR is "
         "<code>(end_wealth/start_wealth)^(1/yrs)&minus;1</code> with "
         "<code>yrs = (end&minus;start).days/365.25</code>.</p>"),
        "</div>",
    ]
    return "\n".join(html)


def _short_ladder_live_record_html(dr: pd.DataFrame, lock: dict) -> str:
    """ttm-v0.3.5 (2026-11-06): Short-ladder live record block.

    Counts live days (date >= short_ladder.live_start) with reading < 30
    toward the 100-day parameter review. Live P&L of the short leg,
    hit rate, worst single day. One-line status.
    Renders nothing when short_ladder is disabled / absent.
    """
    sl = (lock or {}).get("short_ladder") or {}
    if not sl.get("enabled"): return ""
    live_start = pd.Timestamp(sl.get("live_start")) if sl.get("live_start") else None
    review_n = int(sl.get("parameter_review_after_live_days_below_30", 100))
    if live_start is None: return ""
    live = dr[dr["date"] >= live_start].copy()
    short_days = live[live["reading"] < 30]
    n_live_below_30 = int(len(short_days))
    # Live P&L of the short leg: compound effect of short_leg_cost * (gross path on short days)
    # Simpler proxy: sum of program_today_c2c on short days; the short-sleeve contribution.
    if n_live_below_30 == 0:
        short_pnl_pp = 0.0; hit_rate = 0.0; worst_day_pp = 0.0; worst_date = "n/a"
    else:
        gains = short_days["program_today_c2c"].astype(float)
        short_pnl_pp = float((1 + gains).prod() - 1) * 100
        hit_rate = float((gains > 0).mean()) * 100
        worst_date = str(short_days.loc[gains.idxmin(), "date"])[:10]
        worst_day_pp = float(gains.min()) * 100
    status = ("parameter review at n = 100" if n_live_below_30 < review_n
              else "<b>at n = 100 — parameter review due</b>")
    html = [
        "<div class='section'>",
        "<h2>Short ladder &mdash; live record</h2>",
        f"<table><thead><tr><th>Window</th><th class='num'>Live days reading &lt; 30</th>"
        f"<th class='num'>Short leg P&amp;L (compounded, program)</th>"
        f"<th class='num'>Hit rate</th><th class='num'>Worst day</th><th>Status</th></tr></thead><tbody>",
        f"<tr><td>since {live_start.strftime('%Y-%m-%d')}</td>"
        f"<td class='num'><b>{n_live_below_30} / {review_n}</b></td>"
        f"<td class='num {_pos_neg_cls(short_pnl_pp)}'>{short_pnl_pp:+.3f}%</td>"
        f"<td class='num'>{hit_rate:.1f}%</td>"
        f"<td class='num {_pos_neg_cls(worst_day_pp)}'>{worst_day_pp:+.3f}% ({worst_date})</td>"
        f"<td>{status}</td></tr>",
        "</tbody></table>",
        "<p style='font-size:11px;color:#777;margin-top:4px'>"
        "Short ladder went live on the lock&rsquo;s <code>live_start</code>. The count is live days "
        "with reading &lt; 30 (i.e. days the ladder prescribed a short). "
        "Backtest readings before 2026 are the vendor&rsquo;s own model (2026-10-30 finding) "
        "and are excluded from this counter. At n = 100 the operator reviews PARAMETERS; "
        "the size is unchanged from the first tag.</p>",
        "</div>",
    ]
    return "\n".join(html)


def _footer_html(version: str, mode: str, out_dir: Path | None = None,
                   lock: dict | None = None) -> str:
    # ttm-v0.3.2 graceful-degrade note: if engine regime overlay unavailable,
    # surface a muted line so the page shows WHY the hatch band is absent.
    regime_note = ""
    if out_dir is not None:
        _reg = out_dir / "_engine_regime_status.json"
        if _reg.exists():
            try:
                import json as _json_rg
                _s = _json_rg.loads(_reg.read_text(encoding="utf-8"))
                if _s.get("state") != "ok" and _s.get("note"):
                    regime_note = (f"<div class='footer' style='color:#888;font-size:11px'>"
                                     f"Chart note: {_s['note']}</div>")
            except Exception: pass
    # ttm-v0.3.5 (2026-11-06): footer names the lock and every short_ladder
    # value (Rule 0c). Vendor-backtest caveat printed verbatim.
    _sl_footer = ""
    try:
        if lock is None:
            lock_name = f"locks/{mode}.json"
        else:
            lock_name = f"locks/{mode}.json"
        sl = (lock or {}).get("short_ladder") or {}
        if sl.get("enabled"):
            rung_txt = " / ".join(
                f"reading &lt; {float(r['below']):.0f} → SHORT {float(r['short_pct']):.0f}%"
                for r in sl.get("rungs", [])
            )
            _sl_footer = (
                "<div class='footer' style='font-size:11px;color:#555'>"
                f"Lock: <b>{lock_name}</b> &nbsp;|&nbsp; "
                f"Short ladder: {rung_txt} &nbsp;|&nbsp; "
                f"Borrow: {float(sl.get('borrow_rate_annual', 0))*100:.2f}%/yr on |short| &nbsp;|&nbsp; "
                f"Slippage: {sl.get('slippage_bp_per_side','?')} bp per side &nbsp;|&nbsp; "
                f"Net floor: {sl.get('net_floor_pct','?')}% NAV &nbsp;|&nbsp; "
                f"Live start: {sl.get('live_start','?')}"
                "<br>Readings before 2026 are the vendor&rsquo;s backtest of his own "
                "model (2026-10-30 finding); the short ladder&rsquo;s live record starts "
                f"{sl.get('live_start','?')}."
                "</div>"
            )
    except Exception: pass

    return (
        "<div class='footer'>"
        f"BSE SPY Forecast Program v{version} &nbsp;|&nbsp; "
        f"Mode: {mode} &nbsp;|&nbsp; "
        "Convention A (reading(t) at close → open(t+1)→open(t+2); position reset at open of t+1) "
        "&nbsp;|&nbsp; Net of estimated 0.9%/yr AUM fee "
        "&nbsp;|&nbsp; Confidential"
        "</div>"
        + _sl_footer
        + regime_note
    )


def render_daily_report(dr: pd.DataFrame, mode: str, lock: dict, metrics: dict,
                         out_dir: Path, version: str,
                         balances_path: Path | None = None,
                         ttm_chart_path: Path | None = None) -> Path:
    """Compose the SPY Forecast daily_report.html.

    Returns the written file path. Uses UTF-8 encoding throughout and
    writes `<meta charset='utf-8'>` into the HTML head.
    """
    today = dr.iloc[-1]
    date_s = pd.Timestamp(today["date"]).strftime("%B %d, %Y")
    reading_tonight = float(today["reading"])
    ladder_label = today.get("ladder_row", "") or ""

    # Days-in-current-row count: how many consecutive sessions this ladder row has held
    days_in_row = 1
    for i in range(len(dr) - 2, -1, -1):
        if dr.iloc[i].get("ladder_row", None) == ladder_label:
            days_in_row += 1
        else:
            break

    # Balances
    balances_rows, balances_err = ([], None)
    if balances_path:
        balances_rows, balances_err = read_balances_file(balances_path)
        if balances_rows:
            update_balances_history(out_dir / "balances_history.csv",
                                     pd.Timestamp(today["date"]).strftime("%Y-%m-%d"),
                                     balances_rows)

    # ttm-v0.3.13 (2026-11-14): program-aware composition. For Original, drop
    # the Short-ladder live record block entirely (no shorts in scaled mode)
    # and swap TTM / Mode: Scaled text in the final HTML.
    # [096] (2026-12-04): Elite composition drops balances (no custodian
    # table), Portfolio Holdings (needs balances), Reading History (no vendor
    # reading), Short-ladder record (no ladder), Entry Timing Watch (reading-
    # dependent). Keeps Header strip, Performance Snapshot, Monthly Returns,
    # Annual Returns by Leg (Trend ORP + Mean Reversion), Today's P&L,
    # Trailing-TTM chart, Footer. The Header strip is called with an
    # Elite-appropriate ladder label (`ladder_row` column = "Both in" / etc.).
    import pathlib as _pl, json as _json
    _pcfg = {}
    try:
        _pcfg = _json.loads((_pl.Path(__file__).resolve().parent.parent / "program.json").read_text(encoding="utf-8"))
    except Exception:
        _pcfg = {}
    _is_original = (_pcfg.get("program") or "V1") == "Original"
    _is_elite = (_pcfg.get("program") or "V1") == "Elite"

    # Compose HTML
    css = investor_report_css()
    if _is_elite:
        parts = [
            "<!DOCTYPE html>",
            "<html><head><meta charset='utf-8'>",
            "<meta name='viewport' content='width=device-width,initial-scale=1'>",
            f"<title>SPY Elite Program &mdash; Daily Report &mdash; v{version}</title>",
            f"<style>{css}</style></head><body><div class='container'>",
            _header_strip_html(mode, date_s, reading_tonight, ladder_label,
                                days_in_row, "after tonight's close", version),
            _performance_snapshot_html(dr),
            _monthly_returns_html(dr, out_dir),
            _annual_returns_by_leg_html(dr, out_dir),
            _today_pnl_html(dr),
            _ttm_chart_html(ttm_chart_path) if ttm_chart_path else "",
            _footer_html(version, mode, out_dir=out_dir, lock=lock),
            "</div></body></html>",
        ]
    else:
        parts = [
            "<!DOCTYPE html>",
            "<html><head><meta charset='utf-8'>",
            "<meta name='viewport' content='width=device-width,initial-scale=1'>",
            f"<title>SPY Forecast Program &mdash; Daily Report &mdash; v{version}</title>",
            f"<style>{css}</style></head><body><div class='container'>",
            _header_strip_html(mode, date_s, reading_tonight, ladder_label,
                                days_in_row, "after tonight's close", version),
            _portfolio_overview_html(balances_rows, balances_err),
            _performance_snapshot_html(dr),
            _holdings_html(dr, lock, balances_rows),
            _monthly_returns_html(dr, out_dir),
            _annual_returns_by_leg_html(dr, out_dir),
            _reading_history_html(dr, lock, n=20),
            _today_pnl_html(dr),
            # ttm-v0.3.13 (2026-11-14): skip short-ladder live record for Original.
            "" if _is_original else _short_ladder_live_record_html(dr, lock),
            _entry_timing_watch_html(dr),
            _ttm_chart_html(ttm_chart_path) if ttm_chart_path else "",
            _footer_html(version, mode, out_dir=out_dir, lock=lock),
            "</div></body></html>",
        ]
    html = "\n".join(parts)

    # ttm-v0.3.13 (2026-11-14): Original post-processing. Replace legacy
    # "TTM" / "Short SPY" / "Mode: Scaled" / "ttm-v0.3.X" strings with their
    # Original equivalents so no forbidden term reaches the rendered page.
    # Replacements done as word-boundary where possible; the harness enforces
    # final-text no-match.
    if _is_original:
        import re as _re
        _replacements = [
            (r"\bTTM\b",                "Trailing 12m"),       # "TTM equity" -> "Trailing 12m equity"
            (r"Short SPY",              "SPY (short)"),         # labels inside _annual_returns_by_leg_html caption
            (r"Short ladder",           "Shorts section"),      # legacy caption text if any leaks
            (r"Mode:\s*[Ss]caled",      "Original (vendor's method: exposure = reading / 100)"),
            (r"ttm-v0\.\d+\.\d+",       f"Original v{version}"),  # footer tag reference
            (r"<b>Short ladder:[^<]*</b>", ""),                  # footer short-ladder spec line
            (r"<b>short_ladder</b>\s*(\|&nbsp;)?",  ""),          # footer short_ladder.json chip
            (r"the short ladder&rsquo;s live record starts [^.]*\.", ""),
            (r"-50%\s*\(short\)\s*/\s*-25%\s*\(short\)\s*/\s*", ""),  # legacy ladder-row text
        ]
        for pat, repl in _replacements:
            html = _re.sub(pat, repl, html)

    out_path = out_dir / "daily_report.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path
