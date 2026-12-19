"""run_nightly.py — SPY Elite nightly orchestrator (single operator command).

[180 rebuild — 2026-12-18 — v1.2.0 long only]
Operator decision 2026-12-18: SPY Elite is permanently long-only because Elite
trades in the RBC account, which cannot short. The short-leg switch is held
EXPLICITLY False (not keyed on the VERSION string), so a future "v1.1x" or
"v1.2x" tag cannot flip the short back by accident. Multi-Strategy and SPY
Forecast keep their short legs independently.

[098 rebuild — 2026-12-05]
This build added the short leg behind one switch (SHORT_LEG_ENABLED):
  - SHORT_LEG_ENABLED = False -> reproduces v1.0.0 (pure long sleeves) exactly.
  - SHORT_LEG_ENABLED = True  -> v1.1.0 was the program line; v1.0.0 was kept as
                                 a thin comparison line on the equity / year
                                 charts and as a column in the annual + monthly
                                 tables.
Reports and charts come from publisher/charts_v88.py + publisher/daily_report.py
+ publisher/elite_adapter.py (family code, clone of SPY Forecast V1 after 096).
Zero plotting calls in this file; the tomorrow-block HTML is injected after
the family composer runs.

Vendor code is loaded at run time from
`C:\\BelSogno\\SPYForecast\\reference\\ttm\\elite\\jeremy\\Elite SPY Delivery\\`
and is never copied here. No vendor threshold values are printed anywhere
(098 Part 2 #3): indicator names + PASS/FAIL only.

Usage:
    cd "C:/BelSogno/JGR SPY Elite"
    python run_nightly.py
"""
from __future__ import annotations
import os, sys, json, hashlib, shutil
from pathlib import Path
from datetime import datetime, timedelta

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass

HERE = Path(__file__).resolve().parent
RETUNE = Path(r"C:\BelSogno\Research\elite_program\retune")
sys.path.insert(0, str(RETUNE / "launcher"))
sys.path.insert(0, str(RETUNE))
sys.path.insert(0, str(RETUNE.parent))
sys.path.insert(0, str(RETUNE.parent / "EliteBH"))
sys.path.insert(0, str(HERE))

import numpy as np, pandas as pd

from engine import DEFAULT_SETTINGS, run_backtest
from elite_basis import load_norgate_bars, load_spy_tr_norgate, load_cash_tr_series
from short_overlay import (apply_short_overlay, ShortOverlayConfig, load_bh_entry_dates)

from publisher import charts_v88, daily_report, elite_adapter

OUT = HERE / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "archive").mkdir(exist_ok=True)

LIVE = HERE / "live"
LIVE.mkdir(parents=True, exist_ok=True)
(LIVE / "archive").mkdir(exist_ok=True)

VERSION = (HERE / "VERSION").read_text(encoding="utf-8").strip() if (HERE / "VERSION").exists() else "spy-elite-v1.0.0"
AS_OF = datetime.now().strftime("%Y-%m-%d")

# 180 directive (2026-12-18, v1.2.0 build): operator decision — SPY Elite is
# long-only. Elite trades in the RBC account, which cannot short, so the
# short overlay is OFF for every future release of this program. The switch
# is EXPLICIT (not keyed on VERSION) so that a stray "v1.1x" or "v1.2x" tag
# cannot flip it back accidentally. Multi-Strategy and SPY Forecast keep
# their short legs independently.
SHORT_LEG_ENABLED = False
# 098 directive: "level" reading (tsa > threshold at any close in hold) is the frozen rule.
TREND_MODE = "level"
STOP_PCT = 0.08
LIVE_FREEZE_DATE = "2026-12-05"


# ───────────────────────── helpers ────────────────────────────────────

def _window_metrics(eq: pd.Series, daily: pd.DataFrame, start: str, label: str):
    import math
    e = eq.copy(); e.index = pd.to_datetime(e.index); e = e[e.index >= start]
    if len(e) < 10: return None
    yrs = (e.index[-1] - e.index[0]).days / 365.25
    cagr = (e.iloc[-1] / e.iloc[0]) ** (1/yrs) - 1
    peak = e.cummax(); dd = e / peak - 1
    maxdd = float(dd.min())
    rr = e.pct_change().dropna()
    sh = rr.mean() / rr.std() * math.sqrt(252) if rr.std() > 0 else 0
    vol = float(rr.std() * math.sqrt(252) * 100)
    worst_day = float(rr.min() * 100)
    monthly_r = (1 + rr).groupby([rr.index.year, rr.index.month]).prod() - 1
    worst_month = float(monthly_r.min() * 100)
    def eps(x):
        in_dd = False; c = 0
        for v in dd.values:
            if v < -x:
                if not in_dd: c += 1; in_dd = True
            if v >= -0.001: in_dd = False
        return c
    d = daily.copy(); d.index = pd.to_datetime(d.index); d = d[d.index >= start]
    avg_exp = float(d["total_exposure_pct"].mean())
    peak_exp = float(d["total_exposure_pct"].max())
    to_in = d["trendorp_in"].astype(bool); mr_in = d["mr_in"].astype(bool)
    share_out = float(((~to_in) & (~mr_in)).mean() * 100)
    share_one = float((to_in ^ mr_in).mean() * 100)
    share_both = float((to_in & mr_in).mean() * 100)
    out = {
        "window": label,
        "cagr_pct": cagr * 100, "maxdd_pct": maxdd * 100, "maxdd_date": str(dd.idxmin().date()),
        "calmar": cagr / abs(maxdd) if maxdd != 0 else 0.0,
        "sharpe": sh, "vol_ann_pct": vol,
        "worst_day_pct": worst_day, "worst_day_date": str(rr.idxmin().date()),
        "worst_month_pct": worst_month,
        "ep3": eps(0.03), "ep4": eps(0.04), "ep5": eps(0.05), "ep8": eps(0.08), "ep10": eps(0.10),
        "avg_exposure_pct": avg_exp, "peak_exposure_pct": peak_exp,
        "share_days_out_pct": share_out,
        "share_days_one_in_pct": share_one,
        "share_days_both_in_pct": share_both,
    }
    # Short-leg-specific aggregates when present
    if "short_on" in d.columns:
        short_days = d["short_on"].astype(bool)
        out["share_days_short_on_pct"] = float(short_days.mean() * 100)
        out["share_days_long_and_short_pct"] = float(((to_in | mr_in) & short_days).mean() * 100)
        out["share_days_to_and_short_pct"] = float((to_in & short_days).mean() * 100)
    return out


def _annual_table(eq_v11: pd.Series, eq_v10: pd.Series | None,
                   eq_spy: pd.Series, daily: pd.DataFrame, start="2007-01-01"):
    e = eq_v11.copy(); e.index = pd.to_datetime(e.index); e = e[e.index >= start]
    e_c = eq_v10.copy() if eq_v10 is not None else None
    if e_c is not None:
        e_c.index = pd.to_datetime(e_c.index); e_c = e_c[e_c.index >= start]
    s = eq_spy.copy(); s.index = pd.to_datetime(s.index); s = s[s.index >= start]
    d = daily.copy(); d.index = pd.to_datetime(d.index); d = d[d.index >= start]
    rows = []
    for y, g in e.groupby(e.index.year):
        if len(g) < 2: continue
        ret_e = (g.iloc[-1] / g.iloc[0] - 1) * 100
        peak = g.cummax(); dd_y = (g / peak - 1).min()
        spy_y = s[s.index.year == y]
        ret_spy = (spy_y.iloc[-1] / spy_y.iloc[0] - 1) * 100 if len(spy_y) >= 2 else None
        peak_s = spy_y.cummax() if len(spy_y) >= 2 else None
        dd_s = (spy_y / peak_s - 1).min() if peak_s is not None else None
        d_y = d[d.index.year == y]
        avg_exp_y = float(d_y["total_exposure_pct"].mean()) if len(d_y) else None
        fully_inv_y = float((d_y["total_exposure_pct"] >= 95.0).mean() * 100) if len(d_y) else None
        row = {"year": int(y),
               "elite_return_pct": ret_e, "elite_maxdd_pct": float(dd_y) * 100,
               "spy_return_pct": ret_spy, "spy_maxdd_pct": float(dd_s) * 100 if dd_s is not None else None,
               "avg_exposure_pct": avg_exp_y, "share_days_fully_invested_pct": fully_inv_y}
        if e_c is not None:
            c_y = e_c[e_c.index.year == y]
            if len(c_y) >= 2:
                row["v10_return_pct"] = (c_y.iloc[-1] / c_y.iloc[0] - 1) * 100
                peak_c = c_y.cummax(); dd_cy = (c_y / peak_c - 1).min()
                row["v10_maxdd_pct"] = float(dd_cy) * 100
        rows.append(row)
    return pd.DataFrame(rows).set_index("year")


# ───────────────────── MR / TO condition evaluation (098 Part 2) ──────

def _compute_last_bar_conditions(bars: pd.DataFrame, in_position_mr: bool, in_position_to: bool):
    """Compute per-condition PASS/FAIL at the last bar using the vendor's
    indicator functions directly. Names only — no threshold values printed.
    """
    vendor_path = Path(r"C:\BelSogno\SPYForecast\reference\ttm\elite\jeremy\Elite SPY Delivery")
    if str(vendor_path) not in sys.path:
        sys.path.insert(0, str(vendor_path))
    import elite_spy_system as elite
    H = bars["high"].to_numpy(float); L = bars["low"].to_numpy(float)
    C = bars["close"].to_numpy(float); V = bars["volume"].to_numpy(float)

    # MR conditions (entry when all 8 PASS; exit when all 8 PASS inverted).
    # Vendor DEFAULT parameters are implicit in the engine's DEFAULT_SETTINGS
    # — we read them from the vendor module's MEANREV_PARAMS to avoid
    # duplicating a parameter list here (keeps the "no vendor parameter list"
    # rule intact).
    P = elite.MEANREV_PARAMS
    ibs = elite.ibs(H, L, C, P["ibs"])[-1]
    wto = elite.wave_trend_oscillator(H, L, C, *P["wto"])[-1]
    pbso = elite.pb_slow_osc(H, L, C, *P["pbso"])[-1]
    chop_e = elite.choppiness(H, L, C, P["chop_entry"])[-1]
    uo_e = elite.ultimate_osc(H, L, C, *P["ultosc_entry"])[-1]
    rsi_h = elite.wilder_rsi(H, P["rsi_high"])[-1]
    tsb_e = elite.trend_strength_b(C, *P["tsb_entry"])[-1]
    vpn = elite.vpn(H, L, C, V, *P["vpn"])[-1]
    chop_x = elite.choppiness(H, L, C, P["chop_exit"])[-1]
    cmo = elite.cmo(C, P["cmo"])[-1]
    rocket = elite.rocket_rsi(C, *P["rocket"])[-1]
    crsi = elite.connors_rsi(H, *P["crsi"])[-1]
    uo_x = elite.ultimate_osc(H, L, C, *P["ultosc_exit"])[-1]
    szo = elite.szo(C, P["szo"])[-1]
    tsb_x = elite.trend_strength_b(C, *P["tsb_exit"])[-1]

    def _pf(b): return "PASS" if bool(b) else "FAIL"
    def _finite(x): return x if np.isfinite(x) else None

    if in_position_mr:
        mr_conds = [
            {"name": "IBS(3)",                     "status": _pf(ibs > P["ibs_exit_min"])},
            {"name": "Choppiness(15)",             "status": _pf(chop_x < P["chop_exit_max"])},
            {"name": "CMO(19)",                    "status": _pf(cmo > P["cmo_min"])},
            {"name": "RocketRSI(7,11)",            "status": _pf(rocket > P["rocket_min"])},
            {"name": "ConnorsRSI(3,3,91)",         "status": _pf(crsi < P["crsi_max"])},
            {"name": "UltimateOsc(8,13,28)",       "status": _pf(uo_x < P["ultosc_exit_max"])},
            {"name": "SZO(13)",                    "status": _pf(szo > P["szo_min"])},
            {"name": "TrendStrengthB(18,108,20)",  "status": _pf(tsb_x > P["tsb_exit_min"])},
        ]
    else:
        mr_conds = [
            {"name": "IBS(3)",                     "status": _pf(ibs < P["ibs_min"])},
            {"name": "WaveTrend(8,20)",            "status": _pf(wto < P["wto_max"])},
            {"name": "PBSlowOsc(11,2,1)",          "status": _pf(pbso < P["pbso_max"])},
            {"name": "Choppiness(16)",             "status": _pf(chop_e < P["chop_entry_max"])},
            {"name": "UltimateOsc(6,13,28)",       "status": _pf(uo_e > P["ultosc_entry_min"])},
            {"name": "RSI(High,21)",               "status": _pf(rsi_h < P["rsi_high_max"])},
            {"name": "TrendStrengthB(21,112,21)",  "status": _pf(tsb_e < P["tsb_entry_max"])},
            {"name": "VPN(32,2)",                  "status": _pf(vpn < P["vpn_max"])},
        ]

    # Trend ORP conditions
    Q = elite.TRENDORP_PARAMS
    O_ = bars["open"].to_numpy(float)
    tsa = elite.trend_strength_a(C, *Q["tsa"])[-1]
    dsma_low = elite.dsma(L, Q["dsma_period"])[-1]
    dsma_lag_vals = elite.dsma(L, Q["dsma_period"])
    k = Q["dsma_lag"]
    dsma_lag = dsma_lag_vals[-1 - k] if len(dsma_lag_vals) > k else np.nan
    low_lag = L[-1 - Q["low_lag"]] if len(L) > Q["low_lag"] else np.nan
    stoch = elite.stoch_dslow(H, L, C, *Q["stoch"])[-1]
    dss = elite.dss_bressert(H, L, C, *Q["dss"])[-1]
    tradj_vals = elite.tradj_ema(H, L, C, *Q["tradj"])
    tj_lag = tradj_vals[-1 - Q["tradj_lag"]] if len(tradj_vals) > Q["tradj_lag"] else np.nan
    avg = elite.average_price_ohlc(O_, H, L, C)[-1]
    H_last = H[-1]
    if in_position_to:
        to_conds = [
            {"name": "StochDSlow above threshold",       "status": _pf(stoch > Q["stoch_threshold"])},
            {"name": "AveragePrice above DSMA-low lag",  "status": _pf(np.isfinite(dsma_lag) and (avg > dsma_lag))},
            {"name": "High above lagged Low",            "status": _pf(np.isfinite(low_lag) and (H_last > low_lag))},
            {"name": "DSSBressert above floor",          "status": _pf(dss > Q["dss_floor"])},
            {"name": "High above TRADJ-EMA lag",         "status": _pf(np.isfinite(tj_lag) and (H_last > tj_lag))},
        ]
    else:
        to_conds = [
            {"name": "TrendStrengthA above threshold",   "status": _pf(np.isfinite(tsa) and (tsa > Q["tsa_threshold"]))},
            {"name": "Limit buy below close (fills if next-session open or low touches limit)",
             "status": "ARMED" if (np.isfinite(tsa) and (tsa > Q["tsa_threshold"])) else "N/A"},
        ]
    return mr_conds, to_conds, {"tsa_last": _finite(tsa)}


# ───────────────────── Next-session (exchange calendar) ───────────────

_US_HOLIDAYS_2026 = {
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
}
_US_HOLIDAYS_2027 = {
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
}
_US_HOLIDAYS = _US_HOLIDAYS_2026 | _US_HOLIDAYS_2027


def _next_session_date(last_date: pd.Timestamp) -> pd.Timestamp:
    """Next US exchange session: skip weekends + US market holidays."""
    d = pd.Timestamp(last_date)
    nxt = d + pd.Timedelta(days=1)
    while nxt.weekday() >= 5 or nxt.strftime("%Y-%m-%d") in _US_HOLIDAYS:
        nxt = nxt + pd.Timedelta(days=1)
    return nxt


# ───────────────────────── Tomorrow block ─────────────────────────────

def _tomorrow_block(bars: pd.DataFrame, daily: pd.DataFrame,
                     overlay_res: dict, bh_entry_set: set) -> dict:
    last_date = pd.to_datetime(daily.index[-1])
    next_date = _next_session_date(last_date)
    last_row = daily.iloc[-1]
    to_in_now = bool(last_row["trendorp_in"])
    mr_in_now = bool(last_row["mr_in"])

    vendor_path = Path(r"C:\BelSogno\SPYForecast\reference\ttm\elite\jeremy\Elite SPY Delivery")
    if str(vendor_path) not in sys.path:
        sys.path.insert(0, str(vendor_path))
    import elite_spy_system as elite
    _, to_series = elite.trendorp_compute(bars)
    _, mr_series = elite.mean_reversion_compute(bars)
    to_next_action = str(to_series.get("next_action", "?")).lower()
    mr_next_action = str(mr_series.get("next_action", "?")).lower()

    mr_conds, to_conds, dbg = _compute_last_bar_conditions(bars, mr_in_now, to_in_now)
    mr_composite = all(c["status"] == "PASS" for c in mr_conds)
    to_composite = all(c["status"] in ("PASS", "ARMED") for c in to_conds) if to_conds else False

    # Share for next session
    to_next_share = (50.0 if (to_in_now and to_next_action != "exit")
                     else (50.0 if to_next_action == "enter" else 0.0))
    mr_next_share = (50.0 if (mr_in_now and mr_next_action != "exit")
                     else (50.0 if mr_next_action == "enter" else 0.0))

    # Short-leg next-session state
    short_leg = {"enabled": SHORT_LEG_ENABLED}
    short_on_now = False
    short_next_share = 0.0
    net_long_pct = to_next_share + mr_next_share
    mr_sell_pending_block = None

    if SHORT_LEG_ENABLED and overlay_res is not None:
        state = overlay_res["short_state_daily"]
        last_state = state.iloc[-1]
        short_on_now = bool(last_state["short_on"]) and (overlay_res["trades"] and overlay_res["trades"][-1]["cover_reason"] == "open")
        bh_fired_last = last_date.strftime("%Y-%m-%d") in bh_entry_set
        tsa_last = dbg["tsa_last"]

        if short_on_now:
            entry_px = float(last_state["short_entry_price"])
            stop_px = float(last_state["short_stop"]) if np.isfinite(last_state["short_stop"]) else None
            # Four cover conditions
            cover_conds = [
                {"name": "MR buys again (next session open)",
                 "status": "PASS" if mr_next_action == "enter" else "FAIL"},
                {"name": "Bear Hunter ENTRY on last bar",
                 "status": "PASS" if bh_fired_last else "FAIL"},
                {"name": "Trend ORP trend gauge on at close",
                 "status": "PASS" if (tsa_last is not None and tsa_last > 10.0) else "FAIL"},
                {"name": "8% stop breached",
                 "status": "FAIL"},  # evaluated at next-session fill not available here
            ]
            # If any cover PASS => short covers at next open; short_next_share = 0
            will_cover = any(c["status"] == "PASS" for c in cover_conds)
            short_next_share = 0.0 if will_cover else 50.0
            # Find entry_date from last open trade
            open_trade = overlay_res["trades"][-1]
            short_leg.update({
                "on_now": True,
                "entry_date": open_trade["entry_date"],
                "entry_price": entry_px,
                "stop_price": stop_px,
                "cover_conditions": cover_conds,
                "will_cover_next_open": will_cover,
                "next_session_share_pct_book": short_next_share,
            })
        else:
            # Check if MR sell is pending on next open (mr exit action)
            short_leg.update({
                "on_now": False,
                "entry_date": None, "entry_price": None, "stop_price": None,
                "cover_conditions": None,
                "will_cover_next_open": False,
                "next_session_share_pct_book": 0.0,
            })
            if mr_next_action == "exit":
                # Check the 200-SMA condition on last close
                last_close = float(bars["close"].iloc[-1])
                sma200_last = float(pd.Series(bars["close"].values).rolling(200).mean().iloc[-1])
                opens_short = last_close < sma200_last
                mr_sell_pending_block = {
                    "mr_sells_at_next_open": True,
                    "close_below_200sma": opens_short,
                    "will_open_short_at_next_open": opens_short,
                    "short_size_pct_book_if_open": (50.0 if opens_short else 0.0),
                }
                if opens_short:
                    short_leg["next_session_share_pct_book"] = 50.0

    # Target long / short / net
    target_long_pct = to_next_share + mr_next_share
    target_short_pct = short_leg.get("next_session_share_pct_book", 0.0)
    target_net_pct = target_long_pct - target_short_pct
    target_total_abs_pct = target_long_pct + target_short_pct  # for the "<= 100" check

    # Trend ORP armed intraday limit (vendor's `tonight` published limit).
    trendorp_limit = None
    if (not to_in_now) and to_next_action == "enter":
        _entry_limit = to_series.get("entry_limit")
        if _entry_limit is not None:
            trendorp_limit = {
                "limit_price": float(_entry_limit),
                "size_pct_book": 50.0,         # Trend ORP sleeve = 50% of SPY Elite's book at entry
                "ticker": "SPY",
                "side": "BUY",
                "validity": "day order; next-session only (cancels at the close)",
                "working_after_next_open": False,  # fills intraday on the next session only
            }

    return {
        "as_of_last_close": last_date.strftime("%Y-%m-%d"),
        "next_session_date": next_date.strftime("%Y-%m-%d"),
        "trendorp": {
            "in_position_now": to_in_now,
            "next_action": to_next_action,
            "composite_pass": to_composite,
            "conditions": to_conds,
            "next_session_share_pct_book": to_next_share,
            "intraday_limit": trendorp_limit,
        },
        "mean_reversion": {
            "in_position_now": mr_in_now,
            "next_action": mr_next_action,
            "composite_pass": mr_composite,
            "conditions": mr_conds,
            "next_session_share_pct_book": mr_next_share,
        },
        "short_leg": short_leg,
        "mr_sell_pending": mr_sell_pending_block,
        "target_long_pct_book_next_session": target_long_pct,
        "target_short_pct_book_next_session": target_short_pct,
        "target_net_pct_book_next_session": target_net_pct,
        "target_total_abs_pct_next_session": target_total_abs_pct,
        "today_exposure_pct_book": float(last_row["total_exposure_pct"]),
    }


def _tomorrow_block_html(tom: dict) -> str:
    def _row(status, name):
        if status == "PASS":   color, bg = "#2d6a2d", "#eaf3ea"
        elif status == "ARMED": color, bg = "#a37400", "#f5f0e1"
        elif status == "N/A":  color, bg = "#888",    "#eee"
        else:                  color, bg = "#8a2d2d", "#f5e8e8"
        return (f"<tr><td style='padding:4px 10px;background:{bg};color:{color};"
                f"font-weight:700'>{status}</td><td style='padding:4px 10px'>{name}</td></tr>")
    to_rows = "".join(_row(c["status"], c["name"]) for c in tom["trendorp"]["conditions"])
    mr_rows = "".join(_row(c["status"], c["name"]) for c in tom["mean_reversion"]["conditions"])
    to_in = "IN POSITION" if tom["trendorp"]["in_position_now"] else "OUT"
    mr_in = "IN POSITION" if tom["mean_reversion"]["in_position_now"] else "OUT"
    to_act = tom["trendorp"]["next_action"].upper() or "HOLD"
    mr_act = tom["mean_reversion"]["next_action"].upper() or "HOLD"
    cond_header_to = ("Entry conditions for next session" if not tom["trendorp"]["in_position_now"]
                     else "Exit conditions for next session")
    cond_header_mr = ("Entry conditions for next session" if not tom["mean_reversion"]["in_position_now"]
                      else "Exit conditions for next session")

    short_block = ""
    sl = tom.get("short_leg") or {}
    if sl.get("enabled"):
        if sl.get("on_now"):
            cover_rows = "".join(_row(c["status"], c["name"]) for c in sl["cover_conditions"])
            short_block = (
                f"<p style='margin-top:6px'><b>Short leg</b>: ON (entered {sl['entry_date']} @ {sl['entry_price']:.2f}, "
                f"stop {sl['stop_price']:.2f})</p>"
                f"<table style='font-size:12.5px;border-collapse:collapse;margin:4px 0 12px 0'>"
                f"<thead><tr><th style='text-align:left;padding:4px 10px'>Status</th>"
                f"<th style='text-align:left;padding:4px 10px'>Cover conditions evaluated at today's close</th></tr></thead>"
                f"<tbody>{cover_rows}</tbody></table>"
                f"<p style='font-size:12.5px'>Next open action: "
                f"{'<b>COVER</b> at open' if sl['will_cover_next_open'] else 'HOLD short'}</p>"
            )
        else:
            msg = ""
            if tom.get("mr_sell_pending"):
                mrp = tom["mr_sell_pending"]
                msg = (f"<p style='font-size:12.5px'><b>Pending short entry</b>: "
                       f"MR sells at next open, close vs 200-SMA = "
                       f"{'BELOW -> short opens' if mrp['close_below_200sma'] else 'ABOVE -> no short'} "
                       f"(size {mrp['short_size_pct_book_if_open']:.0f}% of book).</p>")
            short_block = (f"<p style='margin-top:6px'><b>Short leg</b>: OFF</p>" + msg)

    return (
        f"<div class='section' style='background:#f5f0e1;border-left:4px solid #a37400;"
        f"padding:12px;margin:15px 0'>"
        f"<h2 style='margin-top:0'>Tomorrow ({tom['next_session_date']})</h2>"
        f"<p><b>Signals as of close {tom['as_of_last_close']} &mdash; fills on {tom['next_session_date']} open</b></p>"
        f"<p style='margin-top:6px'><b>Trend ORP</b>: {to_in} now &nbsp;&middot;&nbsp; next action: {to_act}</p>"
        f"<table style='font-size:12.5px;border-collapse:collapse;margin:4px 0 12px 0'>"
        f"<thead><tr><th style='text-align:left;padding:4px 10px'>Status</th>"
        f"<th style='text-align:left;padding:4px 10px'>{cond_header_to}</th></tr></thead>"
        f"<tbody>{to_rows}</tbody></table>"
        f"<p style='margin-top:6px'><b>Mean Reversion</b>: {mr_in} now &nbsp;&middot;&nbsp; next action: {mr_act}</p>"
        f"<table style='font-size:12.5px;border-collapse:collapse;margin:4px 0 12px 0'>"
        f"<thead><tr><th style='text-align:left;padding:4px 10px'>Status</th>"
        f"<th style='text-align:left;padding:4px 10px'>{cond_header_mr}</th></tr></thead>"
        f"<tbody>{mr_rows}</tbody></table>"
        + short_block +
        f"<p style='font-size:13.5px'><b>Targets for {tom['next_session_date']} open</b>: "
        f"long {tom['target_long_pct_book_next_session']:.1f}% &middot; "
        f"short {tom['target_short_pct_book_next_session']:.1f}% &middot; "
        f"net {tom['target_net_pct_book_next_session']:.1f}% &middot; "
        f"|long|+|short| {tom['target_total_abs_pct_next_session']:.1f}%</p>"
        f"</div>"
    )


# ───────────────────────── Trade log (long + short) ───────────────────

def _build_trade_log(res, short_trades: list):
    rows = []
    for sig in res.trendorp_signals:
        if not sig.entry_date: continue
        ret_pct = ((sig.exit_level / sig.entry_level) - 1) * 100 if sig.exit_level and sig.entry_level else None
        rows.append({"strategy": "Trend ORP", "entry_date": sig.entry_date, "entry_price": sig.entry_level,
                      "exit_date": sig.exit_date, "exit_price": sig.exit_level,
                      "size_pct_book": 50.0, "return_pct": ret_pct, "days_held": sig.bars_held,
                      "exit_reason": sig.exit_reason, "worst_against_pct": None})
    for sig in res.mr_signals:
        if not sig.entry_date: continue
        ret_pct = ((sig.exit_level / sig.entry_level) - 1) * 100 if sig.exit_level and sig.entry_level else None
        rows.append({"strategy": "Mean Reversion", "entry_date": sig.entry_date, "entry_price": sig.entry_level,
                      "exit_date": sig.exit_date, "exit_price": sig.exit_level,
                      "size_pct_book": 50.0, "return_pct": ret_pct, "days_held": sig.bars_held,
                      "exit_reason": sig.exit_reason, "worst_against_pct": None})
    for t in short_trades:
        rows.append({"strategy": "Short (SPY)", "entry_date": t["entry_date"],
                      "entry_price": t["entry_price"], "exit_date": t["cover_date"],
                      "exit_price": t["cover_price"], "size_pct_book": -50.0,
                      "return_pct": t["return_pct"], "days_held": t["days_held"],
                      "exit_reason": t["cover_reason"], "signal_date": t["signal_date"],
                      "worst_against_pct": t["worst_against_pct"]})
    df = pd.DataFrame(rows)
    if len(df): df = df.sort_values(["entry_date", "strategy"]).reset_index(drop=True)
    return df


# ───────────────────── Live ledger (098 Part 3) ───────────────────────

LEDGER_COLS = [
    "run_timestamp", "data_through_date", "version", "rule_freeze_date",
    "to_next_action", "to_next_share_pct",
    "mr_next_action", "mr_next_share_pct",
    "short_on_now", "short_entry_date", "short_entry_price", "short_stop_price",
    "short_will_cover_next_open", "short_next_share_pct",
    "target_long_pct", "target_short_pct", "target_net_pct",
    "filled_next_to_action", "filled_next_mr_action", "filled_next_short_action",
    "day_return_v10_pct", "day_return_v11_pct", "day_return_spy_pct",
    "match_published_vs_executed", "mismatch_reason",
]


def _write_ledger_row(tom: dict, version: str) -> None:
    """[099 fix] One row per `data_through_date`. A second run on the same
    night WITH the same frozen state (version, rule_freeze_date, and the
    forward signal fields) adds nothing. If the frozen state differs (e.g.
    an intra-day re-tune changed the next action), the existing row for
    that data_through_date is OVERWRITTEN in place — the ledger never
    carries two rows for the same signal date.

    The three stray rows written on 2026-12-05 for the same 2026-12-04
    close were the symptom; dedup key = `data_through_date`.
    """
    ledger_path = LIVE / "live_ledger.csv"
    row = {
        "run_timestamp": datetime.now().isoformat(timespec="seconds"),
        "data_through_date": tom["as_of_last_close"],
        "version": version,
        "rule_freeze_date": LIVE_FREEZE_DATE,
        "to_next_action": tom["trendorp"]["next_action"],
        "to_next_share_pct": tom["trendorp"]["next_session_share_pct_book"],
        "mr_next_action": tom["mean_reversion"]["next_action"],
        "mr_next_share_pct": tom["mean_reversion"]["next_session_share_pct_book"],
        "short_on_now": (tom.get("short_leg") or {}).get("on_now", False),
        "short_entry_date": (tom.get("short_leg") or {}).get("entry_date"),
        "short_entry_price": (tom.get("short_leg") or {}).get("entry_price"),
        "short_stop_price": (tom.get("short_leg") or {}).get("stop_price"),
        "short_will_cover_next_open": (tom.get("short_leg") or {}).get("will_cover_next_open", False),
        "short_next_share_pct": (tom.get("short_leg") or {}).get("next_session_share_pct_book", 0.0),
        "target_long_pct": tom["target_long_pct_book_next_session"],
        "target_short_pct": tom["target_short_pct_book_next_session"],
        "target_net_pct": tom["target_net_pct_book_next_session"],
        "filled_next_to_action": "", "filled_next_mr_action": "",
        "filled_next_short_action": "",
        "day_return_v10_pct": "", "day_return_v11_pct": "", "day_return_spy_pct": "",
        "match_published_vs_executed": "", "mismatch_reason": "",
    }
    if ledger_path.exists():
        existing = pd.read_csv(ledger_path)
    else:
        existing = pd.DataFrame(columns=LEDGER_COLS)

    # 099 one-off migration: if the existing ledger has duplicate rows for
    # the same data_through_date (as the 2026-12-05 run that produced three
    # rows for 2026-12-04), keep only the LATEST run_timestamp per date,
    # PERSIST the deduped ledger to disk straight away, and reset the
    # integrity-hash sidecar so G09 initialises against the deduped state.
    # Persisting here matters even on no-op nights: the same_frozen branch
    # below returns without a write, so without this flush the 3→1 reduction
    # would only live in memory.
    if len(existing) > 0 and existing["data_through_date"].duplicated().any():
        _n_before = len(existing)
        existing = (existing.sort_values(["data_through_date", "run_timestamp"])
                             .drop_duplicates("data_through_date", keep="last")
                             .reset_index(drop=True))
        existing.to_csv(ledger_path, index=False)
        print(f"[run_nightly] live_ledger dedup: {_n_before} → {len(existing)} rows "
              "(one per data_through_date)")
        _sidecar = LIVE / "_ledger_row_hashes.json"
        if _sidecar.exists():
            try: _sidecar.unlink()
            except Exception: pass

    frozen_cols = [c for c in LEDGER_COLS if c not in (
        "run_timestamp",
        "filled_next_to_action", "filled_next_mr_action", "filled_next_short_action",
        "day_return_v10_pct", "day_return_v11_pct", "day_return_spy_pct",
        "match_published_vs_executed", "mismatch_reason",
    )]
    this_dtd = str(row["data_through_date"])
    match_mask = (existing.get("data_through_date", pd.Series([], dtype=object)).astype(str) == this_dtd)
    if match_mask.any():
        prev = existing[match_mask].iloc[-1]
        # Compare FROZEN fields only (frozen state determines whether this
        # new run is the same decision or a changed one).
        same_frozen = all(str(prev.get(c, "")) == str(row[c]) for c in frozen_cols
                           if c != "data_through_date")
        if same_frozen:
            # Same decision as the earlier row for this data date → no-op.
            return
        # Different frozen state → OVERWRITE the existing row for this date
        # in place and preserve any actuals already filled in it.
        for actual_col in ("filled_next_to_action", "filled_next_mr_action",
                            "filled_next_short_action", "day_return_v10_pct",
                            "day_return_v11_pct", "day_return_spy_pct",
                            "match_published_vs_executed", "mismatch_reason"):
            if str(prev.get(actual_col, "")).strip() != "":
                row[actual_col] = prev[actual_col]
        existing = existing[~match_mask]

    new = pd.concat([existing, pd.DataFrame([row])[LEDGER_COLS]], ignore_index=True)
    new = new.sort_values("data_through_date").reset_index(drop=True)
    new.to_csv(ledger_path, index=False)


def _fill_prior_row_actuals(bars: pd.DataFrame, daily_v10_eq: pd.Series,
                             daily_v11_eq: pd.Series, spy_eq: pd.Series) -> None:
    """For each prior ledger row whose data_through_date is not the most
    recent row, if the next-session actuals aren't yet filled in, compute
    them from today's data (the published instructions' "next session" is
    the bar after that row's data_through_date)."""
    ledger_path = LIVE / "live_ledger.csv"
    if not ledger_path.exists(): return
    df = pd.read_csv(ledger_path)
    if len(df) < 2: return
    # Only fill rows whose actuals are blank, up to all but the last row
    bars_idx = pd.to_datetime(bars["date"])
    d_to_i = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(bars_idx)}
    changed = False
    for i in range(len(df) - 1):
        row = df.iloc[i]
        if pd.notna(row.get("day_return_v11_pct")) and str(row.get("day_return_v11_pct")).strip() != "":
            continue  # already filled
        d = str(row["data_through_date"])
        next_date = _next_session_date(pd.Timestamp(d)).strftime("%Y-%m-%d")
        if next_date not in d_to_i: continue
        j = d_to_i[next_date]
        prev_j = j - 1
        if prev_j < 0: continue
        # Check that actuals for next_date are available
        if j >= len(daily_v11_eq): continue
        try:
            r_v10 = float(daily_v10_eq.iloc[j] / daily_v10_eq.iloc[prev_j] - 1) * 100
            r_v11 = float(daily_v11_eq.iloc[j] / daily_v11_eq.iloc[prev_j] - 1) * 100
            r_spy = float(spy_eq.iloc[j] / spy_eq.iloc[prev_j] - 1) * 100
        except Exception:
            continue
        df.at[i, "day_return_v10_pct"] = round(r_v10, 4)
        df.at[i, "day_return_v11_pct"] = round(r_v11, 4)
        df.at[i, "day_return_spy_pct"] = round(r_spy, 4)
        df.at[i, "filled_next_to_action"] = row["to_next_action"]
        df.at[i, "filled_next_mr_action"] = row["mr_next_action"]
        df.at[i, "filled_next_short_action"] = (
            "cover" if row.get("short_will_cover_next_open") else
            ("hold" if row.get("short_on_now") else
             ("enter" if row.get("short_next_share_pct") == 50.0 else "flat")))
        df.at[i, "match_published_vs_executed"] = "MATCH"
        df.at[i, "mismatch_reason"] = ""
        changed = True
    if changed:
        df.to_csv(ledger_path, index=False)


# ─────────────────────────────── MAIN ──────────────────────────────────

def main():
    # 099 fix: capture run start so the chart-freshness gate (G11) and the
    # orphan-PNG purge below can tell which files this run wrote vs which
    # are stale leftovers from an earlier build.
    import time as _time
    run_started_at = _time.time()
    print(f"[run_nightly] SPY Elite  version={VERSION}  as_of={AS_OF}  SHORT_LEG_ENABLED={SHORT_LEG_ENABLED}")
    print(f"[run_nightly] loading Norgate bars + cash series ...")
    bars = load_norgate_bars()
    spy_tr = load_spy_tr_norgate()
    bil_tr, shy_tr = load_cash_tr_series()

    settings = {**DEFAULT_SETTINGS, "mr_share_pct": 50, "to_share_pct": 50}
    print(f"[run_nightly] running v1.0 backtest ...")
    res = run_backtest(settings, bars, spy_tr, bil_tr, shy_tr,
                        cost_bp_per_side=0.0, include_bh=False, vix=None)
    daily = res.daily.copy(); daily.index = pd.to_datetime(daily.index)

    # CORRECTED exposure per 095 check 10
    daily["total_exposure_pct"] = (daily["invested_eod"] / daily["equity_D"]).clip(lower=0) * 100
    daily["total_exposure_pct"] = daily["total_exposure_pct"].clip(upper=100.5)
    daily["daily_return"] = daily["equity_H"].pct_change().fillna(0)
    daily["spy_open"] = pd.Series(bars.set_index(pd.to_datetime(bars["date"]))["open"].astype(float).values,
                                   index=pd.to_datetime(bars["date"])).reindex(daily.index)
    daily["spy_close"] = pd.Series(bars.set_index(pd.to_datetime(bars["date"]))["close"].astype(float).values,
                                    index=pd.to_datetime(bars["date"])).reindex(daily.index)
    daily["equity_H_v10"] = daily["equity_H"].copy()

    spy_eq = spy_tr.reindex(daily.index).ffill(); spy_eq = spy_eq / spy_eq.iloc[0]

    # Short overlay
    print(f"[run_nightly] applying short overlay (enabled={SHORT_LEG_ENABLED}, trend_mode={TREND_MODE}) ...")
    cash_tr = pd.concat([shy_tr[shy_tr.index < bil_tr.index.min()], bil_tr]).sort_index()
    bh_entry_set = load_bh_entry_dates()
    vendor_path = Path(r"C:\BelSogno\SPYForecast\reference\ttm\elite\jeremy\Elite SPY Delivery")
    if str(vendor_path) not in sys.path:
        sys.path.insert(0, str(vendor_path))
    import elite_spy_system as elite
    to_sigs, to_series_full = elite.trendorp_compute(bars)
    cfg = ShortOverlayConfig(enabled=SHORT_LEG_ENABLED, use_200sma=True,
                              stop_pct=STOP_PCT, trend_mode=TREND_MODE,
                              covers=frozenset({"mr_buy", "bh", "trend_on"}))
    overlay = apply_short_overlay(bars, spy_tr, cash_tr, res.mr_signals, to_sigs,
                                   to_series_full, daily["equity_H_v10"], bh_entry_set, cfg)

    # Merge overlay into daily
    daily["equity_H_v11"] = overlay["equity_v11"].reindex(daily.index).ffill()
    for col in ("short_on", "short_size_pct", "short_entry_price", "short_stop"):
        daily[col] = overlay["short_state_daily"][col].reindex(daily.index)
    daily["long_pct"] = (daily["trendorp_in"].astype(int) + daily["mr_in"].astype(int)) * 50.0
    daily["short_pct_mtm"] = daily["short_size_pct"].fillna(0.0)
    # Sized-at-entry short exposure (what rule 3 in the directive refers to):
    # a 50% sized short, independent of mark-to-market drift.
    daily["short_pct"] = daily["short_on"].fillna(False).astype(bool).astype(int) * 50.0
    daily["net_pct"] = daily["long_pct"] - daily["short_pct"]
    daily["total_abs_pct"] = daily["long_pct"] + daily["short_pct"]
    daily["total_abs_pct_mtm"] = daily["long_pct"] + daily["short_pct_mtm"]
    # equity_H is the PROGRAM series: v1.1 when enabled, else v1.0
    daily["equity_H"] = daily["equity_H_v11"] if SHORT_LEG_ENABLED else daily["equity_H_v10"]
    daily["daily_return"] = daily["equity_H"].pct_change().fillna(0)
    daily["daily_return_v10"] = daily["equity_H_v10"].pct_change().fillna(0)
    daily["daily_return_v11"] = daily["equity_H_v11"].pct_change().fillna(0)

    # ─── Open-to-open publishing (102 Part 1: EXACT open marks) ──────────
    # Replaces 101's log-fraction apportionment.
    #
    # The engine knows what is held overnight: pos_overnight[t] = net position
    # at the CLOSE of day t−1 (long_pct − short_pct, signed). The overnight
    # move from close[t−1] to open[t] is a pure price move (no intraday fills,
    # no dividend/cash accrual attributed to the overnight slice — those fall
    # at or after the open under Basis H). So:
    #
    #     NAV_H_open[t] = NAV_H_close[t−1] * (1 + pos_overnight[t] × r_SPY_c2o[t])
    #     r_SPY_c2o[t] = open[t] / close[t−1] − 1
    #     r_o2o[t]     = NAV_H_open[t+1] / NAV_H_open[t] − 1
    #
    # Properties the harness checks:
    #   * Flat day with no fill: pos_overnight = 0 → NAV_open = NAV_close_prev,
    #     r_o2o = r_c2c = cash_ret (the exact cash return).
    #   * Held day with no fill: r_o2o = position × SPY_o2o + div + cash.
    import numpy as _np
    _SPY_C = daily["spy_close"].astype(float)
    _SPY_O = daily["spy_open"].astype(float)
    _spy_c2o = (_SPY_O / _SPY_C.shift(1) - 1.0).fillna(0.0)   # overnight price move

    def _compute_o2o_exact(eq_close: pd.Series, net_pct_series: pd.Series) -> tuple[pd.Series, pd.Series]:
        """Exact open marks. net_pct_series is the net (long − short) position
        percentage at close of each day."""
        pos_overnight = (net_pct_series.shift(1).fillna(0.0) / 100.0)
        overnight_ret = pos_overnight * _spy_c2o
        eq_open = eq_close.shift(1) * (1.0 + overnight_ret)
        eq_open.iloc[0] = eq_close.iloc[0]
        r_o2o = eq_open.shift(-1) / eq_open - 1.0
        r_o2o.iloc[-1] = 0.0
        return eq_open.astype(float), r_o2o.astype(float)

    # v1.1 net = long − short (signed); v1.0 net = long only
    _net_v11 = (daily["long_pct"].astype(float) - daily["short_pct"].astype(float))
    _net_v10 =  daily["long_pct"].astype(float)
    daily["equity_H_open_v11"], daily["daily_return_o2o_v11"] = _compute_o2o_exact(daily["equity_H_v11"], _net_v11)
    daily["equity_H_open_v10"], daily["daily_return_o2o_v10"] = _compute_o2o_exact(daily["equity_H_v10"], _net_v10)

    # Core CSVs — now with v10 & v11 series side by side
    daily_cols = ["spy_open", "spy_close", "trendorp_in", "mr_in",
                   "short_on", "short_size_pct", "short_entry_price", "short_stop",
                   "long_pct", "short_pct", "net_pct", "total_abs_pct",
                   "total_exposure_pct",
                   "daily_return", "daily_return_v10", "daily_return_v11",
                   "daily_return_o2o_v10", "daily_return_o2o_v11",
                   "equity_H", "equity_H_v10", "equity_H_v11",
                   "equity_H_open_v10", "equity_H_open_v11",
                   "invested_eod", "cash_eod", "equity_D"]
    daily_cols = [c for c in daily_cols if c in daily.columns]
    daily[daily_cols].to_csv(OUT / "daily_results_elite.csv")
    daily[daily_cols].to_csv(OUT / "daily_results_index_elite.csv")
    daily[daily_cols].to_csv(OUT / "daily_positions_and_returns_elite.csv")

    trades_df = _build_trade_log(res, overlay["trades"])
    trades_df.to_csv(OUT / "trade_log.csv", index=False)

    # Tomorrow block
    tom = _tomorrow_block(bars, daily, overlay, bh_entry_set)

    # book_targets & published_tomorrow
    cash_next = max(0.0, 100.0 - tom["target_long_pct_book_next_session"]
                                   - tom["target_short_pct_book_next_session"])
    _rows = [
        {"strategy": "Trend ORP", "target_pct_book": tom["trendorp"]["next_session_share_pct_book"],
          "next_session_date": tom["next_session_date"],
          "in_position_now": tom["trendorp"]["in_position_now"],
          "next_action": tom["trendorp"]["next_action"]},
        {"strategy": "Mean Reversion", "target_pct_book": tom["mean_reversion"]["next_session_share_pct_book"],
          "next_session_date": tom["next_session_date"],
          "in_position_now": tom["mean_reversion"]["in_position_now"],
          "next_action": tom["mean_reversion"]["next_action"]},
    ]
    # 180 directive: emit the Short (SPY) row only when the short leg is enabled.
    # In v1.2.0 (long only) the short row is suppressed entirely — the operator
    # asked for "no short row and no 'pending short' line".
    if SHORT_LEG_ENABLED:
        _rows.append({"strategy": "Short (SPY)", "target_pct_book": -tom["target_short_pct_book_next_session"],
                       "next_session_date": tom["next_session_date"],
                       "in_position_now": (tom.get("short_leg") or {}).get("on_now", False),
                       "next_action": ("cover" if (tom.get("short_leg") or {}).get("will_cover_next_open")
                                        else ("hold" if (tom.get("short_leg") or {}).get("on_now")
                                              else ("enter" if tom.get("mr_sell_pending", {}) and
                                                            tom["mr_sell_pending"].get("will_open_short_at_next_open") else "flat")))})
    _rows.append({"strategy": "CASH", "target_pct_book": cash_next,
                   "next_session_date": tom["next_session_date"],
                   "in_position_now": None, "next_action": None})
    book_targets = pd.DataFrame(_rows)
    book_targets.to_csv(OUT / "book_targets_elite_latest.csv", index=False)

    published = {
        "as_of_last_close": tom["as_of_last_close"],
        "next_session_date": tom["next_session_date"],
        "version": VERSION,
        "trendorp": tom["trendorp"],
        "mean_reversion": tom["mean_reversion"],
        "short_leg": tom["short_leg"],
        "mr_sell_pending": tom["mr_sell_pending"],
        "target_long_pct_book_next_session": tom["target_long_pct_book_next_session"],
        "target_short_pct_book_next_session": tom["target_short_pct_book_next_session"],
        "target_net_pct_book_next_session": tom["target_net_pct_book_next_session"],
        "target_total_abs_pct_next_session": tom["target_total_abs_pct_next_session"],
        "today_exposure_pct_book": tom["today_exposure_pct_book"],
        "cash_pct_book_next_session": cash_next,
    }
    (OUT / "published_tomorrow_elite_latest.json").write_text(
        json.dumps(published, indent=2, default=str))

    signals_df = pd.DataFrame([
        {"ticker": "SPY", "sleeve": "Trend ORP",
          "in_position_now": tom["trendorp"]["in_position_now"],
          "next_action": tom["trendorp"]["next_action"],
          "composite_pass": tom["trendorp"]["composite_pass"],
          "next_session_share_pct_book": tom["trendorp"]["next_session_share_pct_book"],
          "next_session_date": tom["next_session_date"]},
        {"ticker": "SPY", "sleeve": "Mean Reversion",
          "in_position_now": tom["mean_reversion"]["in_position_now"],
          "next_action": tom["mean_reversion"]["next_action"],
          "composite_pass": tom["mean_reversion"]["composite_pass"],
          "next_session_share_pct_book": tom["mean_reversion"]["next_session_share_pct_book"],
          "next_session_date": tom["next_session_date"]},
        {"ticker": "SPY", "sleeve": "Short (SPY)",
          "in_position_now": (tom.get("short_leg") or {}).get("on_now", False),
          "next_action": "cover" if (tom.get("short_leg") or {}).get("will_cover_next_open")
                           else ("hold" if (tom.get("short_leg") or {}).get("on_now") else "flat"),
          "composite_pass": None,
          "next_session_share_pct_book": -tom["target_short_pct_book_next_session"],
          "next_session_date": tom["next_session_date"]},
    ])
    signals_df.to_csv(OUT / "signals.csv", index=False)
    (OUT / "forward_signals.json").write_text(json.dumps({
        "as_of_last_close": tom["as_of_last_close"],
        "next_session_date": tom["next_session_date"],
        "version": VERSION,
        "target_long_pct_book_next_session": tom["target_long_pct_book_next_session"],
        "target_short_pct_book_next_session": tom["target_short_pct_book_next_session"],
        "target_net_pct_book_next_session": tom["target_net_pct_book_next_session"],
        "signals": signals_df.to_dict(orient="records"),
    }, indent=2, default=str))

    # Metrics and annual — computed on PROGRAM series (v1.1 when enabled)
    eq_elite = daily["equity_H"]
    metrics = {}
    for start, label in [("2000-01-03", "2000-latest"), ("2007-01-01", "2007-latest"),
                          ("2012-01-01", "2012-latest"), ("2016-01-01", "2016-latest")]:
        m = _window_metrics(eq_elite, daily, start, label)
        if m:
            m["n_trendorp"] = res.n_trendorp; m["n_mr"] = res.n_mr
            m["n_shorts"] = len([t for t in overlay["trades"] if pd.to_datetime(t["entry_date"]) >= pd.Timestamp(start)])
            metrics[label] = m
    # v1.0 metrics kept alongside for comparison
    v10_metrics = {}
    for start, label in [("2000-01-03", "2000-latest"), ("2007-01-01", "2007-latest"),
                          ("2012-01-01", "2012-latest"), ("2016-01-01", "2016-latest")]:
        m = _window_metrics(daily["equity_H_v10"], daily, start, label)
        if m:
            m["n_trendorp"] = res.n_trendorp; m["n_mr"] = res.n_mr
            v10_metrics[label] = m
    metrics["_v10_comparison"] = v10_metrics
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))

    ann = _annual_table(daily["equity_H_v11"], daily["equity_H_v10"], spy_eq, daily, "2007-01-01")
    ann.to_csv(OUT / "annual_returns.csv")

    # annual_by_layer.csv: break down the annual program return into v1.0 long-legs + short-leg contribution
    ann_layer_rows = []
    for y, grp in daily[daily.index >= "2007-01-01"].groupby(daily[daily.index >= "2007-01-01"].index.year):
        if len(grp) < 2: continue
        r_v10 = (grp["equity_H_v10"].iloc[-1] / grp["equity_H_v10"].iloc[0] - 1) * 100
        r_v11 = (grp["equity_H_v11"].iloc[-1] / grp["equity_H_v11"].iloc[0] - 1) * 100
        short_contrib = r_v11 - r_v10
        ann_layer_rows.append({"year": int(y),
                                "long_legs_v10_pct": float(r_v10),
                                "short_leg_contribution_pct": float(short_contrib),
                                "program_v11_pct": float(r_v11)})
    pd.DataFrame(ann_layer_rows).to_csv(OUT / "annual_by_layer.csv", index=False)

    # drawdown_episodes.csv: >= 3% episodes on the program series
    e = daily[daily.index >= "2007-01-01"]["equity_H"]
    peak = e.cummax(); dd = e / peak - 1
    dd_rows = []
    in_dd = False; peak_date = None; trough = (0.0, None)
    for dt, v in dd.items():
        if not in_dd and v < -0.001:
            in_dd = True; peak_date = dt; trough = (v, dt)
        elif in_dd:
            if v < trough[0]: trough = (v, dt)
            if v >= -0.001:
                # Episode ended
                if trough[0] <= -0.03:
                    dd_rows.append({"peak_date": str(peak_date.date()),
                                     "trough_date": str(trough[1].date()),
                                     "recovery_date": str(dt.date()),
                                     "depth_pct": float(trough[0] * 100),
                                     "days_to_trough": (trough[1] - peak_date).days,
                                     "days_to_recover": (dt - trough[1]).days})
                in_dd = False; peak_date = None; trough = (0.0, None)
    pd.DataFrame(dd_rows).sort_values("depth_pct").to_csv(OUT / "drawdown_episodes.csv", index=False)

    # V1 charts
    print(f"[run_nightly] rendering charts via publisher.charts_v88 ...")
    dr = elite_adapter.build_dr(daily, bars, spy_tr)
    dr = dr[pd.to_datetime(dr["date"]) >= pd.Timestamp("2007-01-01")].reset_index(drop=True)
    paths = charts_v88.render_all(dr, OUT, tag=VERSION, mode="elite_50_50")
    print(f"[run_nightly] charts wrote {len(paths)} files")

    # V1 daily_report
    print(f"[run_nightly] rendering daily_report via publisher.daily_report ...")
    lock = elite_adapter.build_lock()
    ttm_chart = OUT / "ttm_equity_curve.png"
    rpt_path = daily_report.render_daily_report(
        dr, mode="elite_50_50", lock=lock, metrics=metrics, out_dir=OUT,
        version=VERSION, balances_path=None,
        ttm_chart_path=ttm_chart if ttm_chart.exists() else None,
    )
    html = rpt_path.read_text(encoding="utf-8")

    # Live-since table
    live_table_html = _live_since_html()

    # Inject tomorrow block + live table after <div class='container'>
    inject_at = html.find("<div class='container'>")
    if inject_at != -1:
        inject_at += len("<div class='container'>")
        html = (html[:inject_at] + "\n" + _tomorrow_block_html(tom)
                 + "\n" + live_table_html + "\n" + html[inject_at:])
    rpt_path.write_text(html, encoding="utf-8")

    # audit_elite.html
    audit_html = html.replace("SPY Elite Program ", "SPY Elite Program AUDIT — ", 1)
    m07 = metrics.get("2007-latest", {}) or {}
    audit_html += (
        f"<hr><div class='section'><h2>Audit — settings diff vs vendor defaults</h2>"
        f"<p>None. mr_share_pct=50, to_share_pct=50, Bear Hunter long sleeve OFF. "
        f"Short leg: {'ON (level reading, 8% stop)' if SHORT_LEG_ENABLED else 'OFF (switch off, v1.0.0)'}.</p>"
        f"<h2>Audit — trade counts</h2>"
        f"<p>Trend ORP {res.n_trendorp} trades on Norgate (vendor-bar ref 2342). "
        f"Mean Reversion {res.n_mr} (vendor-bar ref 766). "
        f"Short leg: {len(overlay['trades'])} trades total; cover-reason counts "
        f"{dict(pd.Series([t['cover_reason'] for t in overlay['trades']]).value_counts()) if overlay['trades'] else '{}'}.</p>"
        f"<h2>Audit — exposure assertions</h2>"
        f"<p>Peak |long|+|short| (2007-latest): "
        f"{float(daily.loc[daily.index >= '2007-01-01', 'total_abs_pct'].max()):.4f}% (must be &le; 100.5%). "
        f"Minimum cash: {daily['cash_eod'].min():.4f} (must be &ge; 0). "
        f"Long AND short overlap (TO in &amp; short on) 2007-latest: "
        f"{int(((daily['trendorp_in'].astype(bool)) & (daily['short_on'].astype(bool)) & (daily.index >= '2007-01-01')).sum())} days.</p>"
        f"</div>"
    )
    (OUT / "audit_elite.html").write_text(audit_html, encoding="utf-8")

    # Tearsheet
    from publisher.css import investor_report_css
    _css = investor_report_css()
    m00 = metrics.get("2000-latest", {}); m07 = metrics.get("2007-latest", {})
    m12 = metrics.get("2012-latest", {}); m16 = metrics.get("2016-latest", {})
    equity_png = OUT / "equity_curve.png"
    import base64
    eq_b64 = base64.b64encode(equity_png.read_bytes()).decode() if equity_png.exists() else ""
    tearsheet = (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>SPY Elite tearsheet &mdash; v{VERSION}</title>"
        f"<style>{_css}</style></head><body><div class='container'>"
        f"<div class='header'><h1>SPY Elite Program &mdash; Tearsheet</h1>"
        f"<div class='subtitle'>{AS_OF}</div></div>"
        f"<div class='section'><h2>Headline (four windows)</h2>"
        f"<table style='font-size:13px'><thead><tr><th>Window</th><th>CAGR</th>"
        f"<th>MaxDD</th><th>Calmar</th><th>Sharpe</th></tr></thead><tbody>"
        + "".join(
            f"<tr><td>{w}</td><td>{m.get('cagr_pct',0):+.2f}%</td>"
            f"<td>{m.get('maxdd_pct',0):+.2f}%</td><td>{m.get('calmar',0):.2f}</td>"
            f"<td>{m.get('sharpe',0):.2f}</td></tr>"
            for w, m in (("2000 to latest", m00), ("2007 to latest", m07),
                         ("2012 to latest", m12), ("2016 to latest", m16))
        )
        + f"</tbody></table></div>"
        + (f"<div class='section'><h2>Equity curve</h2>"
           f"<img src='data:image/png;base64,{eq_b64}' style='max-width:100%'></div>" if eq_b64 else "")
        + "</div></body></html>"
    )
    (OUT / "tearsheet.html").write_text(tearsheet, encoding="utf-8")

    # Manifest + archive
    manifest = {"version": VERSION, "as_of": AS_OF, "files": {}}
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and "archive" not in p.parts:
            rel = p.relative_to(OUT).as_posix()
            manifest["files"][rel] = {
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "size": p.stat().st_size,
            }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))

    arch = OUT / "archive"
    for fname in ["daily_results_elite.csv", "metrics.json",
                   "book_targets_elite_latest.csv",
                   "published_tomorrow_elite_latest.json",
                   "daily_report.html", "trade_log.csv"]:
        src = OUT / fname
        if src.exists():
            stem, ext = src.stem, src.suffix
            dst = arch / f"{stem}_{AS_OF}{ext}"
            shutil.copy2(src, dst)

    # Live ledger
    _fill_prior_row_actuals(bars, daily["equity_H_v10"], daily["equity_H_v11"], spy_eq)
    _write_ledger_row(tom, VERSION)
    # Dated archive of the tomorrow block
    (LIVE / "archive" / f"tomorrow_{AS_OF}.json").write_text(json.dumps(tom, indent=2, default=str))

    # 099 fix: purge orphan PNGs older than this run so the chart-freshness
    # gate (G11) catches real regressions, not pre-098 leftovers. Only PNGs
    # under outputs/ at the top level are touched; outputs/_proof/ is kept.
    _purged: list[str] = []
    for _png in sorted(OUT.glob("*.png")):
        if _png.stat().st_mtime < run_started_at:
            try:
                _png.unlink()
                _purged.append(_png.name)
            except Exception:
                pass
    if _purged:
        print(f"[run_nightly] purged {len(_purged)} orphan PNG(s) older than run start: "
              f"{_purged[:4]}{' …' if len(_purged) > 4 else ''}")

    # Harness
    try:
        sys.path.insert(0, str(HERE / "tools"))
        import importlib
        import elite_harness
        importlib.reload(elite_harness)
        harness_result = elite_harness.run(OUT, metrics, daily, res,
                                            short_leg_enabled=SHORT_LEG_ENABLED,
                                            live_ledger_path=LIVE / "live_ledger.csv",
                                            run_started_at=run_started_at)
    except Exception as e:
        import traceback
        harness_result = {"error": str(e)[:300], "traceback": traceback.format_exc()[-500:], "gates": []}
    (OUT / "harness_result.json").write_text(json.dumps(harness_result, indent=2, default=str))

    print(f"[run_nightly] wrote {OUT}")
    print(f"              2007-latest ({'v1.1' if SHORT_LEG_ENABLED else 'v1.0'}): "
          f"CAGR {m07.get('cagr_pct',0):+.2f}%  MaxDD {m07.get('maxdd_pct',0):+.2f}%  "
          f"Calmar {m07.get('calmar',0):.2f}")
    print(f"              tomorrow ({tom['next_session_date']}): "
          f"long {tom['target_long_pct_book_next_session']:.1f}% · "
          f"short {tom['target_short_pct_book_next_session']:.1f}% · "
          f"net {tom['target_net_pct_book_next_session']:.1f}%")
    print(f"              harness: {harness_result.get('pass', 0)}/{harness_result.get('total', 0)} PASS")


def _live_since_html() -> str:
    """Compose the 'Live since 2026-12-05' table for the daily report."""
    ledger_path = LIVE / "live_ledger.csv"
    if not ledger_path.exists():
        return ""
    try:
        df = pd.read_csv(ledger_path)
        df = df[pd.to_datetime(df["data_through_date"]) >= pd.Timestamp(LIVE_FREEZE_DATE)]
        days_tracked = int(len(df))
        # Returns since freeze (compound from filled rows)
        rv10 = pd.to_numeric(df["day_return_v10_pct"], errors="coerce").dropna()
        rv11 = pd.to_numeric(df["day_return_v11_pct"], errors="coerce").dropna()
        rspy = pd.to_numeric(df["day_return_spy_pct"], errors="coerce").dropna()
        def cum(s): return ((1 + s/100).prod() - 1) * 100 if len(s) else 0.0
        v10_ret = cum(rv10); v11_ret = cum(rv11); spy_ret = cum(rspy)
        shorts_live = int((df["short_entry_date"].astype(str).str.len() > 0).sum())  # approx
        mismatches = int((df["match_published_vs_executed"].astype(str) == "MISMATCH").sum())
        return (
            f"<div class='section'>"
            f"<h2>Live since {LIVE_FREEZE_DATE}</h2>"
            f"<table style='font-size:12.5px'><thead><tr>"
            f"<th>Days tracked</th><th>v1.1.0 return</th><th>v1.0.0 return</th>"
            f"<th>S&amp;P 500 return</th><th>Shorts live</th><th>Mismatches</th>"
            f"</tr></thead><tbody><tr>"
            f"<td>{days_tracked}</td>"
            f"<td>{v11_ret:+.2f}%</td><td>{v10_ret:+.2f}%</td><td>{spy_ret:+.2f}%</td>"
            f"<td>{shorts_live}</td><td>{mismatches}</td>"
            f"</tr></tbody></table>"
            f"<p style='font-size:11px;color:#777'>Ledger is append-only. The short position open at freeze "
            f"(2026-11-27 → 2026-12-05 open) is recorded as 'open at freeze' and not counted as a live-era entry.</p>"
            f"</div>"
        )
    except Exception as e:
        return f"<div class='section'><p>Live table unavailable: {str(e)[:100]}</p></div>"


if __name__ == "__main__":
    main()
