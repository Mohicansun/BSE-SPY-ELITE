"""v8.18.4 index publisher: patch the engine's v8.17.6 investor template with
converted-book data.

Architecture:
  1. The engine runs for the production mode and writes outputs/daily_report.html
     in the v8.17.6 style (CSS, section layout, chart, etc.).
  2. run_nightly.py moves that file to outputs/audit_sector_<mode>.html so the
     engine's raw sector report is preserved as the operator-only audit page.
  3. THIS module takes outputs/audit_sector_<prod_mode>.html as a template
     and patches only the DATA regions with the converted book's numbers
     from outputs/daily_results_index_<prod_mode>.csv:
       - Performance Snapshot (Today / YTD / 3M / 6M / TTM / Since Inception)
       - Monthly Returns grid
       - Portfolio Holdings table (one net line per converted-book ticker)
       - Chart images (converted equity + drawdown, regenerated via matplotlib)
       - Footer version string
     The CSS block, section headings/ordering, header lines, balances panel,
     brand/logo header, and assertion-protected ids are left byte-identical.
  4. Writes exactly ONE outputs/daily_report.html and ONE outputs/daily_email.eml
     (for the production mode only). Deletes any per-mode duplicates.

Delete-list (removed by run_nightly after this module runs):
  daily_report_<mode>.html, daily_email_<mode>.eml, daily_email_<mode>.html,
  daily_email.html.

Gates (asserted by publisher_harness.py):
  S_report_template_identical  — CSS block + section headings/order match
                                  the engine's v8.17.6 template byte-for-byte
  S_single_report_and_email    — exactly 1 daily_report.html + 1 daily_email.eml
                                  in outputs/; no per-mode duplicates
  S_final_outputs_are_converted — daily_report.html footer = V8.18.4 and no
                                  sector ticker outside Reason-column prose
"""
from __future__ import annotations
import json, os, pathlib, re, sys
from datetime import datetime
from io import BytesIO
import numpy as np
import pandas as pd

# v8.18.13-r4b (2026-11-22): the publisher subprocess reuses engine.py's
# chart renderers (plot_monthly_returns etc.) which print with ✓ / −.
# Under a cp1252 shell those calls crash with UnicodeEncodeError and the
# publisher exits non-zero — which cascades into the harness gates
# S_charts_fresh / S_final_outputs_are_converted / S_single_report_and_email.
# Force UTF-8 here (publisher is invoked as a subprocess; the engine's own
# reconfigure only runs under its __main__, so it does not help when we
# import plot_* directly).
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass
try: sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass

ROOT = pathlib.Path(__file__).resolve().parent.parent  # V86/
OUTPUTS = ROOT / "outputs"
FOOTER_VERSION = "V8.19.1"
FOOTER_V8176 = re.compile(r"V8\.17\.6")

# Converted-book universe (one net line per ticker in holdings table)
CONVERTED_TICKERS = ["SPY", "QQQ", "XLE", "DBC", "GLD", "SLV", "GBTC"]


def _read_production_mode() -> str:
    """Resolve the production mode from locks/production_mode.json (or env override)."""
    import os
    env = os.environ.get("BSE_PRODUCTION_MODE")
    if env:
        return env.strip().lower()
    p = ROOT / "locks" / "production_mode.json"
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            return str(d.get("mode", "aggressive")).strip().lower()
        except Exception:
            pass
    return "aggressive"


def _load_converted_df(mode: str) -> pd.DataFrame:
    """Load the converted backtest-of-record series for the given mode."""
    p = OUTPUTS / f"daily_results_index_{mode}.csv"
    return pd.read_csv(p, parse_dates=["date"]).sort_values("date").reset_index(drop=True)


def _load_book_targets_index(mode: str) -> pd.DataFrame:
    p = OUTPUTS / f"book_targets_index_{mode}_latest.csv"
    if p.exists():
        return pd.read_csv(p)
    return pd.DataFrame()


def _load_sector_book_targets(mode: str) -> pd.DataFrame:
    """Engine's sector book (has every sleeve / short; the source of truth for
    the full held and target books, including MR SPY sleeve + BH QQQ sleeve +
    short rows that get netted into SPY/QQQ by the M2_Dcash routing)."""
    p = OUTPUTS / f"book_targets_{mode}_latest.csv"
    if p.exists():
        return pd.read_csv(p)
    return pd.DataFrame()


def _load_adapter_lock() -> dict:
    """Load the active M2_Dcash adapter lock for routing + ceiling."""
    for name in ("index_only_adapter_m2_dcash.json", "index_only_adapter_m2_dkeep.json"):
        p = ROOT / "locks" / name
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return {"routing": {}, "ceiling": {"aggressive_pct": 130.0, "moderate_pct": 100.0}}


def _net_book_from_sector(sector_rows: pd.DataFrame, kind: str, lock: dict) -> dict:
    """Apply M2_Dcash routing to a (held|target) slice of the sector book.
    Returns {ticker: net_weight_pct} for the converted universe
    [SPY, QQQ, XLE, DBC, GLD, SLV, GBTC, CASH].

    v8.18.4 fix (2026-11-19): Today/Tomorrow columns must show the FULL
    converted held book — core + MR SPY sleeve + BH QQQ sleeve + routed
    longs (SPY_class→SPY, QQQ_class→QQQ) + netted shorts
    (defensive_shorts_to_SPY, SPY_class/QQQ_class shorts to SPY/QQQ, on-ticker
    shorts for XLE/DBC/SLV/GLD/GBTC) + defensive longs → CASH + deftrend → CASH.
    """
    routing = lock.get("routing", {})
    QQQ_CLASS = set(routing.get("QQQ_class", []))
    SPY_CLASS = set(routing.get("SPY_class", []))
    DEF_CASH = set(routing.get("defensive_to_cash", []))
    DEF_SHORT_SPY = set(routing.get("defensive_shorts_to_SPY", []))
    NON_EQ = set(routing.get("non_equity_passthrough", []))
    net = {tk: 0.0 for tk in ("SPY", "QQQ", "XLE", "DBC", "GLD", "SLV", "GBTC", "CASH")}
    if sector_rows.empty:
        return net
    rows = sector_rows[sector_rows["kind"] == kind]
    for _, r in rows.iterrows():
        tk = str(r["ticker"]).upper()
        sleeve = str(r.get("sleeve", ""))
        w = float(r["weight_pct"])
        if sleeve == "deftrend":
            # Deftrend longs → CASH; counted implicitly in the CASH residual
            # (ceiling - Σ converted net) so we do not add to any bucket here.
            continue
        if sleeve == "mr_overlay":
            net["SPY"] += w
            continue
        if sleeve == "bh":
            net["QQQ"] += w
            continue
        if sleeve == "long":
            if tk == "SPY" or tk in SPY_CLASS:   net["SPY"] += w
            elif tk == "QQQ" or tk in QQQ_CLASS: net["QQQ"] += w
            elif tk in DEF_CASH:                 pass  # defensive long → cash (residual)
            elif tk in NON_EQ:                   net[tk] = net.get(tk, 0.0) + w
            continue
        if sleeve.startswith("short"):
            if tk == "SPY" or tk in SPY_CLASS:   net["SPY"] += w
            elif tk == "QQQ" or tk in QQQ_CLASS: net["QQQ"] += w
            elif tk in DEF_SHORT_SPY:            net["SPY"] += w
            elif tk in NON_EQ:                   net[tk] = net.get(tk, 0.0) + w
            continue
    # CASH residual = ceiling - Σ(converted) ; keep cash from deftrend+defensive longs explicit
    return net


# ─── Converted-book stats (Performance Snapshot) ───
def _period_return(df: pd.DataFrame, start=None, end=None, col: str = "net_equity") -> float:
    r = df[col].pct_change().fillna(0.0)
    mask = pd.Series(True, index=df.index)
    if start is not None:
        mask &= df["date"] >= pd.Timestamp(start)
    if end is not None:
        mask &= df["date"] <= pd.Timestamp(end)
    return float((1.0 + r[mask]).prod() - 1.0)


def _max_drawdown(df: pd.DataFrame) -> float:
    ne = df["net_equity"].values
    dd = ne / np.maximum.accumulate(ne) - 1
    return float(dd.min())


def _compute_snapshot(df: pd.DataFrame) -> dict:
    """Portfolio / S&P 500 TR / Alpha for every period."""
    last = df["date"].iloc[-1]
    inception = df["date"].iloc[0]
    periods = {
        "Today":      (None, None),
        "YTD":        (pd.Timestamp(f"{last.year}-01-01"), last),
        "3-Month":    (last - pd.DateOffset(months=3), last),
        "6-Month":    (last - pd.DateOffset(months=6), last),
        "TTM":        (last - pd.DateOffset(years=1),  last),
        "Since Inception": (inception, last),
    }
    out = {}
    # Today
    # v8.18.7 hotfix (2026-11-19): Today row is CLOSE-TO-CLOSE (standing rule;
    # v8.17.6 did c2c). Prior versions wired open-to-open returns here — on
    # 2026-11-19 that showed SPY Today +0.56% (o2o) when the market c2c was
    # −1.96%. Portfolio c2c + SPY c2c now come from the adapter's two-leg
    # columns (daily_results_index_<mode>.csv `c2c_return` and
    # `spy_return_close`). Longer periods stay o2o — backtest convention.
    if "c2c_return" in df.columns:
        r_today_port = float(df["c2c_return"].iloc[-1])
    else:
        r_today_port = df["net_equity"].iloc[-1] / df["net_equity"].iloc[-2] - 1 if len(df) > 1 else 0.0
    if "spy_return_close" in df.columns:
        r_today_spy = float(df["spy_return_close"].iloc[-1])
    else:
        r_today_spy = float(df["r_SPY"].iloc[-1]) if "r_SPY" in df.columns else 0.0
    out["Today"] = (r_today_port * 100, r_today_spy * 100, (r_today_port - r_today_spy) * 100)
    for label, (s, e) in periods.items():
        if label == "Today":
            continue
        port = _period_return(df, start=s, end=e) * 100
        if "r_SPY" in df.columns:
            r_spy = df["r_SPY"].fillna(0.0)
            mask = pd.Series(True, index=df.index)
            if s is not None: mask &= df["date"] >= pd.Timestamp(s)
            if e is not None: mask &= df["date"] <= pd.Timestamp(e)
            spy = (float((1.0 + r_spy[mask]).prod()) - 1.0) * 100
        else:
            spy = 0.0
        out[label] = (port, spy, port - spy)
    return out


def _compute_monthly_grid(df: pd.DataFrame) -> dict:
    """{year: {1..12: month_ret_%, 'YTD': annual_ret_%}}."""
    df = df.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    r = df["net_equity"].pct_change().fillna(0.0)
    out = {}
    for (y, m), group in df.groupby(["year", "month"]):
        mr = (1.0 + r.loc[group.index]).prod() - 1
        out.setdefault(int(y), {})[int(m)] = float(mr * 100)
    for y in out:
        yr = (1.0 + r[df["year"] == y]).prod() - 1
        out[y]["YTD"] = float(yr * 100)
    return out


def _compute_spy_monthly_grid(df: pd.DataFrame) -> dict:
    """{year: {1..12: spy_month_ret_%}} from r_SPY column."""
    if "r_SPY" not in df.columns:
        return {}
    d = df.copy()
    d["year"] = d["date"].dt.year
    d["month"] = d["date"].dt.month
    r = d["r_SPY"].fillna(0.0)
    out = {}
    for (y, m), group in d.groupby(["year", "month"]):
        mr = (1.0 + r.loc[group.index]).prod() - 1
        out.setdefault(int(y), {})[int(m)] = float(mr * 100)
    return out


def _compute_net_today_and_tomorrow(df: pd.DataFrame, bt_idx: pd.DataFrame,
                                     sector_book: pd.DataFrame,
                                     lock: dict, mode: str) -> tuple[dict, dict]:
    """v8.18.4 fix (2026-11-19): Full converted held book for both columns.

    Today = sector-book `held` rows → M2_Dcash routing → net per converted ticker
    Tomorrow = sector-book `target` rows → M2_Dcash routing → net per converted ticker

    Ex. tonight (aggressive, 2026-11-18):
      SPY  = core 7.22 + MR 35.00 + (XLF/XLU/XLV/RSP shorts -1.875×4) = +34.72
      XLE  = long 13.17 + XLE short -0.9375 = +12.23
      DBC  = long 5.015 + DBC short -1.875 = +3.14
      SLV  = SLV short -1.875 = -1.875
      QQQ  = XLC short -1.875 (QQQ_class) = -1.875
    CASH = ceiling - Σ(longs_converted) + defensives_to_cash + deftrend_to_cash.
    """
    # v8.19.1-rc3 (065 Step 3): Today reads the newest row of
    # daily_results_index_<mode>.csv (the adapter's converted held book —
    # correct after the Source 2 fix in adapter/index_only_adapter.py). The
    # rc2 raw-weight _net_book_from_sector(held) path is retired because it
    # routed SPY-class / QQQ-class differently from the converted book and
    # was the measurable gap this release closes.
    #
    # Tomorrow unchanged from rc2: reads book_targets_index_<mode>_latest.csv
    # (the adapter's next-open converted book). Hard error if missing — the
    # report's "the report equals the converted book" law breaks under any
    # silent fallback.
    import csv as _csv_c
    conv_tks = ("SPY", "QQQ", "XLE", "DBC", "GLD", "SLV", "GBTC")
    # Today — newest row's net_held_pct_<TK>, cash = 100 - Σ net.
    today = {tk: 0.0 for tk in conv_tks}
    if len(df) == 0:
        raise RuntimeError(
            f"[v8.19.1-rc3 Step 3] daily_results_index is empty — cannot "
            f"compute Today. Re-run adapter/index_only_adapter.py --mode {mode} "
            f"before publishing.")
    _last = df.iloc[-1]
    for tk in conv_tks:
        col = f"net_held_pct_{tk}"
        if col in _last.index:
            try:
                today[tk] = float(_last[col])
            except Exception:
                today[tk] = 0.0
    today["CASH"] = 100.0 - sum(today.values())
    # Tomorrow — hard-require the converted book file
    tomorrow = {tk: 0.0 for tk in conv_tks}
    tomorrow["CASH"] = 0.0
    bt_file = OUTPUTS / f"book_targets_index_{mode}_latest.csv"
    if not bt_file.exists():
        raise RuntimeError(
            f"[v8.19.1-rc3 Step 3] required converted-book file missing: "
            f"{bt_file}. The report cannot be published without this file. "
            f"Re-run `python adapter/index_only_adapter.py --mode {mode}` "
            f"before publishing.")
    try:
        with open(bt_file, encoding="utf-8") as _f:
            for r in _csv_c.DictReader(_f):
                if str(r.get("kind", "")).lower() != "target":
                    continue
                tk = str(r.get("ticker", "")).upper()
                try:
                    w = float(r.get("weight_pct", "0") or 0.0)
                except Exception:
                    w = 0.0
                # v8.19.1-rc6 (069): position rows only. The CSV CASH row is
                # "100 - long side" (other programs rely on that); the
                # report's standing rule (v8.18.4) is cash = 100 - NET.
                # Tomorrow CASH is recomputed below using the same formula
                # Today already uses, so Portfolio Total reads 100% in both
                # columns regardless of short-side convention.
                if tk == "CASH":
                    continue
                if tk in tomorrow:
                    tomorrow[tk] = tomorrow.get(tk, 0.0) + w
                else:
                    tomorrow[tk] = w
    except Exception as _err:
        raise RuntimeError(
            f"[v8.19.1-rc6 069] failed to read {bt_file.name}: {_err!r}. "
            f"The report cannot be published without a readable converted-book "
            f"file. Diagnose the adapter write path before retrying.") from _err
    # v8.19.1-rc6 (069): Tomorrow CASH = 100 - NET exposure (same formula
    # Today uses two blocks above). Portfolio Total = position sum + CASH
    # = NET + (100 - NET) = 100% in both columns.
    tomorrow["CASH"] = 100.0 - sum(tomorrow.values())
    return today, tomorrow


# ─── v8.18.9 round 5b: layer-level M2_Dcash conversion ───────────────
def _compute_mapped_layer_pnl(eng: pd.DataFrame, conv_sorted: pd.DataFrame,
                              mode: str) -> dict[str, np.ndarray]:
    """Decompose the converted book's net daily return into layer P&Ls per
    operator's "LAYER-LEVEL conversion" directive (2026-11-20):

      layer_trend_pnl    = Σ_conv_TK conv.contrib_<TK>  (adapter's already-
                            beta-mapped trend contributions for the 7 traded
                            instruments; routes engine SPY_class → SPY,
                            QQQ_class → QQQ, defensive longs → cash, non-eq
                            passthrough)  +  cash_yield_pnl  −  fee_frac
      layer_deftrend_pnl = 0 under M2_Dcash (defensive_pnl excluded;
                            deftrend_xlp/u/v dropped; deftrend_xlf merged into
                            trend-core SPY on the long side via adapter's
                            spy_core_target += wt_deftrend_xlf)
      layer_mr_pnl       = engine's mr_sig_pnl  (preserved per lock — per-
                            ticker MR mapping is unreliable: engine stores
                            mr_wt_<TK> but mr_wt_dia / mr_wt_ijh have no
                            matching r_<TK>, and recon ≠ engine mr_sig_pnl
                            by several pp)  +  mr_leg_return  −  mr_borrow_cost
      layer_bh_pnl       = engine's bh_sig_pnl  (preserved per lock — BH
                            lives on QQQ only, routing is identity)
      layer_short_pnl    = engine's short_pnl  (preserved per lock — per-
                            ticker short mapping is unreliable: the
                            `_harness_sleeve_<mode>.npz` records aggregate
                            short_arr + n_active_t rather than the true
                            per-ticker weights, so per_tk is an equal-split
                            approximation whose P&L reconstruction diverges
                            2–3× from engine's own short_pnl)
                            +  book_borrow_line_pnl
      netting_residual   = converted_net_return − Σ layers  (captures the
                            scale_6_5 adjustment and any sector-vs-converted
                            trend-mapping micro-diff — "netting cost saving"
                            per operator; for the preserved sleeves it is 0
                            by construction)

    Returns dict of per-bar FRACTION arrays aligned to `conv_sorted.date`.
    Decisions stated (per operator "state which"): cash yield and flat fee
    live in TREND CORE; MR carries mr_leg_return and mr_borrow_cost; SHORT
    carries book_borrow_line_pnl.
    """
    conv = conv_sorted.sort_values("date").reset_index(drop=True)
    eng_by_date = eng.set_index(pd.DatetimeIndex(eng["date"])).sort_index()
    idx = pd.DatetimeIndex(conv["date"].values)
    n = len(idx)

    def _col(name: str) -> np.ndarray:
        if name in eng_by_date.columns:
            return eng_by_date[name].reindex(idx).astype(float).fillna(0.0).values
        return np.zeros(n)

    def _conv_col(name: str) -> np.ndarray:
        if name in conv.columns:
            return conv[name].astype(float).values
        return np.zeros(n)

    CONV = ["SPY", "QQQ", "XLE", "DBC", "GLD", "SLV", "GBTC"]

    # Layer trend = Σ adapter-mapped per-TK contribs (beta-scaled SPY/QQQ +
    # on-ticker non-equity). Defensive longs are NOT in this sum (adapter
    # drops contrib_def under Dcash) — so the trend layer HONORS the Dcash
    # routing. Note: engine's audit annual_by_layer.csv subtracts sleeves
    # from total to get "trend core"; the CONVERTED trend layer is lower
    # because defensives are released to cash (captured in cash_yield_pnl).
    trend = np.zeros(n)
    for tk in CONV:
        trend += _conv_col(f"contrib_{tk}")
    cash_yield = _col("cash_yield_pnl")
    ne_eng = _col("net_equity")
    fee_dollars = _col("fee_dollars")
    fee_frac = np.zeros(n)
    nz = ne_eng > 0
    fee_frac[nz] = fee_dollars[nz] / ne_eng[nz]
    pnl_trend = trend + cash_yield - fee_frac

    # Deftrend under Dcash: 0 (XLF → SPY merged into trend; XLP/U/V dropped).
    pnl_deftrend = np.zeros(n)

    # MR preserved per lock + mr_leg − mr_borrow
    pnl_mr = _col("mr_sig_pnl") + _col("mr_leg_return") - _col("mr_borrow_cost")

    # BH preserved per lock (identity-mapped: QQQ → QQQ)
    pnl_bh = _col("bh_sig_pnl")

    # Short preserved per lock + book_borrow_line
    pnl_short = _col("short_pnl") + _col("book_borrow_line_pnl")

    # Converted gross_return = net daily return of daily_results_index
    conv_net_eq = conv["net_equity"].astype(float).values
    conv_net_ret = np.zeros(n)
    conv_net_ret[1:] = conv_net_eq[1:] / conv_net_eq[:-1] - 1.0

    residual = conv_net_ret - (pnl_trend + pnl_deftrend + pnl_mr + pnl_bh + pnl_short)

    return {
        "layer_trend_pnl":      pnl_trend,
        "layer_deftrend_pnl":   pnl_deftrend,
        "layer_mr_pnl":         pnl_mr,
        "layer_bh_pnl":         pnl_bh,
        "layer_short_pnl":      pnl_short,
        "netting_residual":     residual,
        "converted_net_return": conv_net_ret,
    }


# ─── Chart rendering via engine functions (v8.18.4 fix 2026-11-19) ───
def _reshape_for_engine_charts(converted_df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Build an engine-shaped DataFrame from the converted book so engine chart
    functions (plot_monthly_returns, plot_results, plot_yearly_equity_curves,
    plot_trailing_equity_curves, plot_crisis_zoom_charts, plot_allocation_breakdown)
    can be called verbatim — no new matplotlib code in the publisher.

    Base: outputs/audit/<mode>/daily_results.csv (the engine's native results
    with MR/BH sleeve columns + per-ticker weights + spy_equity). Overlay: the
    converted CSV's net_equity / gross_equity series so the equity curves,
    drawdowns, monthly grid, and annual bars reflect the CONVERTED book while
    MR/BH markers + sleeve exposure stay engine-truth.
    """
    audit_dr = ROOT / "outputs" / "audit" / mode / "daily_results.csv"
    if not audit_dr.exists():
        # Fallback: engine daily_results.csv may still be current for this mode
        audit_dr = OUTPUTS / "daily_results.csv"
    try:
        eng = pd.read_csv(audit_dr, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    except Exception:
        return converted_df.set_index("date") if "date" in converted_df.columns else converted_df
    # Align the two on the common date range
    conv = converted_df.copy()
    if "date" in conv.columns:
        conv["date"] = pd.to_datetime(conv["date"])
    # v8.18.9 round 2 (2026-11-20): Overlay converted net_equity/gross_equity
    # and NET daily returns (= net_equity.pct_change) into the `gross_return`
    # column so that charts_v88.compute_annual_by_layer reads NET daily returns
    # for the per-year compounded total. Bar height = compound of converted
    # NET daily returns (matches daily_report Performance Snapshot YTD cells
    # like 2026 +24.07 %, 2025 +48.76 %, 2022 +26.48 %).
    #
    # Sleeve P&L columns (mr_sig_pnl, bh_sig_pnl, short_pnl) stay engine-truth
    # — those are the sleeves' own daily P&L on a gross basis and don't vary
    # with the Dcash routing. The residual `core = total − mr − bh − short`
    # = converted trend P&L + cash yield + daily flat_aum fee (the fee gets
    # absorbed into the core slice; cash yield lives there too).
    conv_sorted = conv.sort_values("date").reset_index(drop=True)
    net_eq = conv_sorted["net_equity"].astype(float)
    net_ret = net_eq.pct_change().fillna(0.0)
    net_ret_map  = dict(zip(conv_sorted["date"], net_ret.values))
    net_eq_map   = dict(zip(conv_sorted["date"], net_eq.values))
    gross_eq_map = dict(zip(conv_sorted["date"], conv_sorted["gross_equity"].astype(float).values))
    if "net_equity"   in eng.columns: eng["net_equity"]   = eng["date"].map(net_eq_map).fillna(eng["net_equity"])
    if "gross_equity" in eng.columns: eng["gross_equity"] = eng["date"].map(gross_eq_map).fillna(eng["gross_equity"])
    # Overwrite gross_return with NET daily returns (compound → converted net)
    if "gross_return" in eng.columns:
        eng["gross_return"] = eng["date"].map(net_ret_map).fillna(0.0)
    else:
        eng["gross_return"] = eng["date"].map(net_ret_map).fillna(0.0)
    # v8.18.9 round 3 addendum (2026-11-20): overlay the exposure-pane series
    # so every year_YYYY / trailing_* / crisis_* / equity_curve shows the
    # CONVERTED traded book's Long / Short / Net — not the engine's sector
    # long gross + sleeve short.
    #
    #   raw_exposure_pct        = Σ max(0, net_held_pct_<TK>) per bar
    #   short_sig_notional_pct  = Σ |min(0, net_held_pct_<TK>)| per bar
    #   net_exp = raw_exp − short_sig_notional_pct   (charts_v88 L189)
    #
    # Where net_held_pct_<TK> is the converted NET held per ticker (longs +
    # MR SPY + BH QQQ + routed/netted shorts), already computed and stored
    # by the adapter in v8.18.8 via `_compute_c2c_two_leg`.
    _conv_tks = ("SPY", "QQQ", "XLE", "DBC", "GLD", "SLV", "GBTC")
    _net_cols = [f"net_held_pct_{tk}" for tk in _conv_tks if f"net_held_pct_{tk}" in conv_sorted.columns]
    if _net_cols:
        _net_mat = conv_sorted[_net_cols].astype(float).values   # (N, K) percent, signed
        _long_gross  = np.where(_net_mat > 0, _net_mat, 0.0).sum(axis=1)
        _short_gross = np.where(_net_mat < 0, -_net_mat, 0.0).sum(axis=1)
        _long_map  = dict(zip(conv_sorted["date"], _long_gross))
        _short_map = dict(zip(conv_sorted["date"], _short_gross))
        eng["raw_exposure_pct"]       = eng["date"].map(_long_map).fillna(0.0)
        eng["short_sig_notional_pct"] = eng["date"].map(_short_map).fillna(0.0)
        # Also expose the running net for any downstream consumer
        eng["exposure_pct"] = eng["raw_exposure_pct"] - eng["short_sig_notional_pct"]
        # v8.18.9 round 5 (2026-11-20): carry the per-ticker NET held into the
        # reshape frame so the alloc chart's band-defs builder can read it.
        # The audit frame has no `net_held_pct_<TK>` columns — they're adapter
        # artifacts in daily_results_index_<mode>.csv only.
        for _tk in _conv_tks:
            _col = f"net_held_pct_{_tk}"
            if _col in conv_sorted.columns:
                _map = dict(zip(conv_sorted["date"], conv_sorted[_col].astype(float).values))
                eng[_col] = eng["date"].map(_map).fillna(0.0)
        # v8.18.9 round 5b (2026-11-20, operator correction): LAYER-LEVEL
        # conversion. Each layer's engine weights are mapped through the
        # M2_Dcash routing to converted instruments and that layer's P&L is
        # Σ mapped_layer_weight(t−1→t) × converted_instrument o2o return +
        # the layer's own borrow/costs. The round-5a overlay (Σ prev_net_held
        # × r over net-short tickers) is REPLACED — it lumped trend core +
        # MR into the "short" bucket whenever a net line went negative.
        #
        # Decision: cash yield and the flat fee live in TREND CORE (stated).
        # MR carries mr_leg_return and mr_borrow_cost. Short sleeve carries
        # book_borrow_line_pnl. Deftrend goes to 0 (defensives → cash in
        # M2_Dcash; XLF → SPY trend). Netting cost savings / sector-vs-
        # mapped sleeve-P&L differences → `netting_residual`.
        #
        # Proof invariant: Σ layer_pnl + netting_residual == converted
        # gross_return (= net daily return of daily_results_index) to 1e-9
        # on every bar.
        _layers = _compute_mapped_layer_pnl(eng, conv_sorted, mode)
        for _k in ("layer_trend_pnl", "layer_deftrend_pnl", "layer_mr_pnl",
                   "layer_bh_pnl", "layer_short_pnl", "netting_residual"):
            eng[_k] = eng["date"].map(dict(zip(conv_sorted["date"], _layers[_k]))).fillna(0.0)
        # Overlay the sleeve-P&L series that charts_v88 reads for stats box +
        # "w/o short" line + annual_by_layer decomposition (sector values
        # get replaced by mapped-layer values).
        eng["short_pnl"]   = eng["layer_short_pnl"]
        eng["mr_sig_pnl"]  = eng["layer_mr_pnl"]
        eng["bh_sig_pnl"]  = eng["layer_bh_pnl"]
        if "deftrend_pnl" in eng.columns:
            eng["deftrend_pnl"] = eng["layer_deftrend_pnl"]
    # Set date index (engine chart fns expect DatetimeIndex)
    return eng.set_index(pd.DatetimeIndex(eng["date"]))


def _render_engine_charts(converted_df: pd.DataFrame, mode: str) -> dict[str, bool]:
    """v8.18.9 hotfix (2026-11-19): route family charts through
    `charts_v88.render_*` — the SAME template path the engine uses for its
    own `outputs/audit/<mode>/*.png`. Replaces the earlier v8.18.4-8 path
    that called the legacy `plot_yearly_equity_curves / plot_trailing_
    equity_curves / plot_results / plot_crisis_zoom_charts / plot_
    allocation_breakdown / plot_monthly_returns` replicas in engine.py
    — those replicas drop the short-sleeve attribution, the "w/o short
    strategy" line, the Long gross / Short Trading Strategy / Net exposure
    pane, and the stacked-by-strategy annual bars that charts_v88 produces.

    Wires:
      year_YYYY.png             ← charts_v88.render_year_charts
      trailing_1/3year_equity   ← charts_v88.render_trailing_charts
      crisis_covid_2020 / 2022_bear / tariff_2025 ← charts_v88.render_crisis_charts
      equity_curve + drawdown   ← charts_v88.render_full_sample_chart
      annual_returns stacked    ← charts_v88.render_stacked_annual_returns
      monthly_returns heatmap   ← engine.plot_monthly_returns (not in
                                  charts_v88; kept as the legacy helper
                                  since there's no charts_v88 twin to
                                  mirror and it already matches the
                                  audit twin byte-for-byte).
      allocation_breakdown      ← engine.plot_allocation_breakdown (no
                                  charts_v88 twin; already matches audit).

    Data path: uses the engine's own audit/<mode>/daily_results.csv as
    the frame (preserves every sleeve column — short per-name, MR, BH,
    deftrend, cash yield, bonds), with the converted book's `net_equity`
    / `gross_equity` overlaid so the equity + drawdown + stats panels
    reflect the CONVERTED book while the exposure pane and the stacked
    attribution stay engine-truth (which is the operator's intent —
    "engine-truth sleeve layers, converted-book P&L").

    Chart titles come from charts_v88's TITLE_MAP, which the engine
    stamps with the current VERSION — so titles read "V8.18.x", not
    "V8.17.6".
    """
    results: dict[str, bool] = {}
    import sys as _sys
    _sys.path.insert(0, str(ROOT))
    try:
        import engine as _eng
        import charts_v88 as _cv88
        from config import Config as _Cfg
    except Exception as e:
        raise SystemExit(
            f"[index_publisher v8.18.9] FATAL: cannot import engine/charts_v88 "
            f"for chart rendering ({e!r}). Publisher cannot proceed."
        )
    frame = _reshape_for_engine_charts(converted_df, mode)
    if frame.empty:
        return results
    # v8.18.9 round 2 (2026-11-20): load short_sleeve_config from the
    # production lock (optimization/locks/phase_panic_layers_<mode>.json)
    # so the chart footer reads the engine's actual values
    # (floor=15% ro=75% trigger=regime net_floor=-0.50 clamp=A ceiling=130%)
    # — matches audit footer byte-for-byte. Prior synth default
    # (floor=40% trigger=deep net_floor=+70) was WRONG.
    cfg = _Cfg()
    setattr(cfg, "_active_mode", mode)
    try:
        from short_sleeve import build_short_sleeve_config_from_lock as _bssc
        import os as _os
        _lock_path = _os.path.join(str(ROOT), "optimization", "locks",
                                   f"phase_panic_layers_{mode}.json")
        if _os.path.exists(_lock_path):
            _ss_cfg = _bssc(_lock_path, ceiling_from_mr_overlay=130.0 if mode == "aggressive" else 100.0)
            if _ss_cfg is not None:
                cfg.short_sleeve_config = _ss_cfg
                print(f"[index_publisher v8.18.9] short_sleeve_config loaded from lock: "
                      f"floor={_ss_cfg.floor_pct:.0f}% ro={_ss_cfg.ro_pct:.0f}% "
                      f"trigger={_ss_cfg.trigger} net_floor={_ss_cfg.net_floor:+.2f} "
                      f"ceiling={_ss_cfg.ceiling_pct:.0f}%")
    except Exception as _lock_err:
        print(f"[index_publisher v8.18.9] WARN: short_sleeve lock unreadable ({_lock_err!r}) — "
              f"charts will skip (footer would be wrong otherwise)")
    if getattr(cfg, "short_sleeve_config", None) is None:
        raise SystemExit(
            f"[index_publisher v8.18.9] FATAL: cannot load short_sleeve_config "
            f"from locks/phase_panic_layers_{mode}.json. Charts need this for "
            f"the footer to match the audit page. Check the lock file exists."
        )
    # v8.18.9 round 2 (2026-11-20): override charts_v88._ENGINE_VERSION_CACHE
    # so chart titles read the RELEASE version (V8.18.9), not engine.VERSION
    # (still "8.17.6" — engine math unchanged since v8.17.6). Chart titles
    # in a release-tagged nightly should match the family-facing footer.
    _release_version = FOOTER_VERSION.lstrip("V")  # "V8.18.9" → "8.18.9"
    _cv88._ENGINE_VERSION_CACHE = _release_version
    print(f"[index_publisher v8.18.9] chart title version override: V{_release_version}")
    # Charts need a date column (not just index). charts_v88 handles both.
    frame_with_date = frame.reset_index() if frame.index.name != "date" else frame
    # out_fn callable for charts_v88
    def _out_fn(fname: str) -> str:
        return str(OUTPUTS / fname)
    chart_results = {}
    # charts_v88 render functions
    try:
        n = _cv88.render_full_sample_chart(frame_with_date, cfg, _out_fn)
        chart_results["render_full_sample_chart"] = bool(n)
        print(f"[index_publisher v8.18.9] charts_v88.render_full_sample_chart: {n}")
    except Exception as e:
        raise SystemExit(f"[index_publisher v8.18.9] FATAL: charts_v88.render_full_sample_chart raised {e!r}")
    try:
        n = _cv88.render_stacked_annual_returns(frame_with_date, cfg, _out_fn)
        chart_results["render_stacked_annual_returns"] = bool(n)
        print(f"[index_publisher v8.18.9] charts_v88.render_stacked_annual_returns: {n}")
    except Exception as e:
        raise SystemExit(f"[index_publisher v8.18.9] FATAL: charts_v88.render_stacked_annual_returns raised {e!r}")
    try:
        n = _cv88.render_year_charts(frame_with_date, cfg, _out_fn)
        chart_results["render_year_charts"] = bool(n)
        print(f"[index_publisher v8.18.9] charts_v88.render_year_charts: {n}")
    except Exception as e:
        raise SystemExit(f"[index_publisher v8.18.9] FATAL: charts_v88.render_year_charts raised {e!r}")
    try:
        n = _cv88.render_trailing_charts(frame_with_date, cfg, _out_fn)
        chart_results["render_trailing_charts"] = bool(n)
        print(f"[index_publisher v8.18.9] charts_v88.render_trailing_charts: {n}")
    except Exception as e:
        raise SystemExit(f"[index_publisher v8.18.9] FATAL: charts_v88.render_trailing_charts raised {e!r}")
    try:
        n = _cv88.render_crisis_charts(frame_with_date, cfg, _out_fn)
        chart_results["render_crisis_charts"] = bool(n)
        print(f"[index_publisher v8.18.9] charts_v88.render_crisis_charts: {n}")
    except Exception as e:
        raise SystemExit(f"[index_publisher v8.18.9] FATAL: charts_v88.render_crisis_charts raised {e!r}")

    # Monthly heatmap + allocation breakdown: no charts_v88 twin. Keep the
    # engine.plot_* legacy path for these two so the operator still gets
    # them. Monthly heatmap already matches the audit twin. Monkey-patch
    # engine.out() so the write lands in outputs/, not SCRIPT_DIR.
    #
    # v8.18.9 round 4 (2026-11-20): allocation chart gets a CONVERTED-
    # instrument band_defs_override with 7 per-ticker bands (SPY / QQQ /
    # XLE / DBC / GLD / SLV / GBTC). Also need a reshaped frame where
    # wt_<TK> for the 7 tickers is the POSITIVE portion of net_held_pct_<TK>
    # (so the stacked longs don't include netted shorts), ALL OTHER wt_*
    # columns are zeroed (no sector tickers above zero), mr_sig_wt_spy /
    # bh_sig_wt_qqq zeroed (baked into net_held), and
    # short_sig_notional_pct = Σ |negative net_held| (only residual
    # post-netting shorts: QQQ / SLV / etc.).
    # v8.18.9 round 5 (2026-11-20): monkey-patch engine.VERSION so monthly +
    # allocation + tearsheet chart titles read the release version (V8.18.9),
    # not engine.VERSION (still "8.17.6"). Restored in the finally block.
    _orig_out = _eng.out
    _orig_version = _eng.VERSION
    _eng.out = lambda fname: str(OUTPUTS / fname)
    _eng.VERSION = _release_version
    try:
        for fn_name in ("plot_monthly_returns",):
            fn = getattr(_eng, fn_name, None)
            if fn is None:
                raise SystemExit(f"[index_publisher v8.18.9] FATAL: engine is missing {fn_name}.")
            try:
                fn(frame_with_date, cfg)
                chart_results[fn_name] = True
                print(f"[index_publisher v8.18.9] engine.{fn_name}: ok")
            except Exception as e:
                raise SystemExit(f"[index_publisher v8.18.9] FATAL: engine.{fn_name} raised {e!r}")
        # Build an allocation-only reshape: wt_* for 7 converted tickers,
        # positive portion of net_held; all other wt_* = 0; MR/BH baked in;
        # short = Σ |negative net_held|.
        import numpy as _np
        _conv_tks = ("SPY", "QQQ", "XLE", "DBC", "GLD", "SLV", "GBTC")
        alloc_frame = frame_with_date.copy()
        # Zero every engine long weight + MR/BH overlay + legacy mr_wt_* cols
        # (so has_mr/has_mr_sig/has_bh_sig all become False; the hatched MR/BH
        # overlays don't render; the entire stacked-long comes from our 7
        # converted wt_<TK> bands).
        for col in list(alloc_frame.columns):
            if (col.startswith("wt_") and not col.startswith(("wt_mr", "wt_bh", "wt_short"))) \
               or col.startswith("deftrend_wt_") or col == "ijr_sleeve_wt_ijr" \
               or col in ("mr_sig_wt_spy", "bh_sig_wt_qqq") \
               or col.startswith("mr_wt_"):
                alloc_frame[col] = 0.0
        # Positive portion of converted net held per ticker
        for tk in _conv_tks:
            src = f"net_held_pct_{tk}"
            dst = f"wt_{tk.lower()}"
            if src in alloc_frame.columns:
                v = alloc_frame[src].astype(float).values
                alloc_frame[dst] = _np.where(v > 0, v, 0.0)
            else:
                alloc_frame[dst] = 0.0
        # Short notional = Σ |negative net_held| per bar
        _short_sum = _np.zeros(len(alloc_frame))
        for tk in _conv_tks:
            src = f"net_held_pct_{tk}"
            if src in alloc_frame.columns:
                v = alloc_frame[src].astype(float).values
                _short_sum += _np.where(v < 0, -v, 0.0)
        alloc_frame["short_sig_notional_pct"] = _short_sum
        # Per-instrument band defs for the converted universe. Colours mirror
        # the engine palette (SPY blue retained; others picked from the
        # LAYER_PALETTE / HOLDING_CATEGORY palette style — no new hex codes).
        converted_band_defs = [
            ("SPY",  ["wt_spy"],  "#1f77b4"),   # engine default SPY blue
            ("QQQ",  ["wt_qqq"],  "#8e44ad"),   # purple (was tech complex)
            ("XLE",  ["wt_xle"],  "#B45309"),   # commodities amber (engine palette)
            ("DBC",  ["wt_dbc"],  "#cb6e17"),   # amber secondary
            ("GLD",  ["wt_gld"],  "#d4af37"),   # gold
            ("SLV",  ["wt_slv"],  "#95a5a6"),   # silver grey
            ("GBTC", ["wt_gbtc"], "#f7931a"),   # bitcoin orange (standard)
        ]
        _short_label = "Short — netted (QQQ / SLV / DBC / etc.)"
        try:
            _eng.plot_allocation_breakdown(alloc_frame, cfg,
                                             band_defs_override=converted_band_defs,
                                             short_label_override=_short_label)
            chart_results["plot_allocation_breakdown"] = True
            print(f"[index_publisher v8.18.9] engine.plot_allocation_breakdown "
                  f"(converted per-instrument): ok")
        except Exception as e:
            raise SystemExit(f"[index_publisher v8.18.9] FATAL: converted allocation raised {e!r}")
        # v8.18.9 round 4: converted tearsheet at top level. engine.generate_tearsheet
        # reads `net_equity.pct_change()` and `spy_return` — my reshape overlays
        # net_equity with converted; spy_return stays engine-truth (same market
        # benchmark either book). Monkey-patch engine.VERSION to FOOTER_VERSION
        # so the tearsheet title reads V8.18.9, not V8.17.6.
        # engine.VERSION is already monkey-patched by the outer try/finally.
        try:
            _eng.generate_tearsheet(frame_with_date)
            chart_results["generate_tearsheet"] = True
            print(f"[index_publisher v8.18.9] engine.generate_tearsheet (converted, V{_release_version}): ok")
        except Exception as e:
            print(f"[index_publisher v8.18.9] WARN: converted tearsheet raised {e!r} — "
                  f"top-level tearsheet.html may be missing")
            chart_results["generate_tearsheet"] = False
    finally:
        _eng.out = _orig_out
        _eng.VERSION = _orig_version
    return chart_results


# v8.18.4 fix round 3 (2026-11-19): _render_inline_email_charts DELETED
# (never-rebuild rule). v8.17.6's email and daily_report.html embedded ZERO
# images — charts live as separate PNG files in outputs/ (rendered by the
# engine's own plot_* functions via _render_engine_charts). The adapter
# publisher no longer writes any chart PNG locally.


# v8.18.4 fix round 3 (2026-11-19): _render_converted_charts is now a
# no-op kept only to preserve the call site. The never-rebuild rule says
# charts must come from engine plot_* functions (via _render_engine_charts
# above). This function returns {} so the email / report never attempts to
# inline a publisher-rendered image.
def _render_converted_charts(df: pd.DataFrame, mode: str) -> dict[str, bytes]:
    return {}


def _render_converted_charts_LEGACY(df: pd.DataFrame, mode: str) -> dict[str, bytes]:
    """Family-facing charts from the converted book. Returns {name: png_bytes}.

    v8.18.4 addenda 2+3: every family-facing chart is built from
    daily_results_index_<mode>.csv with title suffix "V8.18.4 — index-only".

    Rendered here:
      - converted_equity.png   (full-sample equity curve)
      - converted_drawdown.png (full-sample drawdown)
      - equity_curve.png       (overrides engine's sector version)
      - drawdown.png           (overrides engine's sector version)
      - monthly_returns.png    (year × month heatmap of converted returns)
      - annual_returns.png     (bar chart of annual returns)
      - trailing_1year_equity.png
      - year_<YYYY>.png        (per year, 3-pane: equity / drawdown / exposure)
      - alloc_<YYYY>.png       (per year, converted 7-ticker + cash exposure)
      - allocation_breakdown.png (full-sample converted allocation)
      - crisis_covid_2020.png / crisis_2022_bear.png / crisis_tariff_2025.png

    Deferred (still engine sector versions moved to outputs/audit/):
      tearsheet.html (requires full rebuild of engine's tearsheet template)
      — written to outputs/audit/tearsheet.html only.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return {}
    out = {}
    dates = pd.to_datetime(df["date"])
    ne = df["net_equity"].values
    ne_norm = ne / ne[0] * 100

    # Helper: equity curve with SPY benchmark
    def _equity_fig(sub_df, title, size=(10, 3.6)):
        fig, ax = plt.subplots(figsize=size, dpi=100)
        sne = sub_df["net_equity"].values
        sne_norm = sne / sne[0] * 100
        sdates = pd.to_datetime(sub_df["date"])
        ax.plot(sdates, sne_norm, color="#0f172a", lw=1.2, label="Converted book")
        if "r_SPY" in sub_df.columns:
            spy_cum = (1.0 + sub_df["r_SPY"].fillna(0.0)).cumprod().values * 100
            ax.plot(sdates, spy_cum, color="#94a3b8", lw=1.0, label="S&P 500 (TR)")
        ax.set_title(f"{title} — {mode} — V8.18.4 — index-only", fontsize=11)
        ax.set_ylabel("Index (start = 100)")
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.autofmt_xdate()
        return fig

    def _dd_fig(sub_df, title, size=(10, 2.4)):
        sne = sub_df["net_equity"].values
        sdates = pd.to_datetime(sub_df["date"])
        dd = (sne / np.maximum.accumulate(sne) - 1) * 100
        fig, ax = plt.subplots(figsize=size, dpi=100)
        ax.fill_between(sdates, dd, 0, color="#dc2626", alpha=0.3)
        ax.plot(sdates, dd, color="#dc2626", lw=1.0)
        ax.set_title(f"{title} — {mode} — V8.18.4 — index-only", fontsize=11)
        ax.set_ylabel("%")
        ax.axhline(0, color="black", lw=0.5)
        ax.grid(True, alpha=0.3)
        fig.autofmt_xdate()
        return fig

    def _save(fig, name):
        buf = BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        out[name] = buf.getvalue()

    # 1) Full-sample equity + drawdown (used inline + overrides engine's filenames)
    _save(_equity_fig(df, "Equity Curve"), "converted_equity.png")
    _save(_dd_fig(df, "Drawdown"), "converted_drawdown.png")
    _save(_equity_fig(df, "Equity Curve"), "equity_curve.png")   # override engine's sector
    _save(_dd_fig(df, "Drawdown"), "drawdown.png")

    # 2) Monthly returns heatmap
    df_m = df.copy()
    df_m["year"] = df_m["date"].dt.year
    df_m["month"] = df_m["date"].dt.month
    r_daily = df_m["net_equity"].pct_change().fillna(0.0)
    grid = {}
    for (y, m), g in df_m.groupby(["year", "month"]):
        grid.setdefault(int(y), {})[int(m)] = float((1 + r_daily.loc[g.index]).prod() - 1) * 100
    years = sorted(grid.keys())
    months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    heatmap = np.full((len(years), 12), np.nan)
    for i, y in enumerate(years):
        for j in range(12):
            heatmap[i, j] = grid[y].get(j + 1, np.nan)
    fig, ax = plt.subplots(figsize=(11, 0.5 * len(years) + 1), dpi=100)
    vmax = max(abs(np.nanmin(heatmap)), abs(np.nanmax(heatmap)))
    im = ax.imshow(heatmap, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(12)); ax.set_xticklabels(months)
    ax.set_yticks(range(len(years))); ax.set_yticklabels([str(y) for y in years])
    for i in range(len(years)):
        for j in range(12):
            v = heatmap[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(v) > vmax * 0.5 else "black")
    ax.set_title(f"Monthly Returns — {mode} — V8.18.4 — index-only", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    _save(fig, "monthly_returns.png")

    # 3) Annual returns bar
    annual = {int(y): (1 + r_daily[df_m["year"] == y]).prod() - 1 for y in years}
    fig, ax = plt.subplots(figsize=(10, 3.2), dpi=100)
    ys = sorted(annual.keys())
    vals = [annual[y] * 100 for y in ys]
    colors = ["#15803d" if v >= 0 else "#dc2626" for v in vals]
    ax.bar([str(y) for y in ys], vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:+.1f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    ax.set_title(f"Annual Returns — {mode} — V8.18.4 — index-only", fontsize=11)
    ax.set_ylabel("%")
    ax.axhline(0, color="black", lw=0.5)
    ax.grid(True, axis="y", alpha=0.3)
    _save(fig, "annual_returns.png")

    # 4) Trailing 1-year equity
    last_date = df["date"].iloc[-1]
    one_year_ago = last_date - pd.DateOffset(years=1)
    sub = df[df["date"] >= one_year_ago].reset_index(drop=True)
    if len(sub) >= 20:
        _save(_equity_fig(sub, "Trailing 12 Months — Equity"), "trailing_1year_equity.png")

    # 5) Per-year charts: year_<YYYY>.png (3-pane: equity, drawdown, exposure)
    for y in years:
        yr_mask = df_m["year"] == y
        yr_df = df_m[yr_mask].reset_index(drop=True)
        if len(yr_df) < 10:
            continue
        # Exposure = Σ positive wt_* columns for converted universe
        exposure = np.zeros(len(yr_df))
        for tk in CONVERTED_TICKERS:
            col = f"wt_{tk}"
            if col in yr_df.columns:
                exposure += yr_df[col].clip(lower=0).values
        fig, axes = plt.subplots(3, 1, figsize=(10, 7), dpi=100,
                                 gridspec_kw={"height_ratios": [5, 1.5, 1.5]},
                                 sharex=True)
        yr_ne = yr_df["net_equity"].values
        yr_norm = yr_ne / yr_ne[0] * 100
        yr_dates = pd.to_datetime(yr_df["date"])
        axes[0].plot(yr_dates, yr_norm, color="#0f172a", lw=1.2, label="Engine (converted)")
        if "r_SPY" in yr_df.columns:
            spy_cum = (1.0 + yr_df["r_SPY"].fillna(0.0)).cumprod().values * 100
            axes[0].plot(yr_dates, spy_cum, color="#94a3b8", lw=1.0, label="S&P 500 (TR)")
        axes[0].set_title(f"Year {y} — {mode} — V8.18.4 — index-only", fontsize=11)
        axes[0].set_ylabel("Return %")
        axes[0].legend(loc="upper left", fontsize=9)
        axes[0].grid(True, alpha=0.3)
        dd_y = (yr_ne / np.maximum.accumulate(yr_ne) - 1) * 100
        axes[1].fill_between(yr_dates, dd_y, 0, color="#dc2626", alpha=0.3)
        axes[1].plot(yr_dates, dd_y, color="#dc2626", lw=0.8)
        axes[1].set_ylabel("Drawdown %")
        axes[1].grid(True, alpha=0.3)
        axes[2].fill_between(yr_dates, exposure, 0, color="#3b82f6", alpha=0.3)
        axes[2].plot(yr_dates, exposure, color="#3b82f6", lw=0.8)
        axes[2].set_ylabel("Exposure %")
        axes[2].grid(True, alpha=0.3)
        fig.autofmt_xdate()
        _save(fig, f"year_{y}.png")

    # 6) Per-year allocation charts: alloc_<YYYY>.png (stacked area of 7 tickers + cash)
    for y in years:
        yr_mask = df_m["year"] == y
        yr_df = df_m[yr_mask].reset_index(drop=True)
        if len(yr_df) < 10:
            continue
        yr_dates = pd.to_datetime(yr_df["date"])
        stack_cols = []
        stack_vals = []
        for tk in CONVERTED_TICKERS:
            col = f"wt_{tk}"
            if col in yr_df.columns:
                vals = yr_df[col].clip(lower=0).values
                if vals.max() > 0.5:
                    stack_cols.append(tk)
                    stack_vals.append(vals)
        # Cash = 100 − sum(positive)
        if stack_vals:
            long_sum = np.sum(stack_vals, axis=0)
            cash = np.maximum(0.0, 100.0 - long_sum)
            stack_cols.append("Cash")
            stack_vals.append(cash)
        fig, ax = plt.subplots(figsize=(10, 3.6), dpi=100)
        if stack_vals:
            ax.stackplot(yr_dates, *stack_vals, labels=stack_cols,
                         colors=["#0f172a","#7c3aed","#dc2626","#f59e0b","#eab308",
                                 "#84cc16","#22c55e","#94a3b8"][:len(stack_cols)])
            ax.legend(loc="upper left", fontsize=8, ncol=4)
        ax.set_title(f"Allocation {y} — {mode} — V8.18.4 — index-only", fontsize=11)
        ax.set_ylabel("Weight %")
        ax.set_ylim(0, 110)
        fig.autofmt_xdate()
        _save(fig, f"alloc_{y}.png")

    # 7) Full-sample allocation breakdown
    stack_cols = []; stack_vals = []
    for tk in CONVERTED_TICKERS:
        col = f"wt_{tk}"
        if col in df.columns:
            vals = df[col].clip(lower=0).values
            if vals.max() > 0.5:
                stack_cols.append(tk); stack_vals.append(vals)
    if stack_vals:
        long_sum = np.sum(stack_vals, axis=0)
        cash = np.maximum(0.0, 100.0 - long_sum)
        stack_cols.append("Cash"); stack_vals.append(cash)
    fig, ax = plt.subplots(figsize=(11, 3.6), dpi=100)
    ax.stackplot(pd.to_datetime(df["date"]), *stack_vals, labels=stack_cols,
                 colors=["#0f172a","#7c3aed","#dc2626","#f59e0b","#eab308",
                         "#84cc16","#22c55e","#94a3b8"][:len(stack_cols)])
    ax.legend(loc="upper left", fontsize=8, ncol=4)
    ax.set_title(f"Allocation Breakdown — {mode} — V8.18.4 — index-only", fontsize=11)
    ax.set_ylabel("Weight %"); ax.set_ylim(0, 110)
    fig.autofmt_xdate()
    _save(fig, "allocation_breakdown.png")

    # 8) Crisis charts — zoom into specific periods
    crisis_specs = [
        ("2020-01-01", "2020-05-31", "COVID Crisis (Jan–May 2020)", "crisis_covid_2020.png"),
        ("2022-01-01", "2022-12-31", "2022 Bear Market",            "crisis_2022_bear.png"),
        ("2025-01-01", "2025-05-31", "Tariff Shock (Jan–May 2025)", "crisis_tariff_2025.png"),
    ]
    for cstart, cend, ctitle, cfile in crisis_specs:
        sub = df[(df["date"] >= pd.Timestamp(cstart)) & (df["date"] <= pd.Timestamp(cend))].reset_index(drop=True)
        if len(sub) < 10:
            continue
        _save(_equity_fig(sub, ctitle), cfile)

    # Write every PNG to outputs/
    for name, data in out.items():
        (OUTPUTS / name).write_bytes(data)
    return out


# ─── HTML patching ───
def _patch_snapshot_section(html: str, snapshot: dict) -> str:
    """Replace the Performance Snapshot table body with converted-book rows.
    The engine's section heading '<h2>Performance Snapshot</h2>' is preserved;
    only the <tbody> content is replaced."""
    # Match the Performance Snapshot <table>...</table> block and rebuild its tbody.
    # Engine's header row: Period | Portfolio | S&P 500 (TR) | Alpha (same shape).
    rows = ""
    for label, (port, spy, alpha) in snapshot.items():
        p_cls = "pos" if port > 0 else "neg"
        s_cls = "pos" if spy > 0 else "neg"
        a_cls = "pos" if alpha > 0 else "neg"
        # v8.18.4 fix (2026-11-19): Today/YTD at 2 decimals (was 6 in v8.18.1).
        rows += (f"<tr><td>{label}</td>"
                 f"<td class='{p_cls}'>{port:+.2f}%</td>"
                 f"<td class='{s_cls}'>{spy:+.2f}%</td>"
                 f"<td class='{a_cls}'>{alpha:+.2f}pp</td></tr>")
    # Build a new snapshot table (same structure the engine uses)
    new_block = (f"<h2>Performance Snapshot</h2>"
                 f"<table class='perf'>"
                 f"<thead><tr><th>Period</th><th>Portfolio</th>"
                 f"<th>S&amp;P 500 (TR)</th><th>Alpha</th></tr></thead>"
                 f"<tbody>{rows}</tbody></table>")
    # Replace existing Performance Snapshot section if present; else append.
    pat = re.compile(r"<h2>Performance Snapshot.*?</table>", re.DOTALL)
    if pat.search(html):
        html = pat.sub(new_block, html, count=1)
    else:
        # Insert after the header/subtitle area (before Portfolio Overview)
        html = html.replace("<h2>Portfolio Overview", new_block + "<h2>Portfolio Overview")
    return html


def _patch_monthly_grid(html: str, grid: dict, spy_grid: dict | None = None) -> str:
    """v8.18.5 (2026-11-19): copy of engine.py L15789-15888 monthly-grid
    builder — same 5 bands, same vs-SPY sub-line colours, same table markup.
    Called with converted `grid` + `spy_grid`; output bytes identical to
    what the engine renders for sector data at the same cell values.

    DO NOT redesign. If the band logic, cell template, or table shape needs
    to change, change it in engine.py first and re-copy here."""
    # ── COPIED from engine.py L15790-15888 (2026-11-19 v8.18.5) ──
    # DO NOT modify without updating engine.py in parallel. Output must be
    # byte-identical to what the engine builds for sector data at the same
    # cell values.
    def _cell_color(pct):
        if pct < -3: return "background:#dc2626;color:#fff;"
        if pct < -1: return "background:#f87171;color:#1f2937;"
        if pct <= 1: return "background:#fde68a;color:#1f2937;"
        if pct <= 3: return "background:#86efac;color:#1f2937;"
        return "background:#16a34a;color:#fff;"

    def _ytd_pct(months_dict):
        cum = 1.0
        # Filter out non-int keys (e.g., "YTD" string key) which my compute_grid
        # stores on the converted grid.
        for m in sorted(k for k in months_dict.keys() if isinstance(k, int)):
            cum *= (1 + months_dict[m] / 100.0)
        return (cum - 1) * 100.0

    spy_month_grid = spy_grid or {}
    spy_ytd_by_year = {y: _ytd_pct(ms) for y, ms in spy_month_grid.items()}
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    _ROW_HEIGHT_PX = 34
    year_rows = ""
    for year in sorted(grid.keys(), reverse=True):
        months_in_year = grid[year]
        cells = ""
        for m in range(1, 13):
            if m in months_in_year:
                ret = months_in_year[m]
                _bg_style = _cell_color(ret)
                _is_dark_bg = ("background:#dc2626" in _bg_style) or ("background:#16a34a" in _bg_style)
                _spy_m = spy_month_grid.get(year, {}).get(m)
                if _spy_m is not None:
                    _exc = ret - _spy_m
                    _exc_color = "#e5e7eb" if _is_dark_bg else ("#065f46" if _exc >= 0 else "#7f1d1d")
                    _vs_html = f'<div style="font-size:9px;font-weight:500;color:{_exc_color};margin-top:1px;text-align:center;">vs SPY {_exc:+.1f}</div>'
                else:
                    _vs_html = ""
                cells += (
                    f'<td style="padding:6px 8px;text-align:center;font-weight:700;font-size:12px;line-height:1.1;height:{_ROW_HEIGHT_PX}px;{_bg_style}">'
                    f'<div style="text-align:center;">{ret:+.1f}%</div>{_vs_html}</td>'
                )
            else:
                cells += f'<td style="padding:6px 8px;text-align:center;color:#cbd5e1;font-size:12px;height:{_ROW_HEIGHT_PX}px;">—</td>'
        ytd_v = _ytd_pct(months_in_year)
        if   ytd_v < -10: ytd_st = "background:#dc2626;color:#fff;"
        elif ytd_v < -2:  ytd_st = "background:#f87171;color:#1f2937;"
        elif ytd_v <= 5:  ytd_st = "background:#fde68a;color:#1f2937;"
        elif ytd_v <= 20: ytd_st = "background:#86efac;color:#1f2937;"
        else:             ytd_st = "background:#16a34a;color:#fff;"
        _ytd_is_dark_bg = ("background:#dc2626" in ytd_st) or ("background:#16a34a" in ytd_st)
        _spy_v = spy_ytd_by_year.get(year)
        if _spy_v is None:
            _ytd_vs_html = ""
        else:
            _ytd_exc = ytd_v - _spy_v
            _ytd_exc_color = "#e5e7eb" if _ytd_is_dark_bg else ("#065f46" if _ytd_exc >= 0 else "#7f1d1d")
            _ytd_vs_html = f'<div style="font-size:9px;font-weight:500;color:{_ytd_exc_color};margin-top:1px;text-align:center;">vs SPY {_ytd_exc:+.1f}</div>'
        year_rows += (
            f'<tr style="height:{_ROW_HEIGHT_PX}px;">'
            f'<td style="padding:6px 12px;text-align:center;font-weight:700;background:#f1f5f9;color:#1f2937;height:{_ROW_HEIGHT_PX}px;">{year}</td>{cells}'
            f'<td style="padding:6px 8px;text-align:center;font-weight:700;font-size:12px;line-height:1.1;height:{_ROW_HEIGHT_PX}px;vertical-align:middle;border-left:2px solid #cbd5e1;{ytd_st}">'
            f'<div style="text-align:center;">{ytd_v:+.1f}%</div>{_ytd_vs_html}</td>'
            f'</tr>'
        )
    month_headers = "".join(
        f'<th style="text-align:center;font-size:11px;padding:6px 8px;width:7%;">{m}</th>' for m in month_names
    )
    monthly_html = (
        '<table style="font-size:12px;width:100%;table-layout:fixed;">'
        f'<tr><th style="text-align:center;padding:6px 12px;width:7%;">Year</th>{month_headers}'
        '<th style="text-align:center;padding:6px 8px;border-left:2px solid #cbd5e1;width:9%;">YTD</th>'
        '</tr>'
        f'{year_rows}</table>'
    )
    # Reuse the engine template's Monthly Returns heading + legend p; replace
    # just the <table> block that follows.
    pat = re.compile(r"(<h2>Monthly Returns</h2>.*?)<table [^>]*>.*?</table>", re.DOTALL)
    if pat.search(html):
        html = pat.sub(r"\1" + monthly_html, html, count=1)
    else:
        html = html.replace("<h2>Portfolio Holdings",
                             f"<h2>Monthly Returns</h2>{monthly_html}<h2>Portfolio Holdings")
    return html


# v8.18.4 fix (2026-11-19): Reason-column text for the converted-universe
# Holdings table. One line per converted ticker, in plain English matching
# the engine's Reason-column voice (e.g. "Core S&P + MR sleeve").
_REASON_BY_TK = {
    "SPY":  "Core S&P 500 + Mean Reversion sleeve; defensive shorts netted here",
    "QQQ":  "Growth / Tech concentration; XLC-class shorts netted here",
    "XLE":  "Energy sector (commodity character); on-ticker short can be active",
    "DBC":  "Diversified commodities / inflation hedge; on-ticker short can be active",
    "GLD":  "Gold — crisis hedge / defensive metal",
    "SLV":  "Silver — industrial metal / inflation hedge; on-ticker short can be active",
    "GBTC": "Bitcoin exposure (digital-asset sleeve)",
    "CASH": "Residual + parked defensive longs (XLP/XLU/XLV) + deftrend to cash",
}


def _patch_holdings_table(html: str, today: dict, tomorrow: dict, nav: float,
                           df: "pd.DataFrame | None" = None,
                           prod_mode: str = "aggressive") -> str:
    """v8.18.5 (2026-11-19): engine 11-column Holdings table, copied verbatim
    from engine.py `_generate_investor_html` (~L17993-18030 column shape
    + L18011-18025 thead) with converted-universe data.

    Engine columns (11): Ticker · Name · Role · Today's Allocation ·
    Today's Value · Change · Today's Contribution · Trend ·
    Tomorrow's Allocation · Tomorrow's Value · Reason.

    Each ticker row carries `data-row="holding"`, `data-weight="<fraction>"`,
    `data-tomorrow-w="<fraction>"` so recalcHoldings() live-updates $ cells.
    Sleeve header rows use `data-sleeve` + the engine's own HEADER_BG colours
    (STOCKS `#1A6B3C`, COMMODITIES `#B45309`). Tfoot carries Total Invested /
    Cash / Portfolio Total / Net / Gross rows.

    DO NOT redesign. Any structural change goes in engine.py first then is
    copied back here."""
    # ── Converted-universe grouping follows engine's HOLDING_CATEGORIES ──
    # (engine.py L500-508 + L524-528). Metals, Crypto, Cash do NOT have their
    # own sleeve headers in the engine — GBTC lives in STOCKS and GLD/SLV in
    # COMMODITIES per the engine. Per the operator's "COPY, don't design"
    # addendum, we keep ONLY the engine's own two sleeve groups on the family
    # page; Cash lives in the tfoot (Total Invested / Cash / Portfolio Total)
    # the same way the engine renders it.
    SLEEVE_GROUPS = [
        ("STOCKS",     "#1A6B3C", "STOCKS",      ["SPY", "QQQ", "GBTC"]),
        ("COMMODITIES","#B45309", "COMMODITIES", ["XLE", "DBC", "GLD", "SLV"]),
    ]
    # Role labels copied from engine's own TICKER_INFO (engine.py L462-490).
    # v8.18.5 fix (2026-11-19 round 2): XLE used "Commodity-character Equity"
    # which wrapped into the allocation column; engine's own label is
    # "Energy / Commodity" (shorter + matches engine style).
    TICKER_NAME_ROLE = {
        "SPY":  ("SPDR S&P 500 ETF",        "Core US Equity"),
        "QQQ":  ("Invesco QQQ Trust",       "Growth / Tech"),
        "GBTC": ("Grayscale Bitcoin Trust", "Digital Assets"),
        "XLE":  ("Energy Select Sector",    "Energy / Commodity"),
        "DBC":  ("Invesco DB Commodity",    "Broad Commodity"),
        "GLD":  ("SPDR Gold Trust",         "Crisis Hedge / Metal"),
        "SLV":  ("iShares Silver Trust",    "Industrial Metal"),
    }

    # v8.18.5 fix round 2 (2026-11-19): pull per-ticker converted contribution
    # (contrib_<TK> × 100 → pct of NAV, same function as the Performance
    # Snapshot) from the last bar of daily_results_index_<mode>.csv. Email
    # clients don't run JS so we also pre-fill Today's $ / Tomorrow's $
    # from NAV × weight server-side; the HTML's JS live-recalc path still
    # works for interactive balance edits.
    # v8.18.7 hotfix (2026-11-19): per-ticker Contribution uses the c2c
    # two-leg basis so the rows sum to the Today figure. Prior version used
    # contrib_<tk> (o2o) which no longer matches the c2c Today cell.
    contrib_by_tk: dict[str, float] = {}
    if df is not None and len(df) >= 1:
        last_bar = df.iloc[-1]
        for tk in ("SPY", "QQQ", "XLE", "DBC", "GLD", "SLV", "GBTC"):
            c2c_col = f"c2c_contrib_{tk}"
            o2o_col = f"contrib_{tk}"
            if c2c_col in df.columns:
                contrib_by_tk[tk] = float(last_bar[c2c_col]) * 100.0
            elif o2o_col in df.columns:
                contrib_by_tk[tk] = float(last_bar[o2o_col]) * 100.0

    # v8.18.6 hotfix (2026-11-19): Trend badge uses the ENGINE'S OWN
    # `trend_<ticker>` flag from outputs/audit/<prod>/daily_results.csv —
    # not a derived-from-weight guess. SHORT overrides ON/OFF when the
    # converted net line is short (it takes precedence because the family
    # view is about what gets executed, not the underlying trend signal).
    engine_trend_flags: dict[str, float] = {}
    engine_dr_path = OUTPUTS / "audit" / prod_mode / "daily_results.csv"
    if engine_dr_path.exists():
        try:
            import pandas as _pd
            _edf = _pd.read_csv(engine_dr_path).tail(1)
            for tk in ("SPY", "QQQ", "XLE", "DBC", "GLD", "SLV", "GBTC"):
                col = f"trend_{tk.lower()}"
                if col in _edf.columns:
                    engine_trend_flags[tk] = float(_edf[col].iloc[0])
        except Exception as _tr_err:
            print(f"[index_publisher] WARN: trend flags unreadable ({_tr_err!r}); badges will fall back to weight-derived")
    def _trend_badge(tk: str, tk_today: float) -> str:
        # SHORT wins when the converted net line is short — the family page
        # calls out the executed direction first, then the underlying flag.
        if tk_today < -0.01:
            return '<span style="padding:2px 8px;font-size:10px;font-weight:700;background:#fee2e2;color:#991b1b;border-radius:4px;">SHORT</span>'
        flag = engine_trend_flags.get(tk)
        if flag is None:
            # No engine flag column — fall back to weight derivation
            if tk_today > 0.01:
                return '<span style="padding:2px 8px;font-size:10px;font-weight:700;background:#dcfce7;color:#166534;border-radius:4px;">ON</span>'
            return '<span style="padding:2px 8px;font-size:10px;font-weight:700;background:#f1f5f9;color:#64748b;border-radius:4px;">OFF</span>'
        if flag > 0.5:
            return '<span style="padding:2px 8px;font-size:10px;font-weight:700;background:#dcfce7;color:#166534;border-radius:4px;">ON</span>'
        return '<span style="padding:2px 8px;font-size:10px;font-weight:700;background:#f1f5f9;color:#64748b;border-radius:4px;">OFF</span>'

    def _dol_cell(pct: float) -> str:
        if nav <= 0: return "&mdash;"
        v = nav * pct / 100.0
        sign = "&minus;" if v < 0 else ""
        return f"{sign}${abs(v):,.0f}"

    rows_html = ""
    for sleeve_key, bg_colour, sleeve_label, tks in SLEEVE_GROUPS:
        # Sum sleeve weights for the engine's sleeve-bar data-sleeve attr.
        t_sleeve = sum(today.get(tk, 0.0) for tk in tks) / 100.0
        m_sleeve = sum(tomorrow.get(tk, 0.0) for tk in tks) / 100.0
        # Sleeve header — same markup as engine audit page (STOCKS row etc.).
        rows_html += (
            f'<tr style="background:{bg_colour};color:#fff;" data-sleeve="{t_sleeve}" data-tom-sleeve="{m_sleeve}">'
            f'<td colspan="3" style="padding:10px 12px;font-weight:700;letter-spacing:0.05em;color:#fff;">{sleeve_label}</td>'
            f'<td style="padding:10px 12px;text-align:right;font-weight:700;color:#fff;">{t_sleeve*100:+.2f}%</td>'
            f'<td class="sleeve-val" style="padding:10px 12px;text-align:right;font-weight:700;color:#fff;">&mdash;</td>'
            f'<td colspan="3" style="color:#fff;"></td>'
            f'<td style="padding:10px 12px;text-align:right;font-weight:700;color:#fff;">{m_sleeve*100:+.2f}%</td>'
            f'<td class="sleeve-val" style="padding:10px 12px;text-align:right;font-weight:700;color:#fff;">&mdash;</td>'
            f'<td style="color:#fff;"></td>'
            f'</tr>'
        )
        for tk in tks:
            tdy = today.get(tk, 0.0)
            tmr = tomorrow.get(tk, 0.0)
            delta = tmr - tdy
            w_frac = tdy / 100.0
            tw_frac = tmr / 100.0
            name, role = TICKER_NAME_ROLE.get(tk, ("", ""))
            # Reason uses the converted-netting narrative.
            reason = _REASON_BY_TK.get(tk, "")
            trend_cell = _trend_badge(tk, tdy)
            # v8.18.5 round 2: Today's Contribution from converted CSV (last bar).
            contrib_pct = contrib_by_tk.get(tk, 0.0)
            if abs(contrib_pct) < 0.0001:
                contrib_cell = "0.00%"
                contrib_cls = "color:#64748b;"
            else:
                contrib_cell = f"{contrib_pct:+.2f}%"
                contrib_cls = "color:#166534;" if contrib_pct > 0 else "color:#991b1b;"
            # Action word (unchanged from v8.18.4 convention).
            if abs(delta) < 0.01: action_word = ""
            elif tdy >= -0.001 and tmr < -0.001: action_word = "SHORT" if tdy <= 0.001 else "SELL_AND_SHORT"
            elif tdy < -0.001 and tmr >= -0.001: action_word = "COVER_AND_LONG" if tmr > 0.001 else "COVER"
            elif delta > 0: action_word = "BUY"
            else: action_word = "SELL"
            delta_str = f"{delta:+.2f}pp" + (f" ({action_word})" if action_word else "")
            # Server-side $ pre-fill (email can't run JS)
            today_dol_cell  = _dol_cell(tdy)
            tomorrow_dol_cell = _dol_cell(tmr)
            rows_html += (
                f'<tr data-row="holding" data-weight="{w_frac:.6f}" data-tomorrow-w="{tw_frac:.6f}" '
                f'data-today-raw="{tdy:.10f}" data-tomorrow-raw="{tmr:.10f}">'
                f'<td style="padding:6px 12px;font-weight:600;">{tk}</td>'
                f'<td style="padding:6px 12px;color:#475569;">{name}</td>'
                f'<td style="padding:6px 12px;color:#64748b;font-size:12px;white-space:nowrap;">{role}</td>'
                f'<td style="padding:6px 12px;text-align:right;">{tdy:+.2f}%</td>'
                f'<td class="today-val-cell" style="padding:6px 12px;text-align:right;font-weight:600">{today_dol_cell}</td>'
                f'<td style="padding:6px 12px;text-align:right;">{delta_str}</td>'
                f'<td style="padding:6px 12px;text-align:right;{contrib_cls}">{contrib_cell}</td>'
                f'<td style="padding:6px 12px;text-align:center;">{trend_cell}</td>'
                f'<td style="padding:6px 12px;text-align:right;">{tmr:+.2f}%</td>'
                f'<td class="tomorrow-val-cell" style="padding:6px 12px;text-align:right;font-weight:600">{tomorrow_dol_cell}</td>'
                f'<td class="reason" style="padding:6px 12px;color:#334155;font-size:12px;">{reason}</td>'
                f'</tr>'
            )

    # Tfoot: Total Invested / Cash / Portfolio Total / Net / Gross — engine
    # L18025-L18180 shape. Values computed from converted today/tomorrow.
    def _non_cash_net(book):
        return sum(v for k, v in book.items() if k != "CASH")
    t_inv = _non_cash_net(today);     m_inv = _non_cash_net(tomorrow)
    t_cash = today.get("CASH", 0.0);  m_cash = tomorrow.get("CASH", 0.0)
    def _longs(book): return sum(v for k, v in book.items() if k != "CASH" and v > 0)
    def _shorts(book): return sum(v for k, v in book.items() if k != "CASH" and v < 0)
    t_long, m_long = _longs(today), _longs(tomorrow)
    t_short, m_short = _shorts(today), _shorts(tomorrow)
    # Server-side $ pre-fill for tfoot (email can't run JS).
    tfoot_html = (
        '<tfoot>'
        # Total Invested
        '<tr style="border-top:2px solid #1f2937;">'
        '<td colspan="3" style="padding:10px 12px;font-weight:700">Total Invested</td>'
        f'<td style="padding:10px 12px;text-align:right;font-weight:700">{t_inv:+.2f}%</td>'
        f'<td id="hold-total-invested-val" style="padding:10px 12px;text-align:right;font-weight:700">{_dol_cell(t_inv)}</td>'
        '<td colspan="3"></td>'
        f'<td style="padding:10px 12px;text-align:right;font-weight:700">{m_inv:+.2f}%</td>'
        f'<td id="hold-total-tom-invested-val" style="padding:10px 12px;text-align:right;font-weight:700">{_dol_cell(m_inv)}</td>'
        '<td></td></tr>'
        # Cash / Residual
        '<tr style="background:#f9fafb;color:#6b7280;">'
        '<td colspan="3" style="padding:8px 12px">Cash / Residual</td>'
        f'<td style="padding:8px 12px;text-align:right">{t_cash:+.2f}%</td>'
        f'<td id="hold-cash-val" style="padding:8px 12px;text-align:right">{_dol_cell(t_cash)}</td>'
        '<td colspan="3"></td>'
        f'<td style="padding:8px 12px;text-align:right">{m_cash:+.2f}%</td>'
        f'<td id="hold-tom-cash-val" style="padding:8px 12px;text-align:right">{_dol_cell(m_cash)}</td>'
        '<td></td></tr>'
        # Portfolio Total
        '<tr style="border-top:1px solid #1f2937;">'
        '<td colspan="3" style="padding:10px 12px;font-weight:700">Portfolio Total</td>'
        f'<td style="padding:10px 12px;text-align:right;font-weight:700">{(t_inv+t_cash):+.2f}%</td>'
        f'<td id="hold-portfolio-total-val" style="padding:10px 12px;text-align:right;font-weight:700">{_dol_cell(t_inv+t_cash)}</td>'
        '<td colspan="3"></td>'
        f'<td style="padding:10px 12px;text-align:right;font-weight:700">{(m_inv+m_cash):+.2f}%</td>'
        f'<td id="hold-tom-portfolio-total-val" style="padding:10px 12px;text-align:right;font-weight:700">{_dol_cell(m_inv+m_cash)}</td>'
        '<td></td></tr>'
        # Net exposure (longs + shorts, ex-cash)
        '<tr style="color:#334155;">'
        '<td colspan="3" style="padding:8px 12px">Net exposure</td>'
        f'<td style="padding:8px 12px;text-align:right">{(t_long+t_short):+.2f}%</td>'
        f'<td id="hold-net-val" style="padding:8px 12px;text-align:right">{_dol_cell(t_long+t_short)}</td>'
        '<td colspan="3"></td>'
        f'<td style="padding:8px 12px;text-align:right">{(m_long+m_short):+.2f}%</td>'
        f'<td id="hold-tom-net-val" style="padding:8px 12px;text-align:right">{_dol_cell(m_long+m_short)}</td>'
        '<td></td></tr>'
        # Gross exposure (|longs| + |shorts|, ex-cash)
        '<tr style="color:#334155;">'
        '<td colspan="3" style="padding:8px 12px">Gross exposure</td>'
        f'<td style="padding:8px 12px;text-align:right">{(t_long-t_short):.2f}%</td>'
        f'<td id="hold-gross-val" style="padding:8px 12px;text-align:right">{_dol_cell(t_long-t_short)}</td>'
        '<td colspan="3"></td>'
        f'<td style="padding:8px 12px;text-align:right">{(m_long-m_short):.2f}%</td>'
        f'<td id="hold-tom-gross-val" style="padding:8px 12px;text-align:right">{_dol_cell(m_long-m_short)}</td>'
        '<td></td></tr>'
        '</tfoot>'
    )

    # Assemble full 11-col table (colgroup + thead copied VERBATIM from
    # engine.py L17993-L18027).
    new_block = (
        '<h2>Portfolio Holdings &mdash; Today vs Tomorrow</h2>'
        '<table style="font-size:12px;table-layout:fixed;width:100%;">'
        '<colgroup>'
        '<col style="width:5%;"/>'   # Ticker
        '<col style="width:13%;"/>'  # Name
        '<col style="width:12%;"/>'  # Role
        '<col style="width:8%;"/>'   # Today's Allocation
        '<col style="width:8%;"/>'   # Today's Value
        '<col style="width:7%;"/>'   # Change
        '<col style="width:9%;"/>'   # Today's Contribution
        '<col style="width:5%;"/>'   # Trend
        '<col style="width:9%;"/>'   # Tomorrow's Allocation
        '<col style="width:9%;"/>'   # Tomorrow's Value
        '<col style="width:15%;"/>'  # Reason
        '</colgroup>'
        '<thead><tr>'
        '<th style="padding:6px 8px;font-size:10px;white-space:nowrap;">Ticker</th>'
        '<th style="padding:6px 8px;font-size:10px;white-space:nowrap;">Name</th>'
        '<th style="padding:6px 8px;font-size:10px;white-space:nowrap;">Role</th>'
        "<th style='text-align:right;padding:6px 8px;font-size:10px;white-space:nowrap;'>Today's<br>Allocation</th>"
        "<th style='text-align:right;padding:6px 8px;font-size:10px;white-space:nowrap;'>Today's<br>Value</th>"
        '<th style="text-align:right;padding:6px 8px;font-size:10px;white-space:nowrap;">Change</th>'
        "<th style='text-align:right;padding:6px 8px;font-size:10px;white-space:nowrap;'>Today's<br>Contribution</th>"
        '<th style="text-align:center;padding:6px 8px;font-size:10px;white-space:nowrap;">Trend</th>'
        "<th style='text-align:right;padding:6px 8px;font-size:10px;white-space:nowrap;'>Tomorrow's<br>Allocation</th>"
        "<th style='text-align:right;padding:6px 8px;font-size:10px;white-space:nowrap;'>Tomorrow's<br>Value</th>"
        '<th style="text-align:center;padding:6px 8px;font-size:10px;white-space:nowrap;">Reason</th>'
        '</tr></thead>'
        f'<tbody id="holdings-tbody">{rows_html}</tbody>'
        f'{tfoot_html}'
        '</table>'
    )
    # v8.18.4 fix (2026-11-19): Portfolio Holdings in the engine template
    # contains multiple nested tables (core + sleeve panels + sub-tables). We
    # must replace EVERYTHING from the Holdings heading up to the next <h2> to
    # avoid leaving stray sector-ticker rows (XLF/RSP/XLV/XLU/XLP/XLC) behind.
    pat = re.compile(r"<h2>Portfolio Holdings.*?(?=<h2>|</body>)", re.DOTALL)
    if pat.search(html):
        html = pat.sub(new_block, html, count=1)
    return html


def _patch_charts(html: str) -> str:
    """v8.18.4 fix round 3 (2026-11-19): v8.17.6's daily_report.html embedded
    ZERO <img> tags. Charts live as separate PNG files on disk (equity_curve.png,
    drawdown.png, etc., rendered by engine plot_* functions). We strip every
    <img> — including the engine template's inline base64 brand logo if the
    operator decides to drop it, and any stale converted-chart references.

    Intentionally does NOT add a Charts section anymore — v8.17.6 didn't.
    """
    # Drop every inline base64 image (engine template's inline logo etc.)
    html = re.sub(r"<img[^>]*data:image/[^>]*>", "", html)
    # Drop any stale converted-chart img references from earlier v8.18.x
    html = re.sub(r"<img[^>]*converted_(?:equity|drawdown)\.png[^>]*>", "", html)
    # Drop any direct engine-chart img references (we match v8.17.6 — none)
    html = re.sub(r"<img[^>]*(?:equity_curve|drawdown|monthly_returns|annual_returns|trailing_\d+year_equity|allocation_breakdown|year_\d+|alloc_\d+|crisis_[^.]+)\.png[^>]*>", "", html)
    # If template had an empty <h2>Charts</h2> left behind, drop it too.
    html = re.sub(r"<h2>Charts</h2>\s*(?=<h2>|</body>)", "", html)
    return html


def _patch_footer(html: str, mode: str | None = None) -> str:
    """Replace V8.17.6 / V8.18.x footer stamps with the current FOOTER_VERSION.
    Also inject the mode label into the footer so the page can never be
    mistaken for the other mode (v8.18.16 Amendment 1, operator 2026-11-24).

    v8.18.13-r3 cosmetic hotfix (2026-11-22, operator-flagged): the pre-r3
    regex `V8\\.18\\.\\d+(?!\\.4\\b)` partial-matched "V8.18.13" inside
    "V8.18.13-r2" and substituted FOOTER_VERSION ("V8.18.13-r2"), leaving the
    original "-r2" suffix behind — producing "V8.18.13-r2-r2" in the daily
    report footer. Match the full stamp including any `-rN` suffix so the
    substitution is clean.
    """
    html = re.sub(r"V8\.17\.6(?:-r\d+)?", FOOTER_VERSION, html)
    # Also replace any stale V8.18.x stamps (optionally with -rN) to this release.
    html = re.sub(r"V8\.18\.\d+(?:-r\d+)?(?!\.4\b)", FOOTER_VERSION, html)
    # v8.18.16 Amendment 1: stamp the mode label after the version stamp so the
    # footer reads "V8.18.16 — Aggressive | Generated ... | ...". Idempotent:
    # only inject once per page.
    if mode:
        _mode_lbl = mode.capitalize()
        _mode_mark = f"[MODE-LABEL:{_mode_lbl}]"
        if _mode_mark not in html:
            html = re.sub(
                rf"({re.escape(FOOTER_VERSION)})(\s*&nbsp;\|&nbsp;\s*)",
                rf"\1 — {_mode_lbl} {_mode_mark}\2",
                html,
                count=1,
            )
            # Hide the sentinel after substitution (operator sees "V8.18.16 — Mode | ...").
            html = html.replace(f" {_mode_mark}", "")
    return html


def _inject_parity_line(html: str) -> str:
    """Re-add the MR parity line that was dropped when my Holdings patch
    replaced the engine's Holdings table (which inlined the parity row).

    Reads outputs/mr_parity_latest.json. Injects a kv-line above the
    Portfolio Overview section. Keeps phrase 'parity <b>VERDICT</b>' so the
    existing P_mr_parity_line_present gate still fires."""
    pj = OUTPUTS / "mr_parity_latest.json"
    if not pj.exists():
        return html
    try:
        p = json.loads(pj.read_text(encoding="utf-8"))
    except Exception:
        return html
    verdict = str(p.get("parity_verdict", "ERROR"))
    ih = p.get("in_house", {}).get("action", "?")
    em = p.get("email", {}).get("action", "?")
    kv = (f"<div class='kv' style='margin:4px 0;font-size:12px;color:#64748b'>"
          f"Elite MR parity: in-house <b>{ih}</b> vs email <b>{em}</b> &mdash; "
          f"parity <b>{verdict}</b>"
          f"</div>")
    # Insert before the Portfolio Overview heading.
    if "<h2>Portfolio Overview" in html:
        html = html.replace("<h2>Portfolio Overview", kv + "<h2>Portfolio Overview", 1)
    return html


def _archive_tomorrow(tomorrow: dict, df: pd.DataFrame, mode: str) -> None:
    """v8.18.4 fix (2026-11-19): write tonight's published Tomorrow map to a
    date-stamped sidecar so the next session's publisher run can prove the
    Today column equals yesterday's Tomorrow (cross-day promise ledger).

    outputs/published_tomorrow_<mode>_<YYYY-MM-DD>.json
    """
    try:
        last_date = pd.Timestamp(df["date"].iloc[-1]).strftime("%Y-%m-%d")
    except Exception:
        last_date = datetime.utcnow().strftime("%Y-%m-%d")
    out = {"mode": mode, "signal_date": last_date, "tomorrow_pct": tomorrow,
           "stamped_at_utc": datetime.utcnow().isoformat() + "Z",
           "publisher_version": FOOTER_VERSION}
    (OUTPUTS / f"published_tomorrow_{mode}_{last_date}.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    # Also pointer to latest for the gate
    (OUTPUTS / f"published_tomorrow_{mode}_latest.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    # v8.18.13-r4b (2026-11-22): mirror the dated file into outputs/archive/
    # and prune anything older than 365 days — per operator directive,
    # the archive is the forward audit trail.
    try:
        import shutil, time
        _arch = OUTPUTS / "archive"
        _arch.mkdir(parents=True, exist_ok=True)
        _dst = _arch / f"published_tomorrow_{mode}_{last_date}.json"
        shutil.copy2(str(OUTPUTS / f"published_tomorrow_{mode}_{last_date}.json"),
                     str(_dst))
        _cutoff = time.time() - 365 * 86400.0
        for _p in _arch.glob(f"published_tomorrow_{mode}_*.json"):
            try:
                if _p.stat().st_mtime < _cutoff:
                    _p.unlink()
            except Exception:
                pass
    except Exception as _e:
        print(f"[publisher r4b] WARN: archive copy failed for "
              f"published_tomorrow_{mode}_{last_date}: {_e!r}", file=sys.stderr)


def _mste_nav_today() -> float:
    """MSTE line only (used for $-sizing in the Holdings table)."""
    rows = _read_balances_txt()
    r = rows.get("Multi-Strategy Trading Engine")
    return r[1] if r else 0.0


def _read_balances_txt() -> dict:
    """Parse balances.txt. Returns {account_name: (yesterday, today)}. Both
    numbers are float dollars. v8.18.4 fix (2026-11-19): used by both NAV
    lookup and Portfolio Overview balance-cell patch so the daily report +
    email show real balances like v8.17.6 did."""
    p = ROOT / "balances.txt"
    out: dict[str, tuple[float, float]] = {}
    if not p.exists():
        return out
    for ln in p.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or "|" not in s:
            continue
        parts = [x.strip() for x in s.split("|")]
        if len(parts) != 3:
            continue
        name, y_s, t_s = parts
        try:
            y = float(y_s.replace(",", "").replace("$", ""))
            t = float(t_s.replace(",", "").replace("$", ""))
            out[name] = (y, t)
        except Exception:
            continue
    return out


# v8.18.4 fix (2026-11-19): Portfolio Overview balance-cell IDs (engine uses
# these contenteditable span ids). Map them to balances.txt account names.
_BALANCE_ACCOUNT_MAP = {
    "trading": "Multi-Strategy Trading Engine",
    "merrill": "Merrill Lynch",
    "morgan":  "Morgan Stanley",
    "rbc":     "Royal Bank of Canada",
}


def _patch_balance_cells(html: str) -> str:
    """v8.18.4 fix (2026-11-19): fill the Portfolio Overview balance cells
    with real $ values from balances.txt so the daily_report.html + the
    publisher-built email read like v8.17.6's email did
    (Multi-Strategy Trading Engine [REDACTED] etc.).

    Engine template emits cells like:
      <span class='acct-edit' id='yest-trading' contenteditable='true'
            spellcheck='false'>0</span>

    We replace `>0<` with `>$<yest>,<today>,<gain><`. The `contenteditable`
    attribute is preserved so the operator can still override in browser.
    Also updates the Total Public Equities row (id='yest-total' / 'acct-total'
    / 'gain-total') with the summed values.
    """
    bal = _read_balances_txt()
    if not bal:
        return html
    def fmt_bare(v):
        # v8.18.4 fix round 4 (2026-11-19): acct rows — the template's
        # `.acct-prefix` span already prints "$" before each acct-edit span,
        # so we emit BARE numbers here (no leading $). Negatives as -12,410.
        if v is None: return "0"
        if v < 0: return f"-{abs(v):,.0f}"
        return f"{v:,.0f}"
    def fmt_total(v):
        # Total row — plain <td id='…-total'>[zero]</td> with no external prefix,
        # so WE include the currency marker here. (SPY Elite has no balances;
        # this branch is unreachable in the Elite clone.)
        if v is None: return "[zero]"
        if v < 0: return f"-[{abs(v):,.0f}]"
        return f"[{v:,.0f}]"
    # Backwards-compat shim: some callers still refer to fmt_dollars.
    def fmt_dollars(v):
        return fmt_bare(v) if v is None or v >= 0 else f"-{abs(v):,.0f}"
    y_sum = 0.0; t_sum = 0.0; g_sum = 0.0; any_y = False
    for key, name in _BALANCE_ACCOUNT_MAP.items():
        if name not in bal: continue
        y, t = bal[name]
        g = t - y
        # Replace the three cells for this account in-place. Pattern targets
        # the exact engine-template structure:
        # <span class='acct-edit' id='yest-trading' contenteditable='true' spellcheck='false'>0</span>
        for cid, val in (("yest-" + key, y), ("acct-" + key, t), ("gain-" + key, g)):
            html = re.sub(
                rf"(<span class='acct-edit(?: gain-edit)?' id='{cid}' contenteditable='true' spellcheck='false'>)[^<]*(</span>)",
                lambda m: m.group(1) + fmt_bare(val) + m.group(2),
                html, count=1,
            )
        y_sum += y; t_sum += t; g_sum += g; any_y = True
    # Total Public Equities row (engine template uses yest-total / family-total
    # / gain-total — NOT acct-total — for the Total row).
    if any_y:
        for cid, val in (("yest-total", y_sum), ("family-total", t_sum), ("gain-total", g_sum)):
            html = re.sub(
                rf"(id='{cid}'[^>]*>)\s*\$?[-\d,]*\s*(</[a-z]+>)",
                lambda m: m.group(1) + fmt_total(val) + m.group(2),
                html, count=1,
            )
    return html


def build(mode: str | None = None) -> pathlib.Path:
    """Build outputs/daily_report.html + outputs/daily_email.eml for the
    production mode (resolves from locks/production_mode.json if `mode` is None).

    v8.18.4 fix (2026-11-19): if `mode` is passed explicitly and does NOT
    match locks/production_mode.json, the publisher writes to
    outputs/audit/<mode>/ ONLY — top-level outputs/daily_report.html and
    outputs/daily_email.eml are NEVER touched. This prevents a
    `python adapter/index_publisher.py --mode moderate` call from overwriting
    the aggressive (production) family-facing page.

    Returns the daily_report.html path (top-level for prod mode, audit path
    for non-prod)."""
    configured_prod = _read_production_mode()
    requested_mode = (mode or configured_prod).lower()
    is_production = (requested_mode == configured_prod.lower())
    prod_mode = requested_mode
    # v8.18.6 hotfix (2026-11-19): stamp the publisher run start so the
    # new freshness gates (S_template_fresh, S_charts_fresh) can verify
    # every family-facing artifact was written AFTER this moment.
    import time as _time
    _run_start = _time.time()
    try:
        (OUTPUTS / "_publisher_run_start.json").write_text(
            json.dumps({"run_start_ts": _run_start,
                        "prod_mode": prod_mode,
                        "version": FOOTER_VERSION}),
            encoding="utf-8")
    except Exception:
        pass
    if not is_production:
        print(f"[index_publisher v8.18.9] NON-PRODUCTION mode={requested_mode} "
              f"(production={configured_prod}) — writing to outputs/audit/{requested_mode}/ only. "
              f"outputs/daily_report.html will NOT be touched.")
    # v8.18.6 hotfix (2026-11-19): template = this run's engine page at
    # outputs/audit/<prod>/daily_report.html (freshly moved there by
    # run_nightly after THIS run's engine subprocess). The old
    # `audit_sector_<prod>.html` is NO LONGER CONSULTED — it was only ever
    # populated by publisher_harness.py's live-check restore block and
    # could be stale from an earlier harness run. Top-level fallback is
    # also removed: if run_nightly did not move a fresh engine page to
    # outputs/audit/<prod>/, we FATAL out so the operator sees the gap
    # immediately instead of publishing with a stale header.
    template_path = OUTPUTS / "audit" / prod_mode / "daily_report.html"
    if not template_path.exists():
        raise SystemExit(
            f"[index_publisher v8.18.9] FATAL: template not found at {template_path}.\n"
            f"  This file is normally written by run_nightly.py when it moves\n"
            f"  the engine's sector-book outputs to outputs/audit/{prod_mode}/.\n"
            f"  Running the publisher standalone without a preceding engine\n"
            f"  pass is not supported. Use `python run_nightly.py --mode {prod_mode}`."
        )
    engine_html = template_path.read_text(encoding="utf-8")

    # Load converted data
    df = _load_converted_df(prod_mode)
    bt_idx = _load_book_targets_index(prod_mode)
    sector_book = _load_sector_book_targets(prod_mode)
    lock = _load_adapter_lock()
    snapshot = _compute_snapshot(df)
    monthly = _compute_monthly_grid(df)
    spy_monthly = _compute_spy_monthly_grid(df)
    today, tomorrow = _compute_net_today_and_tomorrow(df, bt_idx, sector_book, lock, prod_mode)
    nav = _mste_nav_today()
    _archive_tomorrow(tomorrow, df, prod_mode)

    # Patches (in order; later patches operate on earlier output)
    patched = engine_html
    patched = _patch_holdings_table(patched, today, tomorrow, nav, df=df, prod_mode=prod_mode)
    patched = _patch_snapshot_section(patched, snapshot)
    patched = _patch_monthly_grid(patched, monthly, spy_monthly)
    # v8.18.4 fix round 3 (2026-11-19): charts rendered ONLY via engine
    # plot_* functions on the reshaped converted frame (same figsize / panel
    # layout as the audit twins, MR/BH markers preserved). The publisher no
    # longer writes any chart PNG itself — matches v8.17.6 where the email
    # and daily_report.html embedded zero <img> tags.
    engine_charts_ok = _render_engine_charts(df, prod_mode)
    chart_pngs = {}  # no inline/CID images — v8.17.6 convention
    patched = _patch_charts(patched)
    patched = _inject_parity_line(patched)
    patched = _patch_balance_cells(patched)
    patched = _patch_footer(patched, mode=prod_mode)

    # v8.18.4 fix (2026-11-19): write-destination routing.
    # Production mode → outputs/daily_report.html (+ daily_email.eml).
    # Non-prod mode   → outputs/audit/<mode>/daily_report.html only.
    if is_production:
        out_root = OUTPUTS
    else:
        out_root = OUTPUTS / "audit" / prod_mode
        out_root.mkdir(parents=True, exist_ok=True)
    rep_path = out_root / "daily_report.html"
    rep_path.write_text(patched, encoding="utf-8")

    # v8.18.4 fix round 3 (2026-11-19): v8.17.6-style email build.
    # Subject: "Multi-Strategy Quant Engine — <Mode> — <Date>".
    # Body: HTML only (matches engine's native daily_email.html — zero image
    # attachments, zero CIDs — charts are separate PNGs on disk).
    # v8.18.4 fix round 4 (2026-11-19): Python's default EmailMessage header
    # encoder encodes only the non-ASCII chunk (" — Aggressive — ") as an
    # RFC-2047 encoded-word, then folds. The trailing space between the
    # encoded "—" and the following ASCII "November" gets eaten on decode
    # — produces "Aggressive —November 18". Fix: use SMTPUTF8 policy so the
    # em-dashes stay as UTF-8 bytes (no encoded-word, no fold-eats-space).
    import email.message, email.policy
    msg = email.message.EmailMessage(policy=email.policy.SMTPUTF8)
    date_str_eml = pd.Timestamp(df["date"].iloc[-1]).strftime("%B %d, %Y")
    msg["Subject"] = (
        "Multi-Strategy Quant Engine — "
        + prod_mode.capitalize()
        + " — "
        + date_str_eml
    )
    msg["From"] = "bse-engine@bel-sogno.local"
    msg["To"]   = "operator@bel-sogno.local"
    msg.set_content("This message requires an HTML-capable mail client.")
    msg.add_alternative(patched, subtype="html")
    eml_path = out_root / "daily_email.eml"
    eml_path.write_bytes(msg.as_bytes())

    # v8.18.16 Amendment 1 (2026-11-24): also write daily_email.html as a
    # standalone HTML copy of the email body (operator-readable without an
    # MTA). Mirrors what the engine used to write before the v8.17.6 strip.
    eml_html_path = out_root / "daily_email.html"
    eml_html_path.write_text(patched, encoding="utf-8")

    # v8.18.4 fix (2026-11-19): for non-production runs, we ONLY touched
    # outputs/audit/<mode>/. For production, enforce "one and only one"
    # top-level daily_report / daily_email.
    if is_production:
        for dup in (
            # v8.18.16 Amendment 1: daily_email.html is now EXPECTED and
            # written explicitly above; it must NOT be auto-deleted.
            "daily_report_aggressive.html", "daily_report_moderate.html",
            "daily_email_aggressive.eml", "daily_email_moderate.eml",
            "daily_email_aggressive.html", "daily_email_moderate.html",
        ):
            p = OUTPUTS / dup
            if p.exists():
                try: p.unlink()
                except Exception: pass

        # v8.18.9 round 4 (2026-11-20): top-level tearsheet.html is now the
        # CONVERTED tearsheet (built by _render_engine_charts via
        # engine.generate_tearsheet on the reshaped frame). The sector
        # tearsheet lives in outputs/audit/<prod>/tearsheet.html, moved
        # there by run_nightly's engine_outputs list BEFORE the publisher
        # runs. No move here — the top-level file IS the converted one.

    return rep_path


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="v8.18.4 index publisher")
    ap.add_argument("--mode", default=None, help="production mode override (defaults to locks/production_mode.json)")
    args = ap.parse_args()
    p = build(args.mode)
    print(f"[index_publisher v8.18.9] wrote {p}")
