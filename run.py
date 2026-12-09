"""JGR SPY Elite — run a lock on Norgate as-traded SPY, Basis H, 0 bp.

Usage:  python run.py --lock dave_50_50     (standing backup; no lock file read)
        python run.py --lock smooth         (retired v0.2)
        python run.py --lock smooth_sized   (retired v0.2)
"""
from __future__ import annotations
import argparse, json, sys, os, math
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Load retune engine from Research tree
RETUNE = Path(r"C:\BelSogno\Research\elite_program\retune")
sys.path.insert(0, str(RETUNE / "launcher"))
sys.path.insert(0, str(RETUNE))
sys.path.insert(0, str(RETUNE.parent))
sys.path.insert(0, str(RETUNE.parent / "EliteBH"))

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from engine import DEFAULT_SETTINGS, run_backtest
from elite_basis import load_norgate_bars, load_spy_tr_norgate, load_cash_tr_series


def _metrics_window(eq: pd.Series, daily: pd.DataFrame, start: str, label: str):
    """Compute window metrics on equity series."""
    e = eq.copy(); e.index = pd.to_datetime(e.index); e = e[e.index >= start]
    if len(e) < 10: return None
    yrs = (e.index[-1] - e.index[0]).days / 365.25
    cagr = (e.iloc[-1] / e.iloc[0]) ** (1/yrs) - 1
    peak = e.cummax(); dd = e / peak - 1
    maxdd = float(dd.min()); mdd_date = dd.idxmin()
    rr = e.pct_change().dropna()
    sh = rr.mean() / rr.std() * math.sqrt(252) if rr.std() > 0 else 0.0
    vol_ann = float(rr.std() * math.sqrt(252) * 100)
    worst_day = float(rr.min() * 100)
    worst_day_date = str(rr.idxmin().date())
    # worst month
    monthly_r = (1 + rr).groupby([rr.index.year, rr.index.month]).prod() - 1
    worst_month = float(monthly_r.min() * 100)
    def eps(x):
        in_dd = False; c = 0
        for v in dd.values:
            if v < -x:
                if not in_dd: c += 1; in_dd = True
            if v >= -0.001: in_dd = False
        return c
    # Exposure stats
    d = daily.copy(); d.index = pd.to_datetime(d.index); d = d[d.index >= start]
    avg_exp = float(d["total_exposure_pct"].mean())
    to_in = d["trendorp_in"].astype(bool); mr_in = d["mr_in"].astype(bool)
    share_out = float(((~to_in) & (~mr_in)).mean() * 100)
    share_one = float((to_in ^ mr_in).mean() * 100)
    share_both = float((to_in & mr_in).mean() * 100)
    return {
        "window": label,
        "cagr_pct": cagr * 100, "maxdd_pct": maxdd * 100, "maxdd_date": str(mdd_date.date()),
        "calmar": cagr / abs(maxdd) if maxdd != 0 else 0.0,
        "sharpe": sh, "vol_ann_pct": vol_ann,
        "worst_day_pct": worst_day, "worst_day_date": worst_day_date,
        "worst_month_pct": worst_month,
        "ep3": eps(0.03), "ep5": eps(0.05), "ep8": eps(0.08), "ep10": eps(0.10),
        "avg_exposure_pct": avg_exp,
        "share_days_out_pct": share_out,
        "share_days_one_in_pct": share_one,
        "share_days_both_in_pct": share_both,
    }


def _dd_episodes(eq: pd.Series, min_depth=0.03):
    """Find drawdown episodes deeper than min_depth; return as DataFrame."""
    e = eq.copy(); e.index = pd.to_datetime(e.index)
    peak = e.cummax(); dd = e / peak - 1
    rows = []; in_dd = False; start_date = None; trough_date = None; min_dd = 0.0
    for date, val in dd.items():
        if val < -0.001:
            if not in_dd:
                in_dd = True; start_date = date; min_dd = val; trough_date = date
            else:
                if val < min_dd: min_dd = val; trough_date = date
        else:
            if in_dd and abs(min_dd) >= min_depth:
                rows.append({"peak_date": start_date, "trough_date": trough_date,
                              "recovery_date": date, "depth_pct": min_dd * 100,
                              "days_to_trough": (trough_date - start_date).days,
                              "days_to_recover": (date - trough_date).days})
            in_dd = False
    # Trailing drawdown (still open)
    if in_dd and abs(min_dd) >= min_depth:
        rows.append({"peak_date": start_date, "trough_date": trough_date,
                      "recovery_date": None, "depth_pct": min_dd * 100,
                      "days_to_trough": (trough_date - start_date).days,
                      "days_to_recover": None})
    return pd.DataFrame(rows)


def _annual_table(eq_elite: pd.Series, eq_spy: pd.Series, daily: pd.DataFrame, start: str):
    """Annual: Elite ret, Elite worst DD within year, SPY TR, SPY worst DD, avg exp, share days fully invested."""
    elite = eq_elite.copy(); elite.index = pd.to_datetime(elite.index); elite = elite[elite.index >= start]
    spy = eq_spy.copy(); spy.index = pd.to_datetime(spy.index); spy = spy[spy.index >= start]
    d = daily.copy(); d.index = pd.to_datetime(d.index); d = d[d.index >= start]
    rows = []
    for y, g in elite.groupby(elite.index.year):
        if len(g) < 2: continue
        ret_e = (g.iloc[-1] / g.iloc[0] - 1) * 100
        peak = g.cummax(); dd_y = (g / peak - 1).min()
        # SPY same year
        spy_y = spy[spy.index.year == y]
        if len(spy_y) >= 2:
            ret_spy = (spy_y.iloc[-1] / spy_y.iloc[0] - 1) * 100
            peak_s = spy_y.cummax(); dd_s = (spy_y / peak_s - 1).min()
        else:
            ret_spy = None; dd_s = None
        d_y = d[d.index.year == y]
        avg_exp_y = float(d_y["total_exposure_pct"].mean()) if len(d_y) else None
        fully_inv_y = float((d_y["total_exposure_pct"] >= 99.5).mean() * 100) if len(d_y) else None
        rows.append({"year": int(y),
                      "elite_return_pct": ret_e, "elite_maxdd_pct": float(dd_y) * 100,
                      "spy_return_pct": ret_spy, "spy_maxdd_pct": float(dd_s) * 100 if dd_s is not None else None,
                      "avg_exposure_pct": avg_exp_y, "share_days_fully_invested_pct": fully_inv_y})
    return pd.DataFrame(rows).set_index("year")


def _build_trades_csv(res, daily: pd.DataFrame):
    """Build trades.csv from the engine's signal lists (Trend ORP + Mean Reversion)."""
    rows = []
    for sig in res.trendorp_signals:
        if not sig.entry_date: continue
        entry_price = sig.entry_level
        exit_price = sig.exit_level
        exit_date = sig.exit_date
        bars_held = sig.bars_held
        if exit_price is not None and entry_price:
            ret_pct = (exit_price / entry_price - 1) * 100
        else:
            ret_pct = None
        rows.append({"strategy": "Trend ORP", "entry_date": sig.entry_date, "entry_price": entry_price,
                      "exit_date": exit_date, "exit_price": exit_price, "size_pct_book": 50.0,
                      "return_pct": ret_pct, "bars_held": bars_held,
                      "exit_reason": sig.exit_reason})
    for sig in res.mr_signals:
        if not sig.entry_date: continue
        entry_price = sig.entry_level
        exit_price = sig.exit_level
        exit_date = sig.exit_date
        bars_held = sig.bars_held
        if exit_price is not None and entry_price:
            ret_pct = (exit_price / entry_price - 1) * 100
        else:
            ret_pct = None
        rows.append({"strategy": "Mean Reversion", "entry_date": sig.entry_date, "entry_price": entry_price,
                      "exit_date": exit_date, "exit_price": exit_price, "size_pct_book": 50.0,
                      "return_pct": ret_pct, "bars_held": bars_held,
                      "exit_reason": sig.exit_reason})
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("entry_date").reset_index(drop=True)
    return df


def _make_equity_chart(path, eq_elite: pd.Series, eq_spy: pd.Series, start: str, title: str):
    """Two-line equity chart with MaxDD in legend. Log scale."""
    e = eq_elite.copy(); e.index = pd.to_datetime(e.index); e = e[e.index >= start]
    s = eq_spy.copy(); s.index = pd.to_datetime(s.index); s = s[s.index >= start]
    # Normalize SPY to same start as Elite
    if len(s) and len(e):
        s = s * (e.iloc[0] / s.iloc[0])
    def _mdd(series):
        peak = series.cummax(); return float((series/peak - 1).min())
    mdd_e = _mdd(e) * 100; mdd_s = _mdd(s) * 100
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(e.index, e, color="#1f4e79", lw=1.4, label=f"SPY Elite (MaxDD {mdd_e:+.2f}%)")
    ax.plot(s.index, s, color="#777777", lw=1.0, label=f"S&P 500 (MaxDD {mdd_s:+.2f}%)")
    ax.set_yscale("log")
    ax.set_title(title); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def _make_drawdown_chart(path, eq_elite: pd.Series, eq_spy: pd.Series, start: str, title: str):
    e = eq_elite.copy(); e.index = pd.to_datetime(e.index); e = e[e.index >= start]
    s = eq_spy.copy(); s.index = pd.to_datetime(s.index); s = s[s.index >= start]
    dd_e = (e / e.cummax() - 1) * 100
    dd_s = (s / s.cummax() - 1) * 100
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(dd_e.index, dd_e, color="#1f4e79", lw=1.2, label=f"SPY Elite (MaxDD {dd_e.min():+.2f}%)")
    ax.plot(dd_s.index, dd_s, color="#777777", lw=1.0, label=f"S&P 500 (MaxDD {dd_s.min():+.2f}%)")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_title(title); ax.set_ylabel("Drawdown %"); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def _make_annual_chart(path, annual_df: pd.DataFrame):
    years = annual_df.index.values
    elite = annual_df["elite_return_pct"].values
    spy = annual_df["spy_return_pct"].values
    x = np.arange(len(years))
    w = 0.4
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.bar(x - w/2, elite, w, color="#1f4e79", label="SPY Elite", edgecolor="black", lw=0.4)
    ax.bar(x + w/2, spy, w, color="#777777", label="S&P 500", edgecolor="black", lw=0.4)
    ax.set_xticks(x); ax.set_xticklabels(years)
    ax.axhline(0, color="black", lw=0.5); ax.set_ylabel("Annual return %")
    ax.set_title("Annual returns — SPY Elite vs S&P 500 (2007-latest)")
    ax.legend(); ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def _make_year_chart(path, year: int, eq_elite: pd.Series, eq_spy: pd.Series, daily: pd.DataFrame):
    e = eq_elite.copy(); e.index = pd.to_datetime(e.index); e = e[e.index.year == year]
    s = eq_spy.copy(); s.index = pd.to_datetime(s.index); s = s[s.index.year == year]
    if len(e) < 2:
        return False
    s = s * (e.iloc[0] / s.iloc[0])
    dd_e = (e / e.cummax() - 1) * 100
    dd_s = (s / s.cummax() - 1) * 100
    d = daily.copy(); d.index = pd.to_datetime(d.index); d = d[d.index.year == year]
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 9), sharex=True,
                                            gridspec_kw={"height_ratios": [2, 1, 1]})
    ax1.plot(e.index, e, color="#1f4e79", lw=1.3, label=f"SPY Elite ({(e.iloc[-1]/e.iloc[0]-1)*100:+.2f}%)")
    ax1.plot(s.index, s, color="#777777", lw=1.0, label=f"S&P 500 ({(s.iloc[-1]/s.iloc[0]-1)*100:+.2f}%)")
    ax1.set_title(f"SPY Elite vs S&P 500 — {year}"); ax1.legend(); ax1.grid(True, alpha=0.3)
    ax1.set_ylabel("Equity")
    ax2.plot(dd_e.index, dd_e, color="#1f4e79", lw=1.0, label="SPY Elite")
    ax2.plot(dd_s.index, dd_s, color="#777777", lw=1.0, label="S&P 500")
    ax2.axhline(0, color="black", lw=0.4); ax2.set_ylabel("Drawdown %"); ax2.legend(); ax2.grid(True, alpha=0.3)
    ax3.step(d.index, d["total_exposure_pct"], where="post", color="#b02a2a", lw=0.9)
    ax3.set_yticks([0, 50, 100]); ax3.set_ylim(-5, 105)
    ax3.set_ylabel("Exposure %"); ax3.set_xlabel("Date"); ax3.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()
    return True


def _sizing_table_from_grid(out_dir: Path):
    """Pull sizing_grid_2007.csv for dave candidate; return (mr, to) → metrics for the spec points."""
    src = Path(r"C:\BelSogno\Research\elite_program\retune\picks\1_dave\sizing_grid_2007.csv")
    if not src.exists():
        return pd.DataFrame()
    df = pd.read_csv(src)
    points = [(40, 40), (40, 75), (50, 50), (50, 100), (60, 60), (75, 75), (100, 100)]
    rows = []
    for mr, to in points:
        sub = df[(df["a"] == mr) & (df["b"] == to) & (df["window"] == "2007-latest")]
        if len(sub) == 0: continue
        r = sub.iloc[0]
        rows.append({"mr_share_pct": mr, "to_share_pct": to,
                      "cagr_pct": float(r["cagr_pct"]), "maxdd_pct": float(r["maxdd_pct"]),
                      "calmar": float(r["calmar"]), "avg_exposure_pct": float(r.get("avg_exp_pct", 0))})
    return pd.DataFrame(rows)


def run_dave_50_50():
    """094 Part 2 — build the full output set for Dave 50/50 no Bear Hunter."""
    out = HERE / "outputs" / "dave_50_50"
    out.mkdir(parents=True, exist_ok=True)
    print(f"[JGR] running dave_50_50 (engine defaults, mr=50 to=50, BH off) ...")

    bars = load_norgate_bars()
    spy_tr = load_spy_tr_norgate()
    bil_tr, shy_tr = load_cash_tr_series()

    settings = {**DEFAULT_SETTINGS, "mr_share_pct": 50, "to_share_pct": 50}
    res = run_backtest(settings, bars, spy_tr, bil_tr, shy_tr,
                        cost_bp_per_side=0.0, include_bh=False, vix=None)
    daily = res.daily.copy(); daily.index = pd.to_datetime(daily.index)
    daily["total_exposure_pct"] = (daily["invested_eod"] / daily["equity_H"]).clip(lower=0) * 100
    daily["daily_return"] = daily["equity_H"].pct_change().fillna(0)
    daily["spy_open"] = pd.Series(bars.set_index(pd.to_datetime(bars["date"]))["open"].astype(float).values,
                                     index=pd.to_datetime(bars["date"])).reindex(daily.index)
    daily["spy_close"] = pd.Series(bars.set_index(pd.to_datetime(bars["date"]))["close"].astype(float).values,
                                      index=pd.to_datetime(bars["date"])).reindex(daily.index)

    # 1. daily_results.csv
    cols_out = ["spy_open", "spy_close", "trendorp_in", "mr_in", "total_exposure_pct",
                 "daily_return", "equity_H", "invested_eod", "cash_eod", "equity_D"]
    cols_out = [c for c in cols_out if c in daily.columns]
    daily[cols_out].to_csv(out / "daily_results.csv")

    # 2. trades.csv
    trades = _build_trades_csv(res, daily)
    trades.to_csv(out / "trades.csv", index=False)

    # Build SPY TR equity aligned to daily
    spy_aligned = spy_tr.reindex(daily.index).ffill()
    spy_eq = spy_aligned / spy_aligned.iloc[0]
    eq_elite = daily["equity_H"]

    # 3. metrics.json — 3 windows
    metrics = {}
    for start, label in [("2000-01-03", "2000-latest"), ("2007-01-01", "2007-latest"), ("2016-01-01", "2016-latest")]:
        m = _metrics_window(eq_elite, daily, start, label)
        if m:
            m["n_trendorp"] = res.n_trendorp
            m["n_mr"] = res.n_mr
            metrics[label] = m
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))

    # 4. annual_returns.csv — enriched
    annual_df = _annual_table(eq_elite, spy_eq, daily, "2007-01-01")
    annual_df.to_csv(out / "annual_returns.csv")

    # 5. monthly_returns.csv — year × month grid
    r_2007 = eq_elite[eq_elite.index >= "2007-01-01"].pct_change().fillna(0)
    monthly = (1 + r_2007).groupby([r_2007.index.year, r_2007.index.month]).prod() - 1
    monthly_tbl = monthly.unstack().mul(100).round(2)
    if monthly_tbl.shape[1] <= 12:
        monthly_tbl.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][:monthly_tbl.shape[1]]
    monthly_tbl.to_csv(out / "monthly_returns.csv")

    # 6. drawdown_episodes.csv — every episode >=3%
    ep_df = _dd_episodes(eq_elite[eq_elite.index >= "2007-01-01"], min_depth=0.03)
    ep_df = ep_df.sort_values("depth_pct")
    ep_df.to_csv(out / "drawdown_episodes.csv", index=False)

    # 7. Charts
    _make_equity_chart(out / "equity_curve.png", eq_elite, spy_eq, "2007-01-01",
                        "SPY Elite vs S&P 500 — equity (Basis H, 0 bp, 2007-latest, log scale)")
    _make_equity_chart(out / "equity_curve_2000.png", eq_elite, spy_eq, "2000-01-03",
                        "SPY Elite vs S&P 500 — equity (Basis H, 0 bp, 2000-latest, log scale)")
    _make_drawdown_chart(out / "drawdown.png", eq_elite, spy_eq, "2007-01-01",
                          "SPY Elite vs S&P 500 — drawdown (2007-latest)")
    _make_annual_chart(out / "annual_returns.png", annual_df)
    for y in [2008, 2018, 2020, 2022, 2026]:
        _make_year_chart(out / f"year_{y}.png", y, eq_elite, spy_eq, daily)

    # Sizing table (from retune picks)
    sizing_df = _sizing_table_from_grid(out)
    if len(sizing_df):
        sizing_df.to_csv(out / "sizing_table.csv", index=False)

    # 8. next_session.json
    last = daily.iloc[-1]
    prev = daily.iloc[-2]
    next_session = {
        "as_of": str(daily.index[-1].date()),
        "lock": "dave_50_50",
        "trendorp_in_position": bool(last.get("trendorp_in", False)),
        "mr_in_position": bool(last.get("mr_in", False)),
        "target_exposure_pct": float(last["total_exposure_pct"]),
        "trendorp_changes_next_open": bool(last.get("trendorp_in", False) != prev.get("trendorp_in", False)),
        "mr_changes_next_open": bool(last.get("mr_in", False) != prev.get("mr_in", False)),
        "note": "Standard Elite rule: if a sleeve's exit signal fires at close, it exits at next open. If an entry signal fires, Mean Reversion enters at next open; Trend ORP enters on the next-day limit.",
    }
    (out / "next_session.json").write_text(json.dumps(next_session, indent=2, default=str))

    # 9. report.html
    def _ann_rows_html():
        rows = []
        for y, r in annual_df.iterrows():
            rows.append(f"<tr><td>{int(y)}</td><td>{r['elite_return_pct']:+.2f}%</td>"
                         f"<td>{r['elite_maxdd_pct']:+.2f}%</td>"
                         f"<td>{r['spy_return_pct']:+.2f}%</td>"
                         f"<td>{r['spy_maxdd_pct']:+.2f}%</td>"
                         f"<td>{r['avg_exposure_pct']:.1f}%</td>"
                         f"<td>{r['share_days_fully_invested_pct']:.1f}%</td></tr>")
        return "\n".join(rows)
    def _ep_rows_html():
        rows = []
        for _, r in ep_df.head(10).iterrows():
            rows.append(f"<tr><td>{str(r['peak_date'])[:10]}</td><td>{str(r['trough_date'])[:10]}</td>"
                         f"<td>{str(r['recovery_date'])[:10] if r['recovery_date'] is not None and str(r['recovery_date']) != 'None' else '(open)'}</td>"
                         f"<td>{r['depth_pct']:+.2f}%</td>"
                         f"<td>{int(r['days_to_trough']) if pd.notna(r['days_to_trough']) else '-'}</td>"
                         f"<td>{int(r['days_to_recover']) if pd.notna(r['days_to_recover']) else '-'}</td></tr>")
        return "\n".join(rows)
    def _sizing_rows_html():
        if len(sizing_df) == 0:
            return "<tr><td colspan=5>Sizing table not available</td></tr>"
        rows = []
        for _, r in sizing_df.iterrows():
            rows.append(f"<tr><td>{int(r['mr_share_pct'])}/{int(r['to_share_pct'])}</td>"
                         f"<td>{r['cagr_pct']:+.2f}%</td>"
                         f"<td>{r['maxdd_pct']:+.2f}%</td>"
                         f"<td>{r['calmar']:.2f}</td>"
                         f"<td>{r['avg_exposure_pct']:.1f}%</td></tr>")
        return "\n".join(rows)

    m07 = metrics.get("2007-latest", {}); m00 = metrics.get("2000-latest", {}); m16 = metrics.get("2016-latest", {})
    next_line = (
        f"For the next session: Trend ORP is "
        f"{'IN POSITION' if next_session['trendorp_in_position'] else 'OUT'}; "
        f"Mean Reversion is "
        f"{'IN POSITION' if next_session['mr_in_position'] else 'OUT'}; "
        f"target exposure {next_session['target_exposure_pct']:.1f}%. "
        f"{'Trend ORP changes at the next open. ' if next_session['trendorp_changes_next_open'] else ''}"
        f"{'Mean Reversion changes at the next open.' if next_session['mr_changes_next_open'] else ''}"
    )
    year_imgs = "".join(f"<img src='year_{y}.png' style='max-width:100%'><br>" for y in [2008, 2018, 2020, 2022, 2026]
                         if (out / f"year_{y}.png").exists())

    html = f"""<!doctype html><html><head><meta charset='utf-8'><title>SPY Elite — Dave Johnson 50/50 (backup)</title>
<style>
body{{font-family:sans-serif;max-width:1100px;margin:30px auto;padding:20px;line-height:1.5}}
table{{border-collapse:collapse;margin:10px 0}}
td,th{{padding:6px 12px;border:1px solid #ccc;text-align:right}}
th:first-child,td:first-child{{text-align:left}}
h2{{margin-top:30px;border-bottom:1px solid #eee;padding-bottom:4px}}
.next{{background:#f5f0e1;border-left:4px solid #a37400;padding:12px;margin:15px 0}}
.status{{background:#eaf3ea;border-left:4px solid #2d6a2d;padding:12px;margin:15px 0}}
</style></head>
<body>
<h1>SPY Elite — Dave Johnson's untouched settings, 50/50 (standing backup)</h1>
<p class='status'>Status: standing backup version. Trend ORP and Mean Reversion each sized at 50% of equity (Dave's dynamic 50/50 rule). Bear Hunter OFF. No borrowing. Basis H, Norgate SPY, costs 0 bp.</p>
<p class='next'><b>Next session:</b> {next_line}</p>
<h2>Headline figures</h2>
<table>
<tr><th>Window</th><th>CAGR</th><th>MaxDD</th><th>Calmar</th><th>Sharpe</th><th>Volatility (ann.)</th><th>Worst day</th></tr>
<tr><td>2000 to latest</td><td>{m00.get('cagr_pct',0):+.2f}%</td><td>{m00.get('maxdd_pct',0):+.2f}%</td><td>{m00.get('calmar',0):.2f}</td><td>{m00.get('sharpe',0):.2f}</td><td>{m00.get('vol_ann_pct',0):.1f}%</td><td>{m00.get('worst_day_pct',0):+.2f}%</td></tr>
<tr><td>2007 to latest</td><td>{m07.get('cagr_pct',0):+.2f}%</td><td>{m07.get('maxdd_pct',0):+.2f}%</td><td>{m07.get('calmar',0):.2f}</td><td>{m07.get('sharpe',0):.2f}</td><td>{m07.get('vol_ann_pct',0):.1f}%</td><td>{m07.get('worst_day_pct',0):+.2f}%</td></tr>
<tr><td>2016 to latest</td><td>{m16.get('cagr_pct',0):+.2f}%</td><td>{m16.get('maxdd_pct',0):+.2f}%</td><td>{m16.get('calmar',0):.2f}</td><td>{m16.get('sharpe',0):.2f}</td><td>{m16.get('vol_ann_pct',0):.1f}%</td><td>{m16.get('worst_day_pct',0):+.2f}%</td></tr>
</table>
<h2>Exposure breakdown (2007-latest)</h2>
<table>
<tr><th>Average exposure</th><th>Days out</th><th>Days with one strategy in</th><th>Days with both in</th></tr>
<tr><td>{m07.get('avg_exposure_pct',0):.1f}%</td><td>{m07.get('share_days_out_pct',0):.1f}%</td><td>{m07.get('share_days_one_in_pct',0):.1f}%</td><td>{m07.get('share_days_both_in_pct',0):.1f}%</td></tr>
</table>
<p>Trade counts 1993-latest on Norgate: Trend ORP {res.n_trendorp} trades, Mean Reversion {res.n_mr} trades. Vendor's own bars for reference: Trend ORP 2342, Mean Reversion 766.</p>

<h2>Annual results — SPY Elite vs S&P 500</h2>
<table>
<tr><th>Year</th><th>Elite return</th><th>Elite worst DD</th><th>S&P 500 return</th><th>S&P 500 worst DD</th><th>Avg exposure</th><th>Days fully invested</th></tr>
{_ann_rows_html()}
</table>

<h2>Ten worst drawdown episodes (2007-latest, deeper than 3%)</h2>
<table>
<tr><th>Peak</th><th>Trough</th><th>Recovery</th><th>Depth</th><th>Days to trough</th><th>Days to recover</th></tr>
{_ep_rows_html()}
</table>

<h2>Sizing table — if the shares were different (2007-latest, same signals)</h2>
<table>
<tr><th>MR / Trend share</th><th>CAGR</th><th>MaxDD</th><th>Calmar</th><th>Avg exposure</th></tr>
{_sizing_rows_html()}
</table>
<p>From the Part C sizing grid on this candidate (retune/picks/1_dave/sizing_grid_2007.csv). The 50/50 row is the standing backup; the other rows are reference only. None of them is in use.</p>

<h2>Charts</h2>
<p>Equity curve (2007-latest, log scale) — two lines, Elite and S&P 500, each with its own max drawdown in the legend:</p>
<img src='equity_curve.png' style='max-width:100%'><br><br>
<p>Equity curve (2000-latest, log scale):</p>
<img src='equity_curve_2000.png' style='max-width:100%'><br><br>
<p>Drawdown (2007-latest):</p>
<img src='drawdown.png' style='max-width:100%'><br><br>
<p>Annual returns (2007-latest):</p>
<img src='annual_returns.png' style='max-width:100%'><br><br>
<h3>Year-by-year panels (crisis years + current year)</h3>
{year_imgs}

<h2>Files</h2>
<ul>
<li><a href='daily_results.csv'>daily_results.csv</a> — full history, daily</li>
<li><a href='trades.csv'>trades.csv</a> — every trade, both strategies</li>
<li><a href='metrics.json'>metrics.json</a> — 2000/2007/2016-latest windows</li>
<li><a href='annual_returns.csv'>annual_returns.csv</a></li>
<li><a href='monthly_returns.csv'>monthly_returns.csv</a></li>
<li><a href='drawdown_episodes.csv'>drawdown_episodes.csv</a></li>
<li><a href='sizing_table.csv'>sizing_table.csv</a></li>
<li><a href='next_session.json'>next_session.json</a></li>
</ul>
</body></html>
"""
    (out / "report.html").write_text(html, encoding="utf-8")
    print(f"[JGR] wrote {out}")
    print(f"       2007-latest: CAGR {m07.get('cagr_pct',0):+.2f}%  MaxDD {m07.get('maxdd_pct',0):+.2f}%  Calmar {m07.get('calmar',0):.2f}")
    print(f"       2016-latest: CAGR {m16.get('cagr_pct',0):+.2f}%  MaxDD {m16.get('maxdd_pct',0):+.2f}%")
    return {"metrics": metrics, "annual_df": annual_df, "ep_df": ep_df, "trades": trades,
             "n_trendorp": res.n_trendorp, "n_mr": res.n_mr, "daily": daily, "res": res}


def run_lock(lock_name: str):
    """Legacy path for retired locks."""
    if lock_name == "dave_50_50":
        return run_dave_50_50()
    lock_path = HERE / "locks" / f"{lock_name}.json"
    if not lock_path.exists():
        print(f"ERROR: {lock_path} not found")
        sys.exit(2)
    lock = json.load(open(lock_path))
    settings = lock["settings"]
    include_bh = bool(lock.get("include_bh", True))
    out = HERE / "outputs" / lock_name
    out.mkdir(parents=True, exist_ok=True)
    print(f"[JGR] running {lock_name}  include_bh={include_bh} (retired v0.2 lock) ...")
    bars = load_norgate_bars()
    spy_tr = load_spy_tr_norgate()
    bil_tr, shy_tr = load_cash_tr_series()
    v = None
    if include_bh:
        import norgatedata as nd
        v = nd.price_timeseries(symbol="$VIX",
                                 stock_price_adjustment_setting=nd.StockPriceAdjustmentType.NONE,
                                 padding_setting=nd.PaddingType.NONE,
                                 start_date="1993-01-29", end_date="2026-12-31",
                                 timeseriesformat="pandas-dataframe")["Close"].astype(float)
        v.index = pd.to_datetime(v.index)
    res = run_backtest(settings, bars, spy_tr, bil_tr, shy_tr,
                        cost_bp_per_side=0.0, include_bh=include_bh, vix=v)
    eq_col = "equity_H_plus_BH" if "equity_H_plus_BH" in res.daily.columns else "equity_H"
    daily = res.daily.copy()
    daily.index = pd.to_datetime(daily.index)
    daily["total_exposure_pct"] = (daily["invested_eod"] / daily[eq_col]).clip(lower=0) * 100
    daily.to_csv(out / "daily_results.csv")
    sub = daily[eq_col][daily.index >= "2007-01-01"]
    r = sub.pct_change().fillna(0)
    monthly = (1 + r).groupby([sub.index.year, sub.index.month]).prod() - 1
    monthly_df = monthly.unstack().mul(100).round(2)
    if monthly_df.shape[1] <= 12:
        monthly_df.columns = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"][:monthly_df.shape[1]]
    monthly_df.to_csv(out / "monthly_returns.csv")
    print(f"[JGR] wrote {out} (retired)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", required=True)
    args = ap.parse_args()
    run_lock(args.lock)
