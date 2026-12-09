"""ultimate_charts.py — engine-style 4-series chart set for ULTIMATE.

Four series on every curve chart (fixed colors, ULTIMATE heaviest):
  ULTIMATE (50/50 combined) — #1f4e79 (navy)
  Multi-Strategy (V87 Aggr)   — #2e7d32 (dark green)
  SPY Forecast (V1)           — #c62828 (dark red)
  SPY (S&P 500 TR)            — #666666 (grey dashed)

Charts produced (all PNG in charts/):
  equity_curve.png            — full sample log-scale 4-line
  drawdown.png                — full sample running DD 4-line
  trailing_1year_equity.png   — TTM 1-year 4-line
  trailing_3year_equity.png   — TTM 3-year 4-line
  annual_returns.png          — grouped bars per year, 4 series
  year_YYYY.png               — equity + drawdown per calendar year, 4-line
  monthly_heatmap.png         — ULT monthly net %
  tearsheet.png               — 4-column metric table (engine metric rows)

Leg-identity invariant: each plotted leg equity series == production
backtest-of-record series to 1e-9 at every bar. Enforced in ultimate_harness.py.
"""
from __future__ import annotations
import os, sys
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception: pass

COL_ULT  = "#1f4e79"   # navy
COL_ENG  = "#2e7d32"   # dark green
COL_FCST = "#c62828"   # dark red
COL_SPY  = "#666666"   # grey

LW_ULT = 2.0; LW_LEG = 1.3; LW_SPY = 1.0


def apply_house_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 14, "axes.titleweight": "bold",
        "axes.labelsize": 12, "axes.labelweight": "bold",
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 14, "figure.titleweight": "bold",
        "axes.edgecolor": "#333333", "axes.linewidth": 0.8,
    })


def eq(r: pd.Series) -> pd.Series:
    return (1 + r.fillna(0)).cumprod()


def dd(e: pd.Series) -> pd.Series:
    pk = e.cummax()
    return (e / pk - 1.0) * 100


def _plot_four_equity(ax, idx, r_ult, r_eng, r_fcst, r_spy, log=True):
    """Plot the four equity curves, normalized to 1 at idx[0]."""
    e_u = eq(r_ult.reindex(idx)); e_e = eq(r_eng.reindex(idx))
    e_f = eq(r_fcst.reindex(idx)); e_s = eq(r_spy.reindex(idx))
    ax.plot(idx, e_u, color=COL_ULT, linewidth=LW_ULT, label="ULTIMATE (50/50)", zorder=5)
    ax.plot(idx, e_e, color=COL_ENG, linewidth=LW_LEG, label="Multi-Strategy V87 Aggr", zorder=4)
    ax.plot(idx, e_f, color=COL_FCST, linewidth=LW_LEG, label="SPY Forecast V1", zorder=4)
    ax.plot(idx, e_s, color=COL_SPY, linewidth=LW_SPY, linestyle=":", label="SPY (S&P 500 TR)", zorder=3)
    if log: ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    return e_u, e_e, e_f, e_s


def _plot_four_dd(ax, idx, r_ult, r_eng, r_fcst, r_spy):
    e_u = eq(r_ult.reindex(idx)); e_e = eq(r_eng.reindex(idx))
    e_f = eq(r_fcst.reindex(idx)); e_s = eq(r_spy.reindex(idx))
    d_u = dd(e_u); d_e = dd(e_e); d_f = dd(e_f); d_s = dd(e_s)
    ax.plot(idx, d_u, color=COL_ULT, linewidth=LW_ULT, label="ULTIMATE", zorder=5)
    ax.plot(idx, d_e, color=COL_ENG, linewidth=LW_LEG, label="Multi-Strategy", zorder=4)
    ax.plot(idx, d_f, color=COL_FCST, linewidth=LW_LEG, label="SPY Forecast", zorder=4)
    ax.plot(idx, d_s, color=COL_SPY, linewidth=LW_SPY, linestyle=":", label="SPY", zorder=3)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("drawdown (%)"); ax.grid(True, alpha=0.3)
    return d_u, d_e, d_f, d_s


def _annotate_stats(ax, metrics, placement="top", y=0.98):
    """One-line stats band just above an axis. Kept small so we can clone the engine's
    'stats above equity pane' style without a dedicated extra axes."""
    txt = " · ".join(metrics)
    ax.set_title(ax.get_title() + "\n" + txt, fontsize=10, loc="left")


def render_equity_curve(out: Path, df: pd.DataFrame, r_ult, r_eng, r_fcst, r_spy,
                        version_footer: str):
    apply_house_style()
    idx = df.index
    fig = plt.figure(figsize=(13.5, 7.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1.2], left=0.07, right=0.93, top=0.88, bottom=0.10, hspace=0.25)
    ax1 = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1], sharex=ax1)
    e_u, e_e, e_f, e_s = _plot_four_equity(ax1, idx, r_ult, r_eng, r_fcst, r_spy, log=True)
    ax1.set_title(f"ULTIMATE — Full-Sample Equity Curve {idx[0].year}–{idx[-1].year} (log scale)", loc="left")
    ax1.legend(loc="upper left", frameon=False, ncol=4, bbox_to_anchor=(0.0, -0.02), bbox_transform=ax1.transAxes)
    # stats band above title
    def _cagr(e): return (e.iloc[-1] / e.iloc[0]) ** (365.25 / (e.index[-1] - e.index[0]).days) - 1
    def _mdd(e): return (e / e.cummax() - 1).min()
    stats = [
        f"ULT  CAGR {_cagr(e_u)*100:+.2f}%  MaxDD {_mdd(e_u)*100:+.2f}%",
        f"MS   CAGR {_cagr(e_e)*100:+.2f}%  MaxDD {_mdd(e_e)*100:+.2f}%",
        f"FC   CAGR {_cagr(e_f)*100:+.2f}%  MaxDD {_mdd(e_f)*100:+.2f}%",
        f"SPY  CAGR {_cagr(e_s)*100:+.2f}%  MaxDD {_mdd(e_s)*100:+.2f}%",
    ]
    fig.text(0.07, 0.92, "   ".join(stats), fontsize=9, family="monospace")
    _plot_four_dd(ax2, idx, r_ult, r_eng, r_fcst, r_spy)
    ax2.set_title("running drawdown (%)", loc="left", fontsize=10)
    fig.text(0.5, 0.02, version_footer, ha="center", fontsize=8, color="#666")
    plt.savefig(out, dpi=120); plt.close(fig)


def render_drawdown_full_sample(out: Path, df, r_ult, r_eng, r_fcst, r_spy, version_footer):
    apply_house_style()
    idx = df.index
    fig = plt.figure(figsize=(13.5, 5.5))
    gs = fig.add_gridspec(1, 1, left=0.07, right=0.93, top=0.85, bottom=0.14)
    ax = fig.add_subplot(gs[0])
    d_u, d_e, d_f, d_s = _plot_four_dd(ax, idx, r_ult, r_eng, r_fcst, r_spy)
    ax.set_title(f"ULTIMATE — Full-Sample Drawdown {idx[0].year}–{idx[-1].year} (net, o2o)", loc="left")
    ax.legend(loc="lower left", frameon=False, ncol=4)
    fig.text(0.5, 0.03, version_footer, ha="center", fontsize=8, color="#666")
    plt.savefig(out, dpi=120); plt.close(fig)


def render_trailing(out: Path, df, r_ult, r_eng, r_fcst, r_spy, years: int, version_footer):
    apply_house_style()
    end = df.index[-1]
    ws = end - pd.DateOffset(years=years)
    m = df.index >= ws
    idx = df.index[m]
    fig = plt.figure(figsize=(13.5, 7.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1.2], left=0.07, right=0.93, top=0.88, bottom=0.10, hspace=0.25)
    ax1 = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1], sharex=ax1)
    # Use arithmetic scale on trailing (engine does the same for ≤1yr); log for 3yr
    _plot_four_equity(ax1, idx, r_ult.loc[m], r_eng.loc[m], r_fcst.loc[m], r_spy.loc[m], log=(years >= 3))
    ax1.set_title(f"ULTIMATE — Trailing {years}-year Equity ({idx[0].date()} -> {idx[-1].date()})", loc="left")
    ax1.legend(loc="upper left", frameon=False, ncol=4)
    _plot_four_dd(ax2, idx, r_ult.loc[m], r_eng.loc[m], r_fcst.loc[m], r_spy.loc[m])
    ax2.set_title("running drawdown (%)", loc="left", fontsize=10)
    fig.text(0.5, 0.02, version_footer, ha="center", fontsize=8, color="#666")
    plt.savefig(out, dpi=120); plt.close(fig)


def render_year(out: Path, df, r_ult, r_eng, r_fcst, r_spy, year: int, version_footer):
    apply_house_style()
    m = df.index.year == year
    if m.sum() < 5: return False
    idx = df.index[m]
    fig = plt.figure(figsize=(13.5, 7.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1.2], left=0.07, right=0.93, top=0.88, bottom=0.10, hspace=0.25)
    ax1 = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1], sharex=ax1)
    _plot_four_equity(ax1, idx, r_ult.loc[m], r_eng.loc[m], r_fcst.loc[m], r_spy.loc[m], log=False)
    ax1.set_title(f"ULTIMATE — {year} ({idx[0].date()} -> {idx[-1].date()})", loc="left")
    ax1.legend(loc="upper left", frameon=False, ncol=4)
    _plot_four_dd(ax2, idx, r_ult.loc[m], r_eng.loc[m], r_fcst.loc[m], r_spy.loc[m])
    ax2.set_title("running drawdown (%)", loc="left", fontsize=10)
    fig.text(0.5, 0.02, version_footer, ha="center", fontsize=8, color="#666")
    plt.savefig(out, dpi=120); plt.close(fig)
    return True


def render_annual_returns(out: Path, df, r_ult, r_eng, r_fcst, r_spy, version_footer):
    apply_house_style()
    years = sorted(set(df.index.year))
    yr_ret = lambda r: [((1 + r[df.index.year == y]).prod() - 1) * 100 for y in years]
    u = yr_ret(r_ult); e = yr_ret(r_eng); f = yr_ret(r_fcst); s = yr_ret(r_spy)
    x = np.arange(len(years)); w = 0.2
    fig, ax = plt.subplots(figsize=(13.5, 5.5))
    ax.bar(x - 1.5 * w, u, w, color=COL_ULT, label="ULTIMATE (50/50)")
    ax.bar(x - 0.5 * w, e, w, color=COL_ENG, label="Multi-Strategy V87 Aggr")
    ax.bar(x + 0.5 * w, f, w, color=COL_FCST, label="SPY Forecast V1")
    ax.bar(x + 1.5 * w, s, w, color=COL_SPY, label="SPY (S&P 500 TR)")
    ax.set_xticks(x); ax.set_xticklabels([str(y) for y in years], rotation=0)
    ax.set_title("ULTIMATE — Annual returns (net, %)", loc="left")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left", frameon=False, ncol=4)
    fig.text(0.5, 0.01, version_footer, ha="center", fontsize=8, color="#666")
    plt.tight_layout(rect=(0, 0.03, 1, 1)); plt.savefig(out, dpi=120); plt.close(fig)


def render_monthly_heatmap(out: Path, r_ult: pd.Series, version_footer):
    apply_house_style()
    monthly = ((1 + r_ult).resample("ME").prod() - 1) * 100
    years = sorted(set(monthly.index.year))
    Z = np.full((len(years), 12), np.nan)
    for ts, v in monthly.items():
        Z[years.index(ts.year), ts.month - 1] = v
    bounds = [-100, -1, 0, 1, 3, 100]
    colors = ["#b71c1c", "#ef9a9a", "#c8e6c9", "#43a047", "#1b5e20"]
    cmap = mcolors.ListedColormap(colors); norm = mcolors.BoundaryNorm(bounds, cmap.N)
    fig, ax = plt.subplots(figsize=(12, 0.4 * len(years) + 1.8))
    ax.imshow(Z, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(12))
    ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
    ax.set_yticks(range(len(years))); ax.set_yticklabels([str(y) for y in years])
    for i in range(len(years)):
        for j in range(12):
            v = Z[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8,
                        color="white" if v < -1 or v > 3 else "black")
    ax.set_title("ULTIMATE — Monthly returns (net, %)", loc="left")
    fig.text(0.5, 0.01, version_footer, ha="center", fontsize=8, color="#666")
    plt.tight_layout(rect=(0, 0.03, 1, 1)); plt.savefig(out, dpi=120); plt.close(fig)


def _cagr(e): return (e.iloc[-1] / e.iloc[0]) ** (365.25 / (e.index[-1] - e.index[0]).days) - 1
def _mdd(e): return (e / e.cummax() - 1).min()
def _ulcer(e): return float(np.sqrt(((e / e.cummax() - 1.0) * 100).pow(2).mean()))
def _sharpe(r): s = r.dropna(); return float(s.mean() / s.std() * np.sqrt(252)) if s.std() > 0 else float("nan")
def _sortino(r): s = r.dropna(); neg = s[s < 0]; return float(s.mean() / neg.std() * np.sqrt(252)) if len(neg) > 0 and neg.std() > 0 else float("nan")
def _vol(r): return float(r.dropna().std() * np.sqrt(252))
def _pos_months(r): m = (1 + r).resample("ME").prod() - 1; return float((m > 0).mean() * 100)
def _best_month(r): m = (1 + r).resample("ME").prod() - 1; return float(m.max())
def _worst_month(r): m = (1 + r).resample("ME").prod() - 1; return float(m.min())


def render_tearsheet(out: Path, df, r_ult, r_eng, r_fcst, r_spy, version_footer, windows=None):
    """4-column tearsheet (one column per series). Metric rows: CAGR, MaxDD o2o,
    Calmar, Sharpe, Sortino, Ulcer, Vol, Positive months, Best month, Worst month,
    Days in window. If `windows` is a dict, each window becomes a stacked block."""
    apply_house_style()
    windows = windows or {"Full sample": (df.index[0], df.index[-1])}
    rows_label = ["CAGR", "MaxDD (o2o)", "Calmar", "Sharpe", "Sortino",
                   "Ulcer", "Annualized vol", "Positive months", "Best month", "Worst month", "Days"]
    cols = ["ULTIMATE (50/50)", "Multi-Strategy V87 Aggr", "SPY Forecast V1", "SPY (S&P 500 TR)"]
    srs = [r_ult, r_eng, r_fcst, r_spy]

    n_rows = len(rows_label) * len(windows) + len(windows)  # +1 header per window
    fig, ax = plt.subplots(figsize=(12, 0.32 * n_rows + 1.5))
    ax.axis("off")
    ax.set_title("ULTIMATE — Tearsheet (engine metric rows)", loc="left")
    tbl_rows = []
    for wname, (ws, we) in windows.items():
        m = (df.index >= ws) & (df.index <= we)
        tbl_rows.append([wname] + [""] * len(cols))
        for i, metric in enumerate(rows_label):
            row = [metric]
            for r in srs:
                r_w = r[m]; e = eq(r_w)
                if metric == "CAGR":            v = f"{_cagr(e)*100:+.2f}%"
                elif metric == "MaxDD (o2o)":   v = f"{_mdd(e)*100:+.2f}%"
                elif metric == "Calmar":        v = f"{(_cagr(e)/abs(_mdd(e))) if _mdd(e)!=0 else float('nan'):.2f}"
                elif metric == "Sharpe":        v = f"{_sharpe(r_w):.2f}"
                elif metric == "Sortino":       v = f"{_sortino(r_w):.2f}"
                elif metric == "Ulcer":         v = f"{_ulcer(e):.2f}"
                elif metric == "Annualized vol": v = f"{_vol(r_w)*100:.2f}%"
                elif metric == "Positive months": v = f"{_pos_months(r_w):.1f}%"
                elif metric == "Best month":    v = f"{_best_month(r_w)*100:+.2f}%"
                elif metric == "Worst month":   v = f"{_worst_month(r_w)*100:+.2f}%"
                elif metric == "Days":          v = f"{int(m.sum())}"
                else: v = ""
                row.append(v)
            tbl_rows.append(row)
    column_labels = [""] + cols
    tbl = ax.table(cellText=tbl_rows, colLabels=column_labels, loc="upper left", cellLoc="right")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1, 1.25)
    # color header
    for j in range(len(column_labels)):
        tbl[(0, j)].set_facecolor("#1f4e79")
        tbl[(0, j)].get_text().set_color("white")
        tbl[(0, j)].get_text().set_weight("bold")
    # color window-section rows
    row_idx = 1
    for wname in windows:
        tbl[(row_idx, 0)].set_facecolor("#dbe6f3")
        for j in range(1, len(column_labels)):
            tbl[(row_idx, j)].set_facecolor("#dbe6f3")
        row_idx += 1 + len(rows_label)
    fig.text(0.5, 0.01, version_footer, ha="center", fontsize=8, color="#666")
    plt.savefig(out, dpi=120, bbox_inches="tight"); plt.close(fig)


def render_all(charts_dir: Path, df, r_ult, r_eng, r_fcst, r_spy, version_footer: str):
    """One call -> full chart set."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    render_equity_curve(charts_dir / "equity_curve.png", df, r_ult, r_eng, r_fcst, r_spy, version_footer)
    render_drawdown_full_sample(charts_dir / "drawdown.png", df, r_ult, r_eng, r_fcst, r_spy, version_footer)
    render_trailing(charts_dir / "trailing_1year_equity.png", df, r_ult, r_eng, r_fcst, r_spy, 1, version_footer)
    render_trailing(charts_dir / "trailing_3year_equity.png", df, r_ult, r_eng, r_fcst, r_spy, 3, version_footer)
    render_annual_returns(charts_dir / "annual_returns.png", df, r_ult, r_eng, r_fcst, r_spy, version_footer)
    render_monthly_heatmap(charts_dir / "monthly_heatmap.png", r_ult, version_footer)
    for y in sorted(set(df.index.year)):
        render_year(charts_dir / f"year_{y}.png", df, r_ult, r_eng, r_fcst, r_spy, y, version_footer)
    # Tearsheet: Full / 2016+ / 2021+ / live
    windows = {
        "Full sample (2016-01 -> latest)": (df.index[0], df.index[-1]),
        "2021+ (regime)": (pd.Timestamp("2021-01-01"), df.index[-1]),
        "Live (2026-09-22 -> latest)": (pd.Timestamp("2026-09-22"), df.index[-1]),
    }
    render_tearsheet(charts_dir / "tearsheet.png", df, r_ult, r_eng, r_fcst, r_spy, version_footer, windows=windows)
    print(f"[ULT-CHARTS] wrote {charts_dir}")
