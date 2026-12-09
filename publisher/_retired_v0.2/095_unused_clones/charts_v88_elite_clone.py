# ULTIMATE CLONE of engine charts_v88.py (copied verbatim from V86 v8.18.17 on 2026-11-25; byte-identical in V87 v8.19.1, re-confirmed 2026-12-03 by 072 G14).
# ONLY changes are marked "[ULTIMATE add]": the two program lines (Multi-Strategy,
# SPY Forecast) next to the combined line on every equity + drawdown pane, their
# stats-box rows, and the SPY Forecast slice in the annual stacked bars. With no
# ms_/fcst_ columns in the frame the output is identical to the engine's.
"""charts_v88.py — v8.8.4 chart renderer (SINGLE production implementation).

v8.8.4 chart-style addendum (2026-09-23): the legacy engine typography and
palette come back, applied via a single `apply_house_style()` called at the
top of every render. **No pink / rose anywhere.** Short sleeve is dark green
`#1b5e20` on the annual-chart slice, the exposure-pane short band, and the
short-sleeve stats line. The annual chart is paired columns per year
(stacked engine + S&P), no dash markers, prose title.

Layout (v8.8.0 §8 template + 2026-09-23 legend-placement addendum +
2026-09-23 BH marker colors + 2026-09-23 chart-style addendum):
  * 3 panes: cumulative return, drawdown, exposure
  * NO legend / stats box / annotation INSIDE any axes
  * Stats band above equity pane, monospace, one row per series
  * Series legends OUTSIDE all three panes, right margin
    (`bbox_to_anchor=(0.895, y)`, `frameon=False`)
  * Footer BELOW x-axis tick labels, outside axes
  * Programmatic assert: no legend/footer intersects any axes tightbbox

Bear Hunter markers (single source of truth):
  * `BH buy (base)`   hollow green ▲
  * `BH buy (crisis)` solid  green ▲
  * `BH sell`         solid  red   ▽

Nothing else on the equity pane (no MR markers, no short-sleeve markers).
"""
from __future__ import annotations
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ── v8.9.1: chart titles read the engine VERSION at render time (no
# hard-coded "V8.8"). Lazy import + cached to avoid a circular import if
# engine.py imports charts_v88 during its own module load.
_ENGINE_VERSION_CACHE = None
def _engine_version() -> str:
    global _ENGINE_VERSION_CACHE
    if _ENGINE_VERSION_CACHE is None:
        try:
            from engine import VERSION as _V
            _ENGINE_VERSION_CACHE = str(_V)
        except Exception:
            _ENGINE_VERSION_CACHE = "?"
    return _ENGINE_VERSION_CACHE


# ── v8.8.4 typography — one house style, applied at every render ────────
_HOUSE_STYLE_APPLIED = False

def apply_house_style():
    """Restore the legacy renderer's font settings via rcParams. Called at
    the top of every render function. Idempotent."""
    global _HOUSE_STYLE_APPLIED
    plt.rcParams.update({
        "font.family":         "DejaVu Sans",
        "font.size":           11,
        "axes.titlesize":      14,
        "axes.titleweight":    "bold",
        "axes.labelsize":      12,
        "axes.labelweight":    "bold",
        "xtick.labelsize":     11,
        "ytick.labelsize":     11,
        "legend.fontsize":     11,
        "figure.titlesize":    14,
        "figure.titleweight":  "bold",
        "axes.edgecolor":      "#333333",
        "axes.linewidth":      0.8,
    })
    _HOUSE_STYLE_APPLIED = True


# ── v8.8.4 palette — legacy hexes + dark-green short sleeve, NO PINK ──
BASE_ENGINE_COLOR = "#2ecc71"     # LEGACY engine green (Trend & Momentum core line)
PRE_SLEEVE_COLOR  = "#888888"     # thin grey ("without short sleeve")
SPY_COLOR         = "#3498db"     # LEGACY light blue (S&P 500 line + column when positive)
SPY_NEG_COLOR     = "#e67e22"     # LEGACY orange (S&P column when negative)
REGIME_OFF_COLOR  = "#ffe4e4"     # regime-off shading (very light rose — background only, addendum permits)
BH_BUY_COLOR      = "#2e7d32"     # green — BH entry markers (unchanged)
BH_SELL_COLOR     = "#c62828"     # red — BH exit marker (unchanged)
LONG_GROSS_COLOR  = "#4a6fa5"     # muted blue (exposure pane long-gross)
SHORT_COLOR       = "#1b5e20"     # DARK GREEN — short sleeve everywhere (no pink/rose)
NET_LINE_COLOR    = "#2b2b2b"     # near-black (net exposure)
# [ULTIMATE add] program lines + label for the combined line
MS_COLOR          = "#1f3a93"     # navy — Multi-Strategy program on its own
FCST_COLOR        = "#d35400"     # pumpkin — SPY Forecast program on its own
ENGINE_LABEL      = "Engine"      # wrapper sets "ULTIMATE"

# Single-source-of-truth palette for the annual-chart slices and any
# attribution chart. Referenced by every chart function.
LAYER_PALETTE = {
    "Trend & Momentum Strategy":  BASE_ENGINE_COLOR,   # legacy engine green
    "Mean Reversion Strategy":    "#7e57c2",           # muted purple (kept)
    "Crisis Dislocation Strategy": "#26a69a",          # teal (kept, per addendum)
    "Short Trading Strategy":     SHORT_COLOR,          # dark green
    "SPY Forecast Strategy":      FCST_COLOR,           # [ULTIMATE add]
    "S&P 500":               SPY_COLOR,            # legacy light blue
    "S&P 500 (neg)":         SPY_NEG_COLOR,        # legacy orange when negative
}


# ── Window title map ───────────────────────────────────────────────────
TITLE_MAP = {
    "trailing_1year_equity":  "Trailing 1-Year Equity Curve",
    "trailing_3year_equity":  "Trailing 3-Year Equity Curve",
    "trailing_5year_equity":  "Trailing 5-Year Equity Curve",  # [ULTIMATE add]
    "crisis_covid_2020":      "COVID 2020 Crisis",
    "crisis_2022_bear":       "2022 Bear Market",
    "crisis_tariff_2025":     "2025 Tariff Selloff",
}


def _mask_to_windows(idx, mask):
    m = np.asarray(mask, dtype=bool)
    if not m.any(): return [], []
    starts, ends = [], []
    in_run = False; s = None
    for i, v in enumerate(m):
        if v and not in_run:
            s = idx[i]; in_run = True
        elif not v and in_run:
            ends.append(idx[i-1]); starts.append(s); in_run = False
    if in_run:
        starts.append(s); ends.append(idx[-1])
    return starts, ends


def _assert_no_overlap(fig, ax_list, extras):
    """Assert no `extras` element (legend or footer Text) intersects any axes
    tightbbox (which includes tick labels)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_boxes = [ax.get_tightbbox(renderer) for ax in ax_list]
    for name, obj in extras:
        if obj is None: continue
        lb = obj.get_window_extent(renderer)
        for i, ab in enumerate(ax_boxes):
            if not (lb.x0 >= ab.x1 or lb.x1 <= ab.x0 or lb.y0 >= ab.y1 or lb.y1 <= ab.y0):
                raise AssertionError(
                    f"{name} overlaps axes #{i} (incl. tick labels): {name}={lb}, ax={ab}")


def render_chart(dr: pd.DataFrame, ws: pd.Timestamp, we: pd.Timestamp,
                  out_path: Path, *,
                  mode_display: str, ceiling_pct: float, floor_pct: float,
                  trigger_str: str, net_floor: float, clamp: str = "A",
                  window_name: str = None,
                  suppress_bh_markers: bool = False,
                  markers_on: bool = True):
    apply_house_style()
    """Render a single 3-pane equity-curve chart.

    `dr` — engine daily_results DataFrame (index = trading date). Must carry:
      net_equity, raw_exposure_pct, regime, spy_equity_close (or spy_equity),
      short_pnl, short_sig_notional_pct (from the sleeve overlay), and the
      BH-writer columns bh_sig_state / bh_sig_tier.
    """
    mask = (dr.index >= ws) & (dr.index <= we)
    if mask.sum() < 5:
        return False
    dr_w = dr[mask].copy()
    idx = dr_w.index

    ne_post = dr_w["net_equity"].astype(float).values
    short_pnl = dr_w["short_pnl"].astype(float).values if "short_pnl" in dr_w.columns else np.zeros(len(dr_w))
    ne_post_ret = np.zeros(len(dr_w))
    ne_post_ret[1:] = ne_post[1:] / ne_post[:-1] - 1.0
    ne_pre_ret = ne_post_ret - short_pnl
    ne_pre = np.empty(len(dr_w)); ne_pre[0] = ne_post[0]
    for i in range(1, len(dr_w)):
        ne_pre[i] = ne_pre[i-1] * (1.0 + ne_pre_ret[i])

    # v8.8.2: equity y-axis is CUMULATIVE RETURN % (0 at window start), not base 100.
    eq_post = (ne_post / ne_post[0] - 1.0) * 100.0
    eq_pre  = (ne_pre  / ne_pre[0]  - 1.0) * 100.0
    spy = dr_w["spy_equity_close"].astype(float).values if "spy_equity_close" in dr_w.columns else \
          dr_w["spy_equity"].astype(float).values
    spy_eq = (spy / spy[0] - 1.0) * 100.0
    # [ULTIMATE add] each program on its own over the same window
    def _prog(col):
        if col not in dr_w.columns: return None, None
        v = dr_w[col].astype(float).values
        eq = (v / v[0] - 1.0) * 100.0
        lv = 1.0 + eq / 100.0
        return eq, (lv / np.maximum.accumulate(lv) - 1.0) * 100.0
    ms_eq, dd_ms = _prog("ms_net_equity")
    fc_eq, dd_fc = _prog("fcst_net_equity")

    # Drawdown from cumulative level (1 + %/100), not from the raw pct-return series.
    _lvl_post = 1.0 + eq_post / 100.0
    _lvl_pre  = 1.0 + eq_pre  / 100.0
    _lvl_spy  = 1.0 + spy_eq  / 100.0
    dd_post = (_lvl_post / np.maximum.accumulate(_lvl_post) - 1.0) * 100.0
    dd_pre  = (_lvl_pre  / np.maximum.accumulate(_lvl_pre)  - 1.0) * 100.0
    dd_spy  = (_lvl_spy  / np.maximum.accumulate(_lvl_spy)  - 1.0) * 100.0

    raw_exp = dr_w["raw_exposure_pct"].astype(float).values
    short_notional = dr_w["short_sig_notional_pct"].astype(float).values if "short_sig_notional_pct" in dr_w.columns else np.zeros(len(dr_w))
    net_exp = raw_exp - short_notional

    # v8.10.7-r8 amend (2026-10-03): local BH marker detection removed; both
    # MR and CD markers are now rendered via engine._v8107r2_plot_mr_bh_markers
    # (single source of truth across every equity-curve chart). See the call
    # below the pane-1 plot statements. The `suppress_bh_markers` flag is kept
    # as a kwarg for API compatibility but no longer suppresses anything (the
    # full-sample chart now also carries MR + CD markers).

    risk_off = (dr_w["regime"].astype(str).values == "RISK_OFF") if "regime" in dr_w.columns else np.zeros(len(dr_w), dtype=bool)
    off_starts, off_ends = _mask_to_windows(idx, risk_off)

    # v8.10.7-r10 (2026-10-04): pane height ratios 5:1.5:1.5 (was 2.2:1.0:1.2);
    # hspace tightened to 0.08 (was 0.32) so panes sit flush. Figure `top`
    # moved up to 0.90 since the stats band above the equity pane is gone
    # (stats box relocated inside the top pane below the legend).
    fig = plt.figure(figsize=(13.5, 9.5))
    gs = fig.add_gridspec(3, 1, height_ratios=[5, 1.5, 1.5], hspace=0.08,
                           left=0.06, right=0.88, top=0.90, bottom=0.13)
    ax_eq = fig.add_subplot(gs[0])
    ax_dd = fig.add_subplot(gs[1], sharex=ax_eq)
    ax_exp = fig.add_subplot(gs[2], sharex=ax_eq)

    title = TITLE_MAP.get(window_name)
    if title is None and window_name and window_name.startswith("year_"):
        title = f"{window_name[5:]} Equity Curve"
    if title is None:
        title = window_name or "Equity Curve"
    # v8.10.7-r10: title carries "· Engine Mode: <Mode>" (title case), matching the
    # pattern established in v8.10.7-r3 for annual_returns + monthly_returns.
    fig.suptitle(f"Bel Sogno Multi-Strategy Quant Engine V{_engine_version()} — {title}   ·   Engine Mode: {mode_display}",
                 fontsize=12, y=0.98)

    # v8.8.2: eq_* are already cum-return %, so terminal values are direct.
    ret_post = eq_post[-1]; ret_pre = eq_pre[-1]; ret_spy = spy_eq[-1]
    mdd_post = dd_post.min(); mdd_pre = dd_pre.min(); mdd_spy = dd_spy.min()
    avg_short = float(np.mean(short_notional)); max_short = float(np.max(short_notional))
    min_net = float(np.min(net_exp))
    sleeve_pnl_cum = float(np.sum(short_pnl) * 100.0)
    # [ULTIMATE 090] stats box: two rows only (ULTIMATE + S&P 500).
    stats_lines = [
        f"{ENGINE_LABEL:<8}: {ret_post:+7.2f}%   MaxDD {mdd_post:+.2f}%",
        f"{'S&P 500':<8}: {ret_spy:+7.2f}%   MaxDD {mdd_spy:+.2f}%",
    ]
    # v8.10.7-r10: stats box relocated from the band above the top pane (where
    # it was drawn with fig.text at y≈0.955 — operator's "sitting on the curve"
    # at tighter hspace) to INSIDE the top pane in the upper-left corner, just
    # below where the figure-level legend sits (legend is to the right of the
    # plot at bbox_to_anchor=(0.895, 0.83); stats placed at the top-left of
    # the pane with a light bbox so it stays readable over the equity line).
    stats_text = "\n".join(stats_lines)

    for s, e in zip(off_starts, off_ends):
        ax_eq.axvspan(s, e, color=REGIME_OFF_COLOR, alpha=0.55, zorder=0)

    # Pane 1 — cumulative return. [ULTIMATE 090] two series only: ULTIMATE + S&P 500.
    ax_eq.plot(idx, eq_post, color=BASE_ENGINE_COLOR, lw=1.6, label=ENGINE_LABEL, zorder=3)
    ax_eq.plot(idx, spy_eq,  color=SPY_COLOR, lw=1.2, ls="--", label="S&P 500", zorder=2)
    # v8.10.7-r8 amend (2026-10-03): Mean Reversion + Crisis Dislocation markers
    # on the top equity pane for EVERY chart (yearly, trailing, crisis, full-sample).
    # Previously only CD markers rendered locally (and base-tier CD was hollow —
    # per operator correction, CD must be FILLED). Both marker families now
    # come from engine._v8107r2_plot_mr_bh_markers, which draws:
    #   MR buy  — hollow green up-triangle   (s=60, mr_sig_wt_spy 0 → ≥0.19)
    #   MR sell — hollow red   down-triangle (s=60, 0.19 → 0)
    #   CD buy (base)   — FILLED green up-triangle (s=55)
    #   CD buy (crisis) — FILLED green up-triangle (s=110)
    #   CD sell         — FILLED red   down-triangle (s=55)
    # [v8.16.0-r1] Markers (and their legend entries) only on charts whose
    # window is ≤ 1 year — year_YYYY, trailing_1year, crisis_*. Removed from
    # trailing_3year and the full-sample equity_curve. The caller passes
    # markers_on; if False, we skip the plot entirely so the markers never
    # enter ax_eq.get_legend_handles_labels() and the legend block drops them
    # naturally.
    # [ULTIMATE 090] MR + CD signal markers removed from every chart.
    # v8.10.7-r10: ylabel shortened from "cumulative return %" so panes at
    # hspace=0.08 don't collide (operator-flagged).
    ax_eq.set_ylabel("Return %", fontsize=9)
    ax_eq.grid(True, alpha=0.25)
    h1, l1 = ax_eq.get_legend_handles_labels()
    lg1 = fig.legend(h1, l1, loc="upper left", bbox_to_anchor=(0.895, 0.83),
                      borderaxespad=0, frameon=False, fontsize=8)
    # v8.10.7-r10: stats box placed INSIDE the top pane at upper-left, below
    # the legend (figure-level legend sits at (0.815, 0.83) OUTSIDE the plot,
    # so stats at axes top-left is clear of it). Light-fill bbox keeps it
    # readable on top of the equity curve. zorder high so it sits above
    # curves + markers.
    ax_eq.text(0.015, 0.985, stats_text, transform=ax_eq.transAxes,
                fontsize=8.5, family="monospace", va="top", ha="left",
                zorder=10,
                bbox=dict(facecolor="white", edgecolor="#cccccc",
                            boxstyle="round,pad=0.35", alpha=0.85))

    # Pane 2 — drawdown. [ULTIMATE 090] two series only: ULTIMATE + S&P 500.
    ax_dd.fill_between(idx, dd_post, 0, color=BASE_ENGINE_COLOR, alpha=0.25, lw=0)
    ax_dd.plot(idx, dd_post, color=BASE_ENGINE_COLOR, lw=1.2, label=ENGINE_LABEL)
    ax_dd.plot(idx, dd_spy, color=SPY_COLOR, lw=0.9, ls="--", label="S&P 500")
    ax_dd.axhline(0, color="black", lw=0.5)
    # v8.10.7-r10: ylabel shortened from "drawdown %" so it doesn't collide
    # with the top-pane ylabel at hspace=0.08.
    ax_dd.set_ylabel("Drawdown %", fontsize=9)
    ax_dd.grid(True, alpha=0.25)
    # [ULTIMATE 090] drawdown-pane legend removed (duplicate of equity-pane legend above).

    # Pane 3 — exposure
    ax_exp.fill_between(idx, 0, raw_exp, color=LONG_GROSS_COLOR, alpha=0.55, lw=0, label="Long gross")
    ax_exp.fill_between(idx, 0, -short_notional, color=SHORT_COLOR, alpha=0.55, lw=0, label="Short Trading Strategy")
    ax_exp.plot(idx, net_exp, color=NET_LINE_COLOR, lw=1.1, label="Net")
    ax_exp.axhline(100.0, color="#666666", lw=0.6, ls="--")
    if ceiling_pct != 100.0:
        ax_exp.axhline(ceiling_pct, color="#a0a0a0", lw=0.5, ls=":")
    ax_exp.axhline(0, color="black", lw=0.7)
    y_low = -int(np.ceil(max(short_notional.max() if len(short_notional) else 5, 5) / 10.0) * 10)
    ax_exp.set_ylim(y_low, ceiling_pct + 5)
    # v8.10.7-r10: ylabel shortened from "% of NAV" so it doesn't collide
    # with the middle-pane ylabel at hspace=0.08.
    ax_exp.set_ylabel("Exposure %", fontsize=9)
    ax_exp.grid(True, alpha=0.25)
    h3, l3 = ax_exp.get_legend_handles_labels()
    lg3 = fig.legend(h3, l3, loc="upper left", bbox_to_anchor=(0.895, 0.36),
                      borderaxespad=0, frameon=False, fontsize=8)

    for ax in (ax_eq, ax_dd, ax_exp):
        ax.set_xlim(idx[0], idx[-1])
    fig.autofmt_xdate(rotation=25)

    param_footer = (
        f"cell={mode_display}   floor={floor_pct:.0f}%   ro=75%   trigger={trigger_str}   "
        f"net_floor={net_floor:+.2f}   clamp={clamp}(BH-crisis)   ceiling={ceiling_pct:.0f}%"
    )
    footer_txt = fig.text(0.5, 0.015, param_footer, ha="center", va="bottom",
                            fontsize=7, color="#666666")

    _assert_no_overlap(fig, [ax_eq, ax_dd, ax_exp],
                        [("legend eq", lg1), ("legend exp", lg3),
                          ("footer", footer_txt)])

    # v8.10.7-r18 (2026-10-04) §1c: align the three y-axis titles so
    # "Return %" / "Drawdown %" / "Exposure %" sit on the same vertical x
    # position. Without this, matplotlib places each ylabel just left of
    # each pane's widest tick label, which pushes the bottom pane's title
    # farther left than the top two. Called after every layout mutation,
    # before savefig.
    try:
        fig.align_ylabels([ax_eq, ax_dd, ax_exp])
    except Exception:
        pass

    fig.savefig(str(out_path), dpi=110, bbox_inches="tight")
    plt.close(fig)
    return True


# ── High-level API used by engine.py ─────────────────────────────────

def _cfg_params(cfg):
    """Extract mode display + floor/trigger/net_floor/ceiling for the footer."""
    sc = getattr(cfg, "short_sleeve_config", None)
    if sc is None:
        return None
    mode_display = (getattr(cfg, "_active_mode", None) or "moderate").capitalize()
    return dict(
        mode_display=mode_display,
        ceiling_pct=float(sc.ceiling_pct),
        floor_pct=float(sc.floor_pct),
        trigger_str=str(sc.trigger),
        net_floor=float(sc.net_floor),
        clamp="A" if sc.bh_crisis_clamp else "off",
    )


def render_year_charts(results, cfg, out_fn):
    """Render year_YYYY.png for every full year covered by `results`."""
    params = _cfg_params(cfg)
    if params is None: return 0
    written = 0
    if "date" in results.columns:
        dr = results.set_index("date").copy()
    else:
        dr = results.copy()
    dr.index = pd.to_datetime(dr.index)
    years = sorted(set(dr.index.year))
    for yr in years:
        ws = pd.Timestamp(yr, 1, 1); we = pd.Timestamp(yr, 12, 31)
        if render_chart(dr, ws, we, Path(out_fn(f"year_{yr}.png")),
                         window_name=f"year_{yr}", **params):
            written += 1
    return written


def render_trailing_charts(results, cfg, out_fn):
    """Render trailing_1year_equity.png and trailing_3year_equity.png."""
    params = _cfg_params(cfg)
    if params is None: return 0
    if "date" in results.columns:
        dr = results.set_index("date").copy()
    else:
        dr = results.copy()
    dr.index = pd.to_datetime(dr.index)
    end = dr.index[-1]
    written = 0
    for years, name in ((1, "trailing_1year_equity"), (3, "trailing_3year_equity"),
                        (5, "trailing_5year_equity")):  # [ULTIMATE add] operator 2026-11-25
        ws = end - pd.DateOffset(years=years)
        # [v8.16.0-r1] markers only on the 1-year chart.
        if render_chart(dr, ws, end, Path(out_fn(f"{name}.png")),
                         window_name=name, markers_on=(years == 1), **params):
            written += 1
    return written


def render_crisis_charts(results, cfg, out_fn):
    """Render the three canonical crisis charts."""
    params = _cfg_params(cfg)
    if params is None: return 0
    if "date" in results.columns:
        dr = results.set_index("date").copy()
    else:
        dr = results.copy()
    dr.index = pd.to_datetime(dr.index)
    windows = [
        ("crisis_covid_2020",  pd.Timestamp("2020-02-15"), pd.Timestamp("2020-05-31")),
        ("crisis_2022_bear",   pd.Timestamp("2021-12-01"), pd.Timestamp("2022-12-31")),
        ("crisis_tariff_2025", pd.Timestamp("2025-02-01"), pd.Timestamp("2025-05-15")),
    ]
    written = 0
    for name, ws, we in windows:
        if render_chart(dr, ws, we, Path(out_fn(f"{name}.png")),
                         window_name=name, **params):
            written += 1
    return written


# ── v8.8.2: full-sample chart (equity_curve.png) + drawdown.png ────────

def render_full_sample_chart(results, cfg, out_fn):
    """Render `equity_curve.png` as a full-sample (2016 → today) chart on the
    §8 3-pane template. v8.10.7-r8 amend (2026-10-03): MR + CD markers now
    render on the full-sample chart as well (previously suppressed). Every
    other layout rule identical to render_chart.
    """
    params = _cfg_params(cfg)
    if params is None: return 0
    if "date" in results.columns:
        dr = results.set_index("date").copy()
    else:
        dr = results.copy()
    dr.index = pd.to_datetime(dr.index)
    ws = dr.index[0]; we = dr.index[-1]

    # v8.8.4: prose title (no file-name-style labels leaking into chart titles).
    yr_lo, yr_hi = ws.year, we.year
    _fs_title = f"Full-Sample Equity Curve {yr_lo}–{yr_hi}"
    TITLE_MAP["equity_curve_full_sample"] = _fs_title
    # [v8.16.0-r1] full-sample equity_curve.png has no MR/CD markers (window
    # spans ~11 years; markers only make sense on ≤1-year windows).
    ok = render_chart(dr, ws, we, Path(out_fn("equity_curve.png")),
                        window_name="equity_curve_full_sample",
                        suppress_bh_markers=False, markers_on=False, **params)
    ok2 = render_drawdown_full_sample(dr, Path(out_fn("drawdown.png")), **params)
    return int(ok) + int(ok2)


def render_drawdown_full_sample(dr, out_path, *, mode_display, ceiling_pct,
                                  floor_pct, trigger_str, net_floor, clamp="A"):
    apply_house_style()
    """A standalone full-sample drawdown chart on the v8.8.2 style. The
    equity_curve.png already carries the drawdown pane; this is a focus chart
    that traces engine / without-sleeve / SPY drawdowns only.
    """
    idx = dr.index
    ne_post = dr["net_equity"].astype(float).values
    short_pnl = dr["short_pnl"].astype(float).values if "short_pnl" in dr.columns else np.zeros(len(dr))
    ne_post_ret = np.zeros(len(dr)); ne_post_ret[1:] = ne_post[1:] / ne_post[:-1] - 1.0
    ne_pre_ret = ne_post_ret - short_pnl
    ne_pre = np.empty(len(dr)); ne_pre[0] = ne_post[0]
    for i in range(1, len(dr)):
        ne_pre[i] = ne_pre[i-1] * (1.0 + ne_pre_ret[i])
    spy = dr["spy_equity_close"].astype(float).values if "spy_equity_close" in dr.columns else dr["spy_equity"].astype(float).values

    dd_post = (ne_post / np.maximum.accumulate(ne_post) - 1.0) * 100.0
    dd_pre  = (ne_pre  / np.maximum.accumulate(ne_pre)  - 1.0) * 100.0
    dd_spy  = (spy     / np.maximum.accumulate(spy)     - 1.0) * 100.0
    # [ULTIMATE add] program drawdowns
    def _pdd(col):
        if col not in dr.columns: return None
        v = dr[col].astype(float).values
        return (v / np.maximum.accumulate(v) - 1.0) * 100.0
    dd_ms = _pdd("ms_net_equity"); dd_fc = _pdd("fcst_net_equity")

    fig = plt.figure(figsize=(13.5, 5.5))
    gs = fig.add_gridspec(1, 1, left=0.06, right=0.88, top=0.85, bottom=0.15)
    ax = fig.add_subplot(gs[0])

    fig.suptitle(f"Bel Sogno Multi-Strategy Quant Engine V{_engine_version()} — Full-Sample Drawdown ({mode_display})",
                 fontsize=12, y=0.96)

    if "regime" in dr.columns:
        risk_off = (dr["regime"].astype(str).values == "RISK_OFF")
        starts, ends = _mask_to_windows(idx, risk_off)
        for s, e in zip(starts, ends):
            ax.axvspan(s, e, color=REGIME_OFF_COLOR, alpha=0.5, zorder=0)

    # [ULTIMATE 090] full-sample drawdown: two series only (ULTIMATE + S&P 500).
    ax.fill_between(idx, dd_post, 0, color=BASE_ENGINE_COLOR, alpha=0.25, lw=0)
    ax.plot(idx, dd_post, color=BASE_ENGINE_COLOR, lw=1.4, label=ENGINE_LABEL)
    ax.plot(idx, dd_spy, color=SPY_COLOR, lw=1.0, ls="--", label="S&P 500")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_ylabel("drawdown %", fontsize=9)
    ax.grid(True, alpha=0.25)
    ax.set_xlim(idx[0], idx[-1])
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.895, 0.85),
                borderaxespad=0, frameon=False, fontsize=9)

    fig.autofmt_xdate(rotation=25)
    param_footer = (f"cell={mode_display}   floor={floor_pct:.0f}%   ro=75%   trigger={trigger_str}   "
                    f"net_floor={net_floor:+.2f}   clamp={clamp}(BH-crisis)   ceiling={ceiling_pct:.0f}%")
    fig.text(0.5, 0.03, param_footer, ha="center", va="bottom", fontsize=7, color="#666666")

    fig.savefig(str(out_path), dpi=110, bbox_inches="tight")
    plt.close(fig)
    return True


# ── v8.8.2: stacked annual returns by layer + annual_by_layer.csv ─────

def _pick_col(df, *names):
    for n in names:
        if n in df.columns: return n
    return None


def compute_annual_by_layer(dr: pd.DataFrame) -> pd.DataFrame:
    """Return a per-year DataFrame with columns:
      year, trend_core_pct, elite_mr_pct, bear_hunter_pct, short_sleeve_pct,
      total_pct, spy_pct
    Slices sum to total_pct EXACTLY (arithmetic sum of daily contribs each year).
    """
    # Per-layer daily contribs
    bh   = dr[_pick_col(dr, "bh_sig_pnl")].astype(float) if _pick_col(dr, "bh_sig_pnl") else pd.Series(0.0, index=dr.index)
    mr   = dr[_pick_col(dr, "mr_sig_pnl")].astype(float) if _pick_col(dr, "mr_sig_pnl") else pd.Series(0.0, index=dr.index)
    ss   = dr[_pick_col(dr, "short_pnl")].astype(float) if _pick_col(dr, "short_pnl") else pd.Series(0.0, index=dr.index)
    # [ULTIMATE add] SPY Forecast program slice (0.5 x V1 daily return); absent → 0
    fc   = dr["fcst_layer_pnl"].astype(float) if "fcst_layer_pnl" in dr.columns else pd.Series(0.0, index=dr.index)
    # Total daily return of the book = post-sleeve gross_return (or from net_equity).
    gr_col = _pick_col(dr, "gross_return")
    if gr_col is not None:
        total = dr[gr_col].astype(float)
    else:
        ne = dr["net_equity"].astype(float)
        total = ne.pct_change().fillna(0.0)
    # Trend core = total - (bh + mr + ss)  (residual, so sum matches exactly)
    core = total - bh - mr - ss - fc

    spy_col = _pick_col(dr, "spy_return", "spy_return_close")
    spy = dr[spy_col].astype(float) if spy_col else pd.Series(0.0, index=dr.index)

    def _cumret(x): return (1.0 + x).cumprod().iloc[-1] - 1.0
    def _sum_pct(x): return float(x.sum() * 100.0)

    rows = []
    for yr in sorted(set(dr.index.year)):
        sub = dr.index.year == yr
        r_total = _cumret(total[sub]) * 100.0
        # Slices as arithmetic sums (they sum to total_arith which ≈ compounded total).
        # To make slices sum to total EXACTLY, use daily-arithmetic decomposition
        # and report total as the arithmetic sum too. This is honest — the compounded
        # total is a related but different number, kept as `total_compounded_pct`.
        s_core = _sum_pct(core[sub])
        s_mr   = _sum_pct(mr[sub])
        s_bh   = _sum_pct(bh[sub])
        s_ss   = _sum_pct(ss[sub])
        s_fc   = _sum_pct(fc[sub])
        s_total_arith = s_core + s_mr + s_bh + s_ss + s_fc
        s_spy = _cumret(spy[sub]) * 100.0
        rows.append(dict(
            year=int(yr),
            trend_core_pct=s_core,          # unrounded — assertion below tests these
            elite_mr_pct=s_mr,
            bear_hunter_pct=s_bh,
            short_sleeve_pct=s_ss,
            spy_forecast_pct=s_fc,
            total_arith_pct=s_total_arith,
            total_compounded_pct=r_total,
            spy_pct=s_spy,
        ))
    return pd.DataFrame(rows)


def render_stacked_annual_returns(results, cfg, out_fn):
    """v8.10.5-r2 (2026-09-30) — paired columns per year with the V8.9 §14.4
    convention applied correctly to the DISPLAY: bar height AND primary label
    are the COMPOUNDED calendar-year return (what the operator banks in the
    account statement). Layer slices are each layer's ARITHMETIC daily
    contribution for the year, SCALED by a common factor (compound / arith)
    so they sum to the compounded bar height — the slices retain their
    relative sizes but the whole stack reaches the compounded total. A
    secondary small annotation prints the UNSCALED arithmetic layer sum so
    the operator can see the pre-scaling raw sum. A footnote on the chart
    cites the V8.9 §14.4 convention (layer sums arithmetic, year compounded).
    Mode in the title.
    """
    apply_house_style()
    if "date" in results.columns:
        dr = results.set_index("date").copy()
    else:
        dr = results.copy()
    dr.index = pd.to_datetime(dr.index)

    tbl = compute_annual_by_layer(dr)
    for _, r in tbl.iterrows():
        s = r.trend_core_pct + r.elite_mr_pct + r.bear_hunter_pct + r.short_sleeve_pct + r.spy_forecast_pct
        resid = s - r.total_arith_pct
        assert abs(resid) < 1e-9, f"annual layer sum residual > 1e-9 on {int(r.year)}: {resid}"

    # v8.10.5-r2: write the scale_factor + both totals into the CSV so
    # downstream consumers can reproduce the display math.
    tbl_out = tbl.copy()
    _arith = tbl_out["total_arith_pct"].values
    _compound = tbl_out["total_compounded_pct"].values
    # scale_factor is defined only when the arithmetic sum is non-trivial;
    # otherwise fall back to 1.0 (compound ≈ 0 → scale irrelevant, no vis change).
    _scale = np.where(np.abs(_arith) > 1e-9, _compound / _arith, 1.0)
    tbl_out["scale_factor"] = _scale.round(6)
    for c in ("trend_core_pct","elite_mr_pct","bear_hunter_pct","short_sleeve_pct","spy_forecast_pct",
              "total_arith_pct","total_compounded_pct","spy_pct"):
        tbl_out[c] = tbl_out[c].round(4)
    tbl_out.to_csv(out_fn("annual_by_layer.csv"), index=False)

    mode_display = (getattr(cfg, "_active_mode", None) or "moderate").capitalize()
    years = tbl["year"].astype(int).values
    core = tbl["trend_core_pct"].values
    mr   = tbl["elite_mr_pct"].values
    bh   = tbl["bear_hunter_pct"].values
    ss   = tbl["short_sleeve_pct"].values
    fc   = tbl["spy_forecast_pct"].values   # [ULTIMATE add]
    spy  = tbl["spy_pct"].values
    arith_total = tbl["total_arith_pct"].values         # unscaled, for secondary annotation
    compound_total = tbl["total_compounded_pct"].values # bar height + primary label

    # v8.10.5-r2: scale each layer so the stacked bar reaches the compounded
    # total. scale = compound / arith_sum (per year), fallback 1.0 if arith
    # is zero. By construction Σ(layer * scale) = arith_sum * scale = compound.
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(np.abs(arith_total) > 1e-9,
                          compound_total / arith_total, 1.0)
    core_s = core * scale
    mr_s   = mr   * scale
    bh_s   = bh   * scale
    ss_s   = ss   * scale
    fc_s   = fc   * scale

    fig, ax = plt.subplots(figsize=(16, 6.5))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.14)
    ax.set_title(
        f"Bel Sogno Multi-Strategy Quant Engine V{_engine_version()} — "
        f"Annual Returns by Strategy vs S&P 500   ·   Engine Mode: {mode_display}",
        pad=14, color="#1a1a1a")

    x = np.arange(len(years))
    width = 0.38

    def _pos(a): return np.where(a > 0, a, 0.0)
    def _neg(a): return np.where(a < 0, a, 0.0)

    layers = [
        ("Trend & Momentum Strategy",   core_s),
        ("Mean Reversion Strategy",     mr_s),
        ("Crisis Dislocation Strategy", bh_s),
        ("Short Trading Strategy",      ss_s),
    ]
    if np.any(np.abs(fc) > 1e-12):  # [ULTIMATE add]
        layers.append(("SPY Forecast Strategy", fc_s))

    # Engine column (stacked, scaled so Σ slices = compounded total) at x - width/2
    pos_bottom = np.zeros(len(years))
    neg_bottom = np.zeros(len(years))
    for name, arr in layers:
        color = LAYER_PALETTE[name]
        pos = _pos(arr); neg = _neg(arr)
        ax.bar(x - width/2, pos, width, bottom=pos_bottom, color=color, edgecolor="white", lw=0.5, label=name)
        ax.bar(x - width/2, neg, width, bottom=neg_bottom, color=color, edgecolor="white", lw=0.5)
        pos_bottom = pos_bottom + pos
        neg_bottom = neg_bottom + neg

    # S&P column — blue positive, orange negative — placed at x + width/2
    spy_colors = [SPY_COLOR if v >= 0 else SPY_NEG_COLOR for v in spy]
    ax.bar(x + width/2, spy, width, color=spy_colors, edgecolor="white", lw=0.5,
            label="S&P 500", alpha=0.85)

    # Labels — v8.10.5-r2 §14.4 display convention:
    #   PRIMARY (bold, above/below the bar)   = compounded calendar-year return
    #                                           (= bar height after scaling).
    #   SECONDARY (smaller, below the primary) = arithmetic layer-sum (unscaled)
    #                                            — the pre-scaling raw sum.
    #   S&P (regular weight, next to the S&P bar) = compounded S&P return.
    for i in range(len(years)):
        ct = compound_total[i]
        # Primary (compounded) — bold.
        _primary_pos = ct + (1.6 if ct >= 0 else -3.4)
        ax.text(x[i] - width/2, _primary_pos,
                f"{ct:+.1f}%", ha="center", va="bottom" if ct >= 0 else "top",
                fontsize=11, fontweight="bold", color="#1a1a1a")
        # v8.10.7-r3-fix (2026-10-03): the grey "(arith +X%)" secondary label
        # was removed per operator directive. The compounded primary above is
        # the only annotation on the engine bar now.
        # S&P primary (compounded).
        sv = spy[i]
        ax.text(x[i] + width/2, sv + (1.6 if sv >= 0 else -3.4),
                f"{sv:+.1f}%", ha="center", va="bottom" if sv >= 0 else "top",
                fontsize=9, color="#555555")

    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Year")
    ax.set_ylabel("Annual Return (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in years])
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#d0d0d0")
    # v8.10.7-r5 (2026-10-03): extend the y-axis floor so the lowest negative
    # label has room. Floor = min(bar bottoms) − 6 pp rounded DOWN to the next
    # multiple of 10. `neg_bottom` after the stacking loop holds the engine
    # column's deepest point per year; `spy` holds the S&P column value. The
    # minimum across both columns across all years is the deepest bar bottom.
    _engine_min = float(neg_bottom.min()) if len(neg_bottom) else 0.0
    _spy_min = float(spy.min()) if len(spy) else 0.0
    _bar_bottom_min = min(_engine_min, _spy_min)
    if _bar_bottom_min < -1e-9:
        _floor_val = int(math.floor((_bar_bottom_min - 6.0) / 10.0) * 10)
        ax.set_ylim(bottom=_floor_val)

    # v8.10.7-r3-fix (2026-10-03) — footnote shortened per operator directive
    # once the secondary arith label above each bar was removed.
    fig.text(0.5, 0.028,
              "Bar height is the year's compounded return. Slices show each "
              "strategy's share of it.",
              ha="center", fontsize=9, color="#666666")

    fig.savefig(out_fn("annual_returns.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True
