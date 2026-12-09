"""charts_v88.py — V86-template chart renderer for the SPY Forecast Program.

Patterned ELEMENT-BY-ELEMENT on V86's `charts_v88.py` (BSE-ETF-Trend-Engine-V86
2026-10-30 snapshot, v8.13.2-r3) per ttm-v0.3.1 directive + Amendment 1:

  - IDENTICAL fonts, sizes, colours, figure geometry (fig size, gridspec
    ratios, hspace, margins, title position).
  - IDENTICAL colour constants (`BASE_ENGINE_COLOR`, `SPY_COLOR`,
    `LONG_GROSS_COLOR`, `NET_LINE_COLOR`).
  - IDENTICAL stats-box style (monospace, top-left of equity pane, round-pad
    bbox, 8.5pt). Two lines only for TTM — no "w/o short" and no short line.
  - IDENTICAL legend placement (`bbox_to_anchor=(0.895, y)`, `frameon=False`).
  - IDENTICAL ylabel alignment (`fig.align_ylabels([ax_eq, ax_dd, ax_exp])`).

Differences introduced for the SPY Forecast Program (per Amendment 1):
  - Title block: `Bel Sogno SPY Forecast Program ttm-v0.3.1 — <chart> · Mode:
    Ladder 45 / 60 / 70` (no "Multi-Strategy Quant Engine", no "Engine Mode").
  - No MR / CD event markers (operator: "no markers of any kind").
  - Return pane: SPY Forecast green + S&P 500 dashed blue; no w/o-short grey.
  - Drawdown pane: SPY Forecast fill+line green, S&P 500 dashed blue (the
    S&P 500 drawdown line is REQUIRED here; v0.3.0's chart omitted it).
  - Exposure pane: Long gross = ladder position (0 / 50 / 75 / 100), blue
    fill; Net line black (= same series); 100 % dashed reference; y-range
    0–100. No short fill, no short legend entry.
  - Footer: `mode=ladder_45_60_70  rows=45/60/70  weights=0/50/75/100
    convention=A (open-to-open)`.
  - monthly_returns is V86's table layout (years × months + YTD, "+x.x %"
    with "vs SPY ±y.y" small text, 5 colour bands).
  - annual_returns is two bars per year (SPY Forecast net, S&P 500) in V86
    bar style.

Every public renderer appends its output path to `WRITTEN_PATHS`; the
harness M assertion iterates `outputs/*.png` and asserts every path is in
the registry.

Harness L: no stale mode label (e.g., "scaled" in a ladder run) appears
anywhere in output HTML / PNG titles / CSV headers / email.

Harness N: title string of every chart contains "SPY Forecast Program"
+ the running tag, and contains neither "TTM" as a program name nor
"Engine Mode".
"""
from __future__ import annotations
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle, Patch


# ── Public registry (Harness M) ────────────────────────────────────────
WRITTEN_PATHS: list[Path] = []


# ── V86 palette (verbatim from V86/charts_v88.py 2026-10-30) ──────────
BASE_ENGINE_COLOR = "#2ecc71"   # LEGACY engine green (SPY Forecast strategy line)
PRE_SLEEVE_COLOR  = "#888888"   # (unused in TTM — kept for parity with V86 constants)
SPY_COLOR         = "#3498db"   # LEGACY light blue (S&P 500 line)
SPY_NEG_COLOR     = "#e67e22"   # LEGACY orange (S&P column when negative)
LONG_GROSS_COLOR  = "#4a6fa5"   # muted blue (exposure pane — Long gross = ladder position)
NET_LINE_COLOR    = "#2b2b2b"   # near-black (exposure pane Net line)
# ttm-v0.3.5 (2026-11-06): short sleeve render colour on the exposure pane.
# Matches V86's convention (SHORT_COLOR = "#1b5e20" dark green). The short
# rungs are filled DOWN from the zero line so the pane reads sign-correctly.
SHORT_COLOR       = "#1b5e20"
REGIME_OFF_COLOR  = "#ffe4e4"   # risk-off shading (same as V86's engine-regime band)
ENGINE_REGIME_HATCH_COLOR = "#d9d9d9"   # optional second band — engine regime-off (faint grey hatch)

# Shading registry (harness O): maps written chart path → list of (start, end)
# pandas.Timestamp pairs for the program's risk-off (reading < 45) shaded spans.
WRITTEN_SHADING: dict = {}
# ttm-v0.3.2 option B: dual band on every chart. Second registry for the
# engine's regime-off hatch spans.
WRITTEN_SHADING_ENGINE: dict = {}

# Module-level engine-regime mask (set by ttm_engine before render_all).
_ENGINE_REGIME_MASK: "pd.Series | None" = None


def set_engine_regime(mask):
    """Register the engine's regime-off mask (True = engine RISK_OFF) for
    use by every three-pane renderer. ttm_engine calls this once before
    render_all; the renderers consume it as the hatch band."""
    global _ENGINE_REGIME_MASK
    _ENGINE_REGIME_MASK = mask


def flush_shading_registry(out_dir) -> "Path":
    """Persist WRITTEN_SHADING + WRITTEN_SHADING_ENGINE to
    outputs/shading_registry.json so the harness (separate process) can
    read it. Call after all renderers run."""
    import json as _json
    out = Path(out_dir) / "shading_registry.json"
    data = {
        "program": {k: [(s.isoformat(), e.isoformat()) for s, e in v]
                     for k, v in WRITTEN_SHADING.items()},
        "engine":  {k: [(s.isoformat(), e.isoformat()) for s, e in v]
                     for k, v in WRITTEN_SHADING_ENGINE.items()},
    }
    out.write_text(_json.dumps(data, indent=2), encoding="utf-8")
    return out


MONTHLY_BAND_COLORS = [
    (-math.inf, -3.0, "#b2182b", "#ffffff"),  # < −3 %  — strong red / white text
    (-3.0,      -1.0, "#f4a582", "#111827"),  # −3 … −1 % — soft red / dark
    (-1.0,       1.0, "#f7f7f7", "#111827"),  # −1 … +1 % — neutral / dark
    ( 1.0,       3.0, "#92c5de", "#111827"),  # +1 … +3 % — soft blue / dark
    ( 3.0, math.inf,  "#2166ac", "#ffffff"),  # > +3 %  — strong blue / white text
]


# ── V86 house style ────────────────────────────────────────────────────
_HOUSE_STYLE_APPLIED = False
def apply_house_style():
    """Verbatim V86 rcParams (DejaVu Sans 11 pt body, 14 pt titles bold,
    12 pt labels bold, 11 pt ticks + legend, #333 edges, 0.8 linewidth)."""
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


# ── Program-specific labels ────────────────────────────────────────────
# ttm-v0.3.13 (2026-11-14): make PROGRAM / mode_label / _program_title
# program-aware. Original folder reads program.json at ROOT and swaps "TTM"
# out of every chart title, legend, axis label and footer. V1's labels are
# unchanged when program.json is absent or program != "Original".
import json as _json
import pathlib as _pl
_CHARTS_ROOT = _pl.Path(__file__).resolve().parent.parent
try:
    _PROG_CFG = _json.loads((_CHARTS_ROOT / "program.json").read_text(encoding="utf-8"))
except Exception:
    _PROG_CFG = {}
_IS_ORIGINAL = (_PROG_CFG.get("program") or "V1") == "Original"
# [096] third program flag — SPY Elite. Operator directive 096 (2026-12-04 night):
# "The right template is SPY Forecast V1: a single-ticker SPY program with the
# family look." Elite re-uses every renderer in this module; only the brand
# string, mode label, title and footer swap — no plotting changes.
_IS_ELITE = (_PROG_CFG.get("program") or "V1") == "Elite"

if _IS_ELITE:
    PROGRAM = "Bel Sogno SPY Elite Program"
elif _IS_ORIGINAL:
    PROGRAM = "Bel Sogno SPY Forecast"
else:
    PROGRAM = "Bel Sogno SPY Forecast Program"

# [096] short label used in stats boxes + legend entries + risk-off caption.
# V1 shades by "reading < 45"; Elite shades by "both strategies out" (the
# exposure_booked_o2o == 0 bar — the same mask V1 uses, re-captioned here).
_PROGRAM_LABEL = "SPY Elite" if _IS_ELITE else "SPY Forecast"
_RISK_OFF_CAPTION = ("Risk-off (both strategies out)" if _IS_ELITE
                     else "Risk-off (reading < 45)")

def mode_label(mode_name: str) -> str:
    """V1: `ladder_45_60_70` → `Ladder 45 / 60 / 70` ; `scaled` → `Scaled`.
    Original (v0.3.13): `scaled` → `Original (vendor's method: exposure = reading / 100)`.
    [096] Elite: `elite_50_50` → `Trend ORP 50 / Mean Reversion 50`."""
    if _IS_ELITE and mode_name == "elite_50_50":
        return "Trend ORP 50 / Mean Reversion 50"
    if _IS_ORIGINAL and mode_name == "scaled":
        return "Original (vendor's method: exposure = reading / 100)"
    if mode_name == "ladder_45_60_70":
        return "Ladder 45 / 60 / 70"
    if mode_name == "scaled":
        return "Scaled"
    return mode_name.replace("_", " ").title()


# Chart-name → window-title translation (mirrors V86's TITLE_MAP structure).
TITLE_MAP = {
    "equity_curve":            "Equity Curve",
    "trailing_1year_equity":   "Trailing 1-Year Equity Curve",
    "trailing_3year_equity":   "Trailing 3-Year Equity Curve",
    "trailing_5year_equity":   "Trailing 5-Year Equity Curve",
    "trailing_ttm_equity":     "Trailing 12-Month Equity Curve",
    "ttm_equity_curve":        "Trailing 12-Month Equity Curve",
    "drawdown":                "Drawdown",
    "crisis_2008_gfc":         "2008 Global Financial Crisis",
    "crisis_2011_dd":          "2011 US Downgrade",
    "crisis_2015_08_flash":    "August 2015 Flash Correction",
    "crisis_2018_q4":          "Q4 2018 Selloff",
    "crisis_2020_covid":       "COVID 2020 Crisis",
    "crisis_2022_bear":        "2022 Bear Market",
    "crisis_2025_04_tariff":   "2025 Tariff Selloff",
    "allocation_breakdown":    "Allocation Breakdown — Time in Reading Bucket",
    "annual_returns":          "Annual Returns",
    "monthly_returns":         "Monthly Returns",
}


def _program_title(window_name: str, tag: str, mode: str) -> str:
    """Full V86-style title string: `<PROGRAM> <tag> — <chart> · Mode: <label>`.
    ttm-v0.3.13 (2026-11-14): when program.json.program == "Original", drop the
    `tag` + `Mode:` prefix and emit `<PROGRAM> — Original (vendor's method: ...) — <chart>`
    so the title never contains the word "TTM" or "Mode: Scaled".
    [096] Elite: `<PROGRAM> <tag> — <chart> · Mode: Trend ORP 50 / Mean Reversion 50`."""
    chart = TITLE_MAP.get(window_name)
    if chart is None and window_name and window_name.startswith("year_"):
        chart = f"{window_name[5:]} Equity Curve"
    if chart is None:
        chart = window_name or "Equity Curve"
    if _IS_ORIGINAL:
        return f"{PROGRAM} — {mode_label(mode)} — {chart}"
    return f"{PROGRAM} {tag} — {chart}   ·   Mode: {mode_label(mode)}"


def _footer_text(mode: str) -> str:
    """Amendment 1 footer: program spec line in V86 footer style.
    ttm-v0.3.13: Original folder shows `program=Original ... convention=A`.
    [096] Elite: standing 50/50 Trend ORP + Mean Reversion."""
    if _IS_ELITE:
        return ("mode=elite_50_50   strategies=Trend ORP 50% / Mean Reversion 50%   "
                "Bear Hunter OFF   no borrowing   Basis H   0 bp costs   "
                "convention=A (open-to-open)")
    if _IS_ORIGINAL:
        return f"program=Original   rule=exposure = reading/100 (0-150%, long only)   convention=A (open-to-open)"
    if mode == "ladder_45_60_70":
        return ("mode=ladder_45_60_70   rows=45/60/70   weights=0/50/75/100   "
                "convention=A (open-to-open)")
    return f"mode={mode}   convention=A (open-to-open)"


def _register(path: Path) -> Path:
    """Record a chart write for Harness M."""
    WRITTEN_PATHS.append(path.resolve() if not path.is_absolute() else path)
    return path


def _mask_to_windows(idx, mask):
    """V86-adapted contiguous-True-run → (start, end) half-open pairs.

    ttm-v0.3.16 (2026-11-19): end = idx of the first bar AFTER the run
    (or the last bar + 1 trading day for runs ending at the series end).
    `axvspan(s, end_exclusive)` then draws the full span including the
    last bar; a single-day run renders as one bar wide instead of zero.
    Prior to v0.3.16, end = idx[i-1] (last True bar), which produced
    zero-width spans for single-day runs and stopped multi-day runs one
    bar short.
    """
    import numpy as _np
    import pandas as _pd
    m = _np.asarray(mask, dtype=bool)
    if not m.any():
        return [], []
    starts, ends = [], []
    in_run = False; s = None
    for i, v in enumerate(m):
        if v and not in_run:
            s = idx[i]; in_run = True
        elif not v and in_run:
            # End exclusive = the first bar after the True run.
            ends.append(idx[i]); starts.append(s); in_run = False
    if in_run:
        # Run reaches end of series: extend by one trading day so the
        # last bar is included (axvspan stops at `end` exclusive).
        last = _pd.Timestamp(idx[-1])
        try:
            end_excl = last + _pd.tseries.offsets.BDay(1)
        except Exception:
            end_excl = last + _pd.Timedelta(days=1)
        ends.append(end_excl); starts.append(s)
    return starts, ends


def _risk_off_mask(dr_window) -> "np.ndarray":
    """Program risk-off = exposure_booked_o2o <= 0 (cash + short days).

    ttm-v0.3.16 (2026-11-19): changed from `== 0` to `<= 0`. The `==0`
    predicate was written in v0.3.2 before the short ladder existed;
    since the −25/−50 ladder went live every short bar (exposure < 0)
    is non-zero and was therefore not shaded. Risk-off semantically
    includes both cash days and short days (operator rule)."""
    import numpy as _np
    col = "exposure_booked_o2o"
    if col not in dr_window.columns:
        return _np.zeros(len(dr_window), dtype=bool)
    v = dr_window[col].astype(float).values
    return v <= 0.0


# ────────────────────────────────────────────────────────────────────────
# Core render — V86's `render_chart` 3-pane structure, TTM-adapted.
# ────────────────────────────────────────────────────────────────────────

def _render_three_pane(dr: pd.DataFrame, ws: pd.Timestamp, we: pd.Timestamp,
                        out_path: Path, *, tag: str, mode: str,
                        window_name: str,
                        engine_regime_mask: "pd.Series | None" = None) -> bool:
    """V86-equivalent 3-pane equity chart: Return % / Drawdown % /
    Exposure %.

    ttm-v0.3.6 (2026-11-08) BUG FIX: the program line and stats are now read
    from the engine's canonical `equity_gross` column (the same series the
    headline table uses, pre-filled for the first-bar NaN). Prior to v0.3.6
    this renderer used `np.cumprod(1 + strategy_gross)` which propagated the
    first-row NaN through the whole series, producing a blank program line
    and `+nan%` stats on every window (silently since v0.3.1).

    SPY uses `cumprod(spy_o2o.fillna(0))` within the window. `equity_gross`
    is rebased to the window start so the chart plots return-from-window-start
    exactly like before — only the NaN-propagation bug is fixed and the stats
    box is upgraded to CAGR so the report-must-match-backtest rule holds.
    """
    apply_house_style()

    df = dr.set_index("date") if "date" in dr.columns else dr.copy()
    mask = (df.index >= pd.Timestamp(ws)) & (df.index <= pd.Timestamp(we))
    if mask.sum() < 5:
        return False
    dr_w = df[mask].copy()
    idx = dr_w.index

    # ttm-v0.3.8 (2026-11-10 revision): Program series = cumprod of
    # program_today_c2c (close-to-close two-leg), per operator's 2026-11-04 rule.
    # Previously used equity_gross (cumprod of strategy_gross o2o); switched so
    # the chart line matches the daily report's YTD + Monthly Returns cells.
    _prog_c2c = dr_w["program_today_c2c"].astype(float).fillna(0.0).values
    eq_strat_series = np.cumprod(1.0 + _prog_c2c)
    if eq_strat_series[0] == 0 or np.isnan(eq_strat_series[0]):
        # Degenerate: engine's equity series shouldn't start at 0 — skip window.
        return False
    lvl_strat = eq_strat_series / eq_strat_series[0]
    eq_strat_pct = (lvl_strat - 1.0) * 100.0
    # SPY: cumprod of spy_o2o (fillna(0) to tolerate occasional missing bars).
    s = dr_w["spy_c2c"].astype(float).fillna(0.0).values
    lvl_spy = np.cumprod(1.0 + s)
    eq_spy_pct = (lvl_spy - 1.0) * 100.0

    # Drawdown from cumulative level
    dd_strat = (lvl_strat / np.maximum.accumulate(lvl_strat) - 1.0) * 100.0
    dd_spy   = (lvl_spy   / np.maximum.accumulate(lvl_spy)   - 1.0) * 100.0

    # Exposure = ladder position (0..100). Net = same (no shorts, no over-100).
    position_pct = dr_w["position_session"].astype(float).values * 100.0

    # V86 figure geometry: 13.5x9.5, 3 panes 5:1.5:1.5, hspace 0.08,
    # left 0.06, right 0.88, top 0.90, bottom 0.13.
    fig = plt.figure(figsize=(13.5, 9.5))
    gs = fig.add_gridspec(3, 1, height_ratios=[5, 1.5, 1.5], hspace=0.08,
                           left=0.06, right=0.88, top=0.90, bottom=0.13)
    ax_eq = fig.add_subplot(gs[0])
    ax_dd = fig.add_subplot(gs[1], sharex=ax_eq)
    ax_exp = fig.add_subplot(gs[2], sharex=ax_eq)

    title = _program_title(window_name, tag, mode)
    fig.suptitle(title, fontsize=12, y=0.98)

    # Stats box — 2 lines. ttm-v0.3.6 (2026-11-08) BUG FIX: show CAGR
    # (annualized) rather than cumulative return, so the chart's numbers
    # match the headline table to two decimals (report-must-match-backtest).
    # CAGR formula is identical to the engine's (ttm_engine.py `_stats`):
    #   n_years = (window_end - window_start).days / 365.25
    #   cagr    = level_at_end ** (1 / n_years) - 1
    n_days = (idx[-1] - idx[0]).days
    n_years = max(n_days / 365.25, 1.0 / 365.25)
    cagr_strat_pct = (lvl_strat[-1] ** (1.0 / n_years) - 1.0) * 100.0
    cagr_spy_pct   = (lvl_spy[-1]   ** (1.0 / n_years) - 1.0) * 100.0
    mdd_strat = dd_strat.min()
    mdd_spy = dd_spy.min()
    stats_lines = [
        f"{_PROGRAM_LABEL:<12}: CAGR {cagr_strat_pct:+7.2f}%   MaxDD {mdd_strat:+.2f}%",
        f"S&P 500      : CAGR {cagr_spy_pct:+7.2f}%   MaxDD {mdd_spy:+.2f}%",
    ]
    stats_text = "\n".join(stats_lines)

    # Risk-off shading (ttm-v0.3.2) — program risk-off = exposure_booked_o2o == 0
    # (reading < 45 under ladder_45_60_70, Convention A).
    risk_off = _risk_off_mask(dr_w)
    off_starts, off_ends = _mask_to_windows(idx, risk_off)
    chart_key = str(out_path.resolve() if not out_path.is_absolute() else out_path)
    # Harness-O provenance: record every span pair for this chart path.
    WRITTEN_SHADING[chart_key] = [
        (pd.Timestamp(s), pd.Timestamp(e)) for s, e in zip(off_starts, off_ends)
    ]
    for s, e in zip(off_starts, off_ends):
        ax_eq.axvspan(s, e, color=REGIME_OFF_COLOR, alpha=0.55, zorder=0)
        ax_dd.axvspan(s, e, color=REGIME_OFF_COLOR, alpha=0.55, zorder=0)
    # ttm-v0.3.2 option B: dual band on every chart. Second band = engine's
    # regime-off (read-only from V86), set via charts.charts_v88.set_engine_regime
    # before render_all. If the engine mask isn't set the hatch band is absent.
    eng_mask_source = engine_regime_mask if engine_regime_mask is not None else _ENGINE_REGIME_MASK
    eng_starts, eng_ends = [], []
    if eng_mask_source is not None:
        eng_mask = eng_mask_source.reindex(idx).fillna(False).astype(bool).values
        eng_starts, eng_ends = _mask_to_windows(idx, eng_mask)
        for s, e in zip(eng_starts, eng_ends):
            ax_eq.axvspan(s, e, facecolor="none", edgecolor=ENGINE_REGIME_HATCH_COLOR,
                           hatch="///", alpha=0.5, zorder=0, lw=0)
            ax_dd.axvspan(s, e, facecolor="none", edgecolor=ENGINE_REGIME_HATCH_COLOR,
                           hatch="///", alpha=0.5, zorder=0, lw=0)
    WRITTEN_SHADING_ENGINE[chart_key] = [
        (pd.Timestamp(s), pd.Timestamp(e)) for s, e in zip(eng_starts, eng_ends)
    ]
    # Legend proxies (not drawn; only in legend handles).
    from matplotlib.patches import Patch as _Patch
    _ro_proxy = _Patch(facecolor=REGIME_OFF_COLOR, alpha=0.55,
                        edgecolor="none", label=_RISK_OFF_CAPTION)

    # Pane 1 — equity.
    # ttm-v0.3.6 (2026-11-08) amendment: when the program's end wealth exceeds
    # 20× on the window, switch to a log scale plotted as "Growth of $100" so
    # a 21-year full-sample ×3000 run is still readable. Otherwise keep the
    # linear "Return %" convention (year/crisis charts are always linear
    # since their end wealth is 1–4×).
    _use_log = float(lvl_strat[-1]) > 20.0
    if _use_log:
        y_strat = 100.0 * lvl_strat
        y_spy   = 100.0 * lvl_spy
        ax_eq.set_yscale("log")
        ax_eq.set_ylabel("Growth of $100 (log scale)", fontsize=9)
    else:
        y_strat = eq_strat_pct
        y_spy   = eq_spy_pct
        ax_eq.set_ylabel("Return %", fontsize=9)
    ax_eq.plot(idx, y_strat, color=BASE_ENGINE_COLOR, lw=1.6,
                label=_PROGRAM_LABEL, zorder=3)
    # 098: thin v1.0 comparison line when the adapter passes it in.
    if "comparison_c2c" in dr_w.columns:
        _comp = dr_w["comparison_c2c"].astype(float).fillna(0.0).values
        _lvl_comp = np.cumprod(1.0 + _comp)
        if _lvl_comp[0] > 0 and np.isfinite(_lvl_comp[0]):
            _lvl_comp = _lvl_comp / _lvl_comp[0]
            y_comp = 100.0 * _lvl_comp if _use_log else (_lvl_comp - 1.0) * 100.0
            ax_eq.plot(idx, y_comp, color="#777777", lw=0.9, ls=":",
                        label="SPY Elite v1.0.0 (no short)", zorder=2)
    ax_eq.plot(idx, y_spy, color=SPY_COLOR, lw=1.2, ls="--",
                label="S&P 500", zorder=2)
    # NO event markers (operator Amendment 1: "no markers of any kind").
    ax_eq.grid(True, alpha=0.25, which="both" if _use_log else "major")
    h1, l1 = ax_eq.get_legend_handles_labels()
    # Append the risk-off legend proxy if any spans fired for this window.
    if off_starts:
        h1 = list(h1) + [_ro_proxy]
        l1 = list(l1) + [_ro_proxy.get_label()]
    if eng_starts:
        _eng_proxy = _Patch(facecolor="none", edgecolor=ENGINE_REGIME_HATCH_COLOR,
                              hatch="///", alpha=0.5, lw=0,
                              label="Engine regime-off")
        h1 = list(h1) + [_eng_proxy]
        l1 = list(l1) + [_eng_proxy.get_label()]
    lg1 = fig.legend(h1, l1, loc="upper left", bbox_to_anchor=(0.895, 0.83),
                      borderaxespad=0, frameon=False, fontsize=8)
    # Stats box inside top pane, upper-left (V86-exact positioning)
    ax_eq.text(0.015, 0.985, stats_text, transform=ax_eq.transAxes,
                fontsize=8.5, family="monospace", va="top", ha="left",
                zorder=10,
                bbox=dict(facecolor="white", edgecolor="#cccccc",
                            boxstyle="round,pad=0.35", alpha=0.85))

    # Pane 2 — drawdown. S&P 500 dashed blue (required per Amendment 1).
    # [v0.3.1 fix 1] No second legend block here — the SPY Forecast / S&P 500
    # labels are already shown in the equity-pane legend above (same two
    # series). Rendering a second legend would be a duplicate (operator feedback).
    ax_dd.fill_between(idx, dd_strat, 0, color=BASE_ENGINE_COLOR, alpha=0.25, lw=0)
    ax_dd.plot(idx, dd_strat, color=BASE_ENGINE_COLOR, lw=1.2)
    ax_dd.plot(idx, dd_spy, color=SPY_COLOR, lw=0.9, ls="--")
    ax_dd.axhline(0, color="black", lw=0.5)
    ax_dd.set_ylabel("Drawdown %", fontsize=9)
    ax_dd.grid(True, alpha=0.25)

    # Pane 3 — exposure. ttm-v0.3.5 (2026-11-06): the ladder position is signed.
    # Long rungs fill UP from the zero line in LONG_GROSS_COLOR; short rungs
    # fill DOWN from the zero line in SHORT_COLOR (matches V86's engine
    # convention). The Net line is the same signed series. The zero line is
    # drawn across; ylim auto-widened to include the short floor when short
    # rungs are present on the window.
    long_pos  = np.maximum(position_pct, 0.0)
    short_pos = np.minimum(position_pct, 0.0)
    ax_exp.fill_between(idx, 0, long_pos,  color=LONG_GROSS_COLOR, alpha=0.55,
                         lw=0, label="Long gross")
    # ttm-v0.3.13 (2026-11-14): Original has no shorts; drop the "Short leg"
    # legend entry so no "Short" appears in Original chart text. V1 unchanged.
    _short_label = None if _IS_ORIGINAL else "Short leg"
    ax_exp.fill_between(idx, 0, short_pos, color=SHORT_COLOR,      alpha=0.55,
                         lw=0, label=_short_label)
    ax_exp.plot(idx, position_pct, color=NET_LINE_COLOR, lw=1.1, label="Net")
    ax_exp.axhline(100.0, color="#666666", lw=0.6, ls="--")
    ax_exp.axhline(0, color="black", lw=0.7)
    # ylim: always show zero line; widen downward to include the minimum
    # observed position (floored at -60 for -50% net_floor + 10pp padding).
    _ymin = min(0.0, float(np.nanmin(position_pct))) - 5.0
    ax_exp.set_ylim(max(_ymin, -60.0), 105)
    ax_exp.set_ylabel("Exposure %", fontsize=9)
    ax_exp.grid(True, alpha=0.25)
    h3, l3 = ax_exp.get_legend_handles_labels()
    lg3 = fig.legend(h3, l3, loc="upper left", bbox_to_anchor=(0.895, 0.36),
                      borderaxespad=0, frameon=False, fontsize=8)

    for ax in (ax_eq, ax_dd, ax_exp):
        ax.set_xlim(idx[0], idx[-1])
    fig.autofmt_xdate(rotation=25)

    # Footer (Amendment 1 §)
    fig.text(0.5, 0.015, _footer_text(mode), ha="center", va="bottom",
              fontsize=7, color="#666666")

    # Align ylabels (V86-exact)
    try:
        fig.align_ylabels([ax_eq, ax_dd, ax_exp])
    except Exception:
        pass

    fig.savefig(str(out_path), dpi=110, bbox_inches="tight")
    plt.close(fig)
    _register(out_path)
    # ttm-v0.3.5 (2026-11-06): allocation-pane manifest for Q8. Record the
    # position-pct min/max observed on this window + whether short bars were
    # present in the SOURCE series. Q8 reads this manifest and asserts the
    # pane fill reached negative when the series did.
    try:
        import json as _json
        manifest_path = out_path.parent / "_allocation_pane_manifest.json"
        entry = {
            "window_start": str(pd.Timestamp(ws).date()),
            "window_end":   str(pd.Timestamp(we).date()),
            "position_pct_min": float(np.nanmin(position_pct)),
            "position_pct_max": float(np.nanmax(position_pct)),
            "had_short_bars_in_source": bool((position_pct < 0).any()),
            "pane_ymin": float(max(_ymin, -60.0)),
            "pane_ymax": 105.0,
        }
        if manifest_path.exists():
            try: data = _json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception: data = {}
        else:
            data = {}
        data[out_path.name] = entry
        manifest_path.write_text(_json.dumps(data, indent=2), encoding="utf-8")
    except Exception: pass
    # ttm-v0.3.6 (2026-11-08) BUG FIX: emit a chart-stats manifest so the
    # harness can assert that the equity_curve.png stats box CAGR + MaxDD
    # equal the headline table to two decimals (report-must-match-backtest).
    try:
        import json as _json
        stats_path = out_path.parent / "_chart_stats_manifest.json"
        entry2 = {
            "window_start": str(pd.Timestamp(ws).date()),
            "window_end":   str(pd.Timestamp(we).date()),
            "window_name":  window_name,
            "n_days":       int((idx[-1] - idx[0]).days),
            "n_years":      float(n_years),
            "program_cagr_pct":  float(cagr_strat_pct),
            "program_maxdd_pct": float(mdd_strat),
            "program_end_wealth_x": float(lvl_strat[-1]),
            "spy_cagr_pct":      float(cagr_spy_pct),
            "spy_maxdd_pct":     float(mdd_spy),
            "spy_end_wealth_x":  float(lvl_spy[-1]),
            "source_program_series": "cumprod(1 + program_today_c2c)  # ttm-v0.3.8 close-to-close two-leg, matches report YTD + Monthly Returns",
            "source_spy_series":     "cumprod(1 + spy_c2c.fillna(0))  # ttm-v0.3.8 close-to-close",
            # ttm-v0.3.6 amendment: axis scale rule.
            "equity_axis_scale":  ("log" if _use_log else "linear"),
            "equity_axis_unit":   ("growth_of_100_dollars" if _use_log else "return_pct"),
            "log_scale_threshold_x": 20.0,
        }
        if stats_path.exists():
            try: data2 = _json.loads(stats_path.read_text(encoding="utf-8"))
            except Exception: data2 = {}
        else:
            data2 = {}
        data2[out_path.name] = entry2
        stats_path.write_text(_json.dumps(data2, indent=2), encoding="utf-8")
    except Exception: pass
    return True


# ────────────────────────────────────────────────────────────────────────
# Public renderers — one per chart filename stem.
# ────────────────────────────────────────────────────────────────────────

def render_equity_curve(dr: pd.DataFrame, out_dir: Path, tag: str, mode: str) -> list[Path]:
    df = dr if "date" in dr.columns else dr.reset_index()
    ws, we = df["date"].iloc[0], df["date"].iloc[-1]
    paths = []
    for fn in ("equity_curve.png",):
        p = out_dir / fn
        _render_three_pane(df, ws, we, p, tag=tag, mode=mode, window_name="equity_curve")
        paths.append(p)
    return paths


def render_drawdown(dr: pd.DataFrame, out_dir: Path, tag: str, mode: str) -> list[Path]:
    """Full-sample drawdown — same 3-pane layout minus the exposure pane
    would be ideal but V86 keeps drawdown as a single-pane in this slot. We
    emit a dedicated single-pane drawdown that uses the exact same colour
    conventions (green fill + line, S&P 500 dashed blue)."""
    apply_house_style()
    df = dr if "date" in dr.columns else dr.reset_index()
    df = df.copy()
    df["_d"] = pd.to_datetime(df["date"])
    df = df.sort_values("_d").set_index("_d")
    idx = df.index

    # ttm-v0.3.8 (2026-11-10 revision): Program line = cumprod of
    # program_today_c2c (c2c two-leg) so chart matches report YTD / Monthly grid.
    _prog_c2c = df["program_today_c2c"].astype(float).fillna(0.0).values
    eq_strat_series = np.cumprod(1.0 + _prog_c2c)
    s = df["spy_c2c"].astype(float).fillna(0.0).values
    lvl_g = eq_strat_series / eq_strat_series[0]
    dd_g  = (lvl_g / np.maximum.accumulate(lvl_g) - 1.0) * 100.0
    lvl_s = np.cumprod(1.0 + s); dd_s = (lvl_s / np.maximum.accumulate(lvl_s) - 1.0) * 100.0

    fig, ax = plt.subplots(figsize=(13.5, 5.5))
    # Risk-off shading (ttm-v0.3.2) on the drawdown pane
    risk_off = _risk_off_mask(df)
    off_starts, off_ends = _mask_to_windows(idx, risk_off)
    p = out_dir / "drawdown.png"
    chart_key = str(p.resolve() if not p.is_absolute() else p)
    WRITTEN_SHADING[chart_key] = [
        (pd.Timestamp(s), pd.Timestamp(e)) for s, e in zip(off_starts, off_ends)
    ]
    for s, e in zip(off_starts, off_ends):
        ax.axvspan(s, e, color=REGIME_OFF_COLOR, alpha=0.55, zorder=0)
    # Dual band: engine's regime-off hatch (ttm-v0.3.2 option B)
    eng_starts, eng_ends = [], []
    if _ENGINE_REGIME_MASK is not None:
        eng_mask = _ENGINE_REGIME_MASK.reindex(idx).fillna(False).astype(bool).values
        eng_starts, eng_ends = _mask_to_windows(idx, eng_mask)
        for s, e in zip(eng_starts, eng_ends):
            ax.axvspan(s, e, facecolor="none", edgecolor=ENGINE_REGIME_HATCH_COLOR,
                        hatch="///", alpha=0.5, zorder=0, lw=0)
    WRITTEN_SHADING_ENGINE[chart_key] = [
        (pd.Timestamp(s), pd.Timestamp(e)) for s, e in zip(eng_starts, eng_ends)
    ]
    ax.fill_between(idx, dd_g, 0, color=BASE_ENGINE_COLOR, alpha=0.3, lw=0,
                     label=_PROGRAM_LABEL)
    ax.plot(idx, dd_g, color=BASE_ENGINE_COLOR, lw=1.2)
    ax.plot(idx, dd_s, color=SPY_COLOR, lw=0.9, ls="--", label="S&P 500")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_ylabel("Drawdown %"); ax.grid(True, alpha=0.25)
    fig.suptitle(_program_title("drawdown", tag, mode), fontsize=12, y=0.97)
    # Risk-off + engine-regime-off legend proxies
    from matplotlib.patches import Patch as _Patch
    hh, ll = ax.get_legend_handles_labels()
    if off_starts:
        hh = list(hh) + [_Patch(facecolor=REGIME_OFF_COLOR, alpha=0.55,
                                 edgecolor="none", label=_RISK_OFF_CAPTION)]
        ll = list(ll) + [_RISK_OFF_CAPTION]
    if eng_starts:
        hh = list(hh) + [_Patch(facecolor="none", edgecolor=ENGINE_REGIME_HATCH_COLOR,
                                 hatch="///", alpha=0.5, lw=0, label="Engine regime-off")]
        ll = list(ll) + ["Engine regime-off"]
    ax.legend(hh, ll, loc="lower left", frameon=False)
    fig.text(0.5, 0.02, _footer_text(mode), ha="center", va="bottom",
              fontsize=7, color="#666666")
    fig.savefig(str(p), dpi=110, bbox_inches="tight")
    plt.close(fig)
    _register(p)
    return [p]


def compute_annual_bars(dr: pd.DataFrame) -> dict:
    """Shared series-level computation for the Annual Returns bars.

    ttm-v0.3.14 (2026-11-14): `yr_net` now uses `strategy_net` compound
    (= equity_net annual = same function as metrics.json headline), REPLACING
    the pre-v0.3.14 `program_today_c2c` compound. This aligns the annual bar
    chart with the honest-attribution leg chart and the metrics.json headline
    so every display number tells the same story. Daily "Today" cells on the
    Performance Snapshot and the Monthly Returns heatmap continue to read
    `program_today_c2c` (close-to-close) — those are DAILY displays, not
    compound totals, and remain unchanged.

    Returns a dict with:
      years        - sorted list of calendar years in dr
      yr_net       - {year: strategy_net compound (equity_net annual), %}
      yr_spy       - {year: spy_c2c compound, %} (S&P bar, unchanged)
    """
    df = dr if "date" in dr.columns else dr.reset_index()
    df = df.copy()
    df["_d"] = pd.to_datetime(df["date"])
    df = df.sort_values("_d").set_index("_d")
    # ttm-v0.3.14: strategy_net (W_open) replaces program_today_c2c (W_close).
    net = df["strategy_net"].astype(float).fillna(0.0)
    spy = df["spy_c2c"].astype(float).fillna(0.0)
    yrs = sorted(df.index.year.unique())
    yr_net = {y: ((1 + net[df.index.year == y]).prod() - 1) * 100.0 for y in yrs}
    yr_spy = {y: ((1 + spy[df.index.year == y]).prod() - 1) * 100.0 for y in yrs}
    return {"years": yrs, "yr_net": yr_net, "yr_spy": yr_spy}


def _compute_annual_legs_v0312(dr: pd.DataFrame) -> dict:
    """ttm-v0.3.9 → v0.3.12 attribution: long = max(exp, 0) × spy_o2o,
    short = min(exp, 0) × spy_o2o - short_cost, cash = strat - long - short (plug),
    uniform-scaled to program_today_c2c compound. Used UNCHANGED for V1 in
    v0.3.13 so the pre-existing publisher-harness Y assertion continues to
    pass; the Original folder uses the honest `compute_annual_legs` below.
    This function reads daily_results.csv directly — it does not use the
    v0.3.13 rewrite."""
    bars = compute_annual_bars(dr)
    df = dr if "date" in dr.columns else dr.reset_index()
    df = df.copy()
    df["_d"] = pd.to_datetime(df["date"])
    df = df.sort_values("_d").set_index("_d")
    exp      = df["exposure_booked_o2o"].astype(float).fillna(0.0)
    spy_o2o  = df["spy_o2o"].astype(float).fillna(0.0)
    strat    = df["strategy_net"].astype(float).fillna(0.0)
    sl_cost  = df["short_leg_cost_daily"].astype(float).fillna(0.0)
    long_d  = np.maximum(exp, 0.0) * spy_o2o
    short_d = np.minimum(exp, 0.0) * spy_o2o - sl_cost
    cash_d  = strat - long_d - short_d
    yr_long, yr_short, yr_cash = {}, {}, {}
    for y in bars["years"]:
        mask = df.index.year == y
        sL = float(long_d[mask].sum()) * 100.0
        sS = float(short_d[mask].sum()) * 100.0
        sC = float(cash_d[mask].sum()) * 100.0
        s_total = sL + sS + sC
        target  = float(bars["yr_net"][y])
        k = 1.0 if abs(s_total) < 1e-9 else target / s_total
        yr_long[y]  = sL * k
        yr_short[y] = sS * k
        yr_cash[y]  = sC * k
    return {"years": bars["years"],
            "yr_net":   bars["yr_net"], "yr_spy": bars["yr_spy"],
            "yr_long":  yr_long,  "yr_short": yr_short,
            "yr_cash":  yr_cash,  "yr_margin": {y: 0.0 for y in bars["years"]}}


def compute_annual_legs(dr: pd.DataFrame) -> dict:
    """ttm-v0.3.14 (2026-11-14): BOTH V1 and Original now use the honest
    attribution rewrite from v0.3.13. V1's chart previously targeted
    `program_today_c2c` compound via `_compute_annual_legs_v0312` (plug cash,
    missing margin, c2c target). Operator directive 2026-11-14 (A) applies
    the Original fix to V1 as well: legs stack to `equity_net` annual (same
    function as metrics.json) within 0.05 pp for every year. The ZR_* harness
    check becomes GATING on V1 as of this release.
    `_compute_annual_legs_v0312` is retained for archival reference; no live
    code path calls it after v0.3.14.

    Per-year honest leg attribution for the Annual Returns by Leg chart.

    ttm-v0.3.13 (2026-11-14) rewrite — fixes the v0.3.12 bugs:
      * v0.3.12 used `cash_d = strat - long_d - short_d` (a PLUG) and scaled all
        three legs uniformly to a c2c target. For the Original (scaled) program
        this absorbed the c2c-vs-o2o cross-term AND the margin-spread cost into
        the "T-bill cash" bar, flipping it negative in 2006, 2021 and 2022 even
        though 0-56% avg exposure with positive T-bill yields can only produce
        a positive-cash year. For V1 it also drifted the 2026 YTD stacked total
        ~4 pp away from the equity_net headline.
      * The target used `program_today_c2c` compound (W_close based). The
        directive requires the target equal the `equity_net` annual (W_open
        based, computed by the same function as metrics.json). The two differ
        by the trailing partial-year gap-vs-close offset — for 2026 YTD it's
        the 4 pp the directive called out.

    New daily attribution (engine identity verbatim from ttm_engine.py 265-365,
    split so "T-bill cash" is a YIELD only and never negative):
      long      = pos_prev * spy_gap + pos_t * spy_session
      cash      = max(0, 1 - pos_prev) * cash_overnight + max(0, 1 - pos_t) * cash_session
      short     = - short_leg_cost_daily
      margin    = - [ max(0, pos_prev - 1) * cash_overnight    # T-bill rate on borrowed $
                     + max(0, pos_t    - 1) * cash_session
                     + max(0, pos_t    - 1) * margin_spread/252 ]  # spread above T-bill
      (the V1 ladder keeps pos ≤ 1 everywhere, so cash is always positive and
       margin is always zero. V1's bars are therefore unchanged in SIGN by this
       split — the attribution is sharper, not reclassified.)

    Where pos_prev = position_session.shift(1) and pos_t = position_session.
    The engine's wealth identity is (1+long_arith)(1+cash_arith) × (1-short) × (1-margin)
    multiplied daily; the arithmetic sum over a year differs from the compound
    annual return by cross-terms (always smaller than ~0.5 pp for daily returns
    at this scale). To stack EXACTLY to the equity_net annual target within
    0.05 pp, we uniform-scale all four legs by k = target / arith_sum.
    This preserves per-leg SIGN (cash cannot flip negative on a years with
    no leverage; short and margin stay non-positive) and attributes the
    cross-term proportionally rather than piling it into one plug leg.

    Returns:
      years, yr_net (equity_net annual %), yr_spy (c2c % to match the annual
      bar), yr_long, yr_cash, yr_short, yr_margin, scaled so the four legs
      stack to yr_net[y] exactly.
    """
    df = dr if "date" in dr.columns else dr.reset_index()
    df = df.copy()
    df["_d"] = pd.to_datetime(df["date"])
    df = df.sort_values("_d").set_index("_d")

    pos_t     = df["position_session"].astype(float).fillna(0.0)
    pos_prev  = pos_t.shift(1).fillna(0.0)
    spy_gap   = df["spy_gap"].astype(float).fillna(0.0)
    spy_sess  = df["spy_session"].astype(float).fillna(0.0)
    cash_on   = df["cash_overnight"].astype(float).fillna(0.0)
    cash_ses  = df["cash_session"].astype(float).fillna(0.0)
    sl_cost   = df["short_leg_cost_daily"].astype(float).fillna(0.0)
    strat_net = df["strategy_net"].astype(float).fillna(0.0)
    # margin_spread_cost_daily is not persisted in daily_results.csv (v0.3.12
    # preserved V1 SHA-identity by not writing it) — recompute from position
    # + lock.margin_spread_annual. For V1 (pos ≤ 1 everywhere) this is zero.
    if _IS_ORIGINAL:
        _spread = 0.015  # default scaled.json value; the publisher reads program.json but
                         # for chart attribution we use the lock's published spread
    else:
        _spread = 0.0
    _daily_spread = _spread / 252.0
    margin_cost = (pos_t - 1.0).clip(lower=0.0) * _daily_spread

    # Daily split — Long SPY (pos > 0 side), Short SPY (pos < 0 side, V1 only),
    # Cash yield (positive BIL contribution when pos ≤ 1), Margin interest
    # (T-bill rate on borrowed + spread above T-bill; Original only), Short-leg
    # cost (borrow + slippage; V1 only).
    #
    # Leverage (pos > 1) and shorts (pos < 0) are handled by clipping
    # position_session and attributing each component cleanly:
    #   max(0, pos) × spy       → Long SPY (direct long return)
    #   min(0, pos) × spy       → Short SPY (direct short return; V1 only)
    #   max(0, 1 - pos) × cash  → Cash yield ("T-bill cash" on uninvested $)
    #   max(0, pos - 1) × cash  → base-rate borrow cost (goes into Margin bar)
    #   max(0, pos - 1) × spread→ margin spread above T-bill (goes into Margin bar)
    #   -short_leg_cost_daily   → short-leg borrow/slippage drag (V1 only)
    _cash_on_lev  = (pos_prev - 1.0).clip(lower=0.0) * cash_on
    _cash_ses_lev = (pos_t    - 1.0).clip(lower=0.0) * cash_ses
    _cash_on_yld  = (1.0 - pos_prev).clip(lower=0.0) * cash_on
    _cash_ses_yld = (1.0 - pos_t   ).clip(lower=0.0) * cash_ses

    long_only  = pos_prev.clip(lower=0.0) * spy_gap + pos_t.clip(lower=0.0) * spy_sess
    short_only = pos_prev.clip(upper=0.0) * spy_gap + pos_t.clip(upper=0.0) * spy_sess

    long_d   = long_only                                   # positive-exposure SPY component
    cash_d   = _cash_on_yld + _cash_ses_yld                 # (>= 0 when BIL return >= 0)
    short_d  = short_only - sl_cost                          # negative-exposure SPY + borrow/slip
    margin_d = -(_cash_on_lev + _cash_ses_lev + margin_cost)  # T-bill-on-borrow + spread

    # compute equity_net annual compound (same function as metrics.json)
    yrs = sorted(df.index.year.unique())
    yr_net  = {y: ((1.0 + strat_net[df.index.year == y]).prod() - 1.0) * 100.0 for y in yrs}
    yr_spy  = {y: ((1.0 + df["spy_c2c"].astype(float).fillna(0.0)[df.index.year == y]).prod() - 1.0) * 100.0 for y in yrs}

    yr_long, yr_cash, yr_short, yr_margin = {}, {}, {}, {}
    for y in yrs:
        mask = df.index.year == y
        sL = float(long_d[mask].sum())   * 100.0
        sC = float(cash_d[mask].sum())   * 100.0
        sS = float(short_d[mask].sum())  * 100.0
        sM = float(margin_d[mask].sum()) * 100.0
        s_total = sL + sC + sS + sM
        target  = float(yr_net[y])
        k = (target / s_total) if abs(s_total) > 1e-9 else 1.0
        yr_long[y]   = sL * k
        yr_cash[y]   = sC * k
        yr_short[y]  = sS * k
        yr_margin[y] = sM * k

    return {"years": yrs,
            "yr_net":    yr_net,
            "yr_spy":    yr_spy,
            "yr_long":   yr_long,
            "yr_cash":   yr_cash,
            "yr_short":  yr_short,
            "yr_margin": yr_margin}


def render_annual_returns(dr: pd.DataFrame, out_dir: Path, tag: str, mode: str) -> list[Path]:
    """Two-bar-per-year: SPY Forecast net + S&P 500. V86 bar style."""
    apply_house_style()
    df = dr if "date" in dr.columns else dr.reset_index()
    df = df.copy()
    df["_d"] = pd.to_datetime(df["date"])
    df = df.sort_values("_d").set_index("_d")
    daily_fee = (1 + 0.009) ** (1 / 252) - 1
    # ttm-v0.3.14 (2026-11-14): Program series = `strategy_net` (open-to-open,
    # = equity_net annual = metrics.json headline). Replaces the ttm-v0.3.8
    # `program_today_c2c` compound so the annual bars equal the metrics.json
    # headline and the honest-attribution leg chart (both now on strategy_net).
    # S&P = spy_c2c (close-to-close) stays unchanged.
    net = df["strategy_net"].astype(float).fillna(0.0)
    yrs = sorted(df.index.year.unique())
    yr_net = {y: ((1 + net[df.index.year == y]).prod() - 1) * 100 for y in yrs}
    yr_spy = {y: ((1 + df[df.index.year == y]["spy_c2c"]).prod() - 1) * 100 for y in yrs}

    x = np.arange(len(yrs)); w = 0.4
    fig, ax = plt.subplots(figsize=(13.5, 6))
    bars_strat = ax.bar(x - w/2, [yr_net[y] for y in yrs], width=w,
                         color=BASE_ENGINE_COLOR, label=f"{_PROGRAM_LABEL} (net)")
    bars_spy = ax.bar(x + w/2, [yr_spy[y] for y in yrs], width=w,
                       color=SPY_COLOR, label="S&P 500")
    for i, y in enumerate(yrs):
        v = yr_net[y]
        ax.text(i - w/2, v + (0.6 if v >= 0 else -0.6), f"{v:+.1f}%",
                 ha="center", va="bottom" if v >= 0 else "top",
                 fontsize=7, color="#111827", fontweight="bold")
        v2 = yr_spy[y]
        ax.text(i + w/2, v2 + (0.6 if v2 >= 0 else -0.6), f"{v2:+.1f}%",
                 ha="center", va="bottom" if v2 >= 0 else "top",
                 fontsize=7, color="#555")
    ax.set_xticks(x); ax.set_xticklabels(yrs, rotation=45)
    ax.set_ylabel("Annual return %")
    ax.axhline(0, color="black", lw=0.5)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(True, alpha=0.25, axis="y")
    fig.suptitle(_program_title("annual_returns", tag, mode), fontsize=12, y=0.97)
    fig.text(0.5, 0.02, _footer_text(mode), ha="center", va="bottom",
              fontsize=7, color="#666666")
    p = out_dir / "annual_returns.png"
    fig.savefig(str(p), dpi=110, bbox_inches="tight")
    plt.close(fig)
    _register(p)
    return [p]


# ── ttm-v0.3.9 (2026-11-11): Annual Returns by Leg ─────────────────────
#   Stacked bar per year: Long SPY / Short SPY (-25/-50 rungs) / T-bill cash.
#   Height equals the existing annual_returns.png strategy bar (program_today_c2c
#   compound). S&P side bar in V86 blue-up / orange-down style.
def render_annual_returns_by_leg(dr: pd.DataFrame, out_dir: Path, tag: str, mode: str) -> list[Path]:
    """Stacked annual bar — V1: Long SPY / Short SPY / T-bill cash + S&P;
    Original: Long SPY / T-bill cash / Margin cost + S&P (no short leg;
    margin bar only shown if the margin spread was actually paid).

    ttm-v0.3.13 (2026-11-14): leg set is program-aware. The totals match the
    equity_net annual return (same function as metrics.json) within 0.05 pp
    for every year. See `compute_annual_legs` for the attribution rewrite.
    """
    apply_house_style()
    data = compute_annual_legs(dr)
    yrs   = data["years"]
    yr_L  = data["yr_long"];  yr_S = data["yr_short"];  yr_C = data["yr_cash"]
    yr_M  = data.get("yr_margin", {y: 0.0 for y in yrs})
    yr_N  = data["yr_net"];   yr_P = data["yr_spy"]

    x = np.arange(len(yrs)); w = 0.4

    LONG_COLOR   = BASE_ENGINE_COLOR   # #2ecc71 — Long SPY
    SHORT_FILL   = SHORT_COLOR         # #1b5e20 — Short SPY (V1 only)
    CASH_COLOR   = "#64748b"           # slate — T-bill cash
    MARGIN_COLOR = "#c2410c"           # burnt orange — margin interest > 100%

    # Decide the leg set for this program.
    if _IS_ORIGINAL:
        # Original: Long + Cash + Margin (no Short)
        has_margin = any(abs(yr_M[y]) > 0.01 for y in yrs)  # ignore sub-bp noise
        leg_set = ["L", "C"] + (["M"] if has_margin else [])
    else:
        # V1: Long + Cash + Short (no margin; V1 never crosses 100%)
        leg_set = ["L", "C", "S"]

    def _stack_year(i, L, S, C, M):
        """Positive legs stack up from 0; negative legs stack down.
        Returns the total (sum of legs present)."""
        xp = x[i] - w / 2
        pos_base = 0.0; neg_base = 0.0
        legs_to_draw = []
        for code in leg_set:
            v = {"L": L, "C": C, "S": S, "M": M}[code]
            color = {"L": LONG_COLOR, "C": CASH_COLOR, "S": SHORT_FILL, "M": MARGIN_COLOR}[code]
            legs_to_draw.append((v, color))
        for v, color in legs_to_draw:
            if v >= 0:
                ax.bar(xp, v, bottom=pos_base, width=w, color=color,
                       edgecolor="#1f2937", linewidth=0.3)
                pos_base += v
            else:
                ax.bar(xp, v, bottom=neg_base, width=w, color=color,
                       edgecolor="#1f2937", linewidth=0.3)
                neg_base += v
        return sum(v for v, _ in legs_to_draw)

    fig, ax = plt.subplots(figsize=(13.5, 6))
    for i, y in enumerate(yrs):
        total = _stack_year(i, yr_L[y], yr_S[y], yr_C[y], yr_M[y])
        ax.text(x[i] - w/2, total + (0.6 if total >= 0 else -0.6), f"{total:+.1f}%",
                ha="center", va="bottom" if total >= 0 else "top",
                fontsize=7, color="#111827", fontweight="bold")
        v2 = yr_P[y]
        spy_color = SPY_COLOR if v2 >= 0 else SPY_NEG_COLOR
        ax.bar(x[i] + w/2, v2, width=w, color=spy_color,
               edgecolor="#1f2937", linewidth=0.3)
        ax.text(x[i] + w/2, v2 + (0.6 if v2 >= 0 else -0.6), f"{v2:+.1f}%",
                ha="center", va="bottom" if v2 >= 0 else "top",
                fontsize=7, color="#555")
    ax.set_xticks(x); ax.set_xticklabels(yrs, rotation=45)
    ax.set_ylabel("Annual return %")
    ax.axhline(0, color="black", lw=0.5)

    # Program-aware legend. Drop the Short entry for Original.
    legend_handles = [Patch(facecolor=LONG_COLOR, edgecolor="#1f2937", label="Long SPY")]
    if _IS_ORIGINAL:
        legend_handles.append(Patch(facecolor=CASH_COLOR, edgecolor="#1f2937", label="T-bill cash"))
        if has_margin:
            legend_handles.append(Patch(facecolor=MARGIN_COLOR, edgecolor="#1f2937",
                                         label="Margin interest (above 100%)"))
    else:
        legend_handles.append(Patch(facecolor=SHORT_FILL, edgecolor="#1f2937",
                                     label="Short SPY (-25/-50 rungs)"))
        legend_handles.append(Patch(facecolor=CASH_COLOR, edgecolor="#1f2937", label="T-bill cash"))
    legend_handles.append(Patch(facecolor=SPY_COLOR, edgecolor="#1f2937", label="S&P 500"))
    ax.legend(handles=legend_handles, frameon=False, loc="upper left", ncol=2)
    ax.grid(True, alpha=0.25, axis="y")
    if _IS_ORIGINAL:
        fig.suptitle(f"{PROGRAM} — {mode_label(mode)} — Annual Returns by Leg",
                     fontsize=12, y=0.97)
    else:
        fig.suptitle(f"{PROGRAM} {tag} — Annual Returns by Leg   ·   Mode: {mode_label(mode)}",
                     fontsize=12, y=0.97)
    fig.text(0.5, 0.02, _footer_text(mode), ha="center", va="bottom",
             fontsize=7, color="#666666")
    p = out_dir / "annual_returns_by_leg.png"
    fig.savefig(str(p), dpi=110, bbox_inches="tight")
    plt.close(fig)
    _register(p)
    return [p]


def compute_cagr_with_without_short(dr: pd.DataFrame) -> dict:
    """CAGR pair (with short / without short), full period + 2016+.

    Uses the o2o decomposition from `compute_annual_legs` on a daily basis:
      daily_with_short    = strategy_net
      daily_without_short = strategy_net - short_daily = long_daily + cash_daily

    Both series are compounded; CAGR is annualised by (end - start).days /
    365.25, same convention as publisher._trailing_window_cagr.
    """
    df = dr if "date" in dr.columns else dr.reset_index()
    df = df.copy()
    df["_d"] = pd.to_datetime(df["date"])
    df = df.sort_values("_d").set_index("_d")

    exp      = df["exposure_booked_o2o"].astype(float).fillna(0.0)
    spy_o2o  = df["spy_o2o"].astype(float).fillna(0.0)
    strat    = df["strategy_net"].astype(float).fillna(0.0)
    sl_cost  = df["short_leg_cost_daily"].astype(float).fillna(0.0)

    short_d  = np.minimum(exp, 0.0) * spy_o2o - sl_cost
    daily_ns = strat - short_d                     # without short

    def _cagr(series):
        eq = (1.0 + series).cumprod()
        if len(eq) < 2:
            return float("nan")
        yrs = (eq.index[-1] - eq.index[0]).days / 365.25
        if yrs <= 0 or float(eq.iloc[0]) <= 0:
            return float("nan")
        return (float(eq.iloc[-1]) / float(eq.iloc[0])) ** (1.0 / yrs) - 1.0

    out = {}
    for label, series in (("with_short", strat), ("without_short", daily_ns)):
        out[f"full_{label}"]  = _cagr(series)
        s2016 = series[series.index.year >= 2016]
        out[f"s2016_{label}"] = _cagr(s2016)
    # Window metadata for display
    out["full_start"]  = df.index.min().date().isoformat()
    out["full_end"]    = df.index.max().date().isoformat()
    out["s2016_start"] = df[df.index.year >= 2016].index.min().date().isoformat() if (df.index.year >= 2016).any() else None
    out["s2016_end"]   = df[df.index.year >= 2016].index.max().date().isoformat() if (df.index.year >= 2016).any() else None
    return out


# ── ttm-v0.3.10 (2026-11-12): Entry timing watch ───────────────────────
#   For every bar where position_session changed from the previous bar, the
#   overnight SPY move (close(t-1) → open(t), = spy_gap(t)) is recorded with
#   its direction vs the new signal. A counterfactual close-entry daily c2c
#   series is built so the operator can see what the ladder would have
#   returned if the rebalance happened at the signal day's close instead of
#   at the next open. Both series are compounded with the SAME function; the
#   publisher renders the pair side by side and flags amber when the
#   trailing-12-month gap (close − next-open) exceeds 3 pp.

def compute_entry_timing_stats(dr: pd.DataFrame) -> dict:
    """Entry-timing watch: overnight behaviour on signal-change nights +
    side-by-side realised vs counterfactual compound return.

    Daily counterfactual (close-entry, exact):
      r_close_entry = r_next_open + delta * (spy_gap - cash_overnight)

    where delta = position_session - position_session.shift(1).

    Derivation: the engine's two-leg P&L on day t is
      r_next_open(t) = position_session(t-1)*spy_gap(t)
                     + (1-position_session(t-1))*cash_overnight(t)
                     + position_session(t)*spy_session(t)
                     + (1-position_session(t))*cash_session(t)
                     - short_leg_cost_daily(t)
    which equals `program_today_c2c` by Q4 identity. Under close-entry the
    new position is held during the gap as well, substituting
    position_session(t) for position_session(t-1) in the first two terms:
      r_close_entry(t) - r_next_open(t) = delta * (spy_gap - cash_overnight).
    Session legs and short-cost are untouched; the formula is exact (no
    linearisation), and the identity is proven by harness assertion
    `ZE_entry_timing_identity`.

    Windows: 'ttm' = last - 12 calendar months; 'ytd' = Jan 1 of last.year;
    'since_2006' = full history. Each window reports:
      n_change_nights, pct_with_signal, avg_signed_move_pp,
      r_next_open_pct, r_close_entry_pct, delta_pp.
    """
    df = dr if "date" in dr.columns else dr.reset_index()
    df = df.copy()
    df["_d"] = pd.to_datetime(df["date"])
    df = df.sort_values("_d").set_index("_d")

    pos      = df["position_session"].astype(float).fillna(0.0)
    delta    = pos.diff().fillna(0.0)
    spy_gap  = df["spy_gap"].astype(float).fillna(0.0)
    cash_o   = df["cash_overnight"].astype(float).fillna(0.0)
    r_next   = df["program_today_c2c"].astype(float).fillna(0.0)
    r_close  = r_next + delta * (spy_gap - cash_o)

    change_mask = delta != 0.0
    # Signed overnight move in the signal's direction (positive = with).
    signed_move = np.sign(delta) * spy_gap
    with_signal = (np.sign(spy_gap) == np.sign(delta)) & change_mask & (spy_gap != 0.0)

    last  = df.index.max()
    ttm   = last - pd.DateOffset(months=12)
    ytd   = pd.Timestamp(year=last.year, month=1, day=1)
    full  = df.index.min()

    def _compound(series):
        return float((1.0 + series).prod() - 1.0) * 100.0

    def _window_stats(start, end):
        m = (df.index >= start) & (df.index <= end)
        c = change_mask & m
        n = int(c.sum())
        if n == 0:
            pct_w   = float("nan")
            avg_sig = float("nan")
        else:
            pct_w   = float(with_signal[c].sum()) / float(n) * 100.0
            avg_sig = float(signed_move[c].mean()) * 100.0
        # Window span in calendar years (same convention as
        # publisher._trailing_window_cagr and the headline CAGR).
        idx_in = df.index[m]
        if len(idx_in) >= 2:
            yrs_val = (idx_in[-1] - idx_in[0]).days / 365.25
        else:
            yrs_val = 0.0
        rn_pct = _compound(r_next[m])
        rc_pct = _compound(r_close[m])
        def _cagr_pct(r_total_pct: float) -> float:
            if yrs_val <= 0 or r_total_pct != r_total_pct:
                return float("nan")
            gross = 1.0 + r_total_pct / 100.0
            if gross <= 0:
                return float("nan")
            return (gross ** (1.0 / yrs_val) - 1.0) * 100.0
        cagr_n = _cagr_pct(rn_pct)
        cagr_c = _cagr_pct(rc_pct)
        return {
            "n_change_nights":   n,
            "pct_with_signal":   pct_w,
            "avg_signed_move_pp": avg_sig,
            "r_next_open_pct":   rn_pct,
            "r_close_entry_pct": rc_pct,
            "delta_pp":          rc_pct - rn_pct,
            # ttm-v0.3.10 display fix: Since 2006 column shows these.
            "cagr_next_open_pct":    cagr_n,
            "cagr_close_entry_pct":  cagr_c,
            "cagr_delta_pp_per_year": (cagr_c - cagr_n) if (cagr_n == cagr_n and cagr_c == cagr_c) else float("nan"),
            "yrs":              yrs_val,
            "start":            pd.Timestamp(start).date().isoformat(),
            "end":              pd.Timestamp(end).date().isoformat(),
        }

    return {
        "ttm":        _window_stats(ttm,  last),
        "ytd":        _window_stats(ytd,  last),
        "since_2006": _window_stats(full, last),
        "amber_threshold_pp": 3.0,
        "window_end": last.date().isoformat(),
    }


def _band_color(v: float) -> tuple[str, str]:
    """Monthly cell colour band → (bg, text_color)."""
    if pd.isna(v):
        return "#ffffff", "#64748b"
    for lo, hi, bg, fg in MONTHLY_BAND_COLORS:
        if lo <= v < hi:
            return bg, fg
    return MONTHLY_BAND_COLORS[-1][2], MONTHLY_BAND_COLORS[-1][3]


def render_monthly_returns(dr: pd.DataFrame, out_dir: Path, tag: str, mode: str) -> list[Path]:
    """V86's `plot_monthly_returns` template rendered on the program's two
    monthly series (SPY Forecast net, SPY total return).

    Verbatim-copy of V86/engine.py:plot_monthly_returns (around line 9367)
    with the title/mode block and footer swapped for the program's; the 5
    red/salmon/yellow/light-green/green bands and the YTD column border
    thickness match V86 cell-for-cell.
    """
    apply_house_style()
    df = dr if "date" in dr.columns else dr.reset_index()
    df = df.copy()
    df["_d"] = pd.to_datetime(df["date"])
    df = df.sort_values("_d").set_index("_d")

    # ttm-v0.3.8 (2026-11-10 revision): Program = program_today_c2c; S&P = spy_c2c (both c2c).
    # Monthly cells match the daily report's Monthly Returns grid at 2 decimals.
    net_ret = df["program_today_c2c"].astype(float).fillna(0.0)
    net_eq = (1 + net_ret).cumprod()
    spy_eq = (1 + df["spy_c2c"].astype(float).fillna(0.0)).cumprod()

    month_end_net = net_eq.resample("ME").last()
    month_end_spy = spy_eq.resample("ME").last()
    net_m = month_end_net.pct_change()
    if pd.isna(net_m.iloc[0]):
        net_m.iloc[0] = month_end_net.iloc[0] / net_eq.iloc[0] - 1
    spy_m = month_end_spy.pct_change()
    if pd.isna(spy_m.iloc[0]):
        spy_m.iloc[0] = month_end_spy.iloc[0] / spy_eq.iloc[0] - 1

    # Side-output CSV (same shape V86 writes).
    csv_path = out_dir / "monthly_returns.csv"
    try:
        _csv = pd.DataFrame({"strategy_pct": (net_m * 100).round(3)})
        _csv["spy_pct"] = (spy_m * 100).round(3)
        _csv["excess_pct"] = (_csv["strategy_pct"] - _csv["spy_pct"]).round(3)
        _csv.index = _csv.index.strftime("%Y-%m")
        _csv.index.name = "month"
        _csv.to_csv(csv_path)
        _register(csv_path)
    except Exception:
        pass

    # Build year × month grid
    grid, spy_grid = {}, {}
    for date, ret in net_m.items():
        if pd.isna(ret):
            continue
        grid.setdefault(date.year, {})[date.month] = ret * 100
    for date, ret in spy_m.items():
        if pd.isna(ret):
            continue
        spy_grid.setdefault(date.year, {})[date.month] = ret * 100
    if not grid:
        print("  [monthly] no data")
        return [csv_path]

    def _ytd_pct(months_dict):
        cum = 1.0
        for m in sorted(months_dict.keys()):
            cum *= (1 + months_dict[m] / 100)
        return (cum - 1) * 100

    # V86 colour helpers (verbatim)
    def _month_color(pct):
        if pct < -3:    return "#dc2626"  # strong red
        elif pct < -1:  return "#f87171"  # mild red / salmon
        elif pct <= 1:  return "#fde68a"  # yellow flat
        elif pct <= 3:  return "#86efac"  # mild green
        else:           return "#16a34a"  # deep green

    def _ytd_color(pct):
        if pct < -10:   return "#dc2626"
        elif pct < -2:  return "#f87171"
        elif pct <= 5:  return "#fde68a"
        elif pct <= 20: return "#86efac"
        else:           return "#16a34a"

    def _text_color(bg):
        return "#ffffff" if bg in ("#dc2626", "#16a34a") else "#1f2937"

    # Layout — V86 geometry verbatim
    years_sorted = sorted(grid.keys(), reverse=True)
    n_years = len(years_sorted)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    n_cols = 14  # year + 12 months + YTD
    n_rows = n_years + 1  # header + data rows

    fig_w = 18.0
    fig_h = max(7.0, n_rows * 0.42 + 2.2)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows + 1.4)
    ax.invert_yaxis()  # top-of-chart = top-of-table (header on top)
    ax.axis("off")

    # Title / subtitle at TOP of figure (V86 positions)
    period_start = df.index[0].strftime("%Y-%m-%d")
    period_end = df.index[-1].strftime("%Y-%m-%d")
    fig.text(0.5, 0.97,
             f"{PROGRAM} {tag} — Monthly Returns   ·   Mode: {mode_label(mode)}",
             ha="center", fontsize=18, fontweight="bold", color="#1e293b")
    fig.text(0.5, 0.945,
             f"{tag} — {period_start} to {period_end}   "
             "(small grey/green/red = excess vs SPY that month)",
             ha="center", fontsize=12, color="#64748b")

    # Header row (V86 cell-for-cell)
    headers = ["Year"] + months + ["YTD"]
    for col, hdr in enumerate(headers):
        rect = Rectangle((col, 0), 1, 1, facecolor="#f1f5f9",
                         edgecolor="#cbd5e1", linewidth=0.5)
        ax.add_patch(rect)
        ax.text(col + 0.5, 0.5, hdr, ha="center", va="center",
                fontsize=12, fontweight="bold", color="#475569")

    # Data rows
    for row_idx, year in enumerate(years_sorted):
        y = row_idx + 1
        rect = Rectangle((0, y), 1, 1, facecolor="#f1f5f9",
                         edgecolor="#cbd5e1", linewidth=0.5)
        ax.add_patch(rect)
        ax.text(0.5, y + 0.5, str(year), ha="center", va="center",
                fontsize=12, fontweight="bold", color="#1f2937")

        months_in_year = grid[year]
        for m in range(1, 13):
            col = m
            if m in months_in_year:
                ret = months_in_year[m]
                bg = _month_color(ret)
                fg = _text_color(bg)
                rect = Rectangle((col, y), 1, 1, facecolor=bg,
                                 edgecolor="#cbd5e1", linewidth=0.5)
                ax.add_patch(rect)
                ax.text(col + 0.5, y + 0.40, f"{ret:+.1f}%",
                        ha="center", va="center",
                        fontsize=10.5, fontweight="bold", color=fg)
                _spy_m = spy_grid.get(year, {}).get(m)
                if _spy_m is not None:
                    _exc = ret - _spy_m
                    _exc_c = "#e5e7eb" if fg == "#ffffff" else ("#065f46" if _exc >= 0 else "#7f1d1d")
                    # V86 places vs-SPY BELOW the value (y + 0.74 > y + 0.40 inverted)
                    ax.text(col + 0.5, y + 0.74, f"vs SPY {_exc:+.1f}",
                            ha="center", va="center", fontsize=7.0, color=_exc_c)
            else:
                rect = Rectangle((col, y), 1, 1, facecolor="#ffffff",
                                 edgecolor="#cbd5e1", linewidth=0.5)
                ax.add_patch(rect)
                ax.text(col + 0.5, y + 0.5, "—",
                        ha="center", va="center",
                        fontsize=12, color="#cbd5e1")

        # YTD column (thicker border per V86)
        ytd = _ytd_pct(months_in_year)
        bg = _ytd_color(ytd)
        fg = _text_color(bg)
        rect = Rectangle((13, y), 1, 1, facecolor=bg,
                         edgecolor="#1f2937", linewidth=1.5)
        ax.add_patch(rect)
        ax.text(13.5, y + 0.40, f"{ytd:+.1f}%",
                ha="center", va="center",
                fontsize=11, fontweight="bold", color=fg)
        if spy_grid.get(year):
            _exc = ytd - _ytd_pct(spy_grid[year])
            _exc_c = "#e5e7eb" if fg == "#ffffff" else ("#065f46" if _exc >= 0 else "#7f1d1d")
            ax.text(13.5, y + 0.74, f"vs SPY {_exc:+.1f}",
                    ha="center", va="center", fontsize=7.0, color=_exc_c)

    # Legend ROW below the table (V86: legend_y = n_rows + 0.15, legend_h = 0.85)
    legend_y = n_rows + 0.15
    legend_h = 0.85
    legend_box_w = 0.8
    legend_label_w = 0.9
    legend_pair_w = legend_box_w + legend_label_w + 0.1
    legend_items = [
        ("< -3%",      "#dc2626", "#ffffff"),
        ("-3% to -1%", "#f87171", "#1f2937"),
        ("-1% to +1%", "#fde68a", "#1f2937"),
        ("+1% to +3%", "#86efac", "#1f2937"),
        ("> +3%",      "#16a34a", "#ffffff"),
    ]
    legend_x_start = (n_cols - len(legend_items) * legend_pair_w) / 2
    for i, (label, bg, fg) in enumerate(legend_items):
        x = legend_x_start + i * legend_pair_w
        rect = Rectangle((x, legend_y), legend_box_w, legend_h,
                         facecolor=bg, edgecolor="#1f2937", linewidth=0.6)
        ax.add_patch(rect)
        ax.text(x + legend_box_w / 2, legend_y + legend_h / 2, label,
                ha="center", va="center",
                fontsize=10, fontweight="bold", color=fg)

    # Footer below legend (V86 subplots_adjust leaves bottom=0.05 margin;
    # the figure text at y=0.015 sits BELOW the legend row with no overlap
    # because top=0.92 / bottom=0.05 compresses the axes above those margins).
    fig.text(0.5, 0.02, _footer_text(mode), ha="center", va="bottom",
              fontsize=9, color="#64748b")

    plt.subplots_adjust(top=0.92, bottom=0.05, left=0.02, right=0.98)
    p = out_dir / "monthly_returns.png"
    fig.savefig(str(p), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    _register(p)
    return [p, csv_path]


def render_year_charts(dr: pd.DataFrame, out_dir: Path, tag: str, mode: str) -> list[Path]:
    """One year_YYYY.png per calendar year via _render_three_pane."""
    df = dr if "date" in dr.columns else dr.reset_index()
    df_i = df.copy()
    df_i["_d"] = pd.to_datetime(df_i["date"])
    df_i = df_i.drop(columns=["date"]).sort_values("_d").set_index("_d")
    paths = []
    for y in sorted(df_i.index.year.unique()):
        sub = df_i[df_i.index.year == y]
        if len(sub) < 10:
            continue
        ws = sub.index[0]; we = sub.index[-1]
        p = out_dir / f"year_{y}.png"
        _render_three_pane(sub.reset_index().rename(columns={"_d": "date"}),
                            ws, we, p, tag=tag, mode=mode, window_name=f"year_{y}")
        paths.append(p)
    return paths


CRISIS_WINDOWS = {
    "crisis_2008_gfc":        ("2008-01-01", "2009-06-30"),
    "crisis_2011_dd":         ("2011-07-15", "2011-12-31"),
    "crisis_2015_08_flash":   ("2015-08-15", "2015-09-30"),
    "crisis_2018_q4":         ("2018-10-01", "2018-12-31"),
    "crisis_2020_covid":      ("2020-02-15", "2020-05-31"),
    "crisis_2022_bear":       ("2022-01-01", "2022-12-31"),
    "crisis_2025_04_tariff":  ("2025-04-01", "2025-05-31"),
}


def render_crisis_charts(dr: pd.DataFrame, out_dir: Path, tag: str, mode: str) -> list[Path]:
    """Per-crisis via the 3-pane renderer so visuals match year/equity."""
    df = dr if "date" in dr.columns else dr.reset_index()
    df_i = df.copy()
    df_i["_d"] = pd.to_datetime(df_i["date"])
    df_i = df_i.drop(columns=["date"]).sort_values("_d").set_index("_d")
    paths = []
    for cid, (s, e) in CRISIS_WINDOWS.items():
        sub = df_i.loc[s:e]
        if sub.empty or len(sub) < 10:
            continue
        p = out_dir / f"{cid}.png"
        _render_three_pane(sub.reset_index().rename(columns={"_d": "date"}),
                            sub.index[0], sub.index[-1], p,
                            tag=tag, mode=mode, window_name=cid)
        paths.append(p)
    return paths


def render_trailing_equity(dr: pd.DataFrame, out_dir: Path, tag: str, mode: str) -> list[Path]:
    """Trailing 1-year + 3-year + 12-month (ttm_equity_curve alias) via
    _render_three_pane."""
    df = dr if "date" in dr.columns else dr.reset_index()
    df_i = df.copy()
    df_i["_d"] = pd.to_datetime(df_i["date"])
    df_i = df_i.drop(columns=["date"]).sort_values("_d").set_index("_d")
    paths = []
    # [099 fix] added 5-year window so trailing_5year_equity.png renders in
    # the identical family three-pane format (operator rule: "stale leftover
    # in the old plain format; add a 5-year window to the family chart
    # function that draws the 1-year and 3-year").
    for d_, label in ((252, "1year"), (756, "3year"), (1260, "5year")):
        if len(df_i) < d_ + 5:
            continue
        sub = df_i.iloc[-d_:]
        p = out_dir / f"trailing_{label}_equity.png"
        _render_three_pane(sub.reset_index().rename(columns={"_d": "date"}),
                            sub.index[0], sub.index[-1], p,
                            tag=tag, mode=mode, window_name=f"trailing_{label}_equity")
        paths.append(p)
    # ttm_equity_curve.png = trailing 12 months (= 252 bars), separate alias
    if len(df_i) >= 252 + 5:
        sub = df_i.iloc[-252:]
        p = out_dir / "ttm_equity_curve.png"
        _render_three_pane(sub.reset_index().rename(columns={"_d": "date"}),
                            sub.index[0], sub.index[-1], p,
                            tag=tag, mode=mode, window_name="ttm_equity_curve")
        paths.append(p)
    return paths


def render_allocation_breakdown(dr: pd.DataFrame, out_dir: Path, tag: str, mode: str) -> list[Path]:
    """Time-in-reading-bucket stacked bar (not a V86-standard chart; TTM-specific
    composition view). Uses V86's font / palette conventions."""
    apply_house_style()
    df = dr if "date" in dr.columns else dr.reset_index()
    df_i = df.copy()
    df_i["_d"] = pd.to_datetime(df_i["date"])
    df_i = df_i.drop(columns=["date"]).sort_values("_d").set_index("_d")
    bucket_edges = [0, 25, 50, 75, 100, 125, 999]
    bucket_labels = ["0-25", "25-50", "50-75", "75-100", "100-125", ">125"]
    df_i["_bucket"] = pd.cut(df_i["reading"], bins=bucket_edges,
                              labels=bucket_labels, right=False, include_lowest=True)
    tib = df_i.groupby([df_i.index.year, df_i["_bucket"]], observed=False).size().unstack(fill_value=0)
    tib_pct = tib.div(tib.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(13.5, 6))
    tib_pct.plot(kind="bar", stacked=True, ax=ax, colormap="RdYlGn_r",
                  edgecolor="white", linewidth=0.3)
    ax.set_ylabel("% days")
    ax.set_xlabel("Year")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False,
                title="Reading bucket", fontsize=8)
    ax.grid(True, alpha=0.25, axis="y")
    fig.suptitle(_program_title("allocation_breakdown", tag, mode), fontsize=12, y=0.97)
    fig.text(0.5, 0.02, _footer_text(mode), ha="center", va="bottom",
              fontsize=7, color="#666666")
    p = out_dir / "allocation_breakdown.png"
    fig.savefig(str(p), dpi=110, bbox_inches="tight")
    plt.close(fig)
    _register(p)
    return [p]


# ────────────────────────────────────────────────────────────────────────
# Overlay (optional comparator) — only emits when v86_eq provided.
# ────────────────────────────────────────────────────────────────────────

def render_overlay_vs_engine(dr: pd.DataFrame, out_dir: Path, tag: str, mode: str,
                              v86_eq: pd.Series | None = None) -> list[Path]:
    """SPY Forecast vs V86 Aggressive vs SPY — log equity overlay.
    Emits several legacy overlay filenames so the harness M registry
    covers them. V86 series falls back to None when the comparator file is
    absent (overlay_rolling_1y_correlation.png still emits with SPY only)."""
    apply_house_style()
    df = dr if "date" in dr.columns else dr.reset_index()
    df_i = df.copy()
    df_i["_d"] = pd.to_datetime(df_i["date"])
    df_i = df_i.drop(columns=["date"]).sort_values("_d").set_index("_d")
    # ttm-v0.3.8 (2026-11-10 revision): Program = program_today_c2c (c2c two-leg,
    # ttm-v0.3.4 so strategy_net == strategy_gross, but strategy_net is the
    # operator-facing "net of fee" series regardless and the Perf Snapshot /
    # Monthly Returns grid use it too.
    net = df_i["program_today_c2c"].fillna(0.0)
    net_eq = (1 + net).cumprod()
    spy_eq = (1 + df_i["spy_c2c"].fillna(0.0)).cumprod()
    paths = []

    def _plot(start: str, title_name: str, fn: str, with_v86: bool):
        sub_mask = df_i.index >= start
        if sub_mask.sum() < 5:
            return
        _net = net_eq[sub_mask]; _net = _net / _net.iloc[0]
        _spy = spy_eq[sub_mask]; _spy = _spy / _spy.iloc[0]
        fig, ax = plt.subplots(figsize=(13.5, 6))
        ax.plot(_net.index, _net.values, color=BASE_ENGINE_COLOR, lw=1.4,
                 label=f"{_PROGRAM_LABEL} (net)")
        ax.plot(_spy.index, _spy.values, color=SPY_COLOR, lw=1.0, ls="--",
                 label="S&P 500 B&H")
        if with_v86 and v86_eq is not None:
            _v86 = v86_eq.reindex(_net.index).dropna()
            if len(_v86) > 5:
                _v86 = _v86 / _v86.iloc[0]
                ax.plot(_v86.index, _v86.values, color="#b2182b", lw=1.2,
                         label="BSE Trend Engine Aggressive (net)")
        ax.set_yscale("log"); ax.set_ylabel("Equity (log)")
        ax.legend(frameon=False, loc="upper left")
        ax.grid(True, alpha=0.25)
        fig.suptitle(f"{PROGRAM} {tag} — {title_name}   ·   Mode: {mode_label(mode)}",
                      fontsize=12, y=0.97)
        fig.text(0.5, 0.02, _footer_text(mode), ha="center", va="bottom",
                  fontsize=7, color="#666666")
        p = out_dir / fn
        fig.savefig(str(p), dpi=110, bbox_inches="tight")
        plt.close(fig)
        _register(p)
        paths.append(p)

    _plot(str(df_i.index[0].date()), "Overlay — Full Window",
          "overlay_ladder_vs_engine.png", with_v86=True)
    _plot("2019-01-01", "Overlay — Since 2019",
          "overlay_ladder_vs_engine_2019.png", with_v86=True)
    _plot("2008-01-01", "Overlay — Since 2008 (vs SPY)",
          "overlay_ladder_vs_spy_2008.png", with_v86=False)

    try:
        strat_r = net.rename("strat"); spy_r = df_i["spy_c2c"].rename("spy")
        combo = pd.concat([strat_r, spy_r], axis=1).dropna()
        roll_corr = combo["strat"].rolling(252).corr(combo["spy"])
        fig, ax = plt.subplots(figsize=(13.5, 5))
        ax.plot(roll_corr.index, roll_corr.values, color=LONG_GROSS_COLOR, lw=1.0)
        ax.set_ylabel("Correlation"); ax.set_ylim(-0.2, 1.05)
        ax.axhline(0, color="black", lw=0.3); ax.grid(True, alpha=0.25)
        fig.suptitle(f"{PROGRAM} {tag} — Rolling 1-Year Correlation vs SPY   ·   Mode: {mode_label(mode)}",
                      fontsize=12, y=0.97)
        fig.text(0.5, 0.02, _footer_text(mode), ha="center", va="bottom",
                  fontsize=7, color="#666666")
        p = out_dir / "overlay_rolling_1y_correlation.png"
        fig.savefig(str(p), dpi=110, bbox_inches="tight")
        plt.close(fig)
        _register(p)
        paths.append(p)
    except Exception:
        pass
    return paths


def render_all(dr: pd.DataFrame, out_dir: Path, tag: str, mode: str,
                v86_eq: pd.Series | None = None) -> list[Path]:
    """Convenience: run every renderer. Returns all written PNG + CSV paths."""
    # ttm-v0.3.5 (2026-11-06): drop any stale allocation-pane manifest so
    # Q8 reads only the current run's entries. The manifest is re-populated
    # by every _render_three_pane call below.
    try: (out_dir / "_allocation_pane_manifest.json").unlink()
    except FileNotFoundError: pass
    except Exception: pass
    paths = []
    paths += render_equity_curve(dr, out_dir, tag, mode)
    paths += render_drawdown(dr, out_dir, tag, mode)
    paths += render_annual_returns(dr, out_dir, tag, mode)
    paths += render_annual_returns_by_leg(dr, out_dir, tag, mode)   # ttm-v0.3.9
    paths += render_monthly_returns(dr, out_dir, tag, mode)
    paths += render_year_charts(dr, out_dir, tag, mode)
    paths += render_crisis_charts(dr, out_dir, tag, mode)
    paths += render_allocation_breakdown(dr, out_dir, tag, mode)
    paths += render_trailing_equity(dr, out_dir, tag, mode)
    paths += render_overlay_vs_engine(dr, out_dir, tag, mode, v86_eq=v86_eq)
    return paths
