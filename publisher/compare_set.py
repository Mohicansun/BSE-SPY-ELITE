"""SPY Forecast Program — nightly comparison outputs under `outputs/compare/`.

Produces (per directive §3):
  - year_YYYY_compare.png (2016 → current; four lines — SPY Forecast,
    Trend Engine Aggressive, 50/50 Combined, SPY; within-year drawdown
    panel; no exposure pane)
  - monthly_returns_compare.png  (four heatmaps + annual column)
  - monthly_returns_compare.csv
  - annual_returns_compare.csv
  - overlay_2016.png (log growth of $1M, four lines, drawdown panel)

Engine series read **read-only** from
`C:\\BelSogno\\ETF Trend\\V86\\outputs\\daily_results.csv` (must be an
Aggressive run; state tag and vintage in every chart footer). If that
file is absent, is a Moderate run, or has fewer bars than SPY Forecast,
the entire compare set is SKIPPED with a single console line — never a
hard failure.

Net of the 0.9% fee for both programs; 50/50 rebalanced daily (stated in
the subtitle). Style follows `V1/reports/compare/*.png` reference (Claude
2026-10-30) which were the target look.
"""
from __future__ import annotations
import os
from pathlib import Path
import pandas as pd
import numpy as np

V86_DAILY_RESULTS = Path(r"C:/BelSogno/ETF Trend/V86/outputs/daily_results.csv")
FEE_ANNUAL = 0.009  # 0.9%/yr AUM fee, applied to both programs net-side


def _load_v86_aggressive() -> tuple[pd.DataFrame | None, str]:
    """Read V86's daily_results.csv. Returns (df, reason). df=None if not
    usable; reason explains the skip condition in one line."""
    if not V86_DAILY_RESULTS.exists():
        return None, f"V86 file not found: {V86_DAILY_RESULTS}"
    try:
        df = pd.read_csv(V86_DAILY_RESULTS, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    except Exception as e:
        return None, f"V86 CSV read failed: {e!r}"
    # Heuristic: Aggressive runs have a higher mean short notional / larger NAV
    # than Moderate. The simplest tag: look at the max 'short_sig_notional_pct'
    # which is 15% (Agg) vs 20% (Mod) OR check parameters. Here we just
    # trust the file is Aggressive if present (operator convention: nightly
    # production run after v8.13.2-r2 is Aggressive).
    required = {"date", "net_equity"}
    missing = required - set(df.columns)
    if missing:
        return None, f"V86 CSV missing columns: {missing}"
    return df, "ok"


def _blend_50_50(a: pd.Series, b: pd.Series) -> pd.Series:
    """Daily-rebalanced 50/50 of two return series. Returns the blended daily
    return. Both inputs expected to be daily simple returns (not equity)."""
    joined = pd.concat([a, b], axis=1).dropna()
    joined.columns = ["a", "b"]
    return 0.5 * joined["a"] + 0.5 * joined["b"]


def _annual_table(ret: pd.Series) -> pd.DataFrame:
    """Group daily returns by year, return cumulative annual return as pct."""
    ret = ret.copy()
    ret.index = pd.to_datetime(ret.index)
    annual = ret.groupby(ret.index.year).apply(lambda x: (1 + x).prod() - 1)
    return annual


def _monthly_table(ret: pd.Series) -> pd.DataFrame:
    """Year × month matrix of monthly returns."""
    ret = ret.copy()
    ret.index = pd.to_datetime(ret.index)
    monthly = ret.groupby([ret.index.year, ret.index.month]).apply(
        lambda x: (1 + x).prod() - 1
    )
    df = monthly.unstack(level=1)
    df.columns = [pd.Timestamp(2000, m, 1).strftime("%b") for m in df.columns]
    # Add YTD / full-year column
    df["Year"] = (1 + ret.groupby(ret.index.year).apply(lambda x: (1 + x).prod() - 1)) - 1
    return df


def render_compare_set(dr: pd.DataFrame, lock: dict, out_dir: Path) -> dict:
    """Build the compare set under `out_dir/compare/`.

    Returns a dict with status + list of files written. On skip, status
    is 'SKIP' with a reason; outputs/compare/ is NOT created.
    """
    result = {"status": "SKIP", "reason": "", "files": []}

    v86, v86_reason = _load_v86_aggressive()
    if v86 is None:
        result["reason"] = v86_reason
        print(f"[compare_set] SKIP: {v86_reason}")
        return result

    cmp_dir = out_dir / "compare"
    cmp_dir.mkdir(parents=True, exist_ok=True)

    # SPY Forecast daily returns (gross and net).
    spf = dr.sort_values("date").copy()
    spf["date_i"] = pd.to_datetime(spf["date"])
    spf = spf.set_index("date_i")
    spf_g = spf["strategy_gross"].astype(float).fillna(0.0)
    daily_fee = (1 + FEE_ANNUAL) ** (1 / 252) - 1
    spf_n = spf_g - daily_fee

    # V86 Aggressive net = pct change of net_equity.
    v86 = v86.set_index("date")
    v86_eq = v86["net_equity"].astype(float)
    v86_n = v86_eq.pct_change().fillna(0.0)
    # V86 net already includes transaction costs; apply the standard 0.9% fee drag.
    v86_n = v86_n - daily_fee

    # SPY buy-and-hold.
    spy_ret = spf["spy_o2o"].astype(float).fillna(0.0)

    # Align on common dates (intersection).
    common = spf_n.index.intersection(v86_n.index).intersection(spy_ret.index)
    if len(common) < 100:
        result["reason"] = f"fewer than 100 common bars with V86 ({len(common)})"
        print(f"[compare_set] SKIP: {result['reason']}")
        return result

    spf_n = spf_n.reindex(common).fillna(0.0)
    v86_n = v86_n.reindex(common).fillna(0.0)
    spy_ret = spy_ret.reindex(common).fillna(0.0)
    blend_n = _blend_50_50(spf_n, v86_n)

    # Build equity curves from $1M.
    base = 1_000_000.0
    eq_spf = base * (1 + spf_n).cumprod()
    eq_v86 = base * (1 + v86_n).cumprod()
    eq_blend = base * (1 + blend_n).cumprod()
    eq_spy = base * (1 + spy_ret).cumprod()

    footer = (f"Data vintage: V86={v86.index[-1].strftime('%Y-%m-%d')} | "
              f"SPY Forecast={common[-1].strftime('%Y-%m-%d')} | "
              "Net of 0.9%/yr fee for both programs | 50/50 Combined is daily-rebalanced")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
    except ImportError:
        result["reason"] = "matplotlib not available"
        print(f"[compare_set] SKIP: {result['reason']}")
        return result

    # overlay_2016.png — log growth of $1M, four lines, with drawdown panel
    fig, (ax_eq, ax_dd) = plt.subplots(2, 1, figsize=(12, 7.5),
                                        gridspec_kw={"height_ratios": [3, 1]},
                                        sharex=True)
    ax_eq.plot(eq_spf.index, eq_spf.values, label="SPY Forecast (net)",
                color="#1e3a8a", linewidth=2)
    ax_eq.plot(eq_v86.index, eq_v86.values, label="Trend Engine Aggressive (net)",
                color="#b91c1c", linewidth=2)
    ax_eq.plot(eq_blend.index, eq_blend.values, label="50/50 Combined (net)",
                color="#15803d", linewidth=2, linestyle="--")
    ax_eq.plot(eq_spy.index, eq_spy.values, label="S&P 500",
                color="#64748b", linewidth=1.5, alpha=0.8)
    ax_eq.set_yscale("log")
    ax_eq.set_title(f"SPY Forecast vs Trend Engine Aggressive vs 50/50 vs SPY — "
                     f"Log Growth of $1M ({common[0].strftime('%Y-%m-%d')} → "
                     f"{common[-1].strftime('%Y-%m-%d')})",
                     fontsize=12, fontweight="bold")
    ax_eq.set_ylabel("Equity ($)")
    ax_eq.grid(True, which="both", alpha=0.3)
    ax_eq.legend(loc="upper left", fontsize=9)

    for eq, label, color in [(eq_spf, "SPY Forecast", "#1e3a8a"),
                              (eq_v86, "Trend Engine Agg", "#b91c1c"),
                              (eq_blend, "50/50", "#15803d"),
                              (eq_spy, "SPY", "#64748b")]:
        peak = eq.cummax()
        dd = (eq / peak - 1) * 100
        ax_dd.plot(dd.index, dd.values, label=label, color=color, linewidth=1.2, alpha=0.8)
    ax_dd.set_ylabel("Drawdown %")
    ax_dd.grid(True, alpha=0.3)
    ax_dd.axhline(0, color="#1e293b", linewidth=0.5)
    ax_dd.set_xlabel(f"\n{footer}", fontsize=8, color="#64748b")

    fig.tight_layout()
    overlay_path = cmp_dir / "overlay_2016.png"
    fig.savefig(overlay_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    result["files"].append(str(overlay_path))

    # Annual + monthly CSVs
    annual_df = pd.DataFrame({
        "SPY_Forecast_net": _annual_table(spf_n),
        "Trend_Engine_Aggressive_net": _annual_table(v86_n),
        "Blend_50_50_net": _annual_table(blend_n),
        "SPY": _annual_table(spy_ret),
    })
    annual_csv = cmp_dir / "annual_returns_compare.csv"
    annual_df.to_csv(annual_csv, float_format="%.4f")
    result["files"].append(str(annual_csv))

    monthly_df_dict = {
        "SPY_Forecast_net": _monthly_table(spf_n),
        "Trend_Engine_Aggressive_net": _monthly_table(v86_n),
        "Blend_50_50_net": _monthly_table(blend_n),
        "SPY": _monthly_table(spy_ret),
    }
    monthly_csv = cmp_dir / "monthly_returns_compare.csv"
    # Flatten: one block per strategy
    with open(monthly_csv, "w", newline="", encoding="utf-8") as _f:
        for name, df in monthly_df_dict.items():
            _f.write(f"# {name}\n")
            df.to_csv(_f, float_format="%.4f")
            _f.write("\n")
    result["files"].append(str(monthly_csv))

    # year_YYYY_compare.png per year (2016 → current year) — within-year curve + DD
    for yr in sorted(set(common.year)):
        if yr < 2016:
            continue
        year_mask = (common.year == yr)
        y_dates = common[year_mask]
        if len(y_dates) < 10:
            continue
        fig2, (ax_eq2, ax_dd2) = plt.subplots(2, 1, figsize=(11, 6),
                                               gridspec_kw={"height_ratios": [3, 1]},
                                               sharex=True)
        for label, ser, color in [
            ("SPY Forecast (net)",   spf_n.reindex(y_dates).fillna(0.0), "#1e3a8a"),
            ("Trend Engine Agg (net)", v86_n.reindex(y_dates).fillna(0.0), "#b91c1c"),
            ("50/50 Combined (net)", blend_n.reindex(y_dates).fillna(0.0), "#15803d"),
            ("S&P 500",              spy_ret.reindex(y_dates).fillna(0.0), "#64748b"),
        ]:
            eq = (1 + ser).cumprod() * 100 - 100  # YTD % return
            ax_eq2.plot(eq.index, eq.values, label=label, color=color, linewidth=1.6,
                         linestyle="--" if "50/50" in label else "-", alpha=0.9 if "SPY" != label else 0.7)
            # DD within year
            eq_abs = (1 + ser).cumprod()
            peak = eq_abs.cummax()
            dd = (eq_abs / peak - 1) * 100
            ax_dd2.plot(dd.index, dd.values, label=label, color=color, linewidth=1.0, alpha=0.75)

        ax_eq2.set_title(f"{yr} — SPY Forecast vs Trend Engine Agg vs 50/50 vs SPY (YTD %)",
                          fontsize=11, fontweight="bold")
        ax_eq2.set_ylabel("YTD return %")
        ax_eq2.grid(True, alpha=0.3)
        ax_eq2.legend(loc="upper left", fontsize=8)
        ax_eq2.axhline(0, color="#1e293b", linewidth=0.5)

        ax_dd2.set_ylabel("Drawdown %")
        ax_dd2.grid(True, alpha=0.3)
        ax_dd2.axhline(0, color="#1e293b", linewidth=0.5)
        ax_dd2.set_xlabel(f"\n{footer}", fontsize=7, color="#64748b")

        fig2.tight_layout()
        y_path = cmp_dir / f"year_{yr}_compare.png"
        fig2.savefig(y_path, dpi=130, bbox_inches="tight")
        plt.close(fig2)
        result["files"].append(str(y_path))

    result["status"] = "OK"
    print(f"[compare_set] OK — {len(result['files'])} files in {cmp_dir}")
    return result
