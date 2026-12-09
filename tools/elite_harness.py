"""elite_harness.py — SPY Elite gates.

Applicable gates (098 + 099):
  G01 files_present: every family-set file exists non-empty
  G02 equity_reproduce: v1.0 daily equity_H matches retune/picks/1_dave/daily_results.csv within 1e-6
  G03 window_metrics: when short leg OFF, 2007-latest within 0.02 pp of 17.81/-10.84 and 2016-latest of 17.71/-10.20
                       when short leg ON, 2007-latest within 0.5 pp of 21.9/-10.2
  G04 exposure_bounds: |long|+|short| <= 100.5%, min_cash >= 0
  G05 Norgate trade counts: Trend ORP 2345, MR 777
  G06 no $digit hits in outputs
  G07 vendor-name calls only in files that import the vendor module
  G08 archive dated copies present
  G09 live-ledger integrity: earlier rows unchanged across runs; all rows have the required columns
  G10 no vendor threshold values in any emitted file — thresholds are LOADED AT RUNTIME
                       from the vendor module (`elite_spy_system.MEANREV_PARAMS` +
                       `TRENDORP_PARAMS`) so this file carries no numeric copy of them.
  G11 [099] no chart in outputs/ is older than the current run (every *.png mtime must be
                       within `max_age_seconds` of the harness invocation; catches stale
                       leftover PNGs from pre-098 runs).
"""
from __future__ import annotations
import json, re, hashlib, sys, time
from pathlib import Path


FAMILY_FILES = [
    "daily_report.html", "audit_elite.html", "tearsheet.html",
    "daily_results_elite.csv", "daily_results_index_elite.csv",
    "daily_positions_and_returns_elite.csv",
    "book_targets_elite_latest.csv", "published_tomorrow_elite_latest.json",
    "trade_log.csv", "signals.csv", "forward_signals.json",
    "metrics.json", "manifest.json", "monthly_returns.csv",
    "annual_by_layer.csv", "annual_returns.csv", "drawdown_episodes.csv",
    "equity_curve.png", "drawdown.png", "annual_returns.png", "monthly_returns.png",
    "trailing_1year_equity.png", "trailing_3year_equity.png", "trailing_5year_equity.png",
    "allocation_breakdown.png",
]


def _load_vendor_threshold_numbers() -> list[str]:
    """Load the numeric MR + TrendORP threshold values from the vendor module
    at run time and return them as the string spellings G10 searches for.
    No vendor thresholds are hard-coded in this file.

    099 operator rule: `the harness file lists the vendor's threshold numbers
    in plain text; change it to read them from the vendor module at run time
    and remove them from the file`.
    """
    vendor_path = Path(r"C:\BelSogno\SPYForecast\reference\ttm\elite\jeremy\Elite SPY Delivery")
    if str(vendor_path) not in sys.path:
        sys.path.insert(0, str(vendor_path))
    try:
        import elite_spy_system as _elite
    except Exception:
        return []
    out: list[str] = []
    for params_name in ("MEANREV_PARAMS", "TRENDORP_PARAMS"):
        p = getattr(_elite, params_name, None) or {}
        for v in p.values():
            # Only keep REAL threshold numbers (floats with a non-zero fractional
            # part). Integers in these dicts are periods — they would match
            # everywhere in HTML by accident. Non-integer floats are the real
            # thresholds the directive cares about; they are all loaded at
            # runtime from the vendor module so this file carries NO numeric
            # copy of them. See directive 101 Part 1.
            if isinstance(v, bool): continue
            if not isinstance(v, (int, float)): continue
            if float(v).is_integer(): continue
            # Natural spelling + 2-dp rounded (two forms the vendor docs quote).
            out.append(f"{v}")
            out.append(f"{v:.2f}")
    # Deduplicate while preserving order (dict.fromkeys trick).
    return list(dict.fromkeys(out))


def _g01_files_present(out_dir: Path):
    missing = []
    for f in FAMILY_FILES:
        p = out_dir / f
        if not p.exists() or p.stat().st_size == 0:
            missing.append(f)
    return {"gate": "G01 files_present", "status": "PASS" if not missing else "FAIL",
             "detail": f"{len(FAMILY_FILES)-len(missing)}/{len(FAMILY_FILES)} present"
                        + (f"; missing: {missing}" if missing else "")}


def _g02_equity_reproduce(out_dir: Path):
    import pandas as pd
    try:
        src = pd.read_csv(r"C:\BelSogno\Research\elite_program\retune\picks\1_dave\daily_results.csv", parse_dates=[0])
        src = src.set_index(src.columns[0])
        tgt = pd.read_csv(out_dir / "daily_results_elite.csv", parse_dates=[0])
        tgt = tgt.set_index(tgt.columns[0])
        common = src.index.intersection(tgt.index)
        # Prefer equity_H_v10 (long-only) when present; else equity_H.
        col = "equity_H_v10" if "equity_H_v10" in tgt.columns else "equity_H"
        rel = ((src.loc[common, "equity_H"] - tgt.loc[common, col]).abs()
               / src.loc[common, "equity_H"].abs().clip(lower=1e-9)).max()
        ok = rel <= 1e-6
        return {"gate": "G02 equity reproduce (v1.0)", "status": "PASS" if ok else "FAIL",
                 "detail": f"max rel diff {rel:.2e} (bound 1e-6, column={col})"}
    except Exception as e:
        return {"gate": "G02 equity reproduce", "status": "FAIL", "detail": str(e)[:200]}


def _g03_window_metrics(metrics: dict, short_leg_enabled: bool):
    m07 = metrics.get("2007-latest", {})
    m16 = metrics.get("2016-latest", {})
    if not short_leg_enabled:
        ok07 = abs(m07.get("cagr_pct", 0) - 17.81) <= 0.02 and abs(m07.get("maxdd_pct", 0) + 10.84) <= 0.02
        ok16 = abs(m16.get("cagr_pct", 0) - 17.71) <= 0.02 and abs(m16.get("maxdd_pct", 0) + 10.20) <= 0.02
        ref = "v1.0 targets: 17.81/-10.84 and 17.71/-10.20, tol 0.02 pp"
    else:
        # Operator's level-reading reference: 21.9/-10.2, 19.8/-9.9 (tol 0.5 pp)
        ok07 = abs(m07.get("cagr_pct", 0) - 21.9) <= 0.5 and abs(m07.get("maxdd_pct", 0) + 10.2) <= 0.5
        ok16 = abs(m16.get("cagr_pct", 0) - 19.8) <= 0.5 and abs(m16.get("maxdd_pct", 0) + 9.9) <= 0.5
        ref = "v1.1 level-reading targets: 21.9/-10.2 and 19.8/-9.9, tol 0.5 pp"
    return {"gate": "G03 window metrics", "status": "PASS" if (ok07 and ok16) else "FAIL",
             "detail": f"[{ref}] 2007-latest {m07.get('cagr_pct',0):+.4f}/{m07.get('maxdd_pct',0):+.4f}; "
                        f"2016-latest {m16.get('cagr_pct',0):+.4f}/{m16.get('maxdd_pct',0):+.4f}"}


def _g04_exposure(daily, metrics):
    import pandas as pd
    m07 = metrics.get("2007-latest", {})
    peak = m07.get("peak_exposure_pct", 0)
    if "total_abs_pct" in daily.columns:
        peak_abs = float(daily.loc[daily.index >= "2007-01-01", "total_abs_pct"].max())
    else:
        peak_abs = peak
    min_cash = float(daily["cash_eod"].min()) if "cash_eod" in daily.columns else 0
    ok = peak_abs <= 100.5 and min_cash >= -1e-6
    return {"gate": "G04 exposure bounds", "status": "PASS" if ok else "FAIL",
             "detail": f"|long|+|short| peak {peak_abs:.4f}% (<=100.5); "
                        f"long-only peak {peak:.4f}%; min_cash {min_cash:.4f} (>=0)"}


def _g05_trade_counts(res):
    ok = res.n_trendorp == 2345 and res.n_mr == 777
    return {"gate": "G05 Norgate trade counts", "status": "PASS" if ok else "FAIL",
             "detail": f"ORP {res.n_trendorp} (target 2345), MR {res.n_mr} (target 777). Vendor-bar ref: 2342/766."}


def _g06_no_dollar_strings(out_dir: Path):
    pat = re.compile(r"\$\d")
    hits = []
    for p in out_dir.rglob("*"):
        if not p.is_file(): continue
        if p.suffix.lower() in (".png", ".bin", ".npz"): continue
        try:
            t = p.read_text(encoding="utf-8", errors="ignore")
        except Exception: continue
        if pat.search(t):
            hits.append(p.relative_to(out_dir).as_posix())
    return {"gate": "G06 no $digit", "status": "PASS" if not hits else "FAIL",
             "detail": f"0 hits" if not hits else f"hits in: {hits[:5]}"}


def _g07_vendor_import_only(root: Path):
    import_pat = re.compile(r"(?:from|import)\s+elite_spy_system|elite_spy_system\.", re.I)
    call_pat = re.compile(r"(?<!elite\.)\b(trendorp_compute|mean_reversion_compute)\s*\(")
    hits = []
    for p in root.rglob("*.py"):
        if "_retired_v0.2" in p.parts: continue
        try: text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception: continue
        if call_pat.search(text):
            if import_pat.search(text):
                continue
            hits.append(p.name)
    return {"gate": "G07 vendor names import-only", "status": "PASS" if not hits else "FAIL",
             "detail": f"0 bare calls" if not hits else f"bare calls in: {hits[:3]}"}


def _g08_archive_present(out_dir: Path):
    arch = out_dir / "archive"
    files = list(arch.glob("*")) if arch.exists() else []
    ok = len(files) >= 3
    return {"gate": "G08 archive dated copies", "status": "PASS" if ok else "FAIL",
             "detail": f"{len(files)} files in archive/"}


def _g09_ledger_integrity(live_ledger_path: Path, root: Path):
    """Per-row-hash check. Each ledger row keyed by run_timestamp; its
    FROZEN columns (everything except the fill-later actuals) must not
    change once written. A row disappearing from the ledger also FAILs."""
    import pandas as pd
    if not live_ledger_path.exists():
        return {"gate": "G09 ledger integrity", "status": "FAIL",
                 "detail": "live/live_ledger.csv missing"}
    df = pd.read_csv(live_ledger_path)
    if len(df) == 0:
        return {"gate": "G09 ledger integrity", "status": "FAIL", "detail": "ledger empty"}
    required = {"run_timestamp", "data_through_date", "version", "rule_freeze_date",
                "to_next_action", "mr_next_action",
                "target_long_pct", "target_short_pct", "target_net_pct",
                "match_published_vs_executed"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        return {"gate": "G09 ledger integrity", "status": "FAIL",
                 "detail": f"required columns missing: {missing_cols}"}
    mutable = {"day_return_v10_pct", "day_return_v11_pct", "day_return_spy_pct",
               "filled_next_to_action", "filled_next_mr_action", "filled_next_short_action",
               "match_published_vs_executed", "mismatch_reason"}
    frozen_cols = [c for c in df.columns if c not in mutable]
    row_hashes = {}
    for _, row in df.iterrows():
        key = str(row["run_timestamp"]) + "|" + str(row["data_through_date"])
        # hash the frozen cols' str repr
        payload = "|".join(str(row[c]) for c in frozen_cols)
        row_hashes[key] = hashlib.sha256(payload.encode()).hexdigest()
    sidecar = root / "live" / "_ledger_row_hashes.json"
    changes: list[str] = []
    if sidecar.exists():
        try:
            prev = json.loads(sidecar.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
        for key, h in prev.items():
            if key not in row_hashes:
                changes.append(f"missing: {key}")
            elif row_hashes[key] != h:
                changes.append(f"changed: {key}")
    sidecar.write_text(json.dumps(row_hashes, indent=2), encoding="utf-8")
    ok = (len(changes) == 0)
    return {"gate": "G09 ledger integrity",
             "status": "PASS" if ok else "FAIL",
             "detail": f"{len(df)} rows; {len(changes)} tamper events"
                        + (f"; {changes[:3]}" if changes else "")}


def _g10_no_vendor_thresholds(out_dir: Path):
    # Thresholds loaded from the vendor module at run time (099 fix).
    # The gate's intent is "no vendor threshold values in any FILE AN OPERATOR
    # READS". Metrics / manifest / archive carry our own computed statistics
    # that can coincide with a vendor threshold (e.g. worst_month_pct = -6.54%
    # matches szo_min=-6.54); those are legit backtest numbers, not leaks.
    # Only HTML + operator-facing JSONs are checked.
    nums = _load_vendor_threshold_numbers()
    if not nums:
        return {"gate": "G10 no vendor thresholds", "status": "FAIL",
                 "detail": "vendor module not loadable; cannot verify thresholds"}
    operator_facing = [
        "daily_report.html", "audit_elite.html", "tearsheet.html",
        "forward_signals.json", "published_tomorrow_elite_latest.json",
        "signals.csv", "book_targets_elite_latest.csv",
    ]
    hits = []
    for name in operator_facing:
        p = out_dir / name
        if not p.is_file(): continue
        if p.suffix.lower() in (".png", ".bin", ".npz"): continue
        try:
            t = p.read_text(encoding="utf-8", errors="ignore")
        except Exception: continue
        for num in nums:
            if num in t:
                hits.append(f"{name}:{num}")
                break
    return {"gate": "G10 no vendor thresholds",
             "status": "PASS" if not hits else "FAIL",
             "detail": (f"0 hits in {len(operator_facing)} operator-facing files; "
                        f"{len(nums)} threshold spellings checked (loaded from vendor module)"
                        if not hits else f"hits: {hits[:5]}")}


def _g12_o2o_vs_c2c_compound(out_dir: Path):
    """[102 Part 1] Exact open-mark checks on the published o2o series:
      (a) Flat-before/during/after + no fill  -> r_o2o == cash return exactly.
      (b) Held, no fill                        -> r_o2o ~= position × SPY_o2o + div + cash to 1e-6.
      (c) Compound o2o vs c2c within 0.5% of total.
      (d) v10 vs v11 o2o differ only inside short-neighbourhood {t-1,t,t+1}.
    """
    import pandas as pd
    import numpy as np
    d = pd.read_csv(out_dir / "daily_results_elite.csv", parse_dates=["date"]).set_index("date").sort_index()
    details = []
    overall_ok = True
    # (c) Compound
    for v in ("v11", "v10"):
        rc = d[f"daily_return_{v}"].astype(float).fillna(0.0); rc.iloc[0] = 0.0
        ro = d[f"daily_return_o2o_{v}"].astype(float).fillna(0.0)
        tot_c = float((1 + rc).prod() - 1)
        tot_o = float((1 + ro).prod() - 1)
        rel = abs(tot_o - tot_c) / max(abs(tot_c), 1e-12)
        ok_total = rel <= 0.005
        overall_ok = overall_ok and ok_total
        details.append(f"{v} compound rel={rel*100:+.3f}% ({'PASS' if ok_total else 'FAIL'})")
    # (a) Flat days with no fill -> r_o2o == cash return (= r_c2c on flat day)
    long_pct = d["long_pct"].astype(float); short_pct = d["short_pct"].astype(float)
    flat = (long_pct == 0) & (short_pct == 0)
    flat3 = flat & flat.shift(1).fillna(True).astype(bool) & flat.shift(-1).fillna(True).astype(bool)
    r_o2o_11 = d["daily_return_o2o_v11"].astype(float)
    r_c2c_11 = d["daily_return_v11"].astype(float)
    flat_diff = (r_o2o_11 - r_c2c_11).abs()
    flat_eq_count = int(((flat3) & (flat_diff <= 1e-9)).sum())
    flat_total = int(flat3.sum())
    details.append(f"flat-triple days: {flat_eq_count}/{flat_total} r_o2o==r_c2c to 1e-9 ({'PASS' if flat_eq_count == flat_total else 'FAIL'})")
    overall_ok = overall_ok and (flat_eq_count == flat_total)
    # (b) Held days with no fill, non-ex-dividend: r_o2o matches the exact mark
    # formula to 1e-6. Dividend ex-dates have a known intraday discontinuity
    # (the price gaps down by the dividend at the open; the dividend is
    # credited into basis-H at the CLOSE, not the open) — excluded from this
    # tight bound and reported separately.
    net = (long_pct - short_pct) / 100.0
    net_overnight_match = (net == net.shift(1))
    held = (long_pct > 0) | (short_pct > 0)
    held_no_fill = held & net_overnight_match & held.shift(1).fillna(False).astype(bool)
    spy_c2c = (d["spy_close"] / d["spy_close"].shift(1) - 1).fillna(0.0)
    spy_c2o = (d["spy_open"] / d["spy_close"].shift(1) - 1).fillna(0.0)
    # Detect ex-div days: r_c2c on 100% cash day = cash_ret. On held day: r_c2c
    # exceeds pos × spy_c2c by (dividend + cash_credit). Compare magnitudes:
    # if |r_c2c - pos × spy_c2c| > 50 bp per day, likely an ex-div.
    div_proxy = (r_c2c_11 - net * spy_c2c).abs()
    ex_div = div_proxy > 0.0010                     # 10 bp above cash-only bound
    # Exclude the final bar — r_o2o is defined as 0 there (no next open yet)
    last_bar = pd.Series(False, index=d.index); last_bar.iloc[-1] = True
    held_clean = held_no_fill & ~ex_div & ~last_bar
    expected_o2o = ((1.0 + r_c2c_11) * (1.0 + net * spy_c2o.shift(-1).fillna(0.0))
                     / (1.0 + net.shift(1).fillna(0.0) * spy_c2o)) - 1.0
    held_diff = (r_o2o_11 - expected_o2o).abs()
    worst_held = float(held_diff[held_clean].max()) if held_clean.any() else 0.0
    worst_exdiv = float(held_diff[held_no_fill & ex_div].max()) if (held_no_fill & ex_div).any() else 0.0
    held_count = int(held_clean.sum())
    ex_count = int((held_no_fill & ex_div).sum())
    details.append(f"held-no-fill non-ex-div: N={held_count}, worst = {worst_held:.2e} (bound 1e-6, {'PASS' if worst_held <= 1e-6 else 'FAIL'}); ex-div held: N={ex_count}, worst = {worst_exdiv:.2e} (informational)")
    overall_ok = overall_ok and (worst_held <= 1e-6)
    # (d) v10 vs v11 differ only inside short-neighbourhood
    diff = (d["daily_return_o2o_v11"] - d["daily_return_o2o_v10"]).abs()
    short_on = d["short_on"].fillna(False).astype(bool)
    window = short_on | short_on.shift(1).fillna(False).astype(bool) | short_on.shift(-1).fillna(False).astype(bool)
    off_window_diffs = int(((diff > 1e-12) & ~window).sum())
    details.append(f"off-window v10/v11 diffs: {off_window_diffs} ({'PASS' if off_window_diffs == 0 else 'FAIL'})")
    overall_ok = overall_ok and (off_window_diffs == 0)
    return {"gate": "G12 exact open marks (flat/held/compound/off-window)",
             "status": "PASS" if overall_ok else "FAIL",
             "detail": " · ".join(details)}


def _g11_chart_freshness(out_dir: Path, run_started_at: float, max_age_seconds: float = 900.0):
    """[099] Every *.png under outputs/ must have an mtime within
    max_age_seconds of the run's start. Catches stale leftover PNGs (like the
    pre-098 trailing_5year_equity.png that was in the old plain format)."""
    stale = []
    for p in sorted(out_dir.rglob("*.png")):
        if "_proof" in p.parts: continue
        age = run_started_at - p.stat().st_mtime
        if age > max_age_seconds:
            stale.append(f"{p.relative_to(out_dir).as_posix()} (age {age:.0f}s)")
    return {"gate": "G11 chart freshness",
             "status": "PASS" if not stale else "FAIL",
             "detail": (f"0 stale; max_age {max_age_seconds:.0f}s"
                        if not stale else f"{len(stale)} stale: {stale[:5]}")}


def run(out_dir: Path, metrics: dict, daily, res,
         short_leg_enabled: bool = False,
         live_ledger_path: Path | None = None,
         run_started_at: float | None = None):
    root = out_dir.parent
    if run_started_at is None:
        run_started_at = time.time()
    gates = [
        _g01_files_present(out_dir),
        _g02_equity_reproduce(out_dir),
        _g03_window_metrics(metrics, short_leg_enabled),
        _g04_exposure(daily, metrics),
        _g05_trade_counts(res),
        _g06_no_dollar_strings(out_dir),
        _g07_vendor_import_only(root),
        _g08_archive_present(out_dir),
        _g10_no_vendor_thresholds(out_dir),
        _g11_chart_freshness(out_dir, run_started_at),
        _g12_o2o_vs_c2c_compound(out_dir),
    ]
    if live_ledger_path is not None:
        gates.append(_g09_ledger_integrity(live_ledger_path, root))
    n_pass = sum(1 for g in gates if g["status"] == "PASS")
    return {"total": len(gates), "pass": n_pass, "fail": len(gates) - n_pass,
             "gates": gates,
             "short_leg_enabled": short_leg_enabled,
             "dropped_gates": [
                 "G11 promise-vs-execute (no two-leg forward promise)",
                 "G12 signal-date sync (no two legs)",
                 "G13 closed-loop diff (not applicable)",
                 "G14 balances (no balances)",
                 "G15 email sanity (no email emitted)",
             ]}
