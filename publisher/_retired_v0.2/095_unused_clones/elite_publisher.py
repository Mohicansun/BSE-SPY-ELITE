"""ultimate_publisher.py — ULTIMATE family outputs = the engine publisher, CLONED.

Rule (operator 2026-11-25): "clone our output files ... just change the rules to
combine them" / "formatting identical and cloned exactly for all outputs EXCEPT
the adds we made for the multi equity curves".

How:
  * publisher/engine_index_publisher_clone.py is a BYTE COPY of
    V87/adapter/index_publisher.py (v8.19.1). It is imported, not edited.
    Every patch function (holdings table, snapshot, monthly grid, charts strip,
    parity line, balance cells, footer) and every chart call is the engine code.
  * publisher/charts_v88_ultimate_clone.py is engine charts_v88.py with ONLY the
    "[ULTIMATE add]" lines (Multi-Strategy + SPY Forecast lines/rows/slice).
  * This wrapper only (a) feeds the clone the combined book in the engine
    converted schema, (b) combines the two legs' Today/Tomorrow books 50/50,
    (c) points writes at ULTIMATE/outputs (the engine is read-only), and (d) swaps
    names: header, footer, email subject, chart titles.

Read-only on the engine (V87) and SPY Forecast V1. Never writes outside ULTIMATE/.
"""
from __future__ import annotations
import contextlib, importlib.util, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

ULT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ULT))
from ulpaths import ENGINE_ROOT, V1_ROOT, remap  # noqa: E402

LOCK = json.loads((ULT / "locks" / "ultimate.json").read_text(encoding="utf-8"))
MODE = LOCK["engine_mode"]
W_E = float(LOCK["weights"]["engine"]); W_F = float(LOCK["weights"]["forecast"])
VERSION = (ULT / "VERSION").read_text(encoding="utf-8").strip()
ULT_OUT = ULT / "outputs"
ENGINE_OUT = ENGINE_ROOT / "outputs"
FCST_BK = remap(LOCK["forecast_source"]["backtest"])
TKS = ["SPY", "QQQ", "XLE", "DBC", "GLD", "SLV", "GBTC"]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# The engine publisher, verbatim. ROOT/OUTPUTS point at V87 for READS.
P = _load("engine_index_publisher_clone", ULT / "publisher" / "engine_index_publisher_clone.py")
P.ROOT = ENGINE_ROOT
P.OUTPUTS = ENGINE_OUT
_ORIG_RESHAPE = P._reshape_for_engine_charts
ENGINE_FOOTER = P.FOOTER_VERSION          # "V8.18.17"


def _fcst_tag() -> str:
    pt = remap(LOCK["forecast_source"]["production_tag_file"])
    return pt.read_text(encoding="utf-8").strip() if pt.exists() else "unknown"


TITLE_OLD = f"Bel Sogno Multi-Strategy Quant Engine V{ENGINE_FOOTER.lstrip('V')}"
TITLE_NEW = f"Bel Sogno ULTIMATE Combined Book {VERSION}"
_EV = ENGINE_FOOTER.lstrip('V')
# Every engine chart-title prefix -> the ULTIMATE name (operator 2026-11-25:
# monthly heatmap read "BSETE V8.18.17 ... Engine Mode: Aggressive").
TITLE_SWAPS = [
    (TITLE_OLD, TITLE_NEW),
    (f"BSETE V{_EV}", TITLE_NEW),
    (f"BS Multi-Strategy V{_EV}", TITLE_NEW),
    ("Engine Mode: Aggressive", "50% Multi-Strategy (Aggressive) + 50% SPY Forecast"),
    ("Engine Mode: Moderate", "50% Multi-Strategy (Moderate) + 50% SPY Forecast"),
]


# ─── data ────────────────────────────────────────────────────────────────
def load_ult_converted() -> pd.DataFrame:
    p = ULT_OUT / f"daily_results_index_ultimate.csv"
    return pd.read_csv(p, parse_dates=["date"]).sort_values("date").reset_index(drop=True)


def _v1_last() -> pd.Series:
    return pd.read_csv(FCST_BK, parse_dates=["date"]).sort_values("date").iloc[-1]


def combined_today_tomorrow(df_eng: pd.DataFrame) -> tuple[dict, dict, dict, dict, pd.Series]:
    """The engine's own Today/Tomorrow (clone function, engine files) + V1 signed SPY, 50/50.
    CASH = 100 - net (engine report convention)."""
    bt_idx = P._load_book_targets_index(MODE)
    sector = P._load_sector_book_targets(MODE)
    lock = P._load_adapter_lock()
    e_today, e_tom = P._compute_net_today_and_tomorrow(df_eng, bt_idx, sector, lock, MODE)
    v1 = _v1_last()
    f_today = float(v1["position_session"]) * 100.0          # signed
    f_tom = float(v1["position_target_tomorrow"]) * 100.0    # signed
    today, tom = {}, {}
    for tk in TKS:
        today[tk] = W_E * float(e_today.get(tk, 0.0)) + (W_F * f_today if tk == "SPY" else 0.0)
        tom[tk] = W_E * float(e_tom.get(tk, 0.0)) + (W_F * f_tom if tk == "SPY" else 0.0)
    for d in (today, tom):
        d["CASH"] = 100.0 - sum(v for k, v in d.items() if k != "CASH")
    return today, tom, e_today, e_tom, v1


# ─── balances (ULTIMATE/balances.txt, else the family file read-only) ───
def _read_balances_txt() -> dict:
    p = ULT / "balances.txt"
    src = p if p.exists() else (ENGINE_ROOT / "balances.txt")
    out = {}
    if not src.exists():
        return out
    for ln in src.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or "|" not in s:
            continue
        parts = [x.strip() for x in s.split("|")]
        if len(parts) != 3:
            continue
        try:
            out[parts[0]] = (float(parts[1].replace(",", "").replace("$", "")),
                             float(parts[2].replace(",", "").replace("$", "")))
        except Exception:
            continue
    return out


P._read_balances_txt = _read_balances_txt   # _mste_nav_today + _patch_balance_cells use it


# ─── charts: engine path, ULTIMATE frame ───────────────────────────────────
def _ult_reshape_factory(df_eng: pd.DataFrame):
    def _ult_reshape(converted_df_ult: pd.DataFrame, mode: str) -> pd.DataFrame:
        # 1) the engine frame exactly as engine builds it (engine-truth sleeves, markers)
        frame = _ORIG_RESHAPE(df_eng, mode)
        u = converted_df_ult.copy()
        u["date"] = pd.to_datetime(u["date"])
        u = u.set_index("date").reindex(frame.index)
        # 2) combined book overlays (same columns engine overlays with its book)
        frame["net_equity"] = u["net_equity"].astype(float).values
        frame["gross_equity"] = u["gross_equity"].astype(float).values
        frame["gross_return"] = u["net_equity"].astype(float).pct_change().fillna(0.0).values
        for k in ("layer_trend_pnl", "layer_deftrend_pnl", "layer_mr_pnl", "layer_bh_pnl",
                  "layer_short_pnl", "netting_residual", "short_pnl", "mr_sig_pnl",
                  "bh_sig_pnl", "deftrend_pnl"):
            if k in frame.columns:
                frame[k] = W_E * frame[k].astype(float)
        r_f = pd.read_csv(FCST_BK, parse_dates=["date"]).set_index("date")["strategy_gross"]
        frame["fcst_layer_pnl"] = W_F * r_f.reindex(frame.index).astype(float).fillna(0.0).values
        net = np.stack([u[f"net_held_pct_{tk}"].astype(float).fillna(0.0).values for tk in TKS], axis=1)
        frame["raw_exposure_pct"] = np.where(net > 0, net, 0.0).sum(axis=1)
        frame["short_sig_notional_pct"] = np.where(net < 0, -net, 0.0).sum(axis=1)
        frame["exposure_pct"] = frame["raw_exposure_pct"] - frame["short_sig_notional_pct"]
        for i, tk in enumerate(TKS):
            frame[f"net_held_pct_{tk}"] = net[:, i]
        # 3) [ULTIMATE add] each program on its own
        frame["ms_net_equity"] = u["ms_net_equity"].astype(float).values
        frame["fcst_net_equity"] = u["fcst_net_equity"].astype(float).values
        return frame
    return _ult_reshape


@contextlib.contextmanager
def _ultimate_titles():
    """Chart text: 'Bel Sogno Multi-Strategy Quant Engine V8.18.17' -> ULTIMATE name.
    Hooks matplotlib Text.set_text for the duration of the chart calls only."""
    import matplotlib.text as mtext
    orig = mtext.Text.set_text

    def set_text(self, s):
        if isinstance(s, str):
            for _o, _n in TITLE_SWAPS:
                if _o in s:
                    s = s.replace(_o, _n)
        return orig(self, s)
    mtext.Text.set_text = set_text
    try:
        yield
    finally:
        mtext.Text.set_text = orig


def render_charts(df_ult: pd.DataFrame, df_eng: pd.DataFrame) -> dict:
    sys.path.insert(0, str(ENGINE_ROOT))
    cv = _load("charts_v88", ULT / "publisher" / "charts_v88_ultimate_clone.py")
    sys.modules["charts_v88"] = cv            # P imports charts_v88 by name
    cv.ENGINE_LABEL = "ULTIMATE"
    P._reshape_for_engine_charts = _ult_reshape_factory(df_eng)
    P.OUTPUTS = ULT_OUT                        # chart + engine.out() writes land in ULTIMATE
    # Byte-identical reruns: tearsheet SVGs carry a timestamp + random clip ids.
    # Pin both to the signal date (no visual change).
    import os as _os, matplotlib as _mpl
    _os.environ["SOURCE_DATE_EPOCH"] = str(int(pd.Timestamp(df_ult["date"].iloc[-1]).timestamp()))
    _mpl.rcParams["svg.hashsalt"] = "ULTIMATE"
    try:
        with _ultimate_titles():
            res = P._render_engine_charts(df_ult, MODE)
    finally:
        P.OUTPUTS = ENGINE_OUT
        P._reshape_for_engine_charts = _ORIG_RESHAPE
    ts = ULT_OUT / "tearsheet.html"
    if ts.exists():
        t = ts.read_text(encoding="utf-8")
        ts.write_text(t.replace(TITLE_OLD, TITLE_NEW), encoding="utf-8")
    return res


# ─── ULTIMATE naming on the cloned page ─────────────────────────────────
def _ultimate_names(html: str, v1: pd.Series) -> str:
    fcst_tag = _fcst_tag()
    html = html.replace("<h1>Multi-Strategy Quant Engine ", "<h1>ULTIMATE Combined Book ", 1)
    html = re.sub(r"(<h1>ULTIMATE Combined Book <span[^>]*>)Engine Mode: (\w+)(</span></h1>)",
                  lambda m: f"{m.group(1)}50% Multi-Strategy ({m.group(2)}) + 50% SPY Forecast{m.group(3)}",
                  html, count=1)
    # One chip for the SPY Forecast leg, same chip markup as the engine's blue chip.
    reading = float(v1["reading"]); tgt = float(v1["position_target_tomorrow"]) * 100.0
    chip = (f"<div style='padding:6px 12px;border-radius:5px;background:#dbeafe;color:#1e3a8a;font-weight:700;' "
            f"title=\"SPY Forecast leg: tonight's reading and the ladder target for the next open. "
            f"Half of it is in the combined book.\">SPY Forecast: reading {reading:.1f} &rarr; "
            f"{tgt:+.0f}% target (&frac12; = {W_F*tgt:+.1f}% of book)</div>")
    m = re.search(r"(<div style='margin-top:12px;display:flex;flex-wrap:wrap;gap:8px;font-size:12px;'>.*?)(</div><div style='margin-top:10px;)", html, re.S)
    if m:
        html = html[:m.end(1)] + chip + html[m.end(1):]
    html = re.sub(r"Bel Sogno Multi-Strategy Quant Engine " + re.escape(ENGINE_FOOTER) + r" — (\w+)",
                  lambda mm: (f"Bel Sogno ULTIMATE {VERSION} — 50/50 Multi-Strategy "
                              f"{ENGINE_FOOTER} {mm.group(1)} + SPY Forecast {fcst_tag} — PAPER"),
                  html, count=1)
    html = html.replace("<title>Multi-Strategy Quant Engine</title>", "<title>ULTIMATE Combined Book</title>")
    return html


REASON_ULT = {
    "SPY": "&frac12; Multi-Strategy (core + MR, defensive shorts netted) + &frac12; SPY Forecast",
    "QQQ": "&frac12; Multi-Strategy: growth / tech; XLC-class shorts netted here",
    "XLE": "&frac12; Multi-Strategy: energy; on-ticker short can be active",
    "DBC": "&frac12; Multi-Strategy: commodities; on-ticker short can be active",
    "GLD": "&frac12; Multi-Strategy: gold — crisis hedge",
    "SLV": "&frac12; Multi-Strategy: silver; on-ticker short can be active",
    "GBTC": "&frac12; Multi-Strategy: bitcoin sleeve",
    "CASH": "100 &minus; net of the combined book",
}


def build() -> dict:
    template_path = ENGINE_OUT / "audit" / MODE / "daily_report.html"
    if not template_path.exists():
        raise SystemExit(f"[ultimate_publisher] FATAL: engine page missing: {template_path}")
    engine_html = template_path.read_text(encoding="utf-8")
    df_ult = load_ult_converted()
    df_eng = P._load_converted_df(MODE)
    if pd.Timestamp(df_ult["date"].iloc[-1]) != pd.Timestamp(df_eng["date"].iloc[-1]):
        raise SystemExit("[ultimate_publisher] FATAL: ULTIMATE and engine last dates differ")
    snapshot = P._compute_snapshot(df_ult)
    monthly = P._compute_monthly_grid(df_ult)
    spy_monthly = P._compute_spy_monthly_grid(df_ult)
    today, tomorrow, e_today, e_tom, v1 = combined_today_tomorrow(df_eng)
    nav = P._mste_nav_today()

    _orig_reason = dict(P._REASON_BY_TK)
    P._REASON_BY_TK.clear(); P._REASON_BY_TK.update(REASON_ULT)
    try:
        patched = engine_html
        patched = P._patch_holdings_table(patched, today, tomorrow, nav, df=df_ult, prod_mode=MODE)
    finally:
        P._REASON_BY_TK.clear(); P._REASON_BY_TK.update(_orig_reason)
    patched = P._patch_snapshot_section(patched, snapshot)
    patched = P._patch_monthly_grid(patched, monthly, spy_monthly)
    charts = render_charts(df_ult, df_eng)
    patched = P._patch_charts(patched)
    patched = P._inject_parity_line(patched)
    patched = P._patch_balance_cells(patched)
    patched = P._patch_footer(patched, mode=MODE)
    patched = _ultimate_names(patched, v1)

    rep = ULT_OUT / "daily_report.html"
    rep.write_text(patched, encoding="utf-8")
    # Email — engine build() email block, ULTIMATE subject; fixed MIME boundary so
    # reruns are byte-identical.
    import email.message, email.policy
    msg = email.message.EmailMessage(policy=email.policy.SMTPUTF8)
    date_str_eml = pd.Timestamp(df_ult["date"].iloc[-1]).strftime("%B %d, %Y")
    msg["Subject"] = "ULTIMATE Combined Book — 50/50 — " + date_str_eml
    msg["From"] = "bse-ultimate@bel-sogno.local"
    msg["To"] = "operator@bel-sogno.local"
    msg.set_content("This message requires an HTML-capable mail client.")
    msg.add_alternative(patched, subtype="html")
    msg.set_boundary("===============ULTIMATE_" + pd.Timestamp(df_ult["date"].iloc[-1]).strftime("%Y%m%d") + "==")
    (ULT_OUT / "daily_email.eml").write_bytes(msg.as_bytes())
    (ULT_OUT / "daily_email.html").write_text(patched, encoding="utf-8")
    return {"report": rep, "today": today, "tomorrow": tomorrow, "engine_today": e_today,
            "engine_tomorrow": e_tom, "v1": v1, "charts": charts, "df_ult": df_ult, "df_eng": df_eng}


# ─── audit (engine audit_index_<mode>.html format, ULTIMATE content) ───────
def _stats(ne: np.ndarray, dates) -> tuple[float, float, float]:
    yrs = (pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / 365.25
    cagr = (ne[-1] / ne[0]) ** (1 / yrs) - 1
    dd = (ne / np.maximum.accumulate(ne) - 1).min()
    return cagr, dd, cagr / abs(dd) if dd else float("nan")


def write_audit(res: dict, book: dict, gate_status: str, gate_detail: str, sources: dict) -> Path:
    df = res["df_ult"]; dates = df["date"].values
    spy = (1 + df["r_SPY"].fillna(0.0)).cumprod().values
    rows3 = ""
    for name, col in (("ULTIMATE (50/50, one 0.9% fee)", "net_equity"),
                      ("Multi-Strategy V87 Aggressive (converted)", "ms_net_equity"),
                      ("SPY Forecast V1", "fcst_net_equity")):
        c, d, k = _stats(df[col].astype(float).values, dates)
        rows3 += f"<tr><td>{name}</td><td>{c*100:+.3f}%</td><td class='neg'>{d*100:+.3f}%</td><td>{k:.2f}</td></tr>"
    c, d, k = _stats(spy, dates)
    rows3 += f"<tr><td>S&amp;P 500 (SPY o2o)</td><td>{c*100:+.3f}%</td><td class='neg'>{d*100:+.3f}%</td><td>{k:.2f}</td></tr>"
    v1 = res["v1"]
    net_rows = ""
    for tk in TKS + ["CASH"]:
        e = float(res["engine_tomorrow"].get(tk, 0.0))
        f = float(v1["position_target_tomorrow"]) * 100.0 if tk == "SPY" else 0.0
        if tk == "CASH":
            f = 100.0 - float(v1["position_target_tomorrow"]) * 100.0
        net_rows += (f"<tr><td>{tk}</td><td>{e:+.4f}%</td><td>{W_E*e:+.4f}%</td><td>{f:+.4f}%</td>"
                     f"<td>{W_F*f:+.4f}%</td><td>{res['tomorrow'][tk]:+.4f}%</td></tr>")
    held_rows = ""
    for tk in TKS + ["CASH"]:
        e = float(res["engine_today"].get(tk, 0.0))
        f = float(v1["position_session"]) * 100.0 if tk == "SPY" else 0.0
        if tk == "CASH":
            f = 100.0 - float(v1["position_session"]) * 100.0
        held_rows += (f"<tr><td>{tk}</td><td>{e:+.4f}%</td><td>{W_E*e:+.4f}%</td><td>{f:+.4f}%</td>"
                      f"<td>{W_F*f:+.4f}%</td><td>{res['today'][tk]:+.4f}%</td></tr>")
    yr_rows = ""
    d2 = df.set_index("date")
    for y in sorted(set(d2.index.year)):
        s = d2[d2.index.year == y]
        def _mdd(col):
            v = s[col].astype(float).values
            return (v / np.maximum.accumulate(v) - 1).min() * 100
        u, m, f = _mdd("net_equity"), _mdd("ms_net_equity"), _mdd("fcst_net_equity")
        yr_rows += (f"<tr><td>{y}</td><td>{u:+.3f}%</td><td>{m:+.3f}%</td><td>{f:+.3f}%</td>"
                    f"<td>{min(m, f) - u:+.3f} pp</td></tr>")
    bt_rows = "".join(
        f"<tr><td>{r['ticker']}</td><td>{r['sleeve']}</td><td>{float(r['weight_pct']):+.4f}%</td></tr>"
        for _, r in pd.read_csv(ULT_OUT / "book_targets_ultimate_latest.csv").iterrows())
    src_rows = "".join(f"<tr><td>{k}</td><td style='font-family:monospace;font-size:11px'>{v}</td></tr>"
                       for k, v in sources.items())
    warn = "" if gate_status in ("PASS", "NA") else f"CLOSED-LOOP GATE {gate_status}"
    # engine index_only_adapter._html_header, verbatim markup
    title = "Bel Sogno ULTIMATE — Combined Book AUDIT (operator-only)"
    mode = "50/50"
    html = (f"<html><head><title>{title} — {mode}</title><style>"
            f"body{{font-family:ui-sans-serif,system-ui,sans-serif;max-width:1100px;margin:30px auto;padding:0 20px;color:#1f2937}}"
            f"table{{border-collapse:collapse;margin:16px 0;width:100%}}"
            f"td,th{{padding:8px 12px;text-align:right;border-bottom:1px solid #e5e7eb;font-size:13px}}"
            f"th{{background:#f1f5f9;text-align:left}}"
            f"td:first-child,th:first-child{{text-align:left;font-weight:500}}"
            f".neg{{color:#dc2626}}.pos{{color:#16a34a}}"
            f".warn{{background:#fffbeb;color:#92400e;padding:12px 18px;border-left:3px solid #f59e0b;margin:12px 0;border-radius:4px}}"
            f".kv{{font-size:12px;color:#64748b;margin:4px 0}}"
            f"</style></head><body>"
            f"<h1>{title} — {mode}</h1>"
            + (f"<div class=\"warn\">{warn}</div>" if warn else ""))
    html += (f"<div class='kv'>ULTIMATE {VERSION} | Multi-Strategy {ENGINE_FOOTER} {MODE.capitalize()} | "
             f"SPY Forecast {_fcst_tag()} | signal {book['signal_date'].date()} &rarr; next open {book['promise_date'].date()} | "
             f"OPERATOR-ONLY: this file stays in ULTIMATE/outputs — never in email, never in share folder.</div>"
             f"<div class='kv'>Closed-loop promise gate: <b>{gate_status}</b> &mdash; {gate_detail.splitlines()[0] if gate_detail else ''}</div>"
             f"<h3>Three books side-by-side (full period, o2o net)</h3>"
             f"<table><tr><th>Book</th><th>CAGR Net</th><th>MaxDD</th><th>Calmar</th></tr>{rows3}</table>"
             f"<h3>Netting table — tomorrow (each leg's own target → &frac12; → combined)</h3>"
             f"<table><tr><th>Ticker</th><th>Multi-Strategy</th><th>&frac12; MS</th><th>SPY Forecast</th><th>&frac12; FCST</th><th>ULTIMATE net</th></tr>{net_rows}</table>"
             f"<h3>Netting table — today held</h3>"
             f"<table><tr><th>Ticker</th><th>Multi-Strategy</th><th>&frac12; MS</th><th>SPY Forecast</th><th>&frac12; FCST</th><th>ULTIMATE net</th></tr>{held_rows}</table>"
             f"<h3>book_targets_ultimate_latest.csv (leg rows; CASH = 100 &minus; &Sigma;longs)</h3>"
             f"<table><tr><th>Ticker</th><th>Sleeve</th><th>Weight</th></tr>{bt_rows}</table>"
             f"<h3>MaxDD per year (ULTIMATE vs each program)</h3>"
             f"<table><tr><th>Year</th><th>ULTIMATE</th><th>Multi-Strategy</th><th>SPY Forecast</th><th>Diversification (better program &minus; ULT)</th></tr>{yr_rows}</table>"
             f"<h3>Provenance (SHA-256)</h3><table><tr><th>Source</th><th>SHA-256</th></tr>{src_rows}</table>"
             f"</body></html>")
    p = ULT_OUT / "audit_ultimate.html"
    p.write_text(html, encoding="utf-8")
    return p
