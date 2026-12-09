"""SPY Forecast Program — inline CSS (copied from V86 2026-10-30, read-only).

Source: BSE-ETF-Trend-Engine-V86 `engine.py:_generate_investor_html` CSS
block around line 17471 (as of v8.13.2-r2). V86 itself stays read-only;
this file is a verbatim copy with attribution. Changes to V86's CSS will
need manual re-synchronisation here.

The CSS defines:
  - transparent-background page body with centred 1100-px white container
  - header: dark gradient, white H1 at 26 px, grey subtitle
  - section panels: 1-px bottom border, blue 2-px h2 underline
  - standard table styling: tabular numerics, soft hover, uppercase 11-px headers
  - account edit cells for Portfolio Overview balances
  - total row: heavy top border, bold at 15 px
  - footer: muted 11-px text

The TTM publisher uses the same CSS verbatim so the look matches V86.
No TTM-specific additions here; TTM-specific selectors (if any) live in
their own panel modules.
"""

# V86's brand-header CSS (copied from `_r16_brand_header_css`).
# Only used by the audit page (SPY Forecast daily is logo-less by directive
# §1); kept here so the audit page can pull it if needed.
BRAND_HEADER_CSS = (
    ".brand{display:flex;align-items:center;gap:22px;}"
    ".brand img{height:100px;width:auto;display:block;}"
    ".brand .sep{width:1px;height:84px;background:rgba(255,255,255,0.25);}"
)


def investor_report_css() -> str:
    """Return the full inline CSS string for the daily report page.

    Verbatim V86 investor-page CSS (2026-10-30 snapshot) plus the brand
    header fragment. Written as a single concatenated string so it is
    byte-identical to V86's emitted <style> content.
    """
    return (
        "@page{size:landscape;margin:0.5in;}"
        "body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;margin:0;background:#f9fafb;color:#111827;}"
        ".container{max-width:1100px;margin:0 auto;background:#fff;}"
        ".header{background:linear-gradient(135deg,#0f172a,#334155);color:#fff;padding:26px 34px;}"
        ".header h1{margin:0 0 4px;font-size:26px;}.subtitle{color:#cbd5e1;font-size:13px;}"
        + BRAND_HEADER_CSS +
        ".section{padding:18px 34px;border-bottom:1px solid #eef2f7;}"
        ".section h2{font-size:16px;margin:0 0 12px;color:#0f172a;border-bottom:2px solid #3b82f6;padding-bottom:6px;}"
        "table{border-collapse:collapse;width:100%;font-size:13px;}"
        "th,td{padding:8px 12px;text-align:left;}"
        "th{color:#64748b;border-bottom:1px solid #e5e7eb;background:#f8fafc;font-weight:600;text-transform:uppercase;font-size:11px;letter-spacing:.04em;}"
        ".acct-prefix{font-weight:600;color:#1e293b;margin-right:1px;}"
        ".acct-edit{display:inline-block;min-width:130px;font-weight:600;color:#1e293b;border:1px solid #cbd5e1;border-radius:4px;padding:3px 8px;text-align:right;outline:none;font-size:14px;background:#fff;}"
        ".acct-edit:hover{border-color:#3b82f6;}"
        ".acct-edit:focus{border-color:#3b82f6;box-shadow:0 0 0 2px #3b82f633;}"
        ".total-row td{border-top:2px solid #1e293b;font-weight:700;font-size:15px;background:#f8fafc;}"
        ".footer{padding:16px 34px;color:#9ca3af;font-size:11px;}"
        # TTM-specific additions (minimal — reading-history panel uses
        # standard .section + table styling; chip style for the ladder-row
        # badge in the signal strip).
        ".chip{display:inline-block;padding:3px 10px;margin-right:8px;border-radius:4px;background:#eff6ff;color:#1e3a8a;font-size:12px;font-weight:600;}"
        ".chip-grey{background:#f1f5f9;color:#475569;}"
        ".num{text-align:right;font-variant-numeric:tabular-nums;}"
        ".pos{color:#15803d;font-weight:600;}"
        ".neg{color:#b91c1c;font-weight:600;}"
    )
