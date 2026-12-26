"""Institutional Swiss-editorial dark design system (Bloomberg / Opta Pro / Linear aesthetic)."""

from __future__ import annotations

import html

import streamlit as st

_UI_REV = "2026-12-27-pro1"

# ---------------------------------------------------------------------------
# Color Palette Tokens (Monochrome Charcoal + Single Forest-Emerald Accent)
# ---------------------------------------------------------------------------
BG_CANVAS = "#09090B"
BG_DARK = "#09090B"
BG_SIDEBAR = "#0C0E12"
BG_SURFACE = "#111317"
BG_SURFACE_ALT = "#161920"
BORDER_SUBTLE = "#22252D"
BORDER_DIVIDER = "#1E2128"

PITCH_TURF_DARK = "#10281D"
PITCH_TURF_LIGHT = "#132F22"
PITCH_LINE = "#CBD5E1"

# Strictly 1 primary accent + semantic risk/neutral signals
ACCENT_EMERALD = "#22C55E"
ACCENT_EMERALD_SOFT = "rgba(34, 197, 94, 0.10)"
ACCENT_CORAL = "#E11D48"
ACCENT_CORAL_SOFT = "rgba(225, 29, 72, 0.10)"
ACCENT_GOLD = "#D97706"
ACCENT_GOLD_SOFT = "rgba(217, 119, 6, 0.10)"

# Restrained institutional secondary neutrals for multi-series charts
ACCENT_SLATE = "#94A3B8"
ACCENT_STEEL = "#64748B"
ACCENT_CYAN = "#64748B"
ACCENT_PURPLE = "#475569"

TEXT_PRIMARY = "#F4F4F5"
TEXT_SECONDARY = "#A1A1AA"
TEXT_MUTED = "#71717A"

FONT_SANS = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_MONO = "'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"


def inject_global_css() -> None:
    """Inject disciplined Swiss-editorial dark CSS tokens, typography, and mobile breakpoints."""
    css = (
        "<style>"
        "@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap');"
        f":root{{"
        f"--bg-canvas:{BG_CANVAS};--bg-sidebar:{BG_SIDEBAR};--bg-surface:{BG_SURFACE};"
        f"--bg-surface-alt:{BG_SURFACE_ALT};--border:{BORDER_SUBTLE};--divider:{BORDER_DIVIDER};"
        f"--accent:{ACCENT_EMERALD};--neg:{ACCENT_CORAL};--warn:{ACCENT_GOLD};"
        f"--text:{TEXT_PRIMARY};--text-sec:{TEXT_SECONDARY};--text-muted:{TEXT_MUTED};"
        f"--font-sans:{FONT_SANS};--font-mono:{FONT_MONO};"
        f"}}"
        # Flat pure charcoal canvas & clean sidebar
        f".stApp{{background:{BG_CANVAS};color:{TEXT_PRIMARY};font-family:{FONT_SANS};overflow-x:hidden;}}"
        f".main{{overflow-x:hidden;}}"
        f"section[data-testid='stSidebar']{{background:{BG_SIDEBAR};border-right:1px solid {BORDER_DIVIDER};}}"
        f"section[data-testid='stSidebar'] .block-container{{padding-top:1rem;padding-bottom:2rem;}}"
        f".block-container{{padding-top:1.1rem;padding-bottom:2.6rem;max-width:1440px;}}"
        # Typography & tabular numerals
        f"html,body,[class*='css']{{font-family:{FONT_SANS};}}"
        f"h1,h2,h3,h4,h5{{color:{TEXT_PRIMARY}!important;font-family:{FONT_SANS}!important;letter-spacing:-0.018em;font-weight:600;}}"
        f"p,li,label{{color:{TEXT_SECONDARY};}}"
        f".mono-num{{font-family:{FONT_MONO};font-variant-numeric:tabular-nums;}}"
        # Bordered Streamlit containers -> flat matte panels with crisp 1px hairline border
        f"div[data-testid='stVerticalBlockBorderWrapper']{{"
        f"background:{BG_SURFACE};border:1px solid {BORDER_SUBTLE}!important;"
        f"border-radius:8px!important;box-shadow:none!important;"
        f"}}"
        # Native Streamlit metrics -> flat inset cells with tabular mono figures
        f"div[data-testid='stMetric']{{"
        f"background:{BG_SIDEBAR};border:1px solid {BORDER_DIVIDER};"
        f"border-radius:6px;padding:0.6rem 0.78rem;"
        f"}}"
        f"div[data-testid='stMetricLabel'] p{{font-size:0.70rem!important;text-transform:uppercase;letter-spacing:0.06em;color:{TEXT_MUTED}!important;font-weight:600!important;}}"
        f"div[data-testid='stMetricValue']{{font-family:{FONT_MONO}!important;font-variant-numeric:tabular-nums;font-size:1.25rem!important;font-weight:600!important;color:{TEXT_PRIMARY}!important;}}"
        f"div[data-testid='stMetricDelta']{{font-family:{FONT_MONO}!important;font-variant-numeric:tabular-nums;font-size:0.76rem!important;font-weight:500!important;}}"
        # Sidebar institutional lockup & hairline section headers
        f".sb-brand{{"
        f"display:flex;align-items:center;gap:0.65rem;padding:0.15rem 0 0.85rem 0;"
        f"border-bottom:1px solid {BORDER_DIVIDER};margin-bottom:0.85rem;"
        f"}}"
        f".sb-monogram{{"
        f"width:34px;height:34px;border-radius:6px;flex-shrink:0;"
        f"display:flex;align-items:center;justify-content:center;"
        f"background:{BG_SURFACE_ALT};border:1px solid {BORDER_SUBTLE};"
        f"font-family:{FONT_MONO};font-size:0.72rem;font-weight:700;color:{TEXT_PRIMARY};letter-spacing:0.04em;"
        f"}}"
        f".sb-title{{font-size:0.88rem;font-weight:600;color:{TEXT_PRIMARY};letter-spacing:-0.01em;line-height:1.2;}}"
        f".sb-sub{{font-size:0.72rem;color:{TEXT_MUTED};margin-top:0.12rem;font-weight:400;}}"
        f".sb-eyebrow{{"
        f"font-size:0.67rem;font-weight:600;letter-spacing:0.09em;text-transform:uppercase;"
        f"color:{TEXT_MUTED};margin:0.9rem 0 0.35rem 0;padding-top:0.65rem;"
        f"border-top:1px solid {BORDER_DIVIDER};"
        f"}}"
        # Institutional Top Masthead (flat, single hairline divider)
        f".masthead{{"
        f"display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:0.75rem;"
        f"padding:0.1rem 0 0.85rem 0;margin-bottom:0.65rem;border-bottom:1px solid {BORDER_DIVIDER};"
        f"}}"
        f".masthead-kicker{{font-family:{FONT_MONO};font-size:0.69rem;font-weight:500;letter-spacing:0.08em;text-transform:uppercase;color:{TEXT_MUTED};margin-bottom:0.22rem;}}"
        f".masthead-title{{font-size:1.30rem;font-weight:600;color:{TEXT_PRIMARY};letter-spacing:-0.02em;line-height:1.2;margin:0;}}"
        f".masthead-meta{{"
        f"display:flex;flex-wrap:wrap;align-items:center;gap:0.45rem;"
        f"font-family:{FONT_MONO};font-size:0.74rem;color:{TEXT_SECONDARY};"
        f"}}"
        f".masthead-sep{{color:#3F3F46;}}"
        # Mobile-only active parameter summary bar
        f".mobile-filter-bar{{"
        f"display:none;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.35rem;"
        f"background:{BG_SURFACE};border:1px solid {BORDER_SUBTLE};border-radius:6px;"
        f"padding:0.5rem 0.72rem;margin-bottom:0.7rem;font-size:0.76rem;color:{TEXT_SECONDARY};"
        f"}}"
        f".mobile-filter-val{{font-family:{FONT_MONO};color:{TEXT_PRIMARY};font-weight:500;}}"
        f".mobile-filter-hint{{color:{TEXT_MUTED};font-size:0.72rem;}}"
        # Minimal CSS status dots & restrained flat tags
        f".dot{{display:inline-block;width:7px;height:7px;border-radius:50%;flex-shrink:0;vertical-align:middle;}}"
        f".dot-pos{{background:{ACCENT_EMERALD};}}"
        f".dot-warn{{background:{ACCENT_GOLD};}}"
        f".dot-neg{{background:{ACCENT_CORAL};}}"
        f".dot-muted{{background:{TEXT_MUTED};}}"
        f".tag,.tag-pos,.tag-neg,.tag-warn{{"
        f"display:inline-flex;align-items:center;gap:0.36rem;padding:0.16rem 0.52rem;"
        f"border-radius:4px;font-size:0.72rem;font-weight:500;line-height:1.35;white-space:nowrap;"
        f"border:1px solid {BORDER_SUBTLE};background:{BG_SURFACE_ALT};color:{TEXT_SECONDARY};"
        f"}}"
        f".tag-pos{{background:{ACCENT_EMERALD_SOFT};border-color:rgba(34,197,94,0.32);color:#4ADE80;}}"
        f".tag-neg{{background:{ACCENT_CORAL_SOFT};border-color:rgba(225,29,72,0.34);color:#FB7185;}}"
        f".tag-warn{{background:{ACCENT_GOLD_SOFT};border-color:rgba(217,119,6,0.34);color:#FBBF24;}}"
        # Quiet hairline telemetry status strip
        f".meta-strip{{"
        f"display:flex;flex-wrap:wrap;align-items:center;gap:0.55rem 0.85rem;"
        f"background:{BG_SURFACE};border:1px solid {BORDER_SUBTLE};border-radius:6px;"
        f"padding:0.5rem 0.8rem;margin-bottom:0.8rem;font-size:0.76rem;color:{TEXT_SECONDARY};"
        f"}}"
        f".meta-item{{display:inline-flex;align-items:center;gap:0.35rem;white-space:nowrap;}}"
        f".meta-key{{color:{TEXT_MUTED};}}"
        f".meta-val{{color:{TEXT_PRIMARY};font-weight:500;}}"
        # Unified Hairline KPI Strip (single matte bar with crisp 1px dividers)
        f".kpi-strip{{"
        f"display:grid;grid-template-columns:repeat(var(--kpi-cols,5),minmax(0,1fr));"
        f"gap:1px;background:{BORDER_SUBTLE};border:1px solid {BORDER_SUBTLE};"
        f"border-radius:8px;overflow:hidden;margin-bottom:0.9rem;"
        f"}}"
        f".kpi-cell{{background:{BG_SURFACE};padding:0.82rem 0.95rem;min-width:0;}}"
        f".kpi-label{{font-size:0.68rem;text-transform:uppercase;letter-spacing:0.06em;color:{TEXT_MUTED};font-weight:600;margin-bottom:0.3rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}}"
        f".kpi-value{{font-family:{FONT_MONO};font-variant-numeric:tabular-nums;font-size:1.30rem;font-weight:600;color:{TEXT_PRIMARY};line-height:1.18;letter-spacing:-0.02em;}}"
        f".kpi-value-pos{{color:{ACCENT_EMERALD};}}"
        f".kpi-value-neg{{color:{ACCENT_CORAL};}}"
        f".kpi-sub{{font-size:0.74rem;color:{TEXT_SECONDARY};margin-top:0.28rem;line-height:1.35;}}"
        f".kpi-sub-pos{{color:{ACCENT_EMERALD};}}"
        f".kpi-sub-neg{{color:{ACCENT_CORAL};}}"
        # Section Header
        f".sec-head{{margin-bottom:0.55rem;}}"
        f".sec-eyebrow{{font-family:{FONT_MONO};font-size:0.66rem;font-weight:500;letter-spacing:0.09em;text-transform:uppercase;color:{TEXT_MUTED};margin-bottom:0.16rem;}}"
        f".sec-title{{font-size:1.05rem;font-weight:600;color:{TEXT_PRIMARY};letter-spacing:-0.015em;margin:0;line-height:1.28;}}"
        f".sec-sub{{font-size:0.82rem;color:{TEXT_SECONDARY};margin:0.22rem 0 0 0;line-height:1.48;}}"
        # Player Dossier Inset Header
        f".dossier-card{{"
        f"background:{BG_SIDEBAR};border:1px solid {BORDER_DIVIDER};"
        f"border-radius:6px;padding:0.72rem 0.88rem;margin:0.45rem 0 0.65rem 0;"
        f"}}"
        f".dossier-top{{display:flex;justify-content:space-between;align-items:flex-start;gap:0.5rem;flex-wrap:wrap;}}"
        f".dossier-name{{font-size:1.0rem;font-weight:600;color:{TEXT_PRIMARY};line-height:1.25;}}"
        f".dossier-meta{{font-size:0.76rem;color:{TEXT_MUTED};margin-top:0.16rem;}}"
        f".dossier-tags{{display:flex;flex-wrap:wrap;gap:0.35rem;margin-top:0.5rem;}}"
        # Understated hairline notices (Slack, Lift, Risk)
        f".notice-neg,.notice-pos,.notice-muted{{"
        f"background:{BG_SURFACE};border:1px solid {BORDER_SUBTLE};border-radius:6px;"
        f"padding:0.72rem 0.95rem;margin-bottom:0.85rem;font-size:0.83rem;color:{TEXT_SECONDARY};line-height:1.5;"
        f"}}"
        f".notice-neg{{border-left:2px solid {ACCENT_CORAL};}}"
        f".notice-pos{{border-left:2px solid {ACCENT_EMERALD};}}"
        f".notice-muted{{border-left:2px solid {TEXT_MUTED};}}"
        f".notice-title{{color:{TEXT_PRIMARY};font-weight:600;}}"
        # Tab 2: Institutional Overall Scoreboard
        f".overall-board{{"
        f"background:{BG_SURFACE};border:1px solid {BORDER_SUBTLE};border-radius:8px;"
        f"padding:0.95rem 1.15rem;margin-bottom:0.9rem;"
        f"display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:1rem;"
        f"}}"
        f".overall-left{{display:flex;align-items:center;gap:1rem;flex:1;min-width:260px;}}"
        f".ring-wrap{{position:relative;width:68px;height:68px;flex-shrink:0;}}"
        f".ring-center{{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;}}"
        f".overall-score-num{{font-family:{FONT_MONO};font-variant-numeric:tabular-nums;font-size:1.55rem;font-weight:600;color:{TEXT_PRIMARY};line-height:1.05;}}"
        f".overall-score-den{{font-family:{FONT_MONO};font-size:0.78rem;color:{TEXT_MUTED};font-weight:500;}}"
        f".health-track{{"
        f"display:flex;width:100%;max-width:420px;height:4px;border-radius:2px;overflow:hidden;"
        f"background:{BORDER_DIVIDER};margin:0.48rem 0 0.48rem 0;"
        f"}}"
        f".health-g{{background:{ACCENT_EMERALD};height:100%;}}"
        f".health-a{{background:{ACCENT_GOLD};height:100%;}}"
        f".health-r{{background:{ACCENT_CORAL};height:100%;}}"
        f".overall-right{{text-align:right;min-width:200px;}}"
        f".zone-eyebrow{{"
        f"font-family:{FONT_MONO};font-size:0.64rem;font-weight:500;letter-spacing:0.10em;"
        f"text-transform:uppercase;color:{TEXT_MUTED};margin:0.55rem 0 0.22rem 0;"
        f"padding-top:0.35rem;border-top:1px solid {BORDER_DIVIDER};"
        f"}}"
        f".zone-eyebrow-first{{border-top:none;margin-top:0.15rem;padding-top:0;}}"
        # Tab 2: Head-to-Head AI Comparison
        f".duel-wrap{{"
        f"background:{BG_SIDEBAR};border:1px solid {BORDER_SUBTLE};"
        f"border-radius:6px;padding:0.85rem 0.95rem;margin-top:0.75rem;"
        f"}}"
        f".duel-head{{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.45rem;margin-bottom:0.68rem;}}"
        f".duel-grid{{display:grid;grid-template-columns:1fr 1fr;gap:0.65rem;}}"
        f".duel-card{{background:{BG_SURFACE};border:1px solid {BORDER_DIVIDER};border-radius:6px;padding:0.72rem 0.85rem;}}"
        f".duel-row{{display:flex;justify-content:space-between;align-items:center;font-size:0.78rem;padding:0.26rem 0;border-bottom:1px solid {BORDER_DIVIDER};}}"
        f".duel-row:last-child{{border-bottom:none;}}"
        # Tab 3: Case Study Shift Box
        f".case-shift-box{{"
        f"background:{BG_SIDEBAR};border:1px solid {BORDER_DIVIDER};border-radius:6px;"
        f"padding:0.48rem 0.68rem;margin:0.45rem 0 0.55rem 0;font-size:0.76rem;color:{TEXT_SECONDARY};"
        f"display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap;"
        f"}}"
        # Tab 6: 4-Stage Pipeline Strip
        f".pipeline-grid{{"
        f"display:grid;grid-template-columns:repeat(4,minmax(0,1fr));"
        f"gap:1px;background:{BORDER_SUBTLE};border:1px solid {BORDER_SUBTLE};"
        f"border-radius:8px;overflow:hidden;margin:0.35rem 0 1.05rem 0;"
        f"}}"
        f".pipeline-step{{background:{BG_SURFACE};padding:0.9rem 1rem;}}"
        f".pipeline-num{{font-family:{FONT_MONO};font-size:0.69rem;font-weight:600;color:{TEXT_MUTED};letter-spacing:0.06em;margin-bottom:0.3rem;}}"
        f".pipeline-num-active{{color:{ACCENT_EMERALD};}}"
        f".pipeline-title{{font-size:0.90rem;font-weight:600;color:{TEXT_PRIMARY};margin-bottom:0.28rem;}}"
        f".pipeline-desc{{font-size:0.78rem;color:{TEXT_SECONDARY};line-height:1.48;}}"
        # Crisp flat Primary & Secondary Buttons (zero gradients, zero glows)
        f"div.stButton > button[kind='primary']{{"
        f"background:{ACCENT_EMERALD}!important;color:#052E16!important;"
        f"font-weight:600!important;font-size:0.84rem!important;"
        f"border:1px solid {ACCENT_EMERALD}!important;border-radius:6px!important;"
        f"padding:0.52rem 1rem!important;box-shadow:none!important;transition:background 0.15s ease;"
        f"}}"
        f"div.stButton > button[kind='primary']:hover{{background:#16A34A!important;border-color:#16A34A!important;}}"
        f"div.stButton > button[kind='secondary'], div.stDownloadButton > button{{"
        f"background:{BG_SURFACE}!important;color:{TEXT_PRIMARY}!important;"
        f"border:1px solid {BORDER_SUBTLE}!important;border-radius:6px!important;"
        f"font-weight:500!important;font-size:0.82rem!important;box-shadow:none!important;"
        f"transition:border-color 0.15s ease,background 0.15s ease;"
        f"}}"
        f"div.stButton > button[kind='secondary']:hover, div.stDownloadButton > button:hover{{"
        f"background:{BG_SURFACE_ALT}!important;border-color:#3F3F46!important;color:#FFFFFF!important;"
        f"}}"
        # Clean Horizontal Underline Tab Bar (Linear / Financial Times style)
        f"div[data-baseweb='tab-list']{{"
        f"background:transparent;border:none;border-bottom:1px solid {BORDER_SUBTLE};"
        f"border-radius:0;padding:0;gap:0.25rem;margin-bottom:0.9rem;"
        f"}}"
        f"div[data-baseweb='tab-highlight']{{background-color:{ACCENT_EMERALD}!important;height:2px!important;}}"
        f"button[data-baseweb='tab']{{"
        f"color:{TEXT_MUTED}!important;font-weight:500!important;font-size:0.85rem!important;"
        f"background:transparent!important;border:none!important;border-radius:0!important;"
        f"padding:0.55rem 0.78rem!important;white-space:nowrap!important;flex-shrink:0!important;"
        f"transition:color 0.14s ease;"
        f"}}"
        f"button[data-baseweb='tab']:hover{{color:{TEXT_PRIMARY}!important;background:transparent!important;}}"
        f"button[data-baseweb='tab'][aria-selected='true']{{"
        f"color:{TEXT_PRIMARY}!important;font-weight:600!important;background:transparent!important;"
        f"border-bottom:2px solid {ACCENT_EMERALD}!important;"
        f"}}"
        # Expander polish
        f"details[data-testid='stExpander']{{"
        f"background:{BG_SURFACE};border:1px solid {BORDER_SUBTLE};border-radius:8px;"
        f"}}"
        # -------------------------------------------------------------------
        # Responsive Breakpoints: Tablet & Mobile (<=768px) and Small Phone (<=480px)
        # -------------------------------------------------------------------
        f"@media (max-width:768px){{"
        f".block-container{{padding:0.65rem 0.75rem 2.4rem!important;}}"
        f".masthead{{flex-direction:column;align-items:flex-start;gap:0.42rem;padding-bottom:0.65rem;margin-bottom:0.55rem;}}"
        f".masthead-title{{font-size:1.06rem;}}"
        f".masthead-meta{{font-size:0.71rem;gap:0.35rem;}}"
        f".mobile-filter-bar{{display:flex!important;}}"
        f".kpi-strip{{grid-template-columns:repeat(2,minmax(0,1fr))!important;}}"
        f".kpi-cell{{padding:0.66rem 0.75rem;}}"
        f".kpi-cell:last-child:nth-child(odd){{grid-column:1 / -1;}}"
        f".kpi-value{{font-size:1.12rem;}}"
        f".kpi-sub{{font-size:0.71rem;}}"
        f".overall-board{{flex-direction:column;align-items:stretch;gap:0.78rem;padding:0.82rem 0.88rem;}}"
        f".overall-left{{min-width:0!important;gap:0.78rem;}}"
        f".overall-right{{text-align:left!important;min-width:0!important;border-top:1px solid {BORDER_DIVIDER};padding-top:0.62rem;}}"
        f".duel-grid{{grid-template-columns:1fr!important;}}"
        f".pipeline-grid{{grid-template-columns:repeat(2,minmax(0,1fr))!important;}}"
        f".meta-strip{{gap:0.38rem 0.65rem;padding:0.45rem 0.65rem;font-size:0.72rem;}}"
        f"div[data-baseweb='tab-list']{{"
        f"overflow-x:auto!important;overflow-y:hidden!important;flex-wrap:nowrap!important;"
        f"-webkit-overflow-scrolling:touch;scrollbar-width:none;gap:0.12rem;"
        f"}}"
        f"div[data-baseweb='tab-list']::-webkit-scrollbar{{display:none;}}"
        f"button[data-baseweb='tab']{{min-height:44px!important;padding:0.48rem 0.68rem!important;font-size:0.81rem!important;}}"
        f"div.stButton > button, div.stDownloadButton > button{{min-height:44px!important;}}"
        f"input,textarea,select,div[data-baseweb='select'] input{{font-size:16px!important;}}"
        f"div[data-testid='stHorizontalBlock']{{gap:0.55rem!important;}}"
        f"}}"
        f"@media (max-width:480px){{"
        f".block-container{{padding:0.5rem 0.55rem 2.1rem!important;}}"
        f".pipeline-grid{{grid-template-columns:1fr!important;}}"
        f".kpi-value{{font-size:1.04rem;}}"
        f".overall-score-num{{font-size:1.38rem!important;}}"
        f".ring-wrap{{width:56px;height:56px;}}"
        f"}}"
        "</style>"
    )
    st.markdown(css, unsafe_allow_html=True)


def fmt_eur_m(val: float | None, signed: bool = False, decimals: int = 2) -> str:
    """Format EUR value cleanly as €X.XXM (or +€X.XXM / -€X.XXM)."""
    if val is None or val != val:
        return "—"
    m = float(val) / 1_000_000.0
    if signed:
        prefix = "+€" if m >= 0 else "-€"
        return f"{prefix}{abs(m):,.{decimals}f}M"
    return f"€{m:,.{decimals}f}M"


def fmt_pct(val: float | None, signed: bool = False, decimals: int = 1) -> str:
    if val is None or val != val:
        return "—"
    v = float(val)
    if signed:
        return f"{v:+.{decimals}f}%"
    return f"{v:.{decimals}f}%"


def render_section_header(title: str, subtitle: str = "", eyebrow: str = "") -> None:
    """Render an understated Swiss-editorial section header with optional eyebrow & subtitle."""
    parts = ['<div class="sec-head">']
    if eyebrow:
        parts.append(f'<div class="sec-eyebrow">{html.escape(eyebrow)}</div>')
    parts.append(f'<div class="sec-title">{html.escape(title)}</div>')
    if subtitle:
        parts.append(f'<div class="sec-sub">{subtitle}</div>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_kpi_cards(cards: list[dict[str, str]]) -> None:
    """Render unified hairline KPI strip (N-column desktop, crisp 2-column mobile grid)."""
    n_cols = max(1, min(len(cards), 5))
    html_parts = [f'<div class="kpi-strip" style="--kpi-cols:{n_cols};">']
    for c in cards:
        tone = c.get("tone", "muted")
        val_tone = c.get("value_tone", "")
        val_cls = (
            "kpi-value kpi-value-pos"
            if val_tone == "pos"
            else ("kpi-value kpi-value-neg" if val_tone == "neg" else "kpi-value")
        )
        sub_cls = (
            "kpi-sub kpi-sub-pos"
            if tone == "pos"
            else ("kpi-sub kpi-sub-neg" if tone == "neg" else "kpi-sub")
        )
        html_parts.append(
            '<div class="kpi-cell">'
            f'<div class="kpi-label">{c["label"]}</div>'
            f'<div class="{val_cls}">{c["value"]}</div>'
            f'<div class="{sub_cls}">{c.get("sub", "")}</div>'
            "</div>"
        )
    html_parts.append("</div>")
    st.markdown("".join(html_parts), unsafe_allow_html=True)


def render_player_dossier_header(
    player_name: str,
    club_name: str,
    league_id: str,
    position_label: str,
    age: float,
    delta_v_eur: float,
    anomaly_class: str = "",
    ci_low_eur: float | None = None,
    ci_high_eur: float | None = None,
    slot_badge: str | None = None,
    is_turkish: bool = False,
) -> None:
    """Render an understated institutional player dossier inset header."""
    cls_norm = str(anomaly_class or "").strip()
    if cls_norm == "Undervalued" or (not cls_norm and delta_v_eur > 0):
        tag_cls = "tag-pos"
        dot_cls = "dot-pos"
        anom_txt = f"Fırsat · {fmt_eur_m(delta_v_eur, signed=True, decimals=1)}"
    elif cls_norm == "Overvalued" or (not cls_norm and delta_v_eur < 0):
        tag_cls = "tag-neg"
        dot_cls = "dot-neg"
        anom_txt = f"Şişkin · {fmt_eur_m(delta_v_eur, signed=True, decimals=1)}"
    else:
        tag_cls = "tag-warn"
        dot_cls = "dot-warn"
        anom_txt = f"Adil Değer · {fmt_eur_m(delta_v_eur, signed=True, decimals=1)}"

    tags = [f'<span class="{tag_cls} mono-num"><span class="dot {dot_cls}"></span>{html.escape(anom_txt)}</span>']
    if slot_badge:
        tags.append(f'<span class="tag">{html.escape(slot_badge)}</span>')
    if is_turkish:
        tags.append('<span class="tag">TR Yerli</span>')
    if ci_low_eur is not None and ci_high_eur is not None:
        tags.append(
            f'<span class="tag mono-num">%90 GA: {fmt_eur_m(ci_low_eur, False, 1)}–{fmt_eur_m(ci_high_eur, False, 1)}</span>'
        )

    dossier_html = (
        '<div class="dossier-card">'
        '<div class="dossier-top">'
        "<div>"
        f'<div class="dossier-name">{html.escape(player_name)}</div>'
        f'<div class="dossier-meta">{html.escape(club_name)} · {html.escape(league_id)} · '
        f'{html.escape(position_label)} · <span class="mono-num">{age:.1f}</span> yaş</div>'
        "</div>"
        "</div>"
        f'<div class="dossier-tags">{"".join(tags)}</div>'
        "</div>"
    )
    st.markdown(dossier_html, unsafe_allow_html=True)
