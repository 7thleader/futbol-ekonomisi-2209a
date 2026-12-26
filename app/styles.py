"""Broadcast-grade executive dark sports-analytics design system (StatsBomb IQ x Opta Analyst x Linear Dark)."""

from __future__ import annotations

import html

import streamlit as st

_UI_REV = "2026-12-26-ux1"

# ---------------------------------------------------------------------------
# Color Palette Tokens (Obsidian Dark Slate + Semantic Sports Telemetry)
# ---------------------------------------------------------------------------
BG_CANVAS = "#060A13"
BG_DARK = "#080E1B"
BG_SURFACE = "#0F182B"
BG_SURFACE_ALT = "#142038"
BORDER_SUBTLE = "#24324B"
BORDER_GLASS = "rgba(148, 163, 184, 0.16)"

PITCH_TURF_DARK = "#0E3A24"
PITCH_TURF_LIGHT = "#13472C"
PITCH_LINE = "#E2E8F0"

ACCENT_EMERALD = "#10B981"
ACCENT_EMERALD_SOFT = "rgba(16, 185, 129, 0.15)"
ACCENT_CORAL = "#F43F5E"
ACCENT_CORAL_SOFT = "rgba(244, 63, 94, 0.15)"
ACCENT_GOLD = "#F59E0B"
ACCENT_GOLD_SOFT = "rgba(245, 158, 11, 0.15)"
ACCENT_CYAN = "#38BDF8"
ACCENT_CYAN_SOFT = "rgba(56, 189, 248, 0.15)"
ACCENT_PURPLE = "#A78BFA"

TEXT_PRIMARY = "#F8FAFC"
TEXT_SECONDARY = "#CBD5E1"
TEXT_MUTED = "#94A3B8"

FONT_SANS = "'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', 'Fira Code', ui-monospace, SFMono-Regular, monospace"


def inject_global_css() -> None:
    """Inject cohesive obsidian sports-analytics CSS tokens & typography into Streamlit."""
    css = (
        "<style>"
        "@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');"
        f":root{{"
        f"--deu-canvas:{BG_CANVAS};--deu-dark:{BG_DARK};--deu-surface:{BG_SURFACE};"
        f"--deu-surface-alt:{BG_SURFACE_ALT};--deu-border:{BORDER_GLASS};"
        f"--deu-emerald:{ACCENT_EMERALD};--deu-coral:{ACCENT_CORAL};"
        f"--deu-gold:{ACCENT_GOLD};--deu-cyan:{ACCENT_CYAN};"
        f"--deu-text:{TEXT_PRIMARY};--deu-text-sec:{TEXT_SECONDARY};--deu-muted:{TEXT_MUTED};"
        f"--deu-sans:{FONT_SANS};--deu-mono:{FONT_MONO};"
        f"}}"
        # Canvas & Sidebar Chrome
        f".stApp{{"
        f"background:radial-gradient(ellipse 68% 42% at 88% -4%,rgba(16,185,129,0.11) 0%,transparent 62%),"
        f"radial-gradient(ellipse 52% 36% at 6% -8%,rgba(56,189,248,0.08) 0%,transparent 58%),{BG_CANVAS};"
        f"color:{TEXT_PRIMARY};font-family:{FONT_SANS};"
        f"}}"
        f"section[data-testid='stSidebar']{{"
        f"background:linear-gradient(180deg,#0A1120 0%,#070C17 100%);"
        f"border-right:1px solid {BORDER_GLASS};"
        f"}}"
        f"section[data-testid='stSidebar'] .block-container{{padding-top:1.1rem;padding-bottom:2rem;}}"
        f".block-container{{padding-top:1.15rem;padding-bottom:2.8rem;max-width:1520px;}}"
        # Typography & Tabular Numerals
        f"html,body,[class*='css']{{font-family:{FONT_SANS};}}"
        f"h1,h2,h3,h4,h5{{color:{TEXT_PRIMARY}!important;font-family:{FONT_SANS}!important;letter-spacing:-0.02em;}}"
        f"p,li,label{{color:{TEXT_SECONDARY};}}"
        f".mono-num{{font-family:{FONT_MONO};font-variant-numeric:tabular-nums;}}"
        # Native Streamlit bordered containers -> layered slate glass panels
        f"div[data-testid='stVerticalBlockBorderWrapper']{{"
        f"background:linear-gradient(180deg,rgba(15,24,43,0.82) 0%,rgba(10,16,30,0.88) 100%);"
        f"border:1px solid {BORDER_GLASS}!important;border-radius:14px!important;"
        f"box-shadow:0 8px 28px rgba(2,6,23,0.32);"
        f"}}"
        # Native Streamlit metrics -> crisp tabular monospace numbers
        f"div[data-testid='stMetric']{{"
        f"background:rgba(15,24,43,0.65);border:1px solid {BORDER_GLASS};"
        f"border-radius:10px;padding:0.65rem 0.85rem;"
        f"}}"
        f"div[data-testid='stMetricLabel'] p{{font-size:0.74rem!important;text-transform:uppercase;letter-spacing:0.055em;color:{TEXT_MUTED}!important;font-weight:700!important;}}"
        f"div[data-testid='stMetricValue']{{font-family:{FONT_MONO}!important;font-variant-numeric:tabular-nums;font-size:1.35rem!important;font-weight:700!important;color:{TEXT_PRIMARY}!important;}}"
        f"div[data-testid='stMetricDelta']{{font-family:{FONT_MONO}!important;font-variant-numeric:tabular-nums;font-size:0.78rem!important;font-weight:600!important;}}"
        # Sidebar Brand Lockup & Section Eyebrows
        f".sb-brand{{"
        f"display:flex;align-items:center;gap:0.7rem;padding:0.2rem 0 0.85rem 0;"
        f"border-bottom:1px solid {BORDER_GLASS};margin-bottom:0.85rem;"
        f"}}"
        f".sb-emblem{{"
        f"width:38px;height:38px;border-radius:10px;flex-shrink:0;"
        f"display:flex;align-items:center;justify-content:center;font-size:1.15rem;"
        f"background:linear-gradient(135deg,rgba(16,185,129,0.22) 0%,rgba(56,189,248,0.16) 100%);"
        f"border:1px solid rgba(16,185,129,0.45);box-shadow:0 0 16px rgba(16,185,129,0.16);"
        f"}}"
        f".sb-title{{font-size:0.95rem;font-weight:800;color:{TEXT_PRIMARY};letter-spacing:-0.01em;line-height:1.15;}}"
        f".sb-sub{{font-size:0.72rem;color:{TEXT_MUTED};margin-top:0.15rem;font-weight:500;}}"
        f".sb-eyebrow{{"
        f"font-size:0.68rem;font-weight:800;letter-spacing:0.11em;text-transform:uppercase;"
        f"color:{ACCENT_EMERALD};margin:0.85rem 0 0.35rem 0;padding-top:0.6rem;"
        f"border-top:1px solid rgba(148,163,184,0.12);display:flex;align-items:center;gap:0.4rem;"
        f"}}"
        # Top Executive Hero Bar
        f".deu-hero{{"
        f"position:relative;overflow:hidden;"
        f"background:linear-gradient(135deg,rgba(15,24,43,0.96) 0%,rgba(9,15,28,0.98) 65%,rgba(14,58,36,0.28) 100%);"
        f"border:1px solid {BORDER_GLASS};border-top:2px solid rgba(16,185,129,0.65);"
        f"border-radius:14px;padding:1.05rem 1.4rem;margin-bottom:1rem;"
        f"display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.9rem;"
        f"box-shadow:0 12px 32px rgba(2,6,23,0.45);"
        f"}}"
        f".deu-hero-left{{display:flex;align-items:center;gap:0.95rem;min-width:260px;flex:1;}}"
        f".deu-hero-emblem{{"
        f"width:46px;height:46px;border-radius:12px;flex-shrink:0;"
        f"display:flex;align-items:center;justify-content:center;font-size:1.4rem;"
        f"background:linear-gradient(135deg,rgba(16,185,129,0.22) 0%,rgba(56,189,248,0.14) 100%);"
        f"border:1px solid rgba(16,185,129,0.48);box-shadow:0 0 22px rgba(16,185,129,0.18);"
        f"}}"
        f".deu-hero-title{{font-size:1.32rem;font-weight:800;color:{TEXT_PRIMARY};letter-spacing:-0.02em;line-height:1.2;margin:0;}}"
        f".deu-hero-sub{{font-size:0.83rem;color:{TEXT_MUTED};margin:0.25rem 0 0 0;font-weight:500;}}"
        f".deu-hero-pills{{display:flex;flex-wrap:wrap;gap:0.45rem;align-items:center;justify-content:flex-end;}}"
        # Telemetry Ribbon (Tab 1 Active Constraints Bar)
        f".telemetry-bar{{"
        f"display:flex;flex-wrap:wrap;align-items:center;gap:0.48rem;"
        f"background:rgba(13,21,38,0.78);border:1px solid {BORDER_GLASS};"
        f"border-radius:11px;padding:0.55rem 0.85rem;margin-bottom:0.85rem;"
        f"}}"
        # Executive KPI Cards Grid
        f".kpi-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:0.78rem;margin-bottom:0.95rem;}}"
        f".kpi-card{{"
        f"position:relative;overflow:hidden;"
        f"background:linear-gradient(180deg,rgba(17,27,48,0.94) 0%,rgba(12,19,35,0.96) 100%);"
        f"border:1px solid {BORDER_GLASS};border-radius:12px;padding:0.9rem 1.05rem 0.85rem 1.05rem;"
        f"transition:transform 0.16s ease,border-color 0.2s ease,box-shadow 0.2s ease;"
        f"}}"
        f".kpi-card::before{{content:'';position:absolute;top:0;left:0;right:0;height:2.5px;background:rgba(148,163,184,0.35);}}"
        f".kpi-card.kpi-accent-pos::before{{background:linear-gradient(90deg,{ACCENT_EMERALD},#34D399);}}"
        f".kpi-card.kpi-accent-neg::before{{background:linear-gradient(90deg,{ACCENT_CORAL},#FB7185);}}"
        f".kpi-card.kpi-accent-cyan::before{{background:linear-gradient(90deg,{ACCENT_CYAN},#60A5FA);}}"
        f".kpi-card.kpi-accent-gold::before{{background:linear-gradient(90deg,{ACCENT_GOLD},#FBBF24);}}"
        f".kpi-card:hover{{transform:translateY(-1px);border-color:rgba(56,189,248,0.42);box-shadow:0 8px 22px rgba(2,6,23,0.42);}}"
        f".kpi-label{{font-size:0.70rem;text-transform:uppercase;letter-spacing:0.075em;color:{TEXT_MUTED};font-weight:700;margin-bottom:0.32rem;}}"
        f".kpi-value{{font-family:{FONT_MONO};font-variant-numeric:tabular-nums;font-size:1.48rem;font-weight:700;color:{TEXT_PRIMARY};line-height:1.15;letter-spacing:-0.02em;}}"
        f".kpi-delta-pos{{font-size:0.76rem;font-weight:600;color:{ACCENT_EMERALD};margin-top:0.3rem;line-height:1.35;}}"
        f".kpi-delta-neg{{font-size:0.76rem;font-weight:600;color:{ACCENT_CORAL};margin-top:0.3rem;line-height:1.35;}}"
        f".kpi-delta-muted{{font-size:0.76rem;font-weight:500;color:{TEXT_MUTED};margin-top:0.3rem;line-height:1.35;}}"
        # Semantic Pill Badges
        f".badge-emerald,.badge-coral,.badge-gold,.badge-cyan,.badge-slate{{"
        f"display:inline-flex;align-items:center;gap:0.3rem;padding:0.22rem 0.68rem;"
        f"border-radius:999px;font-size:0.74rem;font-weight:700;line-height:1.3;"
        f"font-family:{FONT_SANS};white-space:nowrap;"
        f"}}"
        f".badge-emerald{{background:{ACCENT_EMERALD_SOFT};color:#34D399;border:1px solid rgba(16,185,129,0.52);}}"
        f".badge-coral{{background:{ACCENT_CORAL_SOFT};color:#FB7185;border:1px solid rgba(244,63,94,0.52);}}"
        f".badge-gold{{background:{ACCENT_GOLD_SOFT};color:#FBBF24;border:1px solid rgba(245,158,11,0.52);}}"
        f".badge-cyan{{background:{ACCENT_CYAN_SOFT};color:#7DD3FC;border:1px solid rgba(56,189,248,0.50);}}"
        f".badge-slate{{background:rgba(148,163,184,0.12);color:{TEXT_SECONDARY};border:1px solid rgba(148,163,184,0.28);}}"
        # Section Header Eyebrow
        f".sec-eyebrow{{font-size:0.69rem;font-weight:800;letter-spacing:0.11em;text-transform:uppercase;color:{ACCENT_EMERALD};margin-bottom:0.18rem;}}"
        f".sec-title{{font-size:1.18rem;font-weight:800;color:{TEXT_PRIMARY};letter-spacing:-0.015em;margin:0;}}"
        f".sec-sub{{font-size:0.84rem;color:{TEXT_MUTED};margin:0.25rem 0 0.7rem 0;line-height:1.45;}}"
        # Player Dossier Card (Inspector Header)
        f".dossier-card{{"
        f"background:linear-gradient(135deg,rgba(20,32,56,0.92) 0%,rgba(11,18,34,0.96) 100%);"
        f"border:1px solid {BORDER_GLASS};border-radius:11px;padding:0.8rem 0.95rem;margin:0.45rem 0 0.7rem 0;"
        f"}}"
        f".dossier-top{{display:flex;justify-content:space-between;align-items:flex-start;gap:0.6rem;flex-wrap:wrap;}}"
        f".dossier-name{{font-size:1.08rem;font-weight:800;color:{TEXT_PRIMARY};line-height:1.2;}}"
        f".dossier-meta{{font-size:0.78rem;color:{TEXT_MUTED};margin-top:0.2rem;}}"
        f".dossier-pills{{display:flex;flex-wrap:wrap;gap:0.38rem;margin-top:0.55rem;}}"
        # Slack Warning, Lift & Risk Banners
        f".slack-banner{{"
        f"background:linear-gradient(90deg,rgba(244,63,94,0.14) 0%,rgba(15,24,43,0.92) 100%);"
        f"border:1px solid rgba(244,63,94,0.52);border-left:4px solid {ACCENT_CORAL};"
        f"border-radius:11px;padding:0.9rem 1.15rem;margin-bottom:0.95rem;color:{TEXT_PRIMARY};"
        f"}}"
        f".lift-banner{{"
        f"background:linear-gradient(90deg,rgba(16,185,129,0.13) 0%,rgba(15,24,43,0.92) 100%);"
        f"border:1px solid rgba(16,185,129,0.44);border-left:4px solid {ACCENT_EMERALD};"
        f"border-radius:11px;padding:0.78rem 1.1rem;margin:0.45rem 0 0.95rem 0;color:{TEXT_PRIMARY};font-size:0.87rem;line-height:1.5;"
        f"}}"
        f".risk-alert-card{{"
        f"background:linear-gradient(90deg,rgba(244,63,94,0.12) 0%,rgba(15,24,43,0.92) 100%);"
        f"border:1px solid rgba(244,63,94,0.48);border-left:4px solid {ACCENT_CORAL};"
        f"border-radius:11px;padding:0.85rem 1.1rem;margin:0.55rem 0 0.95rem 0;color:{TEXT_PRIMARY};"
        f"}}"
        f".section-card{{"
        f"background:linear-gradient(180deg,rgba(17,27,48,0.90) 0%,rgba(11,18,34,0.95) 100%);"
        f"border:1px solid {BORDER_GLASS};border-radius:12px;padding:1rem 1.15rem;margin-bottom:0.85rem;"
        f"}}"
        # Tab 2: Custom Squad Builder SVG Radial Gauge Hero + Stacked Health Bar
        f".overall-hero{{"
        f"background:linear-gradient(135deg,rgba(13,21,38,0.97) 0%,rgba(14,58,36,0.34) 100%);"
        f"border:1px solid {BORDER_GLASS};border-top:2px solid rgba(16,185,129,0.58);"
        f"border-radius:14px;padding:1.05rem 1.35rem;margin-bottom:0.95rem;"
        f"display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:1.1rem;"
        f"box-shadow:0 12px 30px rgba(2,6,23,0.42);"
        f"}}"
        f".overall-left{{display:flex;align-items:center;gap:1.1rem;flex:1;min-width:290px;}}"
        f".gauge-wrap{{position:relative;width:92px;height:92px;flex-shrink:0;}}"
        f".gauge-center{{"
        f"position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;"
        f"}}"
        f".grade-pill{{"
        f"display:inline-flex;align-items:center;justify-content:center;min-width:34px;height:24px;"
        f"padding:0 0.5rem;border-radius:7px;font-family:{FONT_MONO};font-size:0.82rem;font-weight:800;"
        f"}}"
        f".health-bar-track{{"
        f"display:flex;width:100%;max-width:440px;height:8px;border-radius:999px;overflow:hidden;"
        f"background:rgba(148,163,184,0.16);margin:0.45rem 0 0.48rem 0;border:1px solid rgba(148,163,184,0.14);"
        f"}}"
        f".health-seg-green{{background:{ACCENT_EMERALD};height:100%;}}"
        f".health-seg-amber{{background:{ACCENT_GOLD};height:100%;}}"
        f".health-seg-red{{background:{ACCENT_CORAL};height:100%;}}"
        f".pitch-pad-header{{"
        f"background:linear-gradient(135deg,rgba(14,58,36,0.62) 0%,rgba(11,18,34,0.94) 100%);"
        f"border:1px solid rgba(16,185,129,0.34);border-radius:10px;"
        f"padding:0.65rem 0.9rem;margin-bottom:0.65rem;font-size:0.82rem;color:{TEXT_SECONDARY};line-height:1.4;"
        f"}}"
        f".zone-eyebrow{{"
        f"font-size:0.64rem;font-weight:800;letter-spacing:0.12em;text-transform:uppercase;"
        f"color:rgba(148,163,184,0.75);text-align:center;margin:0.32rem 0 0.16rem 0;"
        f"}}"
        # Tab 2: Head-to-Head AI Duel Scorecard
        f".duel-wrap{{"
        f"background:linear-gradient(180deg,rgba(15,24,43,0.95) 0%,rgba(8,14,27,0.98) 100%);"
        f"border:1px solid rgba(56,189,248,0.36);border-radius:13px;padding:0.9rem 1.05rem;margin-top:0.75rem;"
        f"}}"
        f".duel-head{{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.75rem;}}"
        f".duel-grid{{display:grid;grid-template-columns:1fr 1fr;gap:0.7rem;}}"
        f".duel-card{{background:rgba(11,18,34,0.88);border:1px solid {BORDER_GLASS};border-radius:10px;padding:0.78rem 0.9rem;}}"
        f".duel-card-user{{border-top:2.5px solid {ACCENT_CYAN};}}"
        f".duel-card-ai{{border-top:2.5px solid {ACCENT_EMERALD};}}"
        f".duel-row{{display:flex;justify-content:space-between;align-items:center;font-size:0.80rem;padding:0.24rem 0;border-bottom:1px solid rgba(148,163,184,0.09);}}"
        f".duel-row:last-child{{border-bottom:none;}}"
        # Tab 3: Case Study Shift Callout
        f".case-shift-box{{"
        f"background:rgba(11,18,34,0.85);border:1px solid {BORDER_GLASS};border-radius:9px;"
        f"padding:0.52rem 0.72rem;margin:0.45rem 0 0.55rem 0;font-size:0.79rem;color:{TEXT_SECONDARY};"
        f"display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap;"
        f"}}"
        # Tab 6: 4-Step Architecture Flow Strip
        f".pipeline-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:0.75rem;margin:0.4rem 0 1.15rem 0;}}"
        f".pipeline-step{{"
        f"position:relative;background:linear-gradient(180deg,rgba(17,27,48,0.92) 0%,rgba(11,18,34,0.95) 100%);"
        f"border:1px solid {BORDER_GLASS};border-top:2.5px solid {ACCENT_CYAN};"
        f"border-radius:12px;padding:0.88rem 1rem;"
        f"}}"
        f".pipeline-step.step-emerald{{border-top-color:{ACCENT_EMERALD};}}"
        f".pipeline-step.step-gold{{border-top-color:{ACCENT_GOLD};}}"
        f".pipeline-step.step-purple{{border-top-color:{ACCENT_PURPLE};}}"
        f".pipeline-num{{font-family:{FONT_MONO};font-size:0.72rem;font-weight:800;color:{ACCENT_CYAN};letter-spacing:0.08em;margin-bottom:0.28rem;}}"
        f".pipeline-title{{font-size:0.94rem;font-weight:800;color:{TEXT_PRIMARY};margin-bottom:0.28rem;}}"
        f".pipeline-desc{{font-size:0.78rem;color:{TEXT_MUTED};line-height:1.45;}}"
        # Primary & Secondary Buttons
        f"div.stButton > button[kind='primary']{{"
        f"background:linear-gradient(135deg,#059669 0%,{ACCENT_EMERALD} 100%)!important;"
        f"color:#022C22!important;font-weight:800!important;border:1px solid rgba(52,211,153,0.65)!important;"
        f"border-radius:10px!important;padding:0.62rem 1.1rem!important;letter-spacing:0.025em;"
        f"box-shadow:0 6px 18px rgba(16,185,129,0.28);transition:all 0.18s ease;"
        f"}}"
        f"div.stButton > button[kind='primary']:hover{{"
        f"filter:brightness(1.07);transform:translateY(-1px);box-shadow:0 8px 24px rgba(16,185,129,0.38);"
        f"}}"
        f"div.stButton > button[kind='secondary']{{"
        f"background:rgba(15,24,43,0.88)!important;color:{TEXT_PRIMARY}!important;"
        f"border:1px solid rgba(148,163,184,0.24)!important;border-radius:9px!important;"
        f"font-weight:600!important;transition:all 0.16s ease;"
        f"}}"
        f"div.stButton > button[kind='secondary']:hover{{"
        f"border-color:{ACCENT_EMERALD}!important;background:rgba(16,185,129,0.12)!important;"
        f"color:#FFFFFF!important;box-shadow:0 0 12px rgba(16,185,129,0.18);"
        f"}}"
        # Pill-Elevated Tab Navigation Strip
        f"div[data-baseweb='tab-list']{{"
        f"background:rgba(11,18,34,0.85);border:1px solid {BORDER_GLASS};"
        f"border-radius:12px;padding:0.32rem 0.42rem;gap:0.35rem;margin-bottom:0.85rem;"
        f"}}"
        f"button[data-baseweb='tab']{{"
        f"color:{TEXT_MUTED}!important;font-weight:600!important;font-size:0.88rem!important;"
        f"border-radius:8px!important;padding:0.48rem 0.85rem!important;transition:all 0.16s ease;"
        f"}}"
        f"button[data-baseweb='tab']:hover{{color:{TEXT_PRIMARY}!important;background:rgba(148,163,184,0.08)!important;}}"
        f"button[data-baseweb='tab'][aria-selected='true']{{"
        f"color:#34D399!important;background:rgba(16,185,129,0.14)!important;"
        f"border-bottom:2px solid {ACCENT_EMERALD}!important;"
        f"}}"
        # Expander polish
        f"details[data-testid='stExpander']{{"
        f"background:rgba(13,21,38,0.65);border:1px solid {BORDER_GLASS};border-radius:11px;"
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
    """Render a crisp sports-analytics section header with optional eyebrow & subtitle."""
    parts = ['<div style="margin-bottom:0.45rem;">']
    if eyebrow:
        parts.append(f'<div class="sec-eyebrow">{html.escape(eyebrow)}</div>')
    parts.append(f'<div class="sec-title">{html.escape(title)}</div>')
    if subtitle:
        parts.append(f'<div class="sec-sub">{subtitle}</div>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_kpi_cards(cards: list[dict[str, str]]) -> None:
    """Render responsive executive KPI strip with semantic top accents and tabular numerals."""
    html_parts = ['<div class="kpi-grid">']
    for c in cards:
        tone = c.get("tone", "muted")
        accent = c.get("accent", tone)
        accent_cls = (
            f"kpi-accent-{accent}"
            if accent in ("pos", "neg", "cyan", "gold")
            else ""
        )
        delta_cls = (
            "kpi-delta-pos"
            if tone == "pos"
            else ("kpi-delta-neg" if tone == "neg" else "kpi-delta-muted")
        )
        html_parts.append(
            f'<div class="kpi-card {accent_cls}">'
            f'<div class="kpi-label">{c["label"]}</div>'
            f'<div class="kpi-value">{c["value"]}</div>'
            f'<div class="{delta_cls}">{c.get("sub", "")}</div>'
            f"</div>"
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
    """Render a compact StatsBomb-style Player Dossier Header card inside inspectors."""
    cls_norm = str(anomaly_class or "").strip()
    if cls_norm == "Undervalued" or (not cls_norm and delta_v_eur > 0):
        anom_cls = "badge-emerald"
        anom_txt = f"Fırsat · {fmt_eur_m(delta_v_eur, signed=True, decimals=1)}"
    elif cls_norm == "Overvalued" or (not cls_norm and delta_v_eur < 0):
        anom_cls = "badge-coral"
        anom_txt = f"Şişkin · {fmt_eur_m(delta_v_eur, signed=True, decimals=1)}"
    else:
        anom_cls = "badge-gold"
        anom_txt = f"Adil Değer · {fmt_eur_m(delta_v_eur, signed=True, decimals=1)}"

    pills = [f'<span class="{anom_cls}">{html.escape(anom_txt)}</span>']
    if slot_badge:
        pills.append(f'<span class="badge-cyan">{html.escape(slot_badge)}</span>')
    if is_turkish:
        pills.append('<span class="badge-emerald">TR Yerli</span>')
    if ci_low_eur is not None and ci_high_eur is not None:
        pills.append(
            f'<span class="badge-slate mono-num">%90 GA: {fmt_eur_m(ci_low_eur, False, 1)}–{fmt_eur_m(ci_high_eur, False, 1)}</span>'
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
        f'<div class="dossier-pills">{"".join(pills)}</div>'
        "</div>"
    )
    st.markdown(dossier_html, unsafe_allow_html=True)
