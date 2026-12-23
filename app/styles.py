"""Executive dark sports-analytics visual theme faithful to Canva Slide 17."""

from __future__ import annotations

import streamlit as st

_UI_REV = "2026-12-23-r3"

# ---------------------------------------------------------------------------
# Color Palette Tokens (Canva Slide 17 Executive Dark Slate + Emerald)
# ---------------------------------------------------------------------------
BG_CANVAS = "#0B1120"
BG_DARK = "#0F172A"
BG_SURFACE = "#1E293B"
BG_SURFACE_ALT = "#162033"
BORDER_SUBTLE = "#334155"

PITCH_TURF_DARK = "#14492A"
PITCH_TURF_LIGHT = "#1A5C35"
PITCH_LINE = "#E2E8F0"

ACCENT_EMERALD = "#10B981"
ACCENT_EMERALD_SOFT = "rgba(16, 185, 129, 0.16)"
ACCENT_CORAL = "#EF4444"
ACCENT_CORAL_SOFT = "rgba(239, 68, 68, 0.16)"
ACCENT_GOLD = "#F59E0B"
ACCENT_GOLD_SOFT = "rgba(245, 158, 11, 0.16)"
ACCENT_CYAN = "#38BDF8"
ACCENT_CYAN_SOFT = "rgba(56, 189, 248, 0.16)"
ACCENT_PURPLE = "#A78BFA"

TEXT_PRIMARY = "#F8FAFC"
TEXT_SECONDARY = "#CBD5E1"
TEXT_MUTED = "#94A3B8"


def inject_global_css() -> None:
    """Inject Canva Slide 17 dark sports-analytics CSS into Streamlit."""
    st.markdown(
        f"""
        <style>
        /* Root & main canvas */
        .stApp {{
            background: radial-gradient(circle at top right, #13203A 0%, {BG_CANVAS} 55%);
            color: {TEXT_PRIMARY};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {BG_DARK};
            border-right: 1px solid {BORDER_SUBTLE};
        }}
        .block-container {{
            padding-top: 1.2rem;
            padding-bottom: 2.5rem;
            max-width: 1480px;
        }}

        /* Typography */
        h1, h2, h3, h4 {{
            color: {TEXT_PRIMARY} !important;
            letter-spacing: -0.015em;
        }}
        p, li, label {{
            color: {TEXT_SECONDARY};
        }}

        /* Hero Header Banner */
        .deu-hero {{
            background: linear-gradient(135deg, rgba(30,41,59,0.95) 0%, rgba(15,23,42,0.98) 100%);
            border: 1px solid {BORDER_SUBTLE};
            border-left: 4px solid {ACCENT_EMERALD};
            border-radius: 12px;
            padding: 1.05rem 1.4rem;
            margin-bottom: 1rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.75rem;
        }}
        .deu-hero-title {{
            font-size: 1.38rem;
            font-weight: 800;
            color: {TEXT_PRIMARY};
            margin: 0;
        }}
        .deu-hero-sub {{
            font-size: 0.86rem;
            color: {TEXT_MUTED};
            margin: 0.25rem 0 0 0;
        }}

        /* KPI Cards */
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
            gap: 0.75rem;
            margin-bottom: 1rem;
        }}
        .kpi-card {{
            background: {BG_SURFACE};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 11px;
            padding: 0.85rem 1rem;
            transition: border-color 0.2s ease;
        }}
        .kpi-card:hover {{
            border-color: {ACCENT_CYAN};
        }}
        .kpi-label {{
            font-size: 0.73rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {TEXT_MUTED};
            font-weight: 600;
            margin-bottom: 0.25rem;
        }}
        .kpi-value {{
            font-size: 1.45rem;
            font-weight: 800;
            color: {TEXT_PRIMARY};
            line-height: 1.15;
        }}
        .kpi-delta-pos {{
            font-size: 0.78rem;
            font-weight: 600;
            color: {ACCENT_EMERALD};
            margin-top: 0.22rem;
        }}
        .kpi-delta-neg {{
            font-size: 0.78rem;
            font-weight: 600;
            color: {ACCENT_CORAL};
            margin-top: 0.22rem;
        }}
        .kpi-delta-muted {{
            font-size: 0.78rem;
            font-weight: 500;
            color: {TEXT_MUTED};
            margin-top: 0.22rem;
        }}

        /* Pill Status Badges */
        .badge-emerald {{
            display: inline-block;
            background: {ACCENT_EMERALD_SOFT};
            color: {ACCENT_EMERALD};
            border: 1px solid {ACCENT_EMERALD};
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
        }}
        .badge-coral {{
            display: inline-block;
            background: {ACCENT_CORAL_SOFT};
            color: {ACCENT_CORAL};
            border: 1px solid {ACCENT_CORAL};
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
        }}
        .badge-gold {{
            display: inline-block;
            background: {ACCENT_GOLD_SOFT};
            color: {ACCENT_GOLD};
            border: 1px solid {ACCENT_GOLD};
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
        }}
        .badge-cyan {{
            display: inline-block;
            background: {ACCENT_CYAN_SOFT};
            color: {ACCENT_CYAN};
            border: 1px solid {ACCENT_CYAN};
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
        }}

        /* Slack Warning & Greedy Lift Banners */
        .slack-banner {{
            background: rgba(239, 68, 68, 0.12);
            border: 1px solid {ACCENT_CORAL};
            border-left: 5px solid {ACCENT_CORAL};
            border-radius: 10px;
            padding: 0.9rem 1.15rem;
            margin-bottom: 1rem;
            color: {TEXT_PRIMARY};
        }}
        .lift-banner {{
            background: rgba(16, 185, 129, 0.10);
            border: 1px solid rgba(16, 185, 129, 0.55);
            border-left: 4px solid {ACCENT_EMERALD};
            border-radius: 10px;
            padding: 0.75rem 1.1rem;
            margin: 0.6rem 0 1rem 0;
            color: {TEXT_PRIMARY};
            font-size: 0.89rem;
        }}
        .section-card {{
            background: {BG_SURFACE};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-bottom: 1rem;
        }}

        /* Custom Squad Builder Overall Scoreboard & Pitch Pad */
        .overall-hero {{
            background: linear-gradient(135deg, rgba(15,23,42,0.98) 0%, rgba(20,73,42,0.38) 100%);
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 14px;
            padding: 1.05rem 1.35rem;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 1rem;
        }}
        .overall-grade-box {{
            display: flex;
            align-items: center;
            gap: 1rem;
        }}
        .overall-score-circle {{
            width: 78px;
            height: 78px;
            border-radius: 50%;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            background: #0B1120;
            border: 3px solid {ACCENT_EMERALD};
            box-shadow: 0 0 18px rgba(16, 185, 129, 0.25);
        }}
        .pitch-pad-header {{
            background: linear-gradient(180deg, rgba(20,73,42,0.55) 0%, rgba(15,23,42,0.92) 100%);
            border: 1px solid rgba(16, 185, 129, 0.35);
            border-radius: 12px;
            padding: 0.7rem 1rem;
            margin-bottom: 0.55rem;
            font-size: 0.85rem;
            color: {TEXT_SECONDARY};
        }}
        .risk-alert-card {{
            background: rgba(239, 68, 68, 0.10);
            border: 1px solid rgba(239, 68, 68, 0.55);
            border-left: 4px solid {ACCENT_CORAL};
            border-radius: 10px;
            padding: 0.85rem 1.1rem;
            margin: 0.7rem 0 1rem 0;
            color: {TEXT_PRIMARY};
        }}

        /* Primary CTA Button */
        div.stButton > button[kind="primary"] {{
            background: linear-gradient(90deg, #059669 0%, {ACCENT_EMERALD} 100%) !important;
            color: #022C22 !important;
            font-weight: 800 !important;
            border: none !important;
            border-radius: 9px !important;
            padding: 0.6rem 1.1rem !important;
            letter-spacing: 0.03em;
            box-shadow: 0 4px 14px rgba(16, 185, 129, 0.28);
        }}
        div.stButton > button[kind="primary"]:hover {{
            filter: brightness(1.08);
        }}

        /* Tabs styling */
        button[data-baseweb="tab"] {{
            color: {TEXT_MUTED} !important;
            font-weight: 600 !important;
            font-size: 0.92rem !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {ACCENT_EMERALD} !important;
            border-bottom-color: {ACCENT_EMERALD} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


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


def render_kpi_cards(cards: list[dict[str, str]]) -> None:
    """Render responsive executive KPI strip using Canva Slide 17 card aesthetics."""
    html_parts = ['<div class="kpi-grid">']
    for c in cards:
        tone = c.get("tone", "muted")
        cls = (
            "kpi-delta-pos"
            if tone == "pos"
            else ("kpi-delta-neg" if tone == "neg" else "kpi-delta-muted")
        )
        html_parts.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{c["label"]}</div>'
            f'<div class="kpi-value">{c["value"]}</div>'
            f'<div class="{cls}">{c.get("sub", "")}</div>'
            f"</div>"
        )
    html_parts.append("</div>")
    st.markdown("".join(html_parts), unsafe_allow_html=True)
