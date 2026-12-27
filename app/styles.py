"""Warm editorial dark design system ("Gece Stadyum Kağıdı" — FT × The Athletic × Socrates Dergi)."""

from __future__ import annotations

import html

import streamlit as st

_UI_REV = "2026-12-27-human2"

# ---------------------------------------------------------------------------
# Color Palette Tokens (Warm Obsidian + Editorial Ivory + Turf Emerald + Brass)
# ---------------------------------------------------------------------------
BG_CANVAS = "#121110"
BG_DARK = "#121110"
BG_SIDEBAR = "#161412"
BG_SURFACE = "#1B1916"
BG_SURFACE_ALT = "#24211D"
BORDER_SUBTLE = "#302C26"
BORDER_DIVIDER = "#26231F"

PITCH_TURF_DARK = "#152D21"
PITCH_TURF_LIGHT = "#193527"
PITCH_LINE = "#E6E0D4"

# Heritage turf emerald, brushed editorial brass, terracotta crimson
ACCENT_EMERALD = "#2FA36B"
ACCENT_EMERALD_HOVER = "#268A59"
ACCENT_EMERALD_SOFT = "rgba(47, 163, 107, 0.14)"
ACCENT_GOLD = "#D4A359"
ACCENT_GOLD_SOFT = "rgba(212, 163, 89, 0.14)"
ACCENT_CORAL = "#D95B5B"
ACCENT_CORAL_SOFT = "rgba(217, 91, 91, 0.14)"

# Warm editorial secondary neutrals for multi-series charts
ACCENT_SLATE = "#ABA496"
ACCENT_STEEL = "#7D766B"
ACCENT_CYAN = "#6E9187"
ACCENT_PURPLE = "#59534B"

# High-contrast editorial ink hierarchy (WCAG AA+ across every tier)
TEXT_PRIMARY = "#F3EFE6"
TEXT_SECONDARY = "#C7C0B4"
TEXT_MUTED = "#9C9488"

FONT_SERIF = "'Newsreader', Georgia, 'Times New Roman', serif"
FONT_SANS = "'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_MONO = "'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"


def inject_global_css() -> None:
    """Inject warm editorial CSS tokens, serif/sans/mono typography, and mobile breakpoints."""
    css = (
        "<style>"
        "@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600;700&family=IBM+Plex+Sans:wght@400;500;600;700&family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;1,6..72,500&display=swap');"
        f":root{{"
        f"--bg-canvas:{BG_CANVAS};--bg-sidebar:{BG_SIDEBAR};--bg-surface:{BG_SURFACE};"
        f"--bg-surface-alt:{BG_SURFACE_ALT};--border:{BORDER_SUBTLE};--divider:{BORDER_DIVIDER};"
        f"--accent:{ACCENT_EMERALD};--accent-hover:{ACCENT_EMERALD_HOVER};--gold:{ACCENT_GOLD};--neg:{ACCENT_CORAL};"
        f"--text:{TEXT_PRIMARY};--text-sec:{TEXT_SECONDARY};--text-muted:{TEXT_MUTED};"
        f"--font-serif:{FONT_SERIF};--font-sans:{FONT_SANS};--font-mono:{FONT_MONO};"
        f"}}"
        # Warm obsidian canvas with clip overflow (never breaks sticky headers on mobile Safari)
        f".stApp{{background:var(--bg-canvas);color:var(--text);font-family:var(--font-sans);overflow-x:clip;}}"
        f".main{{overflow-x:clip;}}"
        f"section[data-testid='stSidebar']{{background:var(--bg-sidebar);border-right:1px solid var(--divider);}}"
        f"section[data-testid='stSidebar'] .block-container{{padding-top:1.05rem;padding-bottom:2rem;}}"
        f".block-container{{padding-top:1.25rem;padding-bottom:2.8rem;max-width:1420px;}}"
        # Typography hierarchy: Newsreader serif headlines, IBM Plex Sans UI, tabular IBM Plex Mono numerals
        f"html,body,[class*='css']{{font-family:var(--font-sans);}}"
        f"h1,h2,h3{{color:var(--text)!important;font-family:var(--font-serif)!important;letter-spacing:-0.012em;font-weight:600;}}"
        f"h4,h5{{color:var(--text)!important;font-family:var(--font-sans)!important;letter-spacing:-0.01em;font-weight:600;}}"
        f"p,li,label{{color:var(--text-sec);}}"
        f".mono-num{{font-family:var(--font-mono);font-variant-numeric:tabular-nums;}}"
        # Bordered interactive workspaces -> calm warm paper-slate panels
        f"div[data-testid='stVerticalBlockBorderWrapper']{{"
        f"background:var(--bg-surface);border:1px solid var(--border)!important;"
        f"border-radius:10px!important;box-shadow:none!important;"
        f"}}"
        # Native Streamlit metrics -> warm recessed cells
        f"div[data-testid='stMetric']{{"
        f"background:var(--bg-sidebar);border:1px solid var(--divider);"
        f"border-radius:8px;padding:0.62rem 0.82rem;"
        f"}}"
        f"div[data-testid='stMetricLabel'] p{{font-size:0.74rem!important;color:var(--text-muted)!important;font-weight:500!important;letter-spacing:0.01em;}}"
        f"div[data-testid='stMetricValue']{{font-family:var(--font-mono)!important;font-variant-numeric:tabular-nums;font-size:1.24rem!important;font-weight:600!important;color:var(--text)!important;}}"
        f"div[data-testid='stMetricDelta']{{font-family:var(--font-mono)!important;font-variant-numeric:tabular-nums;font-size:0.78rem!important;font-weight:500!important;}}"
        # Sidebar institutional lockup & warm hairline group dividers
        f".sb-brand{{"
        f"display:flex;align-items:center;gap:0.72rem;padding:0.1rem 0 0.85rem 0;"
        f"border-bottom:1px solid var(--divider);margin-bottom:0.65rem;"
        f"}}"
        f".sb-monogram{{"
        f"width:36px;height:36px;border-radius:7px;flex-shrink:0;"
        f"display:flex;align-items:center;justify-content:center;"
        f"background:var(--bg-surface-alt);border:1px solid var(--gold);"
        f"font-family:var(--font-serif);font-size:0.86rem;font-weight:600;color:var(--text);letter-spacing:0.02em;"
        f"}}"
        f".sb-title{{font-family:var(--font-serif);font-size:1.0rem;font-weight:600;color:var(--text);line-height:1.18;}}"
        f".sb-sub{{font-size:0.74rem;color:var(--text-muted);margin-top:0.14rem;font-weight:400;}}"
        f".sb-intro{{font-size:0.78rem;color:var(--text-sec);line-height:1.45;margin:0 0 0.75rem 0;}}"
        f".sb-eyebrow{{"
        f"font-size:0.72rem;font-weight:600;letter-spacing:0.03em;"
        f"color:var(--gold);margin:0.95rem 0 0.38rem 0;padding-top:0.68rem;"
        f"border-top:1px solid var(--divider);"
        f"}}"
        # Publication Masthead (Financial Times × Socrates editorial header)
        f".masthead{{"
        f"display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:0.85rem;"
        f"padding:0.15rem 0 0.95rem 0;margin-bottom:0.75rem;border-bottom:1px solid var(--border);"
        f"}}"
        f".masthead-kicker{{font-size:0.75rem;font-weight:500;letter-spacing:0.04em;color:var(--gold);margin-bottom:0.24rem;}}"
        f".masthead-title{{font-family:var(--font-serif);font-size:1.58rem;font-weight:600;color:var(--text);letter-spacing:-0.015em;line-height:1.18;margin:0;}}"
        f".masthead-meta{{"
        f"display:flex;flex-wrap:wrap;align-items:center;gap:0.45rem;"
        f"font-size:0.78rem;color:var(--text-sec);"
        f"}}"
        f".masthead-sep{{color:var(--border);}}"
        # Mobile-only active parameter summary bar (high contrast + clear » drawer guidance)
        f".mobile-filter-bar{{"
        f"display:none;flex-direction:column;gap:0.28rem;"
        f"background:var(--bg-surface);border:1px solid var(--border);border-left:3px solid var(--gold);border-radius:8px;"
        f"padding:0.58rem 0.78rem;margin-bottom:0.78rem;"
        f"}}"
        f".mobile-filter-val{{font-family:var(--font-mono);font-size:0.78rem;color:var(--text);font-weight:500;line-height:1.35;}}"
        f".mobile-filter-hint{{color:var(--gold);font-size:0.75rem;font-weight:500;line-height:1.35;}}"
        # Editorial Lead & Chart Reading Guide (anti-box-fatigue narrative bands)
        f".editorial-lead{{"
        f"background:var(--bg-surface);border:1px solid var(--divider);border-left:3px solid var(--gold);"
        f"border-radius:8px;padding:0.9rem 1.12rem;margin:0.15rem 0 0.95rem 0;"
        f"}}"
        f".editorial-lead-pos{{border-left-color:var(--accent);}}"
        f".editorial-lead-neg{{border-left-color:var(--neg);}}"
        f".editorial-kicker{{font-size:0.72rem;font-weight:600;color:var(--gold);letter-spacing:0.03em;margin-bottom:0.22rem;}}"
        f".editorial-lead-pos .editorial-kicker{{color:#56C48E;}}"
        f".editorial-lead-neg .editorial-kicker{{color:#EB8080;}}"
        f".editorial-title{{font-family:var(--font-serif);font-size:1.08rem;font-weight:600;color:var(--text);line-height:1.28;margin-bottom:0.32rem;}}"
        f".editorial-body{{font-size:0.89rem;color:var(--text-sec);line-height:1.62;margin:0;}}"
        f".editorial-body strong{{color:var(--text);font-weight:600;}}"
        f".chart-guide{{"
        f"border-left:2px solid var(--border);padding:0.28rem 0.76rem;margin:0.2rem 0 0.68rem 0;"
        f"font-size:0.82rem;color:var(--text-sec);line-height:1.54;"
        f"}}"
        f".chart-guide-lbl{{color:var(--gold);font-weight:600;margin-right:0.38rem;}}"
        f".glossary-bar{{"
        f"display:flex;flex-wrap:wrap;gap:0.45rem 1.25rem;padding:0.55rem 0.1rem;margin:0.1rem 0 0.8rem 0;"
        f"border-top:1px solid var(--divider);border-bottom:1px solid var(--divider);"
        f"font-size:0.78rem;color:var(--text-muted);line-height:1.45;"
        f"}}"
        f".glossary-bar strong{{color:var(--text-sec);font-weight:600;}}"
        f".section-rule{{margin:1.35rem 0 0.75rem 0;border-top:1px solid var(--divider);padding-top:1.05rem;}}"
        f".mobile-scroll-hint{{display:none;font-size:0.74rem;color:var(--gold);margin:0.15rem 0 0.38rem 0;}}"
        # Minimal CSS status dots & calm editorial tags
        f".dot{{display:inline-block;width:7px;height:7px;border-radius:50%;flex-shrink:0;vertical-align:middle;}}"
        f".dot-pos{{background:var(--accent);}}"
        f".dot-warn{{background:var(--gold);}}"
        f".dot-neg{{background:var(--neg);}}"
        f".dot-muted{{background:var(--text-muted);}}"
        f".tag,.tag-pos,.tag-neg,.tag-warn{{"
        f"display:inline-flex;align-items:center;gap:0.38rem;padding:0.18rem 0.56rem;"
        f"border-radius:5px;font-size:0.74rem;font-weight:500;line-height:1.35;white-space:nowrap;"
        f"border:1px solid var(--border);background:var(--bg-surface-alt);color:var(--text-sec);"
        f"}}"
        f".tag-pos{{background:{ACCENT_EMERALD_SOFT};border-color:rgba(47,163,107,0.36);color:#6CD3A0;}}"
        f".tag-neg{{background:{ACCENT_CORAL_SOFT};border-color:rgba(217,91,91,0.38);color:#F08E8E;}}"
        f".tag-warn{{background:{ACCENT_GOLD_SOFT};border-color:rgba(212,163,89,0.38);color:#E5BE7F;}}"
        # Quiet hairline status strip
        f".meta-strip{{"
        f"display:flex;flex-wrap:wrap;align-items:center;gap:0.5rem 0.9rem;"
        f"background:var(--bg-surface);border:1px solid var(--divider);border-radius:8px;"
        f"padding:0.54rem 0.85rem;margin-bottom:0.8rem;font-size:0.79rem;color:var(--text-sec);"
        f"}}"
        f".meta-item{{display:inline-flex;align-items:center;gap:0.36rem;white-space:nowrap;}}"
        f".meta-note{{display:inline-flex;align-items:baseline;flex-wrap:wrap;gap:0.36rem;white-space:normal;line-height:1.48;}}"
        f".meta-key{{color:var(--text-muted);}}"
        f".meta-val{{color:var(--text);font-weight:500;}}"
        # Unified Hairline KPI Strip
        f".kpi-strip{{"
        f"display:grid;grid-template-columns:repeat(var(--kpi-cols,5),minmax(0,1fr));"
        f"gap:1px;background:var(--border);border:1px solid var(--border);"
        f"border-radius:10px;overflow:hidden;margin-bottom:0.95rem;"
        f"}}"
        f".kpi-cell{{background:var(--bg-surface);padding:0.88rem 1.0rem;min-width:0;}}"
        f".kpi-label{{font-size:0.74rem;color:var(--text-muted);font-weight:500;margin-bottom:0.3rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}}"
        f".kpi-value{{font-family:var(--font-mono);font-variant-numeric:tabular-nums;font-size:1.30rem;font-weight:600;color:var(--text);line-height:1.18;letter-spacing:-0.02em;}}"
        f".kpi-value-pos{{color:#56C48E;}}"
        f".kpi-value-neg{{color:#EB8080;}}"
        f".kpi-sub{{font-size:0.76rem;color:var(--text-sec);margin-top:0.3rem;line-height:1.38;}}"
        f".kpi-sub-pos{{color:#56C48E;}}"
        f".kpi-sub-neg{{color:#EB8080;}}"
        # Section Header (Editorial serif title + warm sentence-case eyebrow)
        f".sec-head{{margin-bottom:0.6rem;}}"
        f".sec-eyebrow{{font-size:0.74rem;font-weight:600;letter-spacing:0.03em;color:var(--gold);margin-bottom:0.16rem;}}"
        f".sec-title{{font-family:var(--font-serif);font-size:1.22rem;font-weight:600;color:var(--text);letter-spacing:-0.01em;margin:0;line-height:1.24;}}"
        f".sec-sub{{font-size:0.86rem;color:var(--text-sec);margin:0.28rem 0 0 0;line-height:1.54;}}"
        # Player Dossier Inset Header
        f".dossier-card{{"
        f"background:var(--bg-sidebar);border:1px solid var(--divider);"
        f"border-radius:8px;padding:0.78rem 0.94rem;margin:0.45rem 0 0.68rem 0;"
        f"}}"
        f".dossier-top{{display:flex;justify-content:space-between;align-items:flex-start;gap:0.5rem;flex-wrap:wrap;}}"
        f".dossier-name{{font-family:var(--font-serif);font-size:1.12rem;font-weight:600;color:var(--text);line-height:1.22;}}"
        f".dossier-meta{{font-size:0.79rem;color:var(--text-muted);margin-top:0.18rem;}}"
        f".dossier-tags{{display:flex;flex-wrap:wrap;gap:0.38rem;margin-top:0.54rem;}}"
        # Understated hairline notices (Slack, Lift, Risk)
        f".notice-neg,.notice-pos,.notice-muted{{"
        f"background:var(--bg-surface);border:1px solid var(--border);border-radius:8px;"
        f"padding:0.78rem 1.0rem;margin-bottom:0.88rem;font-size:0.85rem;color:var(--text-sec);line-height:1.56;"
        f"}}"
        f".notice-neg{{border-left:3px solid var(--neg);}}"
        f".notice-pos{{border-left:3px solid var(--accent);}}"
        f".notice-muted{{border-left:3px solid var(--gold);}}"
        f".notice-title{{color:var(--text);font-weight:600;}}"
        f".notice-strong{{color:var(--text);font-weight:600;}}"
        f".notice-pos-num{{color:#56C48E;font-weight:600;}}"
        f".notice-neg-num{{color:#EB8080;font-weight:600;}}"
        # Tab 2: Editorial Overall Scoreboard
        f".overall-board{{"
        f"background:var(--bg-surface);border:1px solid var(--border);border-radius:10px;"
        f"padding:1.0rem 1.2rem;margin-bottom:0.95rem;"
        f"display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:1rem;"
        f"}}"
        f".overall-left{{display:flex;align-items:center;gap:1.05rem;flex:1;min-width:260px;}}"
        f".ring-wrap{{position:relative;width:70px;height:70px;flex-shrink:0;}}"
        f".ring-center{{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;}}"
        f".overall-score-num{{font-family:var(--font-mono);font-variant-numeric:tabular-nums;font-size:1.58rem;font-weight:600;color:var(--text);line-height:1.05;}}"
        f".overall-score-den{{font-family:var(--font-mono);font-size:0.80rem;color:var(--text-muted);font-weight:500;}}"
        f".overall-verdict{{font-size:0.85rem;color:var(--text-sec);margin-top:0.2rem;line-height:1.45;}}"
        f".overall-legend{{display:flex;flex-wrap:wrap;gap:0.7rem;font-size:0.77rem;color:var(--text-sec);}}"
        f".health-track{{"
        f"display:flex;width:100%;max-width:420px;height:5px;border-radius:3px;overflow:hidden;"
        f"background:var(--divider);margin:0.5rem 0 0.5rem 0;"
        f"}}"
        f".health-g{{background:var(--accent);height:100%;}}"
        f".health-a{{background:var(--gold);height:100%;}}"
        f".health-r{{background:var(--neg);height:100%;}}"
        f".overall-right{{text-align:right;min-width:210px;}}"
        f".overall-dv{{font-family:var(--font-mono);font-size:1.46rem;font-weight:600;line-height:1.15;}}"
        f".overall-dv-sub{{font-family:var(--font-mono);font-size:0.77rem;color:var(--text-sec);margin-top:0.22rem;}}"
        f".zone-eyebrow{{"
        f"font-size:0.72rem;font-weight:600;letter-spacing:0.02em;"
        f"color:var(--text-muted);margin:0.58rem 0 0.26rem 0;"
        f"padding-top:0.38rem;border-top:1px solid var(--divider);"
        f"}}"
        f".zone-eyebrow-first{{border-top:none;margin-top:0.15rem;padding-top:0;}}"
        # Tab 2: Head-to-Head AI Comparison
        f".duel-wrap{{"
        f"background:var(--bg-sidebar);border:1px solid var(--border);"
        f"border-radius:8px;padding:0.9rem 1.0rem;margin-top:0.78rem;"
        f"}}"
        f".duel-head{{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.45rem;margin-bottom:0.7rem;}}"
        f".duel-title{{font-family:var(--font-serif);font-size:0.98rem;font-weight:600;color:var(--text);}}"
        f".duel-grid{{display:grid;grid-template-columns:1fr 1fr;gap:0.7rem;}}"
        f".duel-card{{background:var(--bg-surface);border:1px solid var(--divider);border-radius:8px;padding:0.78rem 0.9rem;}}"
        f".duel-ai-kicker{{font-size:0.74rem;font-weight:600;letter-spacing:0.03em;color:#56C48E;margin-bottom:0.25rem;}}"
        f".duel-score{{font-family:var(--font-mono);font-size:1.28rem;font-weight:600;color:var(--text);margin-bottom:0.42rem;}}"
        f".duel-score-ai{{color:#56C48E;}}"
        f".duel-den{{font-size:0.76rem;color:var(--text-muted);}}"
        f".duel-row{{display:flex;justify-content:space-between;align-items:center;font-size:0.80rem;padding:0.28rem 0;border-bottom:1px solid var(--divider);}}"
        f".duel-row:last-child{{border-bottom:none;}}"
        f".duel-lbl{{color:var(--text-muted);}}"
        f".duel-verdict{{font-size:0.82rem;color:var(--text-sec);line-height:1.54;margin-top:0.68rem;padding-top:0.58rem;border-top:1px solid var(--divider);}}"
        # Tab 3: Case Study Card Chrome
        f".case-head{{padding-bottom:0.56rem;margin-bottom:0.6rem;border-bottom:1px solid var(--divider);}}"
        f".case-top{{display:flex;justify-content:space-between;align-items:flex-start;gap:0.45rem;flex-wrap:wrap;}}"
        f".case-name{{font-family:var(--font-serif);font-size:1.12rem;font-weight:600;color:var(--text);line-height:1.22;}}"
        f".case-sub{{font-size:0.78rem;color:var(--text-muted);margin-top:0.2rem;}}"
        f".case-story{{font-size:0.82rem;color:var(--text-sec);line-height:1.54;margin:0.48rem 0 0.52rem 0;}}"
        f".case-shift-box{{"
        f"background:var(--bg-sidebar);border:1px solid var(--divider);border-radius:6px;"
        f"padding:0.5rem 0.72rem;margin:0.42rem 0 0.55rem 0;font-size:0.78rem;color:var(--text-sec);"
        f"display:flex;justify-content:space-between;align-items:center;gap:0.4rem;flex-wrap:wrap;"
        f"}}"
        f".case-shift-lbl{{color:var(--text-muted);}}"
        # Tab 6: 4-Stage Pipeline Strip & Credits
        f".pipeline-grid{{"
        f"display:grid;grid-template-columns:repeat(4,minmax(0,1fr));"
        f"gap:1px;background:var(--border);border:1px solid var(--border);"
        f"border-radius:10px;overflow:hidden;margin:0.4rem 0 1.15rem 0;"
        f"}}"
        f".pipeline-step{{background:var(--bg-surface);padding:0.95rem 1.05rem;}}"
        f".pipeline-num{{font-family:var(--font-mono);font-size:0.72rem;font-weight:600;color:var(--gold);letter-spacing:0.04em;margin-bottom:0.32rem;}}"
        f".pipeline-num-active{{color:#56C48E;}}"
        f".pipeline-title{{font-family:var(--font-serif);font-size:1.0rem;font-weight:600;color:var(--text);margin-bottom:0.32rem;}}"
        f".pipeline-desc{{font-size:0.82rem;color:var(--text-sec);line-height:1.52;}}"
        f".pipeline-tech{{font-size:0.74rem;color:var(--text-muted);line-height:1.42;margin-top:0.42rem;padding-top:0.36rem;border-top:1px solid var(--divider);}}"
        f".formula-plain{{font-size:0.82rem;color:var(--text-sec);background:var(--bg-sidebar);border-left:2px solid var(--gold);padding:0.48rem 0.78rem;border-radius:0 6px 6px 0;margin:0.15rem 0 0.8rem 0;line-height:1.52;}}"
        f".credits-box{{font-size:0.86rem;line-height:1.62;color:var(--text-sec);}}"
        f".credits-box p{{margin:0 0 0.44rem 0;}}"
        f".credits-box strong{{color:var(--text);font-weight:600;}}"
        f".credits-refs{{margin:0.55rem 0 0 0;font-size:0.79rem;color:var(--text-muted);border-top:1px solid var(--divider);padding-top:0.55rem;line-height:1.54;}}"
        # Crisp flat Primary & Secondary Buttons
        f"div.stButton > button[kind='primary']{{"
        f"background:var(--accent)!important;color:#0A1C12!important;"
        f"font-weight:600!important;font-size:0.86rem!important;"
        f"border:1px solid var(--accent)!important;border-radius:7px!important;"
        f"padding:0.54rem 1.05rem!important;box-shadow:none!important;transition:background 0.15s ease;"
        f"}}"
        f"div.stButton > button[kind='primary']:hover{{background:var(--accent-hover)!important;border-color:var(--accent-hover)!important;color:#F3EFE6!important;}}"
        f"div.stButton > button[kind='secondary'], div.stDownloadButton > button{{"
        f"background:var(--bg-surface)!important;color:var(--text)!important;"
        f"border:1px solid var(--border)!important;border-radius:7px!important;"
        f"font-weight:500!important;font-size:0.83rem!important;box-shadow:none!important;"
        f"transition:border-color 0.15s ease,background 0.15s ease;"
        f"}}"
        f"div.stButton > button[kind='secondary']:hover, div.stDownloadButton > button:hover{{"
        f"background:var(--bg-surface-alt)!important;border-color:var(--gold)!important;color:var(--text)!important;"
        f"}}"
        # Editorial Underline Tab Bar
        f"div[data-baseweb='tab-list']{{"
        f"background:transparent;border:none;border-bottom:1px solid var(--border);"
        f"border-radius:0;padding:0;gap:0.28rem;margin-bottom:1.0rem;"
        f"}}"
        f"div[data-baseweb='tab-highlight']{{background-color:var(--accent)!important;height:2px!important;}}"
        f"button[data-baseweb='tab']{{"
        f"color:var(--text-muted)!important;font-weight:500!important;font-size:0.87rem!important;"
        f"background:transparent!important;border:none!important;border-radius:0!important;"
        f"padding:0.58rem 0.82rem!important;white-space:nowrap!important;flex-shrink:0!important;"
        f"transition:color 0.14s ease;"
        f"}}"
        f"button[data-baseweb='tab']:hover{{color:var(--text)!important;background:transparent!important;}}"
        f"button[data-baseweb='tab'][aria-selected='true']{{"
        f"color:var(--text)!important;font-weight:600!important;background:transparent!important;"
        f"border-bottom:2px solid var(--accent)!important;"
        f"}}"
        # Expander polish
        f"details[data-testid='stExpander']{{"
        f"background:var(--bg-surface);border:1px solid var(--border);border-radius:8px;"
        f"}}"
        # -------------------------------------------------------------------
        # Responsive Breakpoints: Tablet & Mobile (<=768px) and Small Phone (<=480px)
        # -------------------------------------------------------------------
        f"@media (max-width:768px){{"
        f".block-container{{padding:0.7rem 0.78rem 2.4rem!important;}}"
        f".masthead{{flex-direction:column;align-items:flex-start;gap:0.45rem;padding-bottom:0.7rem;margin-bottom:0.62rem;}}"
        f".masthead-title{{font-size:1.22rem;}}"
        f".masthead-meta{{font-size:0.74rem;gap:0.35rem;}}"
        f".mobile-filter-bar{{display:flex!important;}}"
        f".mobile-scroll-hint{{display:block!important;}}"
        f".kpi-strip{{grid-template-columns:repeat(2,minmax(0,1fr))!important;}}"
        f".kpi-cell{{padding:0.7rem 0.78rem;}}"
        f".kpi-cell:last-child:nth-child(odd){{grid-column:1 / -1;}}"
        f".kpi-value{{font-size:1.12rem;}}"
        f".kpi-sub{{font-size:0.73rem;}}"
        f".editorial-lead{{padding:0.76rem 0.88rem;}}"
        f".editorial-title{{font-size:1.0rem;}}"
        f".editorial-body{{font-size:0.84rem;}}"
        f".overall-board{{flex-direction:column;align-items:stretch;gap:0.8rem;padding:0.86rem 0.92rem;}}"
        f".overall-left{{min-width:0!important;gap:0.8rem;}}"
        f".overall-right{{text-align:left!important;min-width:0!important;border-top:1px solid var(--divider);padding-top:0.65rem;}}"
        f".duel-grid{{grid-template-columns:1fr!important;}}"
        f".pipeline-grid{{grid-template-columns:repeat(2,minmax(0,1fr))!important;}}"
        f".meta-strip{{gap:0.4rem 0.68rem;padding:0.48rem 0.68rem;font-size:0.74rem;}}"
        f".meta-item{{white-space:normal!important;flex-wrap:wrap!important;}}"
        f"div[data-baseweb='tab-list']{{"
        f"overflow-x:auto!important;overflow-y:hidden!important;flex-wrap:nowrap!important;"
        f"-webkit-overflow-scrolling:touch;scrollbar-width:thin;scrollbar-color:{BORDER_SUBTLE} transparent;"
        f"gap:0.14rem;padding-right:1.4rem;"
        f"-webkit-mask-image:linear-gradient(to right,#000 88%,transparent 100%);"
        f"mask-image:linear-gradient(to right,#000 88%,transparent 100%);"
        f"}}"
        f"button[data-baseweb='tab']{{min-height:44px!important;padding:0.5rem 0.72rem!important;font-size:0.83rem!important;}}"
        f"div.stButton > button, div.stDownloadButton > button{{min-height:44px!important;}}"
        f"input,textarea,select,div[data-baseweb='select'] input{{font-size:16px!important;}}"
        f"div[data-testid='stHorizontalBlock']{{gap:0.55rem!important;}}"
        f"}}"
        f"@media (max-width:480px){{"
        f".block-container{{padding:0.55rem 0.6rem 2.2rem!important;}}"
        f".masthead-title{{font-size:1.12rem;}}"
        f".pipeline-grid{{grid-template-columns:1fr!important;}}"
        f".kpi-value{{font-size:1.05rem;}}"
        f".overall-score-num{{font-size:1.38rem!important;}}"
        f".ring-wrap{{width:58px;height:58px;}}"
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


def fmt_pct_tr(val: float | None, signed: bool = False, decimals: int = 1) -> str:
    """Format percentage in natural Turkish order (+%25.6 / -%1.0 / %99.9)."""
    if val is None or val != val:
        return "—"
    v = float(val)
    if signed:
        sign = "+" if v >= 0 else "-"
        return f"{sign}%{abs(v):.{decimals}f}"
    return f"%{v:.{decimals}f}"


def render_section_header(title: str, subtitle: str = "", eyebrow: str = "", ruled: bool = False) -> None:
    """Render an editorial serif section header with warm brass eyebrow and optional top rule."""
    wrap_cls = "sec-head section-rule" if ruled else "sec-head"
    parts = [f'<div class="{wrap_cls}">']
    if eyebrow:
        parts.append(f'<div class="sec-eyebrow">{html.escape(eyebrow)}</div>')
    parts.append(f'<div class="sec-title">{html.escape(title)}</div>')
    if subtitle:
        parts.append(f'<div class="sec-sub">{subtitle}</div>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_editorial_lead(title: str, body_html: str, kicker: str = "", tone: str = "gold") -> None:
    """Render a warm editorial summary band (zero heavy card nesting)."""
    cls = (
        "editorial-lead editorial-lead-pos"
        if tone == "pos"
        else ("editorial-lead editorial-lead-neg" if tone == "neg" else "editorial-lead")
    )
    parts = [f'<div class="{cls}">']
    if kicker:
        parts.append(f'<div class="editorial-kicker">{html.escape(kicker)}</div>')
    if title:
        parts.append(f'<div class="editorial-title">{html.escape(title)}</div>')
    parts.append(f'<div class="editorial-body">{body_html}</div>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_chart_guide(text: str, label: str = "Nasıl Okunur?") -> None:
    """Render a crisp 1-2 sentence plain-Turkish chart reading guide."""
    guide_html = (
        '<div class="chart-guide">'
        f'<span class="chart-guide-lbl">{html.escape(label)}</span>'
        f"<span>{text}</span>"
        "</div>"
    )
    st.markdown(guide_html, unsafe_allow_html=True)


def render_mobile_scroll_hint() -> None:
    """Display a subtle horizontal scroll cue for wide data tables on mobile screens."""
    st.markdown(
        '<div class="mobile-scroll-hint">← Tüm sütunları görmek için tabloyu yana kaydırın →</div>',
        unsafe_allow_html=True,
    )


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
    """Render an editorial player dossier inset header with plain Turkish tags."""
    cls_norm = str(anomaly_class or "").strip()
    if cls_norm == "Undervalued" or (not cls_norm and delta_v_eur > 0):
        tag_cls = "tag-pos"
        dot_cls = "dot-pos"
        anom_txt = f"Değer Fırsatı · {fmt_eur_m(delta_v_eur, signed=True, decimals=1)}"
    elif cls_norm == "Overvalued" or (not cls_norm and delta_v_eur < 0):
        tag_cls = "tag-neg"
        dot_cls = "dot-neg"
        anom_txt = f"Şişkin Değerli · {fmt_eur_m(delta_v_eur, signed=True, decimals=1)}"
    else:
        tag_cls = "tag-warn"
        dot_cls = "dot-warn"
        anom_txt = f"Adil Değerinde · {fmt_eur_m(delta_v_eur, signed=True, decimals=1)}"

    tags = [f'<span class="{tag_cls} mono-num"><span class="dot {dot_cls}"></span>{html.escape(anom_txt)}</span>']
    if slot_badge:
        tags.append(f'<span class="tag">{html.escape(slot_badge)}</span>')
    if is_turkish:
        tags.append('<span class="tag">Yerli Oyuncu</span>')
    if ci_low_eur is not None and ci_high_eur is not None:
        tags.append(
            f'<span class="tag mono-num">Tahmin Bandı (%90): {fmt_eur_m(ci_low_eur, False, 1)}–{fmt_eur_m(ci_high_eur, False, 1)}</span>'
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
