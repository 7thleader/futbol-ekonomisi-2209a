"""High-craft mplsoccer tactical pitch rendering faithful to Canva Slide 17 aesthetics."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from mplsoccer import VerticalPitch

from app.styles import (
    ACCENT_CORAL,
    ACCENT_CYAN,
    ACCENT_EMERALD,
    ACCENT_GOLD,
    BG_DARK,
    PITCH_LINE,
    PITCH_TURF_DARK,
    PITCH_TURF_LIGHT,
    TEXT_MUTED,
    TEXT_PRIMARY,
)
from src.optimization.schemas import SelectedPlayerSlot, SquadOptimizationResult


def _short_display_name(full_name: str, max_len: int = 16) -> str:
    """Format player surname cleanly so pitch cards never overflow or collide."""
    parts = str(full_name).strip().split()
    if len(parts) <= 1 or len(full_name) <= max_len:
        return full_name[:max_len]
    short = f"{parts[0][0]}. {' '.join(parts[1:])}"
    if len(short) <= max_len:
        return short
    return f"{parts[0][0]}. {parts[-1]}"[:max_len]


_CLUB_SHORT_ALIASES: dict[str, str] = {
    "Associazione Sportiva Roma": "AS Roma",
    "Nottingham Forest": "Nott. Forest",
    "Adana Demirspor": "Adana Demir",
    "Stade Brestois 29": "Stade Brest",
    "Borussia Dortmund": "B. Dortmund",
    "Olympique Lyon": "O. Lyon",
    "Olympique Marseille": "O. Marseille",
    "Athletic Bilbao": "Ath. Bilbao",
    "Southampton FC": "Southampton",
    "Deportivo Alavés": "Alavés",
    "Hellas Verona": "Verona",
    "FC Toulouse": "Toulouse",
    "Celta de Vigo": "Celta Vigo",
    "CD Leganés": "Leganés",
    "CA Osasuna": "Osasuna",
    "Getafe CF": "Getafe",
    "Girona FC": "Girona",
}


def _short_club_name(club_name: str, max_len: int = 13) -> str:
    raw = str(club_name).strip()
    if raw in _CLUB_SHORT_ALIASES:
        return _CLUB_SHORT_ALIASES[raw]
    if len(raw) <= max_len:
        return raw
    return raw[: max_len - 1].rstrip() + "."


def render_tactical_pitch(
    result: SquadOptimizationResult,
    selected_player_id: int | None = None,
    cost_label: str = "Maliyet",
) -> Figure:
    """Render starting XI on an executive dark-emerald mplsoccer VerticalPitch (Opta coordinates)."""
    pitch = VerticalPitch(
        pitch_type="opta",
        pitch_color=PITCH_TURF_DARK,
        line_color=PITCH_LINE,
        stripe=True,
        stripe_color=PITCH_TURF_LIGHT,
        linewidth=1.4,
        line_alpha=0.65,
        goal_type="box",
        pad_top=6,
        pad_bottom=11,
        pad_left=5,
        pad_right=5,
    )

    fig, ax = pitch.draw(figsize=(7.8, 10.6))
    fig.set_dpi(160)
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(BG_DARK)

    starters: list[SelectedPlayerSlot] = [
        p for p in result.selected_players if p.is_starter and p.pitch_x is not None and p.pitch_y is not None
    ]

    # Top title overlay inside stadium frame
    title_str = f"OPTİMUM İLK 11 — {result.formation}"
    if result.squad_size_target == 25:
        title_str = "OPTİMUM 25 KİŞİLİK KADRO — İLK 11 DİZİLİŞİ (4-2-3-1)"
    ax.text(
        50.0,
        104.2,
        title_str,
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
        zorder=10,
    )

    for p in starters:
        px = float(p.pitch_x)
        py = float(p.pitch_y)
        is_selected = selected_player_id is not None and p.player_id == selected_player_id
        dv_m = p.delta_v_eur / 1_000_000.0
        cost_m = p.total_cost_eur / 1_000_000.0

        # Border & dot colors encode financial anomaly sign (+ emerald, - coral) & selection halo (gold)
        accent = ACCENT_EMERALD if dv_m >= 0 else ACCENT_CORAL
        border_color = ACCENT_GOLD if is_selected else accent
        node_size = 420 if is_selected else 310

        # Selection outer halo ring
        if is_selected:
            pitch.scatter(
                px,
                py,
                s=760,
                color=ACCENT_GOLD,
                alpha=0.28,
                edgecolors=ACCENT_GOLD,
                linewidth=1.5,
                ax=ax,
                zorder=4,
            )

        # Player jersey node
        pitch.scatter(
            px,
            py,
            s=node_size,
            color="#0F172A",
            edgecolors=border_color,
            linewidth=2.4 if is_selected else 2.0,
            ax=ax,
            zorder=5,
        )

        # Slot code inside node (GK / CB / DM / ST...)
        ax.text(
            py,
            px,
            p.assigned_slot_label[:4],
            ha="center",
            va="center",
            fontsize=7.3,
            fontweight="bold",
            color=ACCENT_GOLD if is_selected else TEXT_PRIMARY,
            zorder=6,
        )

        # Compact glassmorphic pill card cleanly positioned below every node (including GK -> zero CB overlap!)
        # For defenders in a 4-back line (LB/LCB/RCB/RB), subtly stagger vertical offset so side-by-side cards have breathing room
        slot_id_u = str(p.assigned_slot_id).upper()
        if px <= 14.0:
            x_offset = -3.3
            va_align = "top"
        elif slot_id_u in ("LB", "RB", "LWB", "RWB"):
            x_offset = -3.5
            va_align = "top"
        else:
            x_offset = -4.0
            va_align = "top"

        # Subtle outward lateral nudge for back-four fullbacks so 4 cards across never touch
        y_nudge = 0.0
        if slot_id_u in ("LB", "LWB"):
            y_nudge = 3.2
        elif slot_id_u in ("RB", "RWB"):
            y_nudge = -3.2
        elif slot_id_u == "LCB":
            y_nudge = -1.2
        elif slot_id_u == "RCB":
            y_nudge = 1.2

        short_name = _short_display_name(p.player_name, max_len=15)
        short_club = _short_club_name(p.club_name, max_len=13)
        dv_sign = "+" if dv_m >= 0 else ""
        tr_tag = " [TR]" if p.is_foreign_tr == 0 else ""

        card_text = (
            f"{short_name}{tr_tag}\n"
            f"{short_club} · {p.age_at_snapshot:.0f}y · P:{p.perf_score_0_100:.0f}\n"
            f"€{cost_m:.1f}M | {dv_sign}€{dv_m:.1f}M"
        )

        ax.text(
            py + y_nudge,
            px + x_offset,
            card_text,
            ha="center",
            va=va_align,
            fontsize=6.5,
            fontweight="bold",
            color=TEXT_PRIMARY,
            linespacing=1.25,
            bbox=dict(
                boxstyle="round,pad=0.30,rounding_size=0.45",
                facecolor="#0B1324",
                edgecolor=border_color,
                linewidth=1.5 if is_selected else 1.05,
                alpha=0.93,
            ),
            zorder=8 if is_selected else 7,
        )

    # Bottom crisp legend bar & KPI watermarks well below GK card (pad_bottom=11)
    legend_txt = (
        f"● Yeşil Çerçeve: Fırsat (ΔV > 0)   ● Kırmızı: Şişkin (ΔV < 0)   "
        f"● Altın Halka: İncelenen Oyuncu   |   Kart: {cost_label} | Net Fırsat (ΔV)"
    )
    ax.text(
        50.0,
        -9.2,
        legend_txt,
        ha="center",
        va="center",
        fontsize=6.7,
        color=TEXT_MUTED,
        zorder=10,
    )

    # Corner KPI watermark
    ax.text(
        99.0,
        -6.3,
        f"∑ΔV: {'+' if result.total_delta_v_eur >= 0 else ''}€{result.total_delta_v_eur/1e6:.1f}M",
        ha="left",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=ACCENT_EMERALD if result.total_delta_v_eur >= 0 else ACCENT_CORAL,
        zorder=10,
    )
    ax.text(
        1.0,
        -6.3,
        f"Ort. Yaş: {result.avg_age:.1f} | Yabancı: {result.foreign_count}",
        ha="right",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=ACCENT_CYAN,
        zorder=10,
    )

    fig.tight_layout(pad=0.3)
    return fig
