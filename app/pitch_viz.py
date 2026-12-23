"""High-craft mplsoccer tactical pitch rendering faithful to Canva Slide 17 aesthetics."""

from __future__ import annotations

from typing import Any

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
from src.optimization.tactical import FormationBlueprint

_UI_REV = "2026-12-23-r3"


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


def render_custom_builder_pitch(
    blueprint: FormationBlueprint,
    slot_evaluations: dict[str, dict[str, Any]],
    overall_score: float | None = None,
    grade: str = "—",
    selected_slot_id: str | None = None,
) -> Figure:
    """Render user-built custom XI on mplsoccer VerticalPitch with '+' empty slots & 3-tier anomaly colors."""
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

    filled_cnt = len(slot_evaluations)
    score_suffix = (
        f" · SKOR: {overall_score:.1f}/100 ({grade})"
        if (overall_score is not None and filled_cnt > 0)
        else ""
    )
    ax.text(
        50.0,
        104.2,
        f"KENDİ KADRON — {blueprint.name} ({filled_cnt}/11){score_suffix}",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color=TEXT_PRIMARY,
        zorder=10,
    )

    n_green = 0
    n_amber = 0
    n_red = 0
    total_dv_eur = 0.0

    for slot in blueprint.slots:
        if slot.pitch_x is None or slot.pitch_y is None:
            continue
        px = float(slot.pitch_x)
        py = float(slot.pitch_y)
        slot_id_u = str(slot.slot_id).upper()
        is_selected = selected_slot_id is not None and slot.slot_id == selected_slot_id
        ev = slot_evaluations.get(slot.slot_id)

        # Shared anti-overlap offsets matching render_tactical_pitch
        if px <= 14.0:
            x_offset = -3.3
        elif slot_id_u in ("LB", "RB", "LWB", "RWB"):
            x_offset = -3.5
        else:
            x_offset = -4.0

        y_nudge = 0.0
        if slot_id_u in ("LB", "LWB"):
            y_nudge = 3.2
        elif slot_id_u in ("RB", "RWB"):
            y_nudge = -3.2
        elif slot_id_u == "LCB":
            y_nudge = -1.2
        elif slot_id_u == "RCB":
            y_nudge = 1.2

        if ev is None:
            # Empty slot: dashed glowing '+' marker inviting user selection
            pitch.scatter(
                px,
                py,
                s=430,
                color="#0B1324",
                alpha=0.82,
                edgecolors=ACCENT_CYAN,
                linewidth=1.8,
                linestyle="--",
                ax=ax,
                zorder=5,
            )
            ax.text(
                py,
                px,
                "+",
                ha="center",
                va="center",
                fontsize=14.0,
                fontweight="bold",
                color=ACCENT_CYAN,
                zorder=6,
            )
            ax.text(
                py + y_nudge,
                px + x_offset,
                f"+ {slot.label} Seç",
                ha="center",
                va="top",
                fontsize=6.8,
                fontweight="bold",
                color=TEXT_MUTED,
                bbox=dict(
                    boxstyle="round,pad=0.28,rounding_size=0.45",
                    facecolor="#0B1324",
                    edgecolor="#334155",
                    linewidth=1.0,
                    linestyle="--",
                    alpha=0.86,
                ),
                zorder=7,
            )
            continue

        # Filled slot: 3-tier Stage 2 anomaly color (Emerald=Fırsat, Amber=Adil, Coral=Şişkin/Sıkıntılı)
        anom_cls = str(ev.get("anomaly_class", "Fairly Valued"))
        if anom_cls == "Undervalued":
            accent = ACCENT_EMERALD
            n_green += 1
        elif anom_cls == "Overvalued":
            accent = ACCENT_CORAL
            n_red += 1
        else:
            accent = ACCENT_GOLD
            n_amber += 1

        dv_eur = float(ev.get("delta_v_eur", 0.0))
        mv_eur = float(ev.get("market_value_eur", 0.0))
        total_dv_eur += dv_eur
        dv_m = dv_eur / 1_000_000.0
        mv_m = mv_eur / 1_000_000.0
        border_color = ACCENT_CYAN if is_selected else accent
        node_size = 420 if is_selected else 320

        if is_selected:
            pitch.scatter(
                px,
                py,
                s=760,
                color=ACCENT_CYAN,
                alpha=0.26,
                edgecolors=ACCENT_CYAN,
                linewidth=1.5,
                ax=ax,
                zorder=4,
            )

        pitch.scatter(
            px,
            py,
            s=node_size,
            color="#0F172A",
            edgecolors=border_color,
            linewidth=2.5 if is_selected else 2.2,
            ax=ax,
            zorder=5,
        )
        ax.text(
            py,
            px,
            slot.label[:4],
            ha="center",
            va="center",
            fontsize=7.3,
            fontweight="bold",
            color=ACCENT_CYAN if is_selected else TEXT_PRIMARY,
            zorder=6,
        )

        short_name = _short_display_name(str(ev["player_name"]), max_len=15)
        short_club = _short_club_name(str(ev["club_name"]), max_len=13)
        dv_sign = "+" if dv_m >= 0 else ""
        oop_tag = " [⚠]" if int(ev.get("compat_score", 3)) == 0 else ""
        tr_tag = " [TR]" if int(ev.get("is_foreign_tr", 1)) == 0 else ""

        card_text = (
            f"{short_name}{tr_tag}{oop_tag}\n"
            f"{short_club} · {float(ev['age']):.0f}y · P:{float(ev['perf_score']):.0f}\n"
            f"€{mv_m:.1f}M | {dv_sign}€{dv_m:.1f}M"
        )
        ax.text(
            py + y_nudge,
            px + x_offset,
            card_text,
            ha="center",
            va="top",
            fontsize=6.5,
            fontweight="bold",
            color=TEXT_PRIMARY,
            linespacing=1.25,
            bbox=dict(
                boxstyle="round,pad=0.30,rounding_size=0.45",
                facecolor="#0B1324",
                edgecolor=border_color,
                linewidth=1.7 if is_selected else 1.25,
                alpha=0.94,
            ),
            zorder=8 if is_selected else 7,
        )

    legend_txt = (
        "● Yeşil: Fırsat (Sağlıklı)   ● Sarı: Adil Değer   ● Kırmızı: Şişkin (Sıkıntılı)   "
        "● + Boş Mevki   |   [⚠] Mevki Dışı"
    )
    ax.text(
        50.0,
        -9.2,
        legend_txt,
        ha="center",
        va="center",
        fontsize=6.6,
        color=TEXT_MUTED,
        zorder=10,
    )

    ax.text(
        99.0,
        -6.3,
        f"∑ΔV: {'+' if total_dv_eur >= 0 else ''}€{total_dv_eur / 1e6:.1f}M",
        ha="left",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=ACCENT_EMERALD if total_dv_eur >= 0 else ACCENT_CORAL,
        zorder=10,
    )
    ax.text(
        1.0,
        -6.3,
        f"Fırsat: {n_green} | Adil: {n_amber} | Sıkıntılı: {n_red}",
        ha="right",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=ACCENT_CORAL if n_red >= 4 else ACCENT_CYAN,
        zorder=10,
    )

    fig.tight_layout(pad=0.3)
    return fig
