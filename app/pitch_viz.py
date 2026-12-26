"""Architectural dark-turf mplsoccer tactical pitch rendering (Opta Pro / Swiss-editorial aesthetic)."""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle
from mplsoccer import VerticalPitch

from app.styles import (
    ACCENT_CORAL,
    ACCENT_EMERALD,
    ACCENT_GOLD,
    BG_DARK,
    BG_SURFACE,
    BORDER_SUBTLE,
    PITCH_LINE,
    PITCH_TURF_DARK,
    PITCH_TURF_LIGHT,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)
from src.optimization.schemas import SelectedPlayerSlot, SquadOptimizationResult
from src.optimization.tactical import FormationBlueprint

_UI_REV = "2026-12-27-pro1"


def _short_display_name(full_name: str, max_len: int = 14) -> str:
    """Format player surname cleanly so mobile-legible pitch cards never collide."""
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
    "Fenerbahçe SK": "Fenerbahçe",
    "Fenerbahçe A.Ş.": "Fenerbahçe",
    "Galatasaray SK": "Galatasaray",
    "Galatasaray A.Ş.": "Galatasaray",
    "Beşiktaş JK": "Beşiktaş",
    "Beşiktaş Jimnastik Kulübü": "Beşiktaş",
    "Bologna Football Club 1909": "Bologna",
    "Bologna FC 1909": "Bologna",
    "Trabzonspor": "Trabzonspor",
}


def _fmt_signed_m(val_m: float) -> str:
    """Format signed €M cleanly with sign before currency symbol (+€4.2M / -€4.2M)."""
    return f"+€{val_m:.1f}M" if val_m >= 0 else f"-€{abs(val_m):.1f}M"


def _short_club_name(club_name: str, max_len: int = 12) -> str:
    raw = str(club_name).strip()
    if raw in _CLUB_SHORT_ALIASES:
        return _CLUB_SHORT_ALIASES[raw]
    if len(raw) <= max_len:
        return raw
    return raw[: max_len - 1].rstrip() + "."


def _draw_pitch_chrome(ax: Any, title_str: str, subtitle_right: str | None = None) -> None:
    """Draw understated architectural header and footer strips with crisp 1px borders."""
    header_box = FancyBboxPatch(
        (1.5, 101.6),
        97.0,
        4.8,
        boxstyle="round,pad=0.3,rounding_size=0.7",
        facecolor=BG_SURFACE,
        edgecolor=BORDER_SUBTLE,
        linewidth=0.95,
        zorder=9,
    )
    ax.add_patch(header_box)

    if subtitle_right:
        ax.text(
            97.2,
            104.0,
            title_str,
            ha="left",
            va="center",
            fontsize=10.4,
            fontweight="bold",
            color=TEXT_PRIMARY,
            zorder=10,
        )
        ax.text(
            2.8,
            104.0,
            subtitle_right,
            ha="right",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=TEXT_SECONDARY,
            zorder=10,
        )
    else:
        ax.text(
            50.0,
            104.0,
            title_str,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=TEXT_PRIMARY,
            zorder=10,
        )

    footer_box = FancyBboxPatch(
        (0.5, -11.4),
        99.0,
        6.4,
        boxstyle="round,pad=0.22,rounding_size=0.7",
        facecolor=BG_SURFACE,
        edgecolor=BORDER_SUBTLE,
        linewidth=0.95,
        zorder=9,
    )
    ax.add_patch(footer_box)


def _slot_card_offsets(px: float, slot_id_u: str) -> tuple[float, float]:
    """Return anti-overlap (x_offset, y_nudge) in Opta coordinates tuned for larger mobile-legible cards."""
    if px <= 14.0:
        x_offset = -3.4
    elif slot_id_u in ("LB", "RB", "LWB", "RWB"):
        x_offset = -3.6
    else:
        x_offset = -4.1

    y_nudge = 0.0
    if slot_id_u in ("LB", "LWB"):
        y_nudge = 3.6
    elif slot_id_u in ("RB", "RWB"):
        y_nudge = -3.6
    elif slot_id_u == "LCB":
        y_nudge = -1.4
    elif slot_id_u == "RCB":
        y_nudge = 1.4
    return x_offset, y_nudge


def render_tactical_pitch(
    result: SquadOptimizationResult,
    selected_player_id: int | None = None,
    cost_label: str = "Maliyet",
) -> Figure:
    """Render optimal starting XI on a matte architectural mplsoccer VerticalPitch."""
    pitch = VerticalPitch(
        pitch_type="opta",
        pitch_color=PITCH_TURF_DARK,
        line_color=PITCH_LINE,
        stripe=True,
        stripe_color=PITCH_TURF_LIGHT,
        linewidth=1.1,
        line_alpha=0.38,
        goal_type="box",
        pad_top=7.8,
        pad_bottom=12.4,
        pad_left=5.4,
        pad_right=5.4,
    )

    fig, ax = pitch.draw(figsize=(7.9, 10.9))
    fig.set_dpi(170)
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(BG_DARK)
    ax.add_patch(Rectangle((0.0, 0.0), 100.0, 100.0, facecolor=PITCH_TURF_DARK, edgecolor="none", zorder=0.2))

    starters: list[SelectedPlayerSlot] = [
        p for p in result.selected_players if p.is_starter and p.pitch_x is not None and p.pitch_y is not None
    ]

    title_str = f"Optimum İlk 11 · {result.formation}"
    pill_str = f"Ort. Perf {result.avg_perf_score:.1f}"
    if result.squad_size_target == 25:
        title_str = "25 Kişilik Kadro · İlk 11 (4-2-3-1)"
    _draw_pitch_chrome(ax, title_str, subtitle_right=pill_str)

    for p in starters:
        px = float(p.pitch_x)
        py = float(p.pitch_y)
        is_selected = selected_player_id is not None and p.player_id == selected_player_id
        dv_m = p.delta_v_eur / 1_000_000.0
        cost_m = p.total_cost_eur / 1_000_000.0

        accent = ACCENT_EMERALD if dv_m >= 0 else ACCENT_CORAL
        border_color = TEXT_PRIMARY if is_selected else accent
        node_size = 420 if is_selected else 350

        # Clean flat matte jersey marker (no outer neon glow)
        pitch.scatter(
            px,
            py,
            s=node_size,
            color=BG_SURFACE,
            edgecolors=border_color,
            linewidth=2.3 if is_selected else 1.85,
            ax=ax,
            zorder=5,
        )

        ax.text(
            py,
            px,
            p.assigned_slot_label[:4],
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=TEXT_PRIMARY,
            zorder=6,
        )

        slot_id_u = str(p.assigned_slot_id).upper()
        x_offset, y_nudge = _slot_card_offsets(px, slot_id_u)

        short_name = _short_display_name(p.player_name, max_len=14)
        short_club = _short_club_name(p.club_name, max_len=12)
        tr_tag = " [TR]" if p.is_foreign_tr == 0 else ""

        card_text = (
            f"{short_name}{tr_tag}\n"
            f"{short_club} · {p.age_at_snapshot:.0f}y · P{p.perf_score_0_100:.0f}\n"
            f"€{cost_m:.1f}M | {_fmt_signed_m(dv_m)}"
        )

        ax.text(
            py + y_nudge,
            px + x_offset,
            card_text,
            ha="center",
            va="top",
            fontsize=7.25,
            fontweight="bold",
            color=TEXT_PRIMARY,
            linespacing=1.28,
            bbox=dict(
                boxstyle="round,pad=0.30,rounding_size=0.36",
                facecolor=BG_SURFACE,
                edgecolor=border_color,
                linewidth=1.45 if is_selected else 1.0,
                alpha=0.96,
            ),
            zorder=8 if is_selected else 7,
        )

    ax.text(
        97.8,
        -6.9,
        f"∑ΔV: {_fmt_signed_m(result.total_delta_v_eur / 1e6)}  ·  "
        f"Maliyet: €{result.total_cost_eur/1e6:.1f}M",
        ha="left",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color=ACCENT_EMERALD if result.total_delta_v_eur >= 0 else ACCENT_CORAL,
        zorder=10,
    )
    ax.text(
        2.2,
        -6.9,
        f"Ort. Yaş: {result.avg_age:.1f}  ·  Yabancı: {result.foreign_count} / TR: {result.turkish_domestic_count}",
        ha="right",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=TEXT_SECONDARY,
        zorder=10,
    )

    legend_txt = (
        f"Yeşil: Fırsat (ΔV > 0)   ·   Kırmızı: Şişkin (ΔV < 0)   ·   "
        f"Beyaz Çerçeve: İncelenen   |   Kart: {cost_label} | Net ΔV"
    )
    ax.text(
        50.0,
        -9.9,
        legend_txt,
        ha="center",
        va="center",
        fontsize=6.8,
        color=TEXT_MUTED,
        zorder=10,
    )

    fig.tight_layout(pad=0.2)
    return fig


def render_custom_builder_pitch(
    blueprint: FormationBlueprint,
    slot_evaluations: dict[str, dict[str, Any]],
    overall_score: float | None = None,
    grade: str = "—",
    selected_slot_id: str | None = None,
) -> Figure:
    """Render user-built custom XI on matte architectural mplsoccer pitch with clean '+' slots."""
    pitch = VerticalPitch(
        pitch_type="opta",
        pitch_color=PITCH_TURF_DARK,
        line_color=PITCH_LINE,
        stripe=True,
        stripe_color=PITCH_TURF_LIGHT,
        linewidth=1.1,
        line_alpha=0.38,
        goal_type="box",
        pad_top=7.8,
        pad_bottom=12.4,
        pad_left=5.4,
        pad_right=5.4,
    )

    fig, ax = pitch.draw(figsize=(7.9, 10.9))
    fig.set_dpi(170)
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(BG_DARK)
    ax.add_patch(Rectangle((0.0, 0.0), 100.0, 100.0, facecolor=PITCH_TURF_DARK, edgecolor="none", zorder=0.2))

    filled_cnt = len(slot_evaluations)
    pill_str = (
        f"Skor {overall_score:.1f}/100 ({grade})"
        if (overall_score is not None and filled_cnt > 0)
        else f"{filled_cnt}/11 Mevki"
    )
    _draw_pitch_chrome(ax, f"Kadro Taslağı · {blueprint.name} ({filled_cnt}/11)", subtitle_right=pill_str)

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
        x_offset, y_nudge = _slot_card_offsets(px, slot_id_u)

        if ev is None:
            pitch.scatter(
                px,
                py,
                s=380,
                color=BG_SURFACE,
                alpha=0.92,
                edgecolors="#52525B",
                linewidth=1.4,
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
                color=TEXT_PRIMARY,
                zorder=6,
            )
            ax.text(
                py + y_nudge,
                px + x_offset,
                f"+ {slot.label}",
                ha="center",
                va="top",
                fontsize=7.3,
                fontweight="bold",
                color=TEXT_SECONDARY,
                bbox=dict(
                    boxstyle="round,pad=0.28,rounding_size=0.35",
                    facecolor=BG_SURFACE,
                    edgecolor="#3F3F46",
                    linewidth=0.95,
                    linestyle="--",
                    alpha=0.92,
                ),
                zorder=7,
            )
            continue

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
        border_color = TEXT_PRIMARY if is_selected else accent
        node_size = 420 if is_selected else 350

        pitch.scatter(
            px,
            py,
            s=node_size,
            color=BG_SURFACE,
            edgecolors=border_color,
            linewidth=2.3 if is_selected else 1.85,
            ax=ax,
            zorder=5,
        )
        ax.text(
            py,
            px,
            slot.label[:4],
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=TEXT_PRIMARY,
            zorder=6,
        )

        short_name = _short_display_name(str(ev["player_name"]), max_len=14)
        short_club = _short_club_name(str(ev["club_name"]), max_len=12)
        oop_tag = " [MD]" if int(ev.get("compat_score", 3)) == 0 else ""
        tr_tag = " [TR]" if int(ev.get("is_foreign_tr", 1)) == 0 else ""

        card_text = (
            f"{short_name}{tr_tag}{oop_tag}\n"
            f"{short_club} · {float(ev['age']):.0f}y · P{float(ev['perf_score']):.0f}\n"
            f"€{mv_m:.1f}M | {_fmt_signed_m(dv_m)}"
        )
        ax.text(
            py + y_nudge,
            px + x_offset,
            card_text,
            ha="center",
            va="top",
            fontsize=7.25,
            fontweight="bold",
            color=TEXT_PRIMARY,
            linespacing=1.28,
            bbox=dict(
                boxstyle="round,pad=0.30,rounding_size=0.36",
                facecolor=BG_SURFACE,
                edgecolor=border_color,
                linewidth=1.45 if is_selected else 1.05,
                alpha=0.96,
            ),
            zorder=8 if is_selected else 7,
        )

    ax.text(
        97.8,
        -6.9,
        f"∑ΔV: {_fmt_signed_m(total_dv_eur / 1e6)}",
        ha="left",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color=ACCENT_EMERALD if total_dv_eur >= 0 else ACCENT_CORAL,
        zorder=10,
    )
    ax.text(
        2.2,
        -6.9,
        f"Fırsat: {n_green}  ·  Adil: {n_amber}  ·  Şişkin: {n_red}",
        ha="right",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=ACCENT_CORAL if n_red >= 4 else TEXT_SECONDARY,
        zorder=10,
    )

    legend_txt = (
        "Yeşil: Fırsat   ·   Sarı: Adil Değer   ·   Kırmızı: Şişkin   ·   "
        "+ Boş Mevki   |   [MD] Mevki Dışı"
    )
    ax.text(
        50.0,
        -9.9,
        legend_txt,
        ha="center",
        va="center",
        fontsize=6.8,
        color=TEXT_MUTED,
        zorder=10,
    )

    fig.tight_layout(pad=0.2)
    return fig
