"""Editorial warm nocturnal-turf mplsoccer tactical pitch renderer (zero-clipping geometry)."""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")

matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["IBM Plex Sans", "Segoe UI", "Liberation Sans", "DejaVu Sans"]

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle
from mplsoccer import VerticalPitch

from app.data_loader import humanize_club_name
from app.styles import (
    ACCENT_CORAL,
    ACCENT_EMERALD,
    ACCENT_GOLD,
    BG_DARK,
    BG_SURFACE,
    BG_SURFACE_ALT,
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

_UI_REV = "2026-12-27-human2"


def _short_display_name(full_name: str, max_len: int = 14) -> str:
    """Format player surname cleanly so mobile-legible pitch cards never collide."""
    parts = str(full_name).strip().split()
    if len(parts) <= 1 or len(full_name) <= max_len:
        return full_name[:max_len]
    short = f"{parts[0][0]}. {' '.join(parts[1:])}"
    if len(short) <= max_len:
        return short
    return f"{parts[0][0]}. {parts[-1]}"[:max_len]


def _fmt_signed_m(val_m: float) -> str:
    """Format signed €M cleanly with sign before currency symbol (+€4.2M / -€4.2M)."""
    return f"+€{val_m:.1f}M" if val_m >= 0 else f"-€{abs(val_m):.1f}M"


def _short_club_name(club_name: str, max_len: int = 12) -> str:
    return humanize_club_name(club_name, short=True, max_len=max_len)


def _draw_pitch_chrome(ax: Any, title_str: str, subtitle_right: str | None = None) -> None:
    """Draw editorial header and footer panels cleanly INSIDE the VerticalPitch ylim (-12.95..108.42)."""
    # Header box: y = 102.2 .. 107.0 (1.42 units top breathing room, 1.0 above top goal box)
    header_box = FancyBboxPatch(
        (1.0, 102.2),
        98.0,
        4.8,
        boxstyle="round,pad=0.25,rounding_size=0.7",
        facecolor=BG_SURFACE,
        edgecolor=BORDER_SUBTLE,
        linewidth=1.0,
        zorder=9,
    )
    ax.add_patch(header_box)
    # Brushed brass editorial accent line along top-left edge of header
    ax.plot([2.2, 97.8], [102.2, 102.2], color=ACCENT_GOLD, linewidth=1.2, alpha=0.55, zorder=9.5)

    if subtitle_right:
        ax.text(
            97.2,
            104.65,
            title_str,
            ha="left",
            va="center",
            fontsize=10.6,
            fontweight="bold",
            color=TEXT_PRIMARY,
            zorder=10,
        )
        ax.text(
            2.8,
            104.65,
            subtitle_right,
            ha="right",
            va="center",
            fontsize=8.9,
            fontweight="bold",
            color=ACCENT_GOLD,
            zorder=10,
        )
    else:
        ax.text(
            50.0,
            104.65,
            title_str,
            ha="center",
            va="center",
            fontsize=10.6,
            fontweight="bold",
            color=TEXT_PRIMARY,
            zorder=10,
        )

    # Footer box: y = -12.0 .. -4.2 (0.95 units below bottom border, clear of GK card above)
    footer_box = FancyBboxPatch(
        (0.8, -12.0),
        98.4,
        7.8,
        boxstyle="round,pad=0.22,rounding_size=0.7",
        facecolor=BG_SURFACE,
        edgecolor=BORDER_SUBTLE,
        linewidth=1.0,
        zorder=9,
    )
    ax.add_patch(footer_box)
    # Subtle divider separating summary metrics row from legend row inside footer
    ax.plot([2.8, 97.2], [-8.3, -8.3], color=BORDER_SUBTLE, linewidth=0.85, alpha=0.9, zorder=9.5)


def _slot_card_offsets(px: float, slot_id_u: str) -> tuple[float, float]:
    """Return anti-overlap (x_offset, y_nudge) in Opta coords (+py moves left, -py moves right)."""
    if px <= 14.0:
        x_offset = -3.0
    elif slot_id_u in ("LB", "RB", "LWB", "RWB"):
        x_offset = -3.0
    elif slot_id_u in ("LCB", "RCB"):
        x_offset = -4.9
    elif slot_id_u == "CCB":
        x_offset = -5.8
    else:
        x_offset = -4.0

    y_nudge = 0.0
    if slot_id_u in ("LB", "LWB"):
        y_nudge = 5.0
    elif slot_id_u in ("RB", "RWB"):
        y_nudge = -5.0
    elif slot_id_u == "LCB":
        y_nudge = 1.9
    elif slot_id_u == "RCB":
        y_nudge = -1.9
    elif slot_id_u in ("LDM", "LCM", "LST"):
        y_nudge = 2.0
    elif slot_id_u in ("RDM", "RCM", "RST"):
        y_nudge = -2.0
    return x_offset, y_nudge


def render_tactical_pitch(
    result: SquadOptimizationResult,
    selected_player_id: int | None = None,
    cost_label: str = "Maliyet",
) -> Figure:
    """Render optimal starting XI on a warm nocturnal editorial mplsoccer VerticalPitch."""
    pitch = VerticalPitch(
        pitch_type="opta",
        pitch_color=PITCH_TURF_DARK,
        line_color=PITCH_LINE,
        stripe=True,
        stripe_color=PITCH_TURF_LIGHT,
        linewidth=1.1,
        line_alpha=0.32,
        goal_type="box",
        pad_top=13.0,
        pad_bottom=20.0,
        pad_left=5.4,
        pad_right=5.4,
    )

    fig, ax = pitch.draw(figsize=(7.9, 11.4))
    fig.set_dpi(170)
    fig.patch.set_facecolor(BG_DARK)
    ax.set_facecolor(BG_DARK)
    ax.add_patch(Rectangle((0.0, 0.0), 100.0, 100.0, facecolor=PITCH_TURF_DARK, edgecolor="none", zorder=0.2))

    starters: list[SelectedPlayerSlot] = [
        p for p in result.selected_players if p.is_starter and p.pitch_x is not None and p.pitch_y is not None
    ]

    title_str = f"Optimum İlk 11 · {result.formation}"
    pill_str = f"Ort. Performans {result.avg_perf_score:.1f}"
    if result.squad_size_target == 25:
        title_str = "25 Kişilik Kadro · İlk 11 (4-2-3-1)"
    _draw_pitch_chrome(ax, title_str, subtitle_right=pill_str)

    for p in starters:
        px = float(p.pitch_x)
        py = float(p.pitch_y)
        is_selected = selected_player_id is not None and p.player_id == selected_player_id
        dv_m = p.delta_v_eur / 1_000_000.0
        cost_m = p.total_cost_eur / 1_000_000.0

        # Always preserve semantic anomaly accent color even when selected!
        accent = ACCENT_EMERALD if dv_m >= 0 else ACCENT_CORAL
        node_size = 410 if is_selected else 350

        if is_selected:
            # Outer brushed-brass selection halo keeps red/green valuation signal intact
            pitch.scatter(
                px,
                py,
                s=610,
                color="none",
                edgecolors=ACCENT_GOLD,
                linewidth=2.2,
                ax=ax,
                zorder=4.8,
            )

        pitch.scatter(
            px,
            py,
            s=node_size,
            color=BG_SURFACE_ALT if is_selected else BG_SURFACE,
            edgecolors=accent,
            linewidth=2.25 if is_selected else 1.85,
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
        tr_tag = " · TR" if p.is_foreign_tr == 0 else ""

        card_text = (
            f"{short_name}{tr_tag}\n"
            f"{short_club} · {p.age_at_snapshot:.0f} yaş · Perf {p.perf_score_0_100:.0f}\n"
            f"€{cost_m:.1f}M · {_fmt_signed_m(dv_m)}"
        )

        ax.text(
            py + y_nudge,
            px + x_offset,
            card_text,
            ha="center",
            va="top",
            fontsize=7.45,
            fontweight="bold",
            color=TEXT_PRIMARY,
            linespacing=1.30,
            bbox=dict(
                boxstyle="round,pad=0.31,rounding_size=0.38",
                facecolor=BG_SURFACE_ALT if is_selected else BG_SURFACE,
                edgecolor=accent,
                linewidth=1.75 if is_selected else 1.05,
                alpha=0.97,
            ),
            zorder=8 if is_selected else 7,
        )

    ax.text(
        97.4,
        -6.25,
        f"Net Değer Fırsatı: {_fmt_signed_m(result.total_delta_v_eur / 1e6)}  ·  "
        f"Maliyet: €{result.total_cost_eur/1e6:.1f}M",
        ha="left",
        va="center",
        fontsize=8.1,
        fontweight="bold",
        color=ACCENT_EMERALD if result.total_delta_v_eur >= 0 else ACCENT_CORAL,
        zorder=10,
    )
    ax.text(
        2.6,
        -6.25,
        f"Ort. Yaş: {result.avg_age:.1f}  ·  {result.foreign_count} Yabancı / {result.turkish_domestic_count} Yerli",
        ha="right",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color=TEXT_SECONDARY,
        zorder=10,
    )

    legend_txt = (
        f"Yeşil: Değer Fırsatı  ·  Kırmızı: Şişkin  ·  Altın Halka: İncelenen   |   "
        f"Kart: {cost_label} · Değer Farkı"
    )
    ax.text(
        50.0,
        -10.15,
        legend_txt,
        ha="center",
        va="center",
        fontsize=7.35,
        color=TEXT_MUTED,
        zorder=10,
    )

    fig.tight_layout(pad=0.18)
    return fig


def render_custom_builder_pitch(
    blueprint: FormationBlueprint,
    slot_evaluations: dict[str, dict[str, Any]],
    overall_score: float | None = None,
    grade: str = "—",
    selected_slot_id: str | None = None,
) -> Figure:
    """Render user-built custom XI on warm nocturnal editorial pitch with clean '+' slots."""
    pitch = VerticalPitch(
        pitch_type="opta",
        pitch_color=PITCH_TURF_DARK,
        line_color=PITCH_LINE,
        stripe=True,
        stripe_color=PITCH_TURF_LIGHT,
        linewidth=1.1,
        line_alpha=0.32,
        goal_type="box",
        pad_top=13.0,
        pad_bottom=20.0,
        pad_left=5.4,
        pad_right=5.4,
    )

    fig, ax = pitch.draw(figsize=(7.9, 11.4))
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
                edgecolors=TEXT_MUTED,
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
                color=ACCENT_GOLD,
                zorder=6,
            )
            ax.text(
                py + y_nudge,
                px + x_offset,
                f"+ {slot.label}",
                ha="center",
                va="top",
                fontsize=7.6,
                fontweight="bold",
                color=TEXT_SECONDARY,
                bbox=dict(
                    boxstyle="round,pad=0.30,rounding_size=0.36",
                    facecolor=BG_SURFACE,
                    edgecolor=BORDER_SUBTLE,
                    linewidth=1.0,
                    linestyle="--",
                    alpha=0.94,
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
        node_size = 410 if is_selected else 350

        if is_selected:
            pitch.scatter(
                px,
                py,
                s=610,
                color="none",
                edgecolors=ACCENT_GOLD,
                linewidth=2.2,
                ax=ax,
                zorder=4.8,
            )

        pitch.scatter(
            px,
            py,
            s=node_size,
            color=BG_SURFACE_ALT if is_selected else BG_SURFACE,
            edgecolors=accent,
            linewidth=2.25 if is_selected else 1.85,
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
        oop_tag = " · Dışı" if int(ev.get("compat_score", 3)) == 0 else ""
        tr_tag = " · TR" if int(ev.get("is_foreign_tr", 1)) == 0 else ""

        card_text = (
            f"{short_name}{tr_tag}{oop_tag}\n"
            f"{short_club} · {float(ev['age']):.0f} yaş · Perf {float(ev['perf_score']):.0f}\n"
            f"€{mv_m:.1f}M · {_fmt_signed_m(dv_m)}"
        )
        ax.text(
            py + y_nudge,
            px + x_offset,
            card_text,
            ha="center",
            va="top",
            fontsize=7.45,
            fontweight="bold",
            color=TEXT_PRIMARY,
            linespacing=1.30,
            bbox=dict(
                boxstyle="round,pad=0.31,rounding_size=0.38",
                facecolor=BG_SURFACE_ALT if is_selected else BG_SURFACE,
                edgecolor=accent,
                linewidth=1.75 if is_selected else 1.05,
                alpha=0.97,
            ),
            zorder=8 if is_selected else 7,
        )

    ax.text(
        97.4,
        -6.25,
        f"Toplam Değer Farkı: {_fmt_signed_m(total_dv_eur / 1e6)}",
        ha="left",
        va="center",
        fontsize=8.1,
        fontweight="bold",
        color=ACCENT_EMERALD if total_dv_eur >= 0 else ACCENT_CORAL,
        zorder=10,
    )
    ax.text(
        2.6,
        -6.25,
        f"Fırsat: {n_green}  ·  Adil: {n_amber}  ·  Şişkin: {n_red}",
        ha="right",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color=ACCENT_CORAL if n_red >= 4 else TEXT_SECONDARY,
        zorder=10,
    )

    legend_txt = (
        "Yeşil: Fırsat  ·  Altın: Adil Değer  ·  Kırmızı: Şişkin  ·  "
        "+ Boş Mevki  ·  Altın Halka: İncelenen"
    )
    ax.text(
        50.0,
        -10.15,
        legend_txt,
        ha="center",
        va="center",
        fontsize=7.35,
        color=TEXT_MUTED,
        zorder=10,
    )

    fig.tight_layout(pad=0.18)
    return fig
