"""Tab 2: İnteraktif Kadro Kurucu — Editorial Scoreboard, Mobile-Ergonomic Slot Selector & AI Duel."""

from __future__ import annotations

import hashlib
import html
import math
from typing import Any

from app.pitch_viz import render_custom_builder_pitch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from app.charts import (
    PLOTLY_CONFIG,
    build_custom_squad_score_chart,
    build_local_shap_chart,
    build_player_radar_chart,
)
from app.data_loader import (
    LEAGUE_LABELS_TR,
    POS_LABELS_TR,
    build_player_shap_commentary,
    compute_player_radar_profile,
    extract_player_local_shap,
    humanize_club_name,
    humanize_league_name,
    humanize_sub_position_tr,
    load_optimizer,
)
from app.styles import (
    ACCENT_CORAL,
    ACCENT_EMERALD,
    ACCENT_GOLD,
    BORDER_SUBTLE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    fmt_eur_m,
    fmt_pct_tr,
    render_chart_guide,
    render_editorial_lead,
    render_kpi_cards,
    render_mobile_scroll_hint,
    render_player_dossier_header,
    render_section_header,
)
from src.optimization.engine import SquadOptimizer
from src.optimization.schemas import SquadOptimizationRequest, SquadOptimizationResult
from src.optimization.tactical import (
    FormationBlueprint,
    TacticalSlot,
    get_formation_blueprint,
    player_role_compatibility_score,
)

_UI_REV = "2026-12-27-human2"

BUILDER_FORMATIONS: tuple[str, ...] = ("4-2-3-1", "4-3-3", "3-5-2", "4-4-2", "3-4-3")

# Balanced tactical rows (4-slot rows auto-split into two clean 2-button rows so desktop & mobile never cramp)
FORMATION_ROWS: dict[str, list[list[str]]] = {
    "4-2-3-1": [["ST"], ["LW", "AM", "RW"], ["LDM", "RDM"], ["LB", "LCB", "RCB", "RB"], ["GK"]],
    "4-3-3": [["LW", "ST", "RW"], ["LCM", "DM", "RCM"], ["LB", "LCB", "RCB", "RB"], ["GK"]],
    "3-5-2": [["LST", "RST"], ["LWB", "RWB"], ["LCM", "DM", "RCM"], ["LCB", "CCB", "RCB"], ["GK"]],
    "4-4-2": [["LST", "RST"], ["LM", "LCM", "RCM", "RM"], ["LB", "LCB", "RCB", "RB"], ["GK"]],
    "3-4-3": [["LW", "ST", "RW"], ["LWB", "LCM", "RCM", "RWB"], ["LCB", "CCB", "RCB"], ["GK"]],
}

FORMATION_ZONE_LABELS: dict[str, list[str]] = {
    "4-2-3-1": ["Hücum", "Hücum Orta Saha", "Ön Libero", "Savunma", "Kaleci"],
    "4-3-3": ["Hücum", "Orta Saha", "Savunma", "Kaleci"],
    "3-5-2": ["Hücum", "Kanat Bekler", "Merkez Orta Saha", "Savunma", "Kaleci"],
    "4-4-2": ["Hücum", "Orta Saha", "Savunma", "Kaleci"],
    "3-4-3": ["Hücum", "Orta Saha", "Savunma", "Kaleci"],
}

_COMPAT_SCORE_MAP: dict[int, tuple[float, str]] = {
    3: (100.0, "Tam Uyum"),
    2: (88.0, "Yüksek Uyum"),
    1: (72.0, "Alternatif Mevki"),
    0: (15.0, "Mevki Dışı"),
}


def _short_btn_name(full_name: str, max_len: int = 13) -> str:
    parts = str(full_name).strip().split()
    if not parts:
        return "Oyuncu"
    if len(full_name) <= max_len:
        return full_name
    surname = parts[-1]
    if len(surname) <= max_len:
        return surname
    return surname[: max_len - 1] + "."


def _anomaly_visual_meta(anomaly_class: str, fark_log: float) -> tuple[str, str, str, str, str]:
    """Return (canonical_class, text_tag, short_tr_label, dot_cls, hex_color) with zero emojis."""
    cls = str(anomaly_class or "").strip()
    if cls == "Undervalued" or (not cls and fark_log >= 0.14):
        return "Undervalued", "Fırsat ·", "Değer Fırsatı", "dot-pos", ACCENT_EMERALD
    if cls == "Overvalued" or (not cls and fark_log <= -0.13):
        return "Overvalued", "Şişkin ·", "Şişkin Değerli", "dot-neg", ACCENT_CORAL
    return "Fairly Valued", "Adil ·", "Adil Değer", "dot-warn", ACCENT_GOLD


def _grade_from_score(score: float, filled_count: int) -> tuple[str, str, str]:
    """Map Overall Squad Score (0-100) to letter grade, editorial Turkish verdict, and accent hex."""
    if filled_count == 0:
        return "—", "Başlamak için bir mevkiye dokunun veya hazır 11 yükleyin", TEXT_MUTED
    if score >= 86.0:
        return "S", "Üst düzey verimli ve sürdürülebilir kadro", ACCENT_EMERALD
    if score >= 80.0:
        return "A+", "Yüksek saha kalitesi ve güçlü değerleme dengesi", ACCENT_EMERALD
    if score >= 74.0:
        return "A", "Sağlıklı maliyet yapısı ve dengeli kadro", ACCENT_EMERALD
    if score >= 67.0:
        return "B+", "Rekabetçi ve dengeli kadro", TEXT_PRIMARY
    if score >= 60.0:
        return "B", "Orta seviye — değerleme veya mevki iyileştirmesine açık", ACCENT_GOLD
    if score >= 52.0:
        return "C", "Aşırı fiyatlanma veya mevki uyumu riski mevcut", ACCENT_GOLD
    return "D", "Yüksek değerleme riski ve maliyet dengesizliği", ACCENT_CORAL


def evaluate_custom_squad(
    formation: str,
    slot_assignments: dict[str, int],
    pool_df: pd.DataFrame,
) -> dict[str, Any]:
    """Score a user-built custom XI (0-11 players) transparently on 5 scientific pillars."""
    bp: FormationBlueprint = get_formation_blueprint(formation)
    slot_by_id: dict[str, TacticalSlot] = {s.slot_id: s for s in bp.slots}

    valid_pids = {int(pid) for sid, pid in slot_assignments.items() if sid in slot_by_id and pid is not None}
    sub_df = pool_df[pool_df["player_id"].isin(valid_pids)] if valid_pids else pool_df.iloc[0:0]
    row_by_pid = {int(r["player_id"]): r for _, r in sub_df.iterrows()}

    slot_evals: dict[str, dict[str, Any]] = {}
    flagged_players: list[dict[str, Any]] = []

    for slot in bp.slots:
        pid = slot_assignments.get(slot.slot_id)
        if pid is None or int(pid) not in row_by_pid:
            continue
        row = row_by_pid[int(pid)]

        allowed_pg = (
            frozenset({slot.position_group, slot.secondary_position_group})
            if slot.secondary_position_group
            else frozenset({slot.position_group})
        )
        compat = player_role_compatibility_score(
            position_group=str(row.get("position_group", "")),
            sub_position=str(row.get("sub_position", "")),
            canonical_sub_pos=str(row.get("canonical_sub_pos", "")),
            fc25_position=row.get("fc25_position"),
            alternative_positions=row.get("alternative_positions"),
            target_pos_group=slot.position_group,
            preferred_tm_subs=slot.preferred_tm_sub_positions,
            preferred_fc25=slot.preferred_fc25_positions,
            allowed_pos_groups=allowed_pg,
        )
        compat_pts, compat_lbl = _COMPAT_SCORE_MAP[compat]

        mv = float(row.get("market_value_eur", 0.0))
        wage = float(row.get("annual_wage_eur", 0.0)) if pd.notna(row.get("annual_wage_eur")) else 0.0
        fv = float(row.get("fair_value_eur", mv))
        dv = float(row.get("delta_v_eur", fv - mv))
        fark_log = float(row.get("fark_log", 0.0))
        z_score = float(row.get("anomaly_z_score", 0.0)) if pd.notna(row.get("anomaly_z_score")) else 0.0
        perf = float(row.get("perf_score_0_100", 50.0)) if pd.notna(row.get("perf_score_0_100")) else 50.0
        age = float(row.get("age_at_snapshot", 25.0)) if pd.notna(row.get("age_at_snapshot")) else 25.0
        ovr = float(row["ovr"]) if ("ovr" in row.index and pd.notna(row["ovr"])) else None
        is_for = int(row.get("is_foreign_tr", 1)) if pd.notna(row.get("is_foreign_tr")) else 1
        is_u23 = int(row.get("is_u23", 1 if age <= 23.0 else 0)) if pd.notna(row.get("is_u23")) else int(age <= 23.0)

        anom_cls, status_tag, anom_tr, dot_cls, hex_col = _anomaly_visual_meta(str(row.get("anomaly_class", "")), fark_log)

        risk_reasons: list[str] = []
        if anom_cls == "Overvalued":
            pct_over = ((mv - fv) / max(fv, 1.0)) * 100.0
            risk_reasons.append(
                f"Şişkin değerleme: piyasa etiketi adil değerin {fmt_eur_m(abs(dv))} (%{pct_over:.0f}) üzerinde"
            )
        if compat == 0:
            nat_pos = humanize_sub_position_tr(str(row.get("canonical_sub_pos", row.get("position_group", ""))))
            tgt_pos = humanize_sub_position_tr(slot.label)
            risk_reasons.append(f"Mevki dışı görev: {nat_pos} → {tgt_pos}")
        if age >= 31.0 and dv < 0:
            risk_reasons.append(f"Satış değeri riski: {age:.1f} yaş ve pahalı fiyat etiketi")

        ev = {
            "slot_id": slot.slot_id,
            "slot_label": slot.label,
            "player_id": int(pid),
            "player_name": str(row.get("player_name", "Bilinmiyor")),
            "club_name": str(row.get("club_name", "Bilinmiyor")),
            "league_id": str(row.get("league_id", "")),
            "position_group": str(row.get("position_group", "")),
            "canonical_sub_pos": str(row.get("canonical_sub_pos", "")),
            "age": age,
            "ovr": ovr,
            "perf_score": perf,
            "market_value_eur": mv,
            "annual_wage_eur": wage,
            "total_cost_eur": mv + wage,
            "fair_value_eur": fv,
            "delta_v_eur": dv,
            "fark_log": fark_log,
            "anomaly_z_score": z_score,
            "anomaly_class": anom_cls,
            "anomaly_label_tr": anom_tr,
            "status_tag": status_tag,
            "status_dot": dot_cls,
            "status_color": hex_col,
            "compat_score": compat,
            "compat_points": compat_pts,
            "compat_label_tr": compat_lbl,
            "is_foreign_tr": is_for,
            "is_u23": is_u23,
            "risk_reasons": risk_reasons,
        }
        slot_evals[slot.slot_id] = ev
        if risk_reasons:
            flagged_players.append(ev)

    filled_cnt = len(slot_evals)
    if filled_cnt == 0:
        grade, verdict, g_color = _grade_from_score(0.0, 0)
        return {
            "formation": formation,
            "filled_count": 0,
            "target_count": bp.squad_size,
            "is_complete": False,
            "overall_score": 0.0,
            "quality_score": 0.0,
            "grade": grade,
            "verdict_tr": verdict,
            "grade_color": g_color,
            "pillars": [],
            "slot_evaluations": {},
            "flagged_players": [],
            "counts": {"undervalued": 0, "fair": 0, "overvalued": 0, "out_of_position": 0},
            "totals": {
                "market_value_eur": 0.0,
                "annual_wage_eur": 0.0,
                "total_cost_eur": 0.0,
                "fair_value_eur": 0.0,
                "delta_v_eur": 0.0,
                "avg_perf": 0.0,
                "avg_age": 0.0,
                "avg_fark_log": 0.0,
                "avg_ovr": 0.0,
                "foreign_count": 0,
                "turkish_count": 0,
                "u23_count": 0,
            },
        }

    evs = list(slot_evals.values())
    n_under = sum(1 for e in evs if e["anomaly_class"] == "Undervalued")
    n_fair = sum(1 for e in evs if e["anomaly_class"] == "Fairly Valued")
    n_over = sum(1 for e in evs if e["anomaly_class"] == "Overvalued")
    n_severe_over = sum(1 for e in evs if e["anomaly_z_score"] <= -1.25)
    n_oop = sum(1 for e in evs if e["compat_score"] == 0)

    total_mv = sum(e["market_value_eur"] for e in evs)
    total_wage = sum(e["annual_wage_eur"] for e in evs)
    total_cost = sum(e["total_cost_eur"] for e in evs)
    total_fv = sum(e["fair_value_eur"] for e in evs)
    total_dv = sum(e["delta_v_eur"] for e in evs)
    avg_perf = float(np.mean([e["perf_score"] for e in evs]))
    avg_age = float(np.mean([e["age"] for e in evs]))
    avg_fark = float(np.mean([e["fark_log"] for e in evs]))
    ovrs = [e["ovr"] for e in evs if e["ovr"] is not None]
    avg_ovr = float(np.mean(ovrs)) if ovrs else 0.0
    foreign_cnt = sum(e["is_foreign_tr"] for e in evs)
    tr_cnt = filled_cnt - foreign_cnt
    u23_cnt = sum(e["is_u23"] for e in evs)

    perf_pillar = float(np.clip(avg_perf, 0.0, 100.0))
    fark_component = float(np.clip(58.0 + 55.0 * avg_fark, 0.0, 100.0))
    mix_component = (n_under * 100.0 + n_fair * 64.0 + n_over * 16.0) / filled_cnt
    severe_pen = min(20.0, n_severe_over * 4.5)
    financial_pillar = float(np.clip(0.50 * fark_component + 0.50 * mix_component - severe_pen, 0.0, 100.0))
    tactical_pillar = float(np.clip(np.mean([e["compat_points"] for e in evs]), 0.0, 100.0))

    if 23.0 <= avg_age <= 26.5:
        age_base = 94.0
    elif avg_age < 23.0:
        age_base = max(62.0, 94.0 - (23.0 - avg_age) * 6.0)
    else:
        age_base = max(22.0, 94.0 - (avg_age - 26.5) * 11.0)
    u23_bonus = min(6.0, (u23_cnt / filled_cnt) * 20.0)
    age_pillar = float(np.clip(age_base + u23_bonus, 0.0, 100.0))

    val_ratio = total_fv / max(total_mv, 1.0)
    ratio_score = float(np.clip(50.0 + (val_ratio - 1.0) * 65.0, 15.0, 100.0))
    foreign_share = foreign_cnt / filled_cnt
    tff_score = 100.0 if foreign_share <= (9.0 / 11.0 + 1e-6) else max(45.0, 100.0 - (foreign_share - 9.0 / 11.0) * 220.0)
    balance_pillar = float(np.clip(0.60 * ratio_score + 0.40 * tff_score, 0.0, 100.0))

    pillars = [
        {"key": "perf", "label_tr": "Saha İçi Performans", "weight": 0.35, "score": round(perf_pillar, 1)},
        {"key": "financial", "label_tr": "Finansal Sağlık (Değerleme)", "weight": 0.30, "score": round(financial_pillar, 1)},
        {"key": "tactical", "label_tr": "Taktik & Mevki Uyumu", "weight": 0.15, "score": round(tactical_pillar, 1)},
        {"key": "age", "label_tr": "Yaş & Satış Potansiyeli", "weight": 0.10, "score": round(age_pillar, 1)},
        {"key": "balance", "label_tr": "Maliyet Verimliliği & TFF", "weight": 0.10, "score": round(balance_pillar, 1)},
    ]

    quality_score = float(sum(p["weight"] * p["score"] for p in pillars))
    overall_score = round(quality_score, 1)
    grade, verdict, g_color = _grade_from_score(overall_score, filled_cnt)
    if filled_cnt < bp.squad_size:
        verdict = f"{verdict} ({filled_cnt}/{bp.squad_size} mevki dolu)"

    return {
        "formation": formation,
        "filled_count": filled_cnt,
        "target_count": bp.squad_size,
        "is_complete": filled_cnt == bp.squad_size,
        "overall_score": overall_score,
        "quality_score": round(quality_score, 1),
        "grade": grade,
        "verdict_tr": verdict,
        "grade_color": g_color,
        "pillars": pillars,
        "slot_evaluations": slot_evals,
        "flagged_players": flagged_players,
        "counts": {
            "undervalued": n_under,
            "fair": n_fair,
            "overvalued": n_over,
            "out_of_position": n_oop,
        },
        "totals": {
            "market_value_eur": total_mv,
            "annual_wage_eur": total_wage,
            "total_cost_eur": total_cost,
            "fair_value_eur": total_fv,
            "delta_v_eur": total_dv,
            "avg_perf": round(avg_perf, 1),
            "avg_age": round(avg_age, 2),
            "avg_fark_log": round(avg_fark, 3),
            "avg_ovr": round(avg_ovr, 1),
            "foreign_count": foreign_cnt,
            "turkish_count": tr_cnt,
            "u23_count": u23_cnt,
        },
    }


def _build_preset_squad(
    formation: str,
    pool_df: pd.DataFrame,
    league_filter: str | None = None,
    sort_col: str = "market_value_eur",
) -> dict[str, int]:
    """Deterministically populate all 11 slots for a showcase preset without duplicate players."""
    bp = get_formation_blueprint(formation)
    sub = pool_df[pool_df["league_id"] == league_filter] if league_filter else pool_df
    sub = sub.sort_values(sort_col, ascending=False)
    used_pids: set[int] = set()
    assigned: dict[str, int] = {}

    for slot in bp.slots:
        allowed_pg = (
            frozenset({slot.position_group, slot.secondary_position_group})
            if slot.secondary_position_group
            else frozenset({slot.position_group})
        )
        best_pid: int | None = None
        best_tier = -1
        for r in sub.itertuples(index=False):
            pid = int(r.player_id)
            if pid in used_pids:
                continue
            tier = player_role_compatibility_score(
                position_group=str(r.position_group),
                sub_position=str(getattr(r, "sub_position", "")),
                canonical_sub_pos=str(getattr(r, "canonical_sub_pos", "")),
                fc25_position=getattr(r, "fc25_position", None),
                alternative_positions=getattr(r, "alternative_positions", None),
                target_pos_group=slot.position_group,
                preferred_tm_subs=slot.preferred_tm_sub_positions,
                preferred_fc25=slot.preferred_fc25_positions,
                allowed_pos_groups=allowed_pg,
            )
            if tier == 3:
                best_pid = pid
                break
            if tier > best_tier and tier > 0:
                best_tier = tier
                best_pid = pid
        if best_pid is not None:
            assigned[slot.slot_id] = best_pid
            used_pids.add(best_pid)
    return assigned


def _build_scouting_diagnosis(eval_rep: dict[str, Any]) -> str:
    """Build a crisp 2-sentence Turkish scouting diagnosis from the custom squad's live pillars & players."""
    pillars = eval_rep.get("pillars", [])
    evs = list(eval_rep.get("slot_evaluations", {}).values())
    counts = eval_rep["counts"]
    if not pillars or not evs:
        return ""

    best_p = max(pillars, key=lambda p: p["score"])
    worst_p = min(pillars, key=lambda p: p["score"])

    s1 = (
        f"Kadronuzun en güçlü yönü <strong>{html.escape(best_p['label_tr'])}</strong> ({best_p['score']:.1f}/100) iken, "
        f"puanı en çok aşağı çeken alan <strong>{html.escape(worst_p['label_tr'])}</strong> ({worst_p['score']:.1f}/100)."
    )

    over_players = sorted([e for e in evs if e["anomaly_class"] == "Overvalued"], key=lambda x: x["delta_v_eur"])
    under_players = sorted([e for e in evs if e["anomaly_class"] == "Undervalued"], key=lambda x: x["delta_v_eur"], reverse=True)

    if over_players:
        top_o = over_players[0]
        s2 = (
            f" Özellikle <strong>{html.escape(top_o['player_name'])}</strong> "
            f"({html.escape(humanize_club_name(top_o['club_name']))}, {fmt_eur_m(top_o['delta_v_eur'], True, 1)}) "
            f"gibi {counts['overvalued']} şişkin değerli oyuncu bütçeye ekstra prim yüklüyor"
        )
        if counts["out_of_position"] > 0:
            s2 += f"; ayrıca {counts['out_of_position']} oyuncunun doğal mevkisi dışında kalması taktik uyumu düşürüyor."
        else:
            s2 += " — bu mevkilerde fırsat oyuncularına yönelerek skoru hızla yükseltebilirsiniz."
    elif under_players:
        top_u = under_players[0]
        s2 = (
            f" <strong>{html.escape(top_u['player_name'])}</strong> "
            f"({html.escape(humanize_club_name(top_u['club_name']))}, {fmt_eur_m(top_u['delta_v_eur'], True, 1)}) "
            f"liderliğinde {counts['undervalued']} fırsat oyuncusuyla sağlıklı bir maliyet dengesi kurulmuş."
        )
    else:
        s2 = " Oyuncular büyük ölçüde adil piyasa bandında fiyatlanıyor; birkaç yüksek fırsatlı oyuncuyla değer avantajı artırılabilir."

    return s1 + s2


@st.dialog("Mevki İçin Oyuncu Seç", width="large")
def _open_slot_picker_dialog(
    slot: TacticalSlot,
    pool_df: pd.DataFrame,
    current_assignments: dict[str, int],
) -> None:
    """Modal searchable player picker with Turkish sub-position labels and concise candidate dossier."""
    current_pid = current_assignments.get(slot.slot_id)
    taken_other_pids = {
        int(pid) for sid, pid in current_assignments.items() if sid != slot.slot_id and pid is not None
    }

    pref_tr = ", ".join(sorted({humanize_sub_position_tr(p) for p in slot.preferred_tm_sub_positions}))
    slot_pos_tr = POS_LABELS_TR.get(slot.position_group, slot.position_group)
    st.markdown(
        f'<div class="meta-strip" style="margin-bottom:0.65rem;">'
        f'<span class="tag">{html.escape(humanize_sub_position_tr(slot.label))} ({html.escape(slot.label)}) · {html.escape(slot_pos_tr)}</span>'
        f'<span class="meta-note"><span class="meta-key">Önerilen roller:</span>'
        f'<span class="meta-val">{html.escape(pref_tr)}</span></span>'
        "</div>",
        unsafe_allow_html=True,
    )

    f1, f2, f3 = st.columns([1.05, 1.05, 1.1], vertical_alignment="bottom")
    with f1:
        league_opts = ["ALL"] + list(LEAGUE_LABELS_TR.keys())
        sel_league = st.selectbox(
            "Lig Filtresi",
            options=league_opts,
            format_func=lambda k: "Tümü (6 Lig)" if k == "ALL" else LEAGUE_LABELS_TR[k],
            key=f"dlg_league_{slot.slot_id}",
        )
    with f2:
        sort_by = st.selectbox(
            "Sıralama",
            options=["market_value_eur", "perf_score_0_100", "delta_v_eur", "player_name"],
            format_func=lambda k: {
                "market_value_eur": "Piyasa Değeri (Yüksekten Düşüğe)",
                "perf_score_0_100": "Saha Performansı (0–100)",
                "delta_v_eur": "En Yüksek Değer Fırsatı",
                "player_name": "İsme Göre (A–Z)",
            }[k],
            key=f"dlg_sort_{slot.slot_id}",
        )
    with f3:
        pos_only = st.checkbox(
            "Yalnızca bu mevkiye uygun",
            value=True,
            key=f"dlg_pos_only_{slot.slot_id}",
        )

    cand = pool_df[~pool_df["player_id"].isin(taken_other_pids)].copy()
    if sel_league != "ALL":
        cand = cand[cand["league_id"] == sel_league]

    allowed_pg = (
        frozenset({slot.position_group, slot.secondary_position_group})
        if slot.secondary_position_group
        else frozenset({slot.position_group})
    )
    compat_scores = [
        player_role_compatibility_score(
            position_group=str(r.position_group),
            sub_position=str(getattr(r, "sub_position", "")),
            canonical_sub_pos=str(getattr(r, "canonical_sub_pos", "")),
            fc25_position=getattr(r, "fc25_position", None),
            alternative_positions=getattr(r, "alternative_positions", None),
            target_pos_group=slot.position_group,
            preferred_tm_subs=slot.preferred_tm_sub_positions,
            preferred_fc25=slot.preferred_fc25_positions,
            allowed_pos_groups=allowed_pg,
        )
        for r in cand.itertuples(index=False)
    ]
    cand["_compat"] = compat_scores

    if pos_only:
        cand = cand[cand["_compat"] > 0]

    if cand.empty:
        st.warning("Seçilen filtrede uygun oyuncu bulunamadı. Mevki veya lig filtresini gevşetebilirsiniz.")
        return

    ascending = sort_by == "player_name"
    cand = cand.sort_values(by=sort_by, ascending=ascending).reset_index(drop=True)

    label_to_pid: dict[str, int] = {}
    labels_list: list[str] = []
    default_idx = 0

    for idx, r in enumerate(cand.itertuples(index=False)):
        pid = int(r.player_id)
        _, tag_txt, _, _, _ = _anomaly_visual_meta(str(getattr(r, "anomaly_class", "")), float(r.fark_log))
        club_tr = humanize_club_name(str(r.club_name))
        lg_tr = humanize_league_name(str(r.league_id), short=True)
        sub_tr = humanize_sub_position_tr(str(r.canonical_sub_pos))
        lbl = (
            f"{tag_txt} {r.player_name} — {club_tr} ({lg_tr} · {sub_tr}) · "
            f"Piyasa {fmt_eur_m(r.market_value_eur, False, 1)} · "
            f"Fırsat {fmt_eur_m(r.delta_v_eur, True, 1)} · Perf {float(r.perf_score_0_100):.0f}"
        )
        if lbl in label_to_pid:
            lbl = f"{lbl} (#{pid})"
        label_to_pid[lbl] = pid
        labels_list.append(lbl)
        if current_pid is not None and pid == int(current_pid):
            default_idx = idx

    opt_sig = hashlib.md5(f"{slot.slot_id}|{pos_only}|{sel_league}|{sort_by}|{len(labels_list)}".encode()).hexdigest()[:10]
    chosen_lbl = st.selectbox(
        f"Oyuncu ara ve seç ({len(labels_list):,} aday)".replace(",", "."),
        options=labels_list,
        index=default_idx,
        key=f"dlg_player_pick_{opt_sig}",
    )
    if chosen_lbl not in label_to_pid:
        chosen_lbl = labels_list[0]
    chosen_pid = label_to_pid[chosen_lbl]
    p_row = cand[cand["player_id"] == chosen_pid].iloc[0]

    p_cls, _, p_anom_tr, p_dot, _ = _anomaly_visual_meta(str(p_row.get("anomaly_class", "")), float(p_row["fark_log"]))
    p_compat = int(p_row["_compat"])
    _, compat_tr = _COMPAT_SCORE_MAP[p_compat]
    tag_cls = "tag-pos" if p_cls == "Undervalued" else ("tag-neg" if p_cls == "Overvalued" else "tag-warn")
    compat_cls = "tag-pos" if p_compat >= 2 else ("tag-warn" if p_compat == 1 else "tag-neg")

    with st.container(border=True):
        preview_html = (
            '<div class="dossier-top" style="margin-bottom:0.55rem;">'
            "<div>"
            f'<div class="dossier-name">{html.escape(str(p_row["player_name"]))}</div>'
            f'<div class="dossier-meta">{html.escape(humanize_club_name(str(p_row["club_name"])))} · '
            f'{html.escape(humanize_league_name(str(p_row["league_id"]), short=True))} · '
            f'{html.escape(humanize_sub_position_tr(str(p_row.get("canonical_sub_pos", ""))))}</div>'
            "</div>"
            '<div style="display:flex;flex-wrap:wrap;gap:0.35rem;">'
            f'<span class="{tag_cls}"><span class="dot {p_dot}"></span>{html.escape(p_anom_tr)}</span>'
            f'<span class="{compat_cls}">Mevki Uyumu: {html.escape(compat_tr)}</span>'
            "</div>"
            "</div>"
        )
        st.markdown(preview_html, unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4, gap="small")
        m1.metric("Piyasa Değeri", fmt_eur_m(float(p_row["market_value_eur"])))
        m2.metric(
            "Adil Değer",
            fmt_eur_m(float(p_row["fair_value_eur"])),
            fmt_eur_m(float(p_row["delta_v_eur"]), signed=True),
        )
        m3.metric("Performans (0–100)", f"{float(p_row['perf_score_0_100']):.1f}")
        ovr_val = float(p_row["ovr"]) if pd.notna(p_row.get("ovr")) else None
        m4.metric("Yaş / FC 25", f"{float(p_row['age_at_snapshot']):.1f} yaş", f"FC 25: {ovr_val:.0f}" if ovr_val else "—")

    b1, b2 = st.columns([1.45, 1.0], gap="small")
    with b1:
        if st.button(f"{slot.label} Pozisyonuna Ekle", type="primary", width="stretch", key=f"dlg_confirm_{slot.slot_id}"):
            slots_state = dict(st.session_state.get("custom_squad_slots", {}))
            slots_state[slot.slot_id] = int(chosen_pid)
            st.session_state["custom_squad_slots"] = slots_state
            st.session_state["custom_squad_inspected_slot"] = slot.slot_id
            st.session_state.pop("custom_squad_ai_duel", None)
            st.rerun()
    with b2:
        if current_pid is not None:
            if st.button("Pozisyonu Boşalt", width="stretch", key=f"dlg_clear_{slot.slot_id}"):
                slots_state = dict(st.session_state.get("custom_squad_slots", {}))
                slots_state.pop(slot.slot_id, None)
                st.session_state["custom_squad_slots"] = slots_state
                st.session_state.pop("custom_squad_ai_duel", None)
                st.rerun()


def render_tab_squad_builder(
    scored_900: pd.DataFrame,
    scored_500: pd.DataFrame | None,
    shap_900: pd.DataFrame | None,
    shap_500: pd.DataFrame | None,
    opt_result: SquadOptimizationResult | None,
    optimizer: SquadOptimizer | None,
    base_req: SquadOptimizationRequest | None,
) -> None:
    """Render interactive Custom Squad Builder with editorial scoreboard, mobile-clean slot grid, and AI duel."""
    render_section_header(
        title="Kendi İlk 11'inizi Kurun ve Test Edin",
        eyebrow="Kadro Kurucu ve Değerleme Denetimi",
        subtitle=(
            "6 ligdeki (Avrupa 5 büyük lig ve Trendyol Süper Lig) oyunculardan hayalinizdeki ilk 11'i oluşturun. "
            "Her oyuncunun piyasa fiyatının adil mi yoksa şişkin mi olduğu makine öğrenmesi değerleme modeliyle anında ölçülür."
        ),
    )

    if "custom_squad_formation" not in st.session_state:
        st.session_state["custom_squad_formation"] = "4-2-3-1"
    if "custom_squad_slots" not in st.session_state:
        st.session_state["custom_squad_slots"] = {}
    pending_form = st.session_state.pop("_pending_builder_formation", None)
    if pending_form in BUILDER_FORMATIONS:
        st.session_state["custom_squad_formation"] = pending_form
        st.session_state["builder_formation_select"] = pending_form

    # Clean 2-Row Mobile-Safe Control Toolbar
    with st.container(border=True):
        sel_col1, sel_col2 = st.columns(2, gap="small")
        with sel_col1:
            cur_form = st.session_state.get("custom_squad_formation", "4-2-3-1")
            if cur_form not in BUILDER_FORMATIONS:
                cur_form = "4-2-3-1"
            if st.session_state.get("builder_formation_select") not in BUILDER_FORMATIONS:
                st.session_state["builder_formation_select"] = cur_form
            formation = st.selectbox(
                "Taktik Diziliş",
                options=list(BUILDER_FORMATIONS),
                format_func=lambda f: f"{f} — {get_formation_blueprint(f).label_tr.split('(')[0].strip()}",
                key="builder_formation_select",
            )
            if formation != st.session_state["custom_squad_formation"]:
                st.session_state["custom_squad_formation"] = formation
                new_slot_ids = {s.slot_id for s in get_formation_blueprint(formation).slots}
                st.session_state["custom_squad_slots"] = {
                    k: v for k, v in st.session_state["custom_squad_slots"].items() if k in new_slot_ids
                }
                st.session_state.pop("custom_squad_ai_duel", None)

        with sel_col2:
            pool_mode = st.selectbox(
                "Oyuncu Havuzu",
                options=["500min", "900min"] if scored_500 is not None else ["900min"],
                format_func=lambda c: (
                    f"Geniş Havuz (≥500 dk · {len(scored_500):,} oyuncu)".replace(",", ".")
                    if c == "500min" and scored_500 is not None
                    else f"Ana Havuz (≥900 dk · {len(scored_900):,} oyuncu)".replace(",", ".")
                ),
                key="builder_pool_mode",
            )

        active_pool = scored_500 if (pool_mode == "500min" and scored_500 is not None) else scored_900
        active_shap = shap_500 if (pool_mode == "500min" and shap_500 is not None) else shap_900

        act1, act2, act3 = st.columns(3, gap="small")
        with act1:
            if st.button(
                "Optimum 11'i Sahaya Al",
                width="stretch",
                key="btn_load_ilp_preset",
                help="İlk sekmedeki modelin önerdiği ilk 11'i yükleyip üzerinde değişiklik yapın.",
            ):
                if opt_result is not None and opt_result.selected_players:
                    starters = [p for p in opt_result.selected_players if p.is_starter]
                    target_form = (
                        opt_result.formation
                        if opt_result.formation in BUILDER_FORMATIONS
                        else "4-2-3-1"
                    )
                    bp_t = get_formation_blueprint(target_form)
                    valid_ids = {s.slot_id for s in bp_t.slots}
                    loaded = {p.assigned_slot_id: int(p.player_id) for p in starters if p.assigned_slot_id in valid_ids}
                    st.session_state["_pending_builder_formation"] = target_form
                    st.session_state["custom_squad_slots"] = loaded
                    st.session_state.pop("custom_squad_ai_duel", None)
                    st.rerun()

        with act2:
            if st.button(
                "Süper Lig 11'ini Test Et",
                width="stretch",
                key="btn_load_tr1_preset",
                help="Süper Lig'in en yüksek piyasa değerli ilk 11'ini tek tıkla sahaya yerleştirir.",
            ):
                st.session_state["custom_squad_slots"] = _build_preset_squad(
                    formation=formation,
                    pool_df=active_pool,
                    league_filter="TR1",
                    sort_col="market_value_eur",
                )
                st.session_state.pop("custom_squad_ai_duel", None)
                st.rerun()

        with act3:
            if st.button("Kadroyu Temizle", width="stretch", key="btn_clear_custom_squad"):
                st.session_state["custom_squad_slots"] = {}
                st.session_state.pop("custom_squad_ai_duel", None)
                st.rerun()

    blueprint = get_formation_blueprint(formation)
    slot_by_id = {s.slot_id: s for s in blueprint.slots}
    assignments: dict[str, int] = dict(st.session_state.get("custom_squad_slots", {}))
    eval_rep = evaluate_custom_squad(formation, assignments, active_pool)

    score_val = float(eval_rep["overall_score"])
    grade = str(eval_rep["grade"])
    g_col = str(eval_rep["grade_color"])
    counts = eval_rep["counts"]
    totals = eval_rep["totals"]
    target_cnt = max(1, int(eval_rep["target_count"]))
    filled_cnt = int(eval_rep["filled_count"])

    # Empty-state welcoming editorial guide (0/11)
    if filled_cnt == 0:
        render_editorial_lead(
            title="3 Adımda Kendi Kadronuzu Denetleyin",
            kicker="Nasıl Kullanılır?",
            body_html=(
                "<strong>1.</strong> Aşağıdaki sağ panelden herhangi bir <strong>+ mevkiye</strong> dokunup "
                "oyuncu arayın ya da yukarıdan tek tıkla <strong>Süper Lig 11'ini</strong> yükleyin. "
                "<strong>2.</strong> Hangi oyuncuların piyasa fiyatının adil, hangilerinin şişkin olduğunu sahada renk kodlarıyla anında görün. "
                "<strong>3.</strong> 11/11 tamamlandığında <strong>aynı bütçeyle modelin kuracağı en iyi 11'e meydan okuyun</strong>."
            ),
            tone="gold",
        )

    # 1. Editorial Overall Scoreboard
    circumference = 2.0 * math.pi * 29.0
    dash_offset = circumference * (1.0 - max(0.0, min(100.0, score_val)) / 100.0)

    pct_g = (counts["undervalued"] / target_cnt) * 100.0
    pct_a = (counts["fair"] / target_cnt) * 100.0
    pct_r = (counts["overvalued"] / target_cnt) * 100.0

    oop_item = (
        f'<span class="meta-item"><span class="dot dot-neg"></span><span>{counts["out_of_position"]} Mevki Dışı</span></span>'
        if counts["out_of_position"]
        else ""
    )
    dv_color = ACCENT_EMERALD if totals["delta_v_eur"] >= 0 else ACCENT_CORAL
    grade_tag_cls = "tag-pos" if score_val >= 74.0 else ("tag-neg" if (filled_cnt > 0 and score_val < 52.0) else "tag")

    precision_ring = (
        '<div class="ring-wrap">'
        '<svg width="100%" height="100%" viewBox="0 0 68 68">'
        f'<circle cx="34" cy="34" r="29" fill="none" stroke="{BORDER_SUBTLE}" stroke-width="3.4"/>'
        f'<circle cx="34" cy="34" r="29" fill="none" stroke="{g_col}" stroke-width="3.4" stroke-linecap="butt" '
        f'stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{dash_offset:.2f}" transform="rotate(-90 34 34)"/>'
        "</svg>"
        '<div class="ring-center">'
        f'<span class="mono-num" style="font-size:0.98rem;font-weight:600;color:{TEXT_PRIMARY};">{html.escape(grade)}</span>'
        "</div>"
        "</div>"
    )

    health_bar_html = (
        '<div class="health-track">'
        f'<div class="health-g" style="width:{pct_g:.1f}%;"></div>'
        f'<div class="health-a" style="width:{pct_a:.1f}%;"></div>'
        f'<div class="health-r" style="width:{pct_r:.1f}%;"></div>'
        "</div>"
    )

    board_html = (
        '<div class="overall-board">'
        '<div class="overall-left">'
        f"{precision_ring}"
        '<div style="flex:1;min-width:0;">'
        f'<div class="sec-eyebrow" style="margin-bottom:0.18rem;">Kadro Değerlendirme Puanı · {filled_cnt}/{target_cnt} Mevki</div>'
        '<div style="display:flex;align-items:baseline;gap:0.45rem;flex-wrap:wrap;">'
        f'<span class="overall-score-num">{score_val:.1f}</span>'
        '<span class="overall-score-den">/ 100</span>'
        f'<span class="{grade_tag_cls} mono-num">Not {html.escape(grade)}</span>'
        "</div>"
        f'<div class="overall-verdict">{html.escape(str(eval_rep["verdict_tr"]))}</div>'
        f"{health_bar_html}"
        '<div class="overall-legend">'
        f'<span class="meta-item"><span class="dot dot-pos"></span><span>{counts["undervalued"]} Fırsat</span></span>'
        f'<span class="meta-item"><span class="dot dot-warn"></span><span>{counts["fair"]} Adil</span></span>'
        f'<span class="meta-item"><span class="dot dot-neg"></span><span>{counts["overvalued"]} Şişkin</span></span>'
        f"{oop_item}"
        "</div>"
        "</div>"
        "</div>"
        '<div class="overall-right">'
        '<div class="sec-eyebrow" style="margin-bottom:0.16rem;">Toplam Değer Farkı</div>'
        f'<div class="overall-dv" style="color:{dv_color};">{fmt_eur_m(totals["delta_v_eur"], signed=True)}</div>'
        f'<div class="overall-dv-sub">Piyasa {fmt_eur_m(totals["market_value_eur"])} · Adil {fmt_eur_m(totals["fair_value_eur"])}</div>'
        "</div>"
        "</div>"
    )
    st.markdown(board_html, unsafe_allow_html=True)

    # 2. Dynamic Scouting Diagnosis + 4-Cell KPI Strip
    if filled_cnt > 0:
        diag_html = _build_scouting_diagnosis(eval_rep)
        if diag_html:
            render_editorial_lead(
                title="Kadro Teşhisi",
                kicker="Gözlemci Özeti",
                body_html=diag_html,
                tone="pos" if counts["overvalued"] <= 2 and counts["out_of_position"] == 0 else "gold",
            )

        mv_tot = max(totals["market_value_eur"], 1.0)
        bal_pct = ((totals["fair_value_eur"] - totals["market_value_eur"]) / mv_tot) * 100.0
        render_kpi_cards(
            [
                {
                    "label": "Toplam Maliyet (Bonservis + Maaş*)",
                    "value": fmt_eur_m(totals["total_cost_eur"]),
                    "sub": f"Bonservis {fmt_eur_m(totals['market_value_eur'])} · Tahmini maaş {fmt_eur_m(totals['annual_wage_eur'])}",
                    "tone": "muted",
                },
                {
                    "label": "Saha Performansı & FC 25",
                    "value": f"{totals['avg_perf']:.1f} / 100",
                    "sub": f"EA FC 25 ortalaması: {totals['avg_ovr']:.1f}" if totals["avg_ovr"] > 0 else "EA FC 25 kaydı yok",
                    "tone": "pos" if totals["avg_perf"] >= 68.0 else "muted",
                },
                {
                    "label": "Yaş & Değerleme Dengesi",
                    "value": f"{totals['avg_age']:.1f} yaş",
                    "sub": f"{totals['u23_count']} genç (U23) · Değer farkı {fmt_pct_tr(bal_pct, signed=True)}",
                    "tone": "muted" if 22.5 <= totals["avg_age"] <= 27.0 else "neg",
                },
                {
                    "label": "Yabancı / Yerli Dengesi",
                    "value": f"{totals['foreign_count']} Yabancı / {totals['turkish_count']} Yerli",
                    "sub": "Sürdürülebilir ilk 11 referansı ≤ 9 yabancı",
                    "tone": "muted" if totals["foreign_count"] <= 9 else "neg",
                },
            ]
        )

    # 3. Flagged Players Notice
    flagged = eval_rep["flagged_players"]
    if flagged:
        bullets = "".join(
            f'<li><span class="dot {e["status_dot"]}" style="margin-right:0.38rem;"></span>'
            f'<span class="notice-strong">{html.escape(e["slot_label"])} · {html.escape(e["player_name"])} '
            f'({html.escape(humanize_club_name(e["club_name"]))})</span> — {html.escape(" · ".join(e["risk_reasons"]))}</li>'
            for e in flagged
        )
        risk_html = (
            '<div class="notice-neg">'
            f'<div class="notice-title">Dikkat Edilmesi Gerekenler — {len(flagged)} Oyuncu Risk Uyarısı Aldı</div>'
            f'<ul style="margin:0.35rem 0 0 0;padding-left:0.9rem;list-style:none;">{bullets}</ul>'
            "</div>"
        )
        st.markdown(risk_html, unsafe_allow_html=True)

    # 4. Main Split: Pitch (Left) | Slot Selector + Score Breakdown + Equal-Budget Comparison (Right)
    col_pitch, col_pad = st.columns([1.14, 1.06], gap="large")

    filled_slots = [s.slot_id for s in blueprint.slots if s.slot_id in eval_rep["slot_evaluations"]]
    inspected_slot_id = st.session_state.get("custom_squad_inspected_slot")
    if inspected_slot_id not in eval_rep["slot_evaluations"]:
        inspected_slot_id = filled_slots[0] if filled_slots else None

    with col_pad:
        with st.container(border=True):
            render_section_header(
                title="Taktik Mevki Seçici",
                eyebrow=f"Diziliş Kontrolü · {formation}",
                subtitle="Boş (+) veya dolu herhangi bir mevkiye dokunarak oyuncu ekleyin ya da değiştirin.",
            )

            rows_layout = FORMATION_ROWS.get(formation, [[s.slot_id for s in blueprint.slots]])
            zone_labels = FORMATION_ZONE_LABELS.get(formation, [""] * len(rows_layout))

            for r_idx, row_sids in enumerate(rows_layout):
                z_lbl = zone_labels[r_idx] if r_idx < len(zone_labels) else ""
                if z_lbl:
                    extra_cls = " zone-eyebrow-first" if r_idx == 0 else ""
                    st.markdown(
                        f'<div class="zone-eyebrow{extra_cls}">{html.escape(z_lbl)}</div>',
                        unsafe_allow_html=True,
                    )

                # Split 4-slot lines (LB/LCB/RCB/RB) into two crisp 2-button rows so desktop & mobile never cramp!
                sub_rows = [row_sids[:2], row_sids[2:]] if len(row_sids) == 4 else [row_sids]

                for sr_idx, sr_sids in enumerate(sub_rows):
                    n_cols = len(sr_sids)
                    if n_cols == 1:
                        btn_targets = [(None, sr_sids[0])]
                    else:
                        cols_row = st.columns(n_cols, gap="small")
                        btn_targets = list(zip(cols_row, sr_sids))

                    name_cap = 11 if n_cols >= 3 else 14
                    for col_obj, sid in btn_targets:
                        slot_obj = slot_by_id.get(sid)
                        if slot_obj is None:
                            continue
                        ev = eval_rep["slot_evaluations"].get(sid)
                        if ev is None:
                            btn_label = f"+ {slot_obj.label}"
                            btn_help = f"{humanize_sub_position_tr(slot_obj.label)} pozisyonuna oyuncu ekle"
                        else:
                            oop_mark = " · Dışı" if ev["compat_score"] == 0 else ""
                            btn_label = f"{slot_obj.label} · {_short_btn_name(ev['player_name'], max_len=name_cap)}{oop_mark}"
                            btn_help = (
                                f"{ev['player_name']} ({humanize_club_name(ev['club_name'])}) · {ev['anomaly_label_tr']} · "
                                f"Piyasa {fmt_eur_m(ev['market_value_eur'])} · Fırsat {fmt_eur_m(ev['delta_v_eur'], True)} · "
                                f"Perf {ev['perf_score']:.1f}"
                            )

                        btn_key = f"slot_btn_{formation}_{r_idx}_{sr_idx}_{sid}"
                        if col_obj is None:
                            if st.button(btn_label, key=btn_key, help=btn_help, width="stretch"):
                                _open_slot_picker_dialog(slot_obj, active_pool, assignments)
                        else:
                            with col_obj:
                                if st.button(btn_label, key=btn_key, help=btn_help, width="stretch"):
                                    _open_slot_picker_dialog(slot_obj, active_pool, assignments)

        # Pillar Breakdown Chart + Equal-Budget Model Comparison
        if filled_cnt > 0:
            with st.container(border=True):
                st.plotly_chart(
                    build_custom_squad_score_chart(eval_rep),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                )
                render_chart_guide(
                    "Genel puan 5 boyutun ağırlıklı toplamıdır: Saha Performansı (%35), Finansal Sağlık (%30), "
                    "Mevki Uyumu (%15), Yaş & Satış Potansiyeli (%10) ve Maliyet/TFF Dengesi (%10)."
                )

                if eval_rep["is_complete"] and optimizer is not None:
                    if st.button(
                        f"Aynı Bütçeyle ({fmt_eur_m(totals['total_cost_eur'])}) Modelin 11'iyle Kıyasla",
                        type="primary",
                        width="stretch",
                        key="btn_ai_duel_custom",
                    ):
                        with st.spinner("Aynı bütçe ve dizilişle modelin en verimli 11'i hesaplanıyor..."):
                            duel_req = SquadOptimizationRequest(
                                budget_eur=max(totals["total_cost_eur"], 10_000_000.0),
                                cost_mode="transfer_plus_wage",
                                objective_mode="composite",
                                perf_metric_mode="position_calibrated",
                                w1_perf=0.50,
                                w2_anomaly=0.50,
                                formation=formation,
                                strict_sub_positions=True,
                                max_avg_age=max(26.5, totals["avg_age"]),
                                min_avg_perf=50.0,
                                foreign_rule_preset="OPEN_MONEYBALL",
                                allow_slack=True,
                                min_minutes=500 if pool_mode == "500min" else 900,
                                solver="pulp",
                            )
                            duel_opt = load_optimizer(pool_mode) or optimizer
                            ai_res = duel_opt.solve(duel_req)
                            ai_slots = {
                                p.assigned_slot_id: int(p.player_id)
                                for p in ai_res.selected_players
                                if p.is_starter and p.assigned_slot_id in slot_by_id
                            }
                            ai_eval = evaluate_custom_squad(formation, ai_slots, active_pool)
                            st.session_state["custom_squad_ai_duel"] = {
                                "ai_eval": ai_eval,
                                "budget_eur": totals["total_cost_eur"],
                            }

                    duel_data = st.session_state.get("custom_squad_ai_duel")
                    if duel_data is not None:
                        ai_ev = duel_data["ai_eval"]
                        diff_score = eval_rep["overall_score"] - ai_ev["overall_score"]
                        dv_gap = ai_ev["totals"]["delta_v_eur"] - totals["delta_v_eur"]
                        diff_cls = "tag-pos" if diff_score >= 0 else "tag-neg"
                        u_dv_col = ACCENT_EMERALD if totals["delta_v_eur"] >= 0 else ACCENT_CORAL
                        ai_dv_col = ACCENT_EMERALD if ai_ev["totals"]["delta_v_eur"] >= 0 else ACCENT_CORAL

                        if diff_score >= 0:
                            duel_summary = (
                                f"Tebrikler: Kurduğunuz kadro, aynı {fmt_eur_m(duel_data['budget_eur'])} bütçede "
                                f"modelin çözümüne karşı <strong>{diff_score:+.1f} puan</strong> avantaj sağladı."
                            )
                        else:
                            duel_summary = (
                                f"Aynı <strong>{fmt_eur_m(duel_data['budget_eur'])}</strong> bütçeyle model, "
                                f"şişkin değerli oyuncu sayısını {counts['overvalued']} oyuncudan {ai_ev['counts']['overvalued']} oyuncuya indirerek "
                                f"<strong>{abs(diff_score):.1f} puan daha dengeli</strong> ve "
                                f"<strong>{fmt_eur_m(max(0.0, dv_gap), False, 1)} daha avantajlı</strong> bir 11 kurabiliyor."
                            )

                        duel_html = (
                            '<div class="duel-wrap">'
                            '<div class="duel-head">'
                            f'<div class="duel-title">Eşit Bütçe Karşılaştırması · {fmt_eur_m(duel_data["budget_eur"])} ({html.escape(formation)})</div>'
                            f'<span class="{diff_cls} mono-num">Fark: {diff_score:+.1f} puan</span>'
                            "</div>"
                            '<div class="duel-grid">'
                            '<div class="duel-card">'
                            '<div class="sec-eyebrow" style="margin-bottom:0.25rem;">Sizin Kadronuz</div>'
                            f'<div class="duel-score">{eval_rep["overall_score"]:.1f} <span class="duel-den">/ 100 ({html.escape(eval_rep["grade"])})</span></div>'
                            f'<div class="duel-row"><span class="duel-lbl">Değer Farkı</span><span class="mono-num" style="color:{u_dv_col};font-weight:500;">{fmt_eur_m(totals["delta_v_eur"], True)}</span></div>'
                            f'<div class="duel-row"><span class="duel-lbl">Ort. Performans</span><span class="mono-num">{totals["avg_perf"]:.1f} / 100</span></div>'
                            f'<div class="duel-row"><span class="duel-lbl">Şişkin Oyuncu</span><span class="mono-num" style="color:{ACCENT_CORAL if counts["overvalued"] > 0 else ACCENT_EMERALD};">{counts["overvalued"]} oyuncu</span></div>'
                            "</div>"
                            '<div class="duel-card">'
                            '<div class="duel-ai-kicker">Modelin Önerdiği 11</div>'
                            f'<div class="duel-score duel-score-ai">{ai_ev["overall_score"]:.1f} <span class="duel-den">/ 100 ({html.escape(ai_ev["grade"])})</span></div>'
                            f'<div class="duel-row"><span class="duel-lbl">Değer Farkı</span><span class="mono-num" style="color:{ai_dv_col};font-weight:500;">{fmt_eur_m(ai_ev["totals"]["delta_v_eur"], True)}</span></div>'
                            f'<div class="duel-row"><span class="duel-lbl">Ort. Performans</span><span class="mono-num">{ai_ev["totals"]["avg_perf"]:.1f} / 100</span></div>'
                            f'<div class="duel-row"><span class="duel-lbl">Şişkin Oyuncu</span><span class="mono-num" style="color:{ACCENT_CORAL if ai_ev["counts"]["overvalued"] > 0 else ACCENT_EMERALD};">{ai_ev["counts"]["overvalued"]} oyuncu</span></div>'
                            "</div>"
                            "</div>"
                            f'<div class="duel-verdict">{duel_summary}</div>'
                            "</div>"
                        )
                        st.markdown(duel_html, unsafe_allow_html=True)

    with col_pitch:
        with st.container(border=True):
            fig_pitch = render_custom_builder_pitch(
                blueprint=blueprint,
                slot_evaluations=eval_rep["slot_evaluations"],
                overall_score=eval_rep["overall_score"],
                grade=eval_rep["grade"],
                selected_slot_id=inspected_slot_id,
            )
            st.pyplot(fig_pitch, width="stretch")
            plt.close(fig_pitch)

    # 5. Selected Player Deep-Dive (Radar + Local SHAP)
    if filled_slots:
        render_section_header(
            title="Kadronuzdaki Bir Oyuncuyu Yakından İnceleyin",
            eyebrow="Bireysel Değerleme Karnesi",
            ruled=True,
        )
        with st.container(border=True):
            insp_labels = [
                f"{eval_rep['slot_evaluations'][sid]['status_tag']} {sid} — "
                f"{eval_rep['slot_evaluations'][sid]['player_name']} "
                f"({humanize_club_name(eval_rep['slot_evaluations'][sid]['club_name'])}) · "
                f"Fırsat {fmt_eur_m(eval_rep['slot_evaluations'][sid]['delta_v_eur'], True, 1)}"
                for sid in filled_slots
            ]
            insp_sig = hashlib.md5("\n".join(insp_labels).encode("utf-8")).hexdigest()[:12]
            def_i = filled_slots.index(inspected_slot_id) if inspected_slot_id in filled_slots else 0
            chosen_insp_lbl = st.selectbox(
                "Kadrodan incelenecek oyuncu",
                options=insp_labels,
                index=def_i,
                key=f"builder_inspected_player_{insp_sig}",
            )
            i_idx = insp_labels.index(chosen_insp_lbl) if chosen_insp_lbl in insp_labels else def_i
            chosen_sid = filled_slots[i_idx]
            st.session_state["custom_squad_inspected_slot"] = chosen_sid
            chosen_ev = eval_rep["slot_evaluations"][chosen_sid]
            p_rows = active_pool[active_pool["player_id"] == chosen_ev["player_id"]]

            if not p_rows.empty:
                p_row = p_rows.iloc[0]
                ci_lo = (
                    float(p_row["fair_value_ci90_low"])
                    if "fair_value_ci90_low" in p_row.index and pd.notna(p_row["fair_value_ci90_low"])
                    else None
                )
                ci_hi = (
                    float(p_row["fair_value_ci90_high"])
                    if "fair_value_ci90_high" in p_row.index and pd.notna(p_row["fair_value_ci90_high"])
                    else None
                )
                pos_tr = POS_LABELS_TR.get(chosen_ev["position_group"], chosen_ev["position_group"])
                sub_tr = humanize_sub_position_tr(chosen_ev["canonical_sub_pos"])
                render_player_dossier_header(
                    player_name=chosen_ev["player_name"],
                    club_name=humanize_club_name(chosen_ev["club_name"]),
                    league_id=humanize_league_name(chosen_ev["league_id"], short=True),
                    position_label=f"{pos_tr} · {sub_tr}",
                    age=chosen_ev["age"],
                    delta_v_eur=chosen_ev["delta_v_eur"],
                    anomaly_class=chosen_ev["anomaly_class"],
                    ci_low_eur=ci_lo,
                    ci_high_eur=ci_hi,
                    slot_badge=f"Mevki: {humanize_sub_position_tr(chosen_ev['slot_label'])} ({chosen_ev['compat_label_tr']})",
                    is_turkish=chosen_ev["is_foreign_tr"] == 0,
                )

                loc_shap = extract_player_local_shap(active_shap, chosen_ev["player_id"], top_n=8)
                if loc_shap is not None:
                    commentary = build_player_shap_commentary(
                        chosen_ev["player_name"],
                        chosen_ev["market_value_eur"],
                        loc_shap,
                    )
                    if commentary:
                        render_chart_guide(commentary, label="Değerleme Yorumu:")

                r_col, s_col = st.columns([1.0, 1.35], gap="large")
                with r_col:
                    st.plotly_chart(
                        build_player_radar_chart(
                            chosen_ev["player_name"],
                            compute_player_radar_profile(active_pool, p_row),
                        ),
                        width="stretch",
                        config=PLOTLY_CONFIG,
                    )
                with s_col:
                    if loc_shap is not None:
                        st.plotly_chart(
                            build_local_shap_chart(
                                local_shap=loc_shap,
                                player_name=chosen_ev["player_name"],
                                actual_mv_eur=chosen_ev["market_value_eur"],
                                ci_low_eur=ci_lo,
                                ci_high_eur=ci_hi,
                            ),
                            width="stretch",
                            config=PLOTLY_CONFIG,
                        )
                    else:
                        st.info("Bu oyuncu için yerel etken ayrıştırması mevcut değil.")

        # 6. Full Custom Squad Audit Table + CSV Export
        render_section_header(
            title="11 Mevki Değerleme ve Uyum Dökümü",
            eyebrow="Kadro Raporu",
            ruled=True,
        )
        render_mobile_scroll_hint()
        table_rows = []
        for slot in blueprint.slots:
            ev = eval_rep["slot_evaluations"].get(slot.slot_id)
            if ev is None:
                table_rows.append(
                    {
                        "Mevki": slot.label,
                        "Durum": "Boş",
                        "Oyuncu": "—",
                        "Kulüp": "—",
                        "Lig": "—",
                        "Mevki Uyumu": "—",
                        "Yaş": None,
                        "Piyasa Değeri (€M)": None,
                        "Adil Değer (€M)": None,
                        "Değer Farkı (€M)": None,
                        "Performans (0–100)": None,
                        "EA FC 25": None,
                    }
                )
            else:
                table_rows.append(
                    {
                        "Mevki": slot.label,
                        "Durum": ev["anomaly_label_tr"],
                        "Oyuncu": ev["player_name"],
                        "Kulüp": humanize_club_name(ev["club_name"]),
                        "Lig": humanize_league_name(ev["league_id"], short=True),
                        "Mevki Uyumu": ev["compat_label_tr"],
                        "Yaş": round(ev["age"], 1),
                        "Piyasa Değeri (€M)": round(ev["market_value_eur"] / 1e6, 2),
                        "Adil Değer (€M)": round(ev["fair_value_eur"] / 1e6, 2),
                        "Değer Farkı (€M)": round(ev["delta_v_eur"] / 1e6, 2),
                        "Performans (0–100)": round(ev["perf_score"], 1),
                        "EA FC 25": round(ev["ovr"], 0) if ev["ovr"] is not None else None,
                    }
                )
        audit_df = pd.DataFrame(table_rows)
        st.dataframe(
            audit_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Yaş": st.column_config.NumberColumn("Yaş", format="%.1f"),
                "Piyasa Değeri (€M)": st.column_config.NumberColumn("Piyasa Değeri (€M)", format="€%.2fM"),
                "Adil Değer (€M)": st.column_config.NumberColumn("Adil Değer (€M)", format="€%.2fM"),
                "Değer Farkı (€M)": st.column_config.NumberColumn("Değer Farkı (€M)", format="€%.2fM"),
                "Performans (0–100)": st.column_config.ProgressColumn(
                    "Performans (0–100)", min_value=0, max_value=100, format="%.1f"
                ),
                "EA FC 25": st.column_config.NumberColumn("EA FC 25", format="%.0f"),
            },
        )
        st.download_button(
            "Kendi Kadromu CSV İndir",
            data=audit_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"kendi_kadrom_{formation}_skor_{int(round(score_val))}.csv",
            mime="text/csv",
            key="dl_custom_squad_csv",
        )
