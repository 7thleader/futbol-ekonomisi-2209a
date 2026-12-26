"""Tab 2: İnteraktif Kendi Kadronu Kur & Puanla — SVG Gauge, '+' Taktik Saha & AI Düello."""

from __future__ import annotations

import hashlib
import html
import math
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from app.charts import (
    build_custom_squad_score_chart,
    build_local_shap_chart,
    build_player_radar_chart,
)
from app.data_loader import (
    LEAGUE_LABELS_TR,
    compute_player_radar_profile,
    extract_player_local_shap,
    load_optimizer,
)
from app.pitch_viz import render_custom_builder_pitch
from app.styles import (
    ACCENT_CORAL,
    ACCENT_CYAN,
    ACCENT_EMERALD,
    ACCENT_GOLD,
    fmt_eur_m,
    render_kpi_cards,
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

_UI_REV = "2026-12-26-ux1"

BUILDER_FORMATIONS: tuple[str, ...] = ("4-2-3-1", "4-3-3", "3-5-2", "4-4-2", "3-4-3")

# Top-to-bottom tactical lines (Opponent goal -> Own goal, Left -> Right matching Opta VerticalPitch)
FORMATION_ROWS: dict[str, list[list[str]]] = {
    "4-2-3-1": [["ST"], ["LW", "AM", "RW"], ["LDM", "RDM"], ["LB", "LCB", "RCB", "RB"], ["GK"]],
    "4-3-3": [["LW", "ST", "RW"], ["LCM", "DM", "RCM"], ["LB", "LCB", "RCB", "RB"], ["GK"]],
    "3-5-2": [["LST", "RST"], ["LWB", "LCM", "DM", "RCM", "RWB"], ["LCB", "CCB", "RCB"], ["GK"]],
    "4-4-2": [["LST", "RST"], ["LM", "LCM", "RCM", "RM"], ["LB", "LCB", "RCB", "RB"], ["GK"]],
    "3-4-3": [["LW", "ST", "RW"], ["LWB", "LCM", "RCM", "RWB"], ["LCB", "CCB", "RCB"], ["GK"]],
}

FORMATION_ZONE_LABELS: dict[str, list[str]] = {
    "4-2-3-1": ["HÜCUM", "HÜCUM ORTA SAHA", "ÖN LİBERO", "SAVUNMA", "KALECİ"],
    "4-3-3": ["HÜCUM", "ORTA SAHA", "SAVUNMA", "KALECİ"],
    "3-5-2": ["HÜCUM", "ORTA SAHA", "SAVUNMA", "KALECİ"],
    "4-4-2": ["HÜCUM", "ORTA SAHA", "SAVUNMA", "KALECİ"],
    "3-4-3": ["HÜCUM", "ORTA SAHA", "SAVUNMA", "KALECİ"],
}

_COMPAT_SCORE_MAP: dict[int, tuple[float, str]] = {
    3: (100.0, "Tam Uyum"),
    2: (88.0, "Yüksek Uyum"),
    1: (72.0, "Alternatif Mevki"),
    0: (15.0, "Mevki Dışı"),
}


def _short_btn_name(full_name: str, max_len: int = 12) -> str:
    parts = str(full_name).strip().split()
    if not parts:
        return "Oyuncu"
    if len(full_name) <= max_len:
        return full_name
    surname = parts[-1]
    if len(surname) <= max_len:
        return surname
    return surname[: max_len - 1] + "."


def _anomaly_visual_meta(anomaly_class: str, fark_log: float) -> tuple[str, str, str, str]:
    """Return (canonical_class, emoji, short_tr_label, hex_color) using Stage 2 anomaly taxonomy."""
    cls = str(anomaly_class or "").strip()
    if cls == "Undervalued" or (not cls and fark_log >= 0.14):
        return "Undervalued", "🟢", "Fırsat (Sağlıklı)", ACCENT_EMERALD
    if cls == "Overvalued" or (not cls and fark_log <= -0.13):
        return "Overvalued", "🔴", "Şişkin (Sıkıntılı)", ACCENT_CORAL
    return "Fairly Valued", "🟡", "Adil Değer", ACCENT_GOLD


def _grade_from_score(score: float, filled_count: int) -> tuple[str, str, str]:
    """Map Overall Squad Score (0-100) to letter grade, Turkish executive verdict, and accent hex."""
    if filled_count == 0:
        return "—", "Başlamak için sahadaki '+' mevkilerine tıklayıp oyuncu ekleyin", ACCENT_CYAN
    if score >= 86.0:
        return "S", "Elit Moneyball Şampiyon Kadrosu", ACCENT_EMERALD
    if score >= 80.0:
        return "A+", "Üst Düzey Sürdürülebilir & Verimli Kadro", ACCENT_EMERALD
    if score >= 74.0:
        return "A", "Güçlü ve Finansal Olarak Sağlıklı Kadro", ACCENT_EMERALD
    if score >= 67.0:
        return "B+", "Dengeli ve Rekabetçi Kadro", ACCENT_CYAN
    if score >= 60.0:
        return "B", "Orta Seviye — Anomali/Mevki İyileştirmesine Açık", ACCENT_GOLD
    if score >= 52.0:
        return "C", "Finansal Şişkinlik veya Taktik Uyum Riski Var", ACCENT_GOLD
    return "D", "Yüksek Finansal Anomali / Sıkıntılı Maliyet Yapısı", ACCENT_CORAL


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

        anom_cls, emoji, anom_tr, hex_col = _anomaly_visual_meta(str(row.get("anomaly_class", "")), fark_log)

        risk_reasons: list[str] = []
        if anom_cls == "Overvalued":
            risk_reasons.append(
                f"Şişkin değerleme: Piyasa fiyatı ML adil değerinin {fmt_eur_m(abs(dv))} üzerinde "
                f"(Fark={fark_log:+.2f}, z={z_score:+.2f})"
            )
        if compat == 0:
            risk_reasons.append(
                f"Mevki dışı yerleştirme: {row.get('canonical_sub_pos', row.get('position_group', '?'))} → {slot.label}"
            )
        if age >= 31.0 and dv < 0:
            risk_reasons.append(f"Yeniden satış eşiği üstü yaş ({age:.1f}y) ve negatif anomali")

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
            "status_emoji": emoji,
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

    # 1. On-Pitch Performance Pillar (35%)
    perf_pillar = float(np.clip(avg_perf, 0.0, 100.0))

    # 2. Financial Health & Anomaly Efficiency Pillar (30%)
    fark_component = float(np.clip(58.0 + 55.0 * avg_fark, 0.0, 100.0))
    mix_component = (n_under * 100.0 + n_fair * 64.0 + n_over * 16.0) / filled_cnt
    severe_pen = min(20.0, n_severe_over * 4.5)
    financial_pillar = float(np.clip(0.50 * fark_component + 0.50 * mix_component - severe_pen, 0.0, 100.0))

    # 3. Tactical & Positional Compatibility Pillar (15%)
    tactical_pillar = float(np.clip(np.mean([e["compat_points"] for e in evs]), 0.0, 100.0))

    # 4. Age Sustainability & Resale Upside Pillar (10%)
    if 23.0 <= avg_age <= 26.5:
        age_base = 94.0
    elif avg_age < 23.0:
        age_base = max(62.0, 94.0 - (23.0 - avg_age) * 6.0)
    else:
        age_base = max(22.0, 94.0 - (avg_age - 26.5) * 11.0)
    u23_bonus = min(6.0, (u23_cnt / filled_cnt) * 20.0)
    age_pillar = float(np.clip(age_base + u23_bonus, 0.0, 100.0))

    # 5. Squad Balance, TFF Domestic Readiness & Value Efficiency Pillar (10%)
    val_ratio = total_fv / max(total_mv, 1.0)
    ratio_score = float(np.clip(50.0 + (val_ratio - 1.0) * 65.0, 15.0, 100.0))
    foreign_share = foreign_cnt / filled_cnt
    tff_score = 100.0 if foreign_share <= (9.0 / 11.0 + 1e-6) else max(45.0, 100.0 - (foreign_share - 9.0 / 11.0) * 220.0)
    balance_pillar = float(np.clip(0.60 * ratio_score + 0.40 * tff_score, 0.0, 100.0))

    pillars = [
        {"key": "perf", "label_tr": "Saha İçi Performans", "weight": 0.35, "score": round(perf_pillar, 1)},
        {"key": "financial", "label_tr": "Finansal Sağlık (Anomali)", "weight": 0.30, "score": round(financial_pillar, 1)},
        {"key": "tactical", "label_tr": "Taktik & Mevki Uyumu", "weight": 0.15, "score": round(tactical_pillar, 1)},
        {"key": "age", "label_tr": "Yaş & Sürdürülebilirlik", "weight": 0.10, "score": round(age_pillar, 1)},
        {"key": "balance", "label_tr": "Maliyet Verimliliği & TFF", "weight": 0.10, "score": round(balance_pillar, 1)},
    ]

    quality_score = float(sum(p["weight"] * p["score"] for p in pillars))
    overall_score = round(quality_score, 1)
    grade, verdict, g_color = _grade_from_score(overall_score, filled_cnt)
    if filled_cnt < bp.squad_size:
        verdict = f"{verdict} (Taslak: {filled_cnt}/{bp.squad_size} mevki dolu)"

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


@st.dialog("➕ Mevki İçin Oyuncu Seç", width="large")
def _open_slot_picker_dialog(
    slot: TacticalSlot,
    pool_df: pd.DataFrame,
    current_assignments: dict[str, int],
) -> None:
    """Modal searchable player picker with structured 2-row filter bar & scouting dossier preview."""
    current_pid = current_assignments.get(slot.slot_id)
    taken_other_pids = {
        int(pid) for sid, pid in current_assignments.items() if sid != slot.slot_id and pid is not None
    }

    pref_str = ", ".join(sorted(slot.preferred_tm_sub_positions))
    st.markdown(
        f'<div class="telemetry-bar" style="margin-bottom:0.65rem;">'
        f'<span class="badge-cyan">{html.escape(slot.label)} ({html.escape(slot.position_group)})</span>'
        f'<span style="color:#94A3B8;font-size:0.81rem;">Önerilen roller: <b style="color:#E2E8F0;">{html.escape(pref_str)}</b></span>'
        "</div>",
        unsafe_allow_html=True,
    )

    # Row 1: Filter Controls aligned cleanly along bottom baseline
    f1, f2, f3 = st.columns([1.05, 1.05, 1.15], vertical_alignment="bottom")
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
                "market_value_eur": "Piyasa Değeri (Yüksek→Düşük)",
                "perf_score_0_100": "Performans Skoru (0–100)",
                "delta_v_eur": "En Yüksek Fırsat (ΔV)",
                "player_name": "İsme Göre (A→Z)",
            }[k],
            key=f"dlg_sort_{slot.slot_id}",
        )
    with f3:
        pos_only = st.checkbox(
            "Yalnızca bu mevkiye uygun oyuncular",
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
        st.warning("Bu filtreyle eşleşen oyuncu bulunamadı. 'Yalnızca bu mevkiye uygun oyuncular' veya lig filtresini gevşetin.")
        return

    ascending = sort_by == "player_name"
    cand = cand.sort_values(by=sort_by, ascending=ascending).reset_index(drop=True)

    label_to_pid: dict[str, int] = {}
    labels_list: list[str] = []
    default_idx = 0

    for idx, r in enumerate(cand.itertuples(index=False)):
        pid = int(r.player_id)
        _, emoji, _, _ = _anomaly_visual_meta(str(getattr(r, "anomaly_class", "")), float(r.fark_log))
        lbl = (
            f"{emoji} {r.player_name} — {r.club_name} ({r.league_id} · {r.canonical_sub_pos}) | "
            f"V: {fmt_eur_m(r.market_value_eur, False, 1)} · ΔV: {fmt_eur_m(r.delta_v_eur, True, 1)} · "
            f"P: {float(r.perf_score_0_100):.0f}"
        )
        if lbl in label_to_pid:
            lbl = f"{lbl} [#{pid}]"
        label_to_pid[lbl] = pid
        labels_list.append(lbl)
        if current_pid is not None and pid == int(current_pid):
            default_idx = idx

    # Row 2: Searchable Player Picker
    opt_sig = hashlib.md5(f"{slot.slot_id}|{pos_only}|{sel_league}|{sort_by}|{len(labels_list)}".encode()).hexdigest()[:10]
    chosen_lbl = st.selectbox(
        f"Oyuncu adını veya kulübünü yazıp seçin ({len(labels_list):,} aday):",
        options=labels_list,
        index=default_idx,
        key=f"dlg_player_pick_{opt_sig}",
    )
    if chosen_lbl not in label_to_pid:
        chosen_lbl = labels_list[0]
    chosen_pid = label_to_pid[chosen_lbl]
    p_row = cand[cand["player_id"] == chosen_pid].iloc[0]

    # Rich candidate scouting preview card
    _, p_emoji, p_anom_tr, _ = _anomaly_visual_meta(str(p_row.get("anomaly_class", "")), float(p_row["fark_log"]))
    p_compat = int(p_row["_compat"])
    _, compat_tr = _COMPAT_SCORE_MAP[p_compat]
    badge_cls = "badge-emerald" if p_emoji == "🟢" else ("badge-coral" if p_emoji == "🔴" else "badge-gold")
    compat_cls = "badge-emerald" if p_compat >= 2 else ("badge-gold" if p_compat == 1 else "badge-coral")

    with st.container(border=True):
        preview_html = (
            '<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.55rem;">'
            "<div>"
            f'<div style="font-size:1.05rem;font-weight:800;color:#F8FAFC;">{html.escape(str(p_row["player_name"]))}</div>'
            f'<div style="font-size:0.79rem;color:#94A3B8;">{html.escape(str(p_row["club_name"]))} · '
            f'{html.escape(str(p_row["league_id"]))} · {html.escape(str(p_row.get("canonical_sub_pos", "")))}</div>'
            "</div>"
            '<div style="display:flex;flex-wrap:wrap;gap:0.35rem;">'
            f'<span class="{badge_cls}">{p_emoji} {p_anom_tr} (z={float(p_row.get("anomaly_z_score", 0.0)):+.2f})</span>'
            f'<span class="{compat_cls}">Mevki Uyumu: {compat_tr}</span>'
            "</div>"
            "</div>"
        )
        st.markdown(preview_html, unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4, gap="small")
        m1.metric("Güncel Piyasa (V)", fmt_eur_m(float(p_row["market_value_eur"])))
        m2.metric(
            "ML Adil Değer (V̂)",
            fmt_eur_m(float(p_row["fair_value_eur"])),
            fmt_eur_m(float(p_row["delta_v_eur"]), signed=True),
        )
        m3.metric("Performans (0–100)", f"{float(p_row['perf_score_0_100']):.1f}")
        ovr_val = float(p_row["ovr"]) if pd.notna(p_row.get("ovr")) else None
        m4.metric("Yaş / OVR", f"{float(p_row['age_at_snapshot']):.1f} y", f"OVR: {ovr_val:.0f}" if ovr_val else "—")

    b1, b2 = st.columns([1.45, 1.0], gap="small")
    with b1:
        if st.button(f"✅ {slot.label} Pozisyonuna Ekle", type="primary", width="stretch", key=f"dlg_confirm_{slot.slot_id}"):
            slots_state = dict(st.session_state.get("custom_squad_slots", {}))
            slots_state[slot.slot_id] = int(chosen_pid)
            st.session_state["custom_squad_slots"] = slots_state
            st.session_state["custom_squad_inspected_slot"] = slot.slot_id
            st.session_state.pop("custom_squad_ai_duel", None)
            st.rerun()
    with b2:
        if current_pid is not None:
            if st.button("🗑️ Pozisyonu Boşalt", width="stretch", key=f"dlg_clear_{slot.slot_id}"):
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
    """Render interactive Custom Squad Builder with SVG Gauge, '+' tactical pad, & AI Duel Scorecard."""
    render_section_header(
        title="🧩 Kendi Kadronu Kur, Anomali Denetle & Genel Skorunu Ölç",
        eyebrow="İNTERAKTİF KADRO LABORATUVARI",
        subtitle=(
            "Sahadaki herhangi bir <b>➕</b> mevki butonuna tıklayarak 6 ligdeki (Big-5 + Trendyol Süper Lig) "
            "oyunculardan adıyla arama yapıp kadronuza ekleyin. Sistem her oyuncuyu Stage 2 ML anomali "
            "modeliyle renk kodlar (<b>🟢 Fırsat</b>, <b>🟡 Adil</b>, <b>🔴 Şişkin/Sıkıntılı</b>) ve anlık <b>Overall Kadro Skoru</b> hesaplar."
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

    # Top Control Strip inside a crisp bordered toolbar with bottom vertical alignment
    with st.container(border=True):
        ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns(
            [1.28, 1.22, 1.0, 1.0, 0.78],
            gap="small",
            vertical_alignment="bottom",
        )

        with ctrl1:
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

        with ctrl2:
            pool_mode = st.selectbox(
                "Oyuncu Arama Havuzu",
                options=["500min", "900min"] if scored_500 is not None else ["900min"],
                format_func=lambda c: (
                    f"Geniş Havuz (≥500 dk · {len(scored_500):,} oyuncu)"
                    if c == "500min" and scored_500 is not None
                    else f"Birincil Havuz (≥900 dk · {len(scored_900):,} oyuncu)"
                ),
                key="builder_pool_mode",
            )

        active_pool = scored_500 if (pool_mode == "500min" and scored_500 is not None) else scored_900
        active_shap = shap_500 if (pool_mode == "500min" and shap_500 is not None) else shap_900

        with ctrl3:
            if st.button("✨ ILP 11'ini Yükle", width="stretch", key="btn_load_ilp_preset"):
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

        with ctrl4:
            if st.button("🇹🇷 Süper Lig 11", width="stretch", key="btn_load_tr1_preset"):
                st.session_state["custom_squad_slots"] = _build_preset_squad(
                    formation=formation,
                    pool_df=active_pool,
                    league_filter="TR1",
                    sort_col="market_value_eur",
                )
                st.session_state.pop("custom_squad_ai_duel", None)
                st.rerun()

        with ctrl5:
            if st.button("🗑️ Temizle", width="stretch", key="btn_clear_custom_squad"):
                st.session_state["custom_squad_slots"] = {}
                st.session_state.pop("custom_squad_ai_duel", None)
                st.rerun()

    blueprint = get_formation_blueprint(formation)
    slot_by_id = {s.slot_id: s for s in blueprint.slots}
    assignments: dict[str, int] = dict(st.session_state.get("custom_squad_slots", {}))
    eval_rep = evaluate_custom_squad(formation, assignments, active_pool)

    # 1. Signature SVG Circular Radial Gauge Hero Card + Proportional Health Bar (single-line zero-indent HTML)
    score_val = float(eval_rep["overall_score"])
    grade = str(eval_rep["grade"])
    g_col = str(eval_rep["grade_color"])
    counts = eval_rep["counts"]
    totals = eval_rep["totals"]
    target_cnt = max(1, int(eval_rep["target_count"]))
    filled_cnt = int(eval_rep["filled_count"])

    circumference = 2.0 * math.pi * 38.0
    dash_offset = circumference * (1.0 - max(0.0, min(100.0, score_val)) / 100.0)

    pct_g = (counts["undervalued"] / target_cnt) * 100.0
    pct_a = (counts["fair"] / target_cnt) * 100.0
    pct_r = (counts["overvalued"] / target_cnt) * 100.0

    oop_badge = (
        f'<span class="badge-coral">⚠ {counts["out_of_position"]} Mevki Dışı</span>'
        if counts["out_of_position"]
        else ""
    )
    dv_color = ACCENT_EMERALD if totals["delta_v_eur"] >= 0 else ACCENT_CORAL

    svg_gauge = (
        '<div class="gauge-wrap">'
        '<svg width="92" height="92" viewBox="0 0 92 92">'
        '<circle cx="46" cy="46" r="38" fill="rgba(6,10,19,0.72)" stroke="rgba(148,163,184,0.16)" stroke-width="7"/>'
        f'<circle cx="46" cy="46" r="38" fill="none" stroke="{g_col}" stroke-width="7" stroke-linecap="round" '
        f'stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{dash_offset:.2f}" transform="rotate(-90 46 46)"/>'
        "</svg>"
        '<div class="gauge-center">'
        f'<div class="mono-num" style="font-size:1.58rem;font-weight:800;color:{g_col};line-height:1.0;">{score_val:.0f}</div>'
        '<div class="mono-num" style="font-size:0.64rem;color:#94A3B8;font-weight:700;margin-top:0.12rem;">/ 100</div>'
        "</div>"
        "</div>"
    )

    health_bar_html = (
        '<div class="health-bar-track">'
        f'<div class="health-seg-green" style="width:{pct_g:.1f}%;"></div>'
        f'<div class="health-seg-amber" style="width:{pct_a:.1f}%;"></div>'
        f'<div class="health-seg-red" style="width:{pct_r:.1f}%;"></div>'
        "</div>"
    )

    hero_html = (
        '<div class="overall-hero">'
        '<div class="overall-left">'
        f"{svg_gauge}"
        '<div style="flex:1;min-width:210px;">'
        '<div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;">'
        '<span style="font-size:0.72rem;text-transform:uppercase;letter-spacing:0.08em;color:#94A3B8;font-weight:800;">'
        f"OVERALL KADRO SKORU ({filled_cnt}/{target_cnt} MEVKİ)"
        "</span>"
        f'<span class="grade-pill" style="background:rgba(15,24,43,0.9);color:{g_col};border:1px solid {g_col};">NOT: {html.escape(grade)}</span>'
        "</div>"
        f'<div style="font-size:1.12rem;font-weight:800;color:#F8FAFC;margin-top:0.2rem;">{html.escape(str(eval_rep["verdict_tr"]))}</div>'
        f"{health_bar_html}"
        '<div style="display:flex;flex-wrap:wrap;gap:0.38rem;">'
        f'<span class="badge-emerald">🟢 {counts["undervalued"]} Fırsat</span>'
        f'<span class="badge-gold">🟡 {counts["fair"]} Adil</span>'
        f'<span class="badge-coral">🔴 {counts["overvalued"]} Sıkıntılı</span>'
        f"{oop_badge}"
        "</div>"
        "</div>"
        "</div>"
        '<div style="text-align:right;min-width:210px;">'
        '<div style="font-size:0.72rem;color:#94A3B8;text-transform:uppercase;letter-spacing:0.06em;font-weight:700;">Net Finansal Fırsat / Risk (∑ΔV)</div>'
        f'<div class="mono-num" style="font-size:1.62rem;font-weight:800;color:{dv_color};line-height:1.15;margin-top:0.12rem;">{fmt_eur_m(totals["delta_v_eur"], signed=True)}</div>'
        f'<div class="mono-num" style="font-size:0.78rem;color:#CBD5E1;margin-top:0.18rem;">Piyasa ∑V: {fmt_eur_m(totals["market_value_eur"])} · Adil ∑V̂: {fmt_eur_m(totals["fair_value_eur"])}</div>'
        "</div>"
        "</div>"
    )
    st.markdown(hero_html, unsafe_allow_html=True)

    # 2. Compact 4-Card KPI Strip (shown once >= 1 player selected)
    if filled_cnt > 0:
        render_kpi_cards(
            [
                {
                    "label": "Toplam Maliyet (V + Tahmini Maaş*)",
                    "value": fmt_eur_m(totals["total_cost_eur"]),
                    "sub": f"Bonservis: {fmt_eur_m(totals['market_value_eur'])} · Maaş*: {fmt_eur_m(totals['annual_wage_eur'])}",
                    "tone": "muted",
                    "accent": "cyan",
                },
                {
                    "label": "Ortalama Performans & OVR",
                    "value": f"{totals['avg_perf']:.1f} / 100",
                    "sub": f"Ort. EA FC25 OVR: {totals['avg_ovr']:.1f}" if totals["avg_ovr"] > 0 else "FC25 OVR —",
                    "tone": "pos" if totals["avg_perf"] >= 68.0 else "muted",
                    "accent": "pos" if totals["avg_perf"] >= 68.0 else "gold",
                },
                {
                    "label": "Ortalama Yaş & U23 Payı",
                    "value": f"{totals['avg_age']:.2f} yaş",
                    "sub": f"U23 Oyuncu: {totals['u23_count']} · Ort. Log Fark: {totals['avg_fark_log']:+.3f}",
                    "tone": "pos" if 22.5 <= totals["avg_age"] <= 27.0 else "neg",
                    "accent": "pos" if 22.5 <= totals["avg_age"] <= 27.0 else "neg",
                },
                {
                    "label": "Yabancı / Yerli (TFF)",
                    "value": f"{totals['foreign_count']} Yabancı / {totals['turkish_count']} TR",
                    "sub": "Sürdürülebilir XI hedefi ≤ 9 yabancı",
                    "tone": "pos" if totals["foreign_count"] <= 9 else "neg",
                    "accent": "pos" if totals["foreign_count"] <= 9 else "neg",
                },
            ]
        )

    # 3. Flagged / Problematic Players Alert Banner
    flagged = eval_rep["flagged_players"]
    if flagged:
        bullets = "".join(
            f"<li><b>{e['status_emoji']} {html.escape(e['slot_label'])} — {html.escape(e['player_name'])} "
            f"({html.escape(e['club_name'])})</b>: {html.escape(' · '.join(e['risk_reasons']))}</li>"
            for e in flagged
        )
        risk_html = (
            '<div class="risk-alert-card">'
            f"<strong>🚨 Anomali & Risk Denetimi — Dikkat Edilmesi Gereken {len(flagged)} Oyuncu Tespit Edildi</strong>"
            f'<ul style="margin:0.4rem 0 0 0;padding-left:1.25rem;font-size:0.84rem;">{bullets}</ul>'
            "</div>"
        )
        st.markdown(risk_html, unsafe_allow_html=True)

    # 4. Main Split Hero: Left = Broadcast mplsoccer Pitch | Right = Mini-Pitch Tactical Pad + Pillar Score + AI Duel
    col_pitch, col_pad = st.columns([1.14, 1.06], gap="large")

    filled_slots = [s.slot_id for s in blueprint.slots if s.slot_id in eval_rep["slot_evaluations"]]
    inspected_slot_id = st.session_state.get("custom_squad_inspected_slot")
    if inspected_slot_id not in eval_rep["slot_evaluations"]:
        inspected_slot_id = filled_slots[0] if filled_slots else None

    with col_pad:
        with st.container(border=True):
            render_section_header(
                title="➕ Taktik Diziliş Seçici",
                eyebrow=f"MİNİ SAHA KONTROLÜ · {formation}",
            )
            st.markdown(
                '<div class="pitch-pad-header">'
                "Boş mevkideki <b>➕</b> butonuna veya dolu oyuncuya tıklayarak açılan pencereden isim yazıp seçim yapın. "
                "<b>🟢 Fırsat</b> · <b>🟡 Adil</b> · <b>🔴 Şişkin/Sıkıntılı</b>"
                "</div>",
                unsafe_allow_html=True,
            )

            rows_layout = FORMATION_ROWS.get(formation, [[s.slot_id for s in blueprint.slots]])
            zone_labels = FORMATION_ZONE_LABELS.get(formation, [""] * len(rows_layout))

            for r_idx, row_sids in enumerate(rows_layout):
                z_lbl = zone_labels[r_idx] if r_idx < len(zone_labels) else ""
                if z_lbl:
                    st.markdown(f'<div class="zone-eyebrow">{html.escape(z_lbl)}</div>', unsafe_allow_html=True)

                n_cols = len(row_sids)
                if n_cols == 1:
                    _, center_col, _ = st.columns([1.0, 1.4, 1.0])
                    btn_cols = [center_col]
                elif n_cols == 2:
                    _, c_l, c_r, _ = st.columns([0.55, 1.25, 1.25, 0.55])
                    btn_cols = [c_l, c_r]
                else:
                    btn_cols = st.columns(n_cols, gap="small")

                for col_obj, sid in zip(btn_cols, row_sids):
                    slot_obj = slot_by_id.get(sid)
                    if slot_obj is None:
                        continue
                    ev = eval_rep["slot_evaluations"].get(sid)
                    with col_obj:
                        if ev is None:
                            btn_label = f"➕ {slot_obj.label}"
                            btn_help = f"{slot_obj.label} ({slot_obj.position_group}) pozisyonuna oyuncu ekle"
                        else:
                            oop_mark = " ⚠" if ev["compat_score"] == 0 else ""
                            btn_label = f"{ev['status_emoji']} {slot_obj.label}: {_short_btn_name(ev['player_name'])}{oop_mark}"
                            btn_help = (
                                f"{ev['player_name']} ({ev['club_name']}) | {ev['anomaly_label_tr']} | "
                                f"V: {fmt_eur_m(ev['market_value_eur'])} · ΔV: {fmt_eur_m(ev['delta_v_eur'], True)} · "
                                f"Perf: {ev['perf_score']:.1f} — Değiştirmek için tıklayın"
                            )
                        if st.button(
                            btn_label,
                            key=f"slot_btn_{formation}_{r_idx}_{sid}",
                            help=btn_help,
                            width="stretch",
                        ):
                            _open_slot_picker_dialog(slot_obj, active_pool, assignments)

        # Overall Score Pillar Breakdown + AI 0-1 ILP Head-to-Head Duel
        if filled_cnt > 0:
            with st.container(border=True):
                st.plotly_chart(
                    build_custom_squad_score_chart(eval_rep),
                    width="stretch",
                    config={"displayModeBar": False},
                )

                if eval_rep["is_complete"] and optimizer is not None:
                    if st.button(
                        f"⚡ Aynı Bütçeyle ({fmt_eur_m(totals['total_cost_eur'])}) AI (0-1 ILP) ile Yarıştır",
                        type="primary",
                        width="stretch",
                        key="btn_ai_duel_custom",
                    ):
                        with st.spinner("0-1 ILP aynı bütçe ve dizilişle rakip AI kadrosunu hesaplıyor..."):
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
                        diff_cls = "badge-emerald" if diff_score >= 0 else "badge-coral"
                        u_dv_col = ACCENT_EMERALD if totals["delta_v_eur"] >= 0 else ACCENT_CORAL
                        ai_dv_col = ACCENT_EMERALD if ai_ev["totals"]["delta_v_eur"] >= 0 else ACCENT_CORAL

                        duel_html = (
                            '<div class="duel-wrap">'
                            '<div class="duel-head">'
                            f'<div style="font-size:0.86rem;font-weight:800;color:#F8FAFC;">⚔️ Head-to-Head Bütçe Düellosu ({fmt_eur_m(duel_data["budget_eur"])} · {html.escape(formation)})</div>'
                            f'<span class="{diff_cls} mono-num">Fark: {diff_score:+.1f} puan</span>'
                            "</div>"
                            '<div class="duel-grid">'
                            # Left: User Squad Card
                            '<div class="duel-card duel-card-user">'
                            '<div style="font-size:0.70rem;font-weight:800;letter-spacing:0.08em;color:#38BDF8;text-transform:uppercase;margin-bottom:0.35rem;">SENİN KADRON</div>'
                            f'<div class="mono-num" style="font-size:1.38rem;font-weight:800;color:#F8FAFC;margin-bottom:0.45rem;">{eval_rep["overall_score"]:.1f} <span style="font-size:0.78rem;color:#94A3B8;">/ 100 ({html.escape(eval_rep["grade"])})</span></div>'
                            f'<div class="duel-row"><span style="color:#94A3B8;">Net ∑ΔV</span><b class="mono-num" style="color:{u_dv_col};">{fmt_eur_m(totals["delta_v_eur"], True)}</b></div>'
                            f'<div class="duel-row"><span style="color:#94A3B8;">Ort. Perf</span><b class="mono-num" style="color:#F8FAFC;">{totals["avg_perf"]:.1f} / 100</b></div>'
                            f'<div class="duel-row"><span style="color:#94A3B8;">Sıkıntılı</span><b class="mono-num" style="color:{"#F43F5E" if counts["overvalued"] > 0 else "#10B981"};">{counts["overvalued"]} oyuncu</b></div>'
                            "</div>"
                            # Right: 0-1 ILP AI Card
                            '<div class="duel-card duel-card-ai">'
                            '<div style="font-size:0.70rem;font-weight:800;letter-spacing:0.08em;color:#10B981;text-transform:uppercase;margin-bottom:0.35rem;">0-1 ILP YAPAY ZEKA</div>'
                            f'<div class="mono-num" style="font-size:1.38rem;font-weight:800;color:#34D399;margin-bottom:0.45rem;">{ai_ev["overall_score"]:.1f} <span style="font-size:0.78rem;color:#94A3B8;">/ 100 ({html.escape(ai_ev["grade"])})</span></div>'
                            f'<div class="duel-row"><span style="color:#94A3B8;">Net ∑ΔV</span><b class="mono-num" style="color:{ai_dv_col};">{fmt_eur_m(ai_ev["totals"]["delta_v_eur"], True)}</b></div>'
                            f'<div class="duel-row"><span style="color:#94A3B8;">Ort. Perf</span><b class="mono-num" style="color:#F8FAFC;">{ai_ev["totals"]["avg_perf"]:.1f} / 100</b></div>'
                            f'<div class="duel-row"><span style="color:#94A3B8;">Sıkıntılı</span><b class="mono-num" style="color:{"#F43F5E" if ai_ev["counts"]["overvalued"] > 0 else "#10B981"};">{ai_ev["counts"]["overvalued"]} oyuncu</b></div>'
                            "</div>"
                            "</div>"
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

    # 5. Selected Player Deep-Dive (Radar + Local LMDI SHAP)
    if filled_slots:
        with st.container(border=True):
            render_section_header(
                title="🔍 Kurduğun Kadrodan Oyuncu Derin Analizi",
                eyebrow="6 EKSENLİ RADAR & YEREL LMDI SHAP",
            )
            insp_labels = [
                f"{eval_rep['slot_evaluations'][sid]['status_emoji']} {sid} — "
                f"{eval_rep['slot_evaluations'][sid]['player_name']} "
                f"({eval_rep['slot_evaluations'][sid]['club_name']}) | "
                f"ΔV: {fmt_eur_m(eval_rep['slot_evaluations'][sid]['delta_v_eur'], True, 1)}"
                for sid in filled_slots
            ]
            insp_sig = hashlib.md5("\n".join(insp_labels).encode("utf-8")).hexdigest()[:12]
            def_i = filled_slots.index(inspected_slot_id) if inspected_slot_id in filled_slots else 0
            chosen_insp_lbl = st.selectbox(
                "Kadronuzdan incelemek istediğiniz oyuncuyu seçin:",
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
                render_player_dossier_header(
                    player_name=chosen_ev["player_name"],
                    club_name=chosen_ev["club_name"],
                    league_id=chosen_ev["league_id"],
                    position_label=f"{chosen_ev['position_group']} · {chosen_ev['canonical_sub_pos']}",
                    age=chosen_ev["age"],
                    delta_v_eur=chosen_ev["delta_v_eur"],
                    anomaly_class=chosen_ev["anomaly_class"],
                    ci_low_eur=ci_lo,
                    ci_high_eur=ci_hi,
                    slot_badge=f"Mevki: {chosen_ev['slot_label']} ({chosen_ev['compat_label_tr']})",
                    is_turkish=chosen_ev["is_foreign_tr"] == 0,
                )

                r_col, s_col = st.columns([1.0, 1.35], gap="large")
                with r_col:
                    st.plotly_chart(
                        build_player_radar_chart(
                            chosen_ev["player_name"],
                            compute_player_radar_profile(active_pool, p_row),
                        ),
                        width="stretch",
                        config={"displayModeBar": False},
                    )
                with s_col:
                    loc_shap = extract_player_local_shap(active_shap, chosen_ev["player_id"], top_n=8)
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
                            config={"displayModeBar": False},
                        )
                    else:
                        st.info("Bu oyuncu için yerel SHAP matrisi mevcut değil.")

        # 6. Full Custom Squad Audit Table + CSV Export
        with st.container(border=True):
            render_section_header(
                title="📋 Kurduğun Kadronun Detaylı Anomali & Puanlama Tablosu",
                eyebrow="11 MEVKİ DENETİM RAPORU",
            )
            table_rows = []
            for slot in blueprint.slots:
                ev = eval_rep["slot_evaluations"].get(slot.slot_id)
                if ev is None:
                    table_rows.append(
                        {
                            "Mevki": slot.label,
                            "Durum": "➕ Boş",
                            "Oyuncu": "— Seçilmedi —",
                            "Kulüp": "—",
                            "Lig": "—",
                            "Mevki Uyumu": "—",
                            "Yaş": None,
                            "Piyasa V (€M)": None,
                            "Adil Değer V̂ (€M)": None,
                            "Fırsat/Risk ΔV (€M)": None,
                            "Fark (Log)": None,
                            "Perf (0–100)": None,
                            "OVR": None,
                        }
                    )
                else:
                    table_rows.append(
                        {
                            "Mevki": slot.label,
                            "Durum": f"{ev['status_emoji']} {ev['anomaly_label_tr']}",
                            "Oyuncu": ev["player_name"],
                            "Kulüp": ev["club_name"],
                            "Lig": ev["league_id"],
                            "Mevki Uyumu": ev["compat_label_tr"],
                            "Yaş": round(ev["age"], 1),
                            "Piyasa V (€M)": round(ev["market_value_eur"] / 1e6, 2),
                            "Adil Değer V̂ (€M)": round(ev["fair_value_eur"] / 1e6, 2),
                            "Fırsat/Risk ΔV (€M)": round(ev["delta_v_eur"] / 1e6, 2),
                            "Fark (Log)": round(ev["fark_log"], 3),
                            "Perf (0–100)": round(ev["perf_score"], 1),
                            "OVR": round(ev["ovr"], 0) if ev["ovr"] is not None else None,
                        }
                    )
            audit_df = pd.DataFrame(table_rows)
            st.dataframe(
                audit_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Yaş": st.column_config.NumberColumn("Yaş", format="%.1f"),
                    "Piyasa V (€M)": st.column_config.NumberColumn("Piyasa V (€M)", format="€%.2fM"),
                    "Adil Değer V̂ (€M)": st.column_config.NumberColumn("Adil Değer V̂ (€M)", format="€%.2fM"),
                    "Fırsat/Risk ΔV (€M)": st.column_config.NumberColumn("Fırsat/Risk ΔV (€M)", format="€%.2fM"),
                    "Fark (Log)": st.column_config.NumberColumn("Fark (Log)", format="%.3f"),
                    "Perf (0–100)": st.column_config.ProgressColumn(
                        "Perf (0–100)", min_value=0, max_value=100, format="%.1f"
                    ),
                    "OVR": st.column_config.NumberColumn("OVR", format="%.0f"),
                },
            )
            st.download_button(
                "⬇ Kendi Kadromu CSV İndir",
                data=audit_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"kendi_kadrom_{formation}_skor_{int(round(score_val))}.csv",
                mime="text/csv",
                key="dl_custom_squad_csv",
            )
