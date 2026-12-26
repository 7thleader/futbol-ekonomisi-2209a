"""Tab 1: Optimum Kadro & Saha Planlayıcısı — Broadcast Sports-Analytics Decision Workspace."""

from __future__ import annotations

import hashlib
import html
import json

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from app.charts import build_local_shap_chart, build_player_radar_chart
from app.data_loader import compute_player_radar_profile, extract_player_local_shap
from app.pitch_viz import render_tactical_pitch
from app.styles import (
    fmt_eur_m,
    render_kpi_cards,
    render_player_dossier_header,
    render_section_header,
)
from src.optimization.schemas import SquadOptimizationRequest, SquadOptimizationResult

_UI_REV = "2026-12-26-ux1"


def _active_filter_summary(req: SquadOptimizationRequest) -> str:
    """Build compact telemetry summary of active quality & realism filters."""
    parts: list[str] = []
    if req.min_player_perf > 0:
        parts.append(f"Barbell ≥{req.min_player_perf:.0f}")
    else:
        parts.append("Barbell Kapalı")

    if req.min_player_market_value_eur and req.min_player_market_value_eur > 0:
        parts.append(f"Min €{req.min_player_market_value_eur / 1e6:.1f}M")
    else:
        parts.append("Tüm Değerler")

    if req.min_club_rank_pct is not None:
        top_pct = int(round((1.0 - float(req.min_club_rank_pct)) * 100))
        parts.append(f"İlk %{top_pct}")
    else:
        parts.append("Tüm Kulüpler")

    if req.max_contract_months is not None:
        parts.append(f"Sözleşme ≤{int(req.max_contract_months)}ay")
    return " · ".join(parts)


def render_tab_optimizer(
    scored_df: pd.DataFrame,
    shap_df: pd.DataFrame | None,
    result: SquadOptimizationResult,
    request: SquadOptimizationRequest,
) -> None:
    """Render Tab 1 hero dashboard: Telemetry bar, KPI strip, broadcast pitch, Player Dossier & Squad Tables."""
    # 1. Active Constraints & Solver Verification Telemetry Ribbon
    badge_html: list[str] = []
    if result.status == "OPTIMAL":
        badge_html.append('<span class="badge-emerald">✓ KÜRESEL OPTİMUM (SLACK = 0)</span>')
    elif result.status == "OPTIMAL_WITH_SLACK":
        badge_html.append('<span class="badge-coral">⚠ ESNEK SLACK ÇÖZÜMÜ (KISIT GEVŞETİLDİ)</span>')
    else:
        badge_html.append('<span class="badge-coral">✕ ÇÖZÜMSÜZ (INFEASIBLE)</span>')

    badge_html.append(
        f'<span class="badge-cyan mono-num">Çözücü: {html.escape(str(result.solver_used))} · {result.solve_time_ms:.0f} ms</span>'
    )
    if result.parity_report is not None:
        pr = result.parity_report
        p_cls = "badge-emerald" if pr.parity_passed else "badge-coral"
        badge_html.append(
            f'<span class="{p_cls} mono-num">PuLP ↔ OR-Tools: {pr.abs_diff:.1e} '
            f'(Jaccard {pr.jaccard_squad_overlap:.2f})</span>'
        )
    mode_lbl = (
        "Mod A: Saf Anomali (Slayt 15)"
        if result.objective_mode == "pure_anomaly"
        else (
            f"Mod B: Birleşik (w₁={request.w1_perf:.2f}, w₂={request.w2_anomaly:.2f})"
            if result.perf_metric_mode == "position_calibrated"
            else "Mod B0: Ham xG+xA Ablasyonu"
        )
    )
    badge_html.append(f'<span class="badge-gold">{html.escape(mode_lbl)}</span>')
    badge_html.append(
        f'<span class="badge-slate">Filtre: {html.escape(_active_filter_summary(request))}</span>'
    )
    st.markdown(f'<div class="telemetry-bar">{"".join(badge_html)}</div>', unsafe_allow_html=True)

    # 2. Infeasibility / Slack Warning Banner (if triggered)
    if result.status == "INFEASIBLE":
        st.error(f"**Kadro Kurulamadı:** {result.diagnostics_message}")
        return

    if not result.strict_feasible and result.slack_violations:
        bullet_lines = "".join(
            f"<li>{html.escape(str(v.turkish_message))}</li>" for v in result.slack_violations
        )
        slack_html = (
            '<div class="slack-banner">'
            "<strong>⚠ Sıkı Kısıt Uyarısı — Ceza Terimli Gevşek (Slack) B Planı Devrede</strong>"
            '<p style="margin:0.35rem 0 0.3rem 0;font-size:0.85rem;">'
            "Girdiğiniz kısıtlar aynı anda katı olarak sağlanamadı. Sistem çökmeden minimum sapmayla "
            "en yakın geçerli kadroyu üretti:"
            "</p>"
            f'<ul style="margin:0;padding-left:1.25rem;font-size:0.85rem;">{bullet_lines}</ul>'
            "</div>"
        )
        st.markdown(slack_html, unsafe_allow_html=True)

    # 3. Executive 5-Card KPI Strip
    cost_desc = (
        "Bonservis + UEFA Maaş Proksisi"
        if request.cost_mode == "transfer_plus_wage"
        else "Yalnızca Bonservis (V_i)"
    )
    budget_ok = result.total_cost_eur <= result.budget_eur + 1.0
    age_ok = result.avg_age <= request.max_avg_age + 0.01
    render_kpi_cards(
        [
            {
                "label": "Toplam Maliyet & Bütçe",
                "value": fmt_eur_m(result.total_cost_eur),
                "sub": f"Limit: {fmt_eur_m(result.budget_eur)} ({result.budget_utilization_pct:.1f}%) · {cost_desc}",
                "tone": "pos" if budget_ok else "neg",
                "accent": "pos" if budget_ok else "neg",
            },
            {
                "label": "Toplam ML Adil Değer (∑V̂)",
                "value": fmt_eur_m(result.total_fair_value_eur),
                "sub": f"Güncel Piyasa ∑V: {fmt_eur_m(result.total_market_value_eur)}",
                "tone": "muted",
                "accent": "cyan",
            },
            {
                "label": "Net Finansal Fırsat (∑ΔV)",
                "value": fmt_eur_m(result.total_delta_v_eur, signed=True),
                "sub": f"Ort. Log Fark: {result.avg_fark_log:+.3f} · Havuz: {result.candidate_pool_size:,}",
                "tone": "pos" if result.total_delta_v_eur >= 0 else "neg",
                "accent": "pos" if result.total_delta_v_eur >= 0 else "neg",
            },
            {
                "label": "Performans & Yaş Profili",
                "value": f"{result.avg_perf_score:.1f} / 100",
                "sub": f"Ort. Yaş: {result.avg_age:.2f} (Limit ≤ {request.max_avg_age:.1f})",
                "tone": "pos" if age_ok else "neg",
                "accent": "pos" if age_ok else "neg",
            },
            {
                "label": "Yabancı & Yerli Dengesi",
                "value": f"{result.foreign_count} Yabancı / {result.turkish_domestic_count} TR",
                "sub": f"23+ Yabancı: {result.foreign_over_23_count} · Kadro: {len(result.selected_players)} oyuncu",
                "tone": "muted",
                "accent": "gold",
            },
        ]
    )

    # 4. ILP vs Greedy Optimality Lift Banner
    if result.greedy_comparison is not None:
        gc = result.greedy_comparison
        lift_html = (
            '<div class="lift-banner">'
            "<strong>🏆 Matematiksel Optimizasyon Kazancı (0-1 ILP vs. Açgözlü / Greedy Sezgisel):</strong> "
            f'0-1 ILP amaç değeri <b class="mono-num">{gc.ilp_objective:.3f}</b>, '
            f'değer/maliyet yoğunluklu Açgözlü sezgisel <b class="mono-num">{gc.greedy_objective:.3f}</b> '
            f'({gc.greedy_selected_count} oyuncu, durum: <code>{html.escape(str(gc.greedy_status))}</code>) → '
            f'<b class="mono-num" style="color:#34D399;">{gc.pct_lift:+.1f}% optimizasyon artışı</b> '
            f'(Net ΔV: <span class="mono-num">{fmt_eur_m(result.total_delta_v_eur, True)}</span> vs. '
            f'<span class="mono-num">{fmt_eur_m(gc.greedy_total_delta_v_eur, True)}</span>).'
            "</div>"
        )
        st.markdown(lift_html, unsafe_allow_html=True)

    # 5. Main Split Hero: Left = Broadcast Stadium Pitch, Right = Bordered Player Dossier Inspector
    col_pitch, col_inspect = st.columns([1.22, 1.0], gap="large")

    slot_options = [
        f"{p.assigned_slot_label} — {p.player_name} ({p.club_name}) | ΔV: {fmt_eur_m(p.delta_v_eur, True, 1)}"
        for p in result.selected_players
    ]
    pid_list = [p.player_id for p in result.selected_players]

    if not slot_options:
        st.info("Bu kısıtlarla görüntülenecek seçili oyuncu bulunamadı.")
        return

    squad_sig = hashlib.md5("\n".join(slot_options).encode("utf-8")).hexdigest()[:12]
    prev_pid = st.session_state.get("optimizer_last_inspected_pid")
    default_idx = pid_list.index(prev_pid) if prev_pid in pid_list else 0

    with col_inspect:
        with st.container(border=True):
            render_section_header(
                title="🔍 Oyuncu Derin Analizi",
                eyebrow="YEREL XAI & 6 EKSENLİ RADAR",
            )
            sel_label = st.selectbox(
                "Sahadan veya kadrodan bir oyuncu seçin:",
                options=slot_options,
                index=default_idx,
                key=f"optimizer_inspected_player_{squad_sig}",
            )
            sel_idx = slot_options.index(sel_label) if sel_label in slot_options else default_idx
            inspected_slot = result.selected_players[sel_idx]
            inspected_pid = pid_list[sel_idx]
            st.session_state["optimizer_last_inspected_pid"] = inspected_pid

            p_rows = scored_df[scored_df["player_id"] == inspected_pid]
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
                anom_cls = str(p_row.get("anomaly_class", ""))

                render_player_dossier_header(
                    player_name=inspected_slot.player_name,
                    club_name=inspected_slot.club_name,
                    league_id=inspected_slot.league_id,
                    position_label=f"{inspected_slot.position_group} · {inspected_slot.canonical_sub_pos}",
                    age=inspected_slot.age_at_snapshot,
                    delta_v_eur=inspected_slot.delta_v_eur,
                    anomaly_class=anom_cls,
                    ci_low_eur=ci_lo,
                    ci_high_eur=ci_hi,
                    slot_badge=f"Slot: {inspected_slot.assigned_slot_label}",
                    is_turkish=inspected_slot.is_foreign_tr == 0,
                )

                c1, c2, c3 = st.columns(3, gap="small")
                c1.metric("Güncel TM (V)", fmt_eur_m(inspected_slot.market_value_eur))
                c2.metric(
                    "ML Adil Değer (V̂)",
                    fmt_eur_m(inspected_slot.fair_value_eur),
                    fmt_eur_m(inspected_slot.delta_v_eur, signed=True),
                )
                c3.metric(
                    "Performans & OVR",
                    f"{inspected_slot.perf_score_0_100:.1f}",
                    f"FC25 OVR: {inspected_slot.ovr:.0f}" if inspected_slot.ovr else "FC25 Eşleşmedi",
                )

                radar_prof = compute_player_radar_profile(scored_df, p_row)
                st.plotly_chart(
                    build_player_radar_chart(inspected_slot.player_name, radar_prof),
                    width="stretch",
                    config={"displayModeBar": False},
                )

                local_shap = extract_player_local_shap(shap_df, inspected_pid, top_n=8)
                if local_shap is not None:
                    st.plotly_chart(
                        build_local_shap_chart(
                            local_shap=local_shap,
                            player_name=inspected_slot.player_name,
                            actual_mv_eur=inspected_slot.market_value_eur,
                            ci_low_eur=ci_lo,
                            ci_high_eur=ci_hi,
                        ),
                        width="stretch",
                        config={"displayModeBar": False},
                    )
                else:
                    st.info("Bu oyuncu için yerel SHAP matrisi henüz yüklenmedi.")

    with col_pitch:
        with st.container(border=True):
            has_pitch_coords = any(p.pitch_x is not None for p in result.selected_players)
            if has_pitch_coords:
                fig_pitch = render_tactical_pitch(
                    result=result,
                    selected_player_id=inspected_pid,
                    cost_label="Bonservis+Maaş" if request.cost_mode == "transfer_plus_wage" else "Bonservis",
                )
                st.pyplot(fig_pitch, width="stretch")
                plt.close(fig_pitch)
            else:
                st.info(
                    f"**{result.formation}** şablonu transfer paketi / özel kadro modundadır; "
                    "seçilen oyuncular aşağıdaki detaylı kadro tablosunda listelenmektedir."
                )

    # 6. 25-Man Bench View (if squad_size == 25)
    bench_players = [p for p in result.selected_players if not p.is_starter]
    if bench_players:
        with st.container(border=True):
            render_section_header(
                title="🪑 25 Kişilik Kadro — Yedek Kulübesi & Rotasyon (14 Oyuncu)",
                eyebrow="ROTASYON DERİNLİĞİ",
            )
            bench_df = pd.DataFrame(
                [
                    {
                        "Rol": p.assigned_slot_label,
                        "Oyuncu": p.player_name,
                        "Kulüp": p.club_name,
                        "Lig": p.league_id,
                        "Yaş": round(float(p.age_at_snapshot), 1),
                        "Yabancı": "Yabancı" if p.is_foreign_tr == 1 else "Yerli (TR)",
                        "U23": "Evet" if p.is_u23 == 1 else "Hayır",
                        "Maliyet (€M)": round(p.total_cost_eur / 1e6, 2),
                        "Adil Değer (€M)": round(p.fair_value_eur / 1e6, 2),
                        "Fırsat ΔV (€M)": round(p.delta_v_eur / 1e6, 2),
                        "Perf (0–100)": round(float(p.perf_score_0_100), 1),
                    }
                    for p in bench_players
                ]
            )
            st.dataframe(
                bench_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Yaş": st.column_config.NumberColumn("Yaş", format="%.1f"),
                    "Maliyet (€M)": st.column_config.NumberColumn("Maliyet (€M)", format="€%.2fM"),
                    "Adil Değer (€M)": st.column_config.NumberColumn("Adil Değer (€M)", format="€%.2fM"),
                    "Fırsat ΔV (€M)": st.column_config.NumberColumn("Fırsat ΔV (€M)", format="€%.2fM"),
                    "Perf (0–100)": st.column_config.ProgressColumn(
                        "Perf (0–100)", min_value=0, max_value=100, format="%.1f"
                    ),
                },
            )

    # 7. Complete Optimal Squad Breakdown Table + Exports
    with st.container(border=True):
        render_section_header(
            title="📋 Optimum Kadro Finansal & Taktik Dökümü",
            eyebrow="TAM KADRO DENETİMİ & DIŞA AKTARIM",
        )
        squad_table = pd.DataFrame(
            [
                {
                    "Slot": p.assigned_slot_label,
                    "Durum": "İlk 11" if p.is_starter else "Yedek",
                    "Oyuncu": p.player_name,
                    "Kulüp": p.club_name,
                    "Lig": p.league_id,
                    "Mevki": p.position_group,
                    "Alt Mevki": p.canonical_sub_pos,
                    "Yaş": round(float(p.age_at_snapshot), 1),
                    "Statü": "Yerli (TR)" if p.is_foreign_tr == 0 else ("Yabancı U23" if p.is_u23 == 1 else "Yabancı 23+"),
                    "Piyasa V (€M)": round(p.market_value_eur / 1e6, 2),
                    "Tahmini Maaş* (€M)": round(p.annual_wage_eur / 1e6, 2),
                    "Toplam Maliyet (€M)": round(p.total_cost_eur / 1e6, 2),
                    "Adil Değer V̂ (€M)": round(p.fair_value_eur / 1e6, 2),
                    "Fırsat ΔV (€M)": round(p.delta_v_eur / 1e6, 2),
                    "Fark (Log)": round(float(p.fark_log), 3),
                    "Perf (0–100)": round(float(p.perf_score_0_100), 1),
                    "FC25 OVR": p.ovr,
                }
                for p in result.selected_players
            ]
        )
        st.dataframe(
            squad_table,
            width="stretch",
            hide_index=True,
            column_config={
                "Yaş": st.column_config.NumberColumn("Yaş", format="%.1f"),
                "Piyasa V (€M)": st.column_config.NumberColumn("Piyasa V (€M)", format="€%.2fM"),
                "Tahmini Maaş* (€M)": st.column_config.NumberColumn("Tahmini Maaş* (€M)", format="€%.2fM"),
                "Toplam Maliyet (€M)": st.column_config.NumberColumn("Toplam Maliyet (€M)", format="€%.2fM"),
                "Adil Değer V̂ (€M)": st.column_config.NumberColumn("Adil Değer V̂ (€M)", format="€%.2fM"),
                "Fırsat ΔV (€M)": st.column_config.NumberColumn("Fırsat ΔV (€M)", format="€%.2fM"),
                "Fark (Log)": st.column_config.NumberColumn("Fark (Log)", format="%.3f"),
                "Perf (0–100)": st.column_config.ProgressColumn(
                    "Perf (0–100)", min_value=0, max_value=100, format="%.1f"
                ),
                "FC25 OVR": st.column_config.NumberColumn("FC25 OVR", format="%.0f"),
            },
        )
        st.caption(
            "*Tahmini Maaş: UEFA Lig-Bazlı Tahmini Brüt Yıllık Maaş Proksisi (yalnızca ILP maliyet hesabında kullanılır; "
            "değerleme ML eğitiminde kesinlikle yer almaz)."
        )

        exp1, exp2, _ = st.columns([1.15, 1.45, 2.4])
        with exp1:
            st.download_button(
                "⬇ Kadroyu CSV İndir",
                data=squad_table.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"optimum_kadro_{result.formation}_{int(result.budget_eur/1e6)}M.csv",
                mime="text/csv",
                width="stretch",
            )
        with exp2:
            st.download_button(
                "⬇ Tam Çözüm Raporunu JSON İndir",
                data=json.dumps(result.model_dump(), indent=2, ensure_ascii=False).encode("utf-8"),
                file_name=f"optimum_kadro_{result.formation}_{int(result.budget_eur/1e6)}M.json",
                mime="application/json",
                width="stretch",
            )
