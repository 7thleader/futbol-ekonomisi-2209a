"""Tab 1: Optimum Kadro & Saha Planlayıcısı — Editorial Sports-Finance Decision Workspace."""

from __future__ import annotations

import hashlib
import html
import json

from app.pitch_viz import render_tactical_pitch

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from app.charts import PLOTLY_CONFIG, build_local_shap_chart, build_player_radar_chart
from app.data_loader import (
    POS_LABELS_TR,
    build_player_shap_commentary,
    compute_player_radar_profile,
    extract_player_local_shap,
    humanize_club_name,
    humanize_greedy_status_tr,
    humanize_league_name,
    humanize_sub_position_tr,
)
from app.styles import (
    fmt_eur_m,
    fmt_pct_tr,
    render_chart_guide,
    render_editorial_lead,
    render_kpi_cards,
    render_mobile_scroll_hint,
    render_player_dossier_header,
    render_section_header,
)
from src.optimization.schemas import SquadOptimizationRequest, SquadOptimizationResult

_UI_REV = "2026-12-27-human2"


def _active_filter_summary(req: SquadOptimizationRequest) -> str:
    """Build plain-Turkish summary of active quality & realism filters."""
    parts: list[str] = []
    if req.min_player_perf > 0:
        parts.append(f"Bireysel Perf ≥ {req.min_player_perf:.0f}")
    if req.min_player_market_value_eur and req.min_player_market_value_eur > 0:
        parts.append(f"Min. Değer €{req.min_player_market_value_eur / 1e6:.1f}M")
    if req.min_club_rank_pct is not None:
        top_pct = int(round((1.0 - float(req.min_club_rank_pct)) * 100))
        parts.append(f"Üst %{top_pct} Kulüpler")
    else:
        parts.append("Tüm Kulüpler")
    if req.max_contract_months is not None:
        parts.append(f"Sözleşme ≤ {int(req.max_contract_months)} ay")
    return " · ".join(parts)


def _strategy_summary_tr(result: SquadOptimizationResult, request: SquadOptimizationRequest) -> str:
    if result.objective_mode == "pure_anomaly":
        return "Yalnızca Değer Fırsatı"
    if result.perf_metric_mode == "baseline_xg_xa":
        return f"Gol/Asist Beklentisi Kıyas (%{int(round(request.w1_perf * 100))})"
    w1_p = int(round(request.w1_perf * 100))
    w2_p = 100 - w1_p
    return f"Dengeli (%{w1_p} Performans / %{w2_p} Fırsat)"


def _build_director_briefing(result: SquadOptimizationResult, request: SquadOptimizationRequest) -> str:
    """Generate a fluent 2-3 sentence Turkish sporting director summary live from solver output."""
    n_pl = len(result.selected_players)
    budget_txt = fmt_eur_m(result.budget_eur, False, 1)
    cost_txt = fmt_eur_m(result.total_cost_eur, False, 1)
    dv_eur = result.total_delta_v_eur
    dv_txt = fmt_eur_m(abs(dv_eur), False, 1)

    if dv_eur >= 0:
        val_phrase = (
            f"piyasa fiyatının <strong>{dv_txt} üzerinde</strong> gerçek değer ürettiği öngörülen "
            "fırsat oyuncularını bir araya getiriyor"
        )
    else:
        val_phrase = f"mevcut sıkı kısıtlar altında toplam {dv_txt} değerleme primiyle kurulabildi"

    s1 = (
        f"<strong>{html.escape(result.formation)}</strong> şablonu ve <strong>{budget_txt}</strong> bütçe "
        f"sınırı için seçilen bu {n_pl} oyuncu, <strong>{cost_txt}</strong> toplam maliyetle "
        f"(bütçe kullanımı: {fmt_pct_tr(result.budget_utilization_pct)}) {val_phrase}."
    )

    by_dv = sorted(result.selected_players, key=lambda p: p.delta_v_eur, reverse=True)
    top_finds = [p for p in by_dv[:2] if p.delta_v_eur > 0]
    tr_players = [p for p in result.selected_players if p.is_foreign_tr == 0]

    s2_parts: list[str] = []
    if len(top_finds) >= 2:
        p1, p2 = top_finds[0], top_finds[1]
        s2_parts.append(
            f"En yüksek değer avantajını <strong>{html.escape(p1.player_name)}</strong> "
            f"({html.escape(humanize_club_name(p1.club_name))}, {fmt_eur_m(p1.delta_v_eur, True, 1)}) ve "
            f"<strong>{html.escape(p2.player_name)}</strong> "
            f"({html.escape(humanize_club_name(p2.club_name))}, {fmt_eur_m(p2.delta_v_eur, True, 1)}) sağlıyor"
        )
    elif len(top_finds) == 1:
        p1 = top_finds[0]
        s2_parts.append(
            f"Öne çıkan fırsat tercihi <strong>{html.escape(p1.player_name)}</strong> "
            f"({html.escape(humanize_club_name(p1.club_name))}, {fmt_eur_m(p1.delta_v_eur, True, 1)})"
        )

    if tr_players:
        tr_names = ", ".join(html.escape(p.player_name) for p in tr_players[:2])
        suffix = f" ve {len(tr_players) - 2} yerli oyuncu daha" if len(tr_players) > 2 else ""
        s2_parts.append(f"yerli kontenjan dengesini <strong>{tr_names}</strong>{suffix} taşıyor")

    s2 = (" ".join([s2_parts[0] + (";" if len(s2_parts) > 1 else ".")] + ([s2_parts[1] + "."] if len(s2_parts) > 1 else []))) if s2_parts else ""
    if s2:
        s2 = " " + s2[0].upper() + s2[1:]

    s3 = (
        f" Kadronun ortalama yaşı <strong>{result.avg_age:.1f}</strong>, "
        f"saha içi performans ortalaması <strong>{result.avg_perf_score:.1f} / 100</strong>."
    )
    if not result.strict_feasible and result.slack_violations:
        s3 += " Not: Tüm sınırlar aynı anda sağlanamadığı için esnek B planı minimum sapmayla devreye alındı."

    return s1 + s2 + s3


def render_tab_optimizer(
    scored_df: pd.DataFrame,
    shap_df: pd.DataFrame | None,
    result: SquadOptimizationResult,
    request: SquadOptimizationRequest,
) -> None:
    """Render Tab 1: Plain-Turkish status strip, sporting director brief, KPIs, pitch, dossier, and tables."""
    # 1. Humanized Status & Scenario Strip (technical ms/diff moved to expander at bottom)
    items: list[str] = []
    if result.status == "OPTIMAL":
        items.append('<span class="tag-pos"><span class="dot dot-pos"></span>Tüm Kısıtlar Sağlandı</span>')
    elif result.status == "OPTIMAL_WITH_SLACK":
        items.append('<span class="tag-neg"><span class="dot dot-neg"></span>ESNEK SLACK · Esnek B Planı Devrede</span>')
    else:
        items.append('<span class="tag-neg"><span class="dot dot-neg"></span>Çözüm Bulunamadı</span>')

    items.append(
        f'<span class="meta-item"><span class="meta-key">Diziliş</span>'
        f'<span class="meta-val mono-num">{html.escape(result.formation)}</span></span>'
    )
    items.append(
        f'<span class="meta-item"><span class="meta-key">Strateji</span>'
        f'<span class="meta-val">{html.escape(_strategy_summary_tr(result, request))}</span></span>'
    )
    items.append(
        f'<span class="meta-item"><span class="meta-key">Kalite Filtresi</span>'
        f'<span class="meta-val">{html.escape(_active_filter_summary(request))}</span></span>'
    )
    if result.parity_report is not None and result.parity_report.parity_passed:
        items.append(
            '<span class="meta-item"><span class="dot dot-pos"></span>'
            '<span class="meta-val">İki bağımsız çözücüyle doğrulandı</span></span>'
        )
    st.markdown(f'<div class="meta-strip">{"".join(items)}</div>', unsafe_allow_html=True)

    # 2. Infeasibility / Slack Notice (exact locked markers preserved naturally)
    if result.status == "INFEASIBLE":
        st.error(f"**Kadro Kurulamadı:** {result.diagnostics_message}")
        return

    if not result.strict_feasible and result.slack_violations:
        bullet_lines = "".join(
            f"<li>{html.escape(str(v.turkish_message))}</li>" for v in result.slack_violations
        )
        slack_html = (
            '<div class="notice-neg">'
            '<div class="notice-title">Sıkı Kısıt Uyarısı — Kısıtlar Minimum Sapmayla Esnetildi</div>'
            '<div style="margin:0.28rem 0 0.34rem 0;">'
            "Girilen bütçe, yaş ve performans sınırları aynı anda katı olarak sağlanamadı; "
            "sistem hedeflere en yakın geçerli kadroyu oluşturmak için aşağıdaki sınırları en az düzeyde esnetti:"
            "</div>"
            f'<ul style="margin:0;padding-left:1.2rem;">{bullet_lines}</ul>'
            "</div>"
        )
        st.markdown(slack_html, unsafe_allow_html=True)

    # 3. Dynamic Plain-Turkish Sporting Director Briefing (unboxed editorial lead)
    render_editorial_lead(
        title="Bu Kadro Neden Seçildi?",
        kicker="Sportif Direktör Özeti",
        body_html=_build_director_briefing(result, request),
        tone="neg" if not result.strict_feasible else "gold",
    )

    # 4. Unified 5-Cell Hairline KPI Strip (2-col on mobile)
    cost_desc = (
        "Bonservis + tahmini yıllık maaş"
        if request.cost_mode == "transfer_plus_wage"
        else "Yalnızca bonservis bedeli"
    )
    budget_ok = result.total_cost_eur <= result.budget_eur + 1.0
    age_ok = result.avg_age <= request.max_avg_age + 0.01
    dv_pos = result.total_delta_v_eur >= 0
    mv_tot = max(result.total_market_value_eur, 1.0)
    discount_pct = ((result.total_fair_value_eur - result.total_market_value_eur) / mv_tot) * 100.0
    pool_str = f"{result.candidate_pool_size:,}".replace(",", ".")

    render_kpi_cards(
        [
            {
                "label": "Toplam Maliyet",
                "value": fmt_eur_m(result.total_cost_eur),
                "sub": f"Limit {fmt_eur_m(result.budget_eur)} (%{result.budget_utilization_pct:.1f}) · {cost_desc}",
                "tone": "muted" if budget_ok else "neg",
            },
            {
                "label": "Tahmini Adil Değer",
                "value": fmt_eur_m(result.total_fair_value_eur),
                "sub": f"Güncel piyasa toplamı: {fmt_eur_m(result.total_market_value_eur)}",
                "tone": "muted",
            },
            {
                "label": "Toplam Değer Fırsatı",
                "value": fmt_eur_m(result.total_delta_v_eur, signed=True),
                "value_tone": "pos" if dv_pos else "neg",
                "sub": f"Piyasa değerine göre {fmt_pct_tr(discount_pct, signed=True)} · {pool_str} aday içinden",
                "tone": "muted",
            },
            {
                "label": "Saha Performansı & Yaş",
                "value": f"{result.avg_perf_score:.1f} / 100",
                "sub": f"Ortalama yaş: {result.avg_age:.1f} (Sınır ≤ {request.max_avg_age:.1f})",
                "tone": "muted" if age_ok else "neg",
            },
            {
                "label": "Kontenjan Dengesi",
                "value": f"{result.foreign_count} Yabancı / {result.turkish_domestic_count} Yerli",
                "sub": f"23 yaş üstü yabancı: {result.foreign_over_23_count} · Toplam {len(result.selected_players)} oyuncu",
                "tone": "muted",
            },
        ]
    )

    # 5. Humanized Optimization vs Sequential Picking Comparison (ZERO raw enums!)
    if result.greedy_comparison is not None:
        gc = result.greedy_comparison
        greedy_status_tr = humanize_greedy_status_tr(str(gc.greedy_status))
        if str(gc.greedy_status).upper() == "PARTIAL_OR_VIOLATED":
            greedy_desc = (
                f'Klasik "fiyat/verim sırasıyla tek tek oyuncu seçme" yöntemi bu kısıtlarla yalnızca '
                f'<span class="notice-strong mono-num">{gc.greedy_selected_count}</span> oyuncuda tıkandı '
                f"({html.escape(greedy_status_tr)}) ve {fmt_eur_m(gc.greedy_total_delta_v_eur, True, 1)} değer fırsatı üretebildi."
            )
        else:
            greedy_desc = (
                f'Klasik sıralı seçim yöntemi {gc.greedy_selected_count} oyuncuyla '
                f"{fmt_eur_m(gc.greedy_total_delta_v_eur, True, 1)} değer fırsatı üretebildi."
            )

        lift_html = (
            '<div class="notice-pos">'
            '<span class="notice-title">Neden Matematiksel Optimizasyon?</span> '
            f"{greedy_desc} "
            f"Matematiksel optimizasyon ise tüm kısıtları tek seferde dengeleyerek "
            f'<span class="notice-pos-num mono-num">{fmt_pct_tr(gc.pct_lift, signed=True)} daha yüksek kadro verimliliği</span> '
            f've <span class="notice-strong mono-num">{fmt_eur_m(result.total_delta_v_eur, True, 1)}</span> net değer fırsatı yakaladı.'
            "</div>"
        )
        st.markdown(lift_html, unsafe_allow_html=True)

    # 6. Breathable Metric Glossary Bar (first-time reader clarity)
    st.markdown(
        '<div class="glossary-bar">'
        "<span><strong>Piyasa Değeri:</strong> Transfermarkt güncel bedeli</span>"
        "<span><strong>Adil Değer:</strong> Performans, yaş ve lig gücüne göre model tahmini</span>"
        "<span><strong>Değer Fırsatı:</strong> Adil Değer − Piyasa Değeri (artıysa ucuz fırsat)</span>"
        "<span><strong>Performans (0–100):</strong> Mevkidaşlarına kıyasla sezon içi katkı puanı</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    # 7. Main Split: Tactical Pitch + Player Dossier Inspector
    col_pitch, col_inspect = st.columns([1.22, 1.0], gap="large")

    slot_options = [
        f"{p.assigned_slot_label} — {p.player_name} ({humanize_club_name(p.club_name)}) · "
        f"Fırsat {fmt_eur_m(p.delta_v_eur, True, 1)}"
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
                title="Oyuncu Karnesi ve Değerleme Gerekçesi",
                eyebrow="Bireysel İnceleme",
            )
            sel_label = st.selectbox(
                "Kadroda incelemek istediğiniz oyuncuyu seçin",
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
                pos_tr = POS_LABELS_TR.get(inspected_slot.position_group, inspected_slot.position_group)
                sub_tr = humanize_sub_position_tr(inspected_slot.canonical_sub_pos)

                render_player_dossier_header(
                    player_name=inspected_slot.player_name,
                    club_name=humanize_club_name(inspected_slot.club_name),
                    league_id=humanize_league_name(inspected_slot.league_id, short=True),
                    position_label=f"{pos_tr} · {sub_tr}",
                    age=inspected_slot.age_at_snapshot,
                    delta_v_eur=inspected_slot.delta_v_eur,
                    anomaly_class=anom_cls,
                    ci_low_eur=ci_lo,
                    ci_high_eur=ci_hi,
                    slot_badge=f"Mevki: {humanize_sub_position_tr(inspected_slot.assigned_slot_label)} ({inspected_slot.assigned_slot_label})",
                    is_turkish=inspected_slot.is_foreign_tr == 0,
                )

                c1, c2, c3 = st.columns(3, gap="small")
                c1.metric("Piyasa Değeri", fmt_eur_m(inspected_slot.market_value_eur))
                c2.metric(
                    "Modelin Biçtiği Değer",
                    fmt_eur_m(inspected_slot.fair_value_eur),
                    fmt_eur_m(inspected_slot.delta_v_eur, signed=True),
                )
                c3.metric(
                    "Saha Performansı",
                    f"{inspected_slot.perf_score_0_100:.1f} / 100",
                    f"EA FC 25: {inspected_slot.ovr:.0f}" if inspected_slot.ovr else "FC 25 Kaydı Yok",
                )

                radar_prof = compute_player_radar_profile(scored_df, p_row)
                st.plotly_chart(
                    build_player_radar_chart(inspected_slot.player_name, radar_prof),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                )
                render_chart_guide(
                    "Yeşil alan kesikli altın mevki ortalamasının dışına taştıkça oyuncu o beceride mevkidaşlarından daha güçlüdür."
                )

                local_shap = extract_player_local_shap(shap_df, inspected_pid, top_n=8)
                if local_shap is not None:
                    commentary = build_player_shap_commentary(
                        inspected_slot.player_name,
                        inspected_slot.market_value_eur,
                        local_shap,
                    )
                    if commentary:
                        render_chart_guide(commentary, label="Değerleme Yorumu:")

                    st.plotly_chart(
                        build_local_shap_chart(
                            local_shap=local_shap,
                            player_name=inspected_slot.player_name,
                            actual_mv_eur=inspected_slot.market_value_eur,
                            ci_low_eur=ci_lo,
                            ci_high_eur=ci_hi,
                        ),
                        width="stretch",
                        config=PLOTLY_CONFIG,
                    )
                    render_chart_guide(
                        "Sağa uzanan yeşil çubuklar oyuncunun tahmini değerini artıran, sola uzanan kırmızı çubuklar ise düşüren etkenlerdir."
                    )
                else:
                    st.info("Bu oyuncu için yerel etken ayrıştırması mevcut değil.")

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
                    f"{result.formation} şablonu transfer paketi modundadır; "
                    "seçilen oyuncular aşağıdaki kadro tablosunda listelenmektedir."
                )

    # 8. 25-Man Bench View (if squad_size == 25)
    bench_players = [p for p in result.selected_players if not p.is_starter]
    if bench_players:
        render_section_header(
            title="Yedek Kulübesi ve Rotasyon (14 Oyuncu)",
            eyebrow="25 Kişilik Kadro Derinliği",
            ruled=True,
        )
        render_mobile_scroll_hint()
        bench_df = pd.DataFrame(
            [
                {
                    "Mevki": humanize_sub_position_tr(p.assigned_slot_label),
                    "Oyuncu": p.player_name,
                    "Kulüp": humanize_club_name(p.club_name),
                    "Lig": humanize_league_name(p.league_id, short=True),
                    "Yaş": round(float(p.age_at_snapshot), 1),
                    "Statü": "Yerli" if p.is_foreign_tr == 0 else ("Yabancı U23" if p.is_u23 == 1 else "Yabancı"),
                    "Maliyet (€M)": round(p.total_cost_eur / 1e6, 2),
                    "Adil Değer (€M)": round(p.fair_value_eur / 1e6, 2),
                    "Değer Fırsatı (€M)": round(p.delta_v_eur / 1e6, 2),
                    "Performans (0–100)": round(float(p.perf_score_0_100), 1),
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
                "Değer Fırsatı (€M)": st.column_config.NumberColumn("Değer Fırsatı (€M)", format="€%.2fM"),
                "Performans (0–100)": st.column_config.ProgressColumn(
                    "Performans (0–100)", min_value=0, max_value=100, format="%.1f"
                ),
            },
        )

    # 9. Complete Optimal Squad Breakdown Table + Exports (breathing open-canvas section!)
    render_section_header(
        title="Optimum Kadro Finansal ve Taktik Dökümü",
        eyebrow="Kadro Denetimi ve Dışa Aktarım",
        ruled=True,
    )
    render_mobile_scroll_hint()
    squad_table = pd.DataFrame(
        [
            {
                "Mevki": p.assigned_slot_label,
                "Oyuncu": p.player_name,
                "Kulüp": humanize_club_name(p.club_name),
                "Lig": humanize_league_name(p.league_id, short=True),
                "Toplam Maliyet (€M)": round(p.total_cost_eur / 1e6, 2),
                "Adil Değer (€M)": round(p.fair_value_eur / 1e6, 2),
                "Değer Fırsatı (€M)": round(p.delta_v_eur / 1e6, 2),
                "Performans (0–100)": round(float(p.perf_score_0_100), 1),
                "Yaş": round(float(p.age_at_snapshot), 1),
                "Statü": "Yerli" if p.is_foreign_tr == 0 else ("Yabancı U23" if p.is_u23 == 1 else "Yabancı 23+"),
                "Durum": "İlk 11" if p.is_starter else "Yedek",
                "Doğal Mevki": humanize_sub_position_tr(p.canonical_sub_pos),
                "Piyasa Değeri (€M)": round(p.market_value_eur / 1e6, 2),
                "Tahmini Maaş* (€M)": round(p.annual_wage_eur / 1e6, 2),
                "EA FC 25": p.ovr,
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
            "Piyasa Değeri (€M)": st.column_config.NumberColumn(
                "Piyasa Değeri (€M)", format="€%.2fM", help="Transfermarkt güncel piyasa değeri"
            ),
            "Tahmini Maaş* (€M)": st.column_config.NumberColumn(
                "Tahmini Maaş* (€M)", format="€%.2fM", help="UEFA lig ortalamalarına göre tahmini brüt yıllık maaş"
            ),
            "Toplam Maliyet (€M)": st.column_config.NumberColumn("Toplam Maliyet (€M)", format="€%.2fM"),
            "Adil Değer (€M)": st.column_config.NumberColumn(
                "Adil Değer (€M)", format="€%.2fM", help="Modelin performans, yaş ve lig gücüne göre biçtiği değer"
            ),
            "Değer Fırsatı (€M)": st.column_config.NumberColumn(
                "Değer Fırsatı (€M)", format="€%.2fM", help="Adil Değer − Piyasa Değeri (pozitif değer fırsat anlamına gelir)"
            ),
            "Performans (0–100)": st.column_config.ProgressColumn(
                "Performans (0–100)", min_value=0, max_value=100, format="%.1f"
            ),
            "EA FC 25": st.column_config.NumberColumn("EA FC 25", format="%.0f"),
        },
    )
    st.caption(
        "*Tahmini Maaş: Liglerin UEFA maaş/değer oranlarına göre hesaplanır; yalnızca bütçe hesabına katılır, "
        "oyuncunun adil değer tahmininde kullanılmaz."
    )

    exp1, exp2 = st.columns(2, gap="small")
    with exp1:
        st.download_button(
            "Kadroyu CSV Olarak İndir",
            data=squad_table.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"optimum_kadro_{result.formation}_{int(result.budget_eur/1e6)}M.csv",
            mime="text/csv",
            width="stretch",
        )
    with exp2:
        st.download_button(
            "Çözüm Raporunu JSON İndir",
            data=json.dumps(result.model_dump(), indent=2, ensure_ascii=False).encode("utf-8"),
            file_name=f"optimum_kadro_{result.formation}_{int(result.budget_eur/1e6)}M.json",
            mime="application/json",
            width="stretch",
        )

    # 10. Academic / Technical Solver Telemetry Expander (cleanly tucked for TÜBİTAK reviewers)
    with st.expander("Teknik Çözücü Doğrulaması (Akademik Ayrıntılar)"):
        t_rows = [
            {"Ölçüm": "Çözücü Motoru", "Değer": str(result.solver_used)},
            {"Ölçüm": "Çözüm Süresi", "Değer": f"{result.solve_time_ms:.0f} ms"},
            {"Ölçüm": "Amaç Fonksiyonu Puanı (Z*)", "Değer": f"{result.objective_value:.4f}"},
            {"Ölçüm": "Ortalama Log Sapması", "Değer": f"{result.avg_fark_log:+.3f}"},
            {"Ölçüm": "Aday Havuzu Büyüklüğü", "Değer": f"{result.candidate_pool_size:,} oyuncu".replace(",", ".")},
        ]
        if result.parity_report is not None:
            pr = result.parity_report
            t_rows.append(
                {
                    "Ölçüm": "PuLP / Google OR-Tools Farkı",
                    "Değer": f"{pr.abs_diff:.2e} (Örtüşme: %{pr.jaccard_squad_overlap * 100:.0f})",
                }
            )
        st.dataframe(pd.DataFrame(t_rows), width="stretch", hide_index=True)
