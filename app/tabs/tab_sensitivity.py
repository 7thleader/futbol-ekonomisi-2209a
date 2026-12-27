"""Tab 5: Senaryo ve Politika Testleri — Bütçe Sınırı, Ağırlık Dengesi ve TFF Yabancı Kuralı."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from app.charts import (
    PLOTLY_CONFIG,
    build_objective_ablation_chart,
    build_pareto_frontier_chart,
    build_tff_policy_chart,
    build_weight_tradeoff_chart,
)
from app.data_loader import (
    humanize_greedy_status_tr,
    humanize_league_name,
    humanize_scenario_label_tr,
)
from app.styles import (
    render_chart_guide,
    render_mobile_scroll_hint,
    render_section_header,
)
from src.optimization.engine import SquadOptimizer
from src.optimization.schemas import SquadOptimizationRequest
from src.optimization.sensitivity import (
    run_budget_pareto_frontier,
    run_objective_ablation,
    run_tff_policy_counterfactual,
    run_weight_tradeoff_sweep,
)

_UI_REV = "2026-12-27-human2"

_TFF_LABELS_TR: dict[str, str] = {
    "OPEN_MONEYBALL": "Serbest Pazar (Yabancı Sınırsız)",
    "TFF_2024_25_STANDARD": "TFF 2024–25 (14 Yabancı)",
    "TFF_2025_26_12_PLUS_2": "TFF 2025–26 (12+2 U23)",
    "TFF_LEGACY_8_PLUS_3": "Eski 8+3 Yerli Kuralı",
}

_ABLATION_LABELS_TR: dict[str, str] = {
    "Mode_B_Position_Calibrated": "Mevkiye Kalibre Skor (Önerilen)",
    "Mode_B0_Proposal_Baseline_xGxA": "Yalnızca Gol+Asist Beklentisi (xG+xA)",
    "Mode_A_Slide15_Pure_Anomaly": "Yalnızca Değer Fırsatı",
}


def _format_pareto_table_tr(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    if "budget_eur_m" in df.columns:
        out["Bütçe Limiti (€M)"] = df["budget_eur_m"].round(1)
    if "total_cost_eur_m" in df.columns:
        out["Harcanan Maliyet (€M)"] = df["total_cost_eur_m"].round(2)
    if "total_delta_v_eur_m" in df.columns:
        out["Değer Fırsatı (€M)"] = df["total_delta_v_eur_m"].round(2)
    if "avg_perf_score" in df.columns:
        out["Ort. Performans"] = df["avg_perf_score"].round(1)
    if "avg_age" in df.columns:
        out["Ort. Yaş"] = df["avg_age"].round(1)
    if "foreign_count" in df.columns:
        out["Yabancı"] = df["foreign_count"].astype(int)
    if "greedy_status" in df.columns:
        out["Sıralı Seçim Durumu"] = df["greedy_status"].map(humanize_greedy_status_tr)
    if "ilp_vs_greedy_pct_lift" in df.columns:
        out["Optimizasyon Artışı (%)"] = df["ilp_vs_greedy_pct_lift"].round(1)
    return out


def _format_weight_table_tr(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    if "w1_perf" in df.columns:
        out["Performans Önceliği"] = df["w1_perf"].map(lambda v: f"%{int(round(float(v) * 100))}")
    if "w2_anomaly" in df.columns:
        out["Fırsat Önceliği"] = df["w2_anomaly"].map(lambda v: f"%{int(round(float(v) * 100))}")
    if "avg_perf_score" in df.columns:
        out["Ort. Performans"] = df["avg_perf_score"].round(1)
    if "total_delta_v_eur_m" in df.columns:
        out["Değer Fırsatı (€M)"] = df["total_delta_v_eur_m"].round(2)
    if "total_cost_eur_m" in df.columns:
        out["Toplam Maliyet (€M)"] = df["total_cost_eur_m"].round(2)
    if "avg_age" in df.columns:
        out["Ort. Yaş"] = df["avg_age"].round(1)
    if "foreign_count" in df.columns:
        out["Yabancı"] = df["foreign_count"].astype(int)
    return out


def _format_tff_table_tr(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    if "foreign_rule_preset" in df.columns:
        out["Yabancı Kuralı"] = df["foreign_rule_preset"].map(lambda k: _TFF_LABELS_TR.get(str(k), str(k)))
    if "objective_value" in df.columns:
        out["Kadro Verimlilik Puanı"] = df["objective_value"].round(2)
    if "shadow_cost_pct" in df.columns:
        out["Serbest Pazara Fark (%)"] = df["shadow_cost_pct"].round(1)
    if "total_cost_eur_m" in df.columns:
        out["Toplam Maliyet (€M)"] = df["total_cost_eur_m"].round(2)
    if "total_delta_v_eur_m" in df.columns:
        out["Değer Fırsatı (€M)"] = df["total_delta_v_eur_m"].round(2)
    if "avg_perf_score" in df.columns:
        out["Ort. Performans"] = df["avg_perf_score"].round(1)
    if "foreign_count" in df.columns:
        out["Yabancı"] = df["foreign_count"].astype(int)
    if "turkish_domestic_count" in df.columns:
        out["Yerli"] = df["turkish_domestic_count"].astype(int)
    return out


def _format_ablation_table_tr(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    if "mode_label" in df.columns:
        out["Seçim Stratejisi"] = df["mode_label"].map(lambda k: _ABLATION_LABELS_TR.get(str(k), str(k)))
    if "total_cost_eur_m" in df.columns:
        out["Maliyet (€M)"] = df["total_cost_eur_m"].round(2)
    if "total_delta_v_eur_m" in df.columns:
        out["Değer Fırsatı (€M)"] = df["total_delta_v_eur_m"].round(2)
    if "gk_avg_perf" in df.columns:
        out["Kaleci Perf."] = df["gk_avg_perf"].round(1)
    if "def_avg_perf" in df.columns:
        out["Savunma Perf."] = df["def_avg_perf"].round(1)
    if "mid_avg_perf" in df.columns:
        out["Orta Saha Perf."] = df["mid_avg_perf"].round(1)
    if "fwd_avg_perf" in df.columns:
        out["Forvet Perf."] = df["fwd_avg_perf"].round(1)
    if "avg_age" in df.columns:
        out["Ort. Yaş"] = df["avg_age"].round(1)
    return out


def _format_equivalence_table_tr(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    if "scenario" in df.columns:
        out["Test Senaryosu"] = df["scenario"].map(humanize_scenario_label_tr)
    if "formation" in df.columns:
        out["Diziliş"] = df["formation"]
    if "squad_size" in df.columns:
        out["Kadro"] = df["squad_size"].astype(int)
    if "pulp_objective" in df.columns:
        out["PuLP Puanı"] = df["pulp_objective"].round(4)
    if "ortools_objective" in df.columns:
        out["OR-Tools Puanı"] = df["ortools_objective"].round(4)
    if "abs_diff" in df.columns:
        out["Mutlak Fark"] = df["abs_diff"].map(lambda v: f"{float(v):.1e}")
    if "jaccard_overlap" in df.columns:
        out["Kadro Örtüşmesi"] = df["jaccard_overlap"].map(lambda v: f"%{float(v) * 100:.0f}")
    if "parity_passed" in df.columns:
        out["Doğrulama"] = df["parity_passed"].map(lambda b: "Eşdeğer (Geçti)" if bool(b) else "Fark Var")
    return out


@st.cache_data(show_spinner=False)
def _cached_precomputed_charts(precomputed_json: dict[str, Any], _rev: str = _UI_REV) -> dict[str, Any]:
    pareto_df = pd.DataFrame(precomputed_json.get("budget_pareto_frontier", []))
    weight_df = pd.DataFrame(precomputed_json.get("weight_tradeoff_sweep", []))
    tff_df = pd.DataFrame(precomputed_json.get("tff_policy_counterfactual", []))
    ablation_df = pd.DataFrame(precomputed_json.get("objective_ablation", []))
    return {
        "pareto": build_pareto_frontier_chart(pareto_df) if not pareto_df.empty else None,
        "weight": build_weight_tradeoff_chart(weight_df) if not weight_df.empty else None,
        "tff": build_tff_policy_chart(tff_df) if not tff_df.empty else None,
        "ablation": build_objective_ablation_chart(ablation_df) if not ablation_df.empty else None,
    }


def render_tab_sensitivity(
    optimizer: SquadOptimizer,
    base_request: SquadOptimizationRequest,
    precomputed_json: dict[str, Any] | None,
) -> None:
    """Render Pareto budget frontier, performance/value trade-off, TFF policy analysis, and xG+xA comparison."""
    render_section_header(
        title="Bütçe, Öncelik ve Yabancı Kuralı Senaryo Testleri",
        eyebrow="Karşı-Olgusal Politika Analizi",
        subtitle=(
            "Bütçe değiştiğinde kadro kalitesinin nasıl etkilendiğini, TFF yabancı kuralının sportif verimliliğe "
            "maliyetini ve neden yalnızca gol/asist verisine bakmanın savunmayı zayıflattığını inceleyin. "
            "İsterseniz sol menüdeki kendi ayarlarınızla tüm grafikleri canlı yeniden hesaplatabilirsiniz."
        ),
    )

    with st.container(border=True):
        col_btn, col_info = st.columns([1.25, 2.75], vertical_alignment="center")
        with col_btn:
            run_live = st.button(
                "Mevcut Ayarlarla Canlı Hesapla",
                type="primary",
                width="stretch",
                key="btn_live_sensitivity",
            )
        with col_info:
            if base_request.leagues and len(base_request.leagues) < 6:
                leagues_lbl = ", ".join(humanize_league_name(l, short=True) for l in base_request.leagues)
            else:
                leagues_lbl = "Tümü (6 Lig)"
            src_lbl = (
                st.session_state["live_sensitivity_bundle"]["label"]
                if "live_sensitivity_bundle" in st.session_state and not run_live
                else "Standart Referans Senaryosu"
            )
            toolbar_html = (
                '<div class="meta-strip" style="margin-bottom:0;border:none;background:transparent;padding:0.15rem 0;">'
                f'<span class="meta-item"><span class="meta-key">Diziliş</span><span class="meta-val mono-num">{html.escape(base_request.formation)}</span></span>'
                f'<span class="meta-item"><span class="meta-key">Bütçe</span><span class="meta-val mono-num">€{base_request.budget_eur/1e6:.0f}M</span></span>'
                f'<span class="meta-item"><span class="meta-key">Ligler</span><span class="meta-val">{html.escape(leagues_lbl)}</span></span>'
                f'<span class="tag-pos"><span class="dot dot-pos"></span>{html.escape(src_lbl)}</span>'
                "</div>"
            )
            st.markdown(toolbar_html, unsafe_allow_html=True)

    if run_live:
        with st.spinner("Bütçe sınırı, öncelik dengesi, TFF yabancı kuralı ve mevki kıyaslaması hesaplanıyor..."):
            fast_req = base_request.model_copy(update={"solver": "pulp"})
            pareto_df = run_budget_pareto_frontier(
                optimizer, fast_req, budgets_eur_m=(15, 25, 35, 50, 75, 100, 130, 175, 225), include_greedy=True
            )
            weight_df = run_weight_tradeoff_sweep(
                optimizer, fast_req, w1_grid=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
            )
            tff_df = run_tff_policy_counterfactual(optimizer, fast_req)
            ablation_df = run_objective_ablation(optimizer, fast_req)
            st.session_state["live_sensitivity_bundle"] = {
                "pareto_df": pareto_df,
                "weight_df": weight_df,
                "tff_df": tff_df,
                "ablation_df": ablation_df,
                "label": f"Canlı Hesap ({base_request.formation} · €{base_request.budget_eur/1e6:.0f}M)",
            }

    live_bundle = st.session_state.get("live_sensitivity_bundle")
    if live_bundle is not None:
        st.markdown(
            f'<div class="notice-pos"><span class="notice-title">Aktif Veri Kaynağı:</span> {html.escape(live_bundle["label"])}</div>',
            unsafe_allow_html=True,
        )
        pareto_df = live_bundle["pareto_df"]
        weight_df = live_bundle["weight_df"]
        tff_df = live_bundle["tff_df"]
        ablation_df = live_bundle["ablation_df"]
        eq_df = (
            pd.DataFrame(precomputed_json.get("solver_equivalence", []))
            if precomputed_json
            else pd.DataFrame()
        )
        fig_pareto = build_pareto_frontier_chart(pareto_df) if not pareto_df.empty else None
        fig_weight = build_weight_tradeoff_chart(weight_df) if not weight_df.empty else None
        fig_tff = build_tff_policy_chart(tff_df) if not tff_df.empty else None
        fig_abl = build_objective_ablation_chart(ablation_df) if not ablation_df.empty else None
    elif precomputed_json is not None:
        pareto_df = pd.DataFrame(precomputed_json.get("budget_pareto_frontier", []))
        weight_df = pd.DataFrame(precomputed_json.get("weight_tradeoff_sweep", []))
        tff_df = pd.DataFrame(precomputed_json.get("tff_policy_counterfactual", []))
        ablation_df = pd.DataFrame(precomputed_json.get("objective_ablation", []))
        eq_df = pd.DataFrame(precomputed_json.get("solver_equivalence", []))
        cached_figs = _cached_precomputed_charts(precomputed_json)
        fig_pareto = cached_figs["pareto"]
        fig_weight = cached_figs["weight"]
        fig_tff = cached_figs["tff"]
        fig_abl = cached_figs["ablation"]
    else:
        st.info(
            "Ön-hesaplanmış senaryo verisi bulunamadı. Yukarıdaki butonla mevcut ayarlarınız için "
            "canlı duyarlılık analizini çalıştırabilirsiniz."
        )
        return

    # Row 1: Budget Pareto Frontier + Weight Trade-Off Sweep
    r1_l, r1_r = st.columns(2, gap="large")
    with r1_l:
        with st.container(border=True):
            render_section_header(
                title="Bütçe Pareto Sınırı",
                eyebrow="Matematiksel Optimizasyon vs. Sıralı Seçim",
            )
            render_chart_guide(
                "Bütçe arttıkça kadro verimliliği önce hızla yükselir, €75M–€100M bandından sonra ek her milyon "
                "Euro'nun getirisi yavaşlar (azalan verimler). Matematiksel optimizasyon her bütçede basit sıralı seçimlerin açık ara üzerindedir.",
                label="Kulüp Yöneticisi İçin Çıkarım:",
            )
            if fig_pareto is not None:
                st.plotly_chart(fig_pareto, width="stretch", config=PLOTLY_CONFIG)
                with st.expander("Bütçe Sınırı Veri Tablosu"):
                    render_mobile_scroll_hint()
                    st.dataframe(
                        _format_pareto_table_tr(pareto_df),
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "Bütçe Limiti (€M)": st.column_config.NumberColumn("Bütçe Limiti (€M)", format="€%.0fM"),
                            "Harcanan Maliyet (€M)": st.column_config.NumberColumn("Harcanan Maliyet (€M)", format="€%.2fM"),
                            "Değer Fırsatı (€M)": st.column_config.NumberColumn("Değer Fırsatı (€M)", format="€%.2fM"),
                            "Optimizasyon Artışı (%)": st.column_config.NumberColumn("Optimizasyon Artışı (%)", format="%+.1f%%"),
                        },
                    )
    with r1_r:
        with st.container(border=True):
            render_section_header(
                title="Performans ve Fırsat Ödünleşimi",
                eyebrow="Strateji Öncelik Dengesi",
            )
            render_chart_guide(
                "Sola yaklaştıkça bütçe dostu, yüksek değer kazancı potansiyelli kadrolar; sağa yaklaştıkça anlık "
                "saha kalitesi en yüksek kadrolar oluşur. <strong>%45–%55</strong> bandı her iki hedefi en sağlıklı dengeleyen orta yoldur.",
                label="Kulüp Yöneticisi İçin Çıkarım:",
            )
            if fig_weight is not None:
                st.plotly_chart(fig_weight, width="stretch", config=PLOTLY_CONFIG)
                with st.expander("Ağırlık Dengesi Veri Tablosu"):
                    render_mobile_scroll_hint()
                    st.dataframe(
                        _format_weight_table_tr(weight_df),
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "Değer Fırsatı (€M)": st.column_config.NumberColumn("Değer Fırsatı (€M)", format="€%.2fM"),
                            "Toplam Maliyet (€M)": st.column_config.NumberColumn("Toplam Maliyet (€M)", format="€%.2fM"),
                        },
                    )

    # Row 2: TFF Policy Counterfactual + xG+xA Comparison
    r2_l, r2_r = st.columns(2, gap="large")
    with r2_l:
        with st.container(border=True):
            render_section_header(
                title="Yabancı Kuralı Değişirse Kadro Kalitesi Nasıl Etkilenir?",
                eyebrow="TFF Kontenjan Maliyeti",
            )
            render_chart_guide(
                "Serbest pazara kıyasla <strong>TFF 12+2</strong> kuralının toplam kadro verimliliğindeki daralma payı sınırlıdır; "
                "buna karşılık eski katı <strong>8+3</strong> kuralında yerli havuzu daraldığı için sportif kalite kaybı keskinleşir.",
                label="Kulüp Yöneticisi İçin Çıkarım:",
            )
            if fig_tff is not None:
                st.plotly_chart(fig_tff, width="stretch", config=PLOTLY_CONFIG)
                with st.expander("TFF Yabancı Kuralı Veri Tablosu"):
                    render_mobile_scroll_hint()
                    st.dataframe(
                        _format_tff_table_tr(tff_df),
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "Serbest Pazara Fark (%)": st.column_config.NumberColumn("Serbest Pazara Fark (%)", format="%+.1f%%"),
                            "Toplam Maliyet (€M)": st.column_config.NumberColumn("Toplam Maliyet (€M)", format="€%.2fM"),
                            "Değer Fırsatı (€M)": st.column_config.NumberColumn("Değer Fırsatı (€M)", format="€%.2fM"),
                        },
                    )
    with r2_r:
        with st.container(border=True):
            render_section_header(
                title="Neden Sadece Gol ve Asiste Bakmak Savunmayı Çökertir?",
                eyebrow="Mevki Kalite Dengesi Kıyaslaması",
            )
            render_chart_guide(
                "Kadro yalnızca gol ve asist beklentisi (xG+xA) üzerinden seçildiğinde kaleciler ve savunmacılar "
                "görünmezleşerek kalite sert düşer. Mevkiye özel kalibre performans puanı tüm hatlarda dengeli kalite sağlar.",
                label="Kulüp Yöneticisi İçin Çıkarım:",
            )
            if fig_abl is not None:
                st.plotly_chart(fig_abl, width="stretch", config=PLOTLY_CONFIG)
                with st.expander("Mevki Kalite Kıyaslama Tablosu"):
                    render_mobile_scroll_hint()
                    st.dataframe(
                        _format_ablation_table_tr(ablation_df),
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "Maliyet (€M)": st.column_config.NumberColumn("Maliyet (€M)", format="€%.2fM"),
                            "Değer Fırsatı (€M)": st.column_config.NumberColumn("Değer Fırsatı (€M)", format="€%.2fM"),
                        },
                    )

    # Dual-Solver Equivalence Matrix (open-canvas section with clean Turkish scenario names!)
    if not eq_df.empty:
        render_section_header(
            title="İkili Çözücü Doğrulama Matrisi (12 Standart Senaryo)",
            eyebrow="Matematiksel Tutarlılık Denetimi",
            subtitle=(
                "12 farklı kulüp ve bütçe senaryosunda iki bağımsız optimizasyon motorunun (PuLP CBC ve Google OR-Tools) "
                "birbiriyle birebir eşdeğer sonuçlar ürettiği doğrulanmıştır."
            ),
            ruled=True,
        )
        render_mobile_scroll_hint()
        st.dataframe(_format_equivalence_table_tr(eq_df), width="stretch", hide_index=True)
