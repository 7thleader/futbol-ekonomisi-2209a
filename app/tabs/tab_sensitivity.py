"""Tab 5: Duyarlılık Analizi, Bütçe Pareto Sınırı ve TFF Politika Analizi."""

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
from app.styles import render_section_header
from src.optimization.engine import SquadOptimizer
from src.optimization.schemas import SquadOptimizationRequest
from src.optimization.sensitivity import (
    run_budget_pareto_frontier,
    run_objective_ablation,
    run_tff_policy_counterfactual,
    run_weight_tradeoff_sweep,
)

_UI_REV = "2026-12-27-pro1"


def render_tab_sensitivity(
    optimizer: SquadOptimizer,
    base_request: SquadOptimizationRequest,
    precomputed_json: dict[str, Any] | None,
) -> None:
    """Render Pareto budget frontier, w1/w2 trade-off, TFF policy counterfactual, and xG+xA ablation."""
    render_section_header(
        title="Duyarlılık, Bütçe Pareto Sınırı ve TFF Politika Analizi",
        eyebrow="AŞAMA 3 · KARŞI-OLGUSAL LABORATUVAR",
        subtitle=(
            "Aşağıdaki analizler ön-hesaplanmış standart senaryoları yükler; dilerseniz sol paneldeki "
            "mevcut diziliş, lig ve kısıt parametrelerinizle canlı olarak yeniden hesaplatabilirsiniz."
        ),
    )

    with st.container(border=True):
        col_btn, col_info = st.columns([1.2, 2.8], vertical_alignment="center")
        with col_btn:
            run_live = st.button(
                "Mevcut Ayarlarla Canlı Çalıştır",
                type="primary",
                width="stretch",
                key="btn_live_sensitivity",
            )
        with col_info:
            leagues_lbl = ", ".join(base_request.leagues) if base_request.leagues else "Tümü (6 Lig)"
            src_lbl = (
                st.session_state["live_sensitivity_bundle"]["label"]
                if "live_sensitivity_bundle" in st.session_state and not run_live
                else "Ön-Hesaplanmış Standart Senaryo"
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
        with st.spinner("Pareto taraması, ağırlık duyarlılığı, TFF analizi ve ablasyon hesaplanıyor..."):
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
                "label": f"Canlı ({base_request.formation}, €{base_request.budget_eur/1e6:.0f}M)",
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
    elif precomputed_json is not None:
        pareto_df = pd.DataFrame(precomputed_json.get("budget_pareto_frontier", []))
        weight_df = pd.DataFrame(precomputed_json.get("weight_tradeoff_sweep", []))
        tff_df = pd.DataFrame(precomputed_json.get("tff_policy_counterfactual", []))
        ablation_df = pd.DataFrame(precomputed_json.get("objective_ablation", []))
        eq_df = pd.DataFrame(precomputed_json.get("solver_equivalence", []))
    else:
        st.info(
            "Ön-hesaplanmış Stage 3 deneyi bulunamadı. Yukarıdaki butonla mevcut ayarlarınız için "
            "canlı duyarlılık analizini çalıştırabilirsiniz."
        )
        return

    # Row 1: Budget Pareto Frontier + Weight Trade-Off Sweep
    r1_l, r1_r = st.columns(2, gap="large")
    with r1_l:
        with st.container(border=True):
            render_section_header(
                title="Bütçe Pareto Etkin Sınırı",
                eyebrow="0-1 ILP VS. AÇGÖZLÜ (GREEDY)",
            )
            if not pareto_df.empty:
                st.plotly_chart(build_pareto_frontier_chart(pareto_df), width="stretch", config=PLOTLY_CONFIG)
                with st.expander("Pareto Bütçe Tablosu"):
                    st.dataframe(pareto_df, width="stretch", hide_index=True)
    with r1_r:
        with st.container(border=True):
            render_section_header(
                title="Amaç Ağırlık Ödünleşim Eğrisi",
                eyebrow="PERFORMANS (w₁) ↔ FIRSAT (w₂)",
            )
            if not weight_df.empty:
                st.plotly_chart(build_weight_tradeoff_chart(weight_df), width="stretch", config=PLOTLY_CONFIG)
                with st.expander("Ağırlık Tarama Tablosu"):
                    st.dataframe(weight_df, width="stretch", hide_index=True)

    # Row 2: TFF Policy Counterfactual + xG+xA Objective Ablation
    r2_l, r2_r = st.columns(2, gap="large")
    with r2_l:
        with st.container(border=True):
            render_section_header(
                title="TFF Yabancı Kontenjanı Karşı-Olgusal Analizi",
                eyebrow="REGÜLASYON GÖLGE MALİYETİ",
            )
            if not tff_df.empty:
                st.plotly_chart(build_tff_policy_chart(tff_df), width="stretch", config=PLOTLY_CONFIG)
                with st.expander("TFF Politika Gölge Maliyeti Tablosu"):
                    st.dataframe(tff_df, width="stretch", hide_index=True)
    with r2_r:
        with st.container(border=True):
            render_section_header(
                title="Amaç Fonksiyonu Ablasyonu (Kalibre vs. xG+xA)",
                eyebrow="MEVKİ KALİTE DENGESİ",
            )
            if not ablation_df.empty:
                st.plotly_chart(build_objective_ablation_chart(ablation_df), width="stretch", config=PLOTLY_CONFIG)
                with st.expander("Amaç Fonksiyonu Ablasyonu Tablosu"):
                    st.dataframe(ablation_df, width="stretch", hide_index=True)

    # Dual-Solver Equivalence Matrix
    if not eq_df.empty:
        with st.container(border=True):
            render_section_header(
                title="İkili Çözücü Eşdeğerlik Doğrulaması (PuLP CBC vs. Google OR-Tools)",
                eyebrow="OPTİMALİTE TEYİDİ",
                subtitle=(
                    "Standart senaryolarda PuLP (COIN-OR CBC) ve Google OR-Tools çözücülerinin aynı formülasyonda "
                    "|Z_PuLP − Z_OR-Tools| ≤ 10⁻⁵ toleransı içinde eşdeğer sonuca ulaştığı doğrulanmıştır."
                ),
            )
            st.dataframe(eq_df, width="stretch", hide_index=True)
