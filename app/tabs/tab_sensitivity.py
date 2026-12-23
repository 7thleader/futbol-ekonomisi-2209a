"""Tab 4: Duyarlılık Analizi, Bütçe Pareto Sınırı & TFF Politika Laboratuvarı."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from app.charts import (
    build_objective_ablation_chart,
    build_pareto_frontier_chart,
    build_tff_policy_chart,
    build_weight_tradeoff_chart,
)
from src.optimization.engine import SquadOptimizer
from src.optimization.schemas import SquadOptimizationRequest
from src.optimization.sensitivity import (
    run_budget_pareto_frontier,
    run_objective_ablation,
    run_tff_policy_counterfactual,
    run_weight_tradeoff_sweep,
)


def render_tab_sensitivity(
    optimizer: SquadOptimizer,
    base_request: SquadOptimizationRequest,
    precomputed_json: dict[str, Any] | None,
) -> None:
    """Render Pareto budget frontier, w1/w2 trade-off, TFF policy counterfactual, and xG+xA ablation."""
    st.markdown("### 📈 Duyarlılık, Bütçe Pareto Etkin Sınırı & TFF Politika Analizi")
    st.caption(
        "Aşağıdaki analizler ön-hesaplanmış standart senaryoları anında yükler; isterseniz soldaki "
        "mevcut diziliş, lig ve kısıt ayarlarınızla **canlı olarak** yeniden hesaplatabilirsiniz."
    )

    col_btn, col_info = st.columns([1.2, 3.0])
    with col_btn:
        run_live = st.button(
            "🔄 Mevcut Ayarlarla Canlı Duyarlılık Çalıştır",
            width="stretch",
            key="btn_live_sensitivity",
        )
    with col_info:
        if run_live:
            st.caption(f"Canlı hesaplama dizilişi: `{base_request.formation}` · Ligler: `{base_request.leagues or 'Tümü (6 Lig)'}`")

    # Determine data source: live calculation (stored in session_state) OR precomputed Stage 3 JSON
    if run_live:
        with st.spinner("0-1 ILP Pareto taraması, ağırlık duyarlılığı, TFF karşı-olgusal ve ablasyon hesaplanıyor..."):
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
                "label": f"Canlı Hesaplama ({base_request.formation}, B=€{base_request.budget_eur/1e6:.0f}M)",
            }

    live_bundle = st.session_state.get("live_sensitivity_bundle")
    if live_bundle is not None:
        st.success(f"Gösterilen sonuçlar: **{live_bundle['label']}**")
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
            "Ön-hesaplanmış Stage 3 deneyi henüz bulunamadı. Yukarıdaki **Canlı Duyarlılık Çalıştır** "
            "butonuna tıklayarak mevcut ayarlarınızla tüm Pareto ve ablasyon grafiklerini anında üretebilirsiniz."
        )
        return

    # 1. Row 1: Budget Pareto Frontier (ILP vs Greedy) + Weight Trade-Off Sweep
    r1_l, r1_r = st.columns(2, gap="large")
    with r1_l:
        if not pareto_df.empty:
            st.plotly_chart(build_pareto_frontier_chart(pareto_df), width="stretch")
            with st.expander("Pareto Bütçe Tablosunu Göster"):
                st.dataframe(pareto_df, width="stretch", hide_index=True)
    with r1_r:
        if not weight_df.empty:
            st.plotly_chart(build_weight_tradeoff_chart(weight_df), width="stretch")
            with st.expander("Ağırlık Tarama Tablosunu Göster"):
                st.dataframe(weight_df, width="stretch", hide_index=True)

    # 2. Row 2: TFF Policy Counterfactual + xG+xA Objective Ablation
    r2_l, r2_r = st.columns(2, gap="large")
    with r2_l:
        if not tff_df.empty:
            st.plotly_chart(build_tff_policy_chart(tff_df), width="stretch")
            with st.expander("TFF Politika Gölge Maliyeti Tablosu"):
                st.dataframe(tff_df, width="stretch", hide_index=True)
    with r2_r:
        if not ablation_df.empty:
            st.plotly_chart(build_objective_ablation_chart(ablation_df), width="stretch")
            with st.expander("Amaç Fonksiyonu Ablasyonu Tablosu (perf_score_0_100 vs xG+xA)"):
                st.dataframe(ablation_df, width="stretch", hide_index=True)

    # 3. Dual-Solver Equivalence Matrix (PuLP COIN-OR CBC vs Google OR-Tools)
    if not eq_df.empty:
        st.divider()
        st.markdown("#### ⚖️ İkili Çözücü Eşdeğerlik Doğrulaması (PuLP COIN-OR CBC vs. Google OR-Tools)")
        st.caption(
            "Tüm standart senaryolarda PuLP (COIN-OR CBC) ve Google OR-Tools çözücülerinin aynı matematiksel "
            "formülasyonda |Z_PuLP − Z_OR-Tools| ≤ 10⁻⁵ toleransı içinde birebir aynı küresel optimuma ulaştığı doğrulanmıştır."
        )
        st.dataframe(eq_df, width="stretch", hide_index=True)
