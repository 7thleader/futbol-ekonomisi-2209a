"""End-to-end Headless QA & Smoke Verification Suite for the Streamlit + mplsoccer + Plotly UI."""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.charts import (
    build_4pos_shap_block_chart,
    build_anomaly_scatter_chart,
    build_case_study_trajectory_chart,
    build_local_shap_chart,
    build_modality_ablation_chart,
    build_model_benchmark_chart,
    build_objective_ablation_chart,
    build_pareto_frontier_chart,
    build_player_radar_chart,
    build_tff_policy_chart,
    build_temporal_decile_chart,
    build_weight_tradeoff_chart,
)
from app.data_loader import (
    compute_player_radar_profile,
    extract_player_local_shap,
    load_case_studies_longitudinal,
    load_dataset_summary,
    load_report_csv,
    load_report_json,
    load_scored_players,
    load_shap_matrix,
)
from app.pitch_viz import render_tactical_pitch
from src.optimization.engine import SquadOptimizer
from src.optimization.schemas import SquadOptimizationRequest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_live_artifacts_loaded_with_zero_missing_data() -> None:
    """Verify all Stage 2 and Stage 3 live artifacts exist and load cleanly through app.data_loader."""
    s900 = load_scored_players("900min")
    s500 = load_scored_players("500min")
    sh900 = load_shap_matrix("900min")
    sh500 = load_shap_matrix("500min")
    cs_long = load_case_studies_longitudinal()

    assert s900 is not None and len(s900) == 1848
    assert s500 is not None and len(s500) == 2229
    assert sh900 is not None and len(sh900) == 1848
    assert sh500 is not None and len(sh500) == 2229
    assert cs_long is not None and len(cs_long) >= 30

    for fname in (
        "model_benchmarks.json",
        "imputation_benchmark.json",
        "residuals_diagnostics.json",
        "shap_global_by_position.json",
        "temporal_backtest.json",
        "case_studies_scored.json",
        "stage3_optimization_experiments.json",
    ):
        obj = load_report_json(fname)
        assert obj is not None and len(obj) > 0, f"Missing or empty report JSON: {fname}"

    sig_df = load_report_csv("significance_tests.csv")
    assert sig_df is not None and len(sig_df) >= 20
    ds_summary = load_dataset_summary()
    assert ds_summary is not None


def test_local_shap_lmdi_exactness_and_radar_profiles() -> None:
    """Verify live LMDI €M SHAP extraction and GK/Outfield radar profiles have zero fake numbers or NaNs."""
    s900 = load_scored_players("900min")
    sh900 = load_shap_matrix("900min")
    assert s900 is not None and sh900 is not None

    # En-Nesyri (433049) exact LMDI check
    en_nesyri_row = s900[s900["player_id"] == 433049].iloc[0]
    loc = extract_player_local_shap(sh900, 433049, top_n=10)
    assert loc is not None
    assert abs(loc["fair_value_eur"] - float(en_nesyri_row["fair_value_eur"])) < 1.0
    assert len(loc["top_features"]) == 10

    # Verify both Outfield and GK radar profiles produce 6 finite axes in [0, 100]
    gk_row = s900[s900["position_group"] == "GK"].iloc[0]
    for row in (en_nesyri_row, gk_row):
        prof = compute_player_radar_profile(s900, row)
        assert len(prof["labels"]) == 6
        assert all(0.0 <= v <= 100.0 for v in prof["player_values"])
        assert all(0.0 <= v <= 100.0 for v in prof["position_median_values"])


def test_all_plotly_charts_and_mplsoccer_pitch_render_live_data() -> None:
    """Verify every Plotly visualization & mplsoccer tactical pitch renders live Stage 2/3 artifacts."""
    s900 = load_scored_players("900min")
    sh900 = load_shap_matrix("900min")
    cs_long = load_case_studies_longitudinal()
    bench = load_report_json("model_benchmarks.json")
    shap_gl = load_report_json("shap_global_by_position.json")
    bt = load_report_json("temporal_backtest.json")
    st3 = load_report_json("stage3_optimization_experiments.json")
    assert all(x is not None for x in (s900, sh900, cs_long, bench, shap_gl, bt, st3))

    opt = SquadOptimizer(s900)
    for form in ("4-2-3-1", "4-3-3", "25-man-squad"):
        res = opt.solve(
            SquadOptimizationRequest(
                budget_eur=145e6 if form == "25-man-squad" else 80e6,
                formation=form,
                max_avg_age=27.0,
                min_avg_perf=62.0,
                solver="pulp",
            )
        )
        fig = render_tactical_pitch(res, selected_player_id=res.selected_players[0].player_id)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120)
        plt.close(fig)
        assert buf.tell() > 25_000, f"Pitch PNG unexpectedly small for {form}"

    # Verify all 12 Plotly chart builders emit valid JSON with traces
    p_row = s900[s900["player_id"] == 433049].iloc[0]
    loc = extract_player_local_shap(sh900, 433049, top_n=8)
    assert loc is not None

    charts = [
        build_player_radar_chart("Youssef En-Nesyri", compute_player_radar_profile(s900, p_row)),
        build_local_shap_chart(loc, "Youssef En-Nesyri", float(p_row["market_value_eur"])),
        build_anomaly_scatter_chart(s900.head(300), highlight_ids=[433049]),
        build_case_study_trajectory_chart(cs_long[cs_long["player_id"] == 433049], "Youssef En-Nesyri"),
        build_model_benchmark_chart(bench),
        build_modality_ablation_chart(bench),
        build_4pos_shap_block_chart(shap_gl),
        build_temporal_decile_chart(bt["historical_causal_panel_2021_2023"]["pooled_oof_results"], "Tarihsel"),
        build_temporal_decile_chart(bt["prospective_champion_2024_2025_to_2026"], "İleriye Dönük"),
        build_pareto_frontier_chart(pd.DataFrame(st3["budget_pareto_frontier"])),
        build_weight_tradeoff_chart(pd.DataFrame(st3["weight_tradeoff_sweep"])),
        build_tff_policy_chart(pd.DataFrame(st3["tff_policy_counterfactual"])),
        build_objective_ablation_chart(pd.DataFrame(st3["objective_ablation"])),
    ]
    for ch in charts:
        assert len(ch.data) >= 1
        assert len(ch.to_json()) > 200


def test_streamlit_apptest_full_5_tabs_and_slack_banner() -> None:
    """Boot full app/main.py via Streamlit AppTest, verify zero exceptions, real data, and elastic slack rescue."""
    app_path = str(PROJECT_ROOT / "app" / "main.py")
    at = AppTest.from_file(app_path, default_timeout=90)
    at.run()

    assert len(at.exception) == 0, f"Uncaught Streamlit exceptions on initial load: {at.exception}"
    assert len(at.error) == 0, f"Unexpected st.error alerts on initial load: {at.error}"

    # Verify all 5 tabs mounted and real champion R² + live solver output rendered
    all_md = "\n".join(m.value for m in at.markdown)
    assert "Stacking SLSQP Convex" in all_md
    assert "0.9015" in all_md
    assert "Lorem" not in all_md and "TODO" not in all_md

    # Verify live solver KPIs & optimal squad table exist in session state with 11 real players
    opt_res = at.session_state["last_opt_result"]
    assert opt_res.status == "OPTIMAL"
    assert len(opt_res.selected_players) == 11
    assert opt_res.parity_report is not None and opt_res.parity_report.parity_passed

    # Interactive stress test: set ultra-tight infeasible constraints (Budget=€5M, Age<=20.5, Perf>=85)
    # Slider indices in sidebar: 0=budget_m, 1=w1_perf, 2=max_avg_age, 3=min_avg_perf
    at.sidebar.slider[0].set_value(5.0)
    at.sidebar.slider[2].set_value(20.5)
    at.sidebar.slider[3].set_value(85.0)
    at.run()

    assert len(at.exception) == 0, f"Uncaught exception under infeasible slack stress: {at.exception}"
    slack_res = at.session_state["last_opt_result"]
    assert slack_res.status == "OPTIMAL_WITH_SLACK"
    assert len(slack_res.slack_violations) >= 1

    # Verify Turkish SlackViolation alert banner rendered cleanly in DOM
    slack_md = "\n".join(m.value for m in at.markdown)
    assert "ESNEK SLACK" in slack_md and "Sıkı Kısıt Uyarısı" in slack_md

    # Switch to a 25-man squad and verify smooth rerender without state index errors
    at.sidebar.selectbox[1].set_value("25-man-squad")
    at.sidebar.slider[2].set_value(27.0)
    at.sidebar.slider[3].set_value(62.0)
    at.run()
    assert len(at.exception) == 0, f"Uncaught exception switching to 25-man-squad: {at.exception}"
    res25 = at.session_state["last_opt_result"]
    assert res25.status == "OPTIMAL"
    assert len(res25.selected_players) == 25

    # Regression test: toggle cost_mode, budget, objective_mode, and shrink squad 25 -> 3 -> 11
    # (Verifies Streamlit 1.50+ SelectboxSerde never throws TypeError when slot_options labels change)
    at.sidebar.radio[1].set_value("transfer_only")
    at.sidebar.slider[0].set_value(95.0)
    at.run()
    assert len(at.exception) == 0, f"Uncaught exception after cost_mode/budget change: {at.exception}"

    at.sidebar.selectbox[1].set_value("transfer-pack-3")
    at.sidebar.radio[1].set_value("transfer_plus_wage")
    at.sidebar.selectbox[2].set_value("pure_anomaly")
    at.run()
    assert len(at.exception) == 0, f"Uncaught exception shrinking to transfer-pack-3 + pure_anomaly: {at.exception}"
    assert len(at.session_state["last_opt_result"].selected_players) == 3

    at.sidebar.selectbox[1].set_value("4-3-3")
    at.sidebar.selectbox[2].set_value("composite_calibrated")
    at.run()
    assert len(at.exception) == 0, f"Uncaught exception returning to 4-3-3: {at.exception}"
    assert len(at.session_state["last_opt_result"].selected_players) == 11
