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
    build_custom_squad_score_chart,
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
from app.pitch_viz import render_custom_builder_pitch, render_tactical_pitch
from app.tabs.tab_squad_builder import BUILDER_FORMATIONS, _build_preset_squad, evaluate_custom_squad
from src.optimization.engine import SquadOptimizer
from src.optimization.schemas import SquadOptimizationRequest
from src.optimization.tactical import get_formation_blueprint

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
    # Verify default Barbell + min market value + top-half club quality filters are enforced
    assert all(p.perf_score_0_100 >= 50.0 for p in opt_res.selected_players)
    assert all(p.market_value_eur >= 1_000_000.0 for p in opt_res.selected_players)
    assert all(p.club_name not in {"Adana Demirspor", "Girona FC", "Getafe CF", "Southampton FC"} for p in opt_res.selected_players)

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


def test_custom_squad_builder_scoring_pitch_and_ui() -> None:
    """Verify Custom Squad Builder evaluator, '+' pitch renderer, score chart, presets & AppTest interactions."""
    s500 = load_scored_players("500min")
    assert s500 is not None and len(s500) == 2229

    # 1. Empty squad pitch renders '+' markers cleanly
    bp_default = get_formation_blueprint("4-2-3-1")
    empty_ev = evaluate_custom_squad("4-2-3-1", {}, s500)
    assert empty_ev["filled_count"] == 0 and empty_ev["overall_score"] == 0.0
    fig_empty = render_custom_builder_pitch(bp_default, empty_ev["slot_evaluations"])
    buf_e = io.BytesIO()
    fig_empty.savefig(buf_e, format="png", dpi=120)
    plt.close(fig_empty)
    assert buf_e.tell() > 20_000

    # 2. Partial squad with 1 Undervalued + 1 Overvalued + 1 Out-of-Position check
    under_st = int(s500[(s500["position_group"] == "FWD") & (s500["anomaly_class"] == "Undervalued")].iloc[0]["player_id"])
    over_gk = int(s500[(s500["position_group"] == "GK") & (s500["anomaly_class"] == "Overvalued")].iloc[0]["player_id"])
    oop_cb_at_rw = int(s500[s500["canonical_sub_pos"] == "CB"].iloc[0]["player_id"])
    part_ev = evaluate_custom_squad("4-2-3-1", {"ST": under_st, "GK": over_gk, "RW": oop_cb_at_rw}, s500)
    assert part_ev["filled_count"] == 3
    assert part_ev["counts"]["undervalued"] >= 1
    assert part_ev["counts"]["overvalued"] >= 1
    assert part_ev["counts"]["out_of_position"] == 1
    assert len(part_ev["flagged_players"]) >= 2

    # 3. Full 11/11 preset + pitch + pillar score chart across all 5 formations
    for form in BUILDER_FORMATIONS:
        preset = _build_preset_squad(form, s500, league_filter="TR1")
        assert len(preset) == 11 and len(set(preset.values())) == 11
        ev = evaluate_custom_squad(form, preset, s500)
        assert ev["is_complete"] and 0.0 < ev["overall_score"] <= 100.0
        assert len(ev["pillars"]) == 5
        ch = build_custom_squad_score_chart(ev)
        assert len(ch.data) == 1 and len(ch.to_json()) > 200
        fig_f = render_custom_builder_pitch(
            get_formation_blueprint(form),
            ev["slot_evaluations"],
            overall_score=ev["overall_score"],
            grade=ev["grade"],
        )
        buf_f = io.BytesIO()
        fig_f.savefig(buf_f, format="png", dpi=120)
        plt.close(fig_f)
        assert buf_f.tell() > 25_000

    # 4. Headless AppTest interaction: load TR1 11 preset -> run AI duel -> load ILP 11 -> clear
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "main.py"), default_timeout=90)
    at.run()
    assert len(at.exception) == 0

    at.button(key="btn_load_tr1_preset").click().run()
    assert len(at.exception) == 0, f"Exception loading TR1 preset: {at.exception}"
    assert len(at.session_state["custom_squad_slots"]) == 11

    at.button(key="btn_ai_duel_custom").click().run()
    assert len(at.exception) == 0, f"Exception running AI duel: {at.exception}"
    assert "custom_squad_ai_duel" in at.session_state

    at.button(key="btn_load_ilp_preset").click().run()
    assert len(at.exception) == 0, f"Exception loading ILP preset: {at.exception}"
    assert len(at.session_state["custom_squad_slots"]) == 11

    at.button(key="btn_clear_custom_squad").click().run()
    assert len(at.exception) == 0, f"Exception clearing custom squad: {at.exception}"
    assert len(at.session_state["custom_squad_slots"]) == 0
