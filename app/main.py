"""DEÜ Football Economics Labs — TÜBİTAK 2209-A Interactive Decision Support System (Streamlit)."""

from __future__ import annotations

import html
import importlib
import sys
from pathlib import Path

# Ensure project root is importable when launched via `streamlit run app/main.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

import app.charts as _charts_mod
import app.data_loader as _data_loader_mod
import app.pitch_viz as _pitch_viz_mod
import app.styles as _styles_mod
import app.tabs.tab_methodology as _tab_methodology_mod
import app.tabs.tab_models_xai as _tab_models_xai_mod
import app.tabs.tab_optimizer as _tab_optimizer_mod
import app.tabs.tab_scouting as _tab_scouting_mod
import app.tabs.tab_sensitivity as _tab_sensitivity_mod
import app.tabs.tab_squad_builder as _tab_squad_builder_mod
import src.optimization.engine as _opt_engine_mod
import src.optimization.schemas as _opt_schemas_mod

_EXPECTED_UI_REV = "2026-12-27-pro1"
_EXPECTED_OPT_REV = "2026-12-24-r5"

_opt_reloaded = False
if getattr(_opt_schemas_mod, "_OPT_REV", None) != _EXPECTED_OPT_REV:
    _opt_schemas_mod = importlib.reload(_opt_schemas_mod)
    _opt_reloaded = True
if getattr(_opt_engine_mod, "_OPT_REV", None) != _EXPECTED_OPT_REV or _opt_reloaded:
    _opt_engine_mod = importlib.reload(_opt_engine_mod)
    _data_loader_mod = importlib.reload(_data_loader_mod)
    st.cache_resource.clear()
    _opt_reloaded = True

# Bottom-up UI hot-reload so Streamlit Community Cloud picks up every module without manual reboot
_styles_reloaded = False
if getattr(_styles_mod, "_UI_REV", None) != _EXPECTED_UI_REV:
    _styles_mod = importlib.reload(_styles_mod)
    _styles_reloaded = True
if getattr(_pitch_viz_mod, "_UI_REV", None) != _EXPECTED_UI_REV or _styles_reloaded:
    _pitch_viz_mod = importlib.reload(_pitch_viz_mod)
if getattr(_charts_mod, "_UI_REV", None) != _EXPECTED_UI_REV or _styles_reloaded:
    _charts_mod = importlib.reload(_charts_mod)
if getattr(_tab_optimizer_mod, "_UI_REV", None) != _EXPECTED_UI_REV or _styles_reloaded or _opt_reloaded:
    _tab_optimizer_mod = importlib.reload(_tab_optimizer_mod)
if getattr(_tab_squad_builder_mod, "_UI_REV", None) != _EXPECTED_UI_REV or _styles_reloaded or _opt_reloaded:
    _tab_squad_builder_mod = importlib.reload(_tab_squad_builder_mod)
if getattr(_tab_scouting_mod, "_UI_REV", None) != _EXPECTED_UI_REV or _styles_reloaded:
    _tab_scouting_mod = importlib.reload(_tab_scouting_mod)
if getattr(_tab_models_xai_mod, "_UI_REV", None) != _EXPECTED_UI_REV or _styles_reloaded:
    _tab_models_xai_mod = importlib.reload(_tab_models_xai_mod)
if getattr(_tab_sensitivity_mod, "_UI_REV", None) != _EXPECTED_UI_REV or _styles_reloaded or _opt_reloaded:
    _tab_sensitivity_mod = importlib.reload(_tab_sensitivity_mod)
if getattr(_tab_methodology_mod, "_UI_REV", None) != _EXPECTED_UI_REV or _styles_reloaded:
    _tab_methodology_mod = importlib.reload(_tab_methodology_mod)

from app.data_loader import (
    LEAGUE_LABELS_TR,
    load_case_studies_longitudinal,
    load_dataset_summary,
    load_optimizer,
    load_processed_json,
    load_report_csv,
    load_report_json,
    load_scored_players,
    load_shap_matrix,
)
from src.optimization.tactical import get_club_archetypes, get_formation_blueprint, list_formations

SquadOptimizationRequest = _opt_schemas_mod.SquadOptimizationRequest
inject_global_css = _styles_mod.inject_global_css
render_tab_optimizer = _tab_optimizer_mod.render_tab_optimizer
render_tab_squad_builder = _tab_squad_builder_mod.render_tab_squad_builder
render_tab_scouting = _tab_scouting_mod.render_tab_scouting
render_tab_models_xai = _tab_models_xai_mod.render_tab_models_xai
render_tab_sensitivity = _tab_sensitivity_mod.render_tab_sensitivity
render_tab_methodology = _tab_methodology_mod.render_tab_methodology

_FOREIGN_SHORT_LABELS: dict[str, str] = {
    "TFF_2025_26_12_PLUS_2": "TFF 12+2",
    "TFF_2024_25_STANDARD": "TFF 14",
    "TFF_LEGACY_8_PLUS_3": "TFF 8+3",
    "OPEN_MONEYBALL": "Serbest",
    "CUSTOM": "Özel Limit",
}


def _mobile_scenario_summary(req: SquadOptimizationRequest) -> str:
    """Build compact single-line scenario string for the mobile-only top bar."""
    tier_txt = (
        f"İlk %{int(round((1.0 - float(req.min_club_rank_pct)) * 100))}"
        if req.min_club_rank_pct is not None
        else "Tüm Kulüpler"
    )
    tff_txt = _FOREIGN_SHORT_LABELS.get(str(req.foreign_rule_preset), str(req.foreign_rule_preset))
    return f"{req.formation} · €{req.budget_eur / 1e6:.0f}M · {tier_txt} · {tff_txt}"


def _render_sidebar(scored_df) -> tuple[str, SquadOptimizationRequest, bool]:
    """Render institutional control sidebar with zero emojis and preserved widget indices."""
    with st.sidebar:
        st.markdown(
            '<div class="sb-brand">'
            '<div class="sb-monogram">DEÜ</div>'
            "<div>"
            '<div class="sb-title">Football Economics</div>'
            '<div class="sb-sub">TÜBİTAK 2209-A · 0-1 ILP &amp; XAI</div>'
            "</div>"
            "</div>",
            unsafe_allow_html=True,
        )

        # Quick Club Budget Archetype Preset (from tactical_config.json)
        archetypes = get_club_archetypes()
        arch_keys = ["custom_manual"] + list(archetypes.keys())
        arch_labels = {"custom_manual": "Serbest Parametre (Manuel)"} | {
            k: v["label_tr"] for k, v in archetypes.items()
        }
        selected_arch = st.selectbox(
            "Kulüp Bütçe Arketipi",
            options=arch_keys,
            format_func=lambda k: arch_labels[k],
            index=0,
        )

        # Resolve defaults from archetype if chosen
        if selected_arch != "custom_manual":
            acfg = archetypes[selected_arch]
            def_budget = float(acfg["budget_xi_eur_m"])
            def_form = str(acfg["default_formation"])
            def_age = float(acfg["max_avg_age"])
            def_preset = str(acfg["default_regulatory_preset"])
            def_w1 = float(acfg["recommended_w1_perf"])
        else:
            def_budget = 60.0
            def_form = "4-2-3-1"
            def_age = 26.5
            def_preset = "TFF_2025_26_12_PLUS_2"
            def_w1 = 0.50

        cohort = st.radio(
            "Veri Havuzu (Dakika Eşiği)",
            options=["900min", "500min"],
            format_func=lambda c: "Birincil (≥900 dk)" if c == "900min" else "Duyarlılık (≥500 dk)",
            horizontal=True,
        )

        st.markdown('<div class="sb-eyebrow">BÜTÇE VE MALİYET</div>', unsafe_allow_html=True)
        formations = list_formations()
        form_idx = formations.index(def_form) if def_form in formations else 0
        formation = st.selectbox(
            "Taktik Diziliş / Kadro Şablonu",
            options=formations,
            index=form_idx,
            format_func=lambda f: f"{f} — {get_formation_blueprint(f).label_tr}",
        )
        bp = get_formation_blueprint(formation)
        if selected_arch != "custom_manual" and bp.squad_size == 25:
            def_budget = float(archetypes[selected_arch]["budget_squad25_eur_m"])
        elif selected_arch != "custom_manual" and bp.squad_size <= 5:
            def_budget = float(archetypes[selected_arch]["budget_transfer_pack_eur_m"])
        elif selected_arch == "custom_manual" and bp.squad_size == 25:
            def_budget = 185.0
        elif selected_arch == "custom_manual" and bp.squad_size <= 5:
            def_budget = 25.0

        max_budget_slider = 400.0 if bp.squad_size == 25 else 250.0
        budget_m = st.slider(
            "Maksimum Bütçe (B_max, €M)",
            min_value=5.0,
            max_value=max_budget_slider,
            value=min(def_budget, max_budget_slider),
            step=2.5,
            format="€%.1fM",
        )

        cost_mode = st.radio(
            "Maliyet Tanımı",
            options=["transfer_plus_wage", "transfer_only"],
            format_func=lambda m: (
                "Bonservis + Tahmini Yıllık Maaş*"
                if m == "transfer_plus_wage"
                else "Yalnızca Bonservis (Transfermarkt V_i)"
            ),
            help="*Tahmini Yıllık Maaş: UEFA Lig-Bazlı Tahmini Brüt Yıllık Maaş Proksisi (COND-G1-04).",
        )

        st.markdown('<div class="sb-eyebrow">AMAÇ FONKSİYONU</div>', unsafe_allow_html=True)
        obj_choice = st.selectbox(
            "Optimizasyon Amaç Modu",
            options=["composite_calibrated", "pure_anomaly", "composite_xg_xa"],
            format_func=lambda x: {
                "composite_calibrated": "Mod B: Birleşik (Perf + Fark) · Önerilen",
                "pure_anomaly": "Mod A: Saf Finansal Anomali (∑ΔV)",
                "composite_xg_xa": "Mod B0: Ham xG+xA + Fark (Ablasyon)",
            }[x],
        )
        if obj_choice == "pure_anomaly":
            objective_mode = "pure_anomaly"
            perf_metric_mode = "position_calibrated"
            w1_perf, w2_anomaly = 0.5, 0.5
        elif obj_choice == "composite_xg_xa":
            objective_mode = "composite"
            perf_metric_mode = "baseline_xg_xa"
            w1_perf = st.slider("w₁ Performans Ağırlığı (w₂ = 1 − w₁)", 0.0, 1.0, def_w1, 0.05)
            w2_anomaly = round(1.0 - w1_perf, 4)
        else:
            objective_mode = "composite"
            perf_metric_mode = "position_calibrated"
            w1_perf = st.slider("w₁ Performans Ağırlığı (w₂ = 1 − w₁)", 0.0, 1.0, def_w1, 0.05)
            w2_anomaly = round(1.0 - w1_perf, 4)

        st.markdown('<div class="sb-eyebrow">SPORTİF VE TFF KISITLARI</div>', unsafe_allow_html=True)
        max_avg_age = st.slider("Maksimum Yaş Ortalaması (Ā_max)", 20.0, 32.0, def_age, 0.5)
        min_avg_perf = st.slider("Minimum Performans Tabanı (Q_min)", 40.0, 88.0, 62.0, 1.0)
        is_tight_arch = selected_arch == "anadolu_kulubu"
        min_player_perf = st.slider(
            "Bireysel Min. Oyuncu Performansı",
            min_value=0.0,
            max_value=75.0,
            value=40.0 if is_tight_arch else 50.0,
            step=5.0,
            help=(
                "Her seçilen oyuncu için bireysel minimum perf_score_0_100 tabanı. "
                "Varsayılan 50 puan, bütçe açmak için düşük performanslı dolgu oyuncu seçilmesini "
                "(barbell etkisi) engeller; 0 = devre dışı."
            ),
        )
        min_mv_m = st.slider(
            "Min. Oyuncu Piyasa Değeri (€M)",
            min_value=0.0,
            max_value=15.0,
            value=0.0 if is_tight_arch else 1.0,
            step=0.5,
            format="€%.1fM",
            help=(
                "€50K–€800K bandındaki mikro değerli oyuncuların yüksek yüzdesel log-anomaliyle "
                "ilk 11'e dolgu olarak girmesini önler; 0 = tüm piyasa değerleri."
            ),
        )
        club_tier_opts = ["top_half", "no_relegation", "european_tier", "title_tier", "all"]
        club_tier_labels = {
            "top_half": "Ligin Üst Yarısı (İlk %50 · Önerilen)",
            "no_relegation": "Küme Düşme Hattı Hariç (İlk %75)",
            "european_tier": "Avrupa Kupaları Bandı (İlk %35)",
            "title_tier": "Şampiyonluk Yarışı (İlk %20)",
            "all": "Tüm Kulüpler (Alt Sıra Dâhil)",
        }
        club_tier_thresholds = {
            "top_half": 0.50,
            "no_relegation": 0.25,
            "european_tier": 0.65,
            "title_tier": 0.80,
            "all": None,
        }
        club_tier = st.selectbox(
            "Kulüp Lig Seviyesi Filtresi",
            options=club_tier_opts,
            index=1 if is_tight_arch else 0,
            format_func=lambda k: club_tier_labels[k],
            help="Küme düşme hattı veya alt sıra takımlarından gelen aşırı ucuz sapmaları filtreler.",
        )
        min_club_rank_pct = club_tier_thresholds[club_tier]

        preset_opts = [
            "TFF_2025_26_12_PLUS_2",
            "TFF_2024_25_STANDARD",
            "TFF_LEGACY_8_PLUS_3",
            "OPEN_MONEYBALL",
            "CUSTOM",
        ]
        preset_labels = {
            "TFF_2025_26_12_PLUS_2": "TFF 2025–26 (12+2 U23 Kuralı)",
            "TFF_2024_25_STANDARD": "TFF 2024–25 (14 Yabancı)",
            "TFF_LEGACY_8_PLUS_3": "TFF Eski 8+3 Yerli Kuralı",
            "OPEN_MONEYBALL": "Serbest Pazar (Yabancı Sınırsız)",
            "CUSTOM": "Özel Yabancı Limiti",
        }
        p_idx = preset_opts.index(def_preset) if def_preset in preset_opts else 0
        foreign_preset = st.selectbox(
            "Yabancı Kontenjanı Kuralı",
            options=preset_opts,
            index=p_idx,
            format_func=lambda k: preset_labels[k],
        )
        custom_max_foreign = None
        if foreign_preset == "CUSTOM":
            custom_max_foreign = st.slider("Özel Maks. Yabancı Oyuncu", 0, bp.squad_size, min(9, bp.squad_size))

        strict_sub_pos = st.checkbox("Alt Mevki Taktik Gerçekçiliği (LB/RB/CB/DM/ST)", value=True)
        allow_slack = st.checkbox("Çözümsüzlükte Esnek Slack B Planı", value=True)

        with st.expander("Lig, Sözleşme, Oyuncu Sabitleme ve Çözücü"):
            leagues = st.multiselect(
                "Aday Lig Havuzu",
                options=list(LEAGUE_LABELS_TR.keys()),
                default=list(LEAGUE_LABELS_TR.keys()),
                format_func=lambda k: LEAGUE_LABELS_TR[k],
            )
            bosman_only = st.checkbox("Yalnızca Sözleşmesi ≤ 12 Ay Kalanlar (Bosman)", value=False)
            min_anom_only = st.checkbox("Yalnızca Fırsat Oyuncuları (Fark_i > 0)", value=False)

            include_ids: list[int] = []
            exclude_ids: list[int] = []
            if scored_df is not None and not scored_df.empty:
                p_choices = {
                    f"{r.player_name} ({r.club_name} · {r.canonical_sub_pos})": int(r.player_id)
                    for r in scored_df.sort_values("market_value_eur", ascending=False).itertuples(index=False)
                }
                inc_sel = st.multiselect("Kadroya Zorunlu Dahil Et (x_i = 1)", options=list(p_choices.keys()), max_selections=5)
                exc_sel = st.multiselect("Havuzdan Hariç Tut (x_i = 0)", options=list(p_choices.keys()), max_selections=10)
                include_ids = [p_choices[k] for k in inc_sel if k in p_choices]
                exclude_ids = [
                    p_choices[k] for k in exc_sel if k in p_choices and p_choices[k] not in include_ids
                ]

            solver_choice = st.selectbox(
                "0-1 ILP Çözücü Motoru",
                options=["both_verify", "pulp", "ortools"],
                format_func=lambda s: {
                    "both_verify": "İkili Doğrulama (PuLP CBC + OR-Tools)",
                    "pulp": "PuLP (COIN-OR CBC)",
                    "ortools": "Google OR-Tools (CBC)",
                }[s],
            )
            include_greedy = st.checkbox("Açgözlü (Greedy) Kıyaslamasını Hesapla", value=True)

        st.markdown('<div style="height:0.3rem;"></div>', unsafe_allow_html=True)
        clicked = st.button("Kadroyu Optimize Et", type="primary", width="stretch")

    req = SquadOptimizationRequest(
        budget_eur=budget_m * 1_000_000.0,
        cost_mode=cost_mode,
        objective_mode=objective_mode,
        perf_metric_mode=perf_metric_mode,
        w1_perf=w1_perf,
        w2_anomaly=w2_anomaly,
        formation=formation,
        strict_sub_positions=strict_sub_pos,
        max_avg_age=max_avg_age,
        min_avg_perf=min_avg_perf,
        min_player_perf=min_player_perf,
        foreign_rule_preset=foreign_preset,
        max_foreign=custom_max_foreign,
        allow_slack=allow_slack,
        leagues=leagues if leagues else None,
        min_minutes=900 if cohort == "900min" else 500,
        max_contract_months=12.0 if bosman_only else None,
        min_player_market_value_eur=min_mv_m * 1_000_000.0 if min_mv_m > 0.0 else None,
        min_club_rank_pct=min_club_rank_pct,
        include_player_ids=include_ids,
        exclude_player_ids=exclude_ids,
        min_anomaly_only=min_anom_only,
        solver=solver_choice,
        include_greedy_comparison=include_greedy,
    )
    return cohort, req, clicked


def main() -> None:
    st.set_page_config(
        page_title="TÜBİTAK 2209-A | Futbol Ekonomisi Karar Destek Sistemi",
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="auto",
    )
    inject_global_css()
    st.session_state.pop("optimizer_inspected_player_idx", None)

    # Load primary artifacts cleanly
    scored_900 = load_scored_players("900min")
    scored_500 = load_scored_players("500min")
    shap_900 = load_shap_matrix("900min")
    shap_500 = load_shap_matrix("500min")
    case_studies_long = load_case_studies_longitudinal()

    bench_json = load_report_json("model_benchmarks.json")
    imp_json = load_report_json("imputation_benchmark.json")
    res_json = load_report_json("residuals_diagnostics.json")
    shap_global = load_report_json("shap_global_by_position.json")
    backtest_json = load_report_json("temporal_backtest.json")
    case_studies_json = load_report_json("case_studies_scored.json")
    stage3_json = load_report_json("stage3_optimization_experiments.json")
    sig_df = load_report_csv("significance_tests.csv")
    ds_summary = load_dataset_summary()
    er_telemetry = load_processed_json("entity_resolution_telemetry.json")

    cohort, req, clicked = _render_sidebar(scored_900)

    # Flat Institutional Masthead (zero gradients, zero emojis, zero neon pills)
    champ_name = (
        bench_json.get("run_metadata", {}).get("champion_model", "Stacking GBDT")
        if bench_json
        else "Stage 2 Bekleniyor"
    )
    champ_r2 = (
        float(bench_json.get("run_metadata", {}).get("champion_test_r2_log", 0.0))
        if bench_json
        else 0.0
    )
    n_900 = len(scored_900) if scored_900 is not None else 0
    n_500 = len(scored_500) if scored_500 is not None else 0
    universe_txt = (
        f"6 Lig ({n_900:,} / {n_500:,})".replace(",", ".")
        if (n_900 and n_500)
        else "6 Lig · 2024–25"
    )

    masthead_html = (
        '<div class="masthead">'
        "<div>"
        '<div class="masthead-kicker">DEÜ FOOTBALL ECONOMICS · TÜBİTAK 2209-A · KARAR DESTEK SİSTEMİ</div>'
        '<div class="masthead-title">Futbol Ekonomisinde Sürdürülebilirlik ve Kadro Optimizasyonu</div>'
        "</div>"
        '<div class="masthead-meta">'
        '<span class="dot dot-pos"></span>'
        f'<span>{html.escape(champ_name.replace("_", " "))}</span>'
        '<span class="masthead-sep">·</span>'
        f'<span>Test R² {champ_r2:.4f}</span>'
        '<span class="masthead-sep">·</span>'
        f'<span>{html.escape(universe_txt)}</span>'
        '<span class="masthead-sep">·</span>'
        "<span>2024–25</span>"
        "</div>"
        "</div>"
    )
    st.markdown(masthead_html, unsafe_allow_html=True)

    # Mobile-only active parameter strip (hidden on desktop, displayed at <=768px)
    mobile_bar_html = (
        '<div class="mobile-filter-bar">'
        f'<span class="mobile-filter-val">{html.escape(_mobile_scenario_summary(req))}</span>'
        '<span class="mobile-filter-hint">Parametreler için sol üst menüyü (&gt;) açın</span>'
        "</div>"
    )
    st.markdown(mobile_bar_html, unsafe_allow_html=True)

    active_scored = scored_900 if cohort == "900min" else (scored_500 if scored_500 is not None else scored_900)
    active_shap = shap_900 if cohort == "900min" else (shap_500 if shap_500 is not None else shap_900)

    if active_scored is None:
        st.warning(
            "Stage 2 makine öğrenmesi puanlama çıktısı (`data/processed/players_scored_900min.parquet`) "
            "henüz diskte bulunamadı. Stage 2 tamamlandığında sayfa otomatik olarak gerçek verilerle dolacaktır."
        )
        tab_m = st.tabs(["Metodoloji"])[0]
        with tab_m:
            render_tab_methodology(ds_summary, er_telemetry)
        return

    optimizer = load_optimizer(cohort)
    assert optimizer is not None

    # Cache last optimization result in session_state; re-solve when CTA clicked or request changed
    req_sig = (cohort, req.model_dump_json())
    if clicked or "last_opt_result" not in st.session_state or st.session_state.get("last_opt_sig") != req_sig:
        with st.spinner("0-1 ILP çözücüsü kadroyu hesaplıyor..."):
            st.session_state["last_opt_result"] = optimizer.solve(req)
            st.session_state["last_opt_sig"] = req_sig

    opt_result = st.session_state["last_opt_result"]

    tab1, tab_builder, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Optimum Kadro",
            "Kadro Kurucu",
            "Anomali & Vaka",
            "Model & XAI",
            "Duyarlılık",
            "Metodoloji",
        ]
    )

    with tab1:
        render_tab_optimizer(active_scored, active_shap, opt_result, req)
    with tab_builder:
        render_tab_squad_builder(
            scored_900=scored_900 if scored_900 is not None else active_scored,
            scored_500=scored_500,
            shap_900=shap_900,
            shap_500=shap_500,
            opt_result=opt_result,
            optimizer=optimizer,
            base_req=req,
        )
    with tab2:
        render_tab_scouting(
            scored_900=scored_900 if scored_900 is not None else active_scored,
            scored_500=scored_500,
            shap_900=shap_900,
            shap_500=shap_500,
            case_studies_long=case_studies_long,
            case_studies_json=case_studies_json,
        )
    with tab3:
        render_tab_models_xai(
            bench_json=bench_json,
            imp_json=imp_json,
            res_json=res_json,
            shap_global=shap_global,
            backtest_json=backtest_json,
            sig_df=sig_df,
        )
    with tab4:
        render_tab_sensitivity(optimizer, req, stage3_json)
    with tab5:
        render_tab_methodology(ds_summary, er_telemetry)


if __name__ == "__main__":
    main()
