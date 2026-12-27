"""DEÜ Futbol Ekonomisi Araştırma Grubu — TÜBİTAK 2209-A Karar Destek Platformu (Streamlit)."""

from __future__ import annotations

import html
import importlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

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

_EXPECTED_UI_REV = "2026-12-27-human2"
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

# Bottom-up UI hot-reload (including data_loader) so Streamlit Community Cloud stays 100% synced
_loader_reloaded = False
if getattr(_data_loader_mod, "_UI_REV", None) != _EXPECTED_UI_REV:
    _data_loader_mod = importlib.reload(_data_loader_mod)
    _loader_reloaded = True

_styles_reloaded = False
if getattr(_styles_mod, "_UI_REV", None) != _EXPECTED_UI_REV:
    _styles_mod = importlib.reload(_styles_mod)
    _styles_reloaded = True

_base_reloaded = _styles_reloaded or _loader_reloaded
if getattr(_pitch_viz_mod, "_UI_REV", None) != _EXPECTED_UI_REV or _base_reloaded:
    _pitch_viz_mod = importlib.reload(_pitch_viz_mod)
if getattr(_charts_mod, "_UI_REV", None) != _EXPECTED_UI_REV or _base_reloaded:
    _charts_mod = importlib.reload(_charts_mod)
if getattr(_tab_optimizer_mod, "_UI_REV", None) != _EXPECTED_UI_REV or _base_reloaded or _opt_reloaded:
    _tab_optimizer_mod = importlib.reload(_tab_optimizer_mod)
if getattr(_tab_squad_builder_mod, "_UI_REV", None) != _EXPECTED_UI_REV or _base_reloaded or _opt_reloaded:
    _tab_squad_builder_mod = importlib.reload(_tab_squad_builder_mod)
if getattr(_tab_scouting_mod, "_UI_REV", None) != _EXPECTED_UI_REV or _base_reloaded:
    _tab_scouting_mod = importlib.reload(_tab_scouting_mod)
if getattr(_tab_models_xai_mod, "_UI_REV", None) != _EXPECTED_UI_REV or _base_reloaded:
    _tab_models_xai_mod = importlib.reload(_tab_models_xai_mod)
if getattr(_tab_sensitivity_mod, "_UI_REV", None) != _EXPECTED_UI_REV or _base_reloaded or _opt_reloaded:
    _tab_sensitivity_mod = importlib.reload(_tab_sensitivity_mod)
if getattr(_tab_methodology_mod, "_UI_REV", None) != _EXPECTED_UI_REV or _base_reloaded:
    _tab_methodology_mod = importlib.reload(_tab_methodology_mod)

from app.data_loader import (
    LEAGUE_LABELS_TR,
    humanize_club_name,
    humanize_sub_position_tr,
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
        f"Üst %{int(round((1.0 - float(req.min_club_rank_pct)) * 100))}"
        if req.min_club_rank_pct is not None
        else "Tüm Kulüpler"
    )
    tff_txt = _FOREIGN_SHORT_LABELS.get(str(req.foreign_rule_preset), str(req.foreign_rule_preset))
    return f"{req.formation} · €{req.budget_eur / 1e6:.0f}M · {tier_txt} · {tff_txt}"


def _render_sidebar(scored_df) -> tuple[str, SquadOptimizationRequest, bool]:
    """Render humanized editorial control sidebar preserving exact AppTest widget positional indices."""
    with st.sidebar:
        st.markdown(
            '<div class="sb-brand">'
            '<div class="sb-monogram">DEÜ</div>'
            "<div>"
            '<div class="sb-title">Futbol Ekonomisi</div>'
            '<div class="sb-sub">TÜBİTAK 2209-A Araştırma Platformu</div>'
            "</div>"
            "</div>"
            '<p class="sb-intro">Hazır bir kulüp profili seçin veya bütçeyi kaydırın; optimum kadro anlık güncellenir.</p>',
            unsafe_allow_html=True,
        )

        # selectbox[0]: Quick Club Profile Preset
        archetypes = get_club_archetypes()
        arch_keys = ["custom_manual"] + list(archetypes.keys())
        arch_labels = {"custom_manual": "Özel Ayarlar (Kendi Senaryom)"} | {
            k: v["label_tr"] for k, v in archetypes.items()
        }
        selected_arch = st.selectbox(
            "Hazır Kulüp Profili",
            options=arch_keys,
            format_func=lambda k: arch_labels[k],
            index=0,
        )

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

        # radio[0]: Player Pool
        cohort = st.radio(
            "Oyuncu Havuzu",
            options=["900min", "500min"],
            format_func=lambda c: "Ana Havuz (≥900 dk)" if c == "900min" else "Geniş Havuz (≥500 dk)",
            horizontal=True,
            help="Ana havuz 2024–25'te en az 900 dakika oynamış 1.848 istikrarlı oyuncuyu, geniş havuz 500+ dk oynamış 2.229 oyuncuyu kapsar.",
        )

        st.markdown('<div class="sb-eyebrow">Bütçe ve Diziliş</div>', unsafe_allow_html=True)
        # selectbox[1]: Tactical Formation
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

        # slider[0]: Budget
        max_budget_slider = 400.0 if bp.squad_size == 25 else 250.0
        budget_m = st.slider(
            "Toplam Bütçe Limiti (€M)",
            min_value=5.0,
            max_value=max_budget_slider,
            value=min(def_budget, max_budget_slider),
            step=2.5,
            format="€%.1fM",
            help="Seçilecek tüm oyuncuların toplam maliyetini sınırlar.",
        )

        # radio[1]: Cost Mode
        cost_mode = st.radio(
            "Maliyet Hesabı",
            options=["transfer_plus_wage", "transfer_only"],
            format_func=lambda m: (
                "Bonservis + Tahmini Yıllık Maaş*"
                if m == "transfer_plus_wage"
                else "Yalnızca Piyasa Değeri (Bonservis)"
            ),
            help="*Bonservis bedeline ek olarak, her ligin UEFA maaş oranlarına göre hesaplanan tahmini 1 yıllık brüt maaş bütçeye dâhil edilir.",
        )

        st.markdown('<div class="sb-eyebrow">Kadro Seçim Stratejisi</div>', unsafe_allow_html=True)
        # selectbox[2]: Objective Mode
        obj_choice = st.selectbox(
            "Öncelik Modu",
            options=["composite_calibrated", "pure_anomaly", "composite_xg_xa"],
            format_func=lambda x: {
                "composite_calibrated": "Dengeli: Performans + Değer Fırsatı (Önerilen)",
                "pure_anomaly": "Yalnızca Değer Fırsatı (En Yüksek İskonto)",
                "composite_xg_xa": "Kıyaslama: Sadece Gol+Asist Beklentisi (xG+xA)",
            }[x],
        )
        # slider[1]: Performance-Value Trade-off Weight (conditional)
        if obj_choice == "pure_anomaly":
            objective_mode = "pure_anomaly"
            perf_metric_mode = "position_calibrated"
            w1_perf, w2_anomaly = 0.5, 0.5
        elif obj_choice == "composite_xg_xa":
            objective_mode = "composite"
            perf_metric_mode = "baseline_xg_xa"
            w1_perf = st.slider(
                "Performans – Fırsat Dengesi",
                0.0,
                1.0,
                def_w1,
                0.05,
                help="0 = tamamen ucuz değer fırsatı, 1 = tamamen saha içi performans (w₁ / w₂ = 1 − w₁).",
            )
            w2_anomaly = round(1.0 - w1_perf, 4)
        else:
            objective_mode = "composite"
            perf_metric_mode = "position_calibrated"
            w1_perf = st.slider(
                "Performans – Fırsat Dengesi",
                0.0,
                1.0,
                def_w1,
                0.05,
                help="0 = tamamen ucuz değer fırsatı, 1 = tamamen saha içi performans (w₁ / w₂ = 1 − w₁).",
            )
            w2_anomaly = round(1.0 - w1_perf, 4)

        st.markdown('<div class="sb-eyebrow">Sportif Hedefler ve Kontenjan</div>', unsafe_allow_html=True)
        # slider[2]: Max Avg Age
        max_avg_age = st.slider(
            "En Yüksek Kadro Yaş Ortalaması",
            20.0,
            32.0,
            def_age,
            0.5,
            help="Seçilen kadronun yaş ortalaması bu sınırı aşamaz.",
        )
        # slider[3]: Min Avg Perf
        min_avg_perf = st.slider(
            "En Düşük Kadro Performans Ortalaması",
            40.0,
            88.0,
            62.0,
            1.0,
            help="Kadronun 0–100 ölçeğindeki ortalama saha performansı bu tabanın üzerinde kalır.",
        )

        # Keep slider[4], slider[5], selectbox[3] cleanly organized inside a calm expander (preserves exact AppTest order!)
        is_tight_arch = selected_arch == "anadolu_kulubu"
        with st.expander("Gerçekçilik ve Kalite Filtreleri", expanded=False):
            min_player_perf = st.slider(
                "En Düşük Bireysel Oyuncu Performansı",
                min_value=0.0,
                max_value=75.0,
                value=40.0 if is_tight_arch else 50.0,
                step=5.0,
                help=(
                    "Seçilecek her oyuncunun ulaşması gereken en düşük bireysel performans puanı (0–100). "
                    "Varsayılan 50 puan, sırf bütçe açmak için çok zayıf oyuncu alınmasını önler; 0 = kapalı."
                ),
            )
            min_mv_m = st.slider(
                "En Düşük Oyuncu Piyasa Değeri (€M)",
                min_value=0.0,
                max_value=15.0,
                value=0.0 if is_tight_arch else 1.0,
                step=0.5,
                format="€%.1fM",
                help=(
                    "Çok düşük piyasa değerli (€50B–€800B) oyuncuların yalnızca oransal ucuzluk nedeniyle "
                    "ilk 11'e dolgu olarak girmesini önler; 0 = tüm oyuncular dâhil."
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
                "Kulüp Lig Seviyesi",
                options=club_tier_opts,
                index=1 if is_tight_arch else 0,
                format_func=lambda k: club_tier_labels[k],
                help="Küme düşme hattındaki veya alt sıra takımlarından gelen aşırı ucuz sapmaları filtreler.",
            )
            min_club_rank_pct = club_tier_thresholds[club_tier]

        # selectbox[4]: Foreign Rule Preset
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
            custom_max_foreign = st.slider("Özel En Fazla Yabancı Oyuncu", 0, bp.squad_size, min(9, bp.squad_size))

        # checkbox[0] & checkbox[1]
        strict_sub_pos = st.checkbox(
            "Doğal Mevki Zorunluluğu (Sol Bek, Stoper, Ön Libero vb.)",
            value=True,
            help="Oyuncuların yalnızca doğal mevkilerine veya oynayabildikleri rollerde görev almasını sağlar.",
        )
        allow_slack = st.checkbox(
            "Kısıtlar Çok Sıkıysa Esnek B Planı Kullan",
            value=True,
            help="Tüm sınırlar aynı anda sağlanamazsa limitleri en az düzeyde esneterek en yakın geçerli kadroyu üretir.",
        )

        with st.expander("Lig, Sözleşme, Oyuncu Sabitleme ve Çözücü", expanded=False):
            leagues = st.multiselect(
                "Aday Lig Havuzu",
                options=list(LEAGUE_LABELS_TR.keys()),
                default=list(LEAGUE_LABELS_TR.keys()),
                format_func=lambda k: LEAGUE_LABELS_TR[k],
            )
            bosman_only = st.checkbox("Yalnızca Sözleşmesi ≤ 12 Ay Kalanlar (Bosman)", value=False)
            min_anom_only = st.checkbox(
                "Yalnızca Değerinin Altında Fiyatlananlar (Fırsat)",
                value=False,
                help="Yalnızca tahmini adil değeri güncel piyasa değerinin üzerinde olan oyuncuları aday havuzuna alır (ΔV > 0).",
            )

            include_ids: list[int] = []
            exclude_ids: list[int] = []
            if scored_df is not None and not scored_df.empty:
                p_choices = {
                    f"{r.player_name} ({humanize_club_name(str(r.club_name))} · {humanize_sub_position_tr(str(r.canonical_sub_pos))})": int(
                        r.player_id
                    )
                    for r in scored_df.sort_values("market_value_eur", ascending=False).itertuples(index=False)
                }
                inc_sel = st.multiselect(
                    "Kadroda Mutlaka Olsun (Sabitle)",
                    options=list(p_choices.keys()),
                    max_selections=5,
                )
                exc_sel = st.multiselect(
                    "Aday Havuzundan Çıkar",
                    options=list(p_choices.keys()),
                    max_selections=10,
                )
                include_ids = [p_choices[k] for k in inc_sel if k in p_choices]
                exclude_ids = [
                    p_choices[k] for k in exc_sel if k in p_choices and p_choices[k] not in include_ids
                ]

            solver_choice = st.selectbox(
                "Matematiksel Çözücü Motoru",
                options=["both_verify", "pulp", "ortools"],
                format_func=lambda s: {
                    "both_verify": "İkili Doğrulama (PuLP CBC + OR-Tools)",
                    "pulp": "PuLP (COIN-OR CBC)",
                    "ortools": "Google OR-Tools (CBC)",
                }[s],
            )
            include_greedy = st.checkbox('Klasik "Tek Tek En Ucuzu Seç" Yöntemiyle Kıyasla', value=True)

        st.markdown('<div style="height:0.35rem;"></div>', unsafe_allow_html=True)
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
        page_title="DEÜ Futbol Ekonomisi | Sürdürülebilir Kadro ve Değerleme Platformu",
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

    # Warm Editorial Publication Masthead (zero raw Python model strings!)
    champ_r2 = (
        float(bench_json.get("run_metadata", {}).get("champion_test_r2_log", 0.0))
        if bench_json
        else 0.0
    )
    n_900 = len(scored_900) if scored_900 is not None else 0
    n_500 = len(scored_500) if scored_500 is not None else 0
    active_n = n_900 if cohort == "900min" else (n_500 or n_900)
    universe_txt = f"6 Lig · {active_n:,} Oyuncu".replace(",", ".") if active_n else "6 Lig"

    masthead_html = (
        '<div class="masthead">'
        "<div>"
        '<div class="masthead-kicker">Dokuz Eylül Üniversitesi · Futbol Ekonomisi Araştırma Grubu · TÜBİTAK 2209-A</div>'
        '<div class="masthead-title">Futbol Ekonomisinde Sürdürülebilir Kadro ve Değerleme Platformu</div>'
        "</div>"
        '<div class="masthead-meta">'
        '<span class="dot dot-pos"></span>'
        f'<span>{html.escape(universe_txt)}</span>'
        '<span class="masthead-sep">·</span>'
        "<span>2024–25 Sezonu</span>"
        '<span class="masthead-sep">·</span>'
        f'<span class="mono-num">Model Doğruluğu R² {champ_r2:.4f}</span>'
        "</div>"
        "</div>"
    )
    st.markdown(masthead_html, unsafe_allow_html=True)

    # Mobile-only active parameter bar (hidden on desktop, displayed at <=768px)
    mobile_bar_html = (
        '<div class="mobile-filter-bar">'
        f'<span class="mobile-filter-val">{html.escape(_mobile_scenario_summary(req))}</span>'
        '<span class="mobile-filter-hint">Ayarları değiştirmek için sol üstteki » menüsünü açın</span>'
        "</div>"
    )
    st.markdown(mobile_bar_html, unsafe_allow_html=True)

    active_scored = scored_900 if cohort == "900min" else (scored_500 if scored_500 is not None else scored_900)
    active_shap = shap_900 if cohort == "900min" else (shap_500 if shap_500 is not None else shap_900)

    if active_scored is None:
        st.warning(
            "Değerleme modeli oyuncu puanlama çıktısı henüz diskte bulunamadı. "
            "Veri dosyaları hazırlandığında tüm analiz sekmeleri otomatik olarak açılacaktır."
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
        with st.spinner("Bütçe ve taktik kısıtlarına göre en verimli kadro hesaplanıyor..."):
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
