"""Tab 4: Model Kıyaslama, 4-Mevki SHAP XAI ve Zamansal Geriye Dönük Doğrulama."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from app.charts import (
    PLOTLY_CONFIG,
    build_4pos_shap_block_chart,
    build_modality_ablation_chart,
    build_model_benchmark_chart,
    build_temporal_decile_chart,
)
from app.styles import render_kpi_cards, render_section_header

_UI_REV = "2026-12-27-pro1"


def render_tab_models_xai(
    bench_json: dict[str, Any] | None,
    imp_json: dict[str, Any] | None,
    res_json: dict[str, Any] | None,
    shap_global: dict[str, Any] | None,
    backtest_json: dict[str, Any] | None,
    sig_df: pd.DataFrame | None,
) -> None:
    """Render Stage 2 model validation, 4-position TreeSHAP XAI, and Temporal Backtest."""
    if bench_json is None:
        st.info("Stage 2 model kıyaslama artefaktı (`reports/tables/model_benchmarks.json`) henüz hazır değil.")
        return

    meta = bench_json.get("run_metadata", {})
    champ = str(meta.get("champion_model", "—"))
    champ_test_r2 = float(meta.get("champion_test_r2_log", 0.0))
    champ_cv_r2 = float(meta.get("champion_cv_r2_log", 0.0))
    gap = float(meta.get("abs_cv_test_r2_gap", 0.0))
    oof10 = bench_json.get("production_oof10_900min", {})
    sig_lin = bench_json.get("champion_vs_best_linear_significance", {})

    render_kpi_cards(
        [
            {
                "label": "Şampiyon Model",
                "value": champ.replace("_", " "),
                "sub": f"{meta.get('n_features_primary_strict_causal', '—')} öznitelik · Sıfır sızıntı",
                "tone": "muted",
            },
            {
                "label": "Holdout Test R²",
                "value": f"{champ_test_r2:.4f}",
                "value_tone": "pos" if champ_test_r2 >= 0.80 else "neg",
                "sub": f"5-Fold CV {champ_cv_r2:.4f} · Fark {gap:.4f} (Hedef ≥ 0.80)",
                "tone": "muted",
            },
            {
                "label": "10-Katlı OOF & Conformal",
                "value": f"{oof10.get('oof10_r2_log', 0.0):.4f}",
                "sub": f"%90 Conformal kapsam: {oof10.get('oof10_conformal_coverage', 0.0)*100:.1f}%",
                "tone": "muted",
            },
            {
                "label": "Doğrusal Referansa Üstünlük",
                "value": f"p = {sig_lin.get('wilcoxon_p', sig_lin.get('wilcoxon_abs_p', 0.0)):.2e}" if sig_lin else "—",
                "sub": f"Wilcoxon & DM-MAE (p={sig_lin.get('dm_hln_mae_p', 0.0):.3f}) vs. {meta.get('best_linear_baseline', 'ElasticNet')}",
                "tone": "muted",
            },
        ]
    )

    # 1. Model Ladder + 4-Stage Modality Ablation
    with st.container(border=True):
        render_section_header(
            title="Model Kıyaslama ve 4 Aşamalı Veri Katmanı Ablasyonu",
            eyebrow="AŞAMA 2 · DOĞRULAMA",
        )
        c1, c2 = st.columns([1.2, 1.0], gap="large")
        with c1:
            st.plotly_chart(build_model_benchmark_chart(bench_json), width="stretch", config=PLOTLY_CONFIG)
        with c2:
            st.plotly_chart(build_modality_ablation_chart(bench_json), width="stretch", config=PLOTLY_CONFIG)

        models = bench_json.get("models", {})
        rows = []
        for mname, md in models.items():
            cv = md.get("cv_5fold", {})
            te = md.get("holdout_test_bootstrap95", {})
            rows.append(
                {
                    "Model": mname,
                    "5-Fold CV R²": round(float(cv.get("r2_log", 0.0)), 4),
                    "Test R² (Log)": round(float(te.get("r2_log", {}).get("point", 0.0)), 4),
                    "Test R² %95 GA": f"[{te.get('r2_log',{}).get('ci95_low',0):.3f}, {te.get('r2_log',{}).get('ci95_high',0):.3f}]",
                    "Test RMSE (Log)": round(float(te.get("rmse_log", {}).get("point", 0.0)), 4),
                    "Test MAE (Log)": round(float(te.get("mae_log", {}).get("point", 0.0)), 4),
                    "Euro MdAPE (%)": round(float(te.get("mdape_pct", {}).get("point", 0.0)), 1),
                    "Spearman ρ": round(float(te.get("spearman_rho", {}).get("point", 0.0)), 4),
                    "Euro MCR": round(float(te.get("mcr_eur", {}).get("point", 0.0)), 3),
                }
            )
        st.markdown('<div class="sec-eyebrow" style="margin-top:0.4rem;">HOLDOUT TEST VE 1.000-BOOTSTRAP %95 GÜVEN ARALIĞI TABLOSU</div>', unsafe_allow_html=True)
        st.dataframe(
            pd.DataFrame(rows),
            width="stretch",
            hide_index=True,
            column_config={
                "5-Fold CV R²": st.column_config.NumberColumn("5-Fold CV R²", format="%.4f"),
                "Test R² (Log)": st.column_config.ProgressColumn(
                    "Test R² (Log)", min_value=0.0, max_value=1.0, format="%.4f"
                ),
                "Test RMSE (Log)": st.column_config.NumberColumn("Test RMSE (Log)", format="%.4f"),
                "Test MAE (Log)": st.column_config.NumberColumn("Test MAE (Log)", format="%.4f"),
                "Euro MdAPE (%)": st.column_config.NumberColumn("Euro MdAPE (%)", format="%.1f%%"),
                "Spearman ρ": st.column_config.NumberColumn("Spearman ρ", format="%.4f"),
                "Euro MCR": st.column_config.NumberColumn("Euro MCR", format="%.3f"),
            },
        )

    # 2. 4-Position TreeSHAP XAI
    with st.container(border=True):
        render_section_header(
            title="4 Ana Mevki Bazında Açıklanabilir Yapay Zeka (TreeSHAP & LMDI)",
            eyebrow="EKONOMİK DEĞER SÜRÜCÜLERİ",
        )
        if shap_global is not None:
            audit = shap_global.get("additivity_audit", {})
            st.markdown(
                '<div class="meta-strip">'
                f'<span class="meta-item"><span class="dot dot-pos"></span><span class="meta-key">TreeSHAP Maks. Log Hatası</span><span class="meta-val mono-num">{audit.get("max_abs_log_error", 0):.2e}</span></span>'
                f'<span class="meta-item"><span class="meta-key">LMDI Euro Maks. Hata</span><span class="meta-val mono-num">€{audit.get("max_abs_eur_error", 0):.4f}</span></span>'
                '<span class="meta-item"><span class="meta-key">Özellik</span><span class="meta-val">Birebir Kesin Toplamsallık</span></span>'
                "</div>",
                unsafe_allow_html=True,
            )
            sh_left, sh_right = st.columns([1.15, 1.0], gap="large")
            with sh_left:
                st.plotly_chart(build_4pos_shap_block_chart(shap_global), width="stretch", config=PLOTLY_CONFIG)
            with sh_right:
                pos_sel = st.radio(
                    "Mevki bazlı en etkili 12 öznitelik",
                    options=["overall", "GK", "DEF", "MID", "FWD"],
                    format_func=lambda k: {
                        "overall": "Tümü",
                        "GK": "GK",
                        "DEF": "DEF",
                        "MID": "MID",
                        "FWD": "FWD",
                    }[k],
                    horizontal=True,
                    key="shap_pos_radio",
                )
                top_items = shap_global.get(pos_sel, [])[:12]
                if top_items:
                    max_share = max(float(it["share_pct"]) for it in top_items) if top_items else 50.0
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Sıra": it["rank"],
                                    "Öznitelik": it["display_name_tr"],
                                    "Ekonomik Blok": it["economic_block_tr"],
                                    "Ort. |SHAP| (Log)": round(float(it["mean_abs_shap"]), 4),
                                    "Ort. |SHAP| (€M)": round(float(it["mean_abs_shap_eur_m"]), 2),
                                    "Pay (%)": round(float(it["share_pct"]), 2),
                                }
                                for it in top_items
                            ]
                        ),
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "Ort. |SHAP| (Log)": st.column_config.NumberColumn("Ort. |SHAP| (Log)", format="%.4f"),
                            "Ort. |SHAP| (€M)": st.column_config.NumberColumn("Ort. |SHAP| (€M)", format="€%.2fM"),
                            "Pay (%)": st.column_config.ProgressColumn(
                                "Pay (%)", min_value=0.0, max_value=max(20.0, round(max_share + 5.0)), format="%.2f%%"
                            ),
                        },
                    )
        else:
            st.info("4-mevki SHAP özeti henüz oluşturulmadı.")

    # 3. Out-of-Time Temporal Backtest
    with st.container(border=True):
        render_section_header(
            title="Zamansal Geriye Dönük Doğrulama (Out-of-Time Backtest)",
            eyebrow="PİYASA HATA-DÜZELTME VE MONOTONLUK",
        )
        if backtest_json is not None:
            b1, b2 = st.columns(2, gap="large")
            hist_pooled = backtest_json.get("historical_causal_panel_2021_2023", {}).get("pooled_oof_results")
            prosp = backtest_json.get("prospective_champion_2024_2025_to_2026")

            with b1:
                if hist_pooled:
                    st.plotly_chart(
                        build_temporal_decile_chart(
                            hist_pooled,
                            "Tarihsel Panel (2021–2023 → t+1, N=5.406)",
                        ),
                        width="stretch",
                        config=PLOTLY_CONFIG,
                    )
                    q5q1 = hist_pooled.get("q5_vs_q1_test", {})
                    st.markdown(
                        '<div class="meta-strip">'
                        f'<span class="meta-item"><span class="dot dot-pos"></span><span class="meta-key">Q5–Q1 Spread</span><span class="meta-val mono-num">{q5q1.get("long_short_equal_weighted_pct_spread", 0):+.1f}%</span></span>'
                        f'<span class="meta-item"><span class="meta-key">MW p</span><span class="meta-val mono-num">{q5q1.get("mann_whitney_p", 1):.2e}</span></span>'
                        f'<span class="meta-item"><span class="meta-key">Cliff\'s δ</span><span class="meta-val mono-num">{q5q1.get("effects_bootstrap95", {}).get("cliffs_delta", {}).get("point", 0):.3f}</span></span>'
                        "</div>",
                        unsafe_allow_html=True,
                    )
            with b2:
                if prosp:
                    st.plotly_chart(
                        build_temporal_decile_chart(
                            prosp,
                            "İleriye Dönük Doğrulama (2024–25 → 2026)",
                        ),
                        width="stretch",
                        config=PLOTLY_CONFIG,
                    )
                    q5q1_p = prosp.get("q5_vs_q1_test", {})
                    st.markdown(
                        '<div class="meta-strip">'
                        f'<span class="meta-item"><span class="dot dot-pos"></span><span class="meta-key">Q5–Q1 Spread</span><span class="meta-val mono-num">{q5q1_p.get("long_short_equal_weighted_pct_spread", 0):+.1f}%</span></span>'
                        f'<span class="meta-item"><span class="meta-key">MW p</span><span class="meta-val mono-num">{q5q1_p.get("mann_whitney_p", 1):.2e}</span></span>'
                        f'<span class="meta-item"><span class="meta-key">Cliff\'s δ</span><span class="meta-val mono-num">{q5q1_p.get("effects_bootstrap95", {}).get("cliffs_delta", {}).get("point", 0):.3f}</span></span>'
                        "</div>",
                        unsafe_allow_html=True,
                    )
        else:
            st.info("Zamansal backtest raporu henüz oluşturulmadı.")

    # 4. Imputation Benchmark, Duan Smearing & TR1 Calibration Audit
    with st.expander("İstatistiksel Tanılar: İmputasyon, Duan Smearing, TR1 Kalibrasyonu ve Anlamlılık Testleri"):
        e1, e2 = st.columns(2, gap="medium")
        with e1:
            st.markdown("##### Eksik Veri İmputasyon Kıyaslaması (`KNNImputer` vs. `IterativeImputer`)")
            if imp_json and "summary_by_regime" in imp_json:
                imp_df = pd.DataFrame(imp_json["summary_by_regime"])
                st.dataframe(
                    imp_df[["regime", "method", "rmse_mean", "mae_mean", "r2_imp_mean", "runtime_sec_mean"]].round(4),
                    width="stretch",
                    hide_index=True,
                )
                st.caption(f"Seçilen İmputatör: {imp_json.get('selected_pipeline_imputer', '—')}")
            else:
                st.info("İmputasyon kıyaslaması bekleniyor.")

        with e2:
            st.markdown("##### Süper Lig (`TR1`) Kalibrasyon Paritesi ve Duan Smearing")
            if res_json:
                tr1 = res_json.get("cond_g1_02_tr1_calibration_parity", {})
                duan = res_json.get("duan_retransformation_benchmark", {})
                st.write(
                    {
                        "Seçilen Geri Dönüşüm": duan.get("selected_estimator"),
                        "TR1 Holdout Ort. Artık (Log)": round(float(tr1.get("holdout_tr1_mean_resid_log", 0)), 4),
                        "TR1 Holdout Euro MCR": round(float(tr1.get("holdout_tr1_mcr_eur", 0)), 4),
                        "TR1 FC25 Eşleşen vs Eşleşmeyen MW p": round(
                            float(tr1.get("tr1_matched_vs_unmatched_mannwhitney_p", 1)), 4
                        ),
                    }
                )
            if sig_df is not None and not sig_df.empty:
                st.markdown("##### İkili İstatistiksel Anlamlılık (Wilcoxon ve HLN Diebold-Mariano)")
                st.dataframe(sig_df.head(12), width="stretch", hide_index=True)
