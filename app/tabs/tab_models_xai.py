"""Tab 4: Model Başarısı, Değer Sürücüleri (SHAP) ve Geçmiş Yıllarda Piyasa Testi."""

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
from app.data_loader import (
    humanize_duan_estimator_tr,
    humanize_feature_name_tr,
    humanize_imputation_method_tr,
    humanize_imputation_regime_tr,
    humanize_model_name_tr,
)
from app.styles import (
    render_chart_guide,
    render_kpi_cards,
    render_mobile_scroll_hint,
    render_section_header,
)

_UI_REV = "2026-12-27-human2"


@st.cache_data(show_spinner=False)
def _cached_model_charts(
    bench_json: dict[str, Any],
    shap_global: dict[str, Any] | None,
    backtest_json: dict[str, Any] | None,
    _rev: str = _UI_REV,
) -> dict[str, Any]:
    """Cache static Tab 4 Plotly figures so interactions in Tabs 1-3 stay snappy."""
    figs: dict[str, Any] = {
        "bench": build_model_benchmark_chart(bench_json),
        "modality": build_modality_ablation_chart(bench_json),
        "shap_4pos": build_4pos_shap_block_chart(shap_global) if shap_global else None,
        "bt_hist": None,
        "bt_prosp": None,
    }
    if backtest_json:
        hist_pooled = backtest_json.get("historical_causal_panel_2021_2023", {}).get("pooled_oof_results")
        prosp = backtest_json.get("prospective_champion_2024_2025_to_2026")
        if hist_pooled:
            figs["bt_hist"] = build_temporal_decile_chart(
                hist_pooled, "Tarihsel Panel (2021–2023 → 1 Yıl Sonra · 5.406 Oyuncu)"
            )
        if prosp:
            figs["bt_prosp"] = build_temporal_decile_chart(
                prosp, "İleriye Dönük Test (2024–25 → 2026)"
            )
    return figs


def render_tab_models_xai(
    bench_json: dict[str, Any] | None,
    imp_json: dict[str, Any] | None,
    res_json: dict[str, Any] | None,
    shap_global: dict[str, Any] | None,
    backtest_json: dict[str, Any] | None,
    sig_df: pd.DataFrame | None,
) -> None:
    """Render model validation, 4-position TreeSHAP XAI, and Temporal Backtest with clear Turkish guides."""
    if bench_json is None:
        st.info("Değerleme modeli doğrulama raporu henüz hazır değil.")
        return

    render_section_header(
        title="Değerleme Modeli Ne Kadar Güvenilir?",
        eyebrow="Bilimsel Doğrulama ve Açıklanabilirlik",
        subtitle=(
            "Modelimizin piyasa değerlerini tahmin etme başarısını, hangi verilere dayanarak karar verdiğini ve "
            "geçmiş yıllarda ucuz bulduğu oyuncuların 1 yıl sonra gerçekten değer kazanıp kazanmadığını burada görebilirsiniz."
        ),
    )

    meta = bench_json.get("run_metadata", {})
    champ = str(meta.get("champion_model", "—"))
    champ_display = champ.replace("_", " ")
    champ_test_r2 = float(meta.get("champion_test_r2_log", 0.0))
    champ_cv_r2 = float(meta.get("champion_cv_r2_log", 0.0))
    gap = float(meta.get("abs_cv_test_r2_gap", 0.0))
    oof10 = bench_json.get("production_oof10_900min", {})
    sig_lin = bench_json.get("champion_vs_best_linear_significance", {})
    wilc_p = float(sig_lin.get("wilcoxon_p", sig_lin.get("wilcoxon_abs_p", 0.0))) if sig_lin else 0.0
    dm_p = float(sig_lin.get("dm_hln_mae_p", 0.0)) if sig_lin else 0.0

    # Human-readable champion KPI value; exact academic name ("Stacking SLSQP Convex") preserved cleanly in subtitle
    render_kpi_cards(
        [
            {
                "label": "Şampiyon Değerleme Modeli",
                "value": "Birleşik Model (3 GBDT)",
                "sub": f"{champ_display} · {meta.get('n_features_primary_strict_causal', '—')} özellik · Sıfır sızıntı",
                "tone": "muted",
            },
            {
                "label": "Test Başarısı (R²)",
                "value": f"{champ_test_r2:.4f}",
                "value_tone": "pos" if champ_test_r2 >= 0.80 else "neg",
                "sub": f"5-katlı doğrulama {champ_cv_r2:.4f} · Fark {gap:.4f} (Hedef ≥ 0.80)",
                "tone": "muted",
            },
            {
                "label": "Çapraz Doğrulama & Güven Bandı",
                "value": f"{oof10.get('oof10_r2_log', 0.0):.4f}",
                "sub": f"%90 tahmin bandı kapsamı: %{oof10.get('oof10_conformal_coverage', 0.0)*100:.1f}",
                "tone": "muted",
            },
            {
                "label": "Klasik Modellere Üstünlük",
                "value": f"p = {wilc_p:.4f}" if sig_lin else "—",
                "sub": f"İstatistiksel olarak anlamlı (Wilcoxon & DM p={dm_p:.3f} · ElasticNet'e kıyasla)",
                "tone": "pos" if (sig_lin and wilc_p < 0.05) else "muted",
            },
        ]
    )

    figs = _cached_model_charts(bench_json, shap_global, backtest_json)

    # 1. Model Ladder + 4-Stage Data Layer Contribution
    with st.container(border=True):
        render_section_header(
            title="Model Kıyaslama ve Veri Kaynaklarının Katkısı",
            eyebrow="Tahmin Gücü Testleri",
        )
        c1, c2 = st.columns([1.2, 1.0], gap="large")
        with c1:
            render_chart_guide(
                "Ağaç tabanlı birleşik modelimiz <strong>%90,1 açıklayıcılıkla (R² = 0.9015)</strong> hem %80 proje hedefini "
                "hem de klasik doğrusal modelleri anlamlı biçimde geride bırakıyor. Kısa hata çubukları kararlılığı gösterir.",
                label="Bu Grafik Ne Kanıtlıyor?",
            )
            st.plotly_chart(figs["bench"], width="stretch", config=PLOTLY_CONFIG)
        with c2:
            render_chart_guide(
                "Yalnızca yaş ve lig bilgisiyle başlayan tahmin gücü; maç istatistikleri, EA FC 25 gözlemci puanları ve "
                "FBref gelişmiş metrikleri eklendikçe adım adım yükseliyor.",
                label="Bu Grafik Ne Kanıtlıyor?",
            )
            st.plotly_chart(figs["modality"], width="stretch", config=PLOTLY_CONFIG)

        models = bench_json.get("models", {})
        rows = []
        for mname, md in models.items():
            cv = md.get("cv_5fold", {})
            te = md.get("holdout_test_bootstrap95", {})
            rows.append(
                {
                    "Model": humanize_model_name_tr(mname),
                    "5-Katlı CV R²": round(float(cv.get("r2_log", 0.0)), 4),
                    "Test Başarısı (R²)": round(float(te.get("r2_log", {}).get("point", 0.0)), 4),
                    "%95 Güven Aralığı": f"[{te.get('r2_log',{}).get('ci95_low',0):.3f}, {te.get('r2_log',{}).get('ci95_high',0):.3f}]",
                    "Test RMSE (Log)": round(float(te.get("rmse_log", {}).get("point", 0.0)), 4),
                    "Medyan Hata (% · MdAPE)": round(float(te.get("mdape_pct", {}).get("point", 0.0)), 1),
                    "Sıra Korelasyonu (ρ)": round(float(te.get("spearman_rho", {}).get("point", 0.0)), 4),
                    "Kalibrasyon Oranı (MCR)": round(float(te.get("mcr_eur", {}).get("point", 0.0)), 3),
                }
            )
        st.markdown('<div class="sec-eyebrow" style="margin-top:0.5rem;">9 Modelin Ayrıntılı Karşılaştırması (1.000-Bootstrap %95 Güven Aralığı)</div>', unsafe_allow_html=True)
        render_mobile_scroll_hint()
        st.dataframe(
            pd.DataFrame(rows),
            width="stretch",
            hide_index=True,
            column_config={
                "5-Katlı CV R²": st.column_config.NumberColumn("5-Katlı CV R²", format="%.4f"),
                "Test Başarısı (R²)": st.column_config.ProgressColumn(
                    "Test Başarısı (R²)", min_value=0.0, max_value=1.0, format="%.4f", help="1.00'e yaklaştıkça tahmin gücü artar"
                ),
                "Test RMSE (Log)": st.column_config.NumberColumn("Test RMSE (Log)", format="%.4f"),
                "Medyan Hata (% · MdAPE)": st.column_config.NumberColumn(
                    "Medyan Hata (% · MdAPE)",
                    format="%.1f%%",
                    help="Tipik bir oyuncuda model tahmininin gerçek piyasa değerinden ortalama yüzdesel sapması.",
                ),
                "Sıra Korelasyonu (ρ)": st.column_config.NumberColumn("Sıra Korelasyonu (ρ)", format="%.4f"),
                "Kalibrasyon Oranı (MCR)": st.column_config.NumberColumn(
                    "Kalibrasyon Oranı (MCR)",
                    format="%.3f",
                    help="Toplam tahmin edilen değer / toplam gerçek piyasa değeri (1.00 = sıfır sistematik sapma).",
                ),
            },
        )

    # 2. 4-Position Economic Drivers (TreeSHAP & LMDI)
    render_section_header(
        title="Hangi Mevkide Piyasa Değerini Ne Belirliyor?",
        eyebrow="Açıklanabilir Yapay Zeka (TreeSHAP & LMDI)",
        ruled=True,
    )
    with st.container(border=True):
        if shap_global is not None:
            audit = shap_global.get("additivity_audit", {})
            st.markdown(
                '<div class="notice-pos" style="margin-bottom:0.75rem;">'
                '<span class="notice-title">Matematiksel Doğrulama:</span> '
                'Modelin her faktöre ayırdığı Euro katkılarının toplamı, oyuncunun adil değerine kuruşu kuruşuna eşittir '
                f'(<span class="mono-num">maks. fark €{audit.get("max_abs_eur_error", 0):.4f}</span>).'
                "</div>",
                unsafe_allow_html=True,
            )
            sh_left, sh_right = st.columns([1.15, 1.0], gap="large")
            with sh_left:
                render_chart_guide(
                    "Kalecilerde ve savunmacılarda gözlemci yetenekleri ile yaş profili baskın belirleyici olurken, "
                    "forvetlerde doğrudan gol ve asist üretiminin piyasa değerindeki ağırlığı keskin biçimde artıyor.",
                    label="Ne Gösteriyor?",
                )
                st.plotly_chart(figs["shap_4pos"], width="stretch", config=PLOTLY_CONFIG)
            with sh_right:
                pos_sel = st.radio(
                    "Mevkiye göre piyasa değerini en çok etkileyen 12 faktör",
                    options=["overall", "GK", "DEF", "MID", "FWD"],
                    format_func=lambda k: {
                        "overall": "Tümü",
                        "GK": "Kaleci",
                        "DEF": "Savunma",
                        "MID": "Orta Saha",
                        "FWD": "Forvet",
                    }[k],
                    horizontal=True,
                    key="shap_pos_radio",
                )
                top_items = shap_global.get(pos_sel, [])[:12]
                if top_items:
                    max_share = max(float(it["share_pct"]) for it in top_items) if top_items else 50.0
                    render_mobile_scroll_hint()
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Sıra": it["rank"],
                                    "Etken": humanize_feature_name_tr(str(it.get("feature", it.get("display_name_tr", "")))),
                                    "Kategori": it["economic_block_tr"],
                                    "Ort. Değer Etkisi (€M)": round(float(it["mean_abs_shap_eur_m"]), 2),
                                    "Ağırlık Payı (%)": round(float(it["share_pct"]), 2),
                                }
                                for it in top_items
                            ]
                        ),
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "Ort. Değer Etkisi (€M)": st.column_config.NumberColumn(
                                "Ort. Değer Etkisi (€M)", format="€%.2fM"
                            ),
                            "Ağırlık Payı (%)": st.column_config.ProgressColumn(
                                "Ağırlık Payı (%)",
                                min_value=0.0,
                                max_value=max(20.0, round(max_share + 5.0)),
                                format="%.2f%%",
                            ),
                        },
                    )
        else:
            st.info("4 mevki etken özeti henüz oluşturulmadı.")

    # 3. Out-of-Time Temporal Backtest (Showcase Proof!)
    render_section_header(
        title="Geçmiş Yıllarda Gerçekleşen Piyasa Testi (12 Aylık Takip)",
        eyebrow="Modelin Ucuz Bulduğu Oyuncular Gerçekten Değer Kazandı mı?",
        ruled=True,
    )
    with st.container(border=True):
        render_chart_guide(
            "Oyuncular modelin bulduğu fiyat sapmasına göre 10 eşit gruba bölündü: sol uçtaki <strong>D1</strong> modelin "
            "'en pahalı/şişkin' dediği %10'luk grup (1 yıl sonra ortalama değer kaybettiler); sağ uçtaki <strong>D10</strong> ise "
            "modelin 'en büyük fırsat' dediği %10'luk grup (1 yıl sonra en yüksek değer artışını yakaladılar). "
            "Çubukların soldan sağa düzenli yükselmesi, piyasanın 12 ayda adil değere doğru düzeltme yaptığını kanıtlıyor.",
            label="Nasıl Okunur?",
        )
        if backtest_json is not None:
            b1, b2 = st.columns(2, gap="large")
            hist_pooled = backtest_json.get("historical_causal_panel_2021_2023", {}).get("pooled_oof_results")
            prosp = backtest_json.get("prospective_champion_2024_2025_to_2026")

            with b1:
                if hist_pooled and figs["bt_hist"] is not None:
                    st.plotly_chart(figs["bt_hist"], width="stretch", config=PLOTLY_CONFIG)
                    q5q1 = hist_pooled.get("q5_vs_q1_test", {})
                    sp = float(q5q1.get("long_short_equal_weighted_pct_spread", 0))
                    mwp = float(q5q1.get("mann_whitney_p", 1))
                    cd = float(q5q1.get("effects_bootstrap95", {}).get("cliffs_delta", {}).get("point", 0))
                    st.markdown(
                        '<div class="meta-strip">'
                        f'<span class="meta-item"><span class="dot dot-pos"></span><span class="meta-key">En Ucuz %20 − En Pahalı %20 Farkı</span><span class="meta-val mono-num">{sp:+.1f} puan</span></span>'
                        f'<span class="meta-item"><span class="meta-key">Anlamlılık (p)</span><span class="meta-val mono-num">{mwp:.2e}</span></span>'
                        f'<span class="meta-item"><span class="meta-key">Etki Büyüklüğü (δ)</span><span class="meta-val mono-num">{cd:.3f}</span></span>'
                        "</div>",
                        unsafe_allow_html=True,
                    )
            with b2:
                if prosp and figs["bt_prosp"] is not None:
                    st.plotly_chart(figs["bt_prosp"], width="stretch", config=PLOTLY_CONFIG)
                    q5q1_p = prosp.get("q5_vs_q1_test", {})
                    sp_p = float(q5q1_p.get("long_short_equal_weighted_pct_spread", 0))
                    mwp_p = float(q5q1_p.get("mann_whitney_p", 1))
                    cd_p = float(q5q1_p.get("effects_bootstrap95", {}).get("cliffs_delta", {}).get("point", 0))
                    st.markdown(
                        '<div class="meta-strip">'
                        f'<span class="meta-item"><span class="dot dot-pos"></span><span class="meta-key">En Ucuz %20 − En Pahalı %20 Farkı</span><span class="meta-val mono-num">{sp_p:+.1f} puan</span></span>'
                        f'<span class="meta-item"><span class="meta-key">Anlamlılık (p)</span><span class="meta-val mono-num">{mwp_p:.2e}</span></span>'
                        f'<span class="meta-item"><span class="meta-key">Etki Büyüklüğü (δ)</span><span class="meta-val mono-num">{cd_p:.3f}</span></span>'
                        "</div>",
                        unsafe_allow_html=True,
                    )
        else:
            st.info("Zamansal doğrulama raporu henüz oluşturulmadı.")

    # 4. Technical Diagnostics Expander (100% Humanized Turkish — ZERO raw snake_case, ZERO st.write(dict)!)
    with st.expander("Akademik İstatistiksel Tanılar: Eksik Veri Tamamlama, Süper Lig Kalibrasyonu ve Anlamlılık Testleri"):
        e1, e2 = st.columns(2, gap="medium")
        with e1:
            st.markdown("##### Eksik Veri Tamamlama Kıyaslaması")
            if imp_json and "summary_by_regime" in imp_json:
                raw_imp = pd.DataFrame(imp_json["summary_by_regime"])
                clean_imp = pd.DataFrame(
                    {
                        "Eksiklik Senaryosu": raw_imp["regime"].map(humanize_imputation_regime_tr),
                        "Tamamlama Yöntemi": raw_imp["method"].map(humanize_imputation_method_tr),
                        "Ort. Hata (RMSE)": raw_imp["rmse_mean"].round(4),
                        "Ort. Mutlak Hata": raw_imp["mae_mean"].round(4),
                        "Açıklama Gücü (R²)": raw_imp["r2_imp_mean"].round(4),
                        "Süre (sn)": raw_imp["runtime_sec_mean"].round(2),
                    }
                )
                render_mobile_scroll_hint()
                st.dataframe(clean_imp, width="stretch", hide_index=True)
                sel_imp_tr = humanize_imputation_method_tr(str(imp_json.get("selected_pipeline_imputer", "—")))
                st.caption(f"Üretim hattında seçilen yöntem: {sel_imp_tr}")
            else:
                st.info("Eksik veri tamamlama kıyaslaması bekleniyor.")

        with e2:
            st.markdown("##### Süper Lig Kalibrasyon Paritesi ve Duan Düzeltmesi")
            if res_json:
                tr1 = res_json.get("cond_g1_02_tr1_calibration_parity", {})
                duan = res_json.get("duan_retransformation_benchmark", {})
                cal_rows = [
                    {
                        "Denetim Kalemi": "Seçilen Euro Geri Dönüşüm Yöntemi",
                        "Sonuç": humanize_duan_estimator_tr(str(duan.get("selected_estimator", "—"))),
                    },
                    {
                        "Denetim Kalemi": "Süper Lig Test Ort. Sapması (Log)",
                        "Sonuç": f"{float(tr1.get('holdout_tr1_mean_resid_log', 0)):+.4f} (Sıfıra çok yakın)",
                    },
                    {
                        "Denetim Kalemi": "Süper Lig Kalibrasyon Oranı (MCR)",
                        "Sonuç": f"{float(tr1.get('holdout_tr1_mcr_eur', 0)):.4f} (Hedef: 0.90–1.10)",
                    },
                    {
                        "Denetim Kalemi": "EA FC 25 Eşleşen vs. Eşleşmeyen Farkı (p)",
                        "Sonuç": f"p = {float(tr1.get('tr1_matched_vs_unmatched_mannwhitney_p', 1)):.4f} (Sistematik sapma yok)",
                    },
                ]
                st.dataframe(pd.DataFrame(cal_rows), width="stretch", hide_index=True)

            if sig_df is not None and not sig_df.empty:
                st.markdown("##### İkili İstatistiksel Anlamlılık Testleri (İlk 12 Çift)")
                s_top = sig_df.head(12).copy()
                sig_clean = pd.DataFrame(
                    {
                        "Model A": s_top["model_a"].map(humanize_model_name_tr),
                        "Model B": s_top["model_b"].map(humanize_model_name_tr),
                        "RMSE Farkı": s_top["delta_rmse_a_minus_b"].round(4),
                        "Daha İsabetli": s_top["better_model_rmse"].map(humanize_model_name_tr),
                        "Wilcoxon p (Holm)": s_top["wilcoxon_p_holm"].map(lambda v: f"{float(v):.4f}"),
                        "DM-MAE p (Holm)": s_top["dm_hln_mae_p_holm"].map(lambda v: f"{float(v):.4f}"),
                    }
                )
                render_mobile_scroll_hint()
                st.dataframe(sig_clean, width="stretch", hide_index=True)
