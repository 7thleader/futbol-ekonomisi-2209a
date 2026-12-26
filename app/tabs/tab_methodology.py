"""Tab 6: Matematiksel Model, Mimari Akış, Sızıntı Kalkanı, Veri Provenansı ve Proje Künyesi."""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.styles import render_section_header

_UI_REV = "2026-12-27-pro1"


def render_tab_methodology(
    dataset_summary: dict[str, Any] | None,
    er_telemetry: dict[str, Any] | None,
) -> None:
    """Render 4-stage pipeline architecture, exact LaTeX formulations, leakage firewall, and credits."""
    render_section_header(
        title="Matematiksel Çerçeve: Önce Tahmin Et, Sonra Optimize Et",
        eyebrow="MİMARİ · EKONOMETRİK VE KOMBİNATORYEL FORMÜLASYON",
    )

    # 1. Hairline 4-Stage Pipeline Strip (4-col desktop, 2x2 tablet, 1-col small mobile)
    pipeline_html = (
        '<div class="pipeline-grid">'
        '<div class="pipeline-step">'
        '<div class="pipeline-num">01 · VERİ MÜHENDİSLİĞİ</div>'
        '<div class="pipeline-title">Çok Kaynaklı Veri Füzyonu</div>'
        '<div class="pipeline-desc">Transfermarkt (6 Lig · Big-5 + TR1), EA Sports FC 25 (16.161 oyuncu) ve FBref (267 metrik) RapidFuzz ≥%90 eşleştirme ve 2025-06-30 zaman kilidiyle birleştirilir.</div>'
        "</div>"
        '<div class="pipeline-step">'
        '<div class="pipeline-num">02 · DEĞERLEME VE XAI</div>'
        '<div class="pipeline-title">Sıfır Sızıntılı ML &amp; TreeSHAP</div>'
        '<div class="pipeline-desc">10-katlı OOF Stacking GBDT (CatBoost, XGBoost, LightGBM), Duan Smearing düzeltmesi, %90 Conformal güven aralığı ve birebir toplamsal LMDI Euro-SHAP üretir.</div>'
        "</div>"
        '<div class="pipeline-step">'
        '<div class="pipeline-num pipeline-num-active">03 · KOMBİNATORYEL ÇÖZÜM</div>'
        '<div class="pipeline-title">0-1 ILP Kadro Optimizasyonu</div>'
        '<div class="pipeline-desc">Hoffman–Kruskal tam tekmodüler alt-mevki ataması, TFF 12+2 U23 kontenjanı ve iki aşamalı elastik slack mekanizması PuLP CBC ve OR-Tools ile doğrulanır.</div>'
        "</div>"
        '<div class="pipeline-step">'
        '<div class="pipeline-num">04 · KARAR DESTEK</div>'
        '<div class="pipeline-title">Analitik Arayüz</div>'
        '<div class="pipeline-desc">Etkileşimli taktik saha, kadro kurucu ve eşit bütçe ILP kıyaslaması, vaka denetimleri ve canlı Pareto / TFF politika simülasyonları sunar.</div>'
        "</div>"
        "</div>"
    )
    st.markdown(pipeline_html, unsafe_allow_html=True)

    # 2. Exact LaTeX Formulations
    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        with st.container(border=True):
            render_section_header(
                title="1. Değerleme Modeli, Duan Smearing ve LMDI Euro-SHAP",
                eyebrow="AŞAMA 2 · EKONOMETRİK DÖNÜŞÜM",
            )
            st.markdown(
                "Sağa çarpık piyasa değerlerini stabilize etmek için doğal logaritmik dönüşüm uygulanır "
                "(Müller vd., 2017):"
            )
            st.latex(r"Y_i = \ln(V_i), \qquad \text{Fark}_i = \hat{Y}_i^{\text{OOF}} - Y_i")
            st.markdown(
                "Log-ölçekten Euro ölçeğine geri dönüşümde Jensen Eşitsizliği kaynaklı aşağı yönlü yanlılığı "
                "gidermek için parametrik olmayan **Duan (1983) Smearing** düzeltmesi uygulanır:"
            )
            st.latex(
                r"\hat{\phi}_{\text{Duan}} = \frac{1}{n_{\text{tr}}}\sum_{j \in \mathcal{D}_{\text{tr}}} \exp(e_j), "
                r"\qquad \hat{V}_i = \hat{\phi}_{\text{Duan}} \cdot \exp(\hat{Y}_i^{\text{OOF}}), "
                r"\qquad \Delta V_i = \hat{V}_i - V_i"
            )
            st.markdown(
                r"Yerel TreeSHAP log-katkıları ($\phi_{i,j}$), **Logaritmik Ortalama Divisia İndeksi (LMDI)** "
                "köprüsüyle birebir Euro toplamsallığını koruyarak yorumlanır:"
            )
            st.latex(
                r"\phi_{i,j}^{(\text{EUR})} = \frac{\hat{V}_i - V_{\text{base}}}{\hat{Y}_i^{\text{OOF}} - \phi_{i,0}} \cdot \phi_{i,j}, "
                r"\qquad V_{\text{base}} + \sum_{j=1}^{p} \phi_{i,j}^{(\text{EUR})} \equiv \hat{V}_i"
            )

    with col_b:
        with st.container(border=True):
            render_section_header(
                title="2. 0-1 Tam Sayılı Doğrusal Programlama (TU + Elastik Slack)",
                eyebrow="AŞAMA 3 · OPTİMİZASYON",
            )
            st.markdown("**Mod A (Saf Finansal Anomali):**")
            st.latex(r"\max \; Z_A = \sum_{i=1}^{N} \Delta V_i x_i - \sum_{k} P_k s_k")
            st.markdown("**Mod B (Birleşik Performans ve Fırsat):**")
            st.latex(
                r"\max \; Z_B = \sum_{i=1}^{N} \Big[ w_1 \text{Norm}(\text{Perf}_i) + w_2 \text{Norm}(\text{Fark}_i) \Big] x_i - \sum_{k} P_k s_k"
            )
            st.markdown("**Altı Temel Kısıt ve Doğrusallaştırılmış TFF 2025–26 (12+2 U23) Kuralı:**")
            st.latex(
                r"""
                \begin{aligned}
                \sum_{i} C_i x_i - s_{\text{bütçe}} &\le B_{\max} \quad (C_i = V_i \text{ veya } V_i + W_i) \\
                \sum_{i} x_i &= K \in \{11, 25\} \\
                \sum_{i \in E_b} y_{i,b} &= q_b, \;\; \sum_{b} y_{i,b} = x_i \;\; (y_{i,b} \in [0,1]\text{ — Tam Tekmodüler}) \\
                \sum_{i} (A_i - \bar{A}_{\max}) x_i - s_{\text{yaş}} &\le 0 \\
                \sum_{i} (Q_i - \bar{Q}_{\min}) x_i + s_{\text{perf}} &\ge 0 \\
                \sum_{i} F_i x_i - s_{\text{yabancı}} &\le K_{\text{yabancı}}, \quad
                \sum_{i} F_i (1 - \text{U23}_i) x_i - s_{\text{23+}} \le 12 \\
                x_i &\in \{0, 1\}, \quad s_k \ge 0
                \end{aligned}
                """
            )

    # 3. Leakage Firewall & Credits
    p1, p2 = st.columns(2, gap="large")
    with p1:
        with st.container(border=True):
            render_section_header(
                title="Sıfır Sızıntı Kalkanı ve Veri Provenansı",
                eyebrow="BİLİMSEL BÜTÜNLÜK · VERİ DENETİMİ",
            )
            st.markdown(
                "- **Çok Kaynaklı Açık Veri:** Transfermarkt R2 (7 ilişkisel tablo, Big-5 ve Trendyol Süper Lig), "
                "EA Sports FC 25 / SoFIFA (16.161 oyuncu, 1.816 kaleci dahil), FBref Big-5 2024–25 (267 gelişmiş metrik).\n"
                "- **Zaman Sabitleme (Zero Look-Ahead):** Tüm performans ve piyasa değeri kesitleri tamamlanan **2024–25 sezonu** "
                "sonuna (`2025-06-30`) sabitlenmiştir; `2026-01-01` sonrası değerler yalnızca ileriye dönük doğrulamada kullanılır.\n"
                "- **Sızıntı Kara Listesi:** `highest_market_value_in_eur`, `annual_wage_eur` (UEFA Lig-Bazlı Tahmini Brüt Yıllık Maaş Proksisi), "
                "`club_total_market_value`, `perf_score_0_100` ve tüm gelecek tarihli sütunlar değerleme ML eğitiminden programatik olarak hariç tutulur.\n"
                r"- **İki Aşamalı Elastik Çözüm:** Aşama 1 tüm kısıtları katı ($s_k \equiv 0$) çözer; gevşek değişkenler yalnızca matematiksel "
                "çözümsüzlük durumunda otomatik devreye girer."
            )
            if er_telemetry and "cohort_900min" in er_telemetry:
                c9 = er_telemetry["cohort_900min"]
                fc = c9.get("sofifa_fc25_full", {})
                fb = c9.get("fbref_big5_2024_2025", {})
                st.markdown(
                    '<div class="notice-pos" style="margin-top:0.55rem;margin-bottom:0;">'
                    '<span class="notice-title">RapidFuzz (≥%90) Eşleştirme Kalitesi (900+ dk):</span> '
                    f'EA FC 25 <span class="mono-num">%{fc.get("match_rate_pct", 0):.2f}</span> '
                    f'(Kaleciler <span class="mono-num">%{fc.get("match_rate_by_position",{}).get("GK",{}).get("match_rate_pct",0):.2f}</span>) · '
                    f'FBref Big-5 <span class="mono-num">%{fb.get("match_rate_pct", 0):.2f}</span> · '
                    "100 satırlık rastgele denetimde %0 yanlış eşleşme."
                    "</div>",
                    unsafe_allow_html=True,
                )

    with p2:
        with st.container(border=True):
            render_section_header(
                title="Proje Künyesi — DEÜ Football Economics Labs",
                eyebrow="TÜBİTAK 2209-A ARAŞTIRMA PROJESİ",
            )
            credits_html = (
                '<div style="font-size:0.84rem;line-height:1.58;color:#A1A1AA;">'
                '<p style="margin:0 0 0.42rem 0;"><strong style="color:#F4F4F5;">Program:</strong> TÜBİTAK 2209-A Üniversite Öğrencileri Araştırma Projeleri Destekleme Programı</p>'
                '<p style="margin:0 0 0.42rem 0;"><strong style="color:#F4F4F5;">Kurum:</strong> Dokuz Eylül Üniversitesi (DEÜ)</p>'
                '<p style="margin:0 0 0.42rem 0;"><strong style="color:#F4F4F5;">Araştırma Ekibi:</strong> Kemal Gezgin, Bilal Asıltaş, Özgür Danışman</p>'
                '<p style="margin:0 0 0.55rem 0;"><strong style="color:#F4F4F5;">Teknoloji Yığını:</strong> Python 3.12 · RapidFuzz · CatBoost / XGBoost / LightGBM · Optuna · TreeSHAP (LMDI) · PuLP (COIN-OR CBC) · Google OR-Tools · Streamlit · mplsoccer · Plotly</p>'
                '<p style="margin:0;font-size:0.78rem;color:#71717A;border-top:1px solid #1E2128;padding-top:0.5rem;">'
                "Temel Literatür: Müller vd. (2017, EJOR) · Elmachtoub &amp; Grigas (2022, Management Science) · "
                "Lundberg &amp; Lee (2017, NeurIPS) · Duan (1983, JASA) · Özceylan (2016) · Zhao vd. (2021) · Verhoosel (2024) · Travers (2025)."
                "</p>"
                "</div>"
            )
            st.markdown(credits_html, unsafe_allow_html=True)
            if dataset_summary and "cohort_900min" in dataset_summary:
                c9s = dataset_summary["cohort_900min"]
                league_items = "".join(
                    f'<span class="meta-item"><span class="meta-key">{k}</span><span class="meta-val mono-num">{v}</span></span>'
                    for k, v in c9s.get("counts_by_league", {}).items()
                )
                st.markdown(
                    '<div class="meta-strip" style="margin-top:0.72rem;margin-bottom:0;">'
                    f'<span class="tag-pos mono-num">900+ dk: {c9s.get("n_players", 0):,} oyuncu</span>'
                    f"{league_items}"
                    "</div>",
                    unsafe_allow_html=True,
                )
