"""Tab 5: Matematiksel Model, Sızıntı Kalkanı, Veri Provenansı & Proje Hakkında."""

from __future__ import annotations

from typing import Any

import streamlit as st


def render_tab_methodology(
    dataset_summary: dict[str, Any] | None,
    er_telemetry: dict[str, Any] | None,
) -> None:
    """Render academic methodology, exact LaTeX formulations, leakage firewall & TÜBİTAK 2209-A credits."""
    st.markdown("### 📐 Matematiksel Çerçeve: Önce Tahmin Et, Sonra Optimize Et (Predict-then-Optimize)")

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown("#### 1. Değerleme Modeli, Duan Smearing & LMDI Euro-SHAP")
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
        st.markdown("#### 2. 0-1 Tam Sayılı Doğrusal Programlama (Hoffman–Kruskal TU + Elastik Slack)")
        st.markdown("**Mod A (Canva Slayt 15 — Saf Finansal Anomali):**")
        st.latex(r"\max \; Z_A = \sum_{i=1}^{N} \Delta V_i x_i - \sum_{k} P_k s_k")
        st.markdown("**Mod B (TÜBİTAK Böl. 4 — Birleşik Performans + Fırsat):**")
        st.latex(
            r"\max \; Z_B = \sum_{i=1}^{N} \Big[ w_1 \text{Norm}(\text{Perf}_i) + w_2 \text{Norm}(\text{Fark}_i) \Big] x_i - \sum_{k} P_k s_k"
        )
        st.markdown("**Altı Temel Kısıt + Doğrusallaştırılmış TFF 2025–26 (12+2 U23) Kuralı:**")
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

    st.divider()
    p1, p2 = st.columns(2, gap="large")
    with p1:
        st.markdown("#### 🛡️ Sıfır Sızıntı Kalkanı & Veri Provenansı")
        st.markdown(
            "- **Çok Kaynaklı Gerçek Açık Veri:** Transfermarkt R2 (7 ilişkisel tablo, Big-5 + Trendyol Süper Lig), "
            "Tam EA Sports FC 25 / SoFIFA (16.161 oyuncu, 1.816 kaleci dahil), FBref Big-5 2024–25 (267 gelişmiş metrik).\n"
            "- **Zaman Sabitleme (Zero Look-Ahead):** Tüm performans ve piyasa değeri kesitleri tamamlanan **2024–25 sezonu** "
            "sonuna (`2025-06-30`) sabitlenmiştir; `2026-01-01` sonrası değerler yalnızca ileriye dönük Moneyball backtestinde kullanılır.\n"
            "- **Sızıntı Kara Listesi:** `highest_market_value_in_eur`, `annual_wage_eur` (UEFA Lig-Bazlı Tahmini Brüt Yıllık Maaş Proksisi), "
            "`club_total_market_value`, `perf_score_0_100` ve tüm gelecek tarihli sütunlar değerleme ML eğitiminden programatik olarak yasaklanmıştır.\n"
            r"- **İki Aşamalı Elastik Çözüm:** Aşama 1 tüm kısıtları katı ($s_k \equiv 0$) çözer; gevşek değişkenler yalnızca matematiksel "
            "çözümsüzlük (infeasible) durumunda otomatik devreye girer."
        )
        if er_telemetry and "cohort_900min" in er_telemetry:
            c9 = er_telemetry["cohort_900min"]
            fc = c9.get("sofifa_fc25_full", {})
            fb = c9.get("fbref_big5_2024_2025", {})
            st.success(
                f"RapidFuzz (≥%90) Eşleştirme Kalitesi (900+ dk): "
                f"**EA FC 25 %{fc.get('match_rate_pct', 0):.2f}** (Kaleciler %{fc.get('match_rate_by_position',{}).get('GK',{}).get('match_rate_pct',0):.2f}) · "
                f"**FBref Big-5 %{fb.get('match_rate_pct', 0):.2f}** · 100-satır rastgele denetimde %0 yanlış eşleşme."
            )

    with p2:
        st.markdown("#### 🏛️ Proje Künyesi — DEÜ Football Economics Labs")
        st.markdown(
            """
            <div class="section-card">
                <p style="margin:0 0 0.45rem 0;"><strong>Program:</strong> TÜBİTAK 2209-A Üniversite Öğrencileri Araştırma Projeleri Destekleme Programı</p>
                <p style="margin:0 0 0.45rem 0;"><strong>Kurum:</strong> Dokuz Eylül Üniversitesi (DEÜ)</p>
                <p style="margin:0 0 0.45rem 0;"><strong>Araştırma Ekibi:</strong> Kemal Gezgin, Bilal Asıltaş, Özgür Danışman</p>
                <p style="margin:0 0 0.45rem 0;"><strong>Çekirdek Teknoloji Yığını:</strong> Python 3.12 · RapidFuzz · CatBoost / XGBoost / LightGBM · Optuna · TreeSHAP (LMDI) · PuLP (COIN-OR CBC) · Google OR-Tools (CBC/SCIP/HiGHS) · Streamlit · mplsoccer · Plotly</p>
                <p style="margin:0; font-size:0.82rem; color:#94A3B8;">
                Temel Literatür: Müller vd. (2017, EJOR) · Elmachtoub & Grigas (2022, Management Science) ·
                Lundberg & Lee (2017, NeurIPS) · Duan (1983, JASA) · Özceylan (2016) · Zhao vd. (2021) · Verhoosel (2024) · Travers (2025).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if dataset_summary and "cohort_900min" in dataset_summary:
            c9s = dataset_summary["cohort_900min"]
            st.caption(
                f"Aktif Veri Evreni (900+ dk): {c9s.get('n_players', 0):,} tekil oyuncu · "
                f"6 Lig ({', '.join(f'{k}:{v}' for k, v in c9s.get('counts_by_league', {}).items())})"
            )
