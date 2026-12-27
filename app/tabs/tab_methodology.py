"""Tab 6: Matematiksel Model, 60 Saniyede Sistem Özeti, Sızıntı Kalkanı ve Proje Künyesi."""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.data_loader import humanize_league_name
from app.styles import render_editorial_lead, render_section_header

_UI_REV = "2026-12-27-human2"


def render_tab_methodology(
    dataset_summary: dict[str, Any] | None,
    er_telemetry: dict[str, Any] | None,
) -> None:
    """Render plain-Turkish executive overview, 4-stage pipeline, exact LaTeX formulations, and credits."""
    render_section_header(
        title="Sistem Nasıl Çalışır? (Önce Değerle, Sonra Optimize Et)",
        eyebrow="Araştırma Metodolojisi ve Matematiksel Çerçeve",
    )

    # 0. Plain-Turkish 60-Second Executive Overview (welcoming for club directors & journalists)
    render_editorial_lead(
        title="60 Saniyede Platformun Mantığı",
        kicker="Sade Özet",
        body_html=(
            "Futbol transfer piyasasında oyuncular yalnızca sahada ürettikleriyle değil; pasaport, geçmiş şöhret veya "
            "medya görünürlüğü nedeniyle de fiyatlanır. Bu platform önce <strong>3 bağımsız veri kaynağını</strong> "
            "(Transfermarkt, EA Sports FC 25 ve FBref) birleştirip her oyuncunun yaş, lig gücü ve performansına göre "
            "<strong>adil piyasa değerini</strong> hesaplar. Ardından bu değer fırsatlarını bütçe, yaş ortalaması, "
            "mevki uyumu ve TFF yabancı kuralıyla aynı potada eriten <strong>0-1 Tam Sayılı Programlama</strong> motoru, "
            "insan gözünün tek tek tarayamayacağı milyonlarca kombinasyon içinden en verimli kadroyu bulur."
        ),
        tone="gold",
    )

    # 1. Hairline 4-Stage Pipeline Strip (plain-Turkish description + concise technical footnote)
    pipeline_html = (
        '<div class="pipeline-grid">'
        '<div class="pipeline-step">'
        '<div class="pipeline-num">01 · VERİ HAZIRLIĞI</div>'
        '<div class="pipeline-title">Üç Kaynağın Birleştirilmesi</div>'
        '<div class="pipeline-desc">6 ligdeki oyuncuların maç istatistikleri, gözlemci yetenek puanları ve gelişmiş saha metrikleri tek tabloda buluşturulur.</div>'
        '<div class="pipeline-tech">Transfermarkt (Big-5 + Süper Lig), EA FC 25 (16.161 oyuncu), FBref (267 metrik) · RapidFuzz ≥%90 · 2025-06-30 kesiti</div>'
        "</div>"
        '<div class="pipeline-step">'
        '<div class="pipeline-num">02 · ADİL DEĞERLEME</div>'
        '<div class="pipeline-title">Makine Öğrenmesi &amp; Gerekçe</div>'
        '<div class="pipeline-desc">Oyuncunun kendi verisini görmeyen model, gerçekçi piyasa değerini ve bu değeri oluşturan etkenleri kuruşu kuruşuna açıklar.</div>'
        '<div class="pipeline-tech">10-katlı OOF Stacking GBDT (CatBoost+XGBoost+LightGBM), Duan (1983) düzeltmesi, %90 Conformal bant, LMDI TreeSHAP</div>'
        "</div>"
        '<div class="pipeline-step">'
        '<div class="pipeline-num pipeline-num-active">03 · KADRO OPTİMİZASYONU</div>'
        '<div class="pipeline-title">Matematiksel İlk 11 Seçimi</div>'
        '<div class="pipeline-desc">Bütçe, yaş sınırı, doğal mevki uyumu ve TFF 12+2 kuralını aynı anda sağlayan en verimli kadro iki ayrı çözücüyle doğrulanır.</div>'
        '<div class="pipeline-tech">0-1 ILP · Hoffman–Kruskal tam tekmodüler alt-mevki ataması · 2 aşamalı elastik slack · PuLP CBC + OR-Tools</div>'
        "</div>"
        '<div class="pipeline-step">'
        '<div class="pipeline-num">04 · KARAR DESTEK</div>'
        '<div class="pipeline-title">Sportif Direktör Masası</div>'
        '<div class="pipeline-desc">Taktik saha, interaktif kadro kurucu, 2023–2026 gerçek vaka takibi ve canlı politika simülasyonlarını tek ekranda sunar.</div>'
        '<div class="pipeline-tech">Etkileşimli Streamlit arayüzü · Eşit bütçeli model kıyaslaması · CSV/JSON dışa aktarım</div>'
        "</div>"
        "</div>"
    )
    st.markdown(pipeline_html, unsafe_allow_html=True)

    # 2. Exact Academic LaTeX Formulations + Plain-Turkish "Sade Anlatım" Pairs
    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        with st.container(border=True):
            render_section_header(
                title="1. Değerleme Modeli, Duan Düzeltmesi ve LMDI Euro-SHAP",
                eyebrow="Ekonometrik Formülasyon",
            )
            st.markdown(
                "Sağa çarpık piyasa değerlerini stabilize etmek için doğal logaritmik dönüşüm uygulanır "
                "(Müller vd., 2017):"
            )
            st.latex(r"Y_i = \ln(V_i), \qquad \text{Fark}_i = \hat{Y}_i^{\text{OOF}} - Y_i")
            st.markdown(
                '<div class="formula-plain"><strong>Sade Anlatım:</strong> Piyasa değerleri €50 bin ile €200 milyon arasında '
                "çok geniş dağıldığı için model oranları daha adil öğrenmek adına logaritmik ölçekte çalışır; pozitif fark oyuncunun ucuz kaldığını gösterir.</div>",
                unsafe_allow_html=True,
            )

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
                '<div class="formula-plain"><strong>Sade Anlatım:</strong> Logaritmadan tekrar Euro\'ya dönerken oluşabilecek '
                "sistematik eksik tahmini Duan düzeltme katsayısı dengeler; ardından Adil Değer ile Piyasa Değeri arasındaki Euro farkı (fırsat) bulunur.</div>",
                unsafe_allow_html=True,
            )

            st.markdown(
                r"Yerel TreeSHAP log-katkıları ($\phi_{i,j}$), **Logaritmik Ortalama Divisia İndeksi (LMDI)** "
                "köprüsüyle birebir Euro toplamsallığını koruyarak yorumlanır:"
            )
            st.latex(
                r"\phi_{i,j}^{(\text{EUR})} = \frac{\hat{V}_i - V_{\text{base}}}{\hat{Y}_i^{\text{OOF}} - \phi_{i,0}} \cdot \phi_{i,j}, "
                r"\qquad V_{\text{base}} + \sum_{j=1}^{p} \phi_{i,j}^{(\text{EUR})} \equiv \hat{V}_i"
            )
            st.markdown(
                '<div class="formula-plain"><strong>Sade Anlatım:</strong> Lig ortalamasından oyuncunun adil değerine ulaşırken '
                "yaş, gol, kulüp kalitesi gibi her faktörün tam olarak kaç milyon Euro etki ettiği kayıpsız biçimde ayrıştırılır.</div>",
                unsafe_allow_html=True,
            )

    with col_b:
        with st.container(border=True):
            render_section_header(
                title="2. 0-1 Tam Sayılı Doğrusal Programlama (Kadro Optimizasyonu)",
                eyebrow="Kombinatoryel Model",
            )
            st.markdown("**Yalnızca Değer Fırsatı Modu (Mod A):**")
            st.latex(r"\max \; Z_A = \sum_{i=1}^{N} \Delta V_i x_i - \sum_{k} P_k s_k")
            st.markdown("**Dengeli Strateji: Saha Performansı ve Değer Fırsatı (Mod B):**")
            st.latex(
                r"\max \; Z_B = \sum_{i=1}^{N} \Big[ w_1 \text{Norm}(\text{Perf}_i) + w_2 \text{Norm}(\text{Fark}_i) \Big] x_i - \sum_{k} P_k s_k"
            )
            st.markdown(
                '<div class="formula-plain"><strong>Sade Anlatım:</strong> Her oyuncu için "kadroya al (1)" veya "alma (0)" kararı verilir; '
                "amaç bütçe içinde hem saha içi katkıyı hem de değer avantajını aynı anda en üst düzeye çıkarmaktır.</div>",
                unsafe_allow_html=True,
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
            st.markdown(
                '<div class="formula-plain"><strong>Sade Anlatım:</strong> Bu denklemler bütçenin aşılmamasını, her mevkide doğal oyuncunun '
                "oynamasını, yaş ortalaması ve performans tabanının korunmasını ve TFF 12+2 yabancı kuralına tam uyumu matematiksel olarak garanti eder. "
                "Şartlar imkânsız derecede sıkıysa esnek sapma değişkenleri yalnızca en küçük gerekli esnemeyle devreye girer.</div>",
                unsafe_allow_html=True,
            )

    # 3. Leakage Firewall & Credits
    p1, p2 = st.columns(2, gap="large")
    with p1:
        with st.container(border=True):
            render_section_header(
                title="Sıfır Veri Sızıntısı Kalkanı ve Veri Kaynakları",
                eyebrow="Bilimsel Bütünlük",
            )
            st.markdown(
                "- **Üç Açık Veri Kaynağı:** Transfermarkt (7 ilişkisel tablo, Avrupa 5 büyük ligi ve Trendyol Süper Lig), "
                "EA Sports FC 25 / SoFIFA (16.161 oyuncu, 1.816 kaleci dâhil) ve FBref 2024–25 gelişmiş saha verileri (267 metrik).\n"
                "- **Geleceğe Bakmama Kuralı:** Tüm performans ve piyasa değeri kesitleri tamamlanan **2024–25 sezonu** "
                "sonuna (30 Haziran 2025) sabitlenmiştir; 2026 yılı değerleri yalnızca ileriye dönük başarı testinde kullanılır.\n"
                "- **Sızıntı Kara Listesi:** Kariyer zirve piyasa değeri, tahmini brüt yıllık maaş, kulüp toplam kadro değeri, "
                "kadro seçiminde kullanılan performans endeksi ve gelecek tarihli tüm sütunlar değerleme modeli eğitiminden programatik olarak çıkarılır.\n"
                r"- **İki Aşamalı Elastik Çözüm:** İlk aşamada tüm kısıtlar katı ($s_k \equiv 0$) çözülür; esnek B planı yalnızca "
                "girilen sınırlar aynı anda matematiksel olarak mümkün olmadığında otomatik devreye girer."
            )
            if er_telemetry and "cohort_900min" in er_telemetry:
                c9 = er_telemetry["cohort_900min"]
                fc = c9.get("sofifa_fc25_full", {})
                fb = c9.get("fbref_big5_2024_2025", {})
                st.markdown(
                    '<div class="notice-pos" style="margin-top:0.55rem;margin-bottom:0;">'
                    '<span class="notice-title">Veri Kaynağı Eşleştirme Doğruluğu (900+ dk):</span> '
                    f'EA FC 25 <span class="mono-num">%{fc.get("match_rate_pct", 0):.2f}</span> '
                    f'(Kaleciler <span class="mono-num">%{fc.get("match_rate_by_position",{}).get("GK",{}).get("match_rate_pct",0):.2f}</span>) · '
                    f'FBref Big-5 <span class="mono-num">%{fb.get("match_rate_pct", 0):.2f}</span> · '
                    "100 oyunculuk rastgele kontrolde %0 yanlış eşleşme."
                    "</div>",
                    unsafe_allow_html=True,
                )

    with p2:
        with st.container(border=True):
            render_section_header(
                title="Proje Künyesi — DEÜ Futbol Ekonomisi Araştırma Grubu",
                eyebrow="TÜBİTAK 2209-A Araştırma Projesi",
            )
            credits_html = (
                '<div class="credits-box">'
                "<p><strong>Program:</strong> TÜBİTAK 2209-A Üniversite Öğrencileri Araştırma Projeleri Destekleme Programı</p>"
                "<p><strong>Kurum:</strong> Dokuz Eylül Üniversitesi (DEÜ)</p>"
                "<p><strong>Araştırma Ekibi:</strong> Kemal Gezgin, Bilal Asıltaş, Özgür Danışman</p>"
                "<p><strong>Teknoloji Yığını:</strong> Python 3.12 · RapidFuzz · CatBoost / XGBoost / LightGBM · Optuna · TreeSHAP (LMDI) · PuLP (COIN-OR CBC) · Google OR-Tools · Streamlit · mplsoccer · Plotly</p>"
                '<p class="credits-refs">'
                "<strong>Temel Literatür:</strong> Müller vd. (2017, EJOR) · Elmachtoub &amp; Grigas (2022, Management Science) · "
                "Lundberg &amp; Lee (2017, NeurIPS) · Duan (1983, JASA) · Özceylan (2016) · Zhao vd. (2021) · Verhoosel (2024) · Travers (2025)."
                "</p>"
                "</div>"
            )
            st.markdown(credits_html, unsafe_allow_html=True)
            if dataset_summary and "cohort_900min" in dataset_summary:
                c9s = dataset_summary["cohort_900min"]
                league_items = "".join(
                    f'<span class="meta-item"><span class="meta-key">{humanize_league_name(k, short=True)}</span>'
                    f'<span class="meta-val mono-num">{v}</span></span>'
                    for k, v in c9s.get("counts_by_league", {}).items()
                )
                n_str = f"{c9s.get('n_players', 0):,}".replace(",", ".")
                st.markdown(
                    '<div class="meta-strip" style="margin-top:0.75rem;margin-bottom:0;">'
                    f'<span class="tag-pos mono-num">Ana Havuz: {n_str} oyuncu</span>'
                    f"{league_items}"
                    "</div>",
                    unsafe_allow_html=True,
                )
