# Executive Charter & Functional Preservation Contract
**Proje:** DEÜ Football Economics Labs — TÜBİTAK 2209-A Karar Destek Sistemi  
**Hazırlayan:** Genel Yönetmen (Executive Product Director & Humanization Gatekeeper)  
**Hedef Ekip:** `web_critic_auditor` (Profesyonel Web Sitesi İnceleme Uzmanı) · `ui_ux_architect` (UI/UX & Editoryal Tasarım Uzmanı)  
**Kapsam:** `app/main.py`, `app/styles.py`, `app/charts.py`, `app/pitch_viz.py`, `app/tabs/*.py`, `.streamlit/config.toml`  
**Temel Doğrulama Referansı:** `22/22 pytest PASS` (`tests/test_app_smoke.py` [5] + `tests/test_optimization_engine.py` [17], canlı doğrulandı)

---

## Yönetici Önsözü: Neden Bu Dönüşümü Yapıyoruz?

Mevcut uygulama mühendislik ve bilimsel doğruluk açısından güçlüdür; ancak gerçek bir **Türk futbolseverin, kulüp sportif direktörünün veya TÜBİTAK jüri üyesinin** gözünden bakıldığında iki temel zafiyet taşımaktadır:

1. **Yapay Zekâ / Geliştirici Şablonu Hissi:** `#09090B` karanlık zemin + `#22C55E` neon yeşil + `Inter`/`IBM Plex Mono` kombinasyonu bugün neredeyse her AI-üretimli teknik panelin ortak kalıbıdır. Bunun üzerine kullanıcıya bakan yüzeye sızmış geliştirici kodları (`COND-G1-04`, `PARTIAL_OR_VIOLATED`, `perf_score_0_100`, `x_i = 1`, `Global_Duan_Smearing`, `BlockMAR_FC25_10pct`, `01_Anadolu_XI_15M_4231_TFF12p2`), ham İngilizce JSON notları (Cengiz Ünder kartındaki İngilizce paragraf) ve ham Python `st.write({...})` sözlük dökümleri, arayüzün insan eliyle kurgulanmış bir spor ekonomisi yayını yerine "teknik prototip" gibi algılanmasına yol açmaktadır.
2. **Açıklayıcılık ve Hikâye Eksikliği:** Sayılar ve grafikler doğru ama *sessizdir*. Bir kulüp yöneticisi *"Bu ilk 11 neden seçildi?"*, *"Sol üstteki köşegen çizgisinin üstü ne anlama geliyor?"*, *"D1 → D10 grafiği bana ne kanıtlıyor?"* ya da *"Benim kurduğum kadro yapay zekâdan tam olarak nerede geri kaldı?"* sorularına anında, akıcı ve insanî Türkçe yanıt alabilmelidir.

Bu tüzük (Charter), **tek bir bilimsel veya interaktif özelliği kaybetmeden** uygulamayı gerçek bir editoryal spor ekonomisi platformuna dönüştürmek için bağlayıcı sözleşmedir.

---

## 1. Tam Fonksiyonel Koruma Matrisi (Zero Feature Loss Contract)

Aşağıdaki matriste yer alan **her bir özellik, kontrol, tablo, grafik, dışa aktarım ve bilimsel çıktı** yeniden tasarım sonrasında **%100 çalışır** durumda korunmak zorundadır. Hiçbir yetenek kaldırılamaz, saklanıp ulaşılmaz hâle getirilemez veya sahte/statik veriye düşürülemez.

### 1.1 Genel Arayüz ve Sol Kontrol Paneli (`app/main.py`)

| # | Özellik / Bileşen | Mevcut Teknik Karşılık | Koruma Koşulu |
|---|---|---|---|
| G-01 | **Kurumsal Üst Bant (Masthead)** | DEÜ Football Economics / TÜBİTAK 2209-A kimliği, canlı şampiyon model adı + Test R² (`model_benchmarks.json`), 6 lig evren sayısı (`1.848 / 2.229`), `2024–25` kesiti | Sıfır statik hardcode; tüm sayılar canlı artefaktlardan okunur. |
| G-02 | **Mobil Aktif Senaryo Çubuğu** | `_mobile_scenario_summary(req)` (`<=768px` görünür) | Mobilde ilk ekranda aktif diziliş, bütçe, kulüp bandı ve TFF kuralı özetlenir + filtre menüsüne yönlendirme korunur. |
| G-03 | **Kulüp Bütçe Arketipi Seçici** | `st.sidebar.selectbox[0]` (`custom_manual` + `tactical_config.json` içindeki 5 arketip: Anadolu Kulübü, Üst-Orta Süper Lig, Üç Büyükler, Big-5 Moneyball, Gelişim U24) | Seçildiğinde bütçe (11/25/transfer paketi duyarlı), diziliş, yaş, TFF kuralı, `w1` ve sıkı bütçe eşikleri dinamik güncellenir. |
| G-04 | **Veri Havuzu (Dakika Eşiği)** | `st.sidebar.radio[0]` (`900min` [1.848] vs `500min` [2.229]) | Aktif `scored_df`, `shap_df` ve `optimizer` havuzunu anlık değiştirir. |
| G-05 | **Taktik Diziliş / Kadro Şablonu** | `st.sidebar.selectbox[1]` (8 şablon: `4-3-3`, `4-2-3-1`, `3-5-2`, `4-4-2`, `3-4-3`, `25-man-squad`, `transfer-pack-3`, `transfer-pack-5`) | 25 kişilik kadroda üst bütçe tavanı `€400M`, diğerlerinde `€250M`. |
| G-06 | **Maksimum Bütçe Sürgüsü** | `st.sidebar.slider[0]` (`5.0` – `250.0`/`400.0` €M, adım `2.5`) | `budget_eur` üretir. |
| G-07 | **Maliyet Tanımı** | `st.sidebar.radio[1]` (`transfer_plus_wage` vs `transfer_only`) | UEFA lig-bazlı tahmini yıllık maaş proksisi açıklaması (internal kodsuz!) tooltip'te korunur. |
| G-08 | **Optimizasyon Amaç Modu + Ağırlık Sürgüsü** | `st.sidebar.selectbox[2]` (`composite_calibrated`, `pure_anomaly`, `composite_xg_xa`) + koşullu `st.sidebar.slider[1]` (`w1_perf`, `w2 = 1 - w1`) | `pure_anomaly` seçili değilken `w1` sürgüsü aktif kalır. |
| G-09 | **Sportif Kalite ve Gerçekçilik Filtreleri** | `slider[2]` Maks. Yaş Ortalaması (`20–32`), `slider[3]` Min. Kadro Performansı (`40–88`), `slider[4]` Bireysel Min. Performans / Barbell koruması (`0–75`, varsayılan `50.0`, Anadolu için `40.0`), `slider[5]` Min. Piyasa Değeri (`0–15 €M`, varsayılan `1.0`, Anadolu için `0.0`), `selectbox[3]` Kulüp Lig Seviyesi (`top_half`, `no_relegation`, `european_tier`, `title_tier`, `all`) | **Kritik:** Varsayılan açılış değerleri (`min_player_perf=50`, `min_mv_m=1.0`, `club_tier="top_half"`) korunmalıdır (test sözleşmesi). |
| G-10 | **Yabancı Kontenjanı Kuralı** | `selectbox[4]` (`TFF_2025_26_12_PLUS_2`, `TFF_2024_25_STANDARD`, `TFF_LEGACY_8_PLUS_3`, `OPEN_MONEYBALL`, `CUSTOM` → özel yabancı sürgüsü) | 5 seçenek + `CUSTOM` sürgüsü aynen çalışır. |
| G-11 | **Taktik Gerçekçilik & Esnek B Planı** | `checkbox[0]` Alt mevki uyumu (`strict_sub_pos`, varsayılan `True`), `checkbox[1]` Esnek çözüm / Slack B Planı (`allow_slack`, varsayılan `True`) | Çözümsüzlükte 2. aşama elastik kurtarma mekanizması çalışır. |
| G-12 | **Gelişmiş Filtreler & Çözücü Genişleticisi** | `st.expander`: 6 Lig multiselect, Bosman (`≤ 12 ay`), Yalnızca Fırsat (`Fark > 0`), Zorunlu Dahil Et (`include_player_ids`, maks 5), Hariç Tut (`exclude_player_ids`, maks 10), Çözücü Seçici (`both_verify`, `pulp`, `ortools`), Açgözlü Kıyaslama checkbox | Tüm filtreler ve ikili çözücü doğrulaması eksiksiz korunur. |
| G-13 | **Birincil CTA + Önbellek + Hot-Reload** | `Kadroyu Optimize Et` butonu, `last_opt_result` / `last_opt_sig` session önbelleği, eksik veri durumunda güvenli Metodoloji fallback'i, `_EXPECTED_UI_REV` modül yenileme mekanizması | `_UI_REV` tüm modüllerde senkronize güncellenir. |

### 1.2 Sekme 1: Optimum Kadro (`app/tabs/tab_optimizer.py`)

| # | Özellik / Bileşen | Koruma Koşulu |
|---|---|---|
| T1-01 | **Çözüm & Doğrulama Durum Şeridi** | Çözüm durumu (Optimal / Esnek Slack / Çözümsüz), çözücü adı + ms süresi, PuLP/OR-Tools eşdeğerlik özeti, aktif amaç modu ve aktif kalite filtresi özeti. |
| T1-02 | **Çözümsüzlük & Esnek Slack Uyarı Kutusu** | `INFEASIBLE` → `st.error`; `OPTIMAL_WITH_SLACK` → Türkçe kısıt ihlal maddeleri + zorunlu test belirteçleri (`ESNEK SLACK` ve `Sıkı Kısıt Uyarısı`). |
| T1-03 | **5'li KPI Şeridi** | Toplam Maliyet & Bütçe Kullanımı, Tahmini Adil Değer vs Piyasa Değeri, Net Değer Fırsatı & Aday Havuzu, Ort. Performans & Yaş, Yabancı/Yerli Kontenjan Dengesi. |
| T1-04 | **0-1 ILP vs. Açgözlü (Greedy) Karşılaştırma Kutusu** | Amaç değeri artışı (`%`), Net Değer Fırsatı karşılaştırması — **ham `PARTIAL_OR_VIOLATED` enum'u Türkçeleştirilerek!** |
| T1-05 | **Taktik Saha Görselleştirmesi (`mplsoccer`)** | `render_tactical_pitch(result, selected_player_id, cost_label)` — incelenen oyuncu vurgulu; `transfer-pack-3/5` için temiz bilgilendirme mesajı. |
| T1-06 | **Oyuncu Derin Analiz Paneli** | Hash-anahtarlı oyuncu seçici (`SelectboxSerde` korumalı), Oyuncu Dosya Başlığı (%90 güven aralığı, yerli etiketi, mevki rolü), 3 metrik kartı, 6 eksenli Mevki-Duyarlı Radar (GK / Saha oyuncusu), İlk-8 Yerel LMDI Euro-SHAP grafiği. |
| T1-07 | **25 Kişilik Kadro Yedek Kulübesi Tablosu** | `squad_size == 25` olduğunda 14 yedek oyuncunun rol, yaş, kontenjan, maliyet, adil değer, fırsat ve performans tablosu. |
| T1-08 | **Tam Kadro Döküm Tablosu + 2 İndirme Butonu** | Tüm seçili oyuncuların finansal & taktik tablosu, tahmini maaş dipnotu, **CSV (`utf-8-sig`)** ve **JSON (`result.model_dump()`)** indirme butonları. |

### 1.3 Sekme 2: Kadro Kurucu (`app/tabs/tab_squad_builder.py`)

| # | Özellik / Bileşen | Koruma Koşulu |
|---|---|---|
| T2-01 | **Diziliş & Havuz Kontrol Çubuğu** | 5 diziliş (`4-2-3-1`, `4-3-3`, `3-5-2`, `4-4-2`, `3-4-3`) — geçişte ortak mevkiler korunur; Havuz seçici (`500min` 2.229 vs `900min` 1.848, key=`builder_pool_mode`). |
| T2-02 | **3 Hazır Kadro & Sıfırlama Butonu (Kilitli Anahtarlar)** | `btn_load_ilp_preset` (ILP 11 Yükle), `btn_load_tr1_preset` (Süper Lig 11), `btn_clear_custom_squad` (Kadro Temizle). |
| T2-03 | **Kadro Değerlendirme Panosu (Overall Scoreboard)** | `0–100` skor, `S/A+/A/B+/B/C/D` harf notu, SVG ilerleme halkası, Fırsat/Adil/Şişkin sağlık çubuğu, Mevki Dışı uyarısı, Net Değer Farkı ve Piyasa vs Adil Değer özeti. |
| T2-04 | **4'lü KPI Şeridi & Risk Denetim Kutusu** | Dolu kadroda Maliyet, Performans/OVR, Yaş/U23, TFF Kontenjan kartları + riskli (şişkin / mevki dışı / yaş eşiği) oyuncular listesi. |
| T2-05 | **Canlı Özel Saha (`render_custom_builder_pitch`)** | Boş `+` mevkiler ve renk kodlu (Fırsat / Adil / Şişkin) dolu oyuncu kartları + `[MD]` / `[TR]` işaretleri. |
| T2-06 | **Taktik Mevki Seçici & `@st.dialog` Arama Modalı** | Bölge bazlı mevki butonları (`FORMATION_ROWS` / `FORMATION_ZONE_LABELS`) tıklanınca açılan modal: Lig filtresi, Sıralama (Değer/Performans/Fırsat/İsim), Yalnızca uygun mevki toggle, Aranabilir oyuncu listesi, Önizleme kartı + 4 metrik, Pozisyona Ekle & Pozisyonu Boşalt butonları. |
| T2-07 | **5 Boyutlu Skor Kırılım Grafiği** | `build_custom_squad_score_chart(eval_rep)` — Performans (%35), Finansal Sağlık (%30), Taktik Uyum (%15), Yaş & Sürdürülebilirlik (%10), Maliyet & TFF (%10). |
| T2-08 | **Eşit Bütçeli 0-1 ILP Düellosu** | `btn_ai_duel_custom` (yalnızca 11/11 tamamlanınca aktif), `custom_squad_ai_duel` session state, yan yana Kullanıcı vs 0-1 ILP karşılaştırma kartı. |
| T2-09 | **Seçili Oyuncu Derin Analizi + Tam Tablo + CSV İndirme** | Kadrodan oyuncu seçici, 6 eksenli Radar + Yerel LMDI SHAP, 11 mevki döküm tablosu ve `dl_custom_squad_csv` CSV indirme butonu. |
| T2-10 | **Dışa Açık Python API'si** | `BUILDER_FORMATIONS`, `_build_preset_squad`, `evaluate_custom_squad` fonksiyon/sabit adları ve dönüş sözlüğü şeması bozulmaz. |

### 1.4 Sekme 3: Anomali & Vaka (`app/tabs/tab_scouting.py`)

| # | Özellik / Bileşen | Koruma Koşulu |
|---|---|---|
| T3-01 | **3 Referans Vaka Kartı (Slayt 12)** | Jack Grealish (`203460`), Cengiz Ünder (`341647`), Youssef En-Nesyri (`433049`) — 2024–25 OOF (veya Cengiz Ünder için 2023–24 nedensel OOF + 30 dk eşik açıklaması), 2026 gerçekleşen piyasa değeri karşılaştırması ve 2023–2026 Değer & Süre çift eksenli Plotly grafiği (`build_case_study_trajectory_chart`). |
| T3-02 | **Küresel 6 Lig Anomali Haritası** | 4 canlı filtre (`scout_leagues`, `scout_pos`, `scout_age`, `scout_mv`), kapsam özeti ve Log-Log Piyasa vs Adil Değer dağılım grafiği (`build_anomaly_scatter_chart`, Grealish & En-Nesyri elmas vurgulu). |
| T3-03 | **İlk 20 Fırsat & İlk 20 Şişkin Değerli Tabloları** | Filtrelenmiş havuzdan canlı türetilen yan yana 2 tablo (progress bar + €M formatlı). |
| T3-04 | **Bireysel Oyuncu Arama & Yerel XAI Dosyası** | 500+ dk havuzunun tamamında (`scout_player_search`, varsayılan En-Nesyri) arama → Oyuncu Dosya Başlığı + 6 eksenli Radar + İlk-10 LMDI Euro-SHAP grafiği. |

### 1.5 Sekme 4: Model & XAI (`app/tabs/tab_models_xai.py`)

| # | Özellik / Bileşen | Koruma Koşulu |
|---|---|---|
| T4-01 | **4'lü Model Doğrulama KPI Şeridi** | Şampiyon Model (`Stacking SLSQP Convex`), Holdout Test R² (`0.9015`) + 5-Fold CV & aşırı uyum farkı, 10-Katlı OOF & %90 Conformal kapsamı, Doğrusal modele istatistiksel üstünlük (`Wilcoxon` & `Diebold-Mariano`). |
| T4-02 | **Model Kıyaslama & 4 Aşamalı Veri Katmanı Ablasyonu** | `build_model_benchmark_chart`, `build_modality_ablation_chart` ve tam 1.000-Bootstrap %95 GA tablosu (9 model: OLS → Stacking). |
| T4-03 | **4 Ana Mevki TreeSHAP & LMDI XAI** | Kesin toplamsallık denetim şeridi, `build_4pos_shap_block_chart`, mevki seçici radio (`shap_pos_radio`: Tümü / GK / DEF / MID / FWD) ve İlk-12 öznitelik önem tablosu. |
| T4-04 | **Zamansal Geriye Dönük Doğrulama (Out-of-Time Backtest)** | Tarihsel Panel (2021–2023 → t+1, N=5.406) + İleriye Dönük Doğrulama (2024–25 → 2026) 10'lu dilim grafikleri (`build_temporal_decile_chart`) + Q5–Q1 getiri farkı, Mann-Whitney p ve Cliff's δ istatistikleri. |
| T4-05 | **İstatistiksel Tanılar Genişleticisi** | Eksik veri tamamlama (KNN vs MICE) kıyaslama tablosu, Süper Lig (TR1) kalibrasyon paritesi & Duan Smearing özeti (**ham Python dict yerine düzenli Türkçe metrik/tablo!**), İkili istatistiksel anlamlılık tablosu (`significance_tests.csv`). |

### 1.6 Sekme 5: Duyarlılık (`app/tabs/tab_sensitivity.py`)

| # | Özellik / Bileşen | Koruma Koşulu |
|---|---|---|
| T5-01 | **Canlı Duyarlılık Çalıştırıcı + Ön-Hesaplanmış Yükleyici** | `btn_live_sensitivity` butonu, aktif senaryo özeti, `live_sensitivity_bundle` session state ve `stage3_optimization_experiments.json` anında açılış desteği. |
| T5-02 | **4 Duyarlılık & Politika Grafiği + Açılır Tabloları** | 1) Bütçe Pareto Sınırı (`build_pareto_frontier_chart`), 2) Amaç Ağırlık Ödünleşimi (`build_weight_tradeoff_chart`), 3) TFF Yabancı Kontenjanı Karşı-Olgusal Analizi (`build_tff_policy_chart`), 4) Amaç Fonksiyonu Ablasyonu (`build_objective_ablation_chart`) + her birinin açılır veri tablosu (**tamamen Türkçe kolon başlıkları ve çevrilmiş durum etiketleriyle!**). |
| T5-03 | **İkili Çözücü Eşdeğerlik Matrisi** | 12 standart senaryoda PuLP CBC vs Google OR-Tools eşdeğerlik (`|Z_PuLP - Z_OR-Tools| ≤ 10⁻⁵`) ve Jaccard örtüşme tablosu (**Türkçe okunaklı senaryo adları ve sütun başlıklarıyla!**). |

### 1.7 Sekme 6: Metodoloji (`app/tabs/tab_methodology.py`)

| # | Özellik / Bileşen | Koruma Koşulu |
|---|---|---|
| T6-01 | **4 Aşamalı Mimari Akış Şeridi** | Veri Mühendisliği → Değerleme & XAI → 0-1 ILP Optimizasyon → Karar Destek. |
| T6-02 | **Tam LaTeX Matematiksel Formülasyonlar** | Log dönüşüm & Fark, Duan (1983) Smearing, LMDI Euro-SHAP toplamsallığı, Mod A & Mod B amaç fonksiyonları, 6 kısıt + Doğrusallaştırılmış TFF 12+2 U23 + Hoffman–Kruskal Tam Tekmodüler atama + Elastik Slack formülleri **eksiksiz korunur**. |
| T6-03 | **Sıfır Sızıntı Kalkanı, Veri Provenansı & RapidFuzz Telemetrisi** | 3 açık veri kaynağı, `2025-06-30` zaman kilidi, sızıntı kara listesi, 2 aşamalı elastik çözüm ve canlı RapidFuzz `900min` eşleşme oranları. |
| T6-04 | **Proje Künyesi & Literatür** | TÜBİTAK 2209-A, Dokuz Eylül Üniversitesi (DEÜ), Kemal Gezgin, Bilal Asıltaş, Özgür Danışman, Teknoloji Yığını, 8 temel akademik referans ve 6 lig oyuncu dağılım şeridi. |

---

## 2. Kilitli Test Sözleşmeleri (`22/22 pytest PASS` Garantisi)

`ui_ux_architect` aşağıdaki sözleşmeleri **kesinlikle bozmamalıdır**. Değişiklik yapmadan önce bu kontrol listesi birebir teyit edilmelidir:

### 2.1 Sol Panel Widget Sıralama İndeksleri (`tests/test_app_smoke.py`)
`AppTest` sol panel bileşenlerine **sıra numarasıyla (positional index)** erişmektedir. Yeni bir widget eklenirse **bu indekslerin önüne veya arasına** konulamaz:
- `at.sidebar.selectbox[0]` → Kulüp Bütçe Arketipi (`selected_arch`)
- `at.sidebar.radio[0]` → Veri Havuzu (`cohort`: `"900min"`, `"500min"`)
- `at.sidebar.selectbox[1]` → Taktik Diziliş / Kadro Şablonu (`formation`: `"25-man-squad"`, `"transfer-pack-3"`, `"4-3-3"`, vb.)
- `at.sidebar.slider[0]` → Maksimum Bütçe (`budget_m`: `5.0` ve `95.0` test edilir)
- `at.sidebar.radio[1]` → Maliyet Tanımı (`cost_mode`: `"transfer_plus_wage"`, `"transfer_only"`)
- `at.sidebar.selectbox[2]` → Optimizasyon Amaç Modu (`obj_choice`: `"composite_calibrated"`, `"pure_anomaly"`, `"composite_xg_xa"`)
- `at.sidebar.slider[1]` → Performans Ağırlığı (`w1_perf`; `pure_anomaly` değilken görünür)
- `at.sidebar.slider[2]` → Maksimum Yaş Ortalaması (`max_avg_age`: `20.5` ve `27.0` test edilir)
- `at.sidebar.slider[3]` → Minimum Kadro Performansı (`min_avg_perf`: `85.0` ve `62.0` test edilir)
- `at.sidebar.slider[4]` → Bireysel Min. Performans (varsayılan `50.0` — test tüm 11 oyuncunun `>= 50.0` olduğunu doğrular!)
- `at.sidebar.slider[5]` → Min. Piyasa Değeri (varsayılan `1.0` — test tüm 11 oyuncunun `>= €1M` olduğunu doğrular!)
- `at.sidebar.selectbox[3]` → Kulüp Lig Seviyesi (varsayılan `"top_half"` — test alt sıra kulüplerin dışlandığını doğrular!)

### 2.2 Kilitli Widget & Session State Anahtarları
- Session state: `"last_opt_result"`, `"custom_squad_slots"`, `"custom_squad_ai_duel"`
- Button keys (Tab 2): `"btn_load_tr1_preset"`, `"btn_ai_duel_custom"`, `"btn_load_ilp_preset"`, `"btn_clear_custom_squad"`
- Exported symbols (`test_app_smoke.py` doğrudan import eder):
  - `app.charts`: 13 `build_*` grafik fonksiyonunun tamamı
  - `app.data_loader`: 8 `load_*` / `extract_*` / `compute_*` fonksiyonunun tamamı
  - `app.pitch_viz`: `render_tactical_pitch`, `render_custom_builder_pitch`
  - `app.tabs.tab_squad_builder`: `BUILDER_FORMATIONS`, `_build_preset_squad`, `evaluate_custom_squad`

### 2.3 Zorunlu DOM Metin Belirteçleri ve Doğal Yerleşimleri
`test_streamlit_apptest_full_5_tabs_and_slack_banner` aşağıdaki metinlerin `st.markdown` çıktılarında geçmesini şart koşar. Bunları tüketici arayüzünü kirletmeden **tam ait oldukları doğal ve anlamlı yerlerde** tutun:

| Zorunlu Metin | Doğal & İnsanî Yerleşim | Yasak Yerleşim |
|---|---|---|
| `"Stacking SLSQP Convex"` | **Sekme 4 (Model & XAI)** şampiyon model KPI kartı & model tablosu (ve istenirse Üst Bant akademik doğruluk meta satırı) | Sekme 1 başlığı veya futbolseverlere yönelik ana slogan içi |
| `"0.9015"` | **Sekme 4 (Model & XAI)** Holdout Test R² kartı + Üst Bantta açıklayıcı alt bilgi (örn. `Model Doğruluğu R² 0.9015`) | Açıklamasız çıplak sayı olarak bırakılması |
| `"ESNEK SLACK"` | **Sekme 1** yalnızca `OPTIMAL_WITH_SLACK` tetiklendiğinde durum rozetinde (örn. `ESNEK SLACK · Esnek B Planı Devrede`) | Normal optimal çalışmada görünmesi |
| `"Sıkı Kısıt Uyarısı"` | **Sekme 1** yalnızca `OPTIMAL_WITH_SLACK` tetiklendiğinde uyarı kutusunun başlığında (örn. `Sıkı Kısıt Uyarısı — Kısıtlar Minimum Sapmayla Esnetildi`) | Teknik/soğuk hata metniyle sunulması |
| `"Lorem"` / `"TODO"` | **HİÇBİR YERDE BULUNAMAZ** | — |

---

## 3. İnsanileştirme ve Açıklayıcılık İlkeleri (`İnsanileştirme Charter`)

### 3.1 Ses Tonu ve Editoryal Kimlik
- **Referans Üçgeni:** *Socrates Dergi* (sıcak, kültürlü, sahaya hâkim Türkçe spor anlatısı) × *The Athletic* (keskin scout gözü ve taktik derinlik) × *Financial Times* (sakin editoryal otorite, abartısız veri gazeteciliği).
- **Görsel Kişilik (Anti-AI Kuralı):** Mevcut generic `#09090B + #22C55E + Inter` AI-dark-mode şablonu mutlaka kırılmalıdır. Arayüz bir "kodlayıcı terminali" değil, **saygın bir spor ekonomisi dergisi ve sportif direktör çalışma masası** hissi vermelidir:
  - Zengin, özgün bir renk kişiliği (ör. sıcak **Editoryal Kâğıt / Fildişi + Çim Yeşili & Bordo-Kiremit + Mürekkep Lacivert** aydınlık/sıcak editoryal tema VEYA sıcak **Antrasit-Kömür + Derin Saha Yeşili + Antik Pirinç/Kehribar** baskı-kalitesinde editoryal tema — `ui_ux_architect` ve `web_critic_auditor` en yüksek okunaklılık ve özgünlüğü sağlayan paleti netleştirecektir).
  - Editoryal başlık tipografisi (ör. serif/humanist başlık fontu `Newsreader` veya `Fraunces` + okunaklı gövde `Plus Jakarta Sans` / `Source Sans 3` + yalnızca rakamsal kolonlarda tabular `IBM Plex Mono`).
  - Emoji spami yok, ucuz neon parlama/gradyan yok, ama soğuk robotik terminal kutucuğu da yok: nefes alan boşluklar, ince editoryal çizgiler, akıcı Türkçe cümleler.

### 3.2 Zorunlu Terminoloji Çeviri ve Arındırma Tablosu
**Kural:** Aşağıdaki "Ham / Sızan Terim" sütunundaki geliştirici kodları, Python değişken adları ve ham İngilizce enum'lar **tüketiciye bakan hiçbir etikette, tabloda, grafik başlığında veya bildirimde çıplak olarak yer alamaz**. Akademik karşılıklar yalnızca TÜBİTAK jürisi için `help=` bilgi balonlarında, Sekme 4 teknik tanılarında ve Sekme 6 Metodoloji formüllerinde yer alır.

| Ham / Sızan Terim (YASAK) | İnsanî Türkçe Birincil Etiket | Akademik Karşılığın Doğru Yeri |
|---|---|---|
| `COND-G1-04` (`app/main.py` L193) | *Tamamen kaldırılır* → "UEFA lig ortalamalarına dayalı tahmini brüt yıllık maaş" | Yalnızca proje raporlarında / iç dokümantasyonda |
| `perf_score_0_100` (`app/main.py` L232) | "Oyuncu Performans Puanı (0–100)" | Sekme 6 Metodoloji |
| `B_max` / `Ā_max` / `Q_min` (`app/main.py`) | "Maksimum Kadro Bütçesi (€M)", "Maksimum Yaş Ortalaması", "Minimum Kadro Performansı" | `help=` tooltip + Sekme 6 LaTeX |
| `x_i = 1` / `x_i = 0` (`app/main.py` L318-319) | "Kadroda Mutlaka Olsun (Sabitle)", "Aday Havuzundan Çıkar" | Sekme 6 LaTeX (`x_i ∈ {0,1}`) |
| `Fark_i > 0` (`app/main.py` L309) | "Yalnızca Değerinin Altında Fiyatlananlar (Fırsat)" | `help=` tooltip (`ΔV > 0`) |
| `PARTIAL_OR_VIOLATED` / `FEASIBLE` / `INFEASIBLE` (`tab_optimizer.py` L171, `tab_sensitivity.py`) | "Kısıtları Tam Sağlayamadı (Eksik/İhlal)", "Geçerli Kadro", "Çözüm Bulunamadı" | JSON dışa aktarım dosyası |
| `Overvalued` / `Undervalued` / `Fairly Valued` (`tab_scouting.py` L74) | "Şişkin Değerli", "Değer Fırsatı", "Adil Değerinde" | Dahili veri sütunu (`anomaly_class`) |
| `900min_2024_25` / `500min_2024_25` (`tab_scouting.py` L102) | "900+ dk Ana Havuz (2024–25)", "500+ dk Geniş Havuz (2024–25)" | Veri şeması |
| Cengiz Ünder İngilizce `note` (`tab_scouting.py` L141) | Doğal Türkçe vaka özeti (Bkz. Bölüm 3.3) | Ham JSON dosyası |
| `Stage 2` / `Stage 3` / `Aşama 2` / `Aşama 3` | "Değerleme Modeli", "Kadro Optimizasyonu" | Sekme 6 Mimari Akış (01–04) |
| `YEREL XAI`, `XAI DOSYASI`, `UNDERVALUED LİSTESİ`, `OVERVALUED RİSK LİSTESİ` | "Değerleme Gerekçesi", "Oyuncu Karnesi", "En Yüksek Değer Fırsatları", "En Yüksek Fiyat Riski Taşıyanlar" | Sekme 4 & 6 akademik başlıkları |
| `Slot:` / `P54` (saha kartı) / `V (€M)` / `V̂ (€M)` / `∑ΔV` / `Fark_log` / `z=+0.98` | "Mevki:", "Perf 54", "Piyasa Değeri (€M)", "Tahmini Adil Değer (€M)", "Toplam Değer Fırsatı", "Değerleme Farkı", "Sapma Skoru (z)" | `help=` tooltip & Sekme 6 |
| `Global_Duan_Smearing`, `st.write({...})` (`tab_models_xai.py` L257) | "Duan (1983) Yanlılık Düzeltmesi" — temiz metrik kartları/tablo | Sekme 4 Tanılar & Sekme 6 |
| `BlockMAR_FC25_10pct`, `MCAR_10pct`, `KNNImputer_k11`, `rmse_mean` (`tab_models_xai.py` L244) | "FC25 Eksik Blok Senaryosu (%10)", "Rastgele Eksik Veri (%10)", "KNN Tamamlama (k=11)", "Ort. RMSE" | Sekme 4 İstatistiksel Tanılar tablosu |
| `01_Anadolu_XI_15M_4231_TFF12p2`, `budget_eur_m`, `squad_turnover_vs_prev_pct` (`tab_sensitivity.py`) | "Anadolu Kulübü İlk 11 (€15M · 4-2-3-1 · TFF 12+2)", "Bütçe (€M)", "Kadro Değişim Oranı (%)" | JSON rapor dosyası |
| `Centre-Back, Left-Back, Attacking Midfield` (`tab_squad_builder.py` L413) | "Stoper, Sol Bek, On Numara / Ofansif Orta Saha" | Dahili eşleştirme motoru |
| `GB1`, `ES1`, `IT1`, `L1`, `FR1`, `TR1` (çıplak kod) | "Premier Lig", "La Liga", "Serie A", "Bundesliga", "Ligue 1", "Süper Lig" (kısa rozetlerde `Süper Lig`, `Premier Lig` vb.) | Dahili `league_id` |
| `D1 → D10`, `Q5–Q1 Spread`, `HC3 β₁`, `Cliff's δ`, `Euro MCR` | "En Şişkin %10 (D1) → En Fırsat %10 (D10)", "En Ucuz vs. En Pahalı %20 Getiri Farkı", "Düzeltme Katsayısı (β₁)" + kısa Türkçe açıklama satırı | Sekme 4 & 6 akademik parantezlerde |

### 3.3 Zorunlu Dinamik İnsanî Anlatı ve "Bu Grafik Nasıl Okunur?" Blokları
Her sekmede sayıları ve grafikleri **yaşayan, akıcı Türkçe futbol ekonomisi yorumuna** dönüştüren dinamik bloklar zorunludur:

1. **Sekme 1 — Optimum Kadro (`tab_optimizer.py`)**
   - **Sportif Direktör Özeti (Dinamik 2–3 Cümle):** `result` ve `request` verisinden canlı üretilir. Örnek yapı: seçilen diziliş, bütçenin yüzde kaçının kullanıldığı, piyasa fiyatına göre yakalanan toplam değer fazlası (`+€XX,XM`), kadrodaki en yüksek fırsat oyuncusu (adı, kulübü ve `+€X,XM` farkı), ortalama yaş/kontenjan karakteri ve (eğer Slack devredeyse) hangi kısıtın neden esnetildiği sıcak ve net bir dille özetlenir.
   - **Açgözlü Kıyaslama Çevirisi:** *"Neden sıradan transfer listesi değil de 0-1 ILP?"* sorusunu 1 net Türkçe cümleyle anlatır (ham `PARTIAL_OR_VIOLATED` yerine *"geleneksel 'önce en yüksek puanlıyı al' yöntemi bütçeyi erken tükettiği için kısıtları tam sağlayamadı"* gibi gerçek açıklama).
   - **Oyuncu Derin Analizi Özeti:** Radar ve SHAP grafiğinin hemen üstünde incelenen oyuncu için dinamik 1–2 cümlelik değerlendirme (*"X, Transfermarkt fiyatına kıyasla €Y,ZM daha yüksek bir adil değer taşıyor. Değerini en çok yukarı çeken etken [Top Pozitif SHAP], aşağı çeken temel etken ise [Top Negatif SHAP]."*).
   - **Grafik Okuma Rehberi:** Radar ("Yeşil alan mevki ortalamasının dışına taştıkça oyuncu o beceride lig standardının üzerindedir") ve SHAP ("Sağa uzanan yeşil çubuklar oyuncunun tahmini değerini artıran, sola uzanan kırmızı çubuklar düşüren etkenlerdir") için 1'er satırlık sakin rehber.

2. **Sekme 2 — Kadro Kurucu (`tab_squad_builder.py`)**
   - **Boş Durum (0/11) Davetkâr Rehber:** 0 oyuncu varken boş soğuk ekran yerine 3 adımlı kısa rehber (*"1. Aşağıdaki sahadaki `+` mevkilerinden birine dokunun veya tek tıkla Süper Lig 11'ini yükleyin → 2. Her oyuncunun piyasa fiyatının adil mi şişkin mi olduğunu anında görün → 3. 11/11 tamamlandığında aynı bütçeyle yapay zekâya meydan okuyun."*).
   - **Dinamik Scouting & Maliyet Teşhis Kutusu:** Kadroda 1+ oyuncu varken canlı güncellenir: kadronun genel karakterini (kaç fırsat, kaç şişkin, yaş profili, mevki dışı riski varsa hangileri, TFF dengesi) 2 akıcı Türkçe cümleyle yorumlar.
   - **Düello Sonrası Anlatı:** `Eşit Bütçe Karşılaştırması` çalıştırıldığında yalnızca iki sayı göstermek yerine, 1–2 cümlelik Türkçe sonuç yorumu ekler (örn. *"Aynı €X,XM bütçeyle 0-1 ILP optimizasyonu sizden Y puan daha yüksek verimlilik ve €Z,ZM daha fazla değer fırsatı üretti — temel fark şişkin değerli oyuncu sayısını A'dan B'ye düşürmesi."*).

3. **Sekme 3 — Anomali & Vaka (`tab_scouting.py`)**
   - **3 Vaka İçin Özgün Türkçe Editoryal Özet ("Bu Vakadan Ne Öğreniyoruz?"):**
     - **Jack Grealish:** İngiliz pasaport primi ve geçmiş €100M şöhretinin piyasa fiyatını yapay biçimde yüksek tuttuğu; 2024–25'te 715 dakikada 1 gol 1 asiste düşen katkıya rağmen €28M etiket taşıdığı, modelin `€19,6M` adil değer uyarısının 2026'da `€20M`'ye inişle birebir doğrulandığı anlatılır.
     - **Cengiz Ünder:** Ham İngilizce JSON notu **tamamen kaldırılır**! Yerine: 2024–25'te yalnızca 30 lig dakikası oynadığı için ana havuz dışı kaldığı, 2023–24'te 8+3 yerli kuralı kıtlık primiyle `€14M` fiyatlanırken modelin `€9,4M` adil değer uyarısı verdiği ve yabancı kuralı serbestleşip süreklilik düşünce değerinin `€14M → €7,5M → €4,0M` bandına gerilediği net Türkçe ile anlatılır.
     - **Youssef En-Nesyri:** Fenerbahçe'de 20 gol 6 asistle (artı Avrupa'da 6 gol) yüksek bitiricilik verimliliği yakaladığı, modelin `€34,4M` adil değerle Süper Lig lig-gücü iskontosuna rağmen pozitif değer fırsatı tespit ettiği, ancak 28 yaş ve sınırlı oyun kurulumu nedeniyle 2026'da `€17M`'ye gerileyen fiyat hareketinin yaş eşiği riskini gösterdiği dengeli biçimde anlatılır.
   - **Anomali Haritası "Nasıl Okunur?" Kutusu:** Log-Log dağılım grafiğinin üstünde 2 satırlık net kılavuz (*"Kesikli sarı çizgi adil fiyatlama sınırıdır. Çizginin **üstündeki yeşil noktalar** piyasa etiketinden daha yüksek gerçek değer üreten fırsat oyuncularını, **altındaki kırmızı noktalar** ise şöhret veya beklenti primiyle pahalı fiyatlanan oyuncuları gösterir."*).
   - **Bireysel Arama Dinamik Yorumu:** Seçilen oyuncu için 1 cümlelik değerleme özeti (SHAP'ın en büyük pozitif ve negatif sürücüsüyle).

4. **Sekme 4 — Model & XAI (`tab_models_xai.py`)**
   - **Her 4 Grafikte "Bu Grafik Ne Kanıtlıyor?" / "Nasıl Okunur?" Rehberi:**
     - *Model Kıyaslama:* Doğrusal modellerin neden ~%86'da kaldığını, doğrusal olmayan ağaç topluluğu (`Stacking SLSQP Convex`) ile doğruluğun `%90,15`'e (`0.9015`) nasıl çıktığını ve `%95` hata çubuklarının ne anlama geldiğini açıklar.
     - *Veri Katmanı Ablasyonu:* Demografik temel bilgilerin üzerine maç verisi, scout yetenek puanları (EA FC 25) ve ileri FBref metrikleri eklendikçe modelin adım adım nasıl güçlendiğini anlatır.
     - *4 Mevki SHAP Blokları:* Kalecilerde yetenek ve yaş, forvetlerde skor üretimi, savunmacılarda kulüp/lig bağlamının piyasa değerini nasıl farklı şekillendirdiğini 2 cümleyle özetler.
     - *Zamansal Doğrulama (Backtest):* En kritik soru olan *"Modelin ucuz bulduğu oyuncular 1 yıl sonra gerçekten değer kazandı mı?"* sorusunu açıklar (`D1`: en şişkin %10, `D10`: en büyük fırsat %10; soldan sağa yükselen çubuklar piyasanın 12 ayda modelin öngördüğü adil değere yakınsadığını kanıtlar).

5. **Sekme 5 — Duyarlılık (`tab_sensitivity.py`)**
   - **Her 4 Grafikte "Kulüp Yöneticisi İçin Ne Anlama Geliyor?" Rehberi:**
     - *Bütçe Pareto Sınırı:* Bütçe arttıkça kadro kalitesinin önce hızla yükselip sonra doyuma ulaştığını (azalan marjinal verim) ve 0-1 ILP eğrisinin her bütçede açgözlü yöntemlerin üstünde kaldığını açıklar.
     - *Performans ↔ Fırsat Ödünleşimi:* `w₁` arttıkça kulübün "bugünkü en yüksek saha kalitesi"ne, düştükçe "en yüksek yatırım/satış kârı"na kaydığını ve dengeli tatlı noktanın (`w₁ ≈ 0.45–0.60`) neden önerildiğini anlatır.
     - *TFF Kontenjan Maliyeti:* Serbest piyasa ile `TFF 12+2` ve eski `8+3` kuralı arasındaki gölge maliyet farkının bir kulübün sportif verimliliğine etkisini sade Türkçe ile açıklar.
     - *Amaç Fonksiyonu Ablasyonu:* Yalnızca ham gol+asist (`xG+xA`) ile kadro kurulursa kaleci ve savunma kalitesinin nasıl çöktüğünü, mevki-kalibreli puanın bunu nasıl düzelttiğini gösterir.

6. **Sekme 6 — Metodoloji (`tab_methodology.py`)**
   - **60 Saniyede Sistem Özeti:** LaTeX formüllerinden önce kulüp yöneticileri ve gazeteciler için jargon içermeyen 4 maddelik akıcı özet; hemen ardından TÜBİTAK jürisi için tüm eksiksiz LaTeX denklemleri, Sızıntı Kalkanı, RapidFuzz doğrulama verileri ve DEÜ proje künyesi.

---

## 4. Mobil Kullanılabilirlik Vazgeçilmezleri (`390px` & `768px`)

Bir kullanıcı uygulamayı telefonundan (`390×844` iPhone / Android) açtığında masaüstü kadar rahat ve güvenilir bir deneyim yaşamalıdır:

1. **İlk Ekran Netliği (`390px`):**
   - Sol panel (sidebar) mobilde ekranı kapatarak açılmamalı (`initial_sidebar_state="auto"` korunur, Streamlit mobilde otomatik kapalı açar).
   - Üst başlık (Masthead) mobilde en fazla 2–3 derli toplu satır kaplamalı; teknik rozet yığını kullanıcıyı daha sahayı görmeden boğmamalı.
   - Mobil Aktif Senaryo Çubuğu (`<=768px`) aktif diziliş, bütçe, kulüp seviyesi ve TFF kuralını temizce göstermeli ve sol üst filtre menüsüne nasıl ulaşılacağını açık Türkçe ile belirtmelidir.
2. **Sekme Çubuğu ve Dokunma Hedefleri:**
   - 6 sekme mobilde yatay kaydırılabilir (`overflow-x: auto`, `flex-wrap: nowrap`) olmalı ve sağ kenarda görünür bir kaydırma ipucu (ince fade veya temiz boşluk) taşımalıdır; böylece kullanıcı 5. ve 6. sekmelerin varlığını fark eder.
   - Tüm butonlar, sekmeler ve mevki seçiciler `min-height: 44px` dokunma hedefine sahip olmalıdır.
   - Form girişlerinde `font-size: 16px` kuralı korunarak iOS Safari otomatik yakınlaştırma (auto-zoom) engellenmelidir.
3. **Saha ve Grafik Okunabilirliği (`390px`):**
   - `app/pitch_viz.py` saha kartlarındaki yazılar telefon genişliğine ölçeklendiğinde okunaklı kalmalı, kartlar üst üste binmemeli, alt lejand tek bakışta anlaşılır sade Türkçe olmalıdır (`P54` yerine `Perf 54`, `∑ΔV` yerine `Net Fırsat`, `[MD]` açıklaması net).
   - Plotly grafiklerinde `displayModeBar: False` korunmalı; yatay çubuk grafiklerde (`build_local_shap_chart`, `build_model_benchmark_chart`, `build_custom_squad_score_chart`) uzun Türkçe etiketler mobilde grafik alanını ezmemeli (etiket kırpma veya temiz margin/automargin yönetimi).
   - Tüm grafik lejandları eksen başlıklarıyla çakışmayacak şekilde alt veya üst boşluğa güvenle yerleşmelidir.
4. **Başparmak Dostu Kadro Kurucu (`Tab 2`):**
   - 4 oyunculu savunma/orta saha satırları (`LB · LCB · RCB · RB`) 390px ekranda buton etiketlerini okunmaz hâle getirmemeli (kısa net etiketler + `<=480px` ekranlarda gerekirse 2×2 zarif kırılım veya temiz kısaltma).
   - `@st.dialog` oyuncu arama modalında filtreler mobilde sıkışmadan alt alta dizilmelidir.
5. **Sıfır Yatay Taşma (`Zero Horizontal Overflow`):**
   - `document.documentElement.scrollWidth <= window.innerWidth` kuralı hem `390px` hem `768px` hem `1440px` genişliklerde %100 sağlanmalıdır. KPI şeritleri (`5→2`, tek kalan son hücre tam genişlik), düello kartları (`2→1`) ve mimari akış (`4→2→1`) temizce kırılmalıdır.

---

## 5. Yayın Onay Kapısı (Release Gate Criteria)

Genel Yönetmen olarak **FINAL PASS** imzası verebilmem için aşağıdaki **5 koşulun tamamı** eksiksiz karşılanmalıdır. Herhangi biri eksikse **REVISE** kararı ve numaralı engel listesi yayımlanır:

1. **`web_critic_auditor` Puan Eşiği (4 Boyutun Tamamında `≥ 9.0 / 10`):**
   - Sanatsal Kimlik & Anti-AI Özgünlüğü: `≥ 9.0 / 10`
   - İnsanileştirme, Akıcı Türkçe & Açıklayıcılık: `≥ 9.0 / 10`
   - Mobil UX & Duyarlı Ergonomi (`390px` & `768px`): `≥ 9.0 / 10`
   - Teknik Zanaat & Veri Görselleştirme Kalitesi: `≥ 9.0 / 10`
2. **Sıfır Geliştirici Sızıntısı Denetimi:**
   - Kullanıcıya bakan tüm ekranlarda, tablolarda, kartlarda ve grafiklerde `COND-G1-04`, `PARTIAL_OR_VIOLATED`, `perf_score_0_100`, `x_i = 1`, `x_i = 0`, `Global_Duan_Smearing`, `BlockMAR_FC25_10pct`, `01_Anadolu_XI_...`, ham İngilizce Cengiz Ünder notu, ham Python `st.write({...})` sözlüğü veya çevrilmemiş snake_case tablo başlığı sayısı **= 0**.
3. **%100 Fonksiyonel Koruma:**
   - Bölüm 1'deki **tüm satırlar** (G-01–G-13, T1-01–T1-08, T2-01–T2-10, T3-01–T3-04, T4-01–T4-05, T5-01–T5-03, T6-01–T6-04) eksiksiz çalışır.
4. **%100 Otomatik Test Başarısı:**
   - `pytest tests/test_app_smoke.py tests/test_optimization_engine.py` → **`22/22 PASS`**, sıfır istisna, sıfır beklenmedik `st.error`.
5. **Canlı Görsel Doğrulama (Masaüstü + Mobil):**
   - Uygulama gerçek tarayıcıda hem Masaüstü (`1440×900`) hem Mobil (`390×844`) çözünürlüklerde incelenir; sıfır taşma, sıfır metin çarpışması, net saha/grafik okunabilirliği ve gerçek insan editoryal kalitesi ekran görüntüleriyle teyit edilir.

---
*Bu tüzük yürürlüktedir. `web_critic_auditor` bu maddelere göre 1. Tur denetimini yapacak, `ui_ux_architect` ise tasarım ve uygulama dönüşümünü bu sözleşmeye tam sadakatle gerçekleştirecektir.*
