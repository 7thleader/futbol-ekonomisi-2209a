# DEÜ Football Economics Labs — Şirket Tüzüğü, Yönetişim Planı ve Faz Kapısı Kabul Matrisi (Phase 0)

**Belge Kodu:** `CEO-CHARTER-01`  
**Tarih:** 22 Aralık 2026  
**Yayınlayan:** CEO & Program Direktörü — DEÜ Football Economics Labs  
**Proje:** TÜBİTAK 2209-A — *Futbol Ekonomisinde Sürdürülebilirlik: Finansal Anomali Tespiti, Açıklanabilir Yapay Zeka (SHAP) ve 0-1 Tam Sayılı Doğrusal Programlama ile Optimum Bütçe ve Kadro Planlaması*  
**Bağlayıcılık:** Tüm birim liderleri (`statistician`, `football_expert`, `software_engineer`) için zorunlu yönetişim standardıdır. Faz kapısı (Phase Gate) onayı alınmadan bir sonraki faza geçilemez.

---

## 1. Yönetici Vizyonu ve Çift Kaynak Uzlaştırma Kararları

Bu projenin nihai misyonu, iki temel kaynak dokümanın — **Canva Proje Sunumu (18 Slayt)** ve **TÜBİTAK 2209-A Araştırma Önerisi (`tubitak_son_hali.txt`, 13 akademik referans)** — hem bilimsel bütünlüğünü hem de ürün/arayüz vizyonunu eksiksiz biçimde tek bir uçtan uca **Önce Tahmin Et, Sonra Optimize Et (Predict-then-Optimize; Elmachtoub ve Grigas, 2022)** sisteminde birleştirmektir.

İki doküman arasındaki tüm kavramsal ve matematiksel nüanslar CEO kararıyla aşağıda kesin olarak uzlaştırılmıştır:

| Boyut | Canva Sunumu (18 Slayt) | TÜBİTAK 2209-A Önerisi | CEO Nihai Uzlaştırma ve Uygulama Kararı |
| :--- | :--- | :--- | :--- |
| **Hedef Değişken & Anomali Ölçeği** | Euro bazlı adil değer $\hat{V}_i$ ve finansal anomali $\Delta V_i = \hat{V}_i - V_i$ (Slayt 12, 15). | Logaritmik dönüşüm $Y_i = \ln(V_i)$ (Müller vd., 2017) ve göreli fırsat skoru $\text{Fark}_i = \hat{Y}_i - Y_i > 0$. | Eğitim, 5-Fold CV ve holdout değerlendirmesi ($R^2$, RMSE, MAE) kesinlikle **log-ölçekte ($Y_i = \ln(V_i)$)** yapılır. Euro ölçeğine geri dönüşümde naif $\exp(\hat{Y}_i)$ yerine yansız **Duan (1983) Smearing düzeltmesi** uygulanır: $\hat{V}_i = \hat{\phi}\exp(\hat{Y}_i^{\text{OOF}})$ ve $\Delta V_i = \hat{V}_i - V_i$. Hem boyutsuz $\text{Fark}_i$ hem Euro $\Delta V_i$ birlikte raporlanır. |
| **0-1 ILP Amaç Fonksiyonu** | **Mod A (Slayt 15):** Saf finansal anomali maksimizasyonu: $\max Z_A = \sum \Delta V_i x_i - \sum P_k s_k$. | **Mod B (Böl. 4-5):** Birleşik performans + fırsat maksimizasyonu: $P_i = w_1\text{Norm}(\text{xG}_i+\text{xA}_i) + w_2\text{Norm}(\text{Fark}_i)$. | Optimizasyon motoru ve arayüz **üç modu** destekler: (1) **Mod A (Slayt 15)**, (2) **Mod B (Üretim Varsayılanı)** — mevkiye kalibre `perf_score_0_100` + `Fark_i`, (3) **Mod B0 (TÜBİTAK Birebir Ablasyon)** — ham `xG+xA` + `Fark_i`. Makalede `B0 vs B` ablasyonu ile savunma/kaleci yanlılığının giderildiği nicel olarak kanıtlanır. |
| **0-1 ILP Kısıt Seti & Slack** | **Slayt 16 (5 Kısıt):** Bütçe, Mevki Dengesi, Kadro Boyutu, Doğrusallaştırılmış Yaş Ortalaması, Performans Tabanı + Gevşek (Slack) Değişkenler. | **Böl. 4-5 (5 Kısıt):** Bütçe ($C_i + W_i$), Mevki Eşitliği, Kadro Boyutu (11/25), **TFF Yabancı Kontenjanı**, Yaş Ortalaması + Slack B Planı. | **Birleşik 6 Kısıtlı ILP** uygulanır: (1) Bütçe (esnek, $C_i=V_i$ veya $C_i+W_i$ seçilebilir), (2) Mevki & Alt-Mevki Dizilişi (**katı**), (3) Kadro Boyutu $K \in \{11, 25\}$ (**katı**), (4) Doğrusallaştırılmış Yaş Ortalaması $\sum(A_i - \bar{A}_{\max})x_i \le s_{\text{yaş}}$ (esnek), (5) Performans Tabanı $\sum \text{Perf}_i x_i \ge K\bar{Q}_{\min} - s_{\text{perf}}$ (esnek), (6) Yabancı Kontenjanı $\sum F_i x_i \le K_{\text{yabancı}} + s_{\text{yabancı}}$ (esnek/katı). Normal senaryolarda $s_k = 0$ zorlanır; yalnızca infeasible durumda ceza terimli slack B Planı devreye girer. |
| **Kapsam & Dakika Eşiği** | Avrupa + Türkiye pazarı, Moneyball köprüsü, sürdürülebilir bütçe. | Avrupa'nın 5 Büyük Ligi (Big-5) + Trendyol Süper Lig; $\ge 900$ dk birincil, $\ge 500$ dk duyarlılık. | 6 lig (`ENG1`, `ESP1`, `GER1`, `ITA1`, `FRA1`, `TR1`) zorunlu kapsam. Ana modelleme ve optimizasyon $\ge 900$ dk havuzunda, sakatlık/düşük süre duyarlılığı $\ge 500$ dk havuzunda yürütülür. |
| **Vaka Çalışmaları (Slayt 12)** | **Jack Grealish**, **Cengiz Ünder**, **Youssef En-Nesyri** örnekleri. | 4 ana mevkide (GK, DEF, MID, FWD) SHAP ağırlıkları ve fırsat (`Fark_i > 0`) oyuncuları. | Üç referans oyuncunun tamamı gerçek açık veriden çekilir, **sızıntısız OOF tahminleri + bireysel SHAP şelale (waterfall) grafikleri** ile denetlenir. Sunumdaki temsili değerler kopyalanmaz; yalnızca doğrulanmış gerçek boru hattı bulguları (gerekirse $\ge 500$ dk havuzu ve Transfermarkt değer tarihçesiyle birlikte) raporlanır. |
| **Karar Destek Arayüzü (Slayt 17)** | Koyu spor analitiği temalı Streamlit + `mplsoccer` saha görseli, sol kontrol paneli, KPI kartları, SHAP + anomali grafikleri. | Streamlit + `mplsoccer` ile bütçe, diziliş, yabancı sınırı, yaş ve $w_1/w_2$ etkileşimli arayüzü + duyarlılık analizi. | 5 sekmeli araştırma ve karar destek uygulaması: Sekme 1 Slayt 17 tasarımına sadık **Optimum Kadro & Saha Planlayıcısı**, Sekme 2 **Fırsat Tarayıcısı & Slayt 12 Vaka Laboratuvarı**, Sekme 3 **4 Mevki SHAP XAI**, Sekme 4 **Model/Backtest/İkili Çözücü Doğrulama**, Sekme 5 **Pareto & Duyarlılık Analizi**. |
| **Akademik Çerçeve** | Bilimsel yöntem + yönetici sunumu. | 13 temel referans (Akiba 2019; Chen & Guestrin 2016; Elmachtoub & Grigas 2022; Hakes & Sauer 2006; Ke 2017; Lundberg & Lee 2017; Mitchell 2011; Müller 2017; Özceylan 2016; Prokhorenkova 2018; Travers 2025; Verhoosel 2024; Zhao 2021). | 13 referansın tamamı metin içinde aktif atıfla kullanılır; istatistiksel derinlik için Duan (1983), Diebold & Mariano (1995) ve Conformal Prediction (Romano vd., 2019) ek kaynak olarak eklenir. |

### Temel Şirket İlkeleri (Sıfır Tolerans Politikası)
1. **Gerçek Veri ve Sıfır Uydurma İlkesi:** Tüm veri setleri doğrulanmış açık kaynaklardan (`data/raw/provenance_manifest.json` içinde URL + SHA-256 hash ile) gelir. Sentetik oyuncu, sentetik piyasa değeri veya uydurma xG/xA sütunu üretilmesi kesinlikle yasaktır.
2. **Sıfır Veri Sızıntısı İlkesi:** İmputasyon, ölçekleme, kodlama ve Duan smearing hesaplamaları yalnızca eğitim katları içinde (`Pipeline`) fit edilir. Piyasa değerinin türevi/kopyası olan sızıntı sütunları (`sofifa_value_eur`, `release_clause_eur`, `highest_market_value_eur`, `transfer_fee` vb.) değerleme modelinde kesinlikle kullanılamaz. Tüm fırsat skorları (`Fark_i`, $\Delta V_i$) yalnızca **Out-of-Fold (OOF)** veya holdout tahminlerinden üretilir.
3. **Erişim Politikası Uyumu:** Web kaynaklarındaki HTTP 403 / Cloudflare / CAPTCHA engelleri asla aşılmaya çalışılmaz; TÜBİTAK Risk 1 B Planı uyarınca meşru açık kaynak veri aynaları ve açık veri depoları devreye alınır.
4. **Tek Gerçek Kaynağı (Single Source of Truth):** Arayüzde ve bilimsel makalede yer alan her sayısal değer, doğrulanan boru hattı artefaktlarından (`data/processed/`, `models/`, `reports/tables/`) doğrudan okunur.
5. **Dosya Sahipliği Disiplini:** Her ajan yalnızca kendi yetki dizininde üretim yapar; çapraz değişiklikler sözleşme ve onay süreciyle yürütülür (`ceo`: `docs/company/ceo/`, `statistician`: `src/models/`, `analysis/`, `reports/figures/`, `reports/tables/`, `docs/company/statistician/`, `football_expert`: `docs/company/football_expert/`, `software_engineer`: `src/data/`, `src/optimization/`, `app/`, `tests/`, `scripts/`, `docs/company/engineering/`).

---

## 2. Faz Kapısı Kabul Matrisi (Phase Gates 1–5)

Her fazın kapanışı, aşağıdaki **ikili (PASS / FAIL) ölçülebilir kabul kriterlerinin tamamının** sağlanmasına ve CEO imzalı faz onay tutanağına (`docs/company/ceo/02..06_gateX_signoff.md`) bağlıdır.

### Gate 1 (`G1-DATA`) — Veri Bütünlüğü, Çok Kaynaklı Eşleştirme ve Eksik Veri Kapısı
**Sorumlu:** Yazılımcı (`software_engineer`) | **Denetçiler:** İstatistikçi + Futbol Uzmanı | **Onay:** CEO

| ID | Kabul Kriteri | Ölçülebilir Eşik (PASS Koşulu) | Doğrulama Artefaktı |
| :--- | :--- | :--- | :--- |
| `G1.1` | Gerçek açık veri provenansı | Tüm ham dosyalar `provenance_manifest.json` içinde geçerli kaynak URL/repo + SHA-256 hash ile kayıtlı; sentetik veri $= 0$. | `data/raw/provenance_manifest.json` |
| `G1.2` | Risk-1 B Planı kapsam çözümü | Mevcut `fbref_super_lig` (`http_403`) ve `understat` (`regex_not_found`) boşlukları meşru açık kaynak aynaları / API'leri + Transfermarkt `appearances` Per-90 + SoFIFA FC25 ile kapatılmış; her lig × metrik grubunun kapsama oranı (`coverage_%`) raporlanmış. | `docs/company/engineering/01_data_pipeline_report.md` |
| `G1.3` | 6 lig & dakika eşiği evreni | 6 ligin tamamı (`ENG1`, `ESP1`, `GER1`, `ITA1`, `FRA1`, `TR1`) eksiksiz mevcut; birincil havuz ($\ge 900$ dk) $N \ge 1.500$ tekil oyuncu (Süper Lig $\ge 150$); ikincil havuz ($\ge 500$ dk) ayrı üretilmiş. | `data/processed/master_players_900.parquet`, `master_players_500.parquet` |
| `G1.4` | RapidFuzz eşleştirme kalitesi | İsim eşleştirme eşiği $\ge \%90$ + Türkçe/Unicode normalizasyonu + lig/kulüp/yaş ($\pm 1$)/mevki çapraz kontrolü; 100 rastgele eşleştirme denetiminde yanlış eşleşme $\le \%2.0$; mükerrer `player_id` $= 0$. | `data/processed/match_audit_report.json` |
| `G1.5` | Eksik veri imputasyon deneyi | `KNNImputer` vs `IterativeImputer` (sadece eğitim katlarında fit, %15 yapay maskeleme) RMSE/MAE karşılaştırması tamamlanmış; kazanan yöntem istatistiksel kanıtla seçilmiş. | `reports/tables/imputation_benchmark.csv` |
| `G1.6` | Hedef, zaman ve vaka bütünlüğü | $V_i > 0$ (%100 satır), $Y_i = \ln(V_i)$ sonlu (`NaN/Inf = 0`); zamansal backtest için çok sezonlu `historical_valuations.parquet` hazır; **Jack Grealish, Cengiz Ünder, Youssef En-Nesyri** veri varlık/dakika durumu doğrulanmış. | `tests/test_data_integrity.py` (%100 PASS) |

---

### Gate 2 (`G2-ML-XAI`) — İstatistiksel Modelleme, Belirsizlik ve Açıklanabilir Yapay Zeka Kapısı
**Sorumlu:** İstatistikçi (`statistician`) | **Denetçi:** Futbol Uzmanı | **Onay:** CEO

| ID | Kabul Kriteri | Ölçülebilir Eşik (PASS Koşulu) | Doğrulama Artefaktı |
| :--- | :--- | :--- | :--- |
| `G2.1` | Sıfır veri sızıntısı & ayrım disiplini | %80 eğitim / %20 holdout test (lig × mevki stratified, `seed=42`); tüm ön işleme + Duan $\hat{\phi}$ yalnızca fold içi fit; `LEAKAGE_BLACKLIST` özellik matrisinden %100 hariç (`test_no_leakage` PASS). | `tests/test_no_leakage.py`, `src/models/train_pipeline.py` |
| `G2.2` | Model ailesi & Optuna HPO | 4 doğrusal referans (OLS, Ridge, Lasso, ElasticNet) + 3 GBDT (CatBoost, XGBoost, LightGBM; her biri Optuna $\ge 50$ trial, L1/L2 düzenlileştirme) + Stacking Ensemble kıyaslanmış. | `reports/tables/model_comparison.csv`, `models/metrics_summary.json` |
| `G2.3` | Birincil doğruluk & aşırı öğrenme hedefi | En iyi modelin %20 holdout test setinde **$R^2 \ge 0.80$** (log-ölçek); 5-Fold CV ile holdout $R^2$ farkı $|\Delta R^2| \le 0.04$; en iyi GBDT/Ensemble, en iyi doğrusal modele kıyasla **Diebold-Mariano ve Wilcoxon $p < 0.01$** ile anlamlı üstün. | `reports/tables/statistical_tests.csv` |
| `G2.4` | Duan Smearing, artıklar & belirsizlik | Euro dönüşümünde Duan smearing $\hat{\phi}$ uygulanmış; lig/mevki/değer bandı artık tanıları + **Bootstrap %95 GA** ($B \ge 1.000$) + **Split Conformal %90 tahmin aralığı** (ampirik kapsam $\in [0.87, 0.93]$) üretilmiş. | `reports/tables/uncertainty_conformal.csv`, `reports/figures/residual_diagnostics.png` |
| `G2.5` | Zamansal Moneyball geriye dönük testi | $t$ sezonunda $\text{Fark}_i > 0$ (Fırsat) işaretlenen oyuncuların $t+1$ sezonundaki gerçek Transfermarkt değer değişimi, $\text{Fark}_i < 0$ (Şişkin) grubuyla kıyaslanmış; Mann-Whitney U / t-testi p-değeri ve etki büyüklüğü raporlanmış. | `reports/tables/temporal_backtest.csv`, `reports/figures/temporal_backtest.png` |
| `G2.6` | 4 mevki SHAP & Slayt 12 vaka denetimi | GK, DEF, MID, FWD için ayrı `TreeExplainer` global SHAP önem ve beeswarm grafikleri; **Jack Grealish, Cengiz Ünder, Youssef En-Nesyri** + seçilmiş Süper Lig/Big-5 fırsat oyuncuları için bireysel SHAP şelale grafikleri ve Futbol Uzmanı domain onayı tamamlanmış. | `reports/figures/shap_*.png`, `docs/company/football_expert/02_case_study_audit.md` |

---

### Gate 3 (`G3-OPT`) — İkili Çözücü 0-1 ILP Optimizasyon ve Taktik Gerçekçilik Kapısı
**Sorumlu:** Yazılımcı (`software_engineer`) | **Denetçi:** Futbol Uzmanı | **Onay:** CEO

| ID | Kabul Kriteri | Ölçülebilir Eşik (PASS Koşulu) | Doğrulama Artefaktı |
| :--- | :--- | :--- | :--- |
| `G3.1` | PuLP (CBC) & OR-Tools eşdeğerliği | En az 10 standart senaryoda (Mod A, Mod B, Mod B0; 4-3-3, 4-2-3-1, 3-5-2, 4-4-2, 3-4-3, 25 kişilik kadro; Big-5 & Süper Lig) iki çözücü arasında $|Z_{\text{PuLP}} - Z_{\text{OR-Tools}}| \le 10^{-5}$. | `reports/tables/solver_equivalence.csv`, `tests/test_optimization.py` |
| `G3.2` | 6 kısıt bütünlüğü & performans hızı | Normal senaryolarda 6 kısıtın tamamı sıfır slack ($s_k = 0$) ile %100 sağlanmış; tekil 11/25 kişilik kadro çözüm süresi $\le 3.0$ sn (her iki çözücü için). | `tests/test_optimization.py` |
| `G3.3` | Infeasibility / Slack B Planı stres testi | En az 3 kasıtlı çözümsüz senaryoda (aşırı düşük bütçe, aşırı genç yaş, sıfır yabancı) sistem çökmeden `status="feasible_with_slack"` dönmüş, ihlal miktarlarını ($s_{\text{bütçe}}, s_{\text{yaş}}, s_{\text{perf}}, s_{\text{yabancı}}$) doğru ayrıştırmış. | `reports/tables/infeasibility_stress_tests.csv` |
| `G3.4` | Greedy kıyaslaması & `xG+xA` ablasyonu | 0-1 ILP'nin aynı kısıtlar altındaki Açgözlü (Greedy) sezgisele göre amaç değerinde anlamlı üstünlüğü ($\ge \%5$ veya tüm bütçe noktalarında kesin baskınlık) + `xG+xA` vs `perf_score_0_100` ablasyon tablosu kanıtlanmış. | `reports/tables/greedy_vs_ilp.csv`, `reports/tables/objective_ablation.csv` |
| `G3.5` | Duyarlılık & Pareto etkin sınırı | Bütçe taraması ($\ge 8$ bütçe noktası) ve ağırlık taraması ($w_1 \in [0, 1]$, 11 nokta) ile Pareto eğrileri ve kadro devir (turnover) metrikleri üretilmiş. | `reports/tables/pareto_sensitivity.csv`, `reports/figures/pareto_frontier.png` |
| `G3.6` | Futbol Uzmanı taktik kadro denetimi | Örnek referans kadrolarda (Süper Lig €60M, €150M; Big-5 €250M; 25 kişilik kadro) mevki/alt-mevki saçmalığı $= 0$; TFF/UEFA kurallarına uyum doğrulanmış; Futbol Uzmanı yazılı onay vermiş. | `docs/company/football_expert/03_squad_tactical_audit.md` |

---

### Gate 4 (`G4-UI-QA`) — Etkileşimli Karar Destek Arayüzü ve Yazılım Kalite Kapısı
**Sorumlu:** Yazılımcı (`software_engineer`) | **Denetçi:** Futbol Uzmanı | **Onay:** CEO

| ID | Kabul Kriteri | Ölçülebilir Eşik (PASS Koşulu) | Doğrulama Artefaktı |
| :--- | :--- | :--- | :--- |
| `G4.1` | Canva Slayt 17 görsel & işlevsel sadakat | Koyu profesyonel spor analitiği teması, sol sidebar parametreleri (lig, bütçe, maliyet modu, diziliş, $K$, yaş, performans tabanı, yabancı, $w_1/w_2$, Mod A/B, çözücü), `mplsoccer` futbol sahası kadro çizimi, KPI kartları, SHAP + $\text{Fark}_i$ + Pareto grafikleri eksiksiz çalışır. | `app/streamlit_app.py` |
| `G4.2` | Gerçek artefakt bağlantısı | Arayüzdeki tüm veriler `data/processed/`, `models/` ve canlı `src/optimization/` çağrılarından üretilir; sabit kodlanmış sahte sonuç $= 0$. | Kod denetimi + `tests/test_app_smoke.py` |
| `G4.3` | Infeasible slack kullanıcı deneyimi | Sıkı kısıt girildiğinde uygulama çökmez; hangi kısıtın ne kadar aşıldığını Türkçe uyarı banner'ında gösterir ve en yakın kadroyu çizer. | `tests/test_app_smoke.py` |
| `G4.4` | Tam otomatik QA test paketi | `pytest` paketi (veri, sızıntı, model, ikili çözücü, slack, Streamlit headless AppTest) **%100 PASS** (0 fail, 0 error, 0 skip). | `docs/company/engineering/03_qa_report.md` |

---

### Gate 5 (`G5-PAPER`) — Yayınlanabilir Bilimsel Makale ve Hakem Denetimi Kapısı
**Sorumlu:** İstatistikçi + Futbol Uzmanı + Yazılımcı (ortak yazım) | **Onay:** CEO

| ID | Kabul Kriteri | Ölçülebilir Eşik (PASS Koşulu) | Doğrulama Artefaktı |
| :--- | :--- | :--- | :--- |
| `G5.1` | Akademik yapı ve çift dilli özet | Türkçe Özet + İngilizce Title/Abstract/Keywords + tam bölümler (Giriş, Literatür, Veri, Metodoloji, Deneysel Bulgular, Vaka ve Taktik Analiz, Tartışma/Kısıtlar, Sonuç, Kaynakça); hem `.md` hem `.docx` üretilmiş. | `reports/bilimsel_makale.md`, `reports/bilimsel_makale.docx` |
| `G5.2` | %100 sayısal izlenebilirlik | Makaledeki tüm metrikler `reports/tables/` ve `models/metrics_summary.json` ile bire bir örtüşür; yuvarlama tutarsızlığı veya doğrulanmamış sayı $= 0$. | `docs/company/ceo/06_final_paper_audit.md` |
| `G5.3` | 300-DPI yayın grafikleri & tablolar | En az 8 adet 300-DPI Türkçe etiketli yüksek çözünürlüklü şekil (`reports/figures/*.png`), hem Markdown'da hem DOCX'te temiz gömülü. | `reports/figures/`, `reports/bilimsel_makale.docx` |
| `G5.4` | 13+ akademik kaynakça bütünlüğü | TÜBİTAK önerisindeki 13 referansın tamamı eksiksiz metin içi atıflı + istatistiksel ek referanslar tutarlı formatta; öksüz atıf $= 0$. | `reports/bilimsel_makale.md` |
| `G5.5` | Üçlü iç hakemlik onayı | İstatistikçi (istatistik/test onayı) + Futbol Uzmanı (vaka/taktik onayı) + Yazılımcı (tekrarlanabilirlik onayı) tamamlandıktan sonra CEO nihai yayın onayı. | `docs/company/ceo/06_final_paper_audit.md` |

---

## 3. Nicel Risk Kayıt Defteri (TÜBİTAK 4 Temel Riski + 2 Yönetişim Riski)

| Risk Kodu | Risk Tanımı | Mevcut Durum | Nicel Tetikleyici Eşik | A Planı (Birincil Önlem) | B Planı (Yedek Strateji) | Doğrulama Kriteri |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **R1** *(TÜBİTAK Kayıt 1)* | **Veri Erişim ve Bağlantı Riski** (FBref, Understat, Transfermarkt, SoFIFA erişim engeli / rate limit) | **AKTİF (Tetiklendi)** — `provenance_manifest.json`: `fbref_super_lig` = `http_403`, `understat` = `regex_not_found`, `fbref_github` = boş. | HTTP $\ne 200$, zaman aşımı veya eksik lig tablosu. | Rate limiting ($\ge 2.5$ sn), yerel önbellek (`data/raw/`), SHA-256 provenans. | **Erişim engellerini aşmadan** açık kaynaklı GitHub/Kaggle/StatsBomb veri aynaları + Transfermarkt `appearances` 90 dk agregasyonu + SoFIFA FC25 yetenek seti için `src/data/fallback_loaders.py` devreye alınır. | 6 ligin tamamı gerçek açık veride mevcut; tüm kaynaklar SHA-256 ile `provenance_manifest.json`'da kayıtlı; kapsama raporu şeffaf. |
| **R2** *(TÜBİTAK Kayıt 2)* | **İsim Eşleştirme ve Eksik Veri Riski** (çok kaynaklı yazım farkları, Türkçe karakterler, boş gözlemler) | İzlemede | RapidFuzz $< \%90$, yanlış eşleşme $> \%2.0$, özellik eksikliği $> \%35$. | RapidFuzz $\ge \%90$ + Unicode/Türkçe normalizasyon + lig/takım/yaş ($\pm 1$)/mevki çapraz kontrolü + `KNNImputer`. | `IterativeImputer` karşılaştırmalı deneyi (%15 yapay maskeleme); daha düşük RMSE/MAE veren yöntem seçilir. $> \%40$ eksik sütunlar dışlanır veya eksik bayrağı eklenir. | 100 rastgele eşleştirme denetiminde precision $\ge \%98$; `imputation_benchmark.csv` ile kazanan kanıtlı. |
| **R3** *(TÜBİTAK Kayıt 3)* | **Aşırı Öğrenme ve Model Performans Riski** (sağa çarpık değer dağılımı, $R^2 < 0.80$) | İzlemede | Holdout $R^2 < 0.80$ veya $|R^2_{\text{CV}} - R^2_{\text{test}}| > 0.04$. | $Y_i = \ln(V_i)$ dönüşümü, %80/%20 stratified split, 5-Fold CV, CatBoost/XGBoost/LightGBM + Optuna L1/L2 düzenlileştirme. | Domain öznitelik mühendisliği (mevki×yaş, $\text{yaş}^2$, lig katsayısı, kalan sözleşme, CA/PA gelişim farkı) + Stacking Ensemble. **Hedef sızıntısı kesinlikle yasak.** | Holdout $R^2 \ge 0.80$, $|\Delta R^2| \le 0.04$, Diebold-Mariano & Wilcoxon $p < 0.01$. |
| **R4** *(TÜBİTAK Kayıt 4)* | **Optimizasyonda Çözümsüzlük / Infeasibility Riski** (aşırı sıkı bütçe/yaş/yabancı kuralları) | İzlemede | Katı ILP çözücünün `Infeasible` dönmesi. | Katı 6-kısıtlı 0-1 ILP (PuLP CBC + OR-Tools). | Otomatik 2. aşama ceza terimli gevşek (slack) değişkenler ($s_{\text{bütçe}}, s_{\text{yaş}}, s_{\text{perf}}, s_{\text{yabancı}} \ge 0$); ihlal raporu ve en yakın geçerli kadro önerisi. | 3+ stres testinde %0 çökme; `status="feasible_with_slack"` + eksiksiz slack ayrıştırma testi PASS. |
| **R5** *(CEO Ek)* | **Hedef Sızıntısı (Target Leakage) Riski** (`value_eur`, `release_clause` vb. değişkenlerin sızması) | Önleyici Kontrol | Yasaklı sütunların model girdisinde yer alması veya CV dışı fit. | `LEAKAGE_BLACKLIST` sabit listesi ve `Pipeline` zorunluluğu. | Otomatik `tests/test_no_leakage.py` denetimi ve korelasyon/permütasyon sızıntı taraması. | `test_no_leakage.py` %100 PASS; yasaklı sütun sayısı $= 0$. |
| **R6** *(CEO Ek)* | **Mevki Yanlılığı ve Taktik Gerçekçilik Riski** (`xG+xA`'nın GK/DEF oyuncularını ezmesi) | Önleyici Kontrol | Savunma/kaleci skorlarının sistematik düşük kalması veya hatalı alt-mevki yerleşimi. | Futbol Uzmanı tasarımı `perf_score_0_100` + alt-mevki diziliş slotları. | `xG+xA` vs `perf_score_0_100` ablasyon deneyiyle bilimsel ispat ve CFO kadro denetimi. | `objective_ablation.csv` + CFO taktik denetim imzası (`03_squad_tactical_audit.md`). |

---

## 4. Çapraz Ekip Devir Sözleşmeleri (Cross-Team Handoff Contracts)

Üretim boru hatları kodlanmadan önce üç teknik lider aşağıdaki **5 arayüz sözleşmesini** imzalanmış standart olarak uygular:

### Sözleşme C1 — Ana Veri Seti Şeması (`Software Engineer` $\leftrightarrow$ `Statistician` + `Football Expert`)
- **Dosyalar:** `data/processed/master_players_900.parquet`, `data/processed/master_players_500.parquet`, `data/processed/historical_valuations.parquet`.
- **Zorunlu Sütunlar:**
  - Kimlik & Bağlam: `player_id` (benzersiz int/str), `player_name`, `club_name`, `league_code` $\in \{\text{ENG1}, \text{ESP1}, \text{GER1}, \text{ITA1}, \text{FRA1}, \text{TR1}\}$, `league_name`, `season`, `nationality`, `is_foreign_tr` (bool: TFF yabancı statüsü), `age` (float), `height_cm`, `preferred_foot`.
  - Mevki: `position_group` $\in \{\text{GK}, \text{DEF}, \text{MID}, \text{FWD}\}$, `sub_position` $\in \{\text{GK}, \text{CB}, \text{LB}, \text{RB}, \text{CDM}, \text{CM}, \text{CAM}, \text{LW}, \text{RW}, \text{ST}\}$.
  - Süre & Finansal: `minutes_played`, `matches_played`, `market_value_eur` ($V_i > 0$), `log_market_value` ($Y_i = \ln(V_i)$), `annual_wage_eur` ($W_i \ge 0$), `wage_source` (`"observed_sofifa"` / `"imputed"` / `"not_available"`), `contract_months_left`.
  - Performans (Per-90) & Yetenek: `goals_per90`, `assists_per90`, `xg_per90`, `xa_per90`, `xg_xa_per90`, mevcut progresif pas/taşıma/savunma/kaleci Per-90 sütunları + SoFIFA `overall`, `potential`, `potential_gap` ve alt yetenek puanları (35+ teknik/fiziksel/zihinsel öznitelik).
- **Kesin Yasaklı Sızıntı Listesi (`LEAKAGE_BLACKLIST`):** `market_value_eur`, `log_market_value`, `sofifa_value_eur`, `release_clause_eur`, `highest_market_value_eur`, `last_transfer_fee_eur`, `annual_wage_eur` *(not: `annual_wage_eur` yalnızca 0-1 ILP maliyet kalemi $W_i$ için taşınır; ana değerleme regresyonuna GİRMEZ)*.

### Sözleşme C2 — Mevkiye Kalibre Performans İndeksi (`Football Expert` $\rightarrow$ `Statistician` + `Software Engineer`)
- **Teslimat:** `docs/company/football_expert/01_domain_and_metrics_spec.md`
- **İçerik:** (1) 4 ana mevki (`GK`, `DEF`, `MID`, `FWD`) için açık ağırlıklı `perf_score_0_100` formülü, (2) 5 diziliş (4-3-3, 4-2-3-1, 3-5-2, 4-4-2, 3-4-3) + 25 kişilik kadro için hem ana mevki hem alt-mevki slot haritası, (3) TFF 2024/25–2025/26 yabancı kuralı ve UEFA FSR bütçe parametre rehberi, (4) Slayt 12 vaka oyuncuları (`Jack Grealish`, `Cengiz Ünder`, `Youssef En-Nesyri`) için beklenen domain denetim soruları.
- **İstatistiksel Kalibrasyon Kuralı:** `perf_score_0_100`, her mevki grubu içinde aykırı değer kırpılarak (winsorization %1–%99) `[0, 100]` aralığına ölçeklenir; böylece hiçbir mevki diğerini yapısal olarak bastırmaz.

### Sözleşme C3 — Tahmin, Anomali ve SHAP Artefaktları (`Statistician` $\rightarrow$ `Software Engineer`)
- **Dosyalar:** `data/processed/scored_players_900.parquet`, `data/processed/scored_players_500.parquet`, `models/metrics_summary.json`, `models/shap_values_900.parquet`, `models/shap_position_summary.json`.
- **Zorunlu Çıktı Sütunları (`scored_players_*.parquet`):** `player_id`, `y_true`, `y_pred_oof`, `duan_smearing_factor`, `fair_value_eur` ($\hat{V}_i$), `value_gap_eur` ($\Delta V_i$), `fark_log` ($\text{Fark}_i$), `value_gap_pct`, `ci_low_eur`, `ci_high_eur`, `anomaly_label` (`"Fırsat"`, `"Adil"`, `"Şişkin"`), `perf_score_0_100`, `perf_norm`, `fark_norm`, `xg_xa_norm`.
- **Kural:** Optimizasyon ve UI yalnızca OOF/holdout tahminlerini tüketir; in-sample tahmin kesinlikle yazılmaz.

### Sözleşme C4 — Optimizasyon Arayüzü (`Software Engineer` $\leftrightarrow$ `Football Expert`)
- **Girdi (`OptimizationConfig`):** `mode` (`"anomaly_only"` | `"combined"` | `"ablation_xg_xa"`), `solver` (`"pulp"` | `"ortools"`), `cost_basis` (`"value_only"` | `"value_plus_wage"`), `budget_max_eur`, `formation`, `squad_size`, `max_avg_age`, `min_avg_perf`, `max_foreign`, `w1_perf`, `w2_fark`, `league_filter`, `use_subposition_slots`, `allow_slack_fallback`.
- **Çıktı (`OptimizationResult`):** `status` (`"optimal"` | `"feasible_with_slack"` | `"infeasible"`), `solver_name`, `solve_time_sec`, `objective_value`, `selected_players_df`, `total_cost_eur`, `total_market_value_eur`, `total_fair_value_eur`, `total_value_gap_eur`, `avg_age`, `avg_perf`, `foreign_count`, `slacks` (dict), `slot_assignments` (dict).

### Sözleşme C5 — Yayın Artefaktları ve Tek Gerçek Kaynağı (`Tüm Ekip` $\rightarrow$ `CEO`)
- Tüm makale tabloları `reports/tables/*.csv`, tüm makale grafikleri 300-DPI `reports/figures/*.png` olarak kodla tekrarlanabilir biçimde üretilir.
- Gate 1–4 tamamlanmadan bilimsel makale metnine sayısal sonuç yazılmaz.

---

## 5. Faz 0 $\rightarrow$ Faz 1 Başlatma Direktifleri

1. **Futbol Uzmanı (`football_expert`):** Sözleşme C2'yi (`docs/company/football_expert/01_domain_and_metrics_spec.md`) derhal teslim edecektir (4-mevki `perf_score_0_100` formülü, diziliş/alt-mevki slotları, TFF yabancı kuralı, vaka denetim ölçütleri).
2. **Yazılımcı (`software_engineer`):** Risk-1 B Planını derhal aktive ederek açık kaynak Big-5 + Süper Lig istatistik veri katmanını tamamlayacak, `src/data/` ETL + RapidFuzz ($\ge \%90$) + `KNNImputer` vs `IterativeImputer` karşılaştırmalı boru hattını Sözleşme C1 şemasına göre kuracak ve Gate 1 kanıt paketini sunacaktır.
3. **İstatistikçi (`statistician`):** Sözleşme C1 ve C2 kilitlenirken sıfır sızıntılı deney tasarımını (`docs/company/statistician/01_methodology_plan.md`) hazırlayacak; Gate 1 onayı gelir gelmez `src/models/` eğitim, Optuna HPO, Duan smearing, Conformal, Zamansal Backtest ve 4-mevki SHAP boru hattını başlatacaktır.

---
*İmza: **CEO & Program Direktörü**, DEÜ Football Economics Labs — Phase 0 Tüzüğü Yürürlüktedir.*
