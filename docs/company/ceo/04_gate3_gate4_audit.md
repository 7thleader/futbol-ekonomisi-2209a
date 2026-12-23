# DEÜ Football Economics Labs — Gate 3 (`G3-OPT`) & Gate 4 (`G4-UI-QA`) Birleşik Bağımsız CEO Denetimi ve Faz 5 Bilimsel Makale Direktifi

**Belge Kodu:** `CEO-GATE3-4-AUDIT-04`  
**Tarih:** 23 Aralık 2026  
**Denetleyen:** CEO & Program Direktörü — DEÜ Football Economics Labs  
**Denetlenen Fazlar:** Aşama 3 (`src/optimization/`, `scripts/run_stage3_experiments.py`) ve Aşama 4 (`app/`, `tests/test_app_smoke.py`) + Gate 2 Açık Aksiyon Kapanışları  
**Nihai Kapı Kararları:**
- **Gate 3 (`G3-OPT` — İkili Çözücü 0-1 ILP & Duyarlılık):** ✅ **APPROVED (TAM ONAY)**
- **Gate 4 (`G4-UI-QA` — Etkileşimli Karar Destek Arayüzü & QA):** ✅ **APPROVED (TAM ONAY)**
- **Gate 1 & Gate 2 Açık Koşulları (`COND-G1-04/05`, `FIX-G2-01/02/04`):** ✅ **KAPATILDI (DOĞRULANDI)**

---

## 1. Yönetici Özeti ve Bağımsız Doğrulama Kapsamı

Yazılım Mühendisliği (`ENG-OPT-001` ve `04_stage3_and_ui_verification_report.md`), Baş İstatistikçi (Gate 2 hassasiyet kapanışları) ve Futbol Uzmanı (`FE-AUDIT-02`: `03_anomaly_and_case_study_audit.md`) tarafından teslim edilen tüm kanıt paketleri, CEO tarafından doğrudan birincil tablo/JSON artefaktları (`solver_equivalence.csv`, `pareto_sensitivity.csv`, `tff_policy_counterfactual.csv`, `objective_ablation.csv`, `infeasibility_stress_tests.csv`, `club_archetype_squads.json`), uygulama kaynak kodu (`app/main.py`, `app/tabs/*.py`), tüm 300-DPI yayın grafikleri (`fig05`, `fig07`, `fig08`, `fig09`) ve bağımsız **tam depo regresyon testi** (`pytest -v`: **46 / 46 PASSED in 51.68s**, sıfır hata, sıfır Streamlit uyarısı) üzerinden denetlenmiştir.

**Yönetici Değerlendirmesi:** Projenin tüm teknik bileşenleri — gerçek çok kaynaklı veri boru hattı (`src/data/`), sıfır sızıntılı istatistiksel değerleme + Conformal + Zamansal Backtest + LMDI Euro-SHAP motoru (`src/models/`), Hoffman–Kruskal Tam Tekmodüler (TU) dört çözücü eşdeğerlikli 0-1 ILP optimizasyon motoru (`src/optimization/`) ve Canva Slayt 17 estetiğine sadık 5 sekmeli canlı Streamlit + `mplsoccer` Karar Destek Sistemi (`app/`) — **eksiksiz, tekrarlanabilir ve %100 gerçek veri üzerinde doğrulanmış** biçimde tamamlanmıştır. Şirket artık **Faz 5: Yayınlanabilir Bilimsel Makale (`reports/bilimsel_makale.md` & `.docx`)** aşamasına geçmeye tamamen hazırdır.

---

## 2. Önceki Faz Açık Aksiyonlarının Kapanış Doğrulaması

| Aksiyon Kodu | Açık Madde | Bağımsız Doğrulama Kanıtı | Durum |
| :--- | :--- | :--- | :---: |
| **`FIX-G2-01`** | `02_modeling_and_xai_report.md` içinde Optuna denemelerinin `60 → 50` düzeltilmesi | `Select-String` taraması: sıfır `60t / 60 trials` kaldı; tüm tablo ve özetler **`50 Optuna TPE trials`** (`CB 31/19`, `XGB 45/5`, `LGBM 44/6`) ile tam senkron. | **CLOSED** |
| **`FIX-G2-02`** | `fig05` başlığındaki `Log < 1.1e-05, Euro < €0.00` yazım düzeltmesi | `fig05_shap_global_and_by_position.png` görsel incelendi: **`(Toplamsallık Hatası: Log ≤ 1.2×10⁻⁵ [1.14e-05], Euro ≈ €0.00 [2.98e-08])`** — matematiksel olarak kusursuz. | **CLOSED** |
| **`FIX-G2-04`** | Futbol Uzmanı Aşama 2 vaka ve liderlik tablosu domain denetimi | `docs/company/football_expert/03_anomaly_and_case_study_audit.md` (`FE-AUDIT-02`, 30.4 KB) teslim edildi — **STRONG PASS** (Slayt 12 üçlüsü + TR1/Big-5 2026 gerçekleşen kanıtları + GK negatif taban kayması yorumu dahil). | **CLOSED** |
| **`COND-G1-04`** | `annual_wage_eur` UEFA proksisi şeffaflığı ve çift maliyet modu | `app/main.py` (`L115–121`), `app/tabs/tab_optimizer.py` (`L77, L256, L269`), `app/tabs/tab_methodology.py` (`L76`) doğrulandı: her ekranda *"UEFA Lig-Bazlı Tahmini Brüt Yıllık Maaş Proksisi"* dipnotlu ve `transfer_only` / `transfer_plus_wage` çift modlu. | **CLOSED** |
| **`COND-G1-05`** | `02_data_pipeline_report.md` `perf_score_0_100` ortalamalarının senkronu | `02_data_pipeline_report.md` (`L53`) doğrulandı: `GK: 60.38, DEF: 55.79, MID: 51.84, FWD: 50.28` (`dataset_summary.json` ile bire bir). *(Ham provenansın `provenance_manifest.json` + `supplement_manifest.json` çift dosyası makalenin Veri Erişilebilirliği bölümünde birlikte atıflanacaktır.)* | **CLOSED** |

---

## 3. Gate 3 (`G3-OPT`) Kabul Kriterleri Denetim Matrisi

| Kriter ID | Tüzük Eşiği (`01_charter_and_gates.md`) | Bağımsız Doğrulanan Gerçek Artefakt Sonucu | Durum |
| :--- | :--- | :--- | :---: |
| **`G3.1` İkili & Dörtlü Çözücü Eşdeğerliği** | $\ge 10$ senaryoda $|Z_{\text{PuLP}} - Z_{\text{OR-Tools}}| \le 10^{-5}$. | `solver_equivalence.csv`: **12 / 12 senaryo `OPTIMAL`**, **`abs_diff = 0.0`**, **`Jaccard = 1.00`** (5 diziliş + 25 kişilik kadro + 3/5'li transfer paketi + Mod A/B/B0 + tüm TFF kuralları). Ek bağımsız **4-Çözücü Eşdeğerlik Kanıtı** (`4-3-3, €80M`): PuLP CBC, OR-Tools CBC, SCIP ve HiGHS'in dördü de 10 ondalıkta özdeş **`8.2697391336`** buldu. **Hoffman–Kruskal TU** ikili-parçalı rol akışı reformülasyonu doğrulandı. | **STRONG PASS** |
| **`G3.2` 6+1 Kısıt Bütünlüğü & Hız** | Normal senaryolarda $s_k = 0$; çözüm süresi $\le 3.0$ sn. | Tüm 12 standart senaryoda `strict_feasible = True` ($s_k \equiv 0$). Çözüm süreleri **`66.7 ms – 1,277.5 ms`** (25 kişilik TFF `12+2` kadrosu dahil tümü $\le 1.28$ sn $\ll 3.0$ sn). 6 kulüp arketipi kadrosunun tamamı `6/6 OPTIMAL`. | **STRONG PASS** |
| **`G3.3` Infeasibility / Slack B Planı Stres Testi** | $\ge 3$ imkânsız senaryoda çökmeden `feasible_with_slack` + Türkçe tanı. | `infeasibility_stress_tests.csv`: **4 / 4 stres testi** (`€3M` bütçe, `19.0` yaş, `98.5` perf, Big-5'te `0` yabancı) çökmeden **`OPTIMAL_WITH_SLACK`** döndü; ikili çözücü eşdeğerliği `≤ 6.82e-13`; her ihlal edilen kısıt Türkçe olarak (`SlackViolation`) ve sayısal öneriyle raporlandı. | **STRONG PASS** |
| **`G3.4` Greedy Kıyaslaması & `xG+xA` Ablasyonu** | ILP $\ge$ Greedy ($\ge \%5$ / kesin baskınlık) + `xG+xA` ablasyonu. | `pareto_sensitivity.csv`: **10 / 10 bütçe noktasında (€15M–€250M) kesin ILP baskınlığı** (`+11.92%`–`+36.11%` değer-yoğunluğu açgözlüye karşı [kalite tabanı ihlali `26.75 < 55`]; `+3.48%`–`+410.27%` Slayt 14 en-yüksek-puan açgözlüye karşı). `objective_ablation.csv`: Ham `xG+xA` (Mod B0) **Kaleciyi `64.67 → 35.53` (`-29.1 puan`)** ve **Defansı `64.67 → 37.31` (`-27.4 puan`)** çökertirken `∑ΔV`'yi `€69.24M → €45.85M` düşürdü; `perf_score_0_100` (Mod B) tüm 4 hatta (`64.7 / 64.7 / 66.0 / 59.6`) denge sağladı. | **STRONG PASS** |
| **`G3.5` Pareto, Ağırlık & TFF Karşı-Olgusal Analiz** | $\ge 8$ bütçe $\times$ 11 ağırlık Pareto + TFF gölge maliyeti. | 10 bütçe Pareto (`Z*: 7.0864 → 8.6180`, `∑ΔV: +€13.05M → +€162.72M`), 11 ağırlık $(w_1 \in [0,1])$ ödünleşimi (`w1=0.5`: tepe arbitrajın `%91`'ini koruyarak `+8.9` perf artışı). `tff_policy_counterfactual.csv`: 25 kişilik kadroda (`€145M`) 14 yabancı sınırı **`-5.52%` gölge maliyet (`-€51.60M` net fırsat kaybı)** yaratırken, **TFF 2025–26 `12+2` U23 alt-kotası ek `%0.00` marjinal gölge maliyet** getirdi (optimal Moneyball kadrosu doğal olarak 3 U23 yabancı seçti: `11 ≤ 12`). | **STRONG PASS** |
| **`G3.6` Taktik Gerçekçilik & Görsel Doğrulama** | Doğal slot yerleşimi + 300-DPI şekiller + taktik denetim. | `fig07`, `fig08`, `fig09` CEO tarafından piksel düzeyinde incelendi: sıfır metin/kart çakışması, temiz Türkçe tipografi, doğal rol eşleşmeleri (`fig09`: `Lucas Torreira RDM`, `D. Rodríguez LDM`, `Kamory Doumbia AM`, `Neco Williams RB`, `A. Bardakcı LCB`). **Önemli CEO/OR Gözlemi (Makale Böl. 6'da İşlenecek):** Ortalama performans tabanı ($\frac{1}{K}\sum Q_i \ge \bar{Q}_{\min}$) altında yabancı kotası sıkılaştığında ILP'nin **Barbell (Yıldız + Düşük Maliyetli U23 Yerli) tahsisi** yaptığı (örn. `Üç Büyükler €80M`'de `A. Bardakcı [P:91]` + `Burhan Ersoy [TR, 22y, P:29.3, €0.2M, Fark=+1.37]` ile bütçeyi `Torreira/Neco Williams/Dybala`'ya kaydırması) saptanmıştır — bu gerçekçi yöneylem bulgusu makalede **bireysel oyuncu tabanı ($Q_i \ge Q_{\text{indiv\_min}}$)** genişletmesini motive eden yüksek değerli yönetimsel katkı olarak tartışılacaktır. | **PASS** *(Makale Böl. 6 Notu)* |

---

## 4. Gate 4 (`G4-UI-QA`) Kabul Kriterleri Denetim Matrisi

| Kriter ID | Tüzük Eşiği | Bağımsız Doğrulanan Gerçek Sonuç | Durum |
| :--- | :--- | :--- | :---: |
| **`G4.1` Canva Slayt 17 Sadakati & 5 Sekme** | Koyu tema, sol kontrol paneli, `mplsoccer` saha, KPI kartları, SHAP + Pareto + 5 sekme. | `app/main.py`, `app/pitch_viz.py`, `app/tabs/*.py`, `.streamlit/config.toml` doğrulandı: koyu spor analitiği teması, kulüp arketipi ön ayarları, 900m/500m havuz seçici, 6+1 kısıt kontrolü, oyuncu sabitleme (`x_i=1 / x_i=0`), 3 amaç modu, çift maliyet modu, ikili çözücü doğrulama, `mplsoccer` koyu zümrüt saha, radar, LMDI €M SHAP şelalesi ve 5 tam sekme. | **STRONG PASS** |
| **`G4.2` Canlı Artefakt Bağlantısı** | %100 gerçek veri/model/çözücü bağlantısı; sahte hardcoded sonuç $= 0$. | `test_app_smoke.py` + kod denetimi: `players_scored_900min/500min.parquet`, `shap_values_*.parquet`, `reports/tables/*` ve canlı `SquadOptimizer` çağrıları bağlı; sabit kodlanmış sahte sonuç $= 0$. `COND-G1-04` UEFA maaş proksisi tüm arayüzde şeffaf etiketli. | **STRONG PASS** |
| **`G4.3` Infeasible Slack & Dinamik Geçiş UX** | Sıkı kısıtta çökmeme + Türkçe uyarı banner'ı + 25 kişilik geçiş. | Headless `AppTest`: `B=€5M, Yaş≤20.5, Perf≥85` senaryosunda sıfır hata, Türkçe `ESNEK SLACK` uyarı banner'ı doğrulandı; `25-man-squad` geçişi otomatik bütçe/indeks sıfırlamasıyla temiz çalıştı. Canlı HTTP sunucu testi: `GET /_stcore/health → HTTP 200 'ok'` (3.03 sn). | **STRONG PASS** |
| **`G4.4` Tam Otomatik QA Paketi** | `pytest` %100 PASS (0 hata, 0 skip, 0 Streamlit uyarısı). | CEO bağımsız tam depo koşusu (`pytest -v`): **`46 / 46 PASSED` (51.68 sn)** — `test_data_pipeline.py` (8), `test_model_artifacts.py` (18), `test_optimization_engine.py` (16), `test_app_smoke.py` (4). Sıfır Streamlit deprecation uyarısı *(yalnızca OR-Tools C++ SWIG Python 3.12 dahili import uyarısı)*. | **STRONG PASS** |

---

## 5. Faz 5 Direktifi — Yayınlanabilir Bilimsel Makale Mimarisi (`G5-PAPER`)

**Hedef Çıktılar:**
1. `reports/bilimsel_makale.md` — Tam akademik Türkçe makale + İngilizce Title/Abstract/Keywords + LaTeX denklemleri + tüm 9 yüksek çözünürlüklü 300-DPI grafik gömülü (`reports/figures/fig01..fig09.png`).
2. `reports/bilimsel_makale.docx` — Dergi/TÜBİTAK başvurusuna hazır, biçimlendirilmiş tablo, denklem, başlık hiyerarşisi ve gömülü 300-DPI görseller içeren profesyonel Word belgesi (`python-docx` ile üretilmiş).

### Zorunlu Makale Yapısı (9 Bölüm) ve Tek Gerçek Kaynağı Haritası

| Bölüm | Başlık | Zorunlu İçerik, Tablo & Şekiller | Birincil Kaynak Artefaktı |
| :--- | :--- | :--- | :--- |
| **Ön Kısım** | **Başlık, Yazarlar, Türkçe Özet & English Abstract** | Proje başlığı (DEÜ — Kemal Gezgin, Bilal Asıltaş, Özgür Danışman), 250–300 kelimelik yapılandırılmış Türkçe Özet + 5 Anahtar Kelime + tam karşılık İngilizce Title / Abstract / Keywords. | Tüm faz özetleri |
| **Bölüm 1** | **1. Giriş** | Futbol ekonomisinde sürdürülebilirlik, Süper Lig finansal baskıları (kur, TFF harcama limitleri, UEFA FSR), Moneyball köprüsü, değerleme ile kadro optimizasyonu arasındaki literatür kopukluğu, *Predict-then-Optimize* çerçevesi ve 4 araştırma sorusu. | `tubitak_son_hali.txt`, `01_domain_and_tactical_spec.md` |
| **Bölüm 2** | **2. Literatür Taraması** | (2.1) Makine öğrenmesiyle piyasa değeri tahmini & XAI, (2.2) Yöneylem araştırması ve kadro optimizasyonu, (2.3) **Tablo 1: Literatür Karşılaştırma Matrisi** (TÜBİTAK'taki 13 temel referansın tamamı vs. bu çalışmanın 6 özgün katkısı). | 13 TÜBİTAK referansı + ek istatistiksel literatür |
| **Bölüm 3** | **3. Veri Seti, Çok Kaynaklı Eşleştirme ve Öznitelik Mühendisliği** | 3 gerçek açık kaynak katmanı (`provenance_manifest.json` + `supplement_manifest.json` SHA-256), Risk-1 B Planı, CONSORT akışı (`900m` $N=1.848$, `500m` $N=2.229$, zamansal panel $5.825$), RapidFuzz $\ge\%90$ telemetrisi (`%93.45` FC25, `%98.00` FBref, `0/100` yanlış pozitif), hedef log dönüşümü ($G_1: 3.52 \rightarrow -0.26$, Box–Cox $\hat{\lambda}=0.0751$, **Şekil 1**), sıfır-sızıntı duvarı (`StrictCausal_128`, `COND-G1-03`), `KNN` vs `IterativeImputer` rejim ayrışması (**Tablo 2**), `perf_score_0_100` ve UEFA maaş proksisi (`COND-G1-04`). | `dataset_summary.json`, `entity_resolution_telemetry.json`, `imputation_benchmark.csv`, `fig01` |
| **Bölüm 4** | **4. Metodoloji** | (4.1) Sıfır sızıntılı 80/20 + 5-Fold CV + 10-Fold OOF, 9 model, **50 Optuna TPE denemesi**, (4.2) Jensen eşitsizliği & Duan (1983) smearing + Manning (1998) + Yerel Ağırlıklı %90 Conformal Prediction, (4.3) Exact OOF TreeSHAP + LMDI Euro-SHAP köprüsü, (4.4) Birleşik 6+1 Kısıtlı 0-1 ILP (Mod A / B / B0, doğrusallaştırılmış yaş, TFF `12+2` U23 kısıtı, **Hoffman–Kruskal TU akış reformülasyonu**, iki aşamalı elastik slack B Planı, PuLP + OR-Tools ikili doğrulama). | `01_statistical_protocol.md`, `03_optimization_design_report.md` |
| **Bölüm 5** | **5. Deneysel Bulgular** | (5.1) 9 model kıyası + Bootstrap %95 GA + Wilcoxon & DM-HLN (hem ham hem 36-çift Holm!) + 4 katmanlı ablasyon (**Tablo 3, Şekil 2**), (5.2) Duan smearing, Breusch–Pagan/White, `TR1` kalibrasyon eşitliği (`COND-G1-02`), Conformal OOF (`%89.99`/`%90.09`) & Holdout (`%86.49`) (**Tablo 4, Şekil 3**), (5.3) Zamansal Moneyball backtest (`2021–23` $N=5.406$ + `2024–25→2026` $N=1.633$, $\hat{\beta}\approx 0.15$, **Tablo 5, Şekil 4**), (5.4) 4-mevkili TreeSHAP (**GK negatif taban kayması `FIX-G2-03` açıklamalı!**, **Tablo 6, Şekil 5**), (5.5) İkili/dörtlü çözücü eşdeğerliği, Pareto & Açgözlü tuzaklar, $(w_1,w_2)$ ödünleşimi, TFF gölge maliyeti (`12+2` = `%0.00` ek maliyet), `xG+xA` ablasyonu ve 4 stres testi (**Tablo 7–8, Şekil 7–8**). | `model_benchmarks.json`, `significance_tests.csv`, `residuals_diagnostics.json`, `temporal_backtest.json`, `shap_global_by_position.json`, `solver_equivalence.csv`, `pareto_sensitivity.csv`, `tff_policy_counterfactual.csv`, `objective_ablation.csv`, `infeasibility_stress_tests.csv`, `fig02–05, fig07–08` |
| **Bölüm 6** | **6. Gerçek Vaka Çalışmaları, Taktik Kadro Analizi ve Karar Destek Sistemi** | (6.1) Slayt 12 üçlüsü (`Grealish`, `Ünder`, `En-Nesyri` — bilimsel dürüstlük analizi) + Süper Lig patlayan fırsatlar (`Barış Alper`, `Miroshi`, `Cher Ndour`, `Batagov`) & çöken şişkin tuzaklar (`Fred`, `Amrabat`, `Al-Musrati`, `Škriniar`) (**Şekil 6**), (6.2) 6 Kulüp Bütçe Arketipi (**Tablo 9**, exact `w1/w2` belirterek!), Üç Büyükler `€80M 4-2-3-1` saha dizilişi (**Şekil 9**) ve **Barbell Tahsis Bulgusu** (ortalama taban vs. bireysel oyuncu tabanı önerisi), (6.3) 5 sekmeli Streamlit + `mplsoccer` Karar Destek Sistemi özeti. | `case_studies_scored.json`, `03_anomaly_and_case_study_audit.md`, `club_archetype_squads.json`, `fig06`, `fig09` |
| **Bölüm 7** | **7. Tartışma, Kısıtlar ve Politika Önerileri** | Türk kulüpleri için somut transfer stratejisi (`Fark > 0` × `Yaş ≤ 25` sermaye kazancı vs. 27+ sportif verimlilik), TFF `12+2` düzenleme politika çıkarımı, **6 şeffaf kısıt** (`TR1` FBref yokluğu, `annual_wage_eur` UEFA proksisi, 2026 dökümü sözleşme kesilmesi, `has_fc25` eksikliği / €180M+ büzülme, tek-sezon kesitsel varyans & ekzojen `SA1` çıkışı, bireysel performans tabanı gereksinimi). | `02_gate1_audit.md`, `03_gate2_audit.md`, `03_anomaly_and_case_study_audit.md` |
| **Bölüm 8** | **8. Sonuç ve Gelecek Çalışmalar** | Temel bilimsel ve pratik kazanımlar; çok dönemli dinamik transfer optimizasyonu, sakatlık riski/uygunluk olasılığı ve bireysel starter tabanı gelecek çalışma yol haritası. | Tüm raporlar |
| **Bölüm 9** | **9. Kaynakça** | **TÜBİTAK'taki 13 referansın tamamı** + metodolojik ek referanslar (Duan 1983; Manning 1998; Diebold & Mariano 1995; Harvey, Leybourne & Newbold 1997; Lei vd. 2018; Romano vd. 2019; Hoffman & Kruskal 1956; Ang 2004). **Sıfır öksüz atıf!** | `tubitak_son_hali.txt` + protokol referansları |

### Faz 5 Görev ve Hakemlik Akışı
1. **Bilimsel Makale Yazımı (`statistician` + `football_expert` + `software_engineer` iş birliği):** `reports/bilimsel_makale.md` tam akademik metin + otomatik DOCX oluşturucu betik (`scripts/build_paper_docx.py` $\rightarrow$ `reports/bilimsel_makale.docx`).
2. **Sıfır Tutarsızlık Kuralı:** Makaledeki her tablo ve sayı doğrudan `reports/tables/*` dosyalarıyla bire bir örtüşmelidir; `club_archetype_squads.json` (`w1/w2` özel ağırlıklar) ile `solver_equivalence.csv` (`w1=w2=0.50` referanslar) arasındaki parametre farkı tablo dipnotlarında açıkça belirtilmelidir.
3. **Gate 5 (`G5-PAPER`) CEO Nihai Hakem Denetimi:** Makale ve DOCX teslim edildiğinde CEO tarafından sayısal çapraz kontrol, 13+ kaynakça eksiksizliği, 9 şekil gömülme doğrulaması ve nihai yayın onayı (`05_final_gate5_paper_audit.md`) gerçekleştirilecektir.

---
*İmza: **CEO & Program Direktörü**, DEÜ Football Economics Labs — Gate 3 & Gate 4 Onaylandı; Faz 5 Bilimsel Makale Üretimi Başlatılmıştır (23.12.2026).*
