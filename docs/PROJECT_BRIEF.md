# DEÜ Football Economics Labs — TÜBİTAK 2209-A Proje Brifingi & Şirket Tüzüğü

## 1. Proje Kimliği
- **Proje Başlığı:** Futbol Ekonomisinde Sürdürülebilirlik: Finansal Anomali Tespiti, Açıklanabilir Yapay Zeka (SHAP) ve 0-1 Tam Sayılı Doğrusal Programlama ile Optimum Bütçe ve Kadro Planlaması
- **Kurum / Program:** Dokuz Eylül Üniversitesi — TÜBİTAK 2209-A Üniversite Öğrencileri Araştırma Projeleri Destekleme Programı
- **Araştırma Ekibi:** Kemal Gezgin, Bilal Asıltaş, Özgür Danışman
- **Proje Kök Dizini:** `C:\Users\kgezg\.gemini\antigravity\scratch\futbol-ekonomisi-2209a`
- **Python Ortamı:** `C:\Users\kgezg\.gemini\antigravity\scratch\futbol-ekonomisi-2209a\.venv\Scripts\python.exe` (Python 3.12.13)
- **Kaynak Dokümanlar:**
  - Canva Sunumu (`DAHdi1fpCVM`, 18 slayt): Vizyon, Moneyball köprüsü, 4 aşamalı sistem mimarisi, vaka çalışmaları (Jack Grealish, Cengiz Ünder, Youssef En-Nesyri), SHAP örneği, 0-1 ILP amaç fonksiyonu (Slayt 15), 5 temel kadro kısıtı (Slayt 16), Streamlit + mplsoccer arayüz maketi (Slayt 17).
  - Tam TÜBİTAK 2209-A Öneri Metni (`C:\Users\kgezg\.gemini\antigravity\scratch\tubitak_son_hali.txt`): Metodoloji, 13 akademik kaynakça, veri seti kapsamı (Avrupa'nın 5 büyük ligi + Trendyol Süper Lig, ≥900 dk birincil, ≥500 dk duyarlılık), RapidFuzz %90+ eşleştirme, KNNImputer vs IterativeImputer, %80/%20 bölme + 5-Fold CV, hedef $R^2 \ge 0.80$, PuLP + Google OR-Tools ikili çözücü, gevşek (slack) değişkenler.

## 2. Şirket Organizasyonu (4 Ajan)
1. **CEO (`ceo`)**: Genel süreç yönetimi, faz kapıları (Phase Gates), risk yönetimi, çapraz denetim, kalite güvencesi, nihai onay. Sahiplik: `docs/company/ceo/`.
2. **Veri Analisti & İstatistikçi (`statistician`)**: İstatistiksel metodoloji, kayıp veri deneyi (KNNImputer vs IterativeImputer), hedef dönüşüm ve Duan smearing yanlılık düzeltmesi, sıfır sızıntılı (zero-leakage) 5-Fold CV + %20 holdout test, OLS/Ridge/Lasso/ElasticNet + CatBoost/XGBoost/LightGBM (Optuna HPO) + Stacking, Bootstrap %95 GA, Wilcoxon/Diebold-Mariano testleri, artık tanıları, conformal tahmin aralıkları, zamansal (temporal) Moneyball geriye dönük doğrulaması (backtest), 4-mevkili SHAP analizi, akademik grafikler/tablolar. Sahiplik: `src/models/`, `analysis/`, `reports/figures/`, `reports/tables/`, `docs/company/statistician/`.
3. **Futbol Uzmanı (`football_expert`)**: Futbol ekonomisi ve saha içi gerçekçilik, TFF harcama limitleri & yabancı kontenjanı, UEFA FSR, mevkiye özgü yaş-değer eğrileri, mevkiye kalibre edilmiş performans indeksi (`perf_score_0_100`) tasarımı + `xG+xA` ablasyon yorumu, taktik dizilişler (4-3-3, 4-2-3-1, 3-5-2, 4-4-2, 3-4-3, 25 kişilik kadro) ve alt mevki slotları, gerçek oyuncu vaka denetimleri (Jack Grealish, Cengiz Ünder, Youssef En-Nesyri, Süper Lig ve Big-5 fırsat oyuncuları), ILP kadro taktik gerçekçilik denetimi. Sahiplik: `docs/company/football_expert/`.
4. **Yazılımcı (`software_engineer`)**: Modüler Python 3.12 yazılım mimarisi (`src/data/`, `src/optimization/`, `app/`, `tests/`, `scripts/`), RapidFuzz %90+ çok kaynaklı ETL ve veri bütünlüğü, PuLP (CBC) + Google OR-Tools ikili 0-1 ILP optimizasyon motoru (çözücü eşdeğerlik doğrulaması, gevşek/slack değişkenler, Açgözlü/Greedy kıyaslaması, Pareto duyarlılık motoru), Canva Slayt 17 estetiğine sadık etkileşimli Streamlit + mplsoccer + Plotly Karar Destek Arayüzü, tam pytest doğrulama paketi. Sahiplik: `src/data/`, `src/optimization/`, `app/`, `tests/`, `scripts/`, `docs/company/engineering/`.

## 3. Matematiksel Formülasyon Özeti (Canva Slayt 15-16 + TÜBİTAK Önerisi)
- **Hedef Değişken:** $Y_i = \ln(V_i)$ (sağa çarpık Transfermarkt piyasa değeri).
- **Adil Değer & Finansal Anomali:**
  - Log-ölçekli göreli fırsat skoru (ölçekten bağımsız): $\text{Fark}_i = \hat{Y}_i^{\text{OOF}} - Y_i$.
  - Euro-ölçekli adil değer (Duan smearing düzeltmeli $\hat{\phi}$): $\hat{V}_i = \hat{\phi} \cdot \exp(\hat{Y}_i^{\text{OOF}})$ ve $\Delta V_i = \hat{V}_i - V_i$.
  - $\text{Fark}_i > 0$ ($\Delta V_i > 0$): **Fırsat / Undervalued**; $\text{Fark}_i < 0$ ($\Delta V_i < 0$): **Şişkin Değerli / Overvalued**.
- **0-1 Tam Sayılı Doğrusal Programlama (0-1 ILP):**
  - Karar değişkenleri: $x_i \in \{0, 1\}$, gevşek (slack) değişkenler $s_{\text{bütçe}}, s_{\text{yaş}}, s_{\text{perf}}, s_{\text{yabancı}} \ge 0$.
  - **Mod A (Saf Finansal Anomali — Slayt 15):** $\max Z = \sum_{i=1}^n \Delta V_i x_i - \sum_k P_k s_k$
  - **Mod B (Birleşik Tahmin Et & Optimize Et — TÜBİTAK Böl. 4):** $\max Z = \sum_{i=1}^n \left[ w_1 \text{Norm}(\text{Perf}_i) + w_2 \text{Norm}(\text{Fark}_i) \right] x_i - \sum_k P_k s_k$
  - **Kısıtlar:**
    1. Bütçe (Esnek): $\sum C_i x_i \le B_{\max} + s_{\text{bütçe}}$ ($C_i = V_i$ veya $V_i + W_i$ opsiyonlu)
    2. Mevki Dengesi & Diziliş (Katı): $L_p \le \sum_{i \in M_p} x_i \le U_p$ (ve alt mevki uyumu)
    3. Kadro Boyutu (Katı): $\sum x_i = K$ ($K \in \{11, 25\}$ veya özel transfer paketi)
    4. Doğrusallaştırılmış Yaş Ortalaması (Esnek): $\sum (A_i - \bar{A}_{\max}) x_i \le s_{\text{yaş}}$
    5. Performans Tabanı (Esnek): $\sum \text{Skor}_i x_i \ge K \cdot \bar{Q}_{\min} - s_{\text{perf}}$
    6. Yabancı Oyuncu Kontenjanı (Esnek/Katı — TFF Süper Lig): $\sum F_i x_i \le K_{\text{yabancı}} + s_{\text{yabancı}}$

## 4. Nihai Teslimatlar
1. Tamamlanmış, gerçek açık kaynak verilerle çalışan uçtan uca yazılım reposu (`src/data`, `src/models`, `src/optimization`, `app`, `tests`).
2. Çalışır ve doğrulanmış **Streamlit + mplsoccer Karar Destek Arayüzü** (Slayt 17 tasarımı + çok sekmeli araştırma laboratuvarı).
3. Yayınlanabilir düzeyde kapsamlı **Bilimsel Makale** (Türkçe akademik tam metin + İngilizce Abstract, Markdown + LaTeX-uyumlu denklemler + gömülü yüksek çözünürlüklü 300-DPI grafikler + DOCX çıktısı) — `reports/bilimsel_makale.md` ve `reports/bilimsel_makale.docx`.
4. Şirket içi tüm faz raporları, karar tutanakları ve kalite kapısı onayları (`docs/company/`).
