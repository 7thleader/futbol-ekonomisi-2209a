# DEÜ Football Economics Labs — Gate 1 (`G1-DATA`) Bağımsız CEO Denetim ve Onay Tutanağı

**Belge Kodu:** `CEO-GATE1-AUDIT-02`  
**Tarih:** 22 Aralık 2026  
**Denetleyen:** CEO & Program Direktörü — DEÜ Football Economics Labs  
**Denetlenen Faz:** Aşama 1 (`src/data/`) — Çok Kaynaklı Gerçek Veri ETL, RapidFuzz Eşleştirme, Sızıntı Güvenlik Duvarı ve Zamansal Panel  
**Nihai Kapı Kararı:** ✅ **APPROVED WITH CONDITIONS (ŞARTLI ONAY — Aşama 2 ve 3 Başlatılabilir)**

---

## 1. Yönetici Özeti ve Bağımsız Doğrulama Kapsamı

Yazılım Mühendisliği birimi tarafından teslim edilen Aşama 1 veri boru hattı (`ENG-DATA-001`), CEO tarafından yalnızca rapor metinleri üzerinden değil; doğrudan üretilmiş Parquet/JSON/CSV artefaktları, ham SHA-256 hash kayıtları, `src/data/features.py` kaynak kodu, 100 satırlık eşleştirme denetim örneklemi (`entity_resolution_audit.csv`) ve canlı `pytest` koşusu (`8 / 8 PASS, 2.70 sn`) üzerinden bağımsız olarak denetlenmiştir.

**Genel Değerlendirme:** Faz 0'da aktif tetiklenmiş olan **TÜBİTAK Risk 1 (FBref 403 / Understat biçim engeli)** erişim engelleri aşılmadan, %100 meşru ve gerçek açık kaynak depolarıyla (Transfermarkt R2 + Tam EA Sports FC 25 [1.816 kaleci dahil] + Tam FBref Big-5 2024–25 [267 ham sütun $\rightarrow$ 26 ileri Per-90 metrik]) başarıyla kapatılmıştır. Çekirdek veri kalitesi, 6 lig kapsamı, RapidFuzz doğruluğu (`0 / 100` yanlış pozitif) ve sızıntı güvenlik duvarı yüksek akademik standarttadır.

Bununla birlikte, bağımsız kod ve veri dağılım denetiminde hakem değerlendirmesi açısından kritik **5 metodolojik ve şeffaflık koşulu (`COND-G1-01` – `COND-G1-05`)** tespit edilmiş ve Aşama 2 (`statistician`), Aşama 3 (`software_engineer`) ile dokümantasyon için bağlayıcı direktif olarak kayıt altına alınmıştır.

---

## 2. Gate 1 (`G1-DATA`) Kabul Kriterleri Denetim Matrisi

| Kriter ID | Tüzük Kabul Eşiği (`01_charter_and_gates.md`) | Bağımsız Doğrulanan Gerçek Değer | Durum |
| :--- | :--- | :--- | :---: |
| **`G1.1` Gerçek Veri & SHA-256 Provenansı** | %100 gerçek açık veri; sentetik veri $= 0$; SHA-256 doğrulamalı manifest. | Transfermarkt R2 (7 tablo, `provenance_manifest.json`) + `fc25_rec__new-data__male_players.csv` (`sha256: 68919598...`, 16.161 oyuncu, 1.816 GK) + `fbref_big5_2024_2025.csv` (`sha256: 18fe8dbf...`, 2.707 tekil oyuncu). Diskteki SHA-256 hash'leri `supplement_manifest.json` ile bire bir eşleşti. Sentetik veri $= 0$. *(Not: İki manifest birleştirilecek — `COND-G1-05`.)* | **PASS** |
| **`G1.2` Risk-1 B Planı & Kapsam Şeffaflığı** | Erişim engeli aşmadan B Planı; lig $\times$ metrik kapsama raporu. | Transfermarkt (6/6 lig %100) + EA FC 25 (Big-5 `%94.27–%98.74`, `TR1 %80.33`, GK `%97.89`) + FBref (`Big-5 %98.00`, `TR1 %0.00`). Tüm eksiklik oranları `dataset_summary.json` içinde şeffaf raporlandı. | **PASS** *(Koşul: `COND-G1-02`)* |
| **`G1.3` 6 Lig Evreni, Süper Lig, GK & Eşikler** | 6 lig tam; 900 dk $N \ge 1.500$, `TR1` $\ge 150$, mükerrer ID $= 0$, $V_i \ge €50.000$; 500 dk ayrı dosya. | **900 dk (`players_master_900min.parquet`):** **$N = 1.848$**, `0` mükerrer, 171 sütun; `IT1: 339, ES1: 338, GB1: 318, TR1: 300, FR1: 279, L1: 274`; `DEF: 686, MID: 552, FWD: 468, GK: 142` (10 alt-mevki tam); 114 yerli (`is_turkish_domestic=1`), 246 U23; `min(V_i) = €50.000`, `max = €200M`, `medyan = €6.5M`. **500 dk (`players_master_500min.parquet`):** **$N = 2.229$** (`TR1: 359, GK: 167`), 900 dk havuzunun tam üst kümesi. Çarpıklık: `3.5227` $\rightarrow$ **`-0.2628`** (basıklık `18.83` $\rightarrow$ `-0.29`). | **STRONG PASS** |
| **`G1.4` RapidFuzz ($\ge \%90$) & Yanlış Pozitif Denetimi** | Eşik $\ge \%90$ + çapraz kontrol; 100 satırlık denetimde yanlış pozitif $\le \%2.0$. | **EA FC 25:** `%93.45` (`1.727/1.848`), `min primary = 90.91`, `ort. isim = 99.97`, GK `%97.89`. **FBref Big-5:** `%98.00` (`1.517/1.548`), `min primary = 90.91`, `ort. isim = 99.91`, GK `%99.14`. `entity_resolution_audit.csv` dosyasındaki **100 satırın tamamı** (40 bulanık/tek-isim/kış-kiralık kenar vakası dahil) CEO tarafından satır satır incelendi: **0 / 100 yanlış pozitif (`%0.00 <= %2.0`)**. | **STRONG PASS** |
| **`G1.5` İmputasyon Deneyi (`KNN` vs `Iterative`)** | Maskeli eğitim deneyi ve `imputation_benchmark.csv`. | İstatistikçi protokolü (`01_statistical_protocol.md` §1.3B) uyarınca %20 holdout sızıntısını önlemek adına deneyin Aşama 2 başında **yalnızca %80 eğitim seti ($D_{\text{train}}$) içinde** yürütülmesi istatistiksel olarak daha doğrudur. | **DEFERRED $\rightarrow$ `G2.0`** *(`COND-G1-01`)* |
| **`G1.6` Sızıntı Duvarı, Zamansal Panel & Slayt 12 Vakaları** | Yasaklı sütun $= 0$; zamansal panel hazır; Grealish, Ünder, En-Nesyri doğrulanmış; `pytest` %100 PASS. | **ML Özellik Matrisi:** 134 özellik (`127` sayısal + `7` kategorik); `LEAKAGE_BLACKLIST` kesişimi **`0`** (`zero_leakage_verified = true`). **Zamansal Panel (`temporal_backtest_panel.parquet`):** **5.825 satır** (3.178 oyuncu; `2021: 1.940`, `2022: 1.922`, `2023: 1.963`; 6 lig tam, `TR1: 318/288/349`), **`%92.81` (`5.406/5.825`)** $t+1$ takibi, sıfır 2025/26 sızıntı sütunu. **Slayt 12 Vakaları (`case_studies_longitudinal.parquet`):** Grealish (`203460`: 715 dk, €28M, `500min` içinde; 2023–25: €60M $\rightarrow$ €28M $\rightarrow$ €20M), Ünder (`341647`: 30 dk, €7.5M, şeffaf hariç + 2023 `1.029 dk / 9G+3A` zamansal panelde; €14M $\rightarrow$ €7.5M $\rightarrow$ €4M), En-Nesyri (`433049`: 2.002 dk, 20G+6A, €24M, `900min` & `500min`, `perf=85.67`, `OVR=83`). **`pytest`:** **8 / 8 PASS (2.70 sn)**. | **STRONG PASS** *(Koşul: `COND-G1-03`, `COND-G1-04`)* |

### Bağımsız Futbol Gerçekçiliği ve Performans İndeksi Teyidi
- `perf_score_0_100` (900 dk) mevki dengesi sağlıklı (`GK: 60.38`, `DEF: 55.79`, `MID: 51.84`, `FWD: 50.28`; aralık `[15.0, 98.0]`; `NaN = 0`).
- Üst sıra oyuncular gerçek saha performansı ile tam uyumlu: **Süper Lig:** Fernando Muslera (`92.82`), Victor Osimhen (`92.00`, 26G+5A), Lucas Torreira (`91.25`), Abdülkerim Bardakcı (`90.86`), Fred (`90.67`), Davinson Sánchez (`88.88`), Youssef En-Nesyri (`85.67`, 20G+6A). **Big-5:** Virgil van Dijk (`98.0`), Mohamed Salah (`98.0`, 29G+18A), Joshua Kimmich (`98.0`), Bruno Fernandes (`98.0`), Ousmane Dembélé (`98.0`, 21G+8A), Vanja Milinković-Savić (`98.0`, GK).

---

## 3. Bağlayıcı CEO Koşulları ve Aşama 2–3 Direktifleri

Gate 1 onayı aşağıdaki **5 bağlayıcı koşula** tabidir; bu koşullar Gate 2, Gate 3 ve Gate 5 denetimlerinde tek tek kontrol edilecektir:

### `COND-G1-01` — Gate 1.5 İmputasyon Deneyinin Aşama 2 Girişine (`G2.0`) Devri (`statistician`)
- Maskeli `KNNImputer` vs. `IterativeImputer` (BayesianRidge & ExtraTrees) kıyaslaması, %20 test setine sıfır sızıntı garantisiyle Aşama 2'nin ilk adımı olarak **yalnızca %80 eğitim seti ($D_{\text{train}}$)** içinde çalıştırılacak ve `reports/tables/imputation_benchmark.csv` üretilecektir.

### `COND-G1-02` — Süper Lig (`TR1`) Değerleme Eşitliği ve İki Hatlı (Two-Track) FBref/FC25 Ablasyonu (`statistician`)
- **Tespit:** `FBref` 26 ileri metriği yalnızca Big-5'te mevcuttur (`TR1` için %100 `NaN`, toplamda `%17.91` yapısal eksiklik). Ek olarak `EA FC 25` eşleşmesi Big-5'te `%94.27–%98.74` iken `TR1`'de `%80.33`'tür (`59` eşleşmeyen oyuncunun medyan değeri `€0.9M`, eşleşen `241` oyuncunun `€1.5M`).
- **Direktif:**
  1. Süper Lig oyuncularının yapısal olarak Big-5 FBref komşularından hatalı imputasyonla çarpıtılmasını önlemek için Aşama 2'de aynı %80/%20 bölme üzerinde **iki açık model hattı** karşılaştırılacaktır:
     - **Hat 1 (6 Lig Birleşik Çekirdek Model):** Transfermarkt + bağlam + EA FC 25 (`fc25_is_missing` bayrağı ile; yapısal TR1-eksik FBref bloğu olmadan) — 6 lig genelinde tarafsız adil değerleme referansı.
     - **Hat 2 (6 Lig Tam Multimodal + Big-5 FBref Zenginleştirilmiş Alt-Kohort, $N = 1.548$):** 26 FBref ileri metriğinin marjinal $\Delta R^2$ katkısı ve Big-5 ileri metrik SHAP ağırlıkları (native NaN ayrımı ve göstergeli yapı karşılaştırmalı).
  2. Üretim (`scored_players`) modeli seçilirken **Süper Lig alt-grup kalibrasyon eşitliği** zorunlu kabul kriteridir: $|\bar{e}_{\text{TR1}}| \le 0.08$, $\text{MCR}_{\text{TR1}} \in [0.90, 1.10]$ ve `TR1` FC25-eşleşen vs eşleşmeyen artık sapması ayrı raporlanacaktır.

### `COND-G1-03` — 2026 Dökümü Statik Sütunları (`contract_months_remaining`, `international_caps`) Duyarlılık Denetimi (`statistician`)
- **Tespit:** Bağımsız dağılım kontrolünde 2024–25 kohortundaki `contract_months_remaining` sütununun minimumunun `11.99` ay olduğu (Transfermarkt R2 2026 dökümünde Haziran 2025'te biten sözleşmelerin devrilmiş/güncellenmiş olması nedeniyle) ve `international_caps/goals` sütunlarının döküm tarihindeki kümülatif toplamı yansıttığı saptanmıştır. *(2021–23 zamansal backtest panelinde bu sütunların tamamı zaten %100 dışlanmıştır — tam nedensellik doğrulanmıştır.)*
- **Direktif:** İstatistikçi, Aşama 2'de `{contract_months_remaining, contract_is_missing, contract_under_1yr, international_caps, international_goals, is_senior_international}` sütunları **dahil vs hariç** bir duyarlılık ablasyonu çalıştırıp $\Delta R^2$ farkını raporlayacak; belirgin sızıntı/enflasyon varsa ilgili sütunları ana modelden dışlayacak, yoksa dahi bilimsel makalenin *Kısıtlar* bölümünde bu döküm kesilmesi şeffaf biçimde açıklanacaktır.

### `COND-G1-04` — Yıllık Maaş Proksisinin (`annual_wage_eur`) Şeffaf Beyanı ve Çift Maliyet Modu (`software_engineer` + Tüm Ekip)
- **Tespit:** `src/data/features.py` denetiminde `annual_wage_eur` sütununun 1.848 oyuncunun tamamı için (`wage_source == "estimated_uefa_league_tier"`) UEFA lig-bazlı maaş/değer oranı ve yaş çarpanına dayalı içbükey bir güç yasası proksisi ($\propto V_i^{0.88}$) ile üretildiği doğrulanmıştır. Sütun `LEAKAGE_BLACKLIST` içinde olduğundan **ML değerleme modeline kesinlikle sızmamaktadır**.
- **Direktif:** Aşama 3 optimizasyon motorunda, Streamlit arayüzünde ve bilimsel makalede `annual_wage_eur` kesinlikle *"resmî kulüp maaş bordrosu"* olarak sunulmayacak; **"UEFA Lig-Bazlı Tahmini Brüt Yıllık Maaş Proksisi"** şeklinde şeffaf etiketlenecektir. Optimizasyon motoru ve arayüz hem **`cost_basis="value_only"` ($C_i = V_i$, Canva Slayt 15–16)** hem **`cost_basis="value_plus_wage"` ($C_i + \hat{W}_i$, TÜBİTAK Böl. 4–5)** seçeneklerini birlikte destekleyecektir.

### `COND-G1-05` — Dokümantasyon, Provenans ve Kanonik Dosya Adı Uyumlaştırması (`software_engineer`)
- Gate 4 öncesi tamamlanmak üzere:
  1. `docs/company/engineering/02_data_pipeline_report.md` satır 52'deki eski `perf_score_0_100` mevki ortalamaları (`60.15 / 55.72 / 51.94 / 50.26`), canlı `dataset_summary.json` değerleriyle (`GK: 60.38, DEF: 55.79, MID: 51.84, FWD: 50.28`) senkronize edilecektir.
  2. `data/raw/provenance_manifest.json` ve `data/raw/supplement_manifest.json` tek birleşik ham provenans dizininde çapraz referanslanacaktır.
  3. **Sözleşme C1 Kanonik Dosya Adları Onayı:** Aşama 2 ve 3 boyunca tüm modüller aşağıdaki kanonik Aşama 1 çıktı yollarını kullanacaktır:
     - `data/processed/players_master_900min.parquet`
     - `data/processed/players_master_500min.parquet`
     - `data/processed/temporal_backtest_panel.parquet`
     - `data/processed/case_studies_longitudinal.parquet`
     - `data/processed/dataset_summary.json`
     - `data/processed/entity_resolution_telemetry.json`
     - `data/processed/entity_resolution_audit.csv`

---

## 4. Resmi Faz Geçiş Emri

- **Gate 1 (`G1-DATA`) Durumu:** ✅ **APPROVED WITH CONDITIONS**
- **İstatistikçi (`statistician`):** `players_master_900min.parquet`, `players_master_500min.parquet` ve `temporal_backtest_panel.parquet` üzerinde **Aşama 2 (`src/models/`)** modelleme boru hattını (`G2.0` imputasyon deneyi + `COND-G1-02` iki hatlı ablasyon + `COND-G1-03` döküm duyarlılığı + Optuna HPO + Duan smearing + Conformal + Zamansal Backtest + 4 mevki SHAP) derhal başlatabilir.
- **Yazılımcı (`software_engineer`):** **Aşama 3 (`src/optimization/`)** ikili çözücü (PuLP + Google OR-Tools) motor mimarisini Sözleşme C4 ve `COND-G1-04` (çift maliyet modu) uyumlu biçimde geliştirmeye başlayabilir; `COND-G1-05` dokümantasyon/manifest temizliğini Gate 3/4 öncesinde kapatacaktır.

---
*İmza: **CEO & Program Direktörü**, DEÜ Football Economics Labs — Gate 1 Denetimi Tamamlandı (22.12.2026).*
