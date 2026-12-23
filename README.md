# ⚽ Futbol Ekonomisinde Sürdürülebilirlik — TÜBİTAK 2209-A Karar Destek Sistemi

**Finansal Anomali Tespiti, Açıklanabilir Yapay Zeka (SHAP) ve 0-1 Tam Sayılı Doğrusal Programlama ile Optimum Bütçe ve Kadro Planlaması**

> **Kurum:** Dokuz Eylül Üniversitesi (DEÜ) — TÜBİTAK 2209-A Üniversite Öğrencileri Araştırma Projesi  
> **Araştırma Ekibi:** Kemal Gezgin • Bilal Asıltaş • Özgür Danışman

---

## 🎯 Proje Özeti

Bu proje, *Predict-then-Optimize* (Önce Tahmin Et, Sonra Optimize Et) karar çerçevesini Avrupa'nın 5 büyük ligi (Premier League, La Liga, Bundesliga, Serie A, Ligue 1) ile **Trendyol Süper Lig**'deki gerçek açık kaynak futbol verilerine uygulayan uçtan uca bir araştırma ve Karar Destek Sistemidir:

1. **Aşama 1 — Çok Kaynaklı Gerçek Veri & RapidFuzz (`src/data/`):** Transfermarkt R2 (2012–2026), EA Sports FC 25 (16.161 oyuncu, 1.816 kaleci dâhil) ve FBref Big-5 2024–25 (267 sütun) verileri RapidFuzz ($\ge \%90$, `0/100` yanlış eşleşme) ile birleştirilerek **$N = 1.848$** ($\ge 900$ dk; 300 Süper Lig), **$N = 2.229$** ($\ge 500$ dk) ve **$N = 5.825$** oyuncu-sezonluk katı nedensel zamansal panel oluşturulmuştur.
2. **Aşama 2 — Sıfır Sızıntılı ML, Duan Smearing, Conformal & TreeSHAP (`src/models/`):**
   - `Stacking_SLSQP_Convex` (50'şer Optuna TPE denemeli CatBoost + LightGBM + XGBoost): Holdout **$R^2 = 0{,}9015$**, 10-Katlı OOF **$R^2 = 0{,}9188$**, Euro MAE **`€3,75M`** (`Stacking_NNLS_Ridge`: **$R^2 = 0{,}9058$**, Holm Wilcoxon $p = 0{,}00037$).
   - **Duan (1983) Smearing ($\hat{\phi} = 1{,}0830$):** Log-geri dönüşüm yanlılığını **%82,4** azaltır; Süper Lig kalibrasyon eşitliği ($\bar{e}_{\text{TR1}} = -0{,}0242$, $\text{MCR} = 0{,}9223$) ve %90 Conformal kapsamı (**%89,99**) doğrulandı.
   - **Zaman Dışı Moneyball Backtest:** Fırsat oyuncuları 12 ay sonra şişkin oyuncuları 2021–23 panelinde ($N=5.406$) **+17,57 yüzde puan** (dilim Spearman $\rho = 1{,}000, \hat{\beta}_{\text{Fark}} = 0{,}1510$), 2024–25→2026 ileriye dönük testinde ($N=1.633$) **+25,05 yüzde puan** ($\hat{\beta}_{\text{Fark}} = 0{,}1448$) geride bıraktı.
   - **Kesin TreeSHAP + LMDI Euro Ayrıştırması (`€0,00` hata):** Piyasa fiyatlamasının %85,2'si yaş, kulüp/lig prestiji, OVR ve gollere giderken, oyun kurulumu & savunma yalnızca **%2,90** pay almaktadır.
3. **Aşama 3 — İkili Çözücü 0-1 ILP Optimizasyonu (`src/optimization/`):** Hoffman–Kruskal Tam Tekmodüler rol akışıyla **PuLP (CBC)** ve **Google OR-Tools (CBC/SCIP/HiGHS)** arasında 12 senaryoda **`0,0` sapma** (`67–1.278 ms`); açgözlü stratejilere karşı **+%11,9–%410,3** üstünlük; elastik gevşek (*slack*) değişkenlerle sıfır çökme; **TFF 2025–26 `12+2` (U23) alt kotasında %0,00 ek marjinal gölge maliyet**; ve 6 kulüp arketipi kadrosunun tamamında 2026 gerçek piyasasında **+%49,8 ila +%293,8** değer artışı!
4. **Aşama 4 — 5 Sekmeli Streamlit + `mplsoccer` Karar Destek Arayüzü (`app/`):** Etkileşimli taktik saha, 6 eksenli mevki radarı, bireysel LMDI €M SHAP şelalesi, Slayt 12 vaka analizi (Jack Grealish, Cengiz Ünder, Youssef En-Nesyri), Pareto/TFF politika laboratuvarı ve Barbell koruması.

---

## 🚀 Canlı Çalıştırma ve Deploy

### 1. Yerel Çalıştırma
```bash
pip install -r requirements.txt
streamlit run app/main.py
```

### 2. Streamlit Community Cloud (Ücretsiz Tek Tık Deploy)

[![Streamlit Community Cloud'da Başlat](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=7thleader/futbol-ekonomisi-2209a&branch=main&mainModule=app/main.py)

1. Yukarıdaki rozete tıklayın veya [share.streamlit.io](https://share.streamlit.io) adresinde GitHub hesabınızla oturum açın.
2. **Create app → Yup, I have an app** seçip `7thleader/futbol-ekonomisi-2209a` reposunu bağlayın.
3. **Main file path:** `app/main.py` — **Python version:** `3.12` (bağımlılıklar otomatik olarak `requirements.txt` üzerinden kurulur).

### 3. Docker / Railway / Render Deploy
```bash
docker build -t futbol-ekonomisi-2209a .
docker run -p 8501:8501 futbol-ekonomisi-2209a
```

---

## 🧪 Test ve Bilimsel Makale

- **Otomatik Doğrulama (47/47 PASS):**
  ```bash
  pip install -r requirements-full.txt
  pytest -v
  ```
- **Bilimsel Makale:** Tam akademik metin [`reports/bilimsel_makale.md`](reports/bilimsel_makale.md) ve 9 gömülü 300-DPI figürlü Word baskısı [`reports/bilimsel_makale.docx`](reports/bilimsel_makale.docx) dosyalarındadır.
- **Ham Veriyi Yeniden İndirme & Yeniden Eğitim:** `python scripts/fetch_real_datasets.py && python scripts/run_stage1_etl.py && python src/models/run_all.py && python scripts/run_stage3_experiments.py`
