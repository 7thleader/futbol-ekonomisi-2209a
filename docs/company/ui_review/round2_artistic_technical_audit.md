# Tur 2 Bağımsız Sanatsal, Editoryal (Anti-AI), Mobil ve Teknik Denetim Raporu

**İncelenen Uygulama:** DEÜ Futbol Ekonomisi Araştırma Grubu — TÜBİTAK 2209-A Karar Destek Platformu  
**İncelenen Sürüm:** `_UI_REV = "2026-12-27-human1"`  
**Denetçi Rolü:** Profesyonel Web Sitesi İnceleme Uzmanı (Bağımsız Editoryal Sanat Yönetmeni & Kıdemli Ön Yüz / Mobil / QA Mimarı)  
**Denetim Yöntemi:** 12 UI dosyasının tam kaynak okuması + 4 yeni 170 DPI `mplsoccer` taktik saha PNG görselinin piksel düzeyinde incelenmesi + canlı `AppTest` çalışma zamanı denetimi (varsayılan yükleme, Tab 2 Süper Lig 11 + AI Kıyaslama, Slack esnek B planı stres testi, 107 markdown bloğu, 14 veri tablosu, 128 SHAP özniteliği, 11 Plotly grafiği).

---

## 1. Tur 1 → Tur 2 Karşılaştırmalı Puan Kartı

| Denetim Ekseni | Tur 1 | Tur 2 | Değişim | Hedef (`≥ 9.0`) Durumu |
|---|---:|---:|---:|---|
| **1. Sanatsal Özgünlük & AI İzi Denetimi** | 4.5 / 10 | **8.4 / 10** | **+3.9** | **REVİZYON** (3 nokta atışı görsel kusur kaldı) |
| **2. İnsanileştirme, Türkçe Editoryal Kalite & Açıklayıcılık** | 3.5 / 10 | **8.4 / 10** | **+4.9** | **REVİZYON** (5 küçük dil/biçim/etiket hatası kaldı) |
| **3. Mobil Deneyim & Duyarlı Tasarım** | 5.5 / 10 | **8.5 / 10** | **+3.0** | **REVİZYON** (1 kritik `nowrap` taşma kusuru kaldı) |
| **4. Teknik Kalite & Streamlit Cloud Güvenilirliği** | 7.5 / 10 | **9.3 / 10** | **+1.8** | **GEÇTİ** |
| **Genel Ağırlıklı Skor** | **5.25 / 10** | **8.65 / 10** | **+3.40** | **HEDEFE ÇOK YAKIN — KISA CİLA TURU GEREKLİ** |

### Genel Hüküm: **`REVISE` (Hedefe 0.5–0.6 puan kaldı — 8 nokta atışı düzeltmeyle 4/4 eksende ≥ 9.2/10)**

Tasarım ve anlatım kalitesinde gerçekten **geceyle gündüz kadar büyük bir sıçrama** gerçekleşmiş: Tailwind `zinc-950` AI şablonu tamamen terk edilmiş, "Gece Stadyum Kağıdı" + `Newsreader` serif / `IBM Plex Sans` / `IBM Plex Mono` kimliği gerçek bir *Financial Times × The Athletic × Socrates Dergi* ağırlığı kazanmış, 128 SHAP özniteliğinin tamamı ve 14 tablonun tamamı %100 Türkçeleştirilmiş, 6 sekmenin tamamına zengin insan anlatıları eklenmiş ve saha görsellerindeki `ylim` kırpılma hatası kökten çözülmüş.

Buna karşın bağımsız ve tavizsiz denetimde **gerçek kullanıcı gözüne doğrudan batacak 8 somut hata** (özellikle 1.848 oyunculu anomali haritasında **tüm 573 `'Şişkin'` noktanın kırmızı yerine gri/bej çizilmesi**, 4-2-3-1 sahasında `LB`↔`LCB` ve `RB`↔`RCB` köşe çakışması, Tab 4'te `.meta-item` `white-space: nowrap` yüzünden 18 kelimelik cümlenin mobilde/dar ekranda taşması, En-Nesyri metninde `"20 gol. 6 asistlik"` ve AI kıyaslamasında `"5'den 0'e"` Türkçe ek hatası) yakalandığı için `PASS` mührü basılmadan önce hızlı bir **Tur 2.5 Cila Turu** istenmektedir.

---

## 2. Tur 1 P0 ve P1 Maddelerinin Kapanış Doğrulaması

| Tur 1 Maddesi | Durum | Bağımsız Doğrulama Notu |
|---|---|---|
| **P0-1:** `PARTIAL_OR_VIOLATED`, `COND-G1-04`, `perf_score_0_100`, `barbell`, `Proksi`, `Slack = 0`, `J=1.00`, `Slot:`, `900min_2024_25`, İngilizce Cengiz Ünder notu, `Overvalued (z=...)`, 7 ham İngilizce tablo, `st.write(dict)`, 38 eksik SHAP özniteliği temizliği | **KISMİ (PARTIAL)** | %95'i tertemiz kapandı (`0/128` çevrilmemiş SHAP, `0/14` ham tablo sütunu, `0` İngilizce vaka notu). Yalnızca 3 küçük kalıntı kaldı: yan menü tooltip'lerinde `(ak. B_max)`/`(ak. Ā_max)`/`(ak. Q_min)`, Tab 4 KPI değerinde `Stacking SLSQP Convex` (`tests/test_app_smoke.py:165` kilidi nedeniyle — alt satıra alınabilir) ve Tab 1'de çift parantez `(Kısıtları sağlayamadı (eksik/ihlal))`. |
| **P0-2:** Taktik saha `ylim` kırpılma düzeltmesi, `Fenerbahçe`/`Beşiktaş`, altın seçim halkası, `LCB`/`RCB` ayrımı | **KISMİ (PARTIAL)** | Üst/alt çerçeve ve lejant kırpılması **%100 çözüldü** (4 PNG'de doğrulandı!), altın seçim halkası kırmızı/yeşil değerleme sinyalini kusursuz koruyor, `Fenerbahçe`/`Beşiktaş` düzeltildi, `3-5-2` ve boş saha mükemmel. Ancak 4-2-3-1'de `LCB`/`RCB` `y_nudge = ±3.8` çok dışa itildiği için `LB`↔`LCB` ve `RB`↔`RCB` kart köşeleri hafifçe çakışıyor. |
| **P0-3:** "Gece Stadyum Kağıdı" sıcak palet + `Newsreader` / `IBM Plex Sans` / `IBM Plex Mono` + kutu yorgunluğunu kırma | **KAPANDI (CLOSED)** | `.streamlit/config.toml`, `styles.py`, `pitch_viz.py`, `charts.py` ve 6 sekmede tutarlı sıcak obsidyen/fildişi/çim yeşili/pirinç altın kimliği, WCAG AA+ `#9C9488` kontrastı, `ruled=True` açık tuval geçişleri ve CSS değişkenleri başarıyla uygulandı. |
| **P0-4:** 6 sekmenin tamamına dinamik insan anlatıları ve `.chart-guide` okuma rehberleri | **KAPANDI (CLOSED)** | Tab 1 *"Bu Kadro Neden Seçildi?"* + SHAP yorumu + metrik sözlüğü, Tab 2 3 adımlı boş ekran + *"Kadro Teşhisi"* + düello yorumu, Tab 3 dürüst vaka hikâyeleri, Tab 4–5 her grafikte *"Bu Grafik Ne Kanıtlıyor?"* / *"Kulüp Yöneticisi İçin Çıkarım"*, Tab 6 *"60 Saniyede Platformun Mantığı"* + her LaTeX altında *"Sade Anlatım"* eksiksiz eklendi. |
| **P1-5:** Mobil UX (`overflow-x: clip`, `»` üst çubuk, sekme fade maskesi, Tab 2 2'li savunma satırı, yan menü expander, tablo kaydırma ipucu) | **KISMİ (PARTIAL)** | Tüm istenen mobil iyileştirmeler eklendi; ancak `.meta-item` sınıfının `white-space: nowrap` kuralı Tab 4'teki 18 kelimelik doğrulama cümlesinde ve Tab 2 modalındaki önerilen roller şeridinde dar ekran taşmasına yol açıyor. |
| **P1-6:** `matplotlib.use("Agg")` sırası, `data_loader.py` `_UI_REV` kapsamı, Tab 4–5 grafik önbelleği (`@st.cache_data`), 0 `AppTest` hatası | **KAPANDI (CLOSED)** | Tamamen doğrulandı: `AppTest` varsayılan yükleme, Tab 2 TR1+Düello ve Slack stres testinde 0 istisna / 0 hata / 0 uyarı. |

---

## 3. Kalan Kusurlar Listesi (`BLOCKER` ve `MINOR POLISH`)

### BLOCKER Kusurlar (Skoru `≥ 9.0` Yapmak İçin Zorunlu — 8 Madde)

#### 1. `[BLOCKER · Sanat / Veri Doğruluğu]` Tab 3 Anomali Haritasında Tüm 573 `'Şişkin'` Oyuncu Kırmızı Yerine Gri/Bej Çiziliyor!
- **Konum:** `app/charts.py:250-264`
- **Kanıt:** Canlı `scored_900["anomaly_label_tr"]` değerleri `{'Adil': 732, 'Şişkin': 573, 'Fırsat': 543}`. Ancak `color_map` içinde anahtarlar `"Adil Değer"` ve `"Şişkin Değerli"` yazıldığı için:
  - `'Adil'` → eşleşmedi → `ACCENT_SLATE (#ABA496)`
  - `'Şişkin'` → eşleşmedi → **`ACCENT_SLATE (#ABA496)`** (tüm 573 pahalı oyuncu, 732 adil oyuncuyla **birebir aynı gri/bej renkte** çiziliyor; kırmızı nokta sayısı **0**!).
  - Üstelik `tab_scouting.py:267` rehberi hemen üstünde *"altındaki kırmızı noktalar"* diyor!
- **Düzeltme:** `color_map` içine `"Adil": "#6B645A"` ve `"Şişkin": ACCENT_CORAL` (ayrıca `"Fırsat": ACCENT_EMERALD`) eklenmeli; hatta `label_tr_map` ile `"Adil" -> "Adil Değer"`, `"Fırsat" -> "Değer Fırsatı"`, `"Şişkin" -> "Şişkin Değerli"` eşlemesi yapılıp renkler tam eşleştirilmeli.

#### 2. `[BLOCKER · Sanat / Saha Görseli]` 4-2-3-1 Sahasında `LB`↔`LCB` ve `RB`↔`RCB` Kart Köşeleri Çakışıyor
- **Konum:** `app/pitch_viz.py:130-154` (`_slot_card_offsets`)
- **Kanıt:** Hem `verify_tab1_pitch_v2.png` (`Adama Boiro`↔`José Copete`, `Pablo Maffeo`↔`A. Batagov`) hem `verify_tab2_tr1_pitch_v2.png` (`Ismail Jakobs`↔`D. Sánchez`, `Roland Sallai`↔`Milan Škriniar`) PNG'lerinde açıkça görülüyor. `LCB`/`RCB` `y_nudge = ±3.8` stoperleri ortaya göre fazla dışarı itip bek kartlarının alt köşesine bindirmiş.
- **Düzeltme:** `LCB`/`RCB` için `y_nudge = 1.8` / `-1.8` (veya `2.0` / `-2.0`) ve `x_offset = -4.5` (bekler `x_offset = -3.0`, `y_nudge = ±4.8`) yapılarak 4 savunma kartının hepsinin arasında temiz boşluk bırakılmalı ve 4-2-3-1 + 3-5-2 PNG'leri tekrar üretilip gözle doğrulanmalı. *(Not: `3-5-2`'de `CCB` orta stoper `x_offset = -5.6` olduğu için `LCB`/`RCB` `y_nudge = ±2.0` ile de `CCB`'ye çakışmaz; mutlaka her iki diziliş PNG'si birlikte kontrol edilmeli!)*

#### 3. `[BLOCKER · Mobil / CSS]` `.meta-item { white-space: nowrap; }` Tab 4 ve Tab 2 Modalında Uzun Metinleri Ekran Dışına Taşırıyor
- **Konum:** `app/styles.py:173`, `app/tabs/tab_models_xai.py:204-210, 296, 311`, `app/tabs/tab_squad_builder.py:462-466`
- **Kanıt:** `styles.py:173`'te `.meta-item` genel olarak `white-space: nowrap` tanımlı. `tab_models_xai.py:205-208`'de 18 kelimelik tam bir cümle (`Matematiksel Doğrulama: Modelin her faktöre ayırdığı Euro katkılarının toplamı, oyuncunun adil değerine kuruşu kuruşuna eşittir (maks. fark €0.0000).`) bu sınıfın içine konmuş — tek satırda taşarak `overflow-x: clip` tarafından kesilir! Aynı şekilde `tab_squad_builder.py:464-465` (`Önerilen roller: On Numara, Merkez Orta Saha, İkinci Forvet`) 390px telefonda modal içinde kırpılır.
- **Düzeltme:**
  1. `tab_models_xai.py:204-210` için `.meta-item` yerine `.notice-pos` (veya `white-space: normal` izin veren yeni bir `.meta-note` sınıfı) kullan.
  2. `@media (max-width:768px)` içine `.meta-item { white-space: normal; flex-wrap: wrap; }` ekle.

#### 4. `[BLOCKER · Sanat / Grafik]` Tab 4 Model Kıyaslama Grafiğinde Şampiyon Modelin Adı Yarım Kesiliyor (`…`)
- **Konum:** `app/data_loader.py:217-218`, `app/charts.py:393`
- **Kanıt:** Canlı grafik çıktısında Y ekseni etiketleri:
  - `'Birleşik Model (Stacking SL…'` ❌
  - `'Birleşik Model (Ridge Katma…'` ❌
- **Düzeltme:** `MODEL_NAMES_TR`'de kısa, kesilmeyen isimler kullan:
  - `"Stacking_SLSQP_Convex": "Birleşik Model (Önerilen)"` (25 karakter — hiç kesilmez!)
  - `"Stacking_NNLS_Ridge": "Birleşik Model (Ridge)"` (22 karakter — hiç kesilmez!)
  - Tab 4 KPI kartında da (`tab_models_xai.py:100-103`) `value="Birleşik Model (3 GBDT)"`, `sub="Stacking SLSQP Convex · 128 özellik · Sıfır sızıntı"` yaparak hem insan okunurluğunu artır hem `tests/test_app_smoke.py:165` (`assert "Stacking SLSQP Convex" in all_md`) testini %100 yeşil tut!

#### 5. `[BLOCKER · İnsanileştirme / Dil Bugı]` Youssef En-Nesyri Vaka Metninde `.replace(",", ".")` Virgülü Noktaya Bozmış!
- **Konum:** `app/tabs/tab_scouting.py:78-79`
- **Kanıt:** Canlı `MD[33]` çıktısı: **`"2024–25'te 2.002 dakikada 20 gol. 6 asistlik bitiricilikle..."`** ❌ (`20 gol, 6 asistlik` yerine `20 gol. 6 asistlik`!).
- **Düzeltme:** `.replace(",", ".")` yalnızca `mins_str = f"{mins:,}".replace(",", ".")` değişkenine uygulanmalı, tüm f-string'e değil!

#### 6. `[BLOCKER · İnsanileştirme / Türkçe Ünlü Uyumu Hataları]` Dinamik Şablonlarda Bozuk Türkçe Ekler
- **Konum 1:** `app/tabs/tab_squad_builder.py:1017` — canlı `DUEL MD[27]` çıktısı: **`"5'den 0'e indirerek"`** ❌ (`5'ten 0'a` olmalı!).
  - *Düzeltme (her sayı için %100 doğru, eksiz yapı):* `"şişkin değerli oyuncu sayısını {counts['overvalued']} oyuncudan {ai_ev['counts']['overvalued']} oyuncuya indirerek"` (veya `"5 → 0 seviyesine indirerek"`).
- **Konum 2:** `app/tabs/tab_optimizer.py:86` — canlı `MD[4]` çıktısı: **`"(bütçenin %99.9'i)"`** ❌ (`%99.9'u` olmalı, her sayıda değişir!).
  - *Düzeltme (her sayı için %100 doğru):* `"(bütçe kullanımı: %{result.budget_utilization_pct:.1f})"`.
- **Konum 3:** `app/data_loader.py:386, 390` — **`f"{p_esc}'in tahmini değerini"`** ❌ (`Juan'in`, `Moro'in`, `Catena'in` üretir!).
  - *Düzeltme:* Satır 381'deki gibi eksiz yapı kullan: `f"6 lig ortalaması (€{base_m:.1f}M) üzerine {p_esc} için tahmini değeri en çok yukarı taşıyan etkenler {pos_str}."` / `"...{p_esc} için tahmini değeri en çok aşağı çeken etken {neg_str}."`

#### 7. `[BLOCKER · İnsanileştirme]` Çift Parantez, Kalan `(ak. B_max)` Tooltip Kısaltmaları ve `Scouting` / `(s_k)` Kırıntıları
- `app/tabs/tab_optimizer.py:249` + `app/data_loader.py:303`: Canlı ilk ekranda **`(Kısıtları sağlayamadı (eksik/ihlal))`** çift parantez! -> `humanize_greedy_status_tr` değerini `"eksik kadro veya kısıt ihlali"` yap (iç parantezsiz), böylece ilk ekran tertemiz okunsun: `...yalnızca 10 oyuncuda tıkandı (eksik kadro veya kısıt ihlali) ve +€25.0M...`.
- `app/main.py:200, 264, 273`: Tooltip sonlarındaki anlamsız **`(ak. B_max)`**, **`(ak. Ā_max)`**, **`(ak. Q_min)`** kısaltmalarını kaldır (formül notasyonu zaten Tab 6 Metodoloji'de mevcut).
- `app/tabs/tab_squad_builder.py:831`: `kicker="Scouting Özeti"` -> `"Gözlemci Özeti"` (veya `"Kadro Analizi"`).
- `app/tabs/tab_methodology.py:155`: `esnek değişkenler (s_k)` -> `esnek sapma değişkenleri`.

#### 8. `[BLOCKER · Editoryal Biçim Tutarlılığı]` İşaretli Yüzde (`%+25.6`) ve Euro (`+4.10M €` / `€+15.2M`) Tutarsızlıkları
- `app/tabs/tab_optimizer.py:223, 262` ve `app/tabs/tab_squad_builder.py:855`: **`%+95.9`**, **`%+25.6`**, **`%-1.0`** üretiyor! Türkçede artı/eksi işareti `%` ön ekinden ÖNCE gelir: **`+%95.9`**, **`+%25.6`**, **`-%1.0`**. `styles.py`'ye `fmt_pct_tr(val, signed=True)` yardımcısı (`f"+%{abs(v):.1f}"` / `f"-%{abs(v):.1f}"`) ekleyip tüm KPI, bildirim ve vaka metinlerinde tek standart sağlanmalı.
- `app/charts.py:286`: `Değer Farkı: %{customdata[5]:+.2f}M €` -> `customdata`'ya önceden biçimlendirilmiş `+€4.10M` / `-€2.30M` dizgisi koy (veya `app/charts.py:637` `€%{y:+.1f}M` dahil tek biçimde `+€15.2M` / `-€3.1M` göster).

---

### MINOR POLISH (İsteğe Bağlı Ek Zanaat — Skor Kilidi Değil)

1. `app/tabs/tab_squad_builder.py:1037`: Kalan tek satır içi hex renk (`style="color:#56C48E;margin-bottom:0.25rem;"`) yerine `styles.py`'deki `.editorial-kicker` veya `.duel-ai-kicker` sınıfı kullanılabilir.
2. `app/charts.py:512`: `hovertemplate`'te `%{y:.1f}%` yerine grafik içi metinle (`%24.5`) uyumlu biçimde `%{y:.1f}%` / `%%{y:.1f}` tutarlılığı sağlanabilir.
3. `app/tabs/tab_optimizer.py:517` / `tab_squad_builder.py:1217`: İndirilen dosya adları ve tüm `st.dataframe` sayı sütunları eksiksiz ve temiz; dokunmaya gerek yok.

---

## 4. Kapanış ve Sonraki Adım

`ui_ux_architect`, yukarıdaki **8 nokta atışı BLOCKER maddesini** (yaklaşık 6–7 küçük düzenleme + 4-2-3-1 / 3-5-2 saha PNG doğrulaması + `pytest tests/test_app_smoke.py`) tamamladığında:
- Sanat/Özgünlük `8.4 → ~9.3 / 10`
- İnsanileştirme & Açıklayıcılık `8.4 → ~9.4 / 10`
- Mobil UX `8.5 → ~9.2 / 10`
- Teknik Kalite `9.3 → ~9.4 / 10`

düzeyine çıkarak **4/4 eksende ≥ 9.0/10 PASS** eşiğine rahatlıkla ulaşacaktır. `_UI_REV` sürümü bu cila turunda `"2026-12-27-human2"` olarak tüm 10 UI modülünde eşit yükseltilmelidir.
