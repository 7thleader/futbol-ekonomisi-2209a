# Tur 1 Sanatsal, Editoryal (Anti-AI), Mobil ve Teknik Denetim Raporu

**İncelenen Uygulama:** DEÜ Football Economics Labs — TÜBİTAK 2209-A Karar Destek Sistemi  
**İncelenen Sürüm:** `_UI_REV = "2026-12-27-pro1"` (`Streamlit 1.69.0` yerel / `streamlit>=1.50.0` üretim kontratı)  
**Denetçi Rolü:** Profesyonel Web Sitesi İnceleme Uzmanı (Editoryal Sanat Yönetmeni & Kıdemli Ön Yüz / Mobil / QA Mimarı)  
**Kapsam:** 11 çekirdek arayüz dosyası (`.streamlit/config.toml`, `app/styles.py`, `app/main.py`, `app/pitch_viz.py`, `app/charts.py`, `app/tabs/tab_*.py`) + yardımcı veri/konfigürasyon katmanları (`app/data_loader.py`, `src/models/config.py`, `reports/tables/*.json|csv`) + canlı `AppTest` çalışma zamanı denetimi + gerçek `mplsoccer` PNG görsel incelemesi.

> **Görsel Kanıt Notu:** Yerel sandbox ortamında `Streamlit` sunucusu `127.0.0.1:8511` üzerinde başarıyla başlatılmış, `AppTest.from_file('app/main.py')` ile tüm 6 sekmenin çalışma zamanı DOM çıktıları (69 markdown bloğu, tüm yan menü etiketleri, 5 alt yazı ve 12 veri tablosu) eksiksiz denetlenmiş; ayrıca `app/pitch_viz.py` üzerinden hem Tab 1 hem Tab 2'nin gerçek 170 DPI taktik saha PNG çıktıları (`round1_pitch.png`, `round1_builder_pitch.png`) üretilip piksel düzeyinde incelenmiştir. Headless Microsoft Edge tarayıcısı Windows AppContainer sandbox kısıtı nedeniyle WebSocket aşamasında takıldığından tam sayfa tarayıcı ekran görüntüsü bu turda alınamamış; CSS kırılım noktaları, kontrast oranları ve duyarlı yerleşim riskleri doğrudan kaynak CSS + Streamlit layout davranışı üzerinden doğrulanmıştır.

---

## 1. Dürüst Tur 1 Puan Kartı

| Denetim Ekseni | Tur 1 Puanı | Özet Hüküm |
|---|---:|---|
| **1. Sanatsal Özgünlük & AI İzi Denetimi** | **4.5 / 10** | Tipik Tailwind `zinc-950` (`#09090B`) + `Inter` + neon `#22C55E` "yapay zekâ koyu tema SaaS şablonu" görünümü. Tipografik karakter farkı yok, her bölüm tekdüze çerçeveli kutulara hapsedilmiş, `#71717A` soluk etiketler WCAG AA kontrastını (`3.89:1`) geçemiyor, saha görsellerinde **alt lejant tuvalin dışına taşıp kesiliyor**. |
| **2. İnsanileştirme, Türkçe Editoryal Kalite & Açıklayıcılık** | **3.5 / 10** | Kullanıcının *"AI slop gibi, açıklayıcılık düşük"* tepkisi tamamen haklı. İlk açılış ekranında bile **`PARTIAL_OR_VIOLATED`**, **`Stacking SLSQP Convex`**, **`Slack = 0`**, **`J=1.00`** görünüyor; Cengiz Ünder kartında kesilmiş **İngilizce paragraf**, Tab 4–5'te **7 ham İngilizce `snake_case` tablo**, **38 çevrilmemiş SHAP özniteliği** ve neredeyse **sıfır "bu grafik/kadro ne anlatıyor?" açıklaması** var. |
| **3. Mobil Deneyim & Duyarlı Tasarım** | **5.5 / 10** | Temel kırılım noktaları (`<=768px`, `<=480px`, `44px` dokunma hedefi, `16px` iOS input koruması) kurulmuş ancak gerçek telefon deneyimi zayıf: 18 kontrolün tamamı gizli yan menüde, yatay sekme çubuğunda sağdaki 3 sekme için kaydırma ipucu yok, Tab 2 savunma satırı mobilde 11 dikey butona yığılıyor, 17 sütunlu tablolar ve mikroskobik saha kartları 390px'te okunmuyor. |
| **4. Teknik Kalite & Streamlit Cloud Güvenilirliği** | **7.5 / 10** | `AppTest` 0 hata / 0 uyarı ile çalışıyor, CommonMark 4-boşluk HTML sızıntısı yok, `html.escape()` ve `SelectboxSerde` hash anahtarları sağlam. Ancak `mplsoccer` `ylim` geometri hatası kesinleştirildi, 6 sekmenin tamamı her etkileşimde gereksiz yeniden hesaplanıyor, `data_loader.py` `_UI_REV` kapsamı dışında, satır içi sabit hex renkler dağınık. |
| **Genel Ağırlıklı Tur 1 Skoru** | **5.25 / 10** | Güçlü bir bilimsel motor, soğuk bir mühendislik debug paneli gibi sunuluyor. |

---

## 2. Kullanıcının "AI İzi" Hissinin Kök Nedenleri

Kullanıcı siteye baktığında 3 saniye içinde yapay zekâ üretimi olduğunu şu 4 somut işaretten anlıyor:

1. **Klonlanmış "Developer Dark Mode" Paleti ve Kutu Fabrikası Ritmi:** `#09090B` + `#111317` + `#22252D` + `#22C55E` + `Inter` kombinasyonu, 2025–2026 döneminde neredeyse her LLM'in "modern dashboard" isteğinde ürettiği jenerik şablondur. Başlıklarla gövde metni aynı soğuk sans-serif fontta; ekranda bir spor/ekonomi yayınına özgü **hiçbir sıcaklık, editoryal ritim veya görsel odak noktası** yok. Her blok birebir aynı kalıpta: `[Bordered Kutu] -> [UPPERCASE MONO EYEBROW] -> [Başlık] -> [Grafik/Tablo]`.
2. **İç Mühendislik Kodlarının ve İngilizce Enum'ların Arayüze Sızması:** Kullanıcının yüzüne ilk saniyede `Stacking SLSQP Convex`, `PARTIAL_OR_VIOLATED`, `Slack = 0`, `J=1.00`, `B_max`, `Ā_max`, `Q_min`, `COND-G1-04`, `perf_score_0_100`, `On Pitch Goal Diff Per90` ve kesilmiş İngilizce Cengiz Ünder notu çarpıyor. Bir insan editörün yayına almadan asla bırakmayacağı ham kod kalıntıları, siteyi doğrudan "otomasyon çıktısı" gibi hissettiriyor.
3. **Veriyi Bırakıp Kaçan "Açıklamasız Grafik" Sendromu:** Site, kullanıcının *Duan Smearing, LMDI Euro-SHAP, Conformal %90 GA, Out-of-Fold, 0-1 ILP, Açgözlü Sezgisel, Ablasyon, Gölge Maliyet, Decile Monotonluk, Cliff's δ, Euro MCR* kavramlarını zaten bildiğini varsayıyor. Hiçbir sekmede *"Bu ekran hangi soruyu yanıtlıyor?"*, *"Model bu 11 oyuncuyu neden seçti?"* veya *"Bu grafiğe bakınca ne görmelisin?"* diyen sıcak, anlaşılır bir Türkçe anlatı yok.
4. **Görsel Tutarsızlık (Ham Matplotlib + İhmal Edilen Detaylar):** Taktik sahalar default Matplotlib `DejaVu Sans` fontuyla, neon yeşil çerçeveli sıkışık kutularla çizilmiş; `Fenerbahce` gibi Türkçe karakteri eksik kulüp adları duruyor; üst başlık kutusu kale direğine çarpıp üstten kırpılıyor ve alt lejant satırı tamamen kutunun dışına düşüp görselin alt sınırından kesiliyor.

---

## 3. Satır Satır "AI Slop, Sızan Değişken ve Jargon Envanteri"

Aşağıdaki envanter yalnızca tahmin değil; hem 11 UI dosyasının satır satır okunması hem de `AppTest` ile canlı çalışma zamanı çıktılarının taranmasıyla doğrulanmıştır.

### 3.1. Üst Başlık (Masthead) ve Yan Menü (`app/main.py`)

| Dosya : Satır | Mevcut Metin / Sızan Kod | Sorun | Önerilen Doğal Türkçe Karşılık |
|---|---|---|---|
| `app/main.py:115` | `TÜBİTAK 2209-A · 0-1 ILP & XAI` | Kısaltma yığını; yeni ziyaretçiye soğuk. | `TÜBİTAK 2209-A Araştırma Platformu` |
| `app/main.py:124` | `Serbest Parametre (Manuel)` | Robotik çeviri tınısı. | `Özel Ayarlar (Kendi Senaryom)` |
| `app/main.py:128` | `Kulüp Bütçe Arketipi` | "Arketip" yapay zekâ çevirisi hissi verir. | `Hazır Kulüp Profili` |
| `app/main.py:150-152` | `Veri Havuzu (Dakika Eşiği)` / `Duyarlılık (≥500 dk)` | "Duyarlılık" ne demek belli değil. | `Oyuncu Havuzu`: `Ana Havuz (≥900 dk)` · `Geniş Havuz (≥500 dk)` |
| `app/main.py:177` | `Maksimum Bütçe (B_max, €M)` | Ham matematik değişkeni `B_max`. | `Toplam Bütçe Limiti (€M)` |
| `app/main.py:189-193` | `Yalnızca Bonservis (Transfermarkt V_i)` + help: `UEFA Lig-Bazlı Tahmini Brüt Yıllık Maaş Proksisi (COND-G1-04).` | **`COND-G1-04`** iç denetim kodu, **`V_i`**, **"Proksi"** İngilizceden zorlama çeviri. | `Yalnızca Piyasa Değeri (Bonservis)` + help: `Bonservis bedeline ek olarak, her ligin UEFA maaş oranlarına göre hesaplanan tahmini 1 yıllık brüt maaş bütçeye dâhil edilir.` |
| `app/main.py:196-204` | `AMAÇ FONKSİYONU` / `Mod B: Birleşik (Perf + Fark)` / `Mod A: Saf Finansal Anomali (∑ΔV)` / `Mod B0: Ham xG+xA + Fark (Ablasyon)` | `Mod B`, `Mod A`, `Mod B0`, `∑ΔV`, `Ablasyon` tamamen laboratuvar dili. | `Kadro Seçim Stratejisi`: `Dengeli Strateji: Performans + Değer Fırsatı (Önerilen)` · `Yalnızca Değer Fırsatı (En Yüksek İskonto)` · `Kıyaslama Modu: Sadece Gol/Asist Beklentisi (xG+xA)` |
| `app/main.py:213, 218` | `w₁ Performans Ağırlığı (w₂ = 1 − w₁)` | Matematik notasyonu yerine sezgisel denge anlatılmalı. | `Performans – Fırsat Dengesi` (alt not: `0 = tamamen ucuz fırsat, 1 = tamamen saha performansı`) |
| `app/main.py:222` | `Maksimum Yaş Ortalaması (Ā_max)` | `Ā_max` değişkeni sızıyor. | `En Yüksek Kadro Yaş Ortalaması` |
| `app/main.py:223` | `Minimum Performans Tabanı (Q_min)` | `Q_min` değişkeni sızıyor. | `Kadro En Düşük Performans Ortalaması` |
| `app/main.py:232-234` | help: `bireysel minimum perf_score_0_100 tabanı... (barbell etkisi)` | **`perf_score_0_100`** ham sütun adı + **`barbell etkisi`** finans jargonu! | `Seçilecek her oyuncunun ulaşması gereken en düşük bireysel performans puanı (0–100). Varsayılan 50 puan, sırf bütçe açmak için çok zayıf oyuncu alınmasını önler.` |
| `app/main.py:245-246` | help: `yüksek yüzdesel log-anomaliyle ilk 11'e dolgu...` | `log-anomali` sade değil. | `Çok düşük piyasa değerli (€50B–€800B) oyuncuların sırf oransal ucuzluk nedeniyle ilk 11'e dolgu olarak girmesini önler.` |
| `app/main.py:298` | `Alt Mevki Taktik Gerçekçiliği (LB/RB/CB/DM/ST)` | İngilizce pozisyon kodları + ağır ifade. | `Doğal Mevki Zorunluluğu (Sol Bek, Stoper, Ön Libero vb.)` |
| `app/main.py:299` | `Çözümsüzlükte Esnek Slack B Planı` | **`Slack`** teknik terim. | `Kısıtlar Çok Sıkıysa Esnek B Planı Kullan` (help: `Tüm şartlar aynı anda sağlanamazsa limitleri en az esneterek en yakın geçerli kadroyu kurar.`) |
| `app/main.py:309` | `Yalnızca Fırsat Oyuncuları (Fark_i > 0)` | **`Fark_i > 0`** ham kod/sembol. | `Yalnızca Değerinin Altında Fiyatlananlar (Fırsat)` |
| `app/main.py:318-319` | `Kadroya Zorunlu Dahil Et (x_i = 1)` / `Havuzdan Hariç Tut (x_i = 0)` | **`x_i = 1`** / **`x_i = 0`** ILP karar değişkenleri sızmış! | `Kadroya Mutlaka Alınacak Oyuncular` / `Kadro Dışı Bırakılacak Oyuncular` |
| `app/main.py:326, 334` | `0-1 ILP Çözücü Motoru` / `Açgözlü (Greedy) Kıyaslamasını Hesapla` | `Açgözlü (Greedy)` akademik çeviri. | `Matematiksel Çözücü Motoru` / `Klasik "Tek Tek En Ucuzu Seç" Yöntemiyle Kıyasla` |
| `app/main.py:420-431` | `DEÜ FOOTBALL ECONOMICS · TÜBİTAK 2209-A · KARAR DESTEK SİSTEMİ` + **`Stacking SLSQP Convex`** + `Test R² 0.9015` + `6 Lig (1.848 / 2.229)` | Her sayfanın tepesinde **`Stacking SLSQP Convex`** ham model adı ve anlamsız `(1.848 / 2.229)` ikilisi! | Kicker: `DEÜ Futbol Ekonomisi Araştırma Grubu · TÜBİTAK 2209-A` · Sağ meta: `6 Lig · 1.848 Oyuncu · 2024–25 Sezonu · Model Doğruluğu %90,1 (R²)` |
| `app/main.py:465` | `0-1 ILP çözücüsü kadroyu hesaplıyor...` | Kuru teknik ifade. | `Bütçe ve taktik kısıtlarına göre en verimli kadro hesaplanıyor...` |

### 3.2. Sekme 1 — Optimum Kadro (`app/tabs/tab_optimizer.py`)

| Dosya : Satır | Mevcut Metin / Sızan Kod | Sorun | Önerilen Doğal Türkçe Karşılık |
|---|---|---|---|
| `tab_optimizer.py:60-96` | **`Optimal · Slack = 0`**, **`PuLP 4.3.1 (COIN-OR CBC) + Google OR-Tools (CBC) (210 ms)`**, **`PuLP/OR-Tools 0.0e+00 · J=1.00`**, **`Amaç Mod B · w₁=0.50 / w₂=0.50`**, `Taban ≥50` | **P0 EN AĞIR SIZINTI!** Sayfanın en üst şeridi saf mühendislik debug logu gibi okunuyor (`Slack = 0`, `0.0e+00`, `J=1.00`). | Bu şeridi sade insan özetine dönüştür: `● Tüm Kısıtlar Sağlandı · 4-2-3-1 · Bütçe €60M · Üst Yarı Kulüpler (İlk %50) · İki Bağımsız Çözücüyle Doğrulandı`. `0.0e+00`, `J=1.00`, `ms` detaylarını sayfa altındaki **"Teknik Çözücü Doğrulaması"** açılır paneline taşı! |
| `tab_optimizer.py:109` | `Ceza Terimli Gevşek (Slack) Çözüm Devrede` | `Ceza Terimli Gevşek (Slack)` robotik. | `Esnek B Planı Devrede — Bazı Sınırlar Minimum Ölçüde Esnetildi` |
| `tab_optimizer.py:120-122` | `Bonservis + UEFA Maaş Proksisi` / `Yalnızca Bonservis (V_i)` | `Proksisi`, `V_i` sızıyor. | `Bonservis + Tahmini Yıllık Maaş` / `Yalnızca Bonservis` |
| `tab_optimizer.py:136-146` | `ML Adil Değer (∑V̂)`, `Transfermarkt ∑V`, `Net Fırsat (∑ΔV)`, `Ort. Log Fark: +0.625` | `∑V̂`, `∑V`, `∑ΔV`, `Log Fark` okuru yabancılaştırıyor. | `Tahmini Gerçek Değer` (`Piyasa Toplamı: €50.3M`), `Toplam Değer Fırsatı` (`Piyasa değerine kıyasla +%48 iskonto · 1.848 aday içinden`) |
| `tab_optimizer.py:167-175` | **`(10 oyuncu, PARTIAL_OR_VIOLATED)`**, `0-1 ILP amaç değeri 7.688`, `değer/maliyet yoğunluklu açgözlü sezgisel 6.122` | **P0 KRİTİK BUG/SIZINTI!** Ham İngilizce enum `PARTIAL_OR_VIOLATED` ilk açılış ekranında kocaman yeşil kutuda basılıyor! `7.688` anlamsız soyut sayı. | Enum Türkçeleştirilmeli (`PARTIAL_OR_VIOLATED` -> `11 kişiyi tamamlayamadı / kısıt ihlali`) ve cümle insan diline çevrilmeli: `Optimizasyon Farkı: Klasik "fiyat/performans sırasıyla tek tek oyuncu seçme" yöntemi bu kısıtlarla yalnızca 10 oyuncuda tıkandı ve +€25.1M değer fırsatı üretebildi. Matematiksel optimizasyon ise eksiksiz 11 kişilik kadro kurarak toplam kadro verimliliğinde +%25,6 artış ve +€48.3M değer fırsatı sağladı.` |
| `tab_optimizer.py:200` | `YEREL XAI · 6 EKSENLİ RADAR` | `YEREL XAI` akademik jargon. | `OYUNCU KARNESİ · DEĞERLEME NEDENLERİ` |
| `tab_optimizer.py:238` | `Slot: GK` | İngilizce `Slot:`. | `Mevki: Kaleci (GK)` veya `Görev: Kaleci` |
| `tab_optimizer.py:243-253` | `Güncel TM (V)`, `ML Adil Değer (V̂)`, `Performans & OVR` / `FC25 Yok` | `TM (V)`, `V̂` ham semboller. | `Piyasa Değeri`, `Modelin Biçtiği Değer`, `Saha Performansı` (alt: `EA FC 25 Puanı: 76` veya `FC 25 Kaydı Yok`) |
| `tab_optimizer.py:345-362` | Tablo sütunları: `Slot`, `Piyasa V (€M)`, `Adil Değer V̂ (€M)`, `Fırsat ΔV (€M)`, `Fark (Log)`, `Perf (0–100)` | `Slot`, `V`, `V̂`, `ΔV`, `Fark (Log)` ham semboller. | `Mevki`, `Piyasa Değeri (€M)`, `Adil Değer (€M)`, `Değer Fırsatı (€M)`, `Göreli İskonto (%)` veya `Log Sapma`, `Performans (0–100)` |
| `tab_optimizer.py:385` | `UEFA Lig-Bazlı Tahmini Brüt Yıllık Maaş Proksisi (yalnızca ILP maliyet hesabında...)` | `Proksisi`, `ILP`, `ML`. | `*Tahmini Yıllık Maaş: Liglerin UEFA maaş/değer oranlarına göre hesaplanır; yalnızca bütçe hesabına katılır, oyuncunun adil değer tahmininde kullanılmaz.` |

### 3.3. Taktik Saha Görselleri (`app/pitch_viz.py` + `round1_pitch.png` / `round1_builder_pitch.png`)

| Dosya : Satır | Mevcut Metin / Görsel | Sorun | Önerilen Karşılık |
|---|---|---|---|
| `pitch_viz.py:47-74` | `"Fenerbahce"` eksik alias | Gerçek PNG'de `Fenerbahce` (`ç` olmadan) basılıyor (İrfan Can, Szymanski, Škriniar). | `"Fenerbahce": "Fenerbahçe"`, `"Besiktas": "Beşiktaş"`, `"Basaksehir": "Başakşehir"`, `"Kasimpasa": "Kasımpaşa"`, `"Goztepe": "Göztepe"` vb. tüm Türkçe karakterler düzeltilmeli. |
| `pitch_viz.py:252-258, 463-470` | `İ. Eğribayat [TR] / Fenerbahce · 27y · P63 / €3.4M \| +€1.7M` | `[TR]`, `[MD]` terminal etiketi gibi; `27y · P63` anlaşılmıyor (`P63` nedir?); `€3.4M \| +€1.7M` etiketsiz. | `İ. Eğribayat · TR` / `Fenerbahçe · 27 yaş · Skor 63` / `€3.4M · Fırsat +€1.7M` (kısa ve net; `MD` yerine `Mevki Dışı` uyarısı). |
| `pitch_viz.py:283, 305-306, 494` | `∑ΔV: +€48.3M`, `Yeşil: Fırsat (ΔV > 0) · Kırmızı: Şişkin (ΔV < 0)` | Ham `∑ΔV`, `ΔV > 0` sembolleri ve alt satır **çerçeve dışında kesilmiş**! | `Toplam Değer Fırsatı: +€48.3M · Toplam Maliyet: €59.9M` + alt lejant (kutu İÇİNDE!): `Yeşil: Değerinin altında (Fırsat) · Kırmızı: Piyasa değeri yüksek · Altın halka: İncelenen oyuncu` |

### 3.4. Sekme 2 — Kadro Kurucu (`app/tabs/tab_squad_builder.py`)

| Dosya : Satır | Mevcut Metin / Sızan Kod | Sorun | Önerilen Doğal Türkçe Karşılık |
|---|---|---|---|
| `tab_squad_builder.py:93-96` | `[Fırsat]`, `[Şişkin]`, `[Adil]` | Köşeli parantezli terminal etiketleri dropdown içinde mekanik duruyor. | `Fırsat ·` / `Pahalı ·` / `Adil ·` (veya nokta ayraçlı sade biçim). |
| `tab_squad_builder.py:176` | `(Fark=+0.34, z=-1.45)` | Risk uyarısında ham `Fark=` ve `z=` istatistik kodu! | `(piyasa fiyatı tahminin %32 üzerinde)` gibi anlaşılır yüzde farkı! |
| `tab_squad_builder.py:417-418` | `Önerilen roller: Attacking Midfield, Central Midfield` | `slot.preferred_tm_sub_positions` doğrudan **İngilizce** Transfermarkt alt mevki adlarını basıyor! | Türkçe sözlükten geçir: `On Numara, Merkez Orta Saha`! |
| `tab_squad_builder.py:494-496` | `[Fırsat] Oyuncu ... · V €12.0M · ΔV +€4.1M · P 72` | `V`, `ΔV`, `P` şifreli kısaltmalar. | `Fırsat · Oyuncu — Kulüp (TR1 · ST) · Piyasa €12.0M · Fırsat +€4.1M · Skor 72` |
| `tab_squad_builder.py:532` | `Fırsat (z=+1.12)` | `z=+1.12` ortalama okura anlamsız. | `Değerinin Altında (Fırsat)` (z-skoru istenirse tooltip'te) |
| `tab_squad_builder.py:584` | `Stage 2 değerleme modeliyle sınıflandırılır` | **`Stage 2`** iç proje aşama kodu! | `makine öğrenmesi değerleme modeliyle analiz edilir` |
| `tab_squad_builder.py:638` | `ILP 11 Yükle` | `ILP 11` ne demek? | `Optimum 11'i Sahaya Al` |
| `tab_squad_builder.py:743, 935, 940` | `NET FİNANSAL FARK (∑ΔV)`, `0-1 ILP OPTİMUM`, `Net ∑ΔV`, `Ort. Perf` | Sembolik/kısaltmalı kutular. | `TOPLAM DEĞER FARKI`, `MODELİN ÖNERDİĞİ 11`, `Değer Farkı`, `Ort. Performans` |
| `tab_squad_builder.py:770` | `Ort. Fark: +0.112` | Anlamsız log sayısı. | `Değerleme Dengesi: +%11,8` |
| `tab_squad_builder.py:882` | `Aynı Bütçeyle (€210.5M) 0-1 ILP ile Karşılaştır` | `0-1 ILP` yerine değer önerisi. | `Aynı Bütçeyle (€210.5M) Modelin Kuracağı En İyi 11 ile Kıyasla` |

### 3.5. Sekme 3 — Anomali & Vaka (`app/tabs/tab_scouting.py`)

| Dosya : Satır | Mevcut Metin / Sızan Kod | Sorun | Önerilen Doğal Türkçe Karşılık |
|---|---|---|---|
| `tab_scouting.py:47-51` | `OOF DEĞERLEME`, `sıfır-sızıntılı 10-katlı Out-of-Fold ML tahminleri, %90 Conformal güven aralıkları` | **Ağır akademik/AI jargonu** açılış cümlesinde! | `GERÇEK HAYAT TESTİ · 2023–2026 TAKİBİ` · `Üç dikkat çekici oyuncuyu (Jack Grealish, Cengiz Ünder ve Youssef En-Nesyri) mercek altına aldık: Modelin oyuncunun kendi verisini görmeden yaptığı adil değer tahminleri, 2023–2026 arasında gerçekleşen piyasa değeri değişimleriyle ne kadar örtüştü?` |
| `tab_scouting.py:77` | `tag_txt = f"{cls} (z={z:+.2f})"` -> **`Overvalued (z=-1.56)`**, **`Undervalued (z=+0.98)`** | **P0 KRİTİK SIZINTI!** Ham İngilizce sınıf adları doğrudan Türkçe vaka kartlarının başlığında! | `Pahalı Fiyatlanmış (Şişkin)` / `Değerinin Altında (Fırsat)` / `Adil Değerinde` |
| `tab_scouting.py:81, 136` | `2024–25: 30 dk · 2023–24 OOF`, `Nedensel OOF (V̂)` | `OOF`, `Nedensel OOF (V̂)` okunmuyor. | `2024–25'te 30 dk oynadı · 2023–24 Tahmini` / `Modelin 2023–24 Tahmini` |
| `tab_scouting.py:102` | `Havuz: 500min_2024_25`, `Havuz: 900min_2024_25` | **P0 SIZINTI!** Ham JSON kimlik dizgisi! | `Geniş Havuz (≥500 dk)` / `Ana Havuz (≥900 dk)` |
| `tab_scouting.py:141` | **`Played only 30 domestic minutes in 2024-25 (excluded from >=900m and >=500m pools per protocol); scored strictly out-of-sample in 2023-24 (1,029 …`** | **P0 KRİTİK SIZINTI!** Cengiz Ünder kartında kesilmiş **ham İngilizce not** basılıyor! | Tamamen Türkçe, editoryal 2 cümlelik özet: `2024–25 sezonunda ligde yalnızca 30 dakika süre alabildiği için sezon ana havuzuna alınmadı; bir önceki sezonun (2023–24) verileriyle değerlendirildi. Piyasa değeri €14M'dan (2024) önce €7.5M'a (2025), ardından €4.0M'a (2026) gerileyerek süreklilik kaybı riskini doğruladı.` |
| `tab_scouting.py:162, 204-205` | `LOG-LOG DEĞERLEME TARAYICISI`, `ΔV > 0: 932`, `ΔV < 0: 916` | Ham sembol ve teknik başlık. | `PİYASA DEĞERİ — ADİL DEĞER HARİTASI` · `Fırsat (Ucuz): 932 oyuncu` · `Pahalı (Şişkin): 916 oyuncu` |
| `tab_scouting.py:255-259` | Tablo sütunları: `V (€M)`, `V̂ (€M)`, `ΔV (€M)`, `Fark`, `Z` | Tek harfli şifreli sütunlar. | `Piyasa (€M)`, `Adil Değer (€M)`, `Fark (€M)`, `Sapma (Log)`, `Standart Skor` |
| `tab_scouting.py:278, 287` | `UNDERVALUED LİSTESİ`, `OVERVALUED RİSK LİSTESİ` | İngilizce eyebrow'lar! | `EN YÜKSEK FIRSAT ADAYLARI`, `EN YÜKSEK AŞIRI FİYATLANMA RİSKİ` |

### 3.6. Sekme 4 — Model & XAI (`app/tabs/tab_models_xai.py` + `app/charts.py` + `src/models/config.py`)

| Dosya : Satır | Mevcut Metin / Sızan Kod | Sorun | Önerilen Doğal Türkçe Karşılık |
|---|---|---|---|
| `tab_models_xai.py:47`, `charts.py:372` | **`Stacking_SLSQP_Convex`**, **`Stacking_NNLS_Ridge`**, `OLS`, `Ridge`, `ElasticNet` | Ham Python anahtar adları KPI'da, grafikte ve tabloda! | Kullanıcı dostu model adları sözlüğü: `Birleşik Model (Önerilen — CatBoost+LGBM+XGB)`, `Birleşik Model (Ridge Katmanlı)`, `Klasik Doğrusal (OLS)`, `Ridge Regresyon`, `ElasticNet` vb. |
| `tab_models_xai.py:52-68` | `Holdout Test R²`, `10-Katlı OOF & Conformal`, `p = 3.36e-03`, `Wilcoxon & DM-MAE` | Bilimsel doğruluk korunarak anlaşılır başlık + açıklama gerekiyor. | `Test Başarısı (R²)`, `Çapraz Doğrulama & Güven Bandı`, `Klasik Modellere Üstünlük` (alt: `İstatistiksel olarak anlamlı, p = 0.0034`) |
| `tab_models_xai.py:92-101` | `Test R² %95 GA`, `Test RMSE (Log)`, `Euro MdAPE (%)`, `Euro MCR` | `MdAPE`, `MCR` açıklanmadan sütun başlığı olmuş. | Sütun tooltip (`help=`) zorunlu: `Medyan Hata (% · MdAPE)` ("Ortalama bir oyuncuda tahminin gerçek değerden yüzdesel sapması"), `Kalibrasyon Oranı (MCR)` ("1.00 = sıfır sapma"). |
| `tab_models_xai.py:131-133` | `TreeSHAP Maks. Log Hatası 1.14e-05`, `LMDI Euro Maks. Hata €0.0000`, `Birebir Kesin Toplamsallık` | Güzel bir denetim ama ne anlama geldiği belirsiz. | `Doğrulama: Modelin her faktöre ayırdığı Euro katkılarının toplamı, oyuncunun adil değerine kuruşu kuruşuna eşittir (maks. hata < €0.01).` |
| `src/models/config.py:403-498` + `shap_global_by_position.json:91` | **`On Pitch Goal Diff Per90`** (#8 sırada canlı tabloda!) + toplam **38 çevrilmemiş İngilizce SHAP özniteliği** + **`Kulüp Takım Kalitesi (LOO OVR)`** (#2 sırada!) | **P0 SIZINTI!** `FEATURE_DISPLAY_TR` eksik olduğu için 38 özellik ham İngilizce Title-Case olarak grafik ve tablolara düşüyor! Ayrıca `LOO OVR` ("Leave-One-Out") anlaşılmıyor. | 38 eksik özniteliğin tamamı `FEATURE_DISPLAY_TR` içine doğal Türkçe eklenecek (örn. `on_pitch_goal_diff_per90` -> `Sahadayken Takım Gol Farkı / 90 dk`, `avg_min_per_app` -> `Maç Başına Ortalama Süre`, `win_rate_played` -> `Oynadığı Maçlarda Galibiyet %`); `club_loo_avg_ovr` -> `Takım Arkadaşlarının Ortalama Kalitesi`. |
| `tab_models_xai.py:187-232` | `Out-of-Time Backtest`, `Q5–Q1 Spread`, `MW p`, `Cliff's δ`, grafikte `HC3 β₁ = ... (p = ...)` | Bu grafiğin proje için en güçlü kanıt olduğunu okur anlamıyor! | `Geçmiş Yıllarda Gerçekleşen Piyasa Testi (12 Aylık Takip)` · Alt özet: `En ucuz %20 (Fırsat) ile en pahalı %20 (Şişkin) arasındaki 12 aylık getiri farkı: +48.5 puan (istatistiksel olarak güçlü kanıt).` |
| `tab_models_xai.py:240-269` | **`DF[5]: regime, method, rmse_mean, mae_mean, r2_imp_mean, runtime_sec_mean`**; `IterativeImputer_BayesianRidge`; **`st.write({...})` ham Python JSON ağacı**; **`DF[6]: model_a, model_b, delta_rmse_a_minus_b, dm_hln_mse_p_holm`** | **P0 SIZINTI!** Açılır panel içinde tamamen ham İngilizce veri çerçeveleri ve ham `st.write(dict)` JSON dump'ı var! | Tüm sütunlar Türkçeleştirilmeli, `st.write(dict)` yerine temiz KPI satırı veya biçimlendirilmiş tablo kullanılmalı, `BlockMAR_FC25_10pct` -> `FC 25 Blok Eksikliği (%10)`, `IterativeImputer_BayesianRidge` -> `Yinelemeli Regresyon (Bayesian Ridge)` olarak gösterilmeli. |

### 3.7. Sekme 5 — Duyarlılık (`app/tabs/tab_sensitivity.py` + `app/charts.py`)

| Dosya : Satır | Mevcut Metin / Sızan Kod | Sorun | Önerilen Doğal Türkçe Karşılık |
|---|---|---|---|
| `tab_sensitivity.py:38-39, 148, 157` | `KARŞI-OLGUSAL LABORATUVAR`, `REGÜLASYON GÖLGE MALİYETİ`, `Amaç Fonksiyonu Ablasyonu (Kalibre vs. xG+xA)` | Ağır iktisat/ML jargonu; spor yöneticisi için yabancı. | `SENARYO VE POLİTİKA TESTLERİ` · `Yabancı Kuralı Değişirse Kadro Kalitesi Nasıl Etkilenir?` · `Neden Sadece Gol ve Asiste Bakmak Savunmayı Çökertir?` |
| `tab_sensitivity.py:130, 140, 153, 163, 176` | **5 ADET HAM İNGİLİZCE `snake_case` DATAFRAME** (`budget_eur_m`, `strict_feasible`, `ilp_objective`, `greedy_status: PARTIAL_OR_VIOLATED`, `foreign_rule_preset`, `shadow_cost_pct`, `mode_label`, `gk_avg_perf`, `01_Anadolu_XI_15M_4231_TFF12p2`, `jaccard_overlap`) | **P0 SIZINTI!** Tüm 5 tablo doğrudan JSON sütun isimleriyle ve iç senaryo kodlarıyla ekrana basılıyor! | Her tablo için özel Türkçe görüntüleme dönüştürücüsü yazılmalı: gereksiz teknik sütunlar elenmeli, kalanlar Türkçe başlık + `€%.1fM` / `%+.1f%%` biçimlendirmesi almalı, `01_Anadolu_XI_15M_4231_TFF12p2` -> `Anadolu Kulübü · €15M · 4-2-3-1 (TFF 12+2)` olmalı. |
| `charts.py:594-595, 629-633, 665` | `Maksimum Bütçe B_max (€M)`, `Amaç Fonksiyonu Değeri (Z*)`, `Açgözlü: Değer/€`, `Optimal Amaç Değeri (Z*)` | `B_max`, `Z*`, `Açgözlü` soyut ve kafa karıştırıcı. | `Toplam Bütçe Limiti (€M)`, `Toplam Kadro Verimlilik Puanı`, `Basit Sıralı Seçim (Fiyat/Verim)`, `Basit Sıralı Seçim (Önce Yıldızlar)` |

### 3.8. Sekme 6 — Metodoloji (`app/tabs/tab_methodology.py`)

| Dosya : Satır | Mevcut Metin / Sızan Kod | Sorun | Önerilen Doğal Türkçe Karşılık |
|---|---|---|---|
| `tab_methodology.py:30-45` | `RapidFuzz ≥%90`, `10-katlı OOF Stacking GBDT`, `Hoffman–Kruskal tam tekmodüler alt-mevki ataması`, `elastik slack mekanizması` | 4 adımlı akış şeması genel okura da hitap etmeli; şu an tez jürisi dışındakini anında kaybediyor. | Her adım kartında 1 sade Türkçe cümle ("Ne yapar?") + altında ince teknik dipnot ("Nasıl yapar?"). |
| `tab_methodology.py:123-124` | `` `highest_market_value_in_eur` ``, `` `annual_wage_eur` ``, `` `club_total_market_value` ``, `` `perf_score_0_100` `` | Ham veritabanı sütun adları düz metinde. | `kariyer zirve piyasa değeri, tahmini maaş, kulüp toplam kadro değeri ve performans endeksi` (kod adları istenirse küçük bir teknik dipnotta verilebilir). |

### 3.9. Ortak Grafik Kütüphanesi (`app/charts.py`)

| Dosya : Satır | Mevcut Metin | Sorun | Önerilen Doğal Türkçe Karşılık |
|---|---|---|---|
| `charts.py:193, 201-211` | `LMDI Katkı`, `SHAP Değerleme Açıklaması`, `Taban €6.9M → Adil €12.1M · %90 GA ... · TM €8.0M`, `Adil Piyasa Değerine Katkı (€M, LMDI)` | `LMDI`, `%90 GA`, `TM` kısaltmaları açıklamasız. | Başlık: `Bu Oyuncunun Değerini Neler Belirliyor?` · Alt başlık: `Lig ortalaması €6.9M → Model tahmini €12.1M (Piyasa: €8.0M)` · Eksen: `Tahmini Değere Katkı (€M)` · Hover: `Değere Katkısı: +€2.40M`. |
| `charts.py:267, 279, 300-302` | `ΔV: €+4.10M \| Fark_log: +0.342`, `Adil Fiyatlama (V = V̂)`, `Transfermarkt Değeri V_i (€M, Log)`, `Duan-Düzeltmeli Adil Değer V̂_i (€M, Log)` | `Fark_log`, `V_i`, `V̂_i`, `Duan-Düzeltmeli` ham ekonometri dili! | Başlık: `Piyasa Fiyatı mı, Gerçek Değer mi? (6 Lig Karşılaştırması)` · X ekseni: `Transfermarkt Piyasa Değeri (€M · Log Ölçek)` · Y ekseni: `Modelin Hesapladığı Adil Değer (€M · Log Ölçek)` · Çizgi: `Tam Adil Fiyat Çizgisi (Üstü: Fırsat · Altı: Pahalı)` · Hover: `Değer Farkı: +€4.10M (Fırsat)`! |
| `charts.py:447` | `4 Aşamalı Veri Katmanı Ablasyonu (6 Lig · Test R²)` | `Ablasyon` yerine herkesin anlayacağı başlık. | `Her Yeni Veri Kaynağı Tahmin Gücünü Ne Kadar Artırıyor?` |
| `charts.py:494` | `4 Ana Mevkide Ekonomik SHAP Blok Payları (%)` | `SHAP Blok Payları` soyut. | `Hangi Mevkide Piyasa Değerini En Çok Ne Belirliyor? (%)` |

---

## 4. Sekme Sekme Açıklayıcılık (`Açıklayıcılık`) Boşluk Haritası

Bir spor direktörü veya meraklı futbol okuru her sekmeye girdiğinde **5 saniye içinde** (a) bu sayfanın hangi soruyu yanıtladığını, (b) ekrandaki sonucun ana hikayesini ve (c) grafiklerin nasıl okunacağını anlayabilmelidir. Mevcut eksikler ve gerekli editoryal içerikler:

### Yan Menü (Kontrol Paneli)
- **Mevcut Durum:** 18 widget alt alta yığılmış; kullanıcı ilk defa geldiğinde hangi 3 ayarın gerçekten önemli olduğunu (Bütçe, Diziliş, Strateji) gelişmiş ayarlardan ayırt edemiyor.
- **Gerekli İyileştirme:**
  - En üste 1 cümlelik yönlendirme: *"Kulüp profilinizi seçin veya bütçeyi kaydırın; kadro anlık güncellenir."*
  - Temel 5 kontrolü (Kulüp Profili, Diziliş, Bütçe, Maliyet Türü, Strateji, Yabancı Kuralı) ana alanda tut; `Bireysel Min. Performans`, `Min. Piyasa Değeri`, `Kulüp Seviyesi`, `Alt Mevki`, `Esnek B Planı` gibi ince ayarları **"Gelişmiş Gerçekçilik Filtreleri"** başlığı altında düzenli ve kısa Türkçe açıklamalarla topla.

### Sekme 1 — Optimum Kadro
- **Eksik 1 — "Bu Kadro Neden Seçildi?" Dinamik Editoryal Özeti (KRİTİK):** Şu an sayfa sadece sayısal KPI ve ham `0-1 ILP vs. Açgözlü` kutusu veriyor. Bunun yerine veriden dinamik üretilen 2–3 cümlelik doğal Türkçe bir **"Kadro Özeti"** paragrafı eklenmeli:
  > *Örnek şablon:* *"€60.0M bütçe ve 4-2-3-1 dizilişi için seçilen bu 11 oyuncu, toplam €59.9M maliyetle piyasa değerinin €48.3M altında fiyatlandığı öngörülen fırsatları bir araya getiriyor. En yüksek değer avantajını **Samuel Chukwueze (+€10.1M)** ve **Adama Boiro (+€7.5M)** sağlarken, **İrfan Can Eğribayat** ve **Zeki Çelik** yerli oyuncu dengesini koruyor. Kadronun ortalama yaşı 26,4 ve saha içi performans ortalaması 65,3."*
- **Eksik 2 — Oyuncu Radar ve SHAP Grafiği Okuma Rehberi:** Sağdaki "Oyuncu Derin Analizi" panelinde iki grafik alt alta açıklama olmadan duruyor. Her seçilen oyuncu için otomatik 1–2 cümlelik **Dinamik Değerleme Yorumu** üretilmeli:
  > *Örnek:* *"Model, 6 lig ortalaması (€6.9M) üzerine **İrfan Can Eğribayat**'ın kulüp kalitesi (+€3.2M) ve yaş profili (+€0.8M) nedeniyle değer eklerken, genel yetenek puanı (−€1.3M) aşağı yönlü etki yapıyor. Sonuçta €5.1M adil değer hesaplanıyor — güncel piyasa değerinin €1.7M üzerinde."*
- **Eksik 3 — `Perf (0–100)` ve `Fırsat (ΔV)` Nedir?** İlk kez gören kullanıcı için küçük, kapanabilir veya tek satırlık bir **"Metrikler Ne Anlama Gelir?"** kılavuzu (`Piyasa Değeri`: Transfermarkt güncel değeri · `Adil Değer`: Modelin performans, yaş ve lig gücüne göre biçtiği değer · `Değer Fırsatı`: Adil Değer − Piyasa Değeri; artıysa ucuz fırsat · `Performans Skoru`: Mevkidaşlarına göre 0–100 saha içi katkı).

### Sekme 2 — Kadro Kurucu
- **Eksik 1 — Soğuk Boş Başlangıç Ekranı:** İlk açıldığında `0.0 / 100 · Not —` ve bomboş bir saha geliyor. Kullanıcının "bunu neden kullanayım?" sorusuna anında yanıt veren sıcak bir başlangıç çağrısı ve 2 hazır buton açıklaması gerekiyor (*"Süper Lig'in en değerli 11'ini test et"*, *"Modelin önerdiği 11'i yükleyip üzerinde oyna"*).
- **Eksik 2 — 5 Boyutlu Skor Neye Göre Veriliyor?** Sağdaki 5 sütunlu grafikte `Saha İçi Performans (%35)`, `Finansal Sağlık (%30)` vb. var ama kullanıcı puanının neden 64.2 (Not B) olduğunu anlamıyor. Skoru en çok yükselten ve en çok düşüren 1'er boyutu vurgulayan 1 cümlelik dinamik tanı eklenecek (*"Kadronun en güçlü yanı saha performansı (74,2), ancak 5 oyuncunun piyasa değerinin şişkin olması finansal sağlık puanını (42,8) aşağı çekiyor."*).
- **Eksik 3 — Eşit Bütçe Kıyaslaması Yorumu:** Kullanıcı "Aynı Bütçeyle Kıyasla" dediğinde sadece iki küçük sayı kutusu çıkıyor. Yanına 1 cümlelik net yorum eklenmeli: *"Aynı €210M bütçeyle model, sıfır şişkin oyuncuyla +14,8 puan daha dengeli ve €62M daha avantajlı bir 11 kurabiliyor."*

### Sekme 3 — Anomali & Vaka
- **Eksik 1 — 3 Vaka Kartında Hikâye ve Dürüstlük Eksikliği:** Bu 3 kart projenin vitrini! Her kartın altında grafiğe geçmeden önce 2 cümlelik **Türkçe Vaka Hükmü** olmalı:
  - **Jack Grealish:** *"2024–25'te 715 dakikada 1G+1A üretmesine rağmen €28M piyasa değerini koruyordu; model €19.6M adil değerle aşırı fiyatlandığını işaretledi. 2026'da değeri €20.0M'a (%−28,6) inerek öngörüyü birebir doğruladı."*
  - **Cengiz Ünder:** *"2024–25'te yalnızca 30 dakika oynayarak form sürekliliğini kaybetti; 2023–24 sonrası piyasa değeri €14M'dan önce €7.5M'a, 2026'da €4.0M'a geriledi."*
  - **Youssef En-Nesyri:** *"2024–25'te 20G+6A performansıyla model tarafından €34.4M değer biçilerek Süper Lig iskontosu tespit edildi. 2025–26'da süre ve gol düşüşüyle piyasa değeri €17.0M'a geriledi — bu da değerleme modelinin geçmiş sezon performansına dayandığını ve ertesi yılki form düşüşünü önceden bilemeyeceğini şeffaf biçimde gösterir."* (Bu dürüst not akademik güveni 10 kat artırır!)
- **Eksik 2 — Dağılım Grafiği (Scatter) Okuma Rehberi:** Grafiğin hemen üstüne tek satırlık okuma anahtarı eklenmeli: *"Kesikli altın çizginin **üzerindeki** yeşil noktalar performansına göre ucuz (fırsat), **altındaki** kırmızı noktalar ise pahalı (şişkin) oyuncuları gösterir. Herhangi bir noktanın üzerine gelerek detayını görebilirsiniz."*

### Sekme 4 — Model & XAI
- **Eksik 1 — 4 Ana Grafiğin Her Birinde "Bu Grafik Ne Kanıtlıyor?" Bandı:**
  - *Model Kıyaslama:* *"Ağaç tabanlı birleşik modelimiz %90,1 açıklayıcılık (R²) ile hem %80 proje hedefini hem de klasik doğrusal modelleri istatistiksel olarak anlamlı biçimde geride bırakıyor."*
  - *4 Aşamalı Veri Katmanı:* *"Yalnızca yaş ve lig bilgisiyle başlayan tahmin gücü, maç istatistikleri, EA FC 25 gözlemci verileri ve FBref gelişmiş metrikleri eklendikçe adım adım yükseliyor."*
  - *4 Mevki Ekonomik Sürücüleri:* *"Kalecilerde ve savunmacılarda gözlemci yetenekleri ile yaş belirleyici olurken, forvetlerde saha içi gol/asist üretiminin piyasa değerindeki payı belirgin biçimde artıyor."*
  - *Zamansal Doğrulama (D1 → D10):* **PROJE VİTRİNİ!** Net açıklama zorunlu: *"Sol uçtaki D1 grubu modelin 'en pahalı/şişkin' dediği oyuncular; bir yıl sonra ortalama değer kaybettiler. Sağ uçtaki D10 grubu ise modelin 'en büyük fırsat' dediği oyuncular; bir yıl sonra en yüksek değer artışını yakaladılar. Basamakların soldan sağa düzenli yükselmesi, modelin piyasadaki fiyat düzeltmelerini önceden yakaladığını kanıtlıyor."*

### Sekme 5 — Duyarlılık
- **Eksik 1 — 4 Karşı-Olgusal Grafiğin Her Birinde "Spor Direktörü İçin Çıkarım" Notu:**
  - *Bütçe Sınırı:* *"Bütçe arttıkça kadro kalitesi önce hızla yükseliyor, €75M–€100M bandından sonra ek her milyon Euro'nun getirisi yavaşlıyor (azalan verimler). Ayrıca matematiksel optimizasyon, her bütçede basit sıralı seçime açık ara fark atıyor."*
  - *Performans ↔ Fırsat Dengesi:* *"Sola yaklaştıkça bütçe dostu fırsat ağırlıklı, sağa yaklaştıkça anlık saha performansı yüksek kadrolar oluşur; `0.50` noktası dengeli orta yolu verir."*
  - *TFF Yabancı Kuralı:* *"Serbest pazara kıyasla TFF 12+2 kuralının kadro verimliliğindeki daralma payı çok sınırlıdır; ancak eski katı 8+3 kuralında yerli kıtlığı nedeniyle kalite kaybı keskinleşir."*
  - *Gol/Asist (xG+xA) Kıyaslaması:* *"Yalnızca gol ve asist beklentisiyle kadro kurulduğunda kaleci ve savunma oyuncuları görünmezleşip kalite çöküyor; mevkiye özel kalibre performans skoru tüm hatlarda dengeyi koruyor."*

### Sekme 6 — Metodoloji
- **Eksik 1 — Her Matematiksel Formülün Yanında "Sade Dille Anlamı":** LaTeX denklemleri TÜBİTAK jürisi için çok değerli — kesinlikle korunmalı! Ancak her denklemin hemen altında 1–2 cümlelik *"Bu denklem ne söylüyor?"* açıklaması olmalı (örneğin Duan Smearing için: *"Piyasa değerleri €50 bin ile €200 milyon arasında çok geniş dağıldığı için model logaritmik ölçekte öğrenir; tekrar Euro'ya dönerken oluşabilecek sistematik eksik tahmini Duan düzeltmesi dengeler."*).

---

## 5. Sanatsal Yön Eleştirisi ve Yeni Editoryal Tasarım Önerisi

### Neden Mevcut Tasarım "Yapay Zekâ Şablonu" Gibi Görünüyor?
- **Renk:** `#09090B` (soğuk mavi-siyah) + `#111317` + `#22C55E` (Tailwind neon yeşil) + `#E11D48` (Tailwind rose) — yüz binlerce AI-üretimi SaaS şablonunun birebir DNA'sı.
- **Tipografi:** Başlıklarda ve metinde tek tip `Inter` — hiçbir editoryal kişilik veya karakter zıtlığı yok.
- **Kontrast:** `TEXT_MUTED = #71717A`, `#111317` yüzey üzerinde yalnızca **3.89:1** kontrast üretiyor (WCAG AA minimum `4.5:1` altında!). Eyebrow'lar, eksen rakamları, kart alt bilgileri çamurlu ve zor okunur kalıyor.
- **Düzen:** Her şey `st.container(border=True)` kutusuna alınmış; beyaz boşluk (nefes alanı) ve görsel hiyerarşi yerine tekdüze kutu ızgarası var.

### Önerilen Özgün Sanat Yönetimi: **"Gece Stadyum Kağıdı" (Financial Times × The Athletic × Socrates Dergi)**

Abartısız, oyuncaklı olmayan, yüksek zanaatlı bir **sıcak koyu editoryal** kimlik:

#### A. Renk Paleti (Sıcak Obsidyen + Fildişi Mürekkep + Miras Çim Yeşili + Editoryal Pirinç)

| Token | Eski (AI Zinc) | Yeni (Editoryal) | Rol ve Kontrast Doğrulaması |
|---|---|---|---|
| `BG_CANVAS` | `#09090B` | **`#121110`** | Sıcak obsidyen ana tuval (soğuk siyah yerine derin mürekkep) |
| `BG_SIDEBAR` | `#0C0E12` | **`#171513`** | Sıcak koyu arduvaz yan menü |
| `BG_SURFACE` | `#111317` | **`#1B1916`** | Editoryal panel yüzeyi (organik derinlik) |
| `BG_SURFACE_ALT` | `#161920` | **`#24211D`** | İkincil yükseltilmiş hücre / hover yüzeyi |
| `BORDER_SUBTLE` | `#22252D` | **`#302C26`** | Sıcak bronz alt tonlu 1px ince çizgi |
| `BORDER_DIVIDER` | `#1E2128` | **`#26231F`** | Bölüm ayırıcı ince çizgi |
| `TEXT_PRIMARY` | `#F4F4F5` | **`#F3EFE6`** | Sıcak fildişi gazete kağıdı beyazı (**~15.5:1** kontrast!) |
| `TEXT_SECONDARY` | `#A1A1AA` | **`#C4BDB1`** | Sıcak taş grisi gövde metni (**~9.4:1** kontrast!) |
| `TEXT_MUTED` | `#71717A` | **`#9C9488`** | Sıcak kalay grisi etiket/alt bilgi (**~5.8:1** — WCAG AA+!) |
| `ACCENT_EMERALD` | `#22C55E` | **`#2FA36B`** | Miras çim yeşili (Fırsat / birincil vurgu — neon değil, basılı dergi tonu) |
| `ACCENT_GOLD` | `#D97706` | **`#D4A359`** | Editoryal pirinç altın (Adil değer / vaka vurgusu / editoryal özet şeridi) |
| `ACCENT_CORAL` | `#E11D48` | **`#D95B5B`** | Pişmiş toprak kırmızısı (Şişkin değerleme / risk sinyali) |
| `PITCH_TURF_DARK/LIGHT` | `#10281D / #132F22` | **`#152D21 / #193527`** | Zengin, sıcak stadyum çimi + `#E6E0D4` (`alpha=0.32`) fildişi saha çizgileri |

> **Not:** `.streamlit/config.toml` da aynı sıcak temele (`backgroundColor = "#121110"`, `secondaryBackgroundColor = "#1B1916"`, `textColor = "#F3EFE6"`, `primaryColor = "#2FA36B"`) güncellenmeli; böylece yerel Streamlit widget'ları (slider, multiselect, dataframe başlıkları) CSS'le çelişmeden bütünleşir.

#### B. Tipografi (Tam Türkçe Karakter Destekli Dergi Hiyerarşisi)
- **Editoryal Başlıklar (`FONT_SERIF`):** **`'Newsreader'`** (veya `'Source Serif 4'`, `wght@500;600`) — `ğ, ş, ı, İ, ö, ü, ç` harfleri kusursuz. Yalnızca ana sayfa başlığı (`.masthead-title`), büyük bölüm başlıkları (`.sec-title`) ve editoryal özet alıntılarında kullanılmalı. Bu tek hamle siteyi "yazılımcı şablonu" görünümünden çıkarıp **Socrates / The Athletic / FT** seviyesine taşır!
- **Arayüz Gövde (`FONT_SANS`):** **`'IBM Plex Sans'`** (veya `'Source Sans 3'`, `wght@400;500;600`) — `Inter`'in jenerik AI hissini kırar, küçük boyutlarda ve Türkçe metinlerde son derece net okunur.
- **Sayısal Veriler (`FONT_MONO`):** **`'IBM Plex Mono'`** (`font-variant-numeric: tabular-nums`) — yalnızca Euro tutarları, R² ve skor sütunlarında.
- **Büyük Harf Disiplini:** Her kutuda `UPPERCASE MONO EYEBROW` tekrarından vazgeç; doğal Türkçe cümle düzeni (*sentence case*) ve ince pirinç üst çizgiler kullan.

#### C. Kutu Yorgunluğunu Kırmak (Editoryal Akış & Boşluk Ritmi)
- Her bölümü `st.container(border=True)` içine hapsetme!
- Ana anlatı bölümleri (ör. Tab 1 dinamik "Kadro Özeti" şeridi, Tab 3 Vaka Denetimleri üst girişi, Tab 4–5 bölüm geçişleri) açık tuval üzerinde geniş dikey boşluk (`margin-top: 1.6rem`) ve tek bir ince sıcak üst çizgiyle (`border-top: 1px solid #302C26`) nefes alsın.
- Çerçeveli yüzey (`#1B1916`) yalnızca etkileşimli çalışma alanları (taktik saha, oyuncu dosyası, skor panosu, filtre çubuğu) için ayrıldığında sayfada gerçek bir **ön plan / arka plan derinliği** doğar.
- Yeni bir **`.editorial-lead`** bileşeni (sol `3px solid #D4A359` pirinç çizgi, sıcak hafif yüzey `#1B1916`, `0.92rem` rahat satır aralığı `1.62`) ve **`.chart-guide`** okuma rehberi bileşeni (grafik altı/üstü 1–2 cümlelik sade Türkçe açıklama) eklenmeli.

#### D. Taktik Saha ve Plotly Grafik Zanaatı
- **Taktik Saha (`app/pitch_viz.py`):**
  - `pad_top=12.5, pad_bottom=19.0` düzeltmesiyle `ylim` gerçekten `(-12.3, 108.1)` aralığına çekilmeli; üst başlık kutusu kale direğine çarpmamalı, alt özet + lejant **ikisi birden** alt çerçevenin içine rahatça oturmalı.
  - Seçili oyuncu vurgulandığında (`Victor Osimhen` örneği) beyaz halka oyuncunun kırmızı/yeşil değerleme rengini **asla silmemeli** — dışa sıcak pirinç altın seçim halkası, içe değerleme durum rengi (veya kart üstünde renkli üst şerit) konmalı.
  - `LCB` ve `RCB` kartlarının yatay ayrımı (`y_nudge = ±2.4`) artırılarak ceza yayı üzerindeki sıkışma çözülmeli.
  - Matplotlib font yığını `["Segoe UI", "IBM Plex Sans", "Liberation Sans", "DejaVu Sans"]` olarak ayarlanarak "ham Matplotlib script" görüntüsü yumuşatılmalı.
- **Plotly Grafikleri (`app/charts.py`):**
  - Grafik arka planları yeni sıcak paletle (`rgba(27, 25, 22, 0.85)`, grid `rgba(243, 239, 230, 0.07)`) eşleşmeli; fontlar `IBM Plex Sans` + `IBM Plex Mono` olmalı; eksen ve hover metinleri %100 sade Türkçe olmalı.

---

## 6. Mobil Deneyim (`390px` / `768px`) ve Teknik Kalite Denetimi

### 6.1. Mobil UX Zayıflıkları

| # | Konum | 390px / 768px'te Ne Oluyor? | Somut Çözüm |
|---|---|---|---|
| **M1** | `app/main.py:438-444` & `styles.py:115-121` | 18 kontrolün tamamı mobilde kapalı olan yan menüde. Mobil özet çubuğundaki `"Parametreler için sol üst menüyü (>) açın"` uyarısı `#71717A` düşük kontrastlı (`3.89:1`) ve Streamlit'in gerçek sol üst ikonunu (`»` / yan menü düğmesi) net anlatmıyor. | Özet çubuğunda kontrastı yüksek pirinç vurgu ile `"Ayarları değiştirmek için sol üstteki » menüsünü açın"` yaz; ayrıca çok kullanılan **Bütçe / Diziliş / Profil** bilgisini net Türkçe rozetlerle göster. |
| **M2** | `app/styles.py:292-296` | Yatay sekme listesinde `scrollbar-width: none` var ama sağ kenarda kaydırılabilirlik ipucu yok; 390px telefonda kullanıcı yalnızca ilk 3 sekmeyi görüp `Model & XAI`, `Duyarlılık`, `Metodoloji` sekmelerini hiç fark etmeyebilir. | `tab-list` kapsayıcısına sağ kenarda ince gradient fade maskesi (`mask-image: linear-gradient(to right, #000 88%, transparent 100%)`) veya ince görünür kaydırma izi ekle. |
| **M3** | `app/tabs/tab_squad_builder.py:827-870` | 4 kişilik savunma satırı (`LB, LCB, RCB, RB`) masaüstünde dar sütunlarda (`~110px`) buton metnini kırıyor; `<=640px` mobilde ise Streamlit'in sütun yığması nedeniyle **11 adet tam genişlikli dikey butona** (~550px yükseklik!) dönüşüyor. | 4'lü hatları `2+2` (sol/sağ bek + iki stoper) şeklinde 2'li satırlara bölerek hem masaüstünde metin kırılmasını hem mobilde sonsuz buton duvarını önle; buton içine durum noktası (`●`) + kısa net ad koy. |
| **M4** | `app/styles.py:61-62` | `.stApp { overflow-x: hidden; }` ve `.main { overflow-x: hidden; }` mobil Safari'de yapışkan (`sticky`) tablo başlıklarını bozabilir ve taşan öğeleri sessizce keser. | `overflow-x: clip;` kullan. |
| **M5** | `app/pitch_viz.py:196, 266, 314` | 390px telefonda 7.9"×10.9" pitch resmi küçüldüğünde `7.25pt` kart metinleri ve `6.8pt` alt lejant mikroskobikleşiyor; ayrıca şu an alt lejant kesiliyor. | `ylim` düzeltmesiyle birlikte kart fontunu `7.6pt` civarına, alt özet/lejantı `7.8pt–8.2pt`'ye çek ve kart içini 3 sade, nefes alan satırda tut. |
| **M6** | `app/charts.py:303-306, 498-499, 597, 634` | Scatter (6–7 öğe), SHAP blok (6 öğe) ve Pareto grafiklerinde alt lejantlar (`y=-0.24` / `-0.30`) 390px ekranda iki-üç satıra sarılınca grafiğin altından taşabilir veya x-ekseni başlığıyla çakışabilir. | Alt lejantlarda `b` marjını yeterli tut (`b=80–95` çok öğeli grafiklerde) veya `y=-0.28`, `title` metinlerini 1 kısa satıra indir (uzun alt açıklamayı Plotly başlığından çıkarıp HTML `.chart-guide` içine al — mobilde 10 kat daha temiz sarılır!). |
| **M7** | `tab_optimizer.py:345-365` & `tab_sensitivity.py` | 17 sütunlu kadro tablosu mobilde sağa kaydırma gerektiriyor ama kullanıcıya hiçbir ipucu verilmiyor; ayrıca ilk 5 sütun mobilde en kritik bilgiyi taşımalı. | Tabloların hemen üstüne mobilde görünen küçük bir `"← Tabloyu yana kaydırarak tüm sütunları görebilirsiniz →"` ipucu koy ve en kritik sütunları (`Mevki`, `Oyuncu`, `Kulüp`, `Maliyet`, `Adil Değer`, `Fırsat`, `Performans`) en sola al. |

### 6.2. Teknik Kalite ve Streamlit Cloud Bulguları

| # | Şiddet | Dosya : Satır | Bulgu ve Kök Neden | Çözüm |
|---|---|---|---|---|
| **T1** | **P0** | `app/pitch_viz.py:141-151, 190-191, 308-317` | **Kesinleştirilmiş `mplsoccer` `ylim` Geometri Hatası:** `VerticalPitch(pitch_type="opta", pad_top=7.8, pad_bottom=12.4)` eksen `aspect=1.5441` nedeniyle gerçek `ylim=(-8.03, 105.05)` üretiyor! Bu yüzden `header_box` (`y=101.6..106.4`) üstten, `footer_box` (`y=-11.4..-5.0`) alttan kırpılıyor ve `y=-9.9` lejantı eksen dışına düşüyor. | `pad_top=12.5, pad_bottom=19.5` (gerçek `ylim ≈ (-12.6, 108.1)`) yap; `header_box` ve `footer_box` koordinatlarını bu gerçek eksen içine tam oturt ve PNG çıktısını tekrar piksel piksel doğrula. |
| **T2** | **P1** | `app/main.py:471-515` | **Tüm 6 Sekmenin Her Rerun'da Çalışması:** `st.tabs` gizli sekmelerin gövdesini de her etkileşimde çalıştırır. Tab 1'de oyuncu seçerken Tab 3'ün 1.848 noktalı scatter'ı, Tab 4'ün 4 grafiği ve Tab 5'in 4 grafiği her seferinde yeniden inşa edilir. | En azından statik/ön-hesaplanmış Tab 4 ve Tab 5 grafik kurucularını `@st.cache_data` ile önbelleğe al (veya Tab 1 oyuncu inceleyici / Tab 2 kurucu / Tab 3 tarayıcı için Streamlit `>=1.50` uyumlu `@st.fragment` değerlendir; yan menü bağımlılıklarına dikkat ederek). |
| **T3** | **P1** | `app/main.py:44-64` | **`app/data_loader.py` `_UI_REV` Hot-Reload Dışında:** `data_loader.py` yalnızca `_opt_reloaded` True olduğunda reload ediliyor. `data_loader.py` güncellenirse Streamlit Cloud canlı oturumunda eski sürüm kalabilir. | `data_loader.py` ve `src/models/config.py` (SHAP Türkçe adları değişeceği için!) için de `_UI_REV` kontrolü ve reload zinciri ekle. |
| **T4** | **P1** | `tab_optimizer.py:9`, `tab_squad_builder.py:10` | **`matplotlib.pyplot` Import Sırası:** Her iki sekme `matplotlib.pyplot` modülünü `app.pitch_viz` (`matplotlib.use("Agg")`) importundan ÖNCE çağırıyor. Bağımsız import/test durumunda GUI backend hatası üretebilir. | `app/main.py` en üstüne (diğer importlardan önce) `import matplotlib; matplotlib.use("Agg")` ekle ve sekme dosyalarında da `pitch_viz`'i `pyplot`'tan önce import et. |
| **T5** | **P1** | `tab_optimizer.py`, `tab_squad_builder.py`, `tab_scouting.py`, `tab_methodology.py` | **Dağınık Satır İçi Sabit Hex Renkleri:** `#F4F4F5`, `#A1A1AA`, `#71717A`, `#22C55E`, `#1E2128` gibi eski palet renkleri 25+ yerde HTML `style="..."` içine gömülmüş. Tema değiştiğinde eski soğuk zinc tonları kalıntı bırakır! | Tüm inline renkleri `app/styles.py` CSS sınıflarına (`var(--text)`, `var(--text-sec)`, `var(--text-muted)`, `var(--accent)`, `var(--divider)`) taşı. |
| **T6** | **P1** | `tab_models_xai.py:257` | **Ham `st.write(dict)` Çıktısı:** Gelişmiş tanılar içinde ham Python sözlük ağacı basılıyor. | Temiz 4'lü `st.columns` / KPI veya biçimlendirilmiş 2 sütunlu özet tablosuyla değiştir. |
| **T7** | **Bilgi** | `requirements.txt:3` | **`streamlit>=1.50.0` Uyumluluk Kontrolü:** Kullanılan tüm `st.*` API'leri (`width="stretch"`, `st.dialog`, `st.column_config.ProgressColumn`, `st.tabs`, `st.container(border=True)`) Streamlit `1.50.0+` ile uyumludur. Yeni geliştirmelerde 1.69'a özel (`st.card`, `st.echarts_chart`, `st.space`, `st.menu_button` vb.) API'lerden **kaçınılmalıdır** (`requirements.txt` `>=1.50.0` sözleşmesi korunmalı). | Mevcut `>=1.50.0` güvenli API seti içinde kal. |

---

## 7. `ui_ux_architect` İçin Önceliklendirilmiş Eylem Listesi

### P0 — Derhal Çözülmesi Gereken Kritik Kusurlar (Siteyi "AI Slop"tan Kurtaran Ana Hamleler)
1. **Tam Jargon ve Sızıntı Temizliği (Bölüm 3'teki tüm P0 maddeler):**
   - `PARTIAL_OR_VIOLATED` (Tab 1), `Stacking SLSQP Convex` (Masthead & Tab 4), `Slack = 0` & `J=1.00` (Tab 1 üst şerit — teknik açılır panele taşı), `COND-G1-04`, `perf_score_0_100`, `B_max`, `Ā_max`, `Q_min`, `V_i`, `x_i = 1/0`, `Fark_i > 0` (Yan menü), `Overvalued/Undervalued (z=...)` & `500min_2024_25` & **İngilizce Cengiz Ünder notu** (Tab 3), `Slot:` (Tab 1), İngilizce `preferred_tm_sub_positions` (Tab 2 modal), **7 ham İngilizce `snake_case` tablo + `st.write(dict)`** (Tab 4 & Tab 5), **`src/models/config.py` içindeki 38 eksik Türkçe SHAP özniteliği + `LOO OVR`** (`On Pitch Goal Diff Per90` dahil!).
2. **Taktik Saha Geometri ve Görsel Hata Düzeltmesi (`app/pitch_viz.py`):**
   - `pad_top=12.5, pad_bottom=19.5` ile `ylim` kırpma ve alt lejant taşma hatasını kesin olarak çöz; `Fenerbahce` vb. Türkçe kulüp adlarını düzelt; seçili oyuncu vurgusunda kırmızı/yeşil değerleme sinyalini koru; `LCB`/`RCB` kart aralığını aç; `27y · P63` / `[TR]` / `∑ΔV` ifadelerini sade Türkçeye çevir; yeni sıcak çim + fildişi paletini uygula.
3. **Yeni Editoryal Sanat Yönetimi ("Gece Stadyum Kağıdı"):**
   - `.streamlit/config.toml` + `app/styles.py` + `app/charts.py` + tüm sekmelerde sıcak obsidyen (`#121110`), sıcak arduvaz (`#1B1916`), fildişi (`#F3EFE6`), WCAG AA+ kalay (`#9C9488`), miras çim yeşili (`#2FA36B`), pirinç altın (`#D4A359`) ve pişmiş toprak kırmızısı (`#D95B5B`) paletine geç.
   - Tipografiyi **`Newsreader` (veya `Source Serif 4`) + `IBM Plex Sans` + `IBM Plex Mono`** üçlüsüne geçir; tüm satır içi eski hex renkleri CSS değişkenlerine taşı; her bölümü kutuya hapsetmeyi bırakıp nefes alan editoryal akış kur.
4. **6 Sekmenin Tamamına İnsan Anlatısı ve Okuma Rehberleri Ekle:**
   - Tab 1: Dinamik **"Bu Kadro Neden Seçildi?"** 2–3 cümlelik editoryal özet + seçili oyuncu için dinamik **1–2 cümlelik SHAP değerleme yorumu** + tek satırlık **"Metrik Rehberi"**.
   - Tab 2: Sıcak başlangıç yönlendirmesi + 5 boyutlu skorda dinamik güçlü/zayıf yön tanısı + eşit bütçe kıyaslama özeti.
   - Tab 3: Grealish, Cengiz Ünder ve En-Nesyri için 2'şer cümlelik dürüst, gazeteci kalitesinde Türkçe vaka hükümleri + scatter okuma anahtarı.
   - Tab 4 & Tab 5: Her grafiğin hemen üstüne/altına **".chart-guide" ("Bu Grafik Ne Anlatıyor?")** 1–2 cümlelik sade Türkçe çıkarım bandı + anlaşılır grafik başlıkları.
   - Tab 6: 4 aşamalı akış kartlarında sade Türkçe özet + her LaTeX formülüne 1 cümlelik düz Türkçe çeviri.

### P1 — Mobil Deneyim ve Teknik Dayanıklılık İyileştirmeleri
5. **Mobil Kullanılabilirlik (390px / 768px):**
   - Yan menüde temel 5–6 ayarı öne çıkarıp ileri filtreleri sade başlıklı açılır gruba topla; mobil üst çubuk kontrastını ve `»` menü yönlendirmesini güçlendir.
   - Yatay sekme çubuğuna sağ kenar kaydırma fade ipucu ekle.
   - Tab 2'deki 4'lü hat butonlarını mobilde yığılmayı ve masaüstünde metin kırılmasını önleyecek dengeli 2'li/3'lü satırlara düzenle.
   - `.stApp` için `overflow-x: hidden` yerine `overflow-x: clip` kullan; geniş tablolara mobil kaydırma ipucu ekle; uzun Plotly alt başlıklarını HTML `.chart-guide` katmanına taşıyarak mobilde eksen/lejant sıkışmasını gider.
6. **Performans ve Hot-Reload Güvencesi:**
   - `app/main.py` en üstüne `matplotlib.use("Agg")` koy; `data_loader.py` ve `src/models/config.py` modüllerini `_UI_REV` yenileme zincirine ekle.
   - Tab 4 ve Tab 5'in statik grafik üreticilerini (veya JSON bazlı figürlerini) `@st.cache_data` ile önbelleğe alarak etkileşim hızını artır; yan menüden bağımsız etkileşimli bölümlerde (Tab 3 tarayıcı) `@st.fragment` değerlendir.

### P2 — Son Zanaat ve Detay Cilası
7. **Mikro Tipografi ve Sayı Biçimlendirme Tutarlılığı:** Türkçe sayı/yüzde biçiminde tutarlılık (`+%25,6` veya `+%25.6` tüm uygulamada tek standart), kısa ve tutarlı kulüp adları, tüm veri tablolarında sütun `help=` açıklamaları.
8. **Görsel QA Doğrulaması (Tur 2):** Tüm değişikliklerden sonra hem Tab 1 hem Tab 2 `pitch_viz` PNG'leri yeniden üretilip piksel piksel doğrulanmalı, `AppTest` ile 0 sızıntı / 0 hata / 0 uyarı testi geçilmeli ve tüm 6 sekme Tur 2 denetimine sunulmalıdır.
