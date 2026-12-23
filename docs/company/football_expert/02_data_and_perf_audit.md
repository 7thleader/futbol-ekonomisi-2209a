# DEÜ Football Economics Labs — Kapı 1 (Gate 1): Futbol Alanı, Gözlemcilik ve Performans İndeksi Denetim Raporu

- **Doküman Kodu:** `FE-AUDIT-01`
- **Denetleyen Birim:** Chief Football Officer & Taktik / Gözlemcilik (Scouting) Uzmanı (`football_expert`)
- **Denetlenen Çıktılar:**
  - `data/processed/players_master_900min.parquet` (1.848 oyuncu, 171 öznitelik)
  - `data/processed/players_master_500min.parquet` (2.229 oyuncu, 171 öznitelik)
  - `data/processed/entity_resolution_audit.csv` (100 satırlık eşleştirme denetim örneklemi)
  - `data/processed/case_studies_longitudinal.parquet` (11 oyuncu × 3 sezon = 33 satır)
- **Tarih:** 2026-12-22

---

## 1. Yönetici Özeti ve Kapı 1 (Gate 1) Alan Kararı

> **KAPİ 1 ALAN KARARI: ANA VERİ SETİ ONAYLI (PASS) — 1 HIZLI DÜZELTME (`case_studies_longitudinal.parquet` Rafa Silva ID) + 1 KRİTİK SIZINTI KARA LİSTESİ (`annual_wage_eur`) İLE FAZ 2'YE GEÇİŞ ONAYLANDI.**

1. **Ana Veri Setleri (`900min` & `500min`) — Kusursuz Gözlemci Kalitesi:** 100/100 satırlık `entity_resolution_audit.csv` örneklemi ve tüm 1.848 oyuncu üzerindeki çapraz taramamızda **sıfır yanlış oyuncu eşleşmesi (`0/1.848` GK–saha oyuncusu çakışması, `0` kardeş/adaş hatası)** tespit edilmiştir. EA FC25'in lisanssız Serie A kulüp adları (`Bergamo Calcio`, `Latium`, `Lombardia FC`) ve Ocak 2025 kış transferleri (`Mika Biereth`, `Julio Enciso`, `Florian Grillitsch`, `Georgios Masouras`, `Halil Dervişoğlu`) eksiksiz çözülmüştür.
2. **Yakalanan Tek ETL Hatası (`case_studies_longitudinal.parquet`):** Ana veri setinde (`players_master_900min.parquet`) **Rafa Silva (`player_id=238055`, Beşiktaş FWD, 3.096 dk, 12G+6A, €9M)** %100 doğru olmasına karşın, `case_studies_longitudinal.parquet` dosyasında `"Rafa"` dize araması yanlışlıkla Portekiz `PO1` ligindeki **Vitória Guimarães kalecisi `player_id=870187` ("Rafa", €200K, 0 dk)** kaydını çekmiş ve üzerine Beşiktaşlı Rafa Silva'nın FC25 istatistiklerini (`OVR 83, PAC 93, DRI 86`) bindirmiştir. `software_engineer` bu sorguyu doğrudan `player_id=238055` ile düzeltmelidir.
3. **Kırmızı Alarm — Faz 2 Hedef Sızıntısı Guardrail (`annual_wage_eur`):** Veri denetimimizde `annual_wage_eur` (`wage_source = 'estimated_uefa_league_tier'`) değişkeninin $\ln(\text{market\_value\_eur})$ ile korelasyonunun **`r = 0.9815`** (`ES1: 0.9895`, `IT1: 0.9897`, `L1: 0.9878`, `GB1: 0.9827`, `TR1: 0.9581`) olduğu saptanmıştır. **`annual_wage_eur` kesinlikle Faz 2 ML değerleme modellerine GİRMEMELİ**, yalnızca Faz 3 (0-1 ILP) isteğe bağlı maaş dahil bütçe ($C_i + W_i$) kısıtında kullanılmalıdır!
4. **`perf_score_0_100` vs. Naif `xG + xA` Ampirik Zaferi:** Piyasa değeri bilgisi kullanmadan hesaplanan `perf_score_0_100` indeksinin gerçek logaritmik piyasa değeriyle korelasyonu **`r = 0.5787`** ($r^2 = 0.335$) iken, TÜBİTAK önerisi baz metriği `perf_score_baseline_xg_xa` yalnızca **`r = 0.2877`** ($r^2 = 0.083$) düzeyinde kalmıştır (**4.0× daha fazla açıklanan varyans!**). Ayrıca naif metrik kalecilerin medyanını **`0.00`**'a çökerterek Faz 0 teorik eleştirimizi ampirik olarak doğrulamıştır.

---

## 2. Varlık Çözümleme (Entity Resolution) ve Gözlemci Doğrulaması

### 2.1 `entity_resolution_audit.csv` (100/100 Birebir Denetim)

`entity_resolution_audit.csv` dosyasındaki 100 eşleşmenin tamamı (45 FBref + 55 SoFIFA FC25) satır satır gerçek futbol bilgisiyle doğrulanmıştır:
- **Doğruluk Oranı:** **100 / 100 (%100.0)** — sıfır yanlış eşleşme (false positive).
- **Zorlu Kış Transferi / Kiralık Eşleşmeleri (Doğru Çözüldü):**
  - `Mika Biereth` (TM: `AS Monaco`, FC25: `SK Sturm Graz` — Ocak 2025 transferi, yaş 21.6/21.0, Danimarka, FWD)
  - `Georgios Masouras` (TM: `VfL Bochum`, FC25: `Olympiacos FC` — kış 2025 kiralık)
  - `Florian Grillitsch` (TM: `Real Valladolid CF`, FC25: `TSG Hoffenheim` — kış 2025 kiralık)
  - `Julio Enciso` (TM: `Ipswich Town`, FC25: `Brighton` — kış 2025 kiralık)
  - `Ionuț Radu` (TM: `Venezia FC`, FC25: `Lombardia FC` [= Inter Milan] — Şubat 2025 transferi)
  - `Halil Dervişoğlu` (TM: `Gaziantep FK`, FC25: `Galatasaray` — 2024-25 kiralık)
- **EA FC25 Lisanssız İtalyan Kulüp Takma Adları (Doğru Çözüldü):** `Raoul Bellanova` (`Atalanta BC` ↔ `Bergamo Calcio`), `Mattia Zaccagni` (`Lazio` ↔ `Latium`), `Ionuț Radu` (`Venezia` ↔ `Lombardia FC`).
- **Tek İsim / İspanyol-Portekiz-Brezilya Kuralları (Doğru Çözüldü):** `Juan Cruz` ↔ `Juan Cruz Armada` (Osasuna, 32 yaş DEF — Leganés'teki genç adaşıyla karıştırılmadı!), `Jordan` ↔ `Jordan Pefok`, `Adrián San Miguel` ↔ `Adrián`, `Luiz Júnior` ↔ `Luiz Lúcio Reis Júnior`, `José Copete` ↔ `Copete`, `Peque Fernández` ↔ `Peque`, `Yarek Gasiorowski` ↔ `Yarek`, `Kepa Arrizabalaga` ↔ `Kepa`, `Vicente Guaita` ↔ `Guaita`, `Alfon González` ↔ `Alfon`.

### 2.2 Tüm 1.848 Oyuncu Üzerinde Tam Tarama ve Kardeş / Adaş Testi

| Güvenlik / Bütünlük Testi | Sonuç (1.848 Oyuncu) | Gözlemci Yorumu |
| :--- | :---: | :--- |
| Kaleci (`GK`) ↔ Saha Oyuncusu FC25 / FBref Çapraz Hatası | **0 / 1.848** | Sıfır mevki kirlenmesi; Full SoFIFA GK veri seti eksiksiz entegre edilmiş! |
| Düşük Piyasa Değeri (<€1M) + Yüksek OVR (≥80) + Yaş < 32 | **0 / 1.848** | Hiçbir amatör/genç oyuncu yanlışlıkla süperstar FC25 kartıyla eşleşmemiş. |
| Ünlü Kardeşler & Adaşlar (`Thuram`, `Williams`, `Hernández`, `Fofana`, `Mendy`, `Yılmaz`) | **%100 Doğru** | Marcus/Khéphren Thuram, Iñaki/Nico/Neco Williams, Theo/Cucho/Aridane/Javi Hernández, Wesley/Youssouf/Yahia/Malick Fofana, Ferland/Batista Mendy, Barış Alper/Kartal/Mert/Burak Yılmaz hatasız ayrıştırılmış. |
| Yüksek Piyasa Değeri (≥€25M) + Düşük OVR (<70) (11 Oyuncu) | **11/11 Gerçek Patlama** | `Dean Huijsen` (OVR 68→€60M), `Myles Lewis-Skelly` (58→€45M), `Lucas Bergvall` (68→€38M), `Nico Paz` (69→€35M), `Nick Woltemade` (69→€30M), `Mika Biereth` (68→€30M), `Marc Casadó` (65→€30M), `Tom Bischof` (68→€30M), `Mikel Jauregizar` (64→€30M), `Pietro Comuzzo` (60→€25M), `Tyler Dibling` (59→€25M). Tümü 2024-25'te patlama yapan gerçek U23 yıldızlar! |
| **Tek Bulunan Hata (`case_studies_longitudinal.parquet`)** | **1 / 11 Oyuncu** | `Rafa Silva` (`238055`, Beşiktaş) yerine `Rafa` (`870187`, Vitória Guimarães GK) çekilmiş. Düzeltme gerekiyor (`software_engineer`). |

---

## 3. Mevki Bazlı `perf_score_0_100` vs. Naif `xG + xA` Ampirik Denetimi

### 3.1 Mevki Dağılım Özeti (N = 1.848, 2024-25 Sezonu, ≥900 Dk)

| Ana Mevki | N | `perf_score_0_100` Ort. (Medyan) | `perf_score_0_100` Min–Maks (Tavan/Taban %) | `perf_score_baseline_xg_xa` Ort. (Medyan) | Gözlemci Yorumu |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`GK`** | 142 | **60.38** (61.19) | 15.0 – 98.0 (%1.4 / %1.4) | **0.50 (0.00)** | Naif `xG+xA` kalecileri tamamen siliyor; `perf_score_0_100` kurtarış/PSxG-GA/CS/GA90 ile doğru ayrıştırıyor. |
| **`DEF`** | 686 | **55.79** (56.08) | 15.0 – 98.0 (%1.0 / %1.2) | **11.98 (9.72)** | Naif metrikte Van Dijk `8.69`, Dani Vivian `8.80`, Davinson Sánchez `15.06` alırken; `perf_score_0_100` elit savunmacıları `88–98` bandına taşıyor. |
| **`MID`** | 552 | **51.84** (48.36) | 15.0 – 98.0 (%1.1 / %1.1) | **25.04 (21.42)** | Naif metrikte Pedri (`33.3`), Kimmich (`32.2`), Mac Allister (`28.8`) ezilirken; `perf_score_0_100` hepsini Top-10'a çıkarıyor. |
| **`FWD`** | 468 | **50.28** (48.62) | 15.0 – 98.0 (%1.1 / %1.1) | **51.46 (48.25)** | Her iki metrik de elit hücumcuları yakalıyor; ancak `perf_score_0_100` lig zorluğu + dakika güvenilirliği ekliyor. |
| **Toplam** | **1.848** | **53.54** | **r(log MV) = 0.5787** | **r(log MV) = 0.2877** | Tavan/taban doygunluğu yalnızca %1.1 (sağlıklı winsorize kesim). |

### 3.2 Mevki Bazlı Top-10 ve Bottom-5 Futbol Gerçekçiliği Denetimi

#### A. Kaleci (`GK`, N = 142)
- **Top 10:** `Mile Svilar` (Roma, IT1, **98.0**, +0.22 PSxG-GA/90, %77.5 kurtarış — *2024-25 Serie A Yılın Kalecisi!*), `Vanja Milinković-Savić` (Torino, IT1, **98.0**, +0.31 PSxG-GA/90), `Alisson` (Liverpool, GB1, **97.9**), `Unai Simón` (Athletic Club, ES1, **96.8**, 0.67 GA/90, %47.6 CS), `Jordan Pickford` (Everton, GB1, **96.2**), `Finn Dahmen` (Augsburg, L1, **95.2**, +0.38 PSxG-GA/90 — *Bundesliga şut önleme lideri!*), `Ederson` (Man City, GB1, **93.6**), `Fernando Muslera` (Galatasaray, TR1, **92.8**, 0.91 GA/90, %38.2 CS), `Yann Sommer` (Inter, IT1, **92.7**), `Djordje Petrovic` (Strasbourg, FR1, **92.7**, +0.32 PSxG-GA/90).
- **Bottom 5:** `Deniz Dönmezer` (Adana Demirspor, 2.79 GA/90, %0 CS, `18.98`), `Nediljko Labrovic` (Augsburg, -0.41 PSxG-GA/90, %56.8 kurtarış, `18.14`), `Tarık Çetin` (Rizespor, 2.20 GA/90, `15.07`), `Onurcan Piri` (Kayserispor, 2.27 GA/90, `15.00`), `Vedat Karakuş` (Adana Demirspor, 2.89 GA/90, `15.00`).
- **Gözlemci Notu:** Olağanüstü ayırt edicilik! Dikkat çekici anekdot: Naif `xG+xA` metriğinde Muslera (`6.52`) ve Ederson (`6.45`) dışındaki tüm elit kaleciler `0.00` puan almıştır (Muslera 18 Mayıs 2025 Kayserispor şampiyonluk maçında penaltı attığı için!).

#### B. Defans (`DEF`, N = 686)
- **Top 10:** `Daniel Muñoz` (Crystal Palace, GB1 RB, **98.0**, 4G+6A), `Virgil van Dijk` (Liverpool, GB1 CB, **98.0** — *naif xG+xA: 8.69!*), `Dani Vivian` (Athletic Club, ES1 CB, **98.0** — *naif: 8.80!*), `Trent Alexander-Arnold` (Liverpool, GB1 RB, **98.0**), `Joško Gvardiol` (Man City, GB1 CB/LB, **98.0**), `Antonee Robinson` (Fulham, GB1 LB, **98.0**, 10A), `Maximilian Mittelstädt` (Stuttgart, L1 LB, **98.0**, 1G+8A), `Jules Koundé` (Barcelona, ES1 RB, **97.9**), `Aaron Wan-Bissaka` (West Ham, GB1 RB, **97.5**), `Marcos Llorente` (Atlético, ES1 RB, **96.8**).
- **Bottom 5:** `Jovan Manev` (Adana Demirspor), `Burak Yılmaz` (Hatayspor), `Mithat Pala` (Rizespor), `Abdoulaye Bamba` (Angers), `Willy Kambwala` (Villarreal) — tümü `15.0`.
- **Gözlemci Notu:** Hem elit stoperler (`Van Dijk`, `Vivian`, `Gvardiol`) hem iki yönlü elit bekler (`Muñoz`, `TAA`, `Robinson`, `Mittelstädt`, `Koundé`) dengeli biçimde zirvede; küme düşen/zayıf savunma hatları tabanda!

#### C. Orta Saha (`MID`, N = 552)
- **Top 10:** `Joshua Kimmich` (Bayern, L1 DM, **98.0**), `Bruno Fernandes` (Man Utd, GB1 AM, **98.0**), `Nadiem Amiri` (Mainz, L1 CM, **98.0** — *2024-25 Bundesliga'nın en büyük Moneyball orkestra şefi!*), `Enzo Fernández` (Chelsea, GB1 CM, **98.0**), `Cole Palmer` (Chelsea, GB1 AM, **98.0**, 15G+9A), `Pedri` (Barcelona, ES1 CM, **98.0** — *naif: 33.26!*), `Jude Bellingham` (Real Madrid, ES1 AM, **97.9**), `Florian Wirtz` (Leverkusen, L1 AM, **97.6**, 10G+13A), `Alexis Mac Allister` (Liverpool, GB1 CM, **97.6**), `Hakan Çalhanoğlu` (Inter, IT1 DM, **97.5**).
- **Bottom 5:** `Melih İbrahimoğlu` (Konyaspor), `Archie Gray` (Tottenham, €38M!), `Han-Noah Massengo` (Auxerre), `Baran Gezek` (Kayserispor), `Mory Gbane` (Reims) — tümü `15.0`.
- **Taktik İstisna Notu (`Archie Gray`):** 19 yaşındaki €38M'lik Archie Gray'in tabanda görünmesi veri hatası değil, **gerçek bir saha içi rol kaymasıdır**: Transfermarkt onu `Defensive Midfield (MID)` olarak etiketlerken, Tottenham'ın 2024-25 sakatlık krizinde sezon boyu acil durum **stoperi (CB)** oynatıldığı için (0G, 0A, 2.63 takım yenilen gol/90) orta saha yaratıcılık/ilerletme metrikleri sıfırlanmıştır. Bu örnek, makalede **"veriye dayalı skauting + teknik gözlem birleşimi"** için mükemmel bir niteliksel vaka notudur!

#### D. Forvet / Hücum (`FWD`, N = 468)
- **Top 10:** `Mohamed Salah` (Liverpool, **98.0**, 29G+18A), `Raphinha` (Barcelona, **98.0**, 18G+12A), `Kylian Mbappé` (Real Madrid, **98.0**, 31G+3A), `Ousmane Dembélé` (PSG, **98.0**, 21G+8A, 1.736 dk!), `Omar Marmoush` (Frankfurt, **98.0**, 22G+12A), `Bradley Barcola` (PSG, **97.6**, 14G+11A), `Harry Kane` (Bayern, **96.3**, 26G+10A), `Michael Olise` (Bayern, **95.9**, 12G+18A), `Leroy Sané` (Bayern, **93.1**), `Ademola Lookman` (Atalanta, **92.7**).
- **Bottom 5:** `Álex Sola` (Getafe), `Gökdeniz Bayrakdar` (Bodrum FK), `Anuar` (Valladolid), `Pedro Brazão` (Bodrum FK), `Bertuğ Yıldırım` (Getafe) — tümü `15.0`.
- **Gözlemci Notu:** Birebir 2025 Ballon d'Or / Avrupa Altın Ayakkabı kısa listesiyle örtüşmektedir!

---

## 4. Trendyol Süper Lig (`TR1`) & Katman-1 / Katman-2 Kalibrasyon Denetimi

### 4.1 Ligler Arası `perf_score_0_100` Dağılım Dengesi

| Lig | Kademe | N | FBref Katman-1 Oranı | `perf_score_0_100` Ort. | Medyan | Maks. | Gerçek TM Medyan (€M) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GB1` (Premier League)** | Tier-1A | 318 | %98.4 | **64.16** | 64.71 | 98.00 | €24.0M |
| **`L1` (Bundesliga)** | Tier-1B | 274 | %98.5 | **55.00** | 54.74 | 98.00 | €7.0M |
| **`ES1` (La Liga)** | Tier-1B | 338 | %97.9 | **53.89** | 53.11 | 98.00 | €6.0M |
| **`IT1` (Serie A)** | Tier-1B | 339 | %96.8 | **52.87** | 50.94 | 98.00 | €7.0M |
| **`FR1` (Ligue 1)** | Tier-1C | 279 | %98.6 | **52.84** | 51.24 | 98.00 | €7.0M |
| **`TR1` (Süper Lig)** | Tier-2A | 300 | %0.0 (Katman-2) | **42.13** | 40.32 | **92.82** | €1.3M |

### 4.2 Trendyol Süper Lig Top-15 ve Yıldız Oyuncu Karnesi

| Sıra | Oyuncu | Kulüp | Mevki | Yaş | Dk | G / A | FC25 OVR | TM Değer (€M) | `perf_score_0_100` | Naif `xG+xA` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Fernando Muslera** | Galatasaray | GK | 39.0 | 3.059 | 1 / 1 | 81 | €0.8M | **92.82** | 6.52 |
| 2 | **Victor Osimhen** | Galatasaray | FWD | 26.5 | 2.324 | 26 / 5 | 87 | €70.0M | **92.00** | 100.00 |
| 3 | **Lucas Torreira** | Galatasaray | MID | 29.4 | 2.768 | 5 / 5 | 83 | €13.0M | **91.25** | 36.03 |
| 4 | **Abdülkerim Bardakcı** | Galatasaray | DEF | 30.8 | 2.758 | 3 / 2 | 79 | €7.0M | **90.86** | 18.08 |
| 5 | **Fred** | Fenerbahçe | MID | 32.3 | 2.582 | 5 / 6 | 81 | €10.0M | **90.67** | 42.49 |
| 6 | **Davinson Sánchez** | Galatasaray | DEF | 29.0 | 2.649 | 3 / 1 | 80 | €20.0M | **88.88** | 15.06 |
| 7 | **Youssef En-Nesyri** | Fenerbahçe | FWD | 28.1 | 2.002 | 20 / 6 | 83 | €24.0M | **85.67** | 100.00 |
| 8 | **Filip Kostić** | Fenerbahçe | MID | 32.7 | 1.963 | 1 / 8 | 82 | €5.0M | **80.06** | 45.73 |
| 9 | **Dušan Tadić** | Fenerbahçe | FWD | 36.6 | 2.496 | 11 / 14 | 83 | €2.2M | **77.92** | 99.89 |
| 10 | **Mert Günok** | Beşiktaş | GK | 36.3 | 3.060 | 0 / 0 | 77 | €1.0M | **77.44** | 0.00 |
| 11 | **Gabriel Sara** | Galatasaray | MID | 26.0 | 2.306 | 2 / 9 | 76 | €22.0M | **74.50** | 47.57 |
| 12 | **Dominik Livaković** | Fenerbahçe | GK | 30.5 | 1.923 | 0 / 1 | 80 | €9.0M | **74.41** | 5.19 |
| 13 | **Ciro Immobile** | Beşiktaş | FWD | 35.4 | 2.025 | 15 / 4 | 82 | €2.2M | **73.80** | 93.58 |
| 14 | **Simon Banza** | Trabzonspor | FWD | 28.9 | 2.555 | 19 / 5 | 80 | €14.0M | **73.66** | 93.68 |
| 15 | **Milan Škriniar** | Fenerbahçe | DEF | 30.4 | 1.821 | 3 / 1 | 81 | €15.0M | **73.29** | 21.91 |
| *Diğer* | **Gedson Fernandes** (BJK) `72.49`, **Rafa Silva** (BJK) `69.09`, **Edin Džeko** (FB) `68.22`, **Uğurcan Çakır** (TS) `68.05`, **Barış Alper Yılmaz** (GS) `67.64`, **Sebastian Szymański** (FB) `66.87`, **Yunus Akgün** (GS) `58.37`. | | | | | | | | | |

### 4.3 Süper Lig Kalibrasyon Değerlendirmesi (Güçlü Yönler & 2 Nüans)

- **Genel Kalibrasyon Kararı — SON DERECE GERÇEKÇİ:** Süper Lig ortalamasının (`42.13`) Big-4 (`52.8–55.0`) ve Premier League (`64.16`) altında konumlanması, ancak elit Süper Lig yıldızlarının (`Osimhen 92.0`, `Torreira 91.3`, `Fred 90.7`, `Davinson Sánchez 88.9`, `En-Nesyri 85.7`) Big-5 üst-orta/elit bandına yaklaşabilmesi (ve hiçbir TR1 oyuncusunun `98.0` Salah/Mbappé/Van Dijk tavanını haksız yere geçmemesi) **futbol açısından mükemmel dengededir**.
- **Nüans 1 — Baskın Kulüp Takım-Halesi (Muslera `92.82`, Abdülkerim `90.86`):** Katman-2 kaleci ve defans formülleri bireysel `PSxG-GA` / `Tackles+Interceptions` yerine takım yenilen gol/90, clean sheet ve PPM kullandığından, Galatasaray'ın 2024-25'teki lig dominasyonu (`2.62 PPM`, `0.91 GA/90`) 39 yaşındaki **Muslera'yı (`92.82`)** Avrupa'nın 8. sırasına taşımış, Trabzonspor'un düşük takım PPM'si (`1.41`) ise bireysel şut kurtarma kalitesi yüksek **Uğurcan Çakır'ı (`68.05`)** biraz bastırmıştır.
  - *ILP Etkisi:* €0.8M bedelli 39 yaşındaki Muslera (`92.82`) veya €1.6M–€2.2M'lik Džeko/Tadić/Immobile gibi yaşlı yıldızlar, **yaş ortalaması kısıtı ($\bar{A}_{\max}$) kapalıysa** ILP çözücüsünün "ucuz veteran hilesi" olarak ilk seçtiği isimler olacaktır. Bu durum, TÜBİTAK önerisindeki **yaş ortalaması kısıtının** neden taktik/ekonomik açıdan vazgeçilmez olduğunu kanıtlar!
- **Nüans 2 — EA FC25 Eylül 2024 Sezon Başı Reyting Gecikmesi (Yunus Akgün `58.37`):** Yunus Akgün 2024-25'te 7G+11A (2.115 dk) + 5 Avrupa Ligi golü üretmesine karşın `58.37` puan almıştır; çünkü EA FC25 Eylül 2024 kartı (Leicester yedek sezonundan kalan `OVR 72, SHO 65, PAS 64`) Katman-2 forvet ağırlığının %25'ini oluşturmaktadır. Buna karşılık aynı gecikme **sıfır hedef sızıntısı** (FC25 kartlarının Mayıs 2025 Transfermarkt değerinden önce yayınlanmış olması!) açısından Faz 2 ML modellemesi için bilimsel bir **avantajdır**.

---

## 5. Canva Sunumu Vaka Çalışmaları (`case_studies_longitudinal.parquet`) Gerçeklik Denetimi

Üç bayrak Canva vakasının 2023–2026 gerçek maç ve değerleme geçmişi eksiksiz doğrulanmıştır:

| Oyuncu (`player_id`) | Sezon | Kulüp (Lig) | Lig Dk (G / A) | Avrupa Dk (G / A) | TM Değer (Tarih) | 2024-25 Kohort Durumu | Gözlemci Doğrulaması |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **Jack Grealish** (`203460`) | 2023-24 | Man City (`GB1`) | 1.001 (3G/1A) | 534 (0G/2A) | **€60.0M** (May 24) | — | Zirve €100M → sert düşüş başlangıcı |
| | 2024-25 | Man City (`GB1`) | **715** (1G/1A) | 354 (1G/0A) | **€28.0M** (May 25) | `900min`: **YOK**, `500min`: **VAR** | FBref: `xG 0.14`, `xA 0.22`, `PrgC 8.61`, `perf=54.15` |
| | 2025-26 | Everton (`GB1`) | 1.632 (2G/6A) | 0 | **€20.0M** (Haz 26) | 12-ay getiri: **-%28.6** | Gerçekleşen değer kaybı tezi doğrulandı! |
| **Cengiz Ünder** (`341647`) | 2023-24 | Fenerbahçe (`TR1`) | 1.029 (9G/3A) | 0 | **€14.0M** (May 24) | — | Eski 8+3 yerli primi + €15M bonservis çıpası |
| | 2024-25 | Fenerbahçe (`TR1`) | **30** (0G/0A) | 104 (0G/0A) | **€7.5M** (Haz 25) | `900min`: **YOK**, `500min`: **YOK** | **Süreklilik çöküşü** (her iki kohortun dışında!) |
| | 2025-26 | Beşiktaş (`TR1`) | 1.173 (5G/3A) | 0 | **€4.0M** (May 26) | — | 2 yılda €14M → €4M (**-%71.4**) değer erimesi! |
| **Youssef En-Nesyri** (`433049`) | 2023-24 | Sevilla (`ES1`) | 2.576 (16G/2A) | 514 (2G/1A) | **€20.0M** (Haz 24) | — | Big-5 kanıtlı golcü (0.63 G+A/90) |
| | 2024-25 | Fenerbahçe (`TR1`) | **2.002** (20G/6A) | 867 (6G/0A) | **€24.0M** (Haz 25) | `900min`: **VAR**, `500min`: **VAR** | `perf=85.67`, naif `100.0`, FC25 `PAS=63` tavanı! |
| | 2025-26 | FB→SA1 (`TR1`) | 1.008 (7G/0A) | 567 (0G/0A) | **€17.0M** (Haz 26) | 12-ay getiri: **-%29.2** | Yaş 29 uçurumu + Suudi ligi geçiş iskontosu |

**Faz 2 İçin Zorunlu Vaka Skorlama Protokolü:** 2024-25 sezonunda Grealish (715 dk) yalnızca `500min` kohortunda, Cengiz Ünder (30 dk) ise hiçbir 2024-25 kohortunda yer almadığından, `statistician` Faz 2 modelini eğittikten sonra bu 3 oyuncuyu **hem 2024-25 (`500min` + `900min`) hem de 2023-24 (Grealish €60M / Cengiz €14M / En-Nesyri €20M) ve 2025-26 kesitlerinde örneklem dışı (out-of-sample) tahminleyerek** Canva Slayt 12 vaka hikayesini tam bilimsel bütünlükle tamamlamalıdır!

---

## 6. Faz 2 (ML) ve Faz 3 (0-1 ILP) İçin Bağlayıcı Gözlemcilik & Metodoloji Uyarıları

1. **[KIRMIZI ALARM — `statistician`] `annual_wage_eur` Kara Listesi:** `annual_wage_eur` ($r = 0.9815$ ile doğrudan `market_value_eur` fonksiyonu!), `future_market_value_eur`, `realized_12m_log_return`, `realized_12m_pct_return`, `perf_score_0_100` ve `perf_score_baseline_xg_xa` değişkenleri Faz 2 ML eğitim matrisinden **kesinlikle hariç tutulmalıdır**.
2. **[YÜKSEK ÖNCELİK — `statistician`] TR1 Blok Eksik Veri (FBref %0) ve İmputasyon Yanlılığı:** `xg_per90`, `prgp_per90`, `tkl_int_per90` sütunları Big-5'te %97–99 dolu, Süper Lig'de ise %0 doludur (MNAR/MAR blok eksikliği). `KNNImputer` veya `IterativeImputer` Süper Lig oyuncularının boş FBref değerlerini lig gücü gözetmeksizin Big-5 komşularından doldurursa, model Süper Lig oyuncularına yapay olarak yüksek adil değer biçip tüm TR1 havuzunu sahte biçimde "undervalued" gösterebilir! Çözüm:
   - İmputasyon öncesi/sonrası `TR1` ortalama artık değerinin ($\overline{\text{Fark}}_{\text{TR1}} \approx 0$) sıfıra yakın olduğu mutlaka kontrol edilmeli,
   - `has_fbref` ve `league_id` / `composite_league_strength` değişkenleri her zaman modelde tutulmalı,
   - Ağaç tabanlı modellerde (CatBoost/LightGBM/XGBoost) **doğal NaN işleme** ile `KNNImputer` / `IterativeImputer` karşılaştırması yapılmalıdır.
3. **[YÜKSEK ÖNCELİK — `software_engineer`] `case_studies_longitudinal.parquet` Rafa Silva Düzeltmesi:** `player_id=870187` (Vitória Guimarães GK) kaydı **`player_id=238055` (Rafa Silva, Beşiktaş)** ile değiştirilmelidir.
4. **[ORTA ÖNCELİK — `software_engineer` / Faz 3 ILP] Veteran Optimizasyon Tuzağı Koruması:** `perf_score_0_100` dağılımında 35–39 yaş aralığındaki düşük bonservisli yıldızlar (`Muslera €0.8M / 92.8`, `Yann Sommer €4M / 92.7`, `Tadić €2.2M / 77.9`, `Mert Günok €1M / 77.4`, `Džeko €1.6M / 68.2`) olağanüstü yüksek performans/Euro oranı sunar. Faz 3 ILP senaryolarında varsayılan olarak **yaş ortalaması kısıtı ($\bar{A}_{\max} \le 26.0 - 27.0$)** aktif olmalı ve duyarlılık analizinde yaş kısıtlı vs. yaş kısıtsız kadrolar kıyaslanarak yeniden satış değeri (resale value) farkı gözler önüne serilmelidir.
5. **[NOT — `statistician`] U21 Patlama Oyuncularında FC25 Gecikmesi:** Eylül 2024 FC25 reytingleri sezon içi patlama yapan 18–21 yaş yıldızlarında (`Huijsen`, `Lewis-Skelly`, `Yunus Akgün`) doğal olarak geriden gelmektedir; bu nedenle modelde `minutes_played`, `club_league_rank_pct`, `euro_cup_minutes`, `goals_per90`, `assists_per90`, `yoy_minutes_ratio` ve `age_at_snapshot` etkileşimlerinin güçlü ağırlık alması kritiktir.
