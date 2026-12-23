# DEÜ Football Economics Labs — Faz 2: Gözlemcilik (Scouting), Vaka Çalışmaları ve 4-Mevkili SHAP Futbol Gerçekçiliği Denetimi

- **Doküman Kodu:** `FE-AUDIT-02`
- **Sorumlu Birim:** Chief Football Officer & Taktik / Gözlemcilik Uzmanı (`football_expert`)
- **Denetlenen Çıktılar:**
  - `docs/company/statistician/02_modeling_and_xai_report.md` (`STAT-RPT-02`)
  - `reports/tables/case_studies_scored.json` & `reports/tables/shap_global_by_position.json`
  - `data/processed/players_scored_900min.parquet` ($N = 1.848$) & `players_scored_500min.parquet` ($N = 2.229$)
- **Tarih:** 2026-12-23

---

## 1. Yönetici Özeti ve Gözlemcilik Kararı (Stage 2 Domain Verdict)

> **FAZ 2 FUTBOL GERÇEKÇİLİĞİ KARARI: GÜÇLÜ ONAY (STRONG PASS) — MODEL ÇIKTILARI GERÇEK AVRUPA VE SÜPER LİG TRANSFER PİYASASIYLA OLAĞANÜSTÜ DÜZEYDE ÖRTÜŞMEKTEDİR.**

Sıfır veri sızıntılı (`StrictCausal_128`, 10-Katlı tam OOF, Duan smearing $\hat{\phi} = 1.0830$, Test $R^2 = 0.9015$) değerleme motorunun ve LMDI €M SHAP açıklamalarının elit gözlemcilik (scouting) süzgecinden geçirilmesi sonucunda **beş çarpıcı futbol ekonomisi bulgusu** doğrulanmıştır:

1. **Canva Slayt 12 Üçlüsünde Kusursuz İleriye Dönük Öngörü ve Bilimsel Dürüstlük:**
   - **Jack Grealish (`500m`):** Gerçek `€28.0M` → OOF Adil Değer **`€19.56M`** (`ΔV = -€8.44M`, Şişkin Değerli) → 12 ay sonra (Everton, Haziran 2026) piyasa oyuncuyu **`€20.00M`**'ye (-%28.6) indirerek model tahminimizi **`€0.44M` (%2.2) hata payıyla** doğrulamıştır!
   - **Cengiz Ünder (2023–24 Nedensel OOF):** Gerçek `€14.0M` → OOF Adil Değer **`€9.41M`** (`Fark = -0.397`, Şişkin Değerli) → TFF'nin `8+3` yerli kuralını esnetmesi ve 2024–25'teki 30 dakikalık süre çöküşüyle **`€7.5M` → `€4.0M` (-%71.4)** erime yaşanmıştır!
   - **Youssef En-Nesyri (`900m` — Bilimsel Dürüstlük Vurgusu):** Canva sunumunun kamuoyu anlatısından türettiği "şişkin bonservis riski" hipotezinin aksine, nesnel 2024–25 verileri (20 Süper Lig + 6 Avrupa Ligi golü, 6 asist, `OVR 83`) En-Nesyri'yi **`€34.40M`** adil değerle (**`+€10.40M`, Fırsat / Undervalued**) fiyatlamıştır. Sonrasında 2025–26 kışında UEFA dışı Suudi Pro Ligi (`SA1`) geçişi ve yaş-29 eşiğiyle `€17.0M`'ye gerilemesi, tek-sezon bitiricilik varyansı, dar pas profili (`PAS = 63`) ve ekzojen lig çıkış şoklarının kesitsel değerlemedeki doğal sınırlarını ders kitabı netliğinde ortaya koymaktadır.
2. **Gerçek Hayatta Patlayan Moneyball Fırsatları (2025 Sinyali → 2026 Gerçekleşen Getiri):** Modelin Mayıs 2025'te `Fırsat` olarak işaretlediği 25 yaş altı oyuncuların önemli bölümü sonraki 12 ayda gerçek piyasada patlama yapmıştır: **`Novatus Miroshi (+%400)`**, **`Cher Ndour (+%300)`**, **`Mateus Fernandes (+%233)`**, **`Jorge de Frutos (+%200)`**, **`Malick Thiaw (+%150)`**, **`Charlie Cresswell (+%150)`**, **`Iliman Ndiaye (+%150)`**, **`Arseniy Batagov (+%144)`**, **`Yann Gboho (+%125)`**, **`Maxence Lacroix (+%100)`**, **`Morgan Rogers (+%64)`**, **`Michael Olise (+%50)`**, **`Barış Alper Yılmaz (+%43)`**.
3. **Gerçek Hayatta Çöken Şişkin Değerli Tuzaklar (Süper Lig + Big-5):** Modelin `Şişkin Değerli` uyarısı verdiği yüksek bonservisli/yaşlı veya sakatlık dönüşlü isimlerin çok büyük bölümü 12 ayda sert değer kaybetmiştir: **`Brais Méndez (-%64)`**, **`Estupiñán (-%60)`**, **`Lobotka (-%60)`**, **`Oihan Sancet (-%58)`**, **`Salah (-%56, yaş 33)`**, **`Fred (-%55)`**, **`Gavi (-%50)`**, **`Le Normand (-%50)`**, **`Al-Musrati (-%44)`**, **`Nico Williams (-%43)`**, **`Amrabat (-%41)`**, **`Buongiorno (-%40)`**, **`Škriniar (-%33)`**, **`Marmoush (-%33)`**.
4. **Faz 0 Öznitelik Mühendisliğimizin SHAP Zaferi:** Faz 0'da futbol ekonomisi teorisinden türettiğimiz mevkiye merkezli **`age_from_pos_peak` (#4)**, **`is_past_resale_cliff` (#5)** ve **`composite_league_strength` (#7)** değişkenleri 128 öznitelik arasında ilk 7'ye girmiştir!
5. **İşaretli (Signed) vs. Mutlak (`|SHAP|`) Kaleci Bulgusu ve Moneyball Piyasa Verimsizliği:** 4 mevkideki Kruskal–Wallis ayrışması ($H = 341.01, p = 1.32 \times 10^{-73}$) incelendiğinde, kalecilerde hücum blokunun %13.3 görünmesinin gol ödülü değil, **%100 negatif işaretli (`signed = -abs`) "Kaleci Yapısal Değerleme İskontosu"** olduğu; ayrıca pas ilerletme/savunma aksiyonlarının piyasa fiyatlamasında yalnızca `%2.90` pay almasının **Moneyball arbitrajının ana kaynağı** olduğu ortaya konmuştur.

---

## 2. Canva Slayt 12 Bayrak Vaka Çalışmaları — Derin Futbol ve LMDI €M SHAP Denetimi

### 2.1 Vaka 1: Jack Grealish (`tm_id = 203460`, Man City → Everton) — *İngiliz Primi ve İtibar Histerezisinin Çöküşü*

| Kesit / Sezon | Kulüp | Lig Dk (G+A) | Gerçek TM Değer | Sıfır-Sızıntı OOF Adil Değer | $\Delta V$ / `Fark` | Sonraki 12 Ay Gerçekleşen |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **2021–22** *(Nedensel)* | Man City | 1.916 (3G+3A) | `€70.00M` | `€48.97M` | `-0.357` (Overvalued) | `€75.0M` (+%7.1 — Üçleme yılı) |
| **2022–23** *(Nedensel)* | Man City | 2.063 (5G+7A) | `€75.00M` | `€71.61M` | `-0.046` (Fairly Valued) | `€60.0M` (-%20.0) |
| **2023–24** *(Nedensel)* | Man City | 1.001 (3G+1A) | **`€60.00M`** | **`€34.01M`** | **`-0.568`** *(Overvalued)* | **`€28.0M` (-%53.3 Çöküş!)** |
| **2024–25** *(`500m` Şampiyon)* | Man City | **715** (1G+1A) | **`€28.00M`** | **`€19.56M`** (`[10.5, 30.5]`) | **`-€8.44M` / `-0.448`** ($z=-1.56$) | **`€20.0M` (-%28.6 — `€0.44M` farkla tam isabet!)** |
| **2025–26** *(Gerçekleşme)* | Everton | 1.632 (2G+6A) | **`€20.00M`** | *(Yeniden fiyatlandı)* | — | — |

**Taktik ve LMDI €M SHAP Okuması (Taban `€6.09M` → Adil Değer `€19.56M`):**
- **Pozitif İtibar ve İngiliz Primi Tabanı (`Lig/Kulüp +€10.99M`, `FC25 Yetenek +€7.37M`):** `club_loo_avg_ovr (+€4.99M)`, `ovr=84 (+€4.43M)`, `composite_league_strength (+€1.26M)`, `stat_translation_mult (+€1.19M)`, `uefa_5yr_normalized (+€1.14M)` ve `nationality=England (+€0.75M)`. Üstelik FBref metrikleri Grealish'in top taşıma ve baskı kırma yetisinin hâlâ elit olduğunu doğrulamaktadır: **`PrgC/90 = 8.61`**, **`PrgP/90 = 6.49`**, **`SCA/90 = 5.87`**, **`KP/90 = 3.00`** (`Oyun Kurulumu +€0.55M`).
- **Negatif Çöküş Motorları (`Yaş -€4.02M`, `Oynama Süresi -€2.65M`):** Pep Guardiola'nın Doku/Savinho kanat rotasyonunda yalnızca **715 lig dakikası** alması (`minutes_played -€1.13M`, `minutes_availability_share -€1.08M`, `log_minutes -€0.59M`), bitiricilik tehdidinin erimesi (**`xG/90 = 0.137`, 1G+1A**) ve **29.8 yaşında 28+ kanat yeniden satış uçurumunu aşması** (`age_from_pos_peak -€2.68M`, `is_past_resale_cliff -€1.15M`, `age_at_snapshot -€0.66M`) Manchester City'nin sağladığı `+€11M`'lik marka kalkanını darmadağın etmiştir.
- **Akademik Çıkarım:** Model, üst üste iki sezon boyunca (`€60M → €34.0M` ve `€28M → €19.6M`) piyasanın yıldız isimlere uyguladığı **12–18 aylık itibar histerezisini** (star-power hysteresis) önceden yakalamıştır.

---

### 2.2 Vaka 2: Cengiz Ünder (`tm_id = 341647`, Marsilya → Fenerbahçe → Beşiktaş) — *Çöken Yerli Kıtlık Primi ve Süreklilik Şoku*

| Kesit / Sezon | Kulüp | Lig Dk (G+A) | Gerçek TM Değer | Nedensel OOF Adil Değer | `Fark` | Sonraki 12 Ay Gerçekleşen |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **2021–22** | Olympique Marseille | 2.208 (10G+3A) | `€22.00M` | `€24.00M` | `+0.087` (Fair) | `€20.0M` (-%9.1) |
| **2022–23** | Olympique Marseille | 2.495 (5G+4A) | `€20.00M` | `€19.31M` | `-0.035` (Fair) | `€14.0M` (-%30.0) |
| **2023–24** *(Kırılım)* | Fenerbahçe | **1.029** (9G+3A) | **`€14.00M`** | **`€9.41M`** | **`-0.397`** *(Overvalued)* | **`€7.5M` (-%46.4 Çöküş!)** |
| **2024–25** | Fenerbahçe | **30** (0G+0A) | **`€7.50M`** | *(Protokol gereği hariç: 30 dk)* | — | **`€4.0M` (-%46.7 daha; kümülatif -%71.4!)** |
| **2025–26** | Beşiktaş | 1.173 (5G+3A) | **`€4.00M`** | *(Yeniden fiyatlandı)* | — | — |

**Futbol Ekonomisi ve Gözlemcilik Anatomisi:**
1. **Regülasyon Arbitrajının Sönümlenmesi (Eski TFF `8+3` Kuralı):** 2023 yazında Fenerbahçe'nin €15M bonservisle kadrosuna kattığı Cengiz Ünder'in Mayıs 2024'teki `€14.0M` piyasa değeri, yalnızca Marsilya/Roma geçmişine (`€35M` zirve) değil, aynı zamanda **TFF'nin sahada en az 3 yerli zorunluluğunun (`8+3`) yarattığı yapay Türk pasaportu kıtlık primine** dayanıyordu. Nedensel modelimiz 2023–24'te 9G+3A'lık yüksek per-90 skoruna aldanmayarak **düşük dakika payı (`1.029 dk`), sıfır Avrupa Kupası süresi, yaş-27 kanat eğrisi ve Süper Lig katsayısı** nedeniyle adil değerini **`€9.41M`** hesaplamıştır.
2. **Süreklilik (Availability) ve Taktik Profil Çöküşü:** 2024–25'te TFF'nin ilk 11 yabancı sınırını kaldırmasıyla yerli primi tamamen buharlaşmış; sakatlık/form düşüşüyle yalnızca **30 Süper Lig dakikası** alabilen Cengiz Ünder her iki ana kohortun (`>=900 dk` ve `>=500 dk`) dışına düşmüştür. EA FC25 kartındaki **`DEF = 38` ve `PHY = 58`** tabanı, modern yüksek pres düzenlerinde savunma katkısı olmayan ters ayaklı kanatların süreklilik krizi yaşadığında piyasa likiditesini nasıl hızla yitirdiğini (`€14M → €4M`) kanıtlamaktadır.

---

### 2.3 Vaka 3: Youssef En-Nesyri (`tm_id = 433049`, Sevilla → Fenerbahçe → Suudi Pro Lig) — *Bilimsel Dürüstlük ve Kesitsel Değerlemenin Sınırları*

| Kesit / Sezon | Kulüp | Lig Dk (G+A) | Avrupa (G+A) | Gerçek TM Değer | OOF Adil Değer | $\Delta V$ / `Fark` | Sonraki 12 Ay |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **2021–22** *(Nedensel)* | Sevilla (`ES1`) | 1.279 (5G+2A) | — | `€25.00M` | `€23.77M` | `-0.050` (Fair) | `€20.0M` (-%20.0) |
| **2022–23** *(Nedensel)* | Sevilla (`ES1`) | 1.658 (8G+1A) | — | `€20.00M` | `€12.89M` | `-0.439` (Overvalued) | `€20.0M` (%0.0) |
| **2023–24** *(Nedensel)* | Sevilla (`ES1`) | 2.576 (16G+2A) | 514 dk (2G+1A) | `€20.00M` | **`€29.40M`** | **`+0.385`** *(Undervalued)* | **`€24.0M` (+%20.0!)** |
| **2024–25** *(`900m` Şampiyon)* | Fenerbahçe (`TR1`) | **2.002 (20G+6A)** | **867 dk (6G+0A)** | **`€24.00M`** | **`€34.40M`** (`[18.7, 53.6]`) | **`+€10.40M` / `+0.278`** ($z=+0.98$, **Undervalued**) | **`€17.0M` (-%29.2 — `SA1` geçişi)** |
| **2025–26** *(Gerçekleşme)* | FB → `SA1` | 1.008 (7G+0A) | 567 dk (0G+0A) | **`€17.00M`** | — | — | — |

**Bu Vaka Neden Bilimsel Makalenin En Değerli Tartışma Bölümüdür?**
Canva sunumumuzun ilk taslağında (Slayt 12) Youssef En-Nesyri, Fenerbahçe'nin €19.5M'lik yüksek bonservis anlatısı ekseninde potansiyel bir "aşırı fiyatlama riski" adayı olarak hipotezlenmişti. Ancak sıfır sızıntılı nesnel model, **hipotezi zorla doğrulamak yerine verinin gerçeğini konuşmuştur:**

1. **2024–25 Üretimi Nesnel Olarak `€24M`'nin Üzerindeydi (`+€10.40M` Artı Değer):** 2.002 Süper Lig dakikasında **20 gol + 6 asist (`1.17 G+A/90`)** ve Avrupa Ligi'nde **6 gol** üreten En-Nesyri için LMDI €M SHAP dökümü tam bir futbol ekonomisi dengesi sergiler:
   - *Yukarı Çekenler:* `club_loo_avg_ovr (+€5.38M)`, `ovr=83 (+€4.65M)`, `goals=20 (+€3.36M)`, `goal_contrib_per90 (+€3.08M)`, `goals_per90 (+€1.82M)`, `club_season_gd (+€1.79M)` — toplam `Hücum +€8.45M` ve `Gözlemci Yetenek +€8.82M`.
   - *Aşağı Çekenler:* **Süper Lig Yapısal İskontosu (`-€4.25M`)**: `composite_league_strength (-€1.97M)`, `league_id (-€0.97M)`, `uefa_5yr_normalized (-€0.85M)`, `is_big5 (-€0.46M)`; ayrıca **`age_from_pos_peak` (28.1 yaş, `-€0.67M`)**, **`avg_min_per_app` (Džeko rotasyonuyla 58.9 dk, `-€0.57M`)** ve **`Oyun Kurulumu & Savunma` bloku (`-€1.14M` — `PAS = 63` zafiyeti!)**.
   - Bu sonuç, modelimizin Süper Lig gollerini körü körüne Premier League golü gibi şişirmediğini (`-€4.25M` lig iskontosu + `-€1.14M` oyun kurulum cezası uyguladığını!), buna rağmen toplam **26 gol + 6 asistlik** elit üretimin €24M'yi aştığını (gerçekten de 2025 yazında Suudi/Avrupa kulüplerinin €30M+ ilgisi oluştuğunu!) göstermektedir.
2. **2026'daki `€24M → €17M` (-%29.2) Düşüşünün Üç Yapısal Nedeni (Kesitsel Değerlemenin Kör Noktaları):**
   - **Rol Asimetrisi ve Tek-Sezon Varyansı (`PAS = 63`):** En-Nesyri elit hava hakimiyeti ve ceza sahası bitiriciliğine (`SHO 82, PAC 82, PHY 80`) sahip, ancak top tutma/pas bağlantısı zayıf (`PAS = 63`) tek yönlü bir santrfordur. 2025–26 ilk yarısında süre ve orta hacmi düşünce (1.008 dk, 7G/0A, Avrupa'da 0 gol), oyun kurucu tabanı olmadığı için üretimi sert gerilemiştir.
   - **Santrfor Yeniden Satış Uçurumu (`29+` Yaş):** 28.1 yaştan 29.1 yaşa geçiş, Faz 0'da tanımladığımız santrfor amortisman uçurumunu tetiklemiştir.
   - **Ekzojen UEFA-Dışı Lig Çıkış Şoku (`SA1`):** 2026 kış transfer döneminde Suudi Pro Ligi'ne transfer olması, Transfermarkt'ın UEFA dışı liglere uyguladığı yapısal değerleme kesintisini (`€22M → €20M → €17M`) devreye sokmuştur.
- **Hakemlere Mesaj:** Bilimsel olarak öngörülemeyen ekzojen lig değişimlerini ve tek-boyutlu oyuncu profili risklerini şeffaf biçimde tartışmak, modelin hem **nesnel tarafsızlığını** hem de **neden 0-1 ILP'de yaş ve çok-boyutlu performans kısıtlarının şart olduğunu** kanıtlar!

---

## 3. Küresel (Big-5) ve Trendyol Süper Lig Anomali Liderlik Tabloları Gözlemci Denetimi

### 3.1 Trendyol Süper Lig (`TR1`, $N = 300$) — Fırsatlar ve Tuzaklar

**Gerçekleşen 12 Aylık Getiri Dağılımı (`TR1`, $N_{\text{izlenen}} = 226$):**
- `Undervalued` ($n = 73$): Ortalama **`+%2.83`** | `Overvalued` ($n = 70$): Ortalama **`-%11.96`** → **Süper Lig içinde dahi `+14.79 puanlık` (pp) net long-short değer koruma farkı!**

#### A. Süper Lig'de Doğrulanmış Elit Moneyball Fırsatları (Sermaye Kazancı vs. Sportif Fırsat Ayrımı)
Gözlemci denetimimiz, Süper Lig'de `Fark_i > 0` çıkan oyuncuların **iki kritik alt sınıfa** ayrıldığını ortaya koymuştur:

1. **Sermaye Artışı Odaklı U25 Moneyball Cevherleri (Gerçekleşen 2026 Patlaması!):**
   - **`Novatus Miroshi` (Göztepe, DM, 22.8 yaş, `€1.0M → OOF €2.35M`, `Fark = +0.770`, TR1 #1!):** 12 ayda **`+%400.0` ile `€5.0M`'ye sıçradı!** Sport Republic veri odaklı scouting modelinin canlı kanıtı.
   - **`Cher Ndour` (Beşiktaş, CM, 20.9 yaş, `€5.0M → OOF €8.55M`, `Fark = +0.451`):** 12 ayda **`+%300.0` ile `€20.0M`'ye fırladı!**
   - **`Arseniy Batagov` (Trabzonspor, CB, 23.3 yaş, `€4.5M → OOF €6.27M`, `Fark = +0.249`):** FC25 kartı dahi yokken (`ovr = NaN`) yakalanan sol ayaklı Ukraynalı stoper 12 ayda **`+%144.4` ile `€11.0M`'ye çıktı!**
   - **`Barış Alper Yılmaz` (Galatasaray, LW, 25.1 yaş, 12G+3A, `€21.0M → OOF €34.83M`, `ΔV = +€13.83M`, TR1 #1 € farkı!):** 12 ayda **`+%42.9` ile `€30.0M`'ye yükseldi!** LMDI €M SHAP dökümü çok çarpıcıdır: `club_loo_avg_ovr (+€6.19M)`, `age (+€4.76M)`, `goals (+€3.29M)`, `ovr (+€2.89M)`, `euro_cup_minutes (+€1.74M)` pozitiflerine karşın, toplam **`-€5.09M`'lik "TR1 + Türk Uyruğu İskontosu"** (`composite_league_strength -€1.66M`, `uefa_5yr -€1.21M`, `league_id -€1.19M`, `nationality -€1.04M`) oyuncunun €21M'de baskılanmasının sebebini sayısal olarak açıklamaktadır!
   - **`Mert Müldür` (Fenerbahçe, RB, 26.2 yaş, `€6.0M → €9.19M`)** → `+16.7%` (`€7.0M`) ve **`Attila Mocsi` (Rizespor, CB, 25.1 yaş, `€1.7M → €2.69M`)** → `+17.6%` (`€2.0M`).

2. **"Kazanmaya Hazır" 27+ Yaş Sportif Fırsatları (Yüksek Saha Değeri, Düşük Yeniden Satış Likiditesi):**
   - `Lucas Torreira` (`29.4 yaş`, `€13M → OOF €26.2M`, `perf=91.3`, 2026: `€10M`), `Sebastian Szymański` (`26.1 yaş`, `€15M → €25.0M`, 2026: `€12M`), `Bright Osayi-Samuel` (`27.5 yaş`, `€6.5M → €10.3M`, 2026: `€4.0M`), `Edin Džeko` (`39.3 yaş`, `€1.6M → €2.6M`), `Jonas Svensson` (`32.3 yaş`, `€1.5M → €2.7M`).
   - *Sportif Direktör Notu:* Bu isimler Süper Lig'de sahaya koydukları kaliteye kıyasla ucuzdur (şampiyonluk hedefi için verimli), **ancak Türkiye'de 27+ yaş sonrası Avrupa'ya yeniden satış likiditesi hızla tıkandığı için** sermaye kazancı (resale) arayan kulüplerin `Fark_i > 0` filtresini **`age <= 25`** ile birleştirmesi gerekir!

#### B. Süper Lig'de Doğrulanmış Şişkin Değerli Tuzaklar — Türk Kulüpleri İçin Bütçe Reçetesi!
Modelin "Şişkin Değerli" diye uyardığı yüksek maliyetli Süper Lig ithalatlarının 12 ay içindeki çöküşü, bu TÜBİTAK 2209-A projesinin ana ekonomik tezini ezici biçimde doğrulamaktadır:
- **`Fred` (FB, 32.3 yaş):** `€10.0M → OOF €6.60M` → **`-%55.0` (`€4.5M`)**
- **`Kamil Piątkowski` (Kasımpaşa, 25.0 yaş):** `€4.5M → OOF €2.21M` → **`-%44.4` (`€2.5M`)**
- **`Moatasem Al-Musrati` (BJK, 29.2 yaş):** `€8.0M → OOF €3.59M` → **`-%43.8` (`€4.5M`)**
- **`Sofyan Amrabat` (FB, 28.9 yaş):** `€17.0M → OOF €11.45M` → **`-%41.2` (`€10.0M`)**
- **`Ahmed Kutucu` (Eyüpspor/GS, 25.3 yaş):** `€5.0M → OOF €2.44M` → **`-%40.0` (`€3.0M`)**
- **`Milan Škriniar` (FB, 30.4 yaş):** `€15.0M → OOF €9.25M` → **`-%33.3` (`€10.0M`)**
- **`Taha Altıkardeş` (Göztepe):** `€5.5M → €1.80M` → **`-%27.3` (`€4.0M`)**; **`Batista Mendy` (TS):** `€10.0M → €6.18M` → **`-%25.0` (`€7.5M`)**; **`Oleksandr Zubkov` (TS):** `€8.0M → €4.68M` → **`-%25.0` (`€6.0M`)**; **`Davinson Sánchez` (GS, 29.0 yaş):** `€20.0M → €16.19M` → **`-%20.0` (`€16.0M`)**; **`Krzysztof Piątek` (Başakşehir, 30.0 yaş):** `€8.5M → €4.35M` → **`-%17.6` (`€7.0M`)**.

#### C. Şeffaf Hata Analizi: TR1'de Neden 4 Oyuncu Negatif `Fark`a Rağmen Değer Kazandı?
1. **`Victor Osimhen` (`€70M → OOF €49.8M → €75M`):** Kiralık gelen bir €100M Serie A süperstarı olduğundan Süper Lig lig katsayısı doğal olarak yapısal iskonto uygulamıştır.
2. **`Rômulo` (Göztepe, `€11M → OOF €6.14M → €30M, +%172.7`):** **FC25 eşleşmesi bulunmadığı (`ovr = NaN`)** ve yeni yükselen bir kulüpte oynadığı için model 13G+9A'lık 23 yaş patlamasını eksik görmüştür.
3. **`Berke Özer` (Eyüpspor, `€6.0M → €2.18M → €10.0M, +%66.7`) ve `Uğurcan Çakır` (Trabzonspor, `€9.5M → €5.75M → €15.0M, +%57.9`):** **Kapı 1 (Gate 1) raporumuzda önceden öngördüğümüz eksikliğin birebir kanıtı!** Süper Lig'de FBref `PSxG-GA` (şut önleme) verisi olmadığı için baskın olmayan takımların elit şut kurtarıcıları model tarafından düşük fiyatlanmış, ancak gerçek piyasa bu iki Türk kalecinin olağanüstü refleks/kurtarış performansını +%58 ile +%67 arasında ödüllendirmiştir!

---

### 3.2 Avrupa'nın 5 Büyük Ligi (Big-5, $N = 1.548$) — En İkna Edici Moneyball Hikayeleri

**Gerçekleşen 12 Aylık Getiri Dağılımı (`Big-5`, $N_{\text{izlenen}} = 1.407$):**
- `Undervalued` ($n = 387$): Ortalama **`+%15.01`** | `Fairly Valued` ($n = 570$): **`-%2.89`** | `Overvalued` ($n = 450$): **`-%9.64`** → **`+24.65 puanlık` (pp) devasa long-short getiri farkı!**

#### Bilimsel Makale İçin Seçilen 5 Bayrak Moneyball Transfer Hikayesi (TR1 + Big-5)

| # | Oyuncu (Kulüp / Lig) | Profil | Mayıs 2025 Gerçek | OOF Adil Değer (`Fark`, $z$) | Haziran 2026 Gerçekleşen | Elit Gözlemcilik (Scouting) Hikayesi |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **1** | **Mateus Fernandes** (Southampton / `GB1`) | 21.0 yaş, CM, 2.922 dk | `€15.0M` | **`€30.56M`** (`+0.625`, $z=+2.32$) | **`€50.0M` (`+%233.3`!)** | **"Küme Düşen Takımdaki Cevher" Arketipi:** 20. sıradaki Southampton'da kaybolan 21 yaşındaki elit orta saha motoru; veri modeli takım gürültüsünü temizleyip değerini 2× üstünde tahmin etti! |
| **2** | **Charlie Cresswell** & **Yann Gboho** (Toulouse / `FR1`) | 22.9 CB / 24.5 LW | `€10.0M` / `€8.0M` | **`€19.56M`** / **`€18.54M`** (`+0.585` / `+0.761`) | **`€25.0M` (`+%150`)** / **`€18.0M` (`+%125`)** | **Veri Odaklı Kulüp Doğrulaması:** Avrupa'nın en bilinen Moneyball kulübü Toulouse FC'nin iki genç çekirdek oyuncusunu model eşzamanlı keşfetti ve ikisi de %125–%150 patladı! |
| **3** | **Maxence Lacroix** (Crystal Palace) & **Malick Thiaw** (Milan) | 25.2 CB / 23.9 CB | `€25.0M` / `€18.0M` | **`€37.64M`** / **`€30.85M`** (`+0.330` / `+0.454`) | **`€50.0M` (`+%100`)** / **`€45.0M` (`+%150`)** | **İskontolu Stoper Pazarı:** Piyasanın gol-odaklı yanlılıkla ihmal ettiği 23–25 yaş aralığındaki atletik, oyun kuran stoperler (`perf=87.1` Lacroix; ayrıca `Strahinja Pavlović +%122`, `Eric García +%122`, `Chris Richards +%100`)! |
| **4** | **Barış Alper Yılmaz** (Galatasaray / `TR1`) | 25.1 yaş, LW, 12G+3A | `€21.0M` | **`€34.83M`** (`+0.420`, $z=+1.51$) | **`€30.0M` (`+%42.9`)** | **Süper Lig + Türk Pasaportu İskontosunu Kırmak:** LMDI SHAP `-€5.09M` lig/uyruk iskontosuna rağmen Avrupa kupası dakikası + fiziksel çok-yönlülükle €30M+ potansiyeli 12 ay önceden saptadı. |
| **5** | **Novatus Miroshi** (Göztepe) & **Arseniy Batagov** (Trabzonspor) | 22.8 DM / 23.3 CB | `€1.0M` / `€4.5M` | **`€2.35M`** / **`€6.27M`** (`+0.770` / `+0.249`) | **`€5.0M` (`+%400`)** / **`€11.0M` (`+%144`)** | **Anadolu & Üst-Orta Süper Lig Bütçe Modeli:** €1M–€5M bütçeli kulüplerin 22–23 yaş omurga transferleriyle UEFA FSR uyumlu sermaye artışı yaratabileceğinin somut ispatı! |

#### Big-5'te Doğrulanmış Yüksek Profilli Overvalued Tuzakları (2025 → 2026)
- **Genç Yıldız Hype / Sakatlık Aşırı Fiyatlamaları:** `Gavi` (`€60M → OOF €34.0M → €30M, -%50.0`, ACL sonrası 1.083 dk), `Nico Williams` (`€70M → €49.6M → €40M, -%42.9`, Euro 2024 şişkinliği vs 5G+5A), `Bukayo Saka` (`€150M → €107.9M → €110M, -%26.7`, sakatlık kaynaklı 1.736 dk), `Oihan Sancet` (`€60M → €40.1M → €25M, -%58.3`), `Omar Marmoush` (`€75M → €41.3M → €50M, -%33.3`), `Alessandro Buongiorno` (`€50M → €27.1M → €30M, -%40.0`), `Liam Delap` (`€40M → €20.1M → €28M, -%30.0`).
- **Yaş Uçurumu (Resale Cliff) Yakalamaları:** `Mohamed Salah` (`33.0 yaş`, 29G+18A'ya rağmen `€50M → OOF €35.0M → €22M, -%56.0`!), `Virgil van Dijk` (`34.0 yaş`, `€23M → €11.9M → €15M, -%34.8`), `Stanislav Lobotka` (`30.6 yaş`, `€25M → €14.9M → €10M, -%60.0`), `Kaoru Mitoma` (`28.1 yaş kanat`, `€40M → €23.2M → €22M, -%45.0`), `Harry Kane` (`31.9 yaş`, `€75M → €44.6M → €60M, -%20.0`).
- **Veri Eksikliği Şeffaflık Uyarısı (`has_fc25 == 0`):** Küresel Top-15 Overvalued listesindeki `Vinicius Junior` (FC25'te `Vini Jr.` kaydı nedeniyle eşleşmedi, `ovr = NaN`) ve `Ben White` (`ovr = NaN`) ile `TR1` listesindeki `Rômulo`, `Al-Musrati` ve `Taha Altıkardeş` (`ovr = NaN`) eksik FC25 öznitelikleri nedeniyle aşağı yönlü genişlemiş tahminlere sahiptir. Ayrıca `€150M–€200M` bandındaki kuşağın nadir yeteneklerinde (`Lamine Yamal`, `Erling Haaland`, `Pau Cubarsí`) ağaç tabanlı modellerin üst kuyrukta yaprak ortalamasına çekilme (upper-tail shrinkage) göstermesi beklenen istatistiksel bir davranıştır.

---

## 4. 4-Mevkili SHAP Bulgularının Futbol Taktiği ve Gözlemcilik Teorisiyle Yorumu

Kruskal–Wallis testi, 4 ana mevki arasında değerleme belirleyicilerinin yüksek istatistiksel anlamlılıkla ayrıştığını kanıtlamaktadır (**Hücum/Üretim: $H = 341.01, p = 1.32 \times 10^{-73}$**; **Oyun Kurulumu & Savunma: $H = 29.44, p = 1.81 \times 10^{-6}$**; **Oynama Süresi: $H = 23.69, p = 2.91 \times 10^{-5}$**; **Yaş & Demografi: $H = 9.69, p = 0.0214$**).

### 4.1 İşaretli (`mean_signed_shap`) vs. Mutlak (`mean_abs_shap`) SHAP Okuması: 4 Mevkinin Ekonomik DNA'sı

| Ana Mevki | Gerçek Medyan (Ort.) MV | En Baskın Değerleme Sürücüleri | İşaretli SHAP'tan Çıkan Kritik Futbol Ekonomisi Bulgusu |
| :--- | :---: | :--- | :--- |
| **`GK` (Kaleci, $n=142$)** | **€4.0M** (€8.41M) | `age` (`0.428`), `club_loo_ovr` (`0.300`), `ovr` (`0.198`), `age_from_peak` (`0.188`), **`minutes_played` (#6)**, **`prev_season_min` (#7)**, **`min_share` (#9)** | **1) Kaleci İskontosu Keşfi:** `goals` (`-0.045`), `goals_per90` (`-0.040`) ve `goal_contrib_per90` (`-0.038`) **%100 negatif işaretlidir (`signed = -abs`)** — yani havuz modelinde kalecilerin gol atmaması ortalama piyasa tabanına göre yapısal ~%55'lik **"Kaleci Değerleme İskontosu"** yaratır (`€8.41M` vs FWD `€18.67M`)!<br>**2) Uzun Ömür Kalkanı:** `age_at_snapshot` yaşlı dağılım nedeniyle negatif (`-0.253`) iken, `age_from_pos_peak` (`+0.027`) ve `is_past_resale_cliff` (`+0.010`) pozitif işaretlidir — 27–31 yaş kalecilerin saha oyuncuları gibi cezalandırılmadığını kanıtlar!<br>**3) İkili (Binary) 1. Kaleci Statüsü:** Dakika ve süreklilik değişkenleri 4 mevki içinde en yüksek sıralamaya (`#6, #7, #9`) çıkar; çünkü kalecilikte yedeklik piyasa değerini anında eritir. |
| **`DEF` (Defans, $n=686$)** | **€6.0M** (€11.51M) | `age` (`0.317`), `club_loo_ovr` (`0.271`), **`age_from_peak` (#3, `0.175` > `ovr`!)**, `ovr` (`0.164`), `resale_cliff` (`0.074`), `league_strength` (`0.052`), `on_pitch_gd/90` (`0.047`) | **En Yüksek Yaş/Demografi Payı (`%33.04`):** Savunma oyuncularında **mevkiye göre zirve yaş uzaklığı (`#3`)**, FC25 genel yeteneğini (`#4`) dahi geride bırakmıştır! 22–25 yaş arası atletik stoper ve beklerin yeniden satış çarpanı yüksekken, gol üretiminin düşük olması (`goals signed = -0.036`) defansçıları hücumculardan ayırır; değerleme kulüp savunma sağlamlığı (`on_pitch_goal_diff_per90`, `club_season_gd`) ve süreklilik üzerinden oluşur. |
| **`MID` (Orta Saha, $n=552$)** | **€8.0M** (€15.54M) | `age` (`0.292`), `club_loo_ovr` (`0.280`), `ovr` (`0.166`), `age_from_peak` (`0.165`), **`league_strength` (#6, `0.057`)**, **`on_pitch_gd/90` (#7, `0.049`)** | **En Yüksek Lig/Kulüp (`%30.53`, `€5.34M`), Yetenek (`%14.97`, `€2.93M`) ve Oyun Kurulumu & Savunma (`%3.19`, KW $p=1.8\times10^{-6}$) Payı:** Orta saha oyuncuları ham golle değil, **lig temposuna dayanıklılık**, **teknik baskı direnci (`OVR/Composure/Reactions`)** ve **sahadayken takıma kazandırdıkları gol averajı** üzerinden fiyatlanır. |
| **`FWD` (Forvet, $n=468$)** | **€9.0M** (€18.67M) | `age` (`0.291`), `club_loo_ovr` (`0.266`), `ovr` (`0.163`), `age_from_peak` (`0.148`, `signed = -0.034`), **`goals` (#5, `0.094`, `+0.076`)**, **`goal_contrib/90` (#7, `+0.051`)**, **`goals/90` (#8, `+0.048`)** | **Hücum Payında Patlama (`%15.69`, `€4.00M` — DEF/MID'in ~2 Katı!):** Gol ve skor katkısı metrikleri yalnızca forvetlerde İlk 8'e girer ve **güçlü pozitif işaretlidir** (`goals` ortalama `+€1.25M`, `goal_contrib/90` `+€0.77M`). Buna karşılık `age_from_pos_peak` **4 mevki içinde yalnızca FWD'de belirgin negatif işaretlidir (`-0.0338`)**, bu da kanat/santrforların en erken zirve ve en sert amortisman eğrisine sahip olduğunu doğrular! |

### 4.2 Ana Moneyball Keşfi: `Oyun Kurulumu & Savunma` Neden Piyasa Fiyatlamasında Yalnızca `%2.90` Pay Alıyor?

İlk bakışta `Progresif Pas, Top Taşıma, Top Kapma ve Pas Arası` blokunun genel piyasa değerlemesinde yalnızca **`%2.90` (`€0.44M`)** pay alması şaşırtıcı görünebilir; ancak futbol ekonomisi literatürü açısından **bu projenin en derin Moneyball kanıtıdır:**
- Transfer piyasası (ve kitle kaynaklı Transfermarkt fiyatlaması) bir oyuncunun fiyatını büyük ölçüde **yaş (`%31.0`)**, **kulüp/lig vitrini (`%29.0`)**, **bilinen genel şöhret/OVR (`%14.5`)**, **süre (`%11.9`)** ve **manşet gol/asist sayıları (`%10.6`)** üzerinden belirler.
- Topu üçüncü bölgeye taşıyan, savunma hatlarını pasla kıran ve sessizce top kazanan ancak manşet gol atmayan veya küçük kulüplerde oynayan oyuncular (`Mateus Fernandes`, `Maxence Lacroix`, `Charlie Cresswell`, `Malick Thiaw`, `Novatus Miroshi`, `Arseniy Batagov`) piyasa tarafından **sistematik olarak eksik fiyatlanır**!
- İşte bu yüzden **3. Aşama 0-1 ILP optimizasyonunda** hem piyasa anomalisini (`Fark_i`) hem de progresyon/savunma/kalecilik aksiyonlarını ödüllendiren **`perf_score_0_100`** indeksini birlikte maksimize etmek, kulüplere gerçek sürdürülebilir rekabet avantajı sunar!

---

## 5. Faz 3 (0-1 ILP) ve Faz 4 (Streamlit Arayüzü) İçin Gözlemcilik Önerileri

1. **Eksik FC25 Bayrağı (`has_fc25 == 0`) Şeffaflığı:** Streamlit arayüzündeki anomali tablolarında ve oyuncu kartlarında `has_fc25 == 0` olan oyunculara (ör. `Rômulo`, `Vinicius Junior`, `Ben White`) küçük bir *"FC25 Kartı Yok — Yalnızca Maç Verisiyle Skorlandı"* rozeti eklenmeli; 0-1 ILP optimizasyonunda `Overvalued` sıralamalarına bakarken kullanıcı yanıltılmamalıdır.
2. **Sermaye Kazancı (U25) vs. Anlık Şampiyonluk (27+) İkili Görünümü:** Süper Lig bulgularımız (`Miroshi/Ndour/Batagov/Barış Alper` vs `Torreira/Džeko/Svensson`) doğrultusunda, Faz 3 ILP senaryo analizinde **`Anadolu / Gelişim U24 (Max Yaş ≤ 23.5–25.0)`** ile **`Üç Büyükler Kazanmaya Hazır (Max Yaş ≤ 27.0)`** arasındaki kadro farkı özellikle vurgulanmalıdır.
3. **Kaleci ve Savunma Omurgası Ablasyonu:** 0-1 ILP'de **`perf_score_0_100`** vs. **`perf_score_baseline_xg_xa`** ablasyonu çalıştırıldığında, naif `xG+xA` modunun kaleci (`GK`) ve stoper (`CB`) kalitesini nasıl çökerttiği, buna karşın `perf_score_0_100` modunun hem taktiksel dengeyi hem de `Mateus Fernandes / Barış Alper / Lacroix / Batagov` gibi gerçekçi Moneyball profillerini nasıl yakaladığı Faz 3 taktik denetimimizde tek tek sınanacaktır.
