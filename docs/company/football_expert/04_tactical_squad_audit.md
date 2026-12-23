# DEÜ Football Economics Labs — Kapı 3 (Gate 3): 0-1 ILP Taktik Kadro Gerçekçiliği, TFF 12+2 Politika Analizi ve Amaç Fonksiyonu Ablasyon Denetimi

- **Doküman Kodu:** `FE-AUDIT-03`
- **Sorumlu Birim:** Chief Football Officer & Taktik / Gözlemcilik Uzmanı (`football_expert`)
- **Denetlenen Çıktılar:**
  - `reports/tables/club_archetype_squads.json` (6 gerçek oyuncu optimal kadrosu — toplam 80 oyuncu-slot ataması)
  - `reports/tables/tff_policy_counterfactual.csv` (TFF `8+3`, `2024-25`, `2025-26 12+2` vs. Serbest Pazar gölge maliyet analizi)
  - `reports/tables/objective_ablation.csv` (`Mode B` vs. Naif `xG+xA` vs. Slayt 15 `Mode A`)
  - `reports/figures/fig09_optimal_squad_pitch_demo.png` (300-DPI `mplsoccer` taktik saha görseli)
- **Tarih:** 2026-12-23

---

## 1. Yönetici Özeti ve Kapı 3 Taktik Kararı (Gate 3 Tactical Verdict)

> **KAPI 3 TAKTİK VE FUTBOL EKONOMİSİ KARARI: GÜÇLÜ ONAY (STRONG PASS) — 6/6 OPTİMAL KADRO GERÇEKÇİ, FİNANSAL OLARAK SÜRDÜRÜLEBİLİR VE ÖRNEKLEM DIŞI 2026 PİYASASINDA %50–%294 ARASINDA POZİTİF DEĞER ARTIŞI ÜRETMİŞTİR; ARAYÜZ İÇİN 1 BİLİMSEL İYİLEŞTİRME ("BARBELL / ZAYIF HALKA" KORUMASI) ÖNERİLMEKTEDİR.**

Gerçek 1.848 oyunculuk sıfır-sızıntılı OOF havuzu üzerinde PuLP (CBC) ve Google OR-Tools ikili doğrulamasıyla (`abs_diff = 0.000000`, `%100` çözücü eşdeğerliği, `slack = 0`, Açgözlü/Greedy algoritmaya karşı **`+%12.8` ila `+%44.5`** amaç fonksiyonu üstünlüğü!) çözülen 6 kulüp arketipinin UEFA Pro düzeyinde taktik ve finansal denetimi dört tarihsel bulgu ortaya koymuştur:

1. **Örneklem Dışı (Out-of-Time) 2026 Kadro Değer Artışı Doğrulaması:** Mayıs 2025 verileriyle sıfır gelecek bilgisi kullanılarak kurulan **6 kadronun tamamı**, 12 ay sonraki gerçek Haziran 2026 Transfermarkt piyasasında pozitif ortalama sermaye kazancı sağlamıştır: **Gelişim/Satış U24 (`+%293.8` ort. / `+%87.5` medyan)**, **Üst-Orta Süper Lig (`+%143.1` / `+%42.9`)**, **Anadolu Kulübü (`+%120.5`)**, **Üç Büyükler 25 Kişilik (`+%58.6` / `+%14.3`)**, **Big-5 Moneyball (`+%51.4` / `+%40.0`)**, **Üç Büyükler İlk 11 (`+%49.8`)**!
2. **TFF 2025-26 `12+2` (U23) Kuralının Çığır Açan Politika Bulgusu:** 25 kişilik €145M'lik Süper Lig kadrosunda **14 yabancı üst sınırı** serbest pazara göre **`-%5.52` (`-€51.60M` fırsat fazlası)** gölge maliyeti yaratırken, 2025-26'da eklenen **U23 `12+2` genç yabancı alt kotasının marjinal gölge maliyeti TAM OLARAK `%0.00` (`€0.00M`)** bulunmuştur! Çünkü veriye dayalı Moneyball optimizasyonu zaten doğal olarak **3 adet 23 yaş altı fırsat yabancısı** (`Mateus Fernandes`, `Kamory Doumbia`, `Alejandro Francés`) seçmektedir!
3. **Naif `xG + xA` Ablasyonu — Faz 0 Hipotezimizin Birebir Matematiksel İspatı:** TÜBİTAK önerisindeki naif `xG + xA` baz çizgisi kullanıldığında optimal ilk 11'de **kaleci kalitesi `-29.14 puan`** (`64.67 → 35.53`), **savunma kalitesi `-27.36 puan`** (`64.67 → 37.31`), **defans bütçe payı `%38.76`'dan `%11.67`'ye** çökmekte (omurga açlığı / *spine starvation*) ve toplam finansal fırsat fazlası **`-€23.39M` (-%33.8)** erimektedir!
4. **Görsel ve Taktik Denetim (`fig09_optimal_squad_pitch_demo.png`) & "Barbell / Cap-Filler" Gözlemi:** `mplsoccer` saha görseli çakışmasız, sol/sağ kanat yönü %100 doğru ve yayın kalitesindedir. 80 oyuncu-slot eşleşmesinin %94'ü doğal mevkidir; yalnızca yüksek bütçeli iki ilk 11'de (`Üç Büyükler €80M` RCB: `Burhan Ersoy P:29` ve `Big-5 €120M` ST: `Dailon Livramento P:30`) doğrusal programlamanın klasik **"Barbell / Köşe Çözümü"** davranışı (1 ucuz düşük-skorlu dolgu oyuncusuyla bütçe/yaş açıp yıldızlara yönelme) tespit edilmiştir. Streamlit arayüzüne isteğe bağlı **`Bireysel Min. Performans Tabanı (min_player_perf >= 45)`** filtresi eklenmesi önerilir.

---

## 2. Altı Kulüp Arketipinin Oyuncu Bazlı Taktik ve Ekonomik Denetimi

### 2.1 Altı Optimal Kadronun Karşılaştırmalı Karnesi

| # | Arketip (Diziliş / $K$) | Bütçe (Maliyet: MV+Maaş) | Adil Değer ($\sum \hat{V}_i$) | Net Fırsat ($\sum \Delta V_i$) | Ort. Perf | Ort. Yaş | Yabancı (23+ / U23) | Yerli [TR] | Greedy Üstünlüğü | **2026 Gerçekleşen Ort. (Medyan)** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Anadolu Kulübü** (`4-2-3-1`, 11) | €15.0M (€14.93M) | €25.95M | **+€13.85M** | 54.4 | 26.48 | 9 (8 / 1) | 2 | `+14.18%` | **`+120.5%`** (`0.0%`, 9/11) |
| **2** | **Üst-Orta Süper Lig** (`4-2-3-1`, 11) | €35.0M (€33.68M) | €56.76M | **+€28.56M** | 62.0 | 25.95 | 9 (6 / 3) | 2 | `+25.17%` | **`+143.1%`** (`+42.9%`, 9/11) |
| **3** | **Üç Büyükler XI** (`4-2-3-1`, 11) | €80.0M (€79.59M) | €120.98M | **+€53.88M** | **70.9** | 26.99 | 9 (7 / 2) | 2 | **`+44.45%`** | **`+49.8%`** (`-3.5%`, 10/11) |
| **4** | **Big-5 Moneyball** (`4-3-3`, 11) | €120.0M (€118.61M) | €202.41M | **+€99.31M** | 66.8 | **24.88** | 11 (7 / 4) | 0 | `+41.02%` | **`+51.4%`** (`+40.0%`, 11/11) |
| **5** | **Gelişim & Satış U24** (`3-4-3`, 11) | €25.0M (€24.08M) | €50.89M | **+€30.34M** | 52.3 | **23.47** | 8 (5 / 3) | 3 | `+12.84%` | **`+293.8%`** (`+87.5%`, 10/11) |
| **6** | **Üç Büyükler 25-Kişilik** (TFF 12+2) | €145.0M (€144.08M) | €221.62M | **+€99.04M** | 62.2 | 27.00 | **14 (11 / 3)** | **11** | `+35.57%` | **`+58.6%`** (`+14.3%`, 24/25) |

---

### 2.2 Arketip Bazlı UEFA Pro Taktik Değerlendirme

#### 1. `anadolu_kulubu` — Anadolu Kulübü (€15M, `4-2-3-1`, TFF 12+2)
- **İlk 11:** `Deniz Ertaş [TR]` (Konyaspor, 20y) — `Diego Rico` (LB, Getafe, P:93), `Burhan Ersoy [TR]` (LCB, ADS, 22y), `Domingos Duarte` (RCB, Getafe, 30y), `Nahuel Tenaglia` (RB, Alavés, P:85) — `Damián Rodríguez` (LDM, Celta, 22y U23), `Musah Mohammed` (RDM, Bodrum, 23y) — `Zdravko Dimitrov` (LW, Bodrum), `Louis Mouton` (AM, St-Étienne, 23y), `Pedro` (RW, Lazio, 38y, 10G+1A) — `Juan` (ST, Göztepe, 23y, 7G+5A).
- **Taktik & Transfer Gerçekçiliği (NOT: 9.2/10):** Olağanüstü gerçekçi ve **Anadolu kulüpleri için %100 transfer edilebilir** bir kadro! La Liga alt-orta sıra savunma tecrübesi (`Diego Rico €1.2M`, `Domingos Duarte €0.8M`, `Tenaglia €3.0M`) + genç Türk kaleci (`Deniz Ertaş €1M → 2026 +%250!`) + Ligue 1/Süper Lig patlama potansiyelli genç eksen (`Louis Mouton €0.7M → +%471!`, `Juan €2.5M → +%380!`) + tecrübeli golcü kanat lideri (`Pedro €1M`, 10 gol!). €14.93M harcamayla €25.95M adil değer (`+€13.85M` artı değer) yaratıyor.

#### 2. `ust_orta_super_lig` — Üst-Orta Süper Lig (€35M, `4-2-3-1`, TFF 12+2)
- **İlk 11:** `Deniz Ertaş [TR]` — `Diego Rico` (LB), `Abdülkerim Bardakcı [TR]` (LCB, P:91), `Alejandro Catena` (RCB, Osasuna, P:80), `Juan Iglesias` (RB, Getafe, P:80, `+43%`) — `Damián Rodríguez` (LDM, 22y U23), `Mario Martín` (RDM, Valladolid, 21y U23, **`+567%`!**) — `Sandro Ramírez` (LW, Las Palmas, 9G+3A), `Kamory Doumbia` (AM, Brest, 22y U23, **`+125%`!**), `Shavy Babicka` (RW, Toulouse) — `Juan` (ST, Göztepe, **`+380%`!**).
- **Taktik & Transfer Gerçekçiliği (NOT: 9.6/10 — EN DENGELİ SÜPER LİG İLK 11'İ!):** Bu kadro Göztepe, Samsunspor veya Başakşehir'i doğrudan **UEFA Avrupa Ligi grup aşamasına** taşır! Savunma dörtlüsünün ortalama performansı **86.0/100** (sol ayaklı `Abdülkerim` + `Catena` hava hakimiyeti + La Liga'nın en disiplinli iki beki `Diego Rico` & `Juan Iglesias`), önünde tamamı **21–22 yaş U23 yabancı** olan müthiş bir orta saha üçgeni (`Damián Rodríguez`, `Mario Martín`, `Kamory Doumbia`) ve hareketli ön üçlü (`Sandro Ramírez` doğal içe kat eden sol forvet + `Babicka` sprint + `Juan` bitiricilik)! Gerçekleşen 2026 getirisi: **Ortalama `+%143.1`, Medyan `+%42.9`**!

#### 3. `uc_buyukler` — Üç Büyükler İlk 11 (€80M, `4-2-3-1`, TFF 12+2) & `fig09_optimal_squad_pitch_demo.png`
- **İlk 11:** `Marko Dmitrović` (GK, Leganés, 33y, P:77) — `Diego Rico` (LB, P:93), `Abdülkerim Bardakcı [TR]` (LCB, P:91), `Burhan Ersoy [TR]` (RCB, ADS, 22y, P:29), `Neco Williams` (RB, Nottingham Forest, 24y, P:97, `+40%`) — `Damián Rodríguez` (LDM, 22y U23), `Lucas Torreira` (RDM, GS, 29y, P:91) — `Sofiane Diop` (LW, Nice, 25y, P:69, `+50%`), `Kamory Doumbia` (AM, 22y U23, `+125%`), `Paulo Dybala` (RW, Roma, 32y, P:74) — `Juan` (ST, 23y, `+380%`).
- **Taktik Analiz (NOT: 8.4/10 — Kritik "Barbell" Uyarısıyla):**
  - *Güçlü Yönler:* Sağ bekte orijinal sağ ayaklı `Neco Williams` (`RB`, P:97!), orta sahada `Lucas Torreira` liderliğinde enerjik bir 22 yaş partner (`Damián Rodríguez`) ve önünde `Kamory Doumbia`, sağdan sol ayağıyla içe kat eden `Paulo Dybala` (`RW/SS` rolü Roma/Juventus'taki doğal pozisyonu!), solda `Sofiane Diop` ve uçta `Juan` (`+380%`)! Ortalama performans **70.91/100** ve toplam net fırsat **`+€53.88M`** (`Greedy` algoritmaya göre **`+%44.45`** üstün!).
  - *UEFA Pro Eleştirisi — "Barbell / Cap-Filler" Etkisi:* €80M'lik bir Şampiyonlar Ligi/Süper Lig şampiyonluk ilk 11'inde, `€23.5M Neco Williams` ve `€15.6M Torreira`'nın yanına `RCB` olarak küme düşen Adana Demirspor'dan **`P:29.3`'lük €0.1M'lik `Burhan Ersoy`** yerleştirilmesi, matematiksel optimizasyonun bilinen bir **köşe çözümüdür**: model `avg_age <= 27.0` ve `TR >= 2` kısıtlarını en ucuz biçimde kapatmak için 1 slotu düşük kaliteli genç yerliyle "feda edip" kalan bütçeyi elit yıldızlara aktarmıştır. Gerçek bir şampiyonluk kadrosunda bu zayıf halka rakiplerce hedef alınır; bu nedenle Faz 4 Streamlit arayüzünde **`Bireysel Min. Performans Tabanı (ör. >= 45)`** opsiyonu sunulması önerilmektedir.
  - *`fig09_optimal_squad_pitch_demo.png` Görsel Denetimi:* **Kusursuz (10/10)!** Koyu lacivert + biçilmiş çim estetiği (Canva Slayt 17 kimliğine %100 sadık), `LB–LCB–RCB–RB` ve `LW–AM–RW` yatay hizalaması ile sol/sağ yönleri (Sol: `Diego Rico`, `Abdülkerim`, `Sofiane Diop`; Sağ: `Neco Williams`, `Burhan Ersoy`, `Paulo Dybala`) **hatasız**, sıfır metin çakışması, altın halka (`Lucas Torreira`) ve alt özet şeridi (`ΣΔV: +€53.9M | Ort. Yaş: 27.0 | Yabancı: 9`) yüksek çözünürlüklü makale kalitesindedir!

#### 4. `big5_moneyball` — Big-5 Moneyball Kulübü (€120M, `4-3-3`, UEFA FSR)
- **İlk 11:** `Lucas Perri` (GK, Lyon, 28y, P:79) — `Adama Boiro` (LB, Athletic, 23y), `Alejandro Francés` (LCB, Girona, 23y, `+50%`), `Domingos Duarte` (RCB, Getafe, 30y), `Neco Williams` (RB, Forest, 24y, P:97, `+40%`) — `Lucas Torreira` (DM, P:91), `Mateus Fernandes` (LCM, Southampton, 21y, **`+233%`!**), `Kamory Doumbia` (RCM, Brest, 22y, **`+125%`!**) — `Maximilian Beier` (LW, Dortmund, 23y, **`+60%`!**), `Samuel Chukwueze` (RW, Milan, 26y, **`+80%`!**), `Dailon Livramento` (ST, Verona, 24y, P:30).
- **Taktik Analiz (NOT: 9.0/10):** Brighton, Brentford veya Bologna'nın yönetim kuruluna doğrudan sunulabilecek kalitede, **24.88 yaş ortalamalı** dinamik bir `4-3-3`! Orta saha üçlüsü (`Torreira` + `Mateus Fernandes` + `Kamory Doumbia`) ve kanatlar (`Beier` + `Chukwueze`) olağanüstü modern yüksek-pres uyumu sergiliyor. 2026'da **11 oyuncunun 10'u değerini korudu veya patladı (Ort. `+%51.4`, Medyan `+%40.0`)**! Tek taktik not: santrfordaki `Dailon Livramento` (`P:29.7`, `has_fc25=0`, €0.8M) yukarıdaki "Barbell" davranışının ikinci örneğidir — gerçek sahada teknik direktör **`Maximilian Beier`'i santrfor (`ST`)** kaydırıp bütçeden €10M ayırarak daha güçlü bir sol kanat almayı tercih ederdi (bireysel `min_player_perf >= 45` kısıtı bunu otomatik çözer).

#### 5. `gelisim_resale_u24` — Gelişim & Satış Odaklı U24 Proje Kulübü (€25M, `3-4-3`, TFF 12+2)
- **İlk 11:** `Deniz Ertaş [TR]` (20y, `+250%`) — `Adama Boiro` (LCB, 23y), `Alejandro Francés` (CCB, 23y, `+50%`), `Hamza Güreler [TR]` (RCB, Başakşehir, 19y) — `Diego Rico` (LWB, 32y, P:93 — *tek tecrübeli kaptan çıpası!*), `Damián Rodríguez` (LCM, 22y), `Kamory Doumbia` (RCM, 22y, `+125%`), `Arda Okan Kurtulan [TR]` (RWB, ADS, 23y, **`+1900%`!**) — `Issa Soumaré` (LW, Le Havre, 25y, **`+300%`!**), `Shavy Babicka` (RW, Toulouse, 25y), `Juan` (ST, Göztepe, 23y, **`+380%`!**).
- **Taktik & Finansal Değerlendirme (NOT: 9.5/10 — PORTEFÖY YILDIZI!):** 23.47 yaş ortalamasıyla Sport Republic (Göztepe) / Nordsjælland / Ajax modelinin ders kitabı uygulaması! Sol ayaklı `Adama Boiro` üçlü savunmanın sol stoperi (`LCB`), ofansif `Arda Okan Kurtulan` sağ kanat bek (`RWB` — 2026'da €0.35M'den €7M'ye **`+%1900`** fırladı!), 32 yaşındaki `Diego Rico` ise genç savunmaya liderlik eden tek tecrübeli kaptan! 12 ayda **Ortalama `+%293.8`, Medyan `+%87.5`** gerçekleşen piyasa değeri büyümesiyle, €24.1M yatırım yapan bir proje kulübü yalnızca 1 yıl sonra servet değerinde varlık tabanına ulaşmaktadır!

#### 6. `uc_buyukler_25man_tff12_2` — Üç Büyükler 25 Kişilik Tam Kadro (€145M, TFF `12+2` U23)
- **Kadro Mimarisi (3 GK, 8 DEF, 8 MID, 6 FWD — 14 Yabancı [11 adet 23+ & 3 adet U23] + 11 Türk Yerli!):**
  - **Kaleciler (3/3 Türk Yerli — Dahi TFF Kontenjan Stratejisi!):** `İrfan Can Eğribayat` (27y), `Deniz Ertaş` (20y, `+250%`), `Ertuğrul Taşkıran` (36y, `+33%`) — **0 yabancı kontenjanı harcayarak tüm 14 yabancıyı saha oyuncularına ayırıyor!**
  - **Savunma (8 — 4 CB, 2 LB, 2 RB):** `Abdülkerim Bardakcı [TR]`, `Alejandro Catena`, `Alejandro Francés (U23F, +50%)`, `Burhan Ersoy [TR, 4. stoper yedeği — burada %100 mantıklı!]`, `Diego Rico`, `Adama Boiro`, `Juan Iglesias (+43%)`, `Zeki Çelik [TR, Roma, +133%!]`.
  - **Orta Saha (8):** `Lucas Torreira`, `Mateus Fernandes (U23F, +233%!)`, `Iñigo Ruiz de Galarreta`, `Kamory Doumbia (U23F, +125%!)`, `Louis Mouton (+471%!)`, `Ahmed Ildız [TR]`, `Bünyamin Balat [TR, +133%]`, `İzzet Çelik [TR, 21y]`.
  - **Hücum (6):** `Barış Alper Yılmaz [TR, +43%]`, `Yunus Akgün [TR, +29%]`, `Sofiane Diop (+50%)`, `Paulo Dybala`, `Pedro`, `Sergio Camello`.
- **Taktik Değerlendirme (NOT: 9.7/10 — ŞAMPİYONLAR LİGİ & SÜPER LİG ŞAMPİYONLUK ROTASYONU!):** Tek kelimeyle **muhteşem**! 25 kişilik modda "Barbell" zafiyeti tamamen ortadan kalkıyor çünkü `Burhan Ersoy` ve `İzzet Çelik` tam olması gereken yerde — **4. stoper / genç rotasyon yedeği** olarak kulübede yer alıyor! Asıl maç günü 11'inde Türk yerli süperstar omurgası (`İrfan Can/Deniz`, `Abdülkerim`, `Zeki Çelik`, `Barış Alper Yılmaz`, `Yunus Akgün`) + üst düzey yabancılar (`Torreira`, `Mateus Fernandes`, `Kamory Doumbia`, `Sofiane Diop`, `Paulo Dybala`, `Catena`, `Diego Rico`) ile hem Süper Lig şampiyonluğu hem UEFA Avrupa/Şampiyonlar Ligi çeyrek finali kovalayacak **€144M maliyetli, €221.6M adil değerli (`+€99.04M` net fırsat!), 2026'da `+%58.6` ortalama getiri üreten** rüya bir kadro! *(Not: `BENCH` / `STARTER` etiketlemesinde `Barış Alper`, `Yunus Akgün` ve `Zeki Çelik`'in amaç katkısı sırasından dolayı yedek görünmesi yalnızca görsel sıralamadır; teknik direktör maç gününde bu isimleri doğal olarak ilk 11'de başlatır.)*

---

## 3. TFF 2025-26 `12+2` (U23) Politika Karşı-Olgusal Analizi — Türk Futbol Yönetişimi İçin Çığır Açıcı Bulgu

`reports/tables/tff_policy_counterfactual.csv` tablosundaki karşı-olgusal (counterfactual) 0-1 ILP sonuçları, Türk futbol kamuoyunda yıllardır duygusal tartışmalara konu olan yabancı kuralını ilk kez **kesin matematiksel gölge maliyetlerle (shadow prices)** ölçmektedir:

| Kapsam / Bütçe | Regülasyon Senaryosu | Amaç ($Z^*$) | Gölge Maliyet vs. Serbest | Net Fırsat ($\sum \Delta V_i$) | Ort. Perf | Yabancı (23+ / U23) | Türk Yerli |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **İlk 11 (€80M)** | `OPEN_MONEYBALL` (Serbest) | `8.2939` | `0.00%` | `€69.24M` | `63.64` | 11 (8 / 3) | 0 |
| **İlk 11 (€80M)** | `TFF_2024_25_STANDARD` (≤10 Yab.) | `8.2726` | `-0.26%` | `€69.53M` | `63.23` | 10 (8 / 2) | 1 |
| **İlk 11 (€80M)** | **`TFF_2025_26_12_PLUS_2`** (≤9 Yab., ≥2 U23) | `8.1969` | **`-1.17%`** | `€66.50M` | **`63.89`** | **9 (7 / 2)** | **2** |
| **İlk 11 (€80M)** | **`TFF_LEGACY_8_PLUS_3`** (≤8 Yab., ≥3 TR) | `8.1152` | **`-2.16%`** | `€66.64` | **`58.13` (-5.8!)** | 8 (5 / 3) | 3 |
| **25-Kişilik (€145M)** | `OPEN_MONEYBALL` (Serbest) | `18.6014` | `0.00%` | **`€150.64M`** | `62.00` | 25 (18 / 7) | 0 |
| **25-Kişilik (€145M)** | `TFF_2024_25_STANDARD` (≤14 Yab.) | `17.5738` | **`-5.52%`** | **`€99.04M` (-€51.6M)** | `62.16` | **14 (11 / 3)** | **11** |
| **25-Kişilik (€145M)** | **`TFF_2025_26_12_PLUS_2`** (≤14, 23+ ≤12) | **`17.5738`** | **`-5.52%` (Marjinal: `%0.00`!)** | **`€99.04M` (Marjinal: `€0.00M`!)** | **`62.16`** | **14 (11 / 3)** | **11** |

**Yönetişim ve Sportif Direktörlük Yorumu (Makale İçin Ana Politika Katkısı):**
1. **14 Yabancı Tavanının Yapısal Maliyeti (`-%5.52` / `-€51.60M`):** 25 kişilik kadroda 11 yerli zorunluluğu, büyük bütçeli Türk kulüplerinin küresel piyasadaki arbitraj potansiyelini €150.6M'den €99.0M'ye daraltmaktadır — ancak saha içi ortalama kaliteyi (`62.00 → 62.16`) düşürmeden dengeli bir rotasyon kurmak mümkündür (`Barış Alper`, `Abdülkerim`, `Yunus Akgün`, `Zeki Çelik`, 3 yerli kaleci).
2. **TFF `12+2` (U23 Genç Yabancı) Alt Kuralının Sıfır Marjinal Maliyet (`%0.00`) Paradoksu:** Kulüp başkanları tarafından "kadromuzu zayıflatır" gerekçesiyle eleştirilen `12+2` U23 kuralı, **akıllı Moneyball planlaması yapan bir kulüp için bağlayıcı dahi değildir (non-binding constraint)**! Çünkü 25 kişilik optimal kadro zaten doğal olarak **3 adet U23 yabancı** (`Mateus Fernandes 21y`, `Kamory Doumbia 22y`, `Alejandro Francés 22y`) seçerek `11 adet 23+ yabancı ≤ 12` şartını kendiliğinden sağlamaktadır. Dolayısıyla TFF'nin `12+2` kuralı **veriye dayalı kulüplere sıfır maliyet yüklerken**, yalnızca 30+ yaşlı ve düşüşteki yüksek maaşlı ithalatlara (`Fred`, `Škriniar`, `Amrabat`, `Al-Musrati`) bağımlı irrasyonel transfer alışkanlığını disipline eden **Pareto-etkin bir regülasyon tasarımıdır!**
3. **Eski `8+3` Kuralının Terk Edilmesinin Haklılığı:** İlk 11'de 3 yerli zorunluluğu (`TFF_LEGACY_8_PLUS_3`) gölge maliyeti neredeyse ikiye katlarken (`-1.17% → -2.16%`), ilk 11 ortalama performansını **`-5.76 puan`** (`63.89 → 58.13`) aşağı çekmekte ve Faz 2'de Cengiz Ünder vakasında kanıtlanan yapay yerli bonservis balonunu beslemektedir.

---

## 4. Amaç Fonksiyonu ve Performans Metriği Ablasyon Doğrulaması (`objective_ablation.csv`)

€80M bütçe ve `4-2-3-1` dizilişi altında gerçekleştirilen 3 yönlü ablasyon, Faz 0'da ortaya attığımız teorik eleştiriyi **kesin sayısal kanıtla** taçlandırmıştır:

| Optimizasyon Modu | Maliyet (€M) | Net Fırsat ($\Delta V$) | Genel Perf | `GK` Perf | `DEF` Perf | `MID` Perf | `FWD` Perf | `DEF` Bütçe Payı | `MID+FWD` Bütçe Payı |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Mode_B_Position_Calibrated` (Önerilen)** | €76.77M | **`+€69.24M`** | **`63.64`** | **`64.67`** | **`64.67`** | **`65.97`** | `59.59` | **`%38.76`** | `%59.61` |
| **`Mode_B0_Proposal_Baseline_xGxA` (Naif Baz)** | €78.56M | `+€45.85M` (**-33.8%**) | `49.20` (**-14.4**) | **`35.53` (-29.1!)** | **`37.31` (-27.4!)** | `53.90` (-12.1) | `64.90` (+5.3) | **`%11.67` (Çöküş!)** | **`%86.04` (Aşırı Yığılma!)** |
| **`Mode_A_Slide15_Pure_Anomaly` (Saf $\Delta V$)** | €79.80M | **`+€91.99M`** | `62.78` | `92.82` | `52.89` (-11.8) | `67.49` | `61.24` | `%18.11` | `%80.60` |

**Bilimsel Makale İçin Üç Altın Çıkarım:**
1. **Omurga Açlığı (Spine Starvation) İspatı:** Naif `Norm(xG + xA)` metriği, kalecileri ve savunmacıları sıfıra yakın puanladığı için 0-1 ILP çözücüsü savunma hattının bütçe payını **`%38.76`'dan `%11.67`'ye** kesip bütçenin **`%86.04`'ünü orta saha ve forvetlere yığmaktadır**. Sonuç: Kaleci kalitesinde **`-29.14 puan`**, defans kalitesinde **`-27.36 puan`** çöküş ve toplam finansal fırsat değerinde **`-€23.39M`** kayıp!
2. **Mevkiye Kalibre `perf_score_0_100` Zaferi:** Önerdiğimiz mevki-kalibre indeks, dört hattın tamamında (`GK 64.7`, `DEF 64.7`, `MID 66.0`, `FWD 59.6`) dengeli bir şampiyonluk omurgası kurarken, naif metoda kıyasla **`+€23.39M` daha yüksek** net finansal arbitraj üretmektedir!
3. **`Mode A` (Slayt 15) vs. `Mode B` (TÜBİTAK) Stratejik Seçimi:** Saf Euro arbitrajı (`Mode A`, `+€91.99M`) finansal fırsat fazlasını maksimize etmekle birlikte yüksek Euro değerli orta saha/forvetlere yönelerek defans kalitesini `-11.8 puan` zayıflatmaktadır; **`Mode B` (`perf_score_0_100` + `Fark`)** ise hem sportif dengeyi hem finansal sürdürülebilirliği optimize eden ideal orta noktadır.

---

## 5. Faz 4 (Streamlit Karar Destek Arayüzü) İçin Son Gözlemci Tavsiyeleri

1. **İsteğe Bağlı "Zayıf Halka / Barbell Koruması" Kaydırıcısı (`min_player_perf`):** Streamlit arayüzündeki sol kontrol paneline varsayılanı `0` (serbest) ancak "İlk 11 Şampiyonluk Modu" için `45–50` olarak ayarlanabilen bir **Minimum Bireysel Performans Puanı** filtresi eklenmesi, yüksek bütçeli ilk 11'lerde `Burhan Ersoy (P:29)` veya `Dailon Livramento (P:30)` gibi tek-slotluk köşe çözümlerini kullanıcının tek tıkla engellemesini sağlayacaktır.
2. **25 Kişilik Kadro Görünümünde "En İyi Maç Günü 11'i" Sıralaması:** 25 kişilik tam kadroda ilk 11 ile 14 kişilik yedek kulübesi ayrılırken, oyuncuların salt `objective_contribution` (Fark ağırlıklı) yerine **`perf_score_0_100` ağırlıklı** sıralanması, `Barış Alper Yılmaz`, `Yunus Akgün` ve `Zeki Çelik` gibi as yıldızların sahada ilk 11'de, `38 yaşındaki Pedro` ve genç yedeklerin ise kulübede görünmesini sağlayarak teknik direktör deneyimini mükemmelleştirecektir.
3. **`fig09` Saha Görseli Standardının Korunması:** `fig09_optimal_squad_pitch_demo.png` doğrudan Streamlit arayüzünde ve bilimsel makalede aynen kullanılacak olgunluktadır.
