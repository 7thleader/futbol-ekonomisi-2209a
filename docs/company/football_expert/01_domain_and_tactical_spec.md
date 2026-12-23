# DEÜ Football Economics Labs — Faz 0: Futbol Ekonomisi, Düzenleyici Çerçeve ve Taktik Alan Şartnamesi

- **Doküman Kodu:** `FE-SPEC-01`
- **Sorumlu Birim:** Chief Football Officer & Taktik / Gözlemcilik (Scouting) Uzmanı (`football_expert`)
- **Makine Okunur Eş Konfigürasyon:** [`tactical_config.json`](./tactical_config.json)
- **Hedef Paydaşlar:** `ceo` (Faz Kapısı Onayı), `statistician` (Öznitelik Mühendisliği & Ablasyon Protokolü), `software_engineer` (ETL, 0-1 ILP Kısıtları & Streamlit/mplsoccer Arayüzü)
- **Tarih / Sürüm:** 2026-12-22 — v1.0.0

---

## 1. Yönetici Özeti ve Alan Tasarım İlkeleri

Modern futbol ekonomisinde sürdürülebilir başarı, yalnızca yüksek tahmini güce ($R^2 \ge 0.80$) sahip bir makine öğrenmesi modeli veya matematiksel olarak optimal bir 0-1 Tamsayılı Doğrusal Programlama (0-1 ILP) çözücüsü kurmakla sağlanamaz. Bir karar destek sisteminin spor direktörleri, teknik direktörler ve kulüp yönetimleri tarafından gerçek transfer masasında kullanılabilmesi için **dört temel futbol gerçekliğini** yapısal olarak içselleştirmesi gerekir:

1. **Lig Gücü vs. Piyasa Likiditesi Ayrımı:** Premier League'deki 15 gol ile Trendyol Süper Lig'deki 15 gol aynı zorluk derecesinde değildir; ancak Süper Lig'in piyasa değeri medyanı (€0.9M), sportif güç oranından çok daha sert bir likidite iskontosuna maruz kalmaktadır. Bu yapısal makas, sınır ötesi **Moneyball arbitrajının** ana kaynağıdır.
2. **Gerçekçi Düzenleyici Kısıtlar (TFF & UEFA FSR):** 2025-26 itibarıyla yürürlüğe giren **TFF 12+2 Yabancı Kuralı (U23 teşviki)**, **TFF Kulüp Harcama Limitleri** ve **UEFA %70 Kalıcı Kadro Maliyet Oranı (Squad Cost Ratio)** kulüplerin hareket alanını doğrudan belirler.
3. **Mevkiye Özgü Değerleme ve Performans Kalibrasyonu:** TÜBİTAK önerisindeki referans formül $\text{Norm}(xG + xA)$ tek başına kullanıldığında kalecileri (~0) ve stoper/ön liberoları yapısal olarak cezalandırır. Önerilen **Mevkiye Kalibre Edilmiş Bileşik Performans İndeksi (`perf_score_0_100`)**, tüm mevkileri adil `[0, 100]` ölçeğinde temsil ederken, önerideki `xG + xA` baz çizgisi doğrudan **ablasyon deneyi** için korunur.
4. **Taktiksel Tutarlılık ve Alt Mevki Uyumu:** 0-1 ILP modelinin 4 stoper ve 3 santrfor seçip "4-3-3" diye sunması saha içi intihardır. Her diziliş (`4-3-3`, `4-2-3-1`, `3-5-2`, `4-4-2`, `3-4-3`, `25 Kişilik Kadro`, `K-Transfer Paketi`), alt mevki (sub-position) eşleşmesi ve `mplsoccer` çakışmasız saha koordinatlarıyla tanımlanmıştır.

---

## 2. Lig Gücü ve Rekabetçi Kademe Katsayıları (Big-5 + Trendyol Süper Lig)

### 2.1 İkili Ölçüm Felsefesi: UEFA Katsayısı + Opta Derinlik Gücü

Avrupa'nın beş büyük ligi (`GB1`, `IT1`, `ES1`, `L1`, `FR1`) ile Trendyol Süper Lig (`TR1`) arasındaki geçişkenliği doğru modellemek için iki tamamlayıcı göstergeden yararlanılmıştır:

- **UEFA 5 Yıllık Ülke Katsayısı (2020/21–2024/25 Final):** Liglerin üst kademe (Avrupa kupaları) elit gücünü, yayın geliri ölçeğini ve uluslararası görünürlüğünü ölçer.
- **Opta Güç Sıralaması (Elo Tabanlı Ortalama Lig Derinliği):** UEFA katsayıları yalnızca Avrupa kupasına giden ilk 4–7 kulübü yansıtırken, Opta Elo ortalaması ligdeki tüm 18–20 takımın haftalık rekabet yoğunluğunu ölçer (ör. Premier League'in alt sıra derinliği veya Süper Lig'de Galatasaray/Fenerbahçe ile orta-alt sıra arasındaki makas).

Bileşik Lig Gücü ($S_{\text{lig}}$), saha içi istatistik dönüşümünde gerçekçi denge sağlamak amacıyla **%60 Opta Normalleştirilmiş Derinlik + %40 UEFA 5 Yıllık Normalleştirilmiş Katsayı** ağırlığıyla tanımlanmıştır. İstatistik dönüştürme katsayısı ise Süper Lig oyuncularını aşırı ezmeden lig zorluğunu yansıtan karekök sönümleme ($\sqrt{S_{\text{lig}}}$) ile hesaplanır.

### 2.2 Altı Lig İçin Doğrulanmış Ekonomik ve Sportif Katsayı Tablosu

*(Not: Medyan/Ortalama piyasa değerleri, projedeki gerçek 2025 Transfermarkt ham veri seti `data/raw/transfermarkt/players.csv.gz` üzerinden ampirik olarak doğrulanmıştır.)*

| TM Kodu | Lig Adı | Kademe (Tier) | UEFA 5-Yıl (2020-25) | UEFA Sıra | Opta Ort. (≈100) | Bileşik Güç ($S_{\text{lig}}$) | Stat Çeviri ($\sqrt{S_{\text{lig}}}$) | Gerçek TM Medyan (€M) | Gerçek TM Ort. (€M) | Likidite Primi (vs Big-4) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GB1`** | Premier League | Tier-1A (Süper-Prim) | **115.196** | #1 | 92.5 | **1.000** | **1.000** | **€12.0M** | **€18.50M** | **3.00×** |
| **`IT1`** | Serie A | Tier-1B (Elit Big-4) | **97.231** | #2 | 86.5 | **0.899** | **0.948** | €4.0M | €8.66M | 1.00× |
| **`ES1`** | La Liga | Tier-1B (Elit Big-4) | **94.453** | #3 | 86.2 | **0.887** | **0.942** | €3.0M | €9.27M | 0.75× |
| **`L1`** | Bundesliga | Tier-1B (Elit Big-4) | **86.331** | #4 | 85.3 | **0.853** | **0.924** | €4.0M | €9.19M | 1.00× |
| **`FR1`** | Ligue 1 | Tier-1C (Majör Big-5) | **73.093** | #5 | 81.0 | **0.779** | **0.883** | €4.0M | €9.15M | 1.00× |
| **`TR1`** | Trendyol Süper Lig | Tier-2A (İlk-10 Takipçi) | **43.900** | #10 | 70.5 | **0.610** | **0.781** | **€0.9M** | **€2.52M** | **0.225×** |

### 2.3 Kritik Futbol Ekonomisi Bulgusu ("İngiliz Primi" vs. "Süper Lig İskontosu")

Ham veriden doğrulanan en çarpıcı yapısal anomali şudur:
- **Premier League ("English Tax" / Yayın Geliri Balonu):** Premier League'in sportif gücü Serie A/Bundesliga'nın yalnızca **%11–17** üzerindeyken, medyan oyuncu piyasa değeri (€12.0M vs €4.0M) tam **%200 daha yüksektir (3.00×)**. Bu nedenle Premier League yedek/rotasyon oyuncuları, kıta Avrupası veya Süper Lig'e kıyasla sistematik olarak **şişkin fiyatlı (Overvalued)** görünme eğilimindedir.
- **Trendyol Süper Lig (Çift Kutuplu Yapı):** Süper Lig'de medyan oyuncu değeri €0.9M iken, kulüp bazlı kadro değerleri Galatasaray (€284.8M), Beşiktaş (€229.2M), Fenerbahçe (€194.0M) ve Trabzonspor (€145.6M) ile Anadolu kulüpleri (€18M–€35M) arasında **10 kata varan** bir kutuplaşma sergiler. Süper Lig'de üst düzey verimlilik gösteren ancak medyan lig iskontosu altında fiyatlanan oyuncular (özellikle 25 yaş altı), Avrupa'nın 5 büyük ligine satışta yüksek sermaye kazancı (resale upside) yaratır.

---

## 3. TFF Süper Lig ve UEFA FSR Düzenleyici Çerçevesi ile Kulüp Bütçe Arketipleri

### 3.1 TFF Yabancı Oyuncu Kontenjanı Evrimi ve 2025-26 "12+2" Kuralı

TFF'nin kademeli regülasyon dönüşümü, oyuncu değerlemelerini ve yerli oyuncu kıtlık primlerini doğrudan etkilemektedir:

1. **2023-24 Eski "8+3" Kuralı (Tarihsel Kıyas):** İlk 11'de en fazla 8 yabancı ve sahada en az 3 yerli zorunluluğu, Türk pasaportlu A milli oyuncular üzerinde yapay bir **"Yerli Kıtlık Primi"** yaratmıştır (bkz. Cengiz Ünder'in €15M bonservisi).
2. **2024-25 Standart Düzenlemesi:** A Takım listesinde en fazla 14 yabancı oyuncu; **maç günü kadrosunda ve ilk 11'de yabancı sınırlaması kaldırılmıştır** (sahaya 11 yabancı ile çıkılabilmektedir).
3. **2025-26 "12+2" Genç Yabancı (U23) Kuralı (Birincil Süper Lig Ön Ayarı):**
   - A Takım listesinde en fazla **14 yabancı** futbolcu yazılabilir.
   - Bu 14 oyuncunun **12'si için yaş sınırı aranmaz**; 13. ve 14. yabancı kontenjanının kullanılabilmesi için en az **2 yabancının 01.01.2003 ve sonrası doğumlu (U23)** olması zorunludur.
   - **0-1 ILP Matematiksel Karşılığı (25 Kişilik Kadro Modu için):**
     $$\sum_{i=1}^{N} F_i x_i \le 14 + s_{\text{yabancı}}$$
     $$\sum_{i=1}^{N} F_i \cdot \mathbb{I}(A_i > 23) \, x_i \le 12 + s_{\text{yabancı\_23+}}$$
     *(Bu doğrusal iki kısıt, 14 yabancı sınırını ve en fazla 12 adet 23 yaş üstü yabancı kuralını — yani 13. ve 14. yabancıların U23 olmasını — tam olarak ve ekstra ikili değişken gerektirmeden garanti eder!)*

### 3.2 UEFA Finansal Sürdürülebilirlik (FSR) ve TFF Harcama Limitleri

- **UEFA Kadro Maliyet Oranı (Squad Cost Rule):** 2023/24'te %90, 2024/25'te %80 olarak uygulanan geçiş süreci tamamlanmış; **2025/26 sezonundan itibaren kalıcı %70 tavanı** yürürlüğe girmiştir. Oyuncu maaşları + teknik ekip ücretleri + menajer komisyonları + bonservis amortismanları (en fazla **5 yıllık** yayılım ile sınırlı), düzeltilmiş kulüp gelirleri ve net transfer kârının %70'ini geçemez.
- **TFF 2025-26 Resmi Takım Harcama Limitleri (30 Haziran 2025 — TFF Kulüp Lisans Kurulu):**
  - *Üst Katman (Üç Büyükler + Trabzonspor):* Galatasaray 6,14 Milyar TL, Fenerbahçe 4,82 Milyar TL, Beşiktaş 3,40 Milyar TL, Trabzonspor 2,34 Milyar TL.
  - *Üst-Orta Katman:* Konyaspor 1,42 Milyar TL, Çaykur Rizespor 1,35 Milyar TL, Samsunspor 1,04 Milyar TL, Başakşehir FK 988 Milyon TL, Kayserispor 940 Milyon TL.
  - *Sıkı Bütçeli Anadolu / Yükselen Kulüpler:* Kocaelispor / Gençlerbirliği / Fatih Karagümrük 853 Milyon TL, Alanyaspor 669 Milyon TL, Gaziantep FK 570 Milyon TL, Göztepe 552 Milyon TL, Eyüpspor 547 Milyon TL, Kasımpaşa 481 Milyon TL, Antalyaspor 469 Milyon TL.
- **Ekonomik Çıkarım:** TL cinsinden harcama limitleri ve Euro cinsinden oyuncu maliyetleri arasındaki kur makası, Anadolu kulüpleri için her €1M'lik yanlış transferin yıllık harcama limitinin ~%7–10'unu eritmesi anlamına gelir. Bu da 0-1 ILP karar destek sisteminin ekonomik gerekliliğini somutlaştırır.

### 3.3 Gerçekçi Kulüp Bütçe Arketipleri (Streamlit & Senaryo Analizi Ön Ayarları)

| Arketip Kodu | Kulüp Profili | Referans Kulüpler (Gerçek TM Kadro Aralığı) | İlk 11 Bütçesi ($B_{\max,11}$) | 25 Kişilik Bütçe ($B_{\max,25}$) | K-Transfer Paketi | Maks. Yaş Ort. ($\bar{A}_{\max}$) | Yabancı Ön Ayarı (XI / 25) | Önerilen $(w_1, w_2)$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `anadolu_kulubu` | **Anadolu Kulübü** | Antalyaspor (€19M), Eyüpspor (€25M), Kayserispor (€27M), Konyaspor (€31M) | **€15M** | €25M | €5M | **26.5** | TFF 12+2 (XI ≤ 8) | (0.45, 0.55) |
| `ust_orta_super_lig` | **Üst-Orta Süper Lig** | Göztepe (€75M), Başakşehir (€58M), Samsunspor (€51M), Rizespor (€46M) | **€35M** | €55M | €12M | **26.0** | TFF 12+2 (XI ≤ 9) | (0.50, 0.50) |
| `uc_buyukler` | **Üç Büyükler (Sürdürülebilir)** | Galatasaray (€285M), Beşiktaş (€229M), Fenerbahçe (€194M), Trabzonspor (€146M) | **€80M** | €145M | €30M | **27.0** | TFF 12+2 (XI ≤ 9) | (0.60, 0.40) |
| `big5_moneyball` | **Big-5 Moneyball Kulübü** | Brighton, Brentford, Bologna, Sevilla, Stuttgart, Lens | **€120M** | €200M | €45M | **25.0** | UEFA FSR Homegrown | (0.55, 0.45) |
| `gelisim_resale_u24` | **U24 Gelişim & Satış Projesi** | Göztepe (Sport Republic), Ajax, Nordsjælland, Strasbourg | **€25M** | €42M | €10M | **23.5** | TFF 12+2 (≥4 U23) | (0.40, 0.60) |

---

## 4. Mevkiye Özgü Yaş-Değer Eğrileri, Sözleşme (Bosman) Etkisi ve Piyasa Yanlılıkları

### 4.1 Mevkiye Özgü Yaş-Değerleme Eğrileri (Position-Specific Age Curves)

Klasik ekonometrik değerleme modellerinde tüm oyunculara tek bir küresel $\text{Yaş} + \text{Yaş}^2$ eğrisi uygulanır (Müller vd., 2017). Oysa saha içi biyomekanik yıpranma ve bilişsel olgunlaşma mevkiler arasında dramatik biçimde ayrışır:

| Ana Mevki | Alt Rol Ayrımı | Değer Zirve Penceresi (Peak) | Zirve Merkezi ($\mu_{\text{yaş}}$) | Yeniden Satış Uçurumu (Resale Cliff) | Uçurum Sonrası Yıllık Değer Kaybı | Futbol Ekonomisi Gerekçesi |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`GK`** | Kaleci | **27 – 31** | **29.0** | **33+** | ~%18 / yıl | Pozisyon alma, savunma yönetimi ve karar olgunluğu geç zirve yapar; sakatlık yıpranması düşüktür. |
| **`DEF`** | Stoper (CB) | **26 – 29** | **27.5** | **30+** | ~%22 / yıl | Hava topu zamanlaması, okuma ve ikili mücadele tecrübesi 26-29 bandında zirvededir. |
| **`DEF`** | Bek / Kanat Bek (LB/RB) | **23 – 27** | **25.0** | **29+** | ~%26 / yıl | Tekrarlı yüksek şiddetli koşu (HSR) ve sprint hacmine aşırı bağımlılık erken amortisman yaratır. |
| **`MID`** | Ön Libero (DM) | **25 – 29** | **27.0** | **30+** | ~%22 / yıl | Oyun okuma, pas açısı kapama ve tempo kontrolü 30'a kadar yüksek piyasa değeri taşır. |
| **`MID`** | Merkez / Ofansif (CM/AM) | **24 – 27** | **25.5** | **29+** | ~%26 / yıl | Yüksek pres hacmi ve patlayıcı dönüşler nedeniyle 29 sonrası satış likiditesi hızla daralır. |
| **`FWD`** | Kanat (LW/RW) | **22 – 26** | **24.0** | **28+** | ~%30 / yıl | **En erken değer aşınması:** 1'e 1 patlayıcılık ve ivmelenme kaybı 28 yaşından itibaren sert fiyatlanır. |
| **`FWD`** | Santrfor (ST) | **24 – 27** | **25.5** | **29+** | ~%26 / yıl | Ceza sahası sezisi ve bitiricilik zirveyi kanatlara göre ~1.5 yıl uzatır; ancak 29+ yeniden satış değeri çöker. |

**`statistician` İçin Öznitelik Mühendisliği Talimatı:**
Model doğruluğunu ($R^2$) ve SHAP yorumlanabilirliğini artırmak için aşağıdaki mevkiye merkezli değişkenler türetilmelidir:
- `age_from_pos_peak = age - peak_center[pos_or_subpos]`
- `age_from_pos_peak_sq = (age - peak_center[pos_or_subpos]) ** 2`
- `is_past_resale_cliff = int(age >= resale_cliff_age[pos_or_subpos])`
- `u23_upside_flag = int(age <= 23)`

### 4.2 Kalan Sözleşme Süresi ve Bosman İskonto Eğrisi

Transfer piyasasında bir oyuncunun **saha içi ekonomik değeri** sabit kalsa bile, kalan sözleşme süresi kulübün pazarlık gücünü doğrusal olmayan biçimde belirler:

- **$\le 0.5$ Yıl (Bosman Ön-Sözleşme Penceresi):** %45 – %70 bonservis iskontosu (bedelsiz ayrılış riski).
- **$0.5 - 1.0$ Yıl (Son Sözleşme Yılı):** **%30 – %45 Bosman İskontosu**. Transfermarkt değerlemeleri bu etkiyi gecikmeli yansıttığından, 1 yıldan az sözleşmesi kalan yüksek performanslı oyuncular gerçek transfer masasında büyük **fırsat (Moneyball) penceresi** oluşturur.
- **$1.0 - 2.0$ Yıl ("Uzat ya da Sat" Yazı):** %10 – %20 pazarlık iskontosu.
- **$2.0 - 3.5$ Yıl (Nötr Referans):** ~%0 (standart piyasa dengesi).
- **$\ge 3.5$ Yıl (Korumalı Uzun Vadeli Varlık):** +%10 – %20 kulüp pazarlık primi (UEFA FSR 5 yıllık amortisman uyumlu).

### 4.3 Piyasa Fiyatlama Yanlılıkları (Anomalilerin Yapısal Kaynakları)

Modelimizin $\text{Fark}_i = \hat{Y}_i^{\text{OOF}} - Y_i < 0$ (Şişkin Değerli) olarak yakalayacağı oyuncular genellikle dört davranışsal/ekonomik yanlılıktan beslenir:
1. **İtibar Histerezisi (Star-Power Hysteresis):** Geçmişte €50M–€100M bandını görmüş yıldızların (`highest_market_value_in_eur / market_value_in_eur` yüksek) form düşüşleri piyasa değerine 12–18 ay gecikmeli yansır (bkz. Jack Grealish, Cengiz Ünder). *(Uyarı: `highest_market_value_in_eur` hedef sızıntısı/anchoring yaratacağı için ana adil değer tahmin modelinde öznitelik olarak KULLANILMAMALI, yalnızca vaka analizi ve teşhis sütunu olarak saklanmalıdır!)*
2. **İngiliz / Büyük Kulüp Görünürlük Primi:** Şampiyonlar Ligi ve Premier League yayın ekosistemi, yedek kulübesindeki oyuncuların dahi fiyatını yapay biçimde yüksek tutar.
3. **Medya / Gol-Odaklı Temsil Yanlılığı:** Ceza sahasında 15 gol atan ancak oyun içi katkısı düşük santrforlar aşırı fiyatlanırken; topu üçüncü bölgeye taşıyan ön liberolar ve pasör stoperler sistematik olarak iskontolu kalır.
4. **Düşük Süreklilik (Availability) Körlüğü:** Kronik sakatlık nedeniyle sezonda 1.000 dakikanın altında kalan isimler, 90 dakika başı yüksek oranlarla (küçük örneklem gürültüsü) yanıltıcı görünebilir.

---

## 5. Naif `xG + xA` Eleştirisi ve Mevkiye Kalibre Edilmiş Bileşik Performans İndeksi (`perf_score_0_100`)

### 5.1 Neden Naif `Norm(xG + xA)` Kadro Optimizasyonunda Yapısal Hata Üretir?

TÜBİTAK 2209-A önerisinin 4. bölümünde ilk prototip olarak tanımlanan amaç fonksiyonu:
$$P_i^{\text{baz}} = w_1 \cdot \text{Norm}(xG_i + xA_i) + w_2 \cdot \text{Norm}(\text{Fark}_i)$$
bilimsel kıyaslama (ablasyon) için mutlaka korunmalıdır; ancak saf futbol gerçekçiliği açısından **dört ciddi yapısal zaaf** barındırır:

1. **Kaleci Körlüğü (Goalkeeper Erasure):** Dünyanın en iyi kalecisi dahi sezonda $xG + xA \approx 0.00 - 0.02 / 90$ üretir. Küresel $\text{Norm}(xG + xA)$ altında **tüm kalecilerin performans skoru sıfıra çöker**. 0-1 ILP çözücüsü, kaleci seçiminde saha içi kaliteyi tamamen görmezden gelip yalnızca en ucuz veya en yüksek gürültülü $\text{Fark}_i$ değerine sahip kaleciyi seçer.
2. **Stoper ve Ön Libero Çarpıklığı:** Savunma hattının omurgasını oluşturan stoperler (CB) ve 6 numaralar (DM) değerlerini şut engelleme, ikili mücadele, hava topu, top kapma, yenilen golü engelleme ve hat kıran progresif paslarla üretir. Naif `xG + xA`, kornerden tesadüfen 4 gol atan zayıf bir stoperi, ligin en az gol yiyen elit savunma liderinin önüne koyar.
3. **Mevkiler Arası Ölçek Sıkışması ve Bütçe Açlığı (Spine Starvation):** Bir santrforun ortalama `xG + xA / 90` değeri `0.65–0.90` bandındayken, bir orta sahanın `0.18–0.30`, bir defansın `0.06–0.14` civarındadır. Tüm havuz üzerinden tek bir min-max normalleştirmesi yapıldığında hücumcular `[0.60, 1.00]` aralığını işgal ederken defans ve kaleciler `[0.00, 0.15]` aralığına sıkışır. Sonuç olarak ILP çözücüsü, bütçenin %65–75'ini forvetlere harcayıp takımın savunma omurgasını (GK-CB-DM) çökertir!
4. **Lig Zorluğu ve Dakika Güvenilirliği Körlüğü:** Süper Lig'de 920 dakika oynayıp penaltı/sonradan girişle 0.85 `xG+xA/90` üreten bir oyuncu, Premier League'de 3.100 dakika oynayıp 0.65 üreten elit bir yıldıza tercih edilebilir.

### 5.2 İki Modlu Ablasyon Mimarisi

Bu çalışmada hem TÜBİTAK önerisine tam sadakat hem de uluslararası yayın düzeyinde futbol gerçekçiliği sağlamak için **iki paralel performans modu** tanımlanmıştır:

- **Mod 1 (`proposal_baseline_xg_xa`):** Öneri metnindeki $\text{Norm}(xG + xA)$ (xG/xA eksik olan alt lig satırlarında $G + A / 90$ yedeğiyle). Makalede **Ablasyon Baz Çizgisi** olarak raporlanır.
- **Mod 2 (`perf_score_0_100` — Varsayılan Önerilen Mod):** Mevki içi winsorize (%2–%98) yüzdelik sıralama ile `[0, 100]` ölçeğine kalibre edilmiş, lig zorluğu ($\sqrt{S_{\text{lig}}}$) ve süreklilik güvenilirliği ($R_i$) ile düzeltilmiş **Mevkiye Kalibre Edilmiş Bileşik Performans İndeksi**.

#### Lig Zorluğu ve Süreklilik Güvenilirliği Çarpanları

1. **Lig Düzeltmeli Çıktı:** Ham per-90 hücum/üretim metrikleri $\tilde{m}_i = m_i \cdot \sqrt{S_{\text{lig}}(i)}$ ile; yenilen gol (inverse) metrikleri ise daha güçlü ligde gol yememeyi ödüllendirecek biçimde $\tilde{g}_{\text{conceded}, i}^{-1} = \frac{\sqrt{S_{\text{lig}}(i)}}{\text{GA90}_i + 0.25}$ ile ölçeklenir.
2. **Dakika Güvenilirlik Faktörü ($R_i$):**
   $$R_i = 0.85 + 0.15 \cdot \min\left(\frac{\text{minutes\_played}_i}{2700},\, 1.0\right)$$
   Böylece 900–1.000 dakikalık küçük örneklem patlamaları hafifçe törpülenir, 2.700+ dakika istikrarlı ilk 11 oynayan oyuncular %15'e kadar güvenilirlik avantajı elde eder.
3. **Sıfır Sızıntı (Zero-Leakage) Kuralı:** `perf_score_0_100` hesaplamasında **`market_value_in_eur`, `highest_market_value_in_eur` veya transfer bedeli kesinlikle KULLANILAMAZ**. Bu metrik yalnızca saha içi performans ve bağımsız gözlemci yetenek puanlarından türetilir ve 3. Aşama (0-1 ILP) performans girdisi olarak hizmet eder.

### 5.3 Mevki Bazlı Ağırlık Formülleri (Katman-1 Tam Veri & Katman-2 Garantili Yedek)

Ham veri denetimimizde kritik bir teknik bulgu tespit edilmiştir: GitHub kaynaklı SoFIFA FC25 işlenmiş dosyasında (`processed__players_with_metrics.csv`) **kaleci (GK) satırları yer almamakta** ve FBref canlı bağlantıları zaman zaman HTTP 403 vermektedir. Buna karşın Transfermarkt maç günlükleri (`appearances.csv.gz` + `games.csv.gz`), 6 ligin tamamındaki **her kaleci ve saha oyuncusu** için oynanan dakika, gol, asist, kart, **oyuncunun sahada olduğu dakikalardaki takım yenilen gol/90 oranı, gol yenmeyen maç (clean sheet) oranı ve maç başı puan (PPM)** istatistiklerini %100 güvenilirlikle üretmektedir.

Bu nedenle `perf_score_0_100` iki katmanlı olarak şartnamelendirilmiştir (`tactical_config.json` içinde tüm ağırlık toplamları `1.00` olarak doğrulanmıştır):

#### A. Kaleci (`GK`) Performans İndeksi
- **Katman-1 (FBref + TM + SoFIFA GK tam ise):**
  - `%30` `PSxG - GA / 90` (Post-Shot xG eksi Yenilen Gol — kalecilik kalitesinin altın standardı, lig düzeltmeli)
  - `%20` Kurtarış Yüzdesi (`Save %`)
  - `%15` Gol Yenmeyen Maç Oranı (`Clean Sheet Rate`, lig düzeltmeli)
  - `%15` Ters Yenilen Gol / 90 (`inv_goals_conceded_per90`, lig düzeltmeli)
  - `%10` Süpürücü Kaleci & Dağıtım (`OPA/90`, uzun pas isabeti / GK Kicking)
  - `%10` Süreklilik (Dakika Payı) & A Milli Tecrübe (`international_caps`)
- **Katman-2 (Garantili TM Maç Günlüğü + Kulüp Bağlamı Yedeği — Sıfır NaN Garantisi):**
  - `%30` Ters Yenilen Gol / 90 (`inv_goals_conceded_per90_adj`, `appearances` + `games` birleşiminden)
  - `%25` Gol Yenmeyen Maç Oranı (`clean_sheet_rate_adj`, >=60 dk oynanan maçlarda 0 gol yeme)
  - `%20` Oyuncuyla Takım Maç Başı Puanı (`team_ppm_with_player_adj`)
  - `%15` Birinci Kaleci Sürekliliği (`minutes_availability_share`)
  - `%10` A Milli Tecrübe & Mevcut GK Gözlemci Puanı (varsa SoFIFA GK, yoksa yaş-lig normalize milli maç vekili)

#### B. Defans (`DEF` — Stoper & Bek/Kanat Bek) Performans İndeksi
- **Katman-1 (Tam Veri):** `%25` Savunma Aksiyonları/90 (top kapma + pas arası + blok + hava topu), `%20` Ters Takım Yenilen Gol/90 (lig düzeltmeli), `%20` Progresif Pas & Top Taşıma/90, `%15` Gözlemci Savunma/Fizik/OVR (`DEF`, `PHY`, `OVR`), `%10` Hücum Katkısı (`xG+xA/90`, beklerde orta/asist ağırlıklı), `%10` Süreklilik ve Disiplin (dakika payı eksi kart cezası).
- **Katman-2 (TM + SoFIFA Yedeği):** `%30` Gözlemci Savunma & Fizik Bileşiği (`DEF`, `Def Awareness`, `Interceptions`, `Standing Tackle`, `PHY`), `%25` Ters Yenilen Gol/90 (lig düzeltmeli), `%15` Clean Sheet Oranı (lig düzeltmeli), `%15` Gözlemci Pas & Oyun Kurma + OVR (`PAS`, `Short/Long Passing`, `OVR`), `%10` Skor Katkısı (`G+A/90`, lig düzeltmeli), `%5` Süreklilik & Disiplin.

#### C. Orta Saha (`MID` — DM, CM, AM) Performans İndeksi
- **Katman-1 (Tam Veri):** `%25` Progresif Pas & Top Taşıma/90, `%20` Şans Yaratma (`xA` + Kilit Pas/90), `%20` Top Kazanma & Baskı (`Tackles + Interceptions + Pressures/90`), `%15` Gol Tehdidi (`npxG + Goals/90`), `%10` Gözlemci Oyun Kurma (`PAS`, `DRI`, `Vision`, `OVR`), `%10` Süreklilik & Takım PPM.
- **Katman-2 (TM + SoFIFA Yedeği):** `%25` Ağırlıklı Skor Katkısı (`0.45*G/90 + 0.55*A/90`, lig düzeltmeli), `%25` Gözlemci Oyun Kurma Bileşiği (`PAS`, `Vision`, `Short/Long Passing`, `Ball Control`, `DRI`), `%20` Gözlemci İki Yönlü Motor & OVR (`DEF`, `Interceptions`, `Stamina`, `Reactions`, `OVR`), `%15` Takım PPM (lig düzeltmeli), `%15` Süreklilik (Dakika Payı).

#### D. Forvet / Hücum (`FWD` — ST, LW, RW, SS) Performans İndeksi
- **Katman-1 (Tam Veri):** `%35` Gol Tehdidi (`npxG` + Gol/90, lig düzeltmeli), `%25` Yaratıcılık (`xA` + Asist/90, lig düzeltmeli), `%15` Şut Yaratan Aksiyonlar (`SCA/90`) & Progresif Top Taşıma, `%15` Gözlemci Hücum Bileşiği (`SHO`, `DRI`, `PAC`, `Finishing`, `OVR`), `%10` Süreklilik & Takım PPM.
- **Katman-2 (TM + SoFIFA Yedeği):** `%35` Gol/90 (lig düzeltmeli), `%20` Asist/90 (lig düzeltmeli), `%25` Gözlemci Hücum & Bitiricilik Bileşiği (`SHO`, `Finishing`, `Positioning`, `DRI`, `PAC`, `OVR`), `%10` Takım PPM (lig düzeltmeli), `%10` Süreklilik (Dakika Payı).

---

## 6. Taktik Dizilişler, Alt Mevki Slot Eşleştirmesi ve `mplsoccer` Koordinat Standardı

### 6.1 `mplsoccer` Opta Koordinat Doğrulaması (`pitch_type='opta'`)

Projenin Python 3.12 sanal ortamındaki `mplsoccer` kütüphanesi doğrudan test edilerek eksen yönleri doğrulanmıştır (`invert_y = False`):
- **`x ∈ [0, 100]`:** Kendi kalemiz (`0`) → Rakip kale (`100`). (`VerticalPitch` üzerinde aşağıdan yukarıya.)
- **`y ∈ [0, 100]`:** Sağ taç çizgisi (`0`) → Merkez (`50`) → Sol taç çizgisi (`100`). (`VerticalPitch` üzerinde `xlim = (104, -4)` olduğundan **`y > 50` ekranın SOLUNDA (Sol Bek / Sol Kanat)**, **`y < 50` ekranın SAĞINDA (Sağ Bek / Sağ Kanat)** yer alır!)
- **Çakışmasızlık Garantisi:** `tactical_config.json` içindeki tüm 5 dizilişin her bir 11'li slot kombinasyonu geometrik doğrulamadan geçirilmiştir; tüm dizilişlerde en yakın iki oyuncu arasındaki Öklid mesafesi **$\ge 18.50$ birim** (`4-3-3` ve `4-4-2`'de `20.40`, `4-2-3-1`'de `19.80`, `3-5-2` ve `3-4-3`'te `18.50`) olacak şekilde ayarlanmıştır.

### 6.2 Desteklenen 5 Taktik Diziliş + Tam Kadro & Transfer Paketi Şablonları

| Diziliş / Şablon | Kadro Boyutu ($K$) | Birincil 4-Grup Dağılımı (GK-DEF-MID-FWD) | Esnek Alt-Mevki Sınırları (Slot Modu) | Taktiksel Rol Özeti ve Transfermarkt Uyumu |
| :--- | :---: | :---: | :---: | :--- |
| **`4-3-3`** | 11 | `1 - 4 - 3 - 3` | GK:1, DEF:4, MID:3, FWD:3 | Tek 6 numara (`DM`), iki 8 numara (`LCM/RCM`), iki kanat forvet (`LW/RW`), tek santrfor (`ST`). |
| **`4-2-3-1`** | 11 | `1 - 4 - 3 - 3` | GK:1, DEF:4, MID:3-5, FWD:1-3 | Süper Lig standardı: Çift pivot (`LDM/RDM`), 10 numara (`AM`), iki kanat (`LW/RW` — TM'de `Attack/FWD`), tek `ST`. |
| **`3-5-2`** | 11 | `1 - 5 - 3 - 2` *(Klasik: 1-3-5-2)* | GK:1, DEF:3-5, MID:3-5, FWD:2 | 3 stoper (`LCB/CCB/RCB`) + 2 kanat bek (`LWB/RWB` — TM'de ağırlıklı `Left/Right-Back`, ikincil `LM/RM`) + 3 merkez + çift forvet (`LST/RST`). |
| **`4-4-2`** | 11 | `1 - 4 - 4 - 2` | GK:1, DEF:4, MID:2-4, FWD:2-4 | Klasik iki dörtlü blok; `LM/RM` slotları hem kanat orta saha hem içe kat eden kanat forvetleri kabul eder. |
| **`3-4-3`** | 11 | `1 - 5 - 2 - 3` *(Klasik: 1-3-4-3)* | GK:1, DEF:3-5, MID:2-4, FWD:3 | 3 stoper + 2 kanat bek (`LWB/RWB`) + çift merkez (`LCM/RCM`) + 2 ters ayaklı iç forvet (`LW/RW`) + `ST`. |
| **`25-man-squad`** | 25 | `3 - 8 - 8 - 6` | Alt mevki: 3 GK, 4 CB, 2 LB, 2 RB, 2 DM, 4 CM, 2 AM, 2 LW, 2 RW, 2 ST | UEFA List A / TFF A-Takım tam sezonluk 2-derinlikli kadro (tüm mevkilerde 1 as + 1 yedek + 3. kaleci). |
| **`transfer-pack-3`** | 3 | `0 - 1 - 1 - 1` | 1 CB + 1 CM + 1 ST | Yaz dönemi "Omurga Güçlendirme" 3'lü transfer paketi. |
| **`transfer-pack-5`** | 5 | `1 - 1 - 2 - 1` | 1 GK + 1 CB + 1 DM + 1 AM + 1 ST | Çekirdek yeniden yapılanma 5'li transfer paketi. |

### 6.3 Yazılım Mühendisi İçin Alt Mevki (Sub-Position) Optimizasyon Kuralı

`software_engineer`, 0-1 ILP çözücüsünde iki düzeyi desteklemelidir:
1. **Düzey 1 (Klasik 4-Grup Kısıtı — Öneri Sadakati):** $\sum_{i \in M_p} x_i = M_p$ ($p \in \{\text{GK, DEF, MID, FWD}\}$).
2. **Düzey 2 (Taktik Gerçekçilik — Alt Mevki Garantisi, Varsayılan Önerilen):** Örneğin `4-3-3` veya `4-2-3-1` seçildiğinde, savunma 4'lüsünde **en az 2 `Centre-Back`, en az 1 `Left-Back`, en az 1 `Right-Back`**; hücum 3'lüsünde **en az 1 `Centre-Forward`, en az 1 sol/sağ kanat** seçilmesini sağlayan alt-mevki kısıtları (veya slot-atama bipartite eşleştirme bonusu/kısıtı) eklenir. Böylece optimizasyon sonucunda asla "4 stoperli" veya "santrforsuz 3 sol kanatlı" gerçek dışı kadrolar oluşmaz!

---

## 7. Canva Sunumu Vaka Çalışmaları İçin Alan Hipotezleri ve Denetim Protokolü

Projenin ham Transfermarkt (`players.csv.gz`, `player_valuations.csv.gz`, `appearances.csv.gz`) ve SoFIFA FC25 (`processed__players_with_metrics.csv`) verileri üzerinde gerçekleştirilen ön inceleme, Canva sunumundaki 3 bayrak vaka için son derece zengin ve zamansal olarak doğrulanabilir hipotezler ortaya koymuştur. Faz 2 (Modelleme) tamamlandığında `football_expert` her üç oyuncuyu aşağıdaki eksenlerde derinlemesine denetleyecektir:

### 7.1 Vaka 1: Jack Grealish (`tm_player_id = 203460`) — *"İngiliz Primi ve İtibar Histerezisi Tuzağı"*

- **Gerçek Veri İzleri:**
  - *Değerleme Çöküşü:* €100M (zirve) → **€65M** (Mart 2024) → **€60M** (Mayıs 2024) → **€55M** (Ekim 2024) → **€35M** (Mart 2025) → **€28M** (Mayıs 2025) → **€20M** (Haziran 2026, Everton FC).
  - *Saha İçi Çıktı:* Man City'de 2023-24 EPL'de yalnızca **1.001 dk (3G, 1A)**; 2024-25 EPL'de **715 dk (1G, 1A)**; ardından 2025-26 Everton'da **1.632 dk (2G, 6A)**.
- **Test Edilecek Alan Hipotezleri:**
  1. **İleriye Dönük Anomali Sinyali (Temporal Backtest):** 2023-24 ve 2024-25 kesitlerinde modelin Grealish'i güçlü biçimde **Şişkin Değerli ($\text{Fark}_i \ll 0$)** olarak işaretlemesi beklenir. Zira 29 yaşına giren (kanat satış uçurumu 28+), 715–1.001 dk oynayıp 0.25–0.36 G+A/90 üreten bir sol kanat oyuncusunun €55M–€60M fiyatlanması yalnızca **Premier League 3.0× likidite primi** ve **Şampiyonlar Ligi/€100M geçmiş transfer çıpası** ile açıklanabilir. Piyasanın sonraki 18 ayda değerini €60M'den €20M'ye (-%67) indirmesi, modelin anomali tespitinin gerçek dünya öngörü gücünü kanıtlayacaktır.
  2. **2025-26 Yeniden Fiyatlama Kontrolü:** Everton'da 1.632 dk ve 2G+6A (0.44 G+A/90) ile toparlanıp €20M'ye gerilediğinde, yeni kesitte hâlâ overvalued mı yoksa yaş-30 sınırında adil değere yakınsamış mı olduğu SHAP şelale (waterfall) grafiğiyle incelenecektir.

### 7.2 Vaka 2: Cengiz Ünder (`tm_player_id = 341647`) — *"Çöken Yerli Kıtlık Primi ve Süreklilik Krizi"*

- **Gerçek Veri İzleri:**
  - *Değerleme Çöküşü:* €35M (Roma/Marseille zirvesi) → Fenerbahçe'ye €15M bonservis (2023) → **€14M** (Mayıs 2024) → **€10M** (Ekim 2024) → **€7.5M** (Aralık 2024 / LAFC kiralık) → **€7.0M** (Ekim 2025, Beşiktaş) → **€4.0M** (Mayıs 2026).
  - *Saha İçi Çıktı:* 2023-24 TR1'de **1.029 dk (9G, 3A)**; 2024-25 TR1'de yalnızca **30 dk (0G, 0A)** (toplam 134 dk Avrupa dahil); 2025-26 TR1 Beşiktaş'ta **1.173 dk (5G, 3A)**. FC25 profili: `OVR 76`, `SHO 75`, ancak **`DEF 38` ve `PHY 58`** (çok düşük savunma/fizik tabanı!).
- **Test Edilecek Alan Hipotezleri:**
  1. **Regülasyon Şoku ve Yerli Priminin Buharlaşması:** 2023-24'teki €14M piyasa değeri ve €15M bonservisi, hem geçmiş Big-5 itibarından hem de TFF'nin eski **8+3 yerli zorunluluğu kıtlık priminden** besleniyordu. 2024-25'te TFF'nin ilk 11 yabancı sınırını serbest bırakmasıyla Türk pasaportlu kanat kıtlığı ortadan kalktı ve oyuncu €14M → €4M (-%71) yapısal değer erimesi yaşadı.
  2. **Kritik Metodolojik Bulgu (900 Dk Eşiği ve Küçük Örneklem Tuzağı):** 2023-24'te 1.029 dakikadaki 9G+3A (1.05 G+A/90 — tek maçta İstanbulspor'a 4 gol dahil!) naif per-90 metrikleri yanıltabilir; ancak düşük dakika payı (`~%30`), zayıf `DEF/PHY` profili ve 2024-25'te **900 dakika birincil kohortunun tamamen dışına düşmesi (30 dk!)**, neden `reliability_factor` ve `>=900 dk` vs `>=500 dk` duyarlılık analizinin hayati olduğunu ders kitabı gibi gösterir.
  3. **2025-26 Aşırı Düzeltme Testi:** Beşiktaş'ta 1.173 dk (5G+3A) ve €4M güncel değerde piyasanın aşırı tepki (overshoot) verip vermediği, yani artık adil değer civarına mı yoksa küçük bir fırsat bölgesine mi geçtiği denetlenecektir.

### 7.3 Vaka 3: Youssef En-Nesyri (`tm_player_id = 433049`) — *"Saf Gol Verimliliği vs. Süper Lig İskontosu ve Rol Asimetrisi"*

- **Gerçek Veri İzleri:**
  - *Değerleme Seyri:* €40M (Sevilla zirvesi) → **€20M** (Haziran 2024, Sevilla → Fenerbahçe ~€19.5M transfer) → **€22M** (Ekim 2024) → **€24M** (Mart/Haziran 2025) → **€17M** (Haziran 2026, kış dönemi Suudi Pro Lig `SA1` geçişi sonrası).
  - *Saha İçi Çıktı:* 2023-24 La Liga'da **2.576 dk (16G, 2A)**; 2024-25 Süper Lig'de **2.002 dk (20G, 6A — 1.17 G+A/90!) + Avrupa Ligi'nde 867 dk (6G, 0A)**; 2025-26 ilk yarı TR1'de **1.008 dk (7G, 0A)**. FC25 profili: `OVR 83, PAC 82, SHO 82, PHY 80`, ancak **`PAS 63`**!
- **Test Edilecek Alan Hipotezleri:**
  1. **Lig Katsayısının Kritik Sınavı:** En-Nesyri'nin 2024-25'teki 20G+6A Süper Lig patlaması, lig gücü düzeltmesi *olmayan* bir modelde oyuncuyu yapay biçimde €45M+ değerleyebilir. Buna karşılık **Lig Gücü Kalibre Edilmiş Model ($S_{\text{TR1}} = 0.610$)**, Süper Lig gol dönüşüm iskontosunu, 28 yaşına yaklaşan santrfor yeniden satış tavanını ve **`PAS 63` oyun kurulum sınırını** birlikte fiyatlayarak Transfermarkt'ın neden €24M'de tavan yaptığını rasyonel biçimde açıklayacaktır.
  2. **Fırsat Penceresi ve Rol Uyumu:** 2023-24 La Liga (€20M, 16 gol) ve 2024-25 Fenerbahçe (€20M→€24M, toplam 26 gol + 6 asist) kesitlerinde En-Nesyri'nin **pozitif adil değer farkı ($\text{Fark}_i > 0$ — verimli gol yatırımı)** üretip üretmediği; ancak yalnızca yüksek orta/geçiş oyunu oynayan takımlarda (`4-2-3-1` veya `3-5-2` çift forvet) optimum verim verdiği, kısa paslı set oyununda ise `PAS 63` profilinin SHAP üzerinde negatif çekim yaratıp yaratmadığı incelenecektir.

---

## 8. Fazlar Arası Koordinasyon ve Kalite Kapısı Kontrol Listesi

- **`software_engineer` İçin Bağlayıcı Girdiler:**
  1. Tüm lig katsayıları, TFF/UEFA kısıtları, bütçe arketipleri, performans ağırlıkları ve `mplsoccer` koordinatları doğrudan [`tactical_config.json`](./tactical_config.json) dosyasından okunmalıdır (hard-code yasaktır).
  2. ETL aşamasında Transfermarkt `appearances` + `games` birleşiminden her oyuncu için `team_goals_conceded_per90`, `clean_sheet_rate`, `team_ppm_with_player` ve `minutes_availability_share` sütunları mutlaka türetilmelidir (böylece GK ve Süper Lig oyuncuları için Katman-2 `perf_score_0_100` %100 dolu olur).
  3. 0-1 ILP motoru hem `Mod A` (Slayt 15: $\Delta V_i$) hem `Mod B` (TÜBİTAK: $w_1 \text{Norm}(\text{Perf}_i) + w_2 \text{Norm}(\text{Fark}_i)$) amaç fonksiyonlarını, hem `perf_score_0_100` hem `perf_score_baseline_xg_xa` ablasyon seçeneklerini, hem de TFF `12+2` (U23 yabancı) kısıtını desteklemelidir.
- **`statistician` İçin Bağlayıcı Girdiler:**
  1. `composite_league_strength`, `uefa_5yr_normalized`, `age_from_pos_peak`, `age_from_pos_peak_sq`, `is_past_resale_cliff`, `contract_years_remaining` ve `is_bosman_final_year` öznitelikleri ana değerleme modellerine eklenmelidir.
  2. `highest_market_value_in_eur` ve `perf_score_0_100` hedef sızıntısı / döngüsellik riski nedeniyle değerleme ML eğitimine **alınmamalı**, `perf_score_0_100` yalnızca Aşama 3 optimizasyonu ve keşif analizinde kullanılmalıdır.
  3. Faz 2 sonunda Jack Grealish, Cengiz Ünder ve Youssef En-Nesyri'nin OOF tahminleri ve SHAP dökümleri `football_expert` denetimine sunulmalıdır.
