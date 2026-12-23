# Futbol Ekonomisinde Sürdürülebilirlik: Açıklanabilir Makine Öğrenmesi ile Finansal Anomali Tespiti ve 0-1 Tamsayılı Doğrusal Programlama ile Optimum Bütçe ve Kadro Planlaması

**Yazarlar:** Kemal Gezgin¹, Bilal Asıltaş¹, Özgür Danışman¹  
**Kurum:** ¹Dokuz Eylül Üniversitesi, İzmir, Türkiye  
**Destek Programı:** TÜBİTAK 2209-A Üniversite Öğrencileri Araştırma Projeleri Destekleme Programı  
**Tarih:** Aralık 2026

---

## Özet

Avrupa ve Türkiye futbol ekonomisinde artan borç yükü, kur baskısı, UEFA Finansal Sürdürülebilirlik Regülasyonları (FSR) ve Türkiye Futbol Federasyonu (TFF) harcama limitleri, bütçesi kısıtlı kulüpleri sezgisel transfer harcamalarından veri odaklı kaynak tahsisine geçmeye zorlamaktadır. Bununla birlikte mevcut akademik literatür, makine öğrenmesi tabanlı piyasa değeri tahmini ile yöneylem araştırması tabanlı kadro optimizasyonunu çoğunlukla birbirinden kopuk iki problem olarak ele almaktadır. Bu çalışmada, *"Önce Tahmin Et, Sonra Optimize Et" (Predict-then-Optimize)* karar çerçevesi altında bu iki halkayı bütünleştiren, açıklanabilir ve matematiksel olarak küresel optimum garanti eden dört aşamalı bir Karar Destek Sistemi geliştirilmiş ve gerçek açık kaynak verilerle ampirik olarak doğrulanmıştır. İlk aşamada Transfermarkt, EA Sports FC 25 (SoFIFA) ve FBref kaynaklarından Avrupa'nın beş büyük ligi ile Trendyol Süper Lig'de 2024–25 sezonunda en az 900 dakika süre alan $N = 1.848$ futbolcu (duyarlılık analizi için $\ge 500$ dk kohortu: $N = 2.229$) ve 2021–2023 zamansal doğrulama paneli ($N = 5.825$ oyuncu-sezon), RapidFuzz ($\ge \%90$ benzerlik + çapraz doğrulama, 100 örnekli denetimde $\%0$ yanlış pozitif) ile birleştirilmiştir. İkinci aşamada sıfır veri sızıntılı 128 nedensel öznitelik üzerinde doğrusal ekonometrik baz modeller (OLS, Ridge, Lasso, ElasticNet), Optuna TPE (50'şer deneme) ile ayarlanan CatBoost, XGBoost, LightGBM ve topluluk modelleri karşılaştırılmıştır. Açıklanabilirlik şampiyonu `Stacking_SLSQP_Convex` modeli holdout test setinde $R^2 = 0{,}9015$ (%95 Bootstrap GA: $[0{,}8793,\, 0{,}9201]$, Euro $R^2 = 0{,}8711$, Euro MAE $= €3{,}75\text{M}$; hibrit `Stacking_NNLS_Ridge` $R^2 = 0{,}9058$, 36-çift Holm-düzeltmeli Wilcoxon $p = 0{,}00037$) düzeyine ulaşarak TÜBİTAK $R^2 \ge 0{,}80$ hedefini belirgin biçimde aşmış; Duan (1983) smearing düzeltmesi ($\hat{\phi} = 1{,}0830$) log-geri dönüşüm yanlılığını %82,4 azaltmış ve Süper Lig kalibrasyon eşitliği ($\bar{e}_{\text{TR1}} = -0{,}0242$, $\text{MCR} = 0{,}9223$) doğrulanmıştır. Zaman dışı (out-of-time) Moneyball geriye dönük testinde modelin düşük değerli (*undervalued*) işaretlediği oyuncular 12 ay sonra aşırı değerli (*overvalued*) oyunculardan 2021–2023 nedensel panelinde ($N = 5.406$) **+17,57 yüzde puan** (onluk dilim Spearman $\rho = 1{,}0000, p = 6{,}65\times 10^{-64}$; hata düzeltme yakınsama hızı $\hat{\beta}_{\text{Fark}} = 0{,}1510, p = 2{,}82\times 10^{-20}$), 2024–25$\rightarrow$2026 ileriye dönük kohortunda ($N = 1.633$) ise **+25,05 yüzde puan** (Mann–Whitney $p = 6{,}45\times 10^{-6}$; $\hat{\beta}_{\text{Fark}} = 0{,}1448, p = 3{,}06\times 10^{-5}$) daha yüksek değer artışı kaydetmiştir. Kesin TreeSHAP ve LMDI Euro ayrıştırması (hata $\approx €0{,}00$), piyasa fiyatlamasının %85,2'sinin yaş, kulüp/lig prestiji, genel yetenek ve gol üretimi tarafından belirlendiğini, oyun kurulumu ve savunmanın yalnızca %2,90 pay aldığını göstermiştir. Üçüncü aşamada Hoffman–Kruskal Tam Tekmodüler rol akışı ve elastik gevşek (*slack*) değişkenlerle kurgulanan 0-1 Tamsayılı Doğrusal Programlama (ILP) modeli PuLP (CBC) ve Google OR-Tools (CBC/SCIP/HiGHS) arasında 12 senaryonun tamamında `0,0` sapmayla ($67\text{–}1.278\text{ ms}$) özdeş küresel optimuma yakınsamış; açgözlü sezgisel stratejilere karşı %11,9–%410,3 üstünlük sağlamış ve TFF 2025–26 `12+2` (U23) yabancı alt kotasının veriye dayalı bir 25 kişilik kadroda **%0,00 ek marjinal gölge maliyet** ürettiğini ortaya koymuştur. Son aşamada tüm sistem, etkileşimli 5 sekmeli bir Streamlit + `mplsoccer` Karar Destek Arayüzüne taşınmış ve 47/47 otomatik testle doğrulanmıştır.

**Anahtar Kelimeler:** Futbol Analitiği, Açıklanabilir Makine Öğrenmesi (SHAP), Finansal Anomali Tespiti, 0-1 Tamsayılı Doğrusal Programlama, Kadro Optimizasyonu

---

# Sustainability in Football Economics: Financial Anomaly Detection via Explainable Machine Learning and Optimal Budget & Squad Planning via 0-1 Integer Linear Programming

## Abstract

Escalating club indebtedness, exchange-rate volatility, UEFA Financial Sustainability Regulations (FSR), and Turkish Football Federation (TFF) spending limits increasingly compel budget-constrained football clubs to replace intuitive transfer spending with data-driven resource allocation. Yet existing scholarship largely treats machine-learning player valuation and operations-research squad optimization as disconnected problems. Grounded in the *Predict-then-Optimize* decision paradigm, this study develops and empirically validates an end-to-end, explainable, and globally optimal four-stage Decision Support System using exclusively open-source empirical data. First, we integrate Transfermarkt, EA Sports FC 25 (SoFIFA), and FBref datasets across Europe's Big-5 leagues and the Turkish Trendyol Süper Lig for the completed 2024–25 season ($N = 1,848$ players with $\ge 900$ minutes; sensitivity cohort $N = 2,229$ with $\ge 500$ minutes) alongside a strictly causal 2021–2023 longitudinal panel ($N = 5,825$ player-seasons), linked via RapidFuzz ($\ge 90\%$ threshold with cross-field verification; $0/100$ false positives). Second, using 128 strictly causal, zero-leakage features, we benchmark econometric baselines (OLS, Ridge, Lasso, ElasticNet) against Optuna TPE-tuned (50 trials each) CatBoost, XGBoost, LightGBM, and stacking ensembles. The explainable champion `Stacking_SLSQP_Convex` achieves holdout $R^2 = 0.9015$ (95% bootstrap CI $[0.8793,\, 0.9201]$, Euro $R^2 = 0.8711$, Euro MAE $= €3.75\text{M}$; hybrid `Stacking_NNLS_Ridge` reaches $R^2 = 0.9058$, 36-pair Holm-adjusted Wilcoxon $p = 0.00037$), while Duan's smearing estimator ($\hat{\phi} = 1.0830$) eliminates 82.4% of Jensen retransformation bias and verifies cross-league Süper Lig calibration parity ($\bar{e}_{\text{TR1}} = -0.0242$, $\text{MCR} = 0.9223$). Out-of-time Moneyball backtests confirm that model-flagged undervalued players outperform overvalued peers over the subsequent 12 months by **+17.57 percentage points** in the 2021–2023 causal panel ($N = 5,406$; decile Spearman $\rho = 1.0000, p = 6.65\times 10^{-64}$; error-correction speed $\hat{\beta}_{\text{Fark}} = 0.1510, p = 2.82\times 10^{-20}$) and **+25.05 percentage points** prospectively into 2026 ($N = 1,633$; Mann–Whitney $p = 6.45\times 10^{-6}$; $\hat{\beta}_{\text{Fark}} = 0.1448, p = 3.06\times 10^{-5}$). Exact out-of-fold TreeSHAP and LMDI Euro decomposition (additivity error $\approx €0.00$) reveal that while age, league/club prestige, scouted ability, and goal output drive 85.2% of market pricing, ball progression and defense account for only 2.90%. Third, a unified 0-1 Integer Linear Programming (ILP) model employing a Hoffman–Kruskal totally unimodular role-flow reformulation and two-stage elastic slack rescue achieves exact zero-discrepancy parity (`0.0`, `67–1,278 ms`) across PuLP (CBC) and Google OR-Tools (CBC/SCIP/HiGHS), outperforms greedy heuristics by 11.9%–410.3%, demonstrates that naive `xG+xA` objectives trigger severe goalkeeper (-29.1 pts) and defender (-27.4 pts) quality collapse, and uncovers that TFF's 2025–26 `12+2` U23 foreign sub-quota imposes **0.00% marginal shadow cost** on data-driven 25-man squads. Finally, the pipeline is deployed as a five-tab interactive Streamlit + `mplsoccer` Decision Support System verified by 47/47 automated tests.

**Keywords:** Football Analytics, Explainable Machine Learning (SHAP), Financial Anomaly Detection, 0-1 Integer Linear Programming, Squad Optimization

---

## 1. Giriş

Modern profesyonel futbol, yıllık on milyarlarca Euro büyüklüğünde küresel bir ekonomik ekosisteme dönüşmüş olmakla birlikte, mali gelirlerin ligler ve kulüpler arasındaki dağılımı giderek asimetrik hâle gelmektedir. Avrupa'nın beş büyük ligi (İngiltere Premier League, İspanya La Liga, Almanya Bundesliga, İtalya Serie A ve Fransa Ligue 1) yayın ve ticari gelirlerde baskın bir ölçek yakalarken; Trendyol Süper Lig gibi yükselen ancak döviz kuru dalgalanmalarına, yüksek borç servis yüküne ve sıkı düzenleyici tavanlara maruz kalan liglerdeki kulüpler dar bir mali manevra alanı içinde rekabet etmek zorundadır. UEFA Finansal Sürdürülebilirlik Regülasyonları'nın (FSR) 2025–26 sezonundan itibaren kalıcı olarak yürürlüğe koyduğu %70'lik kadro maliyet oranı tavanı ve Türkiye Futbol Federasyonu'nun (TFF) resmi kulüp harcama limitleri ile yabancı oyuncu kontenjanları, hatalı tek bir yüksek bonservisli transferin dahi bir kulübün çok yıllık sportif ve finansal dengesini sarsabileceği bir ortam yaratmıştır.

Buna rağmen transfer piyasasındaki kaynak tahsisi kararları hâlen geniş ölçüde öznel gözlemci kanaatlerine, menajer yönlendirmelerine, medya görünürlüğüne ve geçmiş şöhret algısına dayanmaktadır. Bu yapısal bilgi asimetrisi, piyasa fiyatlamasında iki yönlü **finansal anomaliler** doğurmaktadır: sahadaki verimliliği ve yeniden satış potansiyeli güncel bonservis-maaş maliyetinin belirgin biçimde üzerinde kalan **düşük fiyatlanmış fırsat (*undervalued*) oyuncular** ile popülerlik, büyük lig primi veya geçmiş başarı çıpaları nedeniyle gerçek saha katkısının üzerinde fiyatlanan **şişkin değerli (*overvalued*) oyuncular**. Spor ekonomisinde kökeni beyzboldaki *Sabermetrics* devrimine ve 2002 Oakland Athletics örneğine uzanan **Moneyball** felsefesi (Hakes ve Sauer, 2006), kısıtlı bütçeli kulüplerin dev rakipleriyle rekabet edebilmesinin temel yolunu tam da bu sistematik fiyatlama hatalarının nicel olarak yakalanmasında görmektedir.

Futbol analitiği literatürü son on yılda hızla gelişmiş olsa da iki temel yapısal boşluk varlığını sürdürmektedir:
1. **Tahmin ile Karar Verme Arasındaki Kopukluk:** Çalışmaların bir kolu istatistiksel ve makine öğrenmesi algoritmalarıyla futbolcu piyasa değerini tahmin etmeye odaklanırken (Müller vd., 2017), diğer kolu hazır yetenek puanları veya fantezi futbol verileri üzerinden matematiksel kadro optimizasyonu kurmaktadır (Özceylan, 2016; Zhao vd., 2021; Verhoosel, 2024; Travers, 2025). Oysa bir futbolcunun tekil olarak "fırsat" bulunması, o oyuncunun kulübün toplam bütçe, diziliş, yaş ortalaması, performans tabanı ve yabancı kontenjanı kısıtları altında en uygun kadroya girmesi gerektiğini garanti etmez.
2. **Kara Kutu Değerleme, Kalibrasyon Eksikliği ve Saha İçi Metrik Yanlılığı:** Mevcut değerleme çalışmalarının önemli bir kısmı logaritmik dönüşümden Euro ölçeğine geçerken ortaya çıkan Jensen eşitsizliği yanlılığını (Duan, 1983), tahmin belirsizliğini, zaman dışı (out-of-time) piyasa yakınsama testini ve karar vericilerin güvenini kazanacak mevki bazlı açıklanabilirliği (Lundberg ve Lee, 2017) birlikte sunmamaktadır. Öte yandan, kadro optimizasyonunda yalnızca gol/asist veya `xG + xA` gibi hücum temelli tek boyutlu skorların kullanılması, kaleci ve savunma oyuncularının sistematik olarak cezalandırılmasına ("omurga açlığı" — *spine starvation*) yol açmaktadır.

Bu çalışma, yöneylem araştırmasında Elmachtoub ve Grigas (2022) tarafından kuramsallaştırılan **"Önce Tahmin Et, Sonra Optimize Et" (*Predict-then-Optimize*)** paradigmasını futbol ekonomisine uçtan uca uyarlayarak aşağıdaki dört araştırma sorusuna ampirik yanıt aramaktadır:
- **AS1 (Değerleme Doğruluğu ve Genelleme):** Çok kaynaklı gerçek açık veriler (Transfermarkt, EA FC 25, FBref) üzerinde sıfır veri sızıntısı ve sıfır ileriye bakma (look-ahead) disipliniyle eğitilen gradyan artırma ve topluluk modelleri, doğrusal ekonometrik baz modellere kıyasla piyasa değeri tahmininde istatistiksel olarak anlamlı bir üstünlük ve Süper Lig dâhil 6 ligde kalibrasyon eşitliği sağlayabilir mi?
- **AS2 (Ampirik Moneyball Yakınsaması):** Modelin ürettiği örneklem dışı finansal anomali skoru ($\text{Fark}_i = \hat{Y}_i^{\text{OOF}} - Y_i$), yalnızca statik bir regresyon artığı mıdır, yoksa 12 ay sonraki gerçek transfer piyasası değer artışlarını istatistiksel olarak anlamlı biçimde öngören ekonomik bir yakınsama sinyali midir?
- **AS3 (Açıklanabilir Değerleme Mekanizması):** Oyun teorisine dayalı kesin TreeSHAP ve LMDI Euro ayrıştırması altında, futbolcu piyasa değerini belirleyen ekonomik sütunlar kaleci (GK), defans (DEF), orta saha (MID) ve forvet (FWD) mevkileri arasında nasıl farklılaşmakta ve Moneyball arbitrajının temel kaynağı hangi ihmal edilen saha içi aksiyonlardan doğmaktadır?
- **AS4 (Küresel Optimum Kadro ve Regülasyon Gölge Maliyeti):** ML kaynaklı fırsat skorlarını mevkiye kalibre edilmiş performans indeksiyle birleştiren 0-1 Tamsayılı Doğrusal Programlama (ILP) modeli, açgözlü (greedy) transfer stratejilerine kıyasla ne ölçüde verimlilik artışı sağlamakta ve TFF'nin 2025–26 sezonu `12+2` (U23) yabancı kontenjanının kulüplere yüklediği kesin matematiksel gölge maliyeti nedir?

Çalışmanın literatüre altı özgün katkısı özetle şunlardır: (i) Avrupa Big-5 ve Trendyol Süper Lig'i kapsayan sıfır sızıntılı, SHA-256 provenanslı çok kaynaklı veri mimarisi ve MCAR/Block-MAR çift rejimli kayıp veri deneyi; (ii) Duan (1983) smearing düzeltmeli, yerel ağırlıklı %90 Conformal belirsizlik bantlı ve 7.039 oyuncu-sezonluk iki bağımsız zaman dışı panelde kanıtlanmış Moneyball yakınsama analizi; (iii) kesin TreeSHAP + LMDI Euro ayrıştırmasıyla (`€0,00` hata) işaretli/mutlak kaleci taban kayması ayrımı ve oyun kurulumu/savunma fiyatlama boşluğunun (%2,90) keşfi; (iv) Hoffman–Kruskal (1956) Tam Tekmodüler rol akışıyla dört bağımsız çözücüde özdeş optimum veren elastik slack'li 0-1 ILP motoru; (v) TFF `12+2` (U23) alt kotasının sıfır marjinal gölge maliyet (%0,00) bulgusu ile ham `xG+xA` amaç fonksiyonundaki omurga açlığının nicel ispatı; ve (vi) tüm boru hattını tek tıkla karar vericiye sunan açık kaynaklı 5 sekmeli Streamlit + `mplsoccer` Karar Destek Sistemi.

---

## 2. Literatür Taraması

### 2.1 Makine Öğrenmesi ile Futbolcu Piyasa Değeri Tahmini ve Açıklanabilirlik

Futbol ekonomisinde oyuncu fiyatlamasını veri temelli olarak modelleme çabaları, Hakes ve Sauer'in (2006) beyzbolda piyasa verimsizliklerini belgeleyen kurucu *Moneyball* değerlendirmesinin ardından Avrupa futboluna taşınmıştır. Müller, Simons ve Weinmann (2017), Transfermarkt kitle kaynaklı değerlemelerinin popülerlik ve medya görünürlüğü yanlılığı taşıdığını ortaya koyarak, çok düzeyli regresyon ve saha içi performans göstergeleriyle logaritmik ölçekte ($Y_i = \ln V_i$) nesnel piyasa değeri tahmininin mümkün olduğunu göstermiştir. Sağ kuyruğu son derece uzun olan piyasa değeri dağılımlarında logaritmik dönüşüm standart hâle gelmekle birlikte, log-ölçek tahminlerinin Euro ölçeğine doğrudan üstel dönüşümü ($\exp(\hat{Y}_i)$) Jensen eşitsizliği nedeniyle sistematik bir aşağı yönlü yanlılık doğurmaktadır; bu ekonometrik sorunun parametrik olmayan çözümü Duan (1983) tarafından önerilen *smearing* düzeltmesi ve Manning (1998) tarafından geliştirilen değişen varyanslı (heteroskedastik) grup düzeltmesidir.

Doğrusal ve yarı-parametrik ekonometrik modellerin yaş, mevki, lig seviyesi ve performans arasındaki karmaşık etkileşimleri yakalamada sınırlı kalmasıyla birlikte, gradyan artırma tabanlı karar ağacı aileleri tablo verilerinde baskın paradigma hâline gelmiştir: düzenlileştirilmiş seviye tabanlı **XGBoost** (Chen ve Guestrin, 2016), histogram ve yaprak tabanlı yüksek hızlı **LightGBM** (Ke vd., 2017) ve simetrik ağaçlarla kategorik değişkenleri yanlılıksız işleyen **CatBoost** (Prokhorenkova vd., 2018). Bu modellerin hiperparametre uzaylarının elle taranması yerine TPE (Tree-structured Parzen Estimator) tabanlı otomatik optimizasyonu için **Optuna** çerçevesi (Akiba vd., 2019) standartlaşmıştır. Öte yandan yüksek doğruluklu ağaç topluluklarının "kara kutu" doğasını aşmak ve kulüp yönetimleri ile teknik heyetlerin modele güvenini tesis etmek amacıyla işbirlikçi oyun teorisine dayalı **SHAP (SHapley Additive exPlanations)** yöntemi (Lundberg ve Lee, 2017) benimsenmiştir. Log-ölçekli SHAP katkılarının karar verici için doğrudan parasal (€M) toplamsallıkla ifade edilmesinde ise enerji ve iktisat literatüründe mükemmel ayrıştırma özelliğiyle tanınan **Logaritmik Ortalama Divisia İndeksi (LMDI)** (Ang, 2004) doğal bir matematiksel köprü sunmaktadır. Son olarak, dağılım varsayımı gerektirmeyen sonlu örneklem kapsam garantileri sunan **Conformal Prediction** (Lei vd., 2018; Romano, Patterson ve Candès, 2019) ve model kıyaslamalarında istatistiksel anlamlılık sağlayan **Diebold–Mariano** testi (Diebold ve Mariano, 1995) ile sonlu örneklem düzeltmesi **HLN** (Harvey, Leybourne ve Newbold, 1997), değerleme modellerinin bilimsel güvenilirliğini tamamlayan temel araçlardır.

### 2.2 Yöneylem Araştırması ile Kadro Optimizasyonu ve Predict-then-Optimize Çerçevesi

Kısıtlı bütçe altında optimum futbol kadrosu kurma problemi, yöneylem araştırmasında çok kısıtlı **0-1 Sırt Çantası (*0-1 Multidimensional Knapsack*)** ve tamsayılı doğrusal programlama (ILP) sınıfına girmektedir. Özceylan (2016), Analitik Hiyerarşi Süreci (AHP) ağırlıklarını tamsayılı programlamayla birleştirerek bütçe, mevki, yabancı kontenjanı ve yaş kısıtları altında kadro seçimi gerçekleştirmiştir. Zhao vd. (2021), FIFA/SoFIFA yetenek özniteliklerini kullanarak çok amaçlı kadro seçimi önermiş; Verhoosel (2024) veri odaklı kadro kurulumunu etkileşimli bir karar destek sistemine taşımış; Travers (2025) ise fantezi futbol bağlamında verimli tamsayılı programlama algoritmaları geliştirmiştir. Bu optimizasyon problemlerinin açık kaynaklı Python ekosisteminde modellenmesi ve çözülmesinde **PuLP** (Mitchell, O'Sullivan ve Dunning, 2011) ile Google OR-Tools yaygın standartlar olup, çoklu mevki atama yapılarının ağ akışı formuna indirgenerek tamsayı gevşetmelerinin sıkılaştırılmasında **Hoffman ve Kruskal'ın (1956) Tam Tekmodülerlik (Total Unimodularity)** teoremi belirgin hesaplama avantajı sağlamaktadır.

Bununla birlikte, literatürde tahmin ve optimizasyon aşamalarının bütünleşik tasarımı Elmachtoub ve Grigas (2022) tarafından *"Smart Predict, then Optimize"* yaklaşımıyla sistematik hâle getirilmiş olmasına karşın, futbol ekonomisinde **sıfır sızıntılı XAI tabanlı finansal anomali tespiti + zaman dışı piyasa yakınsama doğrulaması + regülasyon kısıtlı 0-1 ILP + etkileşimli saha karar destek arayüzünü** özellikle Trendyol Süper Lig'i de kapsayacak biçimde tek bir uçtan uca mimaride birleştiren bir çalışma bulunmamaktadır.

### 2.3 Literatür Karşılaştırma Matrisi

**Tablo 1.** Temel literatür çalışmaları ile önerilen TÜBİTAK 2209-A bütünleşik sisteminin metodolojik karşılaştırması.

| Çalışma | Kapsam / Lig | ML Değerleme & HPO | XAI (SHAP) & Belirsizlik | Zaman Dışı Piyasa Backtesti | 0-1 ILP & Gevşek (Slack) | Yabancı Kotası / TFF Analizi | Etkileşimli Karar Arayüzü |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Hakes & Sauer (2006) | MLB (Beyzbol) | Ekonometrik OLS | — | ✓ (Kazanma/Maaş) | — | — | — |
| Özceylan (2016) | Türkiye / Örnek Olay | — (AHP Ağırlık) | — | — | ✓ (ILP, sabit) | ✓ (Yabancı kısıtı) | — |
| Müller vd. (2017) | Avrupa Big-5 | Çok Düzeyli Reg. | — | — | — | — | — |
| Zhao vd. (2021) | FIFA Veri Seti | — (Hazır Puan) | — | — | ✓ (Çok Amaçlı) | — | — |
| Elmachtoub & Grigas (2022) | Genel OR Kuramı | Teorik SPO Çerçeve | — | — | ✓ (Genel LP/ILP) | — | — |
| Verhoosel (2024) | Avrupa Ligleri | Performans Skoru | — | — | ✓ (Kadro Opt.) | — | ✓ (Karar Destek) |
| Travers (2025) | Premier League (FPL) | Fantezi Tahmini | — | — | ✓ (Hızlı ILP) | — | — |
| **Bu Çalışma (DEÜ 2209-A)** | **Big-5 + Trendyol Süper Lig** | **9 Model + Optuna (50t) + Stacking** | **Exact TreeSHAP + LMDI € + %90 Conformal** | **✓ (7.039 Oyuncu-Sezon, 2021–26)** | **✓ (4-Çözücü TU ILP + Elastik Slack)** | **✓ (TFF 12+2 / 24-25 / 8+3 Gölge Maliyet)** | **✓ (5 Sekmeli Streamlit + `mplsoccer`)** |

---

## 3. Veri Seti, Çok Kaynaklı Eşleştirme ve Öznitelik Mühendisliği

### 3.1 Gerçek Açık Kaynak Veri Mimarisi ve Risk-1 B Planı Uygulaması

Araştırmada sentetik veya uydurma hiçbir kayıt kullanılmaksızın, SHA-256 doğrulama özetleriyle (`provenance_manifest.json` ve `supplement_manifest.json`) arşivlenmiş üç bağımsız açık kaynak veri katmanı birleştirilmiştir:
1. **Transfermarkt İlişkisel Arşivi (`dcaribou/transfermarkt-datasets`, 7 tablo):** 50.149 futbolcu profili, 656.301 tarihsel piyasa değeri güncellemesi (2000–Haziran 2026) ve 1.894.350 maç bazlı katılım kaydı (2012–Haziran 2026). Avrupa'nın beş büyük ligi (`GB1, ES1, L1, IT1, FR1`) ile **Trendyol Süper Lig (`TR1`)** ve Avrupa kupaları (`CL, EL, UCOL`) tam kapsamlı olarak alınmıştır.
2. **EA Sports FC 25 / SoFIFA Tam Gözlemci Veritabanı (`16.161` futbolcu × `58` öznitelik):** 35'in üzerinde teknik, fiziksel ve zihinsel alt yetenek puanının yanı sıra **1.816 kaleci** (`GK Diving, Handling, Kicking, Positioning, Reflexes`) ve **381 Trendyol Süper Lig** oyuncusunu içermektedir.
3. **FBref Big-5 2024–25 İleri Saha İçi Metrikleri (`2.854` kayıt / `2.707` tekil oyuncu × `267` sütun):** 90 dakika başına `xG`, `npxG`, `xAG (xA)`, progresif pas (`PrgP`), progresif top taşıma (`PrgC`), kilit pas (`KP`), üçüncü bölgeye pas (`1/3`), top kapma ve pas arası (`Tkl+Int`), blok, hava topu oranı (`AerWon%`), şut/gol yaratan aksiyonlar (`SCA/GCA`) ile kaleci ileri metrikleri (`Save%`, `PSxG−GA/90`, `CS%`).

TÜBİTAK 2209-A Risk Yönetimi 1. Kayıt doğrultusunda, canlı FBref Süper Lig ve Understat uç noktalarında karşılaşılan HTTP 403 / erişim kısıtları kesinlikle aşılmaya çalışılmamış; doğrudan açık kaynaklı yedek veri yükleyici (**B Planı**) devreye alınmıştır. Bu yapı sayesinde Big-5 ligleri 3 katmanın tamamıyla (%98 FBref kapsamı), Süper Lig ise Transfermarkt maç/takım agregasyonu + tam EA FC 25 gözlemci/kaleci katmanıyla kapsanmış ve yapısal FBref boşluğunun Süper Lig aleyhine herhangi bir kalibrasyon yanlılığı yaratıp yaratmadığı Bölüm 5.2'de resmi olarak denetlenmiştir.

### 3.2 Zamansal Çıpalama, Örneklem Akışı (CONSORT) ve RapidFuzz Eşleştirmesi

İleriye bakma (*look-ahead*) sızıntısını tamamen engellemek için kesitsel veri seti tamamlanmış **2024–25 sezonuna (`season == 2024`, kesim tarihi $t_0 = \text{30 Haziran 2025}$)** sabitlenmiştir. Her oyuncunun hedef piyasa değeri $V_i$, $t_0$'da veya öncesinde yayımlanan en güncel Transfermarkt değerlemesi olarak alınmış; ekonomik geçerlilik tabanı olarak $V_i \ge €50.000$ uygulanmıştır. 1 Ocak 2026 sonrası güncel Transfermarkt değerlemeleri (`future_market_value_eur`, $N_{\text{izlenen}} = 1.633$, %88,37) eğitimden tamamen yalıtılarak yalnızca ileriye dönük Moneyball doğrulamasında kullanılmıştır. Ayrıca 2021–22, 2022–23 ve 2023–24 sezonlarından yalnızca zaman damgalı Transfermarkt verileriyle **5.825 oyuncu-sezonluk** (5.406'sı $t+1$'de izlenen, %92,81) katı nedensel zamansal panel oluşturulmuştur.

Örneklem seçim akışı: 6 hedef ligde 2024–25 sezonunda $\ge 900$ dakika süre alan `1.884` oyuncudan $t_0$ öncesi geçerli piyasa değeri bulunmayan `36` kayıt çıkarılarak birincil kohort **`N = 1.848`** tekil futbolcu (`IT1: 339, ES1: 338, GB1: 318, TR1: 300, FR1: 279, L1: 274`; mevki dağılımı: `DEF: 686, MID: 552, FWD: 468, GK: 142`; `114` Türk yerli, `246` U23) elde edilmiştir. Duyarlılık kohortu ($\ge 500$ dk) ise **`N = 2.229`** oyuncudan (`TR1: 359, GK: 167`) oluşmaktadır.

Kaynaklar arası oyuncu eşleştirmesi, Türkçe ve Avrupa aksanlı karakterlerin (`ş, ğ, ı, İ, ö, ü, ç, ø, ł, ß`) NFKD normalizasyonu, lisanssız EA FC 25 İtalya/Fransa kulüp takma ad sözlüğü (`Lombardia FC, Milano FC, Bergamo Calcio, Latium`), transfer geçmişi kulüp kümesi (`sezon_kulübü ∪ güncel_kulüp ∪ transferler`) ve **RapidFuzz `token_sort_ratio ≥ 90`** birincil eşiği + çoklu alan çapraz doğrulama puanıyla ($0{,}55 S_{\text{ad}} + 0{,}25 S_{\text{kulüp}} + 0{,}10 S_{\text{yaş}} + 0{,}10 S_{\text{mevki}}$) global bire-bir eşleşme garantisiyle yürütülmüştür:
- **EA FC 25 Eşleşme Oranı (`900 dk`):** **1.727 / 1.848 (%93,45)** — `GB1 %98,74`, `L1 %97,81`, `IT1 %94,69`, `ES1 %94,67`, `FR1 %94,27`, `TR1 %80,33`; **Kalecilerde %97,89 (139/142)**.
- **FBref Big-5 Eşleşme Oranı (`900 dk`):** **1.517 / 1.548 (%98,00)** — **Kalecilerde %99,14 (115/116)**.
- **Bağımsız 100 Satırlık Katmanlı Denetim (`entity_resolution_audit.csv`, %40'ı bulanık/kış transferi uç vakalar):** Hem CEO hem Futbol Uzmanı tarafından satır satır doğrulanmış olup yanlış pozitif oranı **0 / 100 (%0,00 $\le$ %2,0 eşiği)** olarak tescillenmiştir.

### 3.3 Hedef Değişken Dönüşümü ve Ligler Arası Fiyatlama Yapısı

Ham piyasa değerleri (`€0,05M – €200,0M`; ortalama `€14,29M`, medyan `€6,50M`) aşırı sağa çarpık bir Pareto dağılımı sergilemektedir ($G_1 = +3{,}5227$, aşırı basıklık $G_2 = +18{,}8305$). Müller vd. (2017) izlenerek uygulanan doğal logaritma dönüşümü $Y_i = \ln(V_i)$ çarpıklığı %92,5 oranında azaltarak **$G_1 = -0{,}2628$** ve **$G_2 = -0{,}2896$** değerlerine çekmiştir ($\bar{Y} = 15{,}6587, s_Y = 1{,}3860$). Profil Box–Cox en çok olabilirlik kestirimi **$\hat{\lambda}_{\text{MLE}} = 0{,}0751$** (%95 GA: $[0{,}0455,\, 0{,}1049]$) bularak $\lambda = 0$ (tam doğal logaritma) tercihini ampirik olarak doğrulamıştır. Şekil 1(c), futboldaki iki yapısal piyasa gerçeğini çarpıcı biçimde göstermektedir: Premier League medyan oyuncu değeri (`€24,0M`, 900 dk kohortu) diğer dört büyük Avrupa liginin (`€6,0M–€7,0M`) **3,4–4,0 katına** ulaşarak güçlü bir *"İngiliz Primi (English Tax)"* sergilerken, Trendyol Süper Lig (`€1,3M` medyan) rekabet katsayısına (`0,610`) oranla keskin bir **likidite iskontosuyla** işlem görmektedir.

![Şekil 1. Hedef Değişken Dönüşümü ve 6 Lig Piyasa Değeri Dağılımı](figures/fig01_target_distribution_log_transform.png)
*Şekil 1. 2024–25 birincil kohortunda ($N = 1.848$, $\ge 900$ dk) (a) ham piyasa değeri dağılımı ($G_1 = +3{,}52$), (b) doğal logaritmik dönüşüm ($G_1 = -0{,}26$, Box–Cox $\hat{\lambda} = 0{,}0751$) ve (c) 6 ligdeki piyasa değeri dağılımı (İngiliz Primi vs. Süper Lig likidite iskontosu).*

### 3.4 Sıfır Sızıntı Duvarı, Alan Öznitelikleri ve Kontrollü Kayıp Veri Deneyi

Veri sızıntısını programatik olarak sıfırlamak için `LEAKAGE_BLACKLIST` kalkanı uygulanmıştır: tüm parasal hedef türevleri (`highest_market_value_in_eur`, `future_market_value_eur`, `club_total_market_value`, `transfer_fee`), dışsal SoFIFA hazır indeksleri (`Value_Score`, `Hidden_Gem_Index`, `Rank`) ve yalnızca ILP maliyet katmanında kullanılan **UEFA Lig-Bazlı Tahmini Brüt Yıllık Maaş Proksisi (`annual_wage_eur`, $\log V$ ile $r = 0{,}9815$)** makine öğrenmesi girdilerinden kesinlikle dışlanmıştır. Ayrıca 2026 Transfermarkt dökümündeki devir kesilmesinden etkilenebilecek 6 statik sütunun (`contract_months_remaining`, `international_caps/goals` vb.) duyarlılık ablasyonuyla (`COND-G1-03`) dışlanması sonucu tam nedensel **`StrictCausal_128`** öznitelik matrisi (121 sayısal + 7 kategorik) kilitlenmiştir. Futbol ekonomisi alan bilgisiyle eklenen mevki-zirve yaş farkı (`age_from_pos_peak` — GK: 29, CB: 27,5, Kanat: 24, ST: 25,5), yeniden satış eşiği üstü bayrağı (`is_past_resale_cliff`), UEFA 5-yıllık katsayı + Opta derinliği birleşik lig gücü (`composite_league_strength`: `GB1=1,000; IT1=0,899; ES1=0,887; L1=0,853; FR1=0,779; TR1=0,610`) ve parasal olmayan **kendini-dışlayan kulüp ortalaması (`club_loo_avg_ovr`)** modelleme gücünü belirgin biçimde artırmıştır.

TÜBİTAK Risk-2 B Planı kapsamında, yalnızca %80 eğitim seti ($n_{\text{train}} = 1.478$) içinde 5 rastgele tohum (`42..46`) ve iki gerçekçi maskeleme rejimi — **Tekil Rastgele Eksik (MCAR %10)** ve **Eşleşmeyen Gözlemci Bloğu (Block-MAR %10)** — altında 7 kayıp veri doldurma yöntemi kıyaslanmıştır (Tablo 2).

**Tablo 2.** Yalnızca eğitim seti ($n = 1.478$) içinde yürütülen %10 maskeli kayıp veri doldurma kıyaslaması (5 tohum ortalaması ± SS, standartlaştırılmış ölçek).

| İmputasyon Yöntemi | MCAR %10 RMSE | MCAR $R^2_{\text{imp}}$ | Block-MAR %10 RMSE | Block-MAR $R^2_{\text{imp}}$ | Genel Ort. RMSE | Genel Ort. MAE | Ort. Süre (sn) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`IterativeImputer_BayesianRidge`** *(Seçilen)* | `0,4437 ± 0,0097` | `0,8036` | `0,8288 ± 0,0422` | `0,3193` | **`0,6363`** | **`0,4651`** | `2,13` |
| `KNNImputer (k = 11, distance)` | `0,5680 ± 0,0080` | `0,6785` | **`0,7891 ± 0,0309`** | **`0,3821`** | `0,6785` | `0,4960` | `0,24` |
| `KNNImputer (k = 7, distance)` | `0,5716 ± 0,0084` | `0,6745` | `0,7923 ± 0,0273` | `0,3765` | `0,6819` | `0,4978` | `0,24` |
| `IterativeImputer_ExtraTrees` | **`0,4320 ± 0,0067`** | **`0,8141`** | `0,9397 ± 0,0464` | `0,1245` | `0,6858` | `0,4856` | `21,64` |
| `KNNImputer (k = 5, distance)` | `0,5805 ± 0,0096` | `0,6642` | `0,8081 ± 0,0346` | `0,3514` | `0,6943` | `0,5054` | `0,24` |
| `KNNImputer (k = 3, distance)` | `0,6074 ± 0,0093` | `0,6323` | `0,8491 ± 0,0366` | `0,2825` | `0,7283` | `0,5269` | `0,24` |
| `MedianImputer` *(Referans)* | `1,0387 ± 0,0072` | `-0,0751` | `1,0302 ± 0,0608` | `-0,0511` | `1,0345` | `0,7521` | `0,01` |

Eşleştirilmiş Wilcoxon testleri dikkate değer bir **iki-rejim ayrışması** ortaya koymuştur: tekil eksikliklerde (MCAR) çok değişkenli regresyon tabanlı MICE, gözlemci alt-özellikleri arasındaki eşdoğrusallığı kullanarak `KNNImputer`'ı ezici biçimde geride bırakırken ($p = 1{,}05\times 10^{-55}$), bir oyuncunun tüm EA FC 25 bloğunun eksik olduğu Block-MAR rejiminde `KNNImputer(k=11)` saha içi ve demografik komşuluktan yararlanarak MICE'ı geride bırakmıştır ($p = 4{,}53\times 10^{-12}$). İki rejim ortalamasında en düşük RMSE (`0,6363`) ve MAE (`0,4651`) değerini üreten **`IterativeImputer_BayesianRidge`** doğrusal modellerin katman-içi boru hatlarına seçilerek TÜBİTAK Risk-2 B Planı ampirik olarak işletilmiştir. Ağaç tabanlı GBDT modellerinde ise doğal NaN dallanmasının (`LightGBM CV R² = 0,9096`) katman-içi imputasyonla (`0,9093`) eşdeğer olduğu doğrulanmış ve kaleci (`gk_*`) ile Big-5 FBref yapısal boşluklarında yapay değer üretilmemesi için doğal NaN işleme tercih edilmiştir.

### 3.5 Mevkiye Kalibre Performans İndeksi (`perf_score_0_100`)

TÜBİTAK önerisindeki başlangıç performans metriği `Norm(xG + xA)`, forvetler için anlamlı olmakla birlikte kalecileri sıfıra (`medyan = 0,00`) ve elit stoperleri (`Van Dijk: 8,69`, `Davinson Sánchez: 15,06`) alt dilimlere itmektedir. Bu yapısal çarpıklığı gidermek için yalnızca saha içi ve gözlemci verilerinden türetilen (sıfır parasal sızıntılı) ve 4 ana mevkide (GK, DEF, MID, FWD) kendi pozisyonu içinde winsorize yüzdelik + lig gücü çeviri çarpanı ($\sqrt{S_{\text{lig}}}$) + süre güvenilirliği ile kalibre edilen **`perf_score_0_100`** geliştirilmiştir. Ampirik doğrulamada `perf_score_0_100`'ün $Y_i = \ln(V_i)$ ile korelasyonu **`r = 0,5787`** ($r^2 = 0{,}335$) olarak ölçülerek ham `xG + xA` metriğinin (`r = 0,2877`, $r^2 = 0{,}083$) **4,0 katı açıklanan varyans** üretmiştir; ham `xG + xA` metriği ise doğrudan bilimsel ablasyon kıyaslaması için paralel korunmuştur.

---

## 4. Metodoloji

### 4.1 Sıfır Sızıntılı Modelleme Merdiveni, Optuna HPO ve Topluluk Öğrenmesi

Veri seti `Lig × Lig-İçi Değer Çeyreği` (24 tabaka) anahtarıyla **%80 eğitim ($n = 1.478$) / %20 dokunulmamış holdout test ($n = 370$)** olarak bölünmüştür (iki-örneklem KS denge testi $p = 0{,}9862$). Tüm ölçekleme, imputasyon, kodlama ve smearing kestirimleri kesinlikle eğitim katmanları içinde uydurulmuştur. Dokuz model üç kademede kıyaslanmıştır:
1. **Kademe 1 (Ekonometrik Doğrusal Bazlar):** Kübik yaş B-spline'ları (4 düğüm) ve `yaş × mevki` etkileşimleriyle zenginleştirilmiş **OLS** (`statsmodels` HC3 dirençli standart hatalar & VIF tanıları), **Ridge**, **Lasso** ve **ElasticNet**.
2. **Kademe 2 (Gradyan Artırmalı Karar Ağaçları + Optuna TPE):** **CatBoost** (Prokhorenkova vd., 2018), **XGBoost** (Chen ve Guestrin, 2016) ve **LightGBM** (Ke vd., 2017) modellerinin her biri, 5 katlı tabakalı çapraz doğrulama (5-Fold CV) üzerinde L1/L2 düzenlileştirme dâhil **50'şer Optuna TPE denemesi** (`MedianPruner`) ile optimize edilmiştir (Akiba vd., 2019).
3. **Kademe 3 (Örneklem Dışı Topluluklar):** (i) Üç GBDT modelinin örneklem dışı (OOF) tahminlerini simpleks kısıtı ($\sum w_m = 1, w_m \ge 0$) altında birleştirerek kesin doğrusal TreeSHAP toplamsallığını koruyan **`Stacking_SLSQP_Convex`** ve (ii) 3 GBDT + `ElasticNet` tahminlerini negatif olmayan Ridge meta-öğreniciyle birleştiren hibrit **`Stacking_NNLS_Ridge`**.

Üretim arayüzü ve 0-1 ILP optimizasyonu için havuzdaki tüm $N = 1.848$ (ve $2.229$) oyuncunun hiçbiri kendi eğitim katmanında tahmin edilmeden **10 Katlı Tabakalı Çapraz Uydurma (10-Fold Stratified Cross-Fitting)** ile saf örneklem dışı ($\hat{Y}_i^{\text{OOF}}$) puanlanmıştır. Model performans farkları, 1.000 tekrarlı eşleştirilmiş Bootstrap %95 güven aralıkları, eşleştirilmiş Wilcoxon işaretli sıra testleri ve sonlu örneklem düzeltmeli **Harvey–Leybourne–Newbold (HLN) Diebold–Mariano** testleriyle (Diebold ve Mariano, 1995; Harvey vd., 1997) 36 ikili karşılaştırma üzerinden Holm–Bonferroni düzeltmesiyle sınanmıştır.

### 4.2 Jensen Eşitsizliği, Duan Smearing, Finansal Anomali Skoru ve %90 Conformal Belirsizlik

$Y_i = \ln(V_i)$ ölçeğinde eğitilen bir model için $V_i = \exp(\hat{Y}_i)\exp(e_i)$ olduğundan, Jensen eşitsizliği gereği $\mathbb{E}[V_i \mid X_i] = \exp(\hat{Y}_i)\mathbb{E}[\exp(e_i) \mid X_i] > \exp(\hat{Y}_i)$ olmaktadır. Normallik varsayımı gerektirmeyen Duan (1983) smearing düzeltmesi ve Manning (1998) mevkiye göre değişen varyanslı düzeltmesi holdout testte kıyaslanmıştır:

$$\hat{\phi}_{\text{Duan}} = \frac{1}{n_{\text{tr}}} \sum_{j=1}^{n_{\text{tr}}} \exp\!\left(Y_j - \hat{Y}_j^{\text{OOF}}\right), \qquad \hat{V}_i = \hat{\phi}_{\text{Duan}} \cdot \exp\!\left(\hat{Y}_i^{\text{OOF}}\right)$$

Her oyuncu için ölçekten bağımsız logaritmik fırsat skoru, parasal artı değer (Canva Slayt 15) ve değişen varyansa uyarlanmış standart anomali $z$-skoru tanımlanmıştır:

$$\text{Fark}_i = \hat{Y}_i^{\text{OOF}} - Y_i, \qquad \Delta V_i = \hat{V}_i - V_i, \qquad z_i = \frac{\text{Fark}_i}{\hat{\sigma}_{\text{OOF},\, g(i)}}$$

Burada $\text{Fark}_i > 0$ ($\Delta V_i > 0$) performansına göre **fırsat (*undervalued*)**, $\text{Fark}_i < 0$ ($\Delta V_i < 0$) ise **şişkin değerli (*overvalued*)** oyuncuyu göstermektedir. Her tahminin belirsizliğini dağılım varsayımı yapmadan ölçmek için yerel ölçek tahmincisi $\hat{s}(X_i)$ ile **Yerel Ağırlıklı %90 Conformal Prediction** (Lei vd., 2018; Romano vd., 2019) uygulanmış ve eşdeğişken Euro aralığı $\left[\exp(\hat{Y}_i^{\text{OOF}} - \hat{q}_{0{,}90}\hat{s}_i),\; \exp(\hat{Y}_i^{\text{OOF}} + \hat{q}_{0{,}90}\hat{s}_i)\right]$ üretilmiştir.

### 4.3 Kesin TreeSHAP ve LMDI Euro-SHAP Ayrıştırması

Üretim şampiyonu `Stacking_SLSQP_Convex` ($w_{\text{CB}} f_{\text{CB}} + w_{\text{LGBM}} f_{\text{LGBM}} + w_{\text{XGB}} f_{\text{XGB}}$), Shapley değerlerinin doğrusallık aksiyomu gereği tam örneklem dışı kesin `TreeSHAP` ayrıştırmasına ($\phi_{i,0} + \sum_{j=1}^p \phi_{i,j} = \hat{Y}_i^{\text{OOF}}$) olanak tanımaktadır (Lundberg ve Lee, 2017). Karar vericilere doğrudan Euro cinsinden şeffaf değerleme kanıtı sunabilmek amacıyla Ang'in (2004) **Logaritmik Ortalama Divisia İndeksi (LMDI)** köprüsü uygulanmıştır:

$$\phi_{i,j}^{(\text{EUR})} = \frac{\hat{V}_i - V_{i,0}}{\sum_{k=1}^{p} \phi_{i,k}} \cdot \phi_{i,j}, \qquad V_{i,0} = \hat{\phi}_{\text{Duan}} \exp(\phi_{i,0})$$

Bu formülasyon hem kesin parasal toplamsallığı ($V_{i,0} + \sum_j \phi_{i,j}^{(\text{EUR})} = \hat{V}_i$, gözlenen maksimum hata $2{,}98\times 10^{-8}\text{ €}$) hem de işaret korunumunu ($\text{sgn}(\phi_{i,j}^{(\text{EUR})}) = \text{sgn}(\phi_{i,j})$) matematiksel olarak garanti etmektedir.

### 4.4 Birleşik 6+1 Kısıtlı 0-1 Tamsayılı Doğrusal Programlama ve Hoffman–Kruskal TU Reformülasyonu

Üçüncü aşamada aday havuzundan ($i \in \{1,\dots,n\}$) ikili seçim değişkenleri $x_i \in \{0, 1\}$ ve negatif olmayan gevşek (*slack*) değişkenler $s_k \ge 0$ ile küresel optimum kadro kurulumu modellenmiştir. Sistem hem TÜBİTAK önerisindeki birleşik verimlilik amacını (**Mod B** ve ham `xG+xA` ablasyonlu **Mod B0**) hem Canva Slayt 15'teki saf finansal anomali amacını (**Mod A**) tek çatı altında birleştirmektedir:

$$\max_{x,\, y,\, s} \; Z = \sum_{i=1}^{n} \Pi_i x_i - \sum_{k \in \mathcal{S}} P_k s_k$$

Burada $\Pi_i = \Delta V_i$ (Mod A) veya $\Pi_i = w_1 \text{Norm}(\text{Perf}_i) + w_2 \text{Norm}(\text{Fark}_i)$ (Mod B/B0; $w_1 + w_2 = 1$) olarak tanımlanır. Model 6 temel kurumsal ve sportif kısıta tabidir:

1. **Esnek Bütçe Kısıtı:** $\sum_{i=1}^{n} C_i x_i \le B_{\max} + s_{\text{bütçe}}$, burada maliyet modu $C_i = V_i$ (yalnızca bonservis/piyasa değeri) veya $C_i = V_i + \hat{W}_i$ (bonservis + UEFA lig-bazlı tahmini yıllık maaş proksisi) olarak seçilebilir.
2. **Katı Kadro Boyutu Kısıtı:** $\sum_{i=1}^{n} x_i = K$ ($K \in \{11, 25\}$ veya modüler $K \in \{3, 5\}$ transfer paketi).
3. **Katı Diziliş & Alt-Mevki Rol Akışı (Hoffman–Kruskal TU Reformülasyonu):** Çok-mevkili oyuncuların taktik slotlara (ör. `4-2-3-1`: `GK, LB, 2×CB, RB, 2×DM, LW, AM, RW, ST`) gerçekçi biçimde atanması için özdeş slotlar simetri kıran rol kovalarında $b \in \mathcal{B}$ (kapasite $d_b$) toplanmıştır. Her uyumlu $(i, b)$ çifti için **sürekli** akış değişkeni $y_{i,b} \in [0, 1]$ tanımlanarak $\sum_{b \in \mathcal{B}(i)} y_{i,b} = x_i$ ve $\sum_{i : b \in \mathcal{B}(i)} y_{i,b} = d_b$ kısıtları yazılmıştır. $x_i \in \{0, 1\}$ sabitlendiğinde kısıt matrisi iki-parçalı bir eşleştirme grafiği (*bipartite matching*) oluşturduğundan **Hoffman ve Kruskal (1956)** teoremi gereği **Tam Tekmodülerdir (TU)**; bu sayede ikili değişken sayısı ~%60 azalırken tam tamsayı optimalitesi kayıpsız korunmaktadır.
4. **Doğrusallaştırılmış Esnek Yaş Ortalaması Kısıtı:** $\sum_{i=1}^{n} (A_i - \bar{A}_{\max}) x_i \le s_{\text{yaş}}$.
5. **Esnek Performans Tabanı Kısıtı:** $\sum_{i=1}^{n} \text{Skor}_i x_i \ge K \cdot \bar{Q}_{\min} - s_{\text{perf}}$.
6. **TFF Yabancı Kontenjanı ve `12+2` (U23) Doğrusal Kısıtı:** Yabancı göstergesi $F_i \in \{0, 1\}$ ve 23 yaş altı göstergesi $U_i = \mathbb{I}(A_i \le 23)$ olmak üzere ek hiçbir ikili değişken gerekmeden iki doğrusal kısıtla ifade edilir:

$$\sum_{i=1}^{n} F_i x_i \le K_{\text{yab}} + s_{\text{yab}}, \qquad \sum_{i=1}^{n} F_i (1 - U_i) x_i \le K_{\text{yab},23+} + s_{\text{yab},23+}$$

Örneğin TFF 2025–26 `12+2` kuralında 25 kişilik kadro için $K_{\text{yab}} = 14$ ve $K_{\text{yab},23+} = 12$ atanarak 13. ve 14. yabancıların mutlaka U23 olması sağlanır. **İki Aşamalı Elastik Çözüm Mimarisi (TÜBİTAK Risk-4 B Planı):** 1. aşamada tüm $s_k \equiv 0$ ile kesin çözüm aranır; yalnızca kullanıcının kısıtları çakıştığında (infeasible) 2. aşama otomatik ölçekli cezalarla ($P_k$) devreye girerek programın çökmesini engeller ve hangi kısıtın ne kadar aşıldığını Türkçe tanıyla raporlar. Tüm formülasyon hem **PuLP (COIN-OR CBC)** (Mitchell vd., 2011) hem **Google OR-Tools (CBC/SCIP/HiGHS)** motorlarında bağımsız kodlanarak $|Z_{\text{PuLP}} - Z_{\text{OR-Tools}}| \le 10^{-5}$ eşdeğerlik kilidine bağlanmıştır.

---

## 5. Deneysel Bulgular

### 5.1 Değerleme Modeli Kıyaslaması, İstatistiksel Anlamlılık ve 4-Katmanlı Ablasyon

Tüm 9 modelin sıfır sızıntılı `StrictCausal_128` öznitelik seti üzerinde 5 katlı CV ve dokunulmamış %20 holdout test ($n = 370$) sonuçları Tablo 3'te ve Şekil 2'de sunulmuştur.

**Tablo 3.** Dokuz değerleme modelinin %20 holdout test ($n = 370$) ve 5-Katlı CV performansı (1.000 tekrarlı Bootstrap %95 GA ve Duan smearing düzeltmeli Euro metrikleri).

| Model | CV $R^2$ | Test $R^2$ [%95 GA] | Test Log-RMSE [%95 GA] | Test MAE | Spearman $\rho$ | Euro $R^2$ | Euro RMSE (€M) | Euro MAE (€M) | MdAPE (%) | MCR | $\|\Delta R^2\|$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `OLS` *(Kübik Yaş Spline)* | `0,8900` | `0,8887` `[0,8640; 0,9097]` | `0,4682` `[0,4269; 0,5105]` | `0,3628` | `0,9484` | `0,7193` | `11,52` | `5,16` | `32,00` | `1,099` | `0,0013` |
| `Ridge` | `0,8971` | `0,8896` `[0,8647; 0,9097]` | `0,4664` `[0,4256; 0,5076]` | `0,3633` | `0,9484` | `0,7052` | `11,80` | `4,92` | `32,78` | `1,085` | `0,0074` |
| `Lasso` | `0,8982` | `0,8905` `[0,8653; 0,9105]` | `0,4645` `[0,4236; 0,5089]` | `0,3611` | `0,9473` | `0,7404` | `11,07` | `4,72` | `32,17` | `1,083` | `0,0077` |
| `ElasticNet` *(En İyi Doğrusal)* | `0,8982` | `0,8906` `[0,8654; 0,9107]` | `0,4643` `[0,4232; 0,5076]` | `0,3607` | `0,9477` | `0,7308` | `11,28` | `4,73` | `32,03` | `1,082` | `0,0076` |
| `XGBoost` *(Optuna 50t)* | `0,9089` | `0,8955` `[0,8721; 0,9141]` | `0,4538` `[0,4127; 0,4965]` | `0,3429` | `0,9456` | `0,8701` | `7,83` | `3,86` | `28,01` | `0,997` | `0,0134` |
| `LightGBM` *(Optuna 50t)* | `0,9096` | `0,8992` `[0,8772; 0,9169]` | `0,4457` `[0,4056; 0,4866]` | `0,3350` | `0,9493` | `0,8542` | `8,30` | `3,86` | `25,17` | `0,975` | `0,0105` |
| `CatBoost` *(Optuna 50t)* | `0,9116` | `0,9002` `[0,8774; 0,9194]` | `0,4434` `[0,4023; 0,4858]` | `0,3310` | `0,9486` | `0,8714` | `7,79` | `3,86` | `25,60` | `0,995` | `0,0114` |
| **`Stacking_SLSQP_Convex` ★** | **`0,9140`** | **`0,9015`** `[0,8793; 0,9201]` | **`0,4407`** `[0,4000; 0,4829]` | **`0,3299`** | `0,9493` | `0,8711` | `7,80` | **`3,75`** | `25,77` | **`0,984`** | **`0,0126`** |
| **`Stacking_NNLS_Ridge`** | **`0,9170`** | **`0,9058`** `[0,8842; 0,9243]` | **`0,4308`** `[0,3903; 0,4716]` | **`0,3211`** | **`0,9517`** | **`0,8828`** | **`7,44`** | `3,79` | **`25,14`** | `1,029` | `0,0112` |

Bulgular dört çarpıcı istatistiksel sonuç üretmektedir:
1. **Ağaç Tabanlı Toplulukların Üstünlüğü:** Tekil modeller arasında **CatBoost** (50 TPE deneme: `31 tamamlanan / 19 budanan`; `depth=4, lr=0,0456, l2=5,79`) `Test R² = 0,9002` ile liderdir. `0,5242 CatBoost + 0,3132 LightGBM + 0,1626 XGBoost` ağırlıklı **`Stacking_SLSQP_Convex`** modeli `Test R² = 0,9015` ve en düşük Euro MAE (`€3,75M`) değerine ulaşarak hem TÜBİTAK $R^2 \ge 0{,}80$ hedefini `+10,15` puan aşmış hem de aşırı öğrenme farkını $|\Delta R^2| = 0{,}0126 \le 0{,}04$ düzeyinde tutmuştur. Hibrit `Stacking_NNLS_Ridge` (`Test R² = 0,9058`, `Euro R² = 0,8828`) en yüksek genel doğruluğu vermekte; ancak tam doğrusal TreeSHAP toplamsallığı nedeniyle üretim ve optimizasyon motorunda `Stacking_SLSQP_Convex` şampiyon seçilmiştir.
2. **İstatistiksel Anlamlılık ve Euro Ölçeğinde Sıçrama:** Log ölçeğinde `Stacking_SLSQP_Convex`, en iyi doğrusal model `ElasticNet`'i ham Wilcoxon ($p = 0{,}0034$) ve DM-HLN MAE ($p = 0{,}0040$; 36-çift muhafazakâr Holm düzeltmesiyle $p_{\text{Holm}} = 0{,}0975 / 0{,}1122$) testlerinde geride bırakırken, `Stacking_NNLS_Ridge` tüm 36-çift Holm düzeltmesi sonrasında dahi her doğrusal modeli kesin biçimde aşmaktadır (`ElasticNet` vs. `NNLS`: Wilcoxon $p_{\text{Holm}} = 0{,}00037$, DM-MAE $p_{\text{Holm}} = 0{,}00014$, DM-MSE $p_{\text{Holm}} = 0{,}0334$). Daha da önemlisi, üst kuyruktaki doğrusal olmayan `yaş × yetenek × kulüp kalitesi` çarpımsal etkileşimleri nedeniyle GBDT/Stacking modelleri **Euro ölçeğinde RMSE'yi %30,8–%34,0 oranında düşürmüş** (`€11,28M → €7,80M / €7,44M`) ve Euro $R^2$'sini `+14,0` ila `+15,2` puan (`0,7308 → 0,8711 / 0,8828`) yükseltmiştir!
3. **4-Katmanlı Veri Modalitesi Ablasyonu (Şekil 2b):** Big-5 kohortunda yalnızca demografi+lig+kulüp bağlamı (`Modality A`, 25 öznitelik) `Test R² = 0,7248` verirken; Transfermarkt maç performansının eklenmesi (`A+B`, 55 öznitelik) en büyük sıçramayı (`+0,1351 R²` $\rightarrow$ `0,8599`) yaratmış; EA FC 25 gözlemci/kaleci katmanı (`A+B+C`, 102 öznitelik) `0,8733`'e çıkarmış (6 ligde MdAPE'yi `%33,9 → %25,8` düşürerek `-8,1` puan kazanç); FBref ileri metriklerinin (`A+B+C+D`, 128 öznitelik) eklenmesi ise Big-5 test $R^2$'sini **`0,8777`** (`RMSE: 0,4363 → 0,4287`) düzeyine taşımıştır.
4. **2026 Statik Sütun Duyarlılığı (`COND-G1-03`):** 2026 dökümü devir riski taşıyan 6 sözleşme/milli maç sütununun eklenmesi toplam test $R^2$'sini yalnızca `+0,0035` oynatırken Süper Lig $R^2$'sini (`0,8646 → 0,8554`) ve medyan yüzde hatayı (`%24,92 → %26,65`) bozmuştur; bu nedenle `StrictCausal_128` kümesinin seçimi hem nedensel saflık hem Süper Lig genellemesi açısından üstündür.

![Şekil 2. Sıfır Sızıntılı Model Kıyaslaması, Optuna HPO ve Veri Katmanı Ablasyonu](figures/fig02_model_benchmark_comparison.png)
*Şekil 2. (a) Dokuz modelin %20 holdout test setindeki $R^2$ değerleri (%95 Bootstrap GA, $B = 1.000$) ve TÜBİTAK $R^2 = 0{,}80$ hedef eşiği; (b) 6 lig ve Big-5 kohortlarında dört aşamalı veri katmanı ($A \rightarrow D$) ablasyon eğrileri.*

### 5.2 Duan Smearing, Kalibrasyon Tanıları, Süper Lig Eşitliği ve %90 Conformal Kapsamı

Holdout test setinde ($n = 370$) 4 geri dönüşüm tahmincisi kıyaslanmıştır (Tablo 4). Naif $\exp(\hat{Y}_i)$ tahmini Jensen eşitsizliği nedeniyle ortalama `-€1,322M` (`MCR = 0,9085`, `-9,15%` sistematik düşük fiyatlama) yanlılığı üretirken, **Global Duan Smearing ($\hat{\phi} = 1{,}0830$)** bu yanlılığın **%82,4'ünü** ortadan kaldırarak ortalama hatayı `-€0,232M` (`MCR = 0,9839`) ve Euro RMSE'yi `€8,263M → €7,801M` düzeyine çekmiştir.

**Tablo 4.** Log-ölçekten Euro ölçeğine geri dönüşüm (retransformation) yanlılık kıyaslaması ve kalibrasyon tanıları ($n_{\text{test}} = 370$).

| Geri Dönüşüm Tahmincisi | Smearing Çarpanı ($\hat{\phi}$) | Euro RMSE (€M) | Euro MAE (€M) | Euro $R^2$ | Ort. Yanlılık (€M) | Kalibrasyon Oranı (MCR) | $\|\text{MCR} - 1\|$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Naive_exp` ($\exp(\hat{Y}_i)$) | `1,0000` | `8,263` | `3,711` | `0,8554` | `-€1,322M` | `0,9085` (**-%9,2**) | `0,0915` |
| `Normal_Parametric` | `1,0855` | `7,794` | `3,757` | `0,8714` | `-€0,200M` | `0,9861` | `0,0139` |
| **`Global_Duan_Smearing`** *(Seçilen)* | **`1,0830`** | **`7,801`** | **`3,753`** | **`0,8711`** | **`-€0,232M`** | **`0,9839`** | **`0,0161`** |
| `Heteroscedastic_Pos_Duan` (Manning, 1998) | `DEF 1,064 / GK 1,085 / FWD 1,095 / MID 1,096` | `7,758` | `3,754` | `0,8726` | `-€0,186M` | `0,9871` | `0,0129` |

Artık tanılarında Breusch–Pagan ($\text{LM} = 29{,}87, p = 0{,}00090$) ve White ($\text{LM} = 16{,}97, p = 0{,}00196$) testleri değer dilimleri boyunca değişen varyansı saptayarak **Yerel Ağırlıklı Conformal Prediction** tercihini istatistiksel olarak gerekçelendirmiştir. Üretim aşamasındaki **10 Katlı OOF Çapraz Uydurma** `900 dk` kohortunda ($N = 1.848$) **`OOF-10 R² = 0,9188`**, **%89,99 Conformal kapsamı** (nominal %90 hedefiyle neredeyse birebir) ve holdout test tahminleriyle **$\rho_S = 0{,}99633$** sıralama tutarlılığı sağlamıştır (`500 dk`, $N = 2.229$: `OOF-10 R² = 0,9110`, Conformal **`%90,09`**). Küçük holdout kesitinde ($n = 370$) sonlu örneklem Conformal kapsamı `%86,49` (homoskedastik `%85,68`; binom %95 örnekleme bandı $[\%86{,}5;\, \%93{,}0]$ alt sınırında), `TR1` holdout alt diliminde ($n = 61$) ise FC25-eşleşmeyen 59 oyuncunun daha geniş artık dağılımı nedeniyle `%77,0` olarak şeffaf biçimde raporlanmıştır.

Kritik **Süper Lig Kalibrasyon Eşitliği (`COND-G1-02`)** tam olarak sağlanmıştır (Şekil 3b): `TR1` holdout ortalama artığı **`-0,0242`** ($|\bar{e}| \le 0{,}08$), Euro $\text{MCR} = \mathbf{0{,}9223}$ ($\in [0{,}90;\, 1{,}10]$) ve `TR1 R² = 0,8661` (Serie A `0,7499` ve La Liga `0,8317`'nin üzerinde!). Dahası, Süper Lig'de FC25 eşleşen ($n = 241$, $\bar{e} = -0{,}0124$) ile eşleşmeyen ($n = 59$, $\bar{e} = -0{,}0697$) oyuncuların artıkları arasında anlamlı bir yanlılık bulunmamıştır (iki yönlü Mann–Whitney $p = 0{,}5646$).

![Şekil 3. Model Kalibrasyonu, %90 Conformal Belirsizlik Bantları ve Duan Yanlılık Düzeltmesi Tanıları](figures/fig03_actual_vs_predicted_and_residuals.png)
*Şekil 3. (a) Gerçekleşen vs. 10-Katlı OOF tahmin edilen $\ln(V_i)$ ve %90 Yerel Ağırlıklı Conformal bandı; (b) 6 ligdeki holdout ortalama artıkları ve Süper Lig (`TR1`) kalibrasyon eşitliği; (c) değer onluk dilimlerine göre artık kalibrasyonu ve Duan smearing etkisi.*

### 5.3 Zaman Dışı (Out-of-Time) Ampirik Moneyball Geriye Dönük Doğrulaması

Modelin ürettiği finansal anomali skorunun yalnızca statik bir model hatası değil, gerçek piyasa fiyatlamasına yön veren ekonomik bir sinyal olduğunu kanıtlamak için iki bağımsız zaman dışı panelde 12 aylık gelecek piyasa değeri getirisi $R_{i, t\to t+1} = \ln(V_{i, t+1} / V_{i, t})$ sınanmıştır (Tablo 5 ve Şekil 4).

**Tablo 5.** İki bağımsız zaman dışı panelde (2021–2023 Nedensel Panel ve 2024–25$\rightarrow$2026 İleriye Dönük Kohort) Moneyball anomali sinyalinin gerçekleşen 12 aylık piyasa değeri yakınsama testi.

| Doğrulama Kohortu | İzlenen $N$ | Dilim Spearman $\rho$ ($p$) | Fırsat Ort. Getiri (`Fark>+0,2`) | Şişkin Ort. Getiri (`Fark<-0,2`) | Q5−Q1 Getiri Farkı | UV vs. OV MW $p$ | Cliff's $\delta$ [%95 GA] | Hedges' $g$ | Hata Düzeltme $\hat{\beta}_{\text{Fark}}$ (HC3 SE, $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nedensel 2021–23 (Toplam)** | **5.406** | **`1,0000`** (`6,65e-64`) | `+1,85%` | `-13,33%` | **`+17,57 pp`** | **`2,37e-11`** | **`+0,1336`** `[+0,094; +0,172]` | `+0,2488` | **`0,1510`** (`0,0164`, **`2,82e-20`**) |
| — Sezon 2021–22 $\rightarrow$ 2023 | 1.908 | `0,9394` (`5,48e-5`) | `+1,93%` | `-15,11%` | `+17,64 pp` | `5,42e-8` | `+0,1825` | `+0,3135` | `0,1869` (`0,0266`, `2,07e-12`) |
| — Sezon 2022–23 $\rightarrow$ 2024 | 1.773 | `0,7455` (`0,0133`) | `+0,87%` | `-11,61%` | `+13,19 pp` | `0,0364` | `+0,0728` | `+0,1631` | `0,1007` (`0,0304`, `9,13e-4`) |
| — Sezon 2023–24 $\rightarrow$ 2025 | 1.725 | `0,7818` (`0,0076`) | `+2,86%` | `-13,12%` | `+21,58 pp` | `5,67e-5` | `+0,1440` | `+0,2688` | `0,1612` (`0,0284`, `1,31e-8`) |
| **Kayan OOT (Eğit $t-1 \to t$)** | **3.498** | **`0,8545`** (`1,64e-3`) | `+0,52%` | `-12,73%` | **`+17,82 pp`** | **`1,66e-4`** | **`+0,0915`** `[+0,041; +0,142]` | `+0,2052` | **`0,1092`** (`0,0180`, **`1,33e-9`**) |
| **İleriye Dönük 2024–25$\to$26** | **1.633** | **`0,8061`** (`4,86e-3`) | **`+14,54%`** | **`-9,67%`** | **`+25,05 pp`** | **`6,45e-6`** | **`+0,1751`** `[+0,095; +0,252]` | **`+0,3204`** | **`0,1448`** (`0,0347`, **`3,06e-5`**) |

Sonuçlar futbol ekonomisi açısından olağanüstü bir ampirik kanıt sunmaktadır: **2021–2023 nedensel panelinde ($N = 5.406$)** on anomali diliminin tamamı gelecek 12 aylık değer artışını **kusursuz monotonlukla ($\rho = 1{,}0000, p = 6{,}65\times 10^{-64}$)** sıralamış; **2024–25$\rightarrow$2026 ileriye dönük kohortunda ($N = 1.633$)** ise en fırsatlı beşte birlik dilim (`Q5`), en şişkin dilime (`Q1`) kıyasla **+25,05 yüzde puan** (değer-ağırlıklı `+22,82` yüzde puan; Big-5 `+24,65` pp, Süper Lig `+14,79` pp) daha yüksek yıllık getiri üretmiştir. Mekanik ortalamaya dönüş (*mean reversion*) etkisini dışlamak üzere yaş, $\text{yaş}^2$, başlangıç $\ln(V_{i,t})$, mevki, lig ve sezon sabit etkilerini eşzamanlı kontrol eden HC3 hata düzeltme regresyonu ($R_{i,t\to t+1} = \alpha + \beta \cdot \text{Fark}_{i,t} + \gamma^\top Z_{i,t} + \varepsilon_{i,t}$), her iki bağımsız panelde de dikkate değer biçimde tutarlı bir **yıllık piyasa yakınsama katsayısı** vermiştir: **$\hat{\beta}_{\text{Fark}} = 0{,}1510$ ($p = 2{,}82\times 10^{-20}$)** ve **$\hat{\beta}_{\text{Fark}} = 0{,}1448$ ($p = 3{,}06\times 10^{-5}$)**. Buna göre Avrupa ve Türkiye transfer piyasası, temel değerleme farkının her yıl yaklaşık **%15'ini** gerçek fiyatlamalara yansıtarak kapatmaktadır.

![Şekil 4. Ampirik Moneyball Geriye Dönük Doğrulaması (Out-of-Time Yakınsama Testi)](figures/fig04_temporal_moneyball_backtest.png)
*Şekil 4. (a) 2021–2023 nedensel paneli ($\rho = 1{,}000$) ve 2024–25$\rightarrow$2026 ileriye dönük kohortunda ($\rho = 0{,}806$) anomali onluk dilimlerine göre gerçekleşen 12 aylık log değer getirisi; (b) 2024–25 şampiyon sinyali sınıflarının 2026 getiri dağılımları ve yakınsama istatistikleri.*

### 5.4 Açıklanabilir Yapay Zeka (TreeSHAP & LMDI): 4 Ana Mevkide Değerleme Dinamikleri

10-Katlı OOF TreeSHAP ayrıştırması `900 dk` kohortunda maksimum $1{,}14\times 10^{-5}$ log hatası ve LMDI köprüsüyle **`€0,0000`** ($2{,}98\times 10^{-8}\text{ €}$) Euro toplamsallık hatasıyla doğrulanmıştır. Altı ekonomik sütunun 4 ana mevki üzerindeki göreli ağırlıkları Tablo 6 ve Şekil 5'te gösterilmiştir.

**Tablo 6.** Altı ekonomik sütunun küresel ve 4 ana mevki bazında ortalama mutlak SHAP (`Mean |SHAP|`) payları ve Kruskal–Wallis mevki farklılaşma testleri ($N = 1.848$).

| Ekonomik Değerleme Sütunu | Küresel Pay (%) | Ort. `\|SHAP\|` (€M) | Kaleci (`GK`, %) | Defans (`DEF`, %) | Orta Saha (`MID`, %) | Forvet (`FWD`, %) | Kruskal–Wallis $H$ ($p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Yaş & Demografi** | **31,04%** | `€4,62M` | `31,45%` | `33,04%` | `31,24%` | `27,90%` | `9,69` (`0,0214`) |
| **Lig & Rekabet Seviyesi** | **29,02%** | `€5,01M` | `26,13%` | `29,22%` | `30,53%` | `28,05%` | `1,54` (`0,673`) |
| **Gözlemci Yetenek (FC25)** | **14,52%** | `€2,61M` | `13,58%` | `14,90%` | `14,97%` | `13,81%` | `0,75` (`0,861`) |
| **Oynama Süresi & Süreklilik** | **11,88%** | `€2,03M` | `12,49%` | `11,85%` | `11,91%` | `11,69%` | `23,69` (`2,91e-5`) |
| **Saha İçi Hücum/Üretim** | **10,64%** | `€2,03M` | `13,29%`\* | `8,34%` | `8,16%` | **`15,69%`** | **`341,01`** (**`1,32e-73`**) |
| **Oyun Kurulumu & Savunma** | **2,90%** | `€0,44M` | `3,05%` | `2,66%` | `3,19%` | `2,85%` | **`29,44`** (**`1,81e-6`**) |

*\** **Kritik XAI Bulgusu — İşaretli vs. Mutlak Kaleci SHAP Ayrımı:** Havuzlanmış 4-mevkili ağaç topluluğunda kalecilerin hücum sütununda `%13,29` mutlak pay alması, kalecilerin gol atarak fiyatlandığı anlamına gelmez; aksine **işaretli SHAP** incelendiğinde 142 kalecinin **%100,0'ında bu katkı negatiftir** (`ort. işaretli = -0,2776`, `goals = -0,0452`). Bu değer, futbol ekonomisinde kalecilerin forvetlere kıyasla maruz kaldığı yapısal **~%55 mevki taban iskontosunu** (ort. değer `€8,41M` vs. `€18,67M`) nicel olarak ölçerken; forvetlerde aynı sütun **%85,3 pozitif (`ort. işaretli = +0,2639`)** ile gerçek gol/hücum primini temsil etmektedir (Kruskal–Wallis $H = 341{,}01, p = 1{,}32\times 10^{-73}$).

Bu tablo, futbol ekonomisindeki **Moneyball arbitrajının temel kaynağını** tek cümlede özetlemektedir: küresel transfer piyasası fiyatlamasının **%85,2'si** (`31,04 + 29,02 + 14,52 + 10,64 = %85,22`) yaş ve demografi (`%31,04`), kulüp/lig prestiji (`%29,02`), gözlemci genel yeteneği (`%14,52`) ve manşet hücum üretimi (`%10,64`) tarafından belirlenirken, **oyun kurulumu ve savunma aksiyonları (`PrgP, PrgC, KP, Tkl+Int`) fiyatlamada yalnızca %2,90 (`€0,44M`) ağırlığa** sahiptir! Dolayısıyla yüksek savunma/progresyon katkısı üreten ancak düşük medya görünürlüğüne sahip oyuncular sistematik olarak ucuz kalmaktadır. Ayrıca Faz 0'da futbol alan bilgisiyle tasarlanan `age_from_pos_peak` (#4), `is_past_resale_cliff` (#5) ve `composite_league_strength` (#7), 128 öznitelik içinde ilk 7 değerleme belirleyicisi arasına yerleşmiştir.

![Şekil 5. Açıklanabilir Yapay Zeka (OOF TreeSHAP): Küresel ve 4-Mevkili Değerleme Ayrıştırması](figures/fig05_shap_global_and_by_position.png)
*Şekil 5. (a) 10-Katlı OOF TreeSHAP küresel en önemli 15 değerleme belirleyicisi; (b) 4 ana mevkiye (GK, DEF, MID, FWD) göre altı ekonomik sütunun göreli ağırlık matrisi.*

### 5.5 0-1 ILP İkili Çözücü Eşdeğerliği, Pareto Sınırı, TFF Gölge Maliyeti ve Ablasyonlar

Canlı 1.848 oyunculuk 10-Katlı OOF havuzu üzerinde gerçekleştirilen tüm Aşama 3 yöneylem deneyleri (Tablo 7 ve Tablo 8; Şekil 7 ve Şekil 8) beş ana bulgu ortaya koymuştur:

1. **Dört Bağımsız Çözücüde Sıfır Sapmalı Küresel Optimum:** PuLP 4.3.1 (COIN-OR CBC) ve Google OR-Tools (CBC) arasında 12 standart senaryonun tamamında (`4-2-3-1, 4-3-3, 3-5-2, 4-4-2, 3-4-3, 25-kişilik TFF 12+2, 3'lü/5'li transfer paketi, Mod A/B/B0`) **`|Z_PuLP − Z_OR-Tools| = 0,0`**, **`Jaccard = 1,00`** ve **`66,7–1.277,5 ms`** çözüm hızı elde edilmiştir. Referans `4-3-3 (€80M)` probleminde dört bağımsız MIP motorunun tamamı — PuLP CBC (`1.164 ms`), OR-Tools CBC (`1.027 ms`), OR-Tools SCIP (`1.479 ms`) ve OR-Tools HiGHS (`2.272 ms`) — on ondalık basamakta özdeş **`Z* = 8,2697391336`** değerine yakınsamıştır.
2. **Açgözlü (Greedy) Sezgisel Tuzaklarına Karşı Kesin ILP Üstünlüğü (Tablo 7, Şekil 7a):** `€15M–€250M` arasındaki 10 bütçe noktasının tamamında 0-1 ILP içbükey ve monoton bir Pareto sınırı çizerek (`Z*: 7,0864 → 8,6180`, `∑ΔV: +€13,05M → +€162,72M`) iki klasik açgözlü yaklaşımı kesin biçimde domine etmiştir: (i) *Değer/Euro yoğunluğu* açgözlü stratejisi düşük maliyetli zayıf oyuncu tuzağına (`avg_perf = 26,75 < 55,0`, kısıt ihlali) düşerken ILP **+%11,92 ila +%36,11** kazanç sağlamıştır; (ii) Canva Slayt 14'teki *en yüksek puan önce* stratejisi ise `€15M–€75M` dar bütçelerinde bütçeyi 2–7 oyuncuda tüketerek kadroyu dahi tamamlayamamış (**ILP üstünlüğü +%70,4 ila +%410,3**), `€100M–€250M` geniş bütçelerde 11 oyuncuyu tamamladığında dahi ILP **+%3,48 ila +%4,47** daha yüksek amaç değeri üretmiştir.

**Tablo 7.** `€15M–€250M` Bütçe Pareto etkin sınırı (`4-2-3-1`, TFF `12+2`, $w_1 = w_2 = 0{,}50$) ve iki açgözlü sezgisel stratejiyle kıyaslama.

| Bütçe ($B_{\max}$) | ILP $Z^*$ | Maliyet (€M) | Net Fırsat $\sum \Delta V$ | Ort. Perf | Çözüm (ms) | Açgözlü-1 (Değer/€) $Z$ | ILP Kazancı (%) | Açgözlü-2 (Slayt 14) $Z$ (Oyuncu) | ILP Kazancı (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| €15M | `7,0864` | `€14,74M` | `+€13,05M` | `55,0` | `767` | `6,3316` *(İhlal)* | **+11,92%** | `1,5336` *(2/11)* | **+362,08%** |
| €25M | `7,8627` | `€21,79M` | `+€26,41M` | `55,1` | `615` | `6,3316` *(İhlal)* | **+24,18%** | `3,9606` *(6/11)* | **+98,52%** |
| €35M | `7,9539` | `€34,24M` | `+€38,14M` | `55,6` | `548` | `6,3316` *(İhlal)* | **+25,62%** | `1,5588` *(2/11)* | **+410,27%** |
| €50M | `8,0512` | `€47,50M` | `+€52,59M` | `56,8` | `1.041` | `6,3316` *(İhlal)* | **+27,16%** | `4,7253` *(7/11)* | **+70,39%** |
| €75M | `8,1868` | `€75,00M` | `+€70,46M` | `58,4` | `628` | `6,3316` *(İhlal)* | **+29,30%** | `4,7747` *(7/11)* | **+71,46%** |
| €100M | `8,2694` | `€99,82M` | `+€88,65M` | `65,2` | `914` | `6,3316` *(İhlal)* | **+30,60%** | `7,9157` *(11/11)* | **+4,47%** |
| €150M | `8,4273` | `€139,04M` | `+€114,59M` | `69,1` | `463` | `6,3316` *(İhlal)* | **+33,10%** | `6,6393` *(9/11)* | **+26,93%** |
| €250M | `8,6180` | `€230,68M` | `+€162,72M` | `77,6` | `175` | `6,3316` *(İhlal)* | **+36,11%** | `8,3286` *(11/11)* | **+3,48%** |

3. **Amaç Ağırlığı ($w_1, w_2$) Ödünleşimi (Şekil 7b):** `€80M` bütçede $w_1 \in [0, 1]$ taraması, dengeli $w_1 = w_2 = 0{,}50$ seçiminde tepe finansal arbitrajın **%91'inin (`+€66,50M / +€72,97M`)** korunduğunu ve sportif kalitenin `55,0 → 63,9` (+8,9 puan) yükseldiğini; saf performans odaklanmasının ($w_1 = 1{,}0$) ise net fırsat fazlasını %74,6 (`+€18,54M`) erittiğini göstermiştir.

![Şekil 7. Bütçe Pareto Etkin Sınırı (0-1 ILP vs. Açgözlü) ve Amaç Ağırlık Duyarlılığı](figures/fig07_ilp_pareto_and_greedy.png)
*Şekil 7. (A) `€15M–€250M` bütçe aralığında 0-1 ILP küresel optimumunun iki açgözlü stratejiye karşı baskınlığı; (B) `€80M` bütçede performans ağırlığı $w_1$ ile finansal fırsat fazlası ($\sum \Delta V_i$) arasındaki Pareto ödünleşimi.*

4. **TFF Yabancı Kontenjanı Gölge Maliyetleri ve `12+2` (U23) Sıfır Marjinal Maliyet Bulgusu (Tablo 8a, Şekil 8a):** 25 kişilik Süper Lig kadrosunda (`€145M`) 14 yabancı üst sınırı serbest pazara kıyasla **`-5,52%` amaç gölge maliyeti (`-€51,60M` vazgeçilen fırsat fazlası)** yaratırken, **TFF 2025–26 `12+2` U23 alt kotası bu 14 yabancı sınırının üzerine TAM OLARAK `%0,00` (`€0,00M`) ek gölge maliyet** getirmektedir! Çünkü veri odaklı Moneyball optimizasyonu hâlihazırda doğal olarak 3 adet U23 fırsat yabancısı (`Mateus Fernandes 21y`, `Kamory Doumbia 22y`, `Alejandro Francés 22y`; $11 \le 12$) seçmektedir. Buna karşın terk edilen eski `8+3` kuralı ilk 11 gölge maliyetini `-2,16%`'ya çıkarıp ortalama performansı `-5,76` puan (`63,89 → 58,13`) düşürmektedir.
5. **Naif `xG + xA` Ablasyonu ("Omurga Açlığı") ve Elastik Slack Stres Testleri (Tablo 8b, Şekil 8b):** `Mod B0` (ham `xG + xA`) kullanıldığında kaleci performansı **`64,7 → 35,5` (-29,1 puan)**, defans performansı **`64,7 → 37,3` (-27,4 puan)** ve defans bütçe payı **`%38,8 → %11,7`** çökmekte, toplam net fırsat da `-€23,39M` (-%33,8) azalmaktadır. Dört imkânsız stres testinde (`€3M` bütçe, `≤19` yaş, `≥98,5` perf, Big-5'te `0` yabancı) elastik slack mekanizması sıfır çökme, ikili çözücü eşdeğerliği (`≤ 6,82e-13`) ve kesin Türkçe ihlal tanılarıyla (`OPTIMAL_WITH_SLACK`) çalışmıştır.

**Tablo 8.** (A) TFF yabancı politikası karşı-olgusal gölge maliyetleri ve (B) `€80M` bütçede amaç fonksiyonu ablasyonu.

| **(A) TFF Politika Senaryosu (Kapsam)** | Amaç $Z^*$ | Gölge Maliyet | Net Fırsat $\sum \Delta V$ | Ort. Perf | Yabancı (23+ / U23) | Türk Yerli |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Serbest Pazar (`OPEN`, İlk 11, €80M) | `8,2939` | `0,00%` | `+€69,24M` | `63,64` | 11 (8 / 3) | 0 |
| `TFF 2024–25` (`≤10` Yab., İlk 11, €80M) | `8,2726` | `-0,26%` | `+€69,53M` | `63,23` | 10 (8 / 2) | 1 |
| **`TFF 2025–26 12+2`** (`≤9` Yab., İlk 11, €80M) | `8,1969` | **`-1,17%`** | `+€66,50M` | **`63,89`** | 9 (7 / 2) | 2 |
| `TFF Eski 8+3` (`≤8` Yab., İlk 11, €80M) | `8,1152` | `-2,16%` | `+€66,64M` | `58,13` | 8 (5 / 3) | 3 |
| Serbest Pazar (`OPEN`, 25-Kişilik, €145M) | `18,6014` | `0,00%` | `+€150,64M` | `62,00` | 25 (18 / 7) | 0 |
| `TFF 2024–25` (`≤14` Yab., 25-Kişilik, €145M) | `17,5738` | `-5,52%` | `+€99,04M` | `62,16` | 14 (11 / 3) | 11 |
| **`TFF 2025–26 12+2`** (`≤14, 23+ ≤12`, 25-Kişilik) | **`17,5738`** | **`-5,52%` (Ek: %0,00!)** | **`+€99,04M`** | **`62,16`** | **14 (11 / 3)** | **11** |

*Not (TFF Hukuki Çerçevesi): TFF 2024–25 ve 2025–26 talimatlarında yasal sınır 25 kişilik A-Takım listesinde ($\le 14$ yabancı; `12+2` U23 kuralı) bağlayıcı olup maç günü ilk 11'de yasal yabancı tavanı bulunmamaktadır; Tablo 8(A)'nın ilk 11 satırlarındaki $\le 10$ ve $\le 9$ sınırları sürdürülebilir rotasyon için kulüp politika kademelerini, `TFF Eski 8+3` ise 2023–24 sezonundaki yasal ilk 11 zorunluluğunu temsil etmektedir.*

| **(B) Amaç Fonksiyonu Ablasyonu (€80M, `4-2-3-1`)** | Net $\sum \Delta V$ | Genel Perf | `GK` Perf | `DEF` Perf | `MID` Perf | `FWD` Perf | `DEF` Bütçe Payı |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Mod B` (Mevkiye Kalibre `perf_score_0_100`)** | **`+€69,24M`** | **`63,64`** | **`64,67`** | **`64,67`** | **`65,97`** | `59,59` | **`%38,76`** |
| `Mod B0` (Naif `xG + xA` Baz Çizgisi) | `+€45,85M` (-%33,8) | `49,20` | **`35,53` (-29,1)** | **`37,31` (-27,4)** | `53,90` | `64,90` | **`%11,67`** |
| `Mod A` (Slayt 15 Saf $\sum \Delta V_i$) | `+€91,99M` | `62,78` | `92,82` | `52,89` | `67,49` | `61,24` | `%18,11` |

![Şekil 8. TFF Yabancı Kontenjanı Gölge Maliyeti ve Amaç Fonksiyonu Ablasyonu](figures/fig08_tff_policy_and_ablation.png)
*Şekil 8. (A) İlk 11 (`€80M`) ve 25 kişilik kadroda (`€145M`) TFF yabancı kurallarının karşı-olgusal gölge maliyeti ve `12+2` U23 kuralının sıfır marjinal maliyeti; (B) ham `xG+xA` ablasyonunda kaleci ve savunma kalite çöküşü.*

---

## 6. Gerçek Vaka Çalışmaları, Taktik Kadro Analizi ve Karar Destek Sistemi

### 6.1 Canva Slayt 12 Referans Vakaları ve Gerçekleşen 2026 Piyasa Kanıtları

Proje tasarımında öne çıkarılan üç referans vaka ile Süper Lig ve Big-5'te keşfedilen öncü oyuncular, LMDI Euro-SHAP şelaleleri ve 2026 gerçekleşen Transfermarkt piyasa değerleriyle sınanmıştır (Şekil 6):
1. **Jack Grealish (Manchester City, `500 dk` kohortu, 715 dk, 1G+1A, Yaş 29,8):** Modelimiz Grealish'i **art arda iki sezonda** aşırı değerli işaretlemiştir. 2023–24 nedensel panelinde gerçek `€60,0M` değerine karşılık `€34,01M` (`Fark = -0,568`) tahmini sonrasında piyasa değeri `-53,3%` düşüşle `€28,0M`'ye inmiş; 2024–25'te ise OOF adil değeri **`€19,56M`** (%90 Conformal GA: `[€10,50M; €30,50M]`, $\Delta V = -€8,44\text{M}$, `Fark = -0,448`) hesaplanmıştır. **12 ay sonra (Haziran 2026, Everton FC'ye geçişi sonrası) Transfermarkt piyasası Grealish'i tam `€20,00M` (-%28,6) olarak yeniden fiyatlayarak model tahminine yalnızca `€0,44M` (%2,2) sapmayla yakınsamıştır!** LMDI Euro-SHAP, Manchester City ve Premier League prestijinin sağladığı yüksek tabanı (`club_loo_avg_ovr +€4,99M`, `OVR +€4,43M`, `lig gücü +€1,26M`) kanat yaş eşiği yıpranmasının (`age_from_pos_peak -€2,68M`, `is_past_resale_cliff -€1,15M`) ve düşük süre kullanımının (`dakika -€1,13M`, `dakika payı -€1,08M`) nasıl bastırdığını açıkça sergilemektedir.
2. **Cengiz Ünder (Fenerbahçe $\rightarrow$ Beşiktaş):** 2024–25 sezonunda yalnızca `30` Süper Lig dakikası aldığı için 900/500 dk kohortlarından şeffaf biçimde dışlanmıştır (`€7,5M`). 2023–24 nedensel panelinde (`1.029` dk, `9G+3A`) gerçek `€14,0M` değerine karşılık OOF adil değeri **`€9,41M`** (`Fark = -0,397`, şişkin değerli) olarak tespit edilmiş; TFF `8+3` yerli kıtlık priminin kalkması, süreklilik kaybı ve düşük savunma/fizik profili (`FC25 DEF=38, PHY=58`) ile piyasa değeri iki yılda kümülatif **-%71,4** çökerek **`€4,00M`** düzeyine inmiştir.
3. **Youssef En-Nesyri (Fenerbahçe, `900 dk` kohortu, 2.002 dk, 20G+6A + 6 UEL golü, Yaş 28,1 — Bilimsel Dürüstlük Vurgusu):** Başlangıç hipotezindeki şişkin değer beklentisinin aksine, katı nesnel 2024–25 verileri yüksek gol üretimi ve gözlemci puanı (`OVR 83, SHO 82, PHY 80`; `perf = 85,67`) nedeniyle En-Nesyri'yi Süper Lig iskontosuna (`-€3,79M` başlıca üç lig göstergesi; `is_big5` dâhil toplam `-€4,25M`) rağmen `€24,0M` piyasa fiyatına karşılık **`€34,40M`** ($\Delta V = +€10,40\text{M}$, `Fark = +0,278`, **fırsat**) olarak değerlemiştir. Buna karşın 2025–26'da 29 yaşına girerken dakikalarının yarıya düşmesi, düşük oyun kurulumu tabanı (`PAS = 63`) ve UEFA dışı Suudi Arabistan Pro Ligi'ne (`SA1`) ekzojen transferiyle değeri `€17,0M`'ye (-%29,2) gerilemiştir. Bu vaka, kesitsel veri modellerinin önyargıları nesnel biçimde çürütebilme gücünü olduğu kadar tek-sezonluk bitiricilik varyansı ve lig dışı transfer şoklarına karşı uzman futbol gözüyle birlikte okunması gereğini de belgelemektedir.
4. **Süper Lig ve Big-5 Öncü Moneyball Keşifleri & Şişkin Tuzaklar:** 2024–25'te modelin en yüksek fırsat işaretlediği oyunculardan **Barış Alper Yılmaz** (Galatasaray, #1 TR1 $\Delta V = +€13,83\text{M}$: `€21M → Adil €34,83M`, `-€5,09M` TR1+uyruk ihracat iskontosu) 2026'da **`€30,0M` (+%42,9)** düzeyine yükselmiş; genç Süper Lig fırsatları **Novatus Miroshi** (Göztepe, #1 TR1 `Fark = +0,770`) **`+%400,0`** (`€1M→€5M`), **Cher Ndour** (Beşiktaş) **`+%300,0`** (`€5M→€20M`) ve **Arseniy Batagov** (Trabzonspor) **`+%144,4`** (`€4,5M→€11M`) patlama yapmıştır. Big-5'te **Mateus Fernandes** (Southampton, 21y, `€15M→Adil €30,6M→€50M, +%233,3`), **Charlie Cresswell** (`+%150`), **Yann Gboho** (`+%125`), **Morgan Rogers** (`+%63,6`), **Maximilian Beier** (`+%60,0`) ve **Michael Olise** (`+%50,0`) benzer yakınsamalar sergilerken; Süper Lig'de şişkin işaretlenen yaşlanan/yüksek maliyetli ithalatlar (**Fred -%55,0**, **Al-Musrati -%43,8**, **Amrabat -%41,2**, **Škriniar -%33,3**, **Mendy -%25,0**, **D. Sánchez -%20,0**) 12 ay içinde sert değer kaybı yaşamıştır.

![Şekil 6. Gerçek Veri Vaka Analizleri (Canva Slayt 12 Referansları + Süper Lig #1 Fırsat): LMDI Euro-SHAP](figures/fig06_case_studies_shap_waterfalls.png)
*Şekil 6. (a) Jack Grealish, (c) Youssef En-Nesyri ve (d) Süper Lig #1 fırsat Barış Alper Yılmaz için bireysel LMDI Euro-SHAP değerleme gerekçeleri; (b) Cengiz Ünder'in 2023–2026 boylamsal değer çöküşü.*

### 6.2 Altı Kulüp Bütçe Arketipi, 2026 Gerçekleşen Kadro Getirileri ve "Barbell" Bulgusu

Farklı mali ölçeklerdeki kulüplerin stratejik hedeflerini yansıtan altı kulüp arketipi (`club_archetype_squads.json`) sıfır gevşek sapmayla (`strict_feasible = True`) çözülmüş ve 2026 gelecek verisini hiç görmeden kurulan kadroların 12 ay sonraki gerçek Transfermarkt portföy getirileri denetlenmiştir (Tablo 9).

**Tablo 9.** Altı kulüp bütçe arketipi için 0-1 ILP optimal kadro performansı, Greedy üstünlüğü ve örneklem dışı 2026 gerçekleşen portföy getirileri.\*

| Kulüp Arketipi (Diziliş / $K$) | Ağırlık $(w_1, w_2)$ & Kısıtlar | Bütçe / Maliyet (€M) | Adil Değer $\sum \hat{V}_i$ | Net Fırsat $\sum \Delta V_i$ | Ort. Perf | Ort. Yaş | Yabancı [23+, U23] / TR | Greedy Kazancı | **2026 Gerçekleşen Ort. (Medyan)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Anadolu Kulübü** (`4-2-3-1`, 11) | `(0,45; 0,55)`, Yaş $\le 26,5$, TFF 12+2 | `€15,0M / €14,93M` | `€25,95M` | **+€13,85M** | `54,4` | `26,48` | `9 [8, 1] / 2 TR` | `+14,18%` | **`+120,5%`** (`0,0%`) |
| **2. Üst-Orta Süper Lig** (`4-2-3-1`, 11) | `(0,50; 0,50)`, Yaş $\le 26,0$, TFF 12+2 | `€35,0M / €33,68M` | `€56,76M` | **+€28,56M** | `62,0` | `25,95` | `9 [6, 3] / 2 TR` | `+25,17%` | **`+143,1%`** (`+42,9%`) |
| **3. Üç Büyükler XI** (`4-2-3-1`, 11) | `(0,60; 0,40)`, Perf $\ge 68$, TFF 12+2 | `€80,0M / €79,59M` | `€120,98M` | **+€53,88M** | **`70,9`** | `26,99` | `9 [7, 2] / 2 TR` | **`+44,45%`** | **`+49,8%`** (`-3,5%`) |
| **4. Big-5 Moneyball XI** (`4-3-3`, 11) | `(0,55; 0,45)`, Yaş $\le 25,0$, Açık | `€120,0M / €118,61M` | `€202,41M` | **+€99,31M** | `66,8` | **`24,88`** | `11 [7, 4] / 0 TR` | `+41,02%` | **`+51,4%`** (`+40,0%`) |
| **5. Gelişim & Satış U24** (`3-4-3`, 11) | `(0,40; 0,60)`, Yaş $\le 23,5$, TFF 12+2 | `€25,0M / €24,08M` | `€50,89M` | **+€30,34M** | `52,3` | **`23,47`** | `8 [5, 3] / 3 TR` | `+12,84%` | **`+293,8%`** (`+87,5%`) |
| **6. Üç Büyükler 25-Kişilik** (TFF 12+2) | `(0,55; 0,45)`, Perf $\ge 62$, `≤14 / ≤12` | `€145,0M / €144,08M` | `€221,62M` | **+€99,04M** | `62,2` | `27,00` | **`14 [11, 3] / 11 TR`** | `+35,57%` | **`+58,6%`** (`+14,3%`) |

*\** *Tablo Dipnotu:* Tüm arketiplerde maliyet `bonservis + UEFA lig-bazlı tahmini yıllık maaş proksisi` ($C_i = V_i + \hat{W}_i$) üzerinden çözülmüştür; Tablo 7'deki standart Pareto serisi ise $w_1 = w_2 = 0{,}50$ ağırlıklarını kullanır. 2026 getirileri 1 Ocak 2026 sonrası izlenebilen oyuncuların eşit ağırlıklı yüzde değer değişimidir (tüm kadrolarda izleme oranı `%82–%100`).

UEFA Pro düzeyindeki taktik kadro denetimi üç önemli yönetimsel bulguyu öne çıkarmıştır:
- **Örneklem Dışı Portföy Başarısı:** 6 kadronun tamamı 2026 gerçek piyasasında yüksek sermaye kazancı sağlamıştır (`Big-5 Moneyball`: 11 oyuncunun 10'u sabit kaldı veya yükseldi, medyan `+%40,0`; `Gelişim U24`: medyan `+%87,5`, `Arda Okan Kurtulan +%1900`, `Juan +%380`, `Issa Soumaré +%300`, `Deniz Ertaş +%250`).
- **TFF Kontenjan Mühendisliğinde Kendiliğinden Ortaya Çıkan Strateji:** `Üç Büyükler 25-Kişilik` kadrosunda 0-1 ILP çözücüsü herhangi bir kural zorlaması olmaksızın **3 kalecinin tamamını Türk yerli** (`İrfan Can Eğribayat`, `Deniz Ertaş`, `Ertuğrul Taşkıran`) seçerek 14 yabancı hakkının tamamını yüksek marjinal etkili saha içi oyuncularına (`Torreira`, `Mateus Fernandes`, `Kamory Doumbia`, `Sofiane Diop`, `Paulo Dybala`, `Catena`, `Diego Rico`) ayırmış; yerli rotasyonu ise `Barış Alper Yılmaz (+%43)`, `Yunus Akgün (+%29)`, `Abdülkerim Bardakcı` ve `Zeki Çelik (+%133)` ile güçlendirmiştir.
- **Yöneylem Araştırması / Taktik "Barbell (Halter)" Köşe Çözümü Bulgusu:** Şekil 9'da gösterilen `Üç Büyükler €80M (4-2-3-1)` ilk 11'inde, ortalama performans kısıtı ($\frac{1}{K}\sum Q_i \ge \bar{Q}_{\min}$) altında modelin `Neco Williams (P:97, €23,5M)` ve `Lucas Torreira (P:91, €15,6M)` gibi elit yıldızlara bütçe ve yerli kontenjanı açmak amacıyla 1 savunma slotunu düşük maliyetli genç bir yerliyle (`Burhan Ersoy [TR], 22y, P:29, €0,2M`) doldurduğu saptanmıştır (25 kişilik modda bu oyuncu doğal olarak 4. stoper yedeğidir). Bu gerçekçi doğrusal programlama köşe davranışını kontrol etmek üzere Karar Destek Sistemine isteğe bağlı **Bireysel Minimum Performans Tabanı ($Q_i \ge Q_{\text{indiv\_min}}$, ör. $\ge 45$)** kısıtı eklenmiştir.

![Şekil 9. Optimum İlk 11 Taktik Saha Dizilişi (Üç Büyükler €80M, 4-2-3-1, TFF 12+2)](figures/fig09_optimal_squad_pitch_demo.png)
*Şekil 9. `mplsoccer.VerticalPitch(pitch_type='opta')` ile çizilen canlı 0-1 ILP optimal `4-2-3-1` kadrosu (`Üç Büyükler €80M`, TFF `12+2`, $\sum \Delta V = +€53{,}9\text{M}$, `Ort. Yaş = 27,0`, altın halka: `Lucas Torreira`).*

### 6.3 Etkileşimli Streamlit + `mplsoccer` Karar Destek Arayüzü

Tüm veri, makine öğrenmesi, SHAP ve ikili-çözücü 0-1 ILP hattı, koyu spor analitiği temasına (`#0B1120 / #1E293B / #10B981`) sahip beş sekmeli bir **Streamlit + `mplsoccer` + Plotly** web uygulamasına (`app/main.py`) dönüştürülmüştür: (1) *Optimum Kadro & Taktik Saha* (kulüp arketipi ön ayarları, tüm kısıt kaydırıcıları, bireysel Barbell koruma tabanı, `mplsoccer` saha çizimi, mevkiye özgü 6 eksenli radar, bireysel LMDI €M SHAP şelalesi, Greedy kıyaslama ve CSV/JSON dışa aktarım); (2) *Finansal Anomali & Vaka Analizi* (etkileşimli log-log saçılım, Slayt 12 üçlüsü ve serbest oyuncu arama); (3) *Model, XAI (SHAP) & Zamansal Backtest Laboratuvarı*; (4) *Duyarlılık, Pareto Sınırı & TFF Politika Laboratuvarı*; ve (5) *Matematiksel Metodoloji & Sızıntı Kalkanı*. Uygulama, headless `AppTest` (5 sekme, sıkı kısıtta Türkçe `ESNEK SLACK` uyarı banner'ı, 25 kişilik geçiş), canlı sunucu HTTP 200 `/_stcore/health` testi (`3,03 sn`) ve tüm repoda **47 / 47** geçen otomatik `pytest` regresyon paketiyle uçtan uca doğrulanmıştır.

---

## 7. Tartışma, Kısıtlar ve Politika Önerileri

### 7.1 Kulüp Yönetimleri ve TFF İçin Stratejik Çıkarımlar

Ampirik bulgularımız özellikle Türk futbol kulüpleri ve orta ölçekli Avrupa kulüpleri için üç somut politika önerisi üretmektedir:
1. **İki Kademeli Transfer Portföy Stratejisi ($\text{Fark}_i > 0 \times \text{Yaş}$):** Gözlemlerimiz, fırsat oyuncularının tek bir homojen küme olmadığını göstermektedir. **25 yaş altı fırsat oyuncuları** (`Barış Alper`, `Miroshi`, `Cher Ndour`, `Batagov`, `Mateus Fernandes`, `Doumbia`) hem sahada katkı hem de yüksek yeniden satış sermaye kazancı (`+%43` ila `+%400`) üretirken; **27+ yaş fırsat oyuncuları** (`Lucas Torreira`, `Diego Rico`, `Marko Dmitrović`) piyasa değerini artırmaktan ziyade düşük maliyetle yüksek anlık sportif puan (`P:77–93`) sağlayan "kazanma çıpaları"dır. Sürdürülebilir bütçe yönetimi bu iki profili $\bar{A}_{\max} \le 26{,}0$ altında dengelemeyi gerektirir.
2. **TFF `12+2` (U23) Düzenlemesinin Pareto Etkinliği:** Kamuoyunda genç yabancı zorunluluğunun rekabet gücünü düşüreceği yönündeki kaygıların aksine, 25 kişilik modelimiz `12+2` kuralının rasyonel veri odaklı transfer yapan kulüplere **%0,00 ek marjinal maliyet** yüklediğini kanıtlamıştır. Bu düzenleme, veriye dayalı kulüpleri cezalandırmadan yalnızca 30+ düşüşteki yüksek maliyetli ithalatlara (`Fred`, `Škriniar`, `Amrabat`, `Al-Musrati`) yönelen popülist harcama alışkanlığını disipline eden başarılı bir politika aracıdır.
3. **Veri Asimetrisinden Yararlanma (Oyun Kurulumu & Savunma Arbitrajı):** Piyasanın oyun kurulumu ve savunmaya yalnızca `%2,90` değerleme payı vermesi, özellikle bütçesi kısıtlı kulüplerin yüksek progresyon ve savunma verimliliğine sahip orta saha/bek/stoper profillerinde kalıcı arbitraj yakalayabileceğini göstermektedir.

### 7.2 Araştırmanın Kısıtları (Şeffaf Beyan)

Bilimsel titizlik gereği çalışmanın altı temel kısıtı açıkça belirtilmektedir:
1. **Trendyol Süper Lig'de FBref İleri Olay Verisi Yokluğu:** FBref'in 26 ileri Per-90 sütunu Big-5'te %98 oranında mevcutken `TR1`'de mevcut değildir. Her ne kadar Süper Lig kalibrasyon eşitliği ($\bar{e}_{\text{TR1}} = -0{,}0242, p_{\text{FC25}} = 0{,}5646$) doğrulanmış olsa da, özellikle `Uğurcan Çakır (+%57,9)` ve `Berke Özer (+%66,7)` gibi kalecilerde eksik `PSxG−GA` verisinin değerlemeyi aşağı çekebildiği gözlenmiştir.
2. **Yıllık Maaş Proksisi (`annual_wage_eur`):** Transfermarkt açık veri setinde bireysel net maaşlar yer almadığından, ILP'nin `transfer_plus_wage` modunda UEFA lig-tier güç yasasına dayalı şeffaf bir brüt maaş proksisi kullanılmıştır (ML modelinden tamamen dışlıdır; kullanıcı dilerse saf `transfer_only` $V_i$ moduna geçebilir).
3. **Sözleşme ve Milli Maç Sütunlarının Kesilmesi (`COND-G1-03`):** 2026 tarihli Transfermarkt dökümündeki sözleşme devir kesilmesi nedeniyle kalan sözleşme süresi ve kümülatif milli maç verileri katı nedensel birincil modelden çıkarılmıştır; gerçek kulüp içi kullanımda güncel tarihsel sözleşme bitiş verileri (`<1 yıl Bosman iskontosu`) doğrudan eklenebilir.
4. **EA FC 25 Eşleşmeme ve Süperstar Üst Kuyruk Büzülmesi:** Kısaltma/yeni çıkış nedeniyle FC25 kartı eşleşmeyen oyuncular (`Vinícius Jr.`, `Ben White`, `Rômulo`) ile `€180M+` aşırı üst kuyruk süperstarlarında (`Lamine Yamal`, `Erling Haaland`) ağaç yaprak ortalamasına doğru beklenen istatistiksel büzülme (*shrinkage*) oluşmaktadır.
5. **Tek Sezonluk Kesitsel Varyans ve Ekzojen Lig Çıkışları:** En-Nesyri vakasında görüldüğü gibi, kesitsel performans modelleri tek sezonluk bitiricilik sapmalarını ve UEFA dışı liglere (`SA1`) yapılan ani transfer şoklarını önceden bilemez.
6. **Ortalama Performans Tabanı ve "Barbell" Köşe Çözümleri:** Yalnızca kadro ortalaması tabanı kullanıldığında ILP tek bir slotta düşük kaliteli ucuz genç oyuncuyla bütçe yaratabilmektedir; bu nedenle uygulamaya isteğe bağlı bireysel oyuncu tabanı (`min_player_perf`) eklenmiştir.

---

## 8. Sonuç ve Gelecek Çalışmalar

Bu çalışma, futbol ekonomisinde finansal sürdürülebilirlik krizine karşı açıklanabilir makine öğrenmesi ile 0-1 tamsayılı doğrusal programlamayı *Predict-then-Optimize* mimarisinde birleştiren, %100 gerçek çok kaynaklı verilerle doğrulanmış bütüncül bir Karar Destek Sistemi ortaya koymuştur. Sıfır veri sızıntılı `StrictCausal_128` öznitelik seti üzerinde `Stacking_SLSQP_Convex` (`Test R² = 0,9015`, `OOF-10 R² = 0,9188`, `LMDI Euro-SHAP hatası ≈ €0,00`) ve `Stacking_NNLS_Ridge` (`Test R² = 0,9058`, `Euro R² = 0,8828`) yüksek doğruluk sergilemiş; 7.039 oyuncu-sezonluk iki bağımsız zaman dışı geriye dönük test, modelin tespit ettiği finansal anomalilerin 12 ay içinde yılda yaklaşık **%15 hızla** gerçek piyasa fiyatlarına yakınsadığını ve fırsat oyuncularının **+17,6 ila +25,1 yüzde puan** üstün getiri sağladığını kanıtlamıştır. Hoffman–Kruskal Tam Tekmodüler rol akışlı 0-1 ILP motoru dört bağımsız MIP çözücüde sıfır sapmayla küresel optimuma ulaşmış, açgözlü transfer yaklaşımlarına karşı %11,9–%410,3 üstünlük sağlamış, kurulan 6 kulüp arketipi kadrosunun tamamı 2026 gerçek piyasasında pozitif değer artışı yakalamış ve TFF 2025–26 `12+2` (U23) yabancı alt kotasının veriye dayalı kulüpler için sıfır marjinal gölge maliyet (%0,00) taşıdığı gösterilmiştir.

Gelecek çalışmalarda modelin üç yönde genişletilmesi planlanmaktadır: (i) çok dönemli stokastik dinamik transfer planlaması (2–3 sezonluk amortisman, UEFA FSR %70 nakit akışı ve sözleşme yenileme zamanlaması); (ii) oyuncu sakatlık geçmişi ve taktik sistem uyumu (pres yoğunluğu, topa sahip olma profili) üzerinden risk-ayarlı beklenen katkı optimizasyonu; ve (iii) Süper Lig için resmi olay/takip (*event/tracking*) verileri ile canlı kulüp veritabanı entegrasyonu.

---

## 9. Kaynakça

Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD '19)*, 2623–2631. https://doi.org/10.1145/3292500.3330701

Ang, B. W. (2004). Decomposition analysis for policymaking in energy: Which is the preferred method? *Energy Policy*, 32(9), 1131–1139. https://doi.org/10.1016/S0301-4215(03)00076-4

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD '16)*, 785–794. https://doi.org/10.1145/2939672.2939785

Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263. https://doi.org/10.1080/07350015.1995.10524599

Duan, N. (1983). Smearing estimate: A nonparametric retransformation method. *Journal of the American Statistical Association*, 78(383), 605–610. https://doi.org/10.1080/01621459.1983.10478017

Elmachtoub, A. N., & Grigas, P. (2022). Smart "Predict, then Optimize". *Management Science*, 68(1), 9–26. https://doi.org/10.1287/mnsc.2020.3922

Hakes, J. K., & Sauer, R. D. (2006). An economic evaluation of the Moneyball hypothesis. *Journal of Economic Perspectives*, 20(3), 173–186. https://doi.org/10.1257/jep.20.3.173

Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281–291. https://doi.org/10.1016/S0169-2070(96)00719-4

Hoffman, A. J., & Kruskal, J. B. (1956). Integral boundary points of convex polyhedra. In H. W. Kuhn & A. W. Tucker (Eds.), *Linear Inequalities and Related Systems* (pp. 223–246). Princeton University Press. https://doi.org/10.1515/9781400881987-014

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T. Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems (NeurIPS 2017)*, 30, 3146–3154.

Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-free predictive inference for regression. *Journal of the American Statistical Association*, 113(523), 1094–1111. https://doi.org/10.1080/01621459.2017.1307116

Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems (NeurIPS 2017)*, 30, 4765–4774.

Manning, W. G. (1998). The logged dependent variable, heteroscedasticity, and the retransformation problem. *Journal of Health Economics*, 17(3), 283–295. https://doi.org/10.1016/S0167-6296(98)00025-3

Mitchell, S., O'Sullivan, M., & Dunning, I. (2011). *PuLP: A Linear Programming Toolkit for Python* (Technical Report). Department of Engineering Science, The University of Auckland. https://optimization-online.org/2011/09/3178/

Müller, O., Simons, A., & Weinmann, M. (2017). Beyond crowd judgments: Data-driven estimation of market value in association football. *European Journal of Operational Research*, 263(2), 611–624. https://doi.org/10.1016/j.ejor.2017.05.005

Özceylan, E. (2016). A mathematical model using AHP priorities for soccer player selection: A case study. *South African Journal of Industrial Engineering*, 27(2), 190–205. https://doi.org/10.7166/27-2-1265

Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). CatBoost: Unbiased boosting with categorical features. *Advances in Neural Information Processing Systems (NeurIPS 2018)*, 31, 6638–6648.

Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized quantile regression. *Advances in Neural Information Processing Systems (NeurIPS 2019)*, 32, 3543–3553.

Travers, D. (2025). *Efficient Algorithms for Optimising Fantasy Football Team Selection* (BSc Honours Dissertation). School of Mathematics and Statistics, University of St Andrews. https://doi.org/10.48550/arXiv.2505.02170

Verhoosel, P. (2024). *Optimal Football Team Building: A Data-Driven Approach to Build the Best Team* (Master's Thesis). École polytechnique de Louvain, Université catholique de Louvain. http://hdl.handle.net/2078.1/thesis:45855

Zhao, H., Chen, H., Yu, S., & Chen, B. (2021). Multi-objective optimization for football team member selection. *IEEE Access*, 9, 90475–90487. https://doi.org/10.1109/ACCESS.2021.3091185
