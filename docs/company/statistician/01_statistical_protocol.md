# DEÜ Football Economics Labs — Statistical Methodology & Experimental Design Protocol

**Document ID:** `STAT-PROTO-01`  
**Phase:** Phase 0 — Statistical Methodology & Experimental Design  
**Author:** Chief Statistician & Quantitative Data Scientist, DEÜ Football Economics Labs  
**Project:** *Futbol Ekonomisinde Sürdürülebilirlik: Finansal Anomali Tespiti, Açıklanabilir Yapay Zeka (SHAP) ve 0-1 Tam Sayılı Doğrusal Programlama ile Optimum Bütçe ve Kadro Planlaması* (TÜBİTAK 2209-A)  
**Verified Compute Environment:** Python `3.12.13` (`.venv`), `scikit-learn 1.10.0`, `scipy 1.18.1`, `statsmodels 0.15.0`, `catboost 1.2.10`, `xgboost 3.5.0`, `lightgbm 4.7.0`, `optuna 5.1.0`, `shap 0.54.1`  
**Status:** Binding Methodological Specification (Pre-Registration Protocol prior to Stage 1 ETL & Stage 2 Modeling)

---

## Executive Summary & Non-Negotiable Statistical Guarantees

This document pre-registers the complete statistical, econometric, and machine learning methodology for the DEÜ Football Economics Labs valuation and financial anomaly engine. Every design choice is engineered to satisfy peer-review standards in sports economics and operational research (*European Journal of Operational Research*, *Management Science*, *Journal of Sports Analytics*) while maintaining 100% alignment with the TÜBİTAK 2209-A proposal and the downstream 0-1 Integer Linear Programming (ILP) squad optimization engine.

Five **non-negotiable statistical invariants** govern the entire pipeline:

1. **Zero Data Leakage & Zero Target-Proxy Circularity:** All imputers, scalers, encoders, splines, and retransformation factors are fit strictly inside training folds (`sklearn.pipeline.Pipeline`). Target proxies (`highest_market_value_in_eur`, raw `club_total_market_value`, `transfer_fee`, and third-party pre-derived indices such as SoFIFA `Value_Score` / `Hidden_Gem_Index`) are hard-banned from the predictor matrix $\mathbf{X}$.
2. **Strictly Out-Of-Fold (OOF) Anomaly Scoring:** No player's financial anomaly score ($\text{Fark}_i$, $\Delta V_i$, $z_i$) or local SHAP attribution is ever computed from an in-sample model that observed player $i$'s own target $Y_i$.
3. **Unbiased Euro Retransformation (Jensen's Inequality Correction):** Log-linear predictions $\hat{Y}_i$ are back-transformed to expected Euro fair values $\hat{V}_i$ using Duan's non-parametric smearing estimator $\hat{\phi}$ (with formal testing for heteroscedastic/group-specific smearing), preventing the systematic 10%–25% downward valuation bias of naive $\exp(\hat{Y}_i)$.
4. **Formal Statistical Inference & Distribution-Free Uncertainty:** Every model metric is reported with 1,000-resample Bootstrap 95% confidence intervals; pairwise model superiority is tested via paired Wilcoxon signed-rank and Harvey–Leybourne–Newbold adjusted Diebold–Mariano tests with Holm–Bonferroni FWER correction; every player receives distribution-free **90% Conformal Prediction intervals** in Euro space.
5. **Out-of-Time Empirical Moneyball Validation:** Using the historical Transfermarkt longitudinal panel (`player_valuations.csv.gz`, 656,301 records spanning 2000–2026; `appearances.csv.gz`, 1.89M rows), we formally test whether players flagged as undervalued at snapshot $t$ experience statistically significantly higher realized 12-month market value growth $R_{i,t \to t+1}$ than overvalued players—controlling for age, position, league, and initial value to rule out mechanical mean reversion.

---

## 1. Cohort Definition, Target Distribution & Missing Data Protocol

### 1.1 Study Population & Sample Attrition (CONSORT Audit)

The cross-sectional valuation universe comprises active professional footballers across Europe's Big-5 leagues and the Trendyol Süper Lig (`GB1` Premier League, `ES1` LaLiga, `L1` Bundesliga, `IT1` Serie A, `FR1` Ligue 1, `TR1` Süper Lig) anchored to a single fixed valuation snapshot date $t_0$ (end of the most recent completed season covered jointly across sources).

- **Primary Estimation Cohort ($\mathcal{C}_{900}$):** Playing time $\tau_i \ge 900$ domestic league minutes ($\ge 10$ full 90-minute equivalents), suppressing small-sample rate variance in per-90 performance ratios.
- **Sensitivity / Robustness Cohort ($\mathcal{C}_{500}$):** Playing time $\tau_i \ge 500$ minutes (per TÜBİTAK proposal), used to verify stability of test $R^2$, SHAP rankings, and Moneyball anomaly persistence among squad rotation players and emerging U21 talents.
- **Target Validity Filter (Zero & Tiny Market Values):**
  - Let $V_i$ denote player $i$'s Transfermarkt market value in Euros (€) at snapshot $t_0$.
  - Observations with $V_i \in \{\text{NaN}, 0\}$ are excluded from supervised valuation training and logged in an explicit CONSORT attrition table.
  - **Prohibition of $\ln(V_i + 1)$ Hacks:** We explicitly reject $\ln(V_i + 1)$ to retain $V_i = 0$ records. Because professional valuations in the 6 target leagues begin at $V_{\min} = €50{,}000$ ($\ln(50{,}000) \approx 10.82$), mapping $V_i = 0 \mapsto \ln(1) = 0$ introduces a 10.8-log-unit artificial lower-tail spike that severely biases MSE, inflates residual variance $\hat{\sigma}^2$, and corrupts Duan's smearing factor $\hat{\phi}$.
  - We enforce a strict economic lower bound $V_i \ge €50{,}000$ (Transfermarkt's minimum professional tick for top-tier $\ge 900$-minute players) and record every excluded observation with exact reason codes.

### 1.2 Target Transformation & Distributional Diagnostics

Following Müller, Simons, and Weinmann (2017), raw football transfer valuations follow an extreme heavy-tailed, right-skewed Pareto/log-normal distribution. We model the natural logarithm of market value:

$$Y_i = \ln(V_i), \qquad i = 1, \dots, N$$

*(Scale-Invariance Property: Modeling $Y_i^{(\text{M})} = \ln(V_i / 10^6) = \ln(V_i) - \ln(10^6)$ shifts only the intercept by a constant $-\ln(10^6) \approx -13.8155$; all slopes, residuals $e_i$, $\text{Fark}_i$, RMSE, MAE, $R^2$, Duan's $\hat{\phi}$, and SHAP feature attributions $\phi_{i,j}$ for $j \ge 1$ are mathematically invariant.)*

Before and after transformation, Stage 2 executes a mandatory distributional diagnostic battery comparing $V_i$ vs. $Y_i = \ln(V_i)$:

1. **Location & Dispersion:** Mean $\bar{x}$, Median $\tilde{x}$, Standard Deviation $s$, IQR, Min, Max, P05/P95.
2. **Higher Moments:** Adjusted Fisher–Pearson skewness $G_1$ and excess kurtosis $G_2$:
   $$G_1 = \frac{\sqrt{n(n-1)}}{n-2} \cdot \frac{\frac{1}{n}\sum_{i=1}^n (x_i - \bar{x})^3}{\left(\frac{1}{n}\sum_{i=1}^n (x_i - \bar{x})^2\right)^{3/2}}, \qquad G_2 = \frac{n-1}{(n-2)(n-3)}\left[(n+1)\left(\frac{\frac{1}{n}\sum (x_i-\bar{x})^4}{s_{\text{pop}}^4} - 3\right) + 6\right]$$
3. **Formal Normality & Transformation Tests:**
   - **Jarque–Bera test:** $\text{JB} = \frac{n}{6}\left(g_1^2 + \frac{g_2^2}{4}\right) \xrightarrow{d} \chi^2_2$
   - **D'Agostino–Pearson $K^2$ omnibus test** and **Shapiro–Wilk $W$** (interpreted alongside Q-Q plots and $|G_1|$ magnitude, recognizing that for $n > 1{,}500$ omnibus normality tests achieve near-unit power against negligible departures).
   - **Box–Cox Profile MLE Check:** Estimate $\hat{\lambda}_{\text{MLE}} = \arg\max_{\lambda} \ell_{\text{BC}}(\lambda; \mathbf{V})$ with 95% likelihood-ratio CI to confirm empirically whether the exact logarithmic transformation ($\lambda = 0$) is statistically optimal or near-optimal compared to fractional power transforms.

### 1.3 Missing Data Taxonomy & Controlled Masked-Entry Imputation Experiment

#### A. Missingness Audit & Structural vs. Stochastic Separation
For every feature $j \in \{1,\dots,p\}$, we tabulate:
- Overall missingness rate $m_j = \frac{1}{n}\sum_{i=1}^n \mathbb{I}(X_{ij} = \text{NaN})$,
- League-stratified missingness $m_{j,\ell}$ (critical for detecting systematic Big-5 vs. Süper Lig coverage gaps),
- Position-stratified missingness $m_{j,p}$ (critical for Goalkeeper vs. Outfield structural nulls).

We enforce a three-way structural handling rule:
1. **Structural Position Nulls:** Goalkeeper-specific attributes (`gk_diving`, `gk_handling`, `gk_kicking`, `gk_positioning`, `gk_reflexes`, `gk_save_pct`, `gk_psxg_minus_ga_per90`) are structurally inapplicable to outfield players, while certain outfield attacking/defensive stats behave distinctly for goalkeepers. **Outfield players must NEVER be imputed using goalkeeper neighbors (or vice versa).** Structural GK features for outfield players are assigned either their genuine SoFIFA outfield rating (if recorded in FC25, where outfield players actually have low GK ratings ~5–15) or a position-conditioned structural baseline with explicit `is_gk` indicator, verified during EDA.
2. **Informative Missingness Indicators:** For any non-structural numeric predictor with $5\% \le m_j \le 40\%$, append a binary missingness indicator $M_{ij} = \mathbb{I}(X_{ij} = \text{NaN})$ prior to imputation so models can learn MNAR/MAR merge-gap signals (e.g., young players absent from FC25).
3. **Hard Drop Threshold:** Non-structural features with $m_j > 40\%$ across the primary 6-league cohort are excluded from the unified 6-league model (and reserved only for a Big-5 sensitivity sub-analysis if missingness is purely confined to `TR1`).

#### B. Controlled Masked-Entry Imputation Benchmark (`KNNImputer` vs. `IterativeImputer`)
To resolve the TÜBİTAK proposal's explicit methodological comparison (`KNNImputer` vs. `IterativeImputer`) rigorously rather than heuristically, we run a controlled masked-entry experiment **strictly inside the 80% training split $D_{\text{train}}$** (the 20% test holdout $D_{\text{test}}$ is untouched):

1. **Standardization First:** Fit `StandardScaler` on observed entries of $D_{\text{train}}$ so all numeric features lie on unit-variance $Z$-scale ($Z_{ij} = (X_{ij} - \hat{\mu}_j)/\hat{\sigma}_j$), ensuring scale-neutral Euclidean distances for KNN and comparable aggregation across heterogeneous units (e.g., height in cm vs. goals per 90).
2. **Dual Masking Regimes ($R = 5$ Monte Carlo seeds $\in \{42, 43, 44, 45, 46\}$):**
   - **Regime A — Entrywise MCAR Masking ($p_{\text{mask}} = 10\%$):** Independently mask 10% of actually observed continuous entries across numeric features. Evaluates fine-grained conditional correlation recovery.
   - **Regime B — Realistic Block/MAR Masking ($p_{\text{mask}} = 10\%$):** Mask entire source blocks (e.g., all SoFIFA technical sub-attributes simultaneously for 10% of matched players, stratified by league) to simulate real-world RapidFuzz unmatched players!
3. **Candidate Imputers Evaluated:**
   - `MedianBaseline`: `SimpleImputer(strategy="median")` (null reference).
   - `KNN(k)` for $k \in \{3, 5, 7, 11\}$ with `weights="distance"` (plus `weights="uniform"` sensitivity check at optimal $k$).
   - `MICE-BayesianRidge`: `IterativeImputer(estimator=BayesianRidge(), max_iter=20, tol=1e-3, random_state=seed)` (linear multivariate chained equations).
   - `MICE-ExtraTrees`: `IterativeImputer(estimator=ExtraTreesRegressor(n_estimators=50, max_depth=12, min_samples_leaf=3, n_jobs=-1, random_state=seed), max_iter=10, tol=1e-3, random_state=seed)` (non-linear MissForest-type MICE).
4. **Evaluation Criteria (evaluated exclusively over the artificially masked index set $\Omega_{\text{mask}}$):**
   $$\text{RMSE}_{\text{imp}} = \sqrt{\frac{1}{|\Omega_{\text{mask}}|} \sum_{(i,j) \in \Omega_{\text{mask}}} \left(\hat{Z}_{ij} - Z_{ij}\right)^2}, \qquad \text{MAE}_{\text{imp}} = \frac{1}{|\Omega_{\text{mask}}|} \sum_{(i,j) \in \Omega_{\text{mask}}} \left|\hat{Z}_{ij} - Z_{ij}\right|$$
   Supplemented by:
   - Mean per-feature imputation $R^2_{\text{imp}} = \frac{1}{p_{\text{num}}}\sum_{j} R^2_{\text{imp},j}$,
   - **Distributional Preservation Audit:** Two-sample Kolmogorov–Smirnov statistic $D_{\text{KS}}$ and variance ratio $\text{Var}(\hat{Z}_{\Omega}) / \text{Var}(Z_{\Omega})$ (penalizing imputers that collapse marginal variance toward the mean),
   - Wall-clock runtime per fold (crucial for 5-Fold CV + Optuna feasibility).
5. **Statistical Decision Rule:** Compare candidate imputers across the $R=5$ seeds and features via paired Wilcoxon signed-rank test on per-feature $\text{RMSE}_{\text{imp}, j}$. The statistically superior imputer (lowest mean $\text{RMSE}_{\text{imp}}$ across Regime A & B with $p < 0.05$, or the faster model if indistinguishable within $\Delta \text{RMSE} < 0.005$) is locked into the `ColumnTransformer` for all linear models and imputed GBDT pipelines. In addition, GBDT models (`CatBoost`, `XGBoost`, `LightGBM`) are empirically benchmarked with **both** the winning Pipeline imputer and **native sparsity-aware NaN splitting** inside 5-Fold CV to confirm whether explicit imputation improves or degrades tree generalization.

---

## 2. Zero-Leakage Validation & Out-Of-Fold Anomaly Architecture

### 2.1 Stratified Train/Test Split & Cross-Validation Design

1. **Deduplication & Unit of Observation:** Every row in the cross-sectional dataset corresponds to exactly one unique `player_id`. No player may appear in both Train and Test.
2. **Stratified 80/20 Holdout Split (`random_state=42`):**
   - Partition $D = D_{\text{train}} \cup D_{\text{test}}$ with $|D_{\text{train}}| / N = 0.80$ and $|D_{\text{test}}| / N = 0.20$.
   - **Composite Stratification Key:** $S_i = \text{League}_i \times Q_4(Y_i \mid \text{League}_i)$, crossing the 6 target leagues with within-league market-value quartiles ($6 \times 4 = 24$ strata).
   - *Small-Stratum Guardrail:* If any stratum contains $< 5$ players, automatically fall back to within-league tertiles ($6 \times 3 = 18$ strata) so every stratum is represented in both $D_{\text{test}}$ and every fold of 5-Fold CV.
   - Verify covariate balance between $D_{\text{train}}$ and $D_{\text{test}}$ (mean/median $Y$, league shares, position shares, mean age) via two-sample KS and $\chi^2$ balance checks ($p > 0.10$).
3. **5-Fold Stratified Cross-Validation on $D_{\text{train}}$:**
   - Using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the same composite key $S_i$, partition $D_{\text{train}} = \bigsqcup_{k=1}^5 D_{\text{train}}^{(k)}$.
   - **Holdout Firewall:** $D_{\text{test}}$ is strictly sealed in a read-only holdout partition during: (a) imputation benchmarking, (b) feature engineering & selection, (c) Optuna HPO, (d) stacking weight optimization, (e) Duan smearing estimation, and (f) conformal quantile calibration. $D_{\text{test}}$ is evaluated **exactly once** per frozen model candidate for final benchmark reporting.

### 2.2 Strict Pipeline Isolation Inside Every Fold

For every cross-validation fold $k \in \{1,\dots,5\}$, let $D_{\text{train}}^{(-k)} = D_{\text{train}} \setminus D_{\text{train}}^{(k)}$. Every stateful preprocessing operator $\mathcal{T}$ is fit **strictly** on $D_{\text{train}}^{(-k)}$:

$$\mathcal{T}^{(-k)} = \text{Fit}\!\left(D_{\text{train}}^{(-k)}\right), \qquad \tilde{\mathbf{X}}^{(k)} = \mathcal{T}^{(-k)}\!\left(\mathbf{X}^{(k)}\right)$$

Specifically, the following components are encapsulated inside `sklearn.pipeline.Pipeline` / fold loops:
- Winning numeric imputer (`KNNImputer` or `IterativeImputer`),
- Numeric scaler (`StandardScaler` for linear/KNN pipelines; raw unscaled or monotonic scale for trees),
- Age nonlinear basis (`SplineTransformer` for linear baselines),
- Categorical encoders (`OneHotEncoder(handle_unknown="ignore")` for low-cardinality categoricals; smoothed out-of-fold `TargetEncoder(cv=5, smooth="auto")` ONLY if high-cardinality categoricals like `nationality` are used in linear/XGB/LGBM; CatBoost uses native ordered target statistics),
- Leave-One-Out club strength aggregates (computed excluding player $i$ and strictly non-monetary),
- Duan's smearing factor $\hat{\phi}^{(-k)}$ computed strictly from out-of-fold residuals inside $D_{\text{train}}^{(-k)}$ (nested) or from $D_{\text{train}}$ OOF residuals when scoring $D_{\text{test}}$.

### 2.3 Strictly Out-Of-Fold (OOF) Anomaly Scoring for the Entire Player Pool

A subtle but fatal error in applied sports analytics is fitting the final GBDT on 100% of the data and computing anomaly scores $\text{Fark}_i = \hat{f}_{\text{full}}(X_i) - Y_i$ in-sample. Because gradient boosted trees exhibit substantial in-sample variance absorption ($R^2_{\text{train}} \approx 0.96$–$0.99$ vs. $R^2_{\text{test}} \approx 0.85$), in-sample residuals shrink artificially toward zero and erase genuine Moneyball mispricing opportunities!

To guarantee **zero in-sample contamination** across both scientific evaluation and production squad optimization, we implement a **Dual-Mode OOF Architecture**:

1. **Mode 1 — Academic Benchmark & Holdout Evaluation (Strict 80/20 Protocol):**
   - For $i \in D_{\text{train}}$: $\hat{Y}_i^{\text{OOF-5}} = \hat{f}^{(-k(i))}\!\left(\mathcal{T}^{(-k(i))}(X_i)\right)$ from 5-Fold Stratified CV on $D_{\text{train}}$.
   - For $i \in D_{\text{test}}$: Evaluate both (a) single refit $\hat{f}^{\text{train}}(X_i)$ trained on 100% of $D_{\text{train}}$ (with Optuna-optimal tree count scaled by $5/4$ or median best iteration) and (b) **5-Fold CV Bagged Ensemble** $\hat{Y}_i^{\text{test}} = \frac{1}{5}\sum_{k=1}^5 \hat{f}^{(-k)}\!\left(\mathcal{T}^{(-k)}(X_i)\right)$ (which naturally preserves early-stopping regularization and reduces prediction variance without ever seeing $D_{\text{test}}$).
   - **Rule:** ALL benchmark tables, Bootstrap CIs, Wilcoxon/DM hypothesis tests, residual diagnostics, and conformal coverage audits in the scientific paper are computed exclusively on the 20% holdout set $D_{\text{test}}$.

2. **Mode 2 — Production Full-Pool Scoring for 0-1 ILP & Streamlit UI (10-Fold Stratified Cross-Fitting):**
   - Once the winning model architecture and Optuna hyperparameters $\theta^*$ are **completely frozen** from Mode 1 (zero further tuning permitted!), we generate uniform-precision, strictly out-of-sample fair values for **all $N$ players** across the 6 leagues via **10-Fold Stratified Cross-Fitting** over $D = D_{\text{train}} \cup D_{\text{test}}$:
     $$\hat{Y}_i^{\text{OOF-10}} = \hat{f}^{(-k_{10}(i))}_{\theta^*}\!\left(\mathcal{T}^{(-k_{10}(i))}(X_i)\right), \qquad \forall i \in \{1,\dots,N\}$$
   - For each player $i$, neither their target $Y_i$, nor their preprocessing statistics, nor their Duan smearing factor $\hat{\phi}^{(-k_{10}(i))}$, nor their conformal calibration score enters fold model $-k_{10}(i)$.
   - **Consistency Audit Gate:** Verify on $D_{\text{test}}$ that Spearman $\rho_S(\hat{Y}^{\text{test}}, \hat{Y}^{\text{OOF-10}}) \ge 0.985$ and $|\text{RMSE}_{\text{test}} - \text{RMSE}_{\text{OOF-10 on test}}| \le 0.02$, proving complete numerical coherence between the research evaluation and the production decision support system.

---

## 3. Jensen's Inequality, Duan's Smearing Estimator & Dual Anomaly Definitions

### 3.1 Exact Mathematical Derivation of Retransformation Bias

Consider the log-linear conditional valuation model:

$$Y_i = \ln(V_i) = \mu(X_i) + \varepsilon_i, \qquad \mathbb{E}[\varepsilon_i \mid X_i] = 0$$

Exponentiating both sides yields the multiplicative Euro-scale generating process:

$$V_i = \exp(\mu(X_i)) \cdot \exp(\varepsilon_i)$$

Taking conditional expectations given player covariates $X_i$:

$$\mathbb{E}[V_i \mid X_i] = \exp(\mu(X_i)) \cdot \mathbb{E}\!\left[\exp(\varepsilon_i) \mid X_i\right]$$

Because the exponential map $g(u) = e^u$ is strictly convex ($g''(u) = e^u > 0$ for all $u \in \mathbb{R}$), **Jensen's Inequality** guarantees that for every non-degenerate error distribution ($\text{Var}(\varepsilon_i \mid X_i) > 0$):

$$\mathbb{E}\!\left[\exp(\varepsilon_i) \mid X_i\right] > \exp\!\left(\mathbb{E}[\varepsilon_i \mid X_i]\right) = \exp(0) = 1$$

Consequently, the naive back-transformation $\hat{V}_i^{\text{naive}} = \exp(\hat{Y}_i)$ is **strictly downward-biased** as an estimator of expected fair market value $\mathbb{E}[V_i \mid X_i]$:

$$\mathbb{E}\!\left[\hat{V}_i^{\text{naive}} \mid X_i\right] \approx \exp(\mu(X_i)) < \mathbb{E}[V_i \mid X_i]$$

*Economic Magnitude:* Under symmetric Gaussian errors $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$, the moment-generating function gives $\mathbb{E}[\exp(\varepsilon_i)] = \exp(\sigma^2 / 2)$. For typical football valuation models with log-RMSE $\sigma \in [0.40, 0.55]$, $\exp(\sigma^2/2) \in [1.083, 1.163]$—meaning naive $\exp(\hat{Y}_i)$ systematically **underprices fair market values by 8%–16%**, which directly corrupts Euro surpluses $\Delta V_i = \hat{V}_i - V_i$ and distorts Mode A of the 0-1 ILP optimizer! (Under symmetric errors, $\exp(\hat{Y}_i)$ estimates the conditional **median** / geometric mean rather than the conditional **mean**.)

### 3.2 Duan's Non-Parametric Smearing Estimator & Heteroscedasticity Audit

Because football valuation residuals frequently display excess kurtosis (fat tails from breakout teenagers or injury-hit stars), the Gaussian parametric correction $\exp(\hat{\sigma}^2/2)$ is fragile. Following **Duan (1983)**, we apply the consistent, distribution-free **non-parametric smearing estimator** computed strictly from out-of-fold training residuals $e_j = Y_j - \hat{Y}_j^{\text{OOF}}$:

$$\hat{\phi}_{\text{Duan}} = \frac{1}{n_{\text{train}}} \sum_{j \in D_{\text{train}}} \exp(e_j), \qquad \hat{V}_i^{\text{Duan}} = \hat{\phi}_{\text{Duan}} \cdot \exp(\hat{Y}_i)$$

#### Heteroscedasticity-Aware Smearing Check (Manning, 1998)
Duan's global factor $\hat{\phi}_{\text{Duan}}$ is consistent under homoscedastic errors ($\varepsilon_i \perp X_i$). As proven by Manning (1998), if residual variance $\sigma^2(X_i)$ varies systematically with position, league, or predicted value tier (e.g., higher percentage dispersion among Goalkeepers or Süper Lig players than Premier League stars), global smearing over-inflates low-variance groups and under-corrects high-variance groups.

Therefore, our protocol benchmarks **four retransformation estimators** strictly on untouched $D_{\text{test}}$:

| Estimator | Formula | Assumption |
| :--- | :--- | :--- |
| **1. Naive (Conditional Median)** | $\hat{V}_i^{\text{naive}} = \exp(\hat{Y}_i)$ | Ignores Jensen bias (estimates median under symmetry) |
| **2. Normal Parametric** | $\hat{V}_i^{\text{norm}} = \exp\!\left(\hat{Y}_i + \frac{1}{2}\hat{\sigma}_{\text{OOF}}^2\right)$ | $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$ homoscedastic |
| **3. Global Duan Smearing** | $\hat{V}_i^{\text{Duan}} = \hat{\phi}_{\text{Duan}} \exp(\hat{Y}_i)$ | Non-parametric i.i.d. homoscedastic errors |
| **4. Group/Heteroscedastic Duan** | $\hat{V}_i^{\text{HDuan}} = \hat{\phi}_{g(i)} \exp(\hat{Y}_i)$, $\hat{\phi}_g = \frac{1}{|G_g|}\sum_{j \in G_g} \exp(e_j)$ | Position $\times$ Predicted-Tier heteroscedastic errors |

*(Trimming Guardrail: Check influence of extreme $e_j > 2.5$ residuals on $\hat{\phi}$; report both raw Duan $\hat{\phi}$ and 99th-percentile winsorized sensitivity check.)*

**Selection Rule:** Evaluate Euro-space RMSE, MAE, overall Mean Calibration Ratio $\text{MCR} = \frac{\sum_{i \in D_{\text{test}}} \hat{V}_i}{\sum_{i \in D_{\text{test}}} V_i}$ (ideal $= 1.000$), and max subgroup calibration drift $\max_g |\text{MCR}_g - 1|$ across leagues and positions. Adopt Group/Heteroscedastic Duan if Breusch–Pagan rejects homoscedasticity ($p < 0.05$) **and** Group Duan improves out-of-sample Euro calibration/RMSE over Global Duan; otherwise adopt Global Duan for parsimony and stability.

### 3.3 Unified Financial Anomaly Definitions

To serve both scale-invariant academic inference (TÜBİTAK proposal) and Euro-denominated capital allocation (Canva Slide 15 & 0-1 ILP Mode A/B), we compute and report **four mathematically linked anomaly metrics** for every player $i$:

1. **Scale-Invariant Log-Scale Anomaly (Relative Mispricing — TÜBİTAK Proposal Core):**
   $$\text{Fark}_i = \hat{Y}_i^{\text{OOF}} - Y_i = \ln\!\left(\frac{\hat{V}_i^{\text{med}}}{V_i}\right)$$
   - Dimensionless and invariant to market scale: a €2M player worth €3M ($\text{Fark}_i = +0.405$) and a €40M player worth €60M ($\text{Fark}_i = +0.405$) have identical relative log-mispricing.
   - Sign convention: $\text{Fark}_i > 0 \implies$ **Undervalued / Opportunity (Fırsat)**; $\text{Fark}_i < 0 \implies$ **Overvalued (Şişkin Değerli)**.

2. **Euro-Scale Expected Capital Surplus (0-1 ILP Mode A Core):**
   $$\Delta V_i = \hat{V}_i^{\text{Duan}} - V_i = \hat{\phi}_{g(i)} \exp(\hat{Y}_i^{\text{OOF}}) - V_i$$
   - Directly measures expected Euro value surplus (€) captured per player transfer.
   - *Mathematical Transparency Note:* Because $\hat{\phi}_{g(i)} > 1$, $\Delta V_i > 0 \iff \text{Fark}_i > -\ln(\hat{\phi}_{g(i)})$. Thus, a borderline player with $-\ln(\hat{\phi}) < \text{Fark}_i < 0$ is slightly below the conditional median yet slightly above the conditional mean. We explicitly flag both indicators and base **categorical anomaly tiers** on the scale-invariant standardized $z_i$ and conformal intervals to ensure total clarity.

3. **Expected Percentage Mispricing (Implied Return Rate):**
   $$\delta_i^{\%} = \frac{\hat{V}_i^{\text{Duan}} - V_i}{V_i} \times 100\% = \left(\hat{\phi}_{g(i)} \exp(\text{Fark}_i) - 1\right) \times 100\%$$

4. **Heteroscedasticity-Adjusted Standardized Anomaly Z-Score:**
   $$z_i = \frac{\text{Fark}_i}{\hat{\sigma}_{\text{OOF}, g(i)}}$$
   where $\hat{\sigma}_{\text{OOF}, g(i)}$ is the out-of-fold residual scale in group $g(i)$ (primary: fold-OOF standard deviation; robustness check: robust scale $1.4826 \times \text{MAD}_{g(i)}$).

| Anomaly Tier (TR / EN) | Quantitative Threshold | Economic Interpretation |
| :--- | :--- | :--- |
| **Yüksek Fırsat / Strong Undervalued** | $z_i \ge +1.00$ (or $V_i < L_{i,0.90}^{\text{EUR}}$) | Statistically strong positive mispricing; top Moneyball target |
| **Fırsat / Moderate Undervalued** | $+0.50 \le z_i < +1.00$ | Meaningful positive value gap; viable budget target |
| **Adil Değer / Fairly Valued** | $-0.50 < z_i < +0.50$ | Within normal market noise band around fair value |
| **Şişkin Değerli / Moderate Overvalued** | $-1.00 < z_i \le -0.50$ | Priced above fundamental performance support |
| **Aşırı Şişkin / Severe Overvalued** | $z_i \le -1.00$ (or $V_i > U_{i,0.90}^{\text{EUR}}$) | Statistically significant overpricing / reputation premium |

---

## 4. Model Ladder, Optuna HPO, Inference & Conformal Uncertainty

### 4.1 Complete Model Hierarchy (3 Tiers)

Every model is evaluated on the exact same stratified 80/20 split and identical 5-Fold CV partition on $D_{\text{train}}$.

#### Tier 1 — Econometric & Regularized Linear Baselines
Because football market values follow a pronounced concave age trajectory peaking around ages 24–27 (later for Goalkeepers/Center-Backs, earlier for Wingers), a purely additive linear-in-age model is misspecified. Inside the linear `ColumnTransformer`, we expand:
- **Age Nonlinearity:** Natural cubic B-spline basis (`SplineTransformer(n_knots=4, degree=3, include_bias=False)`) on `age`, plus `age_spline × position_group` interaction terms (or quadratic `age`, `age^2`, and `age × position_group` for interpretable OLS econometric tables).
- **Scale & Categorical Controls:** $\ln(\text{minutes\_played})$, `contract_months_remaining`, one-hot `league_id`, `position_group`, `sub_position`, `foot`.
- **Models:**
  1. **OLS (`LinearRegression` + `statsmodels.OLS` with HC3 robust SEs):** Classical econometric benchmark + Variance Inflation Factor (VIF) multicollinearity audit.
  2. **Ridge (`Ridge`):** L2 penalty $\alpha \in [10^{-3}, 10^4]$ (log-grid CV) addressing collinearity among the 35+ scouting sub-attributes and per-90 metrics.
  3. **Lasso (`Lasso`):** L1 penalty $\alpha \in [10^{-5}, 10^1]$ (log-grid CV) performing sparse linear feature selection.
  4. **ElasticNet (`ElasticNet`):** Joint L1/L2 penalty $\alpha \in [10^{-5}, 10^1]$, $\ell_1\text{-ratio} \in \{0.1, 0.3, 0.5, 0.7, 0.9\}$.

#### Tier 2 — Gradient Boosted Decision Trees with Optuna TPE HPO
All three primary GBDT architectures are tuned via **Optuna** (`optuna.samplers.TPESampler(seed=42, multivariate=True)` + `MedianPruner(n_startup_trials=10, n_warmup_steps=1)`) minimizing mean 5-Fold Stratified CV log-RMSE on $D_{\text{train}}$ across $T = 60$ trials per model family (minimum; expandable to 100 if CV curve has not plateaued). Early stopping (`patience = 100` rounds) is executed strictly inside each fold against that fold's validation split.

| Model Family | Categorical Handling | Optuna Hyperparameter Search Space (incl. L1/L2 Regularization) |
| :--- | :--- | :--- |
| **`CatBoostRegressor`** | Native ordered target statistics (`cat_features`) | `depth` $\in [4, 8]$; `learning_rate` $\in [0.01, 0.15]$ (log); `l2_leaf_reg` $\in [1.0, 30.0]$ (log, L2); `random_strength` $\in [0.1, 5.0]$ (log); `bagging_temperature` $\in [0.0, 2.0]$; `min_data_in_leaf` $\in [5, 50]$; `rsm` $\in [0.5, 1.0]$; `iterations=3000` |
| **`XGBRegressor`** | `tree_method="hist"`, native `enable_categorical=True` (and OHE parity check) | `max_depth` $\in [3, 8]$; `learning_rate` $\in [0.01, 0.15]$ (log); `min_child_weight` $\in [1.0, 30.0]$ (log); `subsample` $\in [0.6, 1.0]$; `colsample_bytree` $\in [0.5, 1.0]$; `reg_alpha` $\in [10^{-4}, 20.0]$ (log, L1); `reg_lambda` $\in [10^{-2}, 50.0]$ (log, L2); `gamma` $\in [0.0, 2.0]$; `n_estimators=3000` |
| **`LGBMRegressor`** | Native pandas `category` optimal partitioning | `num_leaves` $\in [15, 95]$; `max_depth` $\in [3, 10]$; `learning_rate` $\in [0.01, 0.15]$ (log); `min_child_samples` $\in [10, 80]$; `subsample` $\in [0.6, 1.0]$ (`subsample_freq=1`); `colsample_bytree` $\in [0.5, 1.0]$; `reg_alpha` $\in [10^{-4}, 20.0]$ (log, L1); `reg_lambda` $\in [10^{-2}, 50.0]$ (log, L2); `n_estimators=3000` |

#### Tier 3 — Out-Of-Fold Convex Stacking Ensemble
Using the strictly out-of-fold training predictions $\mathbf{\hat{Y}}_{\text{OOF}} = \left[\hat{Y}^{\text{CB}}_{\text{OOF}}, \hat{Y}^{\text{XGB}}_{\text{OOF}}, \hat{Y}^{\text{LGBM}}_{\text{OOF}}\right] \in \mathbb{R}^{n_{\text{train}} \times 3}$, we evaluate two meta-combiners (with an optional 4th column for ElasticNet to test linear-tree diversity):

1. **Simplex Convex Blending (SLSQP — Primary Ensemble Candidate):**
   $$\hat{\mathbf{w}} = \arg\min_{\mathbf{w} \in \Delta^{M-1}} \frac{1}{n_{\text{train}}} \sum_{i \in D_{\text{train}}} \left(Y_i - \sum_{m=1}^M w_m \hat{Y}_{i,m}^{\text{OOF}}\right)^2, \qquad \Delta^{M-1} = \left\{\mathbf{w} : w_m \ge 0,\; \sum_{m=1}^M w_m = 1\right\}$$
2. **Non-Negative Ridge Stacking (Nested 5-Fold Meta-CV):**
   $$\min_{\mathbf{w} \ge 0, \, b} \sum_{i \in D_{\text{train}}} \left(Y_i - b - \sum_{m=1}^M w_m \hat{Y}_{i,m}^{\text{OOF}}\right)^2 + \lambda \|\mathbf{w}\|_2^2$$

*Key Theoretical Advantage for Explainability:* Because exact `TreeSHAP` satisfies linearity across weighted additive ensembles, the convex GBDT ensemble $\hat{Y}_i^{\text{ens}} = \sum_{m=1}^3 w_m \hat{Y}_{i,m}$ preserves **exact TreeSHAP additivity**:
$$\phi_{i,0}^{\text{ens}} = \sum_{m=1}^3 w_m \phi_{i,0}^{(m)}, \qquad \phi_{i,j}^{\text{ens}} = \sum_{m=1}^3 w_m \phi_{i,j}^{(m)}, \qquad \phi_{i,0}^{\text{ens}} + \sum_{j=1}^p \phi_{i,j}^{\text{ens}} = \hat{Y}_i^{\text{ens}}$$

#### Data-Layer Ablation Study (Scientific Contribution)
To quantify the marginal explanatory power of each data modality, the winning GBDT architecture is also trained and evaluated across four nested feature subsets on the exact same 80/20 split:
- **Ablation A:** Demographics + Contract + League/Club Context only
- **Ablation B:** A + On-Pitch Match Performance (per-90) only
- **Ablation C:** A + Scouting Technical/Physical Attributes (SoFIFA 35+ attributes) only
- **Ablation D (Full Multimodal):** A + On-Pitch Performance + Scouting Technical/Physical Attributes

### 4.2 Evaluation Metrics & 1,000-Resample Bootstrap 95% CIs

Every model is evaluated on untouched $D_{\text{test}}$ in **both** Log-space ($Y_i, \hat{Y}_i$) and Duan-corrected Euro-space ($V_i, \hat{V}_i^{\text{Duan}}$):

1. **Root Mean Squared Error:** $\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2}$
2. **Mean Absolute Error:** $\text{MAE} = \frac{1}{n}\sum_{i=1}^n |y_i - \hat{y}_i|$
3. **Coefficient of Determination ($R^2$):** $R^2 = 1 - \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{\sum_{i=1}^n (y_i - \bar{y})^2}$  
   *(Mandatory TÜBİTAK Proposal Gate: Log-space Test $R^2 \ge 0.80$.)*
4. **Median Absolute Error:** $\text{MedAE} = \text{median}_i(|y_i - \hat{y}_i|)$
5. **Median Absolute Percentage Error (Euro-space):** $\text{MdAPE} = \text{median}_i\!\left(\frac{|V_i - \hat{V}_i^{\text{Duan}}|}{V_i}\right) \times 100\%$ *(preferred over MAPE due to resistance to low-denominator explosions)*
6. **Spearman Rank Correlation:** $\rho_S(Y, \hat{Y}) = \rho_S(V, \hat{V})$ *(strictly monotone-invariant measure of cross-sectional player ordering)*
7. **Euro Mean Calibration Ratio:** $\text{MCR} = \frac{\sum_{i=1}^n \hat{V}_i^{\text{Duan}}}{\sum_{i=1}^n V_i}$ *(target $\approx 1.00$)*

**Bootstrap 95% Confidence Intervals:** Draw $B = 1{,}000$ paired bootstrap resamples with replacement from $D_{\text{test}}$ (`np.random.default_rng(42)`). Using identical resample indices across all models yields both individual metric 95% percentile/BCa CIs $[\hat{\theta}^*_{0.025}, \hat{\theta}^*_{0.975}]$ and paired difference CIs $\Delta \hat{\theta}_{A-B}^*$.

### 4.3 Formal Pairwise Model Significance Tests

For every pair of models $(A, B)$ on $D_{\text{test}}$, define player-level loss differentials under squared-error loss $d_i^{(2)} = (Y_i - \hat{Y}_{i,A})^2 - (Y_i - \hat{Y}_{i,B})^2$ and absolute-error loss $d_i^{(1)} = |Y_i - \hat{Y}_{i,A}| - |Y_i - \hat{Y}_{i,B}|$:

1. **Paired Wilcoxon Signed-Rank Test:** Non-parametric test of $H_0: \text{median}(d_i^{(1)}) = 0$ (and $d_i^{(2)}$), robust to extreme valuation outliers.
2. **Diebold–Mariano Test with Harvey–Leybourne–Newbold (HLN, 1997) Finite-Sample Adjustment:**
   $$\text{DM} = \frac{\bar{d}}{\sqrt{\widehat{\text{Var}}(\bar{d})}}, \qquad \text{DM}_{\text{HLN}} = \sqrt{\frac{n_{\text{test}} - 1}{n_{\text{test}}}} \cdot \text{DM} \sim t_{n_{\text{test}} - 1}$$
   where for cross-sectional test observations ($h=1$), $\widehat{\text{Var}}(\bar{d}) = \frac{1}{n_{\text{test}}(n_{\text{test}}-1)}\sum_{i=1}^{n_{\text{test}}}(d_i - \bar{d})^2$. (We additionally report club-clustered variance $\widehat{\text{Var}}_{\text{cluster}}(\bar{d})$ as a sensitivity check against within-club correlation.)
3. **Family-Wise Error Control:** Report exact two-sided $p$-values alongside **Holm–Bonferroni** adjusted $p$-values across all $\binom{M}{2}$ pairwise tests at $\alpha = 0.05$.

### 4.4 Residual Diagnostics & Subgroup Calibration Audit

For the winning model evaluated on $D_{\text{test}}$ ($e_i = Y_i - \hat{Y}_i$):
1. **Residual Distribution:** Shapiro–Wilk $W$, Jarque–Bera $\text{JB}$, skewness, kurtosis, Q-Q plot, and standardized outlier audit ($|e_i / s_e| > 3$).
2. **Heteroscedasticity Tests:**
   - **Breusch–Pagan Test:** Regress $e_i^2$ on $[1, \hat{Y}_i, \hat{Y}_i^2, \text{League dummies}, \text{Position dummies}]$; test $\text{LM} = n_{\text{test}} R^2_{\text{aux}} \sim \chi^2_q$.
   - **White's General Heteroscedasticity Test:** Second-order interaction test confirming whether variance scales with predicted value tier.
3. **Stratified Calibration Audit:** Report mean residual $\bar{e}_g$, log-RMSE$_g$, $R^2_g$, MdAPE$_g$, and Euro $\text{MCR}_g$ across:
   - **10 Market-Value Deciles** (auditing superstar/budget regression-to-the-mean attenuation),
   - **6 Target Leagues** (verifying zero systematic Süper Lig vs. Premier League valuation bias),
   - **4 Primary Positions** (`GK`, `DEF`, `MID`, `FWD`).

### 4.5 Distribution-Free Split / CV+ Conformal Prediction (90% Fair-Value Intervals)

To provide mathematically valid, finite-sample player-level uncertainty bands without assuming Gaussian residuals, we construct **90% Conformal Prediction Intervals** ($\alpha = 0.10$):

1. **Primary Method — Locally-Weighted (Heteroscedastic) Conformal Prediction (Lei et al., 2018):**
   - Using strictly out-of-fold residuals $e_i = Y_i - \hat{Y}_i^{\text{OOF}}$ on $D_{\text{train}}$ (or a dedicated calibration split $D_{\text{cal}} \subset D_{\text{train}}$ verified against Barber et al., 2021 **CV+**), estimate a fold-safe local spread function $\hat{\sigma}(X_i) > 0$ (stratified OOF MAD scale by `position_group × predicted_value_tertile`, floored at $0.10$ for numerical stability).
   - Compute studentized nonconformity scores on calibration observations $i = 1, \dots, n_{\text{cal}}$:
     $$s_i = \frac{|Y_i - \hat{Y}_i^{\text{cal}}|}{\hat{\sigma}(X_i)}$$
   - Compute the finite-sample corrected $(1-\alpha)$-quantile:
     $$\hat{q}_{0.90} = \text{Quantile}\!\left(\{s_1, \dots, s_{n_{\text{cal}}}\}; \; \frac{\lceil (n_{\text{cal}} + 1)(1 - 0.10) \rceil}{n_{\text{cal}}}\right)$$
   - For any unseen player $i$, construct the log-space 90% prediction interval:
     $$\left[L_i, \, U_i\right] = \left[\hat{Y}_i - \hat{q}_{0.90} \cdot \hat{\sigma}(X_i), \;\; \hat{Y}_i + \hat{q}_{0.90} \cdot \hat{\sigma}(X_i)\right]$$
   - *(Benchmark against Homoscedastic Split Conformal where $\hat{\sigma}(X_i) \equiv 1$ and verify tighter adaptive intervals with more uniform subgroup coverage.)*

2. **Exact Monotone-Equivariant Euro-Space Interval:**
   Because $\exp(\cdot)$ is strictly increasing, coverage probability is **identically preserved** under direct exponentiation:
   $$\mathbb{P}\!\left(V_i \in \left[\exp(L_i), \; \exp(U_i)\right]\right) = \mathbb{P}\!\left(Y_i \in [L_i, U_i]\right) \ge 0.90$$
   *(Critical Precision Note: Conformal interval bounds $\left[\exp(L_i), \exp(U_i)\right]$ are NOT multiplied by Duan's $\hat{\phi}$—multiplying the bounds would break the finite-sample 90% coverage guarantee! The expected point fair value $\hat{V}_i^{\text{Duan}}$ and median $\exp(\hat{Y}_i)$ are both displayed alongside the exact 90% conformal range $\left[\exp(L_i), \exp(U_i)\right]$.)*

3. **Empirical Holdout Audit & High-Confidence Anomaly Flag:**
   - Verify empirical coverage on $D_{\text{test}}$ (target $\in [0.87, 0.93]$ overall and within each league/position).
   - Define **Conformal Statistical Anomaly Flag:**
     - `CONFORMAL_UNDERVALUED`: $V_i < \exp(L_i)$ (observed price falls strictly below the 90% conformal lower bound—one-sided $p < 0.05$ evidence of underpricing),
     - `CONFORMAL_OVERVALUED`: $V_i > \exp(U_i)$ (observed price exceeds the 90% conformal upper bound—one-sided $p < 0.05$ evidence of overpricing).

---

## 5. Empirical Out-of-Time Temporal Moneyball Backtest Design

### 5.1 Scientific Objective

A fundamental econometric critique of cross-sectional valuation residuals ($\text{Fark}_i = \hat{Y}_i - Y_i$) is **omitted-variable confounding**: a positive residual could reflect genuine market inefficiency (Moneyball mispricing) **or** unobserved negative traits (e.g., chronic injury history, off-field discipline) that the market rightly prices in. The decisive empirical test is **out-of-time prospective price convergence**: if $\text{Fark}_{i,t} > 0$ truly identifies undervalued players at season $t$, the real-world transfer market should systematically revalue those players upward over the subsequent 12 months ($t \to t+1$) relative to overvalued players ($\text{Fark}_{i,t} < 0$).

### 5.2 Strict Temporal Causality Panel (Zero Look-Ahead Leakage)

Using our on-disk historical Transfermarkt archive (`player_valuations.csv.gz`: 656,301 rows, 2000–2026; `appearances.csv.gz`: 1,894,350 rows, 2012–2026; `games.csv.gz`; `players.csv.gz`), we construct a multi-cohort longitudinal panel across **three independent historical evaluation seasons**:
$$t \in \{2021\text{-}22, \; 2022\text{-}23, \; 2023\text{-}24\}$$
anchored to end-of-season snapshot date $t_0 \in \{\text{2022-06-30}, \text{2023-06-30}, \text{2024-06-30}\}$, with 12-month realization date $t_1 = t_0 + 365\text{ days} \in \{\text{2023-06-30}, \text{2024-06-30}, \text{2025-06-30}\}$.

**CRITICAL ANTI-LOOKAHEAD PROTOCOL:**
- **Strictly Prohibited in Historical Backtest:** Any static column reflecting 2025/26 state—including current `contract_expiration_date` from `players.csv.gz`, current `highest_market_value_in_eur`, current `international_caps`, and FC25 SoFIFA ratings—is **STRICTLY EXCLUDED** from $X_{i,t}$!
- **Strictly Causal Historical Features $X_{i,t}$ (Timestamp $\le t_0$ only):**
  - Time-invariant player traits: `date_of_birth` $\to$ exact `age_at_t0`, `height_in_cm`, `position`, `sub_position`, `foot`, `country_of_citizenship`.
  - Season-$t$ match logs (`appearances.csv.gz` filtered to season $t$, `date <= t_0`, $\tau_{i,t} \ge 900$ min): `minutes_played_t`, `appearances_t`, `goals_per90_t`, `assists_per90_t`, `goal_contrib_per90_t`, `yellow_cards_per90_t`, `red_cards_per90_t`, `starter_ratio_t`.
  - Prior-season trailing performance ($t-1$ lags, strictly $\le t_0 - 365\text{d}$): `minutes_played_tm1`, `goals_per90_tm1`, `assists_per90_tm1`, `minutes_growth_yoy` (capturing breakout trajectory strictly from past data!).
  - Season-$t$ club & league context (`games.csv.gz` filtered to `date <= t_0`): `league_id_t`, `club_points_per_game_t`, `club_goal_diff_per_game_t`, `club_ucl_minutes_t`, `club_uel_minutes_t`, `team_goals_conceded_on_pitch_per90_t`, `win_rate_played_t`.
- **Snapshot Target $V_{i,t}$ and Realized Outcome $V_{i,t+1}$:**
  - $V_{i,t}$: Most recent valuation in `player_valuations.csv.gz` with `date` $\in [t_0 - 180\text{d}, t_0]$.
  - $V_{i,t+1}$: Closest valuation to $t_1 = t_0 + 365\text{d}$ within $[t_1 - 90\text{d}, t_1 + 90\text{d}]$.
  - **Survivorship / Attrition Audit:** Explicitly report the fraction of players lacking a $t+1$ valuation (retirements, lower-tier transfers) across Undervalued vs. Fairly Valued vs. Overvalued buckets to rule out survivorship bias.
- **Realized 12-Month Return Metrics:**
  $$R_{i, t \to t+1} = \ln\!\left(\frac{V_{i, t+1}}{V_{i, t}}\right) = Y_{i, t+1} - Y_{i, t}, \qquad r_{i, t \to t+1}^{\%} = \frac{V_{i, t+1} - V_{i, t}}{V_{i, t}} \times 100\%$$

### 5.3 Out-of-Time Scoring & Statistical Hypothesis Testing Suite

For each origin season $t$, fit our winning GBDT pipeline using **5-Fold Stratified Cross-Validation strictly within season $t$** (and additionally test pure rolling temporal training: train on season $t-1$, predict season $t$!) to obtain strictly out-of-sample anomaly scores $\text{Fark}_{i,t} = \hat{Y}_{i,t}^{\text{OOF}} - \ln(V_{i,t})$.

Execute **four complementary empirical validation tests** (reported both pooled across $t \in \{2021, 2022, 2023\}$ with season fixed effects AND separately per individual season):

1. **Bucket Comparison Tests (Undervalued vs. Fairly Valued vs. Overvalued):**
   - Primary economic buckets: **Undervalued** ($\text{Fark}_{i,t} > +0.25$, $\approx > +28\%$), **Fairly Valued** ($|\text{Fark}_{i,t}| \le 0.25$), **Overvalued** ($\text{Fark}_{i,t} < -0.25$, $\approx < -22\%$); plus **Top Quintile ($Q_5$) vs. Bottom Quintile ($Q_1$)** symmetry check.
   - **Mann–Whitney $U$ Test** ($H_0: P(R_{\text{under}} > R_{\text{over}}) = 0.5$ vs. $H_1: > 0.5$ and two-sided).
   - **Welch's Unequal-Variance Two-Sample $t$-Test** on mean log-returns $\bar{R}_{\text{under}} - \bar{R}_{\text{over}}$.
   - **Effect Sizes with 1,000-Bootstrap 95% CIs:**
     - **Hedges' $g$ / Cohen's $d$:** $d = \frac{\bar{R}_{\text{under}} - \bar{R}_{\text{over}}}{s_{\text{pooled}}}$
     - **Cliff's Delta ($\delta_{\text{Cliff}} \in [-1, 1]$):** $\delta_{\text{Cliff}} = \frac{2U}{n_1 n_2} - 1$ (non-parametric dominance probability; thresholds: $|0.147|$ small, $|0.33|$ medium, $|0.474|$ large).

2. **Decile Monotonicity Test:**
   - Sort players into 10 equal-sized deciles $d \in \{1,\dots,10\}$ of $\text{Fark}_{i,t}$ (Decile 1 = most overvalued, Decile 10 = most undervalued).
   - Compute decile mean $\bar{R}_d$ and median $\tilde{R}_d$ realized 12-month log-returns.
   - Formally test strict upward monotonicity via **Spearman rank correlation $\rho_S(d, \bar{R}_d)$** (and player-level $\rho_S(\text{Fark}_{i,t}, R_{i,t\to t+1})$) plus the **Jonckheere–Terpstra ordered-alternatives trend test** ($p < 0.01$).

3. **Conditional Convergence Regression (Ruling Out Age & Mean-Reversion Confounding):**
   $$R_{i, t \to t+1} = \alpha_t + \beta_1 \text{Fark}_{i,t} + \gamma_1 \text{Age}_{i,t} + \gamma_2 \text{Age}_{i,t}^2 + \gamma_3 \ln(V_{i,t}) + \mathbf{\theta}^\top \mathbf{D}_{\text{pos, league}} + u_{i, t+1}$$
   estimated via OLS with **player-clustered / club-clustered HC3 standard errors**.
   - **Critical Identification:** Because $\ln(V_{i,t})$ and quadratic age are explicitly controlled, $\hat{\beta}_1 > 0$ ($p < 0.001$) proves that fundamental performance-based mispricing $\text{Fark}_{i,t}$ predicts future market revaluation **above and beyond** youth appreciation and mechanical regression to the mean! Moreover, $\hat{\beta}_1 \in (0, 1)$ has a direct econometric interpretation as the **annual error-correction speed** (fraction of initial valuation gap closed by the market within 12 months).

4. **Long–Short Moneyball Portfolio Economic Spread:**
   - Report equal-weighted and value-weighted 12-month realized Euro return spread $r_{\text{LS}, t} = r_{Q_5, t} - r_{Q_1, t}$ and hit rate ($\mathbb{P}(V_{i,t+1} > V_{i,t})$) across each season $t \in \{2021, 2022, 2023\}$.

---

## 6. SHAP Explainability & Exact Additivity Audit Protocol

### 6.1 Exact TreeExplainer & Out-Of-Fold Attribution Integrity

Following Lundberg and Lee (2017) and Lundberg et al. (2020), we compute exact Shapley attributions using `shap.TreeExplainer` for the winning GBDT model (or convex GBDT ensemble via linear combination of per-model exact TreeSHAP values):

- **Primary Perturbation Mode:** `feature_perturbation="tree_path_dependent"` (exact polynomial-time conditional expectations respecting tree structure).
- **Correlated-Feature Sensitivity Audit:** On a stratified 500-player audit sample, cross-check global rank correlation against `feature_perturbation="interventional"` (with 200-player background sample from $D_{\text{train}}$) to verify that high collinearity among scouting sub-attributes does not distort top-10 feature rankings.
- **Zero In-Sample Attribution Bias:** Local SHAP values $\phi_{i,j}$ for test players $i \in D_{\text{test}}$ come from the model trained strictly on $D_{\text{train}}$; full-pool UI local SHAP values come from the player's strictly Out-Of-Fold cross-fitted model $\hat{f}^{(-k_{10}(i))}$.

### 6.2 Mandatory Exact Additivity Audit (Automated Unit-Test Gate)

For every observation $i \in \{1, \dots, N\}$, exact Shapley efficiency must hold to machine precision:

$$\max_{i=1,\dots,N} \left| \phi_{i,0} + \sum_{j=1}^p \phi_{i,j} - \hat{Y}_i \right| < 10^{-6}$$

where $\phi_{i,0} = \mathbb{E}[\hat{f}(X)]$ is the fold baseline expected log market value. Any violation aborts pipeline serialization and raises an automated test failure.

### 6.3 Global, 4-Position Stratified & Domain-Block SHAP Importance

1. **Global Importance & Directionality:**
   $$I_j = \frac{1}{N} \sum_{i=1}^N |\phi_{i,j}|, \qquad \rho_{\text{dir}, j} = \text{corr}_S\!\left(X_{i,j}, \, \phi_{i,j}\right)$$
2. **4-Position Stratified SHAP Importance (`GK`, `DEF`, `MID`, `FWD` — TÜBİTAK Proposal Objective):**
   For each primary position set $S_p$ ($p \in \{\text{GK}, \text{DEF}, \text{MID}, \text{FWD}\}$):
   $$I_j^{(p)} = \frac{1}{|S_p|} \sum_{i \in S_p} |\phi_{i,j}|, \qquad \tilde{I}_j^{(p)} = \frac{I_j^{(p)}}{\sum_{k=1}^p I_k^{(p)}} \times 100\%$$
   To formally test whether valuation drivers differ statistically across positions (e.g., finishing/xG dominating `FWD` vs. defensive awareness/interceptions/height in `DEF` vs. reflexes/positioning in `GK`), compute Kruskal–Wallis tests on $|\phi_{i,j}|$ across the 4 positions and pairwise rank-order correlations of top-15 feature importances.
3. **Domain-Block Exact Group SHAP Aggregation:**
   By Shapley additivity, grouping correlated sub-features into 6 economic pillars $\mathcal{B}_1, \dots, \mathcal{B}_6$ (*Age & Career Trajectory*, *On-Pitch Scoring & Creation*, *Progression & Defensive Work*, *Technical & Physical Scouting Profile*, *League & Competitive Context*, *Contract & International Pedigree*) via $\Phi_{i, \mathcal{B}_m} = \sum_{j \in \mathcal{B}_m} \phi_{i,j}$ is **mathematically exact** and eliminates collinearity splitting across correlated FIFA sub-attributes!

### 6.4 Exact Euro-Scale Local SHAP Decomposition (LMDI Log-Bridge)

Because $\hat{Y}_i = \phi_{i,0} + \sum_{j=1}^p \phi_{i,j}$ is additive in log-space whereas Euro fair value is exponential ($\hat{V}_i = \hat{\phi}_{\text{Duan}} \exp(\hat{Y}_i)$ with baseline $V_{\text{base}} = \hat{\phi}_{\text{Duan}} \exp(\phi_{i,0})$), we provide two mathematically exact Euro interpretations for every player waterfall chart in the paper and Streamlit UI:

1. **Exact Multiplicative Valuation Lift:**
   $$\hat{V}_i = V_{\text{base}} \cdot \prod_{j=1}^p \exp(\phi_{i,j}), \qquad \text{Lift}_{i,j}^{\%} = \left(\exp(\phi_{i,j}) - 1\right) \times 100\%$$

2. **Exact Additive Euro-Impact Decomposition (Logarithmic Mean Divisia Index — LMDI Bridge):**
   $$\phi_{i,j}^{(\text{EUR})} = L\!\left(\hat{V}_i, V_{\text{base}}\right) \cdot \phi_{i,j}, \qquad \text{where } L(a, b) = \begin{cases} \dfrac{a - b}{\ln(a) - \ln(b)} = \dfrac{\hat{V}_i - V_{\text{base}}}{\hat{Y}_i - \phi_{i,0}}, & \text{if } |\hat{Y}_i - \phi_{i,0}| > 10^{-8} \\[10pt] V_{\text{base}}, & \text{if } |\hat{Y}_i - \phi_{i,0}| \le 10^{-8} \end{cases}$$

   **Mathematical Properties Verified Automatically:**
   - **Exact Euro Additivity:** $\sum_{j=1}^p \phi_{i,j}^{(\text{EUR})} = L(\hat{V}_i, V_{\text{base}}) \sum_{j=1}^p \phi_{i,j} = \frac{\hat{V}_i - V_{\text{base}}}{\hat{Y}_i - \phi_{i,0}} (\hat{Y}_i - \phi_{i,0}) = \hat{V}_i - V_{\text{base}}$ identically (exact zero residual, audit gate $< €1.00$!).
   - **Strict Sign Consistency:** Because the logarithmic mean $L(a,b) > 0$ for all $a,b > 0$, $\text{sgn}(\phi_{i,j}^{(\text{EUR})}) \equiv \text{sgn}(\phi_{i,j})$ always.
   - **Smoothness & Path-Independence:** Continuous at the $\hat{Y}_i = \phi_{i,0}$ singularity via $\lim_{a \to b} L(a,b) = b$.
   - **Monte-Carlo Exponential Shapley Cross-Check:** On 50 stratified audit players, verify correlation ($r > 0.98$) between LMDI $\phi_{i,j}^{(\text{EUR})}$ and permutation Shapley values computed directly on the exponentiated payoff $v(S) = \hat{\phi}_{\text{Duan}} \exp(\hat{Y}(S))$.

---

## 7. Binding Feature Contract with Stage 1 Engineering ETL (`src/data/`)

This section specifies the exact data interface between Engineering (`src/data/`) and Statistics (`src/models/`). All datasets must be serialized as Apache Parquet (`.parquet`) with deterministic schemas and accompanying SHA-256 provenance manifests.

### 7.1 Required Input Datasets from Stage 1 ETL

| Artifact Path | Description | Primary Key |
| :--- | :--- | :--- |
| `data/processed/players_master_900min.parquet` | Primary modeling cohort ($\ge 900$ min, Big-5 + Süper Lig) | `player_id` (unique) |
| `data/processed/players_master_500min.parquet` | Sensitivity cohort ($\ge 500$ min, Big-5 + Süper Lig) | `player_id` (unique) |
| `data/processed/temporal_backtest_panel.parquet` | Strictly causal multi-season panel ($t \in \{2021, 2022, 2023\}$) with $V_{i,t}$ & realized $V_{i,t+1}$ | `(player_id, season_t)` |
| `data/processed/etl_audit_summary.json` | RapidFuzz match scores, attrition counts, source coverage per league | — |

### 7.2 Column-by-Column Feature Contract (`players_master_*.parquet`)

#### Block A — Metadata & Audit Columns (NEVER Entered into Model $\mathbf{X}$)
- `player_id` (`int64`), `player_name` (`str`), `club_id` (`int64`), `club_name` (`str`), `league_name` (`str`), `season` (`str`), `valuation_date` (`date`, anchored to $t_0$), `image_url` (`str`), `sofifa_match_score` (`float`, RapidFuzz $\ge 90.0$ or NaN), `perf_match_score` (`float`), `has_sofifa` (`bool`), `has_fbref_advanced` (`bool`).

#### Block B — Target & Downstream Financial/ILP Columns (NEVER Entered into Model $\mathbf{X}$)
- `market_value_eur` (`float64`, strictly $\ge 50{,}000$ for modeling rows),
- `log_market_value` (`float64`, $\ln(\text{market\_value\_eur})$),
- `annual_wage_eur` (`float64`, real or domain-calibrated estimate for 0-1 ILP wage-inclusive option, accompanied by `wage_source_flag` $\in \{\text{reported}, \text{estimated}\}$ — **NEVER used as a valuation predictor $X$!**),
- `is_foreign_tr1` (`int8`, $1$ if `nationality != "Turkey"`, $0$ otherwise, for TFF foreign quota constraint),
- `perf_score_0_100` (`float64`, Football Expert's position-calibrated performance index for 0-1 ILP Mode B — computed exclusively from raw performance metrics and audited for transparency).

#### Block C — Mandatory Tier-1 Predictor Features (Observed Across ALL 6 Leagues: Big-5 + TR1)
1. **Demographics & Physical (`Transfermarkt` + `SoFIFA`):**
   - `age` (`float32`, exact fractional years at $t_0 = (\text{valuation\_date} - \text{date\_of\_birth})/365.25$),
   - `height_cm` (`float32`), `weight_kg` (`float32`, from SoFIFA if matched),
   - `foot` (`category`: `right`, `left`, `both`),
   - `position_group` (`category`: `GK`, `DEF`, `MID`, `FWD`),
   - `sub_position` (`category`: e.g., `Centre-Back`, `Left-Back`, `Defensive Midfield`, `Central Midfield`, `Attacking Midfield`, `Left Winger`, `Right Winger`, `Centre-Forward`, `Goalkeeper`),
   - `nationality` (`category`) + `is_top10_fifa_nation` (`int8`) + `confederation` (`category`: `UEFA`, `CONMEBOL`, `CAF`, `CONCACAF`, `AFC`, `OFC`).
2. **Contractual & International Pedigree (`Transfermarkt`):**
   - `contract_months_remaining` (`float32`, strictly computed as $(\text{contract\_expiration\_date} - t_0)/30.44$, clipped to $[0, 72]$, NaN if missing — **NEVER computed against `datetime.today()`!**),
   - `international_caps` (`float32`), `international_goals` (`float32`), `is_senior_international` (`int8`).
3. **League & Non-Monetary Club Competitive Context (`Transfermarkt games.csv.gz` + `clubs.csv.gz`):**
   - `league_id` (`category`: `GB1`, `ES1`, `L1`, `IT1`, `FR1`, `TR1`),
   - `league_uefa_coef` (`float32`, exogenous 5-year UEFA country association coefficient at $t_0$),
   - `club_points_per_game` (`float32`, derived from season $t$ `games.csv.gz`),
   - `club_goal_diff_per_game` (`float32`, derived from season $t$ `games.csv.gz`),
   - `club_league_rank_pct` (`float32`, normalized standing $0\text{–}1$ in domestic league),
   - `club_ucl_matches` (`int16`), `club_uel_uecl_matches` (`int16`),
   - `club_stadium_seats` (`float32`, structural club commercial scale proxy—strictly non-valuation!),
   - `club_loo_avg_ovr` (`float32`, **Leave-One-Out** mean SoFIFA `OVR` of player $i$'s club teammates, strictly excluding player $i$).
4. **Core On-Pitch Performance — 100% 6-League Coverage (`Transfermarkt appearances.csv.gz` + `games.csv.gz`):**
   - `minutes_played` (`int32`), `log_minutes_played` (`float32`), `appearances` (`int16`), `minutes_per_appearance` (`float32`), `team_minutes_share` (`float32`, fraction of club's total season minutes played),
   - `goals_per90` (`float32`), `assists_per90` (`float32`), `goal_contrib_per90` (`float32`),
   - `yellow_cards_per90` (`float32`), `red_cards_per90` (`float32`),
   - `ucl_minutes` (`int32`), `uel_uecl_minutes` (`int32`), `european_goal_contrib_per90` (`float32`),
   - `win_rate_played` (`float32`), `team_goals_for_on_pitch_per90` (`float32`), `team_goals_against_on_pitch_per90` (`float32`), `on_pitch_goal_diff_per90` (`float32`), `clean_sheet_rate_played` (`float32`),
   - **Trailing Momentum (Season $t-1$ Lags from `appearances.csv.gz`):** `prev_season_minutes`, `prev_season_goal_contrib_per90`, `yoy_minutes_ratio`.
5. **Scouting & Technical/Physical Profile (`SoFIFA FC25`, normalized snake_case):**
   - Headline ratings: `ovr`, `pac`, `sho`, `pas`, `dri`, `def_rating`, `phy`, `weak_foot` (1–5), `skill_moves` (1–5), `alt_positions_count` (tactical versatility count from `Alternative positions`),
   - 29 Outfield Sub-Attributes: `acceleration`, `sprint_speed`, `positioning`, `finishing`, `shot_power`, `long_shots`, `volleys`, `penalties`, `vision`, `crossing`, `free_kick_accuracy`, `short_passing`, `long_passing`, `curve`, `dribbling`, `agility`, `balance`, `reactions`, `ball_control`, `composure`, `interceptions`, `heading_accuracy`, `def_awareness`, `standing_tackle`, `sliding_tackle`, `jumping`, `stamina`, `strength`, `aggression`,
   - 5 Goalkeeper Sub-Attributes: `gk_diving`, `gk_handling`, `gk_kicking`, `gk_positioning`, `gk_reflexes`.

#### Block D — Desired Tier-2 Advanced On-Pitch Metrics (FBref / Understat / StatsBomb — Graceful Inclusion Protocol)
Whenever Engineering successfully acquires real open-source FBref / Understat / StatsBomb tables in Phase 1, provide the following per-90 features (strictly **real observed values only—zero synthetic fabrication!**):
- `xg_per90`, `npxg_per90`, `xa_per90`, `xg_plus_xa_per90`, `shots_per90`, `shots_on_target_per90`, `progressive_passes_per90`, `progressive_carries_per90`, `passes_into_final_third_per90`, `key_passes_per90`, `pass_completion_pct`, `tackles_won_per90`, `interceptions_fbref_per90`, `blocks_per90`, `clearances_per90`, `aerials_won_pct`, `recoveries_per90`, `duels_won_pct`, `gk_save_pct`, `gk_psxg_minus_ga_per90`.
- **Coverage Rule:** If Tier-2 coverage exceeds $\ge 60\%$ across all 6 leagues, integrate directly into the primary model (with MAR imputation benchmarked in §1.3). If Tier-2 is available for Big-5 only (missing in `TR1`), retain Block C as the **Unified 6-League Valuation Model** (preventing Big-5/Süper Lig structural bias) and estimate a dedicated **Big-5 Advanced Event-Data Enrichment Model** in `analysis/` to quantify exact $\Delta R^2$ and `xG + xA` SHAP impact!

#### Block E — Hard-Banned Leakage Columns (Automated Pipeline Rejection Gate)
The modeling loader in `src/models/` will enforce an explicit `FORBIDDEN_LEAKAGE_COLS` assertion raising `ValueError` if ANY of the following appear in $\mathbf{X}$:
- `highest_market_value_in_eur`, `market_value_in_eur`, `market_value_eur`, `log_market_value`,
- `transfer_fee`, `annual_wage_eur`, `total_market_value` (raw non-LOO club market value), `net_transfer_record`,
- Third-party pre-derived SoFIFA target/ranking composites: `Value_Score`, `Hidden_Gem_Index`, `Performance_vs_Rating`, `Quadrant`, `Rank`, `Rating_Tier`, `Position_Performance_Index`, `League_Bonus`, `Age_Category`,
- Any future-dated attribute ($> t_0$) in the temporal backtest panel.

### 7.3 Stage 2 Output Handoff Contract (`data/processed/players_scored_for_ilp.parquet`)

Once Stage 2 completes, Statistics delivers a single verified scored table consumed identically by Stage 3 (0-1 ILP Optimizer), Stage 4 (Streamlit UI), and the Final Scientific Paper:
- Keys & Metadata: `player_id`, `player_name`, `club_name`, `league_id`, `position_group`, `sub_position`, `age`, `is_foreign_tr1`, `market_value_eur`, `annual_wage_eur`, `perf_score_0_100`, `xg_plus_xa_per90` (or `goal_contrib_per90` fallback flag),
- Valuation Predictions (Strictly 10-Fold OOF): `pred_log_value_oof`, `fair_value_eur_median`, `fair_value_eur_duan`, `duan_smearing_factor`,
- Anomaly Metrics: `fark_log`, `delta_v_eur`, `pct_mispricing`, `anomaly_zscore`, `anomaly_tier`,
- Uncertainty & Statistical Significance: `conformal_low_90_eur`, `conformal_high_90_eur`, `is_conformal_undervalued`, `is_conformal_overvalued`,
- Local Explainability: `shap_base_log`, `shap_base_eur`, `shap_top5_pos_json`, `shap_top5_neg_json`, `shap_block_eur_json` (exact LMDI Euro decomposition summing to `fair_value_eur_duan - shap_base_eur`).

---

## 8. Reproducible Publication Artifacts Registry

All figures (300 DPI, vector-crisp typography, colorblind-safe Okabe–Ito / Viridis academic palette) and machine-readable tables will be generated deterministically by `src/models/` and `analysis/` so the scientific manuscript (`reports/bilimsel_makale.md`) and Streamlit dashboard cite identical numbers.

### Planned Figures (`reports/figures/`)
1. `fig01_target_distribution_log_transform.png` — Raw Euro $V_i$ vs. $Y_i = \ln(V_i)$ histograms, KDE, Q-Q plots & Box–Cox profile ($\hat{\lambda}_{\text{MLE}}$).
2. `fig02_imputation_benchmark.png` — Controlled 10% masked-entry RMSE/MAE & KS preservation across Median, KNN ($k=3,5,7,11$), MICE-BayesianRidge, and MICE-ExtraTrees (MCAR & Block-MAR).
3. `fig03_model_ladder_comparison.png` — Holdout Test $R^2$, Log-RMSE, Euro-MdAPE with 1,000-Bootstrap 95% CIs across OLS, Ridge, Lasso, ElasticNet, CatBoost, XGBoost, LightGBM, and Convex Stacking Ensemble (with $R^2 = 0.80$ threshold line).
4. `fig04_duan_smearing_and_calibration.png` — Naive $\exp(\hat{Y})$ vs. Duan Smearing calibration across 10 Market-Value Deciles and 6 Leagues (showing elimination of Jensen downward bias).
5. `fig05_residual_diagnostics_and_conformal.png` — Test Actual vs. Predicted scatter, Residual-vs-Fitted heteroscedasticity plot, and 90% Conformal Prediction bands with highlighted statistical anomalies.
6. `fig06_temporal_moneyball_backtest.png` — Out-of-time 12-month realized market value growth ($R_{i,t\to t+1}$) across Anomaly Deciles 1–10 (monotonicity curve + Undervalued vs. Overvalued violin/CI plot + Cliff's $\delta$ / $\hat{\beta}_1$ convergence annotation).
7. `fig07_shap_global_beeswarm.png` — Global TreeSHAP summary beeswarm & domain-block variance contribution chart.
8. `fig08_shap_4position_stratified.png` — 4-Panel Position-Stratified SHAP Importance (`GK`, `DEF`, `MID`, `FWD`) directly fulfilling the TÜBİTAK proposal objective.
9. `fig09_case_studies_lmdi_waterfall.png` — Local LMDI Euro-SHAP waterfalls for benchmark case studies (e.g., Jack Grealish, Cengiz Ünder, Youssef En-Nesyri, and top discovered Süper Lig & Big-5 Moneyball gems).

### Planned Structured Tables (`reports/tables/`)
1. `tbl01_cohort_attrition_and_descriptives.csv` — Sample CONSORT counts, league/position breakdown, pre/post-log skewness, kurtosis, JB, Box–Cox $\hat{\lambda}$.
2. `tbl02_missingness_and_imputation_benchmark.csv` — Missingness audit + masked-entry RMSE/MAE/KS benchmark across all candidate imputers.
3. `tbl03_model_performance_bootstrap_ci.csv` — Full Model Ladder holdout metrics (Log & Euro space) with 1,000-Bootstrap 95% CIs + Ablation A–D results.
4. `tbl04_pairwise_significance_wilcoxon_dm.csv` — Pairwise Wilcoxon signed-rank & HLN Diebold–Mariano test statistics with Holm–Bonferroni adjusted $p$-values.
5. `tbl05_duan_smearing_and_subgroup_calibration.csv` — Naive vs. Normal vs. Global Duan vs. Heteroscedastic Duan calibration across deciles, leagues, and positions.
6. `tbl06_residual_diagnostics_and_conformal_audit.csv` — Breusch–Pagan, White, Shapiro–Wilk, JB, and 90% Conformal empirical coverage & width by subgroup.
7. `tbl07_temporal_moneyball_backtest_results.csv` — Mann–Whitney $U$, Welch $t$, Cohen's $d$, Cliff's $\delta$, Decile Spearman $\rho$, and conditional convergence regression ($\hat{\beta}_1$, clustered SE) across seasons $t \in \{2021, 2022, 2023\}$.
8. `tbl08_shap_4position_importance.csv` — Exact TreeSHAP mean $|\phi|$ and normalized `%` shares per feature and economic block across `GK`, `DEF`, `MID`, `FWD` + additivity audit max error.
9. `tbl09_top_moneyball_opportunities_and_overvalued.csv` — Top 25 Undervalued & Top 25 Overvalued players (Big-5 & Süper Lig) with OOF fair values, 90% conformal bands, $z$-scores, and top LMDI Euro-SHAP drivers.

---

## References (Methodological Foundations)

- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *Proceedings of the 25th ACM SIGKDD*, 2623–2631.
- Ang, B. W. (2004). Decomposition analysis for policymaking in energy: Which is the preferred method? *Energy Policy*, 32(9), 1131–1139. *(LMDI exact logarithmic bridge).*
- Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2021). Predictive inference with the jackknife+. *The Annals of Statistics*, 49(1), 486–507.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD*, 785–794.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Duan, N. (1983). Smearing estimate: A nonparametric retransformation method. *Journal of the American Statistical Association*, 78(383), 605–610.
- Elmachtoub, A. N., & Grigas, P. (2022). Smart "Predict, then Optimize". *Management Science*, 68(1), 9–26.
- Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281–291.
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*, 30, 3146–3154.
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-free predictive inference for regression. *Journal of the American Statistical Association*, 113(523), 1094–1111.
- Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. *NeurIPS*, 30, 4765–4774.
- Manning, W. G. (1998). The logged dependent variable, heteroscedasticity, and the retransformation problem. *Journal of Health Economics*, 17(3), 283–295.
- Müller, O., Simons, A., & Weinmann, M. (2017). Beyond crowd judgments: Data-driven estimation of market value in association football. *European Journal of Operational Research*, 263(2), 611–624.
- Prokhorenkova, L., et al. (2018). CatBoost: Unbiased boosting with categorical features. *NeurIPS*, 31, 6638–6648.
