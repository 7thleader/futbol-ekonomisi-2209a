# Phase 1 Engineering Report — Stage 1 Real Data ETL & RapidFuzz Entity Resolution

**Document ID:** `ENG-DATA-001` (Gate 1 Evidence Package)  
**Owner:** Lead Software, Data & Optimization Systems Engineer (`software_engineer`)  
**Code Package:** `src/data/` (`config.py`, `normalization.py`, `matching.py`, `features.py`, `build_dataset.py`)  
**Runtime Verified:** Python `3.12.13` (`.venv`), `pytest 9.2.0` — **8 / 8 PASS (2.72s)**

---

## 1. Real Open-Source Data Integration & Risk-1 B-Plan Resolution

All three raw data layers are locally cached under `data/raw/` with zero synthetic data:
1. **Transfermarkt R2 (`data/raw/transfermarkt/*.csv.gz`, 7 relational tables):** Backbone for `season == 2024` (2024–25 completed season, snapshot cutoff `2025-06-30`), covering all 6 target leagues (`GB1`, `ES1`, `L1`, `IT1`, `FR1`, `TR1`), plus UEFA competitions (`CL`, `EL`, `UCOL`), prior-season (`2023–24`) trailing momentum lags, historical valuations (`2021–2023` temporal backtest panel), and post-`2026-01-01` forward valuations (`88.37%` tracked).
2. **Full EA Sports FC 25 / SoFIFA (`data/raw/sofifa/fc25_rec__new-data__male_players.csv`):** **16,161 players × 58 columns**, including **1,816 Goalkeepers** (`GK Diving`..`GK Reflexes`) and **Trendyol Süper Lig** clubs, completely replacing the pre-processed leakage-prone CSV.
3. **Full FBref Big-5 2024–25 (`data/raw/fbref/fbref_big5_2024_2025.csv`):** **2,854 raw rows → 2,707 deduplicated unique players** (cleanly aggregating mid-season multi-club transfers and recomputing exact Per-90 rates & shooting/passing/aerial/GK percentages across 26 advanced metrics). For `TR1` Süper Lig where FBref is unavailable, Transfermarkt match-level aggregates (`team_goals_against_per90`, `clean_sheet_rate`, `team_ppm_with_player`, `minutes_availability_share`) + Full EA FC 25 attributes provide 100% coverage without discontinuity.

---

## 2. Cohort Attrition & Distributional Summary (`data/processed/`)

| Artifact | Rows | Columns | Target Raw Skew → Log Skew | Leagues |
| :--- | ---: | ---: | :---: | :--- |
| `players_master_900min.parquet` | **1,848** | 171 | `3.5227` → **`-0.2628`** | `IT1:339, ES1:338, GB1:318, TR1:300, FR1:279, L1:274` |
| `players_master_500min.parquet` | **2,229** | 171 | `3.7424` → **`-0.2269`** | `ES1:411, IT1:404, GB1:376, TR1:359, FR1:342, L1:337` |
| `temporal_backtest_panel.parquet` | **5,825** | 49 | Strictly causal (`t ∈ {2021,2022,2023}`) | `5,406 / 5,825` (**92.81%**) tracked at `t+1` |
| `case_studies_longitudinal.parquet` | **33** | 34 | 11 benchmark players × 3 seasons (`2023–25`) | Includes Grealish, Ünder, En-Nesyri + Süper Lig/Big-5 peers |

- **900-min Position Breakdown:** `DEF: 686`, `MID: 552`, `FWD: 468`, **`GK: 142`** (zero `Missing`).
- **900-min TFF & U23 Counts:** `114` Turkish domestic players (`is_turkish_domestic == 1`), `246` U23 players (`age_at_snapshot <= 23.0`).
- **Economic Validity Floor:** `100%` of modeling rows satisfy `market_value_eur >= €50,000` (36 rows with missing snapshot valuation excluded and logged in CONSORT attrition).

---

## 3. RapidFuzz (`>= 90%`) Entity Resolution Telemetry (900-min Primary Cohort)

Pure-stdlib Turkish/European NFKD normalization (`İ/ı/Ş/Ğ/Ç/Ö/Ü/Ø/Ł/Đ/ß`) + curated EA FC 25 unlicensed club aliases (`Lombardia FC` ↔ Inter, `Milano FC` ↔ AC Milan, `Bergamo Calcio` ↔ Atalanta, `Latium` ↔ Lazio, `OM` ↔ Marseille, `OL` ↔ Lyon) + multi-season transfer club history sets + global 1-to-1 bijection yielded:

| Source | Eligible (900m) | Matched | Match Rate | GK Match Rate | Mean Name Score | Mean Composite Score | Min Primary `token_sort` |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| **Full EA FC 25 (`fc25_rec`)** | 1,848 | **1,727** | **93.45%** | **97.89%** (139/142) | `99.97` | `99.89` | `90.91` |
| **FBref Big-5 2024–25** | 1,548 | **1,517** | **98.00%** | **99.14%** (115/116) | `99.91` | `99.97` | `90.91` |

- **League FC25 Match Rates (900m):** `GB1: 98.74%`, `L1: 97.81%`, `IT1: 94.69%`, `ES1: 94.67%`, `FR1: 94.27%`, `TR1: 80.33%`.
- **League FBref Match Rates (900m):** `FR1: 98.57%`, `L1: 98.54%`, `GB1: 98.43%`, `ES1: 97.93%`, `IT1: 96.76%`.
- **100-Row Stratified Audit Sample (`data/processed/entity_resolution_audit.csv`):** Oversampled 40 non-exact fuzzy/mononym edge cases + 60 stratified exact matches. Inspection confirmed **0 false positives (`0.0% <= 2.0%` Gate 1 limit)**.

---

## 4. Leakage Firewall & Performance Index Calibration

- **ML Feature Manifest (`dataset_summary.json`):** **134 ML features** (`127` numeric incl. `26` FBref advanced Per-90 metrics + `7` categorical). Zero columns from `LEAKAGE_BLACKLIST` (`market_value_eur`, `y_log_value`, `highest_market_value_in_eur`, `future_market_value_eur`, `annual_wage_eur`, `perf_score_0_100`, `perf_score_baseline_xg_xa`, `club_total_market_value`, SoFIFA derived indices) enter $\mathbf{X}$.
- **Auxiliary ILP Wage Proxy (`COND-G1-04`):** `annual_wage_eur` (`wage_source = "estimated_uefa_league_tier"`) is explicitly designated as **UEFA Lig-Bazlı Tahmini Brüt Yıllık Maaş Proksisi** — strictly blacklisted from Stage 2 valuation ML features and used exclusively as an optional Stage 3 ILP cost component ($V_i + W_i$ alongside transfer-only $V_i$).
- **Anchor-Calibrated `perf_score_0_100` (`COND-G1-05` synced):** Zero NaNs across all 1,848 / 2,229 players; balanced across positions (`GK: 60.38`, `DEF: 55.79`, `MID: 51.84`, `FWD: 50.28`; range `[15.0, 98.0]`), seamlessly unifying Tier-1 (FBref+FC25+TM) and Tier-2 (FC25+TM for Süper Lig).
- **Canva Slide 12 Case Studies Verified:**
  - `Jack Grealish (203460)`: `715` EPL mins in 2024–25 (`€28M`, in `500min` cohort; dropped from `€60M` in 2023–24 to `€20M` in 2025–26 at Everton).
  - `Cengiz Ünder (341647)`: `30` TR1 mins in 2024–25 (`€7.5M`, transparently excluded from `900m`/`500m`, full 2023–26 trajectory preserved in `case_studies_longitudinal.parquet`: `€14M → €7.5M → €4.0M`).
  - `Youssef En-Nesyri (433049)`: `2,002` TR1 mins, `20G + 6A` in 2024–25 (`€24M`, in BOTH `900m` & `500m`, `perf_score_0_100 = 85.67`, FC25 `OVR = 83`).
