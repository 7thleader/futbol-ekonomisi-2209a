# Software Architecture & Interface Contracts Specification

**Organization:** DEÜ Football Economics Labs (TÜBİTAK 2209-A)  
**Document ID:** `ENG-SPEC-001` (Phase 0 Deliverable)  
**Author:** Lead Software, Data & Optimization Systems Engineer  
**Runtime Target:** Python `3.12.13` (`futbol-ekonomisi-2209a\.venv\Scripts\python.exe`)  
**Status:** Active Architectural Contract (Stages 1–4)

---

## 1. Architectural Vision & End-to-End Predict-then-Optimize Pipeline

This specification defines the modular software architecture, data schemas, cross-team artifact contracts, mathematical solver interfaces, UI components, and verification matrix for the **TÜBİTAK 2209-A Football Economics Decision Support System**.

The architecture enforces three non-negotiable engineering invariants:
1. **Strict Stage Decoupling via Typed Artifacts:** Every stage (`src/data` → `src/models` → `src/optimization` → `app`) communicates exclusively through versioned Parquet and JSON contracts on disk.
2. **Zero Hardcoded Data & Zero Leakage:** No synthetic placeholders, hardcoded player metrics, or target-leaking columns may enter model training, optimization, or the Streamlit UI.
3. **Mathematical Determinism & Dual-Solver Parity:** Every 0-1 Integer Linear Programming (ILP) problem is solved via a unified facade supporting both **PuLP (CBC)** and **Google OR-Tools (SCIP / CBC)** with automated cross-solver equivalence verification and elastic slack fallback.

```mermaid
flowchart LR
    subgraph S0["Raw Open-Source Layer (data/raw/)"]
        TM["Transfermarkt R2<br/>7 relational CSV.GZ tables<br/>(Big-5 + TR1 Süper Lig)"]
        SF["EA FC 25 / SoFIFA<br/>14,345 players, 35+ attributes"]
        US["Understat / FBref<br/>xG, xA, progressive &<br/>defensive Per-90 stats"]
    end

    subgraph S1["Stage 1: ETL & Entity Resolution (src/data/)"]
        ER["RapidFuzz >=90%<br/>Turkish/EU NFKD Normalization<br/>+ Club/Age/Pos Cross-Check"]
        FE["Season 2024-25 Alignment<br/>Per-90, Contract, Wage,<br/>Leakage Guard, >=900 & >=500 min"]
    end

    subgraph A1["Processed Data Contracts (data/processed/)"]
        PM["players_master.parquet (>=900m)<br/>players_master_500min.parquet"]
        TEL["entity_resolution_telemetry.json"]
    end

    subgraph S2["Stage 2: Valuation ML & SHAP (src/models/)"]
        ML["Zero-Leakage 80/20 + 5-Fold CV<br/>KNN vs Iterative Imputer<br/>OLS/Ridge/Lasso/EN + CatBoost/XGB/LGBM<br/>Optuna HPO + Duan Smearing + Conformal"]
        SH["4-Position TreeSHAP<br/>+ Temporal 2024->2026 Backtest"]
    end

    subgraph A2["Model & XAI Contracts"]
        PS["players_scored.parquet<br/>shap_values.parquet"]
        MB["model_benchmarks.json<br/>temporal_backtest.json<br/>imputation_benchmark.json<br/>residuals_diagnostics.json"]
    end

    subgraph S3["Stage 3: 0-1 ILP Engine (src/optimization/)"]
        ILP["Dual-Solver 0-1 ILP Facade<br/>PuLP (CBC) + OR-Tools (SCIP)<br/>Mode A (Delta V) & Mode B (Composite P_i)<br/>2-Stage Elastic Slack + Greedy Baseline"]
        SEN["Pareto Budget & Weight/TFF<br/>Sensitivity Batch Runner"]
    end

    subgraph S4["Stage 4: Decision Support System (app/)"]
        UI["Streamlit Executive Dark UI (Slide 17)<br/>mplsoccer Tactical Pitch + Plotly Radar/SHAP<br/>4-Tab Research & Scouting Studio"]
    end

    TM & SF & US --> ER --> FE --> PM & TEL
    PM --> ML --> SH --> PS & MB
    PS --> ILP --> SEN
    PS & MB & ILP & SEN --> UI
```

---

## 2. Repository Directory Layout

The repository mirrors the four-stage structure specified in the TÜBİTAK 2209-A proposal while isolating raw provenance, derived artifacts, tests, scripts, academic reports, and organizational governance documents:

```text
futbol-ekonomisi-2209a/
├── pyproject.toml                         # Python 3.12 dependencies & pytest config
├── README.md                              # Setup, reproduction & launch guide
├── data/
│   ├── raw/                               # Immutable cached source downloads
│   │   ├── provenance_manifest.json       # SHA-256 hashes, timestamps, URLs
│   │   ├── transfermarkt/                 # 7 R2 tables (.csv.gz)
│   │   ├── sofifa/                        # EA FC 25 / SoFIFA attributes (.csv)
│   │   ├── understat/                     # Understat Big-5 xG/xA/xGChain (.csv/.json)
│   │   └── fbref/                         # FBref Big-5 & Süper Lig stats (.csv)
│   └── processed/                         # Stage 1 & Stage 2 canonical tabular outputs
│       ├── players_master.parquet         # Primary dataset (>= 900 min, 2024-25)
│       ├── players_master_500min.parquet  # Sensitivity dataset (>= 500 min, 2024-25)
│       ├── entity_resolution_telemetry.json
│       ├── entity_resolution_audit.csv    # Match scores & ambiguity flags
│       ├── players_scored.parquet         # Stage 2 OOF predictions + anomalies
│       └── shap_values.parquet            # Per-player local SHAP matrix
├── models_artifacts/                      # Serialized models & scientific benchmark JSONs
│   ├── champion_pipeline.joblib           # Serialized champion valuation pipeline
│   ├── feature_manifest.json              # Exact X feature list, categoricals, excluded leakage cols
│   ├── model_benchmarks.json              # CV/Test metrics, 95% CIs, Wilcoxon/DM tests, Optuna params
│   ├── imputation_benchmark.json          # KNNImputer vs IterativeImputer controlled benchmark
│   ├── residuals_diagnostics.json         # Duan smearing, normality, heteroscedasticity, conformal
│   ├── temporal_backtest.json             # 2024-25 anomaly -> 2025-26 value appreciation backtest
│   ├── shap_global_by_position.json       # Top-15 mean(|SHAP|) per GK/DEF/MID/FWD
│   └── optimization_benchmarks.json       # Precomputed Pareto frontier & ILP-vs-Greedy proofs
├── src/
│   ├── __init__.py
│   ├── data/                              # [Stage 1 — Software Engineer]
│   │   ├── __init__.py
│   │   ├── config.py                      # Constants, leagues, schemas, leakage blocklist
│   │   ├── fetchers.py                    # Rate-limited cached fetchers + B-Plan fallback loaders
│   │   ├── normalization.py               # Turkish/EU NFKD folding, club & position canonicalizers
│   │   ├── entity_resolution.py           # RapidFuzz >=90% blocking & composite validation engine
│   │   ├── features.py                    # Season 2024-25 aggregation, Per-90, contract, wage, perf index
│   │   └── pipeline.py                    # End-to-end ETL CLI & schema validator
│   ├── models/                            # [Stage 2 — Statistician]
│   │   ├── __init__.py
│   │   ├── preprocessing.py               # Leakage-safe pipelines, KNN vs Iterative imputer
│   │   ├── train_evaluate.py              # 80/20 + 5-Fold CV, Baselines + GBDTs + Optuna + Stacking
│   │   ├── diagnostics.py                 # Duan smearing, Bootstrap CI, Wilcoxon/DM, Conformal
│   │   ├── shap_analysis.py               # TreeSHAP global (4 positions) & local contributions
│   │   └── temporal_backtest.py           # Out-of-time 2024-25 -> 2025-26 Moneyball validation
│   └── optimization/                      # [Stage 3 — Software Engineer]
│       ├── __init__.py
│       ├── schemas.py                     # Pydantic v2 Request/Result/Slack/Parity contracts
│       ├── formations.py                  # Tactical blueprints, sub-pos compatibility, pitch (x,y)
│       ├── solvers.py                     # PuLP (CBC) & OR-Tools (SCIP/CBC) dual-solver engine
│       ├── heuristics.py                  # Greedy baseline comparator
│       └── sensitivity.py                 # Pareto budget frontier, w1/w2 & TFF quota batch runner
├── app/                                   # [Stage 4 — Software Engineer]
│   ├── main.py                            # Streamlit entry point, CSS theme, cached loaders
│   ├── theme.py                           # Canva Slide 17 color tokens & chart style helpers
│   ├── components/
│   │   ├── sidebar.py                     # Budget, formation, TFF, objective & pin controls
│   │   ├── pitch_viz.py                   # mplsoccer tactical pitch + player anomaly cards
│   │   └── charts.py                      # Plotly radar, SHAP waterfall, Pareto & backtest charts
│   └── views/
│       ├── tab_optimizer.py               # Tab 1: Optimum Kadro & Saha (Canva Slide 17)
│       ├── tab_scouting.py                # Tab 2: Finansal Anomali & Vaka Analizi
│       ├── tab_model_lab.py               # Tab 3: Model & SHAP Laboratuvarı
│       └── tab_sensitivity.py             # Tab 4: Duyarlılık & Pareto Analizi
├── scripts/                               # Reproducible CLI orchestration scripts
│   ├── fetch_real_datasets.py             # Raw dataset downloader with SHA-256 manifest
│   ├── run_stage1_etl.py                  # Executes src/data/pipeline.py
│   ├── run_stage2_models.py               # Executes src/models/ training & SHAP pipeline
│   └── run_stage3_benchmarks.py           # Precomputes Pareto & ILP-vs-Greedy benchmarks
├── analysis/                              # Exploratory & publication figure/table scripts
├── reports/
│   ├── figures/                           # 300-DPI publication figures
│   ├── tables/                            # Publication tables (CSV/LaTeX/Markdown)
│   ├── bilimsel_makale.md                 # Full academic paper (Markdown + LaTeX)
│   └── bilimsel_makale.docx               # Formatted Word manuscript
├── tests/                                 # Comprehensive pytest verification suite
│   ├── conftest.py
│   ├── test_data_pipeline.py
│   ├── test_model_artifacts.py
│   ├── test_optimization_engine.py
│   └── test_app_smoke.py
└── docs/
    ├── PROJECT_BRIEF.md
    └── company/
        ├── ceo/
        ├── statistician/
        ├── football_expert/
        └── engineering/
            └── 01_architecture_spec.md    # This specification
```

### Verified Installed Core Dependencies (`.venv`, Python 3.12.13)

| Layer | Libraries & Verified Versions |
| :--- | :--- |
| Data & ETL | `pandas 3.1.2`, `numpy 2.5.5`, `pyarrow 26.0.1`, `rapidfuzz 4.0.1`, `pydantic 2.14.4` |
| ML, Stats & XAI | `scikit-learn 1.10.0`, `scipy 1.18.1`, `statsmodels 0.15.0`, `catboost 1.2.10`, `xgboost 3.5.0`, `lightgbm 4.7.0`, `optuna 5.1.0`, `shap 0.54.1` |
| Optimization | `pulp 4.3.1` (CBC), `ortools 9.15.6755` (SCIP / CBC) |
| Visualization & UI | `streamlit 1.69.0`, `mplsoccer 1.8.2`, `matplotlib 3.11.2`, `plotly 7.2.0` |
| QA & Docs | `pytest 9.2.0`, `python-docx`, `openpyxl` |

> **Runtime Note:** `unidecode` is intentionally not installed; all Unicode diacritic and Turkish transliteration logic MUST use pure Python stdlib (`unicodedata` + deterministic lookup tables) to keep the ETL deterministic and dependency-light.

---

## 3. Stage 1 (`src/data/`) — ETL & RapidFuzz Entity Resolution Contract

### 3.1 Multi-Source Scope & Temporal Alignment

To guarantee **zero look-ahead bias**, cross-source consistency, and a true out-of-time Moneyball backtest, Stage 1 anchors the primary cross-section to the **2024–25 completed football season (`season == 2024`)** across **6 target leagues**:

| Canonical Code | League Name | Transfermarkt `competition_id` | EA FC 25 / SoFIFA `League` | Understat Slug |
| :--- | :--- | :--- | :--- | :--- |
| `GB1` | Premier League | `GB1` | `Premier League` | `EPL` |
| `ES1` | La Liga | `ES1` | `LALIGA EA SPORTS` | `La_liga` |
| `L1` | Bundesliga | `L1` | `Bundesliga` | `Bundesliga` |
| `IT1` | Serie A | `IT1` | `Serie A Enilive` | `Serie_A` |
| `FR1` | Ligue 1 | `FR1` | `Ligue 1 McDonald's` | `Ligue_1` |
| `TR1` | Trendyol Süper Lig | `TR1` | `Trendyol Süper Lig` | *(N/A — FBref/TM)* |

#### Source Integration Hierarchy & B-Plan Fallback Protocol
1. **Primary Backbone — Transfermarkt R2 (`data/raw/transfermarkt/*.csv.gz`, 7 relational tables):**
   - `players.csv.gz` (50,149 players): canonical identity (`player_id`), `date_of_birth`, `country_of_citizenship`, `position`, `sub_position`, `foot`, `height_in_cm`, `contract_expiration_date`, `international_caps`, `international_goals`, `image_url`.
   - `appearances.csv.gz` + `games.csv.gz`: exact **2024–25 season** (`season == 2024`) domestic league + UEFA (`CL`, `EL`, `UCOL`) minutes, appearances, starts proxy, goals, assists, yellow/red cards, team league rank/strength, goals conceded while on pitch (for GK/DEF defensive resilience), and 2024–25 club affiliation (`season_club_id`, `season_club_name`).
   - `player_valuations.csv.gz`:
     - **Reference Market Value ($V_{i,t}$):** latest valuation on or before **`2025-06-30`** (within `[2024-07-01, 2025-06-30]`), ensuring temporal synchronization with 2024–25 season performance and EA FC 25 attributes.
     - **Forward Valuation ($V_{i,t+1}$, Backtest-Only):** latest valuation strictly after **`2025-12-31`** (up to `2026-06-12` in R2) — stored strictly as `future_market_value_eur` and **permanently excluded from ML features**.
   - `clubs.csv.gz` & `transfers.csv.gz`: club squad market value (`club_total_market_value_eur`), club historical name/transfer graph (`club_history_set`) used for RapidFuzz club verification across transfers (e.g., Jack Grealish Manchester City → Everton, Cengiz Ünder Fenerbahçe → Beşiktaş).
2. **Scout & Technical Layer — EA FC 25 / SoFIFA (`data/raw/sofifa/processed__players_with_metrics.csv`, 14,345 players):**
   - Supplies `OVR`, 6 headline scores (`PAC`, `SHO`, `PAS`, `DRI`, `DEF`, `PHY`), **29 outfield granular attributes** (`Acceleration` through `Aggression`), **5 goalkeeper attributes** (`GK Diving` through `GK Reflexes`), `Weak foot`, `Skill moves`, `Alternative positions`, `Weight`, and `play style` count.
   - Covers all 6 target leagues including **Trendyol Süper Lig** (938 Süper Lig/Superliga rows; exact match on `League == "Trendyol Süper Lig"`).
   - **Mandatory Leakage Strip:** Pre-computed external indices (`Value_Score`, `Hidden_Gem_Index`, `Performance_vs_Rating`, `Quadrant`, `Rank`, `League_Bonus`, `Position_Performance_Index`, `Rating_Tier`, `Age_Category`) MUST be dropped immediately upon ingestion.
3. **Advanced On-Pitch Event Layer — Understat & FBref (`data/raw/understat/`, `data/raw/fbref/`):**
   - `src/data/fetchers.py` implements polite rate-limiting (`sleep >= 1.5s`), local disk caching, SHA-256 provenance updates, and **B-Plan open GitHub/mirror fallback loaders** (per TÜBİTAK Risk 1) when live scraping receives HTTP 403 / markup changes (e.g., Understat updated API/HTML parser + verified open GitHub mirrors for FBref 2024–25 Big-5 & Süper Lig tables).
   - Provides `xG`, `xA`, `npxG`, `xGChain`, `xGBuildup`, `key_passes`, `shots`, `progressive_passes`, `progressive_carries`, `passes_into_final_third`, `pressures_succ` / `tackles_interceptions`, `duels_won_pct`.
   - When an advanced source has partial league coverage (e.g., Understat covers Big-5 only; Süper Lig relies on FBref mirror + Transfermarkt + SoFIFA), missingness indicators (`has_understat`, `has_fbref`, `has_sofifa`) are recorded and missing numerical features are left as `NaN` for Stage 2's leakage-safe cross-validated imputer (`KNNImputer` vs `IterativeImputer`) — **never imputed globally in Stage 1**.

---

### 3.2 Text Normalization & RapidFuzz Entity Resolution Pipeline (`src/data/normalization.py`, `src/data/entity_resolution.py`)

#### Step A: Deterministic Turkish & European Text Normalization (`normalize_person_name`, `normalize_club_name`)
Because names cross Turkish, Slavic, Nordic, Iberian, and Germanic encodings (`Cengiz Ünder`, `İrfan Can Kahveci`, `Barış Alper Yılmaz`, `Çağlar Söyüncü`, `Łukasz Skorupski`, `Martin Ødegaard`, `Kylian Mbappé`, `Dušan Vlahović`):
1. **Explicit Pre-NFKD Transliteration Map:**
   ```python
   CHAR_TRANSLATION_TABLE = str.maketrans({
       "İ": "i", "I": "i", "ı": "i",
       "Ş": "s", "ş": "s", "Ğ": "g", "ğ": "g",
       "Ç": "c", "ç": "c", "Ö": "o", "ö": "o", "Ü": "u", "ü": "u",
       "Ø": "o", "ø": "o", "Æ": "ae", "æ": "ae", "Œ": "oe", "œ": "oe",
       "ß": "ss", "Ł": "l", "ł": "l", "Đ": "d", "đ": "d", "Ð": "d", "ð": "d",
       "Þ": "th", "þ": "th",
   })
   ```
2. Apply `.translate(CHAR_TRANSLATION_TABLE)` → `unicodedata.normalize("NFKD", s)` → strip combining marks (`unicodedata.category(c) != "Mn"`) → `.lower()` → replace hyphens/apostrophes (`En-Nesyri` → `en nesyri`) with single space → strip non-alphanumeric punctuation → collapse whitespace.
3. **Club Canonicalizer (`normalize_club_name`):** Applies the same transliteration, then strips standardized legal/sporting affixes (`fc`, `cf`, `sc`, `ac`, `as`, `ss`, `sv`, `vfb`, `vfl`, `sk`, `jk`, `fk`, `rc`, `rcd`, `ud`, `cd`, `ogc`, `osc`, `aj`, `rb`, `tsg`, `fsv`, `bsc`, `spor kulubu`, `jimnastik kulubu`, `futbol kulubu`, `1.`, `04`, `05`, `1899`, `1907`) and resolves a curated alias dictionary (e.g., `man utd` ↔ `manchester united`, `fenerbahce` ↔ `fenerbahce`, `besiktas` ↔ `besiktas`, `galatasaray` ↔ `galatasaray`, `psg` ↔ `paris saint germain`, `inter` ↔ `internazionale`, `wolves` ↔ `wolverhampton wanderers`).

#### Step B: Blocking, RapidFuzz `>= 90%` Gate & Composite Validation
For each target Transfermarkt player $p$ (backbone) matched against external source $S \in \{\text{SoFIFA}, \text{Understat}, \text{FBref}\}$:

1. **Candidate Blocking (Speed + Precision):**
   - Primary block: external candidates in the **same canonical league** OR with `|age_tm - age_ext| <= 1` (for sources carrying age) AND **compatible position group**:
     - `GK` ↔ `{GK}` only (strict hard block).
     - `DEF` ↔ `{DEF, MID}` (allows wingbacks/defensive midfield hybrids).
     - `MID` ↔ `{DEF, MID, FWD}` (allows wingers/box-to-box/AMs).
     - `FWD` ↔ `{MID, FWD}` (allows wide forwards/second strikers).
   - Global club-transfer fallback block: if no candidate passes in the same league (e.g., player transferred out of/into the league between snapshot dates), widen league block while tightening age (`<= 1`) and name (`>= 92`).
2. **Primary Fuzzy Similarity Gate (TÜBİTAK Requirement):**
   - Compute `s_name = max(fuzz.token_sort_ratio(norm_p, norm_c), fuzz.ratio(norm_p, norm_c))`.
   - **Hard Gate:** `s_name >= 90.0` (strictly enforced as primary threshold).
   - *Mononym / Compound-Name Audit Rule (Explicit Tier):* For known abbreviated football names (e.g., `Vinícius Júnior` vs `Vini Jr.` or single-token mononyms like `Rodri` vs `Rodrigo Hernández`), an explicit optional secondary alias/token-set rule (`token_set_ratio >= 92.0` **ONLY IF** exact club match `s_club >= 90.0` AND `|age_diff| <= 1` AND compatible position) may fire, tagged explicitly as `match_tier = "alias_club_age_verified"` in telemetry so reviewers can inspect and verify 100% of non-`token_sort >= 90` resolutions.
3. **Composite Validation Score ($S_{\text{comp}} \in [0, 100]$):**
   $$S_{\text{comp}}(p, c) = 0.55 \cdot S_{\text{name}} + 0.25 \cdot S_{\text{club}} + 0.10 \cdot S_{\text{age}} + 0.10 \cdot S_{\text{pos}}$$
   - $S_{\text{club}}$: maximum `fuzz.token_set_ratio` between `norm_club(c)` and the player's **club history set** $\mathcal{C}_p = \{\text{season\_2024\_club}, \text{current\_club}, \text{recent\_transfer\_clubs}\}$.
   - $S_{\text{age}}$: `100.0` if `|age_diff| == 0`, `80.0` if `|age_diff| == 1`, `0.0` if `|age_diff| > 1` (rejected unless no age column in source, in which case weight redistributes proportionally to name `0.62`, club `0.28`, position `0.10`).
   - $S_{\text{pos}}$: `100.0` if exact `position_group` match, `60.0` if adjacent hybrid compatibility, `0.0` otherwise.
   - **Nationality Tie-Breaker:** If two candidates for $p$ fall within `2.0` composite points, a `country_of_citizenship` match breaks the tie; remaining ties flag `is_ambiguous = True`.
   - **Acceptance Floor:** Candidate must pass `s_name >= 90.0` (or `alias_club_age_verified`), `|age_diff| <= 1` (when age present), compatible position, AND `S_comp >= 85.0` (or `>= 90.0` when club differs due to unrecorded transfer).
4. **Global 1-to-1 Bijection Enforcement:**
   - All passing `(tm_player_id, ext_row_id, S_comp)` edges are sorted descending by `S_comp` (tie-broken by `S_name`, then `S_club`) and assigned greedily 1-to-1 so no two Transfermarkt players ever inherit the same SoFIFA/Understat/FBref profile.
5. **Mandatory Telemetry Contract (`data/processed/entity_resolution_telemetry.json`):**
   ```json
   {
     "generated_at_utc": "ISO-8601",
     "reference_season": 2024,
     "backbone_players_900min": 2150,
     "sources": {
       "sofifa_fc25": {
         "matched_count": 2040,
         "match_rate_pct": 94.88,
         "tier_counts": {
           "exact_norm": 1820,
           "rapidfuzz_90plus_club_verified": 175,
           "rapidfuzz_90plus_age_pos_verified": 35,
           "alias_club_age_verified": 10
         },
         "mean_name_score": 98.9,
         "min_accepted_name_score": 90.0,
         "ambiguous_resolved_count": 12,
         "unmatched_count": 110,
         "match_rate_by_league": {"GB1": 97.2, "ES1": 96.4, "L1": 95.8, "IT1": 95.1, "FR1": 94.6, "TR1": 90.5}
       },
       "understat": { "...": "..." },
       "fbref": { "...": "..." }
     }
   }
   ```
   Alongside `data/processed/entity_resolution_audit.csv` listing every matched pair, similarity sub-scores, runner-up margin, and unmatched players for transparent scientific audit.

---

### 3.3 Feature Engineering & Canonical Master Schema (`data/processed/players_master.parquet`)

#### Core Derived Quantities
- **Minute Filters:**
  - Primary artifact: `data/processed/players_master.parquet` — players with `minutes_played >= 900` in the 2024–25 domestic league season across `Big-5 + TR1` and `market_value_eur > 0`.
  - Sensitivity artifact: `data/processed/players_master_500min.parquet` — identical schema with `minutes_played >= 500`.
- **Per-90 Standardization:** For every counting stat $X$, $X_{\text{per90}} = X \cdot (90.0 / \text{minutes\_played})$.
- **Contract Remaining:** `contract_remaining_months = clip((contract_expiration_date - 2025-06-30).days / 30.4375, 0.0, 72.0)`; `contract_remaining_years = contract_remaining_months / 12.0`.
- **Annual Gross Wage Estimation & Merging (`annual_wage_eur`, `wage_source`):**
  - If observed Capology/FBref wage is available, use reported EUR gross annual wage (`wage_source = "reported"`).
  - Otherwise, estimate transparently via a **league- and club-tier calibrated wage ratio model** (UEFA European Club Finance & Investment Landscape ratios scaled by player market value & age curve, capped realistically per league, `wage_source = "modeled_uefa_tier"`).
  - **Leakage Guard:** Because modeled wages correlate with `market_value_eur`, `annual_wage_eur` is **STRICTLY EXCLUDED from Stage 2 ML features ($X$)** and used solely in Stage 3 optimization cost $C_i = V_i + W_i$ when `cost_mode == "transfer_plus_wage"`.
- **Position-Calibrated Performance Index (`perf_score_0_100`):**
  - Computes a `[0, 100]` domain-calibrated composite per main position (`GK`, `DEF`, `MID`, `FWD`) using percentile-normalized on-pitch Per-90 stats + role-relevant technical attributes, parameterized via an explicit config dictionary in `src/data/config.py` so the `football_expert`'s final position weight matrix plugs in seamlessly.
  - Also preserves `xg_xa_per90` (and `goal_contrib_per90`) for the TÜBİTAK proposal ablation comparison (`P_i` using `perf_score_0_100` vs `xG + xA`).
- **TFF Foreign Status (`is_foreign_tff`):** `0` if `country_of_citizenship` is `"Turkey"` / `"Türkiye"`, else `1` (int8).

#### Canonical Schema (`players_master.parquet` & `players_master_500min.parquet`)

| Group | Column Name | Dtype | Nullable | Description / Unit | ML Feature? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Identity** | `player_id` | `int64` | No | Unique Transfermarkt ID (Primary Key) | No (ID) |
| | `player_name` | `string` | No | Canonical display name | No (ID) |
| | `player_name_norm` | `string` | No | ASCII/NFKD normalized key | No (ID) |
| | `club_id` | `int64` | No | 2024–25 primary club ID | No (ID) |
| | `club_name` | `string` | No | 2024–25 primary club display name | No (ID) |
| | `current_club_name` | `string` | No | Latest snapshot club name (for audit/transfers) | No (Meta) |
| | `league_code` | `string` | No | `GB1`, `ES1`, `L1`, `IT1`, `FR1`, `TR1` | **Yes (Cat)** |
| | `league_name` | `string` | No | Full league name | No (Meta) |
| | `is_big5` | `int8` | No | `1` for Big-5, `0` for `TR1` | **Yes** |
| | `season` | `int16` | No | Reference season (`2024` = 2024–25) | No (Meta) |
| | `image_url` | `string` | Yes | Player headshot URL (UI optional) | No (Meta) |
| **Demographics & Role** | `age` | `float32` | No | Exact age on `2025-06-30` (years) | **Yes** |
| | `age_sq` | `float32` | No | $A_i^2$ capturing inverted-U depreciation | **Yes** |
| | `nationality` | `string` | No | `country_of_citizenship` | No (Meta) |
| | `is_foreign_tff` | `int8` | No | `0` = Turkish eligible, `1` = Foreign (TFF rule) | No (ILP) |
| | `position_group` | `string` | No | `{GK, DEF, MID, FWD}` | **Yes (Cat)** |
| | `sub_position` | `string` | No | `{GK, CB, LB, RB, DM, CM, AM, LW, RW, ST}` | **Yes (Cat)** |
| | `alternative_positions` | `string` | Yes | Pipe-delimited compatible sub-positions (`LW\|AM`) | No (ILP) |
| | `foot` | `string` | Yes | `right`, `left`, `both` | **Yes (Cat)** |
| | `height_cm` | `float32` | Yes | Height in centimeters | **Yes** |
| | `weight_kg` | `float32` | Yes | Weight in kilograms (SoFIFA) | **Yes** |
| | `international_caps` | `float32` | Yes | Senior national team caps | **Yes** |
| | `international_goals` | `float32` | Yes | Senior national team goals | **Yes** |
| **Contract & Club Context** | `contract_remaining_months` | `float32` | Yes | Months left from `2025-06-30`, clipped `[0, 72]` | **Yes** |
| | `club_total_market_value_eur` | `float64` | Yes | Club total squad value (prestige proxy) | **Yes (log)** |
| | `club_avg_league_pos` | `float32` | Yes | 2024–25 club league table standing | **Yes** |
| | `uefa_minutes_share` | `float32` | No | Share of total minutes in UCL/UEL/UECL `[0, 1]` | **Yes** |
| **On-Pitch Performance (2024–25)** | `appearances` | `int16` | No | Domestic league appearances | **Yes** |
| | `minutes_played` | `int32` | No | Domestic league minutes (`>=900` or `>=500`) | **Yes** |
| | `goals_per90` | `float32` | No | League goals per 90 | **Yes** |
| | `assists_per90` | `float32` | No | League assists per 90 | **Yes** |
| | `goal_contrib_per90` | `float32` | No | `(goals + assists) / 90` | **Yes** |
| | `yellow_cards_per90` | `float32` | No | Yellow cards per 90 | **Yes** |
| | `red_cards_per90` | `float32` | No | Red cards per 90 | **Yes** |
| | `team_goals_conceded_per90` | `float32` | Yes | Team goals conceded in player's matches per 90 | **Yes** |
| | `clean_sheet_rate` | `float32` | Yes | Share of player's matches with 0 goals conceded | **Yes** |
| | `xg_per90`, `xa_per90`, `npxg_per90` | `float32` | Yes | Expected goals / assists per 90 (Understat/FBref) | **Yes** |
| | `xg_xa_per90` | `float32` | Yes | `xg_per90 + xa_per90` (fallback: `goal_contrib_per90` tagged) | **Yes** |
| | `xg_chain_per90`, `xg_buildup_per90` | `float32` | Yes | Possession build-up xG metrics (Understat) | **Yes** |
| | `key_passes_per90`, `shots_per90` | `float32` | Yes | Shot & chance creation per 90 | **Yes** |
| | `progressive_passes_per90`, `progressive_carries_per90` | `float32` | Yes | Ball progression per 90 (FBref) | **Yes** |
| | `passes_final_third_per90`, `tackles_interceptions_per90`, `duels_won_pct` | `float32` | Yes | Final-third & defensive actions (FBref) | **Yes** |
| **Scout Attributes (EA FC 25)** | `sofifa_ovr` | `float32` | Yes | Overall rating (1–99) | **Yes** |
| | `attr_pac`, `attr_sho`, `attr_pas`, `attr_dri`, `attr_def`, `attr_phy` | `float32` | Yes | 6 headline scout attributes | **Yes** |
| | `sub_acceleration` .. `sub_aggression` (29 cols) | `float32` | Yes | 29 outfield granular attributes | **Yes** |
| | `gk_diving`, `gk_handling`, `gk_kicking`, `gk_positioning`, `gk_reflexes` | `float32` | Yes | 5 goalkeeper attributes | **Yes** |
| | `weak_foot`, `skill_moves`, `playstyle_count` | `float32` | Yes | Technical versatility counts | **Yes** |
| **Composite & Financials** | `perf_score_0_100` | `float32` | No | Position-calibrated performance index `[0, 100]` | No (ILP) |
| | `market_value_eur` | `float64` | No | Reference `2024-25` end market value $V_i > 0$ | **TARGET** |
| | `log_market_value` | `float64` | No | $Y_i = \ln(V_i)$ | **TARGET** |
| | `annual_wage_eur` | `float64` | No | Annual gross wage $W_i$ (EUR) | **NO (LEAKAGE)** |
| | `wage_source` | `string` | No | `"reported"` or `"modeled_uefa_tier"` | No (Meta) |
| | `highest_market_value_eur` | `float64` | Yes | Career peak TM value (audit context only) | **NO (LEAKAGE)** |
| | `future_market_value_eur` | `float64` | Yes | Post-`2025-12-31` TM value (Temporal Backtest ONLY) | **NO (FUTURE)** |
| | `future_valuation_date` | `string` | Yes | ISO date of $V_{i,t+1}$ | No (Meta) |
| **Provenance Flags** | `has_sofifa`, `has_understat`, `has_fbref` | `int8` | No | Binary match flags (`0/1`) | No (Meta) |
| | `sofifa_match_score` | `float32` | Yes | RapidFuzz composite match confidence | No (Meta) |

> **Strict Anti-Leakage Enforcement (`LEAKAGE_FORBIDDEN_COLUMNS` in `src/data/config.py`):**
> `market_value_eur`, `log_market_value`, `highest_market_value_eur`, `future_market_value_eur`, `future_valuation_date`, `annual_wage_eur`, `perf_score_0_100`, `Value_Score`, `Hidden_Gem_Index`, `Performance_vs_Rating`, `Quadrant`, `Rank`, `League_Bonus`. Automated pytest assertions verify none of these appear in `models_artifacts/feature_manifest.json`.

---

## 4. Stage 2 (`src/models/`) — Modeling, Valuation & SHAP Artifact Contract

To enable seamless consumption by `src/optimization/` and `app/` without coupling to internal model training code, Stage 2 MUST emit the following 7 verified artifacts:

### 4.1 `data/processed/players_scored.parquet`
Contains **all columns of `players_master.parquet`** plus the exact scoring columns below (1-to-1 row correspondence on `player_id`, zero NaNs in required fields):

| Column | Dtype | Formula / Semantics |
| :--- | :--- | :--- |
| `split` | `string` | `"train"` (80%) or `"test"` (20%), stratified on `position_group × league_code` |
| `cv_fold` | `int8` | `0..4` for train rows (out-of-fold assignment), `-1` for holdout test rows |
| `y_true_log` | `float64` | $Y_i = \ln(V_i)$ |
| `y_pred_log_oof` | `float64` | Strictly out-of-fold $\hat{Y}_i^{\text{OOF}}$ (train) or holdout prediction (test) — **never in-sample** |
| `y_pred_log_ci_low` | `float64` | Conformal 90% prediction interval lower bound (log scale) |
| `y_pred_log_ci_high` | `float64` | Conformal 90% prediction interval upper bound (log scale) |
| `duan_smearing_factor` | `float64` | Fold-trained Duan smearing $\hat{\phi} = \frac{1}{n_{\text{tr}}} \sum \exp(e_j)$ |
| `fair_value_eur` | `float64` | $\hat{V}_i = \hat{\phi} \cdot \exp(\hat{Y}_i^{\text{OOF}})$ |
| `fair_value_ci_low_eur` | `float64` | $\hat{\phi} \cdot \exp(\text{y\_pred\_log\_ci\_low})$ |
| `fair_value_ci_high_eur` | `float64` | $\hat{\phi} \cdot \exp(\text{y\_pred\_log\_ci\_high})$ |
| `fark_log` | `float64` | $\text{Fark}_i = \hat{Y}_i^{\text{OOF}} - Y_i$ ($>0 \implies$ Undervalued opportunity) |
| `delta_v_eur` | `float64` | $\Delta V_i = \hat{V}_i - V_i$ (Euro financial anomaly) |
| `delta_v_pct` | `float64` | $100 \times (\hat{V}_i - V_i) / V_i$ |
| `anomaly_zscore` | `float64` | Position-standardized residual $\text{Fark}_i / \hat{\sigma}_{\text{pos}}$ |
| `anomaly_label` | `string` | `"Undervalued"` ($V_i < \hat{V}_{i,\text{low}}$ or $\text{Fark}_i > \tau$), `"Overvalued"`, `"Fairly Valued"` |
| `norm_fark` | `float64` | Robust Min-Max normalized `fark_log` clipped to `[0, 1]` (computed cleanly for ILP Mode B) |
| `norm_perf` | `float64` | Normalized `perf_score_0_100` in `[0, 1]` |
| `norm_xg_xa` | `float64` | Normalized `xg_xa_per90` (or `goal_contrib_per90`) in `[0, 1]` (ablation score) |
| `champion_model_name` | `string` | Name of winning model (e.g., `"CatBoost"`, `"StackingEnsemble"`) |

### 4.2 `data/processed/shap_values.parquet` & `models_artifacts/shap_global_by_position.json`
- **`shap_values.parquet` (Wide Tidy Matrix):**
  - Primary keys & audit columns: `player_id` (`int64`), `position_group` (`string`), `base_value_log` (`float64`), `y_pred_log_oof` (`float64`).
  - Feature contribution columns: `shap__<feature_name>` (`float32`) for every model feature in `feature_manifest.json`.
  - **Additivity Contract:** For every row $i$, $\left|\text{base\_value\_log}_i + \sum_f \text{shap\_\_}f_i - \text{y\_pred\_log\_oof}_i\right| < 10^{-3}$ (exact TreeSHAP or Fold-averaged linear/kernel additivity).
- **`shap_global_by_position.json`:**
  - Keys: `"overall"`, `"GK"`, `"DEF"`, `"MID"`, `"FWD"`.
  - Each maps to an ordered list of `{feature, display_name_tr, mean_abs_shap, mean_signed_shap, rank, share_pct}` for instant rendering in Tab 3 and academic figures.

### 4.3 Structured JSON Scientific Artifacts (`models_artifacts/`)

| File Path | Required Top-Level Keys & Purpose |
| :--- | :--- |
| `feature_manifest.json` | `numeric_features`, `categorical_features`, `excluded_leakage_columns`, `imputer_selected`, `target_column`, `n_features` |
| `model_benchmarks.json` | `run_metadata` (seed, split, champion, target_r2_080_passed), `models` (`OLS`, `Ridge`, `Lasso`, `ElasticNet`, `CatBoost`, `XGBoost`, `LightGBM`, `StackingEnsemble` — each with `cv_5fold` & `holdout_test` `r2`, `rmse_log`, `mae_log`, `rmse_eur_m`, `mae_eur_m`, `mape_pct`, `bootstrap_95ci`, `optuna_best_params`), `statistical_tests` (Wilcoxon & Diebold-Mariano p-values), `by_position`, `by_league`, `sensitivity_500min` |
| `imputation_benchmark.json` | `mask_rate`, `methods` (`KNNImputer` k∈{3,5,7,10} vs `IterativeImputer` BayesianRidge/ExtraTrees), `imputation_rmse`, `imputation_mae`, `downstream_cv_r2`, `winner`, `selection_rationale` |
| `residuals_diagnostics.json` | `duan_smearing` (`factor`, `naive_exp_mean_bias_eur`, `duan_mean_bias_eur`), `normality_tests` (Shapiro-Wilk, Jarque-Bera), `heteroscedasticity` (Breusch-Pagan), `vif_linear_baseline`, `conformal` (`alpha=0.10`, `empirical_coverage_test`, `mean_interval_width_log`), `qq_quantiles` |
| `temporal_backtest.json` | `t0_cutoff`, `t1_cutoff`, `n_tracked_players`, `spearman_fark_vs_return`, `quintile_summary` (Q1 Overvalued → Q5 Undervalued mean/median $\ln(V_{t+1}/V_t)$ and % EUR return), `undervalued_vs_overvalued_test` (Mann-Whitney U & Welch t-test p-values, effect size), `case_studies` (real tracked trajectories for Grealish, Ünder, En-Nesyri) |

---

## 5. Stage 3 (`src/optimization/`) — Dual-Solver 0-1 ILP Engine Contract

### 5.1 Mathematical Formulation (Unified Mode A & Mode B)

Let $\mathcal{I} = \{1, \dots, N\}$ be the filtered candidate player pool with binary decision variables $x_i \in \{0, 1\}$.

#### Objective Functions
- **Mode A — Pure Financial Anomaly (`objective_mode = "pure_anomaly"`, Canva Slide 15):**
  $$\max \; Z_A = \sum_{i \in \mathcal{I}} \left(\frac{\Delta V_i}{10^6}\right) x_i - \sum_{k \in \mathcal{K}} P_k s_k$$
  *(Expressed in € Millions for numerical conditioning across CBC and SCIP.)*
- **Mode B — Composite Predict-then-Optimize (`objective_mode = "composite"`, TÜBİTAK Proposal Section 4):**
  $$\max \; Z_B = \sum_{i \in \mathcal{I}} \Big[ w_1 \cdot \text{Norm}(\text{Perf}_i) + w_2 \cdot \text{Norm}(\text{Fark}_i) \Big] x_i - \sum_{k \in \mathcal{K}} P_k s_k$$
  where $w_1, w_2 \ge 0$, $w_1 + w_2 = 1$, and $\text{Perf}_i$ defaults to the position-calibrated `perf_score_0_100` (with an explicit ablation switch `perf_metric = "xg_xa_per90"` to replicate and compare the raw proposal formula $w_1 \text{Norm}(xG_i + xA_i) + w_2 \text{Norm}(\text{Fark}_i)$).

#### Six Core Constraint Families
1. **Budget Constraint (Elastic):**
   $$\sum_{i \in \mathcal{I}} C_i x_i \le B_{\max} + s_{\text{budget}}, \quad C_i = \begin{cases} V_i & \text{if } \texttt{transfer\_only} \\ V_i + W_i & \text{if } \texttt{transfer\_plus\_wage} \end{cases}$$
   *(Internally scaled in € Millions to prevent ill-conditioned matrix coefficients.)*
2. **Exact Squad Size (Hard):**
   $$\sum_{i \in \mathcal{I}} x_i = K \quad (K \in \{11, 25\} \text{ or custom } K \ge 1)$$
3. **Positional Balance & Sub-Position Tactical Assignment (Hard):**
   - Main position bounds for $p \in \{\text{GK}, \text{DEF}, \text{MID}, \text{FWD}\}$:
     $$L_p \le \sum_{i \in M_p} x_i \le U_p$$
   - When `enforce_sub_positions = True` (default for starting XI formations `4-3-3`, `4-2-3-1`, `3-5-2`, `4-4-2`, `3-4-3`, `5-3-2`), introduce auxiliary binary assignment variables $y_{i,r} \in \{0, 1\}$ for tactical role slots $r \in \mathcal{R}_{\text{formation}}$ (e.g., `GK`, `CB`, `LB`, `RB`, `DM`, `CM`, `AM`, `LW`, `RW`, `ST`) restricted to compatible players $i \in \mathcal{E}_r$ (primary `sub_position` or `alternative_positions`):
     $$\sum_{i \in \mathcal{E}_r} y_{i,r} = q_r \;\; \forall r, \qquad \sum_{r:\, i \in \mathcal{E}_r} y_{i,r} = x_i \;\; \forall i \in \mathcal{I}$$
     This guarantees tactical realism (e.g., never putting 4 centre-backs in a 4-3-3 with zero fullbacks) while keeping the model purely linear 0-1 ILP and directly yielding the exact `slot_assignments` map for `mplsoccer`!
4. **Linearized Maximum Average Age (Elastic):**
   $$\sum_{i \in \mathcal{I}} (A_i - \bar{A}_{\max}) x_i \le s_{\text{age}}$$
   *(Exact linearization of $\frac{1}{K}\sum A_i x_i \le \bar{A}_{\max}$ because $\sum x_i = K$.)*
5. **Minimum Average Performance Floor (Elastic):**
   $$\sum_{i \in \mathcal{I}} (\text{Perf}_i - \bar{Q}_{\min}) x_i + s_{\text{perf}} \ge 0$$
6. **TFF Foreign Player Quota (Elastic/Toggleable):**
   $$\sum_{i \in \mathcal{I}} F_i x_i \le K_{\text{foreign}} + s_{\text{foreign}}$$
7. **User Pinning & Exclusion Overrides (Hard):**
   $$x_i = 1 \;\; \forall i \in \mathcal{I}_{\text{include}}, \qquad x_i = 0 \;\; \forall i \in \mathcal{I}_{\text{exclude}}$$

---

### 5.2 Auto-Calibrated Two-Stage Elastic Solving (Infeasibility Guarantee)

To guarantee that slack variables **never distort a feasible optimum** yet **always rescue an infeasible specification** (TÜBİTAK Risk 4):
1. **Phase 1 — Strict Solve ($s_k \equiv 0$):** Solve the exact hard-constrained 0-1 ILP. If `Optimal`, return immediately with `strict_feasible = True` and all slacks identically `0.0`.
2. **Phase 2 — Elastic Slack Fallback (triggered ONLY if Phase 1 is `Infeasible` and `allow_slack = True`):**
   - Activate $s_{\text{budget}}, s_{\text{age}}, s_{\text{perf}}, s_{\text{foreign}} \ge 0$.
   - Compute dynamic scale anchor $M_{\text{obj}} = \max\big(10.0, \; 10.0 \cdot \sum_{i \in \text{top } K} |\text{obj\_coeff}_i|\big)$.
   - Assign normalized unit penalties:
     - $P_{\text{budget}} = M_{\text{obj}} \cdot 1.0$ per €1M over budget,
     - $P_{\text{foreign}} = M_{\text{obj}} \cdot 5.0$ per 1 excess foreign player,
     - $P_{\text{age}} = M_{\text{obj}} \cdot (2.0 / K)$ per 1 player-year excess (i.e., $2 M_{\text{obj}}$ per +1.0 year avg age),
     - $P_{\text{perf}} = M_{\text{obj}} \cdot (1.0 / K)$ per 1 player-point deficit (i.e., $1 M_{\text{obj}}$ per −1.0 avg perf point).
   - Return `status = "Optimal_With_Slack"`, `strict_feasible = False`, exact violation magnitudes, and actionable Turkish/English recommendations (e.g., *"Bütçe kısıtı €4.20M aşıldı — bütçeyi en az €54.2M'ye çıkarmanız önerilir."*).

---

### 5.3 Typed Interface Contracts (`src/optimization/schemas.py` & `solvers.py`)

```python
from typing import Literal
from pydantic import BaseModel, Field, model_validator

ObjectiveMode = Literal["pure_anomaly", "composite"]
CostMode = Literal["transfer_only", "transfer_plus_wage"]
PerfMetric = Literal["perf_score_0_100", "xg_xa_per90"]
SolverBackend = Literal["pulp_cbc", "ortools_scip", "ortools_cbc", "both_verify"]

class SquadOptimizationRequest(BaseModel):
    budget_eur: float = Field(..., gt=0, description="Maximum budget B_max in EUR")
    cost_mode: CostMode = "transfer_plus_wage"
    squad_size: int = Field(default=11, ge=1, le=30)
    formation: str = "4-3-3"  # "4-3-3","4-2-3-1","3-5-2","4-4-2","3-4-3","5-3-2","squad_25","custom"
    enforce_sub_positions: bool = True
    position_bounds: dict[str, tuple[int, int]] | None = None
    max_avg_age: float = Field(default=26.5, ge=16.0, le=40.0)
    min_avg_perf: float = Field(default=60.0, ge=0.0, le=100.0)
    max_foreign_players: int | None = Field(default=14, ge=0, le=30)
    objective_mode: ObjectiveMode = "composite"
    w_perf: float = Field(default=0.5, ge=0.0, le=1.0)
    w_anomaly: float = Field(default=0.5, ge=0.0, le=1.0)
    perf_metric: PerfMetric = "perf_score_0_100"
    allowed_leagues: list[str] | None = None
    min_minutes: int = Field(default=900, ge=0)
    max_player_cost_eur: float | None = Field(default=None, gt=0)
    include_player_ids: list[int] = Field(default_factory=list)
    exclude_player_ids: list[int] = Field(default_factory=list)
    allow_slack: bool = True
    solver_backend: SolverBackend = "pulp_cbc"
    time_limit_sec: float = Field(default=30.0, gt=0, le=300.0)

    @model_validator(mode="after")
    def _validate_weights_and_pins(self) -> "SquadOptimizationRequest":
        if abs((self.w_perf + self.w_anomaly) - 1.0) > 1e-6:
            raise ValueError("w_perf + w_anomaly must equal 1.0")
        overlap = set(self.include_player_ids) & set(self.exclude_player_ids)
        if overlap:
            raise ValueError(f"Players cannot be both included and excluded: {overlap}")
        return self

class SlackViolation(BaseModel):
    constraint: Literal["budget", "avg_age", "avg_perf", "foreign_quota"]
    slack_raw: float
    excess_human_readable: float
    unit: str
    message_tr: str

class SolverParityReport(BaseModel):
    pulp_objective: float
    ortools_objective: float
    abs_diff: float
    rel_diff: float
    parity_passed: bool              # True iff abs_diff <= 1e-5
    pulp_time_ms: float
    ortools_time_ms: float
    jaccard_squad_overlap: float     # Handles degenerate tie optima transparently

class SquadSummaryKPIs(BaseModel):
    squad_size: int
    total_transfer_value_eur: float
    total_annual_wage_eur: float
    total_cost_eur: float
    budget_utilization_pct: float
    total_fair_value_eur: float
    total_delta_v_eur: float
    mean_fark_log: float
    mean_age: float
    mean_perf_score: float
    foreign_player_count: int
    position_counts: dict[str, int]

class SquadOptimizationResult(BaseModel):
    status: Literal["Optimal", "Optimal_With_Slack", "Infeasible", "TimeLimit", "Error"]
    solver_used: str
    solve_time_ms: float
    strict_feasible: bool
    objective_value: float
    gross_objective_value: float
    selected_player_ids: list[int]
    slot_assignments: dict[str, int]   # e.g. {"GK_1": 123, "CB_1": 456, "LW_1": 789}
    kpis: SquadSummaryKPIs | None
    slack_violations: list[SlackViolation] = Field(default_factory=list)
    parity_report: SolverParityReport | None = None
    diagnostics_note: str = ""
```

#### Dual-Solver Parity & Batch Analytics API
- **`SquadOptimizer.solve(df: pd.DataFrame, req: SquadOptimizationRequest) -> SquadOptimizationResult`**:
  - Dispatches to `PuLPCBCBackend` (`PULP_CBC_CMD`), `ORToolsBackend` (`pywraplp.Solver.CreateSolver("SCIP")` with fallback `"CBC_MIXED_INTEGER_PROGRAMMING"`), or both when `solver_backend == "both_verify"`.
  - When `both_verify` is active, runs both backends on the identical mathematical formulation and populates `SolverParityReport` asserting $|Z_{\text{PuLP}} - Z_{\text{OR-Tools}}| \le 10^{-5}$.
- **`GreedySquadBaseline.solve(df: pd.DataFrame, req: SquadOptimizationRequest) -> SquadOptimizationResult`**:
  - Evaluates marginal score-per-cost efficiency $e_i = \text{obj}_i / \max(C_i, 0.25\text{M})$ greedily slot-by-slot while respecting budget, foreign quota, and positional counts. Used to quantify exact ILP optimality lift: $\text{Lift \%} = 100 \times (Z_{\text{ILP}} - Z_{\text{Greedy}}) / |Z_{\text{Greedy}}|$.
- **`src/optimization/sensitivity.py` Batch Runners**:
  - `run_pareto_budget_frontier(df, base_req, budgets_eur)` → DataFrame of budget vs gross objective, $\sum \Delta V_i$, mean perf, mean age, ILP vs Greedy lift.
  - `run_weight_sensitivity(df, base_req, w1_grid=(0.0, 0.25, 0.5, 0.75, 1.0))` → DataFrame quantifying performance vs anomaly trade-off.
  - `run_tff_quota_sensitivity(df, base_req, quotas=(6, 8, 10, 12, 14, None))` → DataFrame quantifying the economic shadow cost of TFF foreign player restrictions!

---

## 6. Stage 4 (`app/`) — Streamlit + mplsoccer Decision Support UI Architecture

### 6.1 Visual Design System (Canva Slide 17 Fidelity)
The interface strictly adopts the executive dark fintech/football-analytics aesthetic from Canva Slide 17 (`app/theme.py`):

| Token | Hex | Semantic Usage |
| :--- | :--- | :--- |
| `BG_CANVAS` | `#0F172A` | Primary viewport dark slate background |
| `BG_SURFACE` | `#1E293B` | Cards, sidebar panels, chart containers |
| `BORDER_SUBTLE` | `#334155` | Card hairlines, table gridlines |
| `PITCH_TURF` | `#14532D` / `#166534` | `mplsoccer` crisp dark-emerald alternating pitch stripes |
| `ACCENT_EMERALD` | `#10B981` | Primary CTA, Undervalued / Opportunity ($\Delta V_i > 0$), Optimal badges |
| `ACCENT_CORAL` | `#EF4444` | Overvalued / Inflated ($\Delta V_i < 0$), Slack breach alerts |
| `ACCENT_GOLD` | `#F59E0B` | Fair Value highlights, Pareto frontier markers, TFF notices |
| `TEXT_PRIMARY` | `#F8FAFC` | Headings, KPI figures, pitch card names |
| `TEXT_MUTED` | `#94A3B8` | Subtitles, units, methodology footnotes |

### 6.2 Layout & Four-Tab Research Studio
- **Global Left Sidebar (`app/components/sidebar.py`):**
  - *Bütçe & Maliyet:* Budget slider (`€10M`–`€500M`), Cost Mode toggle (`Bonservis + Maaş` vs `Yalnızca Bonservis`).
  - *Kadro & Taktik:* Squad Size (`11 İlk On Bir` vs `25 Kişilik Tam Kadro`), Formation (`4-3-3`, `4-2-3-1`, `3-5-2`, `4-4-2`, `3-4-3`, `5-3-2`), Sub-Position Realism toggle.
  - *Kısıtlar & TFF:* Max Average Age slider (`21.0`–`32.0`), Min Average Performance slider (`40`–`85`), TFF Foreign Player Quota (`0`–`14` or `Sınırsız`), League Scope multiselect (`Big-5 + Süper Lig` or `Yalnızca Süper Lig`).
  - *Amaç & Çözücü:* Objective Mode (`Birleşik P_i (TÜBİTAK)` vs `Saf Anomali ΔV_i (Slayt 15)`), $w_1/w_2$ trade-off slider, Solver Backend (`PuLP (CBC)`, `Google OR-Tools (SCIP)`, `İkili Eşdeğerlik Doğrulama`), Include / Exclude Player pinners, and primary emerald button **`KADROYU OPTİMİZE ET`**.
- **Tab 1 — Optimum Kadro & Saha (`app/views/tab_optimizer.py` — Canva Slide 17 Core):**
  - Top 5-metric KPI ribbon (`Toplam Maliyet & Kullanım %`, `Toplam Adil Değer`, `Net Fırsat (∑ΔV)`, `Yaş Ort. & Yabancı`, `Çözüm Süresi & ILP vs Greedy Kazancı`).
  - Conditional **Slack Infeasibility Banner** (only displayed when `strict_feasible == False`, showing exact violated constraints and corrective guidance).
  - **Main Split View (60% / 40%):**
    - Left: High-DPI `mplsoccer.VerticalPitch` displaying the 11 starting players positioned cleanly by `slot_assignments`, with custom pill badges showing Player Name, Club/Age, Market Value ($V_i$), Fair Value ($\hat{V}_i$), and Opportunity ($\Delta V_i$ / `Fark_i`) color-coded emerald/gold/coral (plus a structured bench card grid when `squad_size == 25`).
    - Right: Interactive **Selected Player Inspector** dropdown → Plotly Position-Calibrated **Radar Chart** (player vs position median) + **Local SHAP Waterfall / Diverging Bar Chart** loaded directly from `shap_values.parquet` showing the exact top-8 drivers of that player's ML valuation!
  - Full interactive Squad Breakdown table with CSV download.
- **Tab 2 — Finansal Anomali & Vaka Analizi (`app/views/tab_scouting.py`):**
  - **Canva Case Study Audit Panel:** Real-data audit cards for **Jack Grealish**, **Cengiz Ünder**, and **Youssef En-Nesyri** displaying actual $V_i$, ML fair value $\hat{V}_i$, conformal 90% interval, $\Delta V_i$, local SHAP explanation, and 2025–26 realized trajectory.
  - Interactive Actual ($V_i$) vs Fair Value ($\hat{V}_i$) log-log scatter plot with 45° fair-pricing line and conformal envelopes.
  - Filterable Top-50 Moneyball Undervalued / Overvalued scout explorer across Big-5 & Trendyol Süper Lig.
- **Tab 3 — Model & SHAP Laboratuvarı (`app/views/tab_model_lab.py`):**
  - Model benchmark leaderboard (`OLS`, `Ridge`, `Lasso`, `ElasticNet`, `CatBoost`, `XGBoost`, `LightGBM`, `StackingEnsemble`) with 5-Fold CV, Holdout Test $R^2$/RMSE/MAE, 95% Bootstrap CIs, and Wilcoxon/DM p-values.
  - **4-Position SHAP Importance Comparison** (`GK`, `DEF`, `MID`, `FWD`) loaded from `shap_global_by_position.json`.
  - `KNNImputer` vs `IterativeImputer` controlled experiment results, Duan smearing / conformal coverage diagnostics, and **Temporal 2024–25 → 2025–26 Moneyball Backtest** quintile appreciation chart.
- **Tab 4 — Duyarlılık & Pareto Analizi (`app/views/tab_sensitivity.py`):**
  - Interactive **Budget Pareto Frontier** (`€25M`–`€300M`) overlaying ILP Global Optimum vs Greedy Heuristic Baseline.
  - $(w_1, w_2)$ Objective Weight Trade-off curve & **TFF Foreign Quota Shadow-Cost Curve** (illustrating how tightening the foreign cap affects optimal squad value/efficiency).

### 6.3 Caching & Performance Strategy
- `@st.cache_data` wraps `load_scored_players()`, `load_shap_values()`, and `load_json_artifacts()` with file `mtime` keys so edits to artifacts automatically invalidate cache without server restarts.
- `st.session_state` caches the most recent `SquadOptimizationResult` so switching player inspection dropdowns or tabs does NOT re-run the 0-1 ILP solver unnecessarily.

---

## 7. Testing & Verification Matrix (`tests/`)

All tests run via `C:\Users\kgezg\.gemini\antigravity\scratch\futbol-ekonomisi-2209a\.venv\Scripts\python.exe -m pytest -v` and act as mandatory Phase Gate checks:

| Test Suite | Target Scope | Mandatory Verification Assertions |
| :--- | :--- | :--- |
| `tests/test_data_pipeline.py` | `src/data/` & `players_master*.parquet` | 1. Canonical column presence, dtypes, non-null constraints, unique `player_id`.<br>2. Minute filters strictly respected (`>= 900` primary, `>= 500` sensitivity; sensitivity row count $\ge$ primary).<br>3. `market_value_eur > 0` and `|log_market_value - ln(market_value_eur)| < 1e-9`.<br>4. Turkish/EU normalization unit tests (`Cengiz Ünder`, `İrfan Can`, `Barış Alper Yılmaz`, `Łukasz`, `Ødegaard`, `En-Nesyri`).<br>5. RapidFuzz entity resolution: 1-to-1 bijection (zero duplicate SoFIFA/Understat mappings), `min_accepted_name_score >= 90.0` on primary tier, golden case-study resolution checks (Grealish, Ünder, En-Nesyri).<br>6. Zero pre-computed SoFIFA leakage columns present. |
| `tests/test_model_artifacts.py` | `src/models/` outputs & JSONs | 1. Exact 1-to-1 `player_id` alignment between `players_master.parquet`, `players_scored.parquet`, and `shap_values.parquet`.<br>2. Zero NaNs in `y_pred_log_oof`, `fair_value_eur`, `fark_log`, `delta_v_eur`, `norm_fark`.<br>3. `feature_manifest.json` contains ZERO columns from `LEAKAGE_FORBIDDEN_COLUMNS`.<br>4. TreeSHAP additivity verified (`max |base + sum(shap) - y_pred_log_oof| < 1e-3`).<br>5. All 4 benchmark JSONs (`model_benchmarks`, `imputation_benchmark`, `residuals_diagnostics`, `temporal_backtest`) pass schema validation and target $R^2$ reporting check. |
| `tests/test_optimization_engine.py` | `src/optimization/` | 1. **Dual-Solver Exact Parity:** `|Z_PuLP - Z_ORTools| <= 1e-5` across both `pure_anomaly` (Mode A) and `composite` (Mode B), for 11-player and 25-player squads.<br>2. **Hard Constraint Audit:** Exact squad size, exact main & sub-position formation counts, budget compliance, linearized average age $\le \bar{A}_{\max}$, performance floor $\ge \bar{Q}_{\min}$, TFF foreign cap $\le K_{\text{foreign}}$, include/exclude pinning.<br>3. **Zero-Slack Strict Guarantee:** Feasible requests always return `strict_feasible=True` and `slack_violations == []`.<br>4. **Infeasibility Elastic Rescue:** Impossible budgets (`€1M`) or impossible age caps (`18.0`) return `status == "Optimal_With_Slack"`, never crash, and accurately report violated slack magnitudes.<br>5. **ILP $\ge$ Greedy Optimality Theorem:** Across 10 diverse budget/formation scenarios, `Z_ILP >= Z_Greedy - 1e-6`.<br>6. **Pareto Monotonicity:** Optimal objective is monotonically non-decreasing as $B_{\max}$ increases. |
| `tests/test_app_smoke.py` | `app/` UI & rendering | 1. Streamlit `AppTest.from_file("app/main.py")` executes headless with zero uncaught exceptions.<br>2. `mplsoccer` tactical pitch renders cleanly to valid non-empty PNG bytes for `4-3-3`, `4-2-3-1`, and `3-5-2`.<br>3. Plotly Radar, Local SHAP Waterfall, and Pareto charts generate valid JSON figures with real player data (zero empty/NaN traces). |

---

## 8. Cross-Team Handoff Summary

- **To `statistician` (`src/models/`):** Consume `data/processed/players_master.parquet` (and `_500min.parquet`), respect `LEAKAGE_FORBIDDEN_COLUMNS` from `src/data/config.py`, and emit the exact 7 artifacts specified in Section 4.
- **To `football_expert` (`docs/company/football_expert/`):** Provide the finalized position-specific weight dictionary for `perf_score_0_100`, TFF quota parameters, and formation sub-position eligibility rules; these drop directly into `src/data/config.py` and `src/optimization/formations.py` with zero schema churn.
- **To `ceo` (`docs/company/ceo/`):** Every Phase Gate (1 through 4) is mechanically verifiable via the `pytest` suites in Section 7 and telemetry manifests in `data/processed/` and `models_artifacts/`.
