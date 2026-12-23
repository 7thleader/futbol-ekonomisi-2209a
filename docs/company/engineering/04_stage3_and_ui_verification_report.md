# Stage 3 Live Optimization Experiments & Stage 4 Streamlit UI Verification Report (Gate 3 & Gate 4 Evidence Package)

**Author:** Lead Software, Data & Optimization Systems Engineer — DEÜ Football Economics Labs  
**Project:** TÜBİTAK 2209-A — *Futbol Ekonomisinde Sürdürülebilirlik: Makine Öğrenmesi ile Finansal Anomali Tespiti ve Tamsayılı Doğrusal Programlama ile Optimum Kadro Planlaması*  
**Date:** 2026-12-23  
**Live Input Data:** `data/processed/players_scored_900min.parquet` (N = 1,848 strictly-OOF 10-fold scored players; R² = 0.9188, Conformal 90% coverage = 89.99%), `players_scored_500min.parquet` (N = 2,229), `shap_values_900min.parquet` (exact LMDI €0.0000 additivity error)

---

## 1. Executive Verification Summary

| Gate / Verification Criterion | Target Requirement | Achieved Live Result | Status |
|---|---|---|---|
| **Dual-Solver Exact Parity (`solver_equivalence.csv`)** | `\|Z_PuLP − Z_OR-Tools\| ≤ 1e-5` across ≥10 scenarios | **12/12 scenarios `OPTIMAL`, `abs_diff = 0.0`, `Jaccard = 1.0`** | **PASS** |
| **4-Solver Independent Parity Proof** | Identical objective across PuLP CBC, OR-Tools CBC, SCIP, HiGHS | All 4 engines return exact **`8.2697391336`** (10 decimals) | **PASS** |
| **Interactive Solve Latency** | `≤ 3,000 ms` per solve | **66.7 ms – 1,277.5 ms** (incl. 25-man squad TFF 12+2!) | **PASS** |
| **Reference Club Archetypes (`club_archetype_squads.json`)** | 5 XI archetypes + 25-man squad strictly feasible & tactically valid | **6/6 `OPTIMAL` (`strict_feasible=True`), 100% natural slot assignments** | **PASS** |
| **0-1 ILP vs. Greedy Dominance (`pareto_sensitivity.csv`)** | `Z_ILP ≥ Z_Greedy` across all budget points | **10/10 strict dominance** (+11.9% to +36.1% vs density-greedy; +3.5% to +410.3% vs Slide-14 top-score greedy) | **PASS** |
| **Objective Ablation (`objective_ablation.csv`)** | Quantify GK/DEF collapse under naive `xG+xA` vs `perf_score_0_100` | Naive `xG+xA` collapses GK **`64.7 → 35.5` (-29.1 pts)** & DEF **`64.7 → 37.3` (-27.4 pts)** | **PASS** |
| **Elastic Slack Infeasibility Rescue (`infeasibility_stress_tests.csv`)** | Never crash under 4 extreme stress tests; Turkish `SlackViolation` diagnostics | **4/4 `OPTIMAL_WITH_SLACK`**, exact dual-solver parity (`≤ 6.8e-13`), clear Turkish diagnostics | **PASS** |
| **300-DPI Publication Figures Visual QA** | Crisp, zero label/card overlaps | `fig07`, `fig08`, `fig09` visually audited via image read; GK/CB pitch spacing & legends refined to zero overlap | **PASS** |
| **Streamlit Headless `AppTest` + Live HTTP 200 Server Probe** | Zero exceptions, zero hardcoded fake data, slack banner verified, HTTP 200 `/_stcore/health` | **5/5 tabs live, zero warnings, slack banner & 25-man switch verified; HTTP 200 `'ok'` in 3.03s** | **PASS** |
| **Full Engineering Regression Suite (`pytest`)** | 100% PASS across Stage 1, Stage 3 & Stage 4 UI | **28/28 PASSED (0 failed, 0 Streamlit warnings)** in 52.51s | **PASS** |

---

## 2. Dual-Solver Exact Equivalence & 4-Engine Parity Proof

All 12 standard scenarios spanning 11-man formations (`4-2-3-1`, `4-3-3`, `3-4-3`, `3-5-2`, `4-4-2`), 25-man full squads (`25-man-squad`), modular transfer packs (`transfer-pack-3`, `transfer-pack-5`), both objective modes (`composite` and `pure_anomaly`), both cost modes (`transfer_plus_wage` using *"UEFA Lig-Bazlı Tahmini Brüt Yıllık Maaş Proksisi"* and `transfer_only`), and all TFF foreign policies were solved independently by **PuLP 4.3.1 (COIN-OR CBC)** and **Google OR-Tools (CBC)** (`reports/tables/solver_equivalence.csv`):

| Scenario | Formation | K | Mode | Status | `Z_PuLP` | `Z_OR-Tools` | `\|ΔZ\|` | PuLP (ms) | OR-Tools (ms) | Jaccard |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `01_Anadolu_XI_15M_4231_TFF12p2` | `4-2-3-1` | 11 | Composite | `OPTIMAL` | 7.189580 | 7.189580 | `0.0` | 935.3 | 817.2 | 1.00 |
| `02_UstOrta_XI_35M_4231_TFF12p2` | `4-2-3-1` | 11 | Composite | `OPTIMAL` | 7.668989 | 7.668989 | `0.0` | 826.6 | 790.0 | 1.00 |
| `03_UcBuyukler_XI_80M_4231_TFF12p2` | `4-2-3-1` | 11 | Composite | `OPTIMAL` | 8.081874 | 8.081874 | `0.0` | 662.1 | 559.6 | 1.00 |
| `04_Big5_Moneyball_XI_120M_433_Open` | `4-3-3` | 11 | Composite | `OPTIMAL` | 8.137980 | 8.137980 | `0.0` | 1,116.3 | 1,048.2 | 1.00 |
| `05_Gelisim_U24_XI_25M_343_TFF12p2` | `3-4-3` | 11 | Composite | `OPTIMAL` | 7.432894 | 7.432894 | `0.0` | 917.9 | 869.8 | 1.00 |
| `06_352_Comp_Vonly_90M_Open` | `3-5-2` | 11 | Composite | `OPTIMAL` | 8.511582 | 8.511582 | `0.0` | 1,176.0 | 1,006.3 | 1.00 |
| `07_442_ModeA_PureAnomaly_60M_TFF8p3` | `4-4-2` | 11 | Pure ΔV | `OPTIMAL` | 78.053134 | 78.053134 | `0.0` | 1,040.5 | 985.2 | 1.00 |
| `08_433_ModeB0_xGxA_Ablation_80M` | `4-3-3` | 11 | xG+xA | `OPTIMAL` | 7.376282 | 7.376282 | `0.0` | 280.5 | 233.4 | 1.00 |
| `09_UcBuyukler_25Man_145M_TFF12p2` | `25-man` | 25 | Composite | `OPTIMAL` | 17.370335 | 17.370335 | `0.0` | 1,277.5 | 1,094.9 | 1.00 |
| `10_Big5_25Man_200M_Open` | `25-man` | 25 | Composite | `OPTIMAL` | 18.118982 | 18.118982 | `0.0` | 1,252.3 | 1,183.0 | 1.00 |
| `11_TransferPack3_15M_Omurga` | `pack-3` | 3 | Composite | `OPTIMAL` | 2.141341 | 2.141341 | `0.0` | 84.7 | 66.7 | 1.00 |
| `12_TransferPack5_30M_ModeA_Anomaly` | `pack-5` | 5 | Pure ΔV | `OPTIMAL` | 36.458843 | 36.458843 | `0.0` | 251.5 | 210.3 | 1.00 |

**4-Solver Independent Engine Cross-Check (`4-3-3`, €80M, `max_avg_age=26.5`, `min_avg_perf=65.0`):**
- **PuLP 4.3.1 (COIN-OR CBC):** `Z* = 8.2697391336` (1,163.6 ms)
- **Google OR-Tools (CBC):** `Z* = 8.2697391336` (1,027.3 ms)
- **Google OR-Tools (SCIP):** `Z* = 8.2697391336` (1,478.6 ms)
- **Google OR-Tools (HiGHS):** `Z* = 8.2697391336` (2,272.2 ms)

All four independent MIP branch-and-cut engines converge to the identical 10-decimal global optimum (`ΔZ = 0.0`).

---

## 3. Reference Club Archetype Rosters (`club_archetype_squads.json`)

Every club archetype defined in `docs/company/football_expert/tactical_config.json` achieved strict zero-slack `OPTIMAL` feasibility on the live scored dataset:

| Club Archetype | Formation | Cost (€M) | MV ∑V (€M) | Fair ∑V̂ (€M) | Net ∑ΔV (€M) | Avg Age | Avg Perf | Foreign (23+ / TR) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Anadolu Kulübü (€15M)** | `4-2-3-1` | €14.93M | €12.10M | €25.95M | **+€13.85M** | 26.48 | 54.4 | 9 (8 O23 / 2 TR) |
| **Üst-Orta Süper Lig (€35M)** | `4-2-3-1` | €33.68M | €28.20M | €56.76M | **+€28.56M** | 25.95 | 62.0 | 9 (6 O23 / 2 TR) |
| **Üç Büyükler XI (€80M)** | `4-2-3-1` | €79.59M | €67.10M | €120.98M | **+€53.88M** | 26.99 | 70.9 | 9 (7 O23 / 2 TR) |
| **Big-5 Moneyball XI (€120M)** | `4-3-3` | €118.61M | €103.10M | €202.41M | **+€99.31M** | 24.88 | 66.8 | 11 (7 O23 / 0 TR) |
| **Gelişim / Resale U24 (€25M)** | `3-4-3` | €24.08M | €20.55M | €50.89M | **+€30.34M** | 23.47 | 52.3 | 8 (5 O23 / 3 TR) |
| **Üç Büyükler 25-Man (€145M)** | `25-man` | €144.08M | €122.58M | €221.62M | **+€99.04M** | 27.00 | 62.2 | 14 (11 O23 / 11 TR) |

*Note on slot-assignment polish:* In `src/optimization/tactical.py`, `_assign_xi_to_slots` was tuned to weight exact positional compatibility (`compat * 15.0`) above arbitrary MILP flow-bucket tie-breaking (`bucket_bonus = 2.0`), ensuring natural role alignment across every XI (e.g., in **Üç Büyükler €80M `4-2-3-1`**, `Damián Rodríguez (DM)` occupies `LDM`, `Lucas Torreira (DM)` occupies `RDM`, and `Kamory Doumbia (AM)` occupies `AM`).

---

## 4. Sensitivity, Pareto Frontier, TFF Policy Shadow Costs & Objective Ablation

### 4.1 Budget Pareto Frontier & Two Classical Greedy Traps (`pareto_sensitivity.csv`, `fig07`)
Across 10 budgets from €15M to €250M (`4-2-3-1`, TFF `12+2`, `w1 = w2 = 0.50`):
- **0-1 ILP Global Optimum:** Smoothly concave, monotonically increasing from `Z* = 7.0864` (€15M, `∑ΔV = +€13.05M`, `Perf = 55.0`) to `Z* = 8.6180` (€250M, `∑ΔV = +€162.72M`, `Perf = 77.6`), maintaining 100% strict feasibility on all 6 constraints.
- **Greedy Heuristic 1 — Value-Density (`score_per_euro`):** Falls into the *Penny-Stock / Quality-Floor Trap*, selecting ultra-low-cost players (`avg_perf = 26.75 < 55.0`, `Z = 6.3316` flat across all budgets) — **0-1 ILP delivers +11.92% to +36.11% objective lift** while guaranteeing strict constraint satisfaction.
- **Greedy Heuristic 2 — Highest-Score-First (Canva Slide 14 Counterexample):** Falls into the *Knapsack Budget-Exhaustion Trap* at tight/mid budgets (€15M–€75M, completing only 2–7 of 11 slots, `Z = 1.53–4.77` → **ILP lift +70.4% to +410.3%**), and even when completing all 11 slots at €100M–€250M (`Z = 7.92–8.33`), **0-1 ILP still strictly dominates by +3.48% to +4.47%**.

### 4.2 Objective Weight Sensitivity (`weight_sensitivity.csv`, `fig07` Panel B)
Sweeping $w_1 \in [0.0, 1.0]$ ($w_2 = 1 - w_1$) at `B = €80M` (`4-2-3-1`, TFF `12+2`) reveals a textbook economic trade-off frontier:
- Pure Financial Anomaly Weight (`w1 = 0.0`): `Avg Perf = 55.00` (binding quality floor), `∑ΔV = +€72.97M`.
- Balanced Predict-then-Optimize (`w1 = 0.5`): `Avg Perf = 63.89`, `∑ΔV = +€66.50M` (retaining 91% of peak financial arbitrage while lifting sporting quality by +8.9 pts).
- Pure Sporting Quality (`w1 = 1.0`): `Avg Perf = 75.96`, `∑ΔV = +€18.54M` (-74.6% drop in net valuation upside).

### 4.3 TFF Foreign Quota Counterfactual Shadow Costs (`tff_policy_counterfactual.csv`, `fig08` Panel A)
- **Starting XI (`4-2-3-1`, €80M):** Moving from `OPEN_MONEYBALL` (`Z* = 8.2939`, 11 foreign) imposes progressive shadow costs of **`-0.26%`** (`TFF 2024–25`, 10 foreign), **`-1.17%`** (`TFF 2025–26 12+2`, 9 foreign, 2 TR), and **`-2.16%`** (`TFF Legacy 8+3`, 8 foreign, 3 TR, dropping avg perf from 63.9 to 58.1).
- **25-Man Full Squad (€145M):** Restricting from unconstrained `OPEN_MONEYBALL` (`Z* = 18.6014`, `∑ΔV = +€150.64M`) to 14 foreigners (`TFF 2024–25`) imposes a **`-5.52%` composite shadow cost** and **`-€51.60M` in forgone net valuation upside** (`∑ΔV: €150.64M → €99.04M`). Critically, adding the **TFF 2025–26 `12+2` U23 sub-quota** incurs **`0.00%` marginal shadow cost** beyond the 14-foreigner cap because the optimal Moneyball squad naturally selects 3 U23 undervalued foreign talents (`foreign_over_23 = 11 ≤ 12`).

### 4.4 Objective Function Ablation: `perf_score_0_100` vs. Naive `xG+xA` (`objective_ablation.csv`, `fig08` Panel B)
Testing `4-3-3`, €80M, `OPEN_MONEYBALL` proves empirically why our position-calibrated metric is essential:
- **`Mode B` (`perf_score_0_100`):** Balanced quality across all four lines — **GK: 64.7, DEF: 64.7, MID: 66.0, FWD: 59.6** (`∑ΔV = +€69.24M`, Defender budget share `38.8%`).
- **`Mode B0` (Naive `xG+xA` Proposal Baseline):** Severe attacking bias causes **Goalkeepers to collapse to `35.5` (-29.1 pts)** and **Defenders to collapse to `37.3` (-27.4 pts)**, starving defensive investment (`11.7%` of budget vs `46.3%` to forwards) and reducing `∑ΔV` to `+€45.85M`.
- **`Mode A` (Slide 15 Pure `∑ΔV`):** Maximizes raw financial upside (`∑ΔV = +€91.99M`, GK `92.8`), while allowing defensive quality to dip (`52.9`).

### 4.5 Elastic Slack Infeasibility Rescue (`infeasibility_stress_tests.csv`)
All four impossible stress scenarios (`€3M` ultra-low budget, `≤19.0` impossible avg age, `≥98.5` above-ceiling avg perf, `0` foreigners in Premier League-only pool) triggered Stage 2 elastic slack rescue cleanly with **0 crashes**, **100% dual-solver parity (`|ΔZ| ≤ 6.82e-13`)**, complete 11-player rosters, and exact Turkish diagnostic messages identifying every relaxed constraint and required threshold adjustment.

---

## 5. Publication Figures & Visual QA Audit

All three Stage 3/4 300-DPI figures were generated reproducibly via `scripts/run_stage3_experiments.py` and visually inspected via `read_file`:
1. **`reports/figures/fig07_ilp_pareto_and_greedy.png`:** Dual-panel Budget Pareto frontier (0-1 ILP vs both classical greedy traps) + `(w1, w2)` trade-off curve. Clean spacing, zero label overlap.
2. **`reports/figures/fig08_tff_policy_and_ablation.png`:** Dual-panel TFF Policy Shadow Cost (XI €80M + 25-Man €145M with `12+2 U23` zero-marginal-cost callout) + Positional Quality Ablation. Initial inspection caught a legend overlap over the `93` bar and touching `+0.00%` labels; both were fixed (`ylim=(0, 124)`, single `"Baz (0.0%)"` label) and re-verified clean.
3. **`reports/figures/fig09_optimal_squad_pitch_demo.png`:** 300-DPI dark-emerald `mplsoccer.VerticalPitch` rendering of the live optimal **Üç Büyükler €80M `4-2-3-1` (TFF 12+2)** XI with gold selection ring on top opportunity player **Lucas Torreira (`+€13.2M`)**. Initial inspection caught GK card vs LCB/RCB card overlap; `app/pitch_viz.py` was refined to position the GK card cleanly inside the 6-yard box below the GK marker (`pad_bottom=11`), stagger lateral fullback nudges, and abbreviate long club names, then re-verified at 300 DPI with **zero overlapping elements**.

---

## 6. Stage 4 Streamlit Decision Support UI & Regression QA

- **Streamlit 1.69 Deprecation Hygiene:** Replaced all `use_container_width=True` calls with `width="stretch"` across `app/main.py` and `app/tabs/*.py` and added workspace `.streamlit/config.toml` (executive dark palette + telemetry disabled) → **zero Streamlit warnings**.
- **Headless End-to-End `AppTest` (`tests/test_app_smoke.py`):**
  - Booted `app/main.py` against all live Stage 2 & Stage 3 artifacts → verified **0 uncaught exceptions**, **0 `st.error` alerts**, live champion header (`Stacking SLSQP Convex · Test R² = 0.9015`), 11-player `OPTIMAL` dual-verified solve, zero placeholder text.
  - Interactively tightened sidebar sliders (`Budget = €5M`, `Age ≤ 20.5`, `Perf ≥ 85.0`) → verified seamless transition to `OPTIMAL_WITH_SLACK` and clean rendering of the Turkish `ESNEK SLACK` / `Sıkı Kısıt Uyarısı` diagnostic banner.
  - Interactively switched formation to `25-man-squad` → verified automatic 25-man default budget adjustment (`€150M`), safe `optimizer_inspected_player_idx` reset, and clean 25-player `OPTIMAL` rerender.
- **Live Server Loopback HTTP 200 Probe:** Started `streamlit run app/main.py --server.headless true --server.port 8598 --server.address 127.0.0.1` cleanly in-sandbox:
  - `GET /_stcore/health` → **`HTTP 200 'ok'`** (`3.03s` startup)
  - `GET /` → **`HTTP 200`** (`2,943 bytes`, `HAS_STREAMLIT=True`)
  - Graceful server teardown verified (`SERVER_STOPPED_CLEANLY=True`).
- **Full Engineering Regression Suite:**
  ```
  pytest tests/test_data_pipeline.py tests/test_optimization_engine.py tests/test_app_smoke.py -v
  ======================= 28 passed, 3 warnings in 52.51s =======================
  ```
  *(The 3 remaining warnings originate strictly from OR-Tools' internal SWIG C++ import loader in Python 3.12.)*
