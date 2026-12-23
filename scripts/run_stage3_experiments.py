"""Stage 3 Production Experiment & Publication Figure Runner (Gate 3 Evidence Package).

Loads Stage 2's real strictly-OOF scored pool (`data/processed/players_scored_900min.parquet`),
runs dual-solver (PuLP COIN-OR CBC vs Google OR-Tools) verification across 12+ scenarios,
5 club budget archetypes, Budget Pareto frontier vs Greedy, w1/w2 sweep, TFF policy
counterfactuals, perf_score_0_100 vs xG+xA ablation, and 4 infeasible slack stress tests.

Emits all Gate 3 CSV/JSON tables under `reports/tables/` and two 300-DPI academic figures:
  - `reports/figures/fig07_ilp_pareto_and_greedy.png`
  - `reports/figures/fig08_tff_policy_and_ablation.png`
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from app.pitch_viz import render_tactical_pitch
from src.models.config import REPORTS_FIGURES, REPORTS_TABLES, SCORED_900_PATH
from src.optimization.engine import SquadOptimizer
from src.optimization.ilp_ortools import solve_with_ortools
from src.optimization.ilp_pulp import solve_with_pulp
from src.optimization.schemas import SquadOptimizationRequest
from src.optimization.sensitivity import (
    run_budget_pareto_frontier,
    run_objective_ablation,
    run_solver_equivalence_suite,
    run_tff_policy_counterfactual,
    run_weight_tradeoff_sweep,
)
from src.optimization.tactical import get_club_archetypes

matplotlib.use("Agg")


def _plot_fig07_pareto_and_greedy(pareto_df: pd.DataFrame, weight_df: pd.DataFrame, out_path: Path) -> None:
    """Generate 300-DPI academic Figure 7: Budget Pareto (ILP vs Greedy) + w1/w2 Frontier."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Budget Pareto Frontier — 0-1 ILP vs Two Classical Greedy Traps
    x_b = pareto_df["budget_eur_m"].to_numpy()
    y_ilp = pareto_df["ilp_objective"].to_numpy()
    ax1.plot(x_b, y_ilp, marker="o", linewidth=2.6, markersize=6.5, color="#059669", label="0-1 ILP Küresel Optimum")
    if "greedy_objective" in pareto_df.columns:
        y_gr = pareto_df["greedy_objective"].to_numpy()
        ax1.plot(
            x_b,
            y_gr,
            marker="D",
            linewidth=2.0,
            linestyle="--",
            markersize=5.2,
            color="#D97706",
            label="Açgözlü: Değer/€ Oranı (Kalite Tabanı İhlali)",
        )
        ax1.fill_between(x_b, y_gr, y_ilp, color="#10B981", alpha=0.13, label="ILP Optimizasyon Kazancı")
    if "greedy_top_objective" in pareto_df.columns:
        y_gt = pareto_df["greedy_top_objective"].to_numpy()
        ax1.plot(
            x_b,
            y_gt,
            marker="s",
            linewidth=1.9,
            linestyle=":",
            markersize=5.0,
            color="#DC2626",
            label="Açgözlü: En Yüksek Puan Önce (Slayt 14 Tuzağı)",
        )

    ax1.set_title("(A) Bütçe Pareto Etkin Sınırı: 0-1 ILP vs. Açgözlü Sezgiseller", fontsize=11.3, fontweight="bold", pad=10)
    ax1.set_xlabel("Maksimum Transfer & Maaş Bütçesi B_max (Milyon €)", fontsize=10)
    ax1.set_ylabel("Toplam Bileşik Amaç Değeri (Z*)", fontsize=10)
    ax1.set_ylim(0.5, max(y_ilp) * 1.12)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.2, loc="lower right")

    # Panel B: Weight Trade-off Sweep (w1 Performance vs w2 Opportunity)
    w1 = weight_df["w1_perf"].to_numpy()
    perf = weight_df["avg_perf_score"].to_numpy()
    dv = weight_df["total_delta_v_eur_m"].to_numpy()

    l1 = ax2.plot(w1, perf, marker="o", linewidth=2.4, color="#0284C7", label="Ort. Performans Skoru (0–100)")
    ax2.set_xlabel("Performans Ağırlığı w₁  (Fırsat Ağırlığı w₂ = 1 − w₁)", fontsize=10)
    ax2.set_ylabel("Kadro Ortalama Performans Skoru (0–100)", fontsize=10, color="#0284C7")
    ax2.tick_params(axis="y", labelcolor="#0284C7")

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    l2 = ax2_r.plot(w1, dv, marker="s", linewidth=2.4, linestyle="-.", color="#059669", label="Toplam Net Fırsat ∑ΔV (€M)")
    ax2_r.set_ylabel("Toplam Finansal Fırsat ∑ΔV (Milyon €)", fontsize=10, color="#059669")
    ax2_r.tick_params(axis="y", labelcolor="#059669")

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="lower center", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)
    ax2.set_title("(B) Amaç Ağırlık Duyarlılığı (Performans ↔ Finansal Anomali)", fontsize=11.5, fontweight="bold", pad=10)

    fig.tight_layout(pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_fig08_tff_and_ablation(
    tff_xi_df: pd.DataFrame,
    tff_25_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Generate 300-DPI academic Figure 8: TFF Policy Shadow Cost (XI & 25-Man) + xG+xA Positional Ablation."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: TFF Foreign Policy Counterfactual Shadow Cost (% vs Serbest Pazar) — XI (€80M) vs 25-Man (€145M)
    tff_labels = {
        "OPEN_MONEYBALL": "Serbest\n(Kısıtsız)",
        "TFF_2024_25_STANDARD": "TFF 24–25\n(14 / 10+1)",
        "TFF_2025_26_12_PLUS_2": "TFF 25–26\n(12+2 U23)",
        "TFF_LEGACY_8_PLUS_3": "Eski 8+3\n(Sıkı Yerli)",
    }
    presets = list(tff_xi_df["foreign_rule_preset"])
    xs = [tff_labels.get(p, p) for p in presets]
    xi_pct = tff_xi_df["shadow_cost_pct"].to_numpy()
    s25_pct = tff_25_df["shadow_cost_pct"].to_numpy()

    x_pos = np.arange(len(presets))
    w_bar = 0.34
    b1 = ax1.bar(
        x_pos - w_bar / 2,
        xi_pct,
        width=w_bar,
        color="#0284C7",
        edgecolor="#1E293B",
        linewidth=0.7,
        label="İlk 11 (4-2-3-1, B=€80M)",
    )
    b2 = ax1.bar(
        x_pos + w_bar / 2,
        s25_pct,
        width=w_bar,
        color="#D97706",
        edgecolor="#1E293B",
        linewidth=0.7,
        label="25 Kişilik Kadro (B=€145M)",
    )
    ax1.axhline(0.0, color="#334155", linewidth=1.0)
    ax1.text(0.0, 0.22, "Baz (0.0%)", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#059669")
    for bars in (b1, b2):
        for idx_b, b in enumerate(bars):
            if idx_b == 0:
                continue
            v = b.get_height()
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                v - 0.16,
                f"{v:+.2f}%",
                ha="center",
                va="top",
                fontsize=8.1,
                fontweight="bold",
            )
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(xs, fontsize=9.0)
    ax1.set_ylim(min(float(np.min(s25_pct)), -6.0) - 1.35, 1.15)
    ax1.set_ylabel("Amaç Değeri Gölge Maliyeti (ΔZ* %, Serbest Pazara Göre)", fontsize=9.8)
    ax1.set_title("(A) TFF Yabancı Kontenjanı Karşı-Olgusal Gölge Maliyeti", fontsize=11.2, fontweight="bold", pad=10)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5, loc="lower left")
    ax1.annotate(
        "12+2 U23 kuralı:\nGenç Moneyball optimalinde\nek gölge maliyet %0.0",
        xy=(2 + w_bar / 2, float(s25_pct[2])),
        xytext=(0.12, -3.55),
        arrowprops=dict(arrowstyle="->", color="#92400E", lw=1.25, connectionstyle="arc3,rad=0.12"),
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFFBEB", edgecolor="#F59E0B", lw=0.85),
    )

    # Panel B: Positional Quality Ablation (perf_score_0_100 vs naive xG+xA vs Pure Anomaly)
    positions = ["Kaleci (GK)", "Defans (DEF)", "Orta Saha (MID)", "Forvet (FWD)"]
    pos_cols = ["gk_avg_perf", "def_avg_perf", "mid_avg_perf", "fwd_avg_perf"]
    mode_names = {
        "Mode_B_Position_Calibrated": "Mod B: Mevkiye Kalibre (Önerilen)",
        "Mode_B0_Proposal_Baseline_xGxA": "Mod B0: Ham xG+xA (Ablasyon)",
        "Mode_A_Slide15_Pure_Anomaly": "Mod A: Saf Anomali ΔV (Slayt 15)",
    }
    m_colors = ["#059669", "#DC2626", "#D97706"]
    x_idx = np.arange(len(positions))
    width = 0.25

    for idx, row in ablation_df.iterrows():
        vals = [float(row[c]) for c in pos_cols]
        offset = (idx - 1) * width
        b_grp = ax2.bar(
            x_idx + offset,
            vals,
            width=width,
            label=mode_names.get(str(row["mode_label"]), str(row["mode_label"])),
            color=m_colors[idx % len(m_colors)],
            edgecolor="#1E293B",
            linewidth=0.6,
        )
        for bar, v in zip(b_grp, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 1.5,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
            )

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(positions, fontsize=9.5)
    ax2.set_ylim(0, 124)
    ax2.set_ylabel("Seçilen Oyuncuların Ort. Performans Skoru (0–100)", fontsize=9.8)
    ax2.set_title("(B) Amaç Fonksiyonu Ablasyonu: Mevki Kalite Dengesi", fontsize=11.2, fontweight="bold", pad=10)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3, loc="upper right")

    fig.tight_layout(pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_all_stage3_experiments() -> dict[str, Any]:
    """Execute complete Gate 3 live optimization & sensitivity suite on real Stage 2 scored data."""
    if not SCORED_900_PATH.exists():
        raise FileNotFoundError(
            f"Stage 2 scored artifact not found: {SCORED_900_PATH}. Run Stage 2 (`src/models/run_all.py`) first."
        )

    REPORTS_TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS_FIGURES.mkdir(parents=True, exist_ok=True)

    print("[1/7] Loading real Stage 2 strictly-OOF scored pool (900+ min)...")
    scored_900 = pd.read_parquet(SCORED_900_PATH)
    optimizer = SquadOptimizer(scored_900)
    archetypes = get_club_archetypes()
    print(f"      Loaded {len(scored_900):,} real scored players across {scored_900['league_id'].nunique()} leagues.")

    # 1. Dual-Solver Equivalence Suite (12 Standard Scenarios, PuLP CBC vs Google OR-Tools)
    print("[2/7] Running 12-scenario Dual-Solver Equivalence Suite (PuLP CBC vs OR-Tools)...")
    eq_scenarios: list[tuple[str, SquadOptimizationRequest]] = [
        (
            "01_Anadolu_XI_15M_4231_TFF12p2",
            SquadOptimizationRequest(
                budget_eur=15e6, formation="4-2-3-1", max_avg_age=26.5, min_avg_perf=55.0,
                foreign_rule_preset="TFF_2025_26_12_PLUS_2", w1_perf=0.45, w2_anomaly=0.55,
            ),
        ),
        (
            "02_UstOrta_XI_35M_4231_TFF12p2",
            SquadOptimizationRequest(
                budget_eur=35e6, formation="4-2-3-1", max_avg_age=26.0, min_avg_perf=62.0,
                foreign_rule_preset="TFF_2025_26_12_PLUS_2", w1_perf=0.50, w2_anomaly=0.50,
            ),
        ),
        (
            "03_UcBuyukler_XI_80M_4231_TFF12p2",
            SquadOptimizationRequest(
                budget_eur=80e6, formation="4-2-3-1", max_avg_age=27.0, min_avg_perf=68.0,
                foreign_rule_preset="TFF_2025_26_12_PLUS_2", w1_perf=0.60, w2_anomaly=0.40,
            ),
        ),
        (
            "04_Big5_Moneyball_XI_120M_433_Open",
            SquadOptimizationRequest(
                budget_eur=120e6, formation="4-3-3", max_avg_age=25.0, min_avg_perf=70.0,
                foreign_rule_preset="OPEN_MONEYBALL", w1_perf=0.55, w2_anomaly=0.45,
            ),
        ),
        (
            "05_Gelisim_U24_XI_25M_343_TFF12p2",
            SquadOptimizationRequest(
                budget_eur=25e6, formation="3-4-3", max_avg_age=23.5, min_avg_perf=52.0,
                foreign_rule_preset="TFF_2025_26_12_PLUS_2", w1_perf=0.40, w2_anomaly=0.60,
            ),
        ),
        (
            "06_352_Comp_Vonly_90M_Open",
            SquadOptimizationRequest(
                budget_eur=90e6, formation="3-5-2", cost_mode="transfer_only", max_avg_age=26.5,
                min_avg_perf=65.0, foreign_rule_preset="OPEN_MONEYBALL",
            ),
        ),
        (
            "07_442_ModeA_PureAnomaly_60M_TFF8p3",
            SquadOptimizationRequest(
                budget_eur=60e6, formation="4-4-2", objective_mode="pure_anomaly", cost_mode="transfer_only",
                max_avg_age=26.5, min_avg_perf=60.0, foreign_rule_preset="TFF_LEGACY_8_PLUS_3",
            ),
        ),
        (
            "08_433_ModeB0_xGxA_Ablation_80M",
            SquadOptimizationRequest(
                budget_eur=80e6, formation="4-3-3", objective_mode="composite",
                perf_metric_mode="baseline_xg_xa", max_avg_age=26.5, min_avg_perf=0.0,
                foreign_rule_preset="OPEN_MONEYBALL",
            ),
        ),
        (
            "09_UcBuyukler_25Man_145M_TFF12p2",
            SquadOptimizationRequest(
                budget_eur=145e6, formation="25-man-squad", max_avg_age=27.0, min_avg_perf=62.0,
                foreign_rule_preset="TFF_2025_26_12_PLUS_2", w1_perf=0.55, w2_anomaly=0.45,
            ),
        ),
        (
            "10_Big5_25Man_200M_Open",
            SquadOptimizationRequest(
                budget_eur=200e6, formation="25-man-squad", max_avg_age=25.5, min_avg_perf=65.0,
                foreign_rule_preset="OPEN_MONEYBALL", w1_perf=0.55, w2_anomaly=0.45,
            ),
        ),
        (
            "11_TransferPack3_15M_Omurga",
            SquadOptimizationRequest(
                budget_eur=15e6, formation="transfer-pack-3", cost_mode="transfer_only",
                max_avg_age=25.5, min_avg_perf=65.0, foreign_rule_preset="OPEN_MONEYBALL",
            ),
        ),
        (
            "12_TransferPack5_30M_ModeA_Anomaly",
            SquadOptimizationRequest(
                budget_eur=30e6, formation="transfer-pack-5", objective_mode="pure_anomaly",
                cost_mode="transfer_only", max_avg_age=26.0, min_avg_perf=62.0,
                foreign_rule_preset="OPEN_MONEYBALL",
            ),
        ),
    ]
    eq_df = run_solver_equivalence_suite(optimizer, eq_scenarios)
    eq_df.to_csv(REPORTS_TABLES / "solver_equivalence.csv", index=False)

    # Also verify 4 independent solver engines (PuLP CBC, OR-Tools CBC, SCIP, HiGHS) on flagship 4-3-3 €80M
    req_4s = SquadOptimizationRequest(budget_eur=80e6, formation="4-3-3", max_avg_age=26.5, min_avg_perf=65.0)
    pool_4s = optimizer._filter_pool(req_4s)
    prob_4s, _ = optimizer._build_problem(pool_4s, req_4s)
    four_solver_parity = []
    for lbl, out in [
        ("PuLP 4.3.1 (COIN-OR CBC)", solve_with_pulp(prob_4s)),
        ("Google OR-Tools (CBC)", solve_with_ortools(prob_4s, preferred_engine="CBC")),
        ("Google OR-Tools (SCIP)", solve_with_ortools(prob_4s, preferred_engine="SCIP")),
        ("Google OR-Tools (HiGHS)", solve_with_ortools(prob_4s, preferred_engine="HIGHS")),
    ]:
        four_solver_parity.append(
            {
                "solver": lbl,
                "status": out.status,
                "objective": round(out.objective_value, 10),
                "solve_time_ms": round(out.solve_time_ms, 2),
            }
        )

    # 2. Full Reference Squads for All 5 Club Budget Archetypes + 25-Man Squad (for Football Expert G3.6 Audit)
    print("[3/7] Generating reference rosters for 5 Club Archetypes + 25-Man Squad...")
    archetype_squads: dict[str, Any] = {}
    archetype_results_obj: dict[str, Any] = {}
    arch_min_perf = {
        "anadolu_kulubu": 54.0,
        "ust_orta_super_lig": 62.0,
        "uc_buyukler": 68.0,
        "big5_moneyball": 65.0,
        "gelisim_resale_u24": 52.0,
    }
    for arch_key, acfg in archetypes.items():
        req_a = SquadOptimizationRequest(
            budget_eur=float(acfg["budget_xi_eur_m"]) * 1e6,
            formation=str(acfg["default_formation"]),
            max_avg_age=float(acfg["max_avg_age"]),
            min_avg_perf=arch_min_perf.get(arch_key, 60.0),
            foreign_rule_preset=str(acfg["default_regulatory_preset"]),
            w1_perf=float(acfg["recommended_w1_perf"]),
            w2_anomaly=float(acfg["recommended_w2_value"]),
            solver="both_verify",
            include_greedy_comparison=True,
        )
        res_a = optimizer.solve(req_a)
        archetype_results_obj[arch_key] = res_a
        archetype_squads[arch_key] = {
            "label_tr": acfg["label_tr"],
            "request": req_a.model_dump(),
            "result": res_a.model_dump(),
        }
    # Add 25-man flagship squad for Üç Büyükler (€145M, TFF 12+2)
    req_25 = SquadOptimizationRequest(
        budget_eur=145e6,
        formation="25-man-squad",
        max_avg_age=27.0,
        min_avg_perf=62.0,
        foreign_rule_preset="TFF_2025_26_12_PLUS_2",
        w1_perf=0.55,
        w2_anomaly=0.45,
        solver="both_verify",
        include_greedy_comparison=True,
    )
    archetype_squads["uc_buyukler_25man_tff12_2"] = {
        "label_tr": "Üç Büyükler 25 Kişilik Tam Kadro (TFF 12+2 U23, €145M)",
        "request": req_25.model_dump(),
        "result": optimizer.solve(req_25).model_dump(),
    }
    (REPORTS_TABLES / "club_archetype_squads.json").write_text(
        json.dumps(archetype_squads, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 3. 10-Point Budget Pareto Frontier + Greedy vs ILP Optimality Table
    print("[4/7] Running 10-point Budget Pareto Frontier (0-1 ILP vs Greedy Baseline)...")
    base_xi = SquadOptimizationRequest(
        budget_eur=80e6,
        formation="4-2-3-1",
        max_avg_age=26.5,
        min_avg_perf=55.0,
        foreign_rule_preset="TFF_2025_26_12_PLUS_2",
        w1_perf=0.50,
        w2_anomaly=0.50,
        solver="pulp",
    )
    pareto_df = run_budget_pareto_frontier(
        optimizer,
        base_xi,
        budgets_eur_m=(15, 25, 35, 50, 75, 100, 125, 150, 200, 250),
        include_greedy=True,
    )
    pareto_df.to_csv(REPORTS_TABLES / "pareto_sensitivity.csv", index=False)
    pareto_df.to_csv(REPORTS_TABLES / "greedy_vs_ilp.csv", index=False)

    # 4. 11-Point (w1, w2) Weight Trade-Off Sweep
    print("[5/7] Running 11-point (w1, w2) Objective Weight Sweep...")
    weight_df = run_weight_tradeoff_sweep(
        optimizer,
        base_xi.model_copy(update={"budget_eur": 80e6}),
        w1_grid=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    )
    weight_df.to_csv(REPORTS_TABLES / "weight_sensitivity.csv", index=False)

    # 5. TFF Foreign Policy Counterfactual (Starting XI €80M + 25-Man Squad €145M) & xG+xA Ablation
    print("[6/7] Running TFF Policy Counterfactuals, xG+xA Ablation, and Infeasibility Stress Tests...")
    tff_xi_df = run_tff_policy_counterfactual(optimizer, base_xi.model_copy(update={"budget_eur": 80e6}))
    tff_25_df = run_tff_policy_counterfactual(
        optimizer,
        SquadOptimizationRequest(
            budget_eur=145e6, formation="25-man-squad", max_avg_age=27.0, min_avg_perf=62.0, solver="pulp"
        ),
    )
    tff_combined = pd.concat(
        [tff_xi_df.assign(scope="XI_11_80M"), tff_25_df.assign(scope="Squad_25_145M")],
        ignore_index=True,
    )
    tff_combined.to_csv(REPORTS_TABLES / "tff_policy_counterfactual.csv", index=False)

    ablation_df = run_objective_ablation(
        optimizer,
        SquadOptimizationRequest(
            budget_eur=80e6, formation="4-3-3", max_avg_age=26.5, min_avg_perf=62.0,
            foreign_rule_preset="OPEN_MONEYBALL", solver="pulp",
        ),
    )
    ablation_df.to_csv(REPORTS_TABLES / "objective_ablation.csv", index=False)

    # 6. Four Infeasibility / Elastic Slack Stress Tests (Gate 3 G3.3)
    stress_specs = [
        ("Stress_01_UltraLowBudget_3M", dict(budget_eur=3e6, max_avg_age=28.0, min_avg_perf=55.0)),
        ("Stress_02_ImpossibleAge_19yr", dict(budget_eur=150e6, max_avg_age=19.0, min_avg_perf=55.0)),
        ("Stress_03_ImpossiblePerf_98_5", dict(budget_eur=250e6, max_avg_age=30.0, min_avg_perf=98.5)),
        ("Stress_04_ZeroForeign_Big5Only", dict(budget_eur=100e6, max_avg_age=28.0, min_avg_perf=55.0, leagues=["GB1"], foreign_rule_preset="CUSTOM", max_foreign=0)),
    ]
    stress_rows = []
    for s_name, kw in stress_specs:
        s_req = SquadOptimizationRequest(formation="4-3-3", allow_slack=True, solver="both_verify", **kw)
        s_res = optimizer.solve(s_req)
        stress_rows.append(
            {
                "stress_case": s_name,
                "status": s_res.status,
                "strict_feasible": s_res.strict_feasible,
                "selected_count": len(s_res.selected_players),
                "n_violations": len(s_res.slack_violations),
                "violated_constraints": ", ".join(v.constraint_name for v in s_res.slack_violations),
                "parity_passed": s_res.parity_report.parity_passed if s_res.parity_report else False,
                "parity_abs_diff": s_res.parity_report.abs_diff if s_res.parity_report else None,
                "diagnostics_tr": s_res.diagnostics_message,
            }
        )
    stress_df = pd.DataFrame(stress_rows)
    stress_df.to_csv(REPORTS_TABLES / "infeasibility_stress_tests.csv", index=False)

    # 7. Save Consolidated Stage 3 JSON & Generate 300-DPI Publication Figures
    print("[7/7] Writing stage3_optimization_experiments.json and 300-DPI Figures 7 & 8...")
    consolidated = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_scored_file": str(SCORED_900_PATH.relative_to(PROJECT_ROOT)),
        "n_pool_players": int(len(scored_900)),
        "four_solver_parity_proof": four_solver_parity,
        "solver_equivalence": eq_df.to_dict(orient="records"),
        "budget_pareto_frontier": pareto_df.to_dict(orient="records"),
        "weight_tradeoff_sweep": weight_df.to_dict(orient="records"),
        "tff_policy_counterfactual": tff_25_df.to_dict(orient="records"),
        "tff_policy_counterfactual_xi": tff_xi_df.to_dict(orient="records"),
        "objective_ablation": ablation_df.to_dict(orient="records"),
        "infeasibility_stress_tests": stress_rows,
    }
    (REPORTS_TABLES / "stage3_optimization_experiments.json").write_text(
        json.dumps(consolidated, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    _plot_fig07_pareto_and_greedy(
        pareto_df, weight_df, REPORTS_FIGURES / "fig07_ilp_pareto_and_greedy.png"
    )
    _plot_fig08_tff_and_ablation(
        tff_xi_df, tff_25_df, ablation_df, REPORTS_FIGURES / "fig08_tff_policy_and_ablation.png"
    )

    # Generate 300-DPI Figure 9: Live Optimal Squad mplsoccer Tactical Pitch Demo (Üç Büyükler €80M 4-2-3-1 TFF 12+2)
    flagship_res = archetype_results_obj["uc_buyukler"]
    highlight_pid = max(flagship_res.selected_players, key=lambda p: p.delta_v_eur).player_id
    pitch_fig = render_tactical_pitch(
        flagship_res,
        selected_player_id=highlight_pid,
        cost_label="Transfer+Maaş",
    )
    pitch_fig.savefig(
        REPORTS_FIGURES / "fig09_optimal_squad_pitch_demo.png",
        dpi=300,
        bbox_inches="tight",
        facecolor=pitch_fig.get_facecolor(),
    )
    plt.close(pitch_fig)

    print("Stage 3 live optimization experiments & 300-DPI figures (fig07, fig08, fig09) complete!")
    return consolidated


if __name__ == "__main__":
    run_all_stage3_experiments()
