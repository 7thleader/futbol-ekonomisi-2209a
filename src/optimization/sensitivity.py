"""Batch Sensitivity, Pareto Frontier, TFF Policy Counterfactual, & Ablation Runners."""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from src.optimization.engine import SquadOptimizer
from src.optimization.greedy import GreedySquadSolver
from src.optimization.schemas import SquadOptimizationRequest


def _jaccard_ids(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(len(a | b), 1)


def run_budget_pareto_frontier(
    optimizer: SquadOptimizer,
    base_request: SquadOptimizationRequest,
    budgets_eur_m: Sequence[float] = (15, 25, 35, 50, 75, 100, 125, 150, 200, 250),
    include_greedy: bool = True,
) -> pd.DataFrame:
    """Sweep maximum budget B_max to trace the Pareto-efficient squad frontier & ILP vs Greedy lift."""
    rows: list[dict] = []
    prev_ids: set[int] | None = None

    for b_m in budgets_eur_m:
        req = base_request.model_copy(
            update={
                "budget_eur": float(b_m) * 1_000_000.0,
                "include_greedy_comparison": include_greedy,
            }
        )
        res = optimizer.solve(req)
        curr_ids = {p.player_id for p in res.selected_players}
        turnover_pct = (
            round((1.0 - _jaccard_ids(prev_ids, curr_ids)) * 100.0, 2)
            if prev_ids is not None
            else 0.0
        )
        prev_ids = curr_ids

        row = {
            "budget_eur_m": float(b_m),
            "status": res.status,
            "strict_feasible": res.strict_feasible,
            "ilp_objective": res.raw_objective_without_penalty,
            "net_objective": res.objective_value,
            "total_cost_eur_m": round(res.total_cost_eur / 1e6, 2),
            "budget_utilization_pct": res.budget_utilization_pct,
            "total_market_value_eur_m": round(res.total_market_value_eur / 1e6, 2),
            "total_fair_value_eur_m": round(res.total_fair_value_eur / 1e6, 2),
            "total_delta_v_eur_m": round(res.total_delta_v_eur / 1e6, 2),
            "avg_perf_score": res.avg_perf_score,
            "avg_fark_log": res.avg_fark_log,
            "avg_age": res.avg_age,
            "foreign_count": res.foreign_count,
            "squad_turnover_vs_prev_pct": turnover_pct,
            "solve_time_ms": res.solve_time_ms,
        }
        if res.greedy_comparison is not None:
            gc = res.greedy_comparison
            # Also evaluate Slide 14 classic star-chasing greedy (`highest_score_first`)
            pool_g = optimizer._filter_pool(req)
            prob_g, _ = optimizer._build_problem(pool_g, req)
            g_top = GreedySquadSolver.solve(prob_g, strategy="highest_score_first")
            row.update(
                {
                    "greedy_status": gc.greedy_status,
                    "greedy_objective": gc.greedy_objective,
                    "greedy_top_status": g_top.status,
                    "greedy_top_objective": round(float(g_top.objective_value), 6),
                    "greedy_top_selected_count": int(len(g_top.selected_indices)),
                    "ilp_vs_greedy_abs_lift": gc.abs_lift,
                    "ilp_vs_greedy_pct_lift": gc.pct_lift,
                    "ilp_vs_greedy_top_pct_lift": (
                        round(((res.raw_objective_without_penalty - g_top.objective_value) / abs(g_top.objective_value)) * 100.0, 2)
                        if abs(g_top.objective_value) > 1e-9
                        else 0.0
                    ),
                    "greedy_total_delta_v_eur_m": round(gc.greedy_total_delta_v_eur / 1e6, 2),
                    "greedy_avg_perf": gc.greedy_avg_perf,
                    "ilp_dominates_greedy": gc.ilp_dominates and (res.raw_objective_without_penalty + 1e-6 >= g_top.objective_value),
                }
            )
        rows.append(row)

    return pd.DataFrame(rows)


def run_weight_tradeoff_sweep(
    optimizer: SquadOptimizer,
    base_request: SquadOptimizationRequest,
    w1_grid: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
) -> pd.DataFrame:
    """Sweep (w1_perf, w2_anomaly = 1 - w1) to trace the Performance vs Anomaly trade-off frontier."""
    rows: list[dict] = []
    prev_ids: set[int] | None = None

    for w1 in w1_grid:
        w1_r = round(float(w1), 4)
        w2_r = round(1.0 - w1_r, 4)
        req = base_request.model_copy(
            update={
                "objective_mode": "composite",
                "w1_perf": w1_r,
                "w2_anomaly": w2_r,
                "include_greedy_comparison": False,
            }
        )
        res = optimizer.solve(req)
        curr_ids = {p.player_id for p in res.selected_players}
        turnover_pct = (
            round((1.0 - _jaccard_ids(prev_ids, curr_ids)) * 100.0, 2)
            if prev_ids is not None
            else 0.0
        )
        prev_ids = curr_ids

        rows.append(
            {
                "w1_perf": w1_r,
                "w2_anomaly": w2_r,
                "status": res.status,
                "strict_feasible": res.strict_feasible,
                "composite_objective": res.raw_objective_without_penalty,
                "avg_perf_score": res.avg_perf_score,
                "avg_fark_log": res.avg_fark_log,
                "total_delta_v_eur_m": round(res.total_delta_v_eur / 1e6, 2),
                "total_cost_eur_m": round(res.total_cost_eur / 1e6, 2),
                "avg_age": res.avg_age,
                "foreign_count": res.foreign_count,
                "squad_turnover_vs_prev_pct": turnover_pct,
                "solve_time_ms": res.solve_time_ms,
            }
        )

    return pd.DataFrame(rows)


def run_tff_policy_counterfactual(
    optimizer: SquadOptimizer,
    base_request: SquadOptimizationRequest,
    presets: Sequence[str] = (
        "OPEN_MONEYBALL",
        "TFF_2024_25_STANDARD",
        "TFF_2025_26_12_PLUS_2",
        "TFF_LEGACY_8_PLUS_3",
    ),
) -> pd.DataFrame:
    """Measure the economic shadow cost of TFF foreign quotas vs open Moneyball benchmark."""
    rows: list[dict] = []
    open_obj: float | None = None

    for preset in presets:
        req = base_request.model_copy(
            update={
                "foreign_rule_preset": preset,
                "max_foreign": None,
                "max_foreign_over_23": None,
                "include_greedy_comparison": False,
            }
        )
        res = optimizer.solve(req)
        if preset == "OPEN_MONEYBALL":
            open_obj = res.raw_objective_without_penalty

        shadow_loss = (
            round(res.raw_objective_without_penalty - open_obj, 6)
            if open_obj is not None
            else 0.0
        )
        shadow_loss_pct = (
            round(100.0 * shadow_loss / max(abs(open_obj), 1e-6), 2)
            if open_obj is not None
            else 0.0
        )

        rows.append(
            {
                "foreign_rule_preset": preset,
                "status": res.status,
                "strict_feasible": res.strict_feasible,
                "objective_value": res.raw_objective_without_penalty,
                "shadow_cost_vs_open": shadow_loss,
                "shadow_cost_pct": shadow_loss_pct,
                "total_cost_eur_m": round(res.total_cost_eur / 1e6, 2),
                "total_delta_v_eur_m": round(res.total_delta_v_eur / 1e6, 2),
                "avg_perf_score": res.avg_perf_score,
                "avg_age": res.avg_age,
                "foreign_count": res.foreign_count,
                "foreign_over_23_count": res.foreign_over_23_count,
                "turkish_domestic_count": res.turkish_domestic_count,
                "n_slack_violations": len(res.slack_violations),
            }
        )

    return pd.DataFrame(rows)


def run_objective_ablation(
    optimizer: SquadOptimizer,
    base_request: SquadOptimizationRequest,
) -> pd.DataFrame:
    """Compare Mode B (position-calibrated perf_score_0_100) vs Mode B0 (naive xG+xA) vs Mode A (Delta V)."""
    configs = [
        ("Mode_B_Position_Calibrated", "composite", "position_calibrated"),
        ("Mode_B0_Proposal_Baseline_xGxA", "composite", "baseline_xg_xa"),
        ("Mode_A_Slide15_Pure_Anomaly", "pure_anomaly", "position_calibrated"),
    ]
    rows: list[dict] = []
    for label, obj_mode, perf_mode in configs:
        req = base_request.model_copy(
            update={
                "objective_mode": obj_mode,
                "perf_metric_mode": perf_mode,
                "min_avg_perf": 0.0 if perf_mode == "baseline_xg_xa" else base_request.min_avg_perf,
            }
        )
        res = optimizer.solve(req)
        pos_perf: dict[str, float] = {}
        pos_budget_share: dict[str, float] = {}
        tot_cost = max(res.total_cost_eur, 1.0)
        for pg in ("GK", "DEF", "MID", "FWD"):
            sub = [p for p in res.selected_players if p.position_group == pg]
            pos_perf[pg] = round(sum(p.perf_score_0_100 for p in sub) / max(len(sub), 1), 2)
            pos_budget_share[pg] = round(100.0 * sum(p.total_cost_eur for p in sub) / tot_cost, 2)

        rows.append(
            {
                "mode_label": label,
                "objective_mode": obj_mode,
                "perf_metric_mode": perf_mode,
                "status": res.status,
                "total_cost_eur_m": round(res.total_cost_eur / 1e6, 2),
                "total_delta_v_eur_m": round(res.total_delta_v_eur / 1e6, 2),
                "avg_perf_score_overall": res.avg_perf_score,
                "avg_baseline_xg_xa": res.avg_baseline_xg_xa,
                "avg_fark_log": res.avg_fark_log,
                "gk_avg_perf": pos_perf["GK"],
                "def_avg_perf": pos_perf["DEF"],
                "mid_avg_perf": pos_perf["MID"],
                "fwd_avg_perf": pos_perf["FWD"],
                "gk_budget_share_pct": pos_budget_share["GK"],
                "def_budget_share_pct": pos_budget_share["DEF"],
                "mid_budget_share_pct": pos_budget_share["MID"],
                "fwd_budget_share_pct": pos_budget_share["FWD"],
                "avg_age": res.avg_age,
            }
        )

    return pd.DataFrame(rows)


def run_solver_equivalence_suite(
    optimizer: SquadOptimizer,
    scenarios: Sequence[tuple[str, SquadOptimizationRequest]],
) -> pd.DataFrame:
    """Execute Gate 3 G3.1 dual-solver parity audit (PuLP COIN-OR CBC vs OR-Tools SCIP)."""
    rows: list[dict] = []
    for name, req in scenarios:
        v_req = req.model_copy(update={"solver": "both_verify"})
        res = optimizer.solve(v_req)
        pr = res.parity_report
        rows.append(
            {
                "scenario": name,
                "formation": res.formation,
                "squad_size": res.squad_size_target,
                "objective_mode": res.objective_mode,
                "status": res.status,
                "strict_feasible": res.strict_feasible,
                "pulp_objective": pr.pulp_objective if pr else None,
                "ortools_objective": pr.ortools_objective if pr else None,
                "abs_diff": pr.abs_diff if pr else None,
                "parity_passed": pr.parity_passed if pr else False,
                "pulp_time_ms": pr.pulp_time_ms if pr else None,
                "ortools_time_ms": pr.ortools_time_ms if pr else None,
                "jaccard_overlap": pr.jaccard_squad_overlap if pr else None,
            }
        )
    return pd.DataFrame(rows)
