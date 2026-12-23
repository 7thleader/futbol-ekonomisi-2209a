"""Gate 3A QA Suite: Dual-Solver 0-1 ILP Parity (PuLP CBC vs OR-Tools SCIP), Slack & Greedy Proofs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.config import PROCESSED_DIR
from src.optimization.engine import PARITY_TOLERANCE, SquadOptimizer
from src.optimization.greedy import GreedySquadSolver
from src.optimization.ilp_ortools import solve_with_ortools
from src.optimization.ilp_pulp import PreparedMILPProblem, solve_with_pulp
from src.optimization.schemas import SquadOptimizationRequest
from src.optimization.sensitivity import (
    run_budget_pareto_frontier,
    run_objective_ablation,
    run_solver_equivalence_suite,
    run_tff_policy_counterfactual,
    run_weight_tradeoff_sweep,
)


@pytest.fixture(scope="module")
def optimizer_real_pool() -> SquadOptimizer:
    """Load real 1,848-player Stage 1 cohort with a deterministic test-only fair-value fixture.

    Strictly for Phase 3A solver verification prior to Stage 2 ML outputs landing; once Stage 2
    emits `players_scored_900min.parquet`, Stage 3 production runs consume real OOF predictions.
    """
    scored_path = PROCESSED_DIR / "players_scored_900min.parquet"
    if scored_path.exists():
        df = pd.read_parquet(scored_path)
    else:
        df = pd.read_parquet(PROCESSED_DIR / "players_master_900min.parquet").copy()
        # Deterministic test-only log-fair-value proxy grounded in perf_score_0_100 + age
        rng = np.random.default_rng(42)
        z_perf = (df["perf_score_0_100"] - df["perf_score_0_100"].mean()) / df["perf_score_0_100"].std()
        pseudo_fark = np.clip(0.32 * z_perf + rng.normal(0.0, 0.25, size=len(df)), -1.1, 1.1)
        df["fark_log"] = pseudo_fark
        df["fair_value_eur"] = df["market_value_eur"] * np.exp(pseudo_fark)
        df["delta_v_eur"] = df["fair_value_eur"] - df["market_value_eur"]
    return SquadOptimizer(df)


def test_canva_slide14_mini_knapsack_counterexample() -> None:
    """Verify Canva Slide 14's exact counterexample: Greedy picks A (+3.0M), ILP picks B+C (+4.2M)."""
    # Budget = 10M; Player A: cost=8M, dV=+3.0M; Player B: cost=5M, dV=+2.2M; Player C: cost=5M, dV=+2.0M
    problem = PreparedMILPProblem(
        n_players=3,
        player_ids=np.array([1, 2, 3], dtype=np.int64),
        obj_coeffs=np.array([3.0, 2.2, 2.0], dtype=np.float64),
        costs_m=np.array([8.0, 5.0, 5.0], dtype=np.float64),
        ages=np.array([25.0, 24.0, 23.0], dtype=np.float64),
        perfs=np.array([75.0, 74.0, 73.0], dtype=np.float64),
        is_foreign=np.array([0, 0, 0], dtype=np.int8),
        is_foreign_over23=np.array([0, 0, 0], dtype=np.int8),
        pos_groups=["MID", "MID", "MID"],
        squad_size=2,
        budget_m=10.0,
        max_avg_age=30.0,
        min_avg_perf=50.0,
        max_foreign=None,
        max_foreign_over_23=None,
        strict_sub_positions=False,
        role_buckets=(),
        bucket_elig={},
        pos_bounds={"MID": (1, 2)},
        include_indices=(),
        exclude_indices=(),
        penalty_budget=1000.0,
        penalty_age=100.0,
        penalty_perf=100.0,
        penalty_foreign=1000.0,
        penalty_foreign_over23=1000.0,
    )

    # Naive star-picking Greedy selects A (8M, +3.0M) and gets trapped with 2M left!
    g_star = GreedySquadSolver.solve(problem, strategy="highest_score_first")
    assert g_star.selected_indices == [0]
    assert abs(g_star.objective_value - 3.0) < 1e-9

    # Exact 0-1 ILP (BOTH PuLP CBC and OR-Tools SCIP) selects B + C (10M, +4.2M, +40% lift!)
    out_pulp = solve_with_pulp(problem, enable_slack=False)
    out_ort = solve_with_ortools(problem, enable_slack=False)

    assert out_pulp.status == "OPTIMAL"
    assert out_ort.status == "OPTIMAL"
    assert sorted(out_pulp.selected_indices) == [1, 2]
    assert sorted(out_ort.selected_indices) == [1, 2]
    assert abs(out_pulp.objective_value - 4.2) < 1e-9
    assert abs(out_pulp.objective_value - out_ort.objective_value) <= PARITY_TOLERANCE


@pytest.mark.parametrize(
    "formation,budget_m,obj_mode,perf_mode,cost_mode,foreign_preset,strict_sub",
    [
        ("4-3-3", 80.0, "composite", "position_calibrated", "transfer_plus_wage", "OPEN_MONEYBALL", True),
        ("4-2-3-1", 60.0, "composite", "position_calibrated", "transfer_plus_wage", "TFF_2025_26_12_PLUS_2", True),
        ("3-5-2", 90.0, "composite", "position_calibrated", "transfer_only", "OPEN_MONEYBALL", True),
        ("4-4-2", 50.0, "pure_anomaly", "position_calibrated", "transfer_only", "TFF_LEGACY_8_PLUS_3", True),
        ("3-4-3", 100.0, "composite", "baseline_xg_xa", "transfer_plus_wage", "OPEN_MONEYBALL", True),
        ("25-man-squad", 160.0, "composite", "position_calibrated", "transfer_plus_wage", "TFF_2025_26_12_PLUS_2", True),
        ("4-3-3", 75.0, "pure_anomaly", "position_calibrated", "transfer_plus_wage", "OPEN_MONEYBALL", False),
        ("transfer-pack-3", 30.0, "composite", "position_calibrated", "transfer_only", "OPEN_MONEYBALL", True),
        ("transfer-pack-5", 45.0, "pure_anomaly", "position_calibrated", "transfer_only", "OPEN_MONEYBALL", True),
    ],
)
def test_dual_solver_exact_parity_and_hard_constraints(
    optimizer_real_pool: SquadOptimizer,
    formation: str,
    budget_m: float,
    obj_mode: str,
    perf_mode: str,
    cost_mode: str,
    foreign_preset: str,
    strict_sub: bool,
) -> None:
    """Verify |Z_PuLP_CBC - Z_ORTools_SCIP| <= 1e-5, speed <= 3.0s, and 100% hard constraints."""
    req = SquadOptimizationRequest(
        budget_eur=budget_m * 1_000_000.0,
        cost_mode=cost_mode,
        objective_mode=obj_mode,
        perf_metric_mode=perf_mode,
        formation=formation,
        strict_sub_positions=strict_sub,
        max_avg_age=26.5,
        min_avg_perf=60.0,
        foreign_rule_preset=foreign_preset,
        solver="both_verify",
        include_greedy_comparison=True,
    )
    res = optimizer_real_pool.solve(req)

    assert res.status == "OPTIMAL"
    assert res.strict_feasible is True
    assert res.slack_violations == []
    assert res.parity_report is not None
    assert res.parity_report.parity_passed is True
    assert res.parity_report.abs_diff <= PARITY_TOLERANCE

    # Gate 3 speed target: <= 3.0s per individual solver
    assert res.parity_report.pulp_time_ms <= 3000.0
    assert res.parity_report.ortools_time_ms <= 3000.0

    # Hard constraint verification
    assert len(res.selected_players) == res.squad_size_target
    assert res.total_cost_eur <= req.budget_eur + 1e-2
    assert res.avg_age <= req.max_avg_age + 1e-2
    assert res.avg_perf_score >= req.min_avg_perf - 1e-2

    # Goalkeeper & strict cross-line tactical balance checks
    gk_slots = [p for p in res.selected_players if p.assigned_slot_id.startswith("GK")]
    for p in gk_slots:
        assert p.position_group == "GK"

    if formation in ("4-3-3", "4-2-3-1"):
        assert res.position_counts == {"GK": 1, "DEF": 4, "MID": 3, "FWD": 3}
    elif formation == "3-5-2":
        assert res.position_counts.get("GK") == 1
        assert res.position_counts.get("FWD") == 2
        assert 3 <= res.position_counts.get("DEF", 0) <= 5
        assert 3 <= res.position_counts.get("MID", 0) <= 5
    elif formation == "25-man-squad":
        assert res.position_counts == {"GK": 3, "DEF": 8, "MID": 8, "FWD": 6}

    # TFF 12+2 check on 25-man squad
    if formation == "25-man-squad" and foreign_preset == "TFF_2025_26_12_PLUS_2":
        assert res.foreign_count <= 14
        assert res.foreign_over_23_count <= 12

    # TFF 8+3 check on 11-man squad
    if formation == "4-4-2" and foreign_preset == "TFF_LEGACY_8_PLUS_3":
        assert res.foreign_count <= 8
        assert res.turkish_domestic_count >= 3

    # Pitch coordinates verified for 11-man starters
    if res.squad_size_target == 11:
        starters = [p for p in res.selected_players if p.is_starter]
        assert len(starters) == 11
        assert all(p.pitch_x is not None and p.pitch_y is not None for p in starters)

    # ILP >= Greedy optimality theorem (whenever greedy found a strictly feasible squad)
    assert res.greedy_comparison is not None
    if res.greedy_comparison.greedy_status == "FEASIBLE":
        assert res.greedy_comparison.ilp_dominates is True
        assert res.raw_objective_without_penalty >= res.greedy_comparison.greedy_objective - 1e-6


def test_player_pinning_include_and_exclude(optimizer_real_pool: SquadOptimizer) -> None:
    """Verify hard include_player_ids (x_i=1) and exclude_player_ids (x_i=0)."""
    pool = optimizer_real_pool.full_pool
    # Pick a real Süper Lig striker (Youssef En-Nesyri if present, else first ST)
    st_rows = pool[pool["player_id"] == 433049]
    if st_rows.empty:
        st_rows = pool[pool["canonical_sub_pos"] == "ST"].head(1)
    pin_id = int(st_rows.iloc[0]["player_id"])

    # First solve without exclusion to grab a chosen defender to exclude next
    req1 = SquadOptimizationRequest(
        budget_eur=120_000_000.0,
        formation="4-3-3",
        include_player_ids=[pin_id],
        solver="pulp",
    )
    res1 = optimizer_real_pool.solve(req1)
    assert res1.status == "OPTIMAL"
    ids1 = {p.player_id for p in res1.selected_players}
    assert pin_id in ids1

    excl_id = next(p.player_id for p in res1.selected_players if p.player_id != pin_id)
    req2 = req1.model_copy(update={"exclude_player_ids": [excl_id]})
    res2 = optimizer_real_pool.solve(req2)
    assert res2.status == "OPTIMAL"
    ids2 = {p.player_id for p in res2.selected_players}
    assert pin_id in ids2
    assert excl_id not in ids2


@pytest.mark.parametrize(
    "desc,updates,expected_violation",
    [
        (
            "impossible_budget_2m",
            {"budget_eur": 2_000_000.0, "max_avg_age": 30.0, "min_avg_perf": 50.0},
            "budget",
        ),
        (
            "impossible_age_19",
            {"budget_eur": 200_000_000.0, "max_avg_age": 19.0, "min_avg_perf": 50.0},
            "max_avg_age",
        ),
        (
            "impossible_perf_98_5",
            {"budget_eur": 250_000_000.0, "max_avg_age": 30.0, "min_avg_perf": 98.5},
            "min_avg_perf",
        ),
        (
            "combined_extreme_stress",
            {"budget_eur": 2_000_000.0, "max_avg_age": 20.0, "min_avg_perf": 80.0},
            "budget",
        ),
    ],
)
def test_infeasible_slack_fallback_never_crashes_and_matches_across_solvers(
    optimizer_real_pool: SquadOptimizer,
    desc: str,
    updates: dict,
    expected_violation: str,
) -> None:
    """Gate 3 G3.3: Deliberately infeasible specs return OPTIMAL_WITH_SLACK with Turkish diagnostics."""
    base = dict(
        budget_eur=50_000_000.0,
        formation="4-3-3",
        allow_slack=True,
        solver="both_verify",
    )
    base.update(updates)
    req = SquadOptimizationRequest(**base)
    res = optimizer_real_pool.solve(req)

    assert res.status == "OPTIMAL_WITH_SLACK", f"{desc} should trigger slack rescue"
    assert res.strict_feasible is False
    assert len(res.selected_players) == 11
    assert len(res.slack_violations) >= 1
    viol_names = {v.constraint_name for v in res.slack_violations}
    assert expected_violation in viol_names
    assert all(len(v.turkish_message) > 10 for v in res.slack_violations)

    # Dual-solver exact parity MUST hold even in Stage 2 elastic slack mode!
    assert res.parity_report is not None
    assert res.parity_report.parity_passed is True
    assert res.parity_report.abs_diff <= PARITY_TOLERANCE


def test_pareto_monotonicity_and_sensitivity_runners(optimizer_real_pool: SquadOptimizer) -> None:
    """Verify Pareto budget monotonicity, weight sweep, TFF counterfactual, and ablation runners."""
    base = SquadOptimizationRequest(
        budget_eur=60_000_000.0,
        formation="4-2-3-1",
        max_avg_age=26.5,
        min_avg_perf=55.0,
        solver="pulp",
    )

    pareto_df = run_budget_pareto_frontier(
        optimizer_real_pool, base, budgets_eur_m=(20, 40, 70, 110, 160), include_greedy=True
    )
    assert len(pareto_df) == 5
    # Strictly feasible Pareto objective MUST be monotonically non-decreasing with budget!
    feas = pareto_df[pareto_df["strict_feasible"]]
    objs = feas["ilp_objective"].to_numpy()
    assert np.all(np.diff(objs) >= -1e-6), f"Pareto objective not monotone: {objs}"

    w_df = run_weight_tradeoff_sweep(optimizer_real_pool, base, w1_grid=(0.0, 0.25, 0.5, 0.75, 1.0))
    assert len(w_df) == 5
    # Avg performance at w1=1.0 must be >= avg performance at w1=0.0
    assert float(w_df.iloc[-1]["avg_perf_score"]) >= float(w_df.iloc[0]["avg_perf_score"]) - 1e-6

    tff_df = run_tff_policy_counterfactual(optimizer_real_pool, base)
    assert len(tff_df) == 4
    # Open moneyball >= TFF 8+3 objective (relaxing a constraint cannot worsen optimum)
    open_val = float(tff_df.loc[tff_df["foreign_rule_preset"] == "OPEN_MONEYBALL", "objective_value"].iloc[0])
    tff83_val = float(tff_df.loc[tff_df["foreign_rule_preset"] == "TFF_LEGACY_8_PLUS_3", "objective_value"].iloc[0])
    assert open_val >= tff83_val - 1e-6

    abl_df = run_objective_ablation(optimizer_real_pool, base)
    assert len(abl_df) == 3

    eq_df = run_solver_equivalence_suite(
        optimizer_real_pool,
        [
            ("433_comp", base.model_copy(update={"formation": "4-3-3"})),
            ("25man_tff12_2", base.model_copy(update={"formation": "25-man-squad", "budget_eur": 150e6, "foreign_rule_preset": "TFF_2025_26_12_PLUS_2"})),
        ],
    )
    assert eq_df["parity_passed"].all()


def test_min_player_perf_barbell_protection_and_25man_starter_ranking(
    optimizer_real_pool: SquadOptimizer,
) -> None:
    """Verify min_player_perf eliminates low-perf fillers and 25-man starters outrank bench in perf."""
    req_barbell = SquadOptimizationRequest(
        budget_eur=80_000_000.0,
        formation="4-2-3-1",
        max_avg_age=27.0,
        min_avg_perf=65.0,
        min_player_perf=45.0,
        foreign_rule_preset="TFF_2025_26_12_PLUS_2",
        solver="both_verify",
    )
    res_b = optimizer_real_pool.solve(req_barbell)
    assert res_b.status == "OPTIMAL"
    assert len(res_b.selected_players) == 11
    assert res_b.parity_report is not None and res_b.parity_report.parity_passed
    assert all(p.perf_score_0_100 >= 45.0 for p in res_b.selected_players), (
        f"Found player below min_player_perf=45.0: {[p.perf_score_0_100 for p in res_b.selected_players]}"
    )

    # Verify 25-man-squad starting XI is ranked by perf_score_0_100 above bench rotation players
    req_25 = SquadOptimizationRequest(
        budget_eur=145_000_000.0,
        formation="25-man-squad",
        max_avg_age=27.0,
        min_avg_perf=62.0,
        foreign_rule_preset="TFF_2025_26_12_PLUS_2",
        solver="pulp",
    )
    res_25 = optimizer_real_pool.solve(req_25)
    assert res_25.status == "OPTIMAL"
    starters = [p for p in res_25.selected_players if p.is_starter]
    bench = [p for p in res_25.selected_players if not p.is_starter]
    assert len(starters) == 11 and len(bench) == 14
    avg_starter_perf = float(np.mean([p.perf_score_0_100 for p in starters]))
    avg_bench_perf = float(np.mean([p.perf_score_0_100 for p in bench]))
    assert avg_starter_perf > avg_bench_perf + 10.0, (
        f"Expected starters ({avg_starter_perf:.1f}) to outrank bench ({avg_bench_perf:.1f}) cleanly"
    )

