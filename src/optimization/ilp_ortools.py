"""Google OR-Tools (HiGHS primary, CBC/SCIP fallback) 0-1 ILP backend with TU reformulation."""

from __future__ import annotations

import time

from ortools.linear_solver import pywraplp

from src.optimization.ilp_pulp import PreparedMILPProblem, RawSolverOutput


def _create_ortools_solver(preferred_engine: str | None = None) -> tuple[pywraplp.Solver, str]:
    """Instantiate Google OR-Tools MILP backend (CBC default for <0.5s exact solves; SCIP/HiGHS optional)."""
    candidates = [
        ("CBC_MIXED_INTEGER_PROGRAMMING", "Google OR-Tools (CBC)"),
        ("SCIP", "Google OR-Tools (SCIP)"),
        ("HIGHS", "Google OR-Tools (HiGHS)"),
        ("SAT", "Google OR-Tools (CP-SAT)"),
    ]
    if preferred_engine:
        pe = preferred_engine.upper()
        candidates = sorted(
            candidates, key=lambda item: 0 if (item[0] == pe or pe in item[0]) else 1
        )

    for engine_id, label in candidates:
        solver = pywraplp.Solver.CreateSolver(engine_id)
        if solver is not None:
            if engine_id == "HIGHS":
                solver.SetNumThreads(1)
            elif engine_id == "SAT":
                solver.SetNumThreads(4)
            solver.SuppressOutput()
            return solver, label
    raise RuntimeError("No MILP solver backend available in Google OR-Tools.")


def solve_with_ortools(
    problem: PreparedMILPProblem,
    enable_slack: bool = False,
    time_limit_sec: float = 15.0,
    preferred_engine: str | None = None,
) -> RawSolverOutput:
    """Formulate and solve the identical TU-reduced 0-1 ILP natively in Google OR-Tools."""
    t0 = time.perf_counter()
    solver, solver_label = _create_ortools_solver(preferred_engine=preferred_engine)
    solver.SetTimeLimit(int(time_limit_sec * 1000))
    inf = solver.infinity()

    n = problem.n_players
    use_buckets = bool(problem.strict_sub_positions and problem.role_buckets)

    player_buckets: dict[int, list[str]] = {i: [] for i in range(n)}
    if use_buckets:
        for b in problem.role_buckets:
            for i in problem.bucket_elig.get(b.bucket_id, []):
                player_buckets[i].append(b.bucket_id)
        for inc_i in problem.include_indices:
            if not player_buckets[inc_i]:
                return RawSolverOutput(
                    status="INFEASIBLE",
                    solver_name=solver_label,
                    solve_time_ms=(time.perf_counter() - t0) * 1000.0,
                    objective_value=0.0,
                    selected_indices=[],
                    bucket_assignments={},
                    slacks={},
                )
        active_indices = [i for i in range(n) if player_buckets[i] and i not in problem.exclude_indices]
    else:
        active_indices = [i for i in range(n) if i not in problem.exclude_indices]

    # 1. Binary player decision variables x_i in {0, 1}
    x: dict[int, pywraplp.Variable] = {i: solver.BoolVar(f"x_{i}") for i in active_indices}

    # 2. Totally Unimodular continuous [0, 1] role-flow variables y_{i,b} (multi-bucket players only)
    y: dict[tuple[int, str], pywraplp.Variable] = {}
    if use_buckets:
        for i in active_indices:
            if len(player_buckets[i]) >= 2:
                for bid in player_buckets[i]:
                    y[(i, bid)] = solver.NumVar(0.0, 1.0, f"y_{i}_{bid}")

    # 3. Elastic slack variables (Stage 2 ONLY)
    s_budget = solver.NumVar(0.0, inf, "s_budget") if enable_slack else None
    s_age = solver.NumVar(0.0, inf, "s_age") if enable_slack else None
    s_perf = solver.NumVar(0.0, inf, "s_perf") if enable_slack else None
    s_foreign = (
        solver.NumVar(0.0, inf, "s_foreign")
        if (enable_slack and problem.max_foreign is not None)
        else None
    )
    s_foreign_o23 = (
        solver.NumVar(0.0, inf, "s_foreign_o23")
        if (enable_slack and problem.max_foreign_over_23 is not None)
        else None
    )

    # 4. Objective Function
    obj = solver.Objective()
    for i in active_indices:
        obj.SetCoefficient(x[i], float(problem.obj_coeffs[i]))
    if enable_slack:
        assert s_budget is not None and s_age is not None and s_perf is not None
        obj.SetCoefficient(s_budget, -problem.penalty_budget)
        obj.SetCoefficient(s_age, -problem.penalty_age)
        obj.SetCoefficient(s_perf, -problem.penalty_perf)
        if s_foreign is not None:
            obj.SetCoefficient(s_foreign, -problem.penalty_foreign)
        if s_foreign_o23 is not None:
            obj.SetCoefficient(s_foreign_o23, -problem.penalty_foreign_over23)
    obj.SetMaximization()

    # 5. Constraint 1 — Budget (EUR Millions)
    c_budget = solver.Constraint(-inf, problem.budget_m, "C1_Budget")
    for i in active_indices:
        c_budget.SetCoefficient(x[i], float(problem.costs_m[i]))
    if s_budget is not None:
        c_budget.SetCoefficient(s_budget, -1.0)

    # 6. Constraint 2 — Exact Squad Size K (Hard)
    c_size = solver.Constraint(float(problem.squad_size), float(problem.squad_size), "C2_Squad_Size")
    for i in active_indices:
        c_size.SetCoefficient(x[i], 1.0)

    # 7. Constraint 3 — Positional / Sub-Position Tactical Formation (Hard)
    if use_buckets:
        active_set = set(active_indices)
        for b in problem.role_buckets:
            elig_idx = [i for i in problem.bucket_elig.get(b.bucket_id, []) if i in active_set]
            cb = solver.Constraint(
                float(b.required_count), float(b.required_count), f"C3_Bucket_{b.bucket_id}"
            )
            for i in elig_idx:
                var = x[i] if len(player_buckets[i]) == 1 else y[(i, b.bucket_id)]
                cb.SetCoefficient(var, 1.0)
        for i in active_indices:
            if len(player_buckets[i]) >= 2:
                cl = solver.Constraint(0.0, 0.0, f"C3_Link_{i}")
                cl.SetCoefficient(x[i], -1.0)
                for bid in player_buckets[i]:
                    cl.SetCoefficient(y[(i, bid)], 1.0)
    else:
        for pg, (lo, hi) in problem.pos_bounds.items():
            cp = solver.Constraint(float(lo), float(hi), f"C3_Pos_{pg}")
            for i in active_indices:
                if problem.pos_groups[i] == pg:
                    cp.SetCoefficient(x[i], 1.0)

    # 8. Constraint 4 — Linearized Max Average Age
    c_age = solver.Constraint(-inf, 0.0, "C4_Max_Avg_Age")
    for i in active_indices:
        c_age.SetCoefficient(x[i], float(problem.ages[i] - problem.max_avg_age))
    if s_age is not None:
        c_age.SetCoefficient(s_age, -1.0)

    # 9. Constraint 5 — Min Average Performance Floor
    c_perf = solver.Constraint(0.0, inf, "C5_Min_Avg_Perf")
    for i in active_indices:
        c_perf.SetCoefficient(x[i], float(problem.perfs[i] - problem.min_avg_perf))
    if s_perf is not None:
        c_perf.SetCoefficient(s_perf, 1.0)

    # 10. Constraint 6 — TFF Foreign Quota & TFF 12+2 U23 Linear Constraint
    if problem.max_foreign is not None:
        c_for = solver.Constraint(-inf, float(problem.max_foreign), "C6a_Max_Foreign")
        for i in active_indices:
            if problem.is_foreign[i] == 1:
                c_for.SetCoefficient(x[i], 1.0)
        if s_foreign is not None:
            c_for.SetCoefficient(s_foreign, -1.0)

    if problem.max_foreign_over_23 is not None:
        c_fo23 = solver.Constraint(
            -inf, float(problem.max_foreign_over_23), "C6b_TFF_12_Plus_2"
        )
        for i in active_indices:
            if problem.is_foreign_over23[i] == 1:
                c_fo23.SetCoefficient(x[i], 1.0)
        if s_foreign_o23 is not None:
            c_fo23.SetCoefficient(s_foreign_o23, -1.0)

    # 11. Constraint 7 — User Pinning Overrides (Hard)
    for i in problem.include_indices:
        if i in x:
            x[i].SetLb(1.0)

    status = solver.Solve()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        return RawSolverOutput(
            status="INFEASIBLE" if status == pywraplp.Solver.INFEASIBLE else "ERROR",
            solver_name=solver_label,
            solve_time_ms=elapsed_ms,
            objective_value=0.0,
            selected_indices=[],
            bucket_assignments={},
            slacks={},
        )

    selected = [i for i in active_indices if x[i].solution_value() > 0.5]
    bucket_assign: dict[int, str] = {}
    if use_buckets:
        for i in selected:
            if len(player_buckets[i]) == 1:
                bucket_assign[int(problem.player_ids[i])] = player_buckets[i][0]
            else:
                best_bid = max(
                    player_buckets[i], key=lambda bid: float(y[(i, bid)].solution_value())
                )
                bucket_assign[int(problem.player_ids[i])] = best_bid

    slacks = {
        "budget": float(s_budget.solution_value()) if s_budget is not None else 0.0,
        "max_avg_age": float(s_age.solution_value()) if s_age is not None else 0.0,
        "min_avg_perf": float(s_perf.solution_value()) if s_perf is not None else 0.0,
        "max_foreign": float(s_foreign.solution_value()) if s_foreign is not None else 0.0,
        "max_foreign_over_23": (
            float(s_foreign_o23.solution_value()) if s_foreign_o23 is not None else 0.0
        ),
    }

    return RawSolverOutput(
        status="OPTIMAL",
        solver_name=solver_label,
        solve_time_ms=elapsed_ms,
        objective_value=float(obj.Value()),
        selected_indices=selected,
        bucket_assignments=bucket_assign,
        slacks=slacks,
    )
