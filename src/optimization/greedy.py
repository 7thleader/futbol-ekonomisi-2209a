"""Greedy Heuristic Baselines (Value-Density & Top-Score-First) for ILP Optimality Proofs."""

from __future__ import annotations

from typing import Literal

import numpy as np

from src.optimization.ilp_pulp import PreparedMILPProblem, RawSolverOutput


class GreedySquadSolver:
    """Deterministic greedy squad selection heuristics generalizing Canva Slide 14's counterexample.

    Supports two classical football scouting heuristics:
      - `score_per_euro`: Value-density greedy (picks highest obj_i / cost_i slot-by-slot)
      - `highest_score_first`: Naive star-picking greedy (picks highest obj_i fitting budget)
    """

    @staticmethod
    def solve(
        problem: PreparedMILPProblem,
        strategy: Literal["score_per_euro", "highest_score_first"] = "score_per_euro",
    ) -> RawSolverOutput:
        """Execute greedy selection respecting budget, slots, foreign quotas, and pins."""
        n = problem.n_players
        excluded = set(problem.exclude_indices)
        selected: list[int] = []
        selected_set: set[int] = set()
        bucket_assign: dict[int, str] = {}

        # Build slot demand queue: list of (bucket_id, candidate_indices)
        slot_queue: list[tuple[str, list[int]]] = []
        if problem.strict_sub_positions and problem.role_buckets:
            # Fill scarcest buckets first (smallest candidate pool) to maximize feasibility
            buckets_sorted = sorted(
                problem.role_buckets,
                key=lambda b: len(problem.bucket_elig.get(b.bucket_id, [])),
            )
            for b in buckets_sorted:
                cands = [i for i in problem.bucket_elig.get(b.bucket_id, []) if i not in excluded]
                for _ in range(b.required_count):
                    slot_queue.append((b.bucket_id, cands))
        else:
            # Primary position bounds queue (minimum counts first, then remaining flexible slots)
            pos_to_idx: dict[str, list[int]] = {}
            for i, pg in enumerate(problem.pos_groups):
                if i not in excluded:
                    pos_to_idx.setdefault(pg, []).append(i)
            for pg, (lo, _) in sorted(problem.pos_bounds.items(), key=lambda kv: len(pos_to_idx.get(kv[0], []))):
                for _ in range(lo):
                    slot_queue.append((f"POS_{pg}", pos_to_idx.get(pg, [])))
            while len(slot_queue) < problem.squad_size:
                all_cands = [i for i in range(n) if i not in excluded]
                slot_queue.append(("FLEX", all_cands))

        # Pre-seed any hard-included players
        remaining_budget = float(problem.budget_m)
        foreign_used = 0
        foreign_o23_used = 0
        pos_used: dict[str, int] = {}

        for inc_i in problem.include_indices:
            if inc_i in excluded or inc_i in selected_set:
                continue
            selected.append(inc_i)
            selected_set.add(inc_i)
            remaining_budget -= float(problem.costs_m[inc_i])
            foreign_used += int(problem.is_foreign[inc_i])
            foreign_o23_used += int(problem.is_foreign_over23[inc_i])
            pg = problem.pos_groups[inc_i]
            pos_used[pg] = pos_used.get(pg, 0) + 1
            # Consume first matching slot in queue
            for s_idx, (bid, cands) in enumerate(slot_queue):
                if inc_i in cands:
                    bucket_assign[int(problem.player_ids[inc_i])] = bid
                    slot_queue.pop(s_idx)
                    break

        def _rank_key(idx: int) -> float:
            obj = float(problem.obj_coeffs[idx])
            cost = max(float(problem.costs_m[idx]), 0.15)
            if strategy == "highest_score_first":
                return obj
            # Value-density greedy: obj / cost when obj > 0, else obj * cost to prefer cheaper non-positives
            return (obj / cost) if obj > 0 else (obj * (1.0 + cost))

        # Estimate minimum reserve cost per remaining unfilled slot
        min_costs = [
            min((float(problem.costs_m[c]) for c in cands if c not in selected_set), default=0.0)
            for _, cands in slot_queue
        ]

        # Fill each remaining slot greedily
        for step_idx, (bid, cands) in enumerate(slot_queue):
            # Classic naive star-picking greedy does not look ahead with budget reserves
            reserve_needed = (
                sum(min_costs[step_idx + 1 :]) if strategy == "score_per_euro" else 0.0
            )
            avail_cands = [i for i in cands if i not in selected_set]

            # Enforce upper position bounds in flexible mode
            if not (problem.strict_sub_positions and problem.role_buckets):
                avail_cands = [
                    i
                    for i in avail_cands
                    if pos_used.get(problem.pos_groups[i], 0)
                    < problem.pos_bounds.get(problem.pos_groups[i], (0, problem.squad_size))[1]
                ]

            # Filter by foreign & U23 quotas
            feasible_cands: list[int] = []
            for i in avail_cands:
                if (
                    problem.max_foreign is not None
                    and foreign_used + int(problem.is_foreign[i]) > problem.max_foreign
                ):
                    continue
                if (
                    problem.max_foreign_over_23 is not None
                    and foreign_o23_used + int(problem.is_foreign_over23[i])
                    > problem.max_foreign_over_23
                ):
                    continue
                if float(problem.costs_m[i]) <= remaining_budget - reserve_needed + 1e-9:
                    feasible_cands.append(i)

            # Secondary relaxation if budget reserve was too conservative: allow any fitting remaining budget
            if not feasible_cands:
                for i in avail_cands:
                    if (
                        problem.max_foreign is not None
                        and foreign_used + int(problem.is_foreign[i]) > problem.max_foreign
                    ):
                        continue
                    if (
                        problem.max_foreign_over_23 is not None
                        and foreign_o23_used + int(problem.is_foreign_over23[i])
                        > problem.max_foreign_over_23
                    ):
                        continue
                    if float(problem.costs_m[i]) <= remaining_budget + 1e-9:
                        feasible_cands.append(i)

            if not feasible_cands:
                break

            # Prefer candidates that keep average age reasonable if possible
            age_safe = [
                i
                for i in feasible_cands
                if (
                    (sum(float(problem.ages[s]) for s in selected) + float(problem.ages[i]))
                    / (len(selected) + 1)
                )
                <= problem.max_avg_age + 1.5
            ]
            pick_pool = age_safe if age_safe else feasible_cands
            best_i = max(pick_pool, key=_rank_key)

            selected.append(best_i)
            selected_set.add(best_i)
            remaining_budget -= float(problem.costs_m[best_i])
            foreign_used += int(problem.is_foreign[best_i])
            foreign_o23_used += int(problem.is_foreign_over23[best_i])
            pg = problem.pos_groups[best_i]
            pos_used[pg] = pos_used.get(pg, 0) + 1
            bucket_assign[int(problem.player_ids[best_i])] = bid

        total_obj = float(np.sum(problem.obj_coeffs[selected])) if selected else 0.0
        # Check whether greedy achieved full strict feasibility on ALL constraints
        is_complete = len(selected) == problem.squad_size
        cost_ok = (float(np.sum(problem.costs_m[selected])) <= problem.budget_m + 1e-6) if selected else False
        age_ok = (float(np.mean(problem.ages[selected])) <= problem.max_avg_age + 1e-6) if selected else False
        perf_ok = (float(np.mean(problem.perfs[selected])) >= problem.min_avg_perf - 1e-6) if selected else False
        for_ok = (
            problem.max_foreign is None or foreign_used <= problem.max_foreign
        )
        fo23_ok = (
            problem.max_foreign_over_23 is None or foreign_o23_used <= problem.max_foreign_over_23
        )

        status = (
            "FEASIBLE"
            if (is_complete and cost_ok and age_ok and perf_ok and for_ok and fo23_ok)
            else ("PARTIAL_OR_VIOLATED" if selected else "INFEASIBLE")
        )

        return RawSolverOutput(
            status=status,
            solver_name=f"Greedy ({strategy})",
            solve_time_ms=0.0,
            objective_value=total_obj,
            selected_indices=selected,
            bucket_assignments=bucket_assign,
            slacks={},
        )
