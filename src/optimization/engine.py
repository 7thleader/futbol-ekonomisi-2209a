"""Unified Two-Stage Elastic Dual-Solver 0-1 ILP Optimization Engine (PuLP CBC + OR-Tools SCIP)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.optimization.greedy import GreedySquadSolver
from src.optimization.ilp_ortools import solve_with_ortools
from src.optimization.ilp_pulp import PreparedMILPProblem, RawSolverOutput, solve_with_pulp
from src.optimization.schemas import (
    GreedyComparison,
    SelectedPlayerSlot,
    SlackViolation,
    SolverParityReport,
    SquadOptimizationRequest,
    SquadOptimizationResult,
)
from src.optimization.tactical import (
    FormationBlueprint,
    assign_players_to_pitch_slots,
    build_bucket_eligibility,
    get_formation_blueprint,
    resolve_foreign_limits,
)

PARITY_TOLERANCE: float = 1e-5
_OPT_REV = "2026-12-24-r5"


def _resolve_col(df: pd.DataFrame, candidates: tuple[str, ...], default: Any = None) -> pd.Series:
    for c in candidates:
        if c in df.columns:
            return df[c]
    if default is not None:
        return pd.Series(default, index=df.index)
    raise KeyError(f"Required column missing; tried aliases {candidates}")


def normalize_scored_pool(df: pd.DataFrame) -> pd.DataFrame:
    """Adapt Stage 2 scored DataFrame (or contract-compatible DataFrame) to canonical optimizer schema."""
    out = df.copy()
    out["player_id"] = _resolve_col(out, ("player_id",)).astype(np.int64)
    out["player_name"] = _resolve_col(out, ("player_name", "name")).astype(str)
    out["club_name"] = _resolve_col(out, ("club_name", "current_club_name"), "Unknown").astype(str)
    out["league_id"] = _resolve_col(out, ("league_id", "league_code"), "UNKNOWN").astype(str)
    out["position_group"] = _resolve_col(out, ("position_group", "primary_pos")).astype(str)
    out["sub_position"] = _resolve_col(out, ("sub_position",), "").astype(str)
    out["canonical_sub_pos"] = _resolve_col(out, ("canonical_sub_pos",), "").astype(str)
    out["foot"] = _resolve_col(out, ("foot",), "right").fillna("right").astype(str)

    out["age_at_snapshot"] = pd.to_numeric(
        _resolve_col(out, ("age_at_snapshot", "age")), errors="coerce"
    ).fillna(25.0).astype(np.float64)
    out["minutes_played"] = pd.to_numeric(
        _resolve_col(out, ("minutes_played",), 900), errors="coerce"
    ).fillna(900).astype(np.int32)

    out["is_foreign_tr"] = pd.to_numeric(
        _resolve_col(out, ("is_foreign_tr", "is_foreign_tr1"), 1), errors="coerce"
    ).fillna(1).astype(np.int8)
    out["is_u23"] = (
        pd.to_numeric(out["is_u23"], errors="coerce").fillna(0).astype(np.int8)
        if "is_u23" in out.columns
        else (out["age_at_snapshot"] <= 23.0).astype(np.int8)
    )

    out["market_value_eur"] = pd.to_numeric(
        _resolve_col(out, ("market_value_eur", "market_value_in_eur")), errors="coerce"
    ).astype(np.float64)
    out["annual_wage_eur"] = pd.to_numeric(
        _resolve_col(out, ("annual_wage_eur",), 0.0), errors="coerce"
    ).fillna(0.0).astype(np.float64)

    out["fair_value_eur"] = pd.to_numeric(
        _resolve_col(out, ("fair_value_eur_duan", "fair_value_eur")), errors="coerce"
    ).astype(np.float64)

    if "delta_v_eur" in out.columns:
        out["delta_v_eur"] = pd.to_numeric(out["delta_v_eur"], errors="coerce").astype(np.float64)
    elif "value_gap_eur" in out.columns:
        out["delta_v_eur"] = pd.to_numeric(out["value_gap_eur"], errors="coerce").astype(np.float64)
    else:
        out["delta_v_eur"] = (out["fair_value_eur"] - out["market_value_eur"]).astype(np.float64)

    if "fark_log" in out.columns:
        out["fark_log"] = pd.to_numeric(out["fark_log"], errors="coerce").astype(np.float64)
    else:
        out["fark_log"] = np.log(
            out["fair_value_eur"].clip(lower=1.0) / out["market_value_eur"].clip(lower=1.0)
        ).astype(np.float64)

    out["perf_score_0_100"] = pd.to_numeric(
        _resolve_col(out, ("perf_score_0_100",), 50.0), errors="coerce"
    ).fillna(50.0).clip(0.0, 100.0).astype(np.float64)
    out["perf_score_baseline_xg_xa"] = pd.to_numeric(
        _resolve_col(out, ("perf_score_baseline_xg_xa",), out["perf_score_0_100"]),
        errors="coerce",
    ).fillna(0.0).clip(0.0, 100.0).astype(np.float64)

    # Pre-compute global pool-invariant normalized [0, 1] Fark score so subsets share identical scale
    if "norm_fark" in out.columns and out["norm_fark"].notna().all():
        out["_fark_norm"] = pd.to_numeric(out["norm_fark"], errors="coerce").clip(0.0, 1.0)
    elif "fark_norm" in out.columns and out["fark_norm"].notna().all():
        out["_fark_norm"] = pd.to_numeric(out["fark_norm"], errors="coerce").clip(0.0, 1.0)
    else:
        q01 = float(out["fark_log"].quantile(0.01)) if len(out) >= 10 else float(out["fark_log"].min())
        q99 = float(out["fark_log"].quantile(0.99)) if len(out) >= 10 else float(out["fark_log"].max())
        span = max(q99 - q01, 1e-6)
        out["_fark_norm"] = ((out["fark_log"].clip(q01, q99) - q01) / span).clip(0.0, 1.0)

    if "ovr" not in out.columns:
        out["ovr"] = np.nan

    return out


class SquadOptimizer:
    """Production facade orchestrating pool prep, dual exact solvers, slack fallback, & greedy lift."""

    def __init__(self, scored_df: pd.DataFrame) -> None:
        self._full_pool: pd.DataFrame = normalize_scored_pool(scored_df)

    @property
    def full_pool(self) -> pd.DataFrame:
        return self._full_pool

    def _filter_pool(self, req: SquadOptimizationRequest) -> pd.DataFrame:
        df = self._full_pool
        pin_set = set(req.include_player_ids)
        mask = pd.Series(True, index=df.index)

        if req.leagues:
            mask &= df["league_id"].isin(req.leagues)
        if req.min_minutes > 0:
            mask &= df["minutes_played"] >= req.min_minutes
        if req.min_player_perf > 0.0:
            mask &= df["perf_score_0_100"] >= req.min_player_perf
        min_mv = getattr(req, "min_player_market_value_eur", None)
        if min_mv is not None and min_mv > 0.0:
            mask &= df["market_value_eur"] >= min_mv
        min_rank = getattr(req, "min_club_rank_pct", None)
        if min_rank is not None and min_rank > 0.0 and "club_league_rank_pct" in df.columns:
            rank_s = pd.to_numeric(df["club_league_rank_pct"], errors="coerce")
            mask &= rank_s.notna() & (rank_s >= min_rank)
        if req.max_contract_months is not None and "contract_months_remaining" in df.columns:
            cm = pd.to_numeric(df["contract_months_remaining"], errors="coerce")
            mask &= cm.notna() & (cm <= req.max_contract_months)
        if req.min_anomaly_only:
            mask &= df["fark_log"] > 0.0
        if req.max_player_cost_eur is not None:
            cost_col = (
                df["market_value_eur"] + df["annual_wage_eur"]
                if req.cost_mode == "transfer_plus_wage"
                else df["market_value_eur"]
            )
            mask &= cost_col <= req.max_player_cost_eur

        # Pinned include_player_ids always survive pool filtering
        if pin_set:
            mask |= df["player_id"].isin(pin_set)

        return df[mask].reset_index(drop=True)

    def _build_problem(
        self,
        pool: pd.DataFrame,
        req: SquadOptimizationRequest,
    ) -> tuple[PreparedMILPProblem, FormationBlueprint | None]:
        blueprint: FormationBlueprint | None = None
        if req.formation != "custom":
            blueprint = get_formation_blueprint(req.formation)
            squad_size = req.squad_size if req.squad_size is not None else blueprint.squad_size
            use_sub = req.strict_sub_positions and (squad_size == blueprint.squad_size)
            pos_bounds = (
                req.custom_pos_bounds
                if req.custom_pos_bounds is not None
                else {k: (v, v) for k, v in blueprint.position_counts.items()}
            )
            role_buckets = blueprint.role_buckets if use_sub else ()
            bucket_elig = build_bucket_eligibility(pool, blueprint) if use_sub else {}
        else:
            squad_size = req.squad_size if req.squad_size is not None else 11
            use_sub = False
            pos_bounds = req.custom_pos_bounds or {}
            role_buckets = ()
            bucket_elig = {}

        # Effective costs in EUR Millions (for optimal numerical conditioning)
        if req.cost_mode == "transfer_plus_wage":
            costs_eur = pool["market_value_eur"].to_numpy(dtype=np.float64) + pool[
                "annual_wage_eur"
            ].to_numpy(dtype=np.float64)
        else:
            costs_eur = pool["market_value_eur"].to_numpy(dtype=np.float64)
        costs_m = costs_eur / 1_000_000.0
        budget_m = float(req.budget_eur) / 1_000_000.0

        # Objective coefficients
        if req.objective_mode == "pure_anomaly":
            obj_coeffs = pool["delta_v_eur"].to_numpy(dtype=np.float64) / 1_000_000.0
        else:
            if req.perf_metric_mode == "baseline_xg_xa":
                perf_norm = pool["perf_score_baseline_xg_xa"].to_numpy(dtype=np.float64) / 100.0
            else:
                perf_norm = pool["perf_score_0_100"].to_numpy(dtype=np.float64) / 100.0
            fark_norm = pool["_fark_norm"].to_numpy(dtype=np.float64)
            obj_coeffs = req.w1_perf * perf_norm + req.w2_anomaly * fark_norm

        # Regulatory foreign player caps (including TFF 2025-26 12+2 U23 linear constraint!)
        max_foreign, max_foreign_o23 = resolve_foreign_limits(
            preset=req.foreign_rule_preset,
            squad_size=squad_size,
            override_max_foreign=req.max_foreign,
            override_max_foreign_over_23=req.max_foreign_over_23,
        )

        is_foreign = pool["is_foreign_tr"].to_numpy(dtype=np.int8)
        is_u23 = pool["is_u23"].to_numpy(dtype=np.int8)
        is_foreign_o23 = ((is_foreign == 1) & (is_u23 == 0)).astype(np.int8)

        # Pinning indices
        pid_to_idx = {int(pid): idx for idx, pid in enumerate(pool["player_id"].tolist())}
        inc_idx = tuple(pid_to_idx[pid] for pid in req.include_player_ids if pid in pid_to_idx)
        exc_idx = tuple(pid_to_idx[pid] for pid in req.exclude_player_ids if pid in pid_to_idx)

        # Well-conditioned dynamic Stage 2 elastic slack penalties
        abs_sorted = np.sort(np.abs(obj_coeffs))[::-1]
        top_k_sum = float(np.sum(abs_sorted[: min(squad_size, len(abs_sorted))]))
        m_pen = max(25.0, 10.0 * top_k_sum)
        budget_unit_m = max(budget_m * max(req.slack_tolerance_pct, 0.01), 0.5)

        problem = PreparedMILPProblem(
            n_players=len(pool),
            player_ids=pool["player_id"].to_numpy(dtype=np.int64),
            obj_coeffs=obj_coeffs,
            costs_m=costs_m,
            ages=pool["age_at_snapshot"].to_numpy(dtype=np.float64),
            perfs=pool["perf_score_0_100"].to_numpy(dtype=np.float64),
            is_foreign=is_foreign,
            is_foreign_over23=is_foreign_o23,
            pos_groups=pool["position_group"].astype(str).tolist(),
            squad_size=squad_size,
            budget_m=budget_m,
            max_avg_age=float(req.max_avg_age),
            min_avg_perf=float(req.min_avg_perf),
            max_foreign=max_foreign,
            max_foreign_over_23=max_foreign_o23,
            strict_sub_positions=use_sub,
            role_buckets=role_buckets,
            bucket_elig=bucket_elig,
            pos_bounds=pos_bounds,
            include_indices=inc_idx,
            exclude_indices=exc_idx,
            penalty_budget=m_pen / budget_unit_m,
            penalty_age=(1.5 * m_pen) / max(squad_size, 1),
            penalty_perf=(0.20 * m_pen) / max(squad_size, 1),
            penalty_foreign=2.0 * m_pen,
            penalty_foreign_over23=1.5 * m_pen,
        )
        return problem, blueprint

    def _run_backend(
        self,
        problem: PreparedMILPProblem,
        solver_choice: str,
        enable_slack: bool,
        time_limit_sec: float,
    ) -> tuple[RawSolverOutput, SolverParityReport | None]:
        if solver_choice == "pulp":
            return solve_with_pulp(problem, enable_slack=enable_slack, time_limit_sec=time_limit_sec), None
        if solver_choice == "ortools":
            return solve_with_ortools(problem, enable_slack=enable_slack, time_limit_sec=time_limit_sec), None

        # both_verify: solve identically on PuLP (COIN-OR CBC) AND Google OR-Tools (SCIP)
        out_pulp = solve_with_pulp(problem, enable_slack=enable_slack, time_limit_sec=time_limit_sec)
        out_ort = solve_with_ortools(problem, enable_slack=enable_slack, time_limit_sec=time_limit_sec)

        parity: SolverParityReport | None = None
        if out_pulp.status == "OPTIMAL" and out_ort.status == "OPTIMAL":
            abs_diff = abs(out_pulp.objective_value - out_ort.objective_value)
            denom = max(abs(out_pulp.objective_value), abs(out_ort.objective_value), 1.0)
            rel_diff = abs_diff / denom
            set_p = set(out_pulp.selected_indices)
            set_o = set(out_ort.selected_indices)
            jaccard = len(set_p & set_o) / max(len(set_p | set_o), 1)
            parity = SolverParityReport(
                pulp_objective=round(out_pulp.objective_value, 8),
                ortools_objective=round(out_ort.objective_value, 8),
                abs_diff=abs_diff,
                rel_diff=rel_diff,
                parity_passed=bool(abs_diff <= PARITY_TOLERANCE),
                tolerance=PARITY_TOLERANCE,
                pulp_time_ms=round(out_pulp.solve_time_ms, 2),
                ortools_time_ms=round(out_ort.solve_time_ms, 2),
                jaccard_squad_overlap=round(jaccard, 4),
            )
            # Pick primary output (PuLP CBC) while attaching combined solver name
            combined = RawSolverOutput(
                status=out_pulp.status,
                solver_name=f"{out_pulp.solver_name} + {out_ort.solver_name}",
                solve_time_ms=out_pulp.solve_time_ms + out_ort.solve_time_ms,
                objective_value=out_pulp.objective_value,
                selected_indices=out_pulp.selected_indices,
                bucket_assignments=out_pulp.bucket_assignments,
                slacks=out_pulp.slacks,
            )
            return combined, parity

        primary = out_pulp if out_pulp.status == "OPTIMAL" else out_ort
        return primary, parity

    def _build_slack_violations(
        self,
        problem: PreparedMILPProblem,
        slacks: dict[str, float],
        sel_df: pd.DataFrame,
        total_cost_m: float,
    ) -> list[SlackViolation]:
        violations: list[SlackViolation] = []
        k = max(problem.squad_size, 1)

        s_b = float(slacks.get("budget", 0.0))
        if s_b > 1e-5:
            violations.append(
                SlackViolation(
                    constraint_name="budget",
                    limit_value=round(problem.budget_m * 1e6, 2),
                    achieved_value=round(total_cost_m * 1e6, 2),
                    slack_amount=round(s_b * 1e6, 2),
                    penalty_applied=round(s_b * problem.penalty_budget, 4),
                    unit="EUR",
                    turkish_message=(
                        f"Bütçe kısıtı €{s_b:.2f}M aşıldı (Limit: €{problem.budget_m:.1f}M, "
                        f"Gereken: €{total_cost_m:.2f}M). Bütçeyi en az €{total_cost_m:.1f}M'ye yükseltmeniz önerilir."
                    ),
                )
            )

        s_age = float(slacks.get("max_avg_age", 0.0))
        if s_age > 1e-5:
            ach_age = float(sel_df["age_at_snapshot"].mean())
            excess_yr = s_age / k
            violations.append(
                SlackViolation(
                    constraint_name="max_avg_age",
                    limit_value=round(problem.max_avg_age, 2),
                    achieved_value=round(ach_age, 2),
                    slack_amount=round(excess_yr, 2),
                    penalty_applied=round(s_age * problem.penalty_age, 4),
                    unit="yıl (ortalama)",
                    turkish_message=(
                        f"Yaş ortalaması sınırı +{excess_yr:.2f} yıl aşıldı "
                        f"(Limit: {problem.max_avg_age:.1f}, Gerçekleşen: {ach_age:.2f})."
                    ),
                )
            )

        s_perf = float(slacks.get("min_avg_perf", 0.0))
        if s_perf > 1e-5:
            ach_perf = float(sel_df["perf_score_0_100"].mean())
            deficit_pts = s_perf / k
            violations.append(
                SlackViolation(
                    constraint_name="min_avg_perf",
                    limit_value=round(problem.min_avg_perf, 2),
                    achieved_value=round(ach_perf, 2),
                    slack_amount=round(deficit_pts, 2),
                    penalty_applied=round(s_perf * problem.penalty_perf, 4),
                    unit="puan (ortalama)",
                    turkish_message=(
                        f"Minimum performans tabanı -{deficit_pts:.2f} puan altında kaldı "
                        f"(Taban: {problem.min_avg_perf:.1f}, Gerçekleşen: {ach_perf:.2f})."
                    ),
                )
            )

        s_for = float(slacks.get("max_foreign", 0.0))
        if problem.max_foreign is not None and s_for > 1e-4:
            ach_f = int(sel_df["is_foreign_tr"].sum())
            violations.append(
                SlackViolation(
                    constraint_name="max_foreign",
                    limit_value=float(problem.max_foreign),
                    achieved_value=float(ach_f),
                    slack_amount=round(s_for, 2),
                    penalty_applied=round(s_for * problem.penalty_foreign, 4),
                    unit="oyuncu",
                    turkish_message=(
                        f"Yabancı oyuncu kontenjanı +{int(round(s_for))} oyuncu aşıldı "
                        f"(Limit: {problem.max_foreign}, Gerçekleşen: {ach_f})."
                    ),
                )
            )

        s_fo23 = float(slacks.get("max_foreign_over_23", 0.0))
        if problem.max_foreign_over_23 is not None and s_fo23 > 1e-4:
            ach_fo23 = int(((sel_df["is_foreign_tr"] == 1) & (sel_df["is_u23"] == 0)).sum())
            violations.append(
                SlackViolation(
                    constraint_name="max_foreign_over_23",
                    limit_value=float(problem.max_foreign_over_23),
                    achieved_value=float(ach_fo23),
                    slack_amount=round(s_fo23, 2),
                    penalty_applied=round(s_fo23 * problem.penalty_foreign_over23, 4),
                    unit="oyuncu (23+ yabancı)",
                    turkish_message=(
                        f"TFF 12+2 (23 yaş üstü yabancı) sınırı +{int(round(s_fo23))} oyuncu aşıldı "
                        f"(Limit: {problem.max_foreign_over_23}, Gerçekleşen: {ach_fo23})."
                    ),
                )
            )

        return violations

    def solve(self, req: SquadOptimizationRequest) -> SquadOptimizationResult:
        """Execute Two-Stage Elastic 0-1 ILP optimization with optional parity & greedy checks."""
        pool = self._filter_pool(req)
        problem, blueprint = self._build_problem(pool, req)

        if len(pool) < problem.squad_size:
            return SquadOptimizationResult(
                status="INFEASIBLE",
                solver_used=req.solver,
                solve_time_ms=0.0,
                strict_feasible=False,
                objective_mode=req.objective_mode,
                perf_metric_mode=req.perf_metric_mode,
                formation=req.formation,
                squad_size_target=problem.squad_size,
                candidate_pool_size=len(pool),
                objective_value=0.0,
                raw_objective_without_penalty=0.0,
                budget_eur=req.budget_eur,
                diagnostics_message=(
                    f"Aday havuzunda yalnızca {len(pool)} oyuncu var; "
                    f"hedef {problem.squad_size} kişilik kadro kurulamıyor. Filtreleri genişletin."
                ),
            )

        # Stage 1: Strict hard-constrained solve (s_k == 0)
        raw_out, parity_report = self._run_backend(
            problem=problem,
            solver_choice=req.solver,
            enable_slack=False,
            time_limit_sec=req.time_limit_sec,
        )
        used_slack = False

        # Stage 2: Automatic Elastic Slack fallback ONLY if Stage 1 is infeasible and allow_slack=True
        if raw_out.status != "OPTIMAL" and req.allow_slack:
            raw_out, parity_report = self._run_backend(
                problem=problem,
                solver_choice=req.solver,
                enable_slack=True,
                time_limit_sec=req.time_limit_sec,
            )
            used_slack = True

        if raw_out.status != "OPTIMAL" or not raw_out.selected_indices:
            return SquadOptimizationResult(
                status="INFEASIBLE",
                solver_used=raw_out.solver_name,
                solve_time_ms=round(raw_out.solve_time_ms, 2),
                strict_feasible=False,
                objective_mode=req.objective_mode,
                perf_metric_mode=req.perf_metric_mode,
                formation=req.formation,
                squad_size_target=problem.squad_size,
                candidate_pool_size=len(pool),
                objective_value=0.0,
                raw_objective_without_penalty=0.0,
                budget_eur=req.budget_eur,
                diagnostics_message=(
                    "Katı mevki/alt-mevki veya sabitlenmiş oyuncu (pin) kısıtları bu oyuncu havuzunda "
                    "matematiksel olarak karşılanamadı. Alt-mevki kısıtını gevşetin veya lig filtresini genişletin."
                ),
            )

        sel_idx = raw_out.selected_indices
        sel_df = pool.iloc[sel_idx].copy()
        sel_df["opt_obj_contrib"] = problem.obj_coeffs[sel_idx]
        sel_df["opt_cost_eur"] = problem.costs_m[sel_idx] * 1_000_000.0

        # Assign concrete pitch slots & (x, y) coordinates
        if blueprint is not None:
            slot_map = assign_players_to_pitch_slots(
                sel_df, blueprint, raw_out.bucket_assignments
            )
        else:
            slot_map = {
                int(pid): (f"SLOT_{k+1}", str(sub), True, None, None)
                for k, (pid, sub) in enumerate(
                    zip(sel_df["player_id"].tolist(), sel_df["canonical_sub_pos"].tolist())
                )
            }

        selected_slots: list[SelectedPlayerSlot] = []
        for row in sel_df.itertuples(index=False):
            pid = int(row.player_id)
            sid, slabel, is_st, px, py = slot_map.get(
                pid, (f"SLOT_{pid}", str(row.canonical_sub_pos), True, None, None)
            )
            selected_slots.append(
                SelectedPlayerSlot(
                    player_id=pid,
                    player_name=str(row.player_name),
                    club_name=str(row.club_name),
                    league_id=str(row.league_id),
                    position_group=str(row.position_group),
                    sub_position=str(row.sub_position),
                    canonical_sub_pos=str(row.canonical_sub_pos),
                    assigned_slot_id=sid,
                    assigned_slot_label=slabel,
                    is_starter=is_st,
                    pitch_x=px,
                    pitch_y=py,
                    age_at_snapshot=round(float(row.age_at_snapshot), 2),
                    is_foreign_tr=int(row.is_foreign_tr),
                    is_u23=int(row.is_u23),
                    market_value_eur=float(row.market_value_eur),
                    annual_wage_eur=float(row.annual_wage_eur),
                    total_cost_eur=float(row.opt_cost_eur),
                    fair_value_eur=float(row.fair_value_eur),
                    delta_v_eur=float(row.delta_v_eur),
                    fark_log=round(float(row.fark_log), 4),
                    perf_score_0_100=round(float(row.perf_score_0_100), 2),
                    perf_score_baseline_xg_xa=round(float(row.perf_score_baseline_xg_xa), 2),
                    objective_contribution=round(float(row.opt_obj_contrib), 6),
                    ovr=float(row.ovr) if pd.notna(row.ovr) else None,
                )
            )

        # Sort starters first by pitch_x (GK -> DEF -> MID -> FWD), then bench by descending perf_score
        selected_slots.sort(
            key=lambda s: (
                0 if s.is_starter else 1,
                s.pitch_x if s.pitch_x is not None else -s.perf_score_0_100,
                -(s.pitch_y or 0.0),
            )
        )

        total_cost_eur = float(sel_df["opt_cost_eur"].sum())
        total_mv = float(sel_df["market_value_eur"].sum())
        total_wage = float(sel_df["annual_wage_eur"].sum())
        total_fv = float(sel_df["fair_value_eur"].sum())
        total_dv = float(sel_df["delta_v_eur"].sum())
        raw_obj = float(sel_df["opt_obj_contrib"].sum())

        foreign_cnt = int(sel_df["is_foreign_tr"].sum())
        foreign_o23_cnt = int(((sel_df["is_foreign_tr"] == 1) & (sel_df["is_u23"] == 0)).sum())
        domestic_cnt = int(len(sel_df) - foreign_cnt)
        pos_counts = {str(k): int(v) for k, v in sel_df["position_group"].value_counts().items()}

        violations = (
            self._build_slack_violations(problem, raw_out.slacks, sel_df, total_cost_eur / 1e6)
            if used_slack
            else []
        )
        final_status = "OPTIMAL_WITH_SLACK" if violations else "OPTIMAL"

        diag_msg = (
            "Tüm kısıtlar sıfır sapma (slack = 0) ile kesin küresel optimumda sağlandı."
            if not violations
            else " | ".join(v.turkish_message for v in violations)
        )

        # Optional Greedy Baseline comparison
        greedy_cmp: GreedyComparison | None = None
        if req.include_greedy_comparison:
            g_out = GreedySquadSolver.solve(problem, strategy="score_per_euro")
            g_sel = pool.iloc[g_out.selected_indices] if g_out.selected_indices else pool.iloc[0:0]
            g_obj = float(g_out.objective_value)
            g_cost = float(problem.costs_m[g_out.selected_indices].sum() * 1e6) if g_out.selected_indices else 0.0
            g_dv = float(g_sel["delta_v_eur"].sum()) if len(g_sel) else 0.0
            g_perf = float(g_sel["perf_score_0_100"].mean()) if len(g_sel) else 0.0
            abs_lift = raw_obj - g_obj
            pct_lift = (100.0 * abs_lift / max(abs(g_obj), 1e-6)) if g_out.selected_indices else 0.0
            greedy_cmp = GreedyComparison(
                greedy_strategy="score_per_euro",
                greedy_status=g_out.status,
                greedy_objective=round(g_obj, 6),
                ilp_objective=round(raw_obj, 6),
                abs_lift=round(abs_lift, 6),
                pct_lift=round(pct_lift, 2),
                greedy_total_cost_eur=round(g_cost, 2),
                greedy_total_delta_v_eur=round(g_dv, 2),
                greedy_avg_perf=round(g_perf, 2),
                greedy_selected_count=len(g_out.selected_indices),
                ilp_dominates=bool(raw_obj >= g_obj - 1e-6) if g_out.status == "FEASIBLE" else True,
            )

        return SquadOptimizationResult(
            status=final_status,
            solver_used=raw_out.solver_name,
            solve_time_ms=round(raw_out.solve_time_ms, 2),
            strict_feasible=not bool(violations),
            objective_mode=req.objective_mode,
            perf_metric_mode=req.perf_metric_mode,
            formation=req.formation,
            squad_size_target=problem.squad_size,
            candidate_pool_size=len(pool),
            objective_value=round(raw_out.objective_value, 6),
            raw_objective_without_penalty=round(raw_obj, 6),
            selected_players=selected_slots,
            total_cost_eur=round(total_cost_eur, 2),
            budget_eur=float(req.budget_eur),
            budget_utilization_pct=round(100.0 * total_cost_eur / max(req.budget_eur, 1.0), 2),
            total_market_value_eur=round(total_mv, 2),
            total_annual_wage_eur=round(total_wage, 2),
            total_fair_value_eur=round(total_fv, 2),
            total_delta_v_eur=round(total_dv, 2),
            avg_fark_log=round(float(sel_df["fark_log"].mean()), 4),
            avg_age=round(float(sel_df["age_at_snapshot"].mean()), 2),
            avg_perf_score=round(float(sel_df["perf_score_0_100"].mean()), 2),
            avg_baseline_xg_xa=round(float(sel_df["perf_score_baseline_xg_xa"].mean()), 2),
            foreign_count=foreign_cnt,
            foreign_over_23_count=foreign_o23_cnt,
            turkish_domestic_count=domestic_cnt,
            position_counts=pos_counts,
            slack_violations=violations,
            solver_parity_diff=parity_report.abs_diff if parity_report is not None else None,
            parity_report=parity_report,
            greedy_comparison=greedy_cmp,
            diagnostics_message=diag_msg,
        )


def optimize_squad(
    scored_df: pd.DataFrame,
    request: SquadOptimizationRequest,
) -> SquadOptimizationResult:
    """Convenience functional entrypoint wrapping SquadOptimizer."""
    return SquadOptimizer(scored_df).solve(request)
