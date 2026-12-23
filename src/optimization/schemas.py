"""Pydantic v2 interface contracts for the Dual-Solver 0-1 ILP Squad Optimization Engine."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

_OPT_REV = "2026-12-24-r5"

CostMode = Literal["transfer_only", "transfer_plus_wage"]
ObjectiveMode = Literal["composite", "pure_anomaly"]
PerfMetricMode = Literal["position_calibrated", "baseline_xg_xa"]
ForeignRulePreset = Literal[
    "OPEN_MONEYBALL",
    "TFF_2025_26_12_PLUS_2",
    "TFF_2024_25_STANDARD",
    "TFF_LEGACY_8_PLUS_3",
    "UEFA_FSR_HOMEGROWN",
    "CUSTOM",
]
SolverChoice = Literal["pulp", "ortools", "both_verify"]
SolveStatus = Literal["OPTIMAL", "OPTIMAL_WITH_SLACK", "INFEASIBLE", "ERROR"]


class SquadOptimizationRequest(BaseModel):
    """Unified request contract for 0-1 ILP squad selection across PuLP and Google OR-Tools."""

    budget_eur: float = Field(..., gt=0.0, description="Maximum transfer/squad budget B_max (EUR)")
    cost_mode: CostMode = Field(
        default="transfer_plus_wage",
        description=(
            "transfer_only (V_i) or transfer_plus_wage "
            "(V_i + W_i; W_i = UEFA Lig-Bazlı Tahmini Brüt Yıllık Maaş Proksisi)"
        ),
    )
    objective_mode: ObjectiveMode = Field(
        default="composite",
        description="composite (TÜBİTAK w1*Norm(Perf)+w2*Norm(Fark)) or pure_anomaly (Slide 15 Delta V_i)",
    )
    perf_metric_mode: PerfMetricMode = Field(
        default="position_calibrated",
        description="position_calibrated (perf_score_0_100) or baseline_xg_xa (proposal ablation)",
    )
    w1_perf: float = Field(default=0.5, ge=0.0, le=1.0)
    w2_anomaly: float = Field(default=0.5, ge=0.0, le=1.0)

    formation: str = Field(
        default="4-3-3",
        description="4-3-3, 4-2-3-1, 3-5-2, 4-4-2, 3-4-3, 25-man-squad, transfer-pack-3, transfer-pack-5, custom",
    )
    squad_size: int | None = Field(
        default=None,
        ge=1,
        le=30,
        description="Derived from formation unless custom",
    )
    custom_pos_bounds: dict[str, tuple[int, int]] | None = Field(
        default=None,
        description="Optional {GK/DEF/MID/FWD: (min, max)} bounds for custom/flexible mode",
    )
    strict_sub_positions: bool = Field(
        default=True,
        description="Enforce sub-position tactical role slots (recommended default)",
    )

    max_avg_age: float = Field(default=26.5, ge=16.0, le=42.0)
    min_avg_perf: float = Field(default=65.0, ge=0.0, le=100.0)
    min_player_perf: float = Field(
        default=0.0,
        ge=0.0,
        le=90.0,
        description="Optional individual player performance floor (Barbell protection; 0 = disabled)",
    )

    foreign_rule_preset: ForeignRulePreset = Field(default="OPEN_MONEYBALL")
    max_foreign: int | None = Field(
        default=None, ge=0, le=30, description="Optional override for max foreign players"
    )
    max_foreign_over_23: int | None = Field(
        default=None,
        ge=0,
        le=30,
        description="Linearized TFF 12+2 constraint: max foreign players aged > 23",
    )

    allow_slack: bool = Field(default=True, description="Enable Stage 2 elastic slack fallback")
    slack_tolerance_pct: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description="Reference budget slack unit scale (default 5%)",
    )

    leagues: list[str] | None = Field(
        default=None, description="Optional league_id filter e.g. ['TR1'] or Big-5"
    )
    min_minutes: int = Field(default=900, ge=0)
    max_contract_months: float | None = Field(
        default=None, gt=0.0, description="Optional Bosman/expiring contract filter (months)"
    )
    max_player_cost_eur: float | None = Field(
        default=None, gt=0.0, description="Optional per-player cost cap"
    )
    min_player_market_value_eur: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional minimum Transfermarkt market value floor (filters micro-value percentage outliers)",
    )
    min_club_rank_pct: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional minimum club league standing percentile (0=bottom/relegated, 1=champion)",
    )
    include_player_ids: list[int] = Field(default_factory=list)
    exclude_player_ids: list[int] = Field(default_factory=list)
    min_anomaly_only: bool = Field(
        default=False, description="If True, restrict candidate pool to undervalued (fark_log > 0)"
    )

    solver: SolverChoice = Field(default="pulp")
    time_limit_sec: float = Field(default=15.0, gt=0.0, le=300.0)
    include_greedy_comparison: bool = Field(default=False)

    @model_validator(mode="after")
    def _validate_request(self) -> "SquadOptimizationRequest":
        if self.objective_mode == "composite" and abs((self.w1_perf + self.w2_anomaly) - 1.0) > 1e-6:
            raise ValueError(
                f"In composite mode w1_perf + w2_anomaly must equal 1.0 (got {self.w1_perf} + {self.w2_anomaly})"
            )
        overlap = set(self.include_player_ids) & set(self.exclude_player_ids)
        if overlap:
            raise ValueError(f"Players cannot be both included and excluded: {sorted(overlap)}")
        return self


class SlackViolation(BaseModel):
    """Structured explanation of a single relaxed constraint during Stage 2 elastic solving."""

    constraint_name: Literal["budget", "max_avg_age", "min_avg_perf", "max_foreign", "max_foreign_over_23"]
    limit_value: float
    achieved_value: float
    slack_amount: float
    penalty_applied: float
    unit: str
    turkish_message: str


class SolverParityReport(BaseModel):
    """Cross-solver equivalence telemetry between PuLP (CBC) and Google OR-Tools (SCIP)."""

    pulp_objective: float
    ortools_objective: float
    abs_diff: float
    rel_diff: float
    parity_passed: bool
    tolerance: float = 1e-5
    pulp_time_ms: float
    ortools_time_ms: float
    jaccard_squad_overlap: float


class GreedyComparison(BaseModel):
    """Quantitative optimality lift comparison of 0-1 ILP vs Greedy heuristic baselines."""

    greedy_strategy: str
    greedy_status: str
    greedy_objective: float
    ilp_objective: float
    abs_lift: float
    pct_lift: float
    greedy_total_cost_eur: float
    greedy_total_delta_v_eur: float
    greedy_avg_perf: float
    greedy_selected_count: int
    ilp_dominates: bool


class SelectedPlayerSlot(BaseModel):
    """Single selected player with tactical pitch assignment and financial/performance KPIs."""

    player_id: int
    player_name: str
    club_name: str
    league_id: str
    position_group: str
    sub_position: str
    canonical_sub_pos: str
    assigned_slot_id: str
    assigned_slot_label: str
    is_starter: bool = True
    pitch_x: float | None = None
    pitch_y: float | None = None
    age_at_snapshot: float
    is_foreign_tr: int
    is_u23: int
    market_value_eur: float
    annual_wage_eur: float
    total_cost_eur: float
    fair_value_eur: float
    delta_v_eur: float
    fark_log: float
    perf_score_0_100: float
    perf_score_baseline_xg_xa: float
    objective_contribution: float
    ovr: float | None = None


class SquadOptimizationResult(BaseModel):
    """Complete output contract consumed by sensitivity runners, tests, and Streamlit UI."""

    status: SolveStatus
    solver_used: str
    solve_time_ms: float
    strict_feasible: bool
    objective_mode: ObjectiveMode
    perf_metric_mode: PerfMetricMode
    formation: str
    squad_size_target: int
    candidate_pool_size: int

    objective_value: float
    raw_objective_without_penalty: float

    selected_players: list[SelectedPlayerSlot] = Field(default_factory=list)
    total_cost_eur: float = 0.0
    budget_eur: float = 0.0
    budget_utilization_pct: float = 0.0
    total_market_value_eur: float = 0.0
    total_annual_wage_eur: float = 0.0
    total_fair_value_eur: float = 0.0
    total_delta_v_eur: float = 0.0
    avg_fark_log: float = 0.0
    avg_age: float = 0.0
    avg_perf_score: float = 0.0
    avg_baseline_xg_xa: float = 0.0
    foreign_count: int = 0
    foreign_over_23_count: int = 0
    turkish_domestic_count: int = 0
    position_counts: dict[str, int] = Field(default_factory=dict)

    slack_violations: list[SlackViolation] = Field(default_factory=list)
    solver_parity_diff: float | None = None
    parity_report: SolverParityReport | None = None
    greedy_comparison: GreedyComparison | None = None
    diagnostics_message: str = ""
