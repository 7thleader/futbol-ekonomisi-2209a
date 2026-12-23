"""Stage 3: Dual-Solver (PuLP CBC + Google OR-Tools SCIP) 0-1 ILP Squad Optimization Engine."""

from src.optimization.engine import SquadOptimizer, optimize_squad
from src.optimization.greedy import GreedySquadSolver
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
    get_club_archetypes,
    get_formation_blueprint,
    get_regulatory_preset,
    list_formations,
)

__all__ = [
    "FormationBlueprint",
    "GreedyComparison",
    "GreedySquadSolver",
    "SelectedPlayerSlot",
    "SlackViolation",
    "SolverParityReport",
    "SquadOptimizationRequest",
    "SquadOptimizationResult",
    "SquadOptimizer",
    "get_club_archetypes",
    "get_formation_blueprint",
    "get_regulatory_preset",
    "list_formations",
    "optimize_squad",
]
