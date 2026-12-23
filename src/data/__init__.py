"""Stage 1: Real Multi-Source Football Data ETL & RapidFuzz Entity Resolution."""

from src.data.config import (
    LEAKAGE_BLACKLIST,
    REFERENCE_SEASON,
    SNAPSHOT_DATE,
    TARGET_LEAGUES,
    get_ml_feature_columns,
    load_tactical_config,
)

__all__ = [
    "LEAKAGE_BLACKLIST",
    "REFERENCE_SEASON",
    "SNAPSHOT_DATE",
    "TARGET_LEAGUES",
    "get_ml_feature_columns",
    "load_tactical_config",
]
