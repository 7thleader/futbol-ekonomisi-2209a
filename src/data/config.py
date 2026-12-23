"""Centralized configuration, paths, domain taxonomies, and Leakage Firewall for Stage 1 ETL."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
TM_RAW_DIR: Path = RAW_DIR / "transfermarkt"
SOFIFA_RAW_DIR: Path = RAW_DIR / "sofifa"
FBREF_RAW_DIR: Path = RAW_DIR / "fbref"
TACTICAL_CONFIG_PATH: Path = (
    PROJECT_ROOT / "docs" / "company" / "football_expert" / "tactical_config.json"
)

FC25_PRIMARY_FILE: Path = SOFIFA_RAW_DIR / "fc25_rec__new-data__male_players.csv"
FBREF_BIG5_FILE: Path = FBREF_RAW_DIR / "fbref_big5_2024_2025.csv"

# ---------------------------------------------------------------------------
# Temporal & Cohort Constants (Zero Look-Ahead Anchoring)
# ---------------------------------------------------------------------------
TARGET_LEAGUES: tuple[str, ...] = ("GB1", "ES1", "L1", "IT1", "FR1", "TR1")
BIG5_LEAGUES: tuple[str, ...] = ("GB1", "ES1", "L1", "IT1", "FR1")

UEFA_UCL_CODES: tuple[str, ...] = ("CL",)
UEFA_UEL_UECL_CODES: tuple[str, ...] = ("EL", "UCOL")
UEFA_ALL_GROUP_CODES: tuple[str, ...] = ("CL", "EL", "UCOL")

REFERENCE_SEASON: int = 2024  # 2024-25 completed season
SNAPSHOT_DATE_STR: str = "2025-06-30"
SNAPSHOT_DATE: pd.Timestamp = pd.Timestamp(SNAPSHOT_DATE_STR)
VALUATION_WINDOW_START: pd.Timestamp = pd.Timestamp("2024-01-01")
FUTURE_VALUATION_MIN_DATE: pd.Timestamp = pd.Timestamp("2026-01-01")

PRIMARY_MIN_MINUTES: int = 900
SENSITIVITY_MIN_MINUTES: int = 500
MIN_MARKET_VALUE_EUR: float = 50_000.0

BACKTEST_SEASONS: tuple[int, ...] = (2021, 2022, 2023)

# ---------------------------------------------------------------------------
# Position & Sub-Position Taxonomies
# ---------------------------------------------------------------------------
CANONICAL_POS_GROUPS: tuple[str, ...] = ("GK", "DEF", "MID", "FWD")
CANONICAL_SUB_POSITIONS: tuple[str, ...] = (
    "GK",
    "CB",
    "LB",
    "RB",
    "DM",
    "CM",
    "AM",
    "LW",
    "RW",
    "ST",
)

TM_SUB_POS_TO_CANONICAL: dict[str, str] = {
    "Goalkeeper": "GK",
    "Centre-Back": "CB",
    "Left-Back": "LB",
    "Right-Back": "RB",
    "Defensive Midfield": "DM",
    "Central Midfield": "CM",
    "Attacking Midfield": "AM",
    "Left Midfield": "LW",
    "Right Midfield": "RW",
    "Left Winger": "LW",
    "Right Winger": "RW",
    "Centre-Forward": "ST",
    "Second Striker": "ST",
}

TM_POS_TO_GROUP: dict[str, str] = {
    "Goalkeeper": "GK",
    "Defender": "DEF",
    "Midfield": "MID",
    "Attack": "FWD",
}

FC25_POS_TO_CANONICAL_SUB: dict[str, str] = {
    "GK": "GK",
    "CB": "CB",
    "LB": "LB",
    "LWB": "LB",
    "RB": "RB",
    "RWB": "RB",
    "CDM": "DM",
    "CM": "CM",
    "CAM": "AM",
    "LM": "LW",
    "LW": "LW",
    "RM": "RW",
    "RW": "RW",
    "CF": "ST",
    "ST": "ST",
}

FBREF_COMP_TO_LEAGUE_ID: dict[str, str] = {
    "eng Premier League": "GB1",
    "es La Liga": "ES1",
    "de Bundesliga": "L1",
    "it Serie A": "IT1",
    "fr Ligue 1": "FR1",
}

FC25_LEAGUE_TO_LEAGUE_ID: dict[str, str] = {
    "Premier League": "GB1",
    "LALIGA EA SPORTS": "ES1",
    "Bundesliga": "L1",
    "Serie A Enilive": "IT1",
    "Ligue 1 McDonald's": "FR1",
    "Trendyol Süper Lig": "TR1",
}

# ---------------------------------------------------------------------------
# Empirical Gross Annual Wage Model Parameters (ILP Auxiliary Cost ONLY)
# Derived from UEFA European Club Finance & Investment Landscape ratios
# (Strictly blacklisted from Stage 2 valuation ML features!)
# ---------------------------------------------------------------------------
LEAGUE_WAGE_TO_VALUE_RATIO: dict[str, float] = {
    "GB1": 0.24,  # Highest wage-to-value ratio in Europe
    "ES1": 0.20,
    "L1": 0.19,
    "IT1": 0.20,
    "FR1": 0.18,
    "TR1": 0.22,  # High veteran salary burden relative to resale value in Süper Lig
}
LEAGUE_MIN_ANNUAL_WAGE_EUR: dict[str, float] = {
    "GB1": 350_000.0,
    "ES1": 220_000.0,
    "L1": 220_000.0,
    "IT1": 200_000.0,
    "FR1": 180_000.0,
    "TR1": 120_000.0,
}
LEAGUE_MAX_ANNUAL_WAGE_EUR: dict[str, float] = {
    "GB1": 22_000_000.0,
    "ES1": 24_000_000.0,
    "L1": 20_000_000.0,
    "IT1": 14_000_000.0,
    "FR1": 18_000_000.0,
    "TR1": 9_500_000.0,
}

# ---------------------------------------------------------------------------
# Strict Anti-Leakage Firewall (Contract C1 + Statistician Block E)
# ---------------------------------------------------------------------------
LEAKAGE_BLACKLIST: frozenset[str] = frozenset(
    {
        # Target & direct monetary target transforms
        "market_value_eur",
        "market_value_in_eur",
        "y_log_value",
        "log_market_value",
        # Career / historical / future monetary target proxies
        "highest_market_value_in_eur",
        "highest_market_value_eur",
        "future_market_value_eur",
        "future_valuation_date",
        "realized_12m_log_return",
        "realized_12m_pct_return",
        "transfer_fee",
        "last_transfer_fee_eur",
        "release_clause_eur",
        "sofifa_value_eur",
        # Monetary club aggregates (use non-monetary club_loo_avg_ovr instead)
        "club_total_market_value",
        "club_total_market_value_eur",
        "total_market_value",
        "net_transfer_record",
        # ILP-only wage & composite performance columns
        "annual_wage_eur",
        "wage_source",
        "perf_score_0_100",
        "perf_score_tier",
        "perf_score_baseline_xg_xa",
        "xg_xa_is_fallback",
        # External pre-derived SoFIFA leakage indices
        "Value_Score",
        "Hidden_Gem_Index",
        "Performance_vs_Rating",
        "Quadrant",
        "Rank",
        "Rating_Tier",
        "Position_Performance_Index",
        "League_Bonus",
        "Age_Category",
        "value_score",
        "hidden_gem_index",
        "performance_vs_rating",
        "quadrant",
        "rank",
    }
)

METADATA_COLUMNS: frozenset[str] = frozenset(
    {
        "player_id",
        "player_name",
        "player_name_norm",
        "club_id",
        "club_name",
        "current_club_name",
        "league_name",
        "season",
        "valuation_date",
        "date_of_birth",
        "image_url",
        "primary_pos",
        "alternative_positions",
        "fc25_position",
        "fbref_pos",
        "is_turkish_domestic",
        "is_foreign_tr",
        "has_fc25",
        "has_fbref",
        "fc25_match_score",
        "fc25_name_score",
        "fc25_match_tier",
        "fbref_match_score",
        "fbref_name_score",
        "fbref_match_tier",
    }
)

# Canonical FC25 attribute mapping (raw column -> snake_case ML feature)
FC25_NUMERIC_COL_MAP: dict[str, str] = {
    "OVR": "ovr",
    "PAC": "pac",
    "SHO": "sho",
    "PAS": "pas",
    "DRI": "dri",
    "DEF": "def_rating",
    "PHY": "phy",
    "Acceleration": "acceleration",
    "Sprint Speed": "sprint_speed",
    "Positioning": "positioning",
    "Finishing": "finishing",
    "Shot Power": "shot_power",
    "Long Shots": "long_shots",
    "Volleys": "volleys",
    "Penalties": "penalties",
    "Vision": "vision",
    "Crossing": "crossing",
    "Free Kick Accuracy": "free_kick_accuracy",
    "Short Passing": "short_passing",
    "Long Passing": "long_passing",
    "Curve": "curve",
    "Dribbling": "dribbling",
    "Agility": "agility",
    "Balance": "balance",
    "Reactions": "reactions",
    "Ball Control": "ball_control",
    "Composure": "composure",
    "Interceptions": "interceptions",
    "Heading Accuracy": "heading_accuracy",
    "Def Awareness": "def_awareness",
    "Standing Tackle": "standing_tackle",
    "Sliding Tackle": "sliding_tackle",
    "Jumping": "jumping",
    "Stamina": "stamina",
    "Strength": "strength",
    "Aggression": "aggression",
    "Weak foot": "weak_foot",
    "Skill moves": "skill_moves",
    "GK Diving": "gk_diving",
    "GK Handling": "gk_handling",
    "GK Kicking": "gk_kicking",
    "GK Positioning": "gk_positioning",
    "GK Reflexes": "gk_reflexes",
}

# Categorical ML features
CATEGORICAL_ML_FEATURES: tuple[str, ...] = (
    "league_id",
    "position_group",
    "sub_position",
    "canonical_sub_pos",
    "foot",
    "nationality",
    "confederation",
)

# Case-study players for longitudinal tracking (Canva Slide 12 + benchmarks)
CASE_STUDY_PLAYER_IDS: dict[int, str] = {
    203460: "Jack Grealish",
    341647: "Cengiz Ünder",
    433049: "Youssef En-Nesyri",
}


def load_tactical_config() -> dict[str, Any]:
    """Load Football Expert's machine-readable tactical_config.json."""
    with TACTICAL_CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def get_ml_feature_columns(
    df: pd.DataFrame,
    include_fbref: bool = True,
) -> dict[str, list[str]]:
    """Return validated numeric & categorical ML feature lists with Leakage Firewall enforcement.

    Raises ValueError if any blacklisted leakage column somehow passes filtering.
    """
    excluded = LEAKAGE_BLACKLIST | METADATA_COLUMNS
    fbref_cols = {
        "xg_per90",
        "npxg_per90",
        "xa_per90",
        "xg_xa_per90",
        "prgp_per90",
        "prgc_per90",
        "prgr_per90",
        "kp_per90",
        "final_third_passes_per90",
        "ppa_per90",
        "shots_per90",
        "sot_pct",
        "pass_cmp_pct",
        "tkl_per90",
        "int_per90",
        "tkl_int_per90",
        "blocks_per90",
        "clr_per90",
        "aer_won_pct",
        "recov_per90",
        "sca_per90",
        "gca_per90",
        "gk_save_pct",
        "gk_psxg_minus_ga_per90",
        "gk_cs_pct",
        "gk_opa_per90",
    }

    numeric_feats: list[str] = []
    categorical_feats: list[str] = []

    for col in df.columns:
        if col in excluded:
            continue
        if not include_fbref and col in fbref_cols:
            continue
        if col in CATEGORICAL_ML_FEATURES:
            categorical_feats.append(col)
        elif pd.api.types.is_numeric_dtype(df[col]):
            numeric_feats.append(col)

    all_feats = numeric_feats + categorical_feats
    leaked = set(all_feats) & LEAKAGE_BLACKLIST
    if leaked:
        raise ValueError(f"LEAKAGE FIREWALL BREACH: Forbidden columns in ML features: {leaked}")

    return {
        "numeric_features": numeric_feats,
        "categorical_features": categorical_feats,
        "all_features": all_feats,
        "fbref_features": [c for c in numeric_feats if c in fbref_cols],
    }
