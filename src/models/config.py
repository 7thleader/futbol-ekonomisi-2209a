"""Central configuration, feature taxonomy, leakage firewall, and artifact paths for Stage 2."""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Project & Artifact Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
REPORTS_TABLES = PROJECT_ROOT / "reports" / "tables"
REPORTS_FIGURES = PROJECT_ROOT / "reports" / "figures"
MODELS_ARTIFACTS = PROJECT_ROOT / "models_artifacts"

MASTER_900_PATH = DATA_PROCESSED / "players_master_900min.parquet"
MASTER_500_PATH = DATA_PROCESSED / "players_master_500min.parquet"
TEMPORAL_PANEL_PATH = DATA_PROCESSED / "temporal_backtest_panel.parquet"
CASE_STUDIES_PATH = DATA_PROCESSED / "case_studies_longitudinal.parquet"
DATASET_SUMMARY_PATH = DATA_PROCESSED / "dataset_summary.json"

SCORED_900_PATH = DATA_PROCESSED / "players_scored_900min.parquet"
SCORED_500_PATH = DATA_PROCESSED / "players_scored_500min.parquet"
SHAP_900_PATH = DATA_PROCESSED / "shap_values_900min.parquet"
SHAP_500_PATH = DATA_PROCESSED / "shap_values_500min.parquet"

# ---------------------------------------------------------------------------
# Global Reproducibility & Validation Parameters
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
PROD_OOF_FOLDS = 10
BOOTSTRAP_RESAMPLES = 1000
CONFORMAL_ALPHA = 0.10
OPTUNA_TRIALS_GBDT = 50

TARGET_COL = "y_log_value"
TARGET_RAW_COL = "market_value_eur"

# ---------------------------------------------------------------------------
# COND-G1-03: 2026-Dump Static Columns (Excluded from Primary Strictly-Causal Model;
# tested explicitly in COND-G1-03 look-ahead sensitivity ablation)
# ---------------------------------------------------------------------------
STATIC_2026_LOOKAHEAD_COLS: frozenset[str] = frozenset({
    "contract_months_remaining",
    "contract_is_missing",
    "contract_under_1yr",
    "international_caps",
    "international_goals",
    "is_senior_international",
})

# ---------------------------------------------------------------------------
# Strict Zero-Leakage Firewall (Hard Rejection List)
# ---------------------------------------------------------------------------
LEAKAGE_BLACKLIST: frozenset[str] = frozenset({
    "market_value_eur",
    "market_value_in_eur",
    "y_log_value",
    "log_market_value",
    "highest_market_value_eur",
    "highest_market_value_in_eur",
    "future_market_value_eur",
    "future_valuation_date",
    "realized_12m_log_return",
    "realized_12m_pct_return",
    "annual_wage_eur",
    "wage_source",
    "transfer_fee",
    "last_transfer_fee_eur",
    "sofifa_value_eur",
    "release_clause_eur",
    "club_total_market_value",
    "club_total_market_value_eur",
    "total_market_value",
    "net_transfer_record",
    "perf_score_0_100",
    "perf_score_baseline_xg_xa",
    "perf_score_tier",
    "xg_xa_is_fallback",
    "Value_Score",
    "value_score",
    "Hidden_Gem_Index",
    "hidden_gem_index",
    "Performance_vs_Rating",
    "performance_vs_rating",
    "Quadrant",
    "quadrant",
    "Rank",
    "rank",
    "Rating_Tier",
    "Position_Performance_Index",
    "League_Bonus",
    "Age_Category",
    "market_value_t",
    "market_value_t1",
    "y_log_value_t",
})

# ---------------------------------------------------------------------------
# Structural Feature Groupings
# ---------------------------------------------------------------------------
STRUCTURAL_GK_FC25_COLS: list[str] = [
    "gk_diving",
    "gk_handling",
    "gk_kicking",
    "gk_positioning",
    "gk_reflexes",
]

STRUCTURAL_GK_FBREF_COLS: list[str] = [
    "gk_save_pct",
    "gk_psxg_minus_ga_per90",
    "gk_cs_pct",
    "gk_opa_per90",
]

STRUCTURAL_GK_ALL_COLS: list[str] = STRUCTURAL_GK_FC25_COLS + STRUCTURAL_GK_FBREF_COLS

FBREF_OUTFIELD_COLS: list[str] = [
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
]

FBREF_ALL_COLS: list[str] = FBREF_OUTFIELD_COLS + STRUCTURAL_GK_FBREF_COLS

FC25_ALL_COLS: list[str] = [
    "alt_positions_count",
    "playstyle_count",
    "weight_kg",
    "ovr",
    "pac",
    "sho",
    "pas",
    "dri",
    "def_rating",
    "phy",
    "acceleration",
    "sprint_speed",
    "positioning",
    "finishing",
    "shot_power",
    "long_shots",
    "volleys",
    "penalties",
    "vision",
    "crossing",
    "free_kick_accuracy",
    "short_passing",
    "long_passing",
    "curve",
    "dribbling",
    "agility",
    "balance",
    "reactions",
    "ball_control",
    "composure",
    "interceptions",
    "heading_accuracy",
    "def_awareness",
    "standing_tackle",
    "sliding_tackle",
    "jumping",
    "stamina",
    "strength",
    "aggression",
    "weak_foot",
    "skill_moves",
] + STRUCTURAL_GK_FC25_COLS

# ---------------------------------------------------------------------------
# 4-Stage Modality Ablation Definitions (A -> B -> C -> D)
# ---------------------------------------------------------------------------
MODALITY_A_DEMO_CONTRACT_LEAGUE: list[str] = [
    "age_at_snapshot",
    "age_from_pos_peak",
    "age_from_pos_peak_sq",
    "is_u23",
    "is_past_resale_cliff",
    "height_cm",
    "international_caps",
    "international_goals",
    "is_senior_international",
    "is_top10_fifa_nation",
    "contract_months_remaining",
    "contract_is_missing",
    "contract_under_1yr",
    "composite_league_strength",
    "uefa_5yr_normalized",
    "stat_translation_mult",
    "is_big5",
    "club_season_matches",
    "club_season_points_per_game",
    "club_season_goal_diff_per_game",
    "club_league_rank_pct",
    "club_ucl_matches",
    "club_uel_uecl_matches",
    "club_stadium_seats",
    "league_id",
    "position_group",
    "canonical_sub_pos",
    "sub_position",
    "foot",
    "nationality",
    "confederation",
]

MODALITY_B_TM_PERFORMANCE: list[str] = [
    "minutes_played",
    "matches_played",
    "starts_proxy_count",
    "goals",
    "assists",
    "yellow_cards",
    "red_cards",
    "team_ppm_with_player",
    "win_rate_played",
    "avg_min_per_app",
    "starter_ratio",
    "log_minutes_played",
    "goals_per90",
    "assists_per90",
    "goal_contrib_per90",
    "yellow_cards_per90",
    "red_cards_per90",
    "team_goals_for_per90",
    "team_goals_against_per90",
    "on_pitch_goal_diff_per90",
    "clean_sheet_rate",
    "minutes_availability_share",
    "ucl_minutes",
    "uel_uecl_minutes",
    "euro_cup_minutes",
    "euro_cup_goals_assists",
    "european_goal_contrib_per90",
    "prev_season_minutes",
    "prev_season_goal_contrib_per90",
    "yoy_minutes_ratio",
]

MODALITY_C_FC25_SCOUT: list[str] = FC25_ALL_COLS + ["club_loo_avg_ovr"]
MODALITY_D_FBREF_ADVANCED: list[str] = FBREF_ALL_COLS

# ---------------------------------------------------------------------------
# 6 Economic SHAP Blocks (Turkish & English Labels for Paper + UI)
# ---------------------------------------------------------------------------
SHAP_BLOCK_NAMES_EN: dict[str, str] = {
    "age_demographics": "Age & Demographics",
    "league_club_context": "League & Competitive Context",
    "attacking_production": "On-Pitch Attacking & Scoring",
    "progression_defense": "Progression, Build-Up & Defense",
    "scouting_fc25": "Scout Technical/Physical Profile (FC25)",
    "contract_playing_time": "Contract, Playing Time & Trajectory",
}

SHAP_BLOCK_NAMES_TR: dict[str, str] = {
    "age_demographics": "Yaş & Demografi",
    "league_club_context": "Lig & Rekabet Seviyesi",
    "attacking_production": "Saha İçi Hücum/Üretim",
    "progression_defense": "Oyun Kurulumu & Savunma",
    "scouting_fc25": "Gözlemci Yetenek (FC25)",
    "contract_playing_time": "Sözleşme & Süre",
}


def map_feature_to_shap_block(feat: str) -> str:
    """Assign any ML feature deterministically to one of the 6 economic SHAP blocks."""
    age_demo = {
        "age_at_snapshot",
        "age_from_pos_peak",
        "age_from_pos_peak_sq",
        "is_u23",
        "is_past_resale_cliff",
        "height_cm",
        "weight_kg",
        "foot",
        "position_group",
        "sub_position",
        "canonical_sub_pos",
        "nationality",
        "confederation",
        "is_top10_fifa_nation",
        "international_caps",
        "international_goals",
        "is_senior_international",
    }
    league_club = {
        "league_id",
        "composite_league_strength",
        "uefa_5yr_normalized",
        "stat_translation_mult",
        "is_big5",
        "club_season_matches",
        "club_season_points_per_game",
        "club_season_goal_diff_per_game",
        "club_league_rank_pct",
        "club_ucl_matches",
        "club_uel_uecl_matches",
        "club_stadium_seats",
        "club_loo_avg_ovr",
        "team_ppm_with_player",
        "win_rate_played",
        "team_goals_for_per90",
        "team_goals_against_per90",
        "on_pitch_goal_diff_per90",
    }
    attacking = {
        "goals",
        "assists",
        "goals_per90",
        "assists_per90",
        "goal_contrib_per90",
        "euro_cup_goals_assists",
        "european_goal_contrib_per90",
        "prev_season_goal_contrib_per90",
        "xg_per90",
        "npxg_per90",
        "xa_per90",
        "xg_xa_per90",
        "shots_per90",
        "sot_pct",
        "sca_per90",
        "gca_per90",
        "kp_per90",
        "ppa_per90",
    }
    prog_def = {
        "prgp_per90",
        "prgc_per90",
        "prgr_per90",
        "final_third_passes_per90",
        "pass_cmp_pct",
        "tkl_per90",
        "int_per90",
        "tkl_int_per90",
        "blocks_per90",
        "clr_per90",
        "aer_won_pct",
        "recov_per90",
        "clean_sheet_rate",
        "yellow_cards",
        "red_cards",
        "yellow_cards_per90",
        "red_cards_per90",
        "gk_save_pct",
        "gk_psxg_minus_ga_per90",
        "gk_cs_pct",
        "gk_opa_per90",
    }
    contract_time = {
        "contract_months_remaining",
        "contract_is_missing",
        "contract_under_1yr",
        "minutes_played",
        "log_minutes_played",
        "matches_played",
        "starts_proxy_count",
        "avg_min_per_app",
        "starter_ratio",
        "minutes_availability_share",
        "ucl_minutes",
        "uel_uecl_minutes",
        "euro_cup_minutes",
        "prev_season_minutes",
        "yoy_minutes_ratio",
    }
    if feat in age_demo:
        return "age_demographics"
    if feat in league_club:
        return "league_club_context"
    if feat in attacking:
        return "attacking_production"
    if feat in prog_def:
        return "progression_defense"
    if feat in contract_time:
        return "contract_playing_time"
    if feat in FC25_ALL_COLS:
        return "scouting_fc25"
    return "scouting_fc25"


FEATURE_DISPLAY_TR: dict[str, str] = {
    "ovr": "Genel Yetenek (FC25 OVR)",
    "age_at_snapshot": "Yaş",
    "age_from_pos_peak": "Mevki Zirve Yaş Farkı",
    "age_from_pos_peak_sq": "Mevki Zirve Yaş Farkı²",
    "club_loo_avg_ovr": "Kulüp Takım Kalitesi (LOO OVR)",
    "league_id": "Lig",
    "composite_league_strength": "Lig Rekabet Gücü",
    "uefa_5yr_normalized": "UEFA 5-Yıllık Lig Katsayısı",
    "stat_translation_mult": "Lig İstatistik Çeviri Çarpanı",
    "is_big5": "Avrupa Big-5 Ligi",
    "club_season_points_per_game": "Kulüp Maç Başı Puan",
    "club_season_goal_diff_per_game": "Kulüp Averaj / Maç",
    "club_league_rank_pct": "Kulüp Lig Sıralama Yüzdeliği",
    "club_ucl_matches": "Kulüp Şampiyonlar Ligi Maçı",
    "club_stadium_seats": "Kulüp Stadyum Kapasitesi",
    "ucl_minutes": "Şampiyonlar Ligi Dakikası",
    "euro_cup_minutes": "Avrupa Kupası Dakikası",
    "minutes_played": "Lig Dakikası",
    "log_minutes_played": "Log(Lig Dakikası)",
    "minutes_availability_share": "Takım Dakika Payı",
    "starter_ratio": "İlk 11 Oranı",
    "contract_months_remaining": "Kalan Sözleşme (Ay)",
    "contract_under_1yr": "Son Yıl Sözleşme (<12 Ay)",
    "international_caps": "Milli Maç Sayısı",
    "international_goals": "Milli Gol Sayısı",
    "goals": "Lig Golü",
    "assists": "Lig Asisti",
    "goals_per90": "Gol / 90 dk",
    "assists_per90": "Asist / 90 dk",
    "goal_contrib_per90": "Gol+Asist / 90 dk",
    "xg_per90": "xG / 90 dk",
    "npxg_per90": "npxG / 90 dk",
    "xa_per90": "xA / 90 dk",
    "xg_xa_per90": "xG + xA / 90 dk",
    "prgp_per90": "Progresif Pas / 90 dk",
    "prgc_per90": "Progresif Taşıma / 90 dk",
    "prgr_per90": "Progresif Pas Alımı / 90 dk",
    "kp_per90": "Kilit Pas / 90 dk",
    "sca_per90": "Şut Oluşturma (SCA) / 90 dk",
    "gca_per90": "Gol Oluşturma (GCA) / 90 dk",
    "tkl_int_per90": "Top Çalma+Araya Girme / 90",
    "tkl_per90": "Top Çalma / 90 dk",
    "int_per90": "Araya Girme / 90 dk",
    "clr_per90": "Uzaklaştırma / 90 dk",
    "blocks_per90": "Blok / 90 dk",
    "recov_per90": "Top Kazanma / 90 dk",
    "aer_won_pct": "Hava Topu Kazanma %",
    "pass_cmp_pct": "Pas İsabet %",
    "final_third_passes_per90": "3. Bölgeye Pas / 90 dk",
    "shots_per90": "Şut / 90 dk",
    "reactions": "Reaksiyon (FC25)",
    "composure": "Soğukkanlılık (FC25)",
    "ball_control": "Top Kontrolü (FC25)",
    "dribbling": "Dripling (FC25)",
    "short_passing": "Kısa Pas (FC25)",
    "long_passing": "Uzun Pas (FC25)",
    "vision": "Oyun Görüşü (FC25)",
    "finishing": "Bitiricilik (FC25)",
    "positioning": "Pozisyon Alma (FC25)",
    "def_awareness": "Savunma Farkındalığı (FC25)",
    "standing_tackle": "Ayakta Müdahale (FC25)",
    "interceptions": "Pas Arası (FC25)",
    "sprint_speed": "Sprint Hızı (FC25)",
    "acceleration": "Hızlanma (FC25)",
    "stamina": "Dayanıklılık (FC25)",
    "strength": "Güç (FC25)",
    "pac": "Hız (PAC)",
    "sho": "Şut (SHO)",
    "pas": "Pas (PAS)",
    "dri": "Dripling (DRI)",
    "def_rating": "Savunma (DEF)",
    "phy": "Fizik (PHY)",
    "gk_reflexes": "Kaleci Refleks (FC25)",
    "gk_positioning": "Kaleci Pozisyon (FC25)",
    "gk_diving": "Kaleci Uzanma (FC25)",
    "gk_handling": "Kaleci Top Tutma (FC25)",
    "gk_kicking": "Kaleci Degaj (FC25)",
    "gk_save_pct": "Kurtarış % (FBref)",
    "gk_psxg_minus_ga_per90": "PSxG−GA / 90 (FBref)",
    "gk_cs_pct": "Gol Yememe % (FBref)",
    "gk_opa_per90": "Ceza Sahası Dışı Müdahale / 90",
    "clean_sheet_rate": "Gol Yememe Oranı (TM)",
    "team_goals_against_per90": "Sahadayken Yenilen Gol / 90",
    "team_ppm_with_player": "Oyuncuyla Maç Başı Puan",
    "prev_season_minutes": "Önceki Sezon Dakikası",
    "yoy_minutes_ratio": "Yıllık Süre Artış Oranı",
    "is_u23": "23 Yaş Altı (U23)",
    "is_past_resale_cliff": "Yeniden Satış Eşiği Üstü",
    "position_group": "Ana Mevki",
    "canonical_sub_pos": "Alt Mevki",
    "nationality": "Uyruk",
    "height_cm": "Boy (cm)",
    "weak_foot": "Zayıf Ayak",
    "skill_moves": "Beceri Hareketi",
}


def get_display_name_tr(feat: str) -> str:
    """Return clean Turkish academic display label for any feature."""
    return FEATURE_DISPLAY_TR.get(feat, feat.replace("_", " ").title())
