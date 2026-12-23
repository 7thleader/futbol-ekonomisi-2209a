"""End-to-end Stage 1 ETL orchestrator: Transfermarkt + Full EA FC 25 + FBref Big-5 2024-25."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.data.config import (
    BACKTEST_SEASONS,
    FBREF_BIG5_FILE,
    FC25_NUMERIC_COL_MAP,
    FC25_PRIMARY_FILE,
    LEAKAGE_BLACKLIST,
    MIN_MARKET_VALUE_EUR,
    PRIMARY_MIN_MINUTES,
    PROCESSED_DIR,
    REFERENCE_SEASON,
    SENSITIVITY_MIN_MINUTES,
    SNAPSHOT_DATE,
    TARGET_LEAGUES,
    TM_RAW_DIR,
    get_ml_feature_columns,
    load_tactical_config,
)
from src.data.features import (
    add_domain_and_ilp_features,
    build_case_studies_longitudinal,
    build_temporal_backtest_panel,
    build_tm_season_backbone,
    compute_performance_scores,
)
from src.data.matching import (
    build_stratified_audit_sample,
    load_and_aggregate_fbref,
    load_and_prepare_fc25,
    match_tm_to_fbref,
    match_tm_to_fc25,
)
from src.data.normalization import map_canonical_sub_pos

FBREF_ATTACH_COLS: tuple[str, ...] = (
    "fbref_pos",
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
)

FC25_ATTACH_COLS: tuple[str, ...] = (
    "fc25_position",
    "alternative_positions",
    "alt_positions_count",
    "playstyle_count",
    "fc25_height_cm",
    "weight_kg",
    *tuple(FC25_NUMERIC_COL_MAP.values()),
)


def _load_transfermarkt_raw() -> dict[str, pd.DataFrame]:
    """Load required Transfermarkt R2 compressed tables with typed dates."""
    games = pd.read_csv(
        TM_RAW_DIR / "games.csv.gz",
        usecols=[
            "game_id",
            "competition_id",
            "season",
            "date",
            "home_club_id",
            "away_club_id",
            "home_club_goals",
            "away_club_goals",
        ],
    )
    games["date"] = pd.to_datetime(games["date"], errors="coerce")

    appearances = pd.read_csv(
        TM_RAW_DIR / "appearances.csv.gz",
        usecols=[
            "game_id",
            "player_id",
            "player_club_id",
            "competition_id",
            "date",
            "yellow_cards",
            "red_cards",
            "goals",
            "assists",
            "minutes_played",
        ],
    )
    appearances["date"] = pd.to_datetime(appearances["date"], errors="coerce")

    players = pd.read_csv(TM_RAW_DIR / "players.csv.gz")
    clubs = pd.read_csv(
        TM_RAW_DIR / "clubs.csv.gz",
        usecols=["club_id", "name", "domestic_competition_id", "stadium_seats"],
    )
    valuations = pd.read_csv(
        TM_RAW_DIR / "player_valuations.csv.gz",
        usecols=["player_id", "date", "market_value_in_eur"],
    )
    valuations["date"] = pd.to_datetime(valuations["date"], errors="coerce")

    transfers = pd.read_csv(
        TM_RAW_DIR / "transfers.csv.gz",
        usecols=["player_id", "transfer_date", "from_club_name", "to_club_name"],
    )

    return {
        "games": games,
        "appearances": appearances,
        "players": players,
        "clubs": clubs,
        "valuations": valuations,
        "transfers": transfers,
    }


def _attach_matched_sources(
    tm_df: pd.DataFrame,
    fc25_df: pd.DataFrame,
    fbref_df: pd.DataFrame,
    fc25_matches: pd.DataFrame,
    fbref_matches: pd.DataFrame,
) -> pd.DataFrame:
    """Left-join 1-to-1 matched FC25 & FBref columns cleanly onto Transfermarkt backbone."""
    df = tm_df.copy()

    # Attach FC25
    fc_join = fc25_matches[
        ["player_id", "ext_row_id", "composite_score", "name_score", "match_tier"]
    ].rename(
        columns={
            "ext_row_id": "fc25_row_id",
            "composite_score": "fc25_match_score",
            "name_score": "fc25_name_score",
            "match_tier": "fc25_match_tier",
        }
    )
    fc_payload_cols = ["fc25_row_id"] + [c for c in FC25_ATTACH_COLS if c in fc25_df.columns]
    fc_full = fc_join.merge(fc25_df[fc_payload_cols], on="fc25_row_id", how="left").drop(
        columns=["fc25_row_id"]
    )
    df = df.merge(fc_full, on="player_id", how="left")
    df["has_fc25"] = df["fc25_match_score"].notna().astype(np.int8)

    # Fill missing Transfermarkt height from FC25 if available, then drop helper col
    if "fc25_height_cm" in df.columns:
        df["height_cm"] = df["height_cm"].fillna(df["fc25_height_cm"]).astype(np.float32)
        df = df.drop(columns=["fc25_height_cm"])

    # Refine canonical_sub_pos if TM sub_position had fallback
    df["canonical_sub_pos"] = [
        map_canonical_sub_pos(sp, pg, fcp if pd.notna(fcp) else None)
        for sp, pg, fcp in zip(df["sub_position"], df["position_group"], df["fc25_position"])
    ]
    df["alternative_positions"] = df["alternative_positions"].fillna("")

    # Attach FBref
    fb_join = fbref_matches[
        ["player_id", "ext_row_id", "composite_score", "name_score", "match_tier"]
    ].rename(
        columns={
            "ext_row_id": "fbref_row_id",
            "composite_score": "fbref_match_score",
            "name_score": "fbref_name_score",
            "match_tier": "fbref_match_tier",
        }
    )
    fb_payload_cols = ["fbref_row_id"] + [c for c in FBREF_ATTACH_COLS if c in fbref_df.columns]
    fb_full = fb_join.merge(fbref_df[fb_payload_cols], on="fbref_row_id", how="left").drop(
        columns=["fbref_row_id"]
    )
    df = df.merge(fb_full, on="player_id", how="left")
    df["has_fbref"] = df["fbref_match_score"].notna().astype(np.int8)

    # Clean internal non-serializable / temporary columns
    df = df.drop(
        columns=["club_history_set", "age_at_fc25_anchor", "nation_norm", "birth_year"],
        errors="ignore",
    )
    return df


def _validate_master_cohort(df: pd.DataFrame, min_minutes: int, label: str) -> None:
    """Hard integrity & zero-leakage gate assertions prior to writing Parquet."""
    if df["player_id"].duplicated().any():
        raise ValueError(f"[{label}] Duplicate player_id detected!")
    if (df["minutes_played"] < min_minutes).any():
        raise ValueError(f"[{label}] Rows below min_minutes={min_minutes} detected!")
    if (df["market_value_eur"] < MIN_MARKET_VALUE_EUR).any() or df["market_value_eur"].isna().any():
        raise ValueError(f"[{label}] Invalid market_value_eur detected!")
    if not np.isfinite(df["y_log_value"]).all():
        raise ValueError(f"[{label}] Non-finite y_log_value detected!")
    missing_leagues = set(TARGET_LEAGUES) - set(df["league_id"].unique())
    if missing_leagues:
        raise ValueError(f"[{label}] Missing target leagues: {missing_leagues}")
    if df["perf_score_0_100"].isna().any() or not df["perf_score_0_100"].between(0.0, 100.0).all():
        raise ValueError(f"[{label}] Invalid perf_score_0_100 detected!")
    if df["perf_score_baseline_xg_xa"].isna().any():
        raise ValueError(f"[{label}] NaN detected in perf_score_baseline_xg_xa!")

    # Leakage Firewall check
    feat_info = get_ml_feature_columns(df, include_fbref=True)
    leaked = set(feat_info["all_features"]) & LEAKAGE_BLACKLIST
    if leaked:
        raise ValueError(f"[{label}] Leakage Firewall breach: {leaked}")


def _summarize_cohort(df: pd.DataFrame, attrition: dict[str, Any]) -> dict[str, Any]:
    """Compute Gate 1 distributional, coverage, and missingness telemetry for a cohort."""
    raw_v = df["market_value_eur"].to_numpy(dtype=np.float64)
    log_v = df["y_log_value"].to_numpy(dtype=np.float64)

    big5_df = df[df["league_id"] != "TR1"]
    feat_info = get_ml_feature_columns(df, include_fbref=True)

    # Top missingness rates across ML numeric features
    miss_rates = {
        col: round(float(df[col].isna().mean() * 100.0), 2)
        for col in feat_info["numeric_features"]
    }
    miss_sorted = dict(sorted(miss_rates.items(), key=lambda kv: kv[1], reverse=True))

    return {
        "attrition": attrition,
        "n_players": int(len(df)),
        "n_columns": int(df.shape[1]),
        "duplicate_player_ids": int(df["player_id"].duplicated().sum()),
        "counts_by_league": {str(k): int(v) for k, v in df["league_id"].value_counts().items()},
        "counts_by_position": {
            str(k): int(v) for k, v in df["position_group"].value_counts().items()
        },
        "counts_by_canonical_sub_pos": {
            str(k): int(v) for k, v in df["canonical_sub_pos"].value_counts().items()
        },
        "turkish_domestic_count": int(df["is_turkish_domestic"].sum()),
        "u23_count": int(df["is_u23"].sum()),
        "coverage": {
            "fc25_matched_count": int(df["has_fc25"].sum()),
            "fc25_match_rate_pct": round(float(df["has_fc25"].mean() * 100.0), 2),
            "fc25_gk_match_rate_pct": round(
                float(df.loc[df["position_group"] == "GK", "has_fc25"].mean() * 100.0), 2
            ),
            "fc25_tr1_match_rate_pct": round(
                float(df.loc[df["league_id"] == "TR1", "has_fc25"].mean() * 100.0), 2
            ),
            "fbref_matched_count": int(df["has_fbref"].sum()),
            "fbref_overall_pct": round(float(df["has_fbref"].mean() * 100.0), 2),
            "fbref_big5_match_rate_pct": round(float(big5_df["has_fbref"].mean() * 100.0), 2),
            "future_2026_val_count": int(df["future_market_value_eur"].notna().sum()),
            "future_2026_val_rate_pct": round(
                float(df["future_market_value_eur"].notna().mean() * 100.0), 2
            ),
        },
        "target_distribution": {
            "raw_eur_mean": round(float(np.mean(raw_v)), 2),
            "raw_eur_median": round(float(np.median(raw_v)), 2),
            "raw_eur_min": round(float(np.min(raw_v)), 2),
            "raw_eur_max": round(float(np.max(raw_v)), 2),
            "raw_skewness": round(float(stats.skew(raw_v, bias=False)), 4),
            "raw_excess_kurtosis": round(float(stats.kurtosis(raw_v, bias=False)), 4),
            "log_mean": round(float(np.mean(log_v)), 4),
            "log_std": round(float(np.std(log_v, ddof=1)), 4),
            "log_skewness": round(float(stats.skew(log_v, bias=False)), 4),
            "log_excess_kurtosis": round(float(stats.kurtosis(log_v, bias=False)), 4),
        },
        "perf_score_summary_by_position": {
            pos: {
                "mean": round(float(grp["perf_score_0_100"].mean()), 2),
                "std": round(float(grp["perf_score_0_100"].std()), 2),
                "min": round(float(grp["perf_score_0_100"].min()), 2),
                "max": round(float(grp["perf_score_0_100"].max()), 2),
            }
            for pos, grp in df.groupby("position_group")
        },
        "ml_feature_counts": {
            "total_all": len(feat_info["all_features"]),
            "numeric": len(feat_info["numeric_features"]),
            "categorical": len(feat_info["categorical_features"]),
            "fbref_advanced": len(feat_info["fbref_features"]),
        },
        "ml_features_manifest": feat_info,
        "missingness_pct_by_feature": miss_sorted,
    }


def _subset_telemetry(full_audit: pd.DataFrame, valid_ids: set[int], cohort_df: pd.DataFrame, source_name: str, restrict_leagues: set[str] | None = None) -> dict[str, Any]:
    """Recompute exact entity resolution telemetry restricted to a specific cohort (e.g., 900-min)."""
    elig = (
        cohort_df[cohort_df["league_id"].isin(restrict_leagues)]
        if restrict_leagues is not None
        else cohort_df
    )
    sub = full_audit[full_audit["player_id"].isin(valid_ids)]
    n_elig = len(elig)
    n_match = len(sub)
    by_lg = {}
    for lg, grp in elig.groupby("league_id"):
        nm = int(sub["tm_league"].eq(lg).sum()) if n_match else 0
        by_lg[str(lg)] = {
            "eligible": int(len(grp)),
            "matched": nm,
            "match_rate_pct": round(100.0 * nm / max(len(grp), 1), 2),
        }
    by_pos = {}
    for pg, grp in elig.groupby("position_group"):
        nm = int(sub["tm_pos"].eq(pg).sum()) if n_match else 0
        by_pos[str(pg)] = {
            "eligible": int(len(grp)),
            "matched": nm,
            "match_rate_pct": round(100.0 * nm / max(len(grp), 1), 2),
        }
    primary = sub[
        sub["match_tier"].isin(
            [
                "exact_norm",
                "rapidfuzz_90plus_club_verified",
                "rapidfuzz_90plus_age_pos_verified",
            ]
        )
    ]
    return {
        "source": source_name,
        "eligible_tm_players": int(n_elig),
        "matched_count": int(n_match),
        "unmatched_count": int(n_elig - n_match),
        "match_rate_pct": round(100.0 * n_match / max(n_elig, 1), 2),
        "primary_90plus_count": int(len(primary)),
        "min_primary_name_score": float(primary["raw_token_sort_score"].min()) if len(primary) else None,
        "mean_name_score": round(float(sub["name_score"].mean()), 2) if n_match else None,
        "mean_composite_score": round(float(sub["composite_score"].mean()), 2) if n_match else None,
        "tier_counts": {str(k): int(v) for k, v in sub["match_tier"].value_counts().items()},
        "match_rate_by_league": by_lg,
        "match_rate_by_position": by_pos,
    }


def build_all_datasets(out_dir: Path = PROCESSED_DIR) -> dict[str, Any]:
    """Run full Stage 1 ETL pipeline and serialize all Gate 1 artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tactical_cfg = load_tactical_config()

    print("[1/7] Loading Transfermarkt R2, Full EA FC 25 (16,161 rows), and FBref Big-5 2024-25...")
    tm = _load_transfermarkt_raw()
    fc25_df = load_and_prepare_fc25(FC25_PRIMARY_FILE)
    fbref_df = load_and_aggregate_fbref(FBREF_BIG5_FILE)
    print(f"  Loaded FC25: {len(fc25_df):,} unique players (GKs: {(fc25_df['fc25_pos_group']=='GK').sum():,})")
    print(f"  Loaded FBref Big-5 aggregated: {len(fbref_df):,} unique players")

    print("[2/7] Building Transfermarkt 2024-25 season backbone (cutoff 2025-06-30)...")
    tm_500, attrition_500 = build_tm_season_backbone(
        games=tm["games"],
        appearances=tm["appearances"],
        players=tm["players"],
        clubs=tm["clubs"],
        valuations=tm["valuations"],
        transfers=tm["transfers"],
        season=REFERENCE_SEASON,
        snapshot_date=SNAPSHOT_DATE,
        min_minutes=SENSITIVITY_MIN_MINUTES,
        causal_backtest_mode=False,
    )
    print(f"  TM 500-min backbone: {len(tm_500):,} players | 900-min subset: {(tm_500['minutes_played']>=PRIMARY_MIN_MINUTES).sum():,}")

    print("[3/7] Running RapidFuzz (>=90%) Entity Resolution for FC25 & FBref...")
    fc25_res = match_tm_to_fc25(tm_500, fc25_df)
    fbref_res = match_tm_to_fbref(tm_500, fbref_df)
    print(
        f"  FC25 matched (500m): {fc25_res.telemetry['matched_count']:,}/{fc25_res.telemetry['eligible_tm_players']:,} "
        f"({fc25_res.telemetry['match_rate_pct']:.2f}%)"
    )
    print(
        f"  FBref Big-5 matched (500m): {fbref_res.telemetry['matched_count']:,}/{fbref_res.telemetry['eligible_tm_players']:,} "
        f"({fbref_res.telemetry['match_rate_pct']:.2f}%)"
    )

    print("[4/7] Merging sources, engineering domain features & computing perf_score_0_100...")
    merged_500 = _attach_matched_sources(
        tm_500, fc25_df, fbref_df, fc25_res.matched_df, fbref_res.matched_df
    )
    merged_500 = add_domain_and_ilp_features(merged_500, tactical_cfg)

    # Calibrate performance scores separately on 500-min and 900-min cohorts so percentiles are exact
    master_500 = compute_performance_scores(merged_500, tactical_cfg)
    master_900_base = merged_500[merged_500["minutes_played"] >= PRIMARY_MIN_MINUTES].copy().reset_index(drop=True)
    master_900 = compute_performance_scores(master_900_base, tactical_cfg)

    # Exact attrition for 900-min cohort
    _, attrition_900 = build_tm_season_backbone(
        games=tm["games"],
        appearances=tm["appearances"],
        players=tm["players"],
        clubs=tm["clubs"],
        valuations=tm["valuations"],
        transfers=None,
        season=REFERENCE_SEASON,
        snapshot_date=SNAPSHOT_DATE,
        min_minutes=PRIMARY_MIN_MINUTES,
        causal_backtest_mode=False,
    )

    # Hard Gate 1 programmatic validation before saving
    _validate_master_cohort(master_900, PRIMARY_MIN_MINUTES, "players_master_900min")
    _validate_master_cohort(master_500, SENSITIVITY_MIN_MINUTES, "players_master_500min")

    print("[5/7] Building strictly causal multi-season temporal backtest panel (2021, 2022, 2023)...")
    backtest_panel, bt_attritions = build_temporal_backtest_panel(
        games=tm["games"],
        appearances=tm["appearances"],
        players=tm["players"],
        clubs=tm["clubs"],
        valuations=tm["valuations"],
        tactical_config=tactical_cfg,
        seasons=BACKTEST_SEASONS,
        min_minutes=PRIMARY_MIN_MINUTES,
    )
    print(
        f"  Temporal panel rows: {len(backtest_panel):,} | tracked t+1: {int(backtest_panel['has_t1_valuation'].sum()):,} "
        f"({backtest_panel['has_t1_valuation'].mean()*100:.2f}%)"
    )

    print("[6/7] Extracting Canva Slide 12 & benchmark case studies longitudinal table...")
    case_studies_df = build_case_studies_longitudinal(
        games=tm["games"],
        appearances=tm["appearances"],
        players=tm["players"],
        clubs=tm["clubs"],
        valuations=tm["valuations"],
        fc25_df=fc25_df,
        fbref_df=fbref_df,
        master_500=master_500,
    )

    print("[7/7] Writing Gate 1 Parquet, CSV audit sample, and JSON telemetry artifacts...")
    p900_path = out_dir / "players_master_900min.parquet"
    p500_path = out_dir / "players_master_500min.parquet"
    bt_path = out_dir / "temporal_backtest_panel.parquet"
    cs_path = out_dir / "case_studies_longitudinal.parquet"
    audit_path = out_dir / "entity_resolution_audit.csv"
    tel_path = out_dir / "entity_resolution_telemetry.json"
    summary_path = out_dir / "dataset_summary.json"

    master_900.to_parquet(p900_path, index=False)
    master_500.to_parquet(p500_path, index=False)
    backtest_panel.to_parquet(bt_path, index=False)
    case_studies_df.to_parquet(cs_path, index=False)

    # 100-row stratified random audit sample on primary 900-min cohort
    ids_900 = set(master_900["player_id"].tolist())
    fc25_audit_900 = fc25_res.audit_rows[fc25_res.audit_rows["player_id"].isin(ids_900)].copy()
    fbref_audit_900 = fbref_res.audit_rows[fbref_res.audit_rows["player_id"].isin(ids_900)].copy()
    audit_sample = build_stratified_audit_sample(
        fc25_audit_900, fbref_audit_900, n_total=100, seed=42
    )
    audit_sample.to_csv(audit_path, index=False, encoding="utf-8")

    telemetry = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_season": REFERENCE_SEASON,
        "snapshot_date": SNAPSHOT_DATE.strftime("%Y-%m-%d"),
        "rapidfuzz_primary_threshold": 90.0,
        "cohort_900min": {
            "sofifa_fc25_full": _subset_telemetry(
                fc25_res.audit_rows, ids_900, master_900, "sofifa_fc25_full"
            ),
            "fbref_big5_2024_2025": _subset_telemetry(
                fbref_res.audit_rows,
                ids_900,
                master_900,
                "fbref_big5_2024_2025",
                restrict_leagues={"GB1", "ES1", "L1", "IT1", "FR1"},
            ),
        },
        "cohort_500min": {
            "sofifa_fc25_full": fc25_res.telemetry,
            "fbref_big5_2024_2025": fbref_res.telemetry,
        },
        "audit_sample_file": str(audit_path.relative_to(out_dir.parent.parent)),
        "audit_sample_rows": int(len(audit_sample)),
    }
    tel_path.write_text(json.dumps(telemetry, indent=2, ensure_ascii=False), encoding="utf-8")

    dataset_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_season": REFERENCE_SEASON,
        "snapshot_date": SNAPSHOT_DATE.strftime("%Y-%m-%d"),
        "target_column": "y_log_value",
        "target_raw_column": "market_value_eur",
        "leakage_blacklist": sorted(LEAKAGE_BLACKLIST),
        "zero_leakage_verified": True,
        "cohort_900min": _summarize_cohort(master_900, attrition_900),
        "cohort_500min": _summarize_cohort(master_500, attrition_500),
        "temporal_backtest_panel": {
            "total_rows": int(len(backtest_panel)),
            "unique_players": int(backtest_panel["player_id"].nunique()),
            "seasons": [int(s) for s in BACKTEST_SEASONS],
            "tracked_t1_rows": int(backtest_panel["has_t1_valuation"].sum()),
            "tracked_t1_rate_pct": round(
                float(backtest_panel["has_t1_valuation"].mean() * 100.0), 2
            ),
            "by_season": bt_attritions,
        },
        "case_studies_longitudinal": {
            "rows": int(len(case_studies_df)),
            "unique_players": int(case_studies_df["player_id"].nunique()),
            "canva_slide12_cases": case_studies_df[
                (case_studies_df["is_canva_slide12_case"] == 1)
                & (case_studies_df["season"] == REFERENCE_SEASON)
            ][
                [
                    "player_id",
                    "player_name",
                    "club_name",
                    "league_id",
                    "domestic_minutes",
                    "domestic_goals",
                    "domestic_assists",
                    "market_value_eur",
                    "in_primary_900min_2024",
                    "in_sensitivity_500min_2024",
                ]
            ].to_dict("records"),
        },
    }
    summary_path.write_text(
        json.dumps(dataset_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("Stage 1 ETL complete! All Gate 1 artifacts written to data/processed/.")
    return dataset_summary


if __name__ == "__main__":
    build_all_datasets()
