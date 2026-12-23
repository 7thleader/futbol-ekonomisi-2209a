"""Gate 1 QA Suite: Data Integrity, RapidFuzz Resolution, Leakage Firewall & Temporal Panel."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.data.config import (
    CANONICAL_POS_GROUPS,
    CANONICAL_SUB_POSITIONS,
    LEAKAGE_BLACKLIST,
    MIN_MARKET_VALUE_EUR,
    PROCESSED_DIR,
    TARGET_LEAGUES,
    get_ml_feature_columns,
)
from src.data.normalization import normalize_club_name, normalize_person_name


@pytest.fixture(scope="module")
def master_900() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "players_master_900min.parquet")


@pytest.fixture(scope="module")
def master_500() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "players_master_500min.parquet")


@pytest.fixture(scope="module")
def temporal_panel() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "temporal_backtest_panel.parquet")


@pytest.fixture(scope="module")
def case_studies() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "case_studies_longitudinal.parquet")


@pytest.fixture(scope="module")
def telemetry() -> dict:
    return json.loads((PROCESSED_DIR / "entity_resolution_telemetry.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def dataset_summary() -> dict:
    return json.loads((PROCESSED_DIR / "dataset_summary.json").read_text(encoding="utf-8"))


def test_turkish_and_european_name_normalization() -> None:
    assert normalize_person_name("Cengiz Ünder") == "cengiz under"
    assert normalize_person_name("İrfan Can Kahveci") == "irfan can kahveci"
    assert normalize_person_name("Barış Alper Yılmaz") == "baris alper yilmaz"
    assert normalize_person_name("Çağlar Söyüncü") == "caglar soyuncu"
    assert normalize_person_name("Łukasz Skorupski") == "lukasz skorupski"
    assert normalize_person_name("Martin Ødegaard") == "martin odegaard"
    assert normalize_person_name("Youssef En-Nesyri") == "youssef en nesyri"
    assert normalize_person_name("Kylian Mbappé") == "kylian mbappe"


def test_unlicensed_fc25_and_superlig_club_aliases() -> None:
    assert normalize_club_name("Lombardia FC") == normalize_club_name("Inter Milan")
    assert normalize_club_name("Milano FC") == normalize_club_name("AC Milan")
    assert normalize_club_name("Bergamo Calcio") == normalize_club_name("Atalanta BC")
    assert normalize_club_name("Latium") == normalize_club_name("Società Sportiva Lazio S.p.A.")
    assert normalize_club_name("OM") == normalize_club_name("Olympique Marseille")
    assert normalize_club_name("OL") == normalize_club_name("Olympique Lyon")
    assert normalize_club_name("Beşiktaş Jimnastik Kulübü") == normalize_club_name("Beşiktaş")
    assert normalize_club_name("Fenerbahçe") == normalize_club_name("Fenerbahce")


def test_primary_and_sensitivity_cohorts_schema_and_bounds(
    master_900: pd.DataFrame, master_500: pd.DataFrame
) -> None:
    # Uniqueness
    assert master_900["player_id"].is_unique
    assert master_500["player_id"].is_unique

    # Gate 1 size & league coverage
    assert len(master_900) >= 1500
    assert len(master_500) > len(master_900)
    assert set(master_900["player_id"]).issubset(set(master_500["player_id"]))
    assert set(master_900["league_id"].unique()) == set(TARGET_LEAGUES)
    assert set(master_500["league_id"].unique()) == set(TARGET_LEAGUES)
    assert (master_900["league_id"] == "TR1").sum() >= 150
    assert (master_900["position_group"] == "GK").sum() >= 100

    # Minute floors
    assert (master_900["minutes_played"] >= 900).all()
    assert (master_500["minutes_played"] >= 500).all()

    # Target economic validity & exact log transform
    for df in (master_900, master_500):
        assert df["market_value_eur"].notna().all()
        assert (df["market_value_eur"] >= MIN_MARKET_VALUE_EUR).all()
        assert np.isfinite(df["y_log_value"]).all()
        assert np.allclose(df["y_log_value"], np.log(df["market_value_eur"]), atol=1e-9)
        assert set(df["position_group"].unique()).issubset(set(CANONICAL_POS_GROUPS))
        assert set(df["canonical_sub_pos"].unique()).issubset(set(CANONICAL_SUB_POSITIONS))
        assert (df["is_turkish_domestic"] + df["is_foreign_tr"] == 1).all()
        assert df["annual_wage_eur"].notna().all() and (df["annual_wage_eur"] > 0).all()

    # Skewness reduction check
    raw_skew = abs(float(stats.skew(master_900["market_value_eur"], bias=False)))
    log_skew = abs(float(stats.skew(master_900["y_log_value"], bias=False)))
    assert raw_skew > 2.5
    assert log_skew < 0.6


def test_performance_scores_calibrated_and_non_null(
    master_900: pd.DataFrame, master_500: pd.DataFrame
) -> None:
    for df in (master_900, master_500):
        assert df["perf_score_0_100"].notna().all()
        assert df["perf_score_0_100"].between(0.0, 100.0).all()
        assert df["perf_score_baseline_xg_xa"].notna().all()
        assert df["perf_score_baseline_xg_xa"].between(0.0, 100.0).all()

        # Verify no position (especially GK or DEF) is structurally crushed in perf_score_0_100
        pos_means = df.groupby("position_group")["perf_score_0_100"].mean()
        for pos in CANONICAL_POS_GROUPS:
            assert 40.0 <= float(pos_means[pos]) <= 70.0, f"Position {pos} mean out of balance: {pos_means[pos]}"


def test_leakage_firewall_strictly_enforced(
    master_900: pd.DataFrame, dataset_summary: dict
) -> None:
    manifest = get_ml_feature_columns(master_900, include_fbref=True)
    all_feats = set(manifest["all_features"])
    assert len(all_feats) >= 80
    assert len(all_feats & LEAKAGE_BLACKLIST) == 0

    for forbidden in (
        "market_value_eur",
        "y_log_value",
        "highest_market_value_in_eur",
        "future_market_value_eur",
        "realized_12m_log_return",
        "annual_wage_eur",
        "perf_score_0_100",
        "perf_score_baseline_xg_xa",
        "Value_Score",
        "Hidden_Gem_Index",
    ):
        assert forbidden not in all_feats

    assert dataset_summary["zero_leakage_verified"] is True


def test_rapidfuzz_entity_resolution_telemetry_and_audit(telemetry: dict) -> None:
    c900 = telemetry["cohort_900min"]
    fc = c900["sofifa_fc25_full"]
    fb = c900["fbref_big5_2024_2025"]

    assert fc["match_rate_pct"] >= 90.0
    assert fc["match_rate_by_position"]["GK"]["match_rate_pct"] >= 90.0
    assert fc["min_primary_name_score"] >= 90.0

    assert fb["match_rate_pct"] >= 95.0
    assert fb["min_primary_name_score"] >= 90.0

    audit_path = Path(PROCESSED_DIR / "entity_resolution_audit.csv")
    assert audit_path.exists()
    audit_df = pd.read_csv(audit_path)
    assert len(audit_df) == 100
    assert audit_df["tm_name"].notna().all()
    assert audit_df["ext_name"].notna().all()
    assert (audit_df["composite_score"] >= 82.0).all()


def test_temporal_backtest_panel_strictly_causal(temporal_panel: pd.DataFrame) -> None:
    assert len(temporal_panel) >= 4000
    assert set(temporal_panel["season_t"].unique()) == {2021, 2022, 2023}
    assert not temporal_panel.duplicated(subset=["player_id", "season_t"]).any()
    assert (temporal_panel["market_value_t"] >= MIN_MARKET_VALUE_EUR).all()
    assert temporal_panel["has_t1_valuation"].mean() >= 0.85

    # Strictly ZERO 2025/26 static columns in historical panel
    forbidden_future_cols = {
        "ovr",
        "contract_months_remaining",
        "international_caps",
        "highest_market_value_in_eur",
        "current_club_name",
        "xg_per90",
    }
    assert len(set(temporal_panel.columns) & forbidden_future_cols) == 0


def test_case_studies_longitudinal_presence(case_studies: pd.DataFrame) -> None:
    for pid in (203460, 341647, 433049):
        sub = case_studies[case_studies["player_id"] == pid]
        assert set(sub["season"].unique()) == {2023, 2024, 2025}
        assert sub["market_value_eur"].notna().all()
        assert (sub["market_value_eur"] > 0).all()
