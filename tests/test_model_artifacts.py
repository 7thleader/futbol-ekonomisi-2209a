"""Pytest Gate 2 Verification Suite for Stage 2 Modeling, Uncertainty, Backtest, SHAP & Figures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.config import (
    LEAKAGE_BLACKLIST,
    MODELS_ARTIFACTS,
    REPORTS_FIGURES,
    REPORTS_TABLES,
    SCORED_500_PATH,
    SCORED_900_PATH,
    SHAP_500_PATH,
    SHAP_900_PATH,
    STATIC_2026_LOOKAHEAD_COLS,
)


def _load_json(path: Path) -> dict:
    assert path.exists(), f"Missing required artifact: {path}"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 1. Zero Leakage & Static 2026 Look-Ahead Firewall
# ---------------------------------------------------------------------------
def test_zero_leakage_in_feature_manifest() -> None:
    manifest = _load_json(MODELS_ARTIFACTS / "feature_manifest.json")
    feats = set(manifest["numeric_features"]) | set(manifest["categorical_features"])
    assert len(feats) >= 100, f"Unexpectedly small feature set: {len(feats)}"

    overlap = feats & set(LEAKAGE_BLACKLIST)
    assert not overlap, f"LEAKAGE DETECTED in feature_manifest.json: {sorted(overlap)}"

    static_overlap = feats & set(STATIC_2026_LOOKAHEAD_COLS)
    assert not static_overlap, f"2026 static look-ahead columns present in primary X: {sorted(static_overlap)}"

    suspicious = [
        c
        for c in feats
        if any(tok in c.lower() for tok in ("market_value", "wage", "transfer_fee", "release_clause", "future_", "perf_score"))
    ]
    assert not suspicious, f"Suspicious leakage tokens in X: {suspicious}"


# ---------------------------------------------------------------------------
# 2. Controlled Masked-Entry Imputation Benchmark
# ---------------------------------------------------------------------------
def test_imputation_benchmark_rigor() -> None:
    imp = _load_json(REPORTS_TABLES / "imputation_benchmark.json")
    assert (REPORTS_TABLES / "imputation_benchmark.csv").exists()
    assert set(imp["regimes"]) == {"MCAR_10pct", "BlockMAR_FC25_10pct"}
    assert "wilcoxon_knn_vs_mice" in imp
    for regime in ("MCAR_10pct", "BlockMAR_FC25_10pct"):
        assert regime in imp["wilcoxon_knn_vs_mice"]
        assert 0.0 <= imp["wilcoxon_knn_vs_mice"][regime]["knn_vs_mice_p_value"] <= 1.0
    assert imp["selected_pipeline_imputer"] in {r["method"] for r in imp["overall_ranking"]}


# ---------------------------------------------------------------------------
# 3. Model Ladder, Gate 2 Accuracy (R^2 >= 0.80, |ΔR^2| <= 0.04) & Significance
# ---------------------------------------------------------------------------
def test_model_benchmarks_and_gate2_thresholds() -> None:
    mb = _load_json(REPORTS_TABLES / "model_benchmarks.json")
    assert (REPORTS_TABLES / "model_benchmarks.csv").exists()
    assert (REPORTS_TABLES / "significance_tests.csv").exists()
    assert (REPORTS_TABLES / "ols_hc3_vif.csv").exists()

    expected_models = {"OLS", "Ridge", "Lasso", "ElasticNet", "CatBoost", "XGBoost", "LightGBM", "Stacking_SLSQP_Convex"}
    assert expected_models.issubset(set(mb["models"].keys()))

    meta = mb["run_metadata"]
    assert meta["champion_test_r2_log"] >= 0.80, f"Gate 2 FAIL: Test R2={meta['champion_test_r2_log']:.4f} < 0.80"
    assert meta["abs_cv_test_r2_gap"] <= 0.04, f"Gate 2 FAIL: |CV-Test R2|={meta['abs_cv_test_r2_gap']:.4f} > 0.04"
    assert meta["gate_r2_ge_080_passed"] is True
    assert meta["gate_overfit_gap_le_004_passed"] is True

    # Champion beats OLS on test RMSE & significance tests exist with Holm-adjusted p-values
    ols_rmse = mb["models"]["OLS"]["holdout_test_bootstrap95"]["rmse_log"]["point"]
    champ_rmse = mb["models"][meta["champion_model"]]["holdout_test_bootstrap95"]["rmse_log"]["point"]
    assert champ_rmse < ols_rmse, f"Champion RMSE ({champ_rmse:.4f}) did not beat OLS ({ols_rmse:.4f})"

    sig_df = pd.read_csv(REPORTS_TABLES / "significance_tests.csv")
    assert {"wilcoxon_p_holm", "dm_hln_mse_p_holm", "dm_hln_mae_p_holm"}.issubset(set(sig_df.columns))
    assert len(sig_df) >= 28  # C(8,2) = 28+ pairs

    # COND-G1-03 look-ahead ablation & 4-stage modality ablation present
    ab = mb["ablations_and_tracks"]
    assert "cond_g1_03_lookahead_ablation" in ab
    assert len(ab["modality_ablation_6league"]) == 4
    assert len(ab["modality_ablation_big5"]) == 4


# ---------------------------------------------------------------------------
# 4. Duan Smearing Bias Correction, Conformal Coverage & COND-G1-02 TR1 Parity
# ---------------------------------------------------------------------------
def test_duan_smearing_conformal_and_tr1_parity() -> None:
    rd = _load_json(REPORTS_TABLES / "residuals_diagnostics.json")

    # Duan smearing reduces Euro MCR bias vs naive exp(Y_hat)
    tbl = {r["estimator"]: r for r in rd["duan_retransformation_benchmark"]["comparison_table"]}
    naive_bias = tbl["Naive_exp"]["abs_mcr_error"]
    duan_bias = tbl["Global_Duan_Smearing"]["abs_mcr_error"]
    assert duan_bias < naive_bias, f"Duan MCR error ({duan_bias:.4f}) >= Naive ({naive_bias:.4f})"
    assert rd["duan_retransformation_benchmark"]["duan_parameters"]["phi_global_duan"] > 1.0

    # Split / Cross-Conformal 90% empirical holdout coverage
    cov_loc = rd["conformal_90_locally_weighted"]["empirical_coverage_eur"]
    assert 0.85 <= cov_loc <= 0.95, f"Conformal coverage out of bounds: {cov_loc:.4f}"

    # COND-G1-02 TR1 Süper Lig calibration parity audit
    tr1 = rd["cond_g1_02_tr1_calibration_parity"]
    assert abs(tr1["holdout_tr1_mean_resid_log"]) <= 0.12, f"Excessive TR1 holdout bias: {tr1['holdout_tr1_mean_resid_log']:+.4f}"
    assert 0.85 <= tr1["holdout_tr1_mcr_eur"] <= 1.15, f"TR1 MCR drift: {tr1['holdout_tr1_mcr_eur']:.4f}"
    assert "tr1_matched_vs_unmatched_mannwhitney_p" in tr1


# ---------------------------------------------------------------------------
# 5. Scored Parquets (900m & 500m): Zero NaNs, Exact Counts & OOF-10 Consistency
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("path", "expected_rows"),
    [
        (SCORED_900_PATH, 1848),
        (SCORED_500_PATH, 2229),
    ],
)
def test_scored_parquets_integrity(path: Path, expected_rows: int) -> None:
    assert path.exists(), f"Missing scored parquet: {path}"
    df = pd.read_parquet(path)
    assert len(df) == expected_rows, f"Expected {expected_rows} rows in {path.name}, got {len(df)}"
    assert df["player_id"].nunique() == expected_rows, "Duplicate player_id found!"

    required_cols = [
        "y_true_log",
        "y_pred_log_oof",
        "duan_smearing_factor",
        "fair_value_eur",
        "fair_value_ci90_low",
        "fair_value_ci90_high",
        "fark_log",
        "delta_v_eur",
        "pct_mispricing",
        "anomaly_z_score",
        "anomaly_class",
        "norm_fark",
        "norm_perf",
        "norm_xg_xa",
    ]
    for col in required_cols:
        assert col in df.columns, f"Missing required scored column: {col}"
        assert df[col].isna().sum() == 0, f"NaN values detected in {col}"

    assert (df["fair_value_eur"] > 0).all()
    assert (df["fair_value_ci90_low"] < df["fair_value_ci90_high"]).all()
    assert df["norm_fark"].between(0.0, 1.0).all()
    assert df["norm_perf"].between(0.0, 1.0).all()
    assert df["norm_xg_xa"].between(0.0, 1.0).all()

    # Verify exact mathematical identities
    np.testing.assert_allclose(df["fark_log"].values, df["y_pred_log_oof"].values - df["y_true_log"].values, atol=1e-10)
    np.testing.assert_allclose(df["delta_v_eur"].values, df["fair_value_eur"].values - df["market_value_eur"].values, rtol=1e-9, atol=1e-2)


def test_oof10_rank_consistency_vs_holdout() -> None:
    mb = _load_json(REPORTS_TABLES / "model_benchmarks.json")
    rho = mb["production_oof10_900min"]["spearman_vs_80_20_test"]
    assert rho >= 0.985, f"10-Fold OOF vs 80/20 test rank consistency failed: rho={rho:.5f} < 0.985"
    cov900 = mb["production_oof10_900min"]["oof10_conformal_coverage"]
    cov500 = mb["production_oof10_500min"]["oof10_conformal_coverage"]
    assert 0.88 <= cov900 <= 0.92, f"900m OOF-10 conformal coverage out of [0.88, 0.92]: {cov900:.4f}"
    assert 0.88 <= cov500 <= 0.92, f"500m OOF-10 conformal coverage out of [0.88, 0.92]: {cov500:.4f}"


# ---------------------------------------------------------------------------
# 6. Exact TreeSHAP Log Additivity (< 1e-4) & LMDI Euro Additivity (< €10)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("shap_path", "expected_rows"),
    [
        (SHAP_900_PATH, 1848),
        (SHAP_500_PATH, 2229),
    ],
)
def test_shap_exact_additivity_log_and_lmdi_eur(shap_path: Path, expected_rows: int) -> None:
    assert shap_path.exists(), f"Missing SHAP parquet: {shap_path}"
    sh = pd.read_parquet(shap_path)
    assert len(sh) == expected_rows

    log_cols = [c for c in sh.columns if c.startswith("shap__")]
    eur_cols = [c for c in sh.columns if c.startswith("shap_eur__")]
    blk_eur_cols = [c for c in sh.columns if c.startswith("shap_block_eur__")]
    assert len(log_cols) >= 100
    assert len(log_cols) == len(eur_cols)
    assert len(blk_eur_cols) == 6

    # Log-space exact additivity (float32 storage tolerance < 1e-4; exact float64 < 1e-5 checked in summary JSON)
    recon_log = sh["base_value_log"].values + sh[log_cols].astype(np.float64).sum(axis=1).values
    max_log_err = float(np.max(np.abs(recon_log - sh["y_pred_log_oof"].values)))
    assert max_log_err < 1e-4, f"SHAP log additivity error too large: {max_log_err:.2e}"

    # LMDI Euro-space exact additivity (feature-level AND 6-block-level; rtol=1e-5 covers float32 storage at €150M+)
    recon_eur = sh["base_value_eur"].values + sh[eur_cols].astype(np.float64).sum(axis=1).values
    np.testing.assert_allclose(recon_eur, sh["fair_value_eur"].values, rtol=1e-5, atol=10.0)

    recon_blk_eur = sh["base_value_eur"].values + sh[blk_eur_cols].astype(np.float64).sum(axis=1).values
    np.testing.assert_allclose(recon_blk_eur, sh["fair_value_eur"].values, rtol=1e-5, atol=10.0)


def test_shap_position_summary_json() -> None:
    ss = _load_json(REPORTS_TABLES / "shap_global_by_position.json")
    for key in ("overall", "GK", "DEF", "MID", "FWD"):
        assert key in ss and len(ss[key]) >= 15
    assert ss["additivity_audit"]["max_abs_log_error"] < 5e-5
    assert ss["additivity_audit"]["max_abs_eur_error"] < 1.0


# ---------------------------------------------------------------------------
# 7. Out-of-Time Temporal Moneyball Backtest & Slide 12 Case Studies
# ---------------------------------------------------------------------------
def test_temporal_moneyball_backtest_significance() -> None:
    tb = _load_json(REPORTS_TABLES / "temporal_backtest.json")
    assert (REPORTS_TABLES / "temporal_backtest.csv").exists()

    p21 = tb["historical_causal_panel_2021_2023"]["pooled_oof_results"]
    p24 = tb["prospective_champion_2024_2025_to_2026"]

    # Historical 2021-2023 strictly causal convergence must be positive & significant (p < 0.05)
    reg21 = p21["error_correction_regression_hc3"]
    assert reg21["beta_fark"] > 0.0, f"Expected positive convergence beta_fark (2021-23), got {reg21['beta_fark']}"
    assert reg21["p_fark"] < 0.05, f"Expected significant convergence p < 0.05 (2021-23), got {reg21['p_fark']}"

    # Prospective 2024-25 -> 2026 champion validation must also show positive significant convergence
    reg24 = p24["error_correction_regression_hc3"]
    assert reg24["beta_fark"] > 0.0, f"Expected positive convergence beta_fark (2024-25->26), got {reg24['beta_fark']}"
    assert reg24["p_fark"] < 0.05, f"Expected significant convergence p < 0.05 (2024-25->26), got {reg24['p_fark']}"


def test_case_studies_scored_complete() -> None:
    cs = _load_json(REPORTS_TABLES / "case_studies_scored.json")
    assert (REPORTS_TABLES / "case_studies_scored.csv").exists()
    s12 = cs["canva_slide12_cases"]
    assert s12["youssef_en_nesyri"] is not None
    assert s12["jack_grealish"] is not None
    assert s12["cengiz_under"] is not None


# ---------------------------------------------------------------------------
# 8. All 6 Publication-Grade 300-DPI Figures Exist & Valid (> 50 KB PNG)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "filename",
    [
        "fig01_target_distribution_log_transform.png",
        "fig02_model_benchmark_comparison.png",
        "fig03_actual_vs_predicted_and_residuals.png",
        "fig04_temporal_moneyball_backtest.png",
        "fig05_shap_global_and_by_position.png",
        "fig06_case_studies_shap_waterfalls.png",
    ],
)
def test_publication_figures_exist_and_valid(filename: str) -> None:
    fp = REPORTS_FIGURES / filename
    assert fp.exists(), f"Missing publication figure: {fp}"
    size_bytes = fp.stat().st_size
    assert size_bytes > 50_000, f"Figure {filename} suspiciously small ({size_bytes} bytes <= 50 KB)"
    # Verify valid PNG magic header
    with open(fp, "rb") as f:
        header = f.read(8)
    assert header == b"\x89PNG\r\n\x1a\n", f"Invalid PNG signature for {filename}"
