"""CLI Orchestrator for Stage 2: Modeling, Optuna HPO, Conformal, Temporal Backtest, SHAP & Case Studies."""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path when invoked as a script
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.config import (
    DATA_PROCESSED,
    MODELS_ARTIFACTS,
    OPTUNA_TRIALS_GBDT,
    REPORTS_TABLES,
    SHAP_500_PATH,
    SHAP_900_PATH,
)
from src.models.temporal_backtest import run_full_temporal_backtest
from src.models.train_evaluate import build_case_studies_report, run_stage2_modeling_pipeline


def main() -> None:
    t0 = time.perf_counter()

    # 1. Main modeling, imputation, Optuna HPO, stacking, conformal, ablations & 10-fold OOF + SHAP
    res = run_stage2_modeling_pipeline(n_optuna_trials=OPTUNA_TRIALS_GBDT)

    # 2. Out-of-time Temporal Moneyball Backtest (2021-2023 Causal Panel + 2024-25 -> 2025-26 Prospective)
    print("[8/8] Running Out-of-Time Temporal Moneyball Backtest (2021-2023 Causal + 2024-25 -> 2025-26 Prospective)...")
    tb = run_full_temporal_backtest(res["scored_900"])
    p21 = tb["historical_causal_panel_2021_2023"]["pooled_oof_results"]
    p24 = tb["prospective_champion_2024_2025_to_2026"]
    print(
        f"      Causal 2021-2023 (N={p21['n_tracked_t1']}): "
        f"Decile Spearman r={p21['decile_monotonicity']['spearman_r']:.4f} (p={p21['decile_monotonicity']['spearman_p']:.2e}), "
        f"Under vs Over MW p={p21['undervalued_vs_overvalued_threshold_test']['mann_whitney_p_two_sided']:.2e}, "
        f"Cliff delta={p21['undervalued_vs_overvalued_threshold_test']['effects_bootstrap95']['cliffs_delta']['point']:+.4f}, "
        f"Convergence beta_fark={p21['error_correction_regression_hc3']['beta_fark']:.4f} (p={p21['error_correction_regression_hc3']['p_fark']:.2e})"
    )
    print(
        f"      Prospective 2024-25->2026 (N={p24['n_tracked_t1']}): "
        f"Decile Spearman r={p24['decile_monotonicity']['spearman_r']:.4f} (p={p24['decile_monotonicity']['spearman_p']:.2e}), "
        f"Under vs Over MW p={p24['undervalued_vs_overvalued_threshold_test']['mann_whitney_p_two_sided']:.2e}, "
        f"Cliff delta={p24['undervalued_vs_overvalued_threshold_test']['effects_bootstrap95']['cliffs_delta']['point']:+.4f}, "
        f"Convergence beta_fark={p24['error_correction_regression_hc3']['beta_fark']:.4f} (p={p24['error_correction_regression_hc3']['p_fark']:.2e})"
    )

    # 3. Case Studies Report (Canva Slide 12: Grealish, Cengiz Under, En-Nesyri + Top Gems)
    print("[POST] Building Canva Slide 12 Case Studies & Top Moneyball Gems Report...")
    cs_rep = build_case_studies_report(
        scored_900=res["scored_900"],
        scored_500=res["scored_500"],
        shap_900_path=SHAP_900_PATH,
        shap_500_path=SHAP_500_PATH,
        temporal_scored_path=DATA_PROCESSED / "temporal_backtest_scored.parquet",
    )
    for k in ("youssef_en_nesyri", "jack_grealish"):
        c = cs_rep["canva_slide12_cases"][k]
        if c:
            print(
                f"      Case {c['player_name']} ({c['cohort']}): Actual=€{c['market_value_eur']/1e6:.2f}M, "
                f"Fair=€{c['fair_value_eur']/1e6:.2f}M [€{c['fair_value_ci90_low']/1e6:.2f}M-€{c['fair_value_ci90_high']/1e6:.2f}M], "
                f"Fark={c['fark_log']:+.3f}, DeltaV=€{c['delta_v_eur']/1e6:+.2f}M ({c['anomaly_class']})"
            )

    # 4. Mirror key JSON tables into models_artifacts/ for Stage 3 & Stage 4 UI compatibility
    for fname in (
        "imputation_benchmark.json",
        "residuals_diagnostics.json",
        "temporal_backtest.json",
        "shap_global_by_position.json",
        "case_studies_scored.json",
    ):
        src = REPORTS_TABLES / fname
        if src.exists():
            shutil.copy2(src, MODELS_ARTIFACTS / fname)

    print("=" * 80)
    print(f"STAGE 2 PIPELINE COMPLETE in {time.perf_counter() - t0:.1f}s!")
    print("=" * 80)


if __name__ == "__main__":
    main()
