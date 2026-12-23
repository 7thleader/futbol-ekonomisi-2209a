"""Out-of-Time Temporal Moneyball Backtest (2021-2023 Causal Panel + 2024-25 -> 2025-26 Prospective Cohort)."""

from __future__ import annotations

import json
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from catboost import CatBoostRegressor
from scipy import stats
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold

from src.models.config import (
    BOOTSTRAP_RESAMPLES,
    RANDOM_SEED,
    REPORTS_TABLES,
    TEMPORAL_PANEL_PATH,
)
from src.models.preprocessing import assert_zero_leakage, make_stratification_key


# Strictly causal features present in temporal_backtest_panel.parquet (ZERO 2025/26 static columns!)
TEMPORAL_CAUSAL_NUM_COLS: list[str] = [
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
    "club_season_matches",
    "club_season_points_per_game",
    "club_season_goal_diff_per_game",
    "club_league_rank_pct",
    "club_ucl_matches",
    "club_uel_uecl_matches",
    "club_stadium_seats",
    "minutes_availability_share",
    "ucl_minutes",
    "uel_uecl_minutes",
    "euro_cup_minutes",
    "euro_cup_goals_assists",
    "european_goal_contrib_per90",
    "prev_season_minutes",
    "prev_season_goal_contrib_per90",
    "yoy_minutes_ratio",
    "height_cm",
    "age_at_snapshot",
    "is_u23",
    "is_top10_fifa_nation",
    "composite_league_strength",
    "uefa_5yr_normalized",
    "is_big5",
    "age_from_pos_peak",
    "age_from_pos_peak_sq",
    "is_past_resale_cliff",
]

TEMPORAL_CAUSAL_CAT_COLS: list[str] = [
    "league_id",
    "position_group",
    "canonical_sub_pos",
    "sub_position",
    "foot",
    "confederation",
]


def _cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Exact Cliff's delta stochastic dominance effect size in [-1, 1]."""
    u_stat, _ = stats.mannwhitneyu(x, y, alternative="two-sided")
    return float(2.0 * u_stat / (len(x) * len(y)) - 1.0)


def _hedges_g(x: np.ndarray, y: np.ndarray) -> float:
    """Small-sample bias-corrected standardized mean difference (Hedges' g / Cohen's d)."""
    nx, ny = len(x), len(y)
    vx, vy = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
    s_pool = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / max(nx + ny - 2, 1))
    if s_pool <= 1e-12:
        return 0.0
    d = (float(np.mean(x)) - float(np.mean(y))) / s_pool
    j = 1.0 - 3.0 / max(4.0 * (nx + ny) - 9.0, 1.0)
    return float(d * j)


def _bootstrap_effect_ci(
    x: np.ndarray,
    y: np.ndarray,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = RANDOM_SEED,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    nx, ny = len(x), len(y)
    diffs = np.empty(n_resamples)
    ds = np.empty(n_resamples)
    deltas = np.empty(n_resamples)
    for b in range(n_resamples):
        xb = x[rng.integers(0, nx, size=nx)]
        yb = y[rng.integers(0, ny, size=ny)]
        diffs[b] = np.mean(xb) - np.mean(yb)
        ds[b] = _hedges_g(xb, yb)
        deltas[b] = _cliffs_delta(xb, yb)
    return {
        "mean_log_return_diff": {
            "point": float(np.mean(x) - np.mean(y)),
            "ci95_low": float(np.percentile(diffs, 2.5)),
            "ci95_high": float(np.percentile(diffs, 97.5)),
        },
        "hedges_g": {
            "point": _hedges_g(x, y),
            "ci95_low": float(np.percentile(ds, 2.5)),
            "ci95_high": float(np.percentile(ds, 97.5)),
        },
        "cliffs_delta": {
            "point": _cliffs_delta(x, y),
            "ci95_low": float(np.percentile(deltas, 2.5)),
            "ci95_high": float(np.percentile(deltas, 97.5)),
        },
    }


def evaluate_moneyball_cohort(
    df: pd.DataFrame,
    fark_col: str,
    return_log_col: str,
    return_pct_col: str,
    y_t_col: str,
    age_col: str = "age_at_snapshot",
    season_col: str | None = None,
    fark_thresh: float = 0.20,
) -> dict[str, Any]:
    """Run complete Moneyball economic & econometric validation battery on a tracked cohort."""
    valid = df.dropna(subset=[fark_col, return_log_col, return_pct_col, y_t_col]).copy()
    fark = valid[fark_col].values.astype(float)
    ret_log = valid[return_log_col].values.astype(float)
    ret_pct = valid[return_pct_col].values.astype(float)

    # 1. Threshold Buckets (Undervalued > +tau, Fairly Valued, Overvalued < -tau)
    u_mask = fark > fark_thresh
    f_mask = (fark >= -fark_thresh) & (fark <= fark_thresh)
    o_mask = fark < -fark_thresh

    def _bucket_stats(mask: np.ndarray, label: str) -> dict[str, Any]:
        rl = ret_log[mask]
        rp = ret_pct[mask]
        return {
            "bucket": label,
            "n": int(mask.sum()),
            "mean_fark_log": float(np.mean(fark[mask])),
            "mean_log_return": float(np.mean(rl)),
            "median_log_return": float(np.median(rl)),
            "mean_pct_return": float(np.mean(rp)),
            "median_pct_return": float(np.median(rp)),
            "positive_growth_hit_rate_pct": float(np.mean(rl > 0) * 100.0),
        }

    buckets_thresh = [
        _bucket_stats(u_mask, f"Undervalued (Fark > +{fark_thresh:.2f})"),
        _bucket_stats(f_mask, f"Fairly Valued (|Fark| <= {fark_thresh:.2f})"),
        _bucket_stats(o_mask, f"Overvalued (Fark < -{fark_thresh:.2f})"),
    ]

    # Tests: Undervalued vs Overvalued (threshold)
    r_u, r_o = ret_log[u_mask], ret_log[o_mask]
    mw_u, mw_p_two = stats.mannwhitneyu(r_u, r_o, alternative="two-sided")
    _, mw_p_one = stats.mannwhitneyu(r_u, r_o, alternative="greater")
    t_stat, t_p_two = stats.ttest_ind(r_u, r_o, equal_var=False)
    effects_thresh = _bootstrap_effect_ci(r_u, r_o)

    # 2. Quintiles (Q1 Most Overvalued -> Q5 Most Undervalued)
    valid["quintile"] = pd.qcut(valid[fark_col], 5, labels=["Q1_Overvalued", "Q2", "Q3_Fair", "Q4", "Q5_Undervalued"])
    quintile_summary = []
    for q_label in ["Q1_Overvalued", "Q2", "Q3_Fair", "Q4", "Q5_Undervalued"]:
        qm = (valid["quintile"] == q_label).values
        quintile_summary.append(_bucket_stats(qm, q_label))

    r_q5 = ret_log[(valid["quintile"] == "Q5_Undervalued").values]
    r_q1 = ret_log[(valid["quintile"] == "Q1_Overvalued").values]
    q_mw_u, q_mw_p = stats.mannwhitneyu(r_q5, r_q1, alternative="two-sided")
    q_t_stat, q_t_p = stats.ttest_ind(r_q5, r_q1, equal_var=False)
    q_effects = _bootstrap_effect_ci(r_q5, r_q1)

    # 3. Deciles 1..10 Monotonicity Test
    valid["decile"] = pd.qcut(valid[fark_col], 10, labels=list(range(1, 11)))
    decile_rows = []
    for d in range(1, 11):
        dm = (valid["decile"] == d).values
        rl = ret_log[dm]
        rp = ret_pct[dm]
        decile_rows.append({
            "decile": int(d),
            "n": int(dm.sum()),
            "mean_fark_log": float(np.mean(fark[dm])),
            "mean_log_return": float(np.mean(rl)),
            "median_log_return": float(np.median(rl)),
            "se_log_return": float(np.std(rl, ddof=1) / np.sqrt(len(rl))),
            "mean_pct_return": float(np.mean(rp)),
            "median_pct_return": float(np.median(rp)),
            "hit_rate_pct": float(np.mean(rl > 0) * 100.0),
        })
    dec_df = pd.DataFrame(decile_rows)
    decile_spearman_r, decile_spearman_p = stats.spearmanr(dec_df["decile"], dec_df["mean_log_return"])
    player_spearman_r, player_spearman_p = stats.spearmanr(fark, ret_log)
    player_pearson_r, player_pearson_p = stats.pearsonr(fark, ret_log)

    # 4. Conditional Error-Correction Convergence Regression (Controlling for Age, Age^2, ln(V_t), League, Pos, Season)
    reg_df = pd.DataFrame({
        "fark": fark,
        "age": valid[age_col].astype(float).values,
        "age_sq": valid[age_col].astype(float).values ** 2,
        "y_t": valid[y_t_col].astype(float).values,
    }, index=valid.index)
    lg_dum = pd.get_dummies(valid["league_id"].astype(str), prefix="lg", drop_first=True, dtype=float)
    pos_dum = pd.get_dummies(valid["position_group"].astype(str), prefix="pos", drop_first=True, dtype=float)
    X_parts = [reg_df, lg_dum, pos_dum]
    if season_col is not None and season_col in valid.columns and valid[season_col].nunique() > 1:
        s_dum = pd.get_dummies(valid[season_col].astype(str), prefix="season", drop_first=True, dtype=float)
        X_parts.append(s_dum)
    X_reg = sm.add_constant(pd.concat(X_parts, axis=1), has_constant="add")
    ols_hc3 = sm.OLS(ret_log, X_reg).fit(cov_type="HC3")

    # Also run without ln(V_t) control vs with ln(V_t) control to show robustness
    X_reg_noy = X_reg.drop(columns=["y_t"])
    ols_noy = sm.OLS(ret_log, X_reg_noy).fit(cov_type="HC3")

    # Long-Short portfolio spread (equal-weighted & value-weighted Q5 - Q1 in simple % terms)
    v_t = np.exp(valid[y_t_col].values.astype(float))
    q5_m = (valid["quintile"] == "Q5_Undervalued").values
    q1_m = (valid["quintile"] == "Q1_Overvalued").values
    ew_q5 = float(np.mean(ret_pct[q5_m]))
    ew_q1 = float(np.mean(ret_pct[q1_m]))
    vw_q5 = float(np.sum(v_t[q5_m] * ret_pct[q5_m]) / np.sum(v_t[q5_m]))
    vw_q1 = float(np.sum(v_t[q1_m] * ret_pct[q1_m]) / np.sum(v_t[q1_m]))

    # Survivorship / attrition audit across all rows (including untracked)
    attrition_audit = {}
    if len(df) > len(valid):
        all_fark = df[fark_col].values.astype(float)
        has_t1 = df[return_log_col].notna().values
        for lbl, m in [
            ("Undervalued", all_fark > fark_thresh),
            ("Fairly_Valued", (all_fark >= -fark_thresh) & (all_fark <= fark_thresh)),
            ("Overvalued", all_fark < -fark_thresh),
        ]:
            attrition_audit[lbl] = {
                "total_t": int(m.sum()),
                "tracked_t1": int((m & has_t1).sum()),
                "tracking_rate_pct": float(np.mean(has_t1[m]) * 100.0) if m.sum() > 0 else 0.0,
            }

    return {
        "n_total_at_t": int(len(df)),
        "n_tracked_t1": int(len(valid)),
        "tracking_rate_pct": float(len(valid) / max(len(df), 1) * 100.0),
        "attrition_audit": attrition_audit,
        "player_level_correlation": {
            "spearman_r": float(player_spearman_r),
            "spearman_p": float(player_spearman_p),
            "pearson_r": float(player_pearson_r),
            "pearson_p": float(player_pearson_p),
        },
        "decile_monotonicity": {
            "spearman_r": float(decile_spearman_r),
            "spearman_p": float(decile_spearman_p),
            "deciles": decile_rows,
        },
        "threshold_buckets": buckets_thresh,
        "undervalued_vs_overvalued_threshold_test": {
            "mann_whitney_U": float(mw_u),
            "mann_whitney_p_two_sided": float(mw_p_two),
            "mann_whitney_p_one_sided": float(mw_p_one),
            "welch_t_stat": float(t_stat),
            "welch_t_p_two_sided": float(t_p_two),
            "effects_bootstrap95": effects_thresh,
        },
        "quintile_summary": quintile_summary,
        "q5_vs_q1_test": {
            "mann_whitney_U": float(q_mw_u),
            "mann_whitney_p": float(q_mw_p),
            "welch_t_stat": float(q_t_stat),
            "welch_t_p": float(q_t_p),
            "effects_bootstrap95": q_effects,
            "long_short_equal_weighted_pct_spread": ew_q5 - ew_q1,
            "long_short_value_weighted_pct_spread": vw_q5 - vw_q1,
            "q5_ew_pct": ew_q5,
            "q1_ew_pct": ew_q1,
            "q5_vw_pct": vw_q5,
            "q1_vw_pct": vw_q1,
        },
        "error_correction_regression_hc3": {
            "r2": float(ols_hc3.rsquared),
            "adj_r2": float(ols_hc3.rsquared_adj),
            "n_obs": int(ols_hc3.nobs),
            "beta_fark": float(ols_hc3.params["fark"]),
            "se_fark_hc3": float(ols_hc3.bse["fark"]),
            "t_fark": float(ols_hc3.tvalues["fark"]),
            "p_fark": float(ols_hc3.pvalues["fark"]),
            "ci95_fark_low": float(ols_hc3.conf_int().loc["fark", 0]),
            "ci95_fark_high": float(ols_hc3.conf_int().loc["fark", 1]),
            "beta_age": float(ols_hc3.params["age"]),
            "beta_age_sq": float(ols_hc3.params["age_sq"]),
            "beta_initial_log_val": float(ols_hc3.params["y_t"]),
            "p_initial_log_val": float(ols_hc3.pvalues["y_t"]),
            "beta_fark_without_yt_control": float(ols_noy.params["fark"]),
            "p_fark_without_yt_control": float(ols_noy.pvalues["fark"]),
        },
    }


def run_full_temporal_backtest(df_scored_900: pd.DataFrame) -> dict[str, Any]:
    """Execute BOTH Multi-Cohort Causal Historical Backtest (2021-2023) AND 2024-25 -> 2025-26 Prospective Validation."""
    panel = pd.read_parquet(TEMPORAL_PANEL_PATH)
    num_cols = [c for c in TEMPORAL_CAUSAL_NUM_COLS if c in panel.columns]
    cat_cols = [c for c in TEMPORAL_CAUSAL_CAT_COLS if c in panel.columns]
    all_cols = num_cols + cat_cols
    assert_zero_leakage(all_cols)

    # Prepare clean types
    X_all = panel[all_cols].copy()
    for c in cat_cols:
        X_all[c] = X_all[c].astype(str).fillna("MISSING").astype("category")
    for c in num_cols:
        X_all[c] = X_all[c].astype(np.float32)

    # 1. Within-season strictly OOF 5-Fold CV valuation model (CatBoost + LightGBM blend) per season t in {2021, 2022, 2023}
    panel["y_pred_log_oof_t"] = np.nan
    season_fit_metrics: list[dict[str, Any]] = []

    for season_t in sorted(panel["season_t"].unique()):
        s_mask = (panel["season_t"] == season_t).values
        sub_df = panel.loc[s_mask].copy()
        X_sub = X_all.loc[s_mask].copy()
        y_sub = sub_df["y_log_value_t"].values.astype(float)
        strat = make_stratification_key(sub_df, target_col="y_log_value_t")

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        oof_lgb = np.zeros(len(sub_df))
        oof_cb = np.zeros(len(sub_df))

        X_cb_sub = X_sub.copy()
        for c in cat_cols:
            X_cb_sub[c] = X_cb_sub[c].astype(str)

        for fold, (tr, va) in enumerate(skf.split(X_sub, strat)):
            m_lgb = lgb.LGBMRegressor(
                n_estimators=1200,
                learning_rate=0.03,
                num_leaves=31,
                min_child_samples=20,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=0.2,
                reg_lambda=2.0,
                random_state=RANDOM_SEED + fold,
                verbose=-1,
                n_jobs=-1,
            )
            m_lgb.fit(
                X_sub.iloc[tr],
                y_sub[tr],
                eval_set=[(X_sub.iloc[va], y_sub[va])],
                callbacks=[lgb.early_stopping(60, verbose=False)],
            )
            oof_lgb[va] = m_lgb.predict(X_sub.iloc[va])

            m_cb = CatBoostRegressor(
                iterations=1500,
                learning_rate=0.04,
                depth=6,
                l2_leaf_reg=5.0,
                one_hot_max_size=32,
                max_ctr_complexity=1,
                allow_writing_files=False,
                random_seed=RANDOM_SEED + fold,
                verbose=0,
            )
            m_cb.fit(
                X_cb_sub.iloc[tr],
                y_sub[tr],
                cat_features=cat_cols,
                eval_set=(X_cb_sub.iloc[va], y_sub[va]),
                early_stopping_rounds=80,
                verbose=False,
            )
            oof_cb[va] = m_cb.predict(X_cb_sub.iloc[va])

        oof_blend = 0.5 * oof_lgb + 0.5 * oof_cb
        panel.loc[s_mask, "y_pred_log_oof_t"] = oof_blend
        season_fit_metrics.append({
            "season_t": int(season_t),
            "n_players": int(len(sub_df)),
            "oof_r2_causal": float(r2_score(y_sub, oof_blend)),
            "oof_rmse_causal": float(root_mean_squared_error(y_sub, oof_blend)),
        })

    panel["fark_log_t"] = panel["y_pred_log_oof_t"] - panel["y_log_value_t"]

    # 2. Pure Rolling Out-of-Time Check: Train strictly on season t-1 -> Predict season t (2022 & 2023)
    panel["y_pred_log_rolling_t"] = np.nan
    rolling_metrics: list[dict[str, Any]] = []
    for target_s in (2022, 2023):
        tr_m = (panel["season_t"] == (target_s - 1)).values
        te_m = (panel["season_t"] == target_s).values
        X_cb_tr = X_all.loc[tr_m].copy()
        X_cb_te = X_all.loc[te_m].copy()
        for c in cat_cols:
            X_cb_tr[c] = X_cb_tr[c].astype(str)
            X_cb_te[c] = X_cb_te[c].astype(str)
        m_cb = CatBoostRegressor(iterations=800, learning_rate=0.04, depth=6, l2_leaf_reg=5.0, random_seed=RANDOM_SEED, verbose=0)
        m_cb.fit(X_cb_tr, panel.loc[tr_m, "y_log_value_t"].values, cat_features=cat_cols, verbose=False)
        preds = m_cb.predict(X_cb_te)
        panel.loc[te_m, "y_pred_log_rolling_t"] = preds
        rolling_metrics.append({
            "train_season": int(target_s - 1),
            "score_season": int(target_s),
            "n_scored": int(te_m.sum()),
            "rolling_r2": float(r2_score(panel.loc[te_m, "y_log_value_t"].values, preds)),
            "rolling_rmse": float(root_mean_squared_error(panel.loc[te_m, "y_log_value_t"].values, preds)),
        })
    panel["fark_log_rolling_t"] = panel["y_pred_log_rolling_t"] - panel["y_log_value_t"]

    # Evaluate Pooled 2021-2023 Causal Panel (OOF)
    pooled_21_23 = evaluate_moneyball_cohort(
        panel,
        fark_col="fark_log_t",
        return_log_col="realized_12m_log_return",
        return_pct_col="realized_12m_pct_return",
        y_t_col="y_log_value_t",
        season_col="season_t",
        fark_thresh=0.20,
    )

    # Evaluate Rolling Out-of-Time Panel (2022 & 2023)
    rolling_sub = panel[panel["season_t"].isin([2022, 2023])].copy()
    rolling_22_23 = evaluate_moneyball_cohort(
        rolling_sub,
        fark_col="fark_log_rolling_t",
        return_log_col="realized_12m_log_return",
        return_pct_col="realized_12m_pct_return",
        y_t_col="y_log_value_t",
        season_col="season_t",
        fark_thresh=0.20,
    )

    # Per-season breakdown (2021, 2022, 2023)
    per_season_results = {}
    for s in (2021, 2022, 2023):
        sub = panel[panel["season_t"] == s].copy()
        per_season_results[str(s)] = evaluate_moneyball_cohort(
            sub,
            fark_col="fark_log_t",
            return_log_col="realized_12m_log_return",
            return_pct_col="realized_12m_pct_return",
            y_t_col="y_log_value_t",
            season_col=None,
            fark_thresh=0.20,
        )

    # 3. Prospective 2024-25 -> 2025-26 Validation using our exact Champion 900-min OOF model!
    prospective_24_25 = evaluate_moneyball_cohort(
        df_scored_900,
        fark_col="fark_log",
        return_log_col="realized_12m_log_return",
        return_pct_col="realized_12m_pct_return",
        y_t_col="y_log_value",
        season_col=None,
        fark_thresh=0.20,
    )

    payload = {
        "historical_causal_panel_2021_2023": {
            "n_causal_features": len(all_cols),
            "causal_valuation_model_fit": season_fit_metrics,
            "pooled_oof_results": pooled_21_23,
            "by_season_results": per_season_results,
            "rolling_out_of_time_2022_2023_fit": rolling_metrics,
            "rolling_out_of_time_2022_2023_results": rolling_22_23,
        },
        "prospective_champion_2024_2025_to_2026": prospective_24_25,
    }

    REPORTS_TABLES.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_TABLES / "temporal_backtest.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    # Save tidy CSV summary of deciles + summary rows for paper tables & figures
    csv_rows = []
    for cohort_name, res in [
        ("Historical_Causal_2021_2023_Pooled", pooled_21_23),
        ("Historical_Rolling_OOT_2022_2023", rolling_22_23),
        ("Prospective_Champion_2024_25_to_2026", prospective_24_25),
    ]:
        for drow in res["decile_monotonicity"]["deciles"]:
            csv_rows.append({"cohort": cohort_name, **drow})
    pd.DataFrame(csv_rows).to_csv(REPORTS_TABLES / "temporal_backtest.csv", index=False)

    # Save scored historical panel for longitudinal case-study inspection (e.g. Cengiz Under 2023-24!)
    panel_out = panel[
        [
            "player_id",
            "player_name",
            "season_t",
            "club_name",
            "league_id",
            "position_group",
            "age_at_snapshot",
            "minutes_played",
            "goals",
            "assists",
            "market_value_t",
            "market_value_t1",
            "y_log_value_t",
            "y_pred_log_oof_t",
            "fark_log_t",
            "realized_12m_log_return",
            "realized_12m_pct_return",
        ]
    ].copy()
    panel_out.to_parquet(TEMPORAL_PANEL_PATH.parent / "temporal_backtest_scored.parquet", index=False)

    return payload
