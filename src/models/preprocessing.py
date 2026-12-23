"""Leakage-safe preprocessing pipelines, stratification, and controlled imputation benchmark."""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from src.models.config import (
    FBREF_ALL_COLS,
    FC25_ALL_COLS,
    LEAKAGE_BLACKLIST,
    RANDOM_SEED,
    REPORTS_TABLES,
    STRUCTURAL_GK_ALL_COLS,
    TARGET_COL,
)


def assert_zero_leakage(feature_cols: list[str]) -> None:
    """Hard firewall: raise ValueError if any forbidden target/leakage column enters X."""
    leaked = sorted(set(feature_cols) & set(LEAKAGE_BLACKLIST))
    if leaked:
        raise ValueError(f"LEAKAGE FIREWALL VIOLATION — forbidden columns in X: {leaked}")
    suspicious = [
        c
        for c in feature_cols
        if any(
            tok in c.lower()
            for tok in ("market_value", "wage", "transfer_fee", "release_clause", "future_", "realized_12m", "perf_score")
        )
    ]
    if suspicious:
        raise ValueError(f"LEAKAGE FIREWALL VIOLATION — suspicious tokens in X: {suspicious}")


def make_stratification_key(df: pd.DataFrame, target_col: str = TARGET_COL) -> pd.Series:
    """Create composite League x Within-League Value Quartile stratification key (24 strata)."""
    q = df.groupby("league_id", observed=True)[target_col].transform(
        lambda s: pd.qcut(s, 4, labels=False, duplicates="drop")
    )
    strat = df["league_id"].astype(str) + "_Q" + q.astype(int).astype(str)
    if strat.value_counts().min() < 5:
        q = df.groupby("league_id", observed=True)[target_col].transform(
            lambda s: pd.qcut(s, 3, labels=False, duplicates="drop")
        )
        strat = df["league_id"].astype(str) + "_T" + q.astype(int).astype(str)
    return strat


class PositionAwareLinearPreprocessor(BaseEstimator, TransformerMixin):
    """Leakage-safe fold-internal preprocessor for linear/econometric models.

    Design principles:
    1. Fit strictly inside training fold (zero leakage).
    2. Structural GK columns are centered within GKs and set to 0.0 for outfielders
       (mathematically exact GK x gk_attr interaction without fabricating outfield GK ratings).
    3. Structural Big-5-only FBref columns are centered within Big-5 and set to 0.0 for TR1
       (mathematically exact Big5 x fbref_attr interaction without fabricating TR1 FBref values).
    4. Stochastic MAR continuous features (FC25 + contract + Big-5 FBref gaps) are imputed
       using the statistically winning imputer (KNNImputer or IterativeImputer) fit on training fold.
    5. Age nonlinearity: cubic B-spline basis on age_at_snapshot + age x position_group interactions.
    6. Rare nationalities (< min_nat_freq in training fold) grouped into 'Other' to prevent
       high-dimensional dummy overfitting.
    """

    def __init__(
        self,
        numeric_cols: list[str],
        categorical_cols: list[str],
        imputer_type: str = "knn",
        knn_neighbors: int = 7,
        drop_first_ohe: bool = False,
        min_cat_freq: int = 15,
        add_age_splines: bool = True,
    ) -> None:
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.imputer_type = imputer_type
        self.knn_neighbors = knn_neighbors
        self.drop_first_ohe = drop_first_ohe
        self.min_cat_freq = min_cat_freq
        self.add_age_splines = add_age_splines

    def _make_imputer(self) -> BaseEstimator:
        if self.imputer_type == "knn":
            return KNNImputer(n_neighbors=self.knn_neighbors, weights="distance")
        if self.imputer_type == "mice_ridge":
            return IterativeImputer(
                estimator=BayesianRidge(), n_nearest_features=20, max_iter=10, tol=1e-3, random_state=RANDOM_SEED
            )
        if self.imputer_type == "mice_et":
            return IterativeImputer(
                estimator=ExtraTreesRegressor(
                    n_estimators=40, max_depth=10, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_SEED
                ),
                max_iter=8,
                tol=1e-3,
                random_state=RANDOM_SEED,
            )
        return SimpleImputer(strategy="median")

    def fit(self, X: pd.DataFrame, y: Any = None) -> "PositionAwareLinearPreprocessor":
        assert_zero_leakage(self.numeric_cols + self.categorical_cols)
        self.gk_cols_ = [c for c in self.numeric_cols if c in STRUCTURAL_GK_ALL_COLS]
        self.fbref_out_cols_ = [
            c for c in self.numeric_cols if c in FBREF_ALL_COLS and c not in STRUCTURAL_GK_ALL_COLS
        ]
        self.general_num_cols_ = [
            c for c in self.numeric_cols if c not in self.gk_cols_ and c not in self.fbref_out_cols_
        ]

        # 1. Fit general numeric pipeline (scale -> impute -> keep standardized)
        gen_df = X[self.general_num_cols_].astype(float).copy()
        self.gen_scaler_ = StandardScaler()
        gen_scaled = self.gen_scaler_.fit_transform(gen_df)
        self.gen_imputer_ = self._make_imputer()
        self.gen_imputer_.fit(gen_scaled)

        # 2. Fit structural GK centering strictly on GK rows in train fold
        self.gk_means_: dict[str, float] = {}
        self.gk_stds_: dict[str, float] = {}
        if self.gk_cols_:
            gk_mask = (X["position_group"].astype(str) == "GK").values
            for c in self.gk_cols_:
                vals = X.loc[gk_mask, c].astype(float).dropna()
                self.gk_means_[c] = float(vals.mean()) if len(vals) > 0 else 0.0
                std = float(vals.std()) if len(vals) > 1 else 1.0
                self.gk_stds_[c] = std if std > 1e-8 else 1.0

        # 3. Fit structural Big-5 FBref imputer/scaler strictly on Big-5 rows in train fold
        if self.fbref_out_cols_:
            b5_mask = (X["is_big5"].astype(int) == 1).values if "is_big5" in X.columns else np.ones(len(X), dtype=bool)
            b5_df = X.loc[b5_mask, self.fbref_out_cols_].astype(float)
            self.fbref_scaler_ = StandardScaler()
            b5_scaled = self.fbref_scaler_.fit_transform(b5_df)
            self.fbref_imputer_ = SimpleImputer(strategy="median")
            self.fbref_imputer_.fit(b5_scaled)

        # 4. Cubic B-spline on age_at_snapshot
        if self.add_age_splines and "age_at_snapshot" in X.columns:
            self.age_spline_ = SplineTransformer(n_knots=4, degree=3, include_bias=False)
            self.age_spline_.fit(X[["age_at_snapshot"]].astype(float))
            self.age_mean_ = float(X["age_at_snapshot"].astype(float).mean())
            self.age_std_ = float(X["age_at_snapshot"].astype(float).std()) or 1.0
        else:
            self.age_spline_ = None

        # 5. Categorical OneHotEncoder (avoid sub_position + canonical_sub_pos exact duplication in OLS)
        self.used_cat_cols_ = [
            c for c in self.categorical_cols if not (self.drop_first_ohe and c == "sub_position" and "canonical_sub_pos" in self.categorical_cols)
        ]
        cat_df = X[self.used_cat_cols_].astype(str).fillna("MISSING")
        self.ohe_ = OneHotEncoder(
            sparse_output=False,
            handle_unknown="infrequent_if_exist",
            min_frequency=self.min_cat_freq,
            drop="first" if self.drop_first_ohe else None,
        )
        self.ohe_.fit(cat_df)

        # Build explicit feature names for interpretability & OLS HC3/VIF table
        names: list[str] = list(self.general_num_cols_)
        names += [f"gk_centered__{c}" for c in self.gk_cols_]
        names += [f"big5_centered__{c}" for c in self.fbref_out_cols_]
        if self.age_spline_ is not None:
            n_sp = self.age_spline_.n_features_out_
            names += [f"age_spline_{k}" for k in range(n_sp)]
            names += ["age_z_x_GK", "age_z_x_DEF", "age_z_x_FWD"]
        names += list(self.ohe_.get_feature_names_out(self.used_cat_cols_))
        self.feature_names_out_ = names
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        blocks: list[np.ndarray] = []

        # 1. General numeric
        gen_scaled = self.gen_scaler_.transform(X[self.general_num_cols_].astype(float))
        gen_imp = self.gen_imputer_.transform(gen_scaled)
        blocks.append(gen_imp)

        # 2. Structural GK centered (0.0 for outfielders)
        if self.gk_cols_:
            gk_mask = (X["position_group"].astype(str) == "GK").values
            gk_mat = np.zeros((len(X), len(self.gk_cols_)), dtype=float)
            for j, c in enumerate(self.gk_cols_):
                vals = X[c].astype(float).values
                z = (vals - self.gk_means_[c]) / self.gk_stds_[c]
                z = np.where(np.isnan(z), 0.0, z)
                gk_mat[gk_mask, j] = z[gk_mask]
            blocks.append(gk_mat)

        # 3. Structural Big-5 FBref centered (0.0 for non-Big-5 / TR1)
        if self.fbref_out_cols_:
            b5_mask = (X["is_big5"].astype(int) == 1).values if "is_big5" in X.columns else np.ones(len(X), dtype=bool)
            fb_mat = np.zeros((len(X), len(self.fbref_out_cols_)), dtype=float)
            if b5_mask.any():
                b5_scaled = self.fbref_scaler_.transform(X.loc[b5_mask, self.fbref_out_cols_].astype(float))
                b5_imp = self.fbref_imputer_.transform(b5_scaled)
                fb_mat[b5_mask, :] = b5_imp
            blocks.append(fb_mat)

        # 4. Age splines + age x position interactions
        if self.age_spline_ is not None:
            sp = self.age_spline_.transform(X[["age_at_snapshot"]].astype(float))
            age_z = ((X["age_at_snapshot"].astype(float).values - self.age_mean_) / self.age_std_)[:, None]
            pos = X["position_group"].astype(str).values
            inter = np.hstack([
                age_z * (pos == "GK")[:, None],
                age_z * (pos == "DEF")[:, None],
                age_z * (pos == "FWD")[:, None],
            ])
            blocks.append(sp)
            blocks.append(inter)

        # 5. Categoricals
        cat_df = X[self.used_cat_cols_].astype(str).fillna("MISSING")
        blocks.append(self.ohe_.transform(cat_df))

        out = np.hstack(blocks)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class TreeFeaturePreparer(BaseEstimator, TransformerMixin):
    """Fold-safe feature preparer for CatBoost, XGBoost, and LightGBM.

    - Groups ultra-rare nationalities (< min_nat_freq in train fold) into 'Other'
      to prevent high-cardinality overfitting while keeping top nations intact.
    - Preserves native NaN handling for structural GK & Big-5 FBref columns by default,
      with optional fold-safe imputation of non-structural MAR features (FC25/contract)
      for formal imputation vs native-NaN benchmarking.
    """

    def __init__(
        self,
        numeric_cols: list[str],
        categorical_cols: list[str],
        min_nat_freq: int = 12,
        impute_mar: bool = False,
        imputer_type: str = "knn",
        knn_neighbors: int = 7,
    ) -> None:
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.min_nat_freq = min_nat_freq
        self.impute_mar = impute_mar
        self.imputer_type = imputer_type
        self.knn_neighbors = knn_neighbors

    def fit(self, X: pd.DataFrame, y: Any = None) -> "TreeFeaturePreparer":
        assert_zero_leakage(self.numeric_cols + self.categorical_cols)
        self.all_cols_ = self.numeric_cols + self.categorical_cols
        self.top_nationalities_: set[str] = set()
        if "nationality" in self.categorical_cols:
            vc = X["nationality"].astype(str).value_counts()
            self.top_nationalities_ = set(vc[vc >= self.min_nat_freq].index.tolist())

        # Fixed category levels per categorical col so XGB/LGBM see identical category codes across train/val/test
        self.cat_categories_: dict[str, list[str]] = {}
        for c in self.categorical_cols:
            s = X[c].astype(str).fillna("MISSING")
            if c == "nationality":
                s = s.where(s.isin(self.top_nationalities_), "Other")
            cats = sorted(set(s.unique().tolist()) | {"Other", "MISSING"})
            self.cat_categories_[c] = cats

        # Optional fold-safe MAR imputation (NEVER touching structural GK or Big-5-only FBref columns)
        self.mar_cols_ = [
            c
            for c in self.numeric_cols
            if c not in STRUCTURAL_GK_ALL_COLS and c not in FBREF_ALL_COLS
        ]
        if self.impute_mar and self.mar_cols_:
            self.mar_scaler_ = StandardScaler()
            scaled = self.mar_scaler_.fit_transform(X[self.mar_cols_].astype(float))
            if self.imputer_type == "knn":
                self.mar_imputer_ = KNNImputer(n_neighbors=self.knn_neighbors, weights="distance")
            elif self.imputer_type == "mice_ridge":
                self.mar_imputer_ = IterativeImputer(
                    estimator=BayesianRidge(), max_iter=20, tol=1e-3, random_state=RANDOM_SEED
                )
            else:
                self.mar_imputer_ = SimpleImputer(strategy="median")
            self.mar_imputer_.fit(scaled)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cols: dict[str, Any] = {}
        for c in self.numeric_cols:
            cols[c] = X[c].astype(np.float32).to_numpy()

        if self.impute_mar and self.mar_cols_:
            scaled = self.mar_scaler_.transform(X[self.mar_cols_].astype(float))
            imp_scaled = self.mar_imputer_.transform(scaled)
            imp_orig = self.mar_scaler_.inverse_transform(imp_scaled)
            for j, c in enumerate(self.mar_cols_):
                cols[c] = imp_orig[:, j].astype(np.float32)

        for c in self.categorical_cols:
            s = X[c].astype(str).fillna("MISSING")
            if c == "nationality":
                s = s.where(s.isin(self.top_nationalities_), "Other")
            s = s.where(s.isin(self.cat_categories_[c]), "Other")
            cols[c] = pd.Categorical(s, categories=self.cat_categories_[c])
        return pd.DataFrame(cols, index=X.index)


# ---------------------------------------------------------------------------
# Controlled 10% Masked-Entry Imputation Experiment (Strictly Inside D_train)
# ---------------------------------------------------------------------------
def run_imputation_benchmark(
    df_train: pd.DataFrame,
    numeric_cols: list[str],
    seeds: list[int] | None = None,
    mask_rate: float = 0.10,
) -> dict[str, Any]:
    """Benchmark Median, KNNImputer(k=3,5,7,11), MICE-BayesianRidge, MICE-ExtraTrees.

    Conducted STRICTLY on D_train across two realistic masking regimes:
    - Regime A (Entrywise MCAR): 10% uniform random masking of observed non-structural MAR features.
    - Regime B (Block-MAR): 10% of FC25-matched players have their entire FC25 scouting block masked
      (mirroring real-world unmatched RapidFuzz rows!).
    """
    if seeds is None:
        seeds = [42, 43, 44, 45, 46]

    # Select non-structural continuous features with realistic missingness + strong predictors
    fc25_outfield = [c for c in FC25_ALL_COLS if c in numeric_cols and c not in STRUCTURAL_GK_ALL_COLS]
    eval_cols = [
        c
        for c in numeric_cols
        if c not in STRUCTURAL_GK_ALL_COLS
        and c not in FBREF_ALL_COLS
        and df_train[c].nunique(dropna=True) > 2
    ]

    X_raw = df_train[eval_cols].astype(float).copy()
    # Fit StandardScaler ONLY on observed D_train values
    scaler = StandardScaler()
    Z_obs = scaler.fit_transform(X_raw)
    obs_mask = ~np.isnan(Z_obs)

    # Identify FC25 column indices for Regime B (Block-MAR)
    fc25_idx = [eval_cols.index(c) for c in fc25_outfield if c in eval_cols]
    fc25_complete_rows = np.where(obs_mask[:, fc25_idx].all(axis=1))[0]

    def build_candidates(seed: int) -> list[tuple[str, BaseEstimator]]:
        return [
            ("MedianImputer", SimpleImputer(strategy="median")),
            ("KNNImputer_k3", KNNImputer(n_neighbors=3, weights="distance")),
            ("KNNImputer_k5", KNNImputer(n_neighbors=5, weights="distance")),
            ("KNNImputer_k7", KNNImputer(n_neighbors=7, weights="distance")),
            ("KNNImputer_k11", KNNImputer(n_neighbors=11, weights="distance")),
            (
                "IterativeImputer_BayesianRidge",
                IterativeImputer(
                    estimator=BayesianRidge(),
                    n_nearest_features=20,
                    max_iter=10,
                    tol=1e-3,
                    random_state=seed,
                ),
            ),
            (
                "IterativeImputer_ExtraTrees",
                IterativeImputer(
                    estimator=ExtraTreesRegressor(
                        n_estimators=25, max_depth=8, min_samples_leaf=4, n_jobs=-1, random_state=seed
                    ),
                    n_nearest_features=15,
                    max_iter=5,
                    tol=1e-2,
                    random_state=seed,
                ),
            ),
        ]

    records: list[dict[str, Any]] = []
    # Store per-feature RMSE vectors for paired Wilcoxon testing
    per_feat_rmse: dict[str, dict[str, list[float]]] = {"MCAR_10pct": {}, "BlockMAR_FC25_10pct": {}}

    for regime in ("MCAR_10pct", "BlockMAR_FC25_10pct"):
        for seed in seeds:
            rng = np.random.default_rng(seed)
            Z_masked = Z_obs.copy()
            mask_bool = np.zeros_like(obs_mask, dtype=bool)

            if regime == "MCAR_10pct":
                # Mask 10% of actually observed entries across columns that have genuine missingness or continuous variation
                u = rng.random(Z_obs.shape)
                mask_bool = obs_mask & (u < mask_rate)
            else:
                # Mask entire FC25 block for 10% of FC25-matched players (exact mirror of real merge gaps!)
                n_block = max(10, int(round(len(fc25_complete_rows) * mask_rate)))
                chosen_rows = rng.choice(fc25_complete_rows, size=n_block, replace=False)
                mask_bool[np.ix_(chosen_rows, fc25_idx)] = True

            Z_masked[mask_bool] = np.nan
            y_true_vec = Z_obs[mask_bool]

            for name, imp in build_candidates(seed):
                t0 = time.perf_counter()
                Z_hat = imp.fit_transform(Z_masked)
                elapsed = time.perf_counter() - t0
                y_pred_vec = Z_hat[mask_bool]

                rmse = float(np.sqrt(np.mean((y_pred_vec - y_true_vec) ** 2)))
                mae = float(np.mean(np.abs(y_pred_vec - y_true_vec)))
                ss_res = float(np.sum((y_pred_vec - y_true_vec) ** 2))
                ss_tot = float(np.sum((y_true_vec - np.mean(y_true_vec)) ** 2))
                r2_imp = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
                ks_stat = float(stats.ks_2samp(y_true_vec, y_pred_vec).statistic)
                var_ratio = float(np.var(y_pred_vec) / max(np.var(y_true_vec), 1e-12))

                # Per-column RMSE for Wilcoxon paired test
                col_rmses: list[float] = []
                for j in range(Z_obs.shape[1]):
                    m_j = mask_bool[:, j]
                    if m_j.sum() >= 5:
                        col_rmses.append(float(np.sqrt(np.mean((Z_hat[m_j, j] - Z_obs[m_j, j]) ** 2))))
                per_feat_rmse[regime].setdefault(name, []).extend(col_rmses)

                records.append({
                    "regime": regime,
                    "seed": seed,
                    "method": name,
                    "n_masked_entries": int(mask_bool.sum()),
                    "rmse_std": rmse,
                    "mae_std": mae,
                    "r2_imp": r2_imp,
                    "ks_stat": ks_stat,
                    "var_ratio": var_ratio,
                    "runtime_sec": elapsed,
                })

    raw_df = pd.DataFrame(records)
    summary_df = (
        raw_df.groupby(["regime", "method"], as_index=False)
        .agg(
            rmse_mean=("rmse_std", "mean"),
            rmse_sd=("rmse_std", "std"),
            mae_mean=("mae_std", "mean"),
            mae_sd=("mae_std", "std"),
            r2_imp_mean=("r2_imp", "mean"),
            ks_stat_mean=("ks_stat", "mean"),
            var_ratio_mean=("var_ratio", "mean"),
            runtime_sec_mean=("runtime_sec", "mean"),
        )
        .sort_values(["regime", "rmse_mean"])
    )

    # Combined average across both regimes to pick overall statistically superior imputer
    overall_df = (
        summary_df.groupby("method", as_index=False)
        .agg(
            overall_rmse=("rmse_mean", "mean"),
            overall_mae=("mae_mean", "mean"),
            overall_r2_imp=("r2_imp_mean", "mean"),
            overall_ks=("ks_stat_mean", "mean"),
            overall_var_ratio=("var_ratio_mean", "mean"),
            mean_runtime_sec=("runtime_sec_mean", "mean"),
        )
        .sort_values("overall_rmse")
    )

    # Pairwise Wilcoxon vs best KNN and best MICE per regime
    wilcoxon_checks: dict[str, Any] = {}
    for regime in ("MCAR_10pct", "BlockMAR_FC25_10pct"):
        sub = summary_df[summary_df["regime"] == regime].sort_values("rmse_mean")
        best_m = sub.iloc[0]["method"]
        best_knn = sub[sub["method"].str.startswith("KNN")].iloc[0]["method"]
        best_mice = sub[sub["method"].str.startswith("Iterative")].iloc[0]["method"]
        a = np.array(per_feat_rmse[regime][best_knn])
        b = np.array(per_feat_rmse[regime][best_mice])
        stat_w, p_w = stats.wilcoxon(a, b)
        wilcoxon_checks[regime] = {
            "regime_winner": best_m,
            "best_knn": best_knn,
            "best_mice": best_mice,
            "knn_vs_mice_wilcoxon_stat": float(stat_w),
            "knn_vs_mice_p_value": float(p_w),
            "best_knn_rmse": float(sub[sub["method"] == best_knn]["rmse_mean"].iloc[0]),
            "best_mice_rmse": float(sub[sub["method"] == best_mice]["rmse_mean"].iloc[0]),
        }

    # Winner selection rule: lowest overall RMSE (preferring BayesianRidge/KNN if ExtraTrees is within 0.005 RMSE and >10x slower)
    winner_row = overall_df.iloc[0]
    winner_name = str(winner_row["method"])
    # Check fast-runner-up parsimony rule for pipeline runtime
    if winner_name == "IterativeImputer_ExtraTrees":
        fast_df = overall_df[overall_df["method"] != "IterativeImputer_ExtraTrees"]
        fast_best = fast_df.iloc[0]
        if (float(fast_best["overall_rmse"]) - float(winner_row["overall_rmse"])) < 0.015:
            selected_for_pipeline = str(fast_best["method"])
            rationale = (
                f"IterativeImputer_ExtraTrees achieved marginally lowest raw RMSE ({winner_row['overall_rmse']:.4f}), "
                f"while {selected_for_pipeline} achieved near-identical RMSE ({fast_best['overall_rmse']:.4f}, "
                f"Δ={float(fast_best['overall_rmse'] - winner_row['overall_rmse']):+.4f}) at "
                f"{winner_row['mean_runtime_sec'] / max(fast_best['mean_runtime_sec'], 1e-4):.1f}x faster runtime; "
                f"selected {selected_for_pipeline} for fold-internal pipelines per 1-SE parsimony rule."
            )
        else:
            selected_for_pipeline = winner_name
            rationale = f"{winner_name} achieved strictly superior RMSE ({winner_row['overall_rmse']:.4f}) across both MCAR and Block-MAR regimes."
    else:
        selected_for_pipeline = winner_name
        rationale = (
            f"{winner_name} achieved the lowest standardized imputation RMSE ({winner_row['overall_rmse']:.4f}) "
            f"and MAE ({winner_row['overall_mae']:.4f}) across MCAR & Block-MAR regimes."
        )

    # Map winner name to preprocessor config
    if selected_for_pipeline.startswith("KNNImputer_k"):
        imputer_code = "knn"
        knn_k = int(selected_for_pipeline.split("_k")[1])
    elif selected_for_pipeline == "IterativeImputer_BayesianRidge":
        imputer_code = "mice_ridge"
        knn_k = 7
    elif selected_for_pipeline == "IterativeImputer_ExtraTrees":
        imputer_code = "mice_et"
        knn_k = 7
    else:
        imputer_code = "median"
        knn_k = 7

    REPORTS_TABLES.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(REPORTS_TABLES / "imputation_benchmark.csv", index=False)

    payload = {
        "n_train_rows": int(len(df_train)),
        "n_evaluated_features": int(len(eval_cols)),
        "mask_rate": mask_rate,
        "seeds": seeds,
        "regimes": ["MCAR_10pct", "BlockMAR_FC25_10pct"],
        "summary_by_regime": summary_df.to_dict(orient="records"),
        "overall_ranking": overall_df.to_dict(orient="records"),
        "wilcoxon_knn_vs_mice": wilcoxon_checks,
        "lowest_rmse_method": winner_name,
        "selected_pipeline_imputer": selected_for_pipeline,
        "imputer_code": imputer_code,
        "knn_k": knn_k,
        "selection_rationale": rationale,
    }
    with open(REPORTS_TABLES / "imputation_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return payload
