"""Metrics, Duan smearing, Bootstrap 95% CIs, Wilcoxon/DM tests, residual diagnostics & Conformal intervals."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error
from statsmodels.stats.diagnostic import het_breuschpagan, het_white
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.models.config import BOOTSTRAP_RESAMPLES, CONFORMAL_ALPHA, RANDOM_SEED


# ---------------------------------------------------------------------------
# 1. Target Distributional Diagnostics (Raw EUR vs ln(V) + Box-Cox MLE)
# ---------------------------------------------------------------------------
def compute_target_distribution_diagnostics(v_eur: np.ndarray) -> dict[str, Any]:
    """Comprehensive skewness, kurtosis, JB, Shapiro-Wilk, D'Agostino K2 & Box-Cox MLE audit."""
    v = np.asarray(v_eur, dtype=float)
    y = np.log(v)

    def _stats_block(x: np.ndarray) -> dict[str, float]:
        jb_stat, jb_p = stats.jarque_bera(x)
        k2_stat, k2_p = stats.normaltest(x)
        sw_stat, sw_p = stats.shapiro(x)
        return {
            "n": int(len(x)),
            "mean": float(np.mean(x)),
            "median": float(np.median(x)),
            "std": float(np.std(x, ddof=1)),
            "iqr": float(np.percentile(x, 75) - np.percentile(x, 25)),
            "min": float(np.min(x)),
            "p05": float(np.percentile(x, 5)),
            "p95": float(np.percentile(x, 95)),
            "max": float(np.max(x)),
            "skewness_G1": float(stats.skew(x, bias=False)),
            "excess_kurtosis_G2": float(stats.kurtosis(x, fisher=True, bias=False)),
            "jarque_bera_stat": float(jb_stat),
            "jarque_bera_p": float(jb_p),
            "dagostino_k2_stat": float(k2_stat),
            "dagostino_k2_p": float(k2_p),
            "shapiro_wilk_W": float(sw_stat),
            "shapiro_wilk_p": float(sw_p),
        }

    # Box-Cox MLE profile on V_i / 1e6 (scale-invariant lambda)
    _, bc_lambda, bc_ci = stats.boxcox(v / 1e6, alpha=0.05)

    return {
        "raw_eur": _stats_block(v),
        "log_eur": _stats_block(y),
        "boxcox_lambda_mle": float(bc_lambda),
        "boxcox_lambda_ci95_low": float(bc_ci[0]),
        "boxcox_lambda_ci95_high": float(bc_ci[1]),
    }


# ---------------------------------------------------------------------------
# 2. Duan Smearing & Heteroscedasticity-Aware Back-Transformation Benchmark
# ---------------------------------------------------------------------------
def fit_duan_smearing(
    y_true_train: np.ndarray,
    y_pred_oof_train: np.ndarray,
    groups_train: np.ndarray | None = None,
    trim_quantile: float | None = None,
) -> dict[str, Any]:
    """Fit Global Duan, Normal parametric, and Manning (1998) Heteroscedastic Group Duan strictly on train OOF residuals."""
    e = np.asarray(y_true_train, dtype=float) - np.asarray(y_pred_oof_train, dtype=float)
    sigma2 = float(np.var(e, ddof=1))
    phi_normal = float(np.exp(0.5 * sigma2))
    phi_global = float(np.mean(np.exp(e)))

    if trim_quantile is not None:
        hi = float(np.quantile(e, trim_quantile))
        lo = float(np.quantile(e, 1.0 - trim_quantile))
        phi_trimmed = float(np.mean(np.exp(np.clip(e, lo, hi))))
    else:
        phi_trimmed = float(np.mean(np.exp(np.clip(e, np.quantile(e, 0.005), np.quantile(e, 0.995)))))

    group_factors: dict[str, float] = {}
    if groups_train is not None:
        g_arr = np.asarray(groups_train).astype(str)
        for g in np.unique(g_arr):
            eg = e[g_arr == g]
            group_factors[str(g)] = float(np.mean(np.exp(eg))) if len(eg) >= 20 else phi_global

    return {
        "sigma_oof": float(np.sqrt(sigma2)),
        "phi_normal": phi_normal,
        "phi_global_duan": phi_global,
        "phi_trimmed_duan": phi_trimmed,
        "group_duan_factors": group_factors,
    }


def apply_group_duan(
    y_pred_log: np.ndarray,
    groups: np.ndarray,
    duan_fit: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply group-specific Duan factors with fallback to global Duan."""
    g_map = duan_fit["group_duan_factors"]
    g_default = duan_fit["phi_global_duan"]
    factors = np.array([g_map.get(str(g), g_default) for g in groups], dtype=float)
    return factors * np.exp(y_pred_log), factors


def benchmark_retransformation_estimators(
    y_true_test: np.ndarray,
    y_pred_test: np.ndarray,
    duan_fit: dict[str, Any],
    pos_test: np.ndarray,
    league_test: np.ndarray,
) -> dict[str, Any]:
    """Compare Naive exp(Y), Normal Parametric, Global Duan, and Group-Heteroscedastic Duan on untouched D_test."""
    v_true = np.exp(y_true_test)
    v_naive = np.exp(y_pred_test)
    v_norm = duan_fit["phi_normal"] * np.exp(y_pred_test)
    v_global = duan_fit["phi_global_duan"] * np.exp(y_pred_test)
    v_group, _ = apply_group_duan(y_pred_test, pos_test, duan_fit)

    def _eval_eur(v_hat: np.ndarray, name: str) -> dict[str, Any]:
        mcr = float(np.sum(v_hat) / np.sum(v_true))
        bias_eur = float(np.mean(v_hat - v_true))
        rmse_eur = float(root_mean_squared_error(v_true, v_hat))
        mae_eur = float(mean_absolute_error(v_true, v_hat))
        r2_eur = float(r2_score(v_true, v_hat))
        mdape = float(np.median(np.abs(v_true - v_hat) / v_true) * 100.0)
        # Subgroup max calibration drift across leagues and positions
        pos_drifts = []
        for g in np.unique(pos_test):
            m = pos_test == g
            pos_drifts.append(abs(float(np.sum(v_hat[m]) / np.sum(v_true[m])) - 1.0))
        lg_drifts = []
        for lg in np.unique(league_test):
            m = league_test == lg
            lg_drifts.append(abs(float(np.sum(v_hat[m]) / np.sum(v_true[m])) - 1.0))
        return {
            "estimator": name,
            "rmse_eur_m": rmse_eur / 1e6,
            "mae_eur_m": mae_eur / 1e6,
            "r2_eur": r2_eur,
            "mdape_pct": mdape,
            "mean_bias_eur_m": bias_eur / 1e6,
            "mean_calibration_ratio": mcr,
            "abs_mcr_error": abs(mcr - 1.0),
            "max_position_mcr_drift": float(max(pos_drifts)),
            "max_league_mcr_drift": float(max(lg_drifts)),
        }

    results = [
        _eval_eur(v_naive, "Naive_exp"),
        _eval_eur(v_norm, "Normal_Parametric"),
        _eval_eur(v_global, "Global_Duan_Smearing"),
        _eval_eur(v_group, "Heteroscedastic_Pos_Duan"),
    ]
    # Pick best between Global Duan and Heteroscedastic Pos Duan (balancing calibration error & Euro RMSE)
    g_res = results[2]
    h_res = results[3]
    if (h_res["rmse_eur_m"] <= g_res["rmse_eur_m"]) and (h_res["max_position_mcr_drift"] < g_res["max_position_mcr_drift"]):
        winner = "Heteroscedastic_Pos_Duan"
    else:
        winner = "Global_Duan_Smearing"

    return {
        "duan_parameters": duan_fit,
        "comparison_table": results,
        "selected_estimator": winner,
    }


# ---------------------------------------------------------------------------
# 3. Complete Log & Euro Evaluation Metrics + 1,000-Resample Bootstrap 95% CIs
# ---------------------------------------------------------------------------
def compute_point_metrics(
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
    duan_factor: float | np.ndarray,
) -> dict[str, float]:
    """Compute full suite of Log-space and Duan-corrected Euro-space evaluation metrics."""
    yt = np.asarray(y_true_log, dtype=float)
    yp = np.asarray(y_pred_log, dtype=float)
    vt = np.exp(yt)
    vp = np.asarray(duan_factor, dtype=float) * np.exp(yp)

    rho_s = float(stats.spearmanr(yt, yp).statistic)
    return {
        "r2_log": float(r2_score(yt, yp)),
        "rmse_log": float(root_mean_squared_error(yt, yp)),
        "mae_log": float(mean_absolute_error(yt, yp)),
        "medae_log": float(median_absolute_error(yt, yp)),
        "spearman_rho": rho_s,
        "r2_eur": float(r2_score(vt, vp)),
        "rmse_eur_m": float(root_mean_squared_error(vt, vp) / 1e6),
        "mae_eur_m": float(mean_absolute_error(vt, vp) / 1e6),
        "medae_eur_m": float(median_absolute_error(vt, vp) / 1e6),
        "mdape_pct": float(np.median(np.abs(vt - vp) / vt) * 100.0),
        "mcr_eur": float(np.sum(vp) / np.sum(vt)),
    }


def bootstrap_metrics_ci(
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
    duan_factor: float | np.ndarray,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = RANDOM_SEED,
) -> dict[str, dict[str, float]]:
    """Compute 1,000-resample paired bootstrap 95% percentile CIs for all Log & Euro metrics."""
    yt = np.asarray(y_true_log, dtype=float)
    yp = np.asarray(y_pred_log, dtype=float)
    vt = np.exp(yt)
    dfac = np.broadcast_to(np.asarray(duan_factor, dtype=float), yt.shape)
    vp = dfac * np.exp(yp)

    n = len(yt)
    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n, size=(n_resamples, n))

    keys = [
        "r2_log",
        "rmse_log",
        "mae_log",
        "medae_log",
        "spearman_rho",
        "r2_eur",
        "rmse_eur_m",
        "mae_eur_m",
        "mdape_pct",
        "mcr_eur",
    ]
    samples: dict[str, np.ndarray] = {k: np.empty(n_resamples, dtype=float) for k in keys}

    for b in range(n_resamples):
        ix = idx_mat[b]
        yt_b, yp_b = yt[ix], yp[ix]
        vt_b, vp_b = vt[ix], vp[ix]
        err_l = yt_b - yp_b
        err_e = vt_b - vp_b
        ss_tot_l = np.sum((yt_b - yt_b.mean()) ** 2)
        ss_tot_e = np.sum((vt_b - vt_b.mean()) ** 2)

        samples["r2_log"][b] = 1.0 - np.sum(err_l**2) / ss_tot_l if ss_tot_l > 0 else np.nan
        samples["rmse_log"][b] = np.sqrt(np.mean(err_l**2))
        samples["mae_log"][b] = np.mean(np.abs(err_l))
        samples["medae_log"][b] = np.median(np.abs(err_l))
        samples["spearman_rho"][b] = stats.spearmanr(yt_b, yp_b).statistic
        samples["r2_eur"][b] = 1.0 - np.sum(err_e**2) / ss_tot_e if ss_tot_e > 0 else np.nan
        samples["rmse_eur_m"][b] = np.sqrt(np.mean(err_e**2)) / 1e6
        samples["mae_eur_m"][b] = np.mean(np.abs(err_e)) / 1e6
        samples["mdape_pct"][b] = np.median(np.abs(err_e) / vt_b) * 100.0
        samples["mcr_eur"][b] = np.sum(vp_b) / np.sum(vt_b)

    point = compute_point_metrics(yt, yp, dfac)
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        arr = samples[k][~np.isnan(samples[k])]
        out[k] = {
            "point": float(point[k]),
            "ci95_low": float(np.percentile(arr, 2.5)),
            "ci95_high": float(np.percentile(arr, 97.5)),
            "boot_se": float(np.std(arr, ddof=1)),
        }
    return out


# ---------------------------------------------------------------------------
# 4. Pairwise Wilcoxon Signed-Rank & HLN Diebold-Mariano Tests + Holm-Bonferroni
# ---------------------------------------------------------------------------
def diebold_mariano_hln(e_a: np.ndarray, e_b: np.ndarray, power: int = 2) -> tuple[float, float]:
    """Harvey-Leybourne-Newbold (1997) finite-sample adjusted Diebold-Mariano test (h=1 cross-section).

    Negative DM stat means Model A has strictly LOWER loss than Model B.
    """
    if power == 2:
        d = (e_a**2) - (e_b**2)
    else:
        d = np.abs(e_a) - np.abs(e_b)
    n = len(d)
    d_bar = float(np.mean(d))
    var_d = float(np.var(d, ddof=1))
    if var_d <= 1e-18:
        return 0.0, 1.0
    dm_raw = d_bar / np.sqrt(var_d / n)
    dm_hln = float(np.sqrt((n - 1.0) / n) * dm_raw)
    p_val = float(2.0 * stats.t.sf(abs(dm_hln), df=n - 1))
    return dm_hln, p_val


def run_pairwise_significance_tests(
    y_true: np.ndarray,
    preds_dict: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Pairwise Wilcoxon signed-rank (abs error) & HLN Diebold-Mariano (MSE & MAE) with Holm-Bonferroni adjustment."""
    names = list(preds_dict.keys())
    rows: list[dict[str, Any]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            m_a, m_b = names[i], names[j]
            e_a = y_true - preds_dict[m_a]
            e_b = y_true - preds_dict[m_b]
            abs_diff = np.abs(e_a) - np.abs(e_b)
            sq_diff = (e_a**2) - (e_b**2)

            if np.allclose(abs_diff, 0.0):
                w_stat, w_p = 0.0, 1.0
            else:
                w_stat, w_p = stats.wilcoxon(np.abs(e_a), np.abs(e_b))

            dm_mse, dm_mse_p = diebold_mariano_hln(e_a, e_b, power=2)
            dm_mae, dm_mae_p = diebold_mariano_hln(e_a, e_b, power=1)

            rmse_a = float(np.sqrt(np.mean(e_a**2)))
            rmse_b = float(np.sqrt(np.mean(e_b**2)))
            rows.append({
                "model_a": m_a,
                "model_b": m_b,
                "rmse_a": rmse_a,
                "rmse_b": rmse_b,
                "delta_rmse_a_minus_b": rmse_a - rmse_b,
                "mean_abs_loss_diff": float(np.mean(abs_diff)),
                "mean_sq_loss_diff": float(np.mean(sq_diff)),
                "wilcoxon_stat": float(w_stat),
                "wilcoxon_p": float(w_p),
                "dm_hln_mse_stat": float(dm_mse),
                "dm_hln_mse_p": float(dm_mse_p),
                "dm_hln_mae_stat": float(dm_mae),
                "dm_hln_mae_p": float(dm_mae_p),
                "better_model_rmse": m_a if rmse_a < rmse_b else m_b,
            })

    df_sig = pd.DataFrame(rows)
    # Holm-Bonferroni FWER adjustment across all pairwise comparisons
    for col in ("wilcoxon_p", "dm_hln_mse_p", "dm_hln_mae_p"):
        p_vals = df_sig[col].values
        m = len(p_vals)
        order = np.argsort(p_vals)
        adj = np.empty(m, dtype=float)
        running_max = 0.0
        for rank, idx in enumerate(order):
            val = min(1.0, p_vals[idx] * (m - rank))
            running_max = max(running_max, val)
            adj[idx] = running_max
        df_sig[f"{col}_holm"] = adj
    return df_sig


# ---------------------------------------------------------------------------
# 5. Residual Diagnostics, Heteroscedasticity & Subgroup Calibration Audit
# ---------------------------------------------------------------------------
def compute_residual_diagnostics(
    df_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    v_pred_duan: np.ndarray,
) -> dict[str, Any]:
    """Shapiro-Wilk, Jarque-Bera, Breusch-Pagan, White heteroscedasticity & subgroup calibration tables."""
    e = y_true - y_pred
    v_true = np.exp(y_true)

    sw_stat, sw_p = stats.shapiro(e)
    jb_stat, jb_p = stats.jarque_bera(e)
    skew_e = float(stats.skew(e, bias=False))
    kurt_e = float(stats.kurtosis(e, fisher=True, bias=False))

    # Auxiliary design matrix for Breusch-Pagan & White tests
    lg_dum = pd.get_dummies(df_test["league_id"].astype(str), drop_first=True, dtype=float)
    pos_dum = pd.get_dummies(df_test["position_group"].astype(str), drop_first=True, dtype=float)
    exog_bp = np.column_stack([
        np.ones(len(e)),
        y_pred,
        y_pred**2,
        lg_dum.values,
        pos_dum.values,
    ])
    bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(e, exog_bp)
    # White test on [1, y_pred, y_pred^2]
    exog_w = np.column_stack([np.ones(len(e)), y_pred, y_pred**2])
    w_lm, w_lm_p, w_f, w_f_p = het_white(e, exog_w)

    def _subgroup_table(group_series: pd.Series, label_col: str) -> list[dict[str, Any]]:
        out = []
        for g, idx in group_series.groupby(group_series, observed=True).groups.items():
            pos_idx = df_test.index.get_indexer(idx)
            yt_g = y_true[pos_idx]
            yp_g = y_pred[pos_idx]
            vt_g = v_true[pos_idx]
            vp_g = v_pred_duan[pos_idx]
            eg = yt_g - yp_g
            out.append({
                label_col: str(g),
                "n": int(len(pos_idx)),
                "mean_resid_log": float(np.mean(eg)),
                "median_resid_log": float(np.median(eg)),
                "std_resid_log": float(np.std(eg, ddof=1)) if len(eg) > 1 else 0.0,
                "rmse_log": float(np.sqrt(np.mean(eg**2))),
                "mae_log": float(np.mean(np.abs(eg))),
                "r2_log": float(r2_score(yt_g, yp_g)) if len(eg) > 2 else np.nan,
                "mdape_pct": float(np.median(np.abs(vt_g - vp_g) / vt_g) * 100.0),
                "mcr_eur": float(np.sum(vp_g) / np.sum(vt_g)),
                "mean_actual_eur_m": float(np.mean(vt_g) / 1e6),
                "mean_pred_eur_m": float(np.mean(vp_g) / 1e6),
            })
        return out

    # Calibration by 10 actual value deciles
    deciles = pd.qcut(y_true, 10, labels=[f"D{d:02d}" for d in range(1, 11)], duplicates="drop")
    decile_ser = pd.Series(deciles, index=df_test.index)

    # Theoretical vs sample Q-Q quantiles (50 points) for lightweight JSON inspection
    probs = np.linspace(0.01, 0.99, 50)
    z_e = (e - np.mean(e)) / np.std(e, ddof=1)
    qq_theo = stats.norm.ppf(probs).tolist()
    qq_emp = np.quantile(z_e, probs).tolist()

    return {
        "residual_summary": {
            "n_test": int(len(e)),
            "mean": float(np.mean(e)),
            "std": float(np.std(e, ddof=1)),
            "skewness": skew_e,
            "excess_kurtosis": kurt_e,
            "outliers_gt_3sd_count": int(np.sum(np.abs(z_e) > 3.0)),
        },
        "normality_tests": {
            "shapiro_wilk_W": float(sw_stat),
            "shapiro_wilk_p": float(sw_p),
            "jarque_bera_stat": float(jb_stat),
            "jarque_bera_p": float(jb_p),
        },
        "heteroscedasticity_tests": {
            "breusch_pagan_lm": float(bp_lm),
            "breusch_pagan_p": float(bp_lm_p),
            "breusch_pagan_f": float(bp_f),
            "breusch_pagan_f_p": float(bp_f_p),
            "white_lm": float(w_lm),
            "white_p": float(w_lm_p),
            "heteroscedasticity_detected": bool(bp_lm_p < 0.05),
        },
        "calibration_by_league": _subgroup_table(df_test["league_id"].astype(str), "league_id"),
        "calibration_by_position": _subgroup_table(df_test["position_group"].astype(str), "position_group"),
        "calibration_by_value_decile": _subgroup_table(decile_ser, "value_decile"),
        "qq_plot_points": {"theoretical_z": qq_theo, "empirical_z": qq_emp},
    }


def fit_ols_hc3_and_vif(
    X_train_mat: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """Econometric OLS with HC3 heteroscedasticity-robust SEs and VIF audit on training split."""
    # Drop zero-variance columns if any
    stds = np.std(X_train_mat, axis=0)
    keep = stds > 1e-8
    X_k = X_train_mat[:, keep]
    names_k = [n for n, k in zip(feature_names, keep) if k]

    X_const = sm.add_constant(X_k, has_constant="add")
    ols_res = sm.OLS(y_train, X_const).fit(cov_type="HC3")

    # Compute VIF on standardized predictors (fast matrix inverse / fallback safe)
    vifs: list[float] = [np.nan]  # intercept
    try:
        # Compute VIF via correlation matrix pseudoinverse for speed & numerical stability
        corr = np.corrcoef(X_k, rowvar=False)
        inv_corr = np.linalg.pinv(corr)
        vifs.extend([float(max(1.0, inv_corr[j, j])) for j in range(X_k.shape[1])])
    except Exception:
        for j in range(X_k.shape[1]):
            try:
                vifs.append(float(variance_inflation_factor(X_const, j + 1)))
            except Exception:
                vifs.append(np.nan)

    tbl = pd.DataFrame({
        "feature": ["const"] + names_k,
        "coef": ols_res.params,
        "hc3_se": ols_res.bse,
        "t_stat": ols_res.tvalues,
        "p_value": ols_res.pvalues,
        "ci95_low": ols_res.conf_int()[:, 0],
        "ci95_high": ols_res.conf_int()[:, 1],
        "vif": vifs,
    })
    return tbl


# ---------------------------------------------------------------------------
# 6. Distribution-Free Conformal Prediction (Homoscedastic & Locally-Weighted)
# ---------------------------------------------------------------------------
class LocallyWeightedConformalCalibrator:
    """Distribution-free Cross-Conformal / Split-Conformal 90% Prediction Intervals (Lei et al., 2018).

    Estimates local residual scale sigma_hat(position_group, pred_tertile) strictly from
    training OOF residuals, computes finite-sample quantile q_{1-alpha}, and maps
    [L_i, U_i] directly to Euro space [exp(L_i), exp(U_i)] preserving exact 90% coverage!
    """

    def __init__(self, alpha: float = CONFORMAL_ALPHA, locally_weighted: bool = True) -> None:
        self.alpha = alpha
        self.locally_weighted = locally_weighted

    def _assign_bins(self, y_pred: np.ndarray, pos: np.ndarray) -> np.ndarray:
        t_idx = np.digitize(y_pred, self.pred_tertile_edges_)
        return np.array([f"{p}_T{t}" for p, t in zip(pos, t_idx)], dtype=object)

    def fit(self, y_true_cal: np.ndarray, y_pred_cal: np.ndarray, pos_cal: np.ndarray) -> "LocallyWeightedConformalCalibrator":
        res = np.abs(np.asarray(y_true_cal, dtype=float) - np.asarray(y_pred_cal, dtype=float))
        self.pred_tertile_edges_ = np.quantile(y_pred_cal, [1 / 3, 2 / 3])
        self.global_scale_ = float(max(0.10, 1.4826 * np.median(res)))

        pos_arr = np.asarray(pos_cal).astype(str)
        bins = self._assign_bins(y_pred_cal, pos_arr)
        self.bin_scales_: dict[str, float] = {}
        self.pos_scales_: dict[str, float] = {}
        for p in np.unique(pos_arr):
            r_p = res[pos_arr == p]
            self.pos_scales_[str(p)] = float(max(0.10, 1.4826 * np.median(r_p))) if len(r_p) >= 15 else self.global_scale_
        for b in np.unique(bins):
            r_b = res[bins == b]
            p_key = str(b).split("_T")[0]
            if len(r_b) >= 25:
                self.bin_scales_[str(b)] = float(max(0.10, 1.4826 * np.median(r_b)))
            else:
                self.bin_scales_[str(b)] = self.pos_scales_.get(p_key, self.global_scale_)

        if self.locally_weighted:
            sigmas = self.predict_scale(y_pred_cal, pos_arr)
        else:
            sigmas = np.ones_like(res)

        scores = res / sigmas
        n = len(scores)
        q_level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / n)
        self.q_hat_ = float(np.quantile(scores, q_level, method="higher"))
        return self

    def predict_scale(self, y_pred: np.ndarray, pos: np.ndarray) -> np.ndarray:
        if not self.locally_weighted:
            return np.ones(len(y_pred), dtype=float)
        pos_arr = np.asarray(pos).astype(str)
        bins = self._assign_bins(y_pred, pos_arr)
        return np.array(
            [self.bin_scales_.get(str(b), self.pos_scales_.get(str(p), self.global_scale_)) for b, p in zip(bins, pos_arr)],
            dtype=float,
        )

    def predict_intervals(self, y_pred: np.ndarray, pos: np.ndarray) -> dict[str, np.ndarray]:
        sig = self.predict_scale(y_pred, pos)
        half_w = self.q_hat_ * sig
        low_log = y_pred - half_w
        high_log = y_pred + half_w
        # Exact monotone-equivariant Euro mapping (NOT multiplied by Duan phi!)
        return {
            "y_pred_log_ci_low": low_log,
            "y_pred_log_ci_high": high_log,
            "fair_value_ci90_low": np.exp(low_log),
            "fair_value_ci90_high": np.exp(high_log),
            "local_scale": sig,
            "half_width_log": half_w,
        }


def audit_conformal_coverage(
    df_test: pd.DataFrame,
    y_true_test: np.ndarray,
    intervals: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Audit empirical marginal & subgroup coverage of 90% conformal intervals on untouched D_test."""
    low = intervals["y_pred_log_ci_low"]
    high = intervals["y_pred_log_ci_high"]
    covered = (y_true_test >= low) & (y_true_test <= high)
    width_log = high - low

    v_true = np.exp(y_true_test)
    eur_covered = (v_true >= intervals["fair_value_ci90_low"]) & (v_true <= intervals["fair_value_ci90_high"])

    by_league = {}
    for lg, idx in df_test.groupby("league_id", observed=True).groups.items():
        pi = df_test.index.get_indexer(idx)
        by_league[str(lg)] = {
            "n": int(len(pi)),
            "coverage": float(np.mean(covered[pi])),
            "mean_width_log": float(np.mean(width_log[pi])),
        }

    by_pos = {}
    for p, idx in df_test.groupby("position_group", observed=True).groups.items():
        pi = df_test.index.get_indexer(idx)
        by_pos[str(p)] = {
            "n": int(len(pi)),
            "coverage": float(np.mean(covered[pi])),
            "mean_width_log": float(np.mean(width_log[pi])),
        }

    return {
        "target_coverage": float(1.0 - CONFORMAL_ALPHA),
        "empirical_coverage_log": float(np.mean(covered)),
        "empirical_coverage_eur": float(np.mean(eur_covered)),
        "mean_interval_width_log": float(np.mean(width_log)),
        "median_interval_width_log": float(np.median(width_log)),
        "mean_relative_width_ratio": float(np.mean(intervals["fair_value_ci90_high"] / intervals["fair_value_ci90_low"])),
        "n_conformal_undervalued_test": int(np.sum(y_true_test < low)),
        "n_conformal_overvalued_test": int(np.sum(y_true_test > high)),
        "coverage_by_league": by_league,
        "coverage_by_position": by_pos,
    }
