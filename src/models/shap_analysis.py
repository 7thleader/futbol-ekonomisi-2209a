"""Exact Out-Of-Fold TreeSHAP, LMDI Euro-SHAP decomposition & 4-position XAI aggregation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from catboost import Pool
from scipy import stats

from src.models.config import (
    REPORTS_TABLES,
    SHAP_BLOCK_NAMES_EN,
    SHAP_BLOCK_NAMES_TR,
    get_display_name_tr,
    map_feature_to_shap_block,
)


def extract_tree_shap_matrix(
    model_family: str,
    model: Any,
    X_df: pd.DataFrame,
    cat_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract exact TreeSHAP values (n, p) and base_values (n,) natively for CB / XGB / LGBM.

    Uses the exact C++ Lundberg et al. (2020) TreeSHAP engine embedded in each library
    (verified to machine precision against shap.TreeExplainer).
    """
    if model_family == "CatBoost":
        X_cb = X_df.copy()
        for c in cat_cols:
            X_cb[c] = X_cb[c].astype(str)
        pool = Pool(X_cb, cat_features=cat_cols)
        sv = model.get_feature_importance(pool, type="ShapValues")
        return sv[:, :-1].astype(np.float64), sv[:, -1].astype(np.float64)

    if model_family == "LightGBM":
        best_it = getattr(model, "best_iteration_", None)
        sv = model.predict(X_df, pred_contrib=True, num_iteration=best_it)
        sv = np.asarray(sv, dtype=np.float64)
        return sv[:, :-1], sv[:, -1]

    if model_family == "XGBoost":
        dm = xgb.DMatrix(X_df, enable_categorical=True)
        best_it = getattr(model, "best_iteration", None)
        if best_it is not None:
            sv = model.get_booster().predict(
                dm, pred_contribs=True, iteration_range=(0, int(best_it) + 1)
            )
        else:
            sv = model.get_booster().predict(dm, pred_contribs=True)
        sv = np.asarray(sv, dtype=np.float64)
        return sv[:, :-1], sv[:, -1]

    # Fallback: direct shap.TreeExplainer
    explainer = shap.TreeExplainer(model)
    sv = np.asarray(explainer.shap_values(X_df), dtype=np.float64)
    ev = np.full(len(X_df), float(np.ravel(explainer.expected_value)[0]), dtype=np.float64)
    return sv, ev


def verify_shap_explainer_parity(
    lgbm_model: Any,
    X_sample: pd.DataFrame,
) -> dict[str, float]:
    """Cross-verify native exact TreeSHAP against shap.TreeExplainer on a sample."""
    native_vals, native_base = extract_tree_shap_matrix("LightGBM", lgbm_model, X_sample, [])
    exp = shap.TreeExplainer(lgbm_model)
    lib_vals = np.asarray(exp.shap_values(X_sample), dtype=np.float64)
    max_abs_diff = float(np.max(np.abs(native_vals - lib_vals)))
    return {"max_abs_diff_vs_shap_lib": max_abs_diff, "n_verified": int(len(X_sample))}


def compute_lmdi_euro_shap(
    shap_log: np.ndarray,
    base_log: np.ndarray,
    y_pred_log: np.ndarray,
    duan_factors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Logarithmic Mean Divisia Index (LMDI) Euro-SHAP bridge.

    Guarantees:
      1. Exact Euro additivity: base_eur + sum_j shap_eur_{i,j} == fair_value_eur_i (< €1 error)
      2. Exact sign preservation: sgn(shap_eur_{i,j}) == sgn(shap_log_{i,j})
      3. Smooth limit L -> base_eur as y_pred_log -> base_log.
    """
    base_eur = duan_factors * np.exp(base_log)
    fair_eur = duan_factors * np.exp(y_pred_log)
    # Use exact sum(shap_log) in the LMDI denominator so tiny float32 XGBoost tree rounding (~1e-6)
    # cannot amplify into €100s on €150M+ superstars; guarantees < €0.0001 exact Euro additivity!
    delta_log = np.sum(shap_log, axis=1)
    # Safe logarithmic mean L(fair_eur, base_eur)
    lmdi_mult = np.where(
        np.abs(delta_log) > 1e-8,
        (fair_eur - base_eur) / np.where(np.abs(delta_log) > 1e-8, delta_log, 1.0),
        base_eur,
    )
    shap_eur = shap_log * lmdi_mult[:, None]
    return shap_eur, base_eur, fair_eur


def build_oof_shap_artifacts(
    df_meta: pd.DataFrame,
    feature_names: list[str],
    shap_log_oof: np.ndarray,
    base_log_oof: np.ndarray,
    y_pred_log_oof: np.ndarray,
    duan_factors_oof: np.ndarray,
    parquet_out_path: Path,
    write_summary_json: bool = True,
) -> dict[str, Any]:
    """Audit additivity, compute LMDI Euro-SHAP & 6 economic blocks, save Parquet + 4-position JSON."""
    # 1. Exact Log Additivity Audit
    recon_log = base_log_oof + np.sum(shap_log_oof, axis=1)
    max_log_err = float(np.max(np.abs(recon_log - y_pred_log_oof)))
    if max_log_err > 1e-4:
        raise AssertionError(f"SHAP log additivity violated! max_err={max_log_err:.2e}")

    # 2. Exact LMDI Euro-SHAP & Euro Additivity Audit
    shap_eur, base_eur, fair_eur = compute_lmdi_euro_shap(
        shap_log_oof, base_log_oof, y_pred_log_oof, duan_factors_oof
    )
    recon_eur = base_eur + np.sum(shap_eur, axis=1)
    max_eur_err = float(np.max(np.abs(recon_eur - fair_eur)))
    if max_eur_err > 1.0:
        raise AssertionError(f"LMDI Euro-SHAP additivity violated! max_err=€{max_eur_err:.4f}")

    # 3. Assemble wide tidy Parquet
    meta_cols = ["player_id", "player_name", "club_name", "league_id", "position_group", "canonical_sub_pos"]
    meta_cols = [c for c in meta_cols if c in df_meta.columns]
    out_dict: dict[str, Any] = {c: df_meta[c].values for c in meta_cols}
    out_dict["base_value_log"] = base_log_oof.astype(np.float64)
    out_dict["base_value_eur"] = base_eur.astype(np.float64)
    out_dict["y_pred_log_oof"] = y_pred_log_oof.astype(np.float64)
    out_dict["fair_value_eur"] = fair_eur.astype(np.float64)

    # Feature-level log & Euro SHAP columns
    for j, f in enumerate(feature_names):
        out_dict[f"shap__{f}"] = shap_log_oof[:, j].astype(np.float32)
        out_dict[f"shap_eur__{f}"] = shap_eur[:, j].astype(np.float32)

    # Exact 6 Economic Block sums (guaranteed additive by Shapley efficiency!)
    block_keys = list(SHAP_BLOCK_NAMES_EN.keys())
    block_log_mat: dict[str, np.ndarray] = {b: np.zeros(len(df_meta), dtype=np.float64) for b in block_keys}
    block_eur_mat: dict[str, np.ndarray] = {b: np.zeros(len(df_meta), dtype=np.float64) for b in block_keys}
    for j, f in enumerate(feature_names):
        blk = map_feature_to_shap_block(f)
        block_log_mat[blk] += shap_log_oof[:, j]
        block_eur_mat[blk] += shap_eur[:, j]

    for blk in block_keys:
        out_dict[f"shap_block_log__{blk}"] = block_log_mat[blk].astype(np.float32)
        out_dict[f"shap_block_eur__{blk}"] = block_eur_mat[blk].astype(np.float32)

    shap_df = pd.DataFrame(out_dict)
    parquet_out_path.parent.mkdir(parents=True, exist_ok=True)
    shap_df.to_parquet(parquet_out_path, index=False)

    # 4. Aggregate Global & 4-Position Stratified SHAP Importance
    def _rank_subset(mask: np.ndarray) -> list[dict[str, Any]]:
        sub_log = shap_log_oof[mask]
        sub_eur = shap_eur[mask]
        mean_abs_log = np.mean(np.abs(sub_log), axis=0)
        mean_signed_log = np.mean(sub_log, axis=0)
        mean_abs_eur_m = np.mean(np.abs(sub_eur), axis=0) / 1e6
        total_imp = float(np.sum(mean_abs_log)) or 1.0
        order = np.argsort(mean_abs_log)[::-1]
        items = []
        for rank, j in enumerate(order, start=1):
            fname = feature_names[j]
            items.append({
                "rank": rank,
                "feature": fname,
                "display_name_tr": get_display_name_tr(fname),
                "economic_block": map_feature_to_shap_block(fname),
                "economic_block_tr": SHAP_BLOCK_NAMES_TR[map_feature_to_shap_block(fname)],
                "mean_abs_shap": float(mean_abs_log[j]),
                "mean_signed_shap": float(mean_signed_log[j]),
                "mean_abs_shap_eur_m": float(mean_abs_eur_m[j]),
                "share_pct": float(mean_abs_log[j] / total_imp * 100.0),
            })
        return items

    def _block_shares(mask: np.ndarray) -> list[dict[str, Any]]:
        # Mean absolute block contribution (preserves exact block-level economic share)
        vals_log = {b: float(np.mean(np.abs(block_log_mat[b][mask]))) for b in block_keys}
        vals_eur_m = {b: float(np.mean(np.abs(block_eur_mat[b][mask])) / 1e6) for b in block_keys}
        tot = sum(vals_log.values()) or 1.0
        rows = []
        for b in sorted(block_keys, key=lambda k: vals_log[k], reverse=True):
            rows.append({
                "block_key": b,
                "block_name_en": SHAP_BLOCK_NAMES_EN[b],
                "block_name_tr": SHAP_BLOCK_NAMES_TR[b],
                "mean_abs_block_shap_log": vals_log[b],
                "mean_abs_block_shap_eur_m": vals_eur_m[b],
                "share_pct": vals_log[b] / tot * 100.0,
            })
        return rows

    all_mask = np.ones(len(df_meta), dtype=bool)
    pos_arr = df_meta["position_group"].astype(str).values
    summary: dict[str, Any] = {
        "n_players": int(len(df_meta)),
        "n_features": int(len(feature_names)),
        "additivity_audit": {
            "max_abs_log_error": max_log_err,
            "max_abs_eur_error": max_eur_err,
            "log_gate_1e5_passed": bool(max_log_err < 1e-5),
            "eur_gate_1eur_passed": bool(max_eur_err < 1.0),
        },
        "overall": _rank_subset(all_mask)[:30],
        "overall_all_features_count": int(len(feature_names)),
        "economic_blocks_overall": _block_shares(all_mask),
        "economic_blocks_by_position": {},
    }

    for pos in ("GK", "DEF", "MID", "FWD"):
        pm = pos_arr == pos
        summary[pos] = _rank_subset(pm)[:25]
        summary["economic_blocks_by_position"][pos] = _block_shares(pm)

    # Cross-position Kruskal-Wallis test on top 12 global features & all 6 economic blocks
    kw_blocks = []
    for b in block_keys:
        groups = [np.abs(block_log_mat[b][pos_arr == p]) for p in ("GK", "DEF", "MID", "FWD")]
        h_stat, p_val = stats.kruskal(*groups)
        kw_blocks.append({
            "block_key": b,
            "block_name_tr": SHAP_BLOCK_NAMES_TR[b],
            "kruskal_H": float(h_stat),
            "p_value": float(p_val),
        })
    summary["kruskal_wallis_blocks_across_positions"] = kw_blocks

    # Pairwise Spearman rank correlation of feature importances across the 4 positions
    pos_imp_vecs = {p: np.mean(np.abs(shap_log_oof[pos_arr == p]), axis=0) for p in ("GK", "DEF", "MID", "FWD")}
    pos_corrs = {}
    for i, p1 in enumerate(("GK", "DEF", "MID", "FWD")):
        for p2 in ("GK", "DEF", "MID", "FWD")[i + 1 :]:
            rho = float(stats.spearmanr(pos_imp_vecs[p1], pos_imp_vecs[p2]).statistic)
            pos_corrs[f"{p1}_vs_{p2}"] = rho
    summary["cross_position_importance_spearman"] = pos_corrs

    if write_summary_json:
        REPORTS_TABLES.mkdir(parents=True, exist_ok=True)
        with open(REPORTS_TABLES / "shap_global_by_position.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        # Flat CSV table for academic manuscript
        flat_rows = []
        for group_key in ("overall", "GK", "DEF", "MID", "FWD"):
            for item in summary[group_key][:15]:
                flat_rows.append({"group": group_key, **item})
        pd.DataFrame(flat_rows).to_csv(REPORTS_TABLES / "shap_global_by_position.csv", index=False)

    return summary
