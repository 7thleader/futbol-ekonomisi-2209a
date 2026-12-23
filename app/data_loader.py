"""Cached zero-hardcoding artifact loaders and feature/SHAP extractors for the Streamlit DSS."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.models.config import (
    CASE_STUDIES_PATH,
    DATA_PROCESSED,
    DATASET_SUMMARY_PATH,
    REPORTS_TABLES,
    SCORED_500_PATH,
    SCORED_900_PATH,
    SHAP_500_PATH,
    SHAP_900_PATH,
    SHAP_BLOCK_NAMES_TR,
    get_display_name_tr,
)
from src.optimization.engine import SquadOptimizer

LEAGUE_LABELS_TR: dict[str, str] = {
    "GB1": "Premier League (ENG)",
    "ES1": "La Liga (ESP)",
    "IT1": "Serie A (ITA)",
    "L1": "Bundesliga (GER)",
    "FR1": "Ligue 1 (FRA)",
    "TR1": "Trendyol Süper Lig (TUR)",
}

POS_LABELS_TR: dict[str, str] = {
    "GK": "Kaleci (GK)",
    "DEF": "Defans (DEF)",
    "MID": "Orta Saha (MID)",
    "FWD": "Forvet (FWD)",
}


def _file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else -1.0


@st.cache_data(show_spinner=False)
def _read_parquet_cached(path_str: str, _mtime: float) -> pd.DataFrame | None:
    p = Path(path_str)
    if not p.exists():
        return None
    return pd.read_parquet(p)


@st.cache_data(show_spinner=False)
def _read_json_cached(path_str: str, _mtime: float) -> dict[str, Any] | None:
    p = Path(path_str)
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(show_spinner=False)
def _read_csv_cached(path_str: str, _mtime: float) -> pd.DataFrame | None:
    p = Path(path_str)
    if not p.exists():
        return None
    return pd.read_csv(p)


def load_scored_players(cohort: str = "900min") -> pd.DataFrame | None:
    """Load Stage 2 strictly-OOF scored players parquet (`900min` primary or `500min` sensitivity)."""
    path = SCORED_900_PATH if cohort == "900min" else SCORED_500_PATH
    return _read_parquet_cached(str(path), _file_mtime(path))


def load_shap_matrix(cohort: str = "900min") -> pd.DataFrame | None:
    """Load per-player wide TreeSHAP + LMDI Euro-SHAP matrix."""
    path = SHAP_900_PATH if cohort == "900min" else SHAP_500_PATH
    return _read_parquet_cached(str(path), _file_mtime(path))


@st.cache_resource(show_spinner=False)
def get_cached_optimizer(cohort: str = "900min", _mtime: float = 0.0) -> SquadOptimizer | None:
    df = load_scored_players(cohort)
    if df is None or df.empty:
        return None
    return SquadOptimizer(df)


def load_optimizer(cohort: str = "900min") -> SquadOptimizer | None:
    path = SCORED_900_PATH if cohort == "900min" else SCORED_500_PATH
    return get_cached_optimizer(cohort, _file_mtime(path))


def load_case_studies_longitudinal() -> pd.DataFrame | None:
    return _read_parquet_cached(str(CASE_STUDIES_PATH), _file_mtime(CASE_STUDIES_PATH))


def load_report_json(filename: str) -> dict[str, Any] | None:
    path = REPORTS_TABLES / filename
    return _read_json_cached(str(path), _file_mtime(path))


def load_report_csv(filename: str) -> pd.DataFrame | None:
    path = REPORTS_TABLES / filename
    return _read_csv_cached(str(path), _file_mtime(path))


def load_processed_json(filename: str) -> dict[str, Any] | None:
    path = DATA_PROCESSED / filename
    return _read_json_cached(str(path), _file_mtime(path))


def load_dataset_summary() -> dict[str, Any] | None:
    return _read_json_cached(str(DATASET_SUMMARY_PATH), _file_mtime(DATASET_SUMMARY_PATH))


def extract_player_local_shap(
    shap_df: pd.DataFrame | None,
    player_id: int,
    top_n: int = 10,
) -> dict[str, Any] | None:
    """Extract top-N LMDI Euro-SHAP & log-SHAP feature contributions + 6 economic blocks for a player."""
    if shap_df is None or shap_df.empty:
        return None
    sub = shap_df[shap_df["player_id"] == int(player_id)]
    if sub.empty:
        return None
    row = sub.iloc[0]

    eur_cols = [c for c in shap_df.columns if c.startswith("shap_eur__")]
    blk_eur_cols = [c for c in shap_df.columns if c.startswith("shap_block_eur__")]

    items: list[dict[str, Any]] = []
    for ec in eur_cols:
        feat = ec[len("shap_eur__") :]
        lc = f"shap__{feat}"
        eur_val = float(row[ec]) if pd.notna(row[ec]) else 0.0
        log_val = float(row[lc]) if (lc in row.index and pd.notna(row[lc])) else 0.0
        items.append(
            {
                "feature": feat,
                "label_tr": get_display_name_tr(feat),
                "shap_eur": eur_val,
                "shap_eur_m": eur_val / 1_000_000.0,
                "shap_log": log_val,
                "abs_eur": abs(eur_val),
            }
        )

    items.sort(key=lambda x: x["abs_eur"], reverse=True)
    top_items = items[:top_n]
    other_eur = sum(x["shap_eur"] for x in items[top_n:])

    blocks = [
        {
            "block_key": bc[len("shap_block_eur__") :],
            "block_label_tr": SHAP_BLOCK_NAMES_TR.get(
                bc[len("shap_block_eur__") :], bc[len("shap_block_eur__") :]
            ),
            "shap_eur": float(row[bc]),
            "shap_eur_m": float(row[bc]) / 1_000_000.0,
        }
        for bc in blk_eur_cols
    ]
    blocks.sort(key=lambda b: abs(b["shap_eur"]), reverse=True)

    return {
        "player_id": int(player_id),
        "base_value_log": float(row["base_value_log"]),
        "base_value_eur": float(row["base_value_eur"]),
        "y_pred_log_oof": float(row["y_pred_log_oof"]),
        "fair_value_eur": float(row["fair_value_eur"]),
        "top_features": top_items,
        "other_features_eur": other_eur,
        "blocks": blocks,
    }


def compute_player_radar_profile(
    scored_df: pd.DataFrame,
    player_row: pd.Series,
) -> dict[str, Any]:
    """Compute position-aware 6-axis [0, 100] radar profile vs position median (GK vs Outfield)."""
    pos = str(player_row["position_group"])
    pos_pool = scored_df[scored_df["position_group"] == pos]

    def _safe_val(row: pd.Series, col: str, fallback: float) -> float:
        if col in row.index and pd.notna(row[col]):
            return float(np.clip(row[col], 0.0, 100.0))
        return fallback

    def _safe_med(col: str, fallback: float) -> float:
        if col in pos_pool.columns and pos_pool[col].notna().any():
            return float(np.clip(pos_pool[col].median(), 0.0, 100.0))
        return fallback

    if pos == "GK":
        # Dedicated 6-axis Goalkeeper Radar
        axes = [
            ("Refleksler", "gk_reflexes", 68.0),
            ("Uçuş / Atlama", "gk_diving", 68.0),
            ("Pozisyon Alma", "gk_positioning", 68.0),
            ("Top Kontrolü", "gk_handling", 66.0),
            ("Degaj / Oyun Kurma", "gk_kicking", 65.0),
            ("Saha İçi Perf.", "perf_score_0_100", 60.0),
        ]
    else:
        # 6-axis Outfield Technical + Physical Profile (EA FC 25 face attributes)
        axes = [
            ("Hız (PAC)", "pac", 68.0),
            ("Şut (SHO)", "sho", 58.0),
            ("Pas (PAS)", "pas", 66.0),
            ("Dribling (DRI)", "dri", 68.0),
            ("Savunma (DEF)", "def_rating", 58.0),
            ("Fizik (PHY)", "phy", 68.0),
        ]

    labels: list[str] = []
    player_vals: list[float] = []
    pos_med_vals: list[float] = []

    for lbl, col, fb in axes:
        labels.append(lbl)
        med = _safe_med(col, fb)
        pos_med_vals.append(round(med, 1))
        player_vals.append(round(_safe_val(player_row, col, med), 1))

    return {
        "position_group": pos,
        "labels": labels,
        "player_values": player_vals,
        "position_median_values": pos_med_vals,
        "has_fc25": bool(player_row.get("has_fc25", 1) == 1),
    }
