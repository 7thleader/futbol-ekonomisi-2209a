"""Cached artifact loaders, feature/SHAP extractors, and centralized Turkish humanization layer."""

from __future__ import annotations

import html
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

_UI_REV = "2026-12-27-human2"

LEAGUE_LABELS_TR: dict[str, str] = {
    "GB1": "Premier Lig (İngiltere)",
    "ES1": "La Liga (İspanya)",
    "IT1": "Serie A (İtalya)",
    "L1": "Bundesliga (Almanya)",
    "FR1": "Ligue 1 (Fransa)",
    "TR1": "Trendyol Süper Lig (Türkiye)",
}

LEAGUE_SHORT_TR: dict[str, str] = {
    "GB1": "Premier Lig",
    "ES1": "La Liga",
    "IT1": "Serie A",
    "L1": "Bundesliga",
    "FR1": "Ligue 1",
    "TR1": "Süper Lig",
}

POS_LABELS_TR: dict[str, str] = {
    "GK": "Kaleci",
    "DEF": "Savunma",
    "MID": "Orta Saha",
    "FWD": "Forvet",
}

SUB_POSITION_TR: dict[str, str] = {
    # Transfermarkt English sub-position labels
    "Goalkeeper": "Kaleci",
    "Centre-Back": "Stoper",
    "Left-Back": "Sol Bek",
    "Right-Back": "Sağ Bek",
    "Defensive Midfield": "Ön Libero",
    "Central Midfield": "Merkez Orta Saha",
    "Attacking Midfield": "On Numara",
    "Left Midfield": "Sol Orta Saha",
    "Right Midfield": "Sağ Orta Saha",
    "Left Winger": "Sol Kanat",
    "Right Winger": "Sağ Kanat",
    "Centre-Forward": "Santrfor",
    "Second Striker": "İkinci Forvet",
    # Canonical tactical slot / short codes
    "GK": "Kaleci",
    "CB": "Stoper",
    "LCB": "Sol Stoper",
    "CCB": "Merkez Stoper",
    "RCB": "Sağ Stoper",
    "LB": "Sol Bek",
    "RB": "Sağ Bek",
    "LWB": "Sol Kanat Bek",
    "RWB": "Sağ Kanat Bek",
    "DM": "Ön Libero",
    "LDM": "Sol Ön Libero",
    "RDM": "Sağ Ön Libero",
    "CM": "Merkez Orta Saha",
    "LCM": "Sol İç Orta Saha",
    "RCM": "Sağ İç Orta Saha",
    "AM": "On Numara",
    "LM": "Sol Orta Saha",
    "RM": "Sağ Orta Saha",
    "LW": "Sol Kanat",
    "RW": "Sağ Kanat",
    "ST": "Santrfor",
    "LST": "Sol Santrfor",
    "RST": "Sağ Santrfor",
    "DEF": "Savunma",
    "MID": "Orta Saha",
    "FWD": "Forvet",
}

CLUB_DISPLAY_TR: dict[str, str] = {
    "Fenerbahce": "Fenerbahçe",
    "Fenerbahçe SK": "Fenerbahçe",
    "Fenerbahçe A.Ş.": "Fenerbahçe",
    "Galatasaray SK": "Galatasaray",
    "Galatasaray A.Ş.": "Galatasaray",
    "Beşiktaş JK": "Beşiktaş",
    "Beşiktaş Jimnastik Kulübü": "Beşiktaş",
    "Besiktas": "Beşiktaş",
    "Basaksehir FK": "Başakşehir",
    "İstanbul Başakşehir FK": "Başakşehir",
    "Caykur Rizespor": "Çaykur Rizespor",
    "Kasimpasa": "Kasımpaşa",
    "Eyupspor": "Eyüpspor",
    "Goztepe": "Göztepe",
    "Associazione Sportiva Roma": "AS Roma",
    "Bologna Football Club 1909": "Bologna",
    "Bologna FC 1909": "Bologna",
}

CLUB_SHORT_TR: dict[str, str] = {
    **CLUB_DISPLAY_TR,
    "Nottingham Forest": "Nott. Forest",
    "Adana Demirspor": "Adana Demir",
    "Çaykur Rizespor": "Ç. Rizespor",
    "Caykur Rizespor": "Ç. Rizespor",
    "Stade Brestois 29": "Stade Brest",
    "Borussia Dortmund": "B. Dortmund",
    "Olympique Lyon": "O. Lyon",
    "Olympique Marseille": "O. Marseille",
    "Athletic Bilbao": "Ath. Bilbao",
    "Southampton FC": "Southampton",
    "Deportivo Alavés": "Alavés",
    "Hellas Verona": "Verona",
    "FC Toulouse": "Toulouse",
    "Celta de Vigo": "Celta Vigo",
    "CD Leganés": "Leganés",
    "CA Osasuna": "Osasuna",
    "Getafe CF": "Getafe",
    "Girona FC": "Girona",
    "Manchester City": "Man. City",
    "Manchester United": "Man. United",
    "Tottenham Hotspur": "Tottenham",
    "Newcastle United": "Newcastle",
    "Wolverhampton Wanderers": "Wolves",
    "Brighton & Hove Albion": "Brighton",
    "Real Sociedad": "R. Sociedad",
    "Atlético de Madrid": "Atl. Madrid",
    "Eintracht Frankfurt": "E. Frankfurt",
    "Borussia Mönchengladbach": "M'gladbach",
    "Bayer 04 Leverkusen": "Leverkusen",
    "Paris Saint-Germain": "PSG",
}

# Complete Turkish humanization for all 38 missing SHAP features + jargon-free overrides
EXTRA_FEATURE_DISPLAY_TR: dict[str, str] = {
    "club_loo_avg_ovr": "Takım Arkadaşlarının Ort. Kalitesi",
    "ovr": "Genel Yetenek Puanı (FC 25)",
    "age_from_pos_peak": "Mevki Zirve Yaşına Mesafe",
    "age_from_pos_peak_sq": "Zirve Yaş Eğrisi (Karesel)",
    "uefa_5yr_normalized": "UEFA 5 Yıllık Lig Katsayısı",
    "stat_translation_mult": "Lig Zorluk Çarpanı",
    "is_big5": "Avrupa 5 Büyük Ligde Oynama",
    "log_minutes_played": "Sezon Süresi (Log Ölçek)",
    "xg_per90": "Gol Beklentisi (xG) / 90 dk",
    "npxg_per90": "Penaltısız xG / 90 dk",
    "xa_per90": "Asist Beklentisi (xA) / 90 dk",
    "xg_xa_per90": "Gol+Asist Beklentisi / 90 dk",
    "prgp_per90": "İleriye Yönelik Pas / 90 dk",
    "prgc_per90": "Topla İleri Taşıma / 90 dk",
    "prgr_per90": "İleri Bölgede Pas Alımı / 90 dk",
    "sca_per90": "Şut Hazırlama / 90 dk",
    "gca_per90": "Gol Hazırlama / 90 dk",
    "gk_psxg_minus_ga_per90": "Beklenenden Fazla Kurtarış / 90 dk",
    "gk_save_pct": "Kurtarış Yüzdesi",
    "gk_cs_pct": "Gol Yememe Yüzdesi",
    "clean_sheet_rate": "Gol Yememe Oranı",
    "matches_played": "Oynadığı Maç Sayısı",
    "starts_proxy_count": "İlk 11 Başlangıç Sayısı",
    "yellow_cards": "Sarı Kart Sayısı",
    "red_cards": "Kırmızı Kart Sayısı",
    "win_rate_played": "Oynadığı Maçlarda Galibiyet %",
    "avg_min_per_app": "Maç Başına Ortalama Süre",
    "yellow_cards_per90": "Sarı Kart / 90 dk",
    "red_cards_per90": "Kırmızı Kart / 90 dk",
    "team_goals_for_per90": "Sahadayken Takımın Attığı Gol / 90 dk",
    "on_pitch_goal_diff_per90": "Sahadayken Takım Gol Farkı / 90 dk",
    "club_season_matches": "Kulübün Sezon Maç Sayısı",
    "club_uel_uecl_matches": "Kulübün Avrupa Ligi / Konferans Maçları",
    "uel_uecl_minutes": "Avrupa Ligi / Konferans Dakikası",
    "euro_cup_goals_assists": "Avrupa Kupaları Gol + Asist",
    "european_goal_contrib_per90": "Avrupa Kupaları Gol+Asist / 90 dk",
    "prev_season_goal_contrib_per90": "Önceki Sezon Gol+Asist / 90 dk",
    "is_top10_fifa_nation": "İlk 10 FIFA Ülkesi Milli Oyuncusu",
    "alt_positions_count": "Alternatif Mevki Esnekliği",
    "playstyle_count": "Özel Oyun Tarzı Sayısı (FC 25)",
    "weight_kg": "Kilo (kg)",
    "shot_power": "Şut Gücü (FC 25)",
    "long_shots": "Uzaktan Şut (FC 25)",
    "volleys": "Vole Yeteneği (FC 25)",
    "penalties": "Penaltı Yeteneği (FC 25)",
    "crossing": "Orta Açma (FC 25)",
    "free_kick_accuracy": "Serbest Vuruş İsabeti (FC 25)",
    "curve": "Falso (FC 25)",
    "agility": "Çeviklik (FC 25)",
    "balance": "Denge (FC 25)",
    "heading_accuracy": "Kafa Vuruşu İsabeti (FC 25)",
    "sliding_tackle": "Kayarak Müdahale (FC 25)",
    "jumping": "Sıçrama (FC 25)",
    "aggression": "Mücadele Gücü (FC 25)",
    "ppa_per90": "Ceza Sahasına Pas / 90 dk",
    "sot_pct": "İsabetli Şut Oranı (%)",
    "sub_position": "Doğal Alt Mevki",
    "foot": "Tercih Edilen Ayak",
    "confederation": "Kıta Konfederasyonu",
}

MODEL_NAMES_TR: dict[str, str] = {
    "Stacking_SLSQP_Convex": "Birleşik Model (Önerilen)",
    "Stacking_NNLS_Ridge": "Birleşik Model (Ridge)",
    "CatBoost": "CatBoost (Ağaç Topluluğu)",
    "XGBoost": "XGBoost (Ağaç Topluluğu)",
    "LightGBM": "LightGBM (Ağaç Topluluğu)",
    "ElasticNet": "ElasticNet Regresyon",
    "Ridge": "Ridge Regresyon",
    "Lasso": "Lasso Regresyon",
    "OLS": "Klasik Doğrusal (OLS)",
}

SCENARIO_LABELS_TR: dict[str, str] = {
    "01_Anadolu_XI_15M_4231_TFF12p2": "Anadolu Kulübü İlk 11 (€15M · 4-2-3-1 · TFF 12+2)",
    "02_UstOrta_XI_35M_4231_TFF12p2": "Üst-Orta Süper Lig İlk 11 (€35M · 4-2-3-1 · TFF 12+2)",
    "03_UcBuyukler_XI_80M_4231_TFF12p2": "Üç Büyükler İlk 11 (€80M · 4-2-3-1 · TFF 12+2)",
    "04_Big5_Moneyball_XI_120M_433_Open": "Big-5 Moneyball İlk 11 (€120M · 4-3-3 · Serbest)",
    "05_Gelisim_U24_XI_25M_343_TFF12p2": "Gelişim U24 İlk 11 (€25M · 3-4-3 · TFF 12+2)",
    "06_352_Comp_Vonly_90M_Open": "Sadece Bonservis İlk 11 (€90M · 3-5-2 · Serbest)",
    "07_442_ModeA_PureAnomaly_60M_TFF8p3": "Yalnızca Fırsat Odaklı (€60M · 4-4-2 · TFF 8+3)",
    "08_433_ModeB0_xGxA_Ablation_80M": "Sadece Gol+Asist Beklentisi Kıyas (€80M · 4-3-3)",
    "09_UcBuyukler_25Man_145M_TFF12p2": "Üç Büyükler 25 Kişilik Kadro (€145M · TFF 12+2)",
    "10_Big5_25Man_200M_Open": "Big-5 25 Kişilik Kadro (€200M · Serbest)",
    "11_TransferPack3_15M_Omurga": "3 Oyunculuk Omurga Transfer Paketi (€15M)",
    "12_TransferPack5_30M_ModeA_Anomaly": "5 Oyunculuk Fırsat Transfer Paketi (€30M)",
}


def humanize_league_name(league_id: str, short: bool = True) -> str:
    code = str(league_id or "").strip()
    if short:
        return LEAGUE_SHORT_TR.get(code, code)
    return LEAGUE_LABELS_TR.get(code, code)


def humanize_club_name(club_name: str, short: bool = False, max_len: int = 12) -> str:
    raw = str(club_name or "").strip()
    if short:
        if raw in CLUB_SHORT_TR:
            return CLUB_SHORT_TR[raw]
        clean = CLUB_DISPLAY_TR.get(raw, raw)
        if len(clean) <= max_len:
            return clean
        return clean[: max_len - 1].rstrip() + "."
    return CLUB_DISPLAY_TR.get(raw, raw)


def humanize_sub_position_tr(pos: str) -> str:
    raw = str(pos or "").strip()
    return SUB_POSITION_TR.get(raw, raw)


def humanize_feature_name_tr(feat: str) -> str:
    raw = str(feat or "").strip()
    if raw in EXTRA_FEATURE_DISPLAY_TR:
        return EXTRA_FEATURE_DISPLAY_TR[raw]
    return get_display_name_tr(raw)


def humanize_model_name_tr(model_key: str) -> str:
    raw = str(model_key or "").strip()
    return MODEL_NAMES_TR.get(raw, raw.replace("_", " "))


def humanize_anomaly_class_tr(cls: str, delta_v_eur: float = 0.0) -> str:
    norm = str(cls or "").strip()
    if norm == "Undervalued" or (not norm and delta_v_eur > 0):
        return "Değer Fırsatı"
    if norm == "Overvalued" or (not norm and delta_v_eur < 0):
        return "Şişkin Değerli"
    return "Adil Değerinde"


def humanize_cohort_tr(cohort_str: str) -> str:
    c = str(cohort_str or "").strip()
    if "900" in c:
        return "Ana Havuz (≥900 dk · 2024–25)"
    if "500" in c:
        return "Geniş Havuz (≥500 dk · 2024–25)"
    if "2023" in c:
        return "Tarihsel Kesit (2023–24)"
    return c


def humanize_greedy_status_tr(status: str) -> str:
    s = str(status or "").strip().upper()
    mapping = {
        "PARTIAL_OR_VIOLATED": "eksik kadro veya kısıt ihlali",
        "FEASIBLE": "geçerli kadro",
        "OPTIMAL": "tam uyumlu",
        "OPTIMAL_WITH_SLACK": "esnek B planı",
        "INFEASIBLE": "çözüm bulunamadı",
    }
    return mapping.get(s, status)


def humanize_scenario_label_tr(code: str) -> str:
    return SCENARIO_LABELS_TR.get(str(code).strip(), str(code).replace("_", " "))


def humanize_imputation_regime_tr(regime: str) -> str:
    r = str(regime or "").strip()
    mapping = {
        "BlockMAR_FC25_10pct": "EA FC 25 Blok Eksikliği (%10)",
        "MCAR_10pct": "Rastgele Eksik Veri (%10)",
    }
    return mapping.get(r, r.replace("_", " "))


def humanize_imputation_method_tr(method: str) -> str:
    m = str(method or "").strip()
    mapping = {
        "IterativeImputer_BayesianRidge": "Yinelemeli Regresyon (Bayesian Ridge)",
        "IterativeImputer_ExtraTrees": "Yinelemeli Ağaçlar (ExtraTrees)",
        "KNNImputer_k11": "En Yakın Komşu (KNN · k=11)",
        "KNNImputer_k7": "En Yakın Komşu (KNN · k=7)",
        "KNNImputer_k5": "En Yakın Komşu (KNN · k=5)",
        "KNNImputer_k3": "En Yakın Komşu (KNN · k=3)",
        "MedianImputer": "Medyan ile Doldurma",
    }
    return mapping.get(m, m.replace("_", " "))


def humanize_duan_estimator_tr(est: str) -> str:
    e = str(est or "").strip()
    mapping = {
        "Global_Duan_Smearing": "Küresel Duan (1983) Yanlılık Düzeltmesi",
        "Heteroscedastic_Pos_Duan": "Mevkiye Özel Duan Düzeltmesi",
        "Normal_Parametric": "Parametrik Normal Düzeltme",
        "Naive_exp": "Düzeltmesiz Üstel Dönüşüm",
    }
    return mapping.get(e, e.replace("_", " "))


def build_player_shap_commentary(
    player_name: str,
    actual_mv_eur: float,
    local_shap: dict[str, Any] | None,
) -> str:
    """Generate a natural 2-sentence Turkish valuation commentary from live LMDI SHAP drivers."""
    if local_shap is None:
        return ""
    base_m = float(local_shap["base_value_eur"]) / 1e6
    fair_m = float(local_shap["fair_value_eur"]) / 1e6
    actual_m = float(actual_mv_eur) / 1e6
    diff_m = fair_m - actual_m

    feats = local_shap.get("top_features", [])
    pos_feats = [f for f in feats if f["shap_eur_m"] > 0.05]
    neg_feats = [f for f in feats if f["shap_eur_m"] < -0.05]

    pos_str = ""
    if pos_feats:
        top_p = pos_feats[:2]
        parts = [f"<strong>{html.escape(f['label_tr'])}</strong> (+€{f['shap_eur_m']:.1f}M)" for f in top_p]
        pos_str = " ve ".join(parts)

    neg_str = ""
    if neg_feats:
        top_n = neg_feats[:1][0]
        neg_str = f"<strong>{html.escape(top_n['label_tr'])}</strong> (-€{abs(top_n['shap_eur_m']):.1f}M)"

    p_esc = html.escape(player_name)
    if pos_str and neg_str:
        driver_sentence = (
            f"6 lig ortalaması (€{base_m:.1f}M) üzerine {p_esc} için {pos_str} değerini en çok yukarı taşırken, "
            f"{neg_str} aşağı yönlü baskı oluşturuyor."
        )
    elif pos_str:
        driver_sentence = (
            f"6 lig ortalaması (€{base_m:.1f}M) üzerine {p_esc} için tahmini değeri en çok yukarı taşıyan etkenler {pos_str}."
        )
    elif neg_str:
        driver_sentence = (
            f"6 lig ortalaması (€{base_m:.1f}M) baz alındığında {p_esc} için tahmini değeri en çok aşağı çeken etken {neg_str}."
        )
    else:
        driver_sentence = f"{p_esc} lig ortalaması (€{base_m:.1f}M) civarında dengeli etkenlerle fiyatlanıyor."

    if diff_m >= 0.5:
        verdict = (
            f" Sonuç olarak model <strong>€{fair_m:.1f}M</strong> adil değer hesaplıyor — "
            f"güncel €{actual_m:.1f}M piyasa fiyatının <strong>+€{diff_m:.1f}M üzerinde</strong> bir değer fırsatı."
        )
    elif diff_m <= -0.5:
        verdict = (
            f" Sonuç olarak model <strong>€{fair_m:.1f}M</strong> adil değer hesaplıyor — "
            f"güncel €{actual_m:.1f}M piyasa etiketinin <strong>€{abs(diff_m):.1f}M altında</strong>."
        )
    else:
        verdict = (
            f" Hesaplanan <strong>€{fair_m:.1f}M</strong> adil değer, "
            f"güncel €{actual_m:.1f}M piyasa fiyatıyla büyük ölçüde örtüşüyor."
        )
    return driver_sentence + verdict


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
                "label_tr": humanize_feature_name_tr(feat),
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
        axes = [
            ("Refleksler", "gk_reflexes", 68.0),
            ("Uçuş / Uzanma", "gk_diving", 68.0),
            ("Pozisyon Alma", "gk_positioning", 68.0),
            ("Top Tutma", "gk_handling", 66.0),
            ("Degaj / Oyun Kurma", "gk_kicking", 65.0),
            ("Saha İçi Perf.", "perf_score_0_100", 60.0),
        ]
    else:
        axes = [
            ("Hız", "pac", 68.0),
            ("Şut", "sho", 58.0),
            ("Pas", "pas", 66.0),
            ("Dribling", "dri", 68.0),
            ("Savunma", "def_rating", 58.0),
            ("Fizik", "phy", 68.0),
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
