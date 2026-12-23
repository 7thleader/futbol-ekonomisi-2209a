"""RapidFuzz (>=90% gate) multi-source entity resolution engine with telemetry & audit sampling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from src.data.config import (
    FBREF_COMP_TO_LEAGUE_ID,
    FC25_LEAGUE_TO_LEAGUE_ID,
    FC25_NUMERIC_COL_MAP,
)
from src.data.normalization import (
    normalize_club_name,
    normalize_nationality,
    normalize_person_name,
    parse_fc25_height_cm,
    parse_fc25_weight_kg,
)

# Position compatibility rules: GK strictly matches GK; adjacent outfield hybrids allowed
POS_COMPATIBLE: dict[str, frozenset[str]] = {
    "GK": frozenset({"GK"}),
    "DEF": frozenset({"DEF", "MID"}),
    "MID": frozenset({"DEF", "MID", "FWD"}),
    "FWD": frozenset({"MID", "FWD"}),
}


@dataclass(frozen=True)
class MatchResult:
    """Outputs of a 1-to-1 entity resolution pass."""

    matched_df: pd.DataFrame
    audit_rows: pd.DataFrame
    telemetry: dict[str, Any]


def _map_fc25_pos_group(pos: str | None) -> str:
    p = str(pos or "").strip().upper()
    if p == "GK":
        return "GK"
    if p in {"CB", "LB", "RB", "LWB", "RWB"}:
        return "DEF"
    if p in {"CDM", "CM", "CAM", "LM", "RM"}:
        return "MID"
    if p in {"LW", "RW", "CF", "ST"}:
        return "FWD"
    return "MID"


def _map_fbref_pos_group(pos: str | None) -> str:
    primary = str(pos or "").split(",")[0].strip().upper()
    mapping = {"GK": "GK", "DF": "DEF", "MF": "MID", "FW": "FWD"}
    return mapping.get(primary, "MID")


def _safe_div(num: pd.Series, den: pd.Series, scale: float = 1.0) -> pd.Series:
    return np.where((den > 0) & pd.notna(den) & pd.notna(num), (num / den) * scale, np.nan)


def load_and_prepare_fc25(fc25_path: Any) -> pd.DataFrame:
    """Load full EA FC 25 dataset (16,161 players incl. GKs & Süper Lig) cleanly without leakage cols."""
    raw = pd.read_csv(fc25_path)
    out = pd.DataFrame(index=raw.index)
    out["fc25_row_id"] = np.arange(len(raw), dtype=np.int64)
    out["fc25_name"] = raw["Name"].astype(str)
    out["fc25_name_norm"] = raw["Name"].map(normalize_person_name)
    out["fc25_club_raw"] = raw["Team"].fillna("").astype(str)
    out["fc25_club_norm"] = raw["Team"].map(normalize_club_name)
    out["fc25_league_raw"] = raw["League"].fillna("").astype(str)
    out["fc25_league_id"] = raw["League"].map(FC25_LEAGUE_TO_LEAGUE_ID).fillna("OTHER")
    out["fc25_age"] = pd.to_numeric(raw["Age"], errors="coerce")
    out["fc25_nation_norm"] = raw["Nation"].map(normalize_nationality)
    out["fc25_position"] = raw["Position"].fillna("").astype(str).str.strip().str.upper()
    out["fc25_pos_group"] = out["fc25_position"].map(_map_fc25_pos_group)

    # Alternative positions & playstyle counts
    alt_raw = raw["Alternative positions"].fillna("").astype(str)
    out["alternative_positions"] = alt_raw.map(
        lambda s: "|".join([tok.strip().upper() for tok in s.split(",") if tok.strip()])
    )
    out["alt_positions_count"] = alt_raw.map(
        lambda s: len([tok for tok in s.split(",") if tok.strip()])
    ).astype(np.float32)

    ps_raw = raw["play style"].fillna("").astype(str)
    out["playstyle_count"] = ps_raw.map(
        lambda s: len([tok for tok in s.split(",") if tok.strip()])
    ).astype(np.float32)

    # Physical attributes
    out["fc25_height_cm"] = raw["Height"].map(parse_fc25_height_cm).astype(np.float32)
    out["weight_kg"] = raw["Weight"].map(parse_fc25_weight_kg).astype(np.float32)

    # Numeric technical/physical/GK attributes (strictly excluding Rank / URL / derived leakage)
    for raw_col, clean_col in FC25_NUMERIC_COL_MAP.items():
        if raw_col in raw.columns:
            out[clean_col] = pd.to_numeric(raw[raw_col], errors="coerce").astype(np.float32)

    # Deduplicate any accidental identical FC25 rows by keeping highest OVR
    out = out.sort_values("ovr", ascending=False).drop_duplicates(
        subset=["fc25_name_norm", "fc25_club_norm", "fc25_age", "fc25_position"],
        keep="first",
    ).reset_index(drop=True)
    out["fc25_row_id"] = np.arange(len(out), dtype=np.int64)
    return out


def load_and_aggregate_fbref(fbref_path: Any) -> pd.DataFrame:
    """Load FBref Big-5 2024-25 CSV (2,854 rows) and cleanly aggregate mid-season transfers."""
    raw = pd.read_csv(fbref_path)
    raw = raw.copy()
    raw["_name_norm"] = raw["Player"].map(normalize_person_name)
    raw["_nation_norm"] = raw["Nation"].map(normalize_nationality)
    raw["_born_key"] = pd.to_numeric(raw["Born"], errors="coerce").fillna(-1).astype(int)
    raw["_league_id"] = raw["Comp"].map(FBREF_COMP_TO_LEAGUE_ID).fillna("OTHER")
    raw["_club_norm"] = raw["Squad"].map(normalize_club_name)
    raw["_min"] = pd.to_numeric(raw["Min"], errors="coerce").fillna(0.0)

    # Counting stats to sum across mid-season multi-club rows
    sum_cols = [
        "MP",
        "Starts",
        "Min",
        "Gls",
        "Ast",
        "xG",
        "npxG",
        "xAG",
        "PrgC",
        "PrgP",
        "PrgR",
        "KP",
        "1/3",
        "PPA",
        "Sh",
        "SoT",
        "Cmp",
        "Att",
        "Tkl",
        "TklW",
        "Int",
        "Tkl+Int",
        "Blocks_stats_defense",
        "Clr",
        "SCA",
        "GCA",
        "Recov",
        "Won",
        "Lost_stats_misc",
        "Min_stats_keeper",
        "Starts_stats_keeper",
        "GA",
        "SoTA",
        "Saves",
        "CS",
        "PSxG",
        "PSxG+/-",
        "#OPA",
    ]
    for col in sum_cols:
        if col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")

    # Sort descending by minutes so 'first' picks the primary club/league/pos for multi-club players
    raw = raw.sort_values("_min", ascending=False)

    grouped_records: list[dict[str, Any]] = []
    for (_, born_key, nation_norm), grp in raw.groupby(
        ["_name_norm", "_born_key", "_nation_norm"], sort=False
    ):
        first = grp.iloc[0]
        rec: dict[str, Any] = {
            "fbref_name": str(first["Player"]),
            "fbref_name_norm": str(first["_name_norm"]),
            "fbref_nation_norm": str(nation_norm),
            "fbref_born": float(born_key) if born_key > 0 else np.nan,
            "fbref_age": pd.to_numeric(first["Age"], errors="coerce"),
            "fbref_pos": str(first["Pos"]),
            "fbref_pos_group": _map_fbref_pos_group(first["Pos"]),
            "fbref_league_id": str(first["_league_id"]),
            "fbref_league_set": set(grp["_league_id"].dropna().tolist()),
            "fbref_club_raw": str(first["Squad"]),
            "fbref_club_set": set(grp["_club_norm"].dropna().tolist()),
        }
        for col in sum_cols:
            if col in grp.columns:
                vals = grp[col].dropna()
                rec[col] = float(vals.sum()) if len(vals) > 0 else np.nan
            else:
                rec[col] = np.nan
        grouped_records.append(rec)

    agg = pd.DataFrame(grouped_records)
    agg["fbref_row_id"] = np.arange(len(agg), dtype=np.int64)

    n90 = agg["Min"] / 90.0
    gk_n90 = agg["Min_stats_keeper"] / 90.0

    # Derive clean Per-90 and exact ratio metrics
    agg["xg_per90"] = _safe_div(agg["xG"], n90).astype(np.float32)
    agg["npxg_per90"] = _safe_div(agg["npxG"], n90).astype(np.float32)
    agg["xa_per90"] = _safe_div(agg["xAG"], n90).astype(np.float32)
    agg["xg_xa_per90"] = _safe_div(agg["xG"] + agg["xAG"], n90).astype(np.float32)
    agg["prgp_per90"] = _safe_div(agg["PrgP"], n90).astype(np.float32)
    agg["prgc_per90"] = _safe_div(agg["PrgC"], n90).astype(np.float32)
    agg["prgr_per90"] = _safe_div(agg["PrgR"], n90).astype(np.float32)
    agg["kp_per90"] = _safe_div(agg["KP"], n90).astype(np.float32)
    agg["final_third_passes_per90"] = _safe_div(agg["1/3"], n90).astype(np.float32)
    agg["ppa_per90"] = _safe_div(agg["PPA"], n90).astype(np.float32)
    agg["shots_per90"] = _safe_div(agg["Sh"], n90).astype(np.float32)
    agg["sot_pct"] = _safe_div(agg["SoT"], agg["Sh"], scale=100.0).astype(np.float32)
    agg["pass_cmp_pct"] = _safe_div(agg["Cmp"], agg["Att"], scale=100.0).astype(np.float32)
    agg["tkl_per90"] = _safe_div(agg["Tkl"], n90).astype(np.float32)
    agg["int_per90"] = _safe_div(agg["Int"], n90).astype(np.float32)
    agg["tkl_int_per90"] = _safe_div(agg["Tkl+Int"], n90).astype(np.float32)
    agg["blocks_per90"] = _safe_div(agg["Blocks_stats_defense"], n90).astype(np.float32)
    agg["clr_per90"] = _safe_div(agg["Clr"], n90).astype(np.float32)
    agg["aer_won_pct"] = _safe_div(
        agg["Won"], agg["Won"] + agg["Lost_stats_misc"], scale=100.0
    ).astype(np.float32)
    agg["recov_per90"] = _safe_div(agg["Recov"], n90).astype(np.float32)
    agg["sca_per90"] = _safe_div(agg["SCA"], n90).astype(np.float32)
    agg["gca_per90"] = _safe_div(agg["GCA"], n90).astype(np.float32)

    # Goalkeeper advanced metrics (non-null ONLY for GKs with keeper minutes)
    agg["gk_save_pct"] = _safe_div(agg["Saves"], agg["SoTA"], scale=100.0).astype(np.float32)
    agg["gk_psxg_minus_ga_per90"] = _safe_div(agg["PSxG+/-"], gk_n90).astype(np.float32)
    agg["gk_cs_pct"] = _safe_div(agg["CS"], agg["Starts_stats_keeper"], scale=100.0).astype(
        np.float32
    )
    agg["gk_opa_per90"] = _safe_div(agg["#OPA"], gk_n90).astype(np.float32)

    return agg


def _best_club_similarity(tm_clubs: set[str], ext_clubs: set[str]) -> float:
    if not tm_clubs or not ext_clubs:
        return 0.0
    if tm_clubs & ext_clubs:
        return 100.0
    best = 0.0
    for tc in tm_clubs:
        for ec in ext_clubs:
            sc = float(fuzz.token_set_ratio(tc, ec))
            if sc > best:
                best = sc
    return best


def _resolve_bipartite_matches(
    tm_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    source_name: str,
    ext_id_col: str,
    ext_name_col: str,
    ext_name_norm_col: str,
    ext_club_set_col: str,
    ext_club_raw_col: str,
    ext_league_col: str,
    ext_pos_group_col: str,
    ext_nation_norm_col: str,
    ext_age_col: str,
    tm_age_compare_col: str,
    ext_born_col: str | None = None,
    max_age_diff: float = 2.0,
    restrict_tm_leagues: set[str] | None = None,
) -> MatchResult:
    """Core RapidFuzz >=90% blocking + cross-validated 1-to-1 entity resolution engine."""
    # Pre-index external rows by position group for fast blocking
    ext_records = ext_df.to_dict("records")
    by_pos: dict[str, list[dict[str, Any]]] = {"GK": [], "DEF": [], "MID": [], "FWD": []}
    for r in ext_records:
        pg = r[ext_pos_group_col]
        by_pos.setdefault(pg, []).append(r)

    # Also build exact-name lookup for instant O(1) exact checks
    exact_index: dict[str, list[dict[str, Any]]] = {}
    for r in ext_records:
        exact_index.setdefault(r[ext_name_norm_col], []).append(r)

    edges: list[dict[str, Any]] = []
    ambiguous_tm_ids: set[int] = set()

    eligible_tm = (
        tm_df[tm_df["league_id"].isin(restrict_tm_leagues)]
        if restrict_tm_leagues is not None
        else tm_df
    )

    for tm_row in eligible_tm.itertuples(index=False):
        pid = int(tm_row.player_id)
        tm_norm: str = tm_row.player_name_norm
        tm_pos: str = tm_row.position_group
        tm_age: float = getattr(tm_row, tm_age_compare_col)
        tm_born: float = getattr(tm_row, "birth_year", np.nan)
        tm_nation: str = tm_row.nation_norm
        tm_clubs: set[str] = tm_row.club_history_set
        tm_league: str = tm_row.league_id
        compat_positions = POS_COMPATIBLE.get(tm_pos, frozenset({tm_pos}))

        # Gather candidate pool via position-compatible blocking
        candidates: list[dict[str, Any]] = []
        for cp in compat_positions:
            candidates.extend(by_pos.get(cp, []))

        scored_cands: list[dict[str, Any]] = []
        tm_tokens = set(tm_norm.split())

        for cand in candidates:
            ext_norm: str = cand[ext_name_norm_col]
            if not ext_norm:
                continue

            # Age / Birth year blocking check (fast reject before fuzzy scoring)
            if ext_born_col and pd.notna(cand.get(ext_born_col)) and pd.notna(tm_born):
                born_diff = abs(float(tm_born) - float(cand[ext_born_col]))
                if born_diff > 1.0:
                    continue
                age_diff = born_diff
            else:
                ext_age = cand.get(ext_age_col)
                if pd.notna(tm_age) and pd.notna(ext_age):
                    age_diff = abs(float(tm_age) - float(ext_age))
                    if age_diff > max_age_diff:
                        continue
                else:
                    age_diff = 1.0

            # Fast exact check or RapidFuzz primary score
            if tm_norm == ext_norm:
                s_name = 100.0
                s_token_set = 100.0
            else:
                # Cheap token/length pre-filter: if neither first/last char overlap nor close length,
                # still compute fast C++ rapidfuzz token_sort_ratio (~microseconds)
                s_ts = float(fuzz.token_sort_ratio(tm_norm, ext_norm))
                s_r = float(fuzz.ratio(tm_norm, ext_norm))
                s_name = max(s_ts, s_r)
                s_token_set = 0.0
                if s_name < 90.0:
                    # Only inspect mononym/subset matches if at least one full token (len>=4) matches
                    ext_tokens = set(ext_norm.split())
                    shared = tm_tokens & ext_tokens
                    if not any(len(tok) >= 4 for tok in shared):
                        continue
                    s_token_set = float(fuzz.token_set_ratio(tm_norm, ext_norm))
                    if s_token_set < 92.0:
                        continue

            # Cross-validation features: Club history, Age, Position, Nationality, League
            ext_clubs = cand[ext_club_set_col]
            if isinstance(ext_clubs, str):
                ext_clubs = {ext_clubs} if ext_clubs else set()
            s_club = _best_club_similarity(tm_clubs, ext_clubs)

            ext_nation = cand[ext_nation_norm_col]
            nation_match = bool(tm_nation and ext_nation and tm_nation == ext_nation)

            ext_league = cand[ext_league_col]
            league_match = (tm_league == ext_league) or (
                isinstance(cand.get("fbref_league_set"), set)
                and tm_league in cand["fbref_league_set"]
            )

            s_age = 100.0 if age_diff <= 0.6 else (85.0 if age_diff <= 1.2 else 65.0)
            s_pos = 100.0 if tm_pos == cand[ext_pos_group_col] else 70.0

            # Determine match tier & acceptance gate
            tier: str | None = None
            tier_prio = 0
            if s_name == 100.0:
                if s_club >= 70.0 or nation_match or league_match or age_diff <= 1.0:
                    tier = "exact_norm"
                    tier_prio = 4
            elif s_name >= 90.0:
                if s_club >= 70.0:
                    tier = "rapidfuzz_90plus_club_verified"
                    tier_prio = 3
                elif age_diff <= 1.2 and (nation_match or league_match):
                    tier = "rapidfuzz_90plus_age_pos_verified"
                    tier_prio = 2
            elif s_token_set >= 92.0:
                # Strict mononym / subset guard (e.g., 'alisson' in 'alisson becker')
                # Requires strong club match + tight age + exact nationality match!
                if s_club >= 85.0 and age_diff <= 1.2 and nation_match:
                    tier = "token_set_92plus_club_age_nation_verified"
                    tier_prio = 1

            if tier is None:
                continue

            eff_name = s_name if s_name >= 90.0 else s_token_set
            s_comp = (
                0.55 * eff_name
                + 0.25 * s_club
                + 0.10 * s_age
                + 0.10 * s_pos
                + (2.0 if nation_match else 0.0)
                + (1.0 if league_match else 0.0)
            )
            s_comp = min(100.0, s_comp)

            # Composite acceptance floor
            min_comp = 84.0 if tier_prio >= 3 else 82.0
            if tier == "rapidfuzz_90plus_age_pos_verified" and s_club < 70.0:
                # Stricter bar when club differs (e.g., transfer not in club history)
                if not (s_name >= 92.0 and nation_match and age_diff <= 1.0):
                    continue
            if s_comp < min_comp:
                continue

            scored_cands.append(
                {
                    "source": source_name,
                    "player_id": pid,
                    "ext_row_id": int(cand[ext_id_col]),
                    "tier_prio": tier_prio,
                    "match_tier": tier,
                    "name_score": round(float(eff_name), 2),
                    "raw_token_sort_score": round(float(s_name), 2),
                    "club_score": round(float(s_club), 2),
                    "age_diff": round(float(age_diff), 2),
                    "nation_match": nation_match,
                    "composite_score": round(float(s_comp), 2),
                    "tm_name": tm_row.player_name,
                    "tm_club": tm_row.club_name,
                    "tm_league": tm_league,
                    "tm_age": round(float(tm_age), 1) if pd.notna(tm_age) else np.nan,
                    "tm_pos": tm_pos,
                    "ext_name": cand[ext_name_col],
                    "ext_club": cand[ext_club_raw_col],
                    "ext_league": ext_league,
                    "ext_age": cand.get(ext_age_col, np.nan),
                    "ext_pos": cand[ext_pos_group_col],
                }
            )

        if len(scored_cands) >= 2:
            scored_cands.sort(
                key=lambda x: (x["tier_prio"], x["composite_score"], x["name_score"]),
                reverse=True,
            )
            if abs(scored_cands[0]["composite_score"] - scored_cands[1]["composite_score"]) < 2.5:
                ambiguous_tm_ids.add(pid)
        edges.extend(scored_cands)

    # Global 1-to-1 bijection (highest priority, composite, name, club first)
    edges.sort(
        key=lambda x: (
            x["tier_prio"],
            x["composite_score"],
            x["name_score"],
            x["club_score"],
        ),
        reverse=True,
    )

    used_tm: set[int] = set()
    used_ext: set[int] = set()
    accepted: list[dict[str, Any]] = []
    for e in edges:
        if e["player_id"] in used_tm or e["ext_row_id"] in used_ext:
            continue
        used_tm.add(e["player_id"])
        used_ext.add(e["ext_row_id"])
        e["was_ambiguous"] = e["player_id"] in ambiguous_tm_ids
        accepted.append(e)

    matched_df = pd.DataFrame(accepted)
    if matched_df.empty:
        matched_df = pd.DataFrame(
            columns=[
                "source",
                "player_id",
                "ext_row_id",
                "match_tier",
                "name_score",
                "raw_token_sort_score",
                "club_score",
                "age_diff",
                "nation_match",
                "composite_score",
                "tm_name",
                "tm_club",
                "tm_league",
                "tm_age",
                "tm_pos",
                "ext_name",
                "ext_club",
                "ext_league",
                "ext_age",
                "ext_pos",
                "was_ambiguous",
            ]
        )

    # Compute rich telemetry
    eligible_count = len(eligible_tm)
    matched_count = len(matched_df)
    league_rates: dict[str, dict[str, Any]] = {}
    for lg, lg_df in eligible_tm.groupby("league_id"):
        n_lg = len(lg_df)
        n_m = int(matched_df["tm_league"].eq(lg).sum()) if matched_count else 0
        league_rates[str(lg)] = {
            "eligible": n_lg,
            "matched": n_m,
            "match_rate_pct": round(100.0 * n_m / max(n_lg, 1), 2),
        }

    pos_rates: dict[str, dict[str, Any]] = {}
    for pg, pg_df in eligible_tm.groupby("position_group"):
        n_pg = len(pg_df)
        n_m = int(matched_df["tm_pos"].eq(pg).sum()) if matched_count else 0
        pos_rates[str(pg)] = {
            "eligible": n_pg,
            "matched": n_m,
            "match_rate_pct": round(100.0 * n_m / max(n_pg, 1), 2),
        }

    tier_counts = (
        matched_df["match_tier"].value_counts().to_dict() if matched_count else {}
    )
    primary_gate_rows = matched_df[
        matched_df["match_tier"].isin(
            [
                "exact_norm",
                "rapidfuzz_90plus_club_verified",
                "rapidfuzz_90plus_age_pos_verified",
            ]
        )
    ]

    telemetry: dict[str, Any] = {
        "source": source_name,
        "eligible_tm_players": eligible_count,
        "matched_count": matched_count,
        "unmatched_count": eligible_count - matched_count,
        "match_rate_pct": round(100.0 * matched_count / max(eligible_count, 1), 2),
        "primary_90plus_count": int(len(primary_gate_rows)),
        "min_primary_name_score": (
            float(primary_gate_rows["raw_token_sort_score"].min())
            if len(primary_gate_rows)
            else None
        ),
        "mean_name_score": round(float(matched_df["name_score"].mean()), 2)
        if matched_count
        else None,
        "mean_composite_score": round(float(matched_df["composite_score"].mean()), 2)
        if matched_count
        else None,
        "ambiguous_resolved_count": int(matched_df["was_ambiguous"].sum())
        if matched_count
        else 0,
        "tier_counts": tier_counts,
        "match_rate_by_league": league_rates,
        "match_rate_by_position": pos_rates,
    }

    return MatchResult(matched_df=matched_df, audit_rows=matched_df.copy(), telemetry=telemetry)


def match_tm_to_fc25(tm_df: pd.DataFrame, fc25_df: pd.DataFrame) -> MatchResult:
    """Match Transfermarkt cohort to full EA FC 25 dataset (Big-5 + Süper Lig, incl. GKs)."""
    return _resolve_bipartite_matches(
        tm_df=tm_df,
        ext_df=fc25_df,
        source_name="sofifa_fc25_full",
        ext_id_col="fc25_row_id",
        ext_name_col="fc25_name",
        ext_name_norm_col="fc25_name_norm",
        ext_club_set_col="fc25_club_norm",
        ext_club_raw_col="fc25_club_raw",
        ext_league_col="fc25_league_id",
        ext_pos_group_col="fc25_pos_group",
        ext_nation_norm_col="fc25_nation_norm",
        ext_age_col="fc25_age",
        tm_age_compare_col="age_at_fc25_anchor",
        ext_born_col=None,
        max_age_diff=2.0,
        restrict_tm_leagues=None,
    )


def match_tm_to_fbref(tm_df: pd.DataFrame, fbref_df: pd.DataFrame) -> MatchResult:
    """Match Transfermarkt Big-5 cohort to FBref 2024-25 advanced stats."""
    return _resolve_bipartite_matches(
        tm_df=tm_df,
        ext_df=fbref_df,
        source_name="fbref_big5_2024_2025",
        ext_id_col="fbref_row_id",
        ext_name_col="fbref_name",
        ext_name_norm_col="fbref_name_norm",
        ext_club_set_col="fbref_club_set",
        ext_club_raw_col="fbref_club_raw",
        ext_league_col="fbref_league_id",
        ext_pos_group_col="fbref_pos_group",
        ext_nation_norm_col="fbref_nation_norm",
        ext_age_col="fbref_age",
        tm_age_compare_col="age_at_fc25_anchor",
        ext_born_col="fbref_born",
        max_age_diff=2.0,
        restrict_tm_leagues={"GB1", "ES1", "L1", "IT1", "FR1"},
    )


def build_stratified_audit_sample(
    fc25_audit: pd.DataFrame,
    fbref_audit: pd.DataFrame,
    n_total: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """Construct a 100-row stratified random audit sample across FC25 & FBref for QA review.

    Deliberately allocates ~40% to non-exact fuzzy tiers (the hardest edge cases) and ~60%
    to exact matches stratified across all 6 leagues so false-match rate auditing is rigorous.
    """
    rng = np.random.default_rng(seed)
    combined = pd.concat([fc25_audit, fbref_audit], ignore_index=True)
    if combined.empty:
        return combined

    fuzzy = combined[combined["match_tier"] != "exact_norm"]
    exact = combined[combined["match_tier"] == "exact_norm"]

    n_fuzzy = min(len(fuzzy), int(round(n_total * 0.40)))
    n_exact = min(len(exact), n_total - n_fuzzy)

    parts: list[pd.DataFrame] = []
    if n_fuzzy > 0:
        idx_f = rng.choice(fuzzy.index.to_numpy(), size=n_fuzzy, replace=False)
        parts.append(fuzzy.loc[idx_f])
    if n_exact > 0:
        # Stratify exact matches proportionally across leagues & sources
        strata = exact.groupby(["source", "tm_league"], group_keys=False)
        per_stratum = max(1, n_exact // max(len(strata), 1))
        sampled_exact: list[pd.DataFrame] = []
        for _, grp in strata:
            k = min(len(grp), per_stratum)
            idx = rng.choice(grp.index.to_numpy(), size=k, replace=False)
            sampled_exact.append(grp.loc[idx])
        exact_df = pd.concat(sampled_exact, ignore_index=False)
        if len(exact_df) < n_exact:
            rem = exact.drop(index=exact_df.index)
            need = min(len(rem), n_exact - len(exact_df))
            if need > 0:
                idx_r = rng.choice(rem.index.to_numpy(), size=need, replace=False)
                exact_df = pd.concat([exact_df, rem.loc[idx_r]], ignore_index=False)
        elif len(exact_df) > n_exact:
            idx_t = rng.choice(exact_df.index.to_numpy(), size=n_exact, replace=False)
            exact_df = exact_df.loc[idx_t]
        parts.append(exact_df)

    sample = pd.concat(parts, ignore_index=True)
    audit_cols = [
        "source",
        "player_id",
        "tm_name",
        "ext_name",
        "tm_club",
        "ext_club",
        "tm_league",
        "ext_league",
        "tm_age",
        "ext_age",
        "tm_pos",
        "ext_pos",
        "name_score",
        "raw_token_sort_score",
        "club_score",
        "composite_score",
        "nation_match",
        "match_tier",
        "was_ambiguous",
    ]
    return sample[audit_cols].sort_values(
        ["source", "match_tier", "composite_score"], ascending=[True, True, True]
    ).reset_index(drop=True)
