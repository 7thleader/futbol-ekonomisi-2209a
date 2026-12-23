"""Feature engineering, domain calibration, performance indices, and temporal panel builders."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.config import (
    BACKTEST_SEASONS,
    CASE_STUDY_PLAYER_IDS,
    FUTURE_VALUATION_MIN_DATE,
    LEAGUE_MAX_ANNUAL_WAGE_EUR,
    LEAGUE_MIN_ANNUAL_WAGE_EUR,
    LEAGUE_WAGE_TO_VALUE_RATIO,
    MIN_MARKET_VALUE_EUR,
    SNAPSHOT_DATE,
    TARGET_LEAGUES,
    UEFA_ALL_GROUP_CODES,
    UEFA_UCL_CODES,
    UEFA_UEL_UECL_CODES,
)
from src.data.normalization import (
    get_confederation,
    is_top10_fifa_nation,
    map_canonical_sub_pos,
    map_tm_position_group,
    normalize_club_name,
    normalize_nationality,
    normalize_person_name,
)


def _compute_club_season_context(
    games: pd.DataFrame,
    clubs: pd.DataFrame,
    season: int,
    cutoff_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Compute strictly non-monetary club competitive metrics from Transfermarkt games."""
    g_season = games[games["season"] == season].copy()
    if cutoff_date is not None:
        g_season = g_season[g_season["date"] <= cutoff_date]

    g_dom = g_season[g_season["competition_id"].isin(TARGET_LEAGUES)].copy()

    # Home and Away perspective rows
    home = pd.DataFrame(
        {
            "club_id": g_dom["home_club_id"],
            "league_id": g_dom["competition_id"],
            "gf": g_dom["home_club_goals"],
            "ga": g_dom["away_club_goals"],
        }
    )
    away = pd.DataFrame(
        {
            "club_id": g_dom["away_club_id"],
            "league_id": g_dom["competition_id"],
            "gf": g_dom["away_club_goals"],
            "ga": g_dom["home_club_goals"],
        }
    )
    both = pd.concat([home, away], ignore_index=True).dropna(subset=["club_id", "gf", "ga"])
    both["pts"] = np.where(both["gf"] > both["ga"], 3.0, np.where(both["gf"] == both["ga"], 1.0, 0.0))
    both["gd"] = both["gf"] - both["ga"]

    club_tbl = (
        both.groupby(["club_id", "league_id"], as_index=False)
        .agg(
            club_season_matches=("pts", "count"),
            club_total_pts=("pts", "sum"),
            club_total_gd=("gd", "sum"),
        )
    )
    club_tbl["club_season_points_per_game"] = (
        club_tbl["club_total_pts"] / club_tbl["club_season_matches"].clip(lower=1)
    ).astype(np.float32)
    club_tbl["club_season_goal_diff_per_game"] = (
        club_tbl["club_total_gd"] / club_tbl["club_season_matches"].clip(lower=1)
    ).astype(np.float32)

    # League standing normalized percentile: 1.0 = 1st place, 0.0 = last place
    club_tbl = club_tbl.sort_values(
        ["league_id", "club_total_pts", "club_total_gd"], ascending=[True, False, False]
    )
    club_tbl["_rank"] = club_tbl.groupby("league_id").cumcount() + 1
    club_tbl["_n_teams"] = club_tbl.groupby("league_id")["club_id"].transform("count")
    club_tbl["club_league_rank_pct"] = (
        1.0 - (club_tbl["_rank"] - 1.0) / (club_tbl["_n_teams"] - 1.0).clip(lower=1.0)
    ).astype(np.float32)

    # UEFA matches played by club in this season
    g_ucl = g_season[g_season["competition_id"].isin(UEFA_UCL_CODES)]
    ucl_counts = pd.concat([g_ucl["home_club_id"], g_ucl["away_club_id"]]).value_counts()

    g_uel = g_season[g_season["competition_id"].isin(UEFA_UEL_UECL_CODES)]
    uel_counts = pd.concat([g_uel["home_club_id"], g_uel["away_club_id"]]).value_counts()

    club_tbl["club_ucl_matches"] = (
        club_tbl["club_id"].map(ucl_counts).fillna(0).astype(np.int16)
    )
    club_tbl["club_uel_uecl_matches"] = (
        club_tbl["club_id"].map(uel_counts).fillna(0).astype(np.int16)
    )

    # Non-monetary club structural metadata (name + stadium seats ONLY — no market value!)
    club_meta = clubs[["club_id", "name", "stadium_seats"]].drop_duplicates("club_id").rename(
        columns={"name": "club_name", "stadium_seats": "club_stadium_seats"}
    )
    club_tbl = club_tbl.merge(club_meta, on="club_id", how="left")
    club_tbl["club_stadium_seats"] = pd.to_numeric(
        club_tbl["club_stadium_seats"], errors="coerce"
    ).astype(np.float32)

    return club_tbl[
        [
            "club_id",
            "league_id",
            "club_name",
            "club_season_matches",
            "club_season_points_per_game",
            "club_season_goal_diff_per_game",
            "club_league_rank_pct",
            "club_ucl_matches",
            "club_uel_uecl_matches",
            "club_stadium_seats",
        ]
    ]


def _compute_prior_season_lags(
    games: pd.DataFrame,
    appearances: pd.DataFrame,
    prev_season: int,
    prev_cutoff_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Compute strictly causal trailing season (t-1) minutes & G+A/90 momentum features."""
    g_prev = games[games["season"] == prev_season][["game_id", "date", "competition_id"]].copy()
    if prev_cutoff_date is not None:
        g_prev = g_prev[g_prev["date"] <= prev_cutoff_date]

    # Include all domestic first-tier + European cups for previous season workload
    a_prev = appearances.merge(g_prev[["game_id"]], on="game_id", how="inner")
    if a_prev.empty:
        return pd.DataFrame(
            columns=["player_id", "prev_season_minutes", "prev_season_goal_contrib_per90"]
        )

    lag = (
        a_prev.groupby("player_id", as_index=False)
        .agg(
            prev_season_minutes=("minutes_played", "sum"),
            _prev_g=("goals", "sum"),
            _prev_a=("assists", "sum"),
        )
    )
    lag["prev_season_minutes"] = lag["prev_season_minutes"].astype(np.float32)
    lag["prev_season_goal_contrib_per90"] = np.where(
        lag["prev_season_minutes"] >= 180.0,
        (lag["_prev_g"] + lag["_prev_a"]) * 90.0 / lag["prev_season_minutes"],
        0.0,
    ).astype(np.float32)
    return lag[["player_id", "prev_season_minutes", "prev_season_goal_contrib_per90"]]


def _build_club_history_lookup(
    games: pd.DataFrame,
    appearances: pd.DataFrame,
    players: pd.DataFrame,
    clubs: pd.DataFrame,
    transfers: pd.DataFrame,
    season: int,
) -> dict[int, set[str]]:
    """Build normalized club history set per player across 2023-25 appearances & transfers."""
    club_id_to_norm = dict(
        zip(clubs["club_id"], clubs["name"].map(normalize_club_name))
    )

    hist: dict[int, set[str]] = {}

    def _add(pid: int, cname_norm: str) -> None:
        if cname_norm:
            hist.setdefault(pid, set()).add(cname_norm)

    # 1. Clubs from appearances in [season - 1, season, season + 1]
    g_rel = games[games["season"].isin([season - 1, season, season + 1])][["game_id"]]
    a_rel = appearances.merge(g_rel, on="game_id", how="inner")[
        ["player_id", "player_club_id"]
    ].drop_duplicates()
    for pid, cid in zip(a_rel["player_id"], a_rel["player_club_id"]):
        cn = club_id_to_norm.get(cid, "")
        if cn:
            _add(int(pid), cn)

    # 2. Current club from players table
    for pid, cname in zip(players["player_id"], players["current_club_name"]):
        cn = normalize_club_name(cname)
        if cn:
            _add(int(pid), cn)

    # 3. Clubs from transfers since 2023-01-01
    tr = transfers.copy()
    tr["transfer_date"] = pd.to_datetime(tr["transfer_date"], errors="coerce")
    tr_rel = tr[tr["transfer_date"] >= pd.Timestamp(f"{season - 1}-01-01")]
    for pid, fc, tc in zip(
        tr_rel["player_id"], tr_rel["from_club_name"], tr_rel["to_club_name"]
    ):
        for raw_c in (fc, tc):
            cn = normalize_club_name(raw_c)
            if cn:
                _add(int(pid), cn)

    return hist


def build_tm_season_backbone(
    games: pd.DataFrame,
    appearances: pd.DataFrame,
    players: pd.DataFrame,
    clubs: pd.DataFrame,
    valuations: pd.DataFrame,
    transfers: pd.DataFrame | None = None,
    season: int = 2024,
    snapshot_date: pd.Timestamp = SNAPSHOT_DATE,
    min_minutes: int = 500,
    causal_backtest_mode: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build strictly timestamped Transfermarkt season cohort with zero look-ahead leakage."""
    cutoff = snapshot_date
    g_dom = games[
        (games["season"] == season)
        & (games["competition_id"].isin(TARGET_LEAGUES))
        & (games["date"] <= cutoff)
    ][
        [
            "game_id",
            "competition_id",
            "date",
            "home_club_id",
            "away_club_id",
            "home_club_goals",
            "away_club_goals",
        ]
    ].copy()

    app_dom = appearances.merge(g_dom, on="game_id", how="inner", suffixes=("", "_g"))
    # Compute match-level team goals for/against & points for the player's actual club
    is_home = app_dom["player_club_id"] == app_dom["home_club_id"]
    is_away = app_dom["player_club_id"] == app_dom["away_club_id"]
    valid_side = is_home | is_away

    app_dom["team_gf"] = np.where(
        is_home, app_dom["home_club_goals"], np.where(is_away, app_dom["away_club_goals"], np.nan)
    )
    app_dom["team_ga"] = np.where(
        is_home, app_dom["away_club_goals"], np.where(is_away, app_dom["home_club_goals"], np.nan)
    )
    app_dom["match_pts"] = np.where(
        ~valid_side,
        np.nan,
        np.where(
            app_dom["team_gf"] > app_dom["team_ga"],
            3.0,
            np.where(app_dom["team_gf"] == app_dom["team_ga"], 1.0, 0.0),
        ),
    )
    app_dom["is_win"] = np.where(
        ~valid_side, np.nan, (app_dom["team_gf"] > app_dom["team_ga"]).astype(float)
    )
    # Clean sheet credit requires >=45 minutes played to avoid stoppage-time cameo distortion
    app_dom["cs_elig"] = (valid_side & (app_dom["minutes_played"] >= 45)).astype(int)
    app_dom["cs_hit"] = (
        valid_side & (app_dom["minutes_played"] >= 45) & (app_dom["team_ga"] == 0)
    ).astype(int)
    app_dom["cs_any"] = (valid_side & (app_dom["team_ga"] == 0)).astype(int)
    app_dom["starts_proxy"] = (app_dom["minutes_played"] >= 60).astype(int)

    # Aggregate domestic league season stats per player
    agg = (
        app_dom.groupby("player_id", as_index=False)
        .agg(
            minutes_played=("minutes_played", "sum"),
            matches_played=("game_id", "nunique"),
            starts_proxy_count=("starts_proxy", "sum"),
            goals=("goals", "sum"),
            assists=("assists", "sum"),
            yellow_cards=("yellow_cards", "sum"),
            red_cards=("red_cards", "sum"),
            team_ppm_with_player=("match_pts", "mean"),
            win_rate_played=("is_win", "mean"),
            _team_gf_sum=("team_gf", "sum"),
            _team_ga_sum=("team_ga", "sum"),
            _cs_elig_sum=("cs_elig", "sum"),
            _cs_hit_sum=("cs_hit", "sum"),
            _cs_any_sum=("cs_any", "sum"),
        )
    )

    total_any_minutes_players = len(agg)

    # Primary club & league in season (club where player logged the most domestic minutes)
    primary_club = (
        app_dom.groupby(["player_id", "player_club_id", "competition_id"], as_index=False)[
            "minutes_played"
        ]
        .sum()
        .sort_values("minutes_played", ascending=False)
        .drop_duplicates("player_id", keep="first")
        .rename(columns={"player_club_id": "club_id", "competition_id": "league_id"})
    )
    agg = agg.merge(primary_club[["player_id", "club_id", "league_id"]], on="player_id", how="left")

    # Derived per-90 rates
    n90 = (agg["minutes_played"] / 90.0).clip(lower=1e-6)
    agg["avg_min_per_app"] = (
        agg["minutes_played"] / agg["matches_played"].clip(lower=1)
    ).astype(np.float32)
    agg["starter_ratio"] = (
        agg["starts_proxy_count"] / agg["matches_played"].clip(lower=1)
    ).astype(np.float32)
    agg["log_minutes_played"] = np.log1p(agg["minutes_played"]).astype(np.float32)
    agg["goals_per90"] = (agg["goals"] / n90).astype(np.float32)
    agg["assists_per90"] = (agg["assists"] / n90).astype(np.float32)
    agg["goal_contrib_per90"] = ((agg["goals"] + agg["assists"]) / n90).astype(np.float32)
    agg["yellow_cards_per90"] = (agg["yellow_cards"] / n90).astype(np.float32)
    agg["red_cards_per90"] = (agg["red_cards"] / n90).astype(np.float32)
    agg["team_goals_for_per90"] = (agg["_team_gf_sum"] / n90).astype(np.float32)
    agg["team_goals_against_per90"] = (agg["_team_ga_sum"] / n90).astype(np.float32)
    agg["on_pitch_goal_diff_per90"] = (
        agg["team_goals_for_per90"] - agg["team_goals_against_per90"]
    ).astype(np.float32)
    agg["clean_sheet_rate"] = np.where(
        agg["_cs_elig_sum"] > 0,
        agg["_cs_hit_sum"] / agg["_cs_elig_sum"].clip(lower=1),
        agg["_cs_any_sum"] / agg["matches_played"].clip(lower=1),
    ).astype(np.float32)
    agg["team_ppm_with_player"] = agg["team_ppm_with_player"].astype(np.float32)
    agg["win_rate_played"] = agg["win_rate_played"].astype(np.float32)

    agg = agg.drop(
        columns=["_team_gf_sum", "_team_ga_sum", "_cs_elig_sum", "_cs_hit_sum", "_cs_any_sum"]
    )

    # Club season context (non-monetary)
    club_ctx = _compute_club_season_context(games, clubs, season=season, cutoff_date=cutoff)
    agg = agg.merge(club_ctx, on=["club_id", "league_id"], how="left")
    agg["minutes_availability_share"] = (
        agg["minutes_played"] / (agg["club_season_matches"].fillna(34.0) * 90.0)
    ).clip(0.0, 1.0).astype(np.float32)

    # European Cup stats (CL / EL / UCOL) for the exact season
    g_euro = games[
        (games["season"] == season)
        & (games["competition_id"].isin(UEFA_ALL_GROUP_CODES))
        & (games["date"] <= cutoff)
    ][["game_id", "competition_id"]]
    app_euro = appearances.merge(g_euro, on="game_id", how="inner", suffixes=("", "_g"))
    if not app_euro.empty:
        comp_col = "competition_id_g" if "competition_id_g" in app_euro.columns else "competition_id"
        app_euro["is_ucl"] = app_euro[comp_col].isin(UEFA_UCL_CODES)
        euro_agg = (
            app_euro.groupby("player_id", as_index=False)
            .agg(
                euro_cup_minutes=("minutes_played", "sum"),
                ucl_minutes=("minutes_played", lambda s: s[app_euro.loc[s.index, "is_ucl"]].sum()),
                _euro_g=("goals", "sum"),
                _euro_a=("assists", "sum"),
            )
        )
        euro_agg["uel_uecl_minutes"] = (
            euro_agg["euro_cup_minutes"] - euro_agg["ucl_minutes"]
        ).clip(lower=0)
        euro_agg["euro_cup_goals_assists"] = euro_agg["_euro_g"] + euro_agg["_euro_a"]
        euro_agg["european_goal_contrib_per90"] = np.where(
            euro_agg["euro_cup_minutes"] >= 90,
            euro_agg["euro_cup_goals_assists"] * 90.0 / euro_agg["euro_cup_minutes"],
            0.0,
        ).astype(np.float32)
        agg = agg.merge(
            euro_agg[
                [
                    "player_id",
                    "ucl_minutes",
                    "uel_uecl_minutes",
                    "euro_cup_minutes",
                    "euro_cup_goals_assists",
                    "european_goal_contrib_per90",
                ]
            ],
            on="player_id",
            how="left",
        )
    for col in ("ucl_minutes", "uel_uecl_minutes", "euro_cup_minutes", "euro_cup_goals_assists"):
        if col not in agg.columns:
            agg[col] = 0
        agg[col] = agg[col].fillna(0).astype(np.int32)
    if "european_goal_contrib_per90" not in agg.columns:
        agg["european_goal_contrib_per90"] = np.float32(0.0)
    agg["european_goal_contrib_per90"] = (
        agg["european_goal_contrib_per90"].fillna(0.0).astype(np.float32)
    )

    # Prior season (t-1) trailing momentum lags
    prev_cutoff = cutoff - pd.Timedelta(days=365)
    lag_df = _compute_prior_season_lags(
        games, appearances, prev_season=season - 1, prev_cutoff_date=prev_cutoff
    )
    agg = agg.merge(lag_df, on="player_id", how="left")
    agg["prev_season_minutes"] = agg["prev_season_minutes"].fillna(0.0).astype(np.float32)
    agg["prev_season_goal_contrib_per90"] = (
        agg["prev_season_goal_contrib_per90"].fillna(0.0).astype(np.float32)
    )
    agg["yoy_minutes_ratio"] = (
        (agg["minutes_played"] + 90.0) / (agg["prev_season_minutes"] + 90.0)
    ).clip(0.1, 10.0).astype(np.float32)

    # Filter minutes threshold
    after_min_df = agg[agg["minutes_played"] >= min_minutes].copy()
    n_after_min = len(after_min_df)

    # Attach strictly timestamped Market Value <= snapshot_date (within trailing 18 months)
    val_min_window = cutoff - pd.Timedelta(days=548)
    pv_valid = (
        valuations[(valuations["date"] <= cutoff) & (valuations["date"] >= val_min_window)]
        .sort_values("date")
        .drop_duplicates("player_id", keep="last")
        .rename(
            columns={
                "market_value_in_eur": "market_value_eur",
                "date": "valuation_date",
            }
        )
    )
    df = after_min_df.merge(
        pv_valid[["player_id", "market_value_eur", "valuation_date"]],
        on="player_id",
        how="left",
    )

    # CONSORT tracking for valuation validity filter
    n_missing_val = int(df["market_value_eur"].isna().sum())
    n_below_floor = int(
        (df["market_value_eur"].notna() & (df["market_value_eur"] < MIN_MARKET_VALUE_EUR)).sum()
    )
    df = df[df["market_value_eur"].notna() & (df["market_value_eur"] >= MIN_MARKET_VALUE_EUR)].copy()
    df["market_value_eur"] = df["market_value_eur"].astype(np.float64)
    df["y_log_value"] = np.log(df["market_value_eur"]).astype(np.float64)
    df["valuation_date"] = df["valuation_date"].dt.strftime("%Y-%m-%d")

    # Forward valuation (backtest metadata ONLY)
    if not causal_backtest_mode:
        pv_fut = (
            valuations[valuations["date"] >= FUTURE_VALUATION_MIN_DATE]
            .sort_values("date")
            .drop_duplicates("player_id", keep="last")
            .rename(
                columns={
                    "market_value_in_eur": "future_market_value_eur",
                    "date": "future_valuation_date",
                }
            )
        )
        df = df.merge(
            pv_fut[["player_id", "future_market_value_eur", "future_valuation_date"]],
            on="player_id",
            how="left",
        )
        df["future_valuation_date"] = df["future_valuation_date"].dt.strftime("%Y-%m-%d")
        df["realized_12m_log_return"] = np.where(
            df["future_market_value_eur"] > 0,
            np.log(df["future_market_value_eur"] / df["market_value_eur"]),
            np.nan,
        ).astype(np.float64)
        df["realized_12m_pct_return"] = np.where(
            df["future_market_value_eur"] > 0,
            100.0 * (df["future_market_value_eur"] - df["market_value_eur"]) / df["market_value_eur"],
            np.nan,
        ).astype(np.float64)
    else:
        t1_start = pd.Timestamp(f"{season + 2}-03-01")
        t1_end = pd.Timestamp(f"{season + 2}-07-31")
        pv_t1 = (
            valuations[(valuations["date"] >= t1_start) & (valuations["date"] <= t1_end)]
            .sort_values("date")
            .drop_duplicates("player_id", keep="last")
            .rename(
                columns={
                    "market_value_in_eur": "market_value_t1",
                    "date": "valuation_date_t1",
                }
            )
        )
        df = df.merge(
            pv_t1[["player_id", "market_value_t1", "valuation_date_t1"]],
            on="player_id",
            how="left",
        )
        df["valuation_date_t1"] = df["valuation_date_t1"].dt.strftime("%Y-%m-%d")
        df["has_t1_valuation"] = (
            df["market_value_t1"].notna() & (df["market_value_t1"] >= MIN_MARKET_VALUE_EUR)
        ).astype(np.int8)
        df["realized_12m_log_return"] = np.where(
            df["has_t1_valuation"] == 1,
            np.log(df["market_value_t1"] / df["market_value_eur"]),
            np.nan,
        ).astype(np.float64)
        df["realized_12m_pct_return"] = np.where(
            df["has_t1_valuation"] == 1,
            100.0 * (df["market_value_t1"] - df["market_value_eur"]) / df["market_value_eur"],
            np.nan,
        ).astype(np.float64)

    # Time-invariant demographics from players table
    p_cols = [
        "player_id",
        "name",
        "date_of_birth",
        "country_of_citizenship",
        "position",
        "sub_position",
        "foot",
        "height_in_cm",
        "current_club_name",
        "image_url",
    ]
    if not causal_backtest_mode:
        # Only attach contract & international caps in current 2024-25 cohort (NEVER in 2021-23 backtest!)
        p_cols.extend(["contract_expiration_date", "international_caps", "international_goals"])

    pl_sub = players[p_cols].drop_duplicates("player_id").copy()
    df = df.merge(pl_sub, on="player_id", how="left")
    df = df.rename(columns={"name": "player_name", "height_in_cm": "height_cm"})

    # Fill club_name fallback from current_club_name if missing
    df["club_name"] = df["club_name"].fillna(df["current_club_name"]).fillna("Unknown")

    # Exact age at snapshot date
    dob = pd.to_datetime(df["date_of_birth"], errors="coerce")
    df["age_at_snapshot"] = ((cutoff - dob).dt.days / 365.25).astype(np.float32)
    df["birth_year"] = dob.dt.year.astype(np.float32)
    df["date_of_birth"] = dob.dt.strftime("%Y-%m-%d")

    # Drop any player with missing/nonsensical DOB
    n_missing_dob = int(df["age_at_snapshot"].isna().sum())
    df = df[df["age_at_snapshot"].notna() & (df["age_at_snapshot"].between(15.0, 46.0))].copy()
    df["is_u23"] = (df["age_at_snapshot"] <= 23.0).astype(np.int8)

    # Positions
    df["position_group"] = [
        map_tm_position_group(p, sp) for p, sp in zip(df["position"], df["sub_position"])
    ]
    df["primary_pos"] = df["position_group"]
    df["sub_position"] = df["sub_position"].fillna(df["position_group"])
    df["canonical_sub_pos"] = [
        map_canonical_sub_pos(sp, pg) for sp, pg in zip(df["sub_position"], df["position_group"])
    ]
    df = df.drop(columns=["position"])

    # Physical & nationality features
    df["height_cm"] = pd.to_numeric(df["height_cm"], errors="coerce").astype(np.float32)
    df["foot"] = df["foot"].fillna("unknown").astype(str).str.lower()
    df["nationality"] = df["country_of_citizenship"].fillna("Unknown").astype(str)
    df["nation_norm"] = df["nationality"].map(normalize_nationality)
    df["confederation"] = df["nationality"].map(get_confederation)
    df["is_top10_fifa_nation"] = df["nationality"].map(is_top10_fifa_nation).astype(np.int8)
    df["is_turkish_domestic"] = (df["nation_norm"] == "turkey").astype(np.int8)
    df["is_foreign_tr"] = (1 - df["is_turkish_domestic"]).astype(np.int8)
    df = df.drop(columns=["country_of_citizenship"])

    df["player_name_norm"] = df["player_name"].map(normalize_person_name)
    df["season"] = np.int16(season)

    if not causal_backtest_mode:
        # Anchor age to FC25 snapshot (~2024-09-01) solely for entity resolution cross-checking
        df["age_at_fc25_anchor"] = (
            (pd.Timestamp("2024-09-01") - pd.to_datetime(df["date_of_birth"])).dt.days / 365.25
        ).astype(np.float32)

        # Contract remaining strictly anchored to 2025-06-30, clipped [0, 72] months
        exp_dt = pd.to_datetime(df["contract_expiration_date"], errors="coerce")
        months_rem = (exp_dt - cutoff).dt.days / 30.4375
        df["contract_months_remaining"] = months_rem.clip(0.0, 72.0).astype(np.float32)
        df["contract_is_missing"] = df["contract_months_remaining"].isna().astype(np.int8)
        df["contract_under_1yr"] = (
            df["contract_months_remaining"].notna() & (df["contract_months_remaining"] <= 12.0)
        ).astype(np.int8)
        df = df.drop(columns=["contract_expiration_date"])

        df["international_caps"] = (
            pd.to_numeric(df["international_caps"], errors="coerce").fillna(0.0).astype(np.float32)
        )
        df["international_goals"] = (
            pd.to_numeric(df["international_goals"], errors="coerce").fillna(0.0).astype(np.float32)
        )
        df["is_senior_international"] = (df["international_caps"] > 0).astype(np.int8)

        # Build club history sets for RapidFuzz cross-validation
        if transfers is not None:
            hist_map = _build_club_history_lookup(
                games, appearances, players, clubs, transfers, season=season
            )
            df["club_history_set"] = df["player_id"].map(
                lambda pid: hist_map.get(int(pid), set())
            )
        else:
            df["club_history_set"] = df["club_name"].map(
                lambda c: {normalize_club_name(c)} if normalize_club_name(c) else set()
            )

    attrition = {
        "season": season,
        "snapshot_date": cutoff.strftime("%Y-%m-%d"),
        "min_minutes_threshold": min_minutes,
        "players_any_domestic_minutes": int(total_any_minutes_players),
        "players_meeting_minute_threshold": int(n_after_min),
        "excluded_missing_valuation": n_missing_val,
        "excluded_below_50k_floor": n_below_floor,
        "excluded_missing_dob": n_missing_dob,
        "final_cohort_size": int(len(df)),
    }

    return df.reset_index(drop=True), attrition


def add_domain_and_ilp_features(
    df: pd.DataFrame,
    tactical_config: dict[str, Any],
) -> pd.DataFrame:
    """Attach Football Expert league strengths, sub-role age curves, LOO club OVR, & ILP wage."""
    out = df.copy()
    leagues_cfg = tactical_config["leagues"]

    out["league_name"] = out["league_id"].map(lambda c: leagues_cfg[c]["name"])
    out["composite_league_strength"] = out["league_id"].map(
        lambda c: float(leagues_cfg[c]["composite_league_strength"])
    ).astype(np.float32)
    out["uefa_5yr_normalized"] = out["league_id"].map(
        lambda c: float(leagues_cfg[c]["uefa_5yr_normalized"])
    ).astype(np.float32)
    out["stat_translation_mult"] = np.sqrt(out["composite_league_strength"]).astype(np.float32)
    out["is_big5"] = (out["league_id"] != "TR1").astype(np.int8)

    # Sub-role specific peak age & resale cliff from tactical_config.json
    age_cfg = tactical_config["age_valuation_curves"]

    def _peak_and_cliff(pos_group: str, sub_pos: str) -> tuple[float, float]:
        if pos_group == "GK":
            c = age_cfg["GK"]
            return float(c["peak_center"]), float(c["resale_cliff_age"])
        if pos_group == "DEF":
            sr = age_cfg["DEF"]["sub_role_peaks"]
            if sub_pos == "Centre-Back":
                return float(sr["Centre-Back"]["peak_center"]), float(sr["Centre-Back"]["resale_cliff_age"])
            return float(sr["Fullback_Wingback"]["peak_center"]), float(sr["Fullback_Wingback"]["resale_cliff_age"])
        if pos_group == "MID":
            sr = age_cfg["MID"]["sub_role_peaks"]
            if sub_pos == "Defensive Midfield":
                return float(sr["Defensive Midfield"]["peak_center"]), float(sr["Defensive Midfield"]["resale_cliff_age"])
            return float(sr["Central_Attacking_Midfield"]["peak_center"]), float(sr["Central_Attacking_Midfield"]["resale_cliff_age"])
        sr = age_cfg["FWD"]["sub_role_peaks"]
        if sub_pos in {"Left Winger", "Right Winger"}:
            return float(sr["Winger"]["peak_center"]), float(sr["Winger"]["resale_cliff_age"])
        return float(sr["Centre-Forward"]["peak_center"]), float(sr["Centre-Forward"]["resale_cliff_age"])

    peaks = []
    cliffs = []
    for pg, sp in zip(out["position_group"], out["sub_position"]):
        pk, cl = _peak_and_cliff(pg, sp)
        peaks.append(pk)
        cliffs.append(cl)

    peak_arr = np.asarray(peaks, dtype=np.float32)
    cliff_arr = np.asarray(cliffs, dtype=np.float32)
    out["age_from_pos_peak"] = (out["age_at_snapshot"].to_numpy(dtype=np.float32) - peak_arr).astype(np.float32)
    out["age_from_pos_peak_sq"] = (out["age_from_pos_peak"] ** 2).astype(np.float32)
    out["is_past_resale_cliff"] = (
        out["age_at_snapshot"].to_numpy(dtype=np.float32) >= cliff_arr
    ).astype(np.int8)

    # Leave-One-Out Club Mean FC25 OVR (strictly non-monetary club quality!)
    if "ovr" in out.columns:
        club_sum = out.groupby("club_id")["ovr"].transform("sum")
        club_cnt = out.groupby("club_id")["ovr"].transform("count")
        ovr_filled = out["ovr"].fillna(0.0)
        has_ovr = out["ovr"].notna().astype(int)
        loo_sum = club_sum - ovr_filled
        loo_cnt = club_cnt - has_ovr
        league_med_ovr = out.groupby("league_id")["ovr"].transform("median")
        out["club_loo_avg_ovr"] = np.where(
            loo_cnt >= 1, loo_sum / loo_cnt.clip(lower=1), league_med_ovr
        ).astype(np.float32)

    # Auxiliary ILP-Only Gross Annual Wage Estimator (STRICTLY BLACKLISTED FROM ML FEATURES!)
    # Concave scaling reflects real football wage curves: superstars have slightly lower wage/value
    # ratio than depreciating veterans, while U22 prospects earn less per EUR of resale value.
    base_ratio = out["league_id"].map(LEAGUE_WAGE_TO_VALUE_RATIO).astype(float)
    age_wage_mult = np.where(
        out["age_at_snapshot"] <= 21.0,
        0.70,
        np.where(
            out["age_at_snapshot"] <= 24.0,
            0.88,
            np.where(out["age_at_snapshot"] <= 28.5, 1.05, 1.25),
        ),
    )
    raw_wage = (
        base_ratio
        * np.power(out["market_value_eur"], 0.88)
        * np.power(1_000_000.0, 0.12)
        * age_wage_mult
    )
    min_w = out["league_id"].map(LEAGUE_MIN_ANNUAL_WAGE_EUR).astype(float)
    max_w = out["league_id"].map(LEAGUE_MAX_ANNUAL_WAGE_EUR).astype(float)
    out["annual_wage_eur"] = np.round(np.clip(raw_wage, min_w, max_w), -3).astype(np.float64)
    out["wage_source"] = "estimated_uefa_league_tier"

    return out


def _winsor_scaled_0_100(series: pd.Series, q_low: float = 0.02, q_high: float = 0.98) -> pd.Series:
    """Robustly scale a within-position metric to [0, 100] blending winsorized min-max & percentile."""
    s = pd.to_numeric(series, errors="coerce")
    valid = s.dropna()
    if len(valid) < 3 or valid.nunique() <= 1:
        return pd.Series(50.0, index=series.index, dtype=np.float64)

    lo = float(valid.quantile(q_low))
    hi = float(valid.quantile(q_high))
    if hi <= lo:
        lo = float(valid.min())
        hi = float(valid.max())
    clipped = s.clip(lo, hi)
    mm = ((clipped - lo) / max(hi - lo, 1e-9)) * 100.0
    pct = s.rank(pct=True) * 100.0
    # 50/50 blend preserves cardinal elite gaps while preventing outlier compression
    blended = 0.50 * mm + 0.50 * pct
    return blended.fillna(float(blended.median()) if blended.notna().any() else 50.0)


def _mean_cols(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    existing = [c for c in cols if c in df.columns]
    if not existing:
        return pd.Series(np.nan, index=df.index, dtype=np.float64)
    return df[existing].apply(pd.to_numeric, errors="coerce").mean(axis=1)


def compute_performance_scores(
    df: pd.DataFrame,
    tactical_config: dict[str, Any],
) -> pd.DataFrame:
    """Compute Football Expert's `perf_score_0_100` (Tier-1 & calibrated Tier-2) + `perf_score_baseline_xg_xa`.

    Strictly zero market-value leakage: uses ONLY on-pitch stats and independent FC25 ratings.
    """
    out = df.copy()
    perf_cfg = tactical_config["performance_score_spec"]
    t1_weights = perf_cfg["tier1_full_scouting_weights"]
    t2_weights = perf_cfg["tier2_tm_sofifa_fallback_weights"]

    mult = out["stat_translation_mult"].astype(np.float64)
    reliability = (0.85 + 0.15 * (out["minutes_played"] / 2700.0).clip(0.0, 1.0)).astype(
        np.float64
    )

    # Pre-build league-adjusted atomic signals (all zero-leakage)
    inv_ga90_adj = mult / (out["team_goals_against_per90"].fillna(1.4) + 0.25)
    cs_rate_adj = out["clean_sheet_rate"].fillna(0.0) * mult
    ppm_adj = out["team_ppm_with_player"].fillna(1.3) * mult
    avail = out["minutes_availability_share"].fillna(0.5)
    discipline = avail - 0.15 * out["yellow_cards_per90"].fillna(0.0) - 0.80 * out["red_cards_per90"].fillna(0.0)

    goals_adj = out["goals_per90"].fillna(0.0) * mult
    assists_adj = out["assists_per90"].fillna(0.0) * mult
    ga_adj = out["goal_contrib_per90"].fillna(0.0) * mult
    ga_weighted_adj = (0.45 * out["goals_per90"].fillna(0.0) + 0.55 * out["assists_per90"].fillna(0.0)) * mult

    # Scout attribute composites (guaranteed where FC25 matched; falls back to pos median cleanly)
    gk_scout = _mean_cols(
        out, ["gk_diving", "gk_handling", "gk_kicking", "gk_positioning", "gk_reflexes", "ovr"]
    )
    intl_gk_proxy = np.log1p(out["international_caps"].fillna(0.0)) * 12.0 + gk_scout.fillna(
        gk_scout.median() if gk_scout.notna().any() else 70.0
    )
    def_phy_scout = _mean_cols(
        out, ["def_rating", "def_awareness", "interceptions", "standing_tackle", "phy", "ovr"]
    )
    def_pas_scout = _mean_cols(out, ["pas", "short_passing", "long_passing", "ovr"])
    mid_play_scout = _mean_cols(
        out, ["pas", "vision", "short_passing", "long_passing", "ball_control", "dri"]
    )
    mid_eng_scout = _mean_cols(out, ["def_rating", "interceptions", "stamina", "reactions", "ovr"])
    fwd_att_scout = _mean_cols(
        out, ["sho", "finishing", "positioning", "dri", "pac", "ovr"]
    )

    # Tier-1 FBref league-adjusted signals (used where has_fbref == 1)
    psxg_ga_adj = out["gk_psxg_minus_ga_per90"] * mult if "gk_psxg_minus_ga_per90" in out else pd.Series(np.nan, index=out.index)
    save_pct = out["gk_save_pct"] if "gk_save_pct" in out else pd.Series(np.nan, index=out.index)
    gk_sweep_dist = _mean_cols(out, ["gk_opa_per90", "gk_kicking"])
    def_actions_adj = (
        (
            out["tkl_int_per90"].fillna(0.0)
            + 0.7 * out["blocks_per90"].fillna(0.0)
            + 0.35 * out["clr_per90"].fillna(0.0)
            + 0.03 * out["aer_won_pct"].fillna(50.0)
        )
        * mult
    )
    prog_pc_adj = (out["prgp_per90"].fillna(0.0) + out["prgc_per90"].fillna(0.0)) * mult
    def_att_adj = (out["xg_xa_per90"].fillna(out["goal_contrib_per90"])) * mult
    mid_chance_adj = (out["xa_per90"].fillna(0.0) * 3.0 + out["kp_per90"].fillna(0.0)) * mult
    mid_def_adj = (
        out["tkl_int_per90"].fillna(0.0) + 0.5 * out["recov_per90"].fillna(0.0)
    ) * mult
    goal_threat_adj = (0.55 * out["npxg_per90"].fillna(0.0) + 0.45 * out["goals_per90"].fillna(0.0)) * mult
    fwd_create_adj = (0.55 * out["xa_per90"].fillna(0.0) + 0.45 * out["assists_per90"].fillna(0.0)) * mult
    fwd_sca_prgc_adj = (out["sca_per90"].fillna(0.0) + 0.6 * out["prgc_per90"].fillna(0.0)) * mult

    perf_scores = pd.Series(np.nan, index=out.index, dtype=np.float64)
    perf_tiers = pd.Series("tier2_fc25_tm", index=out.index, dtype="object")

    for pos in ("GK", "DEF", "MID", "FWD"):
        mask = out["position_group"] == pos
        if not mask.any():
            continue
        idx = out.index[mask]

        # ---- Build Tier-2 (100% coverage across Big-5 + TR1) ----
        if pos == "GK":
            t2_components = {
                "inv_goals_conceded_per90_adj": inv_ga90_adj.loc[idx],
                "clean_sheet_rate_adj": cs_rate_adj.loc[idx],
                "team_ppm_with_player_adj": ppm_adj.loc[idx],
                "minutes_availability_share": avail.loc[idx],
                "intl_caps_and_gk_rating_proxy": intl_gk_proxy.loc[idx],
            }
            t1_components = {
                "psxg_minus_ga_per90_adj": psxg_ga_adj.loc[idx],
                "save_pct": save_pct.loc[idx],
                "clean_sheet_rate_adj": cs_rate_adj.loc[idx],
                "inv_goals_conceded_per90_adj": inv_ga90_adj.loc[idx],
                "gk_sweeper_and_distribution_rating": gk_sweep_dist.loc[idx],
                "availability_and_intl_caps": (avail.loc[idx] + 0.15 * np.log1p(out.loc[idx, "international_caps"].fillna(0.0))),
            }
        elif pos == "DEF":
            t2_components = {
                "scout_def_phy_composite": def_phy_scout.loc[idx],
                "inv_goals_conceded_per90_adj": inv_ga90_adj.loc[idx],
                "clean_sheet_rate_adj": cs_rate_adj.loc[idx],
                "scout_passing_ovr_composite": def_pas_scout.loc[idx],
                "ga_per90_adj": ga_adj.loc[idx],
                "minutes_availability_and_discipline": discipline.loc[idx],
            }
            t1_components = {
                "defensive_actions_per90_adj": def_actions_adj.loc[idx],
                "inv_team_goals_conceded_per90_adj": inv_ga90_adj.loc[idx],
                "progressive_passing_carrying_per90_adj": prog_pc_adj.loc[idx],
                "scout_def_phy_ovr_composite": def_phy_scout.loc[idx],
                "attacking_contribution_per90_adj": def_att_adj.loc[idx],
                "availability_and_discipline": discipline.loc[idx],
            }
        elif pos == "MID":
            t2_components = {
                "ga_per90_weighted_adj": ga_weighted_adj.loc[idx],
                "scout_playmaking_pas_dri_composite": mid_play_scout.loc[idx],
                "scout_engine_def_stamina_ovr_composite": mid_eng_scout.loc[idx],
                "team_ppm_with_player_adj": ppm_adj.loc[idx],
                "minutes_availability_share": avail.loc[idx],
            }
            t1_components = {
                "progressive_passing_carrying_per90_adj": prog_pc_adj.loc[idx],
                "chance_creation_xa_kp_per90_adj": mid_chance_adj.loc[idx],
                "ball_recovery_pressing_def_per90_adj": mid_def_adj.loc[idx],
                "goal_threat_npxg_goals_per90_adj": goal_threat_adj.loc[idx],
                "scout_pas_dri_vision_ovr_composite": mid_play_scout.loc[idx],
                "availability_and_team_ppm_adj": (0.5 * _winsor_scaled_0_100(avail.loc[idx]) + 0.5 * _winsor_scaled_0_100(ppm_adj.loc[idx])),
            }
        else:  # FWD
            t2_components = {
                "goals_per90_adj": goals_adj.loc[idx],
                "assists_per90_adj": assists_adj.loc[idx],
                "scout_attacking_sho_dri_pac_ovr_composite": fwd_att_scout.loc[idx],
                "team_ppm_with_player_adj": ppm_adj.loc[idx],
                "minutes_availability_share": avail.loc[idx],
            }
            t1_components = {
                "goal_threat_npxg_goals_per90_adj": goal_threat_adj.loc[idx],
                "creativity_xa_assists_per90_adj": fwd_create_adj.loc[idx],
                "sca_and_progressive_carries_per90_adj": fwd_sca_prgc_adj.loc[idx],
                "scout_sho_dri_pac_ovr_composite": fwd_att_scout.loc[idx],
                "availability_and_team_ppm_adj": (0.5 * _winsor_scaled_0_100(avail.loc[idx]) + 0.5 * _winsor_scaled_0_100(ppm_adj.loc[idx])),
            }

        # Compute Tier-2 raw weighted sum across ALL players in position
        t2_raw = pd.Series(0.0, index=idx, dtype=np.float64)
        for comp_name, weight in t2_weights[pos].items():
            t2_raw += float(weight) * _winsor_scaled_0_100(t2_components[comp_name])
        t2_raw = t2_raw * reliability.loc[idx]

        # Compute Tier-1 raw weighted sum on FBref-matched players & anchor-calibrate to Tier-2
        fb_mask = idx[out.loc[idx, "has_fbref"] == 1]
        if pos == "GK":
            # For GKs, require actual FBref keeper stats (save_pct or psxg) to use Tier-1
            fb_mask = idx[
                (out.loc[idx, "has_fbref"] == 1)
                & (out.loc[idx, "gk_save_pct"].notna() | out.loc[idx, "gk_psxg_minus_ga_per90"].notna())
            ]

        final_pos = t2_raw.copy()
        if len(fb_mask) >= 10:
            t1_raw = pd.Series(0.0, index=fb_mask, dtype=np.float64)
            for comp_name, weight in t1_weights[pos].items():
                t1_raw += float(weight) * _winsor_scaled_0_100(t1_components[comp_name].loc[fb_mask])
            t1_raw = t1_raw * reliability.loc[fb_mask]

            # Anchor-calibrate Tier-1 mean & std to Tier-2 on the exact same Big-5 subset
            # so Big-5 (Tier-1) and Süper Lig (Tier-2) share a seamless, discontinuity-free scale!
            t2_ref = t2_raw.loc[fb_mask]
            std_t1 = float(t1_raw.std())
            std_t2 = float(t2_ref.std())
            if std_t1 > 1e-6 and std_t2 > 1e-6:
                t1_cal = (t1_raw - float(t1_raw.mean())) * (std_t2 / std_t1) + float(t2_ref.mean())
            else:
                t1_cal = t1_raw
            final_pos.loc[fb_mask] = t1_cal
            perf_tiers.loc[fb_mask] = "tier1_fbref_fc25_tm"

        # Rescale position distribution smoothly to [15, 98] preserving rank & variance while staying in [0, 100]
        p_lo = float(final_pos.quantile(0.01))
        p_hi = float(final_pos.quantile(0.99))
        if p_hi > p_lo:
            scaled = 15.0 + ((final_pos.clip(p_lo, p_hi) - p_lo) / (p_hi - p_lo)) * 83.0
        else:
            scaled = pd.Series(55.0, index=idx)
        perf_scores.loc[idx] = scaled.clip(0.0, 100.0)

    out["perf_score_0_100"] = perf_scores.round(2).astype(np.float32)
    out["perf_score_tier"] = perf_tiers

    # Proposal Ablation Baseline: global Norm(xG + xA) [0, 100] with G+A/90 fallback for Süper Lig
    xg_xa_raw = out["xg_xa_per90"].copy() if "xg_xa_per90" in out.columns else pd.Series(np.nan, index=out.index)
    out["xg_xa_is_fallback"] = xg_xa_raw.isna().astype(np.int8)
    combined_xg_xa = xg_xa_raw.fillna(out["goal_contrib_per90"]).clip(lower=0.0)
    upper_cap = float(combined_xg_xa.quantile(0.99))
    out["perf_score_baseline_xg_xa"] = (
        (combined_xg_xa.clip(0.0, max(upper_cap, 1e-6)) / max(upper_cap, 1e-6)) * 100.0
    ).round(2).astype(np.float32)

    return out


def build_temporal_backtest_panel(
    games: pd.DataFrame,
    appearances: pd.DataFrame,
    players: pd.DataFrame,
    clubs: pd.DataFrame,
    valuations: pd.DataFrame,
    tactical_config: dict[str, Any],
    seasons: tuple[int, ...] = BACKTEST_SEASONS,
    min_minutes: int = 900,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Build strictly causal multi-season panel (t in [2021, 2022, 2023]) for Moneyball backtesting.

    ZERO 2025/26 static columns (no FC25, no current contract_expiration_date, no international_caps,
    no highest_market_value_in_eur) are included!
    """
    frames: list[pd.DataFrame] = []
    attritions: list[dict[str, Any]] = []
    leagues_cfg = tactical_config["leagues"]
    age_cfg = tactical_config["age_valuation_curves"]

    for t in seasons:
        t0 = pd.Timestamp(f"{t + 1}-06-30")
        df_t, att = build_tm_season_backbone(
            games=games,
            appearances=appearances,
            players=players,
            clubs=clubs,
            valuations=valuations,
            transfers=None,
            season=t,
            snapshot_date=t0,
            min_minutes=min_minutes,
            causal_backtest_mode=True,
        )
        df_t = df_t.rename(
            columns={
                "season": "season_t",
                "market_value_eur": "market_value_t",
                "y_log_value": "y_log_value_t",
                "valuation_date": "valuation_date_t",
            }
        )
        # Add purely exogenous league strength & position age curve features
        df_t["league_name"] = df_t["league_id"].map(lambda c: leagues_cfg[c]["name"])
        df_t["composite_league_strength"] = df_t["league_id"].map(
            lambda c: float(leagues_cfg[c]["composite_league_strength"])
        ).astype(np.float32)
        df_t["uefa_5yr_normalized"] = df_t["league_id"].map(
            lambda c: float(leagues_cfg[c]["uefa_5yr_normalized"])
        ).astype(np.float32)
        df_t["is_big5"] = (df_t["league_id"] != "TR1").astype(np.int8)

        # Position peak distance (time-invariant rules)
        peaks = df_t["position_group"].map(lambda pg: float(age_cfg[pg]["peak_center"])).astype(np.float32)
        cliffs = df_t["position_group"].map(lambda pg: float(age_cfg[pg]["resale_cliff_age"])).astype(np.float32)
        df_t["age_from_pos_peak"] = (df_t["age_at_snapshot"] - peaks).astype(np.float32)
        df_t["age_from_pos_peak_sq"] = (df_t["age_from_pos_peak"] ** 2).astype(np.float32)
        df_t["is_past_resale_cliff"] = (df_t["age_at_snapshot"] >= cliffs).astype(np.int8)

        # Drop current_club_name (2025/26 state) from causal backtest panel!
        df_t = df_t.drop(columns=["current_club_name", "nation_norm"], errors="ignore")

        att["tracked_t1_count"] = int(df_t["has_t1_valuation"].sum())
        att["tracked_t1_rate_pct"] = round(
            100.0 * att["tracked_t1_count"] / max(len(df_t), 1), 2
        )
        attritions.append(att)
        frames.append(df_t)

    panel = pd.concat(frames, ignore_index=True)
    return panel, attritions


def build_case_studies_longitudinal(
    games: pd.DataFrame,
    appearances: pd.DataFrame,
    players: pd.DataFrame,
    clubs: pd.DataFrame,
    valuations: pd.DataFrame,
    fc25_df: pd.DataFrame,
    fbref_df: pd.DataFrame,
    master_500: pd.DataFrame,
) -> pd.DataFrame:
    """Build longitudinal multi-season (2023-24, 2024-25, 2025-26) profiles for Canva Slide 12 cases + peers."""
    # Start with mandatory Canva Slide 12 trio + Beşiktaş Rafa Silva (player_id=238055 pinned explicitly)
    target_ids: dict[int, str] = {
        **CASE_STUDY_PLAYER_IDS,
        238055: "Rafa Silva",
    }

    # Supplement with notable real Süper Lig & Big-5 players present in players.csv.gz
    notable_queries = [
        "Victor Osimhen",
        "Barış Alper Yılmaz",
        "Yunus Akgün",
        "Cole Palmer",
        "Florian Wirtz",
        "Lamine Yamal",
        "Kerem Aktürkoğlu",
    ]
    pl_norm = players[["player_id", "name", "market_value_in_eur"]].copy()
    pl_norm["_n"] = pl_norm["name"].map(normalize_person_name)
    for q in notable_queries:
        qn = normalize_person_name(q)
        m = pl_norm[pl_norm["_n"] == qn].sort_values("market_value_in_eur", ascending=False)
        if not m.empty:
            pid = int(m.iloc[0]["player_id"])
            if pid not in target_ids:
                target_ids[pid] = str(m.iloc[0]["name"])

    club_map = dict(zip(clubs["club_id"], clubs["name"]))
    pl_indexed = players.drop_duplicates("player_id").set_index("player_id")
    m500_ids = set(master_500["player_id"].tolist())
    m900_ids = set(master_500.loc[master_500["minutes_played"] >= 900, "player_id"].tolist())

    # Quick FC25 OVR/face-card lookup for these specific players
    fc25_by_norm = fc25_df.sort_values("ovr", ascending=False).drop_duplicates("fc25_name_norm").set_index("fc25_name_norm")
    fbref_by_norm = fbref_df.sort_values("Min", ascending=False).drop_duplicates("fbref_name_norm").set_index("fbref_name_norm")

    rows: list[dict[str, Any]] = []
    for pid, label_name in target_ids.items():
        if pid not in pl_indexed.index:
            continue
        pinfo = pl_indexed.loc[pid]
        p_norm = normalize_person_name(str(pinfo["name"]))
        dob = pd.to_datetime(pinfo["date_of_birth"], errors="coerce")

        fc_rec = fc25_by_norm.loc[p_norm] if p_norm in fc25_by_norm.index else None
        fb_rec = fbref_by_norm.loc[p_norm] if p_norm in fbref_by_norm.index else None

        p_apps = appearances[appearances["player_id"] == pid].merge(
            games[["game_id", "season", "competition_id", "date"]],
            on="game_id",
            how="inner",
            suffixes=("", "_g"),
        )
        p_vals = valuations[valuations["player_id"] == pid].sort_values("date")

        for s in (2023, 2024, 2025):
            snap = pd.Timestamp(f"{s + 1}-06-30")
            s_apps = p_apps[p_apps["season"] == s]
            comp_col = "competition_id_g" if "competition_id_g" in s_apps.columns else "competition_id"
            dom_apps = s_apps[s_apps[comp_col].isin(TARGET_LEAGUES)]
            euro_apps = s_apps[s_apps[comp_col].isin(UEFA_ALL_GROUP_CODES)]

            dom_min = int(dom_apps["minutes_played"].sum()) if not dom_apps.empty else 0
            dom_g = int(dom_apps["goals"].sum()) if not dom_apps.empty else 0
            dom_a = int(dom_apps["assists"].sum()) if not dom_apps.empty else 0
            dom_matches = int(dom_apps["game_id"].nunique()) if not dom_apps.empty else 0
            euro_min = int(euro_apps["minutes_played"].sum()) if not euro_apps.empty else 0
            euro_g = int(euro_apps["goals"].sum()) if not euro_apps.empty else 0
            euro_a = int(euro_apps["assists"].sum()) if not euro_apps.empty else 0

            if not dom_apps.empty:
                top_club_id = (
                    dom_apps.groupby("player_club_id")["minutes_played"].sum().idxmax()
                )
                season_club = club_map.get(top_club_id, str(pinfo["current_club_name"]))
                season_league = str(
                    dom_apps.groupby(comp_col)["minutes_played"].sum().idxmax()
                )
            elif not s_apps.empty:
                top_club_id = s_apps.groupby("player_club_id")["minutes_played"].sum().idxmax()
                season_club = club_map.get(top_club_id, str(pinfo["current_club_name"]))
                season_league = str(s_apps.groupby(comp_col)["minutes_played"].sum().idxmax())
            else:
                season_club = str(pinfo["current_club_name"])
                season_league = str(pinfo["current_club_domestic_competition_id"])

            v_sub = p_vals[p_vals["date"] <= snap]
            mv_eur = float(v_sub.iloc[-1]["market_value_in_eur"]) if not v_sub.empty else np.nan
            mv_date = v_sub.iloc[-1]["date"].strftime("%Y-%m-%d") if not v_sub.empty else None

            age_s = float((snap - dob).days / 365.25) if pd.notna(dob) else np.nan

            rows.append(
                {
                    "player_id": int(pid),
                    "player_name": str(pinfo["name"]),
                    "is_canva_slide12_case": int(pid in CASE_STUDY_PLAYER_IDS),
                    "season": int(s),
                    "season_label": f"{s}-{str(s + 1)[-2:]}",
                    "club_name": season_club,
                    "league_id": season_league,
                    "position_group": map_tm_position_group(pinfo["position"], pinfo["sub_position"]),
                    "sub_position": str(pinfo["sub_position"]),
                    "age_at_season_end": round(age_s, 2) if pd.notna(age_s) else np.nan,
                    "domestic_matches": dom_matches,
                    "domestic_minutes": dom_min,
                    "domestic_goals": dom_g,
                    "domestic_assists": dom_a,
                    "domestic_ga_per90": round((dom_g + dom_a) * 90.0 / dom_min, 3) if dom_min >= 90 else np.nan,
                    "euro_cup_minutes": euro_min,
                    "euro_cup_goals": euro_g,
                    "euro_cup_assists": euro_a,
                    "market_value_eur": mv_eur,
                    "valuation_date": mv_date,
                    "career_peak_value_eur": float(pinfo["highest_market_value_in_eur"])
                    if pd.notna(pinfo["highest_market_value_in_eur"])
                    else np.nan,
                    "in_primary_900min_2024": int(pid in m900_ids),
                    "in_sensitivity_500min_2024": int(pid in m500_ids),
                    "fc25_ovr": float(fc_rec["ovr"]) if fc_rec is not None else np.nan,
                    "fc25_pac": float(fc_rec["pac"]) if fc_rec is not None else np.nan,
                    "fc25_sho": float(fc_rec["sho"]) if fc_rec is not None else np.nan,
                    "fc25_pas": float(fc_rec["pas"]) if fc_rec is not None else np.nan,
                    "fc25_dri": float(fc_rec["dri"]) if fc_rec is not None else np.nan,
                    "fc25_def": float(fc_rec["def_rating"]) if fc_rec is not None else np.nan,
                    "fc25_phy": float(fc_rec["phy"]) if fc_rec is not None else np.nan,
                    "fbref_2024_xg_per90": float(fb_rec["xg_per90"]) if (s == 2024 and fb_rec is not None) else np.nan,
                    "fbref_2024_xa_per90": float(fb_rec["xa_per90"]) if (s == 2024 and fb_rec is not None) else np.nan,
                    "fbref_2024_prgp_per90": float(fb_rec["prgp_per90"]) if (s == 2024 and fb_rec is not None) else np.nan,
                    "fbref_2024_prgc_per90": float(fb_rec["prgc_per90"]) if (s == 2024 and fb_rec is not None) else np.nan,
                }
            )

    return pd.DataFrame(rows)
