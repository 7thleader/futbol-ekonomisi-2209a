"""Tactical formations, sub-position compatibility, regulatory presets & mplsoccer coordinates."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.data.config import TACTICAL_CONFIG_PATH


@dataclass(frozen=True)
class TacticalSlot:
    """Single tactical position slot with mplsoccer Opta (x, y) pitch coordinates."""

    slot_id: str
    label: str
    position_group: str
    secondary_position_group: str | None
    preferred_tm_sub_positions: frozenset[str]
    preferred_fc25_positions: frozenset[str]
    pitch_x: float | None
    pitch_y: float | None


@dataclass(frozen=True)
class RoleBucket:
    """Grouped equivalence class of identical slots (eliminates MILP branch-and-bound symmetry)."""

    bucket_id: str
    required_count: int
    slot_ids: tuple[str, ...]
    position_group: str
    allowed_pos_groups: frozenset[str]
    preferred_tm_sub_positions: frozenset[str]
    preferred_fc25_positions: frozenset[str]


@dataclass(frozen=True)
class FormationBlueprint:
    """Complete tactical specification for a formation, 25-man squad, or transfer pack."""

    name: str
    label_tr: str
    squad_size: int
    position_counts: dict[str, int]
    flexible_position_bounds: dict[str, tuple[int, int]]
    slots: tuple[TacticalSlot, ...]
    role_buckets: tuple[RoleBucket, ...]
    pitch_base_formation: str | None = None


# Canonical mapping from TM sub-position targets (25-man squad / transfer packs) to eligible TM + FC25 roles
_SUB_POS_TARGET_ELIGIBILITY: dict[str, tuple[str, frozenset[str], frozenset[str]]] = {
    "Goalkeeper": ("GK", frozenset({"Goalkeeper"}), frozenset({"GK"})),
    "Centre-Back": ("DEF", frozenset({"Centre-Back"}), frozenset({"CB"})),
    "Left-Back": ("DEF", frozenset({"Left-Back"}), frozenset({"LB", "LWB"})),
    "Right-Back": ("DEF", frozenset({"Right-Back"}), frozenset({"RB", "RWB"})),
    "Defensive Midfield": (
        "MID",
        frozenset({"Defensive Midfield", "Central Midfield"}),
        frozenset({"CDM"}),
    ),
    "Central Midfield": (
        "MID",
        frozenset({"Central Midfield", "Defensive Midfield", "Attacking Midfield"}),
        frozenset({"CM"}),
    ),
    "Attacking Midfield": (
        "MID",
        frozenset({"Attacking Midfield", "Central Midfield", "Second Striker"}),
        frozenset({"CAM"}),
    ),
    "Left Winger": (
        "FWD",
        frozenset({"Left Winger", "Left Midfield", "Second Striker"}),
        frozenset({"LW", "LM"}),
    ),
    "Right Winger": (
        "FWD",
        frozenset({"Right Winger", "Right Midfield", "Second Striker"}),
        frozenset({"RW", "RM"}),
    ),
    "Centre-Forward": (
        "FWD",
        frozenset({"Centre-Forward", "Second Striker"}),
        frozenset({"ST", "CF"}),
    ),
}

_CANONICAL_SUB_TO_FC25_EQUIV: dict[str, frozenset[str]] = {
    "GK": frozenset({"GK"}),
    "CB": frozenset({"CB"}),
    "LB": frozenset({"LB", "LWB"}),
    "RB": frozenset({"RB", "RWB"}),
    "DM": frozenset({"CDM"}),
    "CM": frozenset({"CM"}),
    "AM": frozenset({"CAM"}),
    "LW": frozenset({"LW", "LM"}),
    "RW": frozenset({"RW", "RM"}),
    "ST": frozenset({"ST", "CF"}),
}


@lru_cache(maxsize=1)
def get_tactical_config(path: Path = TACTICAL_CONFIG_PATH) -> dict[str, Any]:
    """Load Football Expert's tactical_config.json (cached)."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def list_formations() -> list[str]:
    """Return all supported named formations & squad templates."""
    return list(get_tactical_config()["formations"].keys())


def get_club_archetypes() -> dict[str, Any]:
    """Return realistic Turkish Süper Lig & Big-5 club budget archetypes."""
    return get_tactical_config()["club_budget_archetypes"]


def get_regulatory_preset(preset: str) -> dict[str, Any]:
    """Return TFF / UEFA FSR regulatory preset definition."""
    presets = get_tactical_config()["regulatory_presets"]
    if preset not in presets:
        raise ValueError(f"Unknown regulatory preset '{preset}'. Available: {sorted(presets.keys())}")
    return presets[preset]


def resolve_foreign_limits(
    preset: str,
    squad_size: int,
    override_max_foreign: int | None = None,
    override_max_foreign_over_23: int | None = None,
) -> tuple[int | None, int | None]:
    """Resolve effective (max_foreign, max_foreign_over_23) from preset + optional overrides."""
    if preset == "CUSTOM":
        return override_max_foreign, override_max_foreign_over_23
    if preset == "OPEN_MONEYBALL":
        return override_max_foreign, override_max_foreign_over_23

    cfg = get_regulatory_preset(preset)
    if squad_size >= 18:
        max_f = cfg.get("squad_25_max_foreign")
        min_u23 = int(cfg.get("squad_25_min_u23_foreign_if_over_12", 0))
        max_over23 = (max_f - min_u23) if (max_f is not None and min_u23 > 0) else None
    else:
        # Starting XI or transfer pack
        if preset == "TFF_LEGACY_8_PLUS_3":
            max_f = min(squad_size, int(cfg.get("xi_11_max_foreign_legal", 8)))
            max_over23 = None
        elif preset == "TFF_2025_26_12_PLUS_2":
            # Sustainable XI recommendation (<=9 foreign) + U23 incentive for XI if >= 11
            max_f = min(squad_size, int(cfg.get("xi_11_recommended_max_foreign", 9)))
            max_over23 = None
        elif preset == "TFF_2024_25_STANDARD":
            max_f = min(squad_size, int(cfg.get("xi_11_recommended_max_foreign", 10)))
            max_over23 = None
        else:
            max_f = None
            max_over23 = None

    if override_max_foreign is not None:
        max_f = override_max_foreign
    if override_max_foreign_over_23 is not None:
        max_over23 = override_max_foreign_over_23
    return max_f, max_over23


@lru_cache(maxsize=32)
def get_formation_blueprint(formation: str) -> FormationBlueprint:
    """Build structured FormationBlueprint with grouped symmetry-breaking RoleBuckets."""
    cfg_all = get_tactical_config()["formations"]
    if formation not in cfg_all:
        raise ValueError(f"Unknown formation '{formation}'. Available: {sorted(cfg_all.keys())}")
    fcfg = cfg_all[formation]

    squad_size = int(fcfg["squad_size"])
    pos_counts = {str(k): int(v) for k, v in fcfg["position_counts"].items()}
    raw_bounds = fcfg.get("flexible_position_bounds")
    if raw_bounds:
        flex_bounds = {str(k): (int(v[0]), int(v[1])) for k, v in raw_bounds.items()}
    else:
        flex_bounds = {k: (v, v) for k, v in pos_counts.items()}

    slots: list[TacticalSlot] = []
    buckets_by_sig: dict[tuple, list[TacticalSlot]] = {}

    if "slots" in fcfg:
        for s in fcfg["slots"]:
            slot = TacticalSlot(
                slot_id=str(s["slot_id"]),
                label=str(s["label"]),
                position_group=str(s["position_group"]),
                secondary_position_group=s.get("secondary_position_group"),
                preferred_tm_sub_positions=frozenset(s["preferred_tm_sub_positions"]),
                preferred_fc25_positions=frozenset(s["preferred_fc25_positions"]),
                pitch_x=float(s["x"]),
                pitch_y=float(s["y"]),
            )
            slots.append(slot)
            allowed_pg = (
                frozenset({slot.position_group, slot.secondary_position_group})
                if slot.secondary_position_group
                else frozenset({slot.position_group})
            )
            sig = (
                slot.position_group,
                allowed_pg,
                slot.preferred_tm_sub_positions,
                slot.preferred_fc25_positions,
            )
            buckets_by_sig.setdefault(sig, []).append(slot)
    elif "sub_position_targets" in fcfg:
        for sub_name, cnt in fcfg["sub_position_targets"].items():
            cnt_int = int(cnt)
            pg, tm_set, fc_set = _SUB_POS_TARGET_ELIGIBILITY[sub_name]
            sub_slots: list[TacticalSlot] = []
            for idx in range(1, cnt_int + 1):
                sid = f"{sub_name.replace(' ', '_')}_{idx}"
                slot = TacticalSlot(
                    slot_id=sid,
                    label=sub_name,
                    position_group=pg,
                    secondary_position_group=None,
                    preferred_tm_sub_positions=tm_set,
                    preferred_fc25_positions=fc_set,
                    pitch_x=None,
                    pitch_y=None,
                )
                slots.append(slot)
                sub_slots.append(slot)
            allowed_pg = frozenset({pg})
            sig = (pg, allowed_pg, tm_set, fc_set)
            buckets_by_sig.setdefault(sig, []).extend(sub_slots)

    role_buckets: list[RoleBucket] = []
    for idx, (sig, grp_slots) in enumerate(buckets_by_sig.items()):
        pg, allowed_pg, tm_set, fc_set = sig
        b_id = f"B{idx}_{grp_slots[0].slot_id}"
        role_buckets.append(
            RoleBucket(
                bucket_id=b_id,
                required_count=len(grp_slots),
                slot_ids=tuple(s.slot_id for s in grp_slots),
                position_group=pg,
                allowed_pos_groups=allowed_pg,
                preferred_tm_sub_positions=tm_set,
                preferred_fc25_positions=fc_set,
            )
        )

    return FormationBlueprint(
        name=formation,
        label_tr=str(fcfg.get("label_tr", formation)),
        squad_size=squad_size,
        position_counts=pos_counts,
        flexible_position_bounds=flex_bounds,
        slots=tuple(slots),
        role_buckets=tuple(role_buckets),
        pitch_base_formation=fcfg.get("pitch_rendering_base_formation"),
    )


def player_role_compatibility_score(
    position_group: str,
    sub_position: str,
    canonical_sub_pos: str,
    fc25_position: str | None,
    alternative_positions: str | None,
    target_pos_group: str,
    preferred_tm_subs: frozenset[str],
    preferred_fc25: frozenset[str],
    allowed_pos_groups: frozenset[str] | None = None,
) -> int:
    """Return compatibility tier (0 = ineligible, 3 = primary exact, 2 = FC25 primary, 1 = alt/secondary).

    Enforces strict goalkeeper firewall (GK <-> GK exclusively) and tactical line boundaries
    (preventing defenders from occupying striker/winger slots or non-forwards from taking ST).
    """
    pg = str(position_group or "").upper()
    if target_pos_group == "GK":
        return 3 if pg == "GK" else 0
    if pg == "GK":
        return 0

    # Strict cross-line tactical firewall respecting secondary_position_group where permitted
    permitted = allowed_pos_groups if allowed_pos_groups is not None else frozenset({target_pos_group})
    if pg not in permitted:
        return 0

    sp = str(sub_position or "")
    if sp in preferred_tm_subs:
        return 3

    fc_p = str(fc25_position or "").strip().upper()
    if fc_p and fc_p in preferred_fc25:
        return 2

    canon = str(canonical_sub_pos or "").strip().upper()
    canon_fc = _CANONICAL_SUB_TO_FC25_EQUIV.get(canon, frozenset())
    if canon_fc & preferred_fc25:
        return 2

    alts = {
        tok.strip().upper()
        for tok in str(alternative_positions or "").replace(",", "|").split("|")
        if tok.strip()
    }
    if alts & preferred_fc25:
        return 1

    return 0


def build_bucket_eligibility(
    pool_df: pd.DataFrame,
    blueprint: FormationBlueprint,
) -> dict[str, list[int]]:
    """Map each RoleBucket.bucket_id -> list of eligible integer row indices in pool_df."""
    elig: dict[str, list[int]] = {b.bucket_id: [] for b in blueprint.role_buckets}

    pos_groups = pool_df["position_group"].astype(str).tolist()
    sub_pos = pool_df["sub_position"].astype(str).tolist()
    canon_sub = pool_df["canonical_sub_pos"].astype(str).tolist()
    fc25_pos = (
        pool_df["fc25_position"].fillna("").astype(str).tolist()
        if "fc25_position" in pool_df.columns
        else [""] * len(pool_df)
    )
    alt_pos = (
        pool_df["alternative_positions"].fillna("").astype(str).tolist()
        if "alternative_positions" in pool_df.columns
        else [""] * len(pool_df)
    )

    for i in range(len(pool_df)):
        for b in blueprint.role_buckets:
            score = player_role_compatibility_score(
                position_group=pos_groups[i],
                sub_position=sub_pos[i],
                canonical_sub_pos=canon_sub[i],
                fc25_position=fc25_pos[i],
                alternative_positions=alt_pos[i],
                target_pos_group=b.position_group,
                preferred_tm_subs=b.preferred_tm_sub_positions,
                preferred_fc25=b.preferred_fc25_positions,
                allowed_pos_groups=b.allowed_pos_groups,
            )
            if score > 0:
                elig[b.bucket_id].append(i)
    return elig


def assign_players_to_pitch_slots(
    selected_df: pd.DataFrame,
    blueprint: FormationBlueprint,
    bucket_assignments: dict[int, str] | None = None,
) -> dict[int, tuple[str, str, bool, float | None, float | None]]:
    """Assign selected players deterministically to concrete pitch slots & (x, y) coordinates.

    Returns mapping: player_id -> (slot_id, slot_label, is_starter, pitch_x, pitch_y).
    For 25-man squads, selects the best-fitting starting XI in `pitch_base_formation` (4-2-3-1)
    and assigns the remaining 14 players cleanly to BENCH slots.
    """
    result: dict[int, tuple[str, str, bool, float | None, float | None]] = {}
    if selected_df.empty:
        return result

    # For 11-player formations with direct pitch coordinates
    if blueprint.squad_size == 11 and all(s.pitch_x is not None for s in blueprint.slots):
        return _assign_xi_to_slots(selected_df, blueprint, bucket_assignments)

    # For 25-man squads: render top starting XI on base formation + 14 BENCH slots
    if blueprint.squad_size == 25 and blueprint.pitch_base_formation:
        base_bp = get_formation_blueprint(blueprint.pitch_base_formation)
        # Solve perf-first + compatibility + objective-tiebreaker starting XI assignment among the 25 players
        n_p = len(selected_df)
        n_s = len(base_bp.slots)
        cost_mat = np.full((n_p, n_s), 1e5, dtype=np.float64)
        rows = selected_df.to_dict("records")
        obj_vals = [float(r.get("opt_obj_contrib", 0.0)) for r in rows]
        obj_scale = max((abs(v) for v in obj_vals), default=1.0) or 1.0
        for i, r in enumerate(rows):
            perf_score = float(r.get("perf_score_0_100", 50.0))
            obj_norm = float(r.get("opt_obj_contrib", 0.0)) / obj_scale
            for j, slot in enumerate(base_bp.slots):
                allowed_pg = (
                    frozenset({slot.position_group, slot.secondary_position_group})
                    if slot.secondary_position_group
                    else frozenset({slot.position_group})
                )
                compat = player_role_compatibility_score(
                    r["position_group"],
                    r["sub_position"],
                    r["canonical_sub_pos"],
                    r.get("fc25_position"),
                    r.get("alternative_positions"),
                    slot.position_group,
                    slot.preferred_tm_sub_positions,
                    slot.preferred_fc25_positions,
                    allowed_pos_groups=allowed_pg,
                )
                if compat > 0:
                    # Rank starters primarily by perf_score_0_100, with role fit & objective tiebreaker
                    cost_mat[i, j] = -(perf_score * 1.5 + compat * 8.0 + obj_norm * 4.0)
                elif r["position_group"] == slot.position_group:
                    cost_mat[i, j] = -(perf_score * 0.5 + obj_norm * 2.0)
                elif slot.position_group != "GK" and r["position_group"] != "GK":
                    cost_mat[i, j] = 200.0 - perf_score * 0.2
        row_ind, col_ind = linear_sum_assignment(cost_mat)
        starter_indices = set()
        for r_i, c_j in zip(row_ind, col_ind):
            pid = int(rows[r_i]["player_id"])
            slot = base_bp.slots[c_j]
            result[pid] = (slot.slot_id, slot.label, True, slot.pitch_x, slot.pitch_y)
            starter_indices.add(r_i)
        # Order bench players cleanly by descending performance score (strongest impact subs first)
        bench_rows = sorted(
            [(i, r) for i, r in enumerate(rows) if i not in starter_indices],
            key=lambda pair: (-float(pair[1].get("perf_score_0_100", 0.0)), -float(pair[1].get("opt_obj_contrib", 0.0))),
        )
        for bench_idx, (_, r) in enumerate(bench_rows, start=1):
            pid = int(r["player_id"])
            result[pid] = (
                f"BENCH_{bench_idx:02d}",
                f"Yedek ({r['canonical_sub_pos']})",
                False,
                None,
                None,
            )
        return result

    # Transfer packs or custom squads without 11-slot pitch layout
    slot_lookup = {s.slot_id: s for s in blueprint.slots}
    used_slots: set[str] = set()
    for _, r in selected_df.iterrows():
        pid = int(r["player_id"])
        assigned_sid = None
        if bucket_assignments and pid in bucket_assignments:
            b_id = bucket_assignments[pid]
            for b in blueprint.role_buckets:
                if b.bucket_id == b_id:
                    for sid in b.slot_ids:
                        if sid not in used_slots:
                            assigned_sid = sid
                            break
        if assigned_sid and assigned_sid in slot_lookup:
            used_slots.add(assigned_sid)
            s = slot_lookup[assigned_sid]
            result[pid] = (s.slot_id, s.label, True, s.pitch_x, s.pitch_y)
        else:
            csub = str(r["canonical_sub_pos"])
            result[pid] = (f"SLOT_{csub}_{pid}", csub, True, None, None)
    return result


def _assign_xi_to_slots(
    selected_df: pd.DataFrame,
    blueprint: FormationBlueprint,
    bucket_assignments: dict[int, str] | None,
) -> dict[int, tuple[str, str, bool, float | None, float | None]]:
    """Assign 11 selected players to the formation's 11 pitch slots (foot-aware LCB/RCB placement)."""
    rows = selected_df.to_dict("records")
    n_p = len(rows)
    n_s = len(blueprint.slots)
    slot_to_bucket = {
        sid: b.bucket_id for b in blueprint.role_buckets for sid in b.slot_ids
    }

    cost_mat = np.full((n_p, n_s), 1e4, dtype=np.float64)
    for i, r in enumerate(rows):
        pid = int(r["player_id"])
        foot = str(r.get("foot", "")).lower()
        for j, slot in enumerate(blueprint.slots):
            allowed_pg = (
                frozenset({slot.position_group, slot.secondary_position_group})
                if slot.secondary_position_group
                else frozenset({slot.position_group})
            )
            compat = player_role_compatibility_score(
                r["position_group"],
                r["sub_position"],
                r["canonical_sub_pos"],
                r.get("fc25_position"),
                r.get("alternative_positions"),
                slot.position_group,
                slot.preferred_tm_sub_positions,
                slot.preferred_fc25_positions,
                allowed_pos_groups=allowed_pg,
            )
            bucket_bonus = (
                2.0
                if (bucket_assignments and bucket_assignments.get(pid) == slot_to_bucket.get(slot.slot_id))
                else 0.0
            )
            # Subtle football foot-side preference (left-footed on LCB/LCM/LST, right-footed on RCB/RCM/RST)
            foot_bonus = 0.0
            if slot.slot_id.startswith("L") and foot == "left":
                foot_bonus = 0.5
            elif slot.slot_id.startswith("R") and foot == "right":
                foot_bonus = 0.5

            if compat > 0:
                cost_mat[i, j] = -(compat * 15.0 + bucket_bonus + foot_bonus)
            elif r["position_group"] == slot.position_group:
                cost_mat[i, j] = -(2.0 + bucket_bonus + foot_bonus)
            elif slot.position_group != "GK" and r["position_group"] != "GK":
                cost_mat[i, j] = 100.0 - foot_bonus

    row_ind, col_ind = linear_sum_assignment(cost_mat)
    mapping: dict[int, tuple[str, str, bool, float | None, float | None]] = {}
    for r_i, c_j in zip(row_ind, col_ind):
        pid = int(rows[r_i]["player_id"])
        slot = blueprint.slots[c_j]
        mapping[pid] = (slot.slot_id, slot.label, True, slot.pitch_x, slot.pitch_y)
    return mapping
