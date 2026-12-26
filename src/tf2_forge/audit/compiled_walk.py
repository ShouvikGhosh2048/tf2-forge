"""Deep compiled BSP walk-graph checks: reinforcement times, walk-only vs jump, and softlocks."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from tf2_forge.studio.bsp import BSP
from tf2_forge.studio.sim import Sim
from tf2_forge.studio.walk import CROUCH, STAND, Walk

ALL_MOVE_KINDS = (0, 1, 2, 3, 4)
WALK_ONLY_KINDS = (0, 1, 3, 4)
MIN_SOFTLOCK_CELLS = 8
MIN_JUMP_ESCAPE_CELLS = 12


def _vec3(v: Any) -> list[float]:
    return [round(float(v[0]), 1), round(float(v[1]), 1), round(float(v[2]), 1)]


def _finite_or_none(v: float) -> float | None:
    if not math.isfinite(v):
        return None
    return round(float(v), 2)


def _entity_aabb(node: Any, models: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    m = node.e.get("model", "")
    if not m.startswith("*"):
        return None
    try:
        idx = int(m[1:])
    except ValueError:
        return None
    if idx < 0 or idx >= len(models):
        return None
    mod = models[idx]
    origin = np.array(node.e.origin, dtype=np.float64) if "origin" in node.e else np.zeros(3, dtype=np.float64)
    return mod["mins"].astype(np.float64) + origin, mod["maxs"].astype(np.float64) + origin


def _team_barriers(w: Walk, sim: Sim, models: np.ndarray) -> dict[str, np.ndarray]:
    """Exclude enemy-only spawn thresholds from the team's route queries."""
    masks = {team: np.zeros(len(w.F), dtype=bool) for team in ("2", "3")}
    for gate in sim.nodes:
        if gate.cls != "func_respawnroomvisualizer" or not gate.alive or not gate.on:
            continue
        if gate.e.get("solid_to_enemies", "1") == "0":
            continue
        rooms = [
            n
            for n in sim.find(gate.e.get("respawnroomname", ""))
            if n.cls == "func_respawnroom" and n.on and n.team in masks
        ]
        bounds = _entity_aabb(gate, models)
        if not rooms or bounds is None:
            continue
        lo, hi = bounds
        # Account for the standing footprint. Keep low passages under a
        # window usable if a crouched player fits.
        inside = (
            (w.x > lo[0] - 24)
            & (w.x < hi[0] + 24)
            & (w.y > lo[1] - 24)
            & (w.y < hi[1] + 24)
            & (w.F + CROUCH > lo[2])
            & (w.F < hi[2])
        )
        for room in rooms:
            masks["3" if room.team == "2" else "2"] |= inside
    return masks


def _exclusion_mask(w: Walk, sim: Sim, models: np.ndarray) -> np.ndarray:
    """Mask of walk nodes inside intentional hazard/teleport/spawn volumes excluded from softlock flags."""
    mask = np.zeros(len(w.F), dtype=bool)
    if not len(w.F):
        return mask
    for n in sim.nodes:
        if not n.alive or not n.on:
            continue
        if n.cls == "trigger_hurt":
            dmg = float(n.e.get("damage", 10) or 10)
            if dmg < 20.0:
                continue
        elif n.cls not in ("trigger_teleport", "func_respawnroom"):
            continue
        aabb = _entity_aabb(n, models)
        if aabb is None:
            continue
        lo, hi = aabb
        # Player hull half-width is 24 HU: touching a trigger_hurt/teleport/respawnroom triggers at 24 HU reach
        pad = 24.0
        inside = (
            (w.x >= lo[0] - pad)
            & (w.x <= hi[0] + pad)
            & (w.y >= lo[1] - pad)
            & (w.y <= hi[1] + pad)
            & (w.F >= lo[2] - 32.0)
            & (w.F <= hi[2] + 16.0)
        )
        mask |= inside
    return mask


def _objective_nodes(
    w: Walk,
    chain: list[Any],
    target_idx: int,
    rail_z_offset: float,
) -> list[int]:
    """Find walkable nodes on or immediately adjacent to the contested checkpoint along the track."""
    candidates: list[int] = []
    # Adjacent path nodes can be hundreds of units away or even behind
    # a wall. Sample a short physical distance on each side of the point.
    target = np.asarray(chain[target_idx].e.origin)
    positions = [target]
    for neighbor in (target_idx - 1, target_idx + 1):
        if 0 <= neighbor < len(chain):
            delta = np.asarray(chain[neighbor].e.origin) - target
            positions.append(target + delta * min(1, 64 / max(1, np.linalg.norm(delta))))
    for ox, oy, oz in positions:
        gz = oz + rail_z_offset
        q = w.node((ox, oy, gz), r=5, below=96, above=48)
        if q >= 0 and q not in candidates:
            candidates.append(q)
    return candidates


def _track_spine_nodes(w: Walk, chain: list[Any], rail_z_offset: float) -> list[int]:
    """Sample walkable nodes along the cart track chain for return-route reachability."""
    out: list[int] = []
    seen: set[int] = set()
    # Stride sampling keeps long 250+ node splines fast while covering every ~64-128 HU
    stride = max(1, len(chain) // 100)
    for idx in range(0, len(chain), stride):
        ox, oy, oz = chain[idx].e.origin
        q = w.node((ox, oy, oz + rail_z_offset), r=5, below=96, above=48)
        if q >= 0 and q not in seen:
            seen.add(q)
            out.append(q)
    if chain:
        ox, oy, oz = chain[-1].e.origin
        q = w.node((ox, oy, oz + rail_z_offset), r=5, below=96, above=48)
        if q >= 0 and q not in seen:
            out.append(q)
    return out


def _solid_geom_signature(sim: Sim) -> tuple[Any, ...]:
    """Hashable signature of solid brush/water entities and solid dynamic props for Walk reuse across stages."""
    sig: list[Any] = []
    for n in sim.nodes:
        m = n.e.get("model", "")
        if m.startswith("*") and n.cls in (
            "func_brush",
            "func_door",
            "func_door_rotating",
            "func_movelinear",
            "func_breakable",
            "func_wall",
            "func_lod",
            "func_detail",
            "func_physbox",
            "func_water_analog",
        ):
            is_solid = sim.solid(n)
            M = sim.matrix(n) if is_solid else None
            t = tuple(round(float(x), 1) for x in M[:3, 3]) if M is not None else None
            r = tuple(round(float(x), 3) for x in M[:3, :3].ravel()) if M is not None else None
            sig.append((n.i, is_solid, n.locked, t, r))
        elif n.cls == "trigger_multiple":
            sig.append((n.i, n.alive, n.on))
        elif n.cls.startswith("prop_dynamic") and n.e.get("solid", "0") == "6":
            vis = sim.visible(n)
            M = sim.matrix(n) if vis else None
            t = tuple(round(float(x), 1) for x in M[:3, 3]) if M is not None else None
            sig.append((n.i, vis, t))
    return tuple(sig)


def analyze_deep_walk(
    bsp: BSP,
    stage_records: list[dict[str, Any]],
    stage_sims: list[Sim],
    chain: list[Any],
    cp_chain_indices: list[int],
    rail_z_offset: float,
    active_spawns_fn: Callable[[Sim], dict[str, list[Any]]],
    fs: Any | None,
    *,
    findings: list[dict[str, Any]],
    limitations: list[str],
) -> dict[str, Any]:
    """Run Walk-graph analysis at each checkpoint and augment stage_records in place."""
    t0 = time.perf_counter()
    models = bsp.models()
    n_stages = len(stage_sims)
    if n_stages == 0:
        return {"enabled": True, "stages_analyzed": 0, "elapsed_s": 0.0}

    limitations.append(
        "Walk routes use sampled hulls, triggered exits and team-specific visualizer bounds. "
        "Complex filters, timing and arbitrary scripts need in-game testing."
    )

    t_cache0 = time.perf_counter()
    cache = Walk.build_static_cache(bsp, props=(fs is not None), fs=fs)
    cache_s = time.perf_counter() - t_cache0

    # Track pickup reachability across ALL analyzed stages (so stage-unlocked pickups are not false positives)
    pickups = [n for n in stage_sims[0].nodes if n.cls.startswith(("item_healthkit_", "item_ammopack_"))]
    pickup_ever_full: dict[int, bool] = {n.i: False for n in pickups}
    pickup_ever_walk: dict[int, bool] = {n.i: False for n in pickups}

    total_softlocks = 0
    total_jump_escapes = 0
    max_nodes = 0
    walk_by_geom: dict[tuple[Any, ...], Walk] = {}
    seen_softlock_keys: set[tuple[int, int, int, str]] = set()
    seen_jump_pocket_keys: set[tuple[int, int, int, str]] = set()

    for si in range(n_stages):
        sim = stage_sims[si]
        rec = stage_records[si]
        stage_label = rec["stage"]
        is_final_stage = si == n_stages - 1

        geom_sig = _solid_geom_signature(sim)
        w = walk_by_geom.get(geom_sig)
        if w is None:
            if len(walk_by_geom) >= 2:
                walk_by_geom.pop(next(iter(walk_by_geom)))
            w = Walk(sim, props=(fs is not None), open_doors=True, fs=fs, static_cache=cache)
            walk_by_geom[geom_sig] = w
        max_nodes = max(max_nodes, len(w.F))

        sp_by_team = active_spawns_fn(sim)
        src_nodes: dict[str, list[int]] = {"2": [], "3": []}
        src_slots = {"2": [], "3": []}
        unwalkable_spawns: list[tuple[str, Any]] = []
        low_headroom_spawns: list[tuple[str, Any, float]] = []

        for team_key in ("2", "3"):
            for sp in sp_by_team.get(team_key, []):
                q = w.node(sp.e.origin, r=2, below=24, above=12)
                if q < 0:
                    unwalkable_spawns.append((team_key, sp))
                    continue
                src_nodes[team_key].append(q)
                src_slots[team_key].append(sp)
                headroom = float(w.C[q] - w.F[q])
                # F already subtracts CROUCH (62 HU); full standing (82 HU) requires C - F >= 20 HU
                if headroom < (STAND - CROUCH) - 1.0:
                    low_headroom_spawns.append((team_key, sp, headroom + CROUCH))

        if unwalkable_spawns:
            first_team, first_sp = unwalkable_spawns[0]
            findings.append(
                {
                    "code": "payload.spawn_unwalkable",
                    "severity": "error",
                    "message": (
                        f"{len(unwalkable_spawns)} active spawn(s) in {stage_label} have no valid walkable floor "
                        f"or are embedded in solid geometry (first: '{first_sp.name or first_sp.cls}' team {first_team})."
                    ),
                    "pos": _vec3(first_sp.e.origin),
                    "subject": first_sp.name or first_sp.cls,
                    "stage": stage_label,
                }
            )
        if low_headroom_spawns:
            first_team, first_sp, clear_h = low_headroom_spawns[0]
            findings.append(
                {
                    "code": "payload.spawn_low_headroom",
                    "severity": "warning",
                    "message": (
                        f"{len(low_headroom_spawns)} active spawn(s) in {stage_label} have insufficient standing "
                        f"headroom ({clear_h:.0f} HU < {STAND} HU; first: '{first_sp.name or first_sp.cls}')."
                    ),
                    "pos": _vec3(first_sp.e.origin),
                    "subject": first_sp.name or first_sp.cls,
                    "stage": stage_label,
                }
            )

        # Full movement & walk-only Dijkstra from BLU and RED spawns
        barriers = _team_barriers(w, sim, models)
        T_blu = w.times(src_nodes["3"], kinds=ALL_MOVE_KINDS, blocked=barriers["3"])
        T_red = w.times(src_nodes["2"], kinds=ALL_MOVE_KINDS, blocked=barriers["2"])
        T_blu_w = w.times(src_nodes["3"], kinds=WALK_ONLY_KINDS, blocked=barriers["3"])
        T_red_w = w.times(src_nodes["2"], kinds=WALK_ONLY_KINDS, blocked=barriers["2"])

        # Contested objective reinforcement times
        cp_idx = cp_chain_indices[si] if si < len(cp_chain_indices) else len(chain) - 1
        obj_nodes = _objective_nodes(w, chain, cp_idx, rail_z_offset)
        cp_pos = chain[cp_idx].e.origin if cp_idx < len(chain) else (0.0, 0.0, 0.0)

        t_blu = min((float(T_blu[q]) for q in obj_nodes), default=math.inf)
        t_red = min((float(T_red[q]) for q in obj_nodes), default=math.inf)
        t_blu_w = min((float(T_blu_w[q]) for q in obj_nodes), default=math.inf)
        t_red_w = min((float(T_red_w[q]) for q in obj_nodes), default=math.inf)

        # A fastest path from a group can hide stranded individual slots.
        for team, label in (("2", "red"), ("3", "blu")):
            to_cp = w.times(obj_nodes, rev=True, blocked=barriers[team])
            unreachable = [sp for q, sp in zip(src_nodes[team], src_slots[team]) if not np.isfinite(to_cp[q])]
            rec[label + "_stranded_slots"] = len(unreachable)
            if 0 < len(unreachable) < len(src_nodes[team]):
                findings.append(
                    {
                        "code": "payload.spawn_isolated",
                        "severity": "warning",
                        "message": f"{len(unreachable)} {label.upper()} spawns lack a route to the point in {stage_label}.",
                        "pos": _vec3(unreachable[0].e.origin),
                        "subject": unreachable[0].name,
                        "stage": stage_label,
                    }
                )

        for team_label, t_full, t_walk in (
            ("BLU", t_blu, t_blu_w),
            ("RED", t_red, t_red_w),
        ):
            if not math.isfinite(t_full):
                findings.append(
                    {
                        "code": "payload.cp_unreachable",
                        "severity": "error",
                        "message": (
                            f"{team_label} active spawns cannot reach contested objective "
                            f"'{rec.get('target_cp') or rec.get('target_path_node')}' in {stage_label}."
                        ),
                        "pos": _vec3(cp_pos),
                        "subject": rec.get("target_cp") or stage_label,
                        "stage": stage_label,
                    }
                )
            elif not math.isfinite(t_walk):
                findings.append(
                    {
                        "code": "payload.cp_requires_jump",
                        "severity": "warning",
                        "message": (
                            f"{team_label} can reach contested objective '{rec.get('target_cp')}' in {stage_label} "
                            f"only by jumping ({t_full:.1f}s with jump; no walk-only route)."
                        ),
                        "pos": _vec3(cp_pos),
                        "subject": rec.get("target_cp") or stage_label,
                        "stage": stage_label,
                    }
                )
            elif t_full > 25.0:
                findings.append(
                    {
                        "code": "payload.reinforcement_time_high",
                        "severity": "warning",
                        "message": (
                            f"{team_label} estimated reinforcement walk time to '{rec.get('target_cp')}' in "
                            f"{stage_label} is high ({t_full:.1f}s at 300 HU/s)."
                        ),
                        "pos": _vec3(cp_pos),
                        "subject": rec.get("target_cp") or stage_label,
                        "stage": stage_label,
                    }
                )

        if is_final_stage and math.isfinite(t_blu) and math.isfinite(t_red) and t_blu < t_red - 1.5:
            findings.append(
                {
                    "code": "payload.finale_spawn_advantage_inverted",
                    "severity": "warning",
                    "message": (
                        f"At final stage ({stage_label}), BLU estimated travel time ({t_blu:.1f}s) is faster "
                        f"than RED ({t_red:.1f}s); defenders normally reinforce closer to finale."
                    ),
                    "pos": _vec3(cp_pos),
                    "subject": rec.get("target_cp") or stage_label,
                    "stage": stage_label,
                }
            )

        # Sampled walk-only vs jump coverage over flat playable space
        reach_full = np.isfinite(np.minimum(T_blu, T_red))
        reach_walk = np.isfinite(np.minimum(T_blu_w, T_red_w))
        flat = w.NZ >= 0.69
        full_cells = int((reach_full & flat).sum())
        walk_cells = int((reach_walk & flat).sum())
        walk_cov_pct = round(100.0 * walk_cells / full_cells, 1) if full_cells > 0 else 0.0

        # Update pickup reachability across stages
        for pk in pickups:
            if pickup_ever_full[pk.i] and pickup_ever_walk[pk.i]:
                continue
            q = w.node(pk.e.origin, r=3, below=64, above=24)
            if q >= 0:
                if reach_full[q]:
                    pickup_ever_full[pk.i] = True
                if reach_walk[q]:
                    pickup_ever_walk[pk.i] = True

        # Return route / softlock check (back to track spine or own active spawn)
        spine = _track_spine_nodes(w, chain, rail_z_offset)
        excluded = _exclusion_mask(w, sim, models)
        softlock_mask = np.zeros_like(flat)
        jump_escape_mask = np.zeros_like(flat)
        for team, forward, walked in (("2", T_red, T_red_w), ("3", T_blu, T_blu_w)):
            return_anchors = list(set(spine + src_nodes[team]))
            back_full = np.isfinite(w.times(return_anchors, kinds=ALL_MOVE_KINDS, rev=True, blocked=barriers[team]))
            back_walk = np.isfinite(w.times(return_anchors, kinds=WALK_ONLY_KINDS, rev=True, blocked=barriers[team]))
            softlock_mask |= np.isfinite(forward) & ~back_full & flat & ~excluded
            jump_escape_mask |= np.isfinite(walked) & ~back_walk & back_full & flat & ~excluded
        softlock_clusters = [c for c in w.clusters(softlock_mask) if c[0] >= MIN_SOFTLOCK_CELLS]

        jump_escape_clusters = [c for c in w.clusters(jump_escape_mask) if c[0] >= MIN_JUMP_ESCAPE_CELLS]

        total_softlocks += len(softlock_clusters)
        total_jump_escapes += len(jump_escape_clusters)

        emitted_soft = 0
        omitted_soft = 0
        for count, (cx, cy), zmin, zmax, support, _ in softlock_clusters:
            key = (round(cx / 64.0), round(cy / 64.0), round(zmin / 32.0), support)
            if key in seen_softlock_keys:
                continue
            seen_softlock_keys.add(key)
            if emitted_soft < 4:
                emitted_soft += 1
                findings.append(
                    {
                        "code": "payload.potential_softlock",
                        "severity": "warning",
                        "message": (
                            f"Potential one-way softlock pocket in {stage_label} ({count} cells, ~{count * 256} sq HU, "
                            f"z={zmin:.0f}..{zmax:.0f}, support '{support}'): reachable from spawns but no walk/jump return "
                            "route to track or spawns."
                        ),
                        "pos": [round(cx, 1), round(cy, 1), round(zmin, 1)],
                        "subject": support,
                        "stage": stage_label,
                    }
                )
            else:
                omitted_soft += 1
        if omitted_soft > 0:
            findings.append(
                {
                    "code": "payload.potential_softlock",
                    "severity": "info",
                    "message": f"{omitted_soft} additional softlock pockets in {stage_label} omitted.",
                    "stage": stage_label,
                }
            )

        big_jump_pockets = [c for c in jump_escape_clusters if c[0] >= 32]
        emitted_jp = 0
        for count, (cx, cy), zmin, zmax, support, _ in big_jump_pockets:
            key = (round(cx / 64.0), round(cy / 64.0), round(zmin / 32.0), support)
            if key in seen_jump_pocket_keys:
                continue
            seen_jump_pocket_keys.add(key)
            if emitted_jp < 2:
                emitted_jp += 1
                findings.append(
                    {
                        "code": "payload.jump_only_return_pocket",
                        "severity": "info",
                        "message": (
                            f"Area in {stage_label} ({count} cells, support '{support}') can be entered by walking "
                            "but requires jumping to return to the track."
                        ),
                        "pos": [round(cx, 1), round(cy, 1), round(zmin, 1)],
                        "subject": support,
                        "stage": stage_label,
                    }
                )

        ratio = round(t_blu / t_red, 2) if (math.isfinite(t_blu) and math.isfinite(t_red) and t_red > 1e-3) else None
        rec.update(
            {
                "walk_analyzed": True,
                "blu_time_s": _finite_or_none(t_blu),
                "red_time_s": _finite_or_none(t_red),
                "blu_walk_only_time_s": _finite_or_none(t_blu_w),
                "red_walk_only_time_s": _finite_or_none(t_red_w),
                "travel_ratio_blu_to_red": ratio,
                "reachable_cells": full_cells,
                "walk_only_coverage_pct": walk_cov_pct,
                "softlock_clusters": len(softlock_clusters),
                "jump_escape_clusters": len(jump_escape_clusters),
            }
        )

    # Pickup reachability findings across all analyzed stages
    unreachable_pickups = [pk for pk in pickups if not pickup_ever_full[pk.i]]
    jump_only_pickups = [pk for pk in pickups if pickup_ever_full[pk.i] and not pickup_ever_walk[pk.i]]
    for pk in unreachable_pickups[:5]:
        findings.append(
            {
                "code": "payload.pickup_unreachable",
                "severity": "warning",
                "message": f"Pickup '{pk.cls}' is unreachable from active spawns across all analyzed stages.",
                "pos": _vec3(pk.e.origin),
                "subject": pk.name or pk.cls,
            }
        )
    if len(unreachable_pickups) > 5:
        findings.append(
            {
                "code": "payload.pickup_unreachable",
                "severity": "info",
                "message": f"{len(unreachable_pickups) - 5} additional unreachable pickups omitted.",
            }
        )

    elapsed = time.perf_counter() - t0
    return {
        "enabled": True,
        "stages_analyzed": n_stages,
        "static_cache_s": round(cache_s, 3),
        "elapsed_s": round(elapsed, 3),
        "max_walk_nodes": max_nodes,
        "pickups_total": len(pickups),
        "pickups_unreachable": len(unreachable_pickups),
        "pickups_jump_only": len(jump_only_pickups),
        "total_softlock_clusters": total_softlocks,
        "total_jump_escape_clusters": total_jump_escapes,
    }
