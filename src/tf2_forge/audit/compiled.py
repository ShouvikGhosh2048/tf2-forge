"""Compiled Source BSP Payload audit built on `tf2_forge.studio` (`BSP`, `Sim`, `Walk`)."""

from __future__ import annotations

import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from tf2_forge.assets import AssetCatalog
from tf2_forge.audit.compiled_clearance import (
    analyze_cart_clearance_and_bed,
    analyze_cart_setup,
    analyze_doors,
    analyze_spline,
)
from tf2_forge.audit.compiled_walk import analyze_deep_walk
from tf2_forge.maps.validate import validate_payload_round_spawns
from tf2_forge.studio.bsp import BSP
from tf2_forge.studio.files import GameFS
from tf2_forge.studio.sim import Sim

_CRITICAL_KILL_CLASSES = {
    "info_player_teamspawn",
    "func_respawnroom",
    "team_train_watcher",
    "team_control_point",
    "team_control_point_master",
    "func_tracktrain",
}


def _vec3(v: Any) -> list[float]:
    return [round(float(v[0]), 1), round(float(v[1]), 1), round(float(v[2]), 1)]


def _to_json_native(obj: Any) -> Any:
    """Recursively coerce values into strict JSON-native Python types (no numpy scalars or NaN/Inf)."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.generic):
        val = obj.item()
        if isinstance(val, float) and not math.isfinite(val):
            return None
        return val
    if isinstance(obj, np.ndarray):
        return [_to_json_native(x) for x in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_json_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_json_native(x) for x in obj]
    return str(obj)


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


def _is_match_summary_spawn(node: Any) -> bool:
    return str(node.e.get("matchsummary", "0") or "0").strip() not in ("", "0")


def _active_spawns_by_team(sim: Sim) -> dict[str, list[Any]]:
    return sim.active_spawns()


def _trace_chain_safely(
    sim: Sim,
    start_name: str,
    *,
    findings: list[dict[str, Any]],
) -> tuple[list[Any], bool]:
    """Trace ordered path_track chain from start_name without crashing on cycles or broken links."""
    start_hits = [n for n in sim.by.get(start_name.lower(), []) if n.cls == "path_track"]
    if not start_hits:
        return [], False
    chain: list[Any] = []
    seen_ids: set[int] = set()
    seen_names: set[str] = set()
    has_cycle = False
    cur = start_hits[0]
    while cur is not None:
        if cur.i in seen_ids:
            has_cycle = True
            findings.append(
                {
                    "code": "payload.track_cycle",
                    "severity": "error",
                    "message": f"Cycle detected in path_track chain revisiting '{cur.name}'.",
                    "pos": _vec3(cur.e.origin),
                    "subject": cur.name,
                }
            )
            break
        seen_ids.add(cur.i)
        if cur.name in seen_names:
            findings.append(
                {
                    "code": "payload.duplicate_path_track_name",
                    "severity": "warning",
                    "message": f"Duplicate path_track targetname '{cur.name}' encountered along the chain.",
                    "pos": _vec3(cur.e.origin),
                    "subject": cur.name,
                }
            )
        seen_names.add(cur.name)
        chain.append(cur)
        nxt_name = cur.e.get("target", "").lower()
        if not nxt_name:
            break
        nxt_hits = [n for n in sim.by.get(nxt_name, []) if n.cls == "path_track"]
        if not nxt_hits:
            findings.append(
                {
                    "code": "payload.track_broken_link",
                    "severity": "error",
                    "message": f"path_track '{cur.name}' points to missing target '{nxt_name}'.",
                    "pos": _vec3(cur.e.origin),
                    "subject": cur.name,
                }
            )
            break
        cur = nxt_hits[0]
    return chain, has_cycle


def _validate_watcher_and_cps(
    sim: Sim,
    *,
    findings: list[dict[str, Any]],
    limitations: list[str],
) -> tuple[Any | None, Any | None, list[Any], list[dict[str, Any]], dict[str, Any], bool]:
    """Validate team_train_watcher, func_tracktrain, ordered path_track chain, and team_control_point refs."""
    watchers = [n for n in sim.nodes if n.cls == "team_train_watcher"]
    enabled_watchers = [w for w in watchers if w.on]
    disabled_watchers = [w for w in watchers if not w.on]

    if disabled_watchers:
        limitations.append(
            f"Map contains {len(disabled_watchers)} StartDisabled team_train_watcher entity(ies) "
            "(likely multi-stage payload); only the initially enabled watcher chain is simulated."
        )

    if not enabled_watchers:
        w0 = watchers[0]
        findings.append(
            {
                "code": "payload.no_enabled_watcher",
                "severity": "error",
                "message": "All team_train_watcher entities have StartDisabled=1; no active payload watcher at round start.",
                "pos": _vec3(w0.e.origin),
                "subject": w0.name or "team_train_watcher",
            }
        )
        return None, None, [], [], {"watcher_count": len(watchers), "enabled_watchers": 0}, False

    if len(enabled_watchers) > 1:
        findings.append(
            {
                "code": "payload.multiple_enabled_watchers",
                "severity": "warning",
                "message": (
                    f"Found {len(enabled_watchers)} enabled team_train_watcher entities at start; "
                    f"auditing first enabled watcher '{enabled_watchers[0].name or 'team_train_watcher'}'."
                ),
                "pos": _vec3(enabled_watchers[0].e.origin),
                "subject": enabled_watchers[0].name or "team_train_watcher",
            }
        )

    watcher = enabled_watchers[0]
    w_name = watcher.name or "team_train_watcher"
    train_name = watcher.e.get("train", "").lower()
    start_name = watcher.e.get("start_node", "").lower()
    goal_name = watcher.e.get("goal_node", "").lower()

    # Validate watcher.train
    train_hits = [n for n in sim.by.get(train_name, []) if n.cls == "func_tracktrain"] if train_name else []
    train_node = train_hits[0] if train_hits else None
    if train_node is None:
        findings.append(
            {
                "code": "payload.watcher_invalid_train",
                "severity": "error",
                "message": f"Watcher '{w_name}' references missing or non-func_tracktrain train '{train_name or '<empty>'}'.",
                "pos": _vec3(watcher.e.origin),
                "subject": w_name,
            }
        )

    # Validate watcher.start_node & goal_node
    start_hits = [n for n in sim.by.get(start_name, []) if n.cls == "path_track"] if start_name else []
    goal_hits = [n for n in sim.by.get(goal_name, []) if n.cls == "path_track"] if goal_name else []
    if not start_hits:
        findings.append(
            {
                "code": "payload.watcher_invalid_start_node",
                "severity": "error",
                "message": f"Watcher '{w_name}' references missing start_node path_track '{start_name or '<empty>'}'.",
                "pos": _vec3(watcher.e.origin),
                "subject": w_name,
            }
        )
    if not goal_hits:
        findings.append(
            {
                "code": "payload.watcher_invalid_goal_node",
                "severity": "error",
                "message": f"Watcher '{w_name}' references missing goal_node path_track '{goal_name or '<empty>'}'.",
                "pos": _vec3(watcher.e.origin),
                "subject": w_name,
            }
        )

    # Trace ordered chain safely
    chain, has_cycle = _trace_chain_safely(sim, start_name, findings=findings) if start_hits else ([], False)
    if start_hits and len(chain) < 2:
        findings.append(
            {
                "code": "payload.track_too_short",
                "severity": "error",
                "message": f"Ordered path_track chain from '{start_name}' has fewer than 2 nodes ({len(chain)}).",
                "pos": _vec3(start_hits[0].e.origin),
                "subject": start_name,
            }
        )

    chain_idx_by_name: dict[str, int] = {}
    for idx, node in enumerate(chain):
        chain_idx_by_name.setdefault(node.name, idx)

    goal_idx = chain_idx_by_name.get(goal_name)
    if goal_hits and chain and goal_idx is None:
        findings.append(
            {
                "code": "payload.goal_node_unreachable",
                "severity": "error",
                "message": f"Watcher goal_node '{goal_name}' is not reachable along the path_track chain from '{start_name}'.",
                "pos": _vec3(goal_hits[0].e.origin),
                "subject": goal_name,
            }
        )

    # Check train.target matches start_node (or lies on chain)
    if train_node is not None and start_name:
        tr_target = train_node.e.get("target", "").lower()
        if not tr_target or tr_target not in chain_idx_by_name:
            findings.append(
                {
                    "code": "payload.train_target_mismatch",
                    "severity": "warning",
                    "message": (
                        f"func_tracktrain '{train_node.name}' first stop target '{tr_target or '<empty>'}' "
                        f"is not on watcher '{w_name}' track chain (expected '{start_name}')."
                    ),
                    "pos": _vec3(train_node.e.origin),
                    "subject": train_node.name,
                }
            )

    # Check orphan path_tracks (exclude chains reachable from any watcher or any func_tracktrain or altpath)
    reachable_pt_ids: set[int] = set()
    seed_names: set[str] = set()
    for w in watchers:
        if w.e.get("start_node"):
            seed_names.add(w.e["start_node"].lower())
    for n in sim.nodes:
        if n.cls == "func_tracktrain" and n.e.get("target"):
            seed_names.add(n.e["target"].lower())
    stack = [pt for nm in seed_names for pt in sim.by.get(nm, []) if pt.cls == "path_track"]
    while stack:
        pt = stack.pop()
        if pt.i in reachable_pt_ids:
            continue
        reachable_pt_ids.add(pt.i)
        for key in ("target", "altpath"):
            tn = pt.e.get(key, "").lower()
            if tn:
                for nxt in sim.by.get(tn, []):
                    if nxt.cls == "path_track" and nxt.i not in reachable_pt_ids:
                        stack.append(nxt)
    all_pts = [n for n in sim.nodes if n.cls == "path_track"]
    orphan_pts = [n for n in all_pts if n.i not in reachable_pt_ids]
    if orphan_pts:
        findings.append(
            {
                "code": "payload.orphan_path_tracks",
                "severity": "info",
                "message": (
                    f"{len(orphan_pts)} path_track entity(ies) are not reachable from any watcher or train "
                    f"(first: '{orphan_pts[0].name or 'unnamed'}')."
                ),
                "pos": _vec3(orphan_pts[0].e.origin),
                "subject": orphan_pts[0].name or "path_track",
            }
        )

    # Validate linked_pathtrack_1..8 and linked_cp_1..8
    checkpoints: list[dict[str, Any]] = []
    seen_cp_names: set[str] = set()
    prev_chain_idx = -1
    for slot in range(1, 9):
        pt_name = watcher.e.get(f"linked_pathtrack_{slot}", "").lower()
        cp_name = watcher.e.get(f"linked_cp_{slot}", "").lower()
        if not pt_name and not cp_name:
            continue
        if bool(pt_name) != bool(cp_name):
            findings.append(
                {
                    "code": "payload.unpaired_checkpoint_link",
                    "severity": "error",
                    "message": (
                        f"Watcher '{w_name}' slot {slot} has unpaired link "
                        f"(linked_pathtrack_{slot}='{pt_name}', linked_cp_{slot}='{cp_name}')."
                    ),
                    "pos": _vec3(watcher.e.origin),
                    "subject": w_name,
                }
            )
            continue

        pt_hits = [n for n in sim.by.get(pt_name, []) if n.cls == "path_track"]
        cp_hits = [n for n in sim.by.get(cp_name, []) if n.cls == "team_control_point"]
        if not pt_hits:
            findings.append(
                {
                    "code": "payload.invalid_linked_pathtrack",
                    "severity": "error",
                    "message": f"Watcher '{w_name}' linked_pathtrack_{slot} '{pt_name}' does not resolve to a path_track.",
                    "pos": _vec3(watcher.e.origin),
                    "subject": pt_name,
                }
            )
        if not cp_hits:
            findings.append(
                {
                    "code": "payload.invalid_linked_cp",
                    "severity": "error",
                    "message": f"Watcher '{w_name}' linked_cp_{slot} '{cp_name}' does not resolve to a team_control_point.",
                    "pos": _vec3(watcher.e.origin),
                    "subject": cp_name,
                }
            )
        if cp_name in seen_cp_names:
            findings.append(
                {
                    "code": "payload.duplicate_linked_cp",
                    "severity": "error",
                    "message": f"Watcher '{w_name}' links team_control_point '{cp_name}' more than once.",
                    "pos": _vec3(cp_hits[0].e.origin) if cp_hits else _vec3(watcher.e.origin),
                    "subject": cp_name,
                }
            )
        seen_cp_names.add(cp_name)

        cidx = chain_idx_by_name.get(pt_name)
        if pt_hits and chain:
            if cidx is None:
                findings.append(
                    {
                        "code": "payload.checkpoint_off_chain",
                        "severity": "error",
                        "message": f"Checkpoint {slot} pathtrack '{pt_name}' is not on the ordered chain from '{start_name}'.",
                        "pos": _vec3(pt_hits[0].e.origin),
                        "subject": pt_name,
                    }
                )
            elif cidx <= prev_chain_idx:
                findings.append(
                    {
                        "code": "payload.checkpoints_out_of_order",
                        "severity": "error",
                        "message": (
                            f"Checkpoint {slot} pathtrack '{pt_name}' (index {cidx}) is not strictly after "
                            f"previous checkpoint (index {prev_chain_idx}) along the track chain."
                        ),
                        "pos": _vec3(pt_hits[0].e.origin),
                        "subject": pt_name,
                    }
                )
            else:
                prev_chain_idx = cidx

        if pt_hits and cp_hits and cidx is not None:
            checkpoints.append(
                {
                    "slot": slot,
                    "path_node": pt_name,
                    "path_index": cidx,
                    "cp_name": cp_name,
                    "cp_node": cp_hits[0],
                    "pt_node": pt_hits[0],
                }
            )

    if not checkpoints:
        findings.append(
            {
                "code": "payload.no_linked_checkpoints",
                "severity": "error",
                "message": f"Watcher '{w_name}' has no valid linked_pathtrack_N / linked_cp_N checkpoint pairs.",
                "pos": _vec3(watcher.e.origin),
                "subject": w_name,
            }
        )
    elif goal_idx is not None:
        last_cp = checkpoints[-1]
        if goal_idx < last_cp["path_index"]:
            findings.append(
                {
                    "code": "payload.goal_before_final_cp",
                    "severity": "error",
                    "message": (
                        f"Watcher goal_node '{goal_name}' (index {goal_idx}) occurs before final linked "
                        f"checkpoint '{last_cp['path_node']}' (index {last_cp['path_index']})."
                    ),
                    "pos": _vec3(goal_hits[0].e.origin),
                    "subject": goal_name,
                }
            )
        elif goal_name != last_cp["path_node"]:
            findings.append(
                {
                    "code": "payload.goal_not_final_cp",
                    "severity": "warning",
                    "message": (
                        f"Watcher goal_node '{goal_name}' does not match final linked checkpoint pathtrack "
                        f"'{last_cp['path_node']}'."
                    ),
                    "pos": _vec3(goal_hits[0].e.origin),
                    "subject": goal_name,
                }
            )

    # Validate team_control_point attributes & cross-references
    all_cps = [n for n in sim.nodes if n.cls == "team_control_point"]
    point_indices: dict[str, str] = {}
    for cp in all_cps:
        pidx = str(cp.e.get("point_index", ""))
        if pidx:
            if pidx in point_indices:
                findings.append(
                    {
                        "code": "payload.duplicate_point_index",
                        "severity": "error",
                        "message": (
                            f"Duplicate team_control_point point_index={pidx} on '{cp.name}' "
                            f"(already used by '{point_indices[pidx]}')."
                        ),
                        "pos": _vec3(cp.e.origin),
                        "subject": cp.name or "team_control_point",
                    }
                )
            else:
                point_indices[pidx] = cp.name or f"cp#{cp.i}"

        if cp.name in seen_cp_names and str(cp.e.get("point_default_owner", "0")) != "2":
            findings.append(
                {
                    "code": "payload.cp_default_owner_not_red",
                    "severity": "warning",
                    "message": (
                        f"Payload control point '{cp.name}' has point_default_owner="
                        f"'{cp.e.get('point_default_owner', '0')}' (expected '2' for RED defender)."
                    ),
                    "pos": _vec3(cp.e.origin),
                    "subject": cp.name,
                }
            )

        for k, v in cp.e.kv:
            kl = k.lower()
            if kl.startswith("team_previouspoint_") and v:
                ref_cps = [n for n in sim.by.get(v.lower(), []) if n.cls == "team_control_point"]
                if not ref_cps:
                    findings.append(
                        {
                            "code": "payload.invalid_previous_point",
                            "severity": "error",
                            "message": f"Control point '{cp.name}' {k}='{v}' does not resolve to a team_control_point.",
                            "pos": _vec3(cp.e.origin),
                            "subject": cp.name,
                        }
                    )

    # Validate team_control_point_round cpr_cp_names
    for diagnostic in validate_payload_round_spawns((n.cls, n.e) for n in sim.nodes):
        findings.append(diagnostic.to_dict())
    for rnd in sim.nodes:
        if rnd.cls == "team_control_point_round" and rnd.e.get("cpr_cp_names"):
            for token in rnd.e["cpr_cp_names"].split():
                if not [n for n in sim.by.get(token.lower(), []) if n.cls == "team_control_point"]:
                    findings.append(
                        {
                            "code": "payload.invalid_round_cp_ref",
                            "severity": "error",
                            "message": (
                                f"team_control_point_round '{rnd.name or 'unnamed'}' cpr_cp_names "
                                f"references missing control point '{token}'."
                            ),
                            "pos": _vec3(rnd.e.origin),
                            "subject": rnd.name or "team_control_point_round",
                        }
                    )

    # Validate trigger_capture_area
    cap_areas = [n for n in sim.nodes if n.cls == "trigger_capture_area"]
    if not cap_areas:
        findings.append(
            {
                "code": "payload.missing_capture_area",
                "severity": "error",
                "message": "No trigger_capture_area entity found in compiled payload map.",
                "subject": w_name,
            }
        )
    else:
        for ca in cap_areas:
            acp = ca.e.get("area_cap_point", "").lower()
            cp_hits = [n for n in sim.by.get(acp, []) if n.cls == "team_control_point"] if acp else []
            if not cp_hits:
                findings.append(
                    {
                        "code": "payload.invalid_capture_area_cp",
                        "severity": "error",
                        "message": (
                            f"trigger_capture_area '{ca.name or 'unnamed'}' area_cap_point "
                            f"'{acp or '<empty>'}' does not resolve to a team_control_point."
                        ),
                        "pos": _vec3(ca.e.origin),
                        "subject": ca.name or "trigger_capture_area",
                    }
                )
            elif checkpoints and acp != checkpoints[0]["cp_name"] and len(cap_areas) == 1:
                findings.append(
                    {
                        "code": "payload.capture_area_initial_cp_mismatch",
                        "severity": "warning",
                        "message": (
                            f"trigger_capture_area '{ca.name or 'unnamed'}' starts targeting '{acp}' "
                            f"instead of first linked checkpoint '{checkpoints[0]['cp_name']}'."
                        ),
                        "pos": _vec3(ca.e.origin),
                        "subject": ca.name or "trigger_capture_area",
                    }
                )

    # Validate team_control_point_master
    masters = [n for n in sim.nodes if n.cls == "team_control_point_master"]
    if not masters:
        findings.append(
            {
                "code": "payload.missing_cp_master",
                "severity": "error",
                "message": "Missing team_control_point_master entity.",
                "subject": w_name,
            }
        )
    else:
        for m in masters:
            restrict = str(m.e.get("cpm_restrict_team_cap_win", "0"))
            if restrict == "0":
                findings.append(
                    {
                        "code": "payload.master_allows_red_instant_win",
                        "severity": "error",
                        "message": (
                            f"team_control_point_master '{m.name or 'unnamed'}' has cpm_restrict_team_cap_win=0; "
                            "RED starts owning all payload points and will immediately win on round start."
                        ),
                        "pos": _vec3(m.e.origin),
                        "subject": m.name or "team_control_point_master",
                    }
                )

    watcher_stats = {
        "name": w_name,
        "watcher_count": len(watchers),
        "enabled_watchers": len(enabled_watchers),
        "train": train_name,
        "start_node": start_name,
        "goal_node": goal_name,
        "checkpoint_count": len(checkpoints),
        "orphan_path_tracks": len(orphan_pts),
    }
    can_simulate = train_node is not None and len(chain) >= 2 and not has_cycle and goal_idx is not None
    return watcher, train_node, chain, checkpoints, watcher_stats, can_simulate


def _audit_spawns_and_rooms_at_stage(
    bsp: BSP,
    sim: Sim,
    stage_label: str,
    *,
    findings: list[dict[str, Any]],
    check_static_refs: bool = False,
) -> dict[str, Any]:
    """Check spawn eligibility, active counts, room consistency, overlaps, and accessories for one stage."""
    models = bsp.models()
    rooms = [n for n in sim.nodes if n.cls == "func_respawnroom" and n.alive]
    room_info: list[tuple[Any, bool, str, np.ndarray, np.ndarray]] = []
    for r in rooms:
        aabb = _entity_aabb(r, models)
        if aabb is None:
            continue
        room_info.append((r, r.on, str(r.team), aabb[0], aabb[1]))

    # Static spawn entity attribute validation (run once on stage 1)
    if check_static_refs:
        for sp in sim.nodes:
            if sp.cls != "info_player_teamspawn" or _is_match_summary_spawn(sp):
                continue
            if str(sp.team) not in ("2", "3"):
                findings.append(
                    {
                        "code": "payload.spawn_invalid_team",
                        "severity": "error",
                        "message": f"info_player_teamspawn '{sp.name or 'unnamed'}' has invalid TeamNum='{sp.team}' (expected 2 or 3).",
                        "pos": _vec3(sp.e.origin),
                        "subject": sp.name or "info_player_teamspawn",
                    }
                )
            assoc = sp.e.get("controlpoint", "").lower()
            if assoc and not [c for c in sim.by.get(assoc, []) if c.cls == "team_control_point"]:
                findings.append(
                    {
                        "code": "payload.spawn_invalid_associated_cp",
                        "severity": "error",
                        "message": (
                            f"info_player_teamspawn '{sp.name or 'unnamed'}' controlpoint "
                            f"'{assoc}' does not resolve to a team_control_point."
                        ),
                        "pos": _vec3(sp.e.origin),
                        "subject": sp.name or "info_player_teamspawn",
                    }
                )

        # Visualizer and resupply reference checks
        room_names = {r.name for r in rooms if r.name}
        for vis in sim.nodes:
            if vis.cls != "func_respawnroomvisualizer":
                continue
            rn = vis.e.get("respawnroomname", "").lower()
            if not rn or rn not in room_names:
                findings.append(
                    {
                        "code": "payload.visualizer_invalid_room",
                        "severity": "error",
                        "message": (
                            f"func_respawnroomvisualizer '{vis.name or 'unnamed'}' references missing "
                            f"respawnroomname '{rn or '<empty>'}'."
                        ),
                        "pos": _vec3(vis.e.origin),
                        "subject": vis.name or "func_respawnroomvisualizer",
                    }
                )

        regens = [n for n in sim.nodes if n.cls == "func_regenerate"]
        for reg in regens:
            am = reg.e.get("associatedmodel", "").lower()
            if am and not sim.by.get(am):
                findings.append(
                    {
                        "code": "payload.resupply_invalid_model",
                        "severity": "warning",
                        "message": (
                            f"func_regenerate '{reg.name or 'unnamed'}' associatedmodel '{am}' does not resolve."
                        ),
                        "pos": _vec3(reg.e.origin),
                        "subject": reg.name or "func_regenerate",
                    }
                )
            raabb = _entity_aabb(reg, models)
            if raabb is not None and room_info:
                ctr = (raabb[0] + raabb[1]) * 0.5
                in_any = any(np.all(ctr >= lo - 24.0) and np.all(ctr <= hi + 24.0) for _, _, _, lo, hi in room_info)
                if not in_any:
                    findings.append(
                        {
                            "code": "payload.resupply_outside_room",
                            "severity": "warning",
                            "message": f"func_regenerate '{reg.name or 'unnamed'}' is outside all func_respawnroom volumes.",
                            "pos": _vec3(ctr),
                            "subject": reg.name or "func_regenerate",
                        }
                    )

    active = _active_spawns_by_team(sim)
    team_labels = {"2": "RED", "3": "BLU"}
    for t_key in ("3", "2"):
        cnt = len(active[t_key])
        if cnt == 0:
            findings.append(
                {
                    "code": "payload.no_active_spawns",
                    "severity": "error",
                    "message": f"Team {team_labels[t_key]} has 0 enabled info_player_teamspawn entities in {stage_label}.",
                    "subject": f"team_{team_labels[t_key].lower()}",
                    "stage": stage_label,
                }
            )
        elif cnt < 12:
            findings.append(
                {
                    "code": "payload.low_spawn_count",
                    "severity": "warning",
                    "message": (
                        f"Team {team_labels[t_key]} has only {cnt} enabled spawns in {stage_label} "
                        "(12+ recommended for 12v12 TF2)."
                    ),
                    "pos": _vec3(active[t_key][0].e.origin),
                    "subject": f"team_{team_labels[t_key].lower()}",
                    "stage": stage_label,
                }
            )

    # Check every active spawn against respawn rooms + same-team overlaps
    outside_list: list[tuple[str, Any]] = []
    wrong_team_list: list[tuple[str, Any, str]] = []
    disabled_room_list: list[tuple[str, Any, str]] = []
    overlap_pairs = 0
    first_overlap: Any = None
    active_rooms_used: dict[str, set[str]] = {"2": set(), "3": set()}

    for t_key in ("3", "2"):
        spawns = active[t_key]
        coords = np.array([sp.e.origin for sp in spawns], dtype=np.float64) if spawns else np.zeros((0, 3))
        for idx, sp in enumerate(spawns):
            o = coords[idx]
            containing = [
                (r, is_on, r_team)
                for r, is_on, r_team, lo, hi in room_info
                if (
                    lo[0] - 4.0 <= o[0] <= hi[0] + 4.0
                    and lo[1] - 4.0 <= o[1] <= hi[1] + 4.0
                    and lo[2] - 8.0 <= o[2] <= hi[2] + 4.0
                )
            ]
            if not containing:
                outside_list.append((t_key, sp))
            else:
                good_active = [r for r, is_on, r_team in containing if is_on and r_team == t_key]
                good_disabled = [r for r, is_on, r_team in containing if (not is_on) and r_team == t_key]
                if good_active:
                    active_rooms_used[t_key].add(good_active[0].name or f"room#{good_active[0].i}")
                elif good_disabled:
                    disabled_room_list.append((t_key, sp, good_disabled[0].name or f"room#{good_disabled[0].i}"))
                else:
                    r0, _, rt0 = containing[0]
                    wrong_team_list.append((t_key, sp, f"{r0.name or 'room'} (team {rt0})"))

            # Pairwise overlap check within same team
            for j in range(idx + 1, len(spawns)):
                dx = abs(o[0] - coords[j, 0])
                dy = abs(o[1] - coords[j, 1])
                dz = abs(o[2] - coords[j, 2])
                if dx < 44.0 and dy < 44.0 and dz < 72.0:
                    overlap_pairs += 1
                    if first_overlap is None:
                        first_overlap = sp

    if outside_list:
        t_key, sp0 = outside_list[0]
        findings.append(
            {
                "code": "payload.spawn_outside_respawnroom",
                "severity": "warning",
                "message": (
                    f"{len(outside_list)} active spawn(s) in {stage_label} are outside all func_respawnroom "
                    f"volumes (first: {team_labels[t_key]} '{sp0.name or sp0.cls}')."
                ),
                "pos": _vec3(sp0.e.origin),
                "subject": sp0.name or sp0.cls,
                "stage": stage_label,
            }
        )
    if wrong_team_list:
        t_key, sp0, rdesc = wrong_team_list[0]
        findings.append(
            {
                "code": "payload.spawn_room_team_mismatch",
                "severity": "error",
                "message": (
                    f"{len(wrong_team_list)} active {team_labels[t_key]} spawn(s) in {stage_label} lie inside "
                    f"an opposite-team func_respawnroom ({rdesc})."
                ),
                "pos": _vec3(sp0.e.origin),
                "subject": sp0.name or sp0.cls,
                "stage": stage_label,
            }
        )
    if disabled_room_list:
        t_key, sp0, rname = disabled_room_list[0]
        findings.append(
            {
                "code": "payload.spawn_in_disabled_room",
                "severity": "warning",
                "message": (
                    f"{len(disabled_room_list)} active {team_labels[t_key]} spawn(s) in {stage_label} lie inside "
                    f"disabled func_respawnroom '{rname}'."
                ),
                "pos": _vec3(sp0.e.origin),
                "subject": rname,
                "stage": stage_label,
            }
        )
    if overlap_pairs:
        findings.append(
            {
                "code": "payload.spawn_overlap",
                "severity": "warning",
                "message": (
                    f"{overlap_pairs} overlapping active same-team spawn pair(s) (< 44 HU XY) in {stage_label}."
                ),
                "pos": _vec3(first_overlap.e.origin),
                "subject": first_overlap.name or "info_player_teamspawn",
                "stage": stage_label,
            }
        )

    return {
        "blu_spawns": len(active["3"]),
        "red_spawns": len(active["2"]),
        "blu_rooms": sorted(active_rooms_used["3"]),
        "red_rooms": sorted(active_rooms_used["2"]),
    }


def _audit_progression_and_resets(
    sim_full: Sim,
    checkpoints: list[dict[str, Any]],
    *,
    findings: list[dict[str, Any]],
    limitations: list[str],
) -> dict[str, Any]:
    """Check full-round capture progression, win triggers, I/O errors, and round-reset assumptions."""
    expected_cps = [cp["cp_name"] for cp in checkpoints]
    actual_cps = [cp_name for _, cp_name in sim_full.captured]

    # Classify Sim problems: real missing targets / stuck cart vs unmodeled Source inputs
    missing_targets: list[str] = []
    unmodeled_inputs: list[str] = []
    stuck_msgs: list[str] = []
    for prob in sim_full.problems:
        if prob.startswith("cart stuck before"):
            stuck_msgs.append(prob)
        elif prob.endswith(": no such entity"):
            missing_targets.append(prob)
        elif " has no input " in prob:
            unmodeled_inputs.append(prob)

    for msg in stuck_msgs:
        findings.append(
            {
                "code": "payload.cart_stuck",
                "severity": "error",
                "message": f"Simulated cart stalled: {msg}.",
                "subject": msg.split()[-1],
            }
        )

    if expected_cps and actual_cps != expected_cps:
        findings.append(
            {
                "code": "payload.capture_sequence_mismatch",
                "severity": "error",
                "message": (
                    f"Simulated capture sequence {actual_cps} does not match watcher linked checkpoints {expected_cps}."
                ),
                "subject": expected_cps[0],
            }
        )

    # BLU win verification: either explicit game_round_win (team 3) OR team_control_point_master owning all CPs
    blu_win_mode = "none"
    if sim_full.won is not None and str(sim_full.won[1]) == "3":
        blu_win_mode = "game_round_win"
    else:
        masters = [n for n in sim_full.nodes if n.cls == "team_control_point_master" and n.alive]
        all_blu_owned = bool(checkpoints) and all(
            any(c.team == "3" for c in sim_full.by.get(cp["cp_name"], []) if c.cls == "team_control_point")
            for cp in checkpoints
        )
        if masters and all_blu_owned and str(masters[0].e.get("cpm_restrict_team_cap_win", "0")) != "3":
            blu_win_mode = "control_point_master"

    if blu_win_mode == "none" and checkpoints:
        findings.append(
            {
                "code": "payload.blu_win_unwired",
                "severity": "error",
                "message": (
                    "Neither game_round_win (TeamNum=3) fired nor did team_control_point_master resolve "
                    "a BLU victory after all checkpoints."
                ),
                "subject": checkpoints[-1]["cp_name"],
            }
        )

    # RED timer win & setup verification
    timers = [n for n in sim_full.nodes if n.cls == "team_round_timer"]
    red_win_wired = False
    setup_len = 0.0
    if not timers:
        findings.append(
            {
                "code": "payload.missing_round_timer",
                "severity": "warning",
                "message": "No team_round_timer entity found; RED defense win timer is missing.",
                "subject": "team_round_timer",
            }
        )
    else:
        for tm in timers:
            setup_len = max(setup_len, float(tm.e.get("setup_length", 0) or 0))
            for out in tm.out:
                if out[0] == "onfinished" and out[2] == "roundwin":
                    for tgt in sim_full.find(out[1]):
                        if tgt.cls == "game_round_win" and str(tgt.e.get("teamnum", "")) == "2":
                            red_win_wired = True
            if float(tm.e.get("setup_length", 0) or 0) > 0 and not any(out[0] == "onsetupfinished" for out in tm.out):
                findings.append(
                    {
                        "code": "payload.setup_finished_no_outputs",
                        "severity": "warning",
                        "message": (
                            f"team_round_timer '{tm.name or 'unnamed'}' has setup_length={tm.e.get('setup_length')}s "
                            "but no OnSetupFinished outputs."
                        ),
                        "pos": _vec3(tm.e.origin),
                        "subject": tm.name or "team_round_timer",
                    }
                )
        if not red_win_wired:
            findings.append(
                {
                    "code": "payload.red_timer_win_missing",
                    "severity": "warning",
                    "message": "No team_round_timer OnFinished -> game_round_win (TeamNum=2).RoundWin output found.",
                    "pos": _vec3(timers[0].e.origin),
                    "subject": timers[0].name or "team_round_timer",
                }
            )

    # Missing I/O targets during simulation
    for prob in missing_targets[:6]:
        findings.append(
            {
                "code": "payload.io_missing_target",
                "severity": "warning",
                "message": f"Simulated I/O output targets missing entity: {prob}.",
                "subject": prob.split("->")[-1].split(".")[0].strip() if "->" in prob else "io",
            }
        )
    if len(missing_targets) > 6:
        findings.append(
            {
                "code": "payload.io_missing_target",
                "severity": "info",
                "message": f"{len(missing_targets) - 6} additional missing I/O target messages omitted.",
            }
        )

    if unmodeled_inputs:
        sample_classes = sorted({p.split("(")[1].split(")")[0] for p in unmodeled_inputs if "(" in p and ")" in p})
        limitations.append(
            f"Sim.INPUTS does not model {len(unmodeled_inputs)} fired Source I/O input(s) "
            f"(entity classes: {', '.join(sample_classes[:8])}); these were logged as unmodeled rather than map errors."
        )

    # Reset assumptions: force_map_reset, Kill on critical entities, logic_auto OnMapSpawn vs OnMultiNewRound
    rwins = [n for n in sim_full.nodes if n.cls == "game_round_win"]
    no_reset_wins = [w for w in rwins if str(w.e.get("force_map_reset", "1")) == "0"]
    mutated_round_state = any(
        inp in ("disablepath", "kill", "killhierarchy", "setteam", "disable") for _, _, _, inp, _ in sim_full.trace
    )
    if no_reset_wins and mutated_round_state:
        findings.append(
            {
                "code": "payload.round_reset_disabled",
                "severity": "warning",
                "message": (
                    f"game_round_win '{no_reset_wins[0].name or 'unnamed'}' has force_map_reset=0 while the round "
                    "mutates path_tracks/spawns/entities; subsequent rounds may inherit stale state."
                ),
                "pos": _vec3(no_reset_wins[0].e.origin),
                "subject": no_reset_wins[0].name or "game_round_win",
            }
        )

    final_cap_t = float(sim_full.captured[-1][0]) if sim_full.captured else math.inf
    for ev_t, src, target, inp, _ in sim_full.trace:
        if inp in ("kill", "killhierarchy"):
            for node in sim_full.by.get(target, []):
                if node.cls not in _CRITICAL_KILL_CLASSES:
                    continue
                # Killing the payload func_tracktrain at/after finale capture is standard Valve explosion behavior
                # as long as round wins reset the map (force_map_reset != 0).
                if node.cls == "func_tracktrain" and not no_reset_wins and float(ev_t) >= final_cap_t - 0.5:
                    continue
                findings.append(
                    {
                        "code": "payload.critical_entity_killed",
                        "severity": "warning",
                        "message": (
                            f"Critical entity '{node.name}' ({node.cls}) receives '{inp}' from '{src}'; "
                            "verify round reset restores it cleanly."
                        ),
                        "pos": _vec3(node.e.origin),
                        "subject": node.name or node.cls,
                    }
                )
                break

    if no_reset_wins:
        for la in sim_full.nodes:
            if la.cls != "logic_auto":
                continue
            has_mapspawn = any(o[0] == "onmapspawn" for o in la.out)
            has_newround = any(o[0] == "onmultinewround" for o in la.out)
            if has_mapspawn and not has_newround:
                findings.append(
                    {
                        "code": "payload.logic_auto_no_round_reset",
                        "severity": "warning",
                        "message": (
                            "logic_auto uses OnMapSpawn without OnMultiNewRound while force_map_reset=0; "
                            "initial round state may not re-apply on rematch."
                        ),
                        "pos": _vec3(la.e.origin),
                        "subject": la.name or "logic_auto",
                    }
                )
                break

    return {
        "setup_length_s": round(setup_len, 1),
        "captured_order": actual_cps,
        "total_push_time_s": round(float(sim_full.captured[-1][0]), 2) if sim_full.captured else 0.0,
        "blu_win_mode": blu_win_mode,
        "red_timer_win_wired": red_win_wired,
        "sim_io_events": len(sim_full.trace),
        "sim_io_missing_targets": len(missing_targets),
        "sim_io_unmodeled_inputs": len(unmodeled_inputs),
    }


def audit_compiled(
    path: Path | str,
    catalog: AssetCatalog | None,
    *,
    deep: bool = False,
) -> dict[str, Any]:
    """Audit a compiled TF2 `.bsp` for Payload entity wiring, cart clearance, stage handoffs, and (optionally) walkability.

    Args:
        path: Path to the compiled `.bsp` file.
        catalog: Mounted `AssetCatalog` used via `GameFS(catalog)` for prop `.phy`/`.mdl` hulls (may be None).
        deep: If True, run sampled `studio.walk.Walk` checks across stages (walk-only vs jump,
            return-route/softlock clusters, pickup reachability, and reinforcement time estimates).

    Returns:
        JSON-native dict containing `findings`, `stats`, `limitations`, and summary flags.
    """
    t0 = time.perf_counter()
    bsp_path = Path(path)
    if not bsp_path.is_file():
        raise FileNotFoundError(f"Compiled BSP not found: {bsp_path}")

    bsp = BSP(str(bsp_path))
    ents = bsp.entities()
    findings: list[dict[str, Any]] = []
    limitations: list[str] = []

    watchers = [e for e in ents if e.cls == "team_train_watcher"]
    if not watchers:
        return _to_json_native(
            {
                "ok": True,
                "map_name": bsp_path.stem,
                "bsp_path": str(bsp_path),
                "is_payload": False,
                "skipped": True,
                "deep": bool(deep),
                "findings": [],
                "stats": {
                    "bsp_version": int(bsp.version),
                    "entity_count": len(ents),
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "finding_counts": {"error": 0, "warning": 0, "info": 0},
                    "stages": [],
                },
                "limitations": ["Non-Payload map (no team_train_watcher entity); compiled Payload audit skipped."],
            }
        )

    fs = GameFS(catalog) if catalog is not None else None
    if fs is None:
        limitations.append("No AssetCatalog provided; static/dynamic prop .phy collision hulls were skipped.")

    # Initial Sim for static validation
    sim0 = Sim(bsp)
    _watcher, train_node, chain, checkpoints, watcher_stats, can_simulate = _validate_watcher_and_cps(
        sim0, findings=findings, limitations=limitations
    )

    track_stats: dict[str, Any] = {}
    cart_stats: dict[str, Any] = {}
    door_stats: dict[str, Any] = {}
    sim_stats: dict[str, Any] = {}
    stage_records: list[dict[str, Any]] = []
    stage_sims: list[Sim] = []
    clearance_stage_sims: list[tuple[str, int, int, Sim]] = []
    local_mins: np.ndarray | None = None
    local_maxs: np.ndarray | None = None
    rail_z_offset = -16.0
    cart_family: set[str] = set()

    if len(chain) >= 2:
        track_stats = analyze_spline(chain, findings=findings)
        track_stats["checkpoint_count"] = len(checkpoints)

    if train_node is not None and len(chain) >= 2:
        cart_stats, local_mins, local_maxs, rail_z_offset, cart_family = analyze_cart_setup(
            bsp, sim0, train_node, chain, findings=findings
        )

    if can_simulate:
        # Build stage Sims:
        # Stage 1: after setup_over() -> attacking CP 1 (nodes 0..cp1_idx)
        # Stage k (k=2..N): after ride(stop_after=cp_{k-1}.path_node) -> attacking CP k
        cp_indices = [cp["path_index"] for cp in checkpoints]
        n_stages = max(1, len(checkpoints))

        try:
            # Stage 1 (post-setup)
            sim_s1 = Sim(bsp)
            timers = [n for n in sim_s1.nodes if n.cls == "team_round_timer"]
            setup_len = max((float(tm.e.get("setup_length", 0) or 0) for tm in timers), default=0.0)
            if setup_len > 0.0:
                # Verify spawns are also valid during pre-setup before doors open
                _audit_spawns_and_rooms_at_stage(bsp, sim_s1, "setup", findings=findings, check_static_refs=False)
            sim_s1.setup_over()
            sim_s1.run(sim_s1.t + 15.0)

            door_stats = analyze_doors(bsp, sim_s1, findings=findings)

            s1_spawns = _audit_spawns_and_rooms_at_stage(
                bsp, sim_s1, "stage_1", findings=findings, check_static_refs=True
            )
            stage_sims.append(sim_s1)
            stage_records.append(
                {
                    "stage": "stage_1",
                    "target_cp": checkpoints[0]["cp_name"] if checkpoints else None,
                    "target_path_node": checkpoints[0]["path_node"] if checkpoints else None,
                    "cart_time_s": 0.0,
                    "captured_cps": [],
                    **s1_spawns,
                }
            )
            seg_end_1 = cp_indices[0] if cp_indices else len(chain) - 1
            clearance_stage_sims.append(("stage_1", 0, seg_end_1, sim_s1))

            # Subsequent stages after each non-final checkpoint via Sim.ride(stop_after=...)
            for k in range(1, n_stages):
                prev_cp = checkpoints[k - 1]
                cur_cp = checkpoints[k]
                stage_label = f"stage_{k + 1}"
                sim_k = Sim(bsp)
                sim_k.setup_over()
                times_k = sim_k.ride(speed=90.0, stop_after=prev_cp["path_node"])
                cart_t = float(times_k[-1][0]) if times_k else 0.0
                sim_k.run(sim_k.t + 25.0)
                sk_spawns = _audit_spawns_and_rooms_at_stage(
                    bsp, sim_k, stage_label, findings=findings, check_static_refs=False
                )
                stage_sims.append(sim_k)
                stage_records.append(
                    {
                        "stage": stage_label,
                        "target_cp": cur_cp["cp_name"],
                        "target_path_node": cur_cp["path_node"],
                        "cart_time_s": round(cart_t, 2),
                        "captured_cps": [c for _, c in sim_k.captured],
                        **sk_spawns,
                    }
                )
                clearance_stage_sims.append((stage_label, prev_cp["path_index"], cur_cp["path_index"], sim_k))

            # Full-round simulation to verify final capture, win condition, and reset assumptions
            sim_full = Sim(bsp)
            sim_full.setup_over()
            sim_full.ride(speed=90.0)
            sim_full.run(sim_full.t + 40.0)
            sim_stats = _audit_progression_and_resets(sim_full, checkpoints, findings=findings, limitations=limitations)

            # Cart clearance & rail/bed support sweep using stage-appropriate world states
            if clearance_stage_sims and local_mins is not None:
                clr_stats = analyze_cart_clearance_and_bed(
                    bsp,
                    clearance_stage_sims,
                    chain,
                    local_mins,
                    local_maxs,
                    rail_z_offset,
                    cart_family,
                    fs,
                    findings=findings,
                )
                cart_stats.update(clr_stats)

        except ValueError as exc:
            findings.append(
                {
                    "code": "payload.sim_io_error",
                    "severity": "error",
                    "message": f"Entity I/O simulation aborted: {exc}",
                    "subject": watcher_stats.get("name", "team_train_watcher"),
                }
            )
    else:
        # Even if chain/train is broken, still audit initial spawns & doors statically
        door_stats = analyze_doors(bsp, sim0, findings=findings)
        s0_spawns = _audit_spawns_and_rooms_at_stage(bsp, sim0, "initial", findings=findings, check_static_refs=True)
        stage_records.append(
            {
                "stage": "initial",
                "target_cp": checkpoints[0]["cp_name"] if checkpoints else None,
                "target_path_node": checkpoints[0]["path_node"] if checkpoints else None,
                "cart_time_s": 0.0,
                "captured_cps": [],
                **s0_spawns,
            }
        )

    # Optional deep Walk-graph checks
    deep_walk_stats: dict[str, Any] = {"enabled": False}
    if deep:
        if stage_sims and len(chain) >= 2:
            cp_indices = [cp["path_index"] for cp in checkpoints]
            deep_walk_stats = analyze_deep_walk(
                bsp,
                stage_records,
                stage_sims,
                chain,
                cp_indices,
                rail_z_offset,
                _active_spawns_by_team,
                fs,
                findings=findings,
                limitations=limitations,
            )
        else:
            limitations.append("Deep walk analysis skipped because payload track/simulation was incomplete.")

    # Explicit approximations & unsupported mechanics
    limitations.append(
        "Entity I/O simulation (Sim) is a discrete event approximation: Source physics ticks, dynamic player "
        "triggers, VScript, and multi-stage team_control_point_round switching are not simulated."
    )
    limitations.append(
        "Cart clearance sweeps a rigid interior lattice derived from func_tracktrain brush bounds along linear "
        "segments between path_track nodes (ignoring wheelbase spline smoothing and dynamic moving hazards)."
    )
    if deep:
        limitations.append(
            "Deep walk analysis uses a 16 HU grid with 48x82 standing / 48x62 crouch hulls, 18 HU steps, 72 HU "
            "crouch-jumps, and 300 HU/s baseline speed; class speed differences, blast jumping, teleporters, "
            "and non-spawn player-triggered doors are approximated or excluded."
        )
    else:
        limitations.append(
            "Fast mode (deep=False) does not build the player-hull walk graph; pass deep=True for walk-only vs "
            "jump reachability, softlock clusters, and reinforcement travel time estimates."
        )

    counts = Counter(f["severity"] for f in findings)
    result = {
        "ok": counts.get("error", 0) == 0,
        "map_name": bsp_path.stem,
        "bsp_path": str(bsp_path),
        "is_payload": True,
        "skipped": False,
        "deep": bool(deep),
        "findings": findings,
        "stats": {
            "bsp_version": int(bsp.version),
            "entity_count": len(ents),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "finding_counts": {
                "error": int(counts.get("error", 0)),
                "warning": int(counts.get("warning", 0)),
                "info": int(counts.get("info", 0)),
            },
            "watcher": watcher_stats,
            "track": track_stats,
            "cart": cart_stats,
            "doors": door_stats,
            "simulation": sim_stats,
            "stages": stage_records,
            "deep_walk": deep_walk_stats,
        },
        "limitations": limitations,
    }
    return _to_json_native(result)
