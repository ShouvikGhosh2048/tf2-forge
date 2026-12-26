"""Compiled BSP cart path, rail/bed support, hull clearance, and door alignment checks."""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np

from tf2_forge.studio.bsp import BSP
from tf2_forge.studio.files import ASSET_ERRORS
from tf2_forge.studio.sim import Sim
from tf2_forge.studio.walk import Brushes, angle_matrix, phy_pieces

# Contents flags that physically obstruct a func_tracktrain or support rails.
# Deliberately excludes CONTENTS_PLAYERCLIP (0x10000) when not paired with CONTENTS_SOLID (0x1),
# because player clips block players, not payload carts.
CART_SOLID_MASK = 0x1 | 0x2 | 0x8 | 0x4000
BED_SOLID_MASK = 0x1 | 0x2 | 0x8 | 0x4000 | 0x10000

# Known TF2 payload cart models and their expected local yaw (degrees) when parented to a +X func_tracktrain.
KNOWN_CART_MODEL_YAW: dict[str, float] = {
    "models/props_trainyard/bomb_cart.mdl": 180.0,
    "models/props_trainyard/cart_base_separate.mdl": 180.0,
    "models/lilchewchew/lilchewchew_v3.mdl": 0.0,
    "models/lilchewchew/lilchewchew_wheels_v3.mdl": 0.0,
}

_DOOR_CLASSES = {"func_door", "func_door_rotating"}
_OBSTACLE_BRUSH_CLASSES = {
    "func_brush",
    "func_door",
    "func_door_rotating",
    "func_movelinear",
    "func_breakable",
    "func_wall",
    "func_physbox",
}


def _vec3(v: Any) -> list[float]:
    return [round(float(v[0]), 1), round(float(v[1]), 1), round(float(v[2]), 1)]


def _parse_angles(raw: str | None) -> tuple[float, float, float]:
    if not raw:
        return (0.0, 0.0, 0.0)
    parts = raw.split()
    try:
        p = float(parts[0]) if len(parts) > 0 else 0.0
        y = float(parts[1]) if len(parts) > 1 else 0.0
        r = float(parts[2]) if len(parts) > 2 else 0.0
        return (p, y, r)
    except ValueError:
        return (0.0, 0.0, 0.0)


def _angle_diff_deg(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _entity_world_aabb(node: Any, models: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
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


def _is_descendant_of(node: Any, ancestor_names: set[str], by: dict[str, list[Any]]) -> bool:
    cur = node
    seen: set[int] = set()
    while cur is not None and cur.i not in seen:
        seen.add(cur.i)
        if cur.name and cur.name in ancestor_names:
            return True
        if not cur.parent:
            return False
        if cur.parent in ancestor_names:
            return True
        parents = by.get(cur.parent, [])
        cur = parents[0] if parents else None
    return False


def _aabb_overlap(lo1: np.ndarray, hi1: np.ndarray, lo2: np.ndarray, hi2: np.ndarray, pad: float = 0.0) -> bool:
    return bool(np.all(lo1 <= hi2 + pad) and np.all(hi1 >= lo2 - pad))


def analyze_spline(
    chain: list[Any],
    *,
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Analyze track spline smoothness, segment lengths, heading turns, grades, and rollback flags."""
    pts = np.array([n.e.origin for n in chain], dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    horiz = np.hypot(diffs[:, 0], diffs[:, 1])
    headings = np.degrees(np.arctan2(diffs[:, 1], diffs[:, 0]))
    slopes = np.degrees(np.arctan2(diffs[:, 2], np.maximum(horiz, 1e-6)))

    turns = np.abs((np.diff(headings) + 180.0) % 360.0 - 180.0) if len(headings) > 1 else np.zeros(0)
    bends = np.abs(np.diff(slopes)) if len(slopes) > 1 else np.zeros(0)

    # Degenerate zero/near-zero segments
    for i, length in enumerate(seg_lens):
        if length < 2.0:
            findings.append(
                {
                    "code": "payload.track_degenerate_segment",
                    "severity": "warning",
                    "message": (
                        f"Near-zero segment ({length:.1f} HU) between path_track "
                        f"'{chain[i].name}' and '{chain[i + 1].name}'."
                    ),
                    "pos": _vec3(pts[i]),
                    "subject": chain[i].name,
                }
            )

    # Sharp horizontal turns (Valve stock maps are <= ~28 deg; 4-step 90 deg fillets are 22.5 deg)
    sharp_turns: list[tuple[int, float]] = []
    for i, deg in enumerate(turns):
        if seg_lens[i] < 4.0 or seg_lens[i + 1] < 4.0:
            continue
        if deg >= 45.0:
            sharp_turns.append((i + 1, float(deg)))
    for idx, deg in sharp_turns[:6]:
        findings.append(
            {
                "code": "payload.track_sharp_turn",
                "severity": "warning",
                "message": (
                    f"Sharp horizontal turn ({deg:.1f} deg) at path_track '{chain[idx].name}' "
                    "(unsmoothed corner can snap or whip players off the cart)."
                ),
                "pos": _vec3(pts[idx]),
                "subject": chain[idx].name,
            }
        )
    if len(sharp_turns) > 6:
        findings.append(
            {
                "code": "payload.track_sharp_turn",
                "severity": "info",
                "message": f"{len(sharp_turns) - 6} additional sharp horizontal turns (>= 45 deg) omitted.",
                "subject": chain[0].name,
            }
        )

    # Steep grades and vertical pitch bends
    steep_grades = [(i, float(s)) for i, s in enumerate(slopes) if abs(s) > 35.0 and seg_lens[i] >= 8.0]
    for i, s in steep_grades[:4]:
        findings.append(
            {
                "code": "payload.track_steep_grade",
                "severity": "warning",
                "message": (f"Steep track grade ({s:+.1f} deg) from '{chain[i].name}' to '{chain[i + 1].name}'."),
                "pos": _vec3((pts[i] + pts[i + 1]) * 0.5),
                "subject": chain[i].name,
            }
        )

    sharp_bends = [(i + 1, float(b)) for i, b in enumerate(bends) if b > 35.0]
    for idx, b in sharp_bends[:4]:
        findings.append(
            {
                "code": "payload.track_sharp_pitch_bend",
                "severity": "warning",
                "message": (f"Abrupt vertical pitch change ({b:.1f} deg) at path_track '{chain[idx].name}'."),
                "pos": _vec3(pts[idx]),
                "subject": chain[idx].name,
            }
        )

    rollback_up = sum(1 for n in chain if int(float(n.e.get("spawnflags", 0) or 0)) & 32)
    rollback_dn = sum(1 for n in chain if int(float(n.e.get("spawnflags", 0) or 0)) & 64)

    return {
        "node_count": len(chain),
        "total_length": round(float(seg_lens.sum()), 1),
        "min_segment": round(float(seg_lens.min()), 1) if len(seg_lens) else 0.0,
        "max_segment": round(float(seg_lens.max()), 1) if len(seg_lens) else 0.0,
        "max_turn_deg": round(float(turns.max()), 1) if len(turns) else 0.0,
        "max_slope_deg": round(float(np.abs(slopes).max()), 1) if len(slopes) else 0.0,
        "max_pitch_bend_deg": round(float(bends.max()), 1) if len(bends) else 0.0,
        "rollback_uphill_nodes": int(rollback_up),
        "rollback_downhill_nodes": int(rollback_dn),
        "sharp_turn_count": len(sharp_turns),
    }


def analyze_cart_setup(
    bsp: BSP,
    sim: Sim,
    train_node: Any,
    chain: list[Any],
    *,
    findings: list[dict[str, Any]],
) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | None, float, set[str]]:
    """Inspect func_tracktrain hull, orientation, parented cart props, and capture zone attachment.

    Returns (cart_stats, local_mins, local_maxs, rail_z_offset, cart_family_names).
    local_mins/local_maxs are relative to path_track node origin in the train's +X local frame.
    """
    models = bsp.models()
    start_origin = np.array(chain[0].e.origin, dtype=np.float64)
    train_origin = np.array(train_node.e.origin, dtype=np.float64)
    height = float(train_node.e.get("height", 0) or 0)
    orient_type = str(train_node.e.get("orientationtype", "1"))

    if orient_type == "0":
        findings.append(
            {
                "code": "payload.train_orientation_fixed",
                "severity": "warning",
                "message": (
                    f"func_tracktrain '{train_node.name}' has orientationtype=0 (Never); "
                    "cart will not rotate to follow track curves."
                ),
                "pos": _vec3(train_origin),
                "subject": train_node.name,
            }
        )

    # Detect secondary coupled flatbed/platform train if present
    flatbed_node = None
    for n in sim.nodes:
        if n.cls != "func_tracktrain" or n is train_node:
            continue
        if any(tok in n.name for tok in ("flatbed", "platform", "rear", "trailer")):
            flatbed_node = n
            break
    cart_family: set[str] = {train_node.name}
    if flatbed_node is not None and flatbed_node.name:
        cart_family.add(flatbed_node.name)

    # Check brush model of train
    m_str = train_node.e.get("model", "")
    local_mins: np.ndarray | None = None
    local_maxs: np.ndarray | None = None
    hull_size = [0.0, 0.0, 0.0]
    rail_z_offset = -16.0

    if not m_str.startswith("*"):
        findings.append(
            {
                "code": "payload.train_missing_brush_model",
                "severity": "error",
                "message": f"func_tracktrain '{train_node.name}' has no compiled brush model (*N).",
                "pos": _vec3(train_origin),
                "subject": train_node.name,
            }
        )
    else:
        mod_idx = int(m_str[1:])
        if 0 <= mod_idx < len(models):
            mod = models[mod_idx]
            m_mins = mod["mins"].astype(np.float64)
            m_maxs = mod["maxs"].astype(np.float64)
            size = m_maxs - m_mins
            hull_size = [round(float(size[0]), 1), round(float(size[1]), 1), round(float(size[2]), 1)]
            # Local bounds relative to path_track node origin (accounting for train height above track)
            local_mins = np.array([m_mins[0], m_mins[1], m_mins[2] + height], dtype=np.float64)
            local_maxs = np.array([m_maxs[0], m_maxs[1], m_maxs[2] + height], dtype=np.float64)
            rail_z_offset = float((train_origin[2] + m_mins[2]) - start_origin[2])

            # Source func_tracktrain must be authored facing +X: width (Y) > length (X) suggests sideways build.
            if size[0] > 1.0 and size[1] > size[0] * 1.15:
                findings.append(
                    {
                        "code": "payload.train_hull_orientation_risk",
                        "severity": "warning",
                        "message": (
                            f"func_tracktrain '{train_node.name}' brush hull is wider along Y ({size[1]:.0f} HU) "
                            f"than long along X ({size[0]:.0f} HU); Source tracktrains must be authored facing +X."
                        ),
                        "pos": _vec3(train_origin),
                        "subject": train_node.name,
                    }
                )

    # Check initial placement of train relative to start_node
    xy_dist = float(math.hypot(train_origin[0] - start_origin[0], train_origin[1] - start_origin[1]))
    dz_start = abs(float(train_origin[2] - (start_origin[2] + height)))
    if xy_dist > 128.0 or dz_start > 64.0:
        findings.append(
            {
                "code": "payload.train_start_offset_risk",
                "severity": "warning",
                "message": (
                    f"func_tracktrain '{train_node.name}' origin is offset from start_node '{chain[0].name}' "
                    f"by {xy_dist:.0f} HU horizontally and {dz_start:.0f} HU vertically."
                ),
                "pos": _vec3(train_origin),
                "subject": train_node.name,
            }
        )

    # Check cart-parented props (including through intermediate parents)
    cart_props_summary: list[dict[str, Any]] = []
    for n in sim.nodes:
        if not n.cls.startswith("prop_"):
            continue
        if not _is_descendant_of(n, {train_node.name}, sim.by):
            continue
        model_path = n.e.get("model", "").lower().replace("\\", "/")
        p_origin = np.array(n.e.origin, dtype=np.float64)
        pitch, yaw, roll = _parse_angles(n.e.get("angles"))
        rel = p_origin - train_origin
        cart_props_summary.append(
            {
                "name": n.name or os.path.basename(model_path),
                "model": model_path,
                "angles": [round(pitch, 1), round(yaw, 1), round(roll, 1)],
                "offset_from_train": _vec3(rel),
            }
        )
        # Orientation check for known Valve payload cart models
        expected_yaw = KNOWN_CART_MODEL_YAW.get(model_path)
        if expected_yaw is not None:
            diff = _angle_diff_deg(yaw, expected_yaw)
            if diff > 20.0:
                findings.append(
                    {
                        "code": "payload.cart_prop_orientation_risk",
                        "severity": "warning",
                        "message": (
                            f"Cart prop '{n.name or model_path}' ({os.path.basename(model_path)}) has yaw {yaw:.0f} deg, "
                            f"expected ~{expected_yaw:.0f} deg on a +X func_tracktrain."
                        ),
                        "pos": _vec3(p_origin),
                        "subject": n.name or model_path,
                    }
                )
        # Placement sanity check relative to train hull
        if local_mins is not None and local_maxs is not None:
            pad_xy = 144.0
            pad_z = 72.0
            if (
                rel[0] < local_mins[0] - pad_xy
                or rel[0] > local_maxs[0] + pad_xy
                or rel[1] < local_mins[1] - pad_xy
                or rel[1] > local_maxs[1] + pad_xy
                or rel[2] < local_mins[2] - pad_z
                or rel[2] > local_maxs[2] + pad_z
            ):
                findings.append(
                    {
                        "code": "payload.cart_prop_placement_risk",
                        "severity": "warning",
                        "message": (
                            f"Cart prop '{n.name or model_path}' is placed far from func_tracktrain "
                            f"'{train_node.name}' (offset {_vec3(rel)})."
                        ),
                        "pos": _vec3(p_origin),
                        "subject": n.name or model_path,
                    }
                )

    # Check trigger_capture_area attachment / coverage
    cap_areas = [n for n in sim.nodes if n.cls == "trigger_capture_area"]
    for ca in cap_areas:
        if not _is_descendant_of(ca, cart_family, sim.by):
            findings.append(
                {
                    "code": "payload.capture_area_unparented",
                    "severity": "warning",
                    "message": (
                        f"trigger_capture_area '{ca.name or 'unnamed'}' is not parented to cart "
                        f"'{train_node.name}'; verify it moves with the payload."
                    ),
                    "pos": _vec3(ca.e.origin),
                    "subject": ca.name or "trigger_capture_area",
                }
            )
        else:
            aabb = _entity_world_aabb(ca, models)
            if aabb is not None and local_mins is not None and local_maxs is not None:
                t_lo = train_origin + local_mins
                t_hi = train_origin + local_maxs
                if not _aabb_overlap(aabb[0], aabb[1], t_lo, t_hi, pad=192.0):
                    findings.append(
                        {
                            "code": "payload.capture_area_misplaced",
                            "severity": "warning",
                            "message": (
                                f"trigger_capture_area '{ca.name or 'unnamed'}' bounds do not overlap "
                                f"cart '{train_node.name}' at start position."
                            ),
                            "pos": _vec3((aabb[0] + aabb[1]) * 0.5),
                            "subject": ca.name or "trigger_capture_area",
                        }
                    )

    stats = {
        "train_name": train_node.name,
        "flatbed_name": flatbed_node.name if flatbed_node is not None else None,
        "hull_size": hull_size,
        "rail_z_offset": round(float(rail_z_offset), 1),
        "cart_props": cart_props_summary,
    }
    return stats, local_mins, local_maxs, rail_z_offset, cart_family


def _brush_planes_from_bsp(
    B: Brushes,
    brush_idx: int,
    origin: np.ndarray,
    M: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Extract (aabb_lo, aabb_hi, normals, dists) directly from BSP brushsides/planes without ConvexHull."""
    v = B.verts(brush_idx)
    if v is None:
        return None
    b = B.b[brush_idx]
    s = B.s[b["firstside"] : b["firstside"] + b["numsides"]]
    s = s[s["bevel"] == 0]
    if len(s) < 4:
        return None
    N = B.p["n"][s["planenum"]].astype(np.float64)
    D = B.p["d"][s["planenum"]].astype(np.float64)

    if v[0] == "box":
        lo_v, hi_v = v[1], v[2]
        pts = np.array(
            [
                [(lo_v, hi_v)[a][0], (lo_v, hi_v)[g][1], (lo_v, hi_v)[h][2]]
                for a in (0, 1)
                for g in (0, 1)
                for h in (0, 1)
            ],
            dtype=np.float64,
        )
    else:
        pts = v[1].astype(np.float64)

    # Apply entity origin shift
    if np.any(origin):
        pts = pts + origin
        D = D + N @ origin

    # Apply Sim rigid transform matrix M (rotation + translation)
    if M is not None:
        R = M[:3, :3]
        t = M[:3, 3]
        pts = pts @ R.T + t
        N = N @ R.T
        D = D + N @ t

    return pts.min(0), pts.max(0), N, D


def _convex_planes_from_points(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract unique outward half-space planes (N, D) from a small 3D convex point cloud."""
    if len(pts) < 4:
        return None
    from scipy.spatial import ConvexHull, QhullError

    try:
        eq = ConvexHull(pts).equations
    except (ValueError, QhullError):
        return None
    eq = np.unique(np.round(eq, 5), axis=0)
    return eq[:, :3], -eq[:, 3]


def _collect_static_solids(
    bsp: BSP,
    B: Brushes,
    fs: Any | None,
    track_lo: np.ndarray,
    track_hi: np.ndarray,
) -> tuple[
    list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]],
    list[tuple[np.ndarray, np.ndarray, np.ndarray]],
]:
    """Collect world brushes + solid static props near the track bounding box, plus displacement grids for bed checks."""
    solids: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]] = []
    zero = np.zeros(3, dtype=np.float64)

    # World brushes overlapping track corridor
    for i in B.of_model(0):
        c = int(B.b[i]["contents"])
        if not (c & CART_SOLID_MASK):
            continue
        v = B.verts(i)
        if v is None:
            continue
        v_lo = v[1] if v[0] == "box" else v[1].min(0)
        v_hi = v[2] if v[0] == "box" else v[1].max(0)
        if not _aabb_overlap(v_lo, v_hi, track_lo, track_hi):
            continue
        bp = _brush_planes_from_bsp(B, i, zero, None)
        if bp is not None:
            lo, hi, N, D = bp
            ctr = (lo + hi) * 0.5
            solids.append((lo, hi, N, D, f"world brush ({ctr[0]:.0f},{ctr[1]:.0f},{ctr[2]:.0f})"))

    # Solid static props overlapping track corridor (using .phy convex pieces when catalog/fs available)
    if fs is not None:
        phy_cache: dict[str, list[np.ndarray]] = {}
        _, props = bsp.static_props()
        for p in props:
            if p["solid"] != 6:
                continue
            o = np.array(p["origin"], dtype=np.float64)
            if not _aabb_overlap(o - 320.0, o + 320.0, track_lo, track_hi):
                continue
            m = p["model"].lower().replace("\\", "/")
            if m not in phy_cache:
                f = m[:-4] + ".phy"
                try:
                    phy_cache[m] = phy_pieces(fs.read(f)) if f in fs else []
                except ASSET_ERRORS:
                    phy_cache[m] = []
            pieces = phy_cache[m]
            if not pieces:
                continue
            R = angle_matrix(*p["angles"])
            base_name = os.path.basename(m)[:-4]
            for q in pieces:
                wq = q @ R.T + o
                q_lo, q_hi = wq.min(0), wq.max(0)
                if not _aabb_overlap(q_lo, q_hi, track_lo, track_hi):
                    continue
                pl = _convex_planes_from_points(wq)
                if pl is not None:
                    solids.append((q_lo, q_hi, pl[0], pl[1], f"prop:{base_name} ({o[0]:.0f},{o[1]:.0f},{o[2]:.0f})"))

    # Displacements overlapping track corridor (used for bed support check)
    xy_pad = 64.0
    xy_bounds = (
        (float(track_lo[0]) - xy_pad, float(track_lo[1]) - xy_pad),
        (float(track_hi[0]) + xy_pad, float(track_hi[1]) + xy_pad),
    )
    disp_grids: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for W, dlo, dhi in bsp.displacement_grids(xy_bounds=xy_bounds):
        if _aabb_overlap(dlo, dhi, track_lo, track_hi):
            disp_grids.append((W, dlo, dhi))

    return solids, disp_grids


def _point_in_tri_xy_z(x: float, y: float, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float | None:
    v0x, v0y = float(b[0] - a[0]), float(b[1] - a[1])
    v1x, v1y = float(c[0] - a[0]), float(c[1] - a[1])
    denom = v0x * v1y - v1x * v0y
    if abs(denom) < 1e-8:
        return None
    px, py = x - float(a[0]), y - float(a[1])
    inv = 1.0 / denom
    u = (px * v1y - v1x * py) * inv
    v = (v0x * py - px * v0y) * inv
    if u >= -1e-4 and v >= -1e-4 and (u + v) <= 1.0 + 1e-4:
        return float(a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]))
    return None


def _disp_grid_z_at(W: np.ndarray, x: float, y: float) -> float | None:
    """Return highest exact displaced triangle Z at `(x, y)` inside vertex grid `W` of shape `(n, n, 3)`."""
    n = W.shape[0]
    best: float | None = None
    for r in range(n - 1):
        for c in range(n - 1):
            p00 = W[r, c]
            p10 = W[r + 1, c]
            p11 = W[r + 1, c + 1]
            p01 = W[r, c + 1]
            if x < min(p00[0], p10[0], p11[0], p01[0]) - 0.1 or x > max(p00[0], p10[0], p11[0], p01[0]) + 0.1:
                continue
            if y < min(p00[1], p10[1], p11[1], p01[1]) - 0.1 or y > max(p00[1], p10[1], p11[1], p01[1]) + 0.1:
                continue
            tris = ((p00, p10, p11), (p00, p11, p01)) if ((r + c) & 1) == 0 else ((p00, p10, p01), (p01, p10, p11))
            for ta, tb, tc in tris:
                z = _point_in_tri_xy_z(x, y, ta, tb, tc)
                if z is not None and (best is None or z > best):
                    best = z
    return best


def _collect_dynamic_solids(
    sim: Sim,
    B: Brushes,
    cart_family: set[str],
    track_lo: np.ndarray,
    track_hi: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]]:
    """Collect solid non-cart brush entities in a given Sim stage state."""
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]] = []
    for n in sim.nodes:
        if n.cls not in _OBSTACLE_BRUSH_CLASSES or not sim.solid(n):
            continue
        m = n.e.get("model", "")
        if not m.startswith("*"):
            continue
        if _is_descendant_of(n, cart_family, sim.by):
            continue
        origin = np.array(n.e.origin, dtype=np.float64) if "origin" in n.e else np.zeros(3, dtype=np.float64)
        M = sim.matrix(n)
        for i in B.of_model(int(m[1:])):
            c = int(B.b[i]["contents"])
            if not (c & CART_SOLID_MASK):
                continue
            bp = _brush_planes_from_bsp(B, i, origin, M)
            if bp is not None and _aabb_overlap(bp[0], bp[1], track_lo, track_hi):
                out.append((*bp, n.name or n.cls))
    return out


def analyze_cart_clearance_and_bed(
    bsp: BSP,
    stage_sims: list[tuple[str, int, int, Sim]],
    chain: list[Any],
    local_mins: np.ndarray | None,
    local_maxs: np.ndarray | None,
    rail_z_offset: float,
    cart_family: set[str],
    fs: Any | None,
    *,
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Sweep the compiled cart hull along the track chain and verify bed support beneath the rails.

    `stage_sims` is a list of `(stage_label, start_node_idx, end_node_idx, sim_state)` tuples so
    each segment of track is checked against the world state when the cart actually traverses it
    (e.g., setup gates open, drawbridges lowered, finale doors opened).
    """
    if local_mins is None or local_maxs is None or len(chain) < 2:
        return {"clearance_hits": 0, "bed_missing_nodes": 0}

    pts = np.array([n.e.origin for n in chain], dtype=np.float64)
    # Trim hull slightly inward on X/Y and above rail level on Z to avoid false positives on
    # railbeds, sleepers, shallow ramps, and flush doorways.
    x_lo = float(local_mins[0]) + 4.0
    x_hi = float(local_maxs[0]) - 4.0
    y_lo = float(local_mins[1]) + 3.0
    y_hi = float(local_maxs[1]) - 3.0
    z_lo = float(local_mins[2]) + 14.0
    z_hi = float(local_maxs[2]) - 2.0
    if x_hi <= x_lo or y_hi <= y_lo or z_hi <= z_lo:
        return {"clearance_hits": 0, "bed_missing_nodes": 0}

    hull_radius = max(abs(x_lo), abs(x_hi), abs(y_lo), abs(y_hi), abs(z_lo), abs(z_hi)) + 64.0
    track_lo = pts.min(0) - hull_radius
    track_hi = pts.max(0) + hull_radius

    B = Brushes(bsp)
    static_solids, disp_grids = _collect_static_solids(bsp, B, fs, track_lo, track_hi)

    # Identify trigger_hurt volumes near the finale so intentional death pits don't trigger bed warnings
    models = bsp.models()
    hurt_aabbs: list[tuple[np.ndarray, np.ndarray]] = []
    if stage_sims:
        for n in stage_sims[0][3].nodes:
            if n.cls == "trigger_hurt":
                aabb = _entity_world_aabb(n, models)
                if aabb is not None:
                    hurt_aabbs.append(aabb)

    # Compact interior lattice for the cart hull (fast, accurate)
    nx = max(4, min(10, int((x_hi - x_lo) // 18) + 2))
    ny = max(3, min(6, int((y_hi - y_lo) // 16) + 2))
    nz = max(3, min(5, int((z_hi - z_lo) // 20) + 2))
    lattice = np.stack(
        np.meshgrid(
            np.linspace(x_lo, x_hi, nx),
            np.linspace(y_lo, y_hi, ny),
            np.linspace(z_lo, z_hi, nz),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)

    hits: dict[str, dict[str, Any]] = {}
    missing_bed_nodes: list[tuple[str, np.ndarray, str]] = []
    bed_checked = 0

    for stage_label, idx_start, idx_end, sim in stage_sims:
        dyn_solids = _collect_dynamic_solids(sim, B, cart_family, track_lo, track_hi)
        solids = static_solids + dyn_solids
        if solids:
            LO = np.array([s[0] for s in solids], dtype=np.float64)
            HI = np.array([s[1] for s in solids], dtype=np.float64)
        else:
            LO = np.zeros((0, 3), dtype=np.float64)
            HI = np.zeros((0, 3), dtype=np.float64)

        seg_start = max(0, idx_start)
        seg_end = min(len(chain) - 1, idx_end)
        for i in range(seg_start, seg_end):
            p0, p1 = pts[i], pts[i + 1]
            d = p1 - p0
            L = float(np.linalg.norm(d))
            if L < 1e-3:
                continue
            yaw = math.degrees(math.atan2(d[1], d[0]))
            pitch = -math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
            R = angle_matrix(pitch, yaw, 0.0)
            rot_lat = lattice @ R.T

            # Skip clearance sampling on the very final drop segment if inside a death pit trigger_hurt
            in_final_pit = (i >= len(chain) - 2) and any(
                _aabb_overlap(p1 - 48.0, p1 + 48.0, hlo, hhi) for hlo, hhi in hurt_aabbs
            )
            if not in_final_pit and len(solids):
                steps = max(1, math.ceil(L / 32.0))
                for st in range(steps):
                    frac = st / steps
                    pos = p0 + d * frac
                    X = rot_lat + pos
                    x_min, x_max = X.min(0), X.max(0)
                    cand = np.nonzero((LO < x_max).all(1) & (HI > x_min).all(1))[0]
                    for j in cand:
                        _s_lo, _s_hi, s_N, s_D, label = solids[j]
                        # Require >= 2.0 HU penetration inside convex solid to avoid grazing false positives
                        inside = (X @ s_N.T <= s_D - 2.0).all(1)
                        if inside.any():
                            hit_pts = X[inside]
                            rel_z = float(hit_pts[:, 2].max() - (pos[2] + rail_z_offset))
                            # Ignore tiny floor/ramp grazes near the rail surface
                            if rel_z < 24.0:
                                continue
                            rec = hits.get(label)
                            if rec is None:
                                hits[label] = {
                                    "first_node": chain[i].name,
                                    "last_node": chain[i].name,
                                    "stage": stage_label,
                                    "samples": int(inside.sum()),
                                    "max_rel_z": rel_z,
                                    "pos": hit_pts.mean(0),
                                }
                            else:
                                rec["last_node"] = chain[i].name
                                rec["samples"] += int(inside.sum())
                                rec["max_rel_z"] = max(rec["max_rel_z"], rel_z)

            # Bed/rail support check at node i (skip final 2 nodes if over a death pit)
            if i < len(chain) - 2 or not in_final_pit:
                bed_checked += 1
                bed_z = p0[2] + rail_z_offset
                probe_lo = np.array([p0[0] - 28.0, p0[1] - 28.0, bed_z - 56.0], dtype=np.float64)
                probe_hi = np.array([p0[0] + 28.0, p0[1] + 28.0, bed_z + 12.0], dtype=np.float64)
                has_bed = bool(solids) and ((LO <= probe_hi).all(1) & (HI >= probe_lo).all(1)).any()
                if not has_bed and disp_grids:
                    px0, py0 = float(p0[0]), float(p0[1])
                    for W, dlo, dhi in disp_grids:
                        if not _aabb_overlap(probe_lo, probe_hi, dlo, dhi):
                            continue
                        for sx, sy in (
                            (px0, py0),
                            (px0 - 20.0, py0),
                            (px0 + 20.0, py0),
                            (px0, py0 - 20.0),
                            (px0, py0 + 20.0),
                        ):
                            dz = _disp_grid_z_at(W, sx, sy)
                            if dz is not None and (bed_z - 56.0) <= dz <= (bed_z + 18.0):
                                has_bed = True
                                break
                        if has_bed:
                            break
                if not has_bed:
                    missing_bed_nodes.append((chain[i].name, p0, stage_label))

    # Emit clearance risk warnings (capped for readability)
    sorted_hits = sorted(hits.items(), key=lambda kv: -kv[1]["samples"])
    for label, rec in sorted_hits[:10]:
        findings.append(
            {
                "code": "payload.cart_clearance_risk",
                "severity": "warning",
                "message": (
                    f"Cart hull clearance risk against {label} between '{rec['first_node']}' and "
                    f"'{rec['last_node']}' ({rec['samples']} sample hits, up to {rec['max_rel_z']:.0f} HU above rail)."
                ),
                "pos": _vec3(rec["pos"]),
                "subject": label,
                "stage": rec["stage"],
            }
        )
    if len(sorted_hits) > 10:
        findings.append(
            {
                "code": "payload.cart_clearance_risk",
                "severity": "info",
                "message": f"{len(sorted_hits) - 10} additional cart clearance risk objects omitted.",
            }
        )

    # Emit missing bed support warnings (grouped cleanly)
    if missing_bed_nodes:
        first_name, first_pos, first_stage = missing_bed_nodes[0]
        names_preview = ", ".join(nm for nm, _, _ in missing_bed_nodes[:5])
        suffix = f" (+{len(missing_bed_nodes) - 5} more)" if len(missing_bed_nodes) > 5 else ""
        findings.append(
            {
                "code": "payload.track_missing_bed_support",
                "severity": "warning",
                "message": (
                    f"{len(missing_bed_nodes)} of {bed_checked} path_track nodes have no solid ground/bridge "
                    f"within 56 HU below rail level ({names_preview}{suffix})."
                ),
                "pos": _vec3(first_pos),
                "subject": first_name,
                "stage": first_stage,
            }
        )

    return {
        "clearance_hits": len(sorted_hits),
        "bed_checked_nodes": bed_checked,
        "bed_missing_nodes": len(missing_bed_nodes),
    }


def analyze_doors(
    bsp: BSP,
    sim_post_setup: Sim,
    *,
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check func_door / func_door_rotating travel, setup-gate clearance, and trigger alignment."""
    models = bsp.models()
    doors = [n for n in sim_post_setup.nodes if n.cls in _DOOR_CLASSES]
    rooms = [n for n in sim_post_setup.nodes if n.cls == "func_respawnroom"]
    room_aabbs = [(r, aabb) for r in rooms if (aabb := _entity_world_aabb(r, models)) is not None]

    # Collect which doors receive open/toggle from triggers, timers, or any entity
    open_sources: dict[str, list[Any]] = {}
    setup_gate_names: set[str] = set()
    for src in sim_post_setup.nodes:
        for out in src.out:
            evt, tgt, inp = out[0], out[1], out[2]
            if inp not in ("open", "toggle"):
                continue
            matched = sim_post_setup.find(tgt)
            for m in matched:
                if m.cls in _DOOR_CLASSES:
                    open_sources.setdefault(m.name, []).append(src)
                    if src.cls == "team_round_timer" and evt == "onsetupfinished":
                        setup_gate_names.add(m.name)

    checked = 0
    misaligned = 0
    for d in doors:
        aabb = _entity_world_aabb(d, models)
        if aabb is None:
            continue
        checked += 1
        ctr = (aabb[0] + aabb[1]) * 0.5

        # 1. Zero or negative travel distance on linear func_door
        if d.cls == "func_door":
            travel = float(sim_post_setup.travel(d))
            if travel <= 1.0:
                misaligned += 1
                findings.append(
                    {
                        "code": "payload.door_zero_travel",
                        "severity": "warning",
                        "message": (
                            f"func_door '{d.name or 'unnamed'}' has non-positive travel distance ({travel:.1f} HU); "
                            "check movedir and lip."
                        ),
                        "pos": _vec3(ctr),
                        "subject": d.name or "func_door",
                    }
                )
            elif d.name in setup_gate_names and sim_post_setup.fraction(d) > 0.5:
                # Verify setup gate actually clears at least half of its closed doorway when opened
                M = sim_post_setup.matrix(d)
                shift_v = M[:3, 3] if M is not None else np.zeros(3)
                open_lo = aabb[0] + shift_v
                open_hi = aabb[1] + shift_v
                ov = np.maximum(0.0, np.minimum(aabb[1], open_hi) - np.maximum(aabb[0], open_lo))
                orig_sz = np.maximum(aabb[1] - aabb[0], 1e-3)
                overlap_ratio = float(np.prod(ov) / np.prod(orig_sz))
                if overlap_ratio > 0.35:
                    misaligned += 1
                    findings.append(
                        {
                            "code": "payload.door_misaligned",
                            "severity": "warning",
                            "message": (
                                f"Setup gate '{d.name}' still overlaps {overlap_ratio * 100:.0f}% of its closed "
                                "doorway after opening (check movedir/lip)."
                            ),
                            "pos": _vec3(ctr),
                            "subject": d.name,
                            "stage": "stage_1",
                        }
                    )

        # 2. Check trigger_multiple spatial alignment with targeted door
        sources = open_sources.get(d.name, [])
        trig_sources = [s for s in sources if s.cls == "trigger_multiple"]
        if trig_sources:
            near_any = False
            for tr in trig_sources:
                tr_aabb = _entity_world_aabb(tr, models)
                if tr_aabb is None:
                    near_any = True
                    break
                if _aabb_overlap(aabb[0], aabb[1], tr_aabb[0], tr_aabb[1], pad=96.0):
                    near_any = True
                    break
            if not near_any:
                misaligned += 1
                findings.append(
                    {
                        "code": "payload.door_trigger_misaligned",
                        "severity": "warning",
                        "message": (
                            f"Door '{d.name}' is triggered by trigger_multiple(s) that do not overlap "
                            "or sit adjacent to the door brush (> 96 HU away)."
                        ),
                        "pos": _vec3(ctr),
                        "subject": d.name,
                    }
                )
        elif not sources:
            # Only warn about untriggered doors if adjacent to a respawn room (likely intended spawn door)
            # and not touch-opened (spawnflag 1024 = Touch Opens, or default func_door without spawnflag 256 "Use Opens"?)
            # In Source func_door, default without spawnflag 256/2048 can open on touch unless locked; flag only if locked or near spawn room with no touch.
            sf = int(float(d.e.get("spawnflags", 0) or 0))
            starts_locked = bool(sf & 2048) or d.e.get("spawnflags", "0") == "2048"
            near_room = any(_aabb_overlap(aabb[0], aabb[1], rlo, rhi, pad=64.0) for _, (rlo, rhi) in room_aabbs)
            if near_room and starts_locked:
                misaligned += 1
                findings.append(
                    {
                        "code": "payload.door_untriggered",
                        "severity": "warning",
                        "message": (
                            f"Door '{d.name or 'unnamed'}' adjacent to a respawn room starts locked "
                            "and has no Open/Toggle output wired to it."
                        ),
                        "pos": _vec3(ctr),
                        "subject": d.name or d.cls,
                    }
                )

    return {"doors_checked": checked, "door_risks": misaligned}
