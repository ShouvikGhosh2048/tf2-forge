"""VMF/Python map extraction, exact convex brush polyhedra, sightlines, and preview scene builder."""

from __future__ import annotations

import base64
import math
import re
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from tf2_forge.assets import AssetCatalog
from tf2_forge.config import TF2Install
from tf2_forge.maps.builder import load_map_script
from tf2_forge.maps.validate import Diagnostic, validate_vmf_structure
from tf2_forge.maps.vmf import Brush, Connection, DispInfo, Entity, Side, VMFMap, Vec3, _cross, _dot, _length, _sub
from tf2_forge.preview.bsp_scene import extract_bsp_preview_geometry, open_bsp_pak_overlay
from tf2_forge.preview.mdl_mesh import extract_mdl_mesh
from tf2_forge.preview.nav_mesh import NavMeshData, parse_nav_mesh, parse_nav_mesh_bytes
from tf2_forge.preview.vtf_decode import decode_material_texture, decode_skybox_faces
from tf2_forge.render_material import ITEM_PICKUP_MODELS, VISIBLE_BRUSH_ENTITIES, extract_tonemap_settings

_NUM_RE = r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
_PLANE_RE = re.compile(
    rf"\(\s*({_NUM_RE})\s+({_NUM_RE})\s+({_NUM_RE})\s*\)\s*"
    rf"\(\s*({_NUM_RE})\s+({_NUM_RE})\s+({_NUM_RE})\s*\)\s*"
    rf"\(\s*({_NUM_RE})\s+({_NUM_RE})\s+({_NUM_RE})\s*\)"
)
_UV_AXIS_RE = re.compile(
    rf"\[\s*({_NUM_RE})\s+({_NUM_RE})\s+({_NUM_RE})\s+({_NUM_RE})\s*\]\s*({_NUM_RE})"
)
_KV_RE = re.compile(r'^\s*"([^"]+)"\s+"([^"]*)"\s*$')

# Curated TF2 gameplay items/entities for the Asset & Item Browser
CURATED_GAMEPLAY_ITEMS: list[dict[str, Any]] = [
    {
        "id": "health_small",
        "name": "Small Health Kit (+20.5%)",
        "category": "Pickup",
        "classname": "item_healthkit_small",
        "model": "models/items/medkit_small.mdl",
        "size_hu": [24, 24, 16],
        "snippet": 'builder.add_pickup("health_small", ({x}, {y}, {z}))',
    },
    {
        "id": "health_medium",
        "name": "Medium Health Kit (+50%)",
        "category": "Pickup",
        "classname": "item_healthkit_medium",
        "model": "models/items/medkit_medium.mdl",
        "size_hu": [32, 32, 22],
        "snippet": 'builder.add_pickup("health_medium", ({x}, {y}, {z}))',
    },
    {
        "id": "health_full",
        "name": "Full Health Kit (+100%)",
        "category": "Pickup",
        "classname": "item_healthkit_full",
        "model": "models/items/medkit_large.mdl",
        "size_hu": [38, 38, 28],
        "snippet": 'builder.add_pickup("health_full", ({x}, {y}, {z}))',
    },
    {
        "id": "ammo_small",
        "name": "Small Ammo Pack (+20%)",
        "category": "Pickup",
        "classname": "item_ammopack_small",
        "model": "models/items/ammopack_small.mdl",
        "size_hu": [24, 24, 18],
        "snippet": 'builder.add_pickup("ammo_small", ({x}, {y}, {z}))',
    },
    {
        "id": "ammo_medium",
        "name": "Medium Ammo Pack (+50%)",
        "category": "Pickup",
        "classname": "item_ammopack_medium",
        "model": "models/items/ammopack_medium.mdl",
        "size_hu": [34, 34, 24],
        "snippet": 'builder.add_pickup("ammo_medium", ({x}, {y}, {z}))',
    },
    {
        "id": "ammo_full",
        "name": "Full Ammo Pack (+100%)",
        "category": "Pickup",
        "classname": "item_ammopack_full",
        "model": "models/items/ammopack_large.mdl",
        "size_hu": [40, 40, 32],
        "snippet": 'builder.add_pickup("ammo_full", ({x}, {y}, {z}))',
    },
    {
        "id": "spawn_red",
        "name": "RED Team Spawn",
        "category": "Spawn",
        "classname": "info_player_teamspawn",
        "model": "models/player/heavy.mdl",
        "size_hu": [48, 48, 82],
        "snippet": 'builder.add_team_spawn("red", ({x}, {y}, {z}), yaw=0)',
    },
    {
        "id": "spawn_blu",
        "name": "BLU Team Spawn",
        "category": "Spawn",
        "classname": "info_player_teamspawn",
        "model": "models/player/scout.mdl",
        "size_hu": [48, 48, 82],
        "snippet": 'builder.add_team_spawn("blu", ({x}, {y}, {z}), yaw=180)',
    },
    {
        "id": "resupply_locker",
        "name": "Resupply Locker",
        "category": "Spawn",
        "classname": "func_regenerate",
        "model": "models/props_gameplay/resupply_locker.mdl",
        "size_hu": [64, 48, 128],
        "snippet": 'builder.add_resupply_locker("red", ({x}, {y}, {z}), yaw=0)',
    },
    {
        "id": "control_point",
        "name": "Control Point Pad",
        "category": "Objective",
        "classname": "team_control_point",
        "model": "models/props_gameplay/cap_point_base.mdl",
        "size_hu": [192, 192, 16],
        "snippet": 'builder.add_koth_logic(({x}, {y}, {z}))',
    },
    {
        "id": "payload_cart",
        "name": "Standard Payload Bomb Cart",
        "category": "Objective",
        "classname": "func_tracktrain",
        "model": "models/props_trainyard/bomb_cart.mdl",
        "size_hu": [110, 68, 72],
        "snippet": 'builder.add_prop_static("models/props_trainyard/bomb_cart.mdl", ({x}, {y}, {z}))',
    },
    {
        "id": "lil_chew_chew",
        "name": "Frontier Lil' Chew Chew Engine",
        "category": "Objective",
        "classname": "func_tracktrain",
        "model": "models/custom/dirty_bomb_cart.mdl",
        "size_hu": [220, 128, 150],
        "snippet": 'builder.add_prop_static("models/custom/dirty_bomb_cart.mdl", ({x}, {y}, {z}))',
    },
    {
        "id": "mining_crate",
        "name": "2Fort Mining Crate (Cover)",
        "category": "Cover Prop",
        "classname": "prop_static",
        "model": "models/props_2fort/miningcrate001.mdl",
        "size_hu": [72, 72, 72],
        "snippet": 'builder.add_prop_static("models/props_2fort/miningcrate001.mdl", ({x}, {y}, {z}))',
    },
    {
        "id": "barrel_cluster",
        "name": "Hydro Barrel Cluster",
        "category": "Cover Prop",
        "classname": "prop_static",
        "model": "models/props_hydro/barrel_crate.mdl",
        "size_hu": [76, 76, 68],
        "snippet": 'builder.add_prop_static("models/props_hydro/barrel_crate.mdl", ({x}, {y}, {z}))',
    },
    {
        "id": "pine_tree",
        "name": "Alpine Pine Tree",
        "category": "Foliage",
        "classname": "prop_static",
        "model": "models/props_foliage/tree_pine_huge.mdl",
        "size_hu": [280, 280, 560],
        "snippet": 'builder.add_prop_static("models/props_foliage/tree_pine_huge.mdl", ({x}, {y}, {z}))',
    },
]


def _parse_vec3_str(raw: str | None) -> Vec3 | None:
    if not raw:
        return None
    parts = raw.strip().split()
    if len(parts) < 3:
        return None
    try:
        return (float(parts[0]), float(parts[1]), float(parts[2]))
    except ValueError:
        return None


def parse_vmf_file(vmf_path: str | Path) -> VMFMap:
    """Parse a raw Valve `.vmf` file into a `VMFMap` (world brushes, entities, connections)."""
    text = Path(vmf_path).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    idx = 0
    n = len(lines)

    def _parse_block() -> dict[str, Any]:
        nonlocal idx
        props: list[tuple[str, str]] = []
        children: list[tuple[str, dict[str, Any]]] = []
        while idx < n:
            line = lines[idx].strip()
            idx += 1
            if not line or line.startswith("//"):
                continue
            if line == "}":
                break
            m = _KV_RE.match(line)
            if m:
                props.append((m.group(1), m.group(2)))
                continue
            # Sub-block header followed by `{` on next line (or same line)
            block_name = line.rstrip("{").strip().strip('"').lower()
            if "{" not in line:
                while idx < n and lines[idx].strip() != "{":
                    idx += 1
                idx += 1  # consume `{`
            children.append((block_name, _parse_block()))
        return {"props": props, "children": children}

    root_blocks: list[tuple[str, dict[str, Any]]] = []
    while idx < n:
        line = lines[idx].strip()
        idx += 1
        if not line or line.startswith("//"):
            continue
        block_name = line.rstrip("{").strip().strip('"').lower()
        if "{" not in line:
            while idx < n and lines[idx].strip() != "{":
                idx += 1
            idx += 1
        root_blocks.append((block_name, _parse_block()))

    def _to_brush(solid_blk: dict[str, Any]) -> Brush | None:
        sprops = dict(solid_blk["props"])
        solid_id = int(sprops.get("id", "0")) if sprops.get("id", "0").isdigit() else 0
        sides: list[Side] = []
        for cname, cblk in solid_blk["children"]:
            if cname != "side":
                continue
            d = dict(cblk["props"])
            pm = _PLANE_RE.search(d.get("plane", ""))
            if not pm:
                continue
            vals = [float(pm.group(i)) for i in range(1, 10)]
            disp_obj: DispInfo | None = None
            for sc_name, sc_blk in cblk["children"]:
                if sc_name != "dispinfo":
                    continue
                dp = dict(sc_blk["props"])
                try:
                    pw = int(dp.get("power", "3"))
                except ValueError:
                    pw = 3
                sp_str = dp.get("startposition", "").strip("[] ")
                sp_vec = _parse_vec3_str(sp_str)
                if pw not in (2, 3, 4) or sp_vec is None:
                    continue
                nv = (1 << pw) + 1
                norm_rows: dict[int, list[Vec3]] = {}
                dist_rows: dict[int, list[float]] = {}
                alph_rows: dict[int, list[float]] = {}
                for d_child_name, d_child in sc_blk["children"]:
                    for rk, rv in d_child["props"]:
                        if not rk.lower().startswith("row"):
                            continue
                        try:
                            ri = int(rk[3:])
                            nums = [float(x) for x in rv.split()]
                        except ValueError:
                            continue
                        if d_child_name == "normals" and len(nums) >= nv * 3:
                            norm_rows[ri] = [(nums[k * 3], nums[k * 3 + 1], nums[k * 3 + 2]) for k in range(nv)]
                        elif d_child_name == "distances" and len(nums) >= nv:
                            dist_rows[ri] = nums[:nv]
                        elif d_child_name == "alphas" and len(nums) >= nv:
                            alph_rows[ri] = nums[:nv]
                if len(norm_rows) == nv and len(dist_rows) == nv:
                    disp_obj = DispInfo(
                        power=pw,
                        startposition=sp_vec,
                        normals=[norm_rows[r] for r in range(nv)],
                        distances=[dist_rows[r] for r in range(nv)],
                        alphas=[alph_rows[r] for r in range(nv)] if len(alph_rows) == nv else None,
                    )
                break
            sides.append(
                Side(
                    p1=(vals[0], vals[1], vals[2]),
                    p2=(vals[3], vals[4], vals[5]),
                    p3=(vals[6], vals[7], vals[8]),
                    material=d.get("material", "DEV/DEV_MEASUREGENERIC01B"),
                    uaxis=d.get("uaxis", ""),
                    vaxis=d.get("vaxis", ""),
                    side_id=int(d.get("id", "0")) if d.get("id", "0").isdigit() else 0,
                    dispinfo=disp_obj,
                )
            )
        return Brush(sides=sides, solid_id=solid_id) if len(sides) >= 4 else None

    vmf = VMFMap()
    for bname, blk in root_blocks:
        if bname == "world":
            wprops = dict(blk["props"])
            if "skyname" in wprops:
                vmf.skyname = wprops["skyname"]
            for cname, cblk in blk["children"]:
                if cname == "solid":
                    br = _to_brush(cblk)
                    if br is not None:
                        vmf.world_brushes.append(br)
        elif bname == "entity":
            eprops = dict(blk["props"])
            cls = eprops.pop("classname", "unknown")
            raw_eid = eprops.pop("id", "0")
            eid = int(raw_eid) if raw_eid.isdigit() else 0
            solids: list[Brush] = []
            conns: list[Connection] = []
            for cname, cblk in blk["children"]:
                if cname == "solid":
                    br = _to_brush(cblk)
                    if br is not None:
                        solids.append(br)
                elif cname == "connections":
                    for out_name, raw_val in cblk["props"]:
                        sep = "\x1b" if "\x1b" in raw_val else ","
                        parts = raw_val.split(sep)
                        if len(parts) >= 2:
                            delay = 0.0
                            if len(parts) > 3 and parts[3].strip():
                                try:
                                    delay = float(parts[3])
                                except ValueError:
                                    delay = 0.0
                            refire = -1
                            if len(parts) > 4 and parts[4].strip():
                                try:
                                    refire = int(parts[4])
                                except ValueError:
                                    refire = -1
                            conns.append(
                                Connection(
                                    output=out_name,
                                    target=parts[0],
                                    input_name=parts[1],
                                    param=parts[2] if len(parts) > 2 else "",
                                    delay=delay,
                                    refire=refire,
                                )
                            )
            vmf.entities.append(
                Entity(classname=cls, properties=eprops, brushes=solids, connections=conns, entity_id=eid)
            )
    return vmf


def _normalize(v: Vec3) -> Vec3:
    mag = _length(v)
    if mag < 1e-9:
        return (0.0, 0.0, 0.0)
    return (v[0] / mag, v[1] / mag, v[2] / mag)


def _clip_polygon_against_plane(poly: list[Vec3], normal: Vec3, dist: float, eps: float = 1e-3) -> list[Vec3]:
    """Keep points satisfying `dot(normal, p) <= dist + eps` (Sutherland-Hodgman)."""
    if not poly:
        return []
    out: list[Vec3] = []
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        da = _dot(normal, a) - dist
        db = _dot(normal, b) - dist
        in_a = da <= eps
        in_b = db <= eps
        if in_a:
            out.append(a)
        if in_a != in_b:
            denom = da - db
            if abs(denom) > 1e-9:
                t = da / denom
                out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t))
    return out


def _parse_uv_axis(raw: str, fallback: Vec3) -> list[float]:
    m = _UV_AXIS_RE.search(raw or "")
    if m:
        ux, uy, uz, shift, scale = (float(m.group(k)) for k in range(1, 6))
        if abs(scale) < 1e-6:
            scale = 0.25
        return [round(ux, 5), round(uy, 5), round(uz, 5), round(shift, 2), round(scale, 4)]
    return [fallback[0], fallback[1], fallback[2], 0.0, 0.25]


def _default_uv_vectors(normal: Vec3) -> tuple[Vec3, Vec3]:
    ax, ay, az = abs(normal[0]), abs(normal[1]), abs(normal[2])
    if az >= ax and az >= ay:
        return (1.0, 0.0, 0.0), (0.0, -1.0, 0.0)
    if ax >= ay:
        return (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)
    return (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)


def brush_to_faces(brush: Brush) -> tuple[list[dict[str, Any]], Vec3, Vec3]:
    """Reconstruct exact convex face polygons and `(mins, maxs)` for a VMF `Brush`."""
    planes: list[tuple[Vec3, float, Side]] = []
    for side in brush.sides:
        n = _normalize(side.normal)
        if _length(n) < 0.5:
            continue
        d = _dot(n, side.p1)
        planes.append((n, d, side))

    faces: list[dict[str, Any]] = []
    all_pts: list[Vec3] = []
    extent = 32768.0

    for i, (ni, di, side_i) in enumerate(planes):
        # Build tangent basis (u, v) on plane i such that u x v == ni (CCW when viewed from outside)
        up = (0.0, 0.0, 1.0) if abs(ni[2]) < 0.9 else (1.0, 0.0, 0.0)
        u = _normalize(_cross(up, ni))
        v = _normalize(_cross(ni, u))
        origin = (ni[0] * di, ni[1] * di, ni[2] * di)
        poly: list[Vec3] = [
            (origin[0] + (-u[0] - v[0]) * extent, origin[1] + (-u[1] - v[1]) * extent, origin[2] + (-u[2] - v[2]) * extent),
            (origin[0] + (u[0] - v[0]) * extent, origin[1] + (u[1] - v[1]) * extent, origin[2] + (u[2] - v[2]) * extent),
            (origin[0] + (u[0] + v[0]) * extent, origin[1] + (u[1] + v[1]) * extent, origin[2] + (u[2] + v[2]) * extent),
            (origin[0] + (-u[0] + v[0]) * extent, origin[1] + (-u[1] + v[1]) * extent, origin[2] + (-u[2] + v[2]) * extent),
        ]

        for j, (nj, dj, _side_j) in enumerate(planes):
            if i == j:
                continue
            poly = _clip_polygon_against_plane(poly, nj, dj)
            if len(poly) < 3:
                break

        # Deduplicate near-identical consecutive vertices
        clean: list[Vec3] = []
        for pt in poly:
            if not clean or _length(_sub(pt, clean[-1])) > 0.05:
                clean.append(pt)
        if len(clean) >= 2 and _length(_sub(clean[0], clean[-1])) <= 0.05:
            clean.pop()

        if len(clean) >= 3:
            all_pts.extend(clean)
            fb_u, fb_v = _default_uv_vectors(ni)
            faces.append(
                {
                    "normal": [round(ni[0], 4), round(ni[1], 4), round(ni[2], 4)],
                    "material": side_i.material,
                    "uaxis": _parse_uv_axis(side_i.uaxis, fb_u),
                    "vaxis": _parse_uv_axis(side_i.vaxis, fb_v),
                    "lightmapscale": side_i.lightmapscale,
                    "verts": [[round(p[0], 2), round(p[1], 2), round(p[2], 2)] for p in clean],
                }
            )

    if not all_pts:
        return [], (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    zs = [p[2] for p in all_pts]
    return faces, (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def _classify_brush(brush: Brush) -> tuple[str, str]:
    """Return `(category, color_hex)` from a brush's materials and label."""
    mats = [s.material.lower() for s in brush.sides]
    non_nodraw = [m for m in mats if "toolsnodraw" not in m]
    primary = non_nodraw[0] if non_nodraw else (mats[0] if mats else "")
    lbl = brush.label.lower()

    if all("toolsskybox" in m or "toolsnodraw" in m for m in mats) and any("toolsskybox" in m for m in mats):
        return "skybox", "#475569"
    if all("toolsclip" in m or "toolsplayerclip" in m or "toolsinvisible" in m for m in mats):
        return "clip", "#9333ea"
    if any("toolstrigger" in m for m in mats):
        return "trigger", "#d97706"
    if any("water" in m for m in mats):
        return "water", "#2b6f9e"
    if "red" in primary or "brick" in primary or "red_" in lbl or "red " in lbl:
        return "world", "#9e4337"
    if "blue" in primary or "blu_" in lbl or "blu " in lbl or "wall007" in primary:
        return "world", "#3c688c"
    if "wood" in primary or "crate" in lbl or "timber" in primary or "plank" in primary or "trestle" in lbl:
        return "world", "#8d6b4b"
    if "metal" in primary or "steel" in primary or "ibeam" in primary or "roof" in primary:
        return "world", "#5d6a75"
    if "dirt" in primary or "ground" in primary or "grass" in primary or "rock" in primary or "cliff" in lbl:
        return "world", "#7a6855"
    if "dev/" in primary or "measure" in primary:
        return "world", "#6a7785"
    return "world", "#76818c"


def _ray_hits_brush(origin: Vec3, direction: Vec3, max_dist: float, planes: list[tuple[Vec3, float]]) -> bool:
    """Slab intersection of ray `(origin + t * direction, 0 < t < max_dist)` against convex brush."""
    t_enter = 2.0  # ignore self-start surface within 2 HU
    t_exit = max_dist - 2.0
    if t_exit <= t_enter:
        return False

    for normal, dist in planes:
        denom = _dot(normal, direction)
        num = dist - _dot(normal, origin)
        if abs(denom) < 1e-7:
            if num < 0.0:
                return False
        else:
            t = num / denom
            if denom < 0.0:
                if t > t_enter:
                    t_enter = t
            else:
                if t < t_exit:
                    t_exit = t
            if t_enter > t_exit:
                return False
    return t_enter <= t_exit


def _compute_sightlines(
    solid_brush_planes: list[tuple[Vec3, Vec3, list[tuple[Vec3, float]]]],
    vantages: list[tuple[str, Vec3]],
    *,
    warn_hu: float = 1400.0,
    max_sightlines: int = 18,
) -> list[dict[str, Any]]:
    """Cast real 3D rays between gameplay vantage points and report unobstructed sightlines."""
    results: list[dict[str, Any]] = []
    for i in range(len(vantages)):
        name_a, pt_a = vantages[i]
        for j in range(i + 1, len(vantages)):
            name_b, pt_b = vantages[j]
            diff = _sub(pt_b, pt_a)
            dist = _length(diff)
            if dist < 240.0:
                continue
            direction = (diff[0] / dist, diff[1] / dist, diff[2] / dist)
            r_min = (min(pt_a[0], pt_b[0]), min(pt_a[1], pt_b[1]), min(pt_a[2], pt_b[2]))
            r_max = (max(pt_a[0], pt_b[0]), max(pt_a[1], pt_b[1]), max(pt_a[2], pt_b[2]))

            blocked = False
            for b_mins, b_maxs, planes in solid_brush_planes:
                # Fast AABB rejection
                if (
                    b_maxs[0] < r_min[0]
                    or b_mins[0] > r_max[0]
                    or b_maxs[1] < r_min[1]
                    or b_mins[1] > r_max[1]
                    or b_maxs[2] < r_min[2]
                    or b_mins[2] > r_max[2]
                ):
                    continue
                if _ray_hits_brush(pt_a, direction, dist, planes):
                    blocked = True
                    break

            if not blocked:
                results.append(
                    {
                        "id": f"los_{len(results) + 1}",
                        "label": f"{name_a} to {name_b}",
                        "from": [round(pt_a[0], 1), round(pt_a[1], 1), round(pt_a[2], 1)],
                        "to": [round(pt_b[0], 1), round(pt_b[1], 1), round(pt_b[2], 1)],
                        "length_hu": round(dist, 1),
                        "warning": dist >= warn_hu,
                    }
                )

    results.sort(key=lambda s: s["length_hu"], reverse=True)
    return results[:max_sightlines]


def _extract_payload_track(vmf: VMFMap) -> list[dict[str, Any]]:
    """Follow `path_track` entity `target` links into ordered 3D Payload track polylines."""
    nodes: dict[str, dict[str, Any]] = {}
    targets_pointed_to: set[str] = set()
    for ent in vmf.entities:
        if ent.classname.lower() != "path_track":
            continue
        tname = ent.properties.get("targetname", "")
        org = _parse_vec3_str(ent.properties.get("origin"))
        if not tname or org is None:
            continue
        nxt = ent.properties.get("target", "")
        if nxt:
            targets_pointed_to.add(nxt)
        nodes[tname] = {
            "name": tname,
            "origin": [round(org[0], 2), round(org[1], 2), round(org[2], 2)],
            "next": nxt,
            "is_checkpoint": any(
                "cap" in c.output.lower() or "pass" in c.output.lower() for c in ent.connections
            ),
        }

    if not nodes:
        return []

    heads = [name for name in nodes if name not in targets_pointed_to] or [next(iter(nodes))]
    ordered: list[dict[str, Any]] = []
    visited: set[str] = set()
    for head in heads:
        cur = head
        while cur and cur in nodes and cur not in visited:
            visited.add(cur)
            ordered.append(nodes[cur])
            cur = nodes[cur]["next"]
    return ordered


def _classify_entity(ent: Entity) -> tuple[str, str]:
    cls = ent.classname.lower()
    team = str(ent.properties.get("TeamNum", ent.properties.get("team_num", "")))
    if cls == "info_player_teamspawn":
        return "spawn", "#c44536" if team == "2" else ("#356e9e" if team == "3" else "#94a3b8")
    if cls.startswith("item_healthkit"):
        return "pickup", "#2e9a6a"
    if cls.startswith("item_ammopack"):
        return "pickup", "#c98a2c"
    if cls in ("prop_static", "prop_dynamic", "prop_physics"):
        return "prop", "#b89674"
    if cls in ("team_control_point", "trigger_capture_area", "team_control_point_master"):
        return "objective", "#e0a12b"
    if cls in ("func_respawnroom", "func_respawnroomvisualizer", "func_regenerate"):
        return "trigger", "#c44536" if team == "2" else ("#356e9e" if team == "3" else "#d97706")
    if cls.startswith("trigger_") or cls.startswith("func_"):
        return "trigger", "#d97706"
    if cls == "path_track":
        return "track", "#eab308"
    return "logic", "#8b5cf6"


def _parse_color_intensity(raw: str | None, default_rgb: tuple[float, float, float], default_bri: float) -> tuple[list[float], float]:
    """Parse Source `_light`/`_ambient` `'R G B [brightness]'` into normalized `[r,g,b]` and brightness."""
    if not raw:
        return [round(c, 4) for c in default_rgb], default_bri
    parts = raw.strip().split()
    try:
        r = float(parts[0]) / 255.0
        g = float(parts[1]) / 255.0
        b = float(parts[2]) / 255.0
        if r < 0 or g < 0 or b < 0:
            return [round(c, 4) for c in default_rgb], default_bri
        bri = float(parts[3]) if len(parts) >= 4 else default_bri
        return [round(max(0.0, min(1.0, r)), 4), round(max(0.0, min(1.0, g)), 4), round(max(0.0, min(1.0, b)), 4)], max(0.0, bri)
    except (ValueError, IndexError):
        return [round(c, 4) for c in default_rgb], default_bri


def _extract_lighting(
    entities: Sequence[Entity],
    *,
    max_point_lights: int = 24,
    is_hdr: bool = True,
    has_cubemaps: bool | None = None,
) -> dict[str, Any]:
    """Extract `light_environment`, `light`/`light_spot`, and `env_fog_controller` for live preview lighting."""
    sun: dict[str, Any] = {
        "has_entity": False,
        "dir": [0.45, -0.35, 0.82],  # unit vector pointing TOWARD the sun
        "color": [1.0, 0.95, 0.86],
        "intensity": 1.15,
        "ambient_color": [0.58, 0.70, 0.86],
        "ambient_intensity": 0.45,
    }
    fog: dict[str, Any] = {
        "enabled": False,
        "color": [0.62, 0.70, 0.78],
        "start": 1200.0,
        "end": 6000.0,
        "density": 0.0,
    }
    raw_lights: list[dict[str, Any]] = []

    for ent in entities:
        cls = ent.classname.lower()
        props = ent.properties
        if cls == "light_environment":
            ang = _parse_vec3_str(props.get("angles")) or (0.0, 135.0, 0.0)
            try:
                pitch = float(props.get("pitch", str(ang[0])))
            except ValueError:
                pitch = -45.0
            yaw = ang[1]
            pr = math.radians(pitch)
            yr = math.radians(yaw)
            # Source rays travel along (cos(y)*cos(p), sin(y)*cos(p), sin(p)); vector TOWARD sun is negated.
            sx = -math.cos(yr) * math.cos(pr)
            sy = -math.sin(yr) * math.cos(pr)
            sz = -math.sin(pr)
            sln = math.sqrt(sx * sx + sy * sy + sz * sz) or 1.0
            if sz < 0.08:
                sz = 0.08
                sln = math.sqrt(sx * sx + sy * sy + sz * sz) or 1.0
            raw_sun = props.get("_lightHDR") or props.get("_lighthdr")
            if not raw_sun or raw_sun.strip().startswith("-1"):
                raw_sun = props.get("_light")
            raw_amb = props.get("_ambientHDR") or props.get("_ambienthdr")
            if not raw_amb or raw_amb.strip().startswith("-1"):
                raw_amb = props.get("_ambient")
            col, bri = _parse_color_intensity(raw_sun, (1.0, 0.95, 0.86), 500.0)
            amb_col, amb_bri = _parse_color_intensity(raw_amb, (0.58, 0.70, 0.86), 220.0)
            sun = {
                "has_entity": True,
                "dir": [round(sx / sln, 4), round(sy / sln, 4), round(sz / sln, 4)],
                "color": col,
                "intensity": round(min(4.0, max(0.15, bri / 255.0)), 3),
                "ambient_color": amb_col,
                "ambient_intensity": round(min(2.0, max(0.12, amb_bri / 255.0)), 3),
            }
        elif cls == "env_fog_controller":
            if str(props.get("fogenable", "0")).strip() == "1":
                fcol, _ = _parse_color_intensity(props.get("fogcolor"), (0.62, 0.70, 0.78), 255.0)
                try:
                    fstart = float(props.get("fogstart", "0"))
                except ValueError:
                    fstart = 0.0
                try:
                    fend = float(props.get("fogend", "10000"))
                except ValueError:
                    fend = 10000.0
                try:
                    fdens = max(0.0, min(1.0, float(props.get("fogmaxdensity", "1.0"))))
                except ValueError:
                    fdens = 1.0
                if fend > fstart and fdens > 0.0:
                    fog = {
                        "enabled": True,
                        "color": fcol,
                        "start": round(fstart, 1),
                        "end": round(fend, 1),
                        "density": round(fdens, 3),
                    }
        elif cls in ("light", "light_spot"):
            org = _parse_vec3_str(props.get("origin"))
            if org is None:
                continue
            raw_l = props.get("_lighthdr") or props.get("_lightHDR")
            if not raw_l or raw_l.strip().startswith("-1"):
                raw_l = props.get("_light")
            col, bri = _parse_color_intensity(raw_l, (1.0, 0.92, 0.8), 250.0)
            if bri <= 1.0:
                continue
            # Effective falloff radius in HU scaled cleanly from Source brightness
            radius = max(240.0, min(1150.0, math.sqrt(bri) * 30.0))
            intensity = round(min(2.4, max(0.15, bri / 240.0)), 3)
            is_spot = cls == "light_spot"
            spot_dir = [0.0, 0.0, -1.0]
            inner_cos = -1.0
            outer_cos = -1.0
            if is_spot:
                ang = _parse_vec3_str(props.get("angles")) or (0.0, 0.0, 0.0)
                try:
                    spitch = float(props.get("pitch", str(ang[0])))
                except ValueError:
                    spitch = -90.0
                syaw = ang[1]
                pr = math.radians(spitch)
                yr = math.radians(syaw)
                spot_dir = [
                    round(math.cos(yr) * math.cos(pr), 4),
                    round(math.sin(yr) * math.cos(pr), 4),
                    round(math.sin(pr), 4),
                ]
                try:
                    ic = max(1.0, min(89.0, float(props.get("_inner_cone", "30"))))
                except ValueError:
                    ic = 30.0
                try:
                    oc = max(ic + 1.0, min(89.5, float(props.get("_cone", "50"))))
                except ValueError:
                    oc = max(ic + 1.0, 50.0)
                inner_cos = round(math.cos(math.radians(ic)), 4)
                outer_cos = round(math.cos(math.radians(oc)), 4)
            raw_lights.append(
                {
                    "origin": [round(org[0], 1), round(org[1], 1), round(org[2], 1)],
                    "color": col,
                    "intensity": intensity,
                    "radius": round(radius, 1),
                    "is_spot": is_spot,
                    "dir": spot_dir,
                    "inner_cos": inner_cos,
                    "outer_cos": outer_cos,
                    "_raw_bri": bri,
                }
            )

    # Keep the brightest lights up to the shader uniform budget
    raw_lights.sort(key=lambda item: item["_raw_bri"], reverse=True)
    lights = [{k: v for k, v in item.items() if k != "_raw_bri"} for item in raw_lights[:max_point_lights]]
    tonemap = extract_tonemap_settings(entities, is_hdr=is_hdr)
    if has_cubemaps is None:
        has_cubemaps = any(ent.classname.lower() == "env_cubemap" for ent in entities)
    return {
        "sun": sun,
        "lights": lights,
        "total_light_count": len(raw_lights),
        "fog": fog,
        "tonemap": tonemap,
        "has_cubemaps": bool(has_cubemaps),
        "is_hdr": bool(is_hdr),
    }


_VISIBLE_VMF_BRUSH_ENTITIES = VISIBLE_BRUSH_ENTITIES - {"func_detail"}


def _entity_model_spec(ent: Entity) -> tuple[str | None, int, int, float, str | None]:
    """Return `(base_model, skin, body, scale, mesh_key)` for props & TF2 item pickups."""
    low_cls = ent.classname.lower()
    raw_model = ent.properties.get("model", "")
    if raw_model and raw_model.lower().endswith(".mdl"):
        base = raw_model.replace("\\", "/").lstrip("/").lower()
    elif low_cls in ITEM_PICKUP_MODELS:
        base = ITEM_PICKUP_MODELS[low_cls]
    else:
        return None, 0, 0, 1.0, None
    try:
        skin = max(0, int(float(ent.properties.get("skin", "0") or 0)))
    except ValueError:
        skin = 0
    try:
        body = max(0, int(float(ent.properties.get("body", ent.properties.get("setbodygroup", "0")) or 0)))
    except ValueError:
        body = 0
    try:
        scale = float(ent.properties.get("modelscale", "1") or 1.0)
        if not math.isfinite(scale) or scale <= 0.0:
            scale = 1.0
    except ValueError:
        scale = 1.0
    mesh_key = f"{base}#s{skin}b{body}" if (skin != 0 or body != 0) else base
    return base, skin, body, round(scale, 4), mesh_key


def _extract_ropes(entities: Sequence[Entity]) -> list[dict[str, Any]]:
    """Extract `move_rope`/`keyframe_rope` catenary polylines + widths matching `studio/render.py`."""
    by_name: dict[str, Entity] = {}
    for ent in entities:
        if ent.classname.lower() in ("move_rope", "keyframe_rope"):
            tn = ent.properties.get("targetname", "").strip().lower()
            if tn:
                by_name[tn] = ent
    ropes: list[dict[str, Any]] = []
    for ent in entities:
        if ent.classname.lower() not in ("move_rope", "keyframe_rope"):
            continue
        nxt = ent.properties.get("NextKey", ent.properties.get("nextkey", "")).strip().lower()
        if not nxt or nxt not in by_name:
            continue
        a = _parse_vec3_str(ent.properties.get("origin"))
        c = _parse_vec3_str(by_name[nxt].properties.get("origin"))
        if a is None or c is None:
            continue
        try:
            slack = float(ent.properties.get("Slack", ent.properties.get("slack", "25"))) - 55.0
        except ValueError:
            slack = 0.0
        try:
            width = max(0.5, float(ent.properties.get("Width", ent.properties.get("width", "2"))))
        except ValueError:
            width = 2.0
        dist = _length(_sub(c, a))
        sag = math.sqrt(3.0 / 8.0 * dist * slack) if slack > 0.0 and dist > 0.0 else 0.0
        steps = 10
        pts: list[list[float]] = []
        for i in range(steps + 1):
            t = i / steps
            px = a[0] + (c[0] - a[0]) * t
            py = a[1] + (c[1] - a[1]) * t
            pz = a[2] + (c[2] - a[2]) * t - 4.0 * sag * t * (1.0 - t)
            pts.append([round(px, 1), round(py, 1), round(pz, 1)])
        ropes.append({"points": pts, "width": round(width, 2)})
    return ropes


def _extract_vmf_overlays(
    entities: Sequence[Entity],
    *,
    in_sky3d_fn: Any = None,
) -> list[dict[str, Any]]:
    """Extract `info_overlay` quads from VMF entities for pre-compile `.py` preview."""
    out: list[tuple[int, int, dict[str, Any]]] = []
    for idx, ent in enumerate(entities):
        if ent.classname.lower() != "info_overlay":
            continue
        p = ent.properties
        mat = (p.get("material") or "").replace("\\", "/").strip().lstrip("/").upper()
        if not mat or mat.startswith("TOOLS/"):
            continue
        org = _parse_vec3_str(p.get("BasisOrigin") or p.get("basisorigin") or p.get("origin"))
        bu = _parse_vec3_str(p.get("BasisU") or p.get("basisu")) or (1.0, 0.0, 0.0)
        bv = _parse_vec3_str(p.get("BasisV") or p.get("basisv")) or (0.0, 1.0, 0.0)
        bn = _parse_vec3_str(p.get("BasisNormal") or p.get("basisnormal")) or (0.0, 0.0, 1.0)
        if org is None:
            continue
        uv_pts = [
            _parse_vec3_str(p.get(f"uv{k}")) for k in range(4)
        ]
        if any(q is None for q in uv_pts):
            uv_pts = [(-32.0, -32.0, 0.0), (-32.0, 32.0, 0.0), (32.0, 32.0, 0.0), (32.0, -32.0, 0.0)]
        try:
            u0, u1 = float(p.get("StartU", p.get("startu", "0"))), float(p.get("EndU", p.get("endu", "1")))
            v0, v1 = float(p.get("StartV", p.get("startv", "0"))), float(p.get("EndV", p.get("endv", "1")))
        except ValueError:
            u0, u1, v0, v1 = 0.0, 1.0, 0.0, 1.0
        try:
            render_order = int(float(p.get("RenderOrder", p.get("renderorder", "0")) or 0))
        except ValueError:
            render_order = 0
        pts = [
            [
                round(org[0] + bu[0] * q[0] + bv[0] * q[1] + bn[0] * 0.6, 2),
                round(org[1] + bu[1] * q[0] + bv[1] * q[1] + bn[1] * 0.6, 2),
                round(org[2] + bu[2] * q[0] + bv[2] * q[1] + bn[2] * 0.6, 2),
            ]
            for q in uv_pts
            if q is not None
        ]
        in_sky = bool(in_sky3d_fn(org)) if in_sky3d_fn is not None else False
        if len(pts) == 4:
            out.append(
                (
                    render_order,
                    idx,
                    {
                        "material": mat,
                        "verts": pts,
                        "uvs": [[u0, v0], [u0, v1], [u1, v1], [u1, v0]],
                        "normal": [round(bn[0], 4), round(bn[1], 4), round(bn[2], 4)],
                        "in_sky3d": in_sky,
                        "render_order": render_order,
                    },
                )
            )
    out.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in out]


def _extract_sprites_and_beams(entities: Sequence[Entity]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract `env_sprite`, `point_spotlight`, and `env_lightglow` for additive WebGL glow rendering."""
    sprites: list[dict[str, Any]] = []
    beams: list[dict[str, Any]] = []
    for ent in entities:
        cls = ent.classname.lower()
        p = ent.properties
        if cls == "env_sprite":
            org = _parse_vec3_str(p.get("origin"))
            if org is None:
                continue
            mat = (p.get("model") or "").replace("\\", "/").strip().lstrip("/")
            if mat.lower().startswith("materials/"):
                mat = mat[len("materials/") :]
            if mat.lower().endswith(".vmt"):
                mat = mat[:-4]
            if not mat:
                continue
            col, _ = _parse_color_intensity(p.get("rendercolor"), (1.0, 1.0, 1.0), 255.0)
            try:
                scale = float(p.get("scale", "1") or 1.0)
            except ValueError:
                scale = 1.0
            try:
                amt = max(0.0, min(1.0, float(p.get("renderamt", "255")) / 255.0))
            except ValueError:
                amt = 1.0
            sprites.append(
                {
                    "origin": [round(org[0], 1), round(org[1], 1), round(org[2], 1)],
                    "material": mat.upper(),
                    "scale": round(scale, 3),
                    "color": col,
                    "alpha": round(amt * 0.8, 3),
                }
            )
        elif cls in ("point_spotlight", "env_lightglow"):
            org = _parse_vec3_str(p.get("origin"))
            if org is None:
                continue
            col, _ = _parse_color_intensity(p.get("rendercolor"), (1.0, 1.0, 1.0), 255.0)
            if cls == "env_lightglow":
                try:
                    sz = float(p.get("HorizontalGlowSize", p.get("horizontalglowsize", "30")) or 30.0)
                except ValueError:
                    sz = 30.0
                try:
                    mind = float(p.get("MinDist", p.get("mindist", "16")) or 16.0)
                except ValueError:
                    mind = 16.0
                try:
                    maxd = float(p.get("MaxDist", p.get("maxdist", "256")) or 256.0)
                except ValueError:
                    maxd = 256.0
                try:
                    outd = float(p.get("OuterMaxDist", p.get("outermaxdist", "800")) or 800.0)
                except ValueError:
                    outd = 800.0
                beams.append(
                    {
                        "kind": "glow",
                        "origin": [round(org[0], 1), round(org[1], 1), round(org[2], 1)],
                        "color": col,
                        "radius": round(sz, 1),
                        "mindist": round(mind, 1),
                        "maxdist": round(maxd, 1),
                        "outermaxdist": round(outd, 1),
                    }
                )
            else:
                ang = _parse_vec3_str(p.get("angles")) or (0.0, 0.0, 0.0)
                pr, yr = math.radians(ang[0]), math.radians(ang[1])
                dvec = [round(math.cos(yr) * math.cos(pr), 4), round(math.sin(yr) * math.cos(pr), 4), round(-math.sin(pr), 4)]
                try:
                    length = float(p.get("spotlightlength", "256") or 256.0)
                except ValueError:
                    length = 256.0
                try:
                    width = float(p.get("spotlightwidth", "64") or 64.0)
                except ValueError:
                    width = 64.0
                beams.append(
                    {
                        "kind": "spotlight",
                        "origin": [round(org[0], 1), round(org[1], 1), round(org[2], 1)],
                        "dir": dvec,
                        "color": col,
                        "length": round(length, 1),
                        "width": round(width, 1),
                    }
                )
    return sprites, beams


@dataclass(slots=True)
class PreviewScene:
    """Complete JSON-serializable map + nav + sightline + prop-mesh bundle for `#12`."""

    map_name: str
    source_path: str | None
    skyname: str
    bounds_min: Vec3
    bounds_max: Vec3
    brushes: list[dict[str, Any]]
    entities: list[dict[str, Any]]
    entity_io: list[dict[str, Any]]
    payload_track: list[dict[str, Any]]
    sightlines: list[dict[str, Any]]
    prop_meshes: dict[str, dict[str, Any]]
    nav: dict[str, Any] | None
    diagnostics: list[dict[str, Any]]
    camera_presets: list[dict[str, Any]]
    bsp_world_verts: list[float] = field(default_factory=list)
    bsp_world_uvs: list[float] = field(default_factory=list)
    bsp_world_luvs: list[float] = field(default_factory=list)
    bsp_world_alphas: list[float] = field(default_factory=list)
    bsp_world_mats: list[str] = field(default_factory=list)
    bsp_world_tri_mats: list[int] = field(default_factory=list)
    bsp_world_tri_comps: list[int] = field(default_factory=list)
    pvs_components: list[dict[str, Any]] = field(default_factory=list)
    glass_hints: list[list[float]] = field(default_factory=list)
    sky3d: dict[str, Any] | None = None
    sky3d_world_verts: list[float] = field(default_factory=list)
    sky3d_world_uvs: list[float] = field(default_factory=list)
    sky3d_world_luvs: list[float] = field(default_factory=list)
    sky3d_world_alphas: list[float] = field(default_factory=list)
    sky3d_world_tri_mats: list[int] = field(default_factory=list)
    sky3d_props: list[dict[str, Any]] = field(default_factory=list)
    overlays: list[dict[str, Any]] = field(default_factory=list)
    water_volumes: list[dict[str, Any]] = field(default_factory=list)
    sprites: list[dict[str, Any]] = field(default_factory=list)
    beams: list[dict[str, Any]] = field(default_factory=list)
    lightmap: dict[str, Any] | None = None
    skybox: dict[str, str] | None = None
    ropes: list[dict[str, Any]] = field(default_factory=list)
    textures: dict[str, dict[str, Any]] = field(default_factory=dict)
    lighting: dict[str, Any] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        import array as _array
        import struct as _struct
        import sys as _sys

        def _pack_f32(vals: list[float]) -> tuple[list[float], str | None]:
            if len(vals) > 180:
                arr = _array.array("f", vals)
                if _sys.byteorder != "little":
                    arr.byteswap()
                return [], base64.b64encode(arr.tobytes()).decode("ascii")
            return vals, None

        def _pack_u16_norm(vals: list[float]) -> tuple[list[float], str | None]:
            if len(vals) > 180:
                arr = _array.array("H", (max(0, min(65535, int(round(v * 65535.0)))) for v in vals))
                if _sys.byteorder != "little":
                    arr.byteswap()
                return [], base64.b64encode(arr.tobytes()).decode("ascii")
            return vals, None

        def _pack_u8_norm(vals: list[float]) -> tuple[list[float], str | None]:
            if len(vals) > 180:
                raw_b = bytes(max(0, min(255, int(round(v * 255.0)))) for v in vals)
                return [], base64.b64encode(raw_b).decode("ascii")
            return vals, None

        def _pack_world_verts(vals: list[float]) -> tuple[list[float], dict[str, str]]:
            # Pack 9-float-per-vertex [px,py,pz, nx,ny,nz, r,g,b] into compact f32 pos + i8 nrm + u8 col!
            n_v = len(vals) // 9
            if n_v > 40:
                try:
                    import numpy as _np

                    a = _np.asarray(vals[: n_v * 9], dtype=_np.float32).reshape(n_v, 9)
                    pos_b = a[:, :3].astype("<f4").tobytes()
                    nrm_b = _np.clip(_np.rint(a[:, 3:6] * 127.0), -127.0, 127.0).astype(_np.int8).tobytes()
                    col_b = _np.clip(_np.rint(a[:, 6:9] * 255.0), 0.0, 255.0).astype(_np.uint8).tobytes()
                except ImportError:
                    pa = _array.array("f")
                    na = _array.array("b")
                    ca = bytearray()
                    for i in range(0, n_v * 9, 9):
                        pa.extend(vals[i : i + 3])
                        na.extend(
                            (
                                max(-127, min(127, int(round(vals[i + 3] * 127.0)))),
                                max(-127, min(127, int(round(vals[i + 4] * 127.0)))),
                                max(-127, min(127, int(round(vals[i + 5] * 127.0)))),
                            )
                        )
                        ca.append(max(0, min(255, int(round(vals[i + 6] * 255.0)))))
                        ca.append(max(0, min(255, int(round(vals[i + 7] * 255.0)))))
                        ca.append(max(0, min(255, int(round(vals[i + 8] * 255.0)))))
                    if _sys.byteorder != "little":
                        pa.byteswap()
                    pos_b, nrm_b, col_b = pa.tobytes(), na.tobytes(), bytes(ca)
                return [], {
                    "pos_b64": base64.b64encode(pos_b).decode("ascii"),
                    "nrm_i8_b64": base64.b64encode(nrm_b).decode("ascii"),
                    "col_u8_b64": base64.b64encode(col_b).decode("ascii"),
                }
            return vals, {}

        def _pack_prop_meshes(raw_meshes: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
            # Share geometry across skins (keyed with CRC32 so bodygroup variants never collide) + compact binary packing
            import zlib as _zlib

            out: dict[str, dict[str, Any]] = {}
            geom_owners: dict[tuple[str, int, int, int], str] = {}
            for mkey, md in raw_meshes.items():
                pos = md.get("positions") or []
                nrm = md.get("normals") or []
                uvs = md.get("uvs") or []
                idx = md.get("indices") or []
                mpath = str(md.get("model_path") or "")
                entry: dict[str, Any] = {
                    "model_path": mpath,
                    "mins": md.get("mins"),
                    "maxs": md.get("maxs"),
                    "size": md.get("size"),
                    "submeshes": md.get("submeshes"),
                    "vertex_count": md.get("vertex_count", 0),
                    "triangle_count": md.get("triangle_count", 0),
                    "lod_used": md.get("lod_used", 0),
                    "has_mesh": md.get("has_mesh", False),
                    "source": md.get("source"),
                }
                if len(pos) > 180:
                    pa = _array.array("f", pos)
                    if _sys.byteorder != "little":
                        pa.byteswap()
                    pos_bytes = pa.tobytes()
                    max_idx = max(idx) if idx else 0
                    if max_idx < 65536:
                        ia = _array.array("H", idx)
                        idx_key = "indices_u16_b64"
                    else:
                        ia = _array.array("I", idx)
                        idx_key = "indices_b64"
                    if _sys.byteorder != "little":
                        ia.byteswap()
                    idx_bytes = ia.tobytes()
                    g_crc = _zlib.crc32(idx_bytes, _zlib.crc32(pos_bytes)) & 0xFFFFFFFF
                    g_sig = (mpath, len(pos), len(idx), g_crc) if (mpath and len(idx) > 0) else None
                    if g_sig is not None and g_sig in geom_owners:
                        entry["geom_ref"] = geom_owners[g_sig]
                    else:
                        if g_sig is not None:
                            geom_owners[g_sig] = mkey
                        entry["positions_b64"] = base64.b64encode(pos_bytes).decode("ascii")
                        na = _array.array("b", (max(-127, min(127, int(round(v * 127.0)))) for v in nrm))
                        entry["normals_i8_b64"] = base64.b64encode(na.tobytes()).decode("ascii")
                        if uvs:
                            max_uv = max(abs(v) for v in uvs)
                            if max_uv <= 1.0:
                                u_bytes = _struct.pack(f"<{len(uvs)}e", *uvs)
                                entry["uvs_f16_b64"] = base64.b64encode(u_bytes).decode("ascii")
                            else:
                                ua = _array.array("f", uvs)
                                if _sys.byteorder != "little":
                                    ua.byteswap()
                                entry["uvs_b64"] = base64.b64encode(ua.tobytes()).decode("ascii")
                        entry[idx_key] = base64.b64encode(idx_bytes).decode("ascii")
                else:
                    entry["positions"] = pos
                    entry["normals"] = nrm
                    entry["uvs"] = uvs
                    entry["indices"] = idx
                out[mkey] = entry
            return out

        bw_v, bw_v_pack = _pack_world_verts(self.bsp_world_verts)
        bw_u, bw_u_b64 = _pack_f32(self.bsp_world_uvs)
        bw_l, bw_l_u16 = _pack_u16_norm(self.bsp_world_luvs)
        bw_a, bw_a_u8 = _pack_u8_norm(self.bsp_world_alphas)
        s3_v, s3_v_pack = _pack_world_verts(self.sky3d_world_verts)
        s3_u, s3_u_b64 = _pack_f32(self.sky3d_world_uvs)
        s3_l, s3_l_u16 = _pack_u16_norm(self.sky3d_world_luvs)
        s3_a, s3_a_u8 = _pack_u8_norm(self.sky3d_world_alphas)

        d: dict[str, Any] = {
            "map_name": self.map_name,
            "source_path": self.source_path,
            "skyname": self.skyname,
            "bounds": {
                "min": [round(v, 1) for v in self.bounds_min],
                "max": [round(v, 1) for v in self.bounds_max],
            },
            "brushes": self.brushes,
            "bsp_world_verts": bw_v,
            "bsp_world_uvs": bw_u,
            "bsp_world_luvs": bw_l,
            "bsp_world_alphas": bw_a,
            "bsp_world_mats": self.bsp_world_mats,
            "bsp_world_tri_mats": self.bsp_world_tri_mats,
            "bsp_world_tri_comps": self.bsp_world_tri_comps,
            "pvs_components": self.pvs_components,
            "glass_hints": self.glass_hints,
            "sky3d": self.sky3d,
            "sky3d_world_verts": s3_v,
            "sky3d_world_uvs": s3_u,
            "sky3d_world_luvs": s3_l,
            "sky3d_world_alphas": s3_a,
            "sky3d_world_tri_mats": self.sky3d_world_tri_mats,
            "sky3d_props": self.sky3d_props,
            "overlays": self.overlays,
            "water_volumes": self.water_volumes,
            "sprites": self.sprites,
            "beams": self.beams,
            "lightmap": self.lightmap,
            "skybox": self.skybox,
            "ropes": self.ropes,
            "entities": self.entities,
            "entity_io": self.entity_io,
            "payload_track": self.payload_track,
            "sightlines": self.sightlines,
            "prop_meshes": _pack_prop_meshes(self.prop_meshes),
            "textures": self.textures,
            "lighting": self.lighting,
            "nav": self.nav,
            "diagnostics": self.diagnostics,
            "camera_presets": self.camera_presets,
            "stats": self.stats,
        }
        if bw_v_pack: d["bsp_world_verts_pack"] = bw_v_pack
        if bw_u_b64: d["bsp_world_uvs_b64"] = bw_u_b64
        if bw_l_u16: d["bsp_world_luvs_u16_b64"] = bw_l_u16
        if bw_a_u8: d["bsp_world_alphas_u8_b64"] = bw_a_u8
        if s3_v_pack: d["sky3d_world_verts_pack"] = s3_v_pack
        if s3_u_b64: d["sky3d_world_uvs_b64"] = s3_u_b64
        if s3_l_u16: d["sky3d_world_luvs_u16_b64"] = s3_l_u16
        if s3_a_u8: d["sky3d_world_alphas_u8_b64"] = s3_a_u8
        return d


def build_preview_scene(
    source: str | Path | None = None,
    *,
    nav_path: str | Path | None = None,
    install: TF2Install | None = None,
    catalog: AssetCatalog | None = None,
    include_prop_meshes: bool = True,
    include_textures: bool = True,
    sightline_warn_hu: float = 1400.0,
) -> PreviewScene:
    """Build a complete `PreviewScene` from a `.py` map script, `.vmf`, and/or `.nav` mesh."""
    vmf: VMFMap | None = None
    bsp_geo: dict[str, Any] | None = None
    map_name = "nav_preview"
    source_str: str | None = None

    if source is not None:
        src_path = Path(source)
        if src_path.suffix.lower() == ".py":
            vmf = load_map_script(src_path)
            map_name = src_path.stem
            source_str = str(src_path.resolve())
        elif src_path.suffix.lower() == ".vmf":
            vmf = parse_vmf_file(src_path)
            map_name = src_path.stem
            source_str = str(src_path.resolve())
        elif src_path.suffix.lower() == ".bsp":
            bsp_geo = extract_bsp_preview_geometry(src_path)
            map_name = src_path.stem
            source_str = str(src_path.resolve())
        elif src_path.suffix.lower() == ".nav":
            nav_path = src_path
            map_name = src_path.stem
            source_str = str(src_path.resolve())
        else:
            # Allow passing a map name (checks maps/<name>.py, then installed tf/maps/<name>.bsp, then .nav)
            py_candidate = Path("maps") / f"{source}.py"
            bsp_candidate = (install.maps_dir / f"{source}.bsp") if install is not None else None
            if py_candidate.is_file():
                vmf = load_map_script(py_candidate)
                map_name = py_candidate.stem
                source_str = str(py_candidate.resolve())
            elif bsp_candidate is not None and bsp_candidate.is_file():
                bsp_geo = extract_bsp_preview_geometry(bsp_candidate)
                map_name = bsp_candidate.stem
                source_str = str(bsp_candidate.resolve())
            elif install is not None and (install.maps_dir / f"{source}.nav").is_file():
                nav_path = install.maps_dir / f"{source}.nav"
                map_name = nav_path.stem
                source_str = str(nav_path.resolve())
            else:
                raise FileNotFoundError(
                    f"Could not find map script `maps/{source}.py`, `.bsp`/`.vmf` file, or installed `{source}.nav`."
                )

    # Auto-discover matching .nav file on disk or inside mounted TF2 VPKs (`maps/<name>.nav`)
    resolved_nav: Path | None = Path(nav_path) if nav_path is not None else None
    if resolved_nav is None and install is not None:
        cand = install.maps_dir / f"{map_name}.nav"
        if cand.is_file():
            resolved_nav = cand

    nav_data: NavMeshData | None = None
    diagnostics: list[Diagnostic] = []
    if resolved_nav is not None and resolved_nav.is_file():
        try:
            nav_data = parse_nav_mesh(resolved_nav)
        except (OSError, ValueError) as exc:
            diagnostics.append(
                Diagnostic(
                    code="NAV_PARSE_ERROR",
                    severity="warning",
                    stage="preview",
                    message=f"Could not parse {resolved_nav}: {exc}",
                )
            )
    elif resolved_nav is None and catalog is not None:
        vpk_nav = catalog.get(f"maps/{map_name}.nav")
        if vpk_nav is not None:
            try:
                nav_data = parse_nav_mesh_bytes(vpk_nav.read_bytes(), path=f"{vpk_nav.source}:{vpk_nav.path}")
            except (OSError, ValueError) as exc:
                diagnostics.append(
                    Diagnostic(
                        code="NAV_PARSE_ERROR",
                        severity="warning",
                        stage="preview",
                        message=f"Could not parse VPK nav {vpk_nav.path}: {exc}",
                    )
                )

    brushes_out: list[dict[str, Any]] = []
    solid_ray_brushes: list[tuple[Vec3, Vec3, list[tuple[Vec3, float]]]] = []
    entities_out: list[dict[str, Any]] = []
    io_out: list[dict[str, Any]] = []
    payload_track: list[dict[str, Any]] = []
    prop_meshes: dict[str, dict[str, Any]] = {}
    lighting_info: dict[str, Any] = _extract_lighting(())
    ropes_out: list[dict[str, Any]] = []
    overlays_out: list[dict[str, Any]] = []
    water_volumes_out: list[dict[str, Any]] = []
    sprites_out: list[dict[str, Any]] = []
    beams_out: list[dict[str, Any]] = []
    unposed_fallback_count = 0
    all_mins: list[Vec3] = []
    all_maxs: list[Vec3] = []
    bsp_world_verts: list[float] = []
    bsp_world_uvs: list[float] = []
    bsp_world_luvs: list[float] = []
    bsp_world_alphas: list[float] = []
    bsp_world_mats: list[str] = []
    bsp_world_tri_mats: list[int] = []
    bsp_world_tri_comps: list[int] = []
    pvs_components_out: list[dict[str, Any]] = []
    glass_hints_out: list[list[float]] = []
    sky3d_info: dict[str, Any] | None = None
    sky3d_world_verts: list[float] = []
    sky3d_world_uvs: list[float] = []
    sky3d_world_luvs: list[float] = []
    sky3d_world_alphas: list[float] = []
    sky3d_world_tri_mats: list[int] = []
    sky3d_props_out: list[dict[str, Any]] = []
    vmf_disp_records: list[tuple[str, list[Vec3], Any, tuple[float, float, float, float, float], tuple[float, float, float, float, float], bool]] = []
    vmf_sky3d_faces: list[dict[str, Any]] = []
    vmf_sky3d_box: tuple[Vec3, Vec3] | None = None

    if vmf is not None:
        lighting_info = _extract_lighting(vmf.entities)
        ropes_out = _extract_ropes(vmf.entities)
        sprites_out, beams_out = _extract_sprites_and_beams(vmf.entities)
        diagnostics.extend(validate_vmf_structure(vmf))

        # Playable envelope from spawns/objectives so detached sealed test rooms don't blow up bounds/shadow frustum
        vmf_anchors: list[Vec3] = []
        for ent in vmf.entities:
            if ent.classname.lower() in ("info_player_teamspawn", "team_control_point", "path_track"):
                ep_o = _parse_vec3_str(ent.properties.get("origin"))
                if ep_o is not None:
                    vmf_anchors.append(ep_o)
        vmf_play_min = (
            min(p[0] for p in vmf_anchors) - 2400.0 if vmf_anchors else -16000.0,
            min(p[1] for p in vmf_anchors) - 2400.0 if vmf_anchors else -16000.0,
            min(p[2] for p in vmf_anchors) - 1600.0 if vmf_anchors else -16000.0,
        )
        vmf_play_max = (
            max(p[0] for p in vmf_anchors) + 2400.0 if vmf_anchors else 16000.0,
            max(p[1] for p in vmf_anchors) + 2400.0 if vmf_anchors else 16000.0,
            max(p[2] for p in vmf_anchors) + 1800.0 if vmf_anchors else 16000.0,
        )

        def _in_vmf_play_env(pt: Vec3) -> bool:
            if not vmf_anchors:
                return True
            return (
                vmf_play_min[0] <= pt[0] <= vmf_play_max[0]
                and vmf_play_min[1] <= pt[1] <= vmf_play_max[1]
                and vmf_play_min[2] <= pt[2] <= vmf_play_max[2]
            )

        # Detect VMF `sky_camera` and its enclosing 3D-skybox room bounds (exact 6 skybox walls around sky_origin)
        sky_cam_origin: Vec3 | None = None
        for ent in vmf.entities:
            if ent.classname.lower() == "sky_camera":
                ep = ent.properties
                sc_org = _parse_vec3_str(ep.get("origin"))
                if sc_org is not None:
                    sky_cam_origin = sc_org
                    try:
                        sc_val = float(ep.get("scale", "16"))
                    except ValueError:
                        sc_val = 16.0
                    sky_fog: dict[str, Any] = {"enabled": False, "color": [0.62, 0.70, 0.78], "start": 0.0, "end": 10000.0, "density": 0.0}
                    if str(ep.get("fogenable", "0")).strip() == "1":
                        fcol, _ = _parse_color_intensity(ep.get("fogcolor"), (0.62, 0.70, 0.78), 255.0)
                        try:
                            fs = float(ep.get("fogstart", "0"))
                        except ValueError:
                            fs = 0.0
                        try:
                            fe = float(ep.get("fogend", "10000"))
                        except ValueError:
                            fe = 10000.0
                        try:
                            fd = max(0.0, min(1.0, float(ep.get("fogmaxdensity", "1.0"))))
                        except ValueError:
                            fd = 1.0
                        if fe > fs and fd > 0.0:
                            sky_fog = {"enabled": True, "color": fcol, "start": round(fs, 1), "end": round(fe, 1), "density": round(fd, 3)}
                    sky3d_info = {
                        "origin": [round(sc_org[0], 2), round(sc_org[1], 2), round(sc_org[2], 2)],
                        "scale": sc_val,
                        "fog": sky_fog,
                    }
                break

        if sky_cam_origin is not None:
            sx, sy, sz = sky_cam_origin
            smin = [-1e9, -1e9, -1e9]
            smax = [1e9, 1e9, 1e9]
            wall_z_min = 1e9
            wall_z_max = -1e9
            for br in vmf.world_brushes:
                cat_b, _ = _classify_brush(br)
                if cat_b != "skybox":
                    continue
                _f, bmn, bmx = brush_to_faces(br)
                if not _f:
                    continue
                if bmn[1] <= sy <= bmx[1] and bmn[2] <= sz <= bmx[2]:
                    if bmx[0] <= sx + 1.0 and bmn[0] > smin[0]:
                        smin[0] = bmn[0]
                        wall_z_min = min(wall_z_min, bmn[2])
                        wall_z_max = max(wall_z_max, bmx[2])
                    if bmn[0] >= sx - 1.0 and bmx[0] < smax[0]:
                        smax[0] = bmx[0]
                        wall_z_min = min(wall_z_min, bmn[2])
                        wall_z_max = max(wall_z_max, bmx[2])
                if bmn[0] <= sx <= bmx[0] and bmn[2] <= sz <= bmx[2]:
                    if bmx[1] <= sy + 1.0 and bmn[1] > smin[1]:
                        smin[1] = bmn[1]
                        wall_z_min = min(wall_z_min, bmn[2])
                        wall_z_max = max(wall_z_max, bmx[2])
                    if bmn[1] >= sy - 1.0 and bmx[1] < smax[1]:
                        smax[1] = bmx[1]
                        wall_z_min = min(wall_z_min, bmn[2])
                        wall_z_max = max(wall_z_max, bmx[2])
                if bmn[0] <= sx <= bmx[0] and bmn[1] <= sy <= bmx[1]:
                    if bmx[2] <= sz + 1.0:
                        smin[2] = max(smin[2], bmn[2])
                    if bmn[2] >= sz - 1.0:
                        smax[2] = min(smax[2], bmx[2])
            if smin[2] <= -1e8 and wall_z_min < 1e8:
                smin[2] = wall_z_min - 64.0
            if smax[2] >= 1e8 and wall_z_max > -1e8:
                smax[2] = wall_z_max + 64.0
            if all(smin[k] > -1e8 and smax[k] < 1e8 and smin[k] < smax[k] for k in range(3)):
                # Ensure no playable spawn sits inside the detected 3D-skybox room
                has_spawn = False
                for ent in vmf.entities:
                    if ent.classname.lower() in ("info_player_teamspawn", "team_control_point", "path_track"):
                        ep_o = _parse_vec3_str(ent.properties.get("origin"))
                        if ep_o is not None and all(smin[k] <= ep_o[k] <= smax[k] for k in range(3)):
                            has_spawn = True
                            break
                if not has_spawn:
                    vmf_sky3d_box = ((smin[0], smin[1], smin[2]), (smax[0], smax[1], smax[2]))

        def _in_vmf_sky3d(pt: Vec3) -> bool:
            if vmf_sky3d_box is None:
                return False
            mn, mx = vmf_sky3d_box
            return (mn[0] - 2.0 <= pt[0] <= mx[0] + 2.0) and (mn[1] - 2.0 <= pt[1] <= mx[1] + 2.0) and (mn[2] - 2.0 <= pt[2] <= mx[2] + 2.0)

        overlays_out = _extract_vmf_overlays(vmf.entities, in_sky3d_fn=_in_vmf_sky3d)

        used_brush_ids: set[str] = set()
        brush_seq = 0

        def _append_world_brush(brush: Brush, fallback_prefix: str = "Brush") -> None:
            nonlocal brush_seq
            faces, bmin, bmax = brush_to_faces(brush)
            if not faces:
                return
            category, color = _classify_brush(brush)
            center = ((bmin[0] + bmax[0]) * 0.5, (bmin[1] + bmax[1]) * 0.5, (bmin[2] + bmax[2]) * 0.5)
            in_sky = _in_vmf_sky3d(center)
            disp_sides = [s for s in brush.sides if getattr(s, "dispinfo", None) is not None]
            if in_sky:
                if category == "skybox":
                    return
                if disp_sides:
                    disp_mats = {s.material.upper() for s in disp_sides}
                    for ds in disp_sides:
                        dn = _normalize(ds.normal)
                        best_f = None
                        best_dot = -2.0
                        for f in faces:
                            fn = f["normal"]
                            dp = fn[0] * dn[0] + fn[1] * dn[1] + fn[2] * dn[2]
                            if dp > best_dot:
                                best_dot = dp
                                best_f = f
                        if best_f is not None and len(best_f["verts"]) == 4:
                            ring = [(float(v[0]), float(v[1]), float(v[2])) for v in best_f["verts"]]
                            vmf_disp_records.append(
                                (
                                    ds.material.upper(),
                                    ring,
                                    ds.dispinfo,
                                    tuple(best_f["uaxis"]),
                                    tuple(best_f["vaxis"]),
                                    True,
                                )
                            )
                    for f in faces:
                        mat_u = (f.get("material") or "").upper()
                        if mat_u and mat_u not in disp_mats and not mat_u.startswith("TOOLS/"):
                            vmf_sky3d_faces.append(f)
                    return
                for f in faces:
                    mat_u = (f.get("material") or "").upper()
                    if mat_u and not mat_u.startswith("TOOLS/"):
                        vmf_sky3d_faces.append(f)
                return

            # Subdivide any real VMF `dispinfo` side into sculpted displacement triangles with vertex blend alphas
            if disp_sides:
                disp_mats = {s.material.upper() for s in disp_sides}
                for ds in disp_sides:
                    dn = _normalize(ds.normal)
                    # Find matching 4-vertex polygon in `faces` by closest normal
                    best_f = None
                    best_dot = -2.0
                    for f in faces:
                        fn = f["normal"]
                        dp = fn[0] * dn[0] + fn[1] * dn[1] + fn[2] * dn[2]
                        if dp > best_dot:
                            best_dot = dp
                            best_f = f
                    if best_f is not None and len(best_f["verts"]) == 4:
                        ring = [(float(v[0]), float(v[1]), float(v[2])) for v in best_f["verts"]]
                        vmf_disp_records.append(
                            (
                                ds.material.upper(),
                                ring,
                                ds.dispinfo,
                                tuple(best_f["uaxis"]),
                                tuple(best_f["vaxis"]),
                                False,
                            )
                        )
                if _in_vmf_play_env(center):
                    all_mins.append(bmin)
                    all_maxs.append(bmax)
                # Filter out disp faces and nodraw backing faces from flat box output
                kept_faces = [
                    f for f in faces
                    if f["material"].upper() not in disp_mats and not f["material"].upper().startswith("TOOLS/")
                ]
                if not kept_faces:
                    return
                faces = kept_faces

            # Water brush: record underwater volume + emit downward underside face so underwater views see the water surface
            water_top_faces = [
                f for f in faces
                if "water" in (f.get("material") or "").lower() and f["normal"][2] > 0.5
            ]
            if water_top_faces:
                wmat = water_top_faces[0]["material"].upper()
                water_volumes_out.append(
                    {
                        "mins": [round(bmin[0], 1), round(bmin[1], 1), round(bmin[2], 1)],
                        "maxs": [round(bmax[0], 1), round(bmax[1], 1), round(bmax[2], 1)],
                        "surface_z": round(bmax[2], 1),
                        "material": wmat,
                    }
                )
                for wf in list(water_top_faces):
                    faces.append(
                        {
                            "material": wf["material"],
                            "verts": list(reversed(wf["verts"])),
                            "normal": [-wf["normal"][0], -wf["normal"][1], -wf["normal"][2]],
                            "uaxis": wf["uaxis"],
                            "vaxis": wf["vaxis"],
                        }
                    )

            brush_seq += 1
            if category != "skybox":
                if _in_vmf_play_env(center):
                    all_mins.append(bmin)
                    all_maxs.append(bmax)
                if category == "world":
                    planes = [
                        (_normalize(s.normal), _dot(_normalize(s.normal), s.p1))
                        for s in brush.sides
                        if _length(s.normal) > 1e-6
                    ]
                    solid_ray_brushes.append((bmin, bmax, planes))

            cand_id = f"brush_{brush.solid_id}" if brush.solid_id else f"brush_{brush_seq}"
            if cand_id in used_brush_ids:
                cand_id = f"brush_{brush_seq}"
                while cand_id in used_brush_ids:
                    brush_seq += 1
                    cand_id = f"brush_{brush_seq}"
            used_brush_ids.add(cand_id)

            brushes_out.append(
                {
                    "id": cand_id,
                    "label": brush.label or f"{fallback_prefix} #{brush_seq}",
                    "category": category,
                    "color": color,
                    "mins": [round(v, 1) for v in bmin],
                    "maxs": [round(v, 1) for v in bmax],
                    "center": [round(v, 1) for v in center],
                    "size": [round(bmax[0] - bmin[0], 1), round(bmax[1] - bmin[1], 1), round(bmax[2] - bmin[2], 1)],
                    "material": faces[0]["material"],
                    "faces": faces,
                }
            )

        for brush in vmf.world_brushes:
            _append_world_brush(brush, "Brush")

        # VBSP merges `func_detail` solids into static world geometry (stairs, decks, roofs, trim).
        # Also promote visible structural brush entities (`func_door`, `func_brush`, `func_tracktrain`,
        # etc.) into `brushes_out` so doors, gates, and flatbeds render textured alongside world brushes
        # while retaining their entity metadata & I/O connections in `entities_out`.
        vmf_entities: list[Entity] = []
        promoted_brush_ent_ids: set[int] = set()
        for ent in vmf.entities:
            low_cls = ent.classname.lower()
            if low_cls == "func_detail":
                detail_prefix = ent.properties.get("targetname") or "Detail"
                for solid in ent.brushes:
                    _append_world_brush(solid, detail_prefix)
            else:
                if (
                    low_cls in _VISIBLE_VMF_BRUSH_ENTITIES
                    and ent.brushes
                    and str(ent.properties.get("StartDisabled", "0")).strip() != "1"
                    and str(ent.properties.get("rendermode", "0")).strip() != "10"
                ):
                    ent_prefix = ent.properties.get("targetname") or ent.classname
                    any_visible = False
                    for solid in ent.brushes:
                        mats = [s.material.lower() for s in solid.sides]
                        if all("toolsnodraw" in mt or "toolstrigger" in mt or "toolsclip" in mt for mt in mats):
                            continue
                        _append_world_brush(solid, ent_prefix)
                        if brushes_out and str(ent.properties.get("vrad_brush_cast_shadows", "0")).strip() != "1":
                            brushes_out[-1]["no_cast"] = True
                        any_visible = True
                    if any_visible:
                        promoted_brush_ent_ids.add(id(ent))
                vmf_entities.append(ent)

        # Build targetname -> position map and cache clipped brush-entity geometry for the output pass
        target_positions: dict[str, Vec3] = {}
        ent_geom_cache: list[tuple[Vec3, list[dict[str, Any]], list[float] | None, list[float] | None]] = []
        unique_model_specs: dict[str, tuple[str, int, int]] = {}

        for ent in vmf_entities:
            org = _parse_vec3_str(ent.properties.get("origin"))
            ent_faces: list[dict[str, Any]] = []
            eb_mins: list[Vec3] = []
            eb_maxs: list[Vec3] = []
            suppress_faces = id(ent) in promoted_brush_ent_ids
            for solid in ent.brushes:
                s_faces, smin, smax = brush_to_faces(solid)
                if not suppress_faces:
                    ent_faces.extend(s_faces)
                if s_faces:
                    eb_mins.append(smin)
                    eb_maxs.append(smax)

            bmin_list: list[float] | None = None
            bmax_list: list[float] | None = None
            if eb_mins and eb_maxs:
                bmin_e = (min(v[0] for v in eb_mins), min(v[1] for v in eb_mins), min(v[2] for v in eb_mins))
                bmax_e = (max(v[0] for v in eb_maxs), max(v[1] for v in eb_maxs), max(v[2] for v in eb_maxs))
                bmin_list = [round(bmin_e[0], 1), round(bmin_e[1], 1), round(bmin_e[2], 1)]
                bmax_list = [round(bmax_e[0], 1), round(bmax_e[1], 1), round(bmax_e[2], 1)]
                if org is None:
                    org = ((bmin_e[0] + bmax_e[0]) * 0.5, (bmin_e[1] + bmax_e[1]) * 0.5, (bmin_e[2] + bmax_e[2]) * 0.5)
            if org is None:
                org = (0.0, 0.0, 0.0)
            ent_geom_cache.append((org, ent_faces, bmin_list, bmax_list))

            tname = ent.properties.get("targetname", "")
            if tname:
                target_positions[tname] = org
            target_positions.setdefault(ent.classname, org)

            base_mdl, skin, body, _scale, mesh_key = _entity_model_spec(ent)
            if base_mdl and mesh_key:
                unique_model_specs[mesh_key] = (base_mdl, skin, body)

        # Extract unique posed/skinned prop 3D meshes from AssetCatalog when available
        if include_prop_meshes and catalog is not None:
            for mesh_key, (base_mdl, skin, body) in sorted(unique_model_specs.items()):
                mesh = extract_mdl_mesh(catalog, base_mdl, skin=skin, body=body, posed=True)
                if mesh is not None:
                    if mesh.unposed_fallback:
                        unposed_fallback_count += 1
                    prop_meshes[mesh_key] = mesh.to_dict()

        for e_idx, ent in enumerate(vmf_entities):
            org, ent_faces, bmin_list, bmax_list = ent_geom_cache[e_idx]
            cat, color = _classify_entity(ent)
            angles = _parse_vec3_str(ent.properties.get("angles")) or (0.0, 0.0, 0.0)
            _base_mdl, skin, body, scale, model_key = _entity_model_spec(ent)
            if (
                sky3d_info is not None
                and model_key
                and ent.classname.lower() in ("prop_static", "prop_dynamic", "prop_dynamic_override")
                and (_in_vmf_sky3d(org) or _in_vmf_sky3d((org[0], org[1], org[2] + 24.0)))
            ):
                sky3d_props_out.append(
                    {
                        "model": model_key,
                        "origin": [round(org[0], 1), round(org[1], 1), round(org[2], 1)],
                        "angles": [round(angles[0], 1), round(angles[1], 1), round(angles[2], 1)],
                        "scale": scale,
                        "ambient_cube": None,
                        "sun_vis": 1.0,
                    }
                )
                continue

            tname = ent.properties.get("targetname", "")
            ent_id = f"ent_{ent.entity_id or (e_idx + 1)}"
            entities_out.append(
                {
                    "id": ent_id,
                    "classname": ent.classname,
                    "targetname": tname,
                    "category": cat,
                    "color": color,
                    "origin": [round(org[0], 1), round(org[1], 1), round(org[2], 1)],
                    "angles": [round(angles[0], 1), round(angles[1], 1), round(angles[2], 1)],
                    "model": model_key,
                    "skin": skin,
                    "body": body,
                    "scale": scale,
                    "mins": bmin_list,
                    "maxs": bmax_list,
                    "faces": ent_faces,
                    "properties": dict(ent.properties),
                    "connections": [
                        {
                            "output": c.output,
                            "target": c.target,
                            "input": c.input_name,
                            "parameter": c.param,
                            "delay": c.delay,
                        }
                        for c in ent.connections
                    ],
                }
            )

            for c_idx, conn in enumerate(ent.connections):
                dst_pos = target_positions.get(conn.target)
                if dst_pos is not None and _length(_sub(dst_pos, org)) > 1.0:
                    io_out.append(
                        {
                            "id": f"io_{e_idx}_{c_idx}",
                            "source_id": ent_id,
                            "source_name": tname or ent.classname,
                            "output": conn.output,
                            "target": conn.target,
                            "input": conn.input_name,
                            "parameter": conn.param,
                            "from": [round(org[0], 1), round(org[1], 1), round(org[2], 1)],
                            "to": [round(dst_pos[0], 1), round(dst_pos[1], 1), round(dst_pos[2], 1)],
                        }
                    )

        payload_track = _extract_payload_track(vmf)

    lightmap_info: dict[str, Any] | None = None
    skybox_faces: dict[str, str] | None = None

    with ExitStack() as stack:
        effective_catalog: Any = catalog
        if bsp_geo is not None and source_str is not None:
            # Mount the BSP's embedded Lump 40 pakfile on top of TF2 VPKs so community/packed
            # materials, VTF textures, and custom static props render identically to in-game.
            effective_catalog = stack.enter_context(
                open_bsp_pak_overlay(source_str, base_catalog=catalog)
            )

        if bsp_geo is not None:
            bsp_world_verts = bsp_geo["world_verts_flat"]
            bsp_world_uvs = bsp_geo.get("world_uvs_flat", [])
            bsp_world_luvs = bsp_geo.get("world_luvs_flat", [])
            bsp_world_alphas = bsp_geo.get("world_alphas_flat", [])
            bsp_world_mats = bsp_geo.get("world_mat_table", [])
            bsp_world_tri_mats = bsp_geo.get("world_tri_mats", [])
            bsp_world_tri_comps = bsp_geo.get("world_tri_comps", [])
            pvs_components_out = bsp_geo.get("pvs_components", [])
            glass_hints_out = bsp_geo.get("glass_hints", [])
            sky3d_info = bsp_geo.get("sky3d")
            sky3d_world_verts = bsp_geo.get("sky3d_verts_flat", [])
            sky3d_world_uvs = bsp_geo.get("sky3d_uvs_flat", [])
            sky3d_world_luvs = bsp_geo.get("sky3d_luvs_flat", [])
            sky3d_world_alphas = bsp_geo.get("sky3d_alphas_flat", [])
            sky3d_world_tri_mats = bsp_geo.get("sky3d_tri_mats", [])
            overlays_out = bsp_geo.get("overlays", [])
            water_volumes_out = bsp_geo.get("water_volumes", [])
            lightmap_info = bsp_geo.get("lightmap")
            if lightmap_info and int(lightmap_info.get("overflow_count", 0)) > 0:
                diagnostics.append(
                    Diagnostic(
                        code="LIGHTMAP_OVERFLOW",
                        severity="warning",
                        stage="preview",
                        message=f"Lightmap atlas overflowed for {lightmap_info['overflow_count']} faces; those faces fall back to neutral lighting.",
                    )
                )
            all_mins.append(bsp_geo["bounds_min"])
            all_maxs.append(bsp_geo["bounds_max"])

            # Convert BSP entities (including connections) for lighting, tonemap, ropes, sprites, and I/O
            all_bsp_ents: list[Entity] = []
            for re_ent in bsp_geo["raw_entities"]:
                r_conns: list[Connection] = []
                for out_name, raw_val in re_ent["raw_connections"]:
                    sep = "\x1b" if "\x1b" in raw_val else ","
                    parts = raw_val.split(sep)
                    if len(parts) >= 2:
                        r_conns.append(
                            Connection(
                                output=out_name,
                                target=parts[0],
                                input_name=parts[1],
                                param=parts[2] if len(parts) > 2 else "",
                            )
                        )
                all_bsp_ents.append(Entity(classname=re_ent["classname"], properties=dict(re_ent["properties"]), connections=r_conns))
            lighting_info = _extract_lighting(
                all_bsp_ents,
                is_hdr=bool(lightmap_info and lightmap_info.get("hdr")),
                has_cubemaps=bool(bsp_geo.get("has_cubemaps", False)),
            )
            ropes_out = _extract_ropes(all_bsp_ents)
            sprites_out, beams_out = _extract_sprites_and_beams(all_bsp_ents)

            tmp_vmf = VMFMap(skyname=bsp_geo["skyname"])
            bsp_ent_light: list[tuple[list[float] | None, float | None, int | None, int]] = []
            model_bounds = bsp_geo["model_bounds"]
            for re_ent, full_ent in zip(bsp_geo["raw_entities"], all_bsp_ents):
                props = dict(re_ent["properties"])
                cls = re_ent["classname"]
                low_cls = cls.lower()
                if low_cls in (
                    "light",
                    "light_spot",
                    "env_cubemap",
                    "info_overlay",
                    "infodecal",
                    "env_soundscape",
                    "ambient_generic",
                    "keyframe_rope",
                    "move_rope",
                    "env_sprite",
                    "point_spotlight",
                    "env_lightglow",
                    "info_particle_system",
                    "prop_detail",
                ):
                    continue
                if "origin" not in props and props.get("model") in model_bounds:
                    mb_min, mb_max = model_bounds[props["model"]]
                    props["origin"] = (
                        f"{(mb_min[0] + mb_max[0]) * 0.5:.1f} "
                        f"{(mb_min[1] + mb_max[1]) * 0.5:.1f} "
                        f"{(mb_min[2] + mb_max[2]) * 0.5:.1f}"
                    )
                tmp_vmf.entities.append(Entity(classname=cls, properties=props, connections=full_ent.connections))
                bsp_ent_light.append((re_ent.get("ambient_cube"), re_ent.get("sun_vis"), None, int(re_ent.get("comp", -1))))

            # Add static props from Game Lump `sprp` (preserving original prop_index for sp_hdr_*.vhv!)
            unique_model_specs_bsp: dict[str, tuple[str, int, int]] = {}
            for ent in tmp_vmf.entities:
                base_mdl, skin, body, _scale, mesh_key = _entity_model_spec(ent)
                if base_mdl and mesh_key:
                    unique_model_specs_bsp[mesh_key] = (base_mdl, skin, body)
            for sp in bsp_geo["static_props"]:
                mpath = sp["model"]
                sp_skin = max(0, int(sp.get("skin", 0)))
                mesh_key = f"{mpath}#s{sp_skin}b0" if sp_skin != 0 else mpath
                unique_model_specs_bsp[mesh_key] = (mpath, sp_skin, 0)
                org = sp["origin"]
                ang = sp["angles"]
                tmp_vmf.entities.append(
                    Entity(
                        classname="prop_static",
                        properties={
                            "model": mpath,
                            "skin": str(sp_skin),
                            "origin": f"{org[0]:.1f} {org[1]:.1f} {org[2]:.1f}",
                            "angles": f"{ang[0]:.1f} {ang[1]:.1f} {ang[2]:.1f}",
                        },
                    )
                )
                bsp_ent_light.append((sp.get("ambient_cube"), sp.get("sun_vis"), sp.get("prop_index"), int(sp.get("comp", -1))))

            for sp in bsp_geo.get("sky3d_static_props", []):
                mpath = sp["model"]
                sp_skin = max(0, int(sp.get("skin", 0)))
                mesh_key = f"{mpath}#s{sp_skin}b0" if sp_skin != 0 else mpath
                unique_model_specs_bsp[mesh_key] = (mpath, sp_skin, 0)
                org = sp["origin"]
                ang = sp["angles"]
                sky3d_props_out.append(
                    {
                        "model": mesh_key,
                        "origin": [round(org[0], 1), round(org[1], 1), round(org[2], 1)],
                        "angles": [round(ang[0], 1), round(ang[1], 1), round(ang[2], 1)],
                        "scale": 1.0,
                        "ambient_cube": sp.get("ambient_cube"),
                        "sun_vis": sp.get("sun_vis", 1.0),
                        "_prop_index": sp.get("prop_index"),
                        "_base_mdl": mpath,
                    }
                )

            extracted_bsp_meshes: dict[str, Any] = {}
            if include_prop_meshes and effective_catalog is not None:
                for mesh_key, (base_mdl, skin, body) in sorted(unique_model_specs_bsp.items()):
                    mesh = extract_mdl_mesh(
                        effective_catalog,
                        base_mdl,
                        preferred_lod=2,
                        max_triangles=8000,
                        skin=skin,
                        body=body,
                        posed=True,
                    )
                    if mesh is not None:
                        if mesh.unposed_fallback:
                            unposed_fallback_count += 1
                        extracted_bsp_meshes[mesh_key] = mesh
                        prop_meshes[mesh_key] = mesh.to_dict()

            # Decode VRAD baked static-prop vertex lighting (`sp_hdr_<idx>.vhv`) from BSP pakfile when `[studio]` is available
            _mdl_cache_vhv: dict[str, Any] = {}
            _src_idx_cache: dict[str, Any] = {}
            _studio_mdl_cls: Any = None
            _studio_fs_inst: Any = None
            _np_mod: Any = None
            if include_prop_meshes and effective_catalog is not None:
                try:
                    import numpy as _np

                    from tf2_forge.preview.mdl_mesh import _CatalogStudioFS
                    from tf2_forge.studio.mdl import MDL as _StudioMDL

                    _studio_mdl_cls = _StudioMDL
                    _studio_fs_inst = _CatalogStudioFS(effective_catalog)
                    _np_mod = _np
                except ImportError:
                    _studio_mdl_cls = None

            def _baked_vc_b64(prop_idx: int | None, base_mdl: str | None, mesh_key: str | None) -> str | None:
                if prop_idx is None or not base_mdl or not mesh_key or _studio_mdl_cls is None or effective_catalog is None:
                    return None
                mesh_obj = extracted_bsp_meshes.get(mesh_key)
                if mesh_obj is None or not mesh_obj.source_vert_indices:
                    return None
                vhv_entry = effective_catalog.get(f"sp_hdr_{prop_idx}.vhv") or effective_catalog.get(f"sp_{prop_idx}.vhv")
                if vhv_entry is None:
                    return None
                try:
                    mdl_inst = _mdl_cache_vhv.get(base_mdl)
                    if mdl_inst is None:
                        mdl_inst = _studio_mdl_cls(_studio_fs_inst, base_mdl)
                        _mdl_cache_vhv[base_mdl] = mdl_inst
                    baked_cols = mdl_inst.baked(vhv_entry.read_bytes())
                except Exception:
                    return None
                if baked_cols is None or len(baked_cols) == 0:
                    return None
                idx_arr = _src_idx_cache.get(mesh_key)
                if idx_arr is None:
                    idx_arr = _np_mod.asarray(mesh_obj.source_vert_indices, dtype=_np_mod.int64)
                    _src_idx_cache[mesh_key] = idx_arr
                n_cols = len(baked_cols)
                valid = (idx_arr >= 0) & (idx_arr < n_cols)
                sel = _np_mod.zeros((len(idx_arr), 3), dtype=_np_mod.float32)
                if _np_mod.any(valid):
                    sel[valid] = baked_cols[idx_arr[valid]]
                pos_mask = sel > 0.0
                enc = _np_mod.zeros_like(sel)
                enc[pos_mask] = (_np_mod.log2(sel[pos_mask] + (1.0 / 64.0)) + 6.0) * (255.0 / 14.0)
                q_u8 = _np_mod.clip(_np_mod.rint(enc), 0.0, 255.0).astype(_np_mod.uint8)
                return base64.b64encode(q_u8.tobytes()).decode("ascii")

            for sp3 in sky3d_props_out:
                pidx = sp3.pop("_prop_index", None)
                bmdl = sp3.pop("_base_mdl", None)
                bvc = _baked_vc_b64(pidx, bmdl, sp3.get("model"))
                if bvc is not None:
                    sp3["baked_vc_b64"] = bvc

            target_positions_b: dict[str, Vec3] = {}
            ent_centers_b: list[Vec3] = []
            for ent in tmp_vmf.entities:
                org = _parse_vec3_str(ent.properties.get("origin")) or (0.0, 0.0, 0.0)
                ent_centers_b.append(org)
                tname = ent.properties.get("targetname", "")
                if tname:
                    target_positions_b[tname] = org
                target_positions_b.setdefault(ent.classname, org)

            for e_idx, ent in enumerate(tmp_vmf.entities):
                org = ent_centers_b[e_idx]
                cat, color = _classify_entity(ent)
                angles = _parse_vec3_str(ent.properties.get("angles")) or (0.0, 0.0, 0.0)
                base_mdl, skin, body, scale, model_key = _entity_model_spec(ent)
                tname = ent.properties.get("targetname", "")
                ent_id = f"ent_{e_idx + 1}"
                acube, svis, sp_idx, ent_comp = bsp_ent_light[e_idx] if e_idx < len(bsp_ent_light) else (None, None, None, -1)
                ent_dict: dict[str, Any] = {
                    "id": ent_id,
                    "classname": ent.classname,
                    "targetname": tname,
                    "category": cat,
                    "color": color,
                    "origin": [round(org[0], 1), round(org[1], 1), round(org[2], 1)],
                    "angles": [round(angles[0], 1), round(angles[1], 1), round(angles[2], 1)],
                    "model": model_key,
                    "skin": skin,
                    "body": body,
                    "scale": scale,
                    "mins": None,
                    "maxs": None,
                    "faces": [],
                    "properties": dict(ent.properties),
                    "connections": [
                        {"output": c.output, "target": c.target, "input": c.input_name, "parameter": c.param, "delay": c.delay}
                        for c in ent.connections
                    ],
                }
                bvc = _baked_vc_b64(sp_idx, base_mdl, model_key)
                if bvc is not None:
                    ent_dict["baked_vc_b64"] = bvc
                elif acube is not None:
                    ent_dict["ambient_cube"] = acube
                    ent_dict["sun_vis"] = 1.0 if svis is None else svis
                if ent.classname == "prop_static" and not ent.connections:
                    ent_dict["properties"] = {}
                if ent_comp >= 0:
                    ent_dict["comp"] = ent_comp
                entities_out.append(ent_dict)
                for c_idx, conn in enumerate(ent.connections):
                    dst_pos = target_positions_b.get(conn.target)
                    if dst_pos is not None and _length(_sub(dst_pos, org)) > 1.0:
                        io_out.append(
                            {
                                "id": f"io_{e_idx}_{c_idx}",
                                "source_id": ent_id,
                                "source_name": tname or ent.classname,
                                "output": conn.output,
                                "target": conn.target,
                                "input": conn.input_name,
                                "parameter": conn.param,
                                "from": [round(org[0], 1), round(org[1], 1), round(org[2], 1)],
                                "to": [round(dst_pos[0], 1), round(dst_pos[1], 1), round(dst_pos[2], 1)],
                            }
                        )
            payload_track = _extract_payload_track(tmp_vmf)

        if unposed_fallback_count > 0:
            diagnostics.append(
                Diagnostic(
                    code="MDL_UNPOSED_FALLBACK",
                    severity="warning",
                    stage="preview",
                    message=f"{unposed_fallback_count} prop model(s) used unposed fallback (install optional `.[studio]` deps for exact TF2 idle bone posing & skins).",
                )
            )

        # Decode real TF2 `.vtf` textures for world brushes, BSP faces, overlays, sprites, and 3D props
        textures: dict[str, dict[str, Any]] = {}
        if include_textures and effective_catalog is not None:
            world_ordered_mats: list[str] = []
            prop_ordered_mats: list[str] = []
            seen_mats: set[str] = set()

            def _queue_mat(raw_mat: str, bucket: list[str]) -> None:
                key = (raw_mat or "").replace("\\", "/").strip().lstrip("/").upper()
                if not key or key.startswith("TOOLS/") or key in seen_mats:
                    return
                seen_mats.add(key)
                bucket.append(key)

            for b in brushes_out:
                if b["category"] in ("skybox", "trigger", "clip"):
                    continue
                for f in b.get("faces", []):
                    _queue_mat(f.get("material", ""), world_ordered_mats)
            for bsp_m in bsp_world_mats:
                _queue_mat(bsp_m, world_ordered_mats)
            for rec in vmf_disp_records:
                _queue_mat(rec[0], world_ordered_mats)
            for sf in vmf_sky3d_faces:
                _queue_mat(sf.get("material", ""), world_ordered_mats)
            for ov in overlays_out:
                _queue_mat(ov.get("material", ""), world_ordered_mats)
            for sp in sprites_out:
                _queue_mat(sp.get("material", ""), world_ordered_mats)
            if beams_out:
                _queue_mat("SPRITES/GLOW_TEST02", world_ordered_mats)
                _queue_mat("SPRITES/LIGHT_GLOW03", world_ordered_mats)
            for pm in prop_meshes.values():
                for sm in pm.get("submeshes", []):
                    _queue_mat(sm.get("material", ""), prop_ordered_mats)

            # Never truncate world brush materials; decode prop materials up to a generous total budget.
            total_budget = max(512, len(world_ordered_mats))
            mats_to_decode = world_ordered_mats + prop_ordered_mats[: max(0, total_budget - len(world_ordered_mats))]

            # Match studio's 512px texture resolution on authored maps; keep massive stock BSPs lean (128px / 256px alpha)
            max_dim = 128 if len(mats_to_decode) > 150 else 512
            alpha_dim = 256 if len(mats_to_decode) > 150 else 512
            for mat_key in mats_to_decode:
                decoded = decode_material_texture(effective_catalog, mat_key, max_dim=max_dim)
                if decoded is not None and decoded.alpha_cutout and max(decoded.orig_width, decoded.orig_height) > max_dim and alpha_dim > max_dim:
                    hi_res = decode_material_texture(effective_catalog, mat_key, max_dim=alpha_dim)
                    if hi_res is not None:
                        decoded = hi_res
                if decoded is not None:
                    textures[mat_key] = decoded.to_dict()

            resolved_sky = vmf.skyname if vmf else (bsp_geo["skyname"] if bsp_geo else "none")
            skybox_faces = decode_skybox_faces(effective_catalog, resolved_sky, max_dim=256)

        # Subdivide VMF displacements & tessellate VMF 3D-skybox faces using exact decoded texture dimensions
        # Filter glass_hints_out using resolved VMT material mode (2=translucent, 4=additive, 5=refract)
        if glass_hints_out:
            filtered_hints: list[list[float]] = []
            for gh in glass_hints_out:
                if len(gh) >= 8:
                    tinfo = textures.get(str(gh[7]))
                    if tinfo and int(tinfo.get("mode", 0)) in (2, 4, 5):
                        filtered_hints.append(gh[:7])
                else:
                    filtered_hints.append(gh)
            glass_hints_out = filtered_hints

        if vmf is not None and (vmf_disp_records or vmf_sky3d_faces):
            vmf_mat_to_idx: dict[str, int] = {m: i for i, m in enumerate(bsp_world_mats)}

            def _vmf_mat_idx(mkey: str) -> int:
                idx = vmf_mat_to_idx.get(mkey)
                if idx is None:
                    idx = len(bsp_world_mats)
                    vmf_mat_to_idx[mkey] = idx
                    bsp_world_mats.append(mkey)
                return idx

            def _uv_of(pt: Vec3, ua: Sequence[float], va: Sequence[float], ow: float, oh: float) -> tuple[float, float]:
                us = ua[4] if len(ua) > 4 and abs(ua[4]) > 1e-6 else 0.25
                vs = va[4] if len(va) > 4 and abs(va[4]) > 1e-6 else 0.25
                u = ((ua[0] * pt[0] + ua[1] * pt[1] + ua[2] * pt[2]) / us + ua[3]) / ow
                v = ((va[0] * pt[0] + va[1] * pt[1] + va[2] * pt[2]) / vs + va[3]) / oh
                return round(u, 4), round(v, 4)

            for mkey, ring, di, ua, va, in_sky_disp in vmf_disp_records:
                dst_v = sky3d_world_verts if in_sky_disp else bsp_world_verts
                dst_u = sky3d_world_uvs if in_sky_disp else bsp_world_uvs
                dst_a = sky3d_world_alphas if in_sky_disp else bsp_world_alphas
                dst_m = sky3d_world_tri_mats if in_sky_disp else bsp_world_tri_mats
                tinfo = textures.get(mkey, {})
                ow = float(tinfo.get("orig_width") or 512.0)
                oh = float(tinfo.get("orig_height") or 512.0)
                mi = _vmf_mat_idx(mkey)
                sp = di.startposition
                best_i = min(range(4), key=lambda k: _length(_sub(ring[k], sp)))
                # Source VBSP walks row along edge 0->1 (CW) and col along 0->3; our brush_to_faces ring is CCW, so match corners
                c0 = ring[best_i]
                c_next = ring[(best_i + 1) % 4]
                c_opp = ring[(best_i + 2) % 4]
                c_prev = ring[(best_i + 3) % 4]
                # Choose row direction matching dispinfo grid orientation: for top face, row=+Y, col=+X
                # In CCW top face from (x0,y0,z), c_next=(x1,y0,z) (+X=col) and c_prev=(x0,y1,z) (+Y=row)
                c_row = c_prev
                c_col = c_next
                gn = (1 << di.power) + 1
                pts_grid: list[list[Vec3]] = []
                base_grid: list[list[Vec3]] = []
                al_grid: list[list[float]] = []
                for r_i in range(gn):
                    fr = r_i / (gn - 1)
                    left = (
                        c0[0] + (c_row[0] - c0[0]) * fr,
                        c0[1] + (c_row[1] - c0[1]) * fr,
                        c0[2] + (c_row[2] - c0[2]) * fr,
                    )
                    right = (
                        c_col[0] + (c_opp[0] - c_col[0]) * fr,
                        c_col[1] + (c_opp[1] - c_col[1]) * fr,
                        c_col[2] + (c_opp[2] - c_col[2]) * fr,
                    )
                    row_p: list[Vec3] = []
                    row_b: list[Vec3] = []
                    row_a: list[float] = []
                    for c_i in range(gn):
                        fc = c_i / (gn - 1)
                        bx = left[0] + (right[0] - left[0]) * fc
                        by = left[1] + (right[1] - left[1]) * fc
                        bz = left[2] + (right[2] - left[2]) * fc
                        dn = di.normals[r_i][c_i]
                        dd = float(di.distances[r_i][c_i])
                        pt = (bx + dn[0] * dd, by + dn[1] * dd, bz + dn[2] * dd)
                        row_b.append((bx, by, bz))
                        row_p.append(pt)
                        alp = float(di.alphas[r_i][c_i]) / 255.0 if di.alphas is not None else 0.0
                        row_a.append(max(0.0, min(1.0, alp)))
                    pts_grid.append(row_p)
                    base_grid.append(row_b)
                    al_grid.append(row_a)
                for r_i in range(gn - 1):
                    for c_i in range(gn - 1):
                        p00, p10, p11, p01 = pts_grid[r_i][c_i], pts_grid[r_i + 1][c_i], pts_grid[r_i + 1][c_i + 1], pts_grid[r_i][c_i + 1]
                        b00, b10, b11, b01 = base_grid[r_i][c_i], base_grid[r_i + 1][c_i], base_grid[r_i + 1][c_i + 1], base_grid[r_i][c_i + 1]
                        a00, a10, a11, a01 = al_grid[r_i][c_i], al_grid[r_i + 1][c_i], al_grid[r_i + 1][c_i + 1], al_grid[r_i][c_i + 1]
                        for va_p, vb_p, vc_p, ub_a, ub_b, ub_c, al_a, al_b, al_c in (
                            (p00, p01, p11, b00, b01, b11, a00, a01, a11),
                            (p00, p11, p10, b00, b11, b10, a00, a11, a10),
                        ):
                            nn = _normalize(_cross(_sub(vb_p, va_p), _sub(vc_p, va_p)))
                            for pv in (va_p, vb_p, vc_p):
                                dst_v.extend((round(pv[0], 1), round(pv[1], 1), round(pv[2], 1), round(nn[0], 3), round(nn[1], 3), round(nn[2], 3), 0.55, 0.52, 0.45))
                            u1, v1 = _uv_of(ub_a, ua, va, ow, oh)
                            u2, v2 = _uv_of(ub_b, ua, va, ow, oh)
                            u3, v3 = _uv_of(ub_c, ua, va, ow, oh)
                            dst_u.extend((u1, v1, u2, v2, u3, v3))
                            dst_a.extend((round(al_a, 3), round(al_b, 3), round(al_c, 3)))
                            dst_m.append(mi)

            for sf in vmf_sky3d_faces:
                mkey = (sf.get("material") or "").upper()
                if not mkey or mkey.startswith("TOOLS/"):
                    continue
                tinfo = textures.get(mkey, {})
                ow = float(tinfo.get("orig_width") or 512.0)
                oh = float(tinfo.get("orig_height") or 512.0)
                mi = _vmf_mat_idx(mkey)
                vs = sf["verts"]
                nn = sf["normal"]
                ua, va = sf["uaxis"], sf["vaxis"]
                for i in range(1, len(vs) - 1):
                    for pv in (vs[0], vs[i], vs[i + 1]):
                        pt = (float(pv[0]), float(pv[1]), float(pv[2]))
                        sky3d_world_verts.extend((round(pt[0], 1), round(pt[1], 1), round(pt[2], 1), round(nn[0], 3), round(nn[1], 3), round(nn[2], 3), 0.55, 0.52, 0.48))
                        u_c, v_c = _uv_of(pt, ua, va, ow, oh)
                        sky3d_world_uvs.extend((u_c, v_c))
                        sky3d_world_alphas.append(0.0)
                    sky3d_world_tri_mats.append(mi)

        # Coarse GPU-accelerated lightmap + prop ambient cubes + PVS shell bake for VMF/Python previews
        if vmf is not None and lightmap_info is None and include_textures and brushes_out:
            try:
                from tf2_forge.preview.vmf_lightmap import bake_vmf_lightmap, parse_texlights

                rad_entry = effective_catalog.get("lights.rad") if effective_catalog is not None else None
                texl = parse_texlights(rad_entry.read_bytes().decode("latin-1", errors="ignore")) if rad_entry is not None else {}

                baked = bake_vmf_lightmap(
                    vmf,
                    brushes=brushes_out,
                    bsp_world_verts=bsp_world_verts,
                    bsp_world_mats=bsp_world_mats,
                    bsp_world_tri_mats=bsp_world_tri_mats,
                    sky3d_info=sky3d_info,
                    sky3d_world_verts=sky3d_world_verts,
                    sky3d_world_tri_mats=sky3d_world_tri_mats,
                    sky3d_props=sky3d_props_out,
                    entities=entities_out,
                    prop_meshes=prop_meshes,
                    overlays=overlays_out,
                    water_volumes=water_volumes_out,
                    textures=textures,
                    texlights=texl,
                )
                if baked is not None:
                    lightmap_info = baked["lightmap"]
                    bsp_world_luvs = baked["bsp_world_luvs"]
                    sky3d_world_luvs = baked["sky3d_world_luvs"]
                    if baked["pvs_components"]:
                        pvs_components_out = baked["pvs_components"]
                    if baked["bsp_world_tri_comps"]:
                        bsp_world_tri_comps = baked["bsp_world_tri_comps"]
            except Exception as exc:
                diagnostics.append(
                    Diagnostic(
                        code="VMF_LIGHTMAP_ERROR",
                        severity="warning",
                        stage="preview",
                        message=f"VMF coarse lightmap bake failed (falling back to live preview lighting): {exc}",
                    )
                )

    # Expand world bounds with nav areas if nav-only preview
    if nav_data is not None:
        for area in nav_data.areas:
            for c in area.corners:
                all_mins.append(c)
                all_maxs.append(c)

    if all_mins and all_maxs:
        bounds_min: Vec3 = (
            min(v[0] for v in all_mins),
            min(v[1] for v in all_mins),
            min(v[2] for v in all_mins),
        )
        bounds_max: Vec3 = (
            max(v[0] for v in all_maxs),
            max(v[1] for v in all_maxs),
            max(v[2] for v in all_maxs),
        )
    else:
        bounds_min, bounds_max = (-512.0, -512.0, 0.0), (512.0, 512.0, 256.0)

    # Collect vantage points for real 3D sightline raycasting
    vantages: list[tuple[str, Vec3]] = []
    red_spawns = [
        e
        for e in entities_out
        if e["classname"] == "info_player_teamspawn"
        and str(e["properties"].get("TeamNum", e["properties"].get("team_num", ""))) == "2"
    ]
    blu_spawns = [
        e
        for e in entities_out
        if e["classname"] == "info_player_teamspawn"
        and str(e["properties"].get("TeamNum", e["properties"].get("team_num", ""))) == "3"
    ]
    if red_spawns:
        p = red_spawns[0]["origin"]
        vantages.append(("RED spawn", (p[0], p[1], p[2] + 64.0)))
    if blu_spawns:
        p = blu_spawns[0]["origin"]
        vantages.append(("BLU spawn", (p[0], p[1], p[2] + 64.0)))
    for e in entities_out:
        if e["classname"] == "team_control_point":
            p = e["origin"]
            label = e["properties"].get("point_printname") or e["targetname"] or "Control point"
            vantages.append((label, (p[0], p[1], p[2] + 64.0)))
    # Add up to 6 distinct elevated / sniper nav areas as high-ground sightline vantages
    if nav_data is not None:
        sniper_areas = [a for a in nav_data.areas if "SNIPER_SPOT" in a.attributes]
        if not sniper_areas:
            sniper_areas = sorted(nav_data.areas, key=lambda a: a.center[2], reverse=True)
        picked_v: list[Vec3] = []
        for a in sniper_areas:
            pt = (a.center[0], a.center[1], a.center[2] + 64.0)
            if all(_length(_sub(pt, prev)) > 360.0 for prev in picked_v):
                picked_v.append(pt)
                vantages.append((f"Nav #{a.area_id}", pt))
                if len(picked_v) >= 6:
                    break
    # Also add pickup locations as courtyard flank vantages if few vantages exist
    if len(vantages) < 6:
        for e in entities_out:
            if e["category"] == "pickup":
                pt = (e["origin"][0], e["origin"][1], e["origin"][2] + 64.0)
                if all(_length(_sub(pt, existing[1])) > 320.0 for existing in vantages):
                    vantages.append((e["classname"].replace("item_", ""), pt))
                    if len(vantages) >= 10:
                        break

    # Only cast brush-occluded sightlines when solid brush planes are available (VMF/.py);
    # skip synthetic rays on compiled .bsp maps so walls/mountains aren't falsely reported unobstructed.
    sightlines = (
        _compute_sightlines(solid_ray_brushes, vantages, warn_hu=sightline_warn_hu)
        if solid_ray_brushes
        else []
    )

    # Smart camera presets tailored to this specific map
    cx = (bounds_min[0] + bounds_max[0]) * 0.5
    cy = (bounds_min[1] + bounds_max[1]) * 0.5
    cz = (bounds_min[2] + bounds_max[2]) * 0.5
    span = max(bounds_max[0] - bounds_min[0], bounds_max[1] - bounds_min[1], 600.0)
    presets: list[dict[str, Any]] = [
        {"id": "iso", "label": "Iso", "target": [round(cx, 1), round(cy, 1), round(cz, 1)], "dist": round(span * 1.18, 1), "yaw": -48, "pitch": 36, "mode": "3d"},
        {"id": "top", "label": "Top", "target": [round(cx, 1), round(cy, 1), round(cz, 1)], "dist": round(span * 1.15, 1), "yaw": 0, "pitch": 89, "mode": "2d"},
    ]
    cps = [e for e in entities_out if e["classname"] == "team_control_point"]
    if cps:
        mid_cp = cps[len(cps) // 2]["origin"]
        presets.append({"id": "mid", "label": "Mid CP" if len(cps) == 1 else "CP Mid", "target": mid_cp, "dist": 900, "yaw": -45, "pitch": 32, "mode": "3d"})
    def _pick_initial_spawn(spawns: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not spawns:
            return None
        enabled = [s for s in spawns if str(s["properties"].get("StartDisabled", "0")).strip() != "1"]
        pool = enabled if enabled else spawns
        # Pick the spawn closest to the enabled group's centroid so the user starts cleanly inside the room
        if len(pool) <= 2:
            return pool[0]
        cx_s = sum(s["origin"][0] for s in pool) / len(pool)
        cy_s = sum(s["origin"][1] for s in pool) / len(pool)
        cz_s = sum(s["origin"][2] for s in pool) / len(pool)
        return min(
            pool,
            key=lambda s: (s["origin"][0] - cx_s) ** 2 + (s["origin"][1] - cy_s) ** 2 + (s["origin"][2] - cz_s) ** 2,
        )

    red_init = _pick_initial_spawn(red_spawns)
    blu_init = _pick_initial_spawn(blu_spawns)
    if red_init is not None:
        ro = red_init["origin"]
        ryaw = red_init["angles"][1] if red_init.get("angles") else 0.0
        presets.append(
            {
                "id": "red",
                "label": "RED spawn",
                "target": ro,
                "dist": 420,
                "yaw": (ryaw + 180.0) % 360.0,
                "pitch": 22,
                "fly_pos": [round(ro[0], 1), round(ro[1], 1), round(ro[2] + 64.0, 1)],
                "fly_yaw": round(ryaw, 1),
                "fly_pitch": -4,
                "mode": "fly",
                "team": "red",
            }
        )
    if blu_init is not None:
        bo = blu_init["origin"]
        byaw = blu_init["angles"][1] if blu_init.get("angles") else 180.0
        presets.append(
            {
                "id": "blu",
                "label": "BLU spawn",
                "target": bo,
                "dist": 420,
                "yaw": (byaw + 180.0) % 360.0,
                "pitch": 22,
                "fly_pos": [round(bo[0], 1), round(bo[1], 1), round(bo[2] + 64.0, 1)],
                "fly_yaw": round(byaw, 1),
                "fly_pitch": -4,
                "mode": "fly",
                "team": "blu",
            }
        )

    stats = {
        "brush_count": len(brushes_out) if brushes_out else (bsp_geo["face_count"] + bsp_geo["disp_count"] if bsp_geo else 0),
        "world_brush_count": sum(1 for b in brushes_out if b["category"] == "world") if brushes_out else (bsp_geo["face_count"] + bsp_geo["disp_count"] if bsp_geo else 0),
        "bsp_triangle_count": bsp_geo["triangle_count"] if bsp_geo else 0,
        "bsp_displacement_count": bsp_geo["disp_count"] if bsp_geo else 0,
        "entity_count": len(entities_out),
        "prop_count": sum(1 for e in entities_out if e["category"] == "prop"),
        "prop_meshes_loaded": sum(1 for m in prop_meshes.values() if m.get("has_mesh")),
        "textures_loaded": len(textures),
        "io_count": len(io_out),
        "track_node_count": len(payload_track),
        "sightline_count": len(sightlines),
        "sightline_warnings": sum(1 for s in sightlines if s["warning"]),
        "nav_area_count": len(nav_data.areas) if nav_data else 0,
        "nav_link_count": len(nav_data.links) if nav_data else 0,
        "nav_snag_count": nav_data.snag_count if nav_data else 0,
        "nav_island_count": nav_data.island_count if nav_data else 0,
    }

    return PreviewScene(
        map_name=map_name,
        source_path=source_str,
        skyname=vmf.skyname if vmf else (bsp_geo["skyname"] if bsp_geo else "none"),
        bounds_min=bounds_min,
        bounds_max=bounds_max,
        brushes=brushes_out,
        bsp_world_verts=bsp_world_verts,
        bsp_world_uvs=bsp_world_uvs,
        bsp_world_luvs=bsp_world_luvs,
        bsp_world_alphas=bsp_world_alphas,
        bsp_world_mats=bsp_world_mats,
        bsp_world_tri_mats=bsp_world_tri_mats,
        bsp_world_tri_comps=bsp_world_tri_comps,
        pvs_components=pvs_components_out,
        glass_hints=glass_hints_out,
        sky3d=sky3d_info,
        sky3d_world_verts=sky3d_world_verts,
        sky3d_world_uvs=sky3d_world_uvs,
        sky3d_world_luvs=sky3d_world_luvs,
        sky3d_world_alphas=sky3d_world_alphas,
        sky3d_world_tri_mats=sky3d_world_tri_mats,
        sky3d_props=sky3d_props_out,
        overlays=overlays_out,
        water_volumes=water_volumes_out,
        sprites=sprites_out,
        beams=beams_out,
        lightmap=lightmap_info,
        skybox=skybox_faces,
        ropes=ropes_out,
        entities=entities_out,
        entity_io=io_out,
        payload_track=payload_track,
        sightlines=sightlines,
        prop_meshes=prop_meshes,
        textures=textures,
        lighting=lighting_info,
        nav=nav_data.to_dict() if nav_data else None,
        diagnostics=[d.to_dict() for d in diagnostics],
        camera_presets=presets,
        stats=stats,
    )
