"""VMF/Python map extraction, exact convex brush polyhedra, sightlines, and preview scene builder."""

from __future__ import annotations

import re
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tf2_forge.assets import AssetCatalog
from tf2_forge.config import TF2Install
from tf2_forge.maps.builder import load_map_script
from tf2_forge.maps.validate import Diagnostic, validate_vmf_structure
from tf2_forge.maps.vmf import Brush, Connection, Entity, Side, VMFMap, Vec3, _cross, _dot, _length, _sub
from tf2_forge.preview.bsp_scene import extract_bsp_preview_geometry, open_bsp_pak_overlay
from tf2_forge.preview.mdl_mesh import extract_mdl_mesh
from tf2_forge.preview.nav_mesh import NavMeshData, parse_nav_mesh, parse_nav_mesh_bytes
from tf2_forge.preview.vtf_decode import decode_material_texture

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
            sides.append(
                Side(
                    p1=(vals[0], vals[1], vals[2]),
                    p2=(vals[3], vals[4], vals[5]),
                    p3=(vals[6], vals[7], vals[8]),
                    material=d.get("material", "DEV/DEV_MEASUREGENERIC01B"),
                    uaxis=d.get("uaxis", ""),
                    vaxis=d.get("vaxis", ""),
                    side_id=int(d.get("id", "0")) if d.get("id", "0").isdigit() else 0,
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
    bsp_world_mats: list[str] = field(default_factory=list)
    bsp_world_tri_mats: list[int] = field(default_factory=list)
    textures: dict[str, dict[str, Any]] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "map_name": self.map_name,
            "source_path": self.source_path,
            "skyname": self.skyname,
            "bounds": {
                "min": [round(v, 1) for v in self.bounds_min],
                "max": [round(v, 1) for v in self.bounds_max],
            },
            "brushes": self.brushes,
            "bsp_world_verts": self.bsp_world_verts,
            "bsp_world_uvs": self.bsp_world_uvs,
            "bsp_world_mats": self.bsp_world_mats,
            "bsp_world_tri_mats": self.bsp_world_tri_mats,
            "entities": self.entities,
            "entity_io": self.entity_io,
            "payload_track": self.payload_track,
            "sightlines": self.sightlines,
            "prop_meshes": self.prop_meshes,
            "textures": self.textures,
            "nav": self.nav,
            "diagnostics": self.diagnostics,
            "camera_presets": self.camera_presets,
            "stats": self.stats,
        }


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
    all_mins: list[Vec3] = []
    all_maxs: list[Vec3] = []

    if vmf is not None:
        diagnostics.extend(validate_vmf_structure(vmf))
        for b_idx, brush in enumerate(vmf.world_brushes):
            faces, bmin, bmax = brush_to_faces(brush)
            if not faces:
                continue
            category, color = _classify_brush(brush)
            if category != "skybox":
                all_mins.append(bmin)
                all_maxs.append(bmax)
                if category == "world":
                    planes = [
                        (_normalize(s.normal), _dot(_normalize(s.normal), s.p1))
                        for s in brush.sides
                        if _length(s.normal) > 1e-6
                    ]
                    solid_ray_brushes.append((bmin, bmax, planes))

            center = ((bmin[0] + bmax[0]) * 0.5, (bmin[1] + bmax[1]) * 0.5, (bmin[2] + bmax[2]) * 0.5)
            brushes_out.append(
                {
                    "id": f"brush_{brush.solid_id or (b_idx + 1)}",
                    "label": brush.label or f"Brush #{b_idx + 1}",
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

        # Build targetname -> position map and cache clipped brush-entity geometry for the output pass
        target_positions: dict[str, Vec3] = {}
        ent_geom_cache: list[tuple[Vec3, list[dict[str, Any]], list[float] | None, list[float] | None]] = []
        unique_models: set[str] = set()

        for ent in vmf.entities:
            org = _parse_vec3_str(ent.properties.get("origin"))
            ent_faces: list[dict[str, Any]] = []
            eb_mins: list[Vec3] = []
            eb_maxs: list[Vec3] = []
            for solid in ent.brushes:
                s_faces, smin, smax = brush_to_faces(solid)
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

            model_str = ent.properties.get("model", "")
            if model_str and model_str.lower().endswith(".mdl"):
                unique_models.add(model_str.replace("\\", "/").lstrip("/").lower())

        # Extract unique prop 3D meshes from AssetCatalog when available
        if include_prop_meshes and catalog is not None:
            for model_key in sorted(unique_models):
                mesh = extract_mdl_mesh(catalog, model_key)
                if mesh is not None:
                    prop_meshes[model_key] = mesh.to_dict()

        for e_idx, ent in enumerate(vmf.entities):
            org, ent_faces, bmin_list, bmax_list = ent_geom_cache[e_idx]
            cat, color = _classify_entity(ent)
            angles = _parse_vec3_str(ent.properties.get("angles")) or (0.0, 0.0, 0.0)
            model_str = ent.properties.get("model", "")
            model_key = model_str.replace("\\", "/").lstrip("/").lower() if model_str.lower().endswith(".mdl") else None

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

    bsp_world_verts: list[float] = []
    bsp_world_uvs: list[float] = []
    bsp_world_mats: list[str] = []
    bsp_world_tri_mats: list[int] = []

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
            bsp_world_mats = bsp_geo.get("world_mat_table", [])
            bsp_world_tri_mats = bsp_geo.get("world_tri_mats", [])
            all_mins.append(bsp_geo["bounds_min"])
            all_maxs.append(bsp_geo["bounds_max"])

            # Convert BSP entities into the same entity + I/O + Payload track representation
            tmp_vmf = VMFMap(skyname=bsp_geo["skyname"])
            model_bounds = bsp_geo["model_bounds"]
            for re_ent in bsp_geo["raw_entities"]:
                props = dict(re_ent["properties"])
                cls = re_ent["classname"]
                # Filter noisy ambient/rendering point entities on giant Valve BSPs to keep scene crisp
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
                conns: list[Connection] = []
                for out_name, raw_val in re_ent["raw_connections"]:
                    sep = "\x1b" if "\x1b" in raw_val else ","
                    parts = raw_val.split(sep)
                    if len(parts) >= 2:
                        conns.append(
                            Connection(
                                output=out_name,
                                target=parts[0],
                                input_name=parts[1],
                                param=parts[2] if len(parts) > 2 else "",
                            )
                        )
                tmp_vmf.entities.append(Entity(classname=cls, properties=props, connections=conns))

            # Add static props from Game Lump `sprp` (skip tiny detail/lightcone/grass props on huge maps)
            unique_models_bsp: set[str] = set()
            for ent in tmp_vmf.entities:
                mstr = ent.properties.get("model", "")
                if mstr and mstr.lower().endswith(".mdl"):
                    unique_models_bsp.add(mstr.replace("\\", "/").lstrip("/").lower())
            for sp in bsp_geo["static_props"]:
                mpath = sp["model"]
                if any(tok in mpath for tok in ("light_cone", "spotlight", "grass", "weed", "shrub", "fern")):
                    continue
                unique_models_bsp.add(mpath)
                org = sp["origin"]
                ang = sp["angles"]
                tmp_vmf.entities.append(
                    Entity(
                        classname="prop_static",
                        properties={
                            "model": mpath,
                            "origin": f"{org[0]:.1f} {org[1]:.1f} {org[2]:.1f}",
                            "angles": f"{ang[0]:.1f} {ang[1]:.1f} {ang[2]:.1f}",
                        },
                    )
                )

            if include_prop_meshes and effective_catalog is not None:
                for model_key in sorted(unique_models_bsp):
                    mesh = extract_mdl_mesh(effective_catalog, model_key, preferred_lod=2, max_triangles=1200)
                    if mesh is not None:
                        prop_meshes[model_key] = mesh.to_dict()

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
                model_str = ent.properties.get("model", "")
                model_key = model_str.replace("\\", "/").lstrip("/").lower() if model_str.lower().endswith(".mdl") else None
                tname = ent.properties.get("targetname", "")
                ent_id = f"ent_{e_idx + 1}"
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
                        "mins": None,
                        "maxs": None,
                        "faces": [],
                        "properties": dict(ent.properties),
                        "connections": [
                            {"output": c.output, "target": c.target, "input": c.input_name, "parameter": c.param, "delay": c.delay}
                            for c in ent.connections
                        ],
                    }
                )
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

        # Decode real TF2 `.vtf` textures for world brushes, BSP faces, and 3D props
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
            for pm in prop_meshes.values():
                for sm in pm.get("submeshes", []):
                    _queue_mat(sm.get("material", ""), prop_ordered_mats)

            # Never truncate world brush materials; decode prop materials up to a generous total budget.
            total_budget = max(512, len(world_ordered_mats))
            mats_to_decode = world_ordered_mats + prop_ordered_mats[: max(0, total_budget - len(world_ordered_mats))]

            # Crisp 128px mips for custom/authored maps; lean 64px mips for massive stock BSPs (>80 textures)
            max_dim = 64 if len(mats_to_decode) > 80 else 128
            for mat_key in mats_to_decode:
                decoded = decode_material_texture(effective_catalog, mat_key, max_dim=max_dim)
                if decoded is not None:
                    textures[mat_key] = decoded.to_dict()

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
        bsp_world_mats=bsp_world_mats,
        bsp_world_tri_mats=bsp_world_tri_mats,
        entities=entities_out,
        entity_io=io_out,
        payload_track=payload_track,
        sightlines=sightlines,
        prop_meshes=prop_meshes,
        textures=textures,
        nav=nav_data.to_dict() if nav_data else None,
        diagnostics=[d.to_dict() for d in diagnostics],
        camera_presets=presets,
        stats=stats,
    )
