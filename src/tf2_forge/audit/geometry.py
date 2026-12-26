"""Fast deterministic 3D geometry audit for TF2 Forge VMF maps.

Detects:
- Real prop render-mesh vs rotated/scaled prop render-mesh intersections (including `solid=0` visuals)
- Real prop render-mesh vs convex brush geometry intersections (boxes, wedges, prisms, oblique walls)
- Significant visible brush z-fighting (coplanar overlapping faces)
- Unsupported/floating or buried props and pickups (accounting for displacements & prop stacking)
- Missing physical collision for cover props where deterministic evidence exists
- (Optional `deep=True`) higher-LOD meshes, prop-vs-brush face z-fighting, and coincident duplicate props

Public entry point:
    audit_geometry(vmf: VMFMap, catalog: AssetCatalog | None = None, *, deep: bool = False) -> dict
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from tf2_forge.assets import AssetCatalog
from tf2_forge.audit.geo_assets import (
    DEFAULT_ASSET_CACHE,
    AssetMeshCache,
    PropAsset,
    is_clip_material,
    is_nodraw_material,
    is_skybox_material,
    is_terrain_material,
    is_tool_material,
    is_water_material,
    normalize_model_path,
)
from tf2_forge.audit.geo_math import (
    HAS_NUMPY,
    OBB,
    BrushFace,
    ConvexBrush,
    DisplacementSurface,
    Mat3,
    SpatialGrid2D,
    SpatialGrid3D,
    _np,
    aabb_overlap,
    aabb_overlap_volume,
    coplanar_poly_overlap_3d,
    disp_height_at,
    extract_brush_planes_and_faces,
    extract_displacement_surface,
    intersect_mesh_brush,
    intersect_mesh_mesh,
    mat3_T_vec,
    obb_intersects_brush,
    obb_sat_penetration,
    point_inside_brush,
    ray_hit_brush_down,
    ray_hit_bvh_nearest,
    source_angle_matrix,
    transform_point,
    v_dot,
    v_len,
    v_norm,
    v_scale,
    v_sub,
)
from tf2_forge.maps.vmf import Brush, Vec3, VMFMap

_PROP_CLASSNAMES = frozenset(
    {
        "prop_static",
        "prop_dynamic",
        "prop_dynamic_override",
        "prop_physics",
        "prop_physics_multiplayer",
        "prop_physics_override",
    }
)

_PICKUP_CLASSNAMES = frozenset(
    {
        "item_healthkit_small",
        "item_healthkit_medium",
        "item_healthkit_full",
        "item_ammopack_small",
        "item_ammopack_medium",
        "item_ammopack_full",
        "item_teamflag",
        "item_currencypack_small",
        "item_currencypack_medium",
        "item_currencypack_large",
    }
)

_VISIBLE_BRUSH_ENTITIES = frozenset(
    {
        "func_detail",
        "func_brush",
        "func_wall",
        "func_lod",
        "func_breakable",
        "func_door",
        "func_door_rotating",
        "func_movelinear",
        "func_physbox",
        "func_illusionary",
    }
)

_NON_SOLID_BRUSH_ENTITIES = frozenset({"func_illusionary"})

_INTENTIONAL_CONTACT_CATEGORIES = frozenset({"rail", "foliage", "rock", "trim", "light", "sign", "wire"})
_DECORATIVE_MOUNT_CATEGORIES = frozenset({"rail", "trim", "light", "sign", "wire", "structure"})

_UV_RE = re.compile(
    r"\[\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+"
    r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*\]\s*"
    r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)

_SEVERITY_RANK = {"error": 0, "warning": 1, "info": 2}


@dataclass(slots=True)
class _PropInstance:
    idx: int
    subject: str
    classname: str
    model: str
    model_stem: str
    origin: Vec3
    angles: Vec3
    scale: float
    solid: int
    parentname: str
    rot: Mat3
    asset: PropAsset
    obb: OBB
    world_min: Vec3
    world_max: Vec3
    in_skybox: bool
    buried: bool = False


@dataclass(slots=True)
class _PickupInstance:
    idx: int
    subject: str
    classname: str
    origin: Vec3
    in_skybox: bool


@dataclass(slots=True)
class _RawFinding:
    code: str
    severity: str
    message: str
    pos: list[float] | None
    subject: str
    related: list[str]
    parameters: dict[str, Any]
    group_key: str
    rank_metric: float = 0.0


def _parse_vec3(raw: str | None) -> Vec3 | None:
    if not raw:
        return None
    parts = raw.strip().split()
    if len(parts) < 3:
        return None
    try:
        x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
    except ValueError:
        return None
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return None
    return (x, y, z)


def _parse_float(raw: str | None, default: float) -> float:
    if raw is None or raw == "":
        return default
    try:
        val = float(raw)
        return val if math.isfinite(val) else default
    except ValueError:
        return default


def _parse_int(raw: str | None, default: int) -> int:
    if raw is None or raw == "":
        return default
    try:
        return int(float(raw))
    except ValueError:
        return default


def _round_pos(p: Vec3) -> list[float]:
    return [round(p[0], 1), round(p[1], 1), round(p[2], 1)]


def _parse_uv_tuple(raw: str) -> tuple[float, float, float, float, float] | None:
    m = _UV_RE.search(raw or "")
    if not m:
        return None
    return (float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5)))


def _uvs_match(fa: BrushFace, fb: BrushFace) -> bool:
    ua, ub = _parse_uv_tuple(fa.uaxis), _parse_uv_tuple(fb.uaxis)
    va, vb = _parse_uv_tuple(fa.vaxis), _parse_uv_tuple(fb.vaxis)
    if ua is None or ub is None or va is None or vb is None:
        return fa.uaxis == fb.uaxis and fa.vaxis == fb.vaxis
    for a, b in ((ua, ub), (va, vb)):
        if abs(a[0] - b[0]) > 1e-3 or abs(a[1] - b[1]) > 1e-3 or abs(a[2] - b[2]) > 1e-3 or abs(a[4] - b[4]) > 1e-3:
            return False
        shift_diff = ((a[3] - b[3] + 32.0) % 64.0) - 32.0
        if abs(shift_diff) > 0.25:
            return False
    return True


def _detect_skybox_chambers(
    vmf: VMFMap,
    skybox_brushes: list[ConvexBrush],
) -> list[tuple[Vec3, Vec3]]:
    """Detect 3D skybox chambers enclosing `sky_camera` entities (disjoint from playable spawns)."""
    cams: list[Vec3] = []
    playable_pts: list[Vec3] = []
    for ent in vmf.entities:
        cls = ent.classname.lower()
        org = _parse_vec3(ent.properties.get("origin"))
        if org is None:
            continue
        if cls == "sky_camera":
            cams.append(org)
        elif cls in ("info_player_teamspawn", "path_track", "team_control_point"):
            playable_pts.append(org)

    if not cams:
        return []

    chambers: list[tuple[Vec3, Vec3]] = []
    for cam in cams:
        # Find skybox brushes close to sky_camera whose combined box does NOT contain playable points
        near_sky = [
            b
            for b in skybox_brushes
            if abs((b.mins[0] + b.maxs[0]) * 0.5 - cam[0]) < 2400.0
            and abs((b.mins[1] + b.maxs[1]) * 0.5 - cam[1]) < 2400.0
            and abs((b.mins[2] + b.maxs[2]) * 0.5 - cam[2]) < 1600.0
        ]
        if near_sky:
            cmin = (
                min(b.mins[0] for b in near_sky),
                min(b.mins[1] for b in near_sky),
                min(b.mins[2] for b in near_sky),
            )
            cmax = (
                max(b.maxs[0] for b in near_sky),
                max(b.maxs[1] for b in near_sky),
                max(b.maxs[2] for b in near_sky),
            )
            has_playable = any(
                cmin[0] <= p[0] <= cmax[0] and cmin[1] <= p[1] <= cmax[1] and cmin[2] <= p[2] <= cmax[2]
                for p in playable_pts
            )
            if not has_playable:
                chambers.append((cmin, cmax))
                continue

        # Fallback: if sky_camera is well separated in Z or 3D from all playable points, bound a 1536 HU cube
        if playable_pts:
            min_dist = min(v_len(v_sub(cam, p)) for p in playable_pts)
            if min_dist > 1800.0:
                r = min(1536.0, min_dist * 0.45)
                chambers.append(((cam[0] - r, cam[1] - r, cam[2] - r), (cam[0] + r, cam[1] + r, cam[2] + r)))
    return chambers


def _point_in_chambers(pt: Vec3, chambers: list[tuple[Vec3, Vec3]]) -> bool:
    for lo, hi in chambers:
        if lo[0] <= pt[0] <= hi[0] and lo[1] <= pt[1] <= hi[1] and lo[2] <= pt[2] <= hi[2]:
            return True
    return False


def _build_convex_brush(
    brush: Brush,
    brush_id: str,
    label: str,
    owner_classname: str,
    is_world: bool,
) -> tuple[ConvexBrush | None, list[DisplacementSurface]]:
    is_box, planes, faces, verts, bmin, bmax = extract_brush_planes_and_faces(brush)
    if not faces or not planes:
        return None, []

    mats = [s.material for s in brush.sides]
    has_disp = any(s.dispinfo is not None for s in brush.sides)
    disps: list[DisplacementSurface] = []
    if has_disp:
        # Match displacement sides to extracted faces by normal & distance
        for side in brush.sides:
            if side.dispinfo is None:
                continue
            sn = v_norm(side.normal)
            sd = v_dot(sn, side.p1)
            best_face: BrushFace | None = None
            best_err = math.inf
            for f in faces:
                if f.is_disp and v_dot(f.normal, sn) > 0.99:
                    err = abs(f.dist - sd)
                    if err < best_err:
                        best_err = err
                        best_face = f
            if best_face is not None:
                ds = extract_displacement_surface(brush_id, label, best_face, side.dispinfo)
                if ds is not None:
                    disps.append(ds)

    all_sky_or_nodraw = all(is_skybox_material(m) or is_nodraw_material(m) for m in mats) and any(
        is_skybox_material(m) for m in mats
    )
    all_clip_or_nodraw = all(is_clip_material(m) or is_nodraw_material(m) for m in mats) and any(
        is_clip_material(m) for m in mats
    )
    has_water = any(is_water_material(m) for m in mats)
    all_tool = all(is_tool_material(m) for m in mats)

    visible_mats = [m for m in mats if not is_tool_material(m)]
    primary_mat = visible_mats[0] if visible_mats else (mats[0] if mats else "")
    low_lbl = label.lower()
    is_terrain = is_terrain_material(primary_mat) or any(
        tok in low_lbl for tok in ("cliff", "rock", "terrain", "ground", "hill", "slope", "bank")
    )

    # Displacements discard the base solid volume in VBSP; water & all-tool brushes are not solid visuals
    is_solid_visual = (
        (not has_disp) and (not all_sky_or_nodraw) and (not all_clip_or_nodraw) and (not has_water) and (not all_tool)
    )

    cb = ConvexBrush(
        brush_id=brush_id,
        label=label,
        owner_classname=owner_classname,
        is_world=is_world,
        is_box=is_box,
        is_solid_visual=is_solid_visual,
        is_clip=all_clip_or_nodraw,
        is_skybox=all_sky_or_nodraw,
        is_terrain=is_terrain,
        has_disp=has_disp,
        planes=planes,
        faces=faces,
        verts=verts,
        mins=bmin,
        maxs=bmax,
        primary_material=primary_mat,
    )
    return cb, disps


def _exact_mesh_world_aabb(
    asset: PropAsset,
    rot: Mat3,
    scale: float,
    origin: Vec3,
    obb: OBB,
) -> tuple[Vec3, Vec3]:
    """Compute exact tight world-space AABB from transformed mesh vertices when available."""
    if asset.mesh_status != "mesh" or not asset.verts:
        return obb.world_min, obb.world_max
    if HAS_NUMPY:
        v_np = asset.get_verts_np()
        if v_np is not None:
            m_t = _np.array(
                (
                    (rot[0][0] * scale, rot[1][0] * scale, rot[2][0] * scale),
                    (rot[0][1] * scale, rot[1][1] * scale, rot[2][1] * scale),
                    (rot[0][2] * scale, rot[1][2] * scale, rot[2][2] * scale),
                ),
                dtype=_np.float64,
            )
            w = v_np @ m_t
            lo = w.min(axis=0)
            hi = w.max(axis=0)
            ox, oy, oz = origin
            return (
                (float(lo[0]) + ox, float(lo[1]) + oy, float(lo[2]) + oz),
                (float(hi[0]) + ox, float(hi[1]) + oy, float(hi[2]) + oz),
            )
    r00, r01, r02 = rot[0][0] * scale, rot[0][1] * scale, rot[0][2] * scale
    r10, r11, r12 = rot[1][0] * scale, rot[1][1] * scale, rot[1][2] * scale
    r20, r21, r22 = rot[2][0] * scale, rot[2][1] * scale, rot[2][2] * scale
    ox, oy, oz = origin
    min_x = min_y = min_z = math.inf
    max_x = max_y = max_z = -math.inf
    for vx, vy, vz in asset.verts:
        wx = r00 * vx + r01 * vy + r02 * vz + ox
        wy = r10 * vx + r11 * vy + r12 * vz + oy
        wz = r20 * vx + r21 * vy + r22 * vz + oz
        min_x = min(min_x, wx)
        max_x = max(max_x, wx)
        min_y = min(min_y, wy)
        max_y = max(max_y, wy)
        min_z = min(min_z, wz)
        max_z = max(max_z, wz)
    return (min_x, min_y, min_z), (max_x, max_y, max_z)


def _group_and_serialize_findings(
    raw_findings: list[_RawFinding],
    *,
    group_threshold: int = 3,
    max_examples: int = 8,
) -> tuple[list[dict[str, Any]], int]:
    """Group repetitive findings (> `group_threshold` with identical code/severity/group_key)."""
    buckets: dict[tuple[str, str, str], list[_RawFinding]] = defaultdict(list)
    for rf in raw_findings:
        buckets[(rf.code, rf.severity, rf.group_key)].append(rf)

    grouped_clusters = 0
    out_items: list[tuple[int, str, float, str, dict[str, Any]]] = []

    for (code, severity, _gkey), items in buckets.items():
        # Sort items worst-first, then deterministically by subject
        items.sort(key=lambda r: (-r.rank_metric, r.subject))
        if len(items) <= group_threshold:
            for rf in items:
                d: dict[str, Any] = {
                    "code": rf.code,
                    "severity": rf.severity,
                    "message": rf.message,
                    "subject": rf.subject,
                    "related": list(rf.related),
                    "parameters": dict(rf.parameters),
                }
                if rf.pos is not None:
                    d["pos"] = rf.pos
                out_items.append((_SEVERITY_RANK.get(severity, 9), code, -rf.rank_metric, rf.subject, d))
        else:
            grouped_clusters += 1
            lead = items[0]
            extra_count = len(items) - 1
            params = dict(lead.parameters)
            params["grouped_count"] = len(items)
            params["examples"] = [
                {
                    "subject": it.subject,
                    "pos": it.pos,
                    "related": it.related[:2],
                    "metric": round(it.rank_metric, 2),
                }
                for it in items[:max_examples]
            ]
            rel_seen: set[str] = set()
            merged_rel: list[str] = []
            for r in lead.related:
                if r not in rel_seen:
                    rel_seen.add(r)
                    merged_rel.append(r)
            for it in items[1:max_examples]:
                if it.subject not in rel_seen:
                    rel_seen.add(it.subject)
                    merged_rel.append(it.subject)

            d = {
                "code": lead.code,
                "severity": lead.severity,
                "message": f"{lead.message} (+{extra_count} more similar occurrences)",
                "subject": lead.subject,
                "related": merged_rel,
                "parameters": params,
            }
            if lead.pos is not None:
                d["pos"] = lead.pos
            out_items.append((_SEVERITY_RANK.get(severity, 9), code, -lead.rank_metric, lead.subject, d))

    out_items.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
    return [t[4] for t in out_items], grouped_clusters


# ---------------------------------------------------------------------------
# Main Audit Pipeline
# ---------------------------------------------------------------------------


def audit_geometry(
    vmf: VMFMap,
    catalog: AssetCatalog | None = None,
    *,
    deep: bool = False,
    _asset_cache: AssetMeshCache | None = None,
) -> dict[str, Any]:
    """Run deterministic 3D geometry inspection on a `VMFMap`.

    Parameters
    ----------
    vmf:
        In-memory `VMFMap` (not mutated by this function).
    catalog:
        Optional mounted TF2 `AssetCatalog` used to extract real `.mdl`/`.vvd`/`.vtx` render
        meshes and `.phy` physics presence. When `None`, prop checks degrade cleanly to
        coarse fallback approximations and record the limitation.
    deep:
        When `True`, enables higher-LOD mesh extraction and slower extra checks (prop-vs-brush
        coplanar face z-fighting, coincident duplicate props, identical-material world coplanar
        overlaps).

    Returns
    -------
    dict with keys:
        - `findings`: list[dict] (`code`, `severity`, `message`, `pos`, `subject`, `related`, `parameters`)
        - `stats`: dict[str, Any]
        - `limitations`: list[str]
    """
    t_start = time.perf_counter()
    timings_ms: dict[str, float] = {}
    limitations: list[str] = []
    raw_findings: list[_RawFinding] = []
    cache = _asset_cache if _asset_cache is not None else DEFAULT_ASSET_CACHE

    # ------------------------------------------------------------------
    # Stage 1: Extract brushes, displacements, and 3D skybox chambers
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    solid_visual_brushes: list[ConvexBrush] = []
    clip_brushes: list[ConvexBrush] = []
    skybox_brushes: list[ConvexBrush] = []
    displacements: list[DisplacementSurface] = []
    world_brush_count = len(vmf.world_brushes)
    entity_brush_count = 0

    label_counts: Counter[str] = Counter()

    def _unique_brush_subject(prefix: str, raw_label: str, solid_id: int, seq: int) -> str:
        base = raw_label.strip() if raw_label.strip() else f"{prefix}_{solid_id or seq}"
        label_counts[base] += 1
        if label_counts[base] == 1:
            return base
        return f"{base}#{solid_id or seq}"

    for idx, brush in enumerate(vmf.world_brushes, start=1):
        subj = _unique_brush_subject("world_brush", brush.label, brush.solid_id, idx)
        cb, disps = _build_convex_brush(brush, subj, brush.label or subj, "worldspawn", True)
        if disps:
            displacements.extend(disps)
        if cb is None:
            continue
        if cb.is_skybox:
            skybox_brushes.append(cb)
        elif cb.is_clip:
            clip_brushes.append(cb)
        elif cb.is_solid_visual:
            solid_visual_brushes.append(cb)

    for e_idx, ent in enumerate(vmf.entities, start=1):
        if not ent.brushes:
            continue
        entity_brush_count += len(ent.brushes)
        cls = ent.classname.lower()
        if cls not in _VISIBLE_BRUSH_ENTITIES:
            continue
        if cls == "func_brush" and ent.properties.get("StartDisabled", "0") == "1":
            continue
        tname = ent.properties.get("targetname", "").strip()
        ent_prefix = tname or f"{cls}_{ent.entity_id or e_idx}"
        for b_idx, brush in enumerate(ent.brushes, start=1):
            raw_lbl = brush.label.strip() or (ent_prefix if len(ent.brushes) == 1 else f"{ent_prefix}_s{b_idx}")
            subj = _unique_brush_subject(ent_prefix, raw_lbl, brush.solid_id, b_idx)
            cb, disps = _build_convex_brush(brush, subj, raw_lbl, cls, False)
            if disps:
                displacements.extend(disps)
            if cb is None:
                continue
            if cb.is_skybox:
                skybox_brushes.append(cb)
            elif cb.is_clip:
                clip_brushes.append(cb)
            elif cb.is_solid_visual:
                solid_visual_brushes.append(cb)

    sky_chambers = _detect_skybox_chambers(vmf, skybox_brushes)
    # Filter out visual brushes that live inside a 3D skybox chamber
    playable_visual_brushes = [
        b
        for b in solid_visual_brushes
        if not _point_in_chambers(
            ((b.mins[0] + b.maxs[0]) * 0.5, (b.mins[1] + b.maxs[1]) * 0.5, (b.mins[2] + b.maxs[2]) * 0.5),
            sky_chambers,
        )
    ]
    playable_clip_brushes = [
        b
        for b in clip_brushes
        if not _point_in_chambers(
            ((b.mins[0] + b.maxs[0]) * 0.5, (b.mins[1] + b.maxs[1]) * 0.5, (b.mins[2] + b.maxs[2]) * 0.5),
            sky_chambers,
        )
    ]
    playable_displacements = [
        d
        for d in displacements
        if not _point_in_chambers(
            ((d.mins[0] + d.maxs[0]) * 0.5, (d.mins[1] + d.maxs[1]) * 0.5, (d.mins[2] + d.maxs[2]) * 0.5),
            sky_chambers,
        )
    ]

    brush_grid_3d = SpatialGrid3D(cell_size=256.0)
    for bi, b in enumerate(playable_visual_brushes):
        brush_grid_3d.insert(bi, b.mins, b.maxs)

    # Combined solid physical collision brushes (solid visual except func_illusionary + clip brushes)
    collision_brushes: list[ConvexBrush] = [
        b for b in playable_visual_brushes if b.owner_classname not in _NON_SOLID_BRUSH_ENTITIES
    ] + playable_clip_brushes
    collision_grid_3d = SpatialGrid3D(cell_size=256.0)
    for ci, b in enumerate(collision_brushes):
        collision_grid_3d.insert(ci, b.mins, b.maxs)

    timings_ms["brushes_extract"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ------------------------------------------------------------------
    # Stage 2: Extract props & pickups, load/cache prop meshes
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    pref_lod = 0 if deep else 2
    max_tris = 100000 if deep else 2000

    props_all: list[_PropInstance] = []
    pickups_all: list[_PickupInstance] = []
    unique_assets: dict[str, PropAsset] = {}
    cache_hits = 0

    for e_idx, ent in enumerate(vmf.entities, start=1):
        cls = ent.classname.lower()
        if cls in _PROP_CLASSNAMES:
            raw_model = ent.properties.get("model", "")
            if not raw_model or raw_model.startswith("*"):
                continue
            org = _parse_vec3(ent.properties.get("origin"))
            if org is None:
                continue
            ang = _parse_vec3(ent.properties.get("angles")) or (0.0, 0.0, 0.0)
            scale = _parse_float(
                ent.properties.get("uniformscale", ent.properties.get("modelscale")),
                1.0,
            )
            if scale <= 1e-4:
                scale = 1.0
            solid = _parse_int(ent.properties.get("solid"), 6)
            parentname = ent.properties.get("parentname", "").strip()
            norm_model = normalize_model_path(raw_model)
            asset = unique_assets.get(norm_model)
            if asset is None:
                asset, hit = cache.get_prop_asset(
                    catalog,
                    norm_model,
                    preferred_lod=pref_lod,
                    max_triangles=max_tris,
                )
                unique_assets[norm_model] = asset
                if hit:
                    cache_hits += 1
            else:
                cache_hits += 1

            rot = source_angle_matrix(ang[0], ang[1], ang[2])
            obb = OBB.from_local_bounds(asset.local_mins, asset.local_maxs, rot, scale, org)
            wmin, wmax = _exact_mesh_world_aabb(asset, rot, scale, org, obb)
            in_sky = asset.category == "skybox" or _point_in_chambers(org, sky_chambers)
            stem = norm_model.rsplit("/", 1)[-1]
            stem = stem.removesuffix(".mdl")
            tname = ent.properties.get("targetname", "").strip()
            eid = ent.entity_id or e_idx
            subj = f"{cls}:{tname}({stem})" if tname else f"{cls}#{eid}:{stem}"
            props_all.append(
                _PropInstance(
                    idx=len(props_all),
                    subject=subj,
                    classname=cls,
                    model=norm_model,
                    model_stem=stem,
                    origin=org,
                    angles=ang,
                    scale=scale,
                    solid=solid,
                    parentname=parentname,
                    rot=rot,
                    asset=asset,
                    obb=obb,
                    world_min=wmin,
                    world_max=wmax,
                    in_skybox=in_sky,
                )
            )
        elif cls in _PICKUP_CLASSNAMES:
            org = _parse_vec3(ent.properties.get("origin"))
            if org is None:
                continue
            tname = ent.properties.get("targetname", "").strip()
            eid = ent.entity_id or e_idx
            subj = f"{cls}:{tname}" if tname else f"{cls}#{eid}"
            pickups_all.append(
                _PickupInstance(
                    idx=len(pickups_all),
                    subject=subj,
                    classname=cls,
                    origin=org,
                    in_skybox=_point_in_chambers(org, sky_chambers),
                )
            )

    playable_props = [p for p in props_all if not p.in_skybox]
    playable_pickups = [p for p in pickups_all if not p.in_skybox]

    props_exact_mesh = sum(1 for p in playable_props if p.asset.mesh_status == "mesh")
    props_mdl_bbox = sum(1 for p in playable_props if p.asset.mesh_status == "mdl_bbox")
    props_fallback = sum(1 for p in playable_props if p.asset.mesh_status == "fallback_box")
    models_with_mesh = sum(1 for a in unique_assets.values() if a.mesh_status == "mesh")
    models_with_phy = sum(1 for a in unique_assets.values() if a.has_phy is True)
    if playable_props:
        limitations.append(
            f"Source poses only. Static mesh extraction uses up to {max_tris} triangles per model "
            f"(preferred LOD {pref_lod}). Motion and uncommon bodygroups need visual inspection. "
            "Contacts within track assemblies, between rocks, foliage, small fixtures or common parents are filtered."
        )
        bind_pose = sorted(a.model_path for a in unique_assets.values() if a.pose_fallback)
        if bind_pose:
            limitations.append(
                f"Default animation unavailable. Using bind pose for {len(bind_pose)} models including {', '.join(bind_pose[:4])}."
            )

    if catalog is None and playable_props:
        limitations.append(
            "AssetCatalog not provided: prop geometry checks fell back to coarse 32x32x32 HU bounding boxes "
            "and `.phy` collision checks were unavailable."
        )
    else:
        if props_mdl_bbox > 0:
            bbox_models = sorted(a.model_path for a in unique_assets.values() if a.mesh_status == "mdl_bbox")
            limitations.append(
                f"{len(bbox_models)} model(s) ({props_mdl_bbox} prop instance(s)) lacked `.vvd`/`.vtx` render meshes "
                f"and used `.mdl` OBB approximations (e.g. {', '.join(bbox_models[:4])})."
            )
        if props_fallback > 0:
            miss_models = sorted(a.model_path for a in unique_assets.values() if a.mesh_status == "fallback_box")
            limitations.append(
                f"{len(miss_models)} model(s) ({props_fallback} prop instance(s)) were not found in catalog "
                f"and used fallback boxes (e.g. {', '.join(miss_models[:4])})."
            )

    prop_grid_3d = SpatialGrid3D(cell_size=256.0)
    for pi, p in enumerate(playable_props):
        prop_grid_3d.insert(pi, p.world_min, p.world_max)

    timings_ms["props_extract"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ------------------------------------------------------------------
    # Stage 3: Significant Visible Brush Z-Fighting
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    face_records: list[tuple[int, ConvexBrush, BrushFace]] = []
    plane_buckets: dict[tuple[float, float, float, int], list[int]] = defaultdict(list)

    for bi, b in enumerate(playable_visual_brushes):
        for f in b.faces:
            if f.is_disp or f.area < 4.0 or is_tool_material(f.material) or is_water_material(f.material):
                continue
            fidx = len(face_records)
            face_records.append((bi, b, f))
            nx, ny, nz = round(f.normal[0], 2) + 0.0, round(f.normal[1], 2) + 0.0, round(f.normal[2], 2) + 0.0
            db = math.floor(f.dist * 0.5)
            plane_buckets[(nx, ny, nz, db)].append(fidx)
            plane_buckets[(nx, ny, nz, db + 1)].append(fidx)

    seen_zfight_pairs: set[tuple[int, int]] = set()
    for fidxs in plane_buckets.values():
        nf = len(fidxs)
        if nf < 2:
            continue
        for a_pos in range(nf):
            fi = fidxs[a_pos]
            bi, brush_i, face_i = face_records[fi]
            for b_pos in range(a_pos + 1, nf):
                fj = fidxs[b_pos]
                bj, brush_j, face_j = face_records[fj]
                if bi == bj:
                    continue
                pair = (fi, fj) if fi < fj else (fj, fi)
                if pair in seen_zfight_pairs:
                    continue
                if v_dot(face_i.normal, face_j.normal) < 0.999:
                    continue
                if abs(face_i.dist - face_j.dist) > 0.25:
                    continue
                # Fast 3D AABB overlap check (allow 0.5 HU slack on plane axis)
                if not aabb_overlap(face_i.mins, face_i.maxs, face_j.mins, face_j.maxs, margin=-0.5):
                    continue
                seen_zfight_pairs.add(pair)

                mat_i = face_i.material.lower()
                mat_j = face_j.material.lower()
                same_mat = mat_i == mat_j
                same_uv = same_mat and _uvs_match(face_i, face_j)
                both_world = brush_i.is_world and brush_j.is_world
                if both_world and same_uv and not deep:
                    continue

                area_3d, centroid = coplanar_poly_overlap_3d(face_i.verts, face_j.verts, face_i.normal, face_i.dist)
                if area_3d < 16.0 or centroid is None:
                    continue

                # Occlusion filter: if the point 1.5 HU outside the face is buried inside a 3rd solid brush,
                # players cannot see the overlapping surface.
                probe = (
                    centroid[0] + face_i.normal[0] * 1.5,
                    centroid[1] + face_i.normal[1] * 1.5,
                    centroid[2] + face_i.normal[2] * 1.5,
                )
                occluded = False
                for bk in brush_grid_3d.query(
                    (probe[0] - 1.0, probe[1] - 1.0, probe[2] - 1.0),
                    (probe[0] + 1.0, probe[1] + 1.0, probe[2] + 1.0),
                ):
                    if bk == bi or bk == bj:
                        continue
                    if point_inside_brush(probe, playable_visual_brushes[bk], margin=0.5) > 0.0:
                        occluded = True
                        break
                if occluded:
                    continue

                if both_world and same_uv:
                    sev = "info"
                elif area_3d >= 64.0 and (not same_mat or not both_world):
                    sev = "error"
                else:
                    sev = "warning"

                gkey = "|".join(sorted((mat_i, mat_j)))
                raw_findings.append(
                    _RawFinding(
                        code="GEO_BRUSH_ZFIGHT",
                        severity=sev,
                        message=(
                            f"Visible brush z-fighting ({area_3d:.0f} HU²) between {brush_i.brush_id} ({face_i.material}) "
                            f"and {brush_j.brush_id} ({face_j.material}) at {_round_pos(centroid)}."
                        ),
                        pos=_round_pos(centroid),
                        subject=brush_i.brush_id,
                        related=[brush_j.brush_id],
                        parameters={
                            "overlap_area_hu2": round(area_3d, 1),
                            "material_a": face_i.material,
                            "material_b": face_j.material,
                            "same_material": same_mat,
                            "same_uv": same_uv,
                            "owner_a": brush_i.owner_classname,
                            "owner_b": brush_j.owner_classname,
                            "normal": [round(v, 3) for v in face_i.normal],
                        },
                        group_key=gkey,
                        rank_metric=area_3d,
                    )
                )

    timings_ms["brush_zfight"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ------------------------------------------------------------------
    # Stage 4: Prop vs Prop Mesh Intersections (including solid=0)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    prop_prop_broad = 0
    prop_prop_narrow = 0

    for i, pa in enumerate(playable_props):
        cands = prop_grid_3d.query(pa.world_min, pa.world_max)
        for j in cands:
            if j <= i:
                continue
            pb = playable_props[j]
            if not aabb_overlap(pa.world_min, pa.world_max, pb.world_min, pb.world_max, margin=1.0):
                continue
            prop_prop_broad += 1

            cat_a, cat_b = pa.asset.category, pb.asset.category

            # Coincident identical duplicate check (enabled in deep mode even for decorative props)
            if deep and pa.model == pb.model and v_len(v_sub(pa.origin, pb.origin)) < 2.0:
                ang_diff = max(abs(((pa.angles[k] - pb.angles[k] + 180.0) % 360.0) - 180.0) for k in range(3))
                if ang_diff < 5.0 and abs(pa.scale - pb.scale) < 0.05:
                    raw_findings.append(
                        _RawFinding(
                            code="GEO_PROP_DUPLICATE",
                            severity="warning",
                            message=(
                                f"Coincident duplicate prop {pa.model} at {_round_pos(pa.origin)} "
                                f"({pa.subject} and {pb.subject})."
                            ),
                            pos=_round_pos(pa.origin),
                            subject=pa.subject,
                            related=[pb.subject],
                            parameters={
                                "model": pa.model,
                                "origin_delta_hu": round(v_len(v_sub(pa.origin, pb.origin)), 2),
                            },
                            group_key=pa.model,
                            rank_metric=100.0,
                        )
                    )
                    continue

            # Intentional contact noise filters
            if pa.parentname and pa.parentname == pb.parentname:
                continue
            if cat_a == "rail" and cat_b == "rail":
                continue
            if cat_a == "foliage" and cat_b == "foliage":
                continue
            if cat_a == "rock" and cat_b == "rock":
                continue
            if (cat_a == "foliage" and cat_b == "rock") or (cat_a == "rock" and cat_b == "foliage"):
                continue
            if cat_a in ("trim", "wire", "light", "sign") and cat_b in ("trim", "wire", "light", "sign"):
                continue

            # Mid-phase OBB SAT (rejects disjoint rotated/diagonal boxes & surface-touching boxes)
            obb_pen = obb_sat_penetration(pa.obb, pb.obb, min_pen=1.5)
            if obb_pen <= 0.0:
                continue

            both_mesh = pa.asset.mesh_status == "mesh" and pb.asset.mesh_status == "mesh"
            if both_mesh:
                bvh_a = pa.asset.get_bvh()
                bvh_b = pb.asset.get_bvh()
                if bvh_a is None or bvh_b is None:
                    continue
                prop_prop_narrow += 1
                hit = intersect_mesh_mesh(
                    bvh_a,
                    pa.rot,
                    pa.scale,
                    pa.origin,
                    bvh_b,
                    pb.rot,
                    pb.scale,
                    pb.origin,
                    plane_eps_world=0.75,
                    seg_eps_world=1.0,
                    max_hits=64,
                    check_engulfment=True,
                )
                if hit is None:
                    continue

                is_contact_pair = (cat_a in _INTENTIONAL_CONTACT_CATEGORIES) or (
                    cat_b in _INTENTIONAL_CONTACT_CATEGORIES
                )
                if is_contact_pair:
                    if not hit.engulfed and not (
                        hit.piercing_pairs >= 4 and hit.overlap_span >= 10.0 and hit.max_depth >= 4.0
                    ):
                        continue
                else:
                    if not hit.engulfed and not (
                        (hit.piercing_pairs >= 2 and hit.max_seg_len >= 2.0 and hit.max_depth >= 1.5)
                        or (hit.piercing_pairs >= 1 and hit.max_seg_len >= 4.0 and hit.max_depth >= 3.0)
                    ):
                        continue

                if (not is_contact_pair) and (hit.engulfed or (hit.overlap_span >= 12.0 and hit.max_depth >= 5.0)):
                    sev = "error"
                else:
                    sev = "warning"

                gkey = "|".join(sorted((pa.model, pb.model)))
                raw_findings.append(
                    _RawFinding(
                        code="GEO_PROP_PROP_OVERLAP",
                        severity=sev,
                        message=(
                            f"Prop render-mesh intersection between {pa.model_stem} ({pa.subject}, solid={pa.solid}) "
                            f"and {pb.model_stem} ({pb.subject}, solid={pb.solid}) at {_round_pos(hit.centroid_world)} "
                            f"(depth {hit.max_depth:.1f} HU, span {hit.overlap_span:.1f} HU)."
                        ),
                        pos=_round_pos(hit.centroid_world),
                        subject=pa.subject,
                        related=[pb.subject],
                        parameters={
                            "geometry_mode": "exact_mesh",
                            "model_a": pa.model,
                            "model_b": pb.model,
                            "solid_a": pa.solid,
                            "solid_b": pb.solid,
                            "piercing_pairs": hit.piercing_pairs,
                            "max_depth_hu": round(hit.max_depth, 2),
                            "overlap_span_hu": round(hit.overlap_span, 2),
                            "total_seg_len_hu": round(hit.total_seg_len, 2),
                            "engulfed": hit.engulfed,
                        },
                        group_key=gkey,
                        rank_metric=hit.max_depth * 10.0 + hit.overlap_span,
                    )
                )
            else:
                # Approximate OBB fallback when at least one prop lacks a triangle mesh
                if (cat_a in _INTENTIONAL_CONTACT_CATEGORIES) or (cat_b in _INTENTIONAL_CONTACT_CATEGORIES):
                    continue
                if obb_pen < 6.0:
                    continue
                min_vol = max(1.0, min(pa.obb.volume(), pb.obb.volume()))
                ov_vol = aabb_overlap_volume(pa.world_min, pa.world_max, pb.world_min, pb.world_max)
                if ov_vol / min_vol < 0.05:
                    continue
                is_fallback = pa.asset.mesh_status == "fallback_box" or pb.asset.mesh_status == "fallback_box"
                geo_mode = "fallback_box" if is_fallback else "approx_obb"
                sev = "info" if is_fallback else "warning"
                mid = (
                    (max(pa.world_min[0], pb.world_min[0]) + min(pa.world_max[0], pb.world_max[0])) * 0.5,
                    (max(pa.world_min[1], pb.world_min[1]) + min(pa.world_max[1], pb.world_max[1])) * 0.5,
                    (max(pa.world_min[2], pb.world_min[2]) + min(pa.world_max[2], pb.world_max[2])) * 0.5,
                )
                gkey = "|".join(sorted((pa.model, pb.model)))
                raw_findings.append(
                    _RawFinding(
                        code="GEO_PROP_PROP_BBOX_APPROX",
                        severity=sev,
                        message=(
                            f"Approximate ({geo_mode}) prop OBB overlap between {pa.model_stem} ({pa.subject}) "
                            f"and {pb.model_stem} ({pb.subject}) at {_round_pos(mid)} "
                            f"(OBB penetration {obb_pen:.1f} HU; render mesh unavailable)."
                        ),
                        pos=_round_pos(mid),
                        subject=pa.subject,
                        related=[pb.subject],
                        parameters={
                            "geometry_mode": geo_mode,
                            "model_a": pa.model,
                            "model_b": pb.model,
                            "mesh_status_a": pa.asset.mesh_status,
                            "mesh_status_b": pb.asset.mesh_status,
                            "solid_a": pa.solid,
                            "solid_b": pb.solid,
                            "obb_penetration_hu": round(obb_pen, 2),
                        },
                        group_key=gkey,
                        rank_metric=obb_pen,
                    )
                )

    timings_ms["prop_prop"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ------------------------------------------------------------------
    # Stage 5: Prop Render-Mesh vs Convex Brush Intersections & Burial
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    prop_brush_broad = 0
    prop_brush_narrow = 0

    for p in playable_props:
        cat = p.asset.category
        cand_brushes = brush_grid_3d.query(p.world_min, p.world_max)
        for bi in cand_brushes:
            b = playable_visual_brushes[bi]
            if not aabb_overlap(p.world_min, p.world_max, b.mins, b.maxs, margin=1.5):
                continue
            prop_brush_broad += 1

            obb_pen = obb_intersects_brush(p.obb, b, margin=2.0)
            if obb_pen <= 0.0:
                continue

            if p.asset.mesh_status == "mesh":
                bvh = p.asset.get_bvh()
                if bvh is None:
                    continue
                prop_brush_narrow += 1
                hit = intersect_mesh_brush(
                    bvh,
                    p.asset.total_area_local,
                    p.rot,
                    p.scale,
                    p.origin,
                    b,
                    margin_world=2.0,
                )
                if hit is None:
                    continue

                # Check buried prop first (prevents duplicate buried + overlap reports)
                is_terrain_embed = cat in ("rock", "foliage") and b.is_terrain
                buried_frac_thresh = 0.90 if is_terrain_embed else 0.72
                buried_depth_thresh = 16.0 if is_terrain_embed else 10.0
                if (
                    (not hit.brush_engulfed_in_prop)
                    and hit.inside_tri_fraction >= buried_frac_thresh
                    and hit.max_depth_hu >= buried_depth_thresh
                ):
                    p.buried = True
                    sev = "warning" if cat in ("rock", "foliage", "trim", "rail", "wire", "light", "sign") else "error"
                    raw_findings.append(
                        _RawFinding(
                            code="GEO_PROP_BURIED",
                            severity=sev,
                            message=(
                                f"Prop {p.model_stem} ({p.subject}, solid={p.solid}) is buried inside brush "
                                f"{b.brush_id} ({b.primary_material}) at {_round_pos(hit.centroid_world)} "
                                f"({hit.inside_tri_fraction * 100:.0f}% of mesh inside, depth {hit.max_depth_hu:.1f} HU)."
                            ),
                            pos=_round_pos(hit.centroid_world),
                            subject=p.subject,
                            related=[b.brush_id],
                            parameters={
                                "geometry_mode": "exact_mesh",
                                "model": p.model,
                                "solid": p.solid,
                                "brush_material": b.primary_material,
                                "inside_tri_fraction": round(hit.inside_tri_fraction, 3),
                                "inside_area_hu2": round(hit.inside_area_hu2, 1),
                                "max_depth_hu": round(hit.max_depth_hu, 2),
                            },
                            group_key=p.model,
                            rank_metric=hit.max_depth_hu + hit.inside_tri_fraction * 100.0,
                        )
                    )
                    continue

                # Intentional architectural / terrain embedding filters
                if is_terrain_embed:
                    continue
                if cat == "rail":
                    if hit.max_depth_hu < 8.0 or hit.inside_area_hu2 < 24.0:
                        continue
                elif cat in _DECORATIVE_MOUNT_CATEGORIES:
                    if hit.max_depth_hu < 14.0 or (hit.inside_tri_fraction < 0.35 and hit.inside_area_fraction < 0.35):
                        continue
                elif cat == "foliage":
                    if hit.max_depth_hu < 16.0 or hit.inside_tri_fraction < 0.20:
                        continue
                elif cat == "rock":
                    if hit.max_depth_hu < 10.0 or hit.inside_tri_fraction < 0.15:
                        continue
                else:
                    if (not hit.brush_engulfed_in_prop) and (
                        hit.max_depth_hu < 4.0 or (hit.inside_area_hu2 < 24.0 and hit.inside_tri_fraction < 0.05)
                    ):
                        continue

                if (
                    cat not in _INTENTIONAL_CONTACT_CATEGORIES
                    and cat != "structure"
                    and (hit.brush_engulfed_in_prop or (hit.max_depth_hu >= 12.0 and hit.inside_tri_fraction >= 0.25))
                ):
                    sev = "error"
                else:
                    sev = "warning"

                gkey = f"{p.model}|{b.primary_material.lower()}"
                raw_findings.append(
                    _RawFinding(
                        code="GEO_PROP_BRUSH_OVERLAP",
                        severity=sev,
                        message=(
                            f"Prop {p.model_stem} ({p.subject}, solid={p.solid}) mesh penetrates brush "
                            f"{b.brush_id} ({b.primary_material}) at {_round_pos(hit.centroid_world)} "
                            f"(depth {hit.max_depth_hu:.1f} HU, area {hit.inside_area_hu2:.0f} HU²)."
                        ),
                        pos=_round_pos(hit.centroid_world),
                        subject=p.subject,
                        related=[b.brush_id],
                        parameters={
                            "geometry_mode": "exact_mesh",
                            "model": p.model,
                            "solid": p.solid,
                            "brush_material": b.primary_material,
                            "brush_owner": b.owner_classname,
                            "max_depth_hu": round(hit.max_depth_hu, 2),
                            "inside_area_hu2": round(hit.inside_area_hu2, 1),
                            "inside_area_fraction": round(hit.inside_area_fraction, 3),
                            "inside_tri_fraction": round(hit.inside_tri_fraction, 3),
                            "inside_tri_count": hit.inside_tri_count,
                            "brush_engulfed_in_prop": hit.brush_engulfed_in_prop,
                        },
                        group_key=gkey,
                        rank_metric=hit.max_depth_hu * 10.0 + hit.inside_area_hu2 * 0.05,
                    )
                )
            else:
                # Approximate OBB / fallback box vs convex brush
                if cat in _INTENTIONAL_CONTACT_CATEGORIES or cat == "structure":
                    continue
                if obb_pen < 6.0:
                    continue
                probe_pts = [p.obb.center, *p.obb.corners()]
                depths = [point_inside_brush(pt, b, margin=2.0) for pt in probe_pts]
                inside_cnt = sum(1 for d in depths if d > 0.0)
                if inside_cnt == 0:
                    continue
                geo_mode = "fallback_box" if p.asset.mesh_status == "fallback_box" else "approx_obb"
                if inside_cnt >= 7:
                    p.buried = True
                    raw_findings.append(
                        _RawFinding(
                            code="GEO_PROP_BURIED",
                            severity="warning",
                            message=(
                                f"Approximate ({geo_mode}) prop {p.model_stem} ({p.subject}) appears buried inside "
                                f"brush {b.brush_id} at {_round_pos(p.obb.center)}."
                            ),
                            pos=_round_pos(p.obb.center),
                            subject=p.subject,
                            related=[b.brush_id],
                            parameters={
                                "geometry_mode": geo_mode,
                                "model": p.model,
                                "solid": p.solid,
                                "brush_material": b.primary_material,
                                "obb_corners_inside": inside_cnt,
                                "obb_penetration_hu": round(obb_pen, 2),
                            },
                            group_key=p.model,
                            rank_metric=obb_pen,
                        )
                    )
                elif inside_cnt >= 2 and max(depths) >= 4.0:
                    sev = "info" if geo_mode == "fallback_box" else "warning"
                    raw_findings.append(
                        _RawFinding(
                            code="GEO_PROP_BRUSH_BBOX_APPROX",
                            severity=sev,
                            message=(
                                f"Approximate ({geo_mode}) prop {p.model_stem} ({p.subject}) OBB overlaps brush "
                                f"{b.brush_id} at {_round_pos(p.obb.center)} (penetration {obb_pen:.1f} HU)."
                            ),
                            pos=_round_pos(p.obb.center),
                            subject=p.subject,
                            related=[b.brush_id],
                            parameters={
                                "geometry_mode": geo_mode,
                                "model": p.model,
                                "solid": p.solid,
                                "brush_material": b.primary_material,
                                "obb_penetration_hu": round(obb_pen, 2),
                                "obb_corners_inside": inside_cnt,
                            },
                            group_key=f"{p.model}|{b.primary_material.lower()}",
                            rank_metric=obb_pen,
                        )
                    )

    # Deep mode extra: Prop-triangle vs visible brush-face coplanar z-fighting
    if deep:
        for p in playable_props:
            if p.asset.mesh_status != "mesh" or p.asset.category in ("rail", "foliage", "rock"):
                continue
            bvh = p.asset.get_bvh()
            if bvh is None:
                continue
            cand_brushes = brush_grid_3d.query(
                (p.world_min[0] - 1.0, p.world_min[1] - 1.0, p.world_min[2] - 1.0),
                (p.world_max[0] + 1.0, p.world_max[1] + 1.0, p.world_max[2] + 1.0),
            )
            if not cand_brushes:
                continue
            # Transform vertices once for this prop in deep mode
            wverts = [transform_point(p.rot, p.scale, p.origin, v) for v in p.asset.verts]
            for bi in cand_brushes:
                b = playable_visual_brushes[bi]
                if not aabb_overlap(p.world_min, p.world_max, b.mins, b.maxs, margin=-0.5):
                    continue
                for f in b.faces:
                    if f.is_disp or f.area < 16.0 or is_tool_material(f.material) or is_water_material(f.material):
                        continue
                    if not aabb_overlap(p.world_min, p.world_max, f.mins, f.maxs, margin=-0.5):
                        continue
                    fn = f.normal
                    fd = f.dist
                    # A prop entirely outside this plane can rest on the brush
                    # without two faces competing for the same visible pixels.
                    support = sum(fn[k] * (p.world_min[k] if fn[k] >= 0 else p.world_max[k]) for k in range(3))
                    if support >= fd - 0.25:
                        continue
                    tot_area = 0.0
                    c_sum = [0.0, 0.0, 0.0]
                    for i0, i1, i2 in p.asset.tris:
                        v0, v1, v2 = wverts[i0], wverts[i1], wverts[i2]
                        if (
                            abs(v_dot(fn, v0) - fd) > 0.25
                            or abs(v_dot(fn, v1) - fd) > 0.25
                            or abs(v_dot(fn, v2) - fd) > 0.25
                        ):
                            continue
                        # Quick XY/Z AABB reject
                        if (
                            max(v0[0], v1[0], v2[0]) < f.mins[0] - 0.2
                            or min(v0[0], v1[0], v2[0]) > f.maxs[0] + 0.2
                            or max(v0[1], v1[1], v2[1]) < f.mins[1] - 0.2
                            or min(v0[1], v1[1], v2[1]) > f.maxs[1] + 0.2
                            or max(v0[2], v1[2], v2[2]) < f.mins[2] - 0.2
                            or min(v0[2], v1[2], v2[2]) > f.maxs[2] + 0.2
                        ):
                            continue
                        ov_a, ov_c = coplanar_poly_overlap_3d((v0, v1, v2), f.verts, fn, fd)
                        if ov_a > 1.0 and ov_c is not None:
                            tot_area += ov_a
                            c_sum[0] += ov_c[0] * ov_a
                            c_sum[1] += ov_c[1] * ov_a
                            c_sum[2] += ov_c[2] * ov_a
                    if tot_area >= 24.0:
                        cent = (c_sum[0] / tot_area, c_sum[1] / tot_area, c_sum[2] / tot_area)
                        raw_findings.append(
                            _RawFinding(
                                code="GEO_PROP_BRUSH_ZFIGHT",
                                severity="warning",
                                message=(
                                    f"Prop {p.model_stem} ({p.subject}) has {tot_area:.0f} HU² of triangles "
                                    f"coplanar with brush {b.brush_id} ({f.material}) at {_round_pos(cent)}."
                                ),
                                pos=_round_pos(cent),
                                subject=p.subject,
                                related=[b.brush_id],
                                parameters={
                                    "model": p.model,
                                    "brush_material": f.material,
                                    "overlap_area_hu2": round(tot_area, 1),
                                },
                                group_key=f"{p.model}|{f.material.lower()}",
                                rank_metric=tot_area,
                            )
                        )

    timings_ms["prop_brush"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ------------------------------------------------------------------
    # Stage 6: Floating / Buried Pickups & Props
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    support_brush_grid_2d = SpatialGrid2D(cell_size=256.0)
    for ci, b in enumerate(collision_brushes):
        support_brush_grid_2d.insert(ci, b.mins[0], b.mins[1], b.maxs[0], b.maxs[1])

    disp_grid_2d = SpatialGrid2D(cell_size=256.0)
    for di, d in enumerate(playable_displacements):
        if d.is_upward:
            disp_grid_2d.insert(di, d.mins[0], d.mins[1], d.maxs[0], d.maxs[1])

    prop_grid_2d = SpatialGrid2D(cell_size=256.0)
    for pi, p in enumerate(playable_props):
        prop_grid_2d.insert(pi, p.world_min[0], p.world_min[1], p.world_max[0], p.world_max[1])

    def _highest_disp_z(x: float, y: float) -> float | None:
        best: float | None = None
        for di in disp_grid_2d.query_point(x, y):
            hz = disp_height_at(playable_displacements[di], x, y)
            if hz is not None and (best is None or hz > best):
                best = hz
        return best

    def _find_support_z(x: float, y: float, z_start: float, ignore_prop_idx: int = -1) -> float | None:
        best_z: float | None = None
        for ci in support_brush_grid_2d.query_point(x, y):
            hz = ray_hit_brush_down(x, y, z_start, collision_brushes[ci])
            if hz is not None and (best_z is None or hz > best_z):
                best_z = hz
        for di in disp_grid_2d.query_point(x, y):
            hz = disp_height_at(playable_displacements[di], x, y)
            if hz is not None and hz <= z_start + 0.5 and (best_z is None or hz > best_z):
                best_z = hz
        for pi in prop_grid_2d.query_point(x, y):
            if pi == ignore_prop_idx:
                continue
            other = playable_props[pi]
            if (
                x < other.world_min[0] - 0.5
                or x > other.world_max[0] + 0.5
                or y < other.world_min[1] - 0.5
                or y > other.world_max[1] + 0.5
                or other.world_min[2] > z_start + 0.5
            ):
                continue
            if best_z is not None and other.world_max[2] <= best_z:
                continue
            if other.asset.mesh_status == "mesh":
                bvh = other.asset.get_bvh()
                if bvh is not None:
                    inv_s = 1.0 / other.scale
                    org_l = v_scale(mat3_T_vec(other.rot, v_sub((x, y, z_start), other.origin)), inv_s)
                    dir_l = mat3_T_vec(other.rot, (0.0, 0.0, -1.0))
                    max_t = (z_start - other.world_min[2] + 4.0) * inv_s
                    t = ray_hit_bvh_nearest(bvh, org_l, dir_l, max(1.0, max_t))
                    if t is not None:
                        hz = z_start - t * other.scale
                        if best_z is None or hz > best_z:
                            best_z = hz
            else:
                hz = other.world_max[2]
                if hz <= z_start + 0.5 and (best_z is None or hz > best_z):
                    best_z = hz
        return best_z

    # Pickups: buried or floating
    for pk in playable_pickups:
        ox, oy, oz = pk.origin
        probe_mid = (ox, oy, oz + 8.0)
        buried_in: str | None = None
        buried_depth = 0.0
        for bi in brush_grid_3d.query((ox - 8.0, oy - 8.0, oz), (ox + 8.0, oy + 8.0, oz + 16.0)):
            b = playable_visual_brushes[bi]
            dep = point_inside_brush(probe_mid, b, margin=1.5)
            if dep > buried_depth:
                buried_depth = dep
                buried_in = b.brush_id

        if buried_in is not None:
            raw_findings.append(
                _RawFinding(
                    code="GEO_PICKUP_BURIED",
                    severity="error",
                    message=(
                        f"Pickup {pk.subject} at {_round_pos(pk.origin)} is buried inside solid brush "
                        f"{buried_in} (depth {buried_depth:.1f} HU)."
                    ),
                    pos=_round_pos(pk.origin),
                    subject=pk.subject,
                    related=[buried_in],
                    parameters={"classname": pk.classname, "depth_hu": round(buried_depth, 2)},
                    group_key=pk.classname,
                    rank_metric=buried_depth,
                )
            )
            continue

        disp_z = _highest_disp_z(ox, oy)
        if disp_z is not None and oz + 8.0 < disp_z - 6.0:
            raw_findings.append(
                _RawFinding(
                    code="GEO_PICKUP_BURIED",
                    severity="warning",
                    message=(
                        f"Pickup {pk.subject} at {_round_pos(pk.origin)} lies {disp_z - oz:.1f} HU below "
                        f"displacement terrain surface (z={disp_z:.1f})."
                    ),
                    pos=_round_pos(pk.origin),
                    subject=pk.subject,
                    related=[],
                    parameters={
                        "classname": pk.classname,
                        "disp_z": round(disp_z, 1),
                        "depth_hu": round(disp_z - oz, 1),
                    },
                    group_key=pk.classname,
                    rank_metric=disp_z - oz,
                )
            )
            continue

        # Support check below pickup
        best_sup: float | None = None
        for dx, dy in ((0.0, 0.0), (-8.0, -8.0), (8.0, -8.0), (-8.0, 8.0), (8.0, 8.0)):
            sz = _find_support_z(ox + dx, oy + dy, oz + 4.0)
            if sz is not None and (best_sup is None or sz > best_sup):
                best_sup = sz
        if best_sup is None or (oz - best_sup) > 24.0:
            gap = (oz - best_sup) if best_sup is not None else 9999.0
            raw_findings.append(
                _RawFinding(
                    code="GEO_PICKUP_FLOATING",
                    severity="warning",
                    message=(
                        f"Pickup {pk.subject} at {_round_pos(pk.origin)} is floating "
                        + (
                            f"{gap:.1f} HU above support (z={best_sup:.1f})."
                            if best_sup is not None
                            else "with no support below."
                        )
                    ),
                    pos=_round_pos(pk.origin),
                    subject=pk.subject,
                    related=[],
                    parameters={
                        "classname": pk.classname,
                        "gap_hu": round(gap, 1) if best_sup is not None else None,
                        "support_z": round(best_sup, 1) if best_sup is not None else None,
                    },
                    group_key=pk.classname,
                    rank_metric=gap if best_sup is not None else 500.0,
                )
            )

    # Props: displacement-buried or floating (cache nearest support_z for Stage 7 cover check too)
    prop_support_z: dict[int, float | None] = {}

    for pi, p in enumerate(playable_props):
        if p.buried:
            continue
        cx = (p.world_min[0] + p.world_max[0]) * 0.5
        cy = (p.world_min[1] + p.world_max[1]) * 0.5
        bottom_z = p.world_min[2]
        top_z = p.world_max[2]

        # Check if prop is completely buried underneath an upward displacement surface
        disp_z = _highest_disp_z(cx, cy)
        if disp_z is not None and top_z < disp_z - 6.0:
            p.buried = True
            raw_findings.append(
                _RawFinding(
                    code="GEO_PROP_BURIED",
                    severity="warning",
                    message=(
                        f"Prop {p.model_stem} ({p.subject}) lies completely underneath displacement terrain "
                        f"at {_round_pos(p.origin)} (top z={top_z:.1f} < terrain z={disp_z:.1f})."
                    ),
                    pos=_round_pos(p.origin),
                    subject=p.subject,
                    related=[],
                    parameters={
                        "model": p.model,
                        "prop_top_z": round(top_z, 1),
                        "disp_z": round(disp_z, 1),
                        "depth_hu": round(disp_z - top_z, 1),
                    },
                    group_key=p.model,
                    rank_metric=disp_z - top_z,
                )
            )
            continue

        if p.asset.mount_expected or p.parentname:
            continue

        # Check if attached to / resting within 6 HU of ANY solid brush (wall/ceiling/floor)
        pad = 6.0
        exp_min = (p.world_min[0] - pad, p.world_min[1] - pad, p.world_min[2] - pad)
        exp_max = (p.world_max[0] + pad, p.world_max[1] + pad, p.world_max[2] + pad)
        exp_obb = OBB(
            center=p.obb.center,
            half_extents=(
                p.obb.half_extents[0] + pad,
                p.obb.half_extents[1] + pad,
                p.obb.half_extents[2] + pad,
            ),
            axes=p.obb.axes,
            world_min=exp_min,
            world_max=exp_max,
        )
        attached = False
        for bi in brush_grid_3d.query(exp_min, exp_max):
            if obb_intersects_brush(exp_obb, playable_visual_brushes[bi], margin=0.0) > 0.0:
                attached = True
                break
        if attached:
            continue

        # Check if touching / supported by a nearby prop (e.g., crate stacked on table/crate)
        for pj in prop_grid_3d.query(exp_min, exp_max):
            if pj == pi:
                continue
            other = playable_props[pj]
            if obb_sat_penetration(exp_obb, other.obb, min_pen=0.0) > 0.0:
                attached = True
                break
        if attached:
            continue

        # Terrain-planted / sunk prop check: if a displacement surface passes through
        # the prop's vertical extent at its origin or XY center (not bounding-box corners,
        # so a tree canopy touching a hillside doesn't excuse a floating trunk), treat as supported.
        origin_disp_z = _highest_disp_z(p.origin[0], p.origin[1])
        planted_z: float | None = None
        for dz_cand in (origin_disp_z, disp_z):
            if dz_cand is not None and (bottom_z - 12.0) <= dz_cand <= (top_z + 2.0):
                if planted_z is None or dz_cand > planted_z:
                    planted_z = dz_cand
        if planted_z is not None:
            prop_support_z[pi] = planted_z
            continue

        # Sample downward support rays across the prop's horizontal footprint
        hx = max(2.0, (p.world_max[0] - p.world_min[0]) * 0.35)
        hy = max(2.0, (p.world_max[1] - p.world_min[1]) * 0.35)
        best_sup = None
        for sx, sy in (
            (cx, cy),
            (cx - hx, cy - hy),
            (cx + hx, cy - hy),
            (cx - hx, cy + hy),
            (cx + hx, cy + hy),
        ):
            sz = _find_support_z(sx, sy, bottom_z + 4.0, ignore_prop_idx=pi)
            if sz is not None and (best_sup is None or sz > best_sup):
                best_sup = sz
        prop_support_z[pi] = best_sup

        if best_sup is None or (bottom_z - best_sup) > 12.0:
            gap = (bottom_z - best_sup) if best_sup is not None else 9999.0
            raw_findings.append(
                _RawFinding(
                    code="GEO_PROP_FLOATING",
                    severity="warning",
                    message=(
                        f"Prop {p.model_stem} ({p.subject}) at {_round_pos(p.origin)} is floating "
                        + (
                            f"{gap:.1f} HU above support (bottom z={bottom_z:.1f}, support z={best_sup:.1f})."
                            if best_sup is not None
                            else f"with no solid support below (bottom z={bottom_z:.1f})."
                        )
                    ),
                    pos=_round_pos(p.origin),
                    subject=p.subject,
                    related=[],
                    parameters={
                        "model": p.model,
                        "geometry_mode": "exact_mesh" if p.asset.mesh_status == "mesh" else p.asset.mesh_status,
                        "prop_bottom_z": round(bottom_z, 1),
                        "support_z": round(best_sup, 1) if best_sup is not None else None,
                        "gap_hu": round(gap, 1) if best_sup is not None else None,
                    },
                    group_key=p.model,
                    rank_metric=gap if best_sup is not None else 500.0,
                )
            )

    timings_ms["floating_buried"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ------------------------------------------------------------------
    # Stage 7: Missing Physical Collision for Cover (Evidence-Based)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()

    def _has_covering_collision_brush(p: _PropInstance) -> bool:
        cands = collision_grid_3d.query(p.world_min, p.world_max)
        if not cands:
            return False
        nearby = [
            collision_brushes[ci]
            for ci in cands
            if aabb_overlap(
                p.world_min, p.world_max, collision_brushes[ci].mins, collision_brushes[ci].maxs, margin=-1.0
            )
        ]
        if not nearby:
            return False
        # Sample 3x3x3 = 27 interior points of the prop's OBB to test clip/solid coverage
        cx, cy, cz = p.obb.center
        hx, hy, hz = p.obb.half_extents
        u, v, w = p.obb.axes
        covered = 0
        for su in (-0.55, 0.0, 0.55):
            for sv in (-0.55, 0.0, 0.55):
                for sw in (-0.55, 0.0, 0.55):
                    pt = (
                        cx + su * hx * u[0] + sv * hy * v[0] + sw * hz * w[0],
                        cy + su * hx * u[1] + sv * hy * v[1] + sw * hz * w[1],
                        cz + su * hx * u[2] + sv * hy * v[2] + sw * hz * w[2],
                    )
                    if any(point_inside_brush(pt, b, margin=-1.0) > 0.0 for b in nearby):
                        covered += 1
                        if covered >= 10:  # >= 37% of interior volume physically clipped/solid
                            return True
        return False

    for pi, p in enumerate(playable_props):
        if p.buried or p.parentname:
            continue
        sx = p.world_max[0] - p.world_min[0]
        sy = p.world_max[1] - p.world_min[1]
        sz = p.world_max[2] - p.world_min[2]
        max_dim = max(sx, sy, sz)

        # Tier A: solid=6 (VPhysics) requested, but model has NO `.phy` file in catalog
        if p.solid == 6 and p.asset.has_phy is False and max_dim >= 24.0:
            if not _has_covering_collision_brush(p):
                raw_findings.append(
                    _RawFinding(
                        code="GEO_COVER_MISSING_PHY",
                        severity="warning",
                        message=(
                            f"Prop {p.model_stem} ({p.subject}) at {_round_pos(p.origin)} sets solid=6 (VPhysics) "
                            f"but {p.model} has no `.phy` collision model and no compensating clip brush."
                        ),
                        pos=_round_pos(p.origin),
                        subject=p.subject,
                        related=[],
                        parameters={
                            "model": p.model,
                            "solid": p.solid,
                            "has_phy": False,
                            "size_hu": [round(sx, 1), round(sy, 1), round(sz, 1)],
                        },
                        group_key=p.model,
                        rank_metric=sx * sy * sz,
                    )
                )
            continue

        # Tier B: cover-sized playable prop explicitly set solid=0 with positive cover evidence & no clip brush
        if p.solid == 0 and p.asset.category not in ("skybox", "rail", "foliage", "light", "sign", "wire", "trim"):
            horiz_max = max(sx, sy)
            horiz_min = min(sx, sy)
            if horiz_max < 28.0 or horiz_min < 18.0 or sz < 36.0:
                continue
            has_evidence = p.asset.cover_keyword or (p.asset.has_phy is True and horiz_min >= 36.0 and sz >= 44.0)
            if not has_evidence:
                continue
            if _has_covering_collision_brush(p):
                continue

            # Verify the prop rests near a walkable surface (not an unreachable aerial detail)
            cx = (p.world_min[0] + p.world_max[0]) * 0.5
            cy = (p.world_min[1] + p.world_max[1]) * 0.5
            sup_z = prop_support_z.get(pi)
            if pi not in prop_support_z:
                sup_z = _find_support_z(cx, cy, p.world_min[2] + 6.0, ignore_prop_idx=pi)
            if sup_z is None or (p.world_min[2] - sup_z) > 48.0:
                continue

            evidence_reason = "cover model keyword" if p.asset.cover_keyword else "ships VPhysics .phy hull"
            raw_findings.append(
                _RawFinding(
                    code="GEO_COVER_NO_COLLISION",
                    severity="warning",
                    message=(
                        f"Cover-sized prop {p.model_stem} ({p.subject}) at {_round_pos(p.origin)} "
                        f"({sx:.0f}x{sy:.0f}x{sz:.0f} HU) has solid=0 and no compensating clip/solid brush "
                        f"({evidence_reason})."
                    ),
                    pos=_round_pos(p.origin),
                    subject=p.subject,
                    related=[],
                    parameters={
                        "model": p.model,
                        "solid": p.solid,
                        "has_phy": p.asset.has_phy,
                        "evidence": evidence_reason,
                        "size_hu": [round(sx, 1), round(sy, 1), round(sz, 1)],
                    },
                    group_key=p.model,
                    rank_metric=sx * sy * sz,
                )
            )

    timings_ms["cover_collision"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ------------------------------------------------------------------
    # Stage 7b: Stair-entry clearance check (from add_stairs metadata)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    stair_specs = getattr(vmf, "stair_specs", None) or []
    for spec in stair_specs:
        s_lo = spec["mins"]
        s_hi = spec["maxs"]
        ascend = spec["ascend_toward"]
        s_label = str(spec.get("label") or "stairs")
        own_ids = set(spec.get("brush_ids") or ())
        lane_w = 48.0
        lane_d = 48.0
        lane_h = 78.0  # from z+4 to z+82 (clears flush floor/deck slabs)
        along_x = ascend in ("+x", "-x")
        width = (s_hi[1] - s_lo[1]) if along_x else (s_hi[0] - s_lo[0])

        # Compute foot and top landing probes just outside the stair ends.
        # `dir_sign` points uphill along the stair axis.
        dir_sign = 1.0 if ascend.startswith("+") else -1.0
        ends: list[tuple[str, float, float, float]] = []
        if along_x:
            foot_edge = s_lo[0] if dir_sign > 0 else s_hi[0]
            top_edge = s_hi[0] if dir_sign > 0 else s_lo[0]
            ends.append(("foot", foot_edge, -dir_sign, s_lo[2]))
            ends.append(("top", top_edge, dir_sign, s_hi[2]))
        else:
            foot_edge = s_lo[1] if dir_sign > 0 else s_hi[1]
            top_edge = s_hi[1] if dir_sign > 0 else s_lo[1]
            ends.append(("foot", foot_edge, -dir_sign, s_lo[2]))
            ends.append(("top", top_edge, dir_sign, s_hi[2]))

        perp_lo = s_lo[1] if along_x else s_lo[0]
        perp_hi = s_hi[1] if along_x else s_hi[0]
        if width <= lane_w + 1.0:
            lane_centers = [(perp_lo + perp_hi) * 0.5]
        else:
            half_w = lane_w * 0.5
            lane_centers = [
                (perp_lo + perp_hi) * 0.5,
                perp_lo + half_w,
                perp_hi - half_w,
            ]

        for end_name, edge_coord, out_dir, z_base in ends:
            # Start 2 HU past the stair edge (or past clip_lead at foot) so flush riser doesn't touch.
            lead_pad = float(spec.get("clip_lead_hu", 0.0)) if end_name == "foot" else 0.0
            a0 = edge_coord + out_dir * (lead_pad + 2.0)
            a1 = a0 + out_dir * lane_d
            ax0, ax1 = (a0, a1) if a0 < a1 else (a1, a0)
            z0_box = z_base + 4.0
            z1_box = z_base + 4.0 + lane_h

            any_lane_clear = False
            first_blocker: str | None = None
            for pc in lane_centers:
                p0, p1 = pc - lane_w * 0.5, pc + lane_w * 0.5
                box_lo = (ax0, p0, z0_box) if along_x else (p0, ax0, z0_box)
                box_hi = (ax1, p1, z1_box) if along_x else (p1, ax1, z1_box)
                probe_obb = OBB(
                    center=((box_lo[0] + box_hi[0]) * 0.5, (box_lo[1] + box_hi[1]) * 0.5, (box_lo[2] + box_hi[2]) * 0.5),
                    half_extents=((box_hi[0] - box_lo[0]) * 0.5, (box_hi[1] - box_lo[1]) * 0.5, (box_hi[2] - box_lo[2]) * 0.5),
                    axes=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                    world_min=box_lo,
                    world_max=box_hi,
                )
                blocked_by: str | None = None
                for ci in collision_grid_3d.query(box_lo, box_hi):
                    cb = collision_brushes[ci]
                    if cb.brush_id in own_ids:
                        continue
                    if cb.label and (cb.label == s_label or cb.label.startswith(f"{s_label}_")):
                        continue
                    if obb_intersects_brush(probe_obb, cb, margin=1.0) > 1.0:
                        blocked_by = cb.label or f"brush#{cb.brush_id}"
                        break
                if blocked_by is None:
                    any_lane_clear = True
                    break
                if first_blocker is None:
                    first_blocker = blocked_by

            if not any_lane_clear:
                mid_p = (perp_lo + perp_hi) * 0.5
                pos = (
                    ((ax0 + ax1) * 0.5, mid_p, z_base + 36.0)
                    if along_x
                    else (mid_p, (ax0 + ax1) * 0.5, z_base + 36.0)
                )
                raw_findings.append(
                    _RawFinding(
                        code="GEO_STAIR_WALL_BLOCKED",
                        severity="warning",
                        message=(
                            f"Stair '{s_label}' {end_name} landing has no 48x48x82 HU clear entry "
                            f"(blocked by {first_blocker})."
                        ),
                        pos=_round_pos(pos),
                        subject=s_label,
                        related=[first_blocker] if first_blocker else [],
                        parameters={
                            "stair": s_label,
                            "end": end_name,
                            "blocker": first_blocker,
                        },
                        group_key=f"stair:{s_label}:{end_name}",
                        rank_metric=100.0,
                    )
                )
    timings_ms["stair_clearance"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ------------------------------------------------------------------
    # Stage 8: Group duplicate findings & assemble report
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    findings, grouped_clusters = _group_and_serialize_findings(raw_findings)
    timings_ms["group_serialize"] = round((time.perf_counter() - t0) * 1000.0, 2)
    timings_ms["total"] = round((time.perf_counter() - t_start) * 1000.0, 2)

    sev_counts = Counter(f["severity"] for f in findings)
    code_counts = Counter(f["code"] for f in findings)

    stats: dict[str, Any] = {
        "world_brushes": world_brush_count,
        "entity_brushes": entity_brush_count,
        "solid_brushes_checked": len(playable_visual_brushes),
        "clip_brushes": len(playable_clip_brushes),
        "displacement_faces": len(playable_displacements),
        "skybox_chambers": len(sky_chambers),
        "props_total": len(props_all),
        "props_checked": len(playable_props),
        "props_skybox_skipped": len(props_all) - len(playable_props),
        "props_with_exact_mesh": props_exact_mesh,
        "props_with_mdl_bbox_only": props_mdl_bbox,
        "props_with_fallback_box": props_fallback,
        "unique_models": len(unique_assets),
        "models_cached_hits": cache_hits,
        "models_with_mesh": models_with_mesh,
        "models_with_phy": models_with_phy,
        "pickups_checked": len(playable_pickups),
        "brush_faces_checked": len(face_records),
        "prop_prop_pairs_broad": prop_prop_broad,
        "prop_prop_pairs_narrow": prop_prop_narrow,
        "prop_brush_pairs_broad": prop_brush_broad,
        "prop_brush_pairs_narrow": prop_brush_narrow,
        "findings_raw_total": len(raw_findings),
        "findings_total": len(findings),
        "findings_grouped_clusters": grouped_clusters,
        "findings_by_severity": {
            "error": sev_counts.get("error", 0),
            "warning": sev_counts.get("warning", 0),
            "info": sev_counts.get("info", 0),
        },
        "findings_by_code": dict(sorted(code_counts.items())),
        "used_numpy": HAS_NUMPY,
        "deep": deep,
        "timings_ms": timings_ms,
    }

    return {
        "findings": findings,
        "stats": stats,
        "limitations": limitations,
    }
