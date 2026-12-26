"""Modular TF2 map construction and gameplay authoring kit (pure stdlib).

Layers cleanly on top of :class:`tf2_forge.maps.builder.MapBuilder` and
:class:`tf2_forge.maps.vmf.VMFMap` to provide:

- Axis-aligned brush carving (:class:`ABox`, :func:`carve_boxes`, :func:`emit_boxes`)
- Single-table wall cutouts driving both carved masonry and matching trim frames
  (:class:`Opening`, :func:`add_wall_cutouts`, :func:`add_shell`)
- Structural stairs with smooth playerclip (:func:`add_stairs`), decks with skirts/joists
  (:func:`add_deck`), extruded convex prisms (:func:`make_prism`, :func:`add_prism`),
  oriented 3D beams (:func:`make_beam`, :func:`add_beam`), gable roofs (:func:`add_gable_roof`),
  and safety railings (:func:`add_railing`)
- Exact ground/surface contact queries (:func:`floor_height_at`, :func:`place_on_ground`,
  :func:`place_prop_on_ground`, :func:`place_pickup_on_ground`)
- Readable payload track planning (:class:`TrackPlan`)
- Multi-exit team spawn rooms with unclamped spaced slots, team-filtered doors, visualizers,
  nobuilds, and resupply lockers (:class:`SpawnExit`, :class:`ResupplySpec`, :class:`SpawnRoom`,
  :func:`add_multi_exit_spawn`)
- Reusable moving gates/bridges (:class:`MovingGate`, :func:`add_moving_gate`)
- Tested Payload stage assignment, spawn handoffs with safe eviction closures, named capture
  hooks, and clean round-restart resets (:class:`PayloadStage`, :class:`PayloadWiring`,
  :func:`configure_payload_stages`, :func:`hook_on_capture`)
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from tf2_forge.maps.builder import TEAM_NUM, MapBuilder, PickupKind, TeamName
from tf2_forge.maps.vmf import (
    Brush,
    Entity,
    RampDirection,
    Side,
    Vec3,
    _cross,
    _dot,
    _fmt_num,
    _fmt_vec3,
    _length,
    default_uv_axes,
    orient_plane_outward,
    plane_outward_normal,
)

WallSide = Literal["n", "s", "e", "w"]
Axis = Literal["x", "y", "z"]
ExitKind = Literal["door", "setup_gate", "open"]

MAT_NODRAW = "TOOLS/TOOLSNODRAW"
MAT_CLIP = "TOOLS/TOOLSPLAYERCLIP"
MAT_TRIGGER = "TOOLS/TOOLSTRIGGER"
MAT_NO_ENTRY = "OVERLAYS/NO_ENTRY"

_FACE_KEYS = ("west", "east", "south", "north", "bottom", "top")
_SIDE_TO_OUTWARD_FACE: dict[WallSide, str] = {
    "n": "north",
    "s": "south",
    "e": "east",
    "w": "west",
}
_SIDE_TO_INWARD_FACE: dict[WallSide, str] = {
    "n": "south",
    "s": "north",
    "e": "west",
    "w": "east",
}
_SIDE_TO_OUTWARD_YAW: dict[WallSide, float] = {
    "e": 0.0,
    "n": 90.0,
    "w": 180.0,
    "s": 270.0,
}
_SIDE_TO_INWARD_YAW: dict[WallSide, float] = {
    "e": 180.0,
    "n": 270.0,
    "w": 0.0,
    "s": 90.0,
}
_VALID_SIDES = frozenset(("n", "s", "e", "w"))


# ---------------------------------------------------------------------------
# Internal vector & validation helpers
# ---------------------------------------------------------------------------


def _vadd(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vsub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vscale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _vnorm(a: Vec3) -> Vec3:
    ln = _length(a)
    if ln < 1e-9:
        raise ValueError(f"Cannot normalize zero-length vector: {a!r}")
    return (a[0] / ln, a[1] / ln, a[2] / ln)


def _validate_box_bounds(mins: Vec3, maxs: Vec3, context: str = "box") -> tuple[Vec3, Vec3]:
    x0, y0, z0 = (float(mins[0]), float(mins[1]), float(mins[2]))
    x1, y1, z1 = (float(maxs[0]), float(maxs[1]), float(maxs[2]))
    if not all(math.isfinite(v) for v in (x0, y0, z0, x1, y1, z1)):
        raise ValueError(f"{context}: bounds must be finite, got mins={mins!r}, maxs={maxs!r}.")
    if x1 <= x0 + 1e-4 or y1 <= y0 + 1e-4 or z1 <= z0 + 1e-4:
        raise ValueError(
            f"{context}: maxs must be strictly greater than mins on all axes, got mins={mins!r}, maxs={maxs!r}."
        )
    return (x0, y0, z0), (x1, y1, z1)


def _validate_side(side: str, context: str = "side") -> WallSide:
    if side not in _VALID_SIDES:
        raise ValueError(f"{context}: expected one of 'n', 's', 'e', 'w', got {side!r}.")
    return side  # type: ignore[return-value]


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return slug or "hook"


def _find_entities_by_targetname(builder: MapBuilder, targetname: str) -> list[Entity]:
    return [e for e in builder.vmf.entities if e.properties.get("targetname") == targetname]


def _all_targetnames(builder: MapBuilder) -> set[str]:
    return {t for e in builder.vmf.entities if (t := e.properties.get("targetname"))}


def _parse_origin(ent: Entity) -> Vec3 | None:
    raw = ent.properties.get("origin")
    if not raw:
        return None
    parts = raw.split()
    if len(parts) != 3:
        return None
    try:
        return (float(parts[0]), float(parts[1]), float(parts[2]))
    except ValueError:
        return None


def _solid_from_loops(
    bottom: Sequence[Vec3],
    top: Sequence[Vec3],
    *,
    side_material: str,
    cap_bottom: str,
    cap_top: str,
    side_materials: Sequence[str | None] | None = None,
    texture_scale: float = 0.25,
    lightmapscale: int = 16,
    label: str = "",
) -> Brush:
    """Build a convex brush from two matching vertex loops of equal length >= 3."""
    n = len(bottom)
    if n < 3 or len(top) != n:
        raise ValueError(f"Solid loops must have matching length >= 3 (got {len(bottom)} and {len(top)}).")
    if side_materials is not None and len(side_materials) != n:
        raise ValueError(f"side_materials length ({len(side_materials)}) must match polygon edges ({n}).")

    all_pts = list(bottom) + list(top)
    interior: Vec3 = (
        sum(p[0] for p in all_pts) / len(all_pts),
        sum(p[1] for p in all_pts) / len(all_pts),
        sum(p[2] for p in all_pts) / len(all_pts),
    )

    raw_faces: list[tuple[Vec3, Vec3, Vec3, str]] = [
        (top[0], top[1], top[2], cap_top),
        (bottom[0], bottom[2], bottom[1], cap_bottom),
    ]
    for i in range(n):
        j = (i + 1) % n
        mat = side_materials[i] if (side_materials is not None and side_materials[i]) else side_material
        raw_faces.append((bottom[i], bottom[j], top[j], mat))

    sides: list[Side] = []
    for p1, p2, p3, mat in raw_faces:
        op1, op2, op3 = orient_plane_outward(p1, p2, p3, interior)
        normal = plane_outward_normal(op1, op2, op3)
        if _length(normal) < 1e-6:
            raise ValueError(f"Degenerate face while building brush {label!r}.")
        is_text = mat.upper().startswith(("SIGNS/", "OVERLAYS/"))
        u, v = default_uv_axes(normal, scale=texture_scale, viewer_right_u=is_text)
        sides.append(
            Side(
                p1=op1,
                p2=op2,
                p3=op3,
                material=mat,
                uaxis=u,
                vaxis=v,
                lightmapscale=lightmapscale,
            )
        )
    return Brush(sides=sides, label=label)


# ---------------------------------------------------------------------------
# Detail, clip, carving, prism, and beam primitives
# ---------------------------------------------------------------------------


def add_detail(builder: MapBuilder, brushes: Sequence[Brush], *, label: str = "") -> Entity:
    """Wrap one or more brushes into a ``func_detail`` brush entity.

    Use ``func_detail`` for trim, frames, stairs, railings, joists, and small structural
    details so they do not fragment VVIS visleaves. Never use ``func_detail`` to seal the void.
    """
    brush_list = list(brushes)
    if not brush_list:
        raise ValueError("add_detail requires at least one Brush.")
    if label:
        for i, br in enumerate(brush_list):
            if not br.label:
                br.label = f"{label}_{i}"
    return builder.vmf.add_entity(Entity(classname="func_detail", brushes=brush_list))


def add_playerclip(
    builder: MapBuilder,
    mins: Vec3,
    maxs: Vec3,
    *,
    label: str = "playerclip",
) -> Brush:
    """Add a ``TOOLS/TOOLSPLAYERCLIP`` world brush blocking players but not projectiles."""
    lo, hi = _validate_box_bounds(mins, maxs, context="add_playerclip")
    return builder.add_box(lo, hi, material=MAT_CLIP, label=label)


@dataclass(slots=True)
class ABox:
    """Axis-aligned box carrying per-face materials for CSG carving."""

    mins: Vec3
    maxs: Vec3
    # Ordered as [west (-X), east (+X), south (-Y), north (+Y), bottom (-Z), top (+Z)]
    face_mats: list[str]
    texture_scale: float = 0.25
    label: str = ""

    def to_brush(self) -> Brush:
        face_map = {key: mat for key, mat in zip(_FACE_KEYS, self.face_mats)}
        return Brush.box(
            self.mins,
            self.maxs,
            material=self.face_mats[0],
            face_materials=face_map,
            texture_scale=self.texture_scale,
            label=self.label,
        )


def abox(
    mins: Vec3,
    maxs: Vec3,
    material: str,
    *,
    face_materials: Mapping[str, str] | None = None,
    texture_scale: float = 0.25,
    label: str = "",
) -> ABox:
    """Construct an :class:`ABox` with optional per-face material overrides."""
    lo, hi = _validate_box_bounds(mins, maxs, context="abox")
    fm = face_materials or {}
    unknown = set(fm) - set(_FACE_KEYS)
    if unknown:
        raise ValueError(f"Unknown face_materials keys {sorted(unknown)!r}; expected subset of {_FACE_KEYS}.")
    mats = [fm.get(k, material) for k in _FACE_KEYS]
    return ABox(mins=lo, maxs=hi, face_mats=mats, texture_scale=texture_scale, label=label)


def carve_boxes(
    boxes: Sequence[ABox],
    holes: Sequence[
        tuple[float, float, float, float, float, float] | tuple[float, float, float, float, float, float, str | None]
    ],
) -> list[ABox]:
    """Subtract axis-aligned holes from ``boxes`` without creating overlapping slivers.

    Each hole is ``(x0, y0, z0, x1, y1, z1)`` or ``(x0, y0, z0, x1, y1, z1, cut_material)``.
    When ``cut_material`` is provided, newly exposed cut faces receive that material while
    all original exterior faces preserve their materials.
    """
    cur = list(boxes)
    eps = 1e-4
    for h in holes:
        if len(h) not in (6, 7):
            raise ValueError(f"Carve hole must have 6 or 7 elements, got {len(h)}: {h!r}")
        x0, y0, z0, x1, y1, z1 = (float(h[i]) for i in range(6))
        hlo = (min(x0, x1), min(y0, y1), min(z0, z1))
        hhi = (max(x0, x1), max(y0, y1), max(z0, z1))
        if any(hhi[k] - hlo[k] <= eps for k in range(3)):
            continue
        cut_mat = h[6] if len(h) == 7 else None

        nxt: list[ABox] = []
        for b in cur:
            if any(b.maxs[k] <= hlo[k] + eps or b.mins[k] >= hhi[k] - eps for k in range(3)):
                nxt.append(b)
                continue
            # Prefer horizontal splits (X/Y) before Z so wall lintels sit cleanly between jamb piers.
            sizes = [b.maxs[k] - b.mins[k] for k in range(3)]
            order = sorted(range(3), key=lambda k: (k == 2, -sizes[k]))
            clo = list(b.mins)
            chi = list(b.maxs)
            cm = list(b.face_mats)
            for k in order:
                if hlo[k] > clo[k] + eps:
                    m = list(cm)
                    m[2 * k + 1] = cut_mat if cut_mat is not None else cm[2 * k + 1]
                    hi2 = list(chi)
                    hi2[k] = hlo[k]
                    nxt.append(
                        ABox(
                            mins=(clo[0], clo[1], clo[2]),
                            maxs=(hi2[0], hi2[1], hi2[2]),
                            face_mats=m,
                            texture_scale=b.texture_scale,
                            label=b.label,
                        )
                    )
                    clo[k] = hlo[k]
                if hhi[k] < chi[k] - eps:
                    m = list(cm)
                    m[2 * k] = cut_mat if cut_mat is not None else cm[2 * k]
                    lo2 = list(clo)
                    lo2[k] = hhi[k]
                    nxt.append(
                        ABox(
                            mins=(lo2[0], lo2[1], lo2[2]),
                            maxs=(chi[0], chi[1], chi[2]),
                            face_mats=m,
                            texture_scale=b.texture_scale,
                            label=b.label,
                        )
                    )
                    chi[k] = hhi[k]
        cur = nxt
    return cur


def emit_boxes(builder: MapBuilder, boxes: Sequence[ABox], *, detail: bool = False, label: str = "") -> list[Brush]:
    """Convert :class:`ABox` list into VMF brushes and add them to ``builder``."""
    built = [b.to_brush() for b in boxes]
    if not built:
        return []
    if detail:
        add_detail(builder, built, label=label)
    else:
        for br in built:
            builder.vmf.add_world_brush(br)
    return built


def _ensure_convex_ccw(poly_2d: Sequence[tuple[float, float]]) -> tuple[list[tuple[float, float]], bool]:
    """Validate convexity and return ``(ccw_polygon, was_reversed)``."""
    pts = [(float(p[0]), float(p[1])) for p in poly_2d]
    if len(pts) < 3:
        raise ValueError(f"Polygon must have at least 3 vertices, got {len(pts)}.")
    for p in pts:
        if not (math.isfinite(p[0]) and math.isfinite(p[1])):
            raise ValueError(f"Polygon contains non-finite vertex: {p!r}")

    area2 = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        area2 += x0 * y1 - x1 * y0
    if abs(area2) < 1e-4:
        raise ValueError("Polygon is degenerate (zero area).")

    was_reversed = area2 < 0.0
    if was_reversed:
        pts = list(reversed(pts))

    for i in range(n):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % n]
        cx, cy = pts[(i + 2) % n]
        edge1 = (bx - ax, by - ay)
        edge2 = (cx - bx, cy - by)
        if math.hypot(*edge1) < 1e-4:
            raise ValueError(f"Polygon has duplicate/zero-length edge at vertex {i}: {pts[i]!r}")
        cross_z = edge1[0] * edge2[1] - edge1[1] * edge2[0]
        if cross_z < -1e-4:
            raise ValueError("Polygon must be strictly convex for VMF brush extrusion.")

    return pts, was_reversed


def make_prism(
    poly_2d: Sequence[tuple[float, float]],
    a0: float,
    a1: float,
    *,
    axis: Axis = "z",
    material: str = "CONCRETE/CONCRETEWALL011",
    cap0_material: str | None = None,
    cap1_material: str | None = None,
    side_materials: Sequence[str | None] | None = None,
    texture_scale: float = 0.25,
    lightmapscale: int = 16,
    label: str = "prism",
) -> Brush:
    """Extrude a convex 2D polygon along ``axis``.

    - ``axis='z'``: ``poly_2d`` vertices are ``(x, y)`` extruded from ``z=a0`` to ``z=a1``.
    - ``axis='x'``: ``poly_2d`` vertices are ``(y, z)`` extruded from ``x=a0`` to ``x=a1``.
    - ``axis='y'``: ``poly_2d`` vertices are ``(x, z)`` extruded from ``y=a0`` to ``y=a1``.
    """
    if axis not in ("x", "y", "z"):
        raise ValueError(f"Unsupported extrusion axis {axis!r}; expected 'x', 'y', or 'z'.")
    lo, hi = (float(a0), float(a1)) if a0 <= a1 else (float(a1), float(a0))
    if hi - lo <= 1e-4:
        raise ValueError(f"Prism extrusion span must be positive, got a0={a0}, a1={a1}.")

    pts, reversed_flag = _ensure_convex_ccw(poly_2d)
    smats = list(side_materials) if side_materials is not None else None
    if smats is not None:
        if len(smats) != len(pts):
            raise ValueError(f"side_materials length ({len(smats)}) must match polygon vertex count ({len(pts)}).")
        if reversed_flag:
            smats = [smats[(len(pts) - 2 - i) % len(pts)] for i in range(len(pts))]

    def _lift(u: float, v: float, a: float) -> Vec3:
        if axis == "z":
            return (u, v, a)
        if axis == "x":
            return (a, u, v)
        return (u, a, v)

    bottom = [_lift(u, v, lo) for u, v in pts]
    top = [_lift(u, v, hi) for u, v in pts]
    return _solid_from_loops(
        bottom,
        top,
        side_material=material,
        cap_bottom=cap0_material or material,
        cap_top=cap1_material or material,
        side_materials=smats,
        texture_scale=texture_scale,
        lightmapscale=lightmapscale,
        label=label,
    )


def add_prism(
    builder: MapBuilder,
    poly_2d: Sequence[tuple[float, float]],
    a0: float,
    a1: float,
    *,
    axis: Axis = "z",
    material: str = "CONCRETE/CONCRETEWALL011",
    cap0_material: str | None = None,
    cap1_material: str | None = None,
    side_materials: Sequence[str | None] | None = None,
    texture_scale: float = 0.25,
    detail: bool = True,
    label: str = "prism",
) -> Brush:
    """Create and add an extruded convex prism brush (``func_detail`` by default)."""
    br = make_prism(
        poly_2d,
        a0,
        a1,
        axis=axis,
        material=material,
        cap0_material=cap0_material,
        cap1_material=cap1_material,
        side_materials=side_materials,
        texture_scale=texture_scale,
        label=label,
    )
    if detail:
        add_detail(builder, [br], label=label)
    else:
        builder.vmf.add_world_brush(br)
    return br


def make_beam(
    p0: Vec3,
    p1: Vec3,
    width: float,
    height: float,
    material: str = "METAL/IBEAM001",
    *,
    up: Vec3 = (0.0, 0.0, 1.0),
    extend: float = 0.0,
    texture_scale: float = 0.25,
    lightmapscale: int = 16,
    label: str = "beam",
) -> Brush:
    """Create an oriented rectangular structural beam between 3D points ``p0`` and ``p1``."""
    if width <= 1e-4 or height <= 1e-4:
        raise ValueError(f"Beam width and height must be positive, got width={width}, height={height}.")
    a = (float(p0[0]), float(p0[1]), float(p0[2]))
    b = (float(p1[0]), float(p1[1]), float(p1[2]))
    delta = _vsub(b, a)
    seg_len = _length(delta)
    if seg_len <= 1e-4:
        raise ValueError(f"Beam endpoints must be distinct, got p0={p0!r}, p1={p1!r}.")
    d = _vscale(delta, 1.0 / seg_len)
    if extend:
        a = _vsub(a, _vscale(d, extend))
        b = _vadd(b, _vscale(d, extend))
        if _length(_vsub(b, a)) <= 1e-4:
            raise ValueError("Beam extend shrank beam to zero or negative length.")

    up_v = _vnorm((float(up[0]), float(up[1]), float(up[2])))
    if abs(_dot(d, up_v)) > 0.98:
        up_v = (1.0, 0.0, 0.0) if abs(d[0]) < 0.9 else (0.0, 1.0, 0.0)
    right = _vnorm(_cross(d, up_v))
    true_up = _vnorm(_cross(right, d))

    hw = width * 0.5
    hh = height * 0.5
    offsets = (
        _vadd(_vscale(right, -hw), _vscale(true_up, -hh)),
        _vadd(_vscale(right, hw), _vscale(true_up, -hh)),
        _vadd(_vscale(right, hw), _vscale(true_up, hh)),
        _vadd(_vscale(right, -hw), _vscale(true_up, hh)),
    )
    loop0 = [_vadd(a, off) for off in offsets]
    loop1 = [_vadd(b, off) for off in offsets]
    return _solid_from_loops(
        loop0,
        loop1,
        side_material=material,
        cap_bottom=material,
        cap_top=material,
        texture_scale=texture_scale,
        lightmapscale=lightmapscale,
        label=label,
    )


def add_beam(
    builder: MapBuilder,
    p0: Vec3,
    p1: Vec3,
    width: float,
    height: float,
    material: str = "METAL/IBEAM001",
    *,
    up: Vec3 = (0.0, 0.0, 1.0),
    extend: float = 0.0,
    texture_scale: float = 0.25,
    detail: bool = True,
    label: str = "beam",
) -> Brush:
    """Create and add an oriented 3D structural beam (``func_detail`` by default)."""
    br = make_beam(
        p0,
        p1,
        width,
        height,
        material=material,
        up=up,
        extend=extend,
        texture_scale=texture_scale,
        label=label,
    )
    if detail:
        add_detail(builder, [br], label=label)
    else:
        builder.vmf.add_world_brush(br)
    return br


# ---------------------------------------------------------------------------
# Single-table openings, walls, building shells, stairs, decks, roofs
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Opening:
    """A single doorway, window, or cutaway entry in a wall/shell opening table.

    ``a0..a1`` runs along world X for ``'n'``/``'s'`` walls and along world Y for ``'e'``/``'w'`` walls.
    One list of :class:`Opening` drives both wall cutouts and matching trim frames.
    """

    side: WallSide
    a0: float
    a1: float
    z0: float
    z1: float
    frame: bool = True
    frame_width: float = 8.0
    frame_depth: float = 4.0
    sill: bool = False
    glass_material: str | None = None
    frame_material: str | None = None
    jamb_material: str | None = None
    label: str = ""

    def __post_init__(self) -> None:
        _validate_side(self.side, context="Opening.side")
        if self.a1 <= self.a0 + 1e-4:
            raise ValueError(f"Opening span must have a1 > a0, got ({self.a0}, {self.a1}).")
        if self.z1 <= self.z0 + 1e-4:
            raise ValueError(f"Opening height must have z1 > z0, got ({self.z0}, {self.z1}).")
        if self.frame_width <= 0.0:
            raise ValueError(f"Opening.frame_width must be positive, got {self.frame_width}.")
        if self.frame_depth < 0.0:
            raise ValueError(f"Opening.frame_depth must be >= 0, got {self.frame_depth}.")

    @classmethod
    def centered(
        cls,
        side: WallSide,
        center: float,
        width: float,
        z0: float,
        z1: float,
        **kwargs: Any,
    ) -> Opening:
        """Create an :class:`Opening` specified by span center and width."""
        if width <= 0.0:
            raise ValueError(f"Opening width must be positive, got {width}.")
        half = width * 0.5
        return cls(side=side, a0=center - half, a1=center + half, z0=z0, z1=z1, **kwargs)


def _wall_cut_hole(
    side: WallSide,
    wall_mins: Vec3,
    wall_maxs: Vec3,
    op: Opening,
    jamb_material: str | None,
) -> tuple[float, float, float, float, float, float, str | None]:
    pad = 8.0
    # Cut out the frame volume as well as the clear opening. Otherwise the
    # underside of a lintel shares a visible plane with the masonry.
    width = op.frame_width if op.frame else 0.0
    low = op.z0 - (width if op.sill else 0)
    high = op.z1 + width
    a, b = op.a0 - width, op.a1 + width
    jmat = op.jamb_material if op.jamb_material is not None else jamb_material
    if side in ("n", "s"):
        return (a, wall_mins[1] - pad, low, b, wall_maxs[1] + pad, high, jmat)
    return (wall_mins[0] - pad, a, low, wall_maxs[0] + pad, b, high, jmat)


def _build_opening_frame_brushes(
    side: WallSide,
    wall_mins: Vec3,
    wall_maxs: Vec3,
    op: Opening,
    default_frame_material: str,
) -> list[Brush]:
    """Emit jamb posts, header lintel, optional window sill, and optional glass pane."""
    brushes: list[Brush] = []
    fmat = op.frame_material or default_frame_material
    w = op.frame_width
    d = op.frame_depth
    tag = op.label or f"frame_{side}"

    if side in ("n", "s"):
        lo_n = wall_mins[1] - d
        hi_n = wall_maxs[1] + d
        mid_n = (wall_mins[1] + wall_maxs[1]) * 0.5
        if op.frame:
            brushes.append(Brush.box((op.a0 - w, lo_n, op.z0), (op.a0, hi_n, op.z1), fmat, label=f"{tag}_l"))
            brushes.append(Brush.box((op.a1, lo_n, op.z0), (op.a1 + w, hi_n, op.z1), fmat, label=f"{tag}_r"))
            brushes.append(
                Brush.box((op.a0 - w, lo_n - 1.0, op.z1), (op.a1 + w, hi_n + 1.0, op.z1 + w), fmat, label=f"{tag}_top")
            )
            if op.sill:
                brushes.append(
                    Brush.box(
                        (op.a0 - w, lo_n - 2.0, op.z0 - w),
                        (op.a1 + w, hi_n + 2.0, op.z0),
                        fmat,
                        label=f"{tag}_sill",
                    )
                )
        if op.glass_material:
            brushes.append(
                Brush.box(
                    (op.a0, mid_n - 1.0, op.z0),
                    (op.a1, mid_n + 1.0, op.z1),
                    material=MAT_NODRAW,
                    face_materials={"north": op.glass_material, "south": op.glass_material},
                    label=f"{tag}_glass",
                )
            )
    else:
        lo_n = wall_mins[0] - d
        hi_n = wall_maxs[0] + d
        mid_n = (wall_mins[0] + wall_maxs[0]) * 0.5
        if op.frame:
            brushes.append(Brush.box((lo_n, op.a0 - w, op.z0), (hi_n, op.a0, op.z1), fmat, label=f"{tag}_l"))
            brushes.append(Brush.box((lo_n, op.a1, op.z0), (hi_n, op.a1 + w, op.z1), fmat, label=f"{tag}_r"))
            brushes.append(
                Brush.box((lo_n - 1.0, op.a0 - w, op.z1), (hi_n + 1.0, op.a1 + w, op.z1 + w), fmat, label=f"{tag}_top")
            )
            if op.sill:
                brushes.append(
                    Brush.box(
                        (lo_n - 2.0, op.a0 - w, op.z0 - w),
                        (hi_n + 2.0, op.a1 + w, op.z0),
                        fmat,
                        label=f"{tag}_sill",
                    )
                )
        if op.glass_material:
            brushes.append(
                Brush.box(
                    (mid_n - 1.0, op.a0, op.z0),
                    (mid_n + 1.0, op.a1, op.z1),
                    material=MAT_NODRAW,
                    face_materials={"east": op.glass_material, "west": op.glass_material},
                    label=f"{tag}_glass",
                )
            )
    return brushes


def add_wall_cutouts(
    builder: MapBuilder,
    mins: Vec3,
    maxs: Vec3,
    *,
    side: WallSide,
    openings: Sequence[Opening],
    material: str = "CONCRETE/CONCRETEWALL011",
    inner_material: str | None = None,
    top_material: str | None = None,
    jamb_material: str | None = None,
    frame_material: str = "METAL/IBEAM001",
    detail: bool = False,
    label: str = "wall",
) -> list[Brush]:
    """Carve all ``openings`` matching ``side`` out of a wall box and emit matching trim frames."""
    _validate_side(side, context="add_wall_cutouts.side")
    lo, hi = _validate_box_bounds(mins, maxs, context="add_wall_cutouts")
    out_face = _SIDE_TO_OUTWARD_FACE[side]
    in_face = _SIDE_TO_INWARD_FACE[side]
    fmap: dict[str, str] = {out_face: material, in_face: inner_material or material}
    if top_material:
        fmap["top"] = top_material

    wall_ab = abox(lo, hi, material, face_materials=fmap, label=label)
    side_ops = [op for op in openings if op.side == side]
    holes = [_wall_cut_hole(side, lo, hi, op, jamb_material or material) for op in side_ops]
    carved = carve_boxes([wall_ab], holes)
    emitted = emit_boxes(builder, carved, detail=detail, label=label)

    frame_brushes: list[Brush] = []
    for op in side_ops:
        frame_brushes.extend(_build_opening_frame_brushes(side, lo, hi, op, frame_material))
    if frame_brushes:
        add_detail(builder, frame_brushes, label=f"{label}_frames")
    return emitted + frame_brushes


def add_shell(
    builder: MapBuilder,
    mins: Vec3,
    maxs: Vec3,
    *,
    wall_thickness: float = 16.0,
    sides: str = "nsew",
    openings: Sequence[Opening] = (),
    wall_material: str = "CONCRETE/CONCRETEWALL011",
    inner_material: str | None = None,
    top_material: str | None = None,
    jamb_material: str | None = None,
    frame_material: str = "METAL/IBEAM001",
    floor_material: str | None = None,
    floor_thickness: float = 16.0,
    roof_material: str | None = None,
    roof_thickness: float = 16.0,
    roof_overhang: float = 0.0,
    detail: bool = False,
    label: str = "shell",
) -> list[Brush]:
    """Build a rectangular building enclosure from outer bounds ``[mins, maxs]``.

    Walls are inset inward by ``wall_thickness`` along each side listed in ``sides``.
    A single ``openings`` table carves every doorway/window/cutaway and emits matching
    ``func_detail`` trim frames and optional window panes.
    """
    lo, hi = _validate_box_bounds(mins, maxs, context="add_shell")
    if wall_thickness <= 0.0:
        raise ValueError(f"wall_thickness must be positive, got {wall_thickness}.")
    side_set = set(sides)
    if not side_set or not side_set.issubset(_VALID_SIDES):
        raise ValueError(f"sides must be a non-empty subset of 'nsew', got {sides!r}.")
    for op in openings:
        if op.side not in side_set:
            raise ValueError(f"Opening targets side {op.side!r}, which is not in sides={sides!r}.")

    x0, y0, z0 = lo
    x1, y1, z1 = hi
    t = float(wall_thickness)
    if "e" in side_set and "w" in side_set and x1 - x0 <= 2.0 * t + 1e-4:
        raise ValueError(f"Shell X extent ({x1 - x0}) is too narrow for wall_thickness={t}.")
    if "n" in side_set and "s" in side_set and y1 - y0 <= 2.0 * t + 1e-4:
        raise ValueError(f"Shell Y extent ({y1 - y0}) is too narrow for wall_thickness={t}.")

    all_brushes: list[Brush] = []
    if floor_material is not None:
        if floor_thickness <= 0.0:
            raise ValueError(f"floor_thickness must be positive, got {floor_thickness}.")
        fl = abox((x0, y0, z0 - floor_thickness), (x1, y1, z0), floor_material, label=f"{label}_floor")
        all_brushes.extend(emit_boxes(builder, [fl], detail=detail, label=f"{label}_floor"))

    if roof_material is not None:
        if roof_thickness <= 0.0:
            raise ValueError(f"roof_thickness must be positive, got {roof_thickness}.")
        ov = float(roof_overhang)
        rf = abox(
            (x0 - ov, y0 - ov, z1),
            (x1 + ov, y1 + ov, z1 + roof_thickness),
            frame_material,
            face_materials={"top": roof_material, "bottom": inner_material or wall_material},
            label=f"{label}_roof",
        )
        all_brushes.extend(emit_boxes(builder, [rf], detail=detail, label=f"{label}_roof"))

    y_ew0 = y0 + (t if "s" in side_set else 0.0)
    y_ew1 = y1 - (t if "n" in side_set else 0.0)
    wall_boxes: dict[WallSide, tuple[Vec3, Vec3]] = {
        "s": ((x0, y0, z0), (x1, y0 + t, z1)),
        "n": ((x0, y1 - t, z0), (x1, y1, z1)),
        "w": ((x0, y_ew0, z0), (x0 + t, y_ew1, z1)),
        "e": ((x1 - t, y_ew0, z0), (x1, y_ew1, z1)),
    }
    for sd in ("s", "n", "w", "e"):
        if sd not in side_set:
            continue
        wlo, whi = wall_boxes[sd]
        all_brushes.extend(
            add_wall_cutouts(
                builder,
                wlo,
                whi,
                side=sd,
                openings=openings,
                material=wall_material,
                inner_material=inner_material,
                top_material=top_material,
                jamb_material=jamb_material,
                frame_material=frame_material,
                detail=detail,
                label=f"{label}_{sd}",
            )
        )
    return all_brushes


def add_railing(
    builder: MapBuilder,
    points: Sequence[Vec3],
    *,
    height: float = 36.0,
    mid_rail: bool = True,
    post_spacing: float = 96.0,
    bar_size: float = 4.0,
    material: str = "METAL/ISLAND_GANTRY_METAL003",
    detail: bool = True,
    label: str = "rail",
    _posts: set[Vec3] | None = None,
) -> list[Brush]:
    """Build a horizontal or sloped industrial safety railing along a 3D polyline."""
    if len(points) < 2:
        raise ValueError("add_railing requires at least 2 points.")
    if height <= 4.0 or bar_size <= 0.0 or post_spacing <= 0.0:
        raise ValueError("add_railing requires positive height (>4), bar_size, and post_spacing.")

    brushes: list[Brush] = []
    half = bar_size * 0.5 + 1  # Standoff keeps the posts proud of both rails.
    posts = set() if _posts is None else _posts
    heights = (height, height * 0.5) if mid_rail else (height,)
    for idx in range(len(points) - 1):
        p0 = (float(points[idx][0]), float(points[idx][1]), float(points[idx][2]))
        p1 = (float(points[idx + 1][0]), float(points[idx + 1][1]), float(points[idx + 1][2]))
        seg_len = _length(_vsub(p1, p0))
        if seg_len <= 1e-4:
            continue
        for hh in heights:
            brushes.append(
                make_beam(
                    (p0[0], p0[1], p0[2] + hh),
                    (p1[0], p1[1], p1[2] + hh),
                    width=bar_size,
                    height=bar_size,
                    material=material,
                    label=f"{label}_bar_{idx}",
                )
            )
        n_posts = max(1, round(seg_len / post_spacing))
        for i in range(n_posts + 1):
            if idx > 0 and i == 0:
                continue
            t = i / n_posts
            px = p0[0] + (p1[0] - p0[0]) * t
            py = p0[1] + (p1[1] - p0[1]) * t
            pz = p0[2] + (p1[2] - p0[2]) * t
            key = (round(px, 4), round(py, 4), round(pz, 4))
            if key in posts:
                continue
            posts.add(key)
            brushes.append(
                Brush.box(
                    (px - half, py - half, pz),
                    (px + half, py + half, pz + height),
                    material=material,
                    label=f"{label}_post_{idx}_{i}",
                )
            )
    if brushes:
        if detail:
            add_detail(builder, brushes, label=label)
        else:
            for br in brushes:
                builder.vmf.add_world_brush(br)
    return brushes


def add_stairs(
    builder: MapBuilder,
    mins: Vec3,
    maxs: Vec3,
    *,
    ascend_toward: RampDirection = "+x",
    material: str = "CONCRETE/CONCRETEWALL009",
    tread_material: str | None = None,
    step_height: float = 12.0,
    solid: bool = True,
    include_clip: bool = True,
    clip_lead: bool = True,
    stringer_material: str | None = None,
    rails: str = "",
    rail_material: str = "METAL/ISLAND_GANTRY_METAL003",
    detail: bool = True,
    label: str = "stairs",
) -> dict[str, list[Brush]]:
    """Build structural stairs with an automatic smooth ``TOOLS/TOOLSPLAYERCLIP`` ramp.

    ``[mins, maxs]`` defines the stair footprint from floor ``mins[2]`` to landing ``maxs[2]``.
    ``rails`` may be any combination of ``'l'`` and ``'r'`` (left/right looking uphill).
    Returns ``{"steps": [...], "clips": [...], "rails": [...]}``.
    """
    lo, hi = _validate_box_bounds(mins, maxs, context="add_stairs")
    if ascend_toward not in ("+x", "-x", "+y", "-y"):
        raise ValueError(f"Unsupported ascend_toward {ascend_toward!r}; expected '+x', '-x', '+y', or '-y'.")
    if step_height <= 0.0:
        raise ValueError(f"step_height must be positive, got {step_height}.")
    if not set(rails).issubset({"l", "r"}):
        raise ValueError(f"rails must be a subset of 'lr', got {rails!r}.")

    x0, y0, z0 = lo
    x1, y1, z1 = hi
    total_rise = z1 - z0
    n_steps = max(1, round(total_rise / step_height))
    rise = total_rise / n_steps
    along_x = ascend_toward in ("+x", "-x")
    span = (x1 - x0) if along_x else (y1 - y0)
    run = span / n_steps
    tread = tread_material or material

    step_brushes: list[Brush] = []
    for i in range(n_steps):
        zt = z0 + rise * (i + 1)
        zb = z0 if solid else max(z0, zt - max(4.0, rise * 0.45))
        if ascend_toward == "+x":
            b0, b1 = x0 + run * i, x0 + run * (i + 1)
            br = Brush.box((b0, y0, zb), (b1, y1, zt), material, face_materials={"top": tread}, label=f"{label}_s{i}")
        elif ascend_toward == "-x":
            b0, b1 = x1 - run * (i + 1), x1 - run * i
            br = Brush.box((b0, y0, zb), (b1, y1, zt), material, face_materials={"top": tread}, label=f"{label}_s{i}")
        elif ascend_toward == "+y":
            b0, b1 = y0 + run * i, y0 + run * (i + 1)
            br = Brush.box((x0, b0, zb), (x1, b1, zt), material, face_materials={"top": tread}, label=f"{label}_s{i}")
        else:
            b0, b1 = y1 - run * (i + 1), y1 - run * i
            br = Brush.box((x0, b0, zb), (x1, b1, zt), material, face_materials={"top": tread}, label=f"{label}_s{i}")
        step_brushes.append(br)

    tread_depth = max(4.0, rise * 0.45)
    if not solid and total_rise > tread_depth + 2:
        smat = stringer_material or "METAL/IBEAM001"
        # Meet the underside of each tread at its uphill edge. A beam
        # through every tread leaves near-zero-area slivers after VBSP.
        start, end, left, right = (x0, x1, y0, y1) if along_x else (y0, y1, x0, x1)
        if ascend_toward.startswith("-"):
            start, end = end, start
        dz = z1 - tread_depth
        thickness = min(14, (dz - z0) / 2)
        slope = (end - start) / total_rise
        outline = [
            (start + slope * tread_depth, z0),
            (end, dz),
            (end, dz - thickness),
            (start + slope * (tread_depth + thickness), z0),
        ]
        for center in (left + 6, right - 6):
            step_brushes.append(
                make_prism(
                    outline,
                    center - 3,
                    center + 3,
                    axis="y" if along_x else "x",
                    material=smat,
                    label=f"{label}_stringer",
                )
            )

    if detail:
        add_detail(builder, step_brushes, label=label)
    else:
        for br in step_brushes:
            builder.vmf.add_world_brush(br)

    clip_brushes: list[Brush] = []
    if include_clip:
        lead = run if clip_lead else 0.0
        if ascend_toward == "+x":
            clip_brushes.append(
                builder.add_ramp(
                    (x0 - lead, y0, z0),
                    (x1 - lead, y1, z1),
                    ascend_toward="+x",
                    material=MAT_CLIP,
                    label=f"{label}_clip",
                )
            )
            if lead > 1e-3:
                clip_brushes.append(
                    add_playerclip(builder, (x1 - lead, y0, z1 - 4.0), (x1, y1, z1), label=f"{label}_clip_top")
                )
        elif ascend_toward == "-x":
            clip_brushes.append(
                builder.add_ramp(
                    (x0 + lead, y0, z0),
                    (x1 + lead, y1, z1),
                    ascend_toward="-x",
                    material=MAT_CLIP,
                    label=f"{label}_clip",
                )
            )
            if lead > 1e-3:
                clip_brushes.append(
                    add_playerclip(builder, (x0, y0, z1 - 4.0), (x0 + lead, y1, z1), label=f"{label}_clip_top")
                )
        elif ascend_toward == "+y":
            clip_brushes.append(
                builder.add_ramp(
                    (x0, y0 - lead, z0),
                    (x1, y1 - lead, z1),
                    ascend_toward="+y",
                    material=MAT_CLIP,
                    label=f"{label}_clip",
                )
            )
            if lead > 1e-3:
                clip_brushes.append(
                    add_playerclip(builder, (x0, y1 - lead, z1 - 4.0), (x1, y1, z1), label=f"{label}_clip_top")
                )
        else:
            clip_brushes.append(
                builder.add_ramp(
                    (x0, y0 + lead, z0),
                    (x1, y1 + lead, z1),
                    ascend_toward="-y",
                    material=MAT_CLIP,
                    label=f"{label}_clip",
                )
            )
            if lead > 1e-3:
                clip_brushes.append(
                    add_playerclip(builder, (x0, y0, z1 - 4.0), (x1, y0 + lead, z1), label=f"{label}_clip_top")
                )

    rail_brushes: list[Brush] = []
    inset = 4.0
    for rside in rails:
        if ascend_toward == "+x":
            ry = (y1 - inset) if rside == "l" else (y0 + inset)
            rpts: list[Vec3] = [(x0, ry, z0 + rise), (x1, ry, z1)]
        elif ascend_toward == "-x":
            ry = (y0 + inset) if rside == "l" else (y1 - inset)
            rpts = [(x1, ry, z0 + rise), (x0, ry, z1)]
        elif ascend_toward == "+y":
            rx = (x0 + inset) if rside == "l" else (x1 - inset)
            rpts = [(rx, y0, z0 + rise), (rx, y1, z1)]
        else:
            rx = (x1 - inset) if rside == "l" else (x0 + inset)
            rpts = [(rx, y1, z0 + rise), (rx, y0, z1)]
        rail_brushes.extend(
            add_railing(builder, rpts, material=rail_material, detail=detail, label=f"{label}_rail_{rside}")
        )

    builder.vmf.stair_specs.append(
        {
            "label": label,
            "mins": (float(x0), float(y0), float(z0)),
            "maxs": (float(x1), float(y1), float(z1)),
            "ascend_toward": ascend_toward,
            "clip_lead_hu": float(run) if (include_clip and clip_lead) else 0.0,
        }
    )

    return {"steps": step_brushes, "clips": clip_brushes, "rails": rail_brushes}


def add_deck(
    builder: MapBuilder,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z: float,
    *,
    thickness: float = 8.0,
    skirt: float = 10.0,
    joist_spacing: float | None = None,
    top_material: str = "METAL/FLOORPLATE01",
    edge_material: str = "METAL/IBEAM001",
    under_material: str | None = None,
    rails: str = "",
    rail_height: float = 36.0,
    rail_material: str = "METAL/ISLAND_GANTRY_METAL003",
    world: bool = False,
    label: str = "deck",
) -> list[Brush]:
    """Build an elevated walkable catwalk/mezzanine deck whose top walking surface is at ``z``."""
    x0, y0, x1, y1, z = float(x0), float(y0), float(x1), float(y1), float(z)
    if x1 <= x0 + 1e-4 or y1 <= y0 + 1e-4:
        raise ValueError(f"Deck bounds must have x1 > x0 and y1 > y0, got ({x0},{y0})..({x1},{y1}).")
    if thickness <= 0.0 or skirt < 0.0:
        raise ValueError(f"Deck requires thickness > 0 and skirt >= 0, got thickness={thickness}, skirt={skirt}.")
    if rails and not set(rails).issubset(_VALID_SIDES):
        raise ValueError(f"Deck rails must be a subset of 'nsew', got {rails!r}.")

    under = under_material or edge_material
    slab = Brush.box(
        (x0, y0, z - thickness),
        (x1, y1, z),
        material=edge_material,
        face_materials={"top": top_material, "bottom": under},
        label=f"{label}_slab",
    )
    if world:
        builder.vmf.add_world_brush(slab)
    else:
        add_detail(builder, [slab], label=f"{label}_slab")

    extras: list[Brush] = []
    if skirt > 0.0 and (x1 - x0) > 16.0 and (y1 - y0) > 16.0:
        sk_z0 = z - thickness - skirt
        sk_z1 = z - thickness
        sw = 6.0
        for bx0, by0, bx1, by1 in (
            (x0, y0, x1, y0 + sw),
            (x0, y1 - sw, x1, y1),
            (x0, y0 + sw, x0 + sw, y1 - sw),
            (x1 - sw, y0 + sw, x1, y1 - sw),
        ):
            extras.append(Brush.box((bx0, by0, sk_z0), (bx1, by1, sk_z1), edge_material, label=f"{label}_skirt"))

    if joist_spacing is not None and joist_spacing > 0.0 and (x1 - x0) > 24.0 and (y1 - y0) > 24.0:
        j_z0 = z - thickness - max(8.0, skirt)
        j_z1 = z - thickness
        span_x, span_y = x1 - x0, y1 - y0
        if span_x >= span_y:
            n = int(span_x // joist_spacing)
            for i in range(1, n):
                jx = x0 + span_x * i / n
                extras.append(
                    Brush.box(
                        (jx - 3.0, y0 + 6.0, j_z0),
                        (jx + 3.0, y1 - 6.0, j_z1),
                        edge_material,
                        label=f"{label}_joist",
                    )
                )
        else:
            n = int(span_y // joist_spacing)
            for i in range(1, n):
                jy = y0 + span_y * i / n
                extras.append(
                    Brush.box(
                        (x0 + 6.0, jy - 3.0, j_z0),
                        (x1 - 6.0, jy + 3.0, j_z1),
                        edge_material,
                        label=f"{label}_joist",
                    )
                )

    if extras:
        add_detail(builder, extras, label=f"{label}_frame")

    inset = 4.0
    rail_brushes: list[Brush] = []
    posts: set[Vec3] = set()
    for sd in dict.fromkeys(rails):
        if sd == "s":
            rpts: list[Vec3] = [(x0 + inset, y0 + inset, z), (x1 - inset, y0 + inset, z)]
        elif sd == "n":
            rpts = [(x0 + inset, y1 - inset, z), (x1 - inset, y1 - inset, z)]
        elif sd == "w":
            rpts = [(x0 + inset, y0 + inset, z), (x0 + inset, y1 - inset, z)]
        else:
            rpts = [(x1 - inset, y0 + inset, z), (x1 - inset, y1 - inset, z)]
        rail_brushes.extend(
            add_railing(
                builder,
                rpts,
                height=rail_height,
                material=rail_material,
                detail=True,
                label=f"{label}_rail_{sd}",
                _posts=posts,
            )
        )

    return [slab] + extras + rail_brushes


def add_gable_roof(
    builder: MapBuilder,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z: float,
    rise: float,
    *,
    ridge_axis: Literal["x", "y"] = "x",
    roof_material: str = "METAL/IMETAL005",
    wall_material: str = "CONCRETE/CONCRETEWALL011",
    trim_material: str = "METAL/IBEAM001",
    overhang: float = 16.0,
    thickness: float = 12.0,
    gable_ends: bool = True,
    end_thickness: float = 16.0,
    detail: bool = True,
    label: str = "gable",
) -> list[Brush]:
    """Build a pitched overhanging gable roof with optional triangular gable end walls."""
    if x1 <= x0 + 1e-4 or y1 <= y0 + 1e-4 or rise <= 1e-4 or thickness <= 1e-4:
        raise ValueError("add_gable_roof requires positive footprint, rise, and thickness.")
    if ridge_axis not in ("x", "y"):
        raise ValueError(f"ridge_axis must be 'x' or 'y', got {ridge_axis!r}.")

    brushes: list[Brush] = []
    if ridge_axis == "x":
        c = (y0 + y1) * 0.5
        hw = (y1 - y0) * 0.5
        slope = rise / hw
        a0, a1 = x0 - overhang, x1 + overhang
        for sgn in (-1.0, 1.0):
            e = c + sgn * (hw + overhang)
            poly = [
                (c, z + rise),
                (e, z - overhang * slope),
                (e, z - overhang * slope + thickness),
                (c, z + rise + thickness),
            ]
            brushes.append(
                make_prism(
                    poly,
                    a0,
                    a1,
                    axis="x",
                    material=roof_material,
                    cap0_material=trim_material,
                    cap1_material=trim_material,
                    label=f"{label}_slope",
                )
            )
        if gable_ends:
            tri = [(y0, z), (y1, z), (c, z + rise)]
            for gx in (x0, x1 - end_thickness):
                brushes.append(
                    make_prism(tri, gx, gx + end_thickness, axis="x", material=wall_material, label=f"{label}_end")
                )
    else:
        c = (x0 + x1) * 0.5
        hw = (x1 - x0) * 0.5
        slope = rise / hw
        a0, a1 = y0 - overhang, y1 + overhang
        for sgn in (-1.0, 1.0):
            e = c + sgn * (hw + overhang)
            poly = [
                (c, z + rise),
                (e, z - overhang * slope),
                (e, z - overhang * slope + thickness),
                (c, z + rise + thickness),
            ]
            brushes.append(
                make_prism(
                    poly,
                    a0,
                    a1,
                    axis="y",
                    material=roof_material,
                    cap0_material=trim_material,
                    cap1_material=trim_material,
                    label=f"{label}_slope",
                )
            )
        if gable_ends:
            tri = [(x0, z), (x1, z), (c, z + rise)]
            for gy in (y0, y1 - end_thickness):
                brushes.append(
                    make_prism(tri, gy, gy + end_thickness, axis="y", material=wall_material, label=f"{label}_end")
                )

    if detail:
        add_detail(builder, brushes, label=label)
    else:
        for br in brushes:
            builder.vmf.add_world_brush(br)
    return brushes


# ---------------------------------------------------------------------------
# Ground & contact placement
# ---------------------------------------------------------------------------


def _brush_top_z_at(brush: Brush, x: float, y: float) -> float | None:
    """Return exact top Z of a convex solid brush at ``(x, y)``, or ``None`` if outside."""
    z_lo = -math.inf
    z_hi = math.inf
    eps = 1e-3
    for side in brush.sides:
        n = plane_outward_normal(side.p1, side.p2, side.p3)
        nlen = _length(n)
        if nlen < 1e-6:
            return None
        nx, ny, nz = n[0] / nlen, n[1] / nlen, n[2] / nlen
        d = side.p1[0] * nx + side.p1[1] * ny + side.p1[2] * nz
        rhs = d - (nx * x + ny * y)
        if abs(nz) < 1e-6:
            if rhs < -eps:
                return None
        elif nz > 0.0:
            z_hi = min(z_hi, rhs / nz)
        else:
            z_lo = max(z_lo, rhs / nz)
        if z_lo > z_hi + eps:
            return None
    if not math.isfinite(z_hi):
        return None
    return z_hi


def _is_solid_visual_brush(brush: Brush) -> bool:
    return any(not s.material.upper().startswith("TOOLS/") for s in brush.sides)


def _has_displacement(brush: Brush) -> bool:
    return any(s.dispinfo is not None for s in brush.sides)


def _cached_displacements(builder: MapBuilder) -> list[Any]:
    """Return cached DisplacementSurface objects for `builder.vmf.world_brushes`."""
    from tf2_forge.audit.geo_math import extract_brush_planes_and_faces, extract_displacement_surface

    key = (id(builder.vmf), len(builder.vmf.world_brushes))
    cached = getattr(builder, "_kit_disp_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    disps: list[Any] = []
    for idx, br in enumerate(builder.vmf.world_brushes):
        if not _has_displacement(br):
            continue
        _is_box, _planes, faces, _verts, _bmin, _bmax = extract_brush_planes_and_faces(br)
        disp_sides = [s for s in br.sides if s.dispinfo is not None]
        disp_faces = [f for f in faces if f.is_disp]
        for side, face in zip(disp_sides, disp_faces):
            assert side.dispinfo is not None
            surf = extract_displacement_surface(f"w{idx}", br.label or f"w{idx}", face, side.dispinfo)
            if surf is not None:
                disps.append(surf)
    setattr(builder, "_kit_disp_cache", (key, disps))
    return disps


def floor_height_at(
    builder: MapBuilder,
    x: float,
    y: float,
    *,
    below_z: float = 1e9,
    include_detail: bool = True,
) -> float | None:
    """Find the highest solid brush or displacement surface at ``(x, y)`` strictly below ``below_z``.

    Works accurately on axis-aligned boxes, sloped wedges/ramps, extruded prisms, and
    sculpted displacement terrain (ignoring a displaced brush's flat base face).
    Ignores ``TOOLS/*`` brushes (clips, triggers, skybox).
    """
    from tf2_forge.audit.geo_math import disp_height_at

    fx, fy = float(x), float(y)
    candidates: list[Brush] = list(builder.vmf.world_brushes)
    if include_detail:
        for ent in builder.vmf.entities:
            if ent.classname == "func_detail":
                candidates.extend(ent.brushes)

    best: float | None = None
    for br in candidates:
        if not _is_solid_visual_brush(br) or _has_displacement(br):
            continue
        top_z = _brush_top_z_at(br, fx, fy)
        if top_z is None or top_z >= below_z - 1e-3:
            continue
        if best is None or top_z > best:
            best = top_z

    for disp in _cached_displacements(builder):
        dz = disp_height_at(disp, fx, fy)
        if dz is None or dz >= below_z - 1e-3:
            continue
        if best is None or dz > best:
            best = dz
    return best


def place_on_ground(
    builder: MapBuilder,
    x: float,
    y: float,
    *,
    below_z: float = 1e9,
    z_offset: float = 0.0,
    include_detail: bool = True,
    fallback_z: float | None = None,
) -> Vec3:
    """Return ``(x, y, floor_z + z_offset)`` seated on the highest solid brush below ``below_z``."""
    floor_z = floor_height_at(builder, x, y, below_z=below_z, include_detail=include_detail)
    if floor_z is None:
        if fallback_z is None:
            raise ValueError(f"No solid ground found at ({x}, {y}) below z={below_z}.")
        floor_z = float(fallback_z)
    return (float(x), float(y), floor_z + float(z_offset))


def place_prop_on_ground(
    builder: MapBuilder,
    model: str,
    x: float,
    y: float,
    *,
    angles: Vec3 = (0.0, 0.0, 0.0),
    below_z: float = 1e9,
    z_offset: float = 0.0,
    solid: int = 6,
    skin: int = 0,
    include_detail: bool = True,
) -> Entity:
    """Place a ``prop_static`` cleanly seated on the solid floor detected at ``(x, y)``."""
    origin = place_on_ground(builder, x, y, below_z=below_z, z_offset=z_offset, include_detail=include_detail)
    return builder.add_prop(model, origin, angles=angles, solid=solid, skin=skin)


def place_pickup_on_ground(
    builder: MapBuilder,
    kind: PickupKind,
    x: float,
    y: float,
    *,
    below_z: float = 1e9,
    include_detail: bool = True,
) -> Entity:
    """Place a TF2 health/ammo pickup cleanly on the solid floor detected at ``(x, y)``."""
    origin = place_on_ground(builder, x, y, below_z=below_z, include_detail=include_detail)
    return builder.add_pickup(kind, origin)


# ---------------------------------------------------------------------------
# Readable payload track planner
# ---------------------------------------------------------------------------


class TrackPlan:
    """Fluent pure-stdlib Payload track planner that feeds ``MapBuilder.add_payload_system``.

    Uses sharp cardinal corners so ``MapBuilder.add_payload_system`` applies its built-in
    90-degree steel rail arcs (``track_arc_90degree_128.mdl``) and Bezier fillets cleanly.
    """

    def __init__(self, start: Vec3, heading: float = 0.0) -> None:
        self._points: list[Vec3] = [(float(start[0]), float(start[1]), float(start[2]))]
        self._heading: float = float(heading)
        self._marks: list[tuple[int, str]] = []

    @property
    def current(self) -> Vec3:
        return self._points[-1]

    @property
    def heading(self) -> float:
        return self._heading

    def straight(self, length: float, *, dz: float = 0.0) -> TrackPlan:
        """Advance ``length`` HU horizontally along the current heading with elevation change ``dz``."""
        if length <= 0.0:
            raise ValueError(f"TrackPlan.straight length must be positive, got {length}.")
        rad = math.radians(self._heading)
        x, y, z = self._points[-1]
        nx = round(x + math.cos(rad) * length, 2)
        ny = round(y + math.sin(rad) * length, 2)
        nz = round(z + dz, 2)
        self._points.append((nx, ny, nz))
        return self

    def turn(self, delta_deg: float) -> TrackPlan:
        """Rotate heading by ``delta_deg`` degrees (positive = left/CCW, negative = right/CW)."""
        self._heading = (self._heading + float(delta_deg)) % 360.0
        return self

    def turn_left(self, deg: float = 90.0) -> TrackPlan:
        return self.turn(abs(deg))

    def turn_right(self, deg: float = 90.0) -> TrackPlan:
        return self.turn(-abs(deg))

    def arc(
        self,
        radius: float,
        degrees: float,
        *,
        dz: float = 0.0,
        max_chord: float = 64.0,
    ) -> TrackPlan:
        """Sweep a circular arc of ``radius`` HU through ``degrees`` (+CCW/left, -CW/right).

        Emits chords <= ``max_chord`` HU with joint angles < 23 deg so ``add_payload_system``
        lays smooth organic rail bends without sharp-corner fillet distortion or Z overshoot.
        """
        r = float(radius)
        deg = float(degrees)
        if r < 96.0:
            raise ValueError(f"TrackPlan.arc radius must be >= 96 HU, got {radius}.")
        if abs(deg) < 1e-3:
            raise ValueError("TrackPlan.arc degrees must be non-zero.")
        if max_chord <= 0.0:
            raise ValueError(f"TrackPlan.arc max_chord must be positive, got {max_chord}.")

        arc_len = abs(math.radians(deg)) * r
        n_by_chord = math.ceil(arc_len / min(max_chord, 64.0))
        n_by_angle = math.ceil(abs(deg) / 20.0)  # < 23° per joint avoids sharp-corner filleting
        steps = max(2, n_by_chord, n_by_angle)

        sign = 1.0 if deg > 0.0 else -1.0
        h0 = math.radians(self._heading)
        # Center of turning circle lies perpendicular to initial heading
        x0, y0, z0 = self._points[-1]
        cx = x0 - sign * math.sin(h0) * r
        cy = y0 + sign * math.cos(h0) * r
        start_ang = math.atan2(y0 - cy, x0 - cx)
        total_rad = math.radians(deg)

        for i in range(1, steps + 1):
            frac = i / steps
            ang = start_ang + total_rad * frac
            nx = round(cx + math.cos(ang) * r, 2)
            ny = round(cy + math.sin(ang) * r, 2)
            nz = round(z0 + dz * frac, 2)
            self._points.append((nx, ny, nz))

        self._heading = (self._heading + deg) % 360.0
        return self

    def point(self, pt: Vec3) -> TrackPlan:
        """Append an explicit waypoint and update heading from the segment direction."""
        nxt = (float(pt[0]), float(pt[1]), float(pt[2]))
        cur = self._points[-1]
        dx, dy = nxt[0] - cur[0], nxt[1] - cur[1]
        if math.hypot(dx, dy) < 1e-4 and abs(nxt[2] - cur[2]) < 1e-4:
            raise ValueError(f"TrackPlan.point duplicates current waypoint {cur!r}.")
        if math.hypot(dx, dy) >= 1e-4:
            self._heading = math.degrees(math.atan2(dy, dx)) % 360.0
        self._points.append(nxt)
        return self

    def mark(self, name: str) -> TrackPlan:
        """Mark the current waypoint as a Payload checkpoint."""
        label = name.strip()
        if not label:
            raise ValueError("Checkpoint mark name must be non-empty.")
        idx = len(self._points) - 1
        if idx == 0:
            raise ValueError("Cannot place a checkpoint at waypoint 0 (cart start).")
        if self._marks and self._marks[-1][0] == idx:
            raise ValueError(f"Waypoint {idx} already has checkpoint {self._marks[-1][1]!r}.")
        self._marks.append((idx, label))
        return self

    def total_length(self) -> float:
        return sum(math.dist(a, b) for a, b in zip(self._points[:-1], self._points[1:]))

    def to_payload_args(self) -> tuple[list[Vec3], list[tuple[int, str]]]:
        """Return ``(path_points, checkpoints)`` ready for ``MapBuilder.add_payload_system``."""
        if len(self._points) < 2:
            raise ValueError("TrackPlan must have at least 2 waypoints.")
        if not self._marks:
            raise ValueError("TrackPlan must have at least 1 marked checkpoint.")
        return list(self._points), list(self._marks)


# ---------------------------------------------------------------------------
# Gameplay helpers: multi-exit spawns, moving gates, Payload stage handoff
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SpawnExit:
    """Single doorway or setup gate in a multi-exit TF2 spawn room.

    ``a0..a1`` is the world coordinate span along the wall (X for ``'n'``/``'s'``, Y for ``'e'``/``'w'``).
    """

    side: WallSide
    a0: float
    a1: float
    z0: float | None = None
    z1: float | None = None
    kind: ExitKind = "door"
    gate_style: Literal["auto", "solid", "grate"] = "auto"
    door_material: str = "METAL/METALDOOR001"
    door_speed: float | None = None
    movedir: str = "-90 0 0"
    trigger_reach: float = 96.0
    one_way: bool = False
    frame: bool = True
    label: str = ""

    def __post_init__(self) -> None:
        _validate_side(self.side, context="SpawnExit.side")
        if self.a1 <= self.a0 + 1e-4:
            raise ValueError(f"SpawnExit span must have a1 > a0, got ({self.a0}, {self.a1}).")
        if self.kind not in ("door", "setup_gate", "open"):
            raise ValueError(f"Unsupported SpawnExit.kind {self.kind!r}; expected 'door', 'setup_gate', or 'open'.")
        if self.gate_style not in ("auto", "solid", "grate"):
            raise ValueError(f"Unsupported SpawnExit.gate_style {self.gate_style!r}; expected 'auto', 'solid', or 'grate'.")
        if self.z0 is not None and self.z1 is not None and self.z1 <= self.z0 + 1e-4:
            raise ValueError(f"SpawnExit height must have z1 > z0, got ({self.z0}, {self.z1}).")
        if self.trigger_reach <= 0.0:
            raise ValueError(f"SpawnExit.trigger_reach must be positive, got {self.trigger_reach}.")

    @classmethod
    def centered(
        cls,
        side: WallSide,
        center: float,
        width: float,
        **kwargs: Any,
    ) -> SpawnExit:
        """Create a :class:`SpawnExit` specified by span center and width."""
        if width <= 0.0:
            raise ValueError(f"SpawnExit width must be positive, got {width}.")
        half = width * 0.5
        return cls(side=side, a0=center - half, a1=center + half, **kwargs)


@dataclass(frozen=True, slots=True)
class ResupplySpec:
    """Explicit placement for a resupply locker against an interior spawn wall."""

    side: WallSide
    pos: float
    z: float | None = None

    def __post_init__(self) -> None:
        _validate_side(self.side, context="ResupplySpec.side")


@dataclass(frozen=True, slots=True)
class SpawnRoom:
    """Handle to a multi-exit TF2 spawn room built by :func:`add_multi_exit_spawn`."""

    name: str
    team: TeamName
    mins: Vec3
    maxs: Vec3
    respawnroom: str
    spawns: str
    filter_name: str
    teleport_dest: str
    visualizers: tuple[str, ...]
    doors: tuple[str, ...]
    door_triggers: tuple[str, ...]
    setup_gates: tuple[str, ...]
    resupply: str
    resupply_models: tuple[str, ...]
    nobuild: str
    spawn_origins: tuple[Vec3, ...]
    lock_during_setup: bool = False


def _exit_wall_box(
    side: WallSide,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    t: float,
    a0: float,
    a1: float,
    z0: float,
    z1: float,
    in_pad: float,
    out_pad: float,
) -> tuple[Vec3, Vec3]:
    """Compute a box across a spawn wall spanning ``in_pad`` inside and ``out_pad`` outside."""
    if side == "e":
        return ((x1 - in_pad, a0, z0), (x1 + t + out_pad, a1, z1))
    if side == "w":
        return ((x0 - t - out_pad, a0, z0), (x0 + in_pad, a1, z1))
    if side == "n":
        return ((a0, y1 - in_pad, z0), (a1, y1 + t + out_pad, z1))
    return ((a0, y0 - t - out_pad, z0), (a1, y0 + in_pad, z1))


def _locker_rect(
    spec: ResupplySpec,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z0: float,
) -> tuple[Vec3, float, tuple[Vec3, Vec3], tuple[float, float, float, float]]:
    """Return ``(model_origin, yaw, regen_box, keepout_xy)`` for a resupply locker."""
    lz = float(spec.z) if spec.z is not None else z0
    yaw = _SIDE_TO_INWARD_YAW[spec.side]
    if spec.side == "n":
        org = (spec.pos, y1 - 20.0, lz)
        rbox = ((spec.pos - 48.0, y1 - 76.0, lz), (spec.pos + 48.0, y1, lz + 112.0))
        keep = (spec.pos - 60.0, y1 - 88.0, spec.pos + 60.0, y1)
    elif spec.side == "s":
        org = (spec.pos, y0 + 20.0, lz)
        rbox = ((spec.pos - 48.0, y0, lz), (spec.pos + 48.0, y0 + 76.0, lz + 112.0))
        keep = (spec.pos - 60.0, y0, spec.pos + 60.0, y0 + 88.0)
    elif spec.side == "e":
        org = (x1 - 20.0, spec.pos, lz)
        rbox = ((x1 - 76.0, spec.pos - 48.0, lz), (x1, spec.pos + 48.0, lz + 112.0))
        keep = (x1 - 88.0, spec.pos - 60.0, x1, spec.pos + 60.0)
    else:
        org = (x0 + 20.0, spec.pos, lz)
        rbox = ((x0, spec.pos - 48.0, lz), (x0 + 76.0, spec.pos + 48.0, lz + 112.0))
        keep = (x0, spec.pos - 60.0, x0 + 88.0, spec.pos + 60.0)
    return org, yaw, rbox, keep


def _auto_place_resupply(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    exits: Sequence[SpawnExit],
) -> ResupplySpec | None:
    """Pick a clear interior wall segment for a resupply locker, preferring walls without exits."""
    by_side: dict[WallSide, list[SpawnExit]] = {"n": [], "s": [], "e": [], "w": []}
    for ex in exits:
        by_side[ex.side].append(ex)

    # Prefer walls with zero exits, longest first
    side_spans: list[tuple[int, float, WallSide, float, float]] = []
    for sd in ("n", "s", "w", "e"):
        s0, s1 = (x0, x1) if sd in ("n", "s") else (y0, y1)
        side_spans.append((len(by_side[sd]), -(s1 - s0), sd, s0, s1))
    side_spans.sort()

    for _, _, sd, s0, s1 in side_spans:
        margin = 56.0
        intervals: list[tuple[float, float]] = [(s0 + margin, s1 - margin)]
        for ex in by_side[sd]:
            nxt: list[tuple[float, float]] = []
            lo_b, hi_b = ex.a0 - 56.0, ex.a1 + 56.0
            for ia, ib in intervals:
                if hi_b <= ia or lo_b >= ib:
                    nxt.append((ia, ib))
                else:
                    if lo_b > ia:
                        nxt.append((ia, lo_b))
                    if hi_b < ib:
                        nxt.append((hi_b, ib))
            intervals = nxt
        best = max(intervals, key=lambda iv: iv[1] - iv[0], default=(0.0, -1.0))
        if best[1] - best[0] >= 16.0:
            return ResupplySpec(side=sd, pos=(best[0] + best[1]) * 0.5)
    return None


def _compute_unclamped_spawn_slots(
    mins: Vec3,
    maxs: Vec3,
    *,
    spawn_count: int,
    min_spacing: float,
    wall_margin: float,
    keepouts: Sequence[tuple[float, float, float, float]],
) -> list[Vec3]:
    """Generate ``spawn_count`` non-overlapping spawn origins across the full interior floor.

    Unlike ``MapBuilder.add_spawn_room``, slots are NEVER clamped to an exit doorway width.
    Raises :class:`ValueError` if the room cannot fit ``spawn_count`` spaced slots safely.
    """
    x0, y0, z0 = mins
    x1, y1, _ = maxs
    ux0, ux1 = x0 + wall_margin, x1 - wall_margin
    uy0, uy1 = y0 + wall_margin, y1 - wall_margin
    if ux1 < ux0 - 1e-4 or uy1 < uy0 - 1e-4:
        raise ValueError(
            f"Spawn room interior ({x1 - x0:.0f}x{y1 - y0:.0f}) is too small for wall_margin={wall_margin}."
        )

    def _clear(px: float, py: float) -> bool:
        return all(not (kx0 <= px <= kx1 and ky0 <= py <= ky1) for kx0, ky0, kx1, ky1 in keepouts)

    max_nx = max(1, math.floor((ux1 - ux0) / min_spacing) + 1)
    max_ny = max(1, math.floor((uy1 - uy0) / min_spacing) + 1)

    # Search grid densities from sparsest to densest that preserve >= min_spacing,
    # selecting the layout with the largest actual spacing that yields >= spawn_count clear slots.
    best_candidates: list[Vec3] = []
    best_spacing = -1.0
    for nx in range(1, max_nx + 1):
        xs = [(ux0 + ux1) * 0.5] if nx == 1 else [ux0 + (ux1 - ux0) * i / (nx - 1) for i in range(nx)]
        dx = math.inf if nx == 1 else (ux1 - ux0) / (nx - 1)
        if dx < min_spacing - 1e-4:
            continue
        for ny in range(1, max_ny + 1):
            if nx * ny < spawn_count:
                continue
            ys = [(uy0 + uy1) * 0.5] if ny == 1 else [uy0 + (uy1 - uy0) * j / (ny - 1) for j in range(ny)]
            dy = math.inf if ny == 1 else (uy1 - uy0) / (ny - 1)
            if dy < min_spacing - 1e-4:
                continue
            pts = [(round(px, 1), round(py, 1), z0 + 16.0) for py in ys for px in xs if _clear(px, py)]
            if len(pts) < spawn_count:
                continue
            eff_spacing = min(dx, dy)
            if eff_spacing > best_spacing + 1e-4 or (
                abs(eff_spacing - best_spacing) <= 1e-4 and len(pts) < len(best_candidates)
            ):
                best_spacing = eff_spacing
                best_candidates = pts

    if len(best_candidates) < spawn_count:
        raise ValueError(
            f"Spawn room interior ({x1 - x0:.0f}x{y1 - y0:.0f}) cannot fit {spawn_count} spawns "
            f"with min_spawn_spacing={min_spacing} and wall_margin={wall_margin}."
        )

    # Evenly pick spawn_count slots centered inside the candidate grid
    if len(best_candidates) == spawn_count:
        return best_candidates
    cx, cy = (ux0 + ux1) * 0.5, (uy0 + uy1) * 0.5
    ranked = sorted(best_candidates, key=lambda p: (math.hypot(p[0] - cx, p[1] - cy), p[1], p[0]))
    return ranked[:spawn_count]


def add_multi_exit_spawn(
    builder: MapBuilder,
    team: TeamName,
    mins: Vec3,
    maxs: Vec3,
    *,
    exits: Sequence[SpawnExit],
    name: str,
    spawn_count: int = 12,
    spawn_yaw: float | None = None,
    min_spawn_spacing: float = 64.0,
    wall_margin: float = 48.0,
    wall_thickness: float = 32.0,
    wall_material: str | None = None,
    inner_material: str | None = None,
    floor_material: str | None = None,
    ceiling_material: str | None = None,
    frame_material: str | None = None,
    windows: Sequence[Opening] = (),
    lockers: Sequence[ResupplySpec] | None = None,
    auto_resupply: bool = True,
    include_nobuild: bool = True,
    include_floor: bool = True,
    build_shell: bool = True,
    start_disabled: bool = False,
    lock_during_setup: bool = False,
    light_color: str | None = None,
) -> SpawnRoom:
    """Build a safe, multi-exit TF2 spawn room with unclamped spaced spawn slots.

    ``[mins, maxs]`` defines the walkable interior volume of the room. Walls are constructed
    outside ``[mins, maxs]`` by ``wall_thickness`` using the exact ``exits`` + ``windows`` table.

    Includes:
    - Unclamped evenly spaced ``info_player_teamspawn`` slots (verified non-overlapping)
    - ``func_respawnroom`` + per-exit ``func_respawnroomvisualizer``
    - Per-exit team-filtered sliding ``func_door`` + ``trigger_multiple`` (or setup gate)
    - Team-filtered ``func_regenerate`` + ``prop_dynamic`` resupply locker(s)
    - Exterior ``func_nobuild`` across every exit threshold
    - ``info_teleport_destination`` inside the room for safe eviction handoffs
    """
    if team not in TEAM_NUM:
        raise ValueError(f"Unknown team {team!r}; expected 'red' or 'blu'.")
    if not name or not name.strip():
        raise ValueError("Spawn room name must be a non-empty string.")
    lo, hi = _validate_box_bounds(mins, maxs, context=f"spawn_room({name})")
    if not exits:
        raise ValueError(f"Spawn room {name!r} requires at least one SpawnExit.")
    if spawn_count < 1:
        raise ValueError(f"spawn_count must be >= 1, got {spawn_count}.")
    if min_spawn_spacing < 48.0:
        raise ValueError(f"min_spawn_spacing must be >= 48 HU (player width), got {min_spawn_spacing}.")
    if wall_margin < 32.0:
        raise ValueError(f"wall_margin must be >= 32 HU to keep player hull clear of walls, got {wall_margin}.")
    if wall_thickness <= 0.0:
        raise ValueError(f"wall_thickness must be positive, got {wall_thickness}.")

    x0, y0, z0 = lo
    x1, y1, z1 = hi
    t = float(wall_thickness)
    team_num = TEAM_NUM[team]
    dis_str = "1" if start_disabled else "0"
    trig_dis_str = "1" if (start_disabled or lock_during_setup) else "0"

    # Team-aware defaults when caller leaves materials / light_color unset (`None`)
    if team == "blu":
        wall_mat = wall_material or "METAL/WALL011B"
        inner_mat = inner_material or "CONCRETE/CONCRETEWALL011"
        floor_mat = floor_material or "CONCRETE/CONCRETEFLOOR002"
        ceil_mat = ceiling_material or "METAL/IMETAL005"
        frame_mat = frame_material or "METAL/IBEAM001"
        lamp_color = light_color or "222 236 255 340"
    else:
        wall_mat = wall_material or "WOOD/WOOD_WALL002"
        inner_mat = inner_material or "WOOD/WOOD_FLOOR002"
        floor_mat = floor_material or "WOOD/WOOD_FLOOR001"
        ceil_mat = ceiling_material or "WOOD/WOOD_BEAM03"
        frame_mat = frame_material or "WOOD/WOOD_BEAM03"
        lamp_color = light_color or "255 218 168 340"

    # Validate exits against room interior span and check for overlaps on each side
    resolved_exits: list[tuple[SpawnExit, float, float]] = []
    by_side_spans: dict[WallSide, list[tuple[float, float]]] = {"n": [], "s": [], "e": [], "w": []}
    for idx, ex in enumerate(exits):
        span_lo, span_hi = (x0, x1) if ex.side in ("n", "s") else (y0, y1)
        if ex.a0 < span_lo - 1e-4 or ex.a1 > span_hi + 1e-4:
            raise ValueError(
                f"Spawn {name!r} exit[{idx}] span ({ex.a0}, {ex.a1}) lies outside {ex.side!r} wall ({span_lo}, {span_hi})."
            )
        if ex.a1 - ex.a0 < 64.0 - 1e-4:
            raise ValueError(f"Spawn {name!r} exit[{idx}] width ({ex.a1 - ex.a0}) must be >= 64 HU.")
        ez0 = float(ex.z0) if ex.z0 is not None else z0
        ez1 = float(ex.z1) if ex.z1 is not None else min(z1, ez0 + 144.0)
        if ez0 < z0 - 1e-4 or ez1 > z1 + 1e-4 or ez1 - ez0 < 96.0 - 1e-4:
            raise ValueError(
                f"Spawn {name!r} exit[{idx}] Z range ({ez0}, {ez1}) must fit inside ({z0}, {z1}) with height >= 96 HU."
            )
        for prev_a0, prev_a1 in by_side_spans[ex.side]:
            if ex.a0 < prev_a1 - 1e-4 and ex.a1 > prev_a0 + 1e-4:
                raise ValueError(f"Spawn {name!r} has overlapping exits on wall {ex.side!r}.")
        by_side_spans[ex.side].append((ex.a0, ex.a1))
        resolved_exits.append((ex, ez0, ez1))

    # Build enclosing shell from unified openings table (exits + windows)
    if build_shell:
        shell_openings: list[Opening] = []
        for idx, (ex, ez0, ez1) in enumerate(resolved_exits):
            shell_openings.append(
                Opening(
                    side=ex.side,
                    a0=ex.a0,
                    a1=ex.a1,
                    z0=ez0,
                    z1=ez1,
                    frame=ex.frame,
                    sill=False,
                    frame_material=frame_mat,
                    label=ex.label or f"{name}_exit_{idx}",
                )
            )
        shell_openings.extend(windows)
        add_shell(
            builder,
            (x0 - t, y0 - t, z0),
            (x1 + t, y1 + t, z1),
            wall_thickness=t,
            openings=shell_openings,
            wall_material=wall_mat,
            inner_material=inner_mat,
            frame_material=frame_mat,
            floor_material=floor_mat if include_floor else None,
            floor_thickness=t,
            roof_material=ceil_mat,
            roof_thickness=t,
            label=name,
        )

    # Team filter (shared by all exit triggers and any future eviction teleport)
    filter_name = f"{name}_filter"
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    builder.vmf.add_entity(
        Entity(
            classname="filter_activator_tfteam",
            properties={
                "targetname": filter_name,
                "origin": _fmt_vec3((cx, cy, z0 + 64.0)),
                "TeamNum": team_num,
                "Negated": "0",
            },
        )
    )

    # Core respawnroom volume
    builder.vmf.add_entity(
        Entity(
            classname="func_respawnroom",
            properties={
                "targetname": name,
                "TeamNum": team_num,
                "StartDisabled": dis_str,
            },
            brushes=[Brush.box(lo, hi, material=MAT_TRIGGER, label=f"{name}_room")],
        )
    )

    # Per-exit visualizer, door/setup_gate, and nobuild
    viz_names: list[str] = []
    door_names: list[str] = []
    trig_names: list[str] = []
    gate_names: list[str] = []
    nobuild_brushes: list[Brush] = []

    for idx, (ex, ez0, ez1) in enumerate(resolved_exits):
        suffix = ex.label or f"exit_{idx + 1}"
        viz_name = f"{name}_{suffix}_viz"
        viz_names.append(viz_name)
        v_lo, v_hi = _exit_wall_box(ex.side, x0, y0, x1, y1, t, ex.a0, ex.a1, ez0, ez1, in_pad=0.0, out_pad=0.0)
        v_center = ((v_lo[0] + v_hi[0]) * 0.5, (v_lo[1] + v_hi[1]) * 0.5, (v_lo[2] + v_hi[2]) * 0.5)
        out_face = _SIDE_TO_OUTWARD_FACE[ex.side]
        builder.vmf.add_entity(
            Entity(
                classname="func_respawnroomvisualizer",
                properties={
                    "targetname": viz_name,
                    "origin": _fmt_vec3(v_center),
                    "respawnroomname": name,
                    "Solidity": "1",
                    "solid_to_enemies": "1",
                    "vrad_brush_cast_shadows": "0",
                    "StartDisabled": dis_str,
                    "spawnflags": "2",
                },
                brushes=[
                    Brush.box(
                        v_lo,
                        v_hi,
                        material=MAT_NODRAW,
                        face_materials={out_face: MAT_NO_ENTRY},
                        label=viz_name,
                    )
                ],
            )
        )

        if ex.kind in ("door", "setup_gate"):
            d_name = f"{name}_{suffix}_door" if ex.kind == "door" else f"{name}_{suffix}_gate"
            # Thin centered door leaf inside the wall thickness
            half_t = t * 0.5
            d_lo, d_hi = _exit_wall_box(
                ex.side,
                x0,
                y0,
                x1,
                y1,
                t,
                ex.a0,
                ex.a1,
                ez0,
                ez1,
                in_pad=-(half_t - 4.0),
                out_pad=-(half_t - 4.0),
            )
            default_spd = 140.0 if ex.kind == "setup_gate" else 500.0
            spd = ex.door_speed if ex.door_speed is not None else default_spd
            opening_w = ex.a1 - ex.a0
            opening_h = ez1 - ez0
            # Shipped door_grate002_top/bottom models are ~122.6 HU wide x ~80.5 HU tall each (~128x160 opening).
            grate_compatible = (116.0 <= opening_w <= 132.0) and (152.0 <= opening_h <= 168.0)
            if ex.gate_style == "grate":
                if ex.kind != "setup_gate":
                    raise ValueError(
                        f"SpawnExit {ex.label!r} uses gate_style='grate' with kind={ex.kind!r}; "
                        "split grates are only supported for kind='setup_gate'."
                    )
                if not grate_compatible:
                    raise ValueError(
                        f"SpawnExit {ex.label!r} requested gate_style='grate' on a "
                        f"{opening_w:.0f}x{opening_h:.0f} HU opening, but door_grate002 fits ~128x160 HU "
                        "(width 116..132, height 152..168). Resize the exit or use gate_style='solid'/'auto'."
                    )
            use_grate = (ex.kind == "setup_gate") and (
                ex.gate_style == "grate" or (ex.gate_style == "auto" and grate_compatible)
            )
            if use_grate:
                # Valve split setup gate: top grate slides up (-90 0 0), bottom grate slides down (90 0 0)
                mid_z = (ez0 + ez1) * 0.5
                top_lo = (d_lo[0], d_lo[1], mid_z)
                top_hi = (d_hi[0], d_hi[1], ez1)
                bot_lo = (d_lo[0], d_lo[1], ez0)
                bot_hi = (d_hi[0], d_hi[1], mid_z)
                bot_name = f"{d_name}_bottom"
                d_cx = (d_lo[0] + d_hi[0]) * 0.5
                d_cy = (d_lo[1] + d_hi[1]) * 0.5
                prop_yaw = 0.0 if ex.side in ("e", "w") else 90.0

                top_door = Entity(
                    classname="func_door",
                    properties={
                        "targetname": d_name,
                        "movedir": "-90 0 0",
                        "speed": _fmt_num(spd),
                        "wait": "-1",
                        "lip": "8",
                        "dmg": "0",
                        "forceclosed": "0",
                        "rendermode": "10",
                        "disableshadows": "1",
                        "spawnflags": "32",
                    },
                    brushes=[Brush.box(top_lo, top_hi, material=MAT_NODRAW, label=f"{d_name}_top")],
                )
                top_door.add_connection("OnOpen", bot_name, "Open")
                top_door.add_connection("OnClose", bot_name, "Close")
                builder.vmf.add_entity(top_door)
                builder.vmf.add_entity(
                    Entity(
                        classname="func_door",
                        properties={
                            "targetname": bot_name,
                            "movedir": "90 0 0",
                            "speed": _fmt_num(spd),
                            "wait": "-1",
                            "lip": "8",
                            "dmg": "0",
                            "forceclosed": "0",
                            "rendermode": "10",
                            "disableshadows": "1",
                            "spawnflags": "32",
                        },
                        brushes=[Brush.box(bot_lo, bot_hi, material=MAT_NODRAW, label=bot_name)],
                    )
                )
                for part, p_parent, p_z in (
                    ("top", d_name, mid_z + (ez1 - mid_z) * 0.5),
                    ("bottom", bot_name, ez0 + (mid_z - ez0) * 0.5),
                ):
                    builder.vmf.add_entity(
                        Entity(
                            classname="prop_dynamic",
                            properties={
                                "targetname": f"{d_name}_prop_{part}",
                                "parentname": p_parent,
                                "model": f"models/props_gameplay/door_grate002_{part}.mdl",
                                "origin": _fmt_vec3((d_cx, d_cy, p_z)),
                                "angles": f"0 {_fmt_num(prop_yaw)} 0",
                                "solid": "0",
                                "disableshadows": "1",
                            },
                        )
                    )
            else:
                builder.vmf.add_entity(
                    Entity(
                        classname="func_door",
                        properties={
                            "targetname": d_name,
                            "movedir": ex.movedir,
                            "speed": _fmt_num(spd),
                            "wait": "-1",
                            "lip": "8",
                            "dmg": "0",
                            "forceclosed": "0",
                            "spawnflags": "32",
                        },
                        brushes=[Brush.box(d_lo, d_hi, material=ex.door_material, label=d_name)],
                    )
                )
            if ex.kind == "setup_gate":
                gate_names.append(d_name)
            else:
                door_names.append(d_name)
                tr_name = f"{name}_{suffix}_trig"
                trig_names.append(tr_name)
                out_reach = 0.0 if ex.one_way else ex.trigger_reach
                tr_lo, tr_hi = _exit_wall_box(
                    ex.side,
                    x0,
                    y0,
                    x1,
                    y1,
                    t,
                    ex.a0 - 16.0,
                    ex.a1 + 16.0,
                    ez0,
                    ez1,
                    in_pad=ex.trigger_reach,
                    out_pad=out_reach,
                )
                trig = Entity(
                    classname="trigger_multiple",
                    properties={
                        "targetname": tr_name,
                        "filtername": filter_name,
                        "wait": "0",
                        "spawnflags": "1",
                        "StartDisabled": trig_dis_str,
                    },
                    brushes=[Brush.box(tr_lo, tr_hi, material=MAT_TRIGGER, label=tr_name)],
                )
                trig.add_connection("OnStartTouch", d_name, "Open")
                trig.add_connection("OnEndTouchAll", d_name, "Close")
                builder.vmf.add_entity(trig)

        if include_nobuild:
            nb_lo, nb_hi = _exit_wall_box(
                ex.side,
                x0,
                y0,
                x1,
                y1,
                t,
                ex.a0 - 16.0,
                ex.a1 + 16.0,
                ez0,
                ez1,
                in_pad=0.0,
                out_pad=96.0,
            )
            nobuild_brushes.append(Brush.box(nb_lo, nb_hi, material=MAT_TRIGGER, label=f"{name}_nobuild_{idx}"))

    nobuild_name = ""
    if nobuild_brushes:
        nobuild_name = f"{name}_nobuild"
        builder.vmf.add_entity(
            Entity(
                classname="func_nobuild",
                properties={"targetname": nobuild_name, "TeamNum": "0", "StartDisabled": "0"},
                brushes=nobuild_brushes,
            )
        )

    # Resupply locker(s)
    locker_specs: list[ResupplySpec] = []
    if lockers is not None:
        for spec in lockers:
            s0, s1 = (x0, x1) if spec.side in ("n", "s") else (y0, y1)
            if spec.pos < s0 + 36.0 or spec.pos > s1 - 36.0:
                raise ValueError(f"Spawn {name!r} locker at pos={spec.pos} lies too close to wall corner ({s0}, {s1}).")
            for ex, _, _ in resolved_exits:
                if ex.side == spec.side and (ex.a0 - 44.0) < spec.pos < (ex.a1 + 44.0):
                    raise ValueError(f"Spawn {name!r} locker at pos={spec.pos} overlaps exit on wall {ex.side!r}.")
            locker_specs.append(spec)
    elif auto_resupply:
        auto_spec = _auto_place_resupply(x0, y0, x1, y1, exits)
        if auto_spec is not None:
            locker_specs.append(auto_spec)

    resupply_name = ""
    resupply_models: list[str] = []
    keepouts: list[tuple[float, float, float, float]] = []
    if locker_specs:
        resupply_name = f"{name}_resupply"
        for l_idx, spec in enumerate(locker_specs, start=1):
            m_name = f"{name}_locker_{l_idx}"
            resupply_models.append(m_name)
            org, lyaw, (r_lo, r_hi), keep = _locker_rect(spec, x0, y0, x1, y1, z0)
            keepouts.append(keep)
            builder.vmf.add_entity(
                Entity(
                    classname="prop_dynamic",
                    properties={
                        "targetname": m_name,
                        "origin": _fmt_vec3(org),
                        "angles": f"0 {_fmt_num(lyaw)} 0",
                        "model": "models/props_gameplay/resupply_locker.mdl",
                        "solid": "6",
                        "StartDisabled": "0",
                    },
                )
            )
            builder.vmf.add_entity(
                Entity(
                    classname="func_regenerate",
                    properties={
                        "targetname": resupply_name,
                        "TeamNum": team_num,
                        "associatedmodel": m_name,
                        "StartDisabled": dis_str,
                    },
                    brushes=[Brush.box(r_lo, r_hi, material=MAT_TRIGGER, label=f"{resupply_name}_{l_idx}")],
                )
            )

    # Unclamped spaced spawn points
    facing = float(spawn_yaw) if spawn_yaw is not None else _SIDE_TO_OUTWARD_YAW[exits[0].side]
    spawns_name = f"{name}_spawns"
    slots = _compute_unclamped_spawn_slots(
        lo,
        hi,
        spawn_count=spawn_count,
        min_spacing=min_spawn_spacing,
        wall_margin=wall_margin,
        keepouts=keepouts,
    )
    for slot in slots:
        builder.add_team_spawn(
            team,
            slot,
            yaw=facing,
            targetname=spawns_name,
            start_disabled=start_disabled,
        )

    # Guaranteed-clear teleport destination for safe eviction closures
    tp_dest_name = f"{name}_tp_dest"
    builder.vmf.add_entity(
        Entity(
            classname="info_teleport_destination",
            properties={
                "targetname": tp_dest_name,
                "origin": _fmt_vec3(slots[0]),
                "angles": f"0 {_fmt_num(facing)} 0",
            },
        )
    )

    # Interior lighting (1 or 2 ceiling lights depending on room size)
    if (x1 - x0) >= 448.0:
        for fx in (0.3, 0.7):
            builder.add_light((x0 + (x1 - x0) * fx, cy, z1 - 24.0), color=lamp_color)
    elif (y1 - y0) >= 448.0:
        for fy in (0.3, 0.7):
            builder.add_light((cx, y0 + (y1 - y0) * fy, z1 - 24.0), color=lamp_color)
    else:
        builder.add_light((cx, cy, z1 - 24.0), color=lamp_color)

    return SpawnRoom(
        name=name,
        team=team,
        mins=lo,
        maxs=hi,
        respawnroom=name,
        spawns=spawns_name,
        filter_name=filter_name,
        teleport_dest=tp_dest_name,
        visualizers=tuple(viz_names),
        doors=tuple(door_names),
        door_triggers=tuple(trig_names),
        setup_gates=tuple(gate_names),
        resupply=resupply_name,
        resupply_models=tuple(resupply_models),
        nobuild=nobuild_name,
        spawn_origins=tuple(slots),
        lock_during_setup=lock_during_setup,
    )


@dataclass(frozen=True, slots=True)
class MovingGate:
    """Handle to a scripted ``func_door`` gate or sliding bridge controlled by stage hooks."""

    name: str
    mins: Vec3
    maxs: Vec3
    movedir: str


def add_moving_gate(
    builder: MapBuilder,
    mins: Vec3,
    maxs: Vec3,
    *,
    name: str,
    movedir: str = "-90 0 0",
    speed: float = 120.0,
    lip: float = 8.0,
    material: str = "METAL/METALDOOR001",
    face_materials: Mapping[str, str] | None = None,
    label: str = "",
) -> MovingGate:
    """Add a scripted ``func_door`` gate or sliding bridge (controlled exclusively via I/O)."""
    if not name or not name.strip():
        raise ValueError("add_moving_gate requires a non-empty name.")
    lo, hi = _validate_box_bounds(mins, maxs, context=f"add_moving_gate({name})")
    if speed <= 0.0:
        raise ValueError(f"Gate speed must be positive, got {speed}.")
    builder.vmf.add_entity(
        Entity(
            classname="func_door",
            properties={
                "targetname": name,
                "movedir": movedir,
                "speed": _fmt_num(speed),
                "wait": "-1",
                "lip": _fmt_num(lip),
                "dmg": "0",
                "forceclosed": "1",
                "spawnflags": "32",
            },
            brushes=[
                Brush.box(
                    lo,
                    hi,
                    material=material,
                    face_materials=dict(face_materials) if face_materials else None,
                    label=label or name,
                )
            ],
        )
    )
    return MovingGate(name=name, mins=lo, maxs=hi, movedir=movedir)


def _normalize_rooms(rooms: SpawnRoom | Sequence[SpawnRoom], label: str) -> tuple[SpawnRoom, ...]:
    if isinstance(rooms, SpawnRoom):
        return (rooms,)
    out = tuple(rooms)
    if not out:
        raise ValueError(f"{label} must contain at least one SpawnRoom.")
    for r in out:
        if not isinstance(r, SpawnRoom):
            raise TypeError(f"{label} entries must be SpawnRoom instances, got {type(r).__name__}.")
    return out


@dataclass(frozen=True, slots=True)
class PayloadStage:
    """Spawn assignments, wave times, and scripted triggers active for a Payload stage."""

    blu_spawns: tuple[SpawnRoom, ...]
    red_spawns: tuple[SpawnRoom, ...]
    blu_wave_time: float = 4.0
    red_wave_time: float = 8.0
    on_enter_open: tuple[str, ...] = ()
    on_enter_close: tuple[str, ...] = ()
    on_enter_enable: tuple[str, ...] = ()
    on_enter_disable: tuple[str, ...] = ()

    def __init__(
        self,
        blu_spawns: SpawnRoom | Sequence[SpawnRoom],
        red_spawns: SpawnRoom | Sequence[SpawnRoom],
        *,
        blu_wave_time: float = 4.0,
        red_wave_time: float = 8.0,
        on_enter_open: Sequence[str | MovingGate] = (),
        on_enter_close: Sequence[str | MovingGate] = (),
        on_enter_enable: Sequence[str] = (),
        on_enter_disable: Sequence[str] = (),
    ) -> None:
        blu_t = _normalize_rooms(blu_spawns, "PayloadStage.blu_spawns")
        red_t = _normalize_rooms(red_spawns, "PayloadStage.red_spawns")
        if any(r.team != "blu" for r in blu_t):
            raise ValueError("All rooms in PayloadStage.blu_spawns must have team='blu'.")
        if any(r.team != "red" for r in red_t):
            raise ValueError("All rooms in PayloadStage.red_spawns must have team='red'.")
        if blu_wave_time <= 0.0 or red_wave_time <= 0.0:
            raise ValueError("Respawn wave times must be positive.")

        def _names(items: Sequence[str | MovingGate]) -> tuple[str, ...]:
            return tuple(x.name if isinstance(x, MovingGate) else str(x) for x in items)

        object.__setattr__(self, "blu_spawns", blu_t)
        object.__setattr__(self, "red_spawns", red_t)
        object.__setattr__(self, "blu_wave_time", float(blu_wave_time))
        object.__setattr__(self, "red_wave_time", float(red_wave_time))
        object.__setattr__(self, "on_enter_open", _names(on_enter_open))
        object.__setattr__(self, "on_enter_close", _names(on_enter_close))
        object.__setattr__(self, "on_enter_enable", tuple(str(x) for x in on_enter_enable))
        object.__setattr__(self, "on_enter_disable", tuple(str(x) for x in on_enter_disable))


@dataclass(frozen=True, slots=True)
class PayloadWiring:
    """Named logic relays created by :func:`configure_payload_stages`."""

    capture_hooks: dict[str, str]
    setup_relay: str
    reset_relay: str
    evict_triggers: dict[str, str] = field(default_factory=dict)


def _set_room_initial_state(
    builder: MapBuilder,
    room: SpawnRoom,
    *,
    active: bool,
    setup_active: bool,
) -> None:
    """Reconcile entity StartDisabled properties on ``room`` to match Stage 0."""
    dis = "0" if active else "1"
    trig_dis = "0" if (active and not (room.lock_during_setup and setup_active)) else "1"
    for target in (room.spawns, room.respawnroom, *room.visualizers):
        for ent in _find_entities_by_targetname(builder, target):
            ent.properties["StartDisabled"] = dis
    if room.resupply:
        for ent in _find_entities_by_targetname(builder, room.resupply):
            ent.properties["StartDisabled"] = dis
    for trig in room.door_triggers:
        for ent in _find_entities_by_targetname(builder, trig):
            ent.properties["StartDisabled"] = trig_dis


def _wire_room_activate(relay: Entity, room: SpawnRoom, *, setup_active: bool = False) -> None:
    relay.add_connection("OnTrigger", room.spawns, "Enable")
    relay.add_connection("OnTrigger", room.respawnroom, "Enable")
    for viz in room.visualizers:
        relay.add_connection("OnTrigger", viz, "Enable")
    if room.resupply:
        relay.add_connection("OnTrigger", room.resupply, "Enable")
    for door in room.doors:
        relay.add_connection("OnTrigger", door, "Unlock")
    for trig in room.door_triggers:
        if setup_active and room.lock_during_setup:
            relay.add_connection("OnTrigger", trig, "Disable")
        else:
            relay.add_connection("OnTrigger", trig, "Enable", delay=0.05)
    for gate in room.setup_gates:
        relay.add_connection("OnTrigger", gate, "Close" if setup_active else "Open")


def _wire_room_retire(
    relay: Entity,
    room: SpawnRoom,
    *,
    evict_trigger: str | None,
    evict_delay: float,
    evict_duration: float,
    retire_disable_delay: float,
) -> None:
    relay.add_connection("OnTrigger", room.spawns, "Disable")
    for trig in room.door_triggers:
        relay.add_connection("OnTrigger", trig, "Disable")
    for door in room.doors:
        relay.add_connection("OnTrigger", door, "Close")
        relay.add_connection("OnTrigger", door, "Lock", delay=retire_disable_delay)
    for gate in room.setup_gates:
        relay.add_connection("OnTrigger", gate, "Close")
    if evict_trigger:
        relay.add_connection("OnTrigger", evict_trigger, "Enable", delay=evict_delay)
        relay.add_connection("OnTrigger", evict_trigger, "Disable", delay=evict_delay + evict_duration)
    relay.add_connection("OnTrigger", room.respawnroom, "Disable", delay=retire_disable_delay)
    for viz in room.visualizers:
        relay.add_connection("OnTrigger", viz, "Disable", delay=retire_disable_delay)
    if room.resupply:
        relay.add_connection("OnTrigger", room.resupply, "Disable", delay=retire_disable_delay)


def configure_payload_stages(
    builder: MapBuilder,
    payload: Mapping[str, Any],
    stages: Sequence[PayloadStage],
    *,
    hook_names: Sequence[str] | None = None,
    setup_gates: Sequence[str | MovingGate] = (),
    evict_delay: float = 0.05,
    evict_duration: float = 1.0,
    retire_disable_delay: float = 0.5,
) -> PayloadWiring:
    """Wire Payload stage spawn handoffs, named capture hooks, closures, and round restarts.

    Works directly with the dict returned by :meth:`MapBuilder.add_payload_system`.

    - ``stages[0]`` defines initial spawns, wave times, and setup behavior.
    - ``stages[k]`` (for ``k >= 1``) activates on capture of checkpoint ``k`` (1-indexed),
      retiring replaced rooms cleanly (disabling spawns/triggers, closing & locking doors,
      evicting any teammates still inside to the new active spawn room, and disabling
      respawnroom/visualizer/resupply).
    - Emits a named ``logic_relay`` capture hook per checkpoint and a ``logic_auto``
      (``spawnflags=0``, ``OnMultiNewRound``) reset relay so soft/hard round restarts always
      restore Stage 0 cleanly.
    """
    if not stages:
        raise ValueError("configure_payload_stages requires at least 1 PayloadStage.")
    cp_targets = list(payload.get("checkpoints", ()))
    timer_name = str(payload.get("round_timer", ""))
    cap_area_name = str(payload.get("capture_area", ""))
    if not cp_targets or not timer_name:
        raise ValueError("payload dict must come from MapBuilder.add_payload_system (missing checkpoints/round_timer).")
    if len(stages) > len(cp_targets) + 1:
        raise ValueError(
            f"Too many stages ({len(stages)}) for {len(cp_targets)} checkpoint(s); maximum is {len(cp_targets) + 1}."
        )
    if evict_delay < 0.0 or evict_duration <= 0.0 or retire_disable_delay < 0.0:
        raise ValueError("evict_delay and retire_disable_delay must be >= 0 and evict_duration must be > 0.")

    existing = _all_targetnames(builder)
    for cp_t in cp_targets:
        if cp_t not in existing:
            raise ValueError(f"Checkpoint entity {cp_t!r} not found in builder.")
    timer_ents = _find_entities_by_targetname(builder, timer_name)
    if not timer_ents:
        raise ValueError(f"Round timer entity {timer_name!r} not found in builder.")
    timer_ent = timer_ents[0]
    setup_active = int(timer_ent.properties.get("setup_length", "0")) > 0

    if hook_names is not None:
        if len(hook_names) != len(cp_targets):
            raise ValueError(f"hook_names length ({len(hook_names)}) must match checkpoints ({len(cp_targets)}).")
        if any(not h or not h.strip() for h in hook_names):
            raise ValueError("hook_names entries must be non-empty.")
        if len(set(hook_names)) != len(hook_names):
            raise ValueError(f"hook_names must be unique, got {list(hook_names)!r}.")
        resolved_hook_labels = list(hook_names)
    else:
        resolved_hook_labels = []
        for idx, cp_t in enumerate(cp_targets, start=1):
            cp_ent = _find_entities_by_targetname(builder, cp_t)[0]
            resolved_hook_labels.append(cp_ent.properties.get("point_printname") or f"cp_{idx}")

    # Collect & validate all referenced SpawnRooms and scripted targets
    all_rooms: dict[str, SpawnRoom] = {}
    blu_room_names: set[str] = set()
    red_room_names: set[str] = set()
    extra_setup_gates = tuple(g.name if isinstance(g, MovingGate) else str(g) for g in setup_gates)
    for gname in extra_setup_gates:
        if gname not in existing:
            raise ValueError(f"setup_gates target {gname!r} not found in builder.")

    for s_idx, st in enumerate(stages):
        for r in st.blu_spawns:
            all_rooms[r.name] = r
            blu_room_names.add(r.name)
        for r in st.red_spawns:
            all_rooms[r.name] = r
            red_room_names.add(r.name)
        for tname in (*st.on_enter_open, *st.on_enter_close, *st.on_enter_enable, *st.on_enter_disable):
            if tname not in existing:
                raise ValueError(f"Stage {s_idx} references missing targetname {tname!r}.")

    overlap_teams = blu_room_names & red_room_names
    if overlap_teams:
        raise ValueError(f"Spawn rooms must be disjoint per team; shared room(s): {sorted(overlap_teams)!r}.")

    for r in all_rooms.values():
        for req in (r.respawnroom, r.spawns, r.teleport_dest, r.filter_name):
            if req not in existing:
                raise ValueError(f"SpawnRoom {r.name!r} is missing entity {req!r} in builder.")

    logic_origin = _parse_origin(timer_ent) or (
        (stages[0].blu_spawns[0].mins[0] + stages[0].blu_spawns[0].maxs[0]) * 0.5,
        (stages[0].blu_spawns[0].mins[1] + stages[0].blu_spawns[0].maxs[1]) * 0.5,
        stages[0].blu_spawns[0].mins[2] + 96.0,
    )

    # 1. Reconcile initial StartDisabled state on every spawn room to Stage 0
    stage0_rooms = {r.name for r in (*stages[0].blu_spawns, *stages[0].red_spawns)}
    for r in all_rooms.values():
        _set_room_initial_state(builder, r, active=(r.name in stage0_rooms), setup_active=setup_active)

    # 2. Create named capture hook relays for every checkpoint
    capture_hooks: dict[str, str] = {}
    hook_relays: list[Entity] = []
    used_relay_names: set[str] = set()
    for idx, (cp_t, hlabel) in enumerate(zip(cp_targets, resolved_hook_labels), start=1):
        base = f"pl_hook_{_slugify(hlabel)}"
        relay_name = base if base not in used_relay_names else f"{base}_{idx}"
        used_relay_names.add(relay_name)
        relay = Entity(
            classname="logic_relay",
            properties={
                "targetname": relay_name,
                "origin": _fmt_vec3((logic_origin[0] + 16.0 * idx, logic_origin[1], logic_origin[2])),
                "StartDisabled": "0",
                "spawnflags": "0",
            },
        )
        # Latch once per round; re-enabled cleanly by pl_round_reset_relay on OnMultiNewRound
        relay.add_connection("OnTrigger", relay_name, "Disable", delay=0.05)
        builder.vmf.add_entity(relay)
        hook_relays.append(relay)

        cp_ent = _find_entities_by_targetname(builder, cp_t)[0]
        cp_ent.add_connection("OnCapTeam2", relay_name, "Trigger", refire=-1)

        capture_hooks[hlabel] = relay_name
        capture_hooks[cp_t] = relay_name

    # 3. Setup finish relay (unlocks BLU setup-locked doors & opens setup gates)
    setup_relay_name = "pl_setup_finished_relay"
    setup_relay = Entity(
        classname="logic_relay",
        properties={
            "targetname": setup_relay_name,
            "origin": _fmt_vec3((logic_origin[0], logic_origin[1] + 24.0, logic_origin[2])),
            "StartDisabled": "0",
            "spawnflags": "0",
        },
    )
    if setup_active:
        for r in (*stages[0].blu_spawns, *stages[0].red_spawns):
            if r.lock_during_setup:
                for trig in r.door_triggers:
                    setup_relay.add_connection("OnTrigger", trig, "Enable")
            for gate in r.setup_gates:
                setup_relay.add_connection("OnTrigger", gate, "Open")
        for gname in extra_setup_gates:
            setup_relay.add_connection("OnTrigger", gname, "Open")
        setup_relay.add_connection("OnTrigger", setup_relay_name, "Disable", delay=0.05)
        timer_ent.add_connection("OnSetupFinished", setup_relay_name, "Trigger", refire=-1)
    builder.vmf.add_entity(setup_relay)

    # 4. Wire stage-to-stage handoffs on each capture hook relay
    evict_triggers: dict[str, str] = {}
    for k in range(1, len(stages)):
        prev_st = stages[k - 1]
        next_st = stages[k]
        relay = hook_relays[k - 1]

        for prev_group, next_group in (
            (prev_st.blu_spawns, next_st.blu_spawns),
            (prev_st.red_spawns, next_st.red_spawns),
        ):
            prev_map = {r.name: r for r in prev_group}
            next_map = {r.name: r for r in next_group}
            entering = [r for r in next_group if r.name not in prev_map]
            retiring = [r for r in prev_group if r.name not in next_map]

            for r in entering:
                _wire_room_activate(relay, r)

            dest_room = next_group[0]
            for r in retiring:
                evict_name = f"{r.name}_evict_to_{dest_room.name}"
                if evict_name not in evict_triggers.values():
                    builder.vmf.add_entity(
                        Entity(
                            classname="trigger_teleport",
                            properties={
                                "targetname": evict_name,
                                "filtername": r.filter_name,
                                "target": dest_room.teleport_dest,
                                "spawnflags": "1",
                                "StartDisabled": "1",
                            },
                            brushes=[Brush.box(r.mins, r.maxs, material=MAT_TRIGGER, label=evict_name)],
                        )
                    )
                evict_triggers[r.name] = evict_name
                _wire_room_retire(
                    relay,
                    r,
                    evict_trigger=evict_name,
                    evict_delay=evict_delay,
                    evict_duration=evict_duration,
                    retire_disable_delay=retire_disable_delay,
                )

        if "tf_gamerules" in existing:
            relay.add_connection(
                "OnTrigger", "tf_gamerules", "SetBlueTeamRespawnWaveTime", _fmt_num(next_st.blu_wave_time)
            )
            relay.add_connection(
                "OnTrigger", "tf_gamerules", "SetRedTeamRespawnWaveTime", _fmt_num(next_st.red_wave_time)
            )

        for tname in next_st.on_enter_open:
            relay.add_connection("OnTrigger", tname, "Open")
        for tname in next_st.on_enter_close:
            relay.add_connection("OnTrigger", tname, "Close")
        for tname in next_st.on_enter_enable:
            relay.add_connection("OnTrigger", tname, "Enable")
        for tname in next_st.on_enter_disable:
            relay.add_connection("OnTrigger", tname, "Disable")

    # 5. Full round-restart reset relay fired by logic_auto (spawnflags=0 -> fires every round!)
    reset_relay_name = "pl_round_reset_relay"
    reset_relay = Entity(
        classname="logic_relay",
        properties={
            "targetname": reset_relay_name,
            "origin": _fmt_vec3((logic_origin[0], logic_origin[1] - 24.0, logic_origin[2])),
            "StartDisabled": "0",
            "spawnflags": "0",
        },
    )
    for h_ent in hook_relays:
        reset_relay.add_connection("OnTrigger", h_ent.properties["targetname"], "Enable")
    reset_relay.add_connection("OnTrigger", setup_relay_name, "Enable")

    if "tf_gamerules" in existing:
        reset_relay.add_connection("OnTrigger", "tf_gamerules", "SetBlueTeamRole", "2")
        reset_relay.add_connection("OnTrigger", "tf_gamerules", "SetRedTeamRole", "1")
        reset_relay.add_connection("OnTrigger", "tf_gamerules", "SetStalemateOnTimelimit", "0")
        reset_relay.add_connection(
            "OnTrigger", "tf_gamerules", "SetBlueTeamRespawnWaveTime", _fmt_num(stages[0].blu_wave_time)
        )
        reset_relay.add_connection(
            "OnTrigger", "tf_gamerules", "SetRedTeamRespawnWaveTime", _fmt_num(stages[0].red_wave_time)
        )

    if setup_active and cap_area_name:
        reset_relay.add_connection("OnTrigger", cap_area_name, "Disable")

    for r in all_rooms.values():
        is_init = r.name in stage0_rooms
        if is_init:
            _wire_room_activate(reset_relay, r, setup_active=setup_active)
            for door in r.doors:
                reset_relay.add_connection("OnTrigger", door, "Close")
        else:
            reset_relay.add_connection("OnTrigger", r.spawns, "Disable")
            reset_relay.add_connection("OnTrigger", r.respawnroom, "Disable")
            for viz in r.visualizers:
                reset_relay.add_connection("OnTrigger", viz, "Disable")
            if r.resupply:
                reset_relay.add_connection("OnTrigger", r.resupply, "Disable")
            for trig in r.door_triggers:
                reset_relay.add_connection("OnTrigger", trig, "Disable")
            for door in r.doors:
                reset_relay.add_connection("OnTrigger", door, "Close")
                reset_relay.add_connection("OnTrigger", door, "Lock", delay=0.05)
            for gate in r.setup_gates:
                reset_relay.add_connection("OnTrigger", gate, "Close")

    for evict_name in evict_triggers.values():
        reset_relay.add_connection("OnTrigger", evict_name, "Disable")

    for gname in extra_setup_gates:
        reset_relay.add_connection("OnTrigger", gname, "Close" if setup_active else "Open")

    # Keep explicit spawn and setup resets. For other targets only the first
    # transition tells us which state to restore when a round starts.
    gates = {c.target for c in reset_relay.connections if c.input_name in ("Open", "Close")}
    toggles = {c.target for c in reset_relay.connections if c.input_name in ("Enable", "Disable")}
    for st in stages[1:]:
        for targets, action, assigned in (
            (st.on_enter_open, "Close", gates),
            (st.on_enter_close, "Open", gates),
            (st.on_enter_enable, "Disable", toggles),
            (st.on_enter_disable, "Enable", toggles),
        ):
            for tname in sorted(set(targets) - assigned):
                reset_relay.add_connection("OnTrigger", tname, action)
                assigned.add(tname)

    builder.vmf.add_entity(reset_relay)

    auto = Entity(
        classname="logic_auto",
        properties={
            "origin": _fmt_vec3((logic_origin[0] - 24.0, logic_origin[1], logic_origin[2])),
            "spawnflags": "0",
        },
    )
    auto.add_connection("OnMultiNewRound", reset_relay_name, "Trigger")
    builder.vmf.add_entity(auto)

    return PayloadWiring(
        capture_hooks=capture_hooks,
        setup_relay=setup_relay_name,
        reset_relay=reset_relay_name,
        evict_triggers=evict_triggers,
    )


def hook_on_capture(
    builder: MapBuilder,
    wiring: PayloadWiring,
    hook_name: str,
    target: str | MovingGate,
    input_name: str,
    param: str = "",
    *,
    delay: float = 0.0,
    refire: int = -1,
) -> None:
    """Attach an output connection to a named capture hook relay created by ``configure_payload_stages``."""
    relay_name = wiring.capture_hooks.get(hook_name)
    if relay_name is None:
        available = sorted(wiring.capture_hooks.keys())
        raise KeyError(f"Unknown capture hook {hook_name!r}; available hooks: {available}")
    target_name = target.name if isinstance(target, MovingGate) else str(target)
    if target_name not in _all_targetnames(builder):
        raise ValueError(f"hook_on_capture target {target_name!r} does not exist in builder.")
    relay_ents = _find_entities_by_targetname(builder, relay_name)
    if not relay_ents:
        raise ValueError(f"Capture hook relay {relay_name!r} not found in builder.")
    relay_ents[0].add_connection("OnTrigger", target_name, input_name, param, delay=delay, refire=refire)


def hook_on_reset(
    builder: MapBuilder,
    wiring: PayloadWiring,
    target: str | MovingGate,
    input_name: str,
    param: str = "",
    *,
    delay: float = 0.0,
    refire: int = -1,
) -> None:
    """Attach a round-restart reset connection to ``wiring.reset_relay`` (fired on ``OnMultiNewRound``)."""
    target_name = target.name if isinstance(target, MovingGate) else str(target)
    if target_name not in _all_targetnames(builder):
        raise ValueError(f"hook_on_reset target {target_name!r} does not exist in builder.")
    relay_ents = _find_entities_by_targetname(builder, wiring.reset_relay)
    if not relay_ents:
        raise ValueError(f"Reset relay {wiring.reset_relay!r} not found in builder.")
    relay_ents[0].add_connection("OnTrigger", target_name, input_name, param, delay=delay, refire=refire)


__all__ = [
    "MAT_CLIP",
    "MAT_NODRAW",
    "MAT_NO_ENTRY",
    "MAT_TRIGGER",
    "ABox",
    "Axis",
    "ExitKind",
    "MovingGate",
    "Opening",
    "PayloadStage",
    "PayloadWiring",
    "ResupplySpec",
    "SpawnExit",
    "SpawnRoom",
    "TrackPlan",
    "WallSide",
    "abox",
    "add_beam",
    "add_deck",
    "add_detail",
    "add_gable_roof",
    "add_moving_gate",
    "add_multi_exit_spawn",
    "add_playerclip",
    "add_prism",
    "add_railing",
    "add_shell",
    "add_stairs",
    "add_wall_cutouts",
    "carve_boxes",
    "configure_payload_stages",
    "emit_boxes",
    "floor_height_at",
    "hook_on_capture",
    "hook_on_reset",
    "make_beam",
    "make_prism",
    "place_on_ground",
    "place_pickup_on_ground",
    "place_prop_on_ground",
]
