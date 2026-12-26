"""Deterministic 3D geometry math, BVH, convex brush, and exact narrow-phase intersection primitives.

Designed for pure-Python stdlib performance with optional NumPy acceleration when available.
All coordinates are right-handed Z-up Hammer Units (HU) matching Valve Source Engine conventions.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from tf2_forge.maps.vmf import Brush, DispInfo, Side, Vec3, plane_outward_normal

try:
    import numpy as _np  # type: ignore[import-not-found]

    HAS_NUMPY = True
except ImportError:
    _np = None
    HAS_NUMPY = False

Mat3 = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]

_EPS = 1e-6


# ---------------------------------------------------------------------------
# Basic vector & Source Engine matrix math
# ---------------------------------------------------------------------------


def v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_len(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def v_norm(a: Vec3) -> Vec3:
    mag = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    if mag < 1e-12:
        return (0.0, 0.0, 0.0)
    inv = 1.0 / mag
    return (a[0] * inv, a[1] * inv, a[2] * inv)


def source_angle_matrix(pitch: float, yaw: float, roll: float) -> Mat3:
    """Return 3x3 rotation matrix matching Valve Source `AngleMatrix(QAngle(pitch, yaw, roll))`.

    Applies intrinsic Z(yaw) * Y(pitch) * X(roll) (equivalently roll around +X, pitch around +Y,
    then yaw around +Z). Columns are the rotated local X, Y, Z basis vectors in world space.
    """
    p = math.radians(pitch)
    y = math.radians(yaw)
    r = math.radians(roll)
    sp, cp = math.sin(p), math.cos(p)
    sy, cy = math.sin(y), math.cos(y)
    sr, cr = math.sin(r), math.cos(r)
    return (
        (cp * cy, sp * sr * cy - cr * sy, sp * cr * cy + sr * sy),
        (cp * sy, sp * sr * sy + cr * cy, sp * cr * sy - sr * cy),
        (-sp, sr * cp, cr * cp),
    )


def mat3_T(m: Mat3) -> Mat3:
    return (
        (m[0][0], m[1][0], m[2][0]),
        (m[0][1], m[1][1], m[2][1]),
        (m[0][2], m[1][2], m[2][2]),
    )


def mat3_mul(a: Mat3, b: Mat3) -> Mat3:
    return (
        (
            a[0][0] * b[0][0] + a[0][1] * b[1][0] + a[0][2] * b[2][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1] + a[0][2] * b[2][1],
            a[0][0] * b[0][2] + a[0][1] * b[1][2] + a[0][2] * b[2][2],
        ),
        (
            a[1][0] * b[0][0] + a[1][1] * b[1][0] + a[1][2] * b[2][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1] + a[1][2] * b[2][1],
            a[1][0] * b[0][2] + a[1][1] * b[1][2] + a[1][2] * b[2][2],
        ),
        (
            a[2][0] * b[0][0] + a[2][1] * b[1][0] + a[2][2] * b[2][0],
            a[2][0] * b[0][1] + a[2][1] * b[1][1] + a[2][2] * b[2][1],
            a[2][0] * b[0][2] + a[2][1] * b[1][2] + a[2][2] * b[2][2],
        ),
    )


def mat3_vec(m: Mat3, v: Vec3) -> Vec3:
    x, y, z = v
    return (
        m[0][0] * x + m[0][1] * y + m[0][2] * z,
        m[1][0] * x + m[1][1] * y + m[1][2] * z,
        m[2][0] * x + m[2][1] * y + m[2][2] * z,
    )


def mat3_T_vec(m: Mat3, v: Vec3) -> Vec3:
    x, y, z = v
    return (
        m[0][0] * x + m[1][0] * y + m[2][0] * z,
        m[0][1] * x + m[1][1] * y + m[2][1] * z,
        m[0][2] * x + m[1][2] * y + m[2][2] * z,
    )


def mat3_scale(m: Mat3, s: float) -> Mat3:
    return (
        (m[0][0] * s, m[0][1] * s, m[0][2] * s),
        (m[1][0] * s, m[1][1] * s, m[1][2] * s),
        (m[2][0] * s, m[2][1] * s, m[2][2] * s),
    )


def transform_point(rot: Mat3, scale: float, origin: Vec3, pt: Vec3) -> Vec3:
    x = pt[0] * scale
    y = pt[1] * scale
    z = pt[2] * scale
    return (
        rot[0][0] * x + rot[0][1] * y + rot[0][2] * z + origin[0],
        rot[1][0] * x + rot[1][1] * y + rot[1][2] * z + origin[1],
        rot[2][0] * x + rot[2][1] * y + rot[2][2] * z + origin[2],
    )


def aabb_overlap(
    a_min: Vec3,
    a_max: Vec3,
    b_min: Vec3,
    b_max: Vec3,
    margin: float = 0.0,
) -> bool:
    """Return True if two AABBs overlap by strictly more than `margin` on every axis."""
    return (
        a_max[0] > b_min[0] + margin
        and a_min[0] < b_max[0] - margin
        and a_max[1] > b_min[1] + margin
        and a_min[1] < b_max[1] - margin
        and a_max[2] > b_min[2] + margin
        and a_min[2] < b_max[2] - margin
    )


def aabb_overlap_volume(a_min: Vec3, a_max: Vec3, b_min: Vec3, b_max: Vec3) -> float:
    dx = min(a_max[0], b_max[0]) - max(a_min[0], b_min[0])
    if dx <= 0.0:
        return 0.0
    dy = min(a_max[1], b_max[1]) - max(a_min[1], b_min[1])
    if dy <= 0.0:
        return 0.0
    dz = min(a_max[2], b_max[2]) - max(a_min[2], b_min[2])
    if dz <= 0.0:
        return 0.0
    return dx * dy * dz


# ---------------------------------------------------------------------------
# Oriented Bounding Box (OBB) & Separating Axis Theorem (SAT)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class OBB:
    """World-space Oriented Bounding Box."""

    center: Vec3
    half_extents: Vec3  # non-negative half-sizes along local axes
    axes: tuple[Vec3, Vec3, Vec3]  # orthonormal world axes (columns of R)
    world_min: Vec3
    world_max: Vec3

    @classmethod
    def from_local_bounds(
        cls,
        local_min: Vec3,
        local_max: Vec3,
        rot: Mat3,
        scale: float,
        origin: Vec3,
    ) -> OBB:
        lcx = (local_min[0] + local_max[0]) * 0.5
        lcy = (local_min[1] + local_max[1]) * 0.5
        lcz = (local_min[2] + local_max[2]) * 0.5
        hx = max(0.0, (local_max[0] - local_min[0]) * 0.5 * scale)
        hy = max(0.0, (local_max[1] - local_min[1]) * 0.5 * scale)
        hz = max(0.0, (local_max[2] - local_min[2]) * 0.5 * scale)
        center = transform_point(rot, scale, origin, (lcx, lcy, lcz))
        ax0 = (rot[0][0], rot[1][0], rot[2][0])
        ax1 = (rot[0][1], rot[1][1], rot[2][1])
        ax2 = (rot[0][2], rot[1][2], rot[2][2])
        ex = abs(ax0[0]) * hx + abs(ax1[0]) * hy + abs(ax2[0]) * hz
        ey = abs(ax0[1]) * hx + abs(ax1[1]) * hy + abs(ax2[1]) * hz
        ez = abs(ax0[2]) * hx + abs(ax1[2]) * hy + abs(ax2[2]) * hz
        wmin = (center[0] - ex, center[1] - ey, center[2] - ez)
        wmax = (center[0] + ex, center[1] + ey, center[2] + ez)
        return cls(
            center=center,
            half_extents=(hx, hy, hz),
            axes=(ax0, ax1, ax2),
            world_min=wmin,
            world_max=wmax,
        )

    def corners(self) -> list[Vec3]:
        cx, cy, cz = self.center
        hx, hy, hz = self.half_extents
        u, v, w = self.axes
        ux, uy, uz = u[0] * hx, u[1] * hx, u[2] * hx
        vx, vy, vz = v[0] * hy, v[1] * hy, v[2] * hy
        wx, wy, wz = w[0] * hz, w[1] * hz, w[2] * hz
        out: list[Vec3] = []
        for su in (-1.0, 1.0):
            for sv in (-1.0, 1.0):
                for sw in (-1.0, 1.0):
                    out.append(
                        (
                            cx + su * ux + sv * vx + sw * wx,
                            cy + su * uy + sv * vy + sw * wy,
                            cz + su * uz + sv * vz + sw * wz,
                        )
                    )
        return out

    def volume(self) -> float:
        return 8.0 * self.half_extents[0] * self.half_extents[1] * self.half_extents[2]


def obb_sat_penetration(a: OBB, b: OBB, min_pen: float = 0.0) -> float:
    """Compute exact SAT minimum penetration depth between two OBBs (<= min_pen returns 0.0).

    Tests all 15 separating axes (3 of A, 3 of B, 9 cross products). Returns 0.0 if separated
    or penetrating by at most `min_pen`.
    """
    tx = b.center[0] - a.center[0]
    ty = b.center[1] - a.center[1]
    tz = b.center[2] - a.center[2]

    ua0, ua1, ua2 = a.axes
    ub0, ub1, ub2 = b.axes
    ha0, ha1, ha2 = a.half_extents
    hb0, hb1, hb2 = b.half_extents

    # Express B's axes in A's frame: R[i][j] = dot(A_i, B_j)
    r00 = ua0[0] * ub0[0] + ua0[1] * ub0[1] + ua0[2] * ub0[2]
    r01 = ua0[0] * ub1[0] + ua0[1] * ub1[1] + ua0[2] * ub1[2]
    r02 = ua0[0] * ub2[0] + ua0[1] * ub2[1] + ua0[2] * ub2[2]

    r10 = ua1[0] * ub0[0] + ua1[1] * ub0[1] + ua1[2] * ub0[2]
    r11 = ua1[0] * ub1[0] + ua1[1] * ub1[1] + ua1[2] * ub1[2]
    r12 = ua1[0] * ub2[0] + ua1[1] * ub2[1] + ua1[2] * ub2[2]

    r20 = ua2[0] * ub0[0] + ua2[1] * ub0[1] + ua2[2] * ub0[2]
    r21 = ua2[0] * ub1[0] + ua2[1] * ub1[1] + ua2[2] * ub1[2]
    r22 = ua2[0] * ub2[0] + ua2[1] * ub2[1] + ua2[2] * ub2[2]

    # Translation in A's frame
    t0 = tx * ua0[0] + ty * ua0[1] + tz * ua0[2]
    t1 = tx * ua1[0] + ty * ua1[1] + tz * ua1[2]
    t2 = tx * ua2[0] + ty * ua2[1] + tz * ua2[2]

    ar00, ar01, ar02 = abs(r00) + 1e-7, abs(r01) + 1e-7, abs(r02) + 1e-7
    ar10, ar11, ar12 = abs(r10) + 1e-7, abs(r11) + 1e-7, abs(r12) + 1e-7
    ar20, ar21, ar22 = abs(r20) + 1e-7, abs(r21) + 1e-7, abs(r22) + 1e-7

    best = math.inf

    # 3 axes of A
    pen = ha0 + (hb0 * ar00 + hb1 * ar01 + hb2 * ar02) - abs(t0)
    if pen <= min_pen:
        return 0.0
    best = min(best, pen)

    pen = ha1 + (hb0 * ar10 + hb1 * ar11 + hb2 * ar12) - abs(t1)
    if pen <= min_pen:
        return 0.0
    best = min(best, pen)

    pen = ha2 + (hb0 * ar20 + hb1 * ar21 + hb2 * ar22) - abs(t2)
    if pen <= min_pen:
        return 0.0
    best = min(best, pen)

    # 3 axes of B
    tb0 = t0 * r00 + t1 * r10 + t2 * r20
    pen = (ha0 * ar00 + ha1 * ar10 + ha2 * ar20) + hb0 - abs(tb0)
    if pen <= min_pen:
        return 0.0
    best = min(best, pen)

    tb1 = t0 * r01 + t1 * r11 + t2 * r21
    pen = (ha0 * ar01 + ha1 * ar11 + ha2 * ar21) + hb1 - abs(tb1)
    if pen <= min_pen:
        return 0.0
    best = min(best, pen)

    tb2 = t0 * r02 + t1 * r12 + t2 * r22
    pen = (ha0 * ar02 + ha1 * ar12 + ha2 * ar22) + hb2 - abs(tb2)
    if pen <= min_pen:
        return 0.0
    best = min(best, pen)

    # 9 cross-product axes Ai x Bj (normalize by axis length when non-parallel)
    cross_tests = (
        (ha1 * ar20 + ha2 * ar10, hb1 * ar02 + hb2 * ar01, abs(t2 * r10 - t1 * r20), r10 * r10 + r20 * r20),
        (ha1 * ar21 + ha2 * ar11, hb0 * ar02 + hb2 * ar00, abs(t2 * r11 - t1 * r21), r11 * r11 + r21 * r21),
        (ha1 * ar22 + ha2 * ar12, hb0 * ar01 + hb1 * ar00, abs(t2 * r12 - t1 * r22), r12 * r12 + r22 * r22),
        (ha0 * ar20 + ha2 * ar00, hb1 * ar12 + hb2 * ar11, abs(t0 * r20 - t2 * r00), r00 * r00 + r20 * r20),
        (ha0 * ar21 + ha2 * ar01, hb0 * ar12 + hb2 * ar10, abs(t0 * r21 - t2 * r01), r01 * r01 + r21 * r21),
        (ha0 * ar22 + ha2 * ar02, hb0 * ar11 + hb1 * ar10, abs(t0 * r22 - t2 * r02), r02 * r02 + r22 * r22),
        (ha0 * ar10 + ha1 * ar00, hb1 * ar22 + hb2 * ar21, abs(t1 * r00 - t0 * r10), r00 * r00 + r10 * r10),
        (ha0 * ar11 + ha1 * ar01, hb0 * ar22 + hb2 * ar20, abs(t1 * r01 - t0 * r11), r01 * r01 + r11 * r11),
        (ha0 * ar12 + ha1 * ar02, hb0 * ar21 + hb1 * ar20, abs(t1 * r02 - t0 * r12), r02 * r02 + r12 * r12),
    )
    for ra, rb, dist, sq_len in cross_tests:
        if sq_len < 1e-6:
            continue
        inv_len = 1.0 / math.sqrt(sq_len)
        pen = (ra + rb - dist) * inv_len
        if pen <= min_pen:
            return 0.0
        best = min(best, pen)

    return best if math.isfinite(best) else 0.0


# ---------------------------------------------------------------------------
# Convex Brush & Displacement Geometry Extraction
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class BrushFace:
    """One planar convex face polygon of a VMF brush."""

    normal: Vec3
    dist: float
    material: str
    uaxis: str
    vaxis: str
    verts: list[Vec3]
    mins: Vec3
    maxs: Vec3
    area: float
    is_disp: bool = False


@dataclass(slots=True)
class ConvexBrush:
    """Precomputed convex solid representation for fast intersection and support queries."""

    brush_id: str
    label: str
    owner_classname: str  # "worldspawn" or brush entity classname
    is_world: bool
    is_box: bool
    is_solid_visual: bool
    is_clip: bool
    is_skybox: bool
    is_terrain: bool
    has_disp: bool
    planes: list[tuple[Vec3, float]]  # outward unit normal, plane dist (dot(n, p) <= d)
    faces: list[BrushFace]
    verts: list[Vec3]
    mins: Vec3
    maxs: Vec3
    primary_material: str


@dataclass(slots=True)
class DisplacementSurface:
    """Evaluated displacement surface grid from a VMF brush `Side.dispinfo`."""

    brush_id: str
    label: str
    material: str
    power: int
    n_verts: int
    grid: list[list[Vec3]]  # [row][col] -> world Vec3
    outward_normal: Vec3
    mins: Vec3
    maxs: Vec3
    is_upward: bool


def _clip_poly_plane(poly: list[Vec3], normal: Vec3, dist: float, eps: float = 1e-3) -> list[Vec3]:
    """Keep polygon portion where `dot(normal, p) <= dist + eps`."""
    if not poly:
        return []
    out: list[Vec3] = []
    n = len(poly)
    nx, ny, nz = normal
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        da = nx * a[0] + ny * a[1] + nz * a[2] - dist
        db = nx * b[0] + ny * b[1] + nz * b[2] - dist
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


def polygon_area_3d(verts: Sequence[Vec3]) -> float:
    n = len(verts)
    if n < 3:
        return 0.0
    p0 = verts[0]
    sx = sy = sz = 0.0
    for i in range(1, n - 1):
        p1 = verts[i]
        p2 = verts[i + 1]
        ax, ay, az = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        bx, by, bz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        sx += ay * bz - az * by
        sy += az * bx - ax * bz
        sz += ax * by - ay * bx
    return 0.5 * math.sqrt(sx * sx + sy * sy + sz * sz)


def extract_brush_planes_and_faces(
    brush: Brush,
) -> tuple[bool, list[tuple[Vec3, float]], list[BrushFace], list[Vec3], Vec3, Vec3]:
    """Fast-path box extraction + exact general convex polyhedron face builder for a VMF Brush."""
    raw_planes: list[tuple[Vec3, float, Side]] = []
    all_axis_aligned = len(brush.sides) == 6
    for side in brush.sides:
        n = plane_outward_normal(side.p1, side.p2, side.p3)
        mag = v_len(n)
        if not math.isfinite(mag) or mag < 1e-6:
            continue
        un = (n[0] / mag, n[1] / mag, n[2] / mag)
        d = un[0] * side.p1[0] + un[1] * side.p1[1] + un[2] * side.p1[2]
        if not math.isfinite(d):
            continue
        raw_planes.append((un, d, side))
        if all_axis_aligned and max(abs(un[0]), abs(un[1]), abs(un[2])) < 0.99999:
            all_axis_aligned = False

    if len(raw_planes) < 4:
        return False, [], [], [], (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

    # Fast O(6) exact path for axis-aligned rectangular boxes (majority of VMF brushes)
    if all_axis_aligned and len(raw_planes) == 6:
        xmin = ymin = zmin = None
        xmax = ymax = zmax = None
        side_map: dict[str, tuple[Vec3, float, Side]] = {}
        ok_box = True
        for un, d, side in raw_planes:
            ax, ay, az = abs(un[0]), abs(un[1]), abs(un[2])
            if ax >= ay and ax >= az:
                if un[0] > 0:
                    xmax = d
                    side_map["+x"] = ((1.0, 0.0, 0.0), d, side)
                else:
                    xmin = -d
                    side_map["-x"] = ((-1.0, 0.0, 0.0), d, side)
            elif ay >= ax and ay >= az:
                if un[1] > 0:
                    ymax = d
                    side_map["+y"] = ((0.0, 1.0, 0.0), d, side)
                else:
                    ymin = -d
                    side_map["-y"] = ((0.0, -1.0, 0.0), d, side)
            else:
                if un[2] > 0:
                    zmax = d
                    side_map["+z"] = ((0.0, 0.0, 1.0), d, side)
                else:
                    zmin = -d
                    side_map["-z"] = ((0.0, 0.0, -1.0), d, side)
        if (
            len(side_map) == 6
            and xmin is not None
            and xmax is not None
            and ymin is not None
            and ymax is not None
            and zmin is not None
            and zmax is not None
            and xmax > xmin + 1e-4
            and ymax > ymin + 1e-4
            and zmax > zmin + 1e-4
        ):
            x0, x1, y0, y1, z0, z1 = xmin, xmax, ymin, ymax, zmin, zmax
            dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
            # CCW when viewed from outside
            face_quads: dict[str, tuple[list[Vec3], float]] = {
                "+z": ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], dx * dy),
                "-z": ([(x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)], dx * dy),
                "-x": ([(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)], dy * dz),
                "+x": ([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], dy * dz),
                "+y": ([(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)], dx * dz),
                "-y": ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], dx * dz),
            }
            planes: list[tuple[Vec3, float]] = []
            faces: list[BrushFace] = []
            for key in ("+z", "-z", "-x", "+x", "+y", "-y"):
                un, d, side = side_map[key]
                verts, area = face_quads[key]
                fmin = (
                    min(p[0] for p in verts),
                    min(p[1] for p in verts),
                    min(p[2] for p in verts),
                )
                fmax = (
                    max(p[0] for p in verts),
                    max(p[1] for p in verts),
                    max(p[2] for p in verts),
                )
                planes.append((un, d))
                faces.append(
                    BrushFace(
                        normal=un,
                        dist=d,
                        material=side.material,
                        uaxis=side.uaxis,
                        vaxis=side.vaxis,
                        verts=verts,
                        mins=fmin,
                        maxs=fmax,
                        area=area,
                        is_disp=side.dispinfo is not None,
                    )
                )
            box_verts: list[Vec3] = [
                (x0, y0, z0),
                (x1, y0, z0),
                (x1, y1, z0),
                (x0, y1, z0),
                (x0, y0, z1),
                (x1, y0, z1),
                (x1, y1, z1),
                (x0, y1, z1),
            ]
            return True, planes, faces, box_verts, (x0, y0, z0), (x1, y1, z1)
        _ = ok_box

    # General convex polyhedron clipping (wedges, octagons, prisms, oblique brushes)
    extent = 32768.0
    planes = [(un, d) for un, d, _ in raw_planes]
    faces = []
    unique_verts: list[Vec3] = []

    for i, (ni, di, side_i) in enumerate(raw_planes):
        up = (0.0, 0.0, 1.0) if abs(ni[2]) < 0.9 else (1.0, 0.0, 0.0)
        u = v_norm(v_cross(up, ni))
        v = v_norm(v_cross(ni, u))
        ox, oy, oz = ni[0] * di, ni[1] * di, ni[2] * di
        poly: list[Vec3] = [
            (ox + (-u[0] - v[0]) * extent, oy + (-u[1] - v[1]) * extent, oz + (-u[2] - v[2]) * extent),
            (ox + (u[0] - v[0]) * extent, oy + (u[1] - v[1]) * extent, oz + (u[2] - v[2]) * extent),
            (ox + (u[0] + v[0]) * extent, oy + (u[1] + v[1]) * extent, oz + (u[2] + v[2]) * extent),
            (ox + (-u[0] + v[0]) * extent, oy + (-u[1] + v[1]) * extent, oz + (-u[2] + v[2]) * extent),
        ]
        for j, (nj, dj, _) in enumerate(raw_planes):
            if i == j:
                continue
            poly = _clip_poly_plane(poly, nj, dj)
            if len(poly) < 3:
                break

        clean: list[Vec3] = []
        for pt in poly:
            if not clean or v_len(v_sub(pt, clean[-1])) > 0.05:
                clean.append(pt)
        if len(clean) >= 2 and v_len(v_sub(clean[0], clean[-1])) <= 0.05:
            clean.pop()

        if len(clean) >= 3:
            area = polygon_area_3d(clean)
            if area > 1e-3:
                fmin = (min(p[0] for p in clean), min(p[1] for p in clean), min(p[2] for p in clean))
                fmax = (max(p[0] for p in clean), max(p[1] for p in clean), max(p[2] for p in clean))
                faces.append(
                    BrushFace(
                        normal=ni,
                        dist=di,
                        material=side_i.material,
                        uaxis=side_i.uaxis,
                        vaxis=side_i.vaxis,
                        verts=clean,
                        mins=fmin,
                        maxs=fmax,
                        area=area,
                        is_disp=side_i.dispinfo is not None,
                    )
                )
                for pt in clean:
                    if not any(v_len(v_sub(pt, q)) <= 0.1 for q in unique_verts):
                        unique_verts.append(pt)

    if not unique_verts:
        return False, planes, [], [], (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

    bmin = (
        min(p[0] for p in unique_verts),
        min(p[1] for p in unique_verts),
        min(p[2] for p in unique_verts),
    )
    bmax = (
        max(p[0] for p in unique_verts),
        max(p[1] for p in unique_verts),
        max(p[2] for p in unique_verts),
    )
    return False, planes, faces, unique_verts, bmin, bmax


def extract_displacement_surface(
    brush_id: str,
    label: str,
    face: BrushFace,
    disp: DispInfo,
) -> DisplacementSurface | None:
    """Reconstruct the `(2^power + 1)^2` world-space vertex grid for a displacement face."""
    if len(face.verts) != 4:
        return None
    n_verts = (1 << disp.power) + 1
    if len(disp.normals) < n_verts or len(disp.distances) < n_verts:
        return None

    # `face.verts` is CCW when viewed from outside; Source VBSP walks `row` along CW-outside
    # edge `v0 -> v1` starting at `disp.startposition`, and `col` along `v0 -> v3`.
    cw = list(reversed(face.verts))
    sp = disp.startposition
    best_idx = min(range(4), key=lambda k: v_len(v_sub(cw[k], sp)))
    v0 = cw[best_idx]
    v1 = cw[(best_idx + 1) % 4]
    v2 = cw[(best_idx + 2) % 4]
    v3 = cw[(best_idx + 3) % 4]

    out_n = face.normal
    elev = float(disp.elevation)
    grid: list[list[Vec3]] = []
    min_x = min_y = min_z = math.inf
    max_x = max_y = max_z = -math.inf
    denom = float(n_verts - 1)

    for r in range(n_verts):
        fr = r / denom
        row_pts: list[Vec3] = []
        n_row = disp.normals[r]
        d_row = disp.distances[r]
        # Edge v0->v1 at fr and v3->v2 at fr
        a_x = v0[0] + (v1[0] - v0[0]) * fr
        a_y = v0[1] + (v1[1] - v0[1]) * fr
        a_z = v0[2] + (v1[2] - v0[2]) * fr
        b_x = v3[0] + (v2[0] - v3[0]) * fr
        b_y = v3[1] + (v2[1] - v3[1]) * fr
        b_z = v3[2] + (v2[2] - v3[2]) * fr
        for c in range(n_verts):
            fc = c / denom
            bx = a_x + (b_x - a_x) * fc
            by = a_y + (b_y - a_y) * fc
            bz = a_z + (b_z - a_z) * fc
            dn = n_row[c]
            dd = d_row[c]
            wx = bx + dn[0] * dd + out_n[0] * elev
            wy = by + dn[1] * dd + out_n[1] * elev
            wz = bz + dn[2] * dd + out_n[2] * elev
            min_x = min(min_x, wx)
            max_x = max(max_x, wx)
            min_y = min(min_y, wy)
            max_y = max(max_y, wy)
            min_z = min(min_z, wz)
            max_z = max(max_z, wz)
            row_pts.append((wx, wy, wz))
        grid.append(row_pts)

    return DisplacementSurface(
        brush_id=brush_id,
        label=label,
        material=face.material,
        power=disp.power,
        n_verts=n_verts,
        grid=grid,
        outward_normal=out_n,
        mins=(min_x, min_y, min_z),
        maxs=(max_x, max_y, max_z),
        is_upward=out_n[2] > 0.5,
    )


def disp_height_at(disp: DisplacementSurface, x: float, y: float) -> float | None:
    """Return exact interpolated surface Z on an upward displacement at `(x, y)` (or `None` if outside)."""
    if not disp.is_upward:
        return None
    if x < disp.mins[0] - 0.5 or x > disp.maxs[0] + 0.5 or y < disp.mins[1] - 0.5 or y > disp.maxs[1] + 0.5:
        return None

    grid = disp.grid
    n = disp.n_verts
    best_z: float | None = None
    # Check each quad cell whose XY bounds contain (x, y) via 2 triangles
    for r in range(n - 1):
        row0 = grid[r]
        row1 = grid[r + 1]
        for c in range(n - 1):
            p00 = row0[c]
            p10 = row1[c]
            p11 = row1[c + 1]
            p01 = row0[c + 1]
            qmin_x = min(p00[0], p10[0], p11[0], p01[0])
            qmax_x = max(p00[0], p10[0], p11[0], p01[0])
            if x < qmin_x - 0.1 or x > qmax_x + 0.1:
                continue
            qmin_y = min(p00[1], p10[1], p11[1], p01[1])
            qmax_y = max(p00[1], p10[1], p11[1], p01[1])
            if y < qmin_y - 0.1 or y > qmax_y + 0.1:
                continue
            tris = ((p00, p10, p11), (p00, p11, p01)) if ((r + c) & 1) == 0 else ((p00, p10, p01), (p01, p10, p11))
            for ta, tb, tc in tris:
                z = _point_in_tri_xy_z(x, y, ta, tb, tc)
                if z is not None and (best_z is None or z > best_z):
                    best_z = z
    return best_z


def _point_in_tri_xy_z(x: float, y: float, a: Vec3, b: Vec3, c: Vec3) -> float | None:
    v0x, v0y = b[0] - a[0], b[1] - a[1]
    v1x, v1y = c[0] - a[0], c[1] - a[1]
    denom = v0x * v1y - v1x * v0y
    if abs(denom) < 1e-8:
        return None
    px, py = x - a[0], y - a[1]
    inv = 1.0 / denom
    u = (px * v1y - v1x * py) * inv
    v = (v0x * py - px * v0y) * inv
    if u >= -1e-4 and v >= -1e-4 and (u + v) <= 1.0 + 1e-4:
        return a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])
    return None


# ---------------------------------------------------------------------------
# Local-space Binary AABB Tree (BVH) for Triangle Meshes
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class BVHNode:
    min_x: float
    min_y: float
    min_z: float
    max_x: float
    max_y: float
    max_z: float
    left: int  # child index, or -1 for leaf
    right: int  # child index, or -1 for leaf
    start: int  # start offset in ordered tri_indices (leaf only)
    count: int  # number of triangles (leaf only)


class LocalBVH:
    """Compact binary AABB hierarchy built once per unique prop `.mdl` mesh in local space."""

    __slots__ = ("nodes", "tri_bounds", "tri_order", "tris", "verts")

    def __init__(
        self,
        verts: list[Vec3],
        tris: list[tuple[int, int, int]],
        *,
        leaf_size: int = 8,
    ) -> None:
        self.verts = verts
        self.tris = tris
        n_tris = len(tris)
        self.tri_order: list[int] = list(range(n_tris))
        self.nodes: list[BVHNode] = []

        # Precompute per-triangle AABB & centroid
        tri_bounds: list[tuple[float, float, float, float, float, float]] = []
        centroids: list[tuple[float, float, float]] = []
        for i0, i1, i2 in tris:
            a = verts[i0]
            b = verts[i1]
            c = verts[i2]
            x0 = min(b[0], a[0])
            x0 = min(x0, c[0])
            x1 = max(b[0], a[0])
            x1 = max(x1, c[0])
            y0 = min(b[1], a[1])
            y0 = min(y0, c[1])
            y1 = max(b[1], a[1])
            y1 = max(y1, c[1])
            z0 = min(b[2], a[2])
            z0 = min(z0, c[2])
            z1 = max(b[2], a[2])
            z1 = max(z1, c[2])
            tri_bounds.append((x0, y0, z0, x1, y1, z1))
            centroids.append(((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5))
        self.tri_bounds = tri_bounds

        if n_tris > 0:
            self._build(0, n_tris, centroids, leaf_size)

    def _build(
        self,
        start: int,
        end: int,
        centroids: list[tuple[float, float, float]],
        leaf_size: int,
    ) -> int:
        tri_bounds = self.tri_bounds
        order = self.tri_order
        min_x = min_y = min_z = math.inf
        max_x = max_y = max_z = -math.inf
        cmin_x = cmin_y = cmin_z = math.inf
        cmax_x = cmax_y = cmax_z = -math.inf

        for idx in range(start, end):
            ti = order[idx]
            x0, y0, z0, x1, y1, z1 = tri_bounds[ti]
            min_x = min(min_x, x0)
            min_y = min(min_y, y0)
            min_z = min(min_z, z0)
            max_x = max(max_x, x1)
            max_y = max(max_y, y1)
            max_z = max(max_z, z1)
            cx, cy, cz = centroids[ti]
            cmin_x = min(cmin_x, cx)
            cmax_x = max(cmax_x, cx)
            cmin_y = min(cmin_y, cy)
            cmax_y = max(cmax_y, cy)
            cmin_z = min(cmin_z, cz)
            cmax_z = max(cmax_z, cz)

        node_idx = len(self.nodes)
        count = end - start
        dx = cmax_x - cmin_x
        dy = cmax_y - cmin_y
        dz = cmax_z - cmin_z
        if count <= leaf_size or (dx < 1e-4 and dy < 1e-4 and dz < 1e-4):
            self.nodes.append(BVHNode(min_x, min_y, min_z, max_x, max_y, max_z, -1, -1, start, count))
            return node_idx

        axis = 0 if (dx >= dy and dx >= dz) else (1 if dy >= dz else 2)
        sub = order[start:end]
        sub.sort(key=lambda ti: centroids[ti][axis])
        order[start:end] = sub
        mid = start + (count >> 1)

        self.nodes.append(BVHNode(min_x, min_y, min_z, max_x, max_y, max_z, -1, -1, 0, 0))
        left_idx = self._build(start, mid, centroids, leaf_size)
        right_idx = self._build(mid, end, centroids, leaf_size)
        node = self.nodes[node_idx]
        node.left = left_idx
        node.right = right_idx
        return node_idx


# ---------------------------------------------------------------------------
# Strict Non-Coplanar Triangle-Triangle Piercing Test (Möller)
# ---------------------------------------------------------------------------


def tri_tri_pierce(
    a0: Vec3,
    a1: Vec3,
    a2: Vec3,
    b0: Vec3,
    b1: Vec3,
    b2: Vec3,
    plane_eps: float,
    seg_eps: float,
) -> tuple[Vec3, float, float] | None:
    """Test whether two triangles strictly pierce each other (ignoring surface-touching / coplanar).

    Returns `(midpoint, segment_length, penetration_depth)` in the triangles' coordinate space,
    or `None` if disjoint, coplanar, or merely touching at a face/edge/vertex.
    """
    # Plane of B
    eb1x, eb1y, eb1z = b1[0] - b0[0], b1[1] - b0[1], b1[2] - b0[2]
    eb2x, eb2y, eb2z = b2[0] - b0[0], b2[1] - b0[1], b2[2] - b0[2]
    n2x = eb1y * eb2z - eb1z * eb2y
    n2y = eb1z * eb2x - eb1x * eb2z
    n2z = eb1x * eb2y - eb1y * eb2x
    l2 = math.sqrt(n2x * n2x + n2y * n2y + n2z * n2z)
    if l2 < 1e-6:
        return None
    inv2 = 1.0 / l2
    n2x *= inv2
    n2y *= inv2
    n2z *= inv2
    d2 = n2x * b0[0] + n2y * b0[1] + n2z * b0[2]

    da0 = n2x * a0[0] + n2y * a0[1] + n2z * a0[2] - d2
    da1 = n2x * a1[0] + n2y * a1[1] + n2z * a1[2] - d2
    da2 = n2x * a2[0] + n2y * a2[1] + n2z * a2[2] - d2
    min_da = min(da1, da0)
    min_da = min(min_da, da2)
    max_da = max(da1, da0)
    max_da = max(max_da, da2)
    if min_da >= -plane_eps or max_da <= plane_eps:
        return None

    # Plane of A
    ea1x, ea1y, ea1z = a1[0] - a0[0], a1[1] - a0[1], a1[2] - a0[2]
    ea2x, ea2y, ea2z = a2[0] - a0[0], a2[1] - a0[1], a2[2] - a0[2]
    n1x = ea1y * ea2z - ea1z * ea2y
    n1y = ea1z * ea2x - ea1x * ea2z
    n1z = ea1x * ea2y - ea1y * ea2x
    l1 = math.sqrt(n1x * n1x + n1y * n1y + n1z * n1z)
    if l1 < 1e-6:
        return None
    inv1 = 1.0 / l1
    n1x *= inv1
    n1y *= inv1
    n1z *= inv1
    d1 = n1x * a0[0] + n1y * a0[1] + n1z * a0[2]

    db0 = n1x * b0[0] + n1y * b0[1] + n1z * b0[2] - d1
    db1 = n1x * b1[0] + n1y * b1[1] + n1z * b1[2] - d1
    db2 = n1x * b2[0] + n1y * b2[1] + n1z * b2[2] - d1
    min_db = min(db1, db0)
    min_db = min(min_db, db2)
    max_db = max(db1, db0)
    max_db = max(max_db, db2)
    if min_db >= -plane_eps or max_db <= plane_eps:
        return None

    # Intersection line direction D = n1 x n2
    dx = n1y * n2z - n1z * n2y
    dy = n1z * n2x - n1x * n2z
    dz = n1x * n2y - n1y * n2x
    ld = math.sqrt(dx * dx + dy * dy + dz * dz)
    if ld < 1e-6:
        return None
    invd = 1.0 / ld
    dx *= invd
    dy *= invd
    dz *= invd

    # Compute the 2 crossing points of triangle A against plane B
    seg_a = _tri_plane_segment(a0, a1, a2, da0, da1, da2)
    if seg_a is None:
        return None
    p0, p1 = seg_a
    seg_b = _tri_plane_segment(b0, b1, b2, db0, db1, db2)
    if seg_b is None:
        return None
    q0, q1 = seg_b

    tp0 = dx * p0[0] + dy * p0[1] + dz * p0[2]
    tp1 = dx * p1[0] + dy * p1[1] + dz * p1[2]
    if tp0 > tp1:
        tp0, tp1 = tp1, tp0
        p0, p1 = p1, p0

    tq0 = dx * q0[0] + dy * q0[1] + dz * q0[2]
    tq1 = dx * q1[0] + dy * q1[1] + dz * q1[2]
    if tq0 > tq1:
        tq0, tq1 = tq1, tq0

    lo = max(tq0, tp0)
    hi = min(tq1, tp1)
    seg_len = hi - lo
    if seg_len <= seg_eps:
        return None

    # Midpoint along p0->p1
    span = tp1 - tp0
    if span > 1e-9:
        frac = ((lo + hi) * 0.5 - tp0) / span
        mid = (
            p0[0] + (p1[0] - p0[0]) * frac,
            p0[1] + (p1[1] - p0[1]) * frac,
            p0[2] + (p1[2] - p0[2]) * frac,
        )
    else:
        mid = ((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5, (p0[2] + p1[2]) * 0.5)

    depth_a = min(max_da, -min_da)
    depth_b = min(max_db, -min_db)
    depth = min(depth_b, depth_a)
    return mid, seg_len, depth


def _tri_plane_segment(
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    d0: float,
    d1: float,
    d2: float,
) -> tuple[Vec3, Vec3] | None:
    """Return the 2 intersection points where a strictly straddling triangle crosses a plane."""
    pts: list[Vec3] = []
    vs = (v0, v1, v2)
    ds = (d0, d1, d2)
    for i in range(3):
        j = (i + 1) % 3
        di = ds[i]
        dj = ds[j]
        if di == 0.0:
            pts.append(vs[i])
        elif (di < 0.0 and dj > 0.0) or (di > 0.0 and dj < 0.0):
            t = di / (di - dj)
            vi = vs[i]
            vj = vs[j]
            pts.append((vi[0] + (vj[0] - vi[0]) * t, vi[1] + (vj[1] - vi[1]) * t, vi[2] + (vj[2] - vi[2]) * t))
    if len(pts) < 2:
        return None
    return pts[0], pts[-1]


# ---------------------------------------------------------------------------
# Ray vs BVH (for point-in-mesh engulfment & prop-on-prop vertical support)
# ---------------------------------------------------------------------------


def _ray_aabb(
    ox: float,
    oy: float,
    oz: float,
    inv_dx: float,
    inv_dy: float,
    inv_dz: float,
    min_x: float,
    min_y: float,
    min_z: float,
    max_x: float,
    max_y: float,
    max_z: float,
    t_max: float,
) -> bool:
    t1 = (min_x - ox) * inv_dx
    t2 = (max_x - ox) * inv_dx
    tmin = min(t2, t1)
    tmax = max(t1, t2)

    t1 = (min_y - oy) * inv_dy
    t2 = (max_y - oy) * inv_dy
    if t1 < t2:
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
    else:
        tmin = max(tmin, t2)
        tmax = min(tmax, t1)
    if tmax < tmin:
        return False

    t1 = (min_z - oz) * inv_dz
    t2 = (max_z - oz) * inv_dz
    if t1 < t2:
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
    else:
        tmin = max(tmin, t2)
        tmax = min(tmax, t1)
    return tmax >= max(0.0, tmin) and tmin <= t_max


def _ray_tri_mt(
    ox: float,
    oy: float,
    oz: float,
    dx: float,
    dy: float,
    dz: float,
    a: Vec3,
    b: Vec3,
    c: Vec3,
    t_max: float,
) -> float | None:
    """Möller-Trumbore ray-triangle intersection returning `t` in `(1e-4, t_max)` or `None`."""
    e1x, e1y, e1z = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    e2x, e2y, e2z = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    px = dy * e2z - dz * e2y
    py = dz * e2x - dx * e2z
    pz = dx * e2y - dy * e2x
    det = e1x * px + e1y * py + e1z * pz
    if -1e-8 < det < 1e-8:
        return None
    inv_det = 1.0 / det
    tx, ty, tz = ox - a[0], oy - a[1], oz - a[2]
    u = (tx * px + ty * py + tz * pz) * inv_det
    if u < 0.0 or u > 1.0:
        return None
    qx = ty * e1z - tz * e1y
    qy = tz * e1x - tx * e1z
    qz = tx * e1y - ty * e1x
    v = (dx * qx + dy * qy + dz * qz) * inv_det
    if v < 0.0 or u + v > 1.0:
        return None
    t = (e2x * qx + e2y * qy + e2z * qz) * inv_det
    if 1e-4 < t < t_max:
        return t
    return None


def point_inside_bvh_mesh(bvh: LocalBVH, pt: Vec3) -> bool:
    """Robust 3-ray parity test determining whether `pt` lies inside a closed local mesh BVH."""
    if not bvh.nodes:
        return False
    root = bvh.nodes[0]
    ox, oy, oz = pt
    if (
        ox <= root.min_x + 1e-3
        or ox >= root.max_x - 1e-3
        or oy <= root.min_y + 1e-3
        or oy >= root.max_y - 1e-3
        or oz <= root.min_z + 1e-3
        or oz >= root.max_z - 1e-3
    ):
        return False

    # Use 3 slightly jittered non-axis-aligned directions to avoid grazing shared edges/vertices
    dirs = (
        (0.9961947, 0.0616284, 0.0616284),
        (0.0523360, 0.9961947, 0.0697565),
        (0.0616284, 0.0523360, 0.9967258),
    )
    odd_votes = 0
    nodes = bvh.nodes
    tris = bvh.tris
    verts = bvh.verts
    order = bvh.tri_order

    for dx, dy, dz in dirs:
        inv_dx, inv_dy, inv_dz = 1.0 / dx, 1.0 / dy, 1.0 / dz
        hits = 0
        stack = [0]
        while stack:
            n = nodes[stack.pop()]
            if not _ray_aabb(
                ox, oy, oz, inv_dx, inv_dy, inv_dz, n.min_x, n.min_y, n.min_z, n.max_x, n.max_y, n.max_z, 1e9
            ):
                continue
            if n.left < 0:
                for k in range(n.start, n.start + n.count):
                    i0, i1, i2 = tris[order[k]]
                    if _ray_tri_mt(ox, oy, oz, dx, dy, dz, verts[i0], verts[i1], verts[i2], 1e9) is not None:
                        hits += 1
            else:
                stack.append(n.left)
                stack.append(n.right)
        if hits & 1:
            odd_votes += 1
    return odd_votes >= 2


def ray_hit_bvh_nearest(bvh: LocalBVH, origin_l: Vec3, dir_l: Vec3, max_t: float) -> float | None:
    """Return nearest hit distance `t` in `(1e-4, max_t)` along a local-space ray, or `None`."""
    if not bvh.nodes:
        return None
    ox, oy, oz = origin_l
    dx, dy, dz = dir_l
    inv_dx = 1.0 / dx if abs(dx) > 1e-12 else 1e18
    inv_dy = 1.0 / dy if abs(dy) > 1e-12 else 1e18
    inv_dz = 1.0 / dz if abs(dz) > 1e-12 else 1e18
    best = max_t
    hit = False
    nodes = bvh.nodes
    tris = bvh.tris
    verts = bvh.verts
    order = bvh.tri_order
    stack = [0]
    while stack:
        n = nodes[stack.pop()]
        if not _ray_aabb(
            ox, oy, oz, inv_dx, inv_dy, inv_dz, n.min_x, n.min_y, n.min_z, n.max_x, n.max_y, n.max_z, best
        ):
            continue
        if n.left < 0:
            for k in range(n.start, n.start + n.count):
                i0, i1, i2 = tris[order[k]]
                t = _ray_tri_mt(ox, oy, oz, dx, dy, dz, verts[i0], verts[i1], verts[i2], best)
                if t is not None and t < best:
                    best = t
                    hit = True
        else:
            stack.append(n.left)
            stack.append(n.right)
    return best if hit else None


# ---------------------------------------------------------------------------
# Dual BVH Exact Mesh vs Rotated/Scaled Mesh Intersection
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class MeshMeshHit:
    """Result of an exact narrow-phase triangle mesh vs mesh intersection test."""

    piercing_pairs: int
    total_seg_len: float
    max_seg_len: float
    max_depth: float
    overlap_span: float
    centroid_world: Vec3
    engulfed: bool = False


def intersect_mesh_mesh(
    bvh_a: LocalBVH,
    rot_a: Mat3,
    scale_a: float,
    org_a: Vec3,
    bvh_b: LocalBVH,
    rot_b: Mat3,
    scale_b: float,
    org_b: Vec3,
    *,
    plane_eps_world: float = 0.75,
    seg_eps_world: float = 1.0,
    max_hits: int = 64,
    check_engulfment: bool = True,
) -> MeshMeshHit | None:
    """Exact Dual-BVH mesh-vs-mesh piercing intersection in A's local space.

    Transforms B's nodes/triangles into A's local space via relative affine transform
    `p_in_A = M_rel @ p_in_B + t_rel` where `M_rel = (scale_b / scale_a) * (R_a^T @ R_b)`.
    """
    if not bvh_a.nodes or not bvh_b.nodes:
        return None

    inv_sa = 1.0 / scale_a
    rel_s = scale_b * inv_sa
    r_at = mat3_T(rot_a)
    m_rel = mat3_scale(mat3_mul(r_at, rot_b), rel_s)
    t_rel = v_scale(mat3_vec(r_at, v_sub(org_b, org_a)), inv_sa)

    m00, m01, m02 = m_rel[0]
    m10, m11, m12 = m_rel[1]
    m20, m21, m22 = m_rel[2]
    am00, am01, am02 = abs(m00), abs(m01), abs(m02)
    am10, am11, am12 = abs(m10), abs(m11), abs(m12)
    am20, am21, am22 = abs(m20), abs(m21), abs(m22)
    tx, ty, tz = t_rel

    plane_eps_l = plane_eps_world * inv_sa
    seg_eps_l = seg_eps_world * inv_sa

    nodes_a = bvh_a.nodes
    nodes_b = bvh_b.nodes
    verts_a = bvh_a.verts
    tris_a = bvh_a.tris
    order_a = bvh_a.tri_order
    tbounds_a = bvh_a.tri_bounds

    verts_b = bvh_b.verts
    tris_b = bvh_b.tris
    order_b = bvh_b.tri_order

    # Cache B node AABBs projected into A's local space
    b_proj_cache: dict[int, tuple[float, float, float, float, float, float]] = {}

    def _b_node_aabb_in_a(nb_idx: int) -> tuple[float, float, float, float, float, float]:
        cached = b_proj_cache.get(nb_idx)
        if cached is not None:
            return cached
        nb = nodes_b[nb_idx]
        cx = (nb.min_x + nb.max_x) * 0.5
        cy = (nb.min_y + nb.max_y) * 0.5
        cz = (nb.min_z + nb.max_z) * 0.5
        hx = (nb.max_x - nb.min_x) * 0.5
        hy = (nb.max_y - nb.min_y) * 0.5
        hz = (nb.max_z - nb.min_z) * 0.5
        ncx = m00 * cx + m01 * cy + m02 * cz + tx
        ncy = m10 * cx + m11 * cy + m12 * cz + ty
        ncz = m20 * cx + m21 * cy + m22 * cz + tz
        nhx = am00 * hx + am01 * hy + am02 * hz
        nhy = am10 * hx + am11 * hy + am12 * hz
        nhz = am20 * hx + am21 * hy + am22 * hz
        res = (ncx - nhx, ncy - nhy, ncz - nhz, ncx + nhx, ncy + nhy, ncz + nhz)
        b_proj_cache[nb_idx] = res
        return res

    # Cache transformed vertices of B on demand
    vb_in_a_cache: dict[int, Vec3] = {}

    def _vb_in_a(vi: int) -> Vec3:
        cached = vb_in_a_cache.get(vi)
        if cached is not None:
            return cached
        p = verts_b[vi]
        res = (
            m00 * p[0] + m01 * p[1] + m02 * p[2] + tx,
            m10 * p[0] + m11 * p[1] + m12 * p[2] + ty,
            m20 * p[0] + m21 * p[1] + m22 * p[2] + tz,
        )
        vb_in_a_cache[vi] = res
        return res

    piercing_pairs = 0
    total_seg_len = 0.0
    max_seg_len = 0.0
    max_depth = 0.0
    sum_x = sum_y = sum_z = 0.0
    hit_min_x = hit_min_y = hit_min_z = math.inf
    hit_max_x = hit_max_y = hit_max_z = -math.inf

    stack: list[tuple[int, int]] = [(0, 0)]
    while stack:
        ia, ib = stack.pop()
        na = nodes_a[ia]
        bx0, by0, bz0, bx1, by1, bz1 = _b_node_aabb_in_a(ib)
        if (
            na.max_x <= bx0 + plane_eps_l
            or na.min_x >= bx1 - plane_eps_l
            or na.max_y <= by0 + plane_eps_l
            or na.min_y >= by1 - plane_eps_l
            or na.max_z <= bz0 + plane_eps_l
            or na.min_z >= bz1 - plane_eps_l
        ):
            continue

        nb = nodes_b[ib]
        a_leaf = na.left < 0
        b_leaf = nb.left < 0

        if a_leaf and b_leaf:
            # Test leaf triangles of A against leaf triangles of B
            b_leaf_tris: list[tuple[Vec3, Vec3, Vec3, float, float, float, float, float, float]] = []
            for kb in range(nb.start, nb.start + nb.count):
                j0, j1, j2 = tris_b[order_b[kb]]
                p0 = _vb_in_a(j0)
                p1 = _vb_in_a(j1)
                p2 = _vb_in_a(j2)
                tx0 = min(p0[0], p1[0], p2[0])
                tx1 = max(p0[0], p1[0], p2[0])
                if tx1 <= na.min_x + plane_eps_l or tx0 >= na.max_x - plane_eps_l:
                    continue
                ty0 = min(p0[1], p1[1], p2[1])
                ty1 = max(p0[1], p1[1], p2[1])
                if ty1 <= na.min_y + plane_eps_l or ty0 >= na.max_y - plane_eps_l:
                    continue
                tz0 = min(p0[2], p1[2], p2[2])
                tz1 = max(p0[2], p1[2], p2[2])
                if tz1 <= na.min_z + plane_eps_l or tz0 >= na.max_z - plane_eps_l:
                    continue
                b_leaf_tris.append((p0, p1, p2, tx0, ty0, tz0, tx1, ty1, tz1))

            if not b_leaf_tris:
                continue

            for ka in range(na.start, na.start + na.count):
                ta_idx = order_a[ka]
                ax0, ay0, az0, ax1, ay1, az1 = tbounds_a[ta_idx]
                if (
                    ax1 <= bx0 + plane_eps_l
                    or ax0 >= bx1 - plane_eps_l
                    or ay1 <= by0 + plane_eps_l
                    or ay0 >= by1 - plane_eps_l
                    or az1 <= bz0 + plane_eps_l
                    or az0 >= bz1 - plane_eps_l
                ):
                    continue
                i0, i1, i2 = tris_a[ta_idx]
                a0, a1, a2 = verts_a[i0], verts_a[i1], verts_a[i2]
                for b0, b1, b2, tx0, ty0, tz0, tx1, ty1, tz1 in b_leaf_tris:
                    if (
                        ax1 <= tx0 + plane_eps_l
                        or ax0 >= tx1 - plane_eps_l
                        or ay1 <= ty0 + plane_eps_l
                        or ay0 >= ty1 - plane_eps_l
                        or az1 <= tz0 + plane_eps_l
                        or az0 >= tz1 - plane_eps_l
                    ):
                        continue
                    hit = tri_tri_pierce(a0, a1, a2, b0, b1, b2, plane_eps_l, seg_eps_l)
                    if hit is not None:
                        mid_l, slen_l, depth_l = hit
                        slen_w = slen_l * scale_a
                        depth_w = depth_l * scale_a
                        piercing_pairs += 1
                        total_seg_len += slen_w
                        max_seg_len = max(max_seg_len, slen_w)
                        max_depth = max(max_depth, depth_w)
                        sum_x += mid_l[0]
                        sum_y += mid_l[1]
                        sum_z += mid_l[2]
                        hit_min_x = min(hit_min_x, mid_l[0])
                        hit_max_x = max(hit_max_x, mid_l[0])
                        hit_min_y = min(hit_min_y, mid_l[1])
                        hit_max_y = max(hit_max_y, mid_l[1])
                        hit_min_z = min(hit_min_z, mid_l[2])
                        hit_max_z = max(hit_max_z, mid_l[2])
                        if piercing_pairs >= max_hits:
                            stack.clear()
                            break
                if piercing_pairs >= max_hits:
                    break
        elif a_leaf:
            stack.append((ia, nb.left))
            stack.append((ia, nb.right))
        elif b_leaf:
            stack.append((na.left, ib))
            stack.append((na.right, ib))
        else:
            # Descend the larger node in A's space
            vol_a = (na.max_x - na.min_x) + (na.max_y - na.min_y) + (na.max_z - na.min_z)
            vol_b = (bx1 - bx0) + (by1 - by0) + (bz1 - bz0)
            if vol_a >= vol_b:
                stack.append((na.left, ib))
                stack.append((na.right, ib))
            else:
                stack.append((ia, nb.left))
                stack.append((ia, nb.right))

    if piercing_pairs > 0:
        inv_c = 1.0 / piercing_pairs
        centroid_l = (sum_x * inv_c, sum_y * inv_c, sum_z * inv_c)
        centroid_w = transform_point(rot_a, scale_a, org_a, centroid_l)
        span_l = math.sqrt((hit_max_x - hit_min_x) ** 2 + (hit_max_y - hit_min_y) ** 2 + (hit_max_z - hit_min_z) ** 2)
        overlap_span = max(max_seg_len, span_l * scale_a)
        return MeshMeshHit(
            piercing_pairs=piercing_pairs,
            total_seg_len=total_seg_len,
            max_seg_len=max_seg_len,
            max_depth=max_depth,
            overlap_span=overlap_span,
            centroid_world=centroid_w,
            engulfed=False,
        )

    # Engulfment fallback: zero surface crossings can occur if one closed mesh lies completely inside the other
    if check_engulfment:
        ra = nodes_a[0]
        rb_a = _b_node_aabb_in_a(0)
        # Check if B is mostly inside A's root AABB
        if (
            rb_a[0] > ra.min_x + plane_eps_l
            and rb_a[3] < ra.max_x - plane_eps_l
            and rb_a[1] > ra.min_y + plane_eps_l
            and rb_a[4] < ra.max_y - plane_eps_l
            and rb_a[2] > ra.min_z + plane_eps_l
            and rb_a[5] < ra.max_z - plane_eps_l
        ):
            step = max(1, len(verts_b) // 7)
            sample_ids = list(range(0, len(verts_b), step))[:7]
            inside_pts = [_vb_in_a(vi) for vi in sample_ids]
            in_cnt = sum(1 for pt in inside_pts if point_inside_bvh_mesh(bvh_a, pt))
            if in_cnt >= max(2, len(inside_pts) // 2):
                cx = sum(p[0] for p in inside_pts) / len(inside_pts)
                cy = sum(p[1] for p in inside_pts) / len(inside_pts)
                cz = sum(p[2] for p in inside_pts) / len(inside_pts)
                span_w = (
                    math.sqrt((rb_a[3] - rb_a[0]) ** 2 + (rb_a[4] - rb_a[1]) ** 2 + (rb_a[5] - rb_a[2]) ** 2) * scale_a
                )
                depth_w = min(rb_a[3] - rb_a[0], rb_a[4] - rb_a[1], rb_a[5] - rb_a[2]) * 0.5 * scale_a
                return MeshMeshHit(
                    piercing_pairs=0,
                    total_seg_len=span_w,
                    max_seg_len=span_w,
                    max_depth=max(depth_w, 4.0),
                    overlap_span=span_w,
                    centroid_world=transform_point(rot_a, scale_a, org_a, (cx, cy, cz)),
                    engulfed=True,
                )

        # Symmetric check: A completely inside B's root AABB
        inv_sb = 1.0 / scale_b
        r_bt = mat3_T(rot_b)
        m_a_to_b = mat3_scale(mat3_mul(r_bt, rot_a), scale_a * inv_sb)
        t_a_to_b = v_scale(mat3_vec(r_bt, v_sub(org_a, org_b)), inv_sb)
        rb = nodes_b[0]
        # Project A's root AABB into B's space
        acx, acy, acz = (ra.min_x + ra.max_x) * 0.5, (ra.min_y + ra.max_y) * 0.5, (ra.min_z + ra.max_z) * 0.5
        ahx, ahy, ahz = (ra.max_x - ra.min_x) * 0.5, (ra.max_y - ra.min_y) * 0.5, (ra.max_z - ra.min_z) * 0.5
        bcx = m_a_to_b[0][0] * acx + m_a_to_b[0][1] * acy + m_a_to_b[0][2] * acz + t_a_to_b[0]
        bcy = m_a_to_b[1][0] * acx + m_a_to_b[1][1] * acy + m_a_to_b[1][2] * acz + t_a_to_b[1]
        bcz = m_a_to_b[2][0] * acx + m_a_to_b[2][1] * acy + m_a_to_b[2][2] * acz + t_a_to_b[2]
        bhx = abs(m_a_to_b[0][0]) * ahx + abs(m_a_to_b[0][1]) * ahy + abs(m_a_to_b[0][2]) * ahz
        bhy = abs(m_a_to_b[1][0]) * ahx + abs(m_a_to_b[1][1]) * ahy + abs(m_a_to_b[1][2]) * ahz
        bhz = abs(m_a_to_b[2][0]) * ahx + abs(m_a_to_b[2][1]) * ahy + abs(m_a_to_b[2][2]) * ahz
        pe_b = plane_eps_world * inv_sb
        if (
            bcx - bhx > rb.min_x + pe_b
            and bcx + bhx < rb.max_x - pe_b
            and bcy - bhy > rb.min_y + pe_b
            and bcy + bhy < rb.max_y - pe_b
            and bcz - bhz > rb.min_z + pe_b
            and bcz + bhz < rb.max_z - pe_b
        ):
            step = max(1, len(verts_a) // 7)
            sample_ids = list(range(0, len(verts_a), step))[:7]
            pts_in_b = [
                (
                    m_a_to_b[0][0] * verts_a[vi][0]
                    + m_a_to_b[0][1] * verts_a[vi][1]
                    + m_a_to_b[0][2] * verts_a[vi][2]
                    + t_a_to_b[0],
                    m_a_to_b[1][0] * verts_a[vi][0]
                    + m_a_to_b[1][1] * verts_a[vi][1]
                    + m_a_to_b[1][2] * verts_a[vi][2]
                    + t_a_to_b[1],
                    m_a_to_b[2][0] * verts_a[vi][0]
                    + m_a_to_b[2][1] * verts_a[vi][1]
                    + m_a_to_b[2][2] * verts_a[vi][2]
                    + t_a_to_b[2],
                )
                for vi in sample_ids
            ]
            in_cnt = sum(1 for pt in pts_in_b if point_inside_bvh_mesh(bvh_b, pt))
            if in_cnt >= max(2, len(pts_in_b) // 2):
                span_w = math.sqrt((2 * ahx) ** 2 + (2 * ahy) ** 2 + (2 * ahz) ** 2) * scale_a
                depth_w = min(ahx, ahy, ahz) * scale_a
                return MeshMeshHit(
                    piercing_pairs=0,
                    total_seg_len=span_w,
                    max_seg_len=span_w,
                    max_depth=max(depth_w, 4.0),
                    overlap_span=span_w,
                    centroid_world=transform_point(rot_a, scale_a, org_a, (acx, acy, acz)),
                    engulfed=True,
                )

    return None


# ---------------------------------------------------------------------------
# Exact Prop Mesh vs Convex Brush Half-Space Intersection
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class MeshBrushHit:
    """Result of an exact prop triangle-mesh vs convex brush intersection test."""

    inside_tri_count: int
    inside_tri_fraction: float
    inside_area_hu2: float
    inside_area_fraction: float
    max_depth_hu: float
    centroid_world: Vec3
    brush_engulfed_in_prop: bool = False


def obb_intersects_brush(obb: OBB, brush: ConvexBrush, margin: float = 0.0) -> float:
    """Quick mid-phase OBB vs convex brush SAT test.

    Returns an upper-bound penetration depth (> `margin`), or `0.0` if separated / merely touching.
    """
    cx, cy, cz = obb.center
    hx, hy, hz = obb.half_extents
    u, v, w = obb.axes
    min_pen = math.inf

    # Test against every outward plane of the convex brush
    for n, d in brush.planes:
        nx, ny, nz = n
        r = (
            abs(nx * u[0] + ny * u[1] + nz * u[2]) * hx
            + abs(nx * v[0] + ny * v[1] + nz * v[2]) * hy
            + abs(nx * w[0] + ny * w[1] + nz * w[2]) * hz
        )
        dist = nx * cx + ny * cy + nz * cz - d
        pen = r - dist
        if pen <= margin:
            return 0.0
        min_pen = min(min_pen, pen)

    # Test against the 3 OBB axes using exact brush vertices
    if brush.verts:
        for axis, half in ((u, hx), (v, hy), (w, hz)):
            ax, ay, az = axis
            c_proj = ax * cx + ay * cy + az * cz
            b_min = math.inf
            b_max = -math.inf
            for pt in brush.verts:
                p = ax * pt[0] + ay * pt[1] + az * pt[2]
                b_min = min(b_min, p)
                b_max = max(b_max, p)
            pen = min(c_proj + half, b_max) - max(c_proj - half, b_min)
            if pen <= margin:
                return 0.0
            min_pen = min(min_pen, pen)

    return min_pen if math.isfinite(min_pen) else 0.0


def intersect_mesh_brush(
    bvh: LocalBVH,
    total_mesh_area_local: float,
    rot: Mat3,
    scale: float,
    origin: Vec3,
    brush: ConvexBrush,
    *,
    margin_world: float = 2.0,
) -> MeshBrushHit | None:
    """Exact narrow-phase test of a rotated/scaled prop triangle mesh against a convex VMF brush.

    Transforms the brush's outward planes into the prop's local space and clips only BVH-surviving
    triangles against the brush half-spaces eroded inward by `margin_world`.
    """
    if not bvh.nodes or not brush.planes:
        return None

    inv_s = 1.0 / scale
    margin_l = margin_world * inv_s
    # Transform brush planes into prop local space:
    # n_w . (R*(s*p_l) + o) <= d_w  <=>  (R^T n_w) . p_l <= (d_w - n_w . o) / s
    local_planes: list[tuple[Vec3, float, float]] = []
    for n_w, d_w in brush.planes:
        n_l = mat3_T_vec(rot, n_w)
        d_l = (d_w - v_dot(n_w, origin)) * inv_s
        local_planes.append((n_l, d_l, d_l - margin_l))

    nodes = bvh.nodes
    verts = bvh.verts
    tris = bvh.tris
    order = bvh.tri_order
    tbounds = bvh.tri_bounds
    n_tris_total = len(tris)

    inside_tri_count = 0
    inside_area_l = 0.0
    max_depth_l = 0.0
    w_sum_x = w_sum_y = w_sum_z = 0.0
    w_total = 0.0

    stack = [0]
    while stack:
        node = nodes[stack.pop()]
        # Prune node if its local AABB lies completely outside ANY eroded brush plane
        outside = False
        for (nx, ny, nz), _d_raw, d_eroded in local_planes:
            min_proj = (
                (node.min_x if nx >= 0.0 else node.max_x) * nx
                + (node.min_y if ny >= 0.0 else node.max_y) * ny
                + (node.min_z if nz >= 0.0 else node.max_z) * nz
            )
            if min_proj > d_eroded:
                outside = True
                break
        if outside:
            continue

        if node.left < 0:
            for k in range(node.start, node.start + node.count):
                ti = order[k]
                tx0, ty0, tz0, tx1, ty1, tz1 = tbounds[ti]
                t_out = False
                for (nx, ny, nz), _d_raw, d_eroded in local_planes:
                    min_proj = (
                        (tx0 if nx >= 0.0 else tx1) * nx
                        + (ty0 if ny >= 0.0 else ty1) * ny
                        + (tz0 if nz >= 0.0 else tz1) * nz
                    )
                    if min_proj > d_eroded:
                        t_out = True
                        break
                if t_out:
                    continue

                i0, i1, i2 = tris[ti]
                poly: list[Vec3] = [verts[i0], verts[i1], verts[i2]]
                for n_l, _d_raw, d_eroded in local_planes:
                    poly = _clip_poly_plane(poly, n_l, d_eroded, eps=1e-4)
                    if len(poly) < 3:
                        break
                if len(poly) >= 3:
                    area = polygon_area_3d(poly)
                    if area > 1e-4:
                        inside_tri_count += 1
                        inside_area_l += area
                        cx = sum(p[0] for p in poly) / len(poly)
                        cy = sum(p[1] for p in poly) / len(poly)
                        cz = sum(p[2] for p in poly) / len(poly)
                        w_sum_x += cx * area
                        w_sum_y += cy * area
                        w_sum_z += cz * area
                        w_total += area
                        for pt in poly:
                            pt_depth = math.inf
                            px, py, pz = pt
                            for (nx, ny, nz), d_raw, _ in local_planes:
                                dep = d_raw - (nx * px + ny * py + nz * pz)
                                pt_depth = min(pt_depth, dep)
                            max_depth_l = max(max_depth_l, pt_depth)
        else:
            stack.append(node.left)
            stack.append(node.right)

    if inside_tri_count > 0 and w_total > 0.0:
        centroid_l = (w_sum_x / w_total, w_sum_y / w_total, w_sum_z / w_total)
        area_w = inside_area_l * scale * scale
        total_area_w = max(1e-3, total_mesh_area_local * scale * scale)
        return MeshBrushHit(
            inside_tri_count=inside_tri_count,
            inside_tri_fraction=inside_tri_count / max(1, n_tris_total),
            inside_area_hu2=area_w,
            inside_area_fraction=min(1.0, area_w / total_area_w),
            max_depth_hu=max_depth_l * scale,
            centroid_world=transform_point(rot, scale, origin, centroid_l),
            brush_engulfed_in_prop=False,
        )

    # Edge case: small brush completely inside a closed prop mesh (zero prop triangles touch brush)
    bc_w = (
        (brush.mins[0] + brush.maxs[0]) * 0.5,
        (brush.mins[1] + brush.maxs[1]) * 0.5,
        (brush.mins[2] + brush.maxs[2]) * 0.5,
    )
    bc_l = v_scale(mat3_T_vec(rot, v_sub(bc_w, origin)), inv_s)
    if point_inside_bvh_mesh(bvh, bc_l):
        bsize = (
            brush.maxs[0] - brush.mins[0],
            brush.maxs[1] - brush.mins[1],
            brush.maxs[2] - brush.mins[2],
        )
        depth_w = min(bsize) * 0.5
        if depth_w > margin_world:
            return MeshBrushHit(
                inside_tri_count=0,
                inside_tri_fraction=0.0,
                inside_area_hu2=2.0 * (bsize[0] * bsize[1] + bsize[1] * bsize[2] + bsize[0] * bsize[2]),
                inside_area_fraction=0.1,
                max_depth_hu=depth_w,
                centroid_world=bc_w,
                brush_engulfed_in_prop=True,
            )

    return None


def point_inside_brush(pt: Vec3, brush: ConvexBrush, margin: float = 0.0) -> float:
    """Return depth inside convex brush (> `margin` means strictly inside), or `0.0` if outside."""
    px, py, pz = pt
    if (
        px <= brush.mins[0] + margin
        or px >= brush.maxs[0] - margin
        or py <= brush.mins[1] + margin
        or py >= brush.maxs[1] - margin
        or pz <= brush.mins[2] + margin
        or pz >= brush.maxs[2] - margin
    ):
        return 0.0
    min_d = math.inf
    for (nx, ny, nz), d in brush.planes:
        dep = d - (nx * px + ny * py + nz * pz)
        if dep <= margin:
            return 0.0
        min_d = min(min_d, dep)
    return min_d if math.isfinite(min_d) else 0.0


def ray_hit_brush_down(x: float, y: float, z_start: float, brush: ConvexBrush) -> float | None:
    """Cast a vertical downward ray `(x, y, z_start) -> (0, 0, -1)` against a convex brush.

    Returns the highest hit Z `<= z_start` on the brush (if hit), or `None`.
    """
    if x < brush.mins[0] - 0.05 or x > brush.maxs[0] + 0.05 or y < brush.mins[1] - 0.05 or y > brush.maxs[1] + 0.05:
        return None
    if brush.mins[2] > z_start + 0.05:
        return None

    if brush.is_box:
        top_z = brush.maxs[2]
        if top_z <= z_start + 0.05:
            return top_z
        return None

    # Slab intersection for direction (0, 0, -1): z(t) = z_start - t, t >= 0
    t_enter = 0.0
    t_exit = math.inf
    for (nx, ny, nz), d in brush.planes:
        # nx*x + ny*y + nz*(z_start - t) <= d  <=>  -nz * t <= d - (nx*x + ny*y + nz*z_start)
        rhs = d - (nx * x + ny * y + nz * z_start)
        denom = -nz
        if abs(denom) < 1e-8:
            if rhs < -1e-4:
                return None
        elif denom > 0.0:
            # t <= rhs / denom
            t_val = rhs / denom
            t_exit = min(t_exit, t_val)
        else:
            # t >= rhs / denom
            t_val = rhs / denom
            t_enter = max(t_enter, t_val)
        if t_enter > t_exit + 1e-4:
            return None

    if t_exit < -1e-4:
        return None
    hit_z = z_start - max(0.0, t_enter)
    # Ignore hits that start strictly inside the brush (t_enter == 0 and point is well inside)
    if t_enter <= 1e-4 and hit_z < brush.maxs[2] - 0.5:
        return None
    return hit_z


# ---------------------------------------------------------------------------
# 2D Convex Polygon Clipping & Z-Fighting Overlap
# ---------------------------------------------------------------------------


def _poly2d_signed_area(pts: Sequence[tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return 0.5 * s


def clip_convex_2d(
    poly_a: Sequence[tuple[float, float]],
    poly_b: Sequence[tuple[float, float]],
) -> tuple[float, tuple[float, float] | None]:
    """Return `(area, centroid_2d)` of the intersection of two 2D convex polygons (any winding)."""
    if len(poly_a) < 3 or len(poly_b) < 3:
        return 0.0, None
    clip = list(poly_b)
    if _poly2d_signed_area(clip) < 0.0:
        clip.reverse()

    out = list(poly_a)
    nc = len(clip)
    for i in range(nc):
        ax, ay = clip[i]
        bx, by = clip[(i + 1) % nc]
        ex, ey = bx - ax, by - ay
        inp = out
        out = []
        if not inp:
            return 0.0, None
        m = len(inp)
        ds = [ex * (p[1] - ay) - ey * (p[0] - ax) for p in inp]
        for j in range(m):
            k = (j + 1) % m
            dj = ds[j]
            dk = ds[k]
            if dj >= -1e-7:
                out.append(inp[j])
            if (dj > 0.0) != (dk > 0.0) and abs(dj - dk) > 1e-12:
                t = dj / (dj - dk)
                pj = inp[j]
                pk = inp[k]
                out.append((pj[0] + (pk[0] - pj[0]) * t, pj[1] + (pk[1] - pj[1]) * t))
    if len(out) < 3:
        return 0.0, None
    area = _poly2d_signed_area(out)
    if abs(area) <= 1e-6:
        return 0.0, None
    # Clipping can repeat vertices. Weight by signed area, not vertex count.
    cx = cy = 0.0
    for (ax, ay), (bx, by) in zip(out, out[1:] + out[:1]):
        cross = ax * by - ay * bx
        cx += (ax + bx) * cross
        cy += (ay + by) * cross
    return abs(area), (cx / (6 * area), cy / (6 * area))


def coplanar_poly_overlap_3d(
    verts_a: Sequence[Vec3],
    verts_b: Sequence[Vec3],
    normal: Vec3,
    plane_dist: float,
) -> tuple[float, Vec3 | None]:
    """Return `(area_3d, centroid_3d)` of two coplanar convex 3D polygons on `(normal, plane_dist)`."""
    ax, ay, az = abs(normal[0]), abs(normal[1]), abs(normal[2])
    if az >= ax and az >= ay:
        drop = 2
        keep = (0, 1)
    elif ax >= ay:
        drop = 0
        keep = (1, 2)
    else:
        drop = 1
        keep = (0, 2)
    denom = abs(normal[drop])
    if denom < 1e-6:
        return 0.0, None
    pa = [(p[keep[0]], p[keep[1]]) for p in verts_a]
    pb = [(p[keep[0]], p[keep[1]]) for p in verts_b]
    area_2d, cent_2d = clip_convex_2d(pa, pb)
    if area_2d <= 1e-6 or cent_2d is None:
        return 0.0, None
    area_3d = area_2d / denom
    # Lift centroid back onto plane n . p = plane_dist
    c0, c1 = cent_2d
    if drop == 2:
        z = (plane_dist - normal[0] * c0 - normal[1] * c1) / normal[2]
        return area_3d, (c0, c1, z)
    if drop == 0:
        x = (plane_dist - normal[1] * c0 - normal[2] * c1) / normal[0]
        return area_3d, (x, c0, c1)
    y = (plane_dist - normal[0] * c0 - normal[2] * c1) / normal[1]
    return area_3d, (c0, y, c1)


# ---------------------------------------------------------------------------
# Spatial Hash Grids (Broad Phase)
# ---------------------------------------------------------------------------


class SpatialGrid3D:
    """Fast 3D uniform grid broad-phase index with overflow bucket for huge items."""

    __slots__ = ("cell_size", "cells", "inv_cell", "large", "max_cells")

    def __init__(self, cell_size: float = 256.0, max_cells_per_item: int = 64) -> None:
        self.cell_size = cell_size
        self.inv_cell = 1.0 / cell_size
        self.max_cells = max_cells_per_item
        self.cells: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        self.large: list[int] = []

    def insert(self, item_id: int, mins: Vec3, maxs: Vec3) -> None:
        inv = self.inv_cell
        ix0, ix1 = math.floor(mins[0] * inv), math.floor(maxs[0] * inv)
        iy0, iy1 = math.floor(mins[1] * inv), math.floor(maxs[1] * inv)
        iz0, iz1 = math.floor(mins[2] * inv), math.floor(maxs[2] * inv)
        if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) * (iz1 - iz0 + 1) > self.max_cells:
            self.large.append(item_id)
            return
        cells = self.cells
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                for iz in range(iz0, iz1 + 1):
                    cells[(ix, iy, iz)].append(item_id)

    def query(self, mins: Vec3, maxs: Vec3) -> set[int]:
        out: set[int] = set(self.large)
        inv = self.inv_cell
        ix0, ix1 = math.floor(mins[0] * inv), math.floor(maxs[0] * inv)
        iy0, iy1 = math.floor(mins[1] * inv), math.floor(maxs[1] * inv)
        iz0, iz1 = math.floor(mins[2] * inv), math.floor(maxs[2] * inv)
        cells = self.cells
        if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) * (iz1 - iz0 + 1) > self.max_cells * 4:
            # Query box is huge; collect all indexed items instead of iterating millions of empty cells
            for bucket in cells.values():
                out.update(bucket)
            return out
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                for iz in range(iz0, iz1 + 1):
                    bucket = cells.get((ix, iy, iz))
                    if bucket:
                        out.update(bucket)
        return out


class SpatialGrid2D:
    """Fast 2D XY uniform grid for vertical support / ground-height queries."""

    __slots__ = ("cell_size", "cells", "inv_cell", "large", "max_cells")

    def __init__(self, cell_size: float = 256.0, max_cells_per_item: int = 64) -> None:
        self.cell_size = cell_size
        self.inv_cell = 1.0 / cell_size
        self.max_cells = max_cells_per_item
        self.cells: dict[tuple[int, int], list[int]] = defaultdict(list)
        self.large: list[int] = []

    def insert(self, item_id: int, min_x: float, min_y: float, max_x: float, max_y: float) -> None:
        inv = self.inv_cell
        ix0, ix1 = math.floor(min_x * inv), math.floor(max_x * inv)
        iy0, iy1 = math.floor(min_y * inv), math.floor(max_y * inv)
        if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > self.max_cells:
            self.large.append(item_id)
            return
        cells = self.cells
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                cells[(ix, iy)].append(item_id)

    def query_point(self, x: float, y: float) -> Iterable[int]:
        inv = self.inv_cell
        bucket = self.cells.get((math.floor(x * inv), math.floor(y * inv)))
        if not self.large:
            return bucket or ()
        if not bucket:
            return self.large
        return (*bucket, *self.large)
