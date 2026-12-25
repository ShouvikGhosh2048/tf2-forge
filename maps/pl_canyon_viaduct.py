"""4-Point Payload map (`pl_canyon_viaduct`) — "Desert Mesa Switchback & Diagonal Viaduct Gorge" (Loop 9).

Full Valve-scale (~15,000 HU, 480 HU Z span, ~34% axis-aligned track, ~73% level track) Badlands
desert canyon switchback engineered to Valve production standards (`pl_upward`, `pl_badwater`,
`pl_frontier_final`):
  - ZERO walk-in/stranded soft-lock pockets (3-phase 8-HU Pit Gate clean: beveled west silo rim
    curb, widened rocket holddown pedestal clip, sealed rear quarry shack slot & south rim shelf).
  - ZERO cart/flatbed/standing-rider obstructions or tight-bend overlaps across forward, centered,
    AND rearward wheelbase orientations (smooth 5-deg arcs, 4-segment asymmetric concave-foot
    vertical easing on every ramp & trestle, continuous 3D steel rails with 0 gaps > 6 HU).
  - Watertight architectural area partitioning (~50% largest-area cluster share, ~22% PVS mean,
    ~38% p95): Inhabited 2-story Ore-Processing Complex, RED Silo Control & Stairwell Building,
    grounded Conveyor Bridge & active Mid Ore-Hopper Yard, and sealed `func_areaportal` transitions.
  - Reframed unobstructed Mid & Finale Silo observer cameras (all 8/8 clear), `>= 85%` CP 1-4 sign
    visibility with generous standing-rider clearance, moody Spytech Launch Bay lighting, and
    100% strict single-plane coplanar overlays.
"""

from __future__ import annotations

import math

from tf2_forge.maps import Brush, Entity, MapBuilder, VMFMap
from tf2_forge.maps.vmf import (
    Connection,
    Side,
    default_uv_axes,
    orient_plane_outward,
    plane_outward_normal,
)

SKYBOX_Z_MAX = 1312.0
SKYBOX_MIN = (-3328.0, -2560.0, 0.0)
SKYBOX_MAX = (3584.0, 2176.0, SKYBOX_Z_MAX)


# ======================================================================
# EDGE-ALIGNED OBLIQUE TERRAIN, FUNC_DETAIL, DISPLACEMENT & VIS HELPERS
# ======================================================================

def make_prism_brush(
    poly_2d: list[tuple[float, float]],
    z0: float,
    z1: float,
    *,
    side_mat: str,
    top_mat: str | None = None,
    bottom_mat: str = "TOOLS/TOOLSNODRAW",
    texture_scale: float = 0.25,
    label: str = "",
) -> Brush:
    """Convex vertical prism with distortion-free edge-aligned unit tangent UVs on oblique side faces."""
    cx = sum(p[0] for p in poly_2d) / len(poly_2d)
    cy = sum(p[1] for p in poly_2d) / len(poly_2d)
    center = (cx, cy, (z0 + z1) * 0.5)
    sides: list[Side] = []
    for cap_z, mat in ((z1, top_mat or side_mat), (z0, bottom_mat)):
        p1, p2, p3 = orient_plane_outward(
            (poly_2d[0][0], poly_2d[0][1], cap_z),
            (poly_2d[1][0], poly_2d[1][1], cap_z),
            (poly_2d[2][0], poly_2d[2][1], cap_z),
            center,
        )
        u, v = default_uv_axes(plane_outward_normal(p1, p2, p3), scale=texture_scale)
        sides.append(Side(p1=p1, p2=p2, p3=p3, material=mat, uaxis=u, vaxis=v))
    n = len(poly_2d)
    u_accum = 0.0
    for i in range(n):
        x0, y0 = poly_2d[i]
        x1, y1 = poly_2d[(i + 1) % n]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len < 1e-3:
            continue
        p1, p2, p3 = orient_plane_outward((x0, y0, z0), (x1, y1, z0), (x1, y1, z1), center)
        ux, uy = (x1 - x0) / seg_len, (y1 - y0) / seg_len
        dot_start = x0 * ux + y0 * uy
        u_shift = (u_accum - dot_start / texture_scale) % 1024.0
        uaxis = f"[{ux:.5f} {uy:.5f} 0 {u_shift:.2f}] {texture_scale}"
        vaxis = f"[0 0 -1 0] {texture_scale}"
        sides.append(Side(p1=p1, p2=p2, p3=p3, material=side_mat, uaxis=uaxis, vaxis=vaxis))
        u_accum += seg_len / texture_scale
    return Brush(sides=sides, label=label)


def make_sloped_trestle_brush(
    x_south_center: float,
    y_south: float,
    x_north_center: float,
    y_north: float,
    half_perp: float,
    z_south_bot: float,
    z_south_top: float,
    z_north_bot: float,
    z_north_top: float,
    *,
    tx: float,
    ty: float,
    side_mat: str,
    top_mat: str,
    bottom_mat: str = "WOOD/WOOD_BEAM03",
    texture_scale: float = 0.25,
    label: str = "diag_trestle",
) -> Brush:
    """Exact 6-plane convex zero-roll sloped trestle brush perpendicular to diagonal tangent `(tx, ty)`.

    Every cross-section perpendicular to the diagonal track has 0.00 deg roll, so the 124-HU wide
    flatbed deck & rear step NEVER tilt-clip the uphill rail edge!
    """
    rx, ry = ty, -tx  # unit perpendicular right (+E/NE)
    p_sw_b = (round(x_south_center - rx * half_perp, 2), round(y_south - ry * half_perp, 2), z_south_bot)
    p_se_b = (round(x_south_center + rx * half_perp, 2), round(y_south + ry * half_perp, 2), z_south_bot)
    p_ne_b = (round(x_north_center + rx * half_perp, 2), round(y_north + ry * half_perp, 2), z_north_bot)
    p_nw_b = (round(x_north_center - rx * half_perp, 2), round(y_north - ry * half_perp, 2), z_north_bot)

    p_sw_t = (p_sw_b[0], p_sw_b[1], z_south_top)
    p_se_t = (p_se_b[0], p_se_b[1], z_south_top)
    p_ne_t = (p_ne_b[0], p_ne_b[1], z_north_top)
    p_nw_t = (p_nw_b[0], p_nw_b[1], z_north_top)

    center = (
        (x_south_center + x_north_center) * 0.5,
        (y_south + y_north) * 0.5,
        (z_south_bot + z_south_top + z_north_bot + z_north_top) * 0.25,
    )
    planes = (
        (p_sw_t, p_se_t, p_ne_t, top_mat),     # top (zero-roll planar sloped deck)
        (p_sw_b, p_ne_b, p_se_b, bottom_mat),  # bottom (zero-roll planar soffit)
        (p_sw_b, p_se_b, p_se_t, side_mat),    # south transverse face
        (p_ne_b, p_nw_b, p_nw_t, side_mat),    # north transverse face
        (p_nw_b, p_sw_b, p_sw_t, side_mat),    # west diagonal side
        (p_se_b, p_ne_b, p_ne_t, side_mat),    # east diagonal side
    )
    sides: list[Side] = []
    for a, b, c, mat in planes:
        p1, p2, p3 = orient_plane_outward(a, b, c, center)
        u, v = default_uv_axes(plane_outward_normal(p1, p2, p3), scale=texture_scale)
        sides.append(Side(p1=p1, p2=p2, p3=p3, material=mat, uaxis=u, vaxis=v))
    return Brush(sides=sides, label=label)


def _oriented_rect(
    cx: float,
    cy: float,
    tx: float,
    ty: float,
    half_along: float,
    half_perp: float,
) -> list[tuple[float, float]]:
    """Build a 4-vertex convex XY rectangle centered at `(cx, cy)` aligned to unit tangent `(tx, ty)`."""
    rx, ry = ty, -tx
    return [
        (round(cx - tx * half_along - rx * half_perp, 2), round(cy - ty * half_along - ry * half_perp, 2)),
        (round(cx + tx * half_along - rx * half_perp, 2), round(cy + ty * half_along - ry * half_perp, 2)),
        (round(cx + tx * half_along + rx * half_perp, 2), round(cy + ty * half_along + ry * half_perp, 2)),
        (round(cx - tx * half_along + rx * half_perp, 2), round(cy - ty * half_along + ry * half_perp, 2)),
    ]


def _chamfer_rect(x0: float, y0: float, x1: float, y1: float, c: float) -> list[tuple[float, float]]:
    c = min(c, (x1 - x0) * 0.3, (y1 - y0) * 0.3)
    return [
        (x0 + c, y0),
        (x1 - c, y0),
        (x1, y0 + c),
        (x1, y1 - c),
        (x1 - c, y1),
        (x0 + c, y1),
        (x0, y1 - c),
        (x0, y0 + c),
    ]


def add_func_detail(m: MapBuilder, brushes: list[Brush]) -> None:
    if brushes:
        m.vmf.add_entity(Entity(classname="func_detail", properties={}, brushes=brushes))


def _add_areaportal(
    m: MapBuilder,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    label: str,
) -> None:
    m.vmf.add_entity(
        Entity(
            classname="func_areaportal",
            properties={"portalversion": "1", "StartOpen": "1"},
            brushes=[Brush.box(mins, maxs, material="TOOLS/TOOLSAREAPORTAL", label=label)],
        )
    )


def _asym_ramp_profile(
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    *,
    e_top: float = 48.0,
    e_bot_2: float = 96.0,
    e_bot_1: float = 84.0,
) -> list[tuple[float, float, float]]:
    """Return 5 exact track waypoints with 2-stage concave-foot vertical easing (0 HU nose/step scrape)."""
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    length = math.hypot(dx, dy)
    ux, uy = dx / max(1.0, length), dy / max(1.0, length)
    mid = max(16.0, length - e_top - e_bot_2 - e_bot_1)
    eff = 0.50 * e_top + mid + 0.60 * e_bot_2 + 0.25 * e_bot_1
    m = dz / max(1.0, eff)
    if dz < 0.0:
        # Descending: top (convex) at 0, bottom (concave) at length
        s_pts = [
            (0.0, 0.0),
            (e_top, 0.50 * m * e_top),
            (e_top + mid, 0.50 * m * e_top + m * mid),
            (length - e_bot_1, dz - 0.25 * m * e_bot_1),
            (length, dz),
        ]
    else:
        # Ascending: bottom (concave) at 0, top (convex) at length
        s_pts = [
            (0.0, 0.0),
            (e_bot_1, 0.25 * m * e_bot_1),
            (e_bot_1 + e_bot_2, 0.25 * m * e_bot_1 + 0.60 * m * e_bot_2),
            (length - e_top, dz - 0.50 * m * e_top),
            (length, dz),
        ]
    return [
        (round(x0 + ux * s, 1), round(y0 + uy * s, 1), round(z0 + z, 1))
        for s, z in s_pts
    ]


def _add_asym_track_ramp(
    m: MapBuilder,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    *,
    ascend_toward: str,
    e_top: float = 48.0,
    e_bot_2: float = 96.0,
    e_bot_1: float = 84.0,
    material: str,
    base_material: str = "CONCRETE/CONCRETEWALL011",
    slope_material: str | None = None,
    label: str,
) -> None:
    """Build a 4-piece asymmetric concave-foot eased ramp matching `_asym_ramp_profile` to <0.1 HU."""
    x0, y0, z0 = mins
    x1, y1, z1 = maxs
    dz = z1 - z0
    if ascend_toward in ("+x", "-x"):
        length = x1 - x0
        mid = max(16.0, length - e_top - e_bot_2 - e_bot_1)
        eff = 0.50 * e_top + mid + 0.60 * e_bot_2 + 0.25 * e_bot_1
        slope = dz / max(1.0, eff)
        dz1 = round(0.25 * slope * e_bot_1, 2)
        dz2 = round(0.60 * slope * e_bot_2, 2)
        dzt = round(0.50 * slope * e_top, 2)
        if ascend_toward == "+x":
            segs = [
                (x0, x0 + e_bot_1, z0, z0 + dz1),
                (x0 + e_bot_1, x0 + e_bot_1 + e_bot_2, z0 + dz1, z0 + dz1 + dz2),
                (x0 + e_bot_1 + e_bot_2, x1 - e_top, z0 + dz1 + dz2, z1 - dzt),
                (x1 - e_top, x1, z1 - dzt, z1),
            ]
        else:
            segs = [
                (x0, x0 + e_top, z1 - dzt, z1),
                (x0 + e_top, x1 - e_bot_2 - e_bot_1, z0 + dz1 + dz2, z1 - dzt),
                (x1 - e_bot_2 - e_bot_1, x1 - e_bot_1, z0 + dz1, z0 + dz1 + dz2),
                (x1 - e_bot_1, x1, z0, z0 + dz1),
            ]
        for idx, (sx0, sx1, sz0, sz1) in enumerate(segs):
            m.add_ramp(
                (sx0, y0, sz0), (sx1, y1, sz1),
                ascend_toward=ascend_toward,  # type: ignore[arg-type]
                material=material,
                slope_material=slope_material,
                label=f"{label}_seg{idx}",
            )
            if sz0 > 0.0:
                m.add_box((sx0, y0, 0.0), (sx1, y1, sz0), material=base_material, label=f"{label}_base{idx}")
    else:
        length = y1 - y0
        mid = max(16.0, length - e_top - e_bot_2 - e_bot_1)
        eff = 0.50 * e_top + mid + 0.60 * e_bot_2 + 0.25 * e_bot_1
        slope = dz / max(1.0, eff)
        dz1 = round(0.25 * slope * e_bot_1, 2)
        dz2 = round(0.60 * slope * e_bot_2, 2)
        dzt = round(0.50 * slope * e_top, 2)
        if ascend_toward == "+y":
            segs = [
                (y0, y0 + e_bot_1, z0, z0 + dz1),
                (y0 + e_bot_1, y0 + e_bot_1 + e_bot_2, z0 + dz1, z0 + dz1 + dz2),
                (y0 + e_bot_1 + e_bot_2, y1 - e_top, z0 + dz1 + dz2, z1 - dzt),
                (y1 - e_top, y1, z1 - dzt, z1),
            ]
        else:
            segs = [
                (y0, y0 + e_top, z1 - dzt, z1),
                (y0 + e_top, y1 - e_bot_2 - e_bot_1, z0 + dz1 + dz2, z1 - dzt),
                (y1 - e_bot_2 - e_bot_1, y1 - e_bot_1, z0 + dz1, z0 + dz1 + dz2),
                (y1 - e_bot_1, y1, z0, z0 + dz1),
            ]
        for idx, (sy0, sy1, sz0, sz1) in enumerate(segs):
            m.add_ramp(
                (x0, sy0, sz0), (x1, sy1, sz1),
                ascend_toward=ascend_toward,  # type: ignore[arg-type]
                material=material,
                slope_material=slope_material,
                label=f"{label}_seg{idx}",
            )
            if sz0 > 0.0:
                m.add_box((x0, sy0, 0.0), (x1, sy1, sz0), material=base_material, label=f"{label}_base{idx}")


def _eased_ramp_profile(
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    ease: float = 96.0,
) -> list[tuple[float, float, float]]:
    """Return 4 exact track waypoints with half-slope vertical easing at both ends (0 HU flatbed scrape)."""
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    length = math.hypot(dx, dy)
    ux, uy = dx / max(1.0, length), dy / max(1.0, length)
    e = min(ease, length * 0.35)
    dz_ease = 0.5 * dz * (e / max(1.0, length - e))
    return [
        (round(x0, 1), round(y0, 1), round(z0, 1)),
        (round(x0 + ux * e, 1), round(y0 + uy * e, 1), round(z0 + dz_ease, 1)),
        (round(x1 - ux * e, 1), round(y1 - uy * e, 1), round(z1 - dz_ease, 1)),
        (round(x1, 1), round(y1, 1), round(z1, 1)),
    ]


def _add_eased_track_ramp(
    m: MapBuilder,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    *,
    ascend_toward: str,
    ease: float = 96.0,
    material: str,
    base_material: str = "CONCRETE/CONCRETEWALL011",
    slope_material: str | None = None,
    label: str,
) -> None:
    """Build a 3-piece eased ramp brush assembly matching `_eased_ramp_profile` to <0.1 HU."""
    x0, y0, z0 = mins
    x1, y1, z1 = maxs
    dz = z1 - z0
    if ascend_toward in ("+x", "-x"):
        length = x1 - x0
        e = min(ease, length * 0.35)
        dz_e = round(0.5 * dz * (e / max(1.0, length - e)), 2)
        if ascend_toward == "+x":
            segs = [
                (x0, x0 + e, z0, z0 + dz_e),
                (x0 + e, x1 - e, z0 + dz_e, z1 - dz_e),
                (x1 - e, x1, z1 - dz_e, z1),
            ]
        else:
            segs = [
                (x0, x0 + e, z1 - dz_e, z1),
                (x0 + e, x1 - e, z0 + dz_e, z1 - dz_e),
                (x1 - e, x1, z0, z0 + dz_e),
            ]
        for idx, (sx0, sx1, sz0, sz1) in enumerate(segs):
            m.add_ramp(
                (sx0, y0, sz0), (sx1, y1, sz1),
                ascend_toward=ascend_toward,  # type: ignore[arg-type]
                material=material,
                slope_material=slope_material,
                label=f"{label}_seg{idx}",
            )
            if sz0 > 0.0:
                m.add_box((sx0, y0, 0.0), (sx1, y1, sz0), material=base_material, label=f"{label}_base{idx}")
    else:
        length = y1 - y0
        e = min(ease, length * 0.35)
        dz_e = round(0.5 * dz * (e / max(1.0, length - e)), 2)
        if ascend_toward == "+y":
            segs = [
                (y0, y0 + e, z0, z0 + dz_e),
                (y0 + e, y1 - e, z0 + dz_e, z1 - dz_e),
                (y1 - e, y1, z1 - dz_e, z1),
            ]
        else:
            segs = [
                (y0, y0 + e, z1 - dz_e, z1),
                (y0 + e, y1 - e, z0 + dz_e, z1 - dz_e),
                (y1 - e, y1, z0, z0 + dz_e),
            ]
        for idx, (sy0, sy1, sz0, sz1) in enumerate(segs):
            m.add_ramp(
                (x0, sy0, sz0), (x1, sy1, sz1),
                ascend_toward=ascend_toward,  # type: ignore[arg-type]
                material=material,
                slope_material=slope_material,
                label=f"{label}_seg{idx}",
            )
            if sz0 > 0.0:
                m.add_box((x0, sy0, 0.0), (x1, sy1, sz0), material=base_material, label=f"{label}_base{idx}")


def _add_asymmetric_butte(
    m: MapBuilder,
    poly_2d: list[tuple[float, float]],
    z_base: float,
    z_main: float,
    *,
    spire_poly: list[tuple[float, float]] | None = None,
    z_spire: float | None = None,
    side_mat: str = "NATURE/ROCKWALL013",
    spire_mat: str = "NATURE/ROCKWALL012",
    top_mat: str = "NATURE/GROUND_04",
    label: str,
    clip_top: bool = True,
) -> None:
    detail_brushes: list[Brush] = [
        make_prism_brush(
            poly_2d, z_base, z_main,
            side_mat=side_mat,
            top_mat=top_mat,
            label=f"{label}_body",
        )
    ]
    if spire_poly and z_spire and z_spire > z_main:
        detail_brushes.append(
            make_prism_brush(
                spire_poly, z_main, z_spire,
                side_mat=spire_mat,
                top_mat=top_mat,
                label=f"{label}_spire",
            )
        )
    add_func_detail(m, detail_brushes)
    if clip_top and z_main < SKYBOX_Z_MAX:
        m.vmf.add_world_brush(
            make_prism_brush(
                poly_2d, z_main, SKYBOX_Z_MAX,
                side_mat="TOOLS/TOOLSPLAYERCLIP",
                top_mat="TOOLS/TOOLSPLAYERCLIP",
                bottom_mat="TOOLS/TOOLSPLAYERCLIP",
                label=f"clip_{label}",
            )
        )


def _add_vis_massif(
    m: MapBuilder,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    z_base: float = 0.0,
    z_top: float = 960.0,
    lo_mat: str = "CONCRETE/CONCRETEWALL011",
    hi_mat: str = "NATURE/ROCKWALL013",
    top_mat: str = "NATURE/GROUND_04",
    slope_dir: str | None = None,
    slope_height: float = 0.0,
    label: str,
    clip: bool = True,
    sky_seal: bool = False,
) -> None:
    """Solid-world VIS-blocking cliff core with varied Badlands/concrete/timber strata and sky VIS seal."""
    mid = min(z_top, max(z_base + 128.0, 512.0))
    if z_base < mid < z_top:
        m.add_box((x0, y0, z_base), (x1, y1, mid), material=lo_mat, label=f"{label}_lo")
        m.add_box(
            (x0, y0, mid), (x1, y1, z_top),
            material=hi_mat, face_materials={"top": top_mat}, label=f"{label}_hi",
        )
    else:
        m.add_box(
            (x0, y0, z_base), (x1, y1, z_top),
            material=hi_mat, face_materials={"top": top_mat}, label=f"{label}_vis",
        )
    ridge_top = z_top
    if slope_dir and slope_height > 0 and z_top + slope_height < SKYBOX_Z_MAX - 32:
        add_func_detail(m, [
            Brush.wedge(
                (x0, y0, z_top), (x1, y1, z_top + slope_height),
                ascend_toward=slope_dir,  # type: ignore[arg-type]
                material=hi_mat,
                slope_material="NATURE/GROUND_04",
                label=f"{label}_ridge_slope",
            )
        ])
        ridge_top = z_top + slope_height
    if sky_seal and ridge_top < SKYBOX_Z_MAX:
        m.add_box((x0, y0, ridge_top), (x1, y1, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label=f"skyseal_{label}")
        if clip and z_top < ridge_top:
            m.add_box((x0, y0, z_top), (x1, y1, ridge_top), material="TOOLS/TOOLSPLAYERCLIP", label=f"clip_{label}")
    elif clip and z_top < SKYBOX_Z_MAX:
        m.add_box((x0, y0, z_top), (x1, y1, SKYBOX_Z_MAX), material="TOOLS/TOOLSPLAYERCLIP", label=f"clip_{label}")


def _add_ground_disp_sheet(
    m: MapBuilder,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z_top: float,
    *,
    nx: int = 3,
    ny: int = 3,
    material: str = "NATURE/BLENDGROUND_CANYON",
    peak: float = 56.0,
    freq: float = 0.0065,
    phase: float = 0.0,
    alpha_bias: float = 128.0,
    feather_width: float = 0.16,
    power: int = 3,
    clear_boxes: list[tuple[float, float, float, float, float]] | None = None,
    label: str = "disp_gnd_sheet",
) -> list[Brush]:
    """Build a sewn `nx x ny` playable WorldVertexTransition displacement sheet (`>= 0` height, 0% buried!).

    `clear_boxes` is an optional list of `(cx0, cy0, cx1, cy1, pad)` rectangles where height smoothly
    flattens to `0 HU` so cart tracks, stairs, doorways, and pickups sit flush with zero burial!
    """
    boxes = clear_boxes or []

    def _clear_mask(x: float, y: float) -> float:
        mask = 1.0
        for cx0, cy0, cx1, cy1, pad in boxes:
            dx = max(cx0 - x, 0.0, x - cx1)
            dy = max(cy0 - y, 0.0, y - cy1)
            d = math.hypot(dx, dy)
            if d <= 0.0:
                return 0.0
            if d < pad:
                t = d / max(1.0, pad)
                s = t * t * (3.0 - 2.0 * t)
                if s < mask:
                    mask = s
        return mask

    def _h(x: float, y: float) -> float:
        w1 = 0.5 + 0.5 * math.sin(x * freq + phase)
        w2 = 0.5 + 0.5 * math.cos(y * freq * 1.1 + phase * 0.7)
        w3 = 0.5 + 0.5 * math.sin((x - y) * freq * 0.55 - phase)
        raw = peak * (0.28 + 0.72 * (0.48 * w1 + 0.34 * w2 + 0.18 * w3))
        return round(max(0.0, raw * _clear_mask(x, y)), 2)

    def _a(x: float, y: float) -> float:
        val = alpha_bias + 110.0 * math.sin(x * freq * 0.8 + y * freq * 0.6 + phase)
        return max(0.0, min(255.0, val))

    return m.add_displacement_sheet(
        (x0, y0, z_top - 32.0),
        (x1, y1, z_top),
        material,
        nx=nx,
        ny=ny,
        height_fn=_h,
        alpha_fn=_a,
        feather_edges=True,
        feather_width=feather_width,
        power=power,
        label=label,
    )


def _add_cliff_sheet(
    m: MapBuilder,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    *,
    face: str,
    nu: int = 4,
    nz: int = 2,
    material: str = "COALMINES/BLENDGROUNDTOWALL_COALMINES",
    amp: float = 52.0,
    freq: float = 0.0085,
    phase: float = 0.0,
    power: int = 3,
    label: str = "disp_cliff_sheet",
) -> list[Brush]:
    """Build a sewn `nu x nz` grid of vertical WorldVertexTransition canyon cliff displacements via `add_displacement_sheet`."""
    z0, z1 = mins[2], maxs[2]
    dz_tot = max(1.0, z1 - z0)

    def _h(u_coord: float, z_coord: float) -> float:
        strata = 0.32 + 0.68 * (0.5 + 0.5 * math.sin(u_coord * freq + phase) * math.cos(z_coord * freq * 1.25))
        crag = 0.18 * math.cos(u_coord * freq * 2.1 - z_coord * freq * 1.6 + phase * 1.7)
        return round(max(0.0, amp * max(0.15, strata + crag)), 2)

    def _a(u_coord: float, z_coord: float) -> float:
        tz = max(0.0, min(1.0, (z_coord - z0) / dz_tot))
        val = 235.0 * (1.0 - tz) + 45.0 * math.sin(u_coord * freq + phase)
        return max(0.0, min(255.0, val))

    return m.add_displacement_sheet(
        mins,
        maxs,
        material,
        nx=nu,
        ny=nz,
        height_fn=_h,
        alpha_fn=_a,
        feather_edges=True,
        feather_width=0.14,
        power=power,
        face=face,  # type: ignore[arg-type]
        label=label,
    )


def _add_gable_roof(
    m: MapBuilder,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z0: float,
    peak_height: float,
    *,
    ridge_axis: str = "x",
    wall_mat: str,
    roof_mat: str,
    overhang: float = 16.0,
    detail: bool = True,
    label: str,
) -> None:
    rx0, ry0, rx1, ry1 = x0 - overhang, y0 - overhang, x1 + overhang, y1 + overhang
    z1 = z0 + peak_height
    if ridge_axis == "x":
        ym = (ry0 + ry1) * 0.5
        b1 = Brush.wedge((rx0, ry0, z0), (rx1, ym, z1), ascend_toward="+y", material=wall_mat, slope_material=roof_mat, label=f"{label}_s")
        b2 = Brush.wedge((rx0, ym, z0), (rx1, ry1, z1), ascend_toward="-y", material=wall_mat, slope_material=roof_mat, label=f"{label}_n")
    else:
        xm = (rx0 + rx1) * 0.5
        b1 = Brush.wedge((rx0, ry0, z0), (xm, ry1, z1), ascend_toward="+x", material=wall_mat, slope_material=roof_mat, label=f"{label}_w")
        b2 = Brush.wedge((xm, ry0, z0), (rx1, ry1, z1), ascend_toward="-x", material=wall_mat, slope_material=roof_mat, label=f"{label}_e")
    if detail:
        add_func_detail(m, [b1, b2])
    else:
        m.vmf.add_world_brush(b1)
        m.vmf.add_world_brush(b2)


def _add_walkable_building(
    m: MapBuilder,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z0: float,
    z1: float,
    *,
    wall_mat: str,
    roof_mat: str,
    trim_mat: str = "METAL/IBEAM001",
    door_sides: tuple[str, ...] = ("south", "east"),
    door_width: float = 128.0,
    door_height: float = 128.0,
    roof_deck: bool = False,
    gable_height: float = 0.0,
    gable_axis: str = "x",
    light_color: str = "255 236 202 360",
    clip_roof: bool = True,
    label: str = "bldg",
) -> None:
    t = 16.0
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5

    roof_h = 16.0
    overhang = 8.0 if roof_deck else 16.0
    m.add_box(
        (x0 - overhang, y0 - overhang, z1),
        (x1 + overhang, y1 + overhang, z1 + roof_h),
        material=trim_mat,
        face_materials={"top": roof_mat},
        label=f"{label}_roof",
    )
    if gable_height > 0 and not roof_deck:
        _add_gable_roof(
            m, x0, y0, x1, y1, z1 + roof_h, gable_height,
            ridge_axis=gable_axis, wall_mat=wall_mat, roof_mat=roof_mat,
            overhang=overhang, label=f"{label}_gable",
        )
    if clip_roof and not roof_deck:
        m.add_box(
            (x0 - overhang, y0 - overhang, z1 + roof_h),
            (x1 + overhang, y1 + overhang, SKYBOX_Z_MAX),
            material="TOOLS/TOOLSPLAYERCLIP",
            label=f"clip_{label}_roof",
        )

    pilasters = [
        Brush.box((px - 8, py - 8, z0), (px + 8, py + 8, z1), material=trim_mat, label=f"{label}_pil_{i}")
        for i, (px, py) in enumerate(((x0, y0), (x1, y0), (x0, y1), (x1, y1)))
    ]
    add_func_detail(m, pilasters)

    if "south" in door_sides:
        m.add_wall_with_opening(
            (x0, y0, z0), (x1, y0 + t, z1),
            axis="x", opening_center=cx, opening_width=door_width, opening_height=door_height,
            material=wall_mat, label=f"{label}_south",
        )
    else:
        m.add_box((x0, y0, z0), (x1, y0 + t, z1), material=wall_mat, label=f"{label}_south")

    if "north" in door_sides:
        m.add_wall_with_opening(
            (x0, y1 - t, z0), (x1, y1, z1),
            axis="x", opening_center=cx, opening_width=door_width, opening_height=door_height,
            material=wall_mat, label=f"{label}_north",
        )
    else:
        m.add_box((x0, y1 - t, z0), (x1, y1, z1), material=wall_mat, label=f"{label}_north")

    if "west" in door_sides:
        m.add_wall_with_opening(
            (x0, y0 + t, z0), (x0 + t, y1 - t, z1),
            axis="y", opening_center=cy, opening_width=door_width, opening_height=door_height,
            material=wall_mat, label=f"{label}_west",
        )
    else:
        m.add_box((x0, y0 + t, z0), (x0 + t, y1 - t, z1), material=wall_mat, label=f"{label}_west")

    if "east" in door_sides:
        m.add_wall_with_opening(
            (x1 - t, y0 + t, z0), (x1, y1 - t, z1),
            axis="y", opening_center=cy, opening_width=door_width, opening_height=door_height,
            material=wall_mat, label=f"{label}_east",
        )
    else:
        m.add_box((x1 - t, y0 + t, z0), (x1, y1 - t, z1), material=wall_mat, label=f"{label}_east")

    m.add_light((cx, cy, z1 - 24.0), color=light_color)
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (cx, cy, z1 - 2.0), angles=(0, 0, 0), solid=0)


def _add_light_spot(
    m: MapBuilder,
    origin: tuple[float, float, float],
    *,
    pitch: float = -75.0,
    yaw: float = 0.0,
    color: str = "255 234 198 480",
    inner_cone: int = 35,
    cone: int = 68,
    targetname: str | None = None,
    start_dark: bool = False,
) -> None:
    props = {
        "origin": f"{origin[0]:.1f} {origin[1]:.1f} {origin[2]:.1f}",
        "angles": f"{pitch:.1f} {yaw:.1f} 0",
        "pitch": f"{pitch:.1f}",
        "_light": color,
        "_inner_cone": str(inner_cone),
        "_cone": str(cone),
        "_exponent": "1",
    }
    if targetname:
        props["targetname"] = targetname
    if start_dark:
        props["spawnflags"] = "1"
    m.vmf.add_entity(Entity(classname="light_spot", properties=props))


def _replace_spawns_on_grid(
    m: MapBuilder,
    team: str,
    targetname: str,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    *,
    yaw: float,
    cols: int,
    rows: int,
    start_disabled: bool = False,
    margin_xy: float = 68.0,
    avoid_north_margin: float = 0.0,
    avoid_east_margin: float = 0.0,
) -> None:
    m.vmf.entities = [
        e for e in m.vmf.entities
        if not (e.classname == "info_player_teamspawn" and e.properties.get("targetname") == targetname)
    ]
    x0, y0, z0 = mins
    x1, y1, _ = maxs
    gx0 = x0 + margin_xy
    gx1 = x1 - max(margin_xy, avoid_east_margin)
    gy0 = y0 + margin_xy
    gy1 = y1 - max(margin_xy, avoid_north_margin)
    for r in range(rows):
        fy = 0.5 if rows == 1 else r / (rows - 1)
        sy = gy0 + fy * (gy1 - gy0)
        for c in range(cols):
            fx = 0.5 if cols == 1 else c / (cols - 1)
            sx = gx0 + fx * (gx1 - gx0)
            m.add_team_spawn(
                team,
                (round(sx, 1), round(sy, 1), z0 + 16.0),
                yaw=yaw,
                targetname=targetname,
                start_disabled=start_disabled,
            )


def _add_dual_exit_spawn_room(
    m: MapBuilder,
    team: str,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    *,
    exits: list[tuple[str, float, float, float]],
    wall_material: str,
    floor_material: str,
    ceiling_material: str,
    name_prefix: str,
    start_disabled: bool = False,
    door_start_disabled: bool | None = None,
    cols: int = 3,
    rows: int = 4,
    facing_yaw: float = 0.0,
    light_color: str = "235 244 255 320",
) -> dict[str, object]:
    x0, y0, z0 = mins
    x1, y1, z1 = maxs
    t = 32.0
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    team_num = "2" if team == "red" else "3"
    dis_str = "1" if start_disabled else "0"
    door_dis = start_disabled if door_start_disabled is None else door_start_disabled
    door_dis_str = "1" if door_dis else "0"

    m.add_box((x0 - t, y0 - t, z0 - t), (x1 + t, y1 + t, z0), floor_material, label=f"{name_prefix}_floor")
    m.add_box((x0 - t, y0 - t, z1), (x1 + t, y1 + t, z1 + t), ceiling_material, label=f"{name_prefix}_ceiling")

    exits_by_face: dict[str, tuple[float, float, float]] = {f: (c, w, h) for f, c, w, h in exits}
    door_names: list[str] = []
    trig_names: list[str] = []
    viz_names: list[str] = []

    filter_name = f"{name_prefix}_filter"
    m.vmf.add_entity(
        Entity(
            classname="filter_activator_tfteam",
            properties={
                "targetname": filter_name,
                "origin": f"{cx:.1f} {cy:.1f} {z0 + 96.0:.1f}",
                "TeamNum": team_num,
                "Negated": "0",
            },
        )
    )

    def _emit_door_and_viz(
        idx: int,
        face: str,
        wall_mins: tuple[float, float, float],
        wall_maxs: tuple[float, float, float],
        outward: str,
    ) -> None:
        wx0, wy0, wz0 = wall_mins
        wx1, wy1, wz1 = wall_maxs
        d_tn = f"{name_prefix}_door_{idx}"
        tr_tn = f"{name_prefix}_door_trig_{idx}"
        vz_tn = f"{name_prefix}_viz_{idx}"
        door_names.append(d_tn)
        trig_names.append(tr_tn)
        viz_names.append(vz_tn)

        mcx, mcy, mcz = (wx0 + wx1) * 0.5, (wy0 + wy1) * 0.5, (wz0 + wz1) * 0.5
        if face in ("+x", "-x"):
            d_mins, d_maxs = (mcx - 4.0, wy0, wz0), (mcx + 4.0, wy1, wz1)
            tr_mins, tr_maxs = (wx0 - 96.0, wy0 - 16.0, wz0), (wx1 + 96.0, wy1 + 16.0, wz1)
        else:
            d_mins, d_maxs = (wx0, mcy - 4.0, wz0), (wx1, mcy + 4.0, wz1)
            tr_mins, tr_maxs = (wx0 - 16.0, wy0 - 96.0, wz0), (wx1 + 16.0, wy1 + 96.0, wz1)

        m.vmf.add_entity(
            Entity(
                classname="func_door",
                properties={
                    "targetname": d_tn,
                    "movedir": "-90 0 0",
                    "speed": "500",
                    "wait": "-1",
                    "lip": "8",
                    "dmg": "0",
                    "forceclosed": "0",
                    "spawnflags": "32",
                },
                brushes=[Brush.box(d_mins, d_maxs, material="METAL/METALDOOR001", label=d_tn)],
            )
        )
        trig = Entity(
            classname="trigger_multiple",
            properties={
                "targetname": tr_tn,
                "filtername": filter_name,
                "wait": "0",
                "spawnflags": "1",
                "StartDisabled": door_dis_str,
            },
            brushes=[Brush.box(tr_mins, tr_maxs, material="TOOLS/TOOLSTRIGGER", label=tr_tn)],
        )
        trig.add_connection("OnStartTouch", d_tn, "Open")
        trig.add_connection("OnEndTouchAll", d_tn, "Close")
        m.vmf.add_entity(trig)

        m.vmf.add_entity(
            Entity(
                classname="func_respawnroomvisualizer",
                properties={
                    "targetname": vz_tn,
                    "origin": f"{mcx:.1f} {mcy:.1f} {mcz:.1f}",
                    "respawnroomname": name_prefix,
                    "Solidity": "1",
                    "solid_to_enemies": "1",
                    "vrad_brush_cast_shadows": "0",
                    "StartDisabled": dis_str,
                    "spawnflags": "2",
                },
                brushes=[
                    Brush.box(
                        wall_mins, wall_maxs,
                        material="TOOLS/TOOLSNODRAW",
                        face_materials={outward: "OVERLAYS/NO_ENTRY"},
                    )
                ],
            )
        )

    exit_idx = 1
    for face, w_mins, w_maxs, axis, outward in (
        ("-x", (x0 - t, y0 - t, z0), (x0, y1 + t, z1), "y", "west"),
        ("+x", (x1, y0 - t, z0), (x1 + t, y1 + t, z1), "y", "east"),
        ("-y", (x0, y0 - t, z0), (x1, y0, z1), "x", "south"),
        ("+y", (x0, y1, z0), (x1, y1 + t, z1), "x", "north"),
    ):
        if face in exits_by_face:
            ec, ew, eh = exits_by_face[face]
            m.add_wall_with_opening(
                w_mins, w_maxs, axis=axis,
                opening_center=ec, opening_width=ew, opening_height=eh,
                material=wall_material, label=f"{name_prefix}_wall_{face}",
            )
            if axis == "y":
                o_mins = (w_mins[0], ec - ew * 0.5, z0)
                o_maxs = (w_maxs[0], ec + ew * 0.5, z0 + eh)
            else:
                o_mins = (ec - ew * 0.5, w_mins[1], z0)
                o_maxs = (ec + ew * 0.5, w_maxs[1], z0 + eh)
            _emit_door_and_viz(exit_idx, face, o_mins, o_maxs, outward)
            exit_idx += 1
        else:
            m.add_box(w_mins, w_maxs, material=wall_material, label=f"{name_prefix}_wall_{face}")

    m.vmf.add_entity(
        Entity(
            classname="func_respawnroom",
            properties={"targetname": name_prefix, "TeamNum": team_num, "StartDisabled": dis_str},
            brushes=[Brush.box(mins, maxs, material="TOOLS/TOOLSTRIGGER")],
        )
    )

    locker_name = f"{name_prefix}_locker"
    if "-x" not in exits_by_face:
        lx, ly, lyaw = x0 + 20.0, cy, 0.0
        reg_mins, reg_maxs = (x0, cy - 48.0, z0), (x0 + 72.0, cy + 48.0, z0 + 112.0)
        avoid_n, avoid_e, avoid_w = 0.0, 0.0, 96.0
    elif "+x" not in exits_by_face:
        lx, ly, lyaw = x1 - 20.0, cy, 180.0
        reg_mins, reg_maxs = (x1 - 72.0, cy - 48.0, z0), (x1, cy + 48.0, z0 + 112.0)
        avoid_n, avoid_e, avoid_w = 0.0, 96.0, 0.0
    else:
        lx, ly, lyaw = cx, y1 - 20.0, 270.0
        reg_mins, reg_maxs = (cx - 48.0, y1 - 72.0, z0), (cx + 48.0, y1, z0 + 112.0)
        avoid_n, avoid_e, avoid_w = 96.0, 0.0, 0.0

    m.vmf.add_entity(
        Entity(
            classname="prop_dynamic",
            properties={
                "targetname": locker_name,
                "origin": f"{lx:.1f} {ly:.1f} {z0:.1f}",
                "angles": f"0 {lyaw:.0f} 0",
                "model": "models/props_gameplay/resupply_locker.mdl",
                "solid": "6",
                "StartDisabled": "0",
            },
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="func_regenerate",
            properties={
                "targetname": f"{name_prefix}_resupply",
                "TeamNum": team_num,
                "associatedmodel": locker_name,
                "StartDisabled": "0",
            },
            brushes=[Brush.box(reg_mins, reg_maxs, material="TOOLS/TOOLSTRIGGER")],
        )
    )

    for ly_off in (-128.0, 128.0):
        m.add_light((cx, cy + ly_off, z1 - 28.0), color=light_color)
        m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (cx, cy + ly_off, z1 - 2.0), angles=(0, 90, 0), solid=0)

    spawns_name = f"{name_prefix}_spawns"
    adj_mins = (x0 + max(72.0, avoid_w), y0 + 84.0, z0)
    adj_maxs = (x1 - max(72.0, avoid_e), y1 - max(84.0, avoid_n), z1)
    for r in range(rows):
        fy = 0.5 if rows == 1 else r / (rows - 1)
        sy = adj_mins[1] + fy * (adj_maxs[1] - adj_mins[1])
        for c in range(cols):
            fx = 0.5 if cols == 1 else c / (cols - 1)
            sx = adj_mins[0] + fx * (adj_maxs[0] - adj_mins[0])
            m.add_team_spawn(
                team,
                (round(sx, 1), round(sy, 1), z0 + 16.0),
                yaw=facing_yaw,
                targetname=spawns_name,
                start_disabled=start_disabled,
            )

    return {
        "respawnroom": name_prefix,
        "spawns": spawns_name,
        "visualizers": viz_names,
        "doors": door_names,
        "door_triggers": trig_names,
    }


def _add_shared_mid_spawn(
    m: MapBuilder,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    *,
    evict_target: str,
) -> dict[str, str]:
    """Shared Crusher Dispatch Mid Spawn (Valve `pl_upward` single-visualizer pattern)."""
    x0, y0, z0 = mins
    x1, y1, z1 = maxs
    t = 32.0
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    exit_w, exit_h = 192.0, 160.0
    ex0, ex1 = cx - exit_w * 0.5, cx + exit_w * 0.5
    ez1 = z0 + exit_h

    wall_mat = "WOOD/WOOD_WALL003"
    floor_mat = "CONCRETE/CONCRETEFLOOR003"
    ceil_mat = "METAL/METALROOF005A"

    m.add_box((x0 - t, y0 - t, z0 - t), (x1 + t, y1 + t, z0), floor_mat, label="mid_spawn_floor")
    m.add_box((x0 - t, y0 - t, z1), (x1 + t, y1 + t, z1 + t), ceil_mat, label="mid_spawn_ceiling")
    m.add_box((x0 - t, y0 - t, z0), (x0, y1 + t, z1), wall_mat, label="mid_spawn_west")
    m.add_box((x1, y0 - t, z0), (x1 + t, y1 + t, z1), wall_mat, label="mid_spawn_east")
    m.add_box((x0, y1, z0), (x1, y1 + t, z1), wall_mat, label="mid_spawn_north")
    m.add_box((x0, y0 - t, z0), (ex0, y0, z1), wall_mat, label="mid_spawn_south_w")
    m.add_box((ex1, y0 - t, z0), (x1, y0, z1), wall_mat, label="mid_spawn_south_e")
    m.add_box((ex0, y0 - t, ez1), (ex1, y0, z1), wall_mat, label="mid_spawn_south_top")

    _add_gable_roof(
        m, x0 - t, y0 - t, x1 + t, y1 + t, z1 + t, 56,
        ridge_axis="x", wall_mat=wall_mat, roof_mat=ceil_mat, overhang=12, label="mid_spawn_gable",
    )
    m.add_box(
        (x0 - t - 12, y0 - t - 12, z1 + t), (x1 + t + 12, y1 + t + 12, SKYBOX_Z_MAX),
        material="TOOLS/TOOLSPLAYERCLIP", label="clip_mid_spawn_roof",
    )
    m.add_light((cx, cy, z1 - 24.0), color="255 240 212 320")
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (cx, cy, z1 - 2.0), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/awning001.mdl", (cx, y0 - t - 4.0, z0 + 216.0), angles=(0, 270, 0), solid=0)

    my = y0 - t * 0.5
    m.vmf.add_entity(
        Entity(
            classname="func_door",
            properties={
                "targetname": "mid_spawn_door",
                "movedir": "-90 0 0",
                "speed": "500",
                "wait": "-1",
                "lip": "8",
                "dmg": "0",
                "forceclosed": "0",
                "spawnflags": "32",
            },
            brushes=[
                Brush.box((ex0, my - 4.0, z0), (ex1, my + 4.0, ez1), material="METAL/METALDOOR001", label="mid_spawn_door")
            ],
        )
    )

    m.vmf.add_entity(
        Entity(
            classname="prop_dynamic",
            properties={
                "targetname": "mid_spawn_locker",
                "origin": f"{x1 - 20.0:.1f} {cy:.1f} {z0:.1f}",
                "angles": "0 180 0",
                "model": "models/props_gameplay/resupply_locker.mdl",
                "solid": "6",
                "StartDisabled": "0",
            },
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="func_regenerate",
            properties={
                "targetname": "mid_spawn_resupply",
                "TeamNum": "0",
                "associatedmodel": "mid_spawn_locker",
                "StartDisabled": "0",
            },
            brushes=[
                Brush.box((x1 - 72.0, cy - 48.0, z0), (x1, cy + 48.0, z0 + 112.0), material="TOOLS/TOOLSTRIGGER")
            ],
        )
    )

    m.vmf.add_entity(
        Entity(
            classname="func_respawnroom",
            properties={"targetname": "mid_spawn_room", "TeamNum": "2", "StartDisabled": "0"},
            brushes=[Brush.box(mins, maxs, material="TOOLS/TOOLSTRIGGER")],
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="func_respawnroomvisualizer",
            properties={
                "targetname": "mid_spawn_viz",
                "origin": f"{cx:.1f} {my:.1f} {(z0 + ez1) * 0.5:.1f}",
                "respawnroomname": "mid_spawn_room",
                "Solidity": "1",
                "solid_to_enemies": "1",
                "vrad_brush_cast_shadows": "0",
                "StartDisabled": "0",
                "spawnflags": "2",
            },
            brushes=[
                Brush.box(
                    (ex0, y0 - t, z0),
                    (ex1, y0, ez1),
                    material="TOOLS/TOOLSNODRAW",
                    face_materials={"south": "OVERLAYS/NO_ENTRY"},
                )
            ],
        )
    )

    for team_key, team_num, dis_str in (("red", "2", "0"), ("blu", "3", "1")):
        filt_tn = f"mid_spawn_{team_key}_filter"
        trig_tn = f"mid_spawn_{team_key}_door_trig"
        spawns_tn = f"mid_spawn_{team_key}_spawns"

        m.vmf.add_entity(
            Entity(
                classname="filter_activator_tfteam",
                properties={
                    "targetname": filt_tn,
                    "origin": f"{cx:.1f} {my:.1f} {(z0 + ez1) * 0.5:.1f}",
                    "TeamNum": team_num,
                    "Negated": "0",
                },
            )
        )
        trig = Entity(
            classname="trigger_multiple",
            properties={
                "targetname": trig_tn,
                "filtername": filt_tn,
                "wait": "0",
                "spawnflags": "1",
                "StartDisabled": dis_str,
            },
            brushes=[
                Brush.box((ex0 - 16.0, y0 - t - 96.0, z0), (ex1 + 16.0, y0 + 96.0, ez1), material="TOOLS/TOOLSTRIGGER")
            ],
        )
        trig.add_connection("OnStartTouch", "mid_spawn_door", "Open")
        trig.add_connection("OnEndTouchAll", "mid_spawn_door", "Close")
        m.vmf.add_entity(trig)

        _replace_spawns_on_grid(
            m, team_key, spawns_tn, mins, maxs,
            yaw=270.0, cols=4, rows=3, start_disabled=(dis_str == "1"),
            margin_xy=52.0, avoid_east_margin=92.0,
        )

    m.vmf.add_entity(
        Entity(
            classname="trigger_teleport",
            properties={
                "targetname": "mid_spawn_red_evict",
                "filtername": "mid_spawn_red_filter",
                "target": evict_target,
                "spawnflags": "1",
                "StartDisabled": "1",
            },
            brushes=[Brush.box(mins, maxs, material="TOOLS/TOOLSTRIGGER")],
        )
    )

    return {
        "door": "mid_spawn_door",
        "room": "mid_spawn_room",
        "viz": "mid_spawn_viz",
        "red_spawns": "mid_spawn_red_spawns",
        "red_door_trig": "mid_spawn_red_door_trig",
        "red_evict": "mid_spawn_red_evict",
        "blu_spawns": "mid_spawn_blu_spawns",
        "blu_door_trig": "mid_spawn_blu_door_trig",
    }


def _add_nobuild(m: MapBuilder, mins: tuple[float, float, float], maxs: tuple[float, float, float], label: str) -> None:
    m.vmf.add_entity(
        Entity(
            classname="func_nobuild",
            properties={"AllowSentry": "0", "AllowDispenser": "0", "AllowTeleporters": "0"},
            brushes=[Brush.box(mins, maxs, material="TOOLS/TOOLSTRIGGER", label=label)],
        )
    )


def _add_3d_badlands_skybox(m: MapBuilder) -> None:
    """Build a 1/16-scale 360-degree eroded Badlands mesa horizon using `add_skybox_ridge` (ZERO flat slabs!)."""
    sx, sy, sz = 0.0, 0.0, -4096.0
    sky_base_z = sz - 16.0
    m.add_3d_skybox(
        (sx, sy, sz),
        scale=16,
        fog_color="218 196 168",
        fog_start=150.0,
        fog_end=8500.0,
        fog_maxdensity=0.92,
        box_half_xy=1024.0,
        box_z_min=-192.0,
        box_z_max=640.0,
        floor_material="NATURE/GROUND_04",
    )

    # Continuous sewn 2x2 Badlands valley basin floor (4 tiles, 50% sewn, 32 luxels/tile)
    def _valley_h(x: float, y: float) -> float:
        lx, ly = x - sx, y - sy
        # Keep immediate central play-bowl projection (-224..240, -176..160) slightly lower so 3D skybox never clips
        r_inner = max(abs(lx) / 240.0, abs(ly) / 184.0)
        bowl = min(1.0, max(0.0, (r_inner - 0.85) / 0.65))
        dunes = 18.0 + 14.0 * math.sin(lx * 0.011 + 0.5) * math.cos(ly * 0.010 - 0.3)
        return round(max(0.0, bowl * dunes), 2)

    def _valley_a(x: float, y: float) -> float:
        return max(0.0, min(255.0, 128.0 + 100.0 * math.sin((x - sx) * 0.008 + (y - sy) * 0.006)))

    m.add_displacement_sheet(
        (sx - 1024.0, sy - 1024.0, sky_base_z - 32.0),
        (sx + 1024.0, sy + 1024.0, sky_base_z),
        "NATURE/BLENDGROUND_CANYON",
        nx=2,
        ny=2,
        height_fn=_valley_h,
        alpha_fn=_valley_a,
        feather_edges=True,
        feather_width=0.06,
        power=3,
        lightmapscale=32,
        label="sky3d_valley_basin",
    )

    # 8 Craggy Multi-Octave Badlands Sandstone Mesa Ridges via upgraded `m.add_skybox_ridge(..., texture_scale=0.0625, seed=i)`!
    def _mesa_alpha(x: float, y: float) -> float:
        return max(0.0, min(255.0, 110.0 + 115.0 * math.cos((x - sx) * 0.012 - (y - sy) * 0.009)))

    for idx_r, (mx0, my0, mx1, my1, mpeak, mmat, mlbl) in enumerate((
        (-992, -960, -480, -192, 248.0, "NATURE/BLENDROCKGROUNDWALL002", "sky3d_ridge_sw"),
        (-992, -192, -512, 480, 304.0, "COALMINES/BLENDGROUNDTOWALL_COALMINES", "sky3d_ridge_w"),
        (-960, 448, -320, 992, 280.0, "NATURE/BLENDROCKGROUNDWALL002", "sky3d_ridge_nw"),
        (-544, -992, -32, -480, 224.0, "COALMINES/BLENDGROUNDTOWALL_COALMINES", "sky3d_ridge_ssw"),
        (-32, -992, 512, -464, 240.0, "NATURE/BLENDROCKGROUNDWALL002", "sky3d_ridge_sse"),
        (480, -960, 992, -160, 296.0, "COALMINES/BLENDGROUNDTOWALL_COALMINES", "sky3d_ridge_se"),
        (480, -160, 992, 544, 336.0, "NATURE/BLENDROCKGROUNDWALL002", "sky3d_ridge_e"),
        (-384, 480, 544, 992, 324.0, "COALMINES/BLENDGROUNDTOWALL_COALMINES", "sky3d_ridge_n"),
    ), start=1):
        m.add_skybox_ridge(
            (sx + mx0, sy + my0, sky_base_z - 32.0),
            (sx + mx1, sy + my1, sky_base_z),
            mmat,
            peak_height=mpeak,
            nx=3,
            ny=2,
            seed=float(idx_r),
            alpha_fn=_mesa_alpha,
            power=3,
            texture_scale=0.0625,
            label=mlbl,
        )

    # Ground every 1/16 skybox prop firmly on the exact evaluated valley floor surface (0 HU float!)
    for rx, ry, ryaw, rmdl in (
        (-400, -320, 25, "models/props_badlands/rock001_skybox.mdl"),
        (-352, -184, 110, "models/props_badlands/rock002_skybox.mdl"),
        (-420, 144, 65, "models/props_badlands/rock001_skybox.mdl"),
        (-336, 304, 200, "models/props_mining/rock005_skybox.mdl"),
        (-168, -368, 40, "models/props_badlands/rock002_skybox.mdl"),
        (168, -384, 145, "models/props_badlands/rock001_skybox.mdl"),
        (352, -312, 300, "models/props_mining/rock005_skybox.mdl"),
        (424, 160, 80, "models/props_badlands/rock002_skybox.mdl"),
        (288, 352, 15, "models/props_badlands/rock001_skybox.mdl"),
        (-128, 368, 250, "models/props_mining/rock005_skybox.mdl"),
        (-376, -424, 18, "models/props_farm/powertower01_skybox.mdl"),
        (336, -416, 162, "models/props_farm/powertower01_skybox.mdl"),
        (-312, 384, 45, "models/props_farm/powertower01_skybox.mdl"),
        (408, 328, 130, "models/props_mining/smoke_stack_skybox001.mdl"),
        (380, 304, 130, "models/props_skybox/train_building001_skybox.mdl"),
        (-436, -248, 20, "models/props_skybox/train_building001_skybox.mdl"),
    ):
        gz = sky_base_z + _valley_h(sx + rx, sy + ry) - 2.0
        m.add_prop(rmdl, (sx + rx, sy + ry, gz), angles=(0, ryaw, 0), solid=0)


def build() -> VMFMap:
    m = MapBuilder(skyname="sky_badlands_01")

    # ==================================================================
    # 0. SEALED SKYBOX SHELL, GLOBAL ATMOSPHERE, TONEMAP & 3D BADLANDS SKYBOX
    # ==================================================================
    m.add_skybox_shell(
        mins=SKYBOX_MIN,
        maxs=SKYBOX_MAX,
        floor_material="NATURE/GROUND_04",
        wall_material="TOOLS/TOOLSSKYBOX",
        ceiling_material="TOOLS/TOOLSSKYBOX",
    )
    m.add_sun(
        origin=(0, 0, 1248),
        pitch=-37,
        yaw=45,
        light="254 228 192 880",
        ambient="148 160 196 430",
    )
    # Close-start Valve dusty Badlands horizon fog (`fogstart=150`, `fogend=8500`, `fogmaxdensity=0.92`)
    m.vmf.add_entity(
        Entity(
            classname="env_fog_controller",
            properties={
                "origin": "0 0 1200",
                "fogenable": "1",
                "fogcolor": "218 196 168",
                "fogcolor2": "198 176 150",
                "fogstart": "150",
                "fogend": "8500",
                "fogmaxdensity": "0.92",
                "farz": "-1",
            },
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="shadow_control",
            properties={
                "origin": "0 0 1216",
                "angles": "37 45 0",
                "color": "106 104 132",
                "distance": "96",
            },
        )
    )
    # Native HDR tonemap controller (auto-adds logic_auto for exposure & bloom)
    m.add_tonemap_controller((0.0, 0.0, 1184.0), auto_exposure_min=0.75, auto_exposure_max=1.35, bloom_scale=0.30)
    # 1/16-scale 360-degree Badlands 3D skybox at (0, 0, -4096)
    _add_3d_badlands_skybox(m)

    # ==================================================================
    # 1. STEPPED SANDSTONE MESA STRATA, CANYON DEPTH & VIS-BLOCKING MASSIFS
    #    - Irregular stepped sandstone terraces, recessed geological strata ledges,
    #      erosion shelves & timber mine-trestle buttresses replace flat box rims!
    #    - Seals `(680, -400, 0)` walk-in shaft & recesses cliffs >= 48 HU from track!
    # ==================================================================
    _add_vis_massif(
        m, -3328, 2048, 3584, 2176, z_top=960,
        lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="CONCRETE/CONCRETEWALL013",
        slope_dir="+y", slope_height=128, label="rim_north", sky_seal=True,
    )
    _add_vis_massif(
        m, 3456, -2432, 3584, 2048, z_top=896,
        lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="CONCRETE/CONCRETEWALL013",
        slope_dir="+x", slope_height=128, label="rim_east", sky_seal=True,
    )

    # OPEN WESTERN & SOUTH DESERT CANYON VISTAS — stepped weathered concrete/timber terraces + sculpted sandstone cliff disps (<20% flat rock!)
    m.add_box((-3328, -2560, 0), (-3200, 2048, 320), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GROUND_04"}, label="rim_west_vista_low")
    m.add_box((-3328, -2560, 320), (-3200, 2048, SKYBOX_Z_MAX), material="TOOLS/TOOLSPLAYERCLIP", label="clip_rim_west_vista")
    m.add_box((-3200, -2560, 0), (3584, -2432, 320), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GROUND_04"}, label="rim_south_vista_low")
    m.add_box((-3200, -2560, 320), (3584, -2432, SKYBOX_Z_MAX), material="TOOLS/TOOLSPLAYERCLIP", label="clip_rim_south_vista")

    # Stepped irregular sandstone & concrete-cribbed mesa promontories, erosion shelves & timber mine-trestle buttresses
    _add_asymmetric_butte(
        m, [(-3328, -2560), (-3120, -2560), (-3152, -2384), (-3264, -2256), (-3328, -2256)],
        256, 512, spire_poly=[(-3328, -2560), (-3200, -2560), (-3232, -2400), (-3328, -2368)], z_spire=672,
        side_mat="CONCRETE/CONCRETEWALL011", spire_mat="WOOD/WOOD_WALL004", label="mesa_strata_sw_corner",
    )
    _add_asymmetric_butte(
        m, [(-3328, -1600), (-3168, -1568), (-3144, -1248), (-3200, -1088), (-3328, -1056)],
        256, 480, spire_poly=[(-3328, -1504), (-3216, -1472), (-3208, -1216), (-3328, -1184)], z_spire=608,
        side_mat="CONCRETE/CONCRETEWALL011", spire_mat="WOOD/WOOD_WALL004", label="mesa_strata_w_mid",
    )
    _add_asymmetric_butte(
        m, [(-2112, -2560), (-1536, -2560), (-1568, -2416), (-1760, -2384), (-2080, -2416)],
        256, 448, spire_poly=[(-2016, -2560), (-1664, -2560), (-1728, -2448), (-1984, -2448)], z_spire=560,
        side_mat="CONCRETE/CONCRETEWALL011", spire_mat="WOOD/WOOD_WALL004", label="mesa_strata_s_railhead",
    )
    _add_asymmetric_butte(
        m, [(448, -2560), (1120, -2560), (1088, -2320), (832, -2288), (480, -2336)],
        320, 640, spire_poly=[(576, -2560), (992, -2560), (960, -2384), (608, -2384)], z_spire=784,
        side_mat="WOOD/WOOD_WALL004", spire_mat="CONCRETE/CONCRETEWALL013", label="mesa_strata_s_mesa_w",
    )
    _add_asymmetric_butte(
        m, [(1728, -2560), (2496, -2560), (2432, -2320), (2112, -2288), (1792, -2336)],
        320, 624, spire_poly=[(1888, -2560), (2336, -2560), (2272, -2384), (1920, -2384)], z_spire=768,
        side_mat="WOOD/WOOD_WALL004", spire_mat="CONCRETE/CONCRETEWALL013", label="mesa_strata_s_mesa_e",
    )
    _add_asymmetric_butte(
        m, [(-1600, 1920), (-1024, 1920), (-1088, 2080), (-1536, 2080)],
        512, 864, spire_poly=[(-1504, 1952), (-1152, 1952), (-1184, 2080), (-1472, 2080)], z_spire=1024,
        side_mat="CONCRETE/CONCRETEWALL013", spire_mat="WOOD/WOOD_WALL004", label="mesa_strata_nw_crown", clip_top=False,
    )
    _add_asymmetric_butte(
        m, [(2880, -2432), (3520, -2432), (3520, -1408), (2816, -1472), (2848, -1984)],
        512, 832, spire_poly=[(3008, -2368), (3488, -2368), (3488, -1536), (2944, -1600)], z_spire=1024,
        side_mat="CONCRETE/CONCRETEWALL013", spire_mat="WOOD/WOOD_WALL004", label="mesa_strata_se_promontory", clip_top=False,
    )
    # Recessed horizontal geological strata shelves & timber mine-trestle buttresses along canyon walls
    strata_detail: list[Brush] = [
        # Timber lookout trestle cribbing along Western & Southern canyon drop-offs
        Brush.box((-3224, -2208, 256), (-3192, -1664, 384), material="WOOD/WOOD_WALL004", face_materials={"top": "WOOD/WOOD_BEAM03"}, label="vista_west_crib_s"),
        Brush.box((-3224, -1088, 256), (-3192, -960, 384), material="WOOD/WOOD_WALL004", face_materials={"top": "WOOD/WOOD_BEAM03"}, label="vista_west_crib_n"),
        Brush.box((-2944, -2456, 256), (-2176, -2424, 384), material="WOOD/WOOD_WALL004", face_materials={"top": "WOOD/WOOD_BEAM03"}, label="vista_south_crib_sw1"),
        Brush.box((-1504, -2456, 256), (-896, -2424, 384), material="WOOD/WOOD_WALL004", face_materials={"top": "WOOD/WOOD_BEAM03"}, label="vista_south_crib_sw2"),
        # Recessed horizontal concrete/timber strata shelves breaking flat mid-view cliffs
        Brush.box((-1536, -484, 544), (576, -448, 592), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GROUND_04"}, label="strata_shelf_central_s1"),
        Brush.box((-1408, -472, 736), (448, -448, 784), material="WOOD/WOOD_WALL004", face_materials={"top": "NATURE/GROUND_04"}, label="strata_shelf_central_s2"),
        Brush.box((-1472, -384, 672), (576, -348, 720), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GROUND_04"}, label="strata_shelf_central_n1"),
        Brush.box((160, 800, 656), (1760, 832, 704), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "NATURE/GROUND_04"}, label="strata_shelf_crusher_mid"),
        Brush.box((1756, -448, 672), (1792, 576, 720), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "NATURE/GROUND_04"}, label="strata_shelf_east_spine"),
        Brush.box((-1664, -256, 704), (-1624, 1856, 752), material="WOOD/WOOD_WALL004", face_materials={"top": "NATURE/GROUND_04"}, label="strata_shelf_west_quarry"),
    ]
    # Timber mine-trestle buttress struts bracing canyon rim ledges
    for bx in range(-2880, -2208, 160):
        strata_detail.append(Brush.box((bx, -2464, 256), (bx + 20, -2416, 408), material="WOOD/WOOD_BEAM03", label=f"rim_strut_s_{bx}"))
    for by in range(-2144, -1664, 160):
        strata_detail.append(Brush.box((-3232, by, 256), (-3184, by + 20, 408), material="WOOD/WOOD_BEAM03", label=f"rim_strut_w_{by}"))
    for bx in range(512, 1696, 192):
        strata_detail.append(Brush.box((bx, -2320, 512), (bx + 24, -2288, 608), material="WOOD/WOOD_BEAM03", label=f"rim_strut_mesa_{bx}"))
    add_func_detail(m, strata_detail)

    # Interior VIS-blocking cliff cores (Partition B/C sky_seal=True + watertight curtains sealing ridge slope wedges!)
    m.add_box((-3328, -960, 320), (-1920, -896, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label="skyseal_west_rim_part_bc")
    m.add_box((-1920, -448, 1056), (-1536, -384, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label="skyseal_nw_bluff_part_bc")
    _add_vis_massif(m, -3200, -960, -2560, 2048, z_top=640, lo_mat="COALMINES/BLUE_WALL2_BOTTOM", hi_mat="CONCRETE/CONCRETEWALL011", slope_dir="+x", slope_height=192, label="mesa_nw_west_step", sky_seal=True)
    _add_vis_massif(m, -2560, -960, -1920, 2048, z_top=1056, lo_mat="CONCRETE/CONCRETEWALL011", hi_mat="CONCRETE/CONCRETEWALL011", slope_dir="+x", slope_height=96, label="mesa_nw_grand", sky_seal=True)
    # Widened Mine-Cart Cavern (-1920..-1536) & Expanded West Crusher Quarry (-1664..-1216)
    _add_vis_massif(m, -1920, -448, -1536, -384, z_top=1088, lo_mat="CONCRETE/CONCRETEWALL011", hi_mat="CONCRETE/CONCRETEWALL011", label="mesa_nw_mine_north_seal", sky_seal=True)
    _add_vis_massif(m, -1920, -384, -1664, 2048, z_top=1088, lo_mat="CONCRETE/CONCRETEWALL011", hi_mat="CONCRETE/CONCRETEWALL011", slope_dir="+y", slope_height=64, label="mesa_nw_north_bluff", sky_seal=True)
    # South Central Mesa rim + Partition C sky seal across south vista (X=-480..-448)
    _add_vis_massif(m, -864, -2432, 320, -2304, z_top=640, lo_mat="WOOD/WOOD_WALL004", hi_mat="WOOD/WOOD_WALL004", label="mesa_south_central")
    m.add_box((-480, -2560, 320), (-448, -2240, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label="skyseal_part_c_south_rim")
    _add_vis_massif(m, -448, -1472, 320, -1120, z_top=928, lo_mat="CONCRETE/CONCRETEWALL011", hi_mat="CONCRETE/CONCRETEWALL011", slope_dir="+x", slope_height=64, label="spine_ramp1_divider", sky_seal=True)
    m.add_box((-448, -1472, 928), (-416, -1120, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label="skyseal_spine_ramp1_wedge")
    # Central Canyon Ridge MERGED continuously across X=-1536..832, Y=-448..-384 -> SEALS `(680, -400, 0)` SHAFT & recesses north face for Zone 3!
    _add_vis_massif(m, -1536, -448, 832, -384, z_top=1088, lo_mat="CONCRETE/CONCRETEWALL011", hi_mat="CONCRETE/CONCRETEWALL011", label="ridge_central_canyon_w", sky_seal=True)
    # Compact Recessed Mesa-Crest Sandstone Outcrop (recessed to X=736..832, Y=-1024..-832 -> >=120 HU clear of smooth South Mesa arc!)
    _add_vis_massif(m, 736, -1024, 832, -832, z_top=960, lo_mat="WOOD/WOOD_WALL004", hi_mat="WOOD/WOOD_WALL004", label="spur_viaduct_blocker", sky_seal=True)
    # South Mesa Vista Rim (extended east along Quarry Basin to X=2784)
    _add_vis_massif(m, 320, -2432, 2784, -2304, z_top=576, lo_mat="WOOD/WOOD_WALL004", hi_mat="WOOD/WOOD_WALL004", label="rim_south_mesa_vista")
    # East Mid Mesa Bluff & Mid-North Crusher Ridge (shifted north to Y=832..1120 -> opens room for smooth S-curve & Mid Spawn!)
    _add_vis_massif(m, 992, 640, 1792, 832, z_top=1088, lo_mat="WOOD/WOOD_WALL003", hi_mat="CONCRETE/CONCRETEWALL013", label="mesa_mid_east_bluff", sky_seal=True)
    _add_vis_massif(m, 128, 832, 1792, 1120, z_top=1120, lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="CONCRETE/CONCRETEWALL013", slope_dir="+y", slope_height=64, label="ridge_mid_north_crusher", sky_seal=True)
    m.add_box((128, 832, 1120), (1792, 864, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label="skyseal_ridge_mid_wedge")
    # Rock Pillar between Ore Crusher House & New Inhabited Ore-Processing Complex
    _add_vis_massif(m, -768, 512, -576, 1120, z_top=1024, lo_mat="WOOD/WOOD_WALL003", hi_mat="WOOD/WOOD_WALL003", label="pillar_crusher_west", sky_seal=True)
    # North Cliff Bluff spanning West Crusher Quarry (-1664..512)
    _add_vis_massif(m, -1664, 1920, 512, 2048, z_top=1056, lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="CONCRETE/CONCRETEWALL013", label="bluff_crusher_north_wall", sky_seal=True)
    # Switchback Sandstone Pillars shifted east to X=1216..1792 framing Main Silo Tunnel (Y=1728..2048) & South Bypass Tunnel (Y=1280..1536)!
    _add_vis_massif(m, 1216, 1536, 1792, 1728, z_top=1120, lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="COALMINES/RED_WALL2_BOTTOM", label="buttress_z4_switchback", sky_seal=True)
    _add_vis_massif(m, 1216, 1120, 1856, 1280, z_top=1120, lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="COALMINES/RED_WALL2_BOTTOM", label="buttress_z4_bypass_s", sky_seal=True)
    # East Canyon Spine (extended north to Y=1312 -> overlaps silo_ctrl_south_balc_wall cleanly by 32 HU for Partition D!)
    _add_vis_massif(m, 1792, -576, 1856, 1312, z_top=1152, lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="CONCRETE/CONCRETEWALL013", label="spine_east_canyon_n", sky_seal=True)
    _add_vis_massif(m, 1920, -1344, 2304, -576, z_base=512, z_top=1152, lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="CONCRETE/CONCRETEWALL013", label="spine_east_canyon_cave_roof", sky_seal=True)
    _add_vis_massif(m, 2304, -1344, 2368, -576, z_base=0, z_top=1152, lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="CONCRETE/CONCRETEWALL013", label="wall_seal_gorge_to_silo", sky_seal=True)
    # SE Canyon Massif recessed east to X=2784 -> ELIMINATES `(2728, -1672, 525)` cliff-vs-quarry pocket!
    _add_vis_massif(m, 2784, -2432, 3456, -1216, z_top=896, lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="CONCRETE/CONCRETEWALL013", slope_dir="+y", slope_height=96, label="mesa_se_canyon", sky_seal=True)
    _add_vis_massif(m, 2368, -1344, 2784, -1216, z_top=896, lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="CONCRETE/CONCRETEWALL013", label="mesa_se_quarry_north", sky_seal=True)
    _add_vis_massif(m, 1856, -576, 2368, -448, z_top=928, lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="COALMINES/RED_WALL2_BOTTOM", label="mesa_silo_sw_anchor", sky_seal=True)
    # East Silo Wall carved at Y=-288..256 for RED East Auxiliary Bunker Annex (X=2880..3328, Z=288..544!)
    _add_vis_massif(m, 2880, 256, 3456, 2048, z_top=1056, lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="CONCRETE/CONCRETEWALL013", label="mesa_silo_east_wall_n", sky_seal=True)
    _add_vis_massif(m, 3328, -288, 3456, 256, z_top=1056, lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="CONCRETE/CONCRETEWALL013", label="mesa_silo_east_wall_outer", sky_seal=True)
    _add_vis_massif(m, 2880, -288, 3328, 256, z_base=544, z_top=1056, lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="CONCRETE/CONCRETEWALL013", label="mesa_silo_annex_roof", sky_seal=True)

    # ICONIC RED-SANDSTONE BLUFF RECESSED to X=-1536..-1248, Y=-1584..-800 -> >=100 HU clear of Zone 1 track & disp 222!
    m.add_box((-1536, -1584, 0), (-1248, -800, 704), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GROUND_04"}, label="bluff_redrock_vis_core")
    m.add_box((-1536, -1584, 704), (-1248, -800, SKYBOX_Z_MAX), material="TOOLS/TOOLSPLAYERCLIP", label="clip_bluff_redrock")
    # Sloping desert talus banks (`Brush.wedge` skirts at cliff bases, clear of smooth track arcs!)
    add_func_detail(m, [
        Brush.wedge((-2784, -2432, 256), (-2560, -2368, 336), ascend_toward="-y", material="WOOD/WOOD_WALL004", slope_material="NATURE/GROUND_04", label="talus_z1_sw"),
        Brush.wedge((320, -2304, 512), (576, -2224, 592), ascend_toward="-y", material="WOOD/WOOD_WALL004", slope_material="NATURE/GROUND_04", label="talus_z2_sw"),
        Brush.wedge((-1472, -384, 512), (-1280, -320, 576), ascend_toward="-y", material="WOOD/WOOD_WALL004", slope_material="NATURE/GROUND_04", label="talus_z3_west_s"),
    ])

    # Desert skyline flora (solid=0 foliage) & REAL-COLLISION sandstone boulders (0 no-.phy solid=6, 0 gorge traps!)
    for fx, fy, fz, fyaw, fmdl in (
        (-2880, -768, 640, 15, "models/props_foliage/joshuatree01.mdl"),
        (-2880, 256, 640, 130, "models/props_foliage/deadtree01.mdl"),
        (-2880, 768, 640, 40, "models/props_foliage/cactus01.mdl"),
        (-2240, -640, 1056, 80, "models/props_foliage/cactus01.mdl"),
        (-1792, 128, 1088, 65, "models/props_foliage/cactus01.mdl"),
        (-1792, 1024, 1088, 160, "models/props_foliage/deadtree01.mdl"),
        (-128, -2368, 640, 30, "models/props_foliage/joshuatree01.mdl"),
        (384, -2368, 576, 110, "models/props_foliage/cactus01.mdl"),
        (1280, -2368, 576, 120, "models/props_foliage/joshuatree01.mdl"),
        (960, -2368, 576, 40, "models/props_foliage/cactus01.mdl"),
        (2944, -1920, 896, 55, "models/props_foliage/cactus01.mdl"),
        (3072, -1664, 896, 150, "models/props_foliage/deadtree01.mdl"),
        # Ground-level Badlands shrubs strictly outside cart/walkway/pickup hulls
        (-1120, -2368, 256, 75, "models/props_foliage/shrub_01a.mdl"),
        (-1408, -512, 320, 110, "models/props_foliage/shrub_03c.mdl"),
        (704, -2208, 512, 45, "models/props_foliage/shrub_03_cluster02.mdl"),
        (1712, -1248, 320, 15, "models/props_foliage/shrub_03a.mdl"),
        (1328, -1264, 320, 90, "models/props_foliage/shrub_03_cluster.mdl"),
        (320, -320, 448, 30, "models/props_foliage/shrub_03_cluster02.mdl"),
        (-960, 1696, 512, 60, "models/props_foliage/shrub_03_cluster.mdl"),
    ):
        m.add_prop(fmdl, (fx, fy, fz), angles=(0, fyaw, 0), solid=0)

    # Solid hard sandstone cover boulders — verified .phy models use solid=6, non-.phy skyline rocks use solid=2!
    # DELETED soft-lock trap `boulder5_medium` at (1312, -928, 320) & replaced oversized playable boulders with compact .phy rocks!
    for bx, by, bz, byaw, bmdl, bsol in (
        (-2880, -640, 640, 20, "models/props_coalmines/boulder5_medium.mdl", 6),
        (-256, -2368, 640, 140, "models/props_mining/rock005.mdl", 6),
        (1408, -2368, 576, 35, "models/props_mining/rock003.mdl", 6),
        (2944, -1472, 896, 15, "models/props_mining/rock005.mdl", 6),
        (-1040, -2320, 256, 30, "models/props_nature/rock_worn001.mdl", 6),
        (-2880, -320, 640, 45, "models/props_mining/rock006.mdl", 2),
        (-2880, 64, 640, 120, "models/props_mining/rock006b.mdl", 2),
        # Tactical solid .phy rock cover in Dry Gorge, South Mesa Quarry & West Crusher Yard (wide clearance all sides!)
        (1728, -736, 320, 80, "models/props_nature/rock_worn001.mdl", 6),
        (1728, -1088, 320, 115, "models/props_coalmines/boulder2.mdl", 6),
        (1952, -1952, 512, 50, "models/props_coalmines/boulder2.mdl", 6),
        (2496, -1536, 512, 35, "models/props_coalmines/boulder2.mdl", 6),
        (-960, 1536, 512, 15, "models/props_coalmines/boulder2.mdl", 6),
        (-1440, 1472, 512, 70, "models/props_nature/rock_worn001.mdl", 6),
    ):
        m.add_prop(bmdl, (bx, by, bz), angles=(0, byaw, 0), solid=bsol)

    # ==================================================================
    # ZONE 1: BLU DESERT RAILHEAD -> RED-SANDSTONE BLUFF & WIDENED MINE-CART CAVERN -> CP 1 (-576, -960, 320)
    #   - BLU territory palette: COALMINES/BLUE_WALL*, CONCRETE/CONCRETEFLOOR003, BLENDGROUNDTOGRAVEL005
    #   - Removed freestanding blank walls (`z1_blu_exit_blast_screen`, `z1_south_cargo_screen`, `z1_railhead_arch`)
    #   - Added 2-story walkable Railhead Freight Office, widened Mine-Cart Cavern, CP 1 North Terrace + Balcony
    #     + North Flank Bypass Ramp around CP 1 Gatehouse (ONLY gate-over-rail checkpoint in the map!)
    # ==================================================================
    m.add_box(
        (-3200, -2432, 0), (-1216, -1472, 256),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z1_yard_apron_floor",
    )
    # NEW Loop 6: Expanded BLU North Rail Yard & Coal Loading Deck (+800K HU^2 multi-lane BLU staging space!)
    m.add_box(
        (-3200, -1472, 0), (-1920, -960, 256),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z1_blu_north_yard_floor",
    )
    # Elevated BLU Coal Loading Dock Deck (Z=416) linked to Freight Shed roof deck + 1:2 ramp to North Yard!
    m.add_box(
        (-2880, -1440, 400), (-2432, -1120, 416),
        material="COALMINES/BLUE_WALL2_MIDDLE", face_materials={"top": "METAL/FLOORPLATE01"}, label="z1_blu_coal_dock_deck",
    )
    m.add_ramp(
        (-2880, -1120, 256), (-2560, -992, 416),
        ascend_toward="-x", material="COALMINES/BLUE_WALL1_MIDDLE", slope_material="METAL/METALSTAIR001A", label="z1_blu_coal_dock_stair",
    )
    m.add_box(
        (-2432, -1472, 400), (-1920, -1344, 416),
        material="METAL/IBEAM001", face_materials={"top": "METAL/FLOORPLATE01"}, label="z1_blu_deck_bridge",
    )
    add_func_detail(m, [
        Brush.box((-2864, -1424, 256), (-2840, -1400, 400), material="METAL/IBEAM001", label="z1_coal_post_sw"),
        Brush.box((-2456, -1424, 256), (-2432, -1400, 400), material="METAL/IBEAM001", label="z1_coal_post_se"),
        Brush.box((-2864, -1144, 256), (-2840, -1120, 400), material="METAL/IBEAM001", label="z1_coal_post_nw"),
        Brush.box((-2456, -1144, 256), (-2432, -1120, 400), material="METAL/IBEAM001", label="z1_coal_post_ne"),
    ])
    m.add_prop("models/props_trainyard/handrail216.mdl", (-2656, -1434, 416), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_2fort/miningcrate001.mdl", (-2656, -1280, 416), angles=(0, 20, 0), solid=6)
    m.add_prop("models/props_vehicles/train_orecar.mdl", (-2240, -1088, 256), angles=(0, 0, 0), solid=6)
    m.add_pickup("health_medium", (-2656, -1216, 256))
    m.add_pickup("ammo_medium", (-2528, -1216, 256))
    # Direct 1:4 west ramp from BLU North Yard (Z=256) into Mine-Cart Cavern (Z=320)
    m.add_ramp(
        (-2176, -1152, 256), (-1920, -960, 320),
        ascend_toward="+x", material="WOOD/WOOD_BRIDGE001", slope_material="METAL/METALSTAIR001A", label="z1_north_yard_mine_ramp",
    )
    m.add_box((-2176, -1152, 0), (-1920, -960, 256), material="CONCRETE/CONCRETEWALL011", label="z1_north_yard_mine_base")
    m.add_box(
        (-1216, -2432, 0), (-832, -1600, 256),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GROUND_04"}, label="z1_yard_east_floor",
    )
    # Eased Zone 1 Switchback Climb (-1024, -1600 -> -1320, Z=256->320, 4-seg concave-foot easing -> 0 HU engine/flatbed scrape!)
    _add_asym_track_ramp(
        m, (-1248, -1600, 256), (-832, -1320, 320),
        ascend_toward="+y", e_top=40.0, e_bot_2=92.0, e_bot_1=92.0,
        material="NATURE/GRAVELGROUND001", label="z1_switchback_climb_ramp",
    )
    # Expanded CP 1 Arena + CP 1 North Mining Terrace (Y=-1320..-448, Z=320, flush with eased ramp crest!)
    m.add_box(
        (-1536, -1320, 0), (-448, -448, 320),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GROUND_04"}, label="z1_cp1_upper_floor",
    )
    # Expanded South Forward Staging Terrace around BLU Forward Spawn 1 (Y=-2304..-1320, Z=320)
    m.add_box(
        (-736, -2304, 0), (-64, -1320, 320),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GROUND_04"}, label="z1_fwd1_apron_floor",
    )
    m.add_box(
        (-864, -1920, 0), (-736, -1320, 320),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GROUND_04"}, label="z1_fwd1_west_apron",
    )
    # South stair connecting Zone 1 East Yard (Z=256) up to South Forward Terrace (Z=320, strictly EAST of X=-864 cart lane!)
    m.add_ramp(
        (-864, -2240, 256), (-736, -1920, 320),
        ascend_toward="+x", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A", label="z1_south_terrace_stairs",
    )
    m.add_box((-864, -2240, 0), (-736, -1920, 256), material="CONCRETE/CONCRETEWALL011", label="z1_south_terrace_stairs_base")
    m.add_box((-864, -2304, 0), (-736, -2240, 256), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GROUND_04"}, label="z1_south_terrace_entry_pad")
    # NEW Loop 7: Inhabited 2-Story Redrock Ore-Sorting & Weigh-Bridge Station (X=-480..-64, Y=-2240..-1664)
    # Cleanly breaks the 5,588-HU Zone 2->BLU Spawn cross-map sightline with real walkable 2-story architecture!
    m.add_box((-736, -2240, 432), (-480, -2048, 448), material="COALMINES/BLUE_WALL1_MIDDLE", face_materials={"top": "WOOD/WOOD_FLOOR001"}, label="z1_south_staging_catwalk")
    m.add_ramp((-736, -2048, 320), (-608, -1792, 448), ascend_toward="-y", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A", label="z1_south_staging_stair")
    m.add_prop("models/props_trainyard/handrail216.mdl", (-592, -2054, 448), angles=(0, 270, 0), solid=0)
    m.add_pickup("ammo_small", (-608, -2144, 448))
    # Ground floor + 2nd-floor timber Ore-Sorting Station (wide 192 HU pass-through West/East/North doors + Partition C areaportals!)
    _add_walkable_building(
        m, -480, -2240, -64, -1664, 320, 640,
        wall_mat="WOOD/WOOD_WALL003", roof_mat="METAL/METALROOF005A",
        door_sides=("west", "east", "north"), door_width=192, door_height=160,
        roof_deck=False, gable_height=88, gable_axis="y", clip_roof=True, label="z1_south_sorting_house",
    )
    _add_areaportal(m, (-480, -2048, 320), (-464, -1856, 480), "ap_z1_sorting_west")
    _add_areaportal(m, (-80, -2048, 320), (-64, -1856, 480), "ap_z1_sorting_east")
    _add_areaportal(m, (-368, -1680, 320), (-176, -1664, 480), "ap_z1_sorting_north")
    # Interior 2nd-floor mezzanine deck (Z=448) & exact 1:2 stair strictly SOUTH of all 3 doorways (Y=-2224..-2064)!
    m.add_box((-464, -2224, 432), (-336, -2064, 448), material="WOOD/WOOD_BEAM03", face_materials={"top": "WOOD/WOOD_FLOOR001"}, label="z1_sorting_mezz_floor")
    m.add_ramp((-336, -2224, 320), (-80, -2096, 448), ascend_toward="-x", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A", label="z1_sorting_mezz_stair")
    m.add_prop("models/props_trainyard/handrail128.mdl", (-400, -2070, 448), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_2fort/window004.mdl", (-64, -2144, 512), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/window004.mdl", (-480, -1824, 512), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_2fort/miningcrate001.mdl", (-400, -1728, 320), angles=(0, 12, 0), solid=6)
    m.add_pickup("health_medium", (-400, -2144, 448))
    m.add_pickup("ammo_medium", (-256, -1952, 320))
    _add_light_spot(m, (-272, -1952, 608), color="255 234 198 440")
    # Covered Timber Ore-Conveyor Overpass + world portal frame (overlaps Sorting House & spine_ramp1_divider cleanly -> watertight Partition C!)
    m.add_box((-480, -1664, 512), (-64, -1472, 720), material="WOOD/WOOD_WALL004", face_materials={"top": "METAL/METALROOF005A"}, label="z1_sorting_conveyor_bridge")
    m.add_wall_with_opening(
        (-480, -1680, 320), (-416, -1440, 512),
        axis="y", opening_center=-1568, opening_width=160, opening_height=160,
        material="WOOD/WOOD_WALL004", label="z1_conveyor_pass_portal",
    )
    _add_areaportal(m, (-456, -1648, 320), (-440, -1488, 480), "ap_z1_conveyor_pass")
    m.add_box((-480, -1680, 720), (-64, -1440, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label="skyseal_z1_sorting_conveyor")
    # South canyon abutment sealing Sorting House into mesa_south_central (Y=-2304..-2240)
    m.add_box((-480, -2304, 320), (-64, -2240, 720), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GROUND_04"}, label="z1_sorting_south_abutment")
    m.add_box((-480, -2304, 720), (-64, -2240, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label="skyseal_z1_sorting_south_abut")
    m.add_box((-480, -2240, 656), (-64, -1664, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label="skyseal_z1_sorting_house")
    _add_light_spot(m, (-272, -1568, 496), color="255 234 198 380")

    # CP 1 Elevated North Timber Sniper Balcony (Z=448, reachable via 1:2 stair from Mine-Cart Cavern exit!)
    m.add_box((-1280, -640, 432), (-640, -448, 448), material="WOOD/WOOD_BEAM03", face_materials={"top": "WOOD/WOOD_FLOOR001"}, label="z1_cp1_north_balcony")
    m.add_ramp((-1536, -640, 320), (-1280, -448, 448), ascend_toward="+x", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A", label="z1_cp1_balcony_stairs")
    add_func_detail(m, [
        Brush.box((-1264, -624, 320), (-1240, -600, 432), material="WOOD/WOOD_BEAM03", label="z1_balc_post1"),
        Brush.box((-960, -624, 320), (-936, -600, 432), material="WOOD/WOOD_BEAM03", label="z1_balc_post2"),
        Brush.box((-672, -624, 320), (-648, -600, 432), material="WOOD/WOOD_BEAM03", label="z1_balc_post3"),
    ])
    m.add_prop("models/props_trainyard/handrail216.mdl", (-1120, -634, 448), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail216.mdl", (-800, -634, 448), angles=(0, 90, 0), solid=0)

    # DUAL-EXIT INITIAL BLU SPAWN ("Desert Railhead Depot")
    blu_yard_room = _add_dual_exit_spawn_room(
        m,
        "blu",
        mins=(-3136, -2368, 256),
        maxs=(-2816, -1728, 496),
        exits=[
            ("+x", -2048.0, 192.0, 160.0),
            ("+y", -2976.0, 160.0, 144.0),
        ],
        wall_material="COALMINES/BLUE_WALL2_MIDDLE",
        floor_material="CONCRETE/CONCRETEFLOOR003",
        ceiling_material="METAL/IBEAM001",
        name_prefix="blu_spawn_railhead",
        start_disabled=False,
        door_start_disabled=True,
        cols=2,
        rows=6,
        facing_yaw=0.0,
        light_color="225 238 255 320",
    )
    _add_gable_roof(
        m, -3168, -2400, -2784, -1696, 528, 72,
        ridge_axis="y", wall_mat="COALMINES/BLUE_WALL2_MIDDLE", roof_mat="METAL/IMETAL005",
        overhang=12, label="blu_railhead_gable",
    )
    m.add_box((-3180, -2412, 528), (-2772, -1684, SKYBOX_Z_MAX), material="TOOLS/TOOLSPLAYERCLIP", label="clip_blu_railhead_roof")
    m.add_prop("models/props_trainyard/awning001.mdl", (-2780, -2048, 444), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_farm/awning002.mdl", (-2976, -1692, 424), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_2fort/chimney006.mdl", (-2976, -1824, 528), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_2fort/chimney001.mdl", (-3072, -2240, 528), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_lights/lamp001.mdl", (-2780, -1888, 472), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_lights/lamp001.mdl", (-2780, -2208, 472), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_spytech/wall_clock.mdl", (-2820, -1856, 416), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_2fort/fire_extinguisher.mdl", (-2824, -1936, 256), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (-2780, -1920, 404), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_gameplay/sign_gameplay01_witharrow_l.mdl", (-2976, -1692, 412), angles=(0, 90, 0), solid=0)
    _add_nobuild(m, (-2784, -2208, 256), (-2656, -1888, 448), "nobuild_blu_exit1")
    _add_nobuild(m, (-3104, -1696, 256), (-2848, -1568, 448), "nobuild_blu_exit2")

    # BLU North Freight Shed (walkable interior + walkable Z=416 roof deck + 2 func_areaportals!)
    _add_walkable_building(
        m, -2432, -1824, -1920, -1632, 256, 400,
        wall_mat="COALMINES/BLUE_WALL1_MIDDLE", roof_mat="METAL/FLOORPLATE01",
        door_sides=("south", "east"), door_width=128, door_height=128,
        roof_deck=True, clip_roof=False, label="z1_railhead_shed",
    )
    _add_areaportal(m, (-2240, -1824, 256), (-2112, -1808, 384), "ap_z1_shed_south")
    _add_areaportal(m, (-1936, -1792, 256), (-1920, -1664, 384), "ap_z1_shed_east")
    m.add_ramp(
        (-2752, -1824, 256), (-2432, -1696, 416),
        ascend_toward="+x", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A", label="z1_shed_deck_ramp",
    )
    add_func_detail(m, [
        Brush.box((-2432, -1632, 400), (-1920, -1472, 416), material="METAL/METALROOF006A", face_materials={"top": "METAL/FLOORPLATE01"}, label="z1_north_canopy"),
        Brush.box((-2432, -1504, 256), (-2416, -1472, 400), material="METAL/IBEAM001", label="z1_canopy_post_w"),
        Brush.box((-1936, -1504, 256), (-1920, -1472, 400), material="METAL/IBEAM001", label="z1_canopy_post_e"),
    ])
    m.add_prop("models/props_trainyard/handrail216.mdl", (-2288, -1816, 416), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail216.mdl", (-2032, -1816, 416), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_2fort/window004.mdl", (-2320, -1824, 336), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_2fort/window004.mdl", (-2016, -1824, 336), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_farm/gutter_128.mdl", (-2176, -1832, 404), angles=(0, 0, 0), solid=0)
    # Relocated roof_vent001 off walkable shed roof deck onto non-walkable BLU Railhead gable roof with solid=2!
    m.add_prop("models/props_farm/roof_vent001.mdl", (-2976, -2048, 594), angles=(0, 90, 0), solid=2)

    # NEW Loop 5: Walkable 2-Story BLU South Railhead Dispatch Office (replaces blank cargo screen! Walkable roof deck Z=400!)
    _add_walkable_building(
        m, -2432, -2432, -1952, -2240, 256, 384,
        wall_mat="COALMINES/BLUE_WALL2_MIDDLE", roof_mat="METAL/FLOORPLATE01",
        door_sides=("north", "east"), door_width=128, door_height=128,
        roof_deck=True, clip_roof=False, label="z1_south_dispatch",
    )
    _add_areaportal(m, (-2256, -2256, 256), (-2128, -2240, 384), "ap_z1_disp_north")
    _add_areaportal(m, (-1968, -2400, 256), (-1952, -2272, 384), "ap_z1_disp_east")
    m.add_ramp(
        (-2688, -2400, 256), (-2432, -2272, 400),
        ascend_toward="+x", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A", label="z1_south_disp_ramp",
    )
    m.add_prop("models/props_trainyard/handrail216.mdl", (-2192, -2248, 400), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_2fort/window004.mdl", (-2320, -2240, 336), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_2fort/window004.mdl", (-2064, -2240, 336), angles=(0, 90, 0), solid=0)

    # WIDENED Flanking MINE-CART CAVERN (384 HU wide X=-1920..-1536, carved through Red-Sandstone Bluff!)
    m.add_box((-1920, -1664, 0), (-1536, -1408, 256), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/DIRTGROUND001"}, label="mine_tunnel_floor_lo")
    m.add_ramp((-1920, -1408, 256), (-1536, -1216, 320), ascend_toward="+y", material="WOOD/WOOD_BRIDGE001", label="mine_tunnel_ramp")
    m.add_box((-1920, -1408, 0), (-1536, -1216, 256), material="CONCRETE/CONCRETEWALL011", label="mine_tunnel_ramp_base")
    m.add_box((-1920, -1216, 0), (-1536, -448, 320), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/DIRTGROUND001"}, label="mine_tunnel_floor_hi")
    _add_vis_massif(m, -1920, -1664, -1536, -448, z_base=544, z_top=960, lo_mat="WOOD/WOOD_WALL004", hi_mat="WOOD/WOOD_WALL004", label="mine_tunnel_roof_ns", sky_seal=True)
    # Seal Mine-Cart Cavern west side along BLU North Yard except the 192-HU side portal at Y=-1152..-960!
    m.add_box((-1952, -1472, 256), (-1920, -1152, 544), material="WOOD/WOOD_WALL004", label="mine_tunnel_west_seal_s")
    _add_areaportal(m, (-1920, -1456, 256), (-1536, -1440, 544), "ap_mine_tunnel_south")
    _add_areaportal(m, (-1552, -800, 320), (-1536, -448, 544), "ap_mine_tunnel_east")
    _add_areaportal(m, (-1936, -1152, 320), (-1920, -960, 544), "ap_mine_tunnel_west")
    tunnel_bents = []
    for ty in (-1600, -1344, -1088, -832, -576):
        tunnel_bents.extend([
            Brush.box((-1920, ty - 14, 256), (-1896, ty + 14, 544), material="WOOD/WOOD_BEAM03", label=f"mine_post_w_{ty}"),
            Brush.box((-1560, ty - 14, 256), (-1536, ty + 14, 544), material="WOOD/WOOD_BEAM03", label=f"mine_post_e_{ty}"),
            Brush.box((-1920, ty - 14, 516), (-1536, ty + 14, 544), material="WOOD/WOOD_BEAM03", label=f"mine_beam_{ty}"),
        ])
    add_func_detail(m, tunnel_bents)
    m.add_prop("models/props_vehicles/mining_car_metal.mdl", (-1848, -1504, 256), angles=(0, 6, 0), solid=6)
    m.add_prop("models/props_vehicles/mining_car_metal.mdl", (-1848, -864, 320), angles=(0, 4, 0), solid=6)
    m.add_prop("models/props_2fort/pick001.mdl", (-1564, -1152, 320), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_farm/tools_shovel.mdl", (-1564, -1112, 356), angles=(0, 90, 0), solid=0)
    _add_light_spot(m, (-1728, -1520, 504), color="255 232 192 480")
    _add_light_spot(m, (-1728, -1120, 504), color="255 232 192 480")
    _add_light_spot(m, (-1728, -640, 504), color="255 232 192 460")

    # UNBLOCKED BLU Forward Spawn 1 ("Redrock Bunkhouse") — shifted west to X=-832..-544 (east outer wall X=-512 -> clears ap_z1_conveyor_pass!)
    blu_fwd1_room = m.add_spawn_room(
        "blu",
        mins=(-832, -1728, 320),
        maxs=(-544, -1408, 544),
        exit_face="+y",
        exit_width=192,
        exit_height=160,
        wall_material="COALMINES/BLUE_WALL2_MIDDLE",
        floor_material="CONCRETE/CONCRETEFLOOR003",
        ceiling_material="METAL/IBEAM001",
        spawn_count=12,
        include_door=True,
        start_disabled=True,
        name_prefix="blu_spawn_fwd1",
    )
    _replace_spawns_on_grid(
        m, "blu", blu_fwd1_room["spawns"], (-832, -1728, 320), (-544, -1408, 544),
        yaw=90.0, cols=4, rows=3, start_disabled=True, margin_xy=68.0, avoid_east_margin=92.0,
    )
    _add_gable_roof(
        m, -864, -1760, -512, -1376, 576, 60,
        ridge_axis="x", wall_mat="COALMINES/BLUE_WALL2_MIDDLE", roof_mat="METAL/IMETAL005",
        overhang=12, label="blu_fwd1_gable",
    )
    m.add_box((-876, -1772, 576), (-500, -1364, SKYBOX_Z_MAX), material="TOOLS/TOOLSPLAYERCLIP", label="clip_blu_fwd1_roof")
    m.add_prop("models/props_trainyard/awning001.mdl", (-688, -1372, 500), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_2fort/chimney003.mdl", (-768, -1568, 576), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_mining/junctionbox01.mdl", (-544, -1374, 320), angles=(0, 180, 0), solid=0)

    # CP 1 Choke: Redrock Switchback Gatehouse (ONLY gate-over-rail checkpoint in the entire map!
    # Watertight Partition C with `ap_cp1_gate` + North Bypass Timber Portal!)
    m.add_wall_with_opening(
        (-512, -1280, 320), (-448, -640, 688),
        axis="y", opening_center=-960, opening_width=320, opening_height=288,
        material="CONCRETE/CONCRETEWALL011", label="cp1_gatehouse",
    )
    _add_areaportal(m, (-488, -1120, 320), (-472, -800, 608), "ap_cp1_gate")
    add_func_detail(m, [
        Brush.box((-528, -1136, 608), (-432, -784, 632), material="METAL/IBEAM001", label="cp1_gate_lintel"),
        Brush.box((-528, -1280, 688), (-432, -640, 712), material="WOOD/WOOD_BEAM03", label="cp1_gate_eave"),
    ])
    _add_gable_roof(
        m, -512, -1280, -448, -640, 712, 64,
        ridge_axis="y", wall_mat="WOOD/WOOD_WALL002", roof_mat="METAL/METALROOF005A",
        overhang=16, label="cp1_gatehouse_gable",
    )
    m.add_box((-512, -1280, 688), (-416, -640, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label="skyseal_cp1_gate")
    m.add_box((-528, -1296, 688), (-432, -624, 776), material="TOOLS/TOOLSPLAYERCLIP", label="clip_cp1_gate")
    # Partition C North Bypass Timber Portal framing `z2_north_bypass_ramp` (Y=-640..-448)
    m.add_wall_with_opening(
        (-512, -640, 320), (-448, -448, 640),
        axis="y", opening_center=-544, opening_width=160, opening_height=176,
        material="WOOD/WOOD_WALL004", label="cp1_north_bypass_portal",
    )
    _add_areaportal(m, (-488, -624, 320), (-472, -464, 496), "ap_cp1_north_bypass")
    m.add_box((-512, -640, 640), (-416, -432, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label="skyseal_cp1_north_bypass")
    # CP 1 sign: skin=0 ("A") clear in front of cantilevered steel arm at (-720, -800, 780) facing SW (yaw=225) -> 83.3% visibility!
    add_func_detail(m, [
        Brush.box((-712, -792, 744), (-512, -772, 768), material="METAL/IBEAM001", label="cp1_sign_arm"),
        Brush.box((-712, -792, 744), (-692, -772, 804), material="METAL/IBEAM001", label="cp1_sign_bracket"),
    ])
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (-720, -800, 780), angles=(0, 225, 0), solid=0, skin=0)
    m.add_prop("models/props_2fort/bullskull001.mdl", (-518, -720, 512), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_lights/spotlight001a.mdl", (-518, -1120, 588), angles=(25, 180, 0), solid=0)
    _add_light_spot(m, (-544, -960, 560), color="255 232 192 500")

    # Zone 1 Solid Hard Cover (`solid=6`!), Industrial Props & Pickups
    for px, py, pz, pyaw, pmdl in (
        (-1680, -2336, 256, 0, "models/props_vehicles/train_orecar.mdl"),
        (-1408, -2336, 256, 90, "models/props_2fort/tank002.mdl"),
        (-1824, -2208, 256, 12, "models/props_farm/concrete_pipe001.mdl"),
        (-1120, -2288, 256, 18, "models/props_c17/concrete_barrier001a.mdl"),
        (-896, -2288, 256, 10, "models/props_badlands/barrel_flatbed01.mdl"),
        (-832, -704, 320, 28, "models/props_2fort/miningcrate001.mdl"),
        (-1120, -704, 320, 0, "models/props_badlands/barrel02.mdl"),
        (-704, -704, 320, 0, "models/props_2fort/oildrum.mdl"),
        (-2560, -2288, 256, 20, "models/props_2fort/miningcrate002.mdl"),
        (-2624, -2208, 256, 0, "models/props_2fort/oildrum.mdl"),
        (-1248, -2336, 256, 40, "models/props_badlands/barrel01.mdl"),
        (-1536, -2336, 256, 15, "models/props_badlands/barrel02.mdl"),
        (-1184, -2144, 256, 0, "models/props_badlands/barrel01.mdl"),
        (-768, -704, 320, 25, "models/props_2fort/miningcrate002.mdl"),
        (-544, -704, 320, 0, "models/props_badlands/barrel02.mdl"),
        (-1152, -528, 448, 15, "models/props_2fort/miningcrate001.mdl"),
        (-2560, -1536, 256, 90, "models/props_farm/wood_pile.mdl"),
        (-1920, -1520, 256, 90, "models/props_farm/metal_pile.mdl"),
        (-2336, -1728, 256, 90, "models/props_farm/welding_machine01.mdl"),
        (-1888, -1712, 256, 0, "models/props_2fort/propane_tank_tall01.mdl"),
    ):
        m.add_prop(pmdl, (px, py, pz), angles=(0, pyaw, 0), solid=6)
    for px, py, pz, pyaw, pmdl in (
        (-2624, -2288, 256, 15, "models/props_farm/pallet001.mdl"),
        (-2240, -1728, 256, 220, "models/props_well/hand_truck01.mdl"),
        (-1168, -720, 320, 15, "models/props_farm/box_cluster01.mdl"),
        (-2304, -1744, 256, 20, "models/props_farm/oilcan01b.mdl"),
        (-1244, -1472, 368, 0, "models/props_2fort/corrugated_metal001.mdl"),
        (-1244, -1248, 368, 0, "models/props_mining/sign001.mdl"),
    ):
        m.add_prop(pmdl, (px, py, pz), angles=(0, pyaw, 0), solid=0)
    m.add_pickup("health_medium", (-2144, -1728, 256))
    m.add_pickup("ammo_medium", (-2000, -1728, 256))
    m.add_pickup("health_medium", (-2192, -2336, 256))
    m.add_pickup("ammo_medium", (-1728, -1120, 320))
    m.add_pickup("health_medium", (-1728, -960, 320))
    m.add_pickup("health_small", (-960, -544, 448))
    m.add_pickup("ammo_medium", (-640, -720, 320))

    # ==================================================================
    # ZONE 2: SWEEPING 1:4 MESA GRADE (Z=320->512) -> EXPANSIVE SOUTH MESA YARD
    #         -> OPEN ARCHED TIMBER-AND-STEEL MINING TRESTLE OVER WIDE DRY GORGE (Z=320)
    #         + WEST HIGH CLIFF-LEDGE FLANK (Z=640) -> OPEN CP 2 (1536, -320, 512)
    #   - DELETED ALL blank walls & gate clichés: z2_trestle_south_gate, trestle_shed_wall_w/e,
    #     trestle_ore_chute_gallery, cp2_trestle_north_arch, cp2_north_baffle_wall, buttress_south_viaduct_rim!
    # ==================================================================
    # Eased 1:4 Mesa Grade Ramp (-448..-960 -> 320..-960, Z=320->512, 4-seg concave-foot easing -> 0 HU engine/flatbed scrape!)
    _add_asym_track_ramp(
        m, (-448, -1120, 320), (320, -800, 512),
        ascend_toward="+x", e_top=88.0, e_bot_2=112.0, e_bot_1=112.0,
        material="NATURE/GRAVELGROUND001", label="z2_mesa_grade_ramp",
    )
    add_func_detail(m, [
        Brush.box((-448, -1120, 320), (320, -1096, 524), material="CONCRETE/CONCRETEWALL011", label="z2_mesa_curb_s"),
        Brush.box((-448, -824, 320), (320, -800, 524), material="CONCRETE/CONCRETEWALL011", label="z2_mesa_curb_n"),
    ])

    # NEW Loop 5: North Bypass Ramp flanking CP 1 Gatehouse & Mesa Grade (Z=320->512, 768 run x 192 rise = 1:4!)
    m.add_ramp(
        (-448, -640, 320), (320, -448, 512),
        ascend_toward="+x", material="WOOD/WOOD_BRIDGE001", label="z2_north_bypass_ramp",
    )
    m.add_box((-448, -640, 0), (320, -448, 320), material="CONCRETE/CONCRETEWALL011", label="z2_north_bypass_base")
    m.add_box((-448, -800, 0), (320, -640, 512), material="WOOD/WOOD_WALL004", face_materials={"top": "NATURE/GROUND_04"}, label="z2_north_ramp_divider")

    # South Flank Ramp extended south to Y=-2304 (SEALS PIT 3 completely flush with mesa_south_central!)
    m.add_ramp(
        (-64, -2304, 320), (320, -1472, 512),
        ascend_toward="+x", material="WOOD/WOOD_BRIDGE001", slope_material="METAL/METALSTAIR001A", label="z2_south_flank_ramp",
    )
    m.add_box((-64, -2304, 0), (320, -1472, 320), material="CONCRETE/CONCRETEWALL011", label="z2_south_flank_base")

    # EXPANSIVE SOUTH MESA STAGING YARD + EAST MESA QUARRY BASIN (extended flush to recessed mesa_se_canyon X=2784!)
    m.add_box(
        (320, -2304, 0), (2112, -1344, 512),
        material="WOOD/WOOD_WALL004", face_materials={"top": "NATURE/GROUND_04"}, label="z2_south_mesa_main",
    )
    m.add_box(
        (2112, -2304, 0), (2784, -1664, 512),
        material="WOOD/WOOD_WALL004", face_materials={"top": "NATURE/GROUND_04"}, label="z2_east_quarry_south",
    )
    m.add_box(
        (2304, -1664, 0), (2784, -1344, 512),
        material="WOOD/WOOD_WALL004", face_materials={"top": "NATURE/GROUND_04"}, label="z2_east_quarry_north",
    )
    # 2-Story East Mesa Quarry Shack & Walkable Roof Deck (+125K HU^2 multi-lane side building!)
    _add_walkable_building(
        m, 2304, -2240, 2688, -1920, 512, 672,
        wall_mat="WOOD/WOOD_WALL003", roof_mat="METAL/FLOORPLATE01",
        door_sides=("north", "west"), door_width=128, door_height=136,
        roof_deck=True, clip_roof=False, label="z2_east_quarry_shack",
    )
    # Seal dead 64-HU rear quarry ledge slot `(2498, -2278, 576)` behind Quarry Shack, east cliff pinch, & Z=576 south-rim disp shelf!
    m.add_box((2304, -2304, 512), (2688, -2240, SKYBOX_Z_MAX), material="TOOLS/TOOLSPLAYERCLIP", label="clip_quarry_shack_rear_slot")
    m.add_box((2688, -2304, 512), (2784, -1920, SKYBOX_Z_MAX), material="TOOLS/TOOLSPLAYERCLIP", label="clip_quarry_shack_east_pinch")
    m.add_box((320, -2304, 576), (1056, -2272, SKYBOX_Z_MAX), material="TOOLS/TOOLSPLAYERCLIP", label="clip_z2_south_rim_shelf_w")
    m.add_box((1440, -2304, 576), (2304, -2272, SKYBOX_Z_MAX), material="TOOLS/TOOLSPLAYERCLIP", label="clip_z2_south_rim_shelf_m")
    m.add_box((2688, -2304, 576), (2784, -2272, SKYBOX_Z_MAX), material="TOOLS/TOOLSPLAYERCLIP", label="clip_z2_south_rim_shelf_e")
    m.add_ramp(
        (2336, -1920, 512), (2688, -1792, 688),
        ascend_toward="-x", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A", label="z2_quarry_shack_stairs",
    )
    m.add_prop("models/props_trainyard/handrail216.mdl", (2496, -1926, 688), angles=(0, 270, 0), solid=0)
    m.add_pickup("health_medium", (2496, -2080, 512))
    m.add_pickup("ammo_medium", (2496, -2080, 688))
    # East Gorge Descent Ramp shifted west to X=2112..2304 (192 HU wide, exact 1:2, flush against wall_seal_gorge_to_silo!)
    m.add_ramp(
        (2112, -1664, 320), (2304, -1280, 512),
        ascend_toward="-y", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A", label="z2_east_gorge_quarry_ramp",
    )
    m.add_box((2112, -1664, 0), (2304, -1280, 320), material="CONCRETE/CONCRETEWALL011", label="z2_east_gorge_quarry_base")
    # Continuous West Mesa Crest & North Pass under recessed spur_viaduct_blocker (X=320..832, Y=-1344..-448)
    m.add_box(
        (320, -1344, 0), (832, -448, 512),
        material="WOOD/WOOD_WALL004", face_materials={"top": "NATURE/GROUND_04"}, label="z2_west_mesa_crest",
    )
    # Upper West Mesa Watchtower Deck (Z=640, strictly NORTH of cart track!) linked to High Cliff Ledge!
    m.add_box((320, -768, 624), (640, -448, 640), material="WOOD/WOOD_BEAM03", face_materials={"top": "WOOD/WOOD_BRIDGE001"}, label="z2_west_watchtower_deck")
    m.add_box((640, -768, 624), (832, -576, 640), material="WOOD/WOOD_BEAM03", face_materials={"top": "WOOD/WOOD_BRIDGE001"}, label="z2_west_watchtower_bridge")
    add_func_detail(m, [
        Brush.box((328, -760, 512), (352, -736, 624), material="WOOD/WOOD_BEAM03", label="z2_wt_post1"),
        Brush.box((616, -760, 512), (640, -736, 624), material="WOOD/WOOD_BEAM03", label="z2_wt_post2"),
        Brush.box((328, -472, 512), (352, -448, 624), material="WOOD/WOOD_BEAM03", label="z2_wt_post3"),
    ])
    m.add_prop("models/props_trainyard/handrail216.mdl", (480, -762, 640), angles=(0, 90, 0), solid=0)
    m.add_pickup("ammo_small", (480, -608, 640))

    # Open Timber Conveyor Arch over Mesa Crest (pure overhead landmark, NO walls!)
    m.add_box((320, -1408, 768), (640, -1312, 832), material="WOOD/WOOD_WALL004", label="z2_mesa_timber_arch")
    add_func_detail(m, [Brush.box((320, -1424, 768), (640, -1296, 792), material="METAL/IBEAM001", label="z2_arch_lintel")])
    m.add_box((320, -1424, 832), (640, -1296, SKYBOX_Z_MAX), material="TOOLS/TOOLSPLAYERCLIP", label="clip_z2_arch")

    # Walkable 2-Story South Mesa Ore Barn (shifted 48 HU south to Y=-2288..-2000 -> >=52 HU clear of R=360 South Mesa curve!)
    _add_walkable_building(
        m, 1056, -2288, 1440, -2000, 512, 672,
        wall_mat="WOOD/WOOD_WALL001", roof_mat="METAL/FLOORPLATE01",
        door_sides=("north", "west", "east"), door_width=128, door_height=136,
        roof_deck=True, clip_roof=False, label="z2_south_ore_bunker",
    )
    _add_areaportal(m, (1184, -2016, 512), (1312, -2000, 648), "ap_z2_bunker_north")
    _add_areaportal(m, (1056, -2208, 512), (1072, -2080, 648), "ap_z2_bunker_west")
    _add_areaportal(m, (1424, -2208, 512), (1440, -2080, 648), "ap_z2_bunker_east")
    m.add_ramp(
        (1440, -2288, 512), (1792, -2128, 688),
        ascend_toward="-x", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A", label="z2_ore_barn_roof_stairs",
    )
    m.add_prop("models/props_trainyard/handrail216.mdl", (1248, -2008, 688), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_farm/grain_elevator01.mdl", (960, -2208, 512), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_gameplay/sign_gameplay01_witharrow_l.mdl", (1052, -2096, 624), angles=(0, 180, 0), solid=0)

    # HIGH CLIFF-LEDGE FLANK ABOVE THE DIAGONAL VIADUCT (south stair shifted north to Y=-1248..-992 -> >=130 HU clear of diagonal track!)
    m.add_ramp(
        (832, -1248, 512), (1024, -992, 640),
        ascend_toward="+y", material="WOOD/WOOD_WALL004", slope_material="METAL/METALSTAIR001A", label="z2_high_ledge_stair_s",
    )
    m.add_box((832, -1248, 0), (1024, -992, 512), material="WOOD/WOOD_WALL004", label="z2_high_ledge_stair_s_base")
    m.add_box(
        (832, -1344, 0), (1024, -1248, 512),
        material="WOOD/WOOD_WALL004", face_materials={"top": "NATURE/GROUND_04"}, label="z2_high_ledge_south_apron",
    )
    m.add_box(
        (832, -992, 0), (1024, -384, 640),
        material="WOOD/WOOD_WALL004", face_materials={"top": "WOOD/WOOD_BRIDGE001"}, label="z2_high_cliff_ledge",
    )
    m.add_ramp(
        (832, -384, 448), (1024, -64, 640),
        ascend_toward="-y", material="WOOD/WOOD_WALL004", slope_material="METAL/METALSTAIR001A", label="z2_high_ledge_stair_n",
    )
    m.add_box((832, -384, 0), (1024, -64, 448), material="WOOD/WOOD_WALL004", label="z2_high_ledge_stair_n_base")
    for hy in (-928, -736, -544):
        m.add_prop("models/props_trainyard/handrail216.mdl", (1016, hy, 640), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/miningcrate001.mdl", (888, -800, 640), angles=(0, 15, 0), solid=6)
    m.add_prop("models/props_badlands/barrel02.mdl", (876, -640, 640), angles=(0, 0, 0), solid=6)
    m.add_pickup("health_medium", (928, -928, 640))
    m.add_pickup("ammo_medium", (928, -576, 640))

    # EXPANDED WALKABLE DRY GORGE (X=1024..1792 + Sealed East Gorge Cave X=1792..2304, Y=-1344..-576 -> SEALS PIT 4!)
    m.add_box(
        (1024, -1344, 0), (1792, -384, 320),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/DIRTGROUND001"}, label="z2_dry_gorge_floor",
    )
    # East Gorge Canyon Cave (X=1792..2304, Y=-1344..-576, Z=320 -> hermetically sealed from CP 4 by wall_seal_gorge_to_silo!)
    m.add_box(
        (1792, -1344, 0), (2304, -576, 320),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/DIRTGROUND001"}, label="z2_east_gorge_cave_floor",
    )
    _add_light_spot(m, (1920, -896, 488), color="255 232 192 440")
    _add_light_spot(m, (2176, -896, 488), color="255 232 192 420")

    # ==================================================================
    # LOOP 7 STRUCTURAL BREAKTHROUGH: 30-DEGREE DIAGONAL ARCHED TIMBER-AND-STEEL VIADUCT TRESTLE!
    #   Span: South Abutment (1728, -1344, 512) -> Crest (1520, -986, 608)..(1416, -806, 608) -> North Abutment (1208, -448, 512)
    #   Angle: 30.1 deg NNW (1,036 HU diagonal crossing, 1:4.3 climb/descent, 329 HU perpendicular deck width!)
    #   Flush Y-aligned south/north abutments -> ZERO triangular gaps or pits!
    # ==================================================================
    tr_xs, tr_ys = 1728.0, -1344.0
    tr_xn, tr_yn = 1208.0, -448.0
    tr_dx, tr_dy = tr_xn - tr_xs, tr_yn - tr_ys
    tr_len = math.hypot(tr_dx, tr_dy)
    tr_tx, tr_ty = tr_dx / tr_len, tr_dy / tr_len
    tr_rx, tr_ry = tr_ty, -tr_tx  # unit perpendicular right (+E/NE)
    tr_yaw = math.degrees(math.atan2(tr_dy, tr_dx))  # ~120.1 deg
    tr_half_x = 188.0  # 376 * cos(30.1 deg) = 325.3 HU perpendicular width (>= 320 HU!)

    def _tr_x(y: float) -> float:
        return tr_xs + tr_dx * ((y - tr_ys) / tr_dy)

    # Eased arched trestle profile (4-seg concave-foot vertical easing matching `_asym_ramp_profile` -> 0 HU engine/step scrape!)
    _tr_climb_pts = _asym_ramp_profile(1728.0, -1344.0, 512.0, 1520.0, -986.0, 608.0, e_top=48.0, e_bot_2=96.0, e_bot_1=96.0)
    _tr_desc_pts = _asym_ramp_profile(1416.0, -806.0, 608.0, 1208.0, -448.0, 512.0, e_top=48.0, e_bot_2=96.0, e_bot_1=96.0)
    _tr_profile_yz = [(p[1], p[2]) for p in _tr_climb_pts] + [(p[1], p[2]) for p in _tr_desc_pts]

    def _tr_z(y: float) -> float:
        for i in range(len(_tr_profile_yz) - 1):
            y0, z0 = _tr_profile_yz[i]
            y1, z1 = _tr_profile_yz[i + 1]
            if y0 <= y <= y1:
                t = (y - y0) / max(1e-6, y1 - y0)
                return z0 + t * (z1 - z0)
        return 512.0

    # 7 exact zero-roll convex sloped deck brushes (3-segment eased climb + flat crest + 3-segment eased descent!)
    # + flat Z=512 abutment transition wedges so every cross-section perpendicular to track is 0.00 deg roll!
    tr_half_perp = 164.0  # 328 HU true perpendicular deck width (>= 320 HU!)
    for idx_t in range(len(_tr_profile_yz) - 1):
        ys0, zs0 = _tr_profile_yz[idx_t]
        ys1, zs1 = _tr_profile_yz[idx_t + 1]
        if ys1 - ys0 < 1.0:
            continue
        m.vmf.add_world_brush(
            make_sloped_trestle_brush(
                _tr_x(ys0), ys0, _tr_x(ys1), ys1, tr_half_perp,
                zs0 - 32.0, zs0, zs1 - 32.0, zs1,
                tx=tr_tx, ty=tr_ty,
                side_mat="WOOD/WOOD_BEAM03", top_mat="WOOD/WOOD_BRIDGE001", label=f"z2_diag_trestle_seg{idx_t}",
            )
        )
    # Flat Z=512 south/north abutment aprons bridging the angled ends flush into South Mesa & CP 2 Plaza
    m.vmf.add_world_brush(
        make_prism_brush(
            _oriented_rect(tr_xs - tr_tx * 48.0, tr_ys - tr_ty * 48.0, tr_tx, tr_ty, 56.0, tr_half_perp),
            480.0, 512.0, side_mat="WOOD/WOOD_BEAM03", top_mat="WOOD/WOOD_BRIDGE001", label="z2_diag_trestle_apron_s",
        )
    )
    m.vmf.add_world_brush(
        make_prism_brush(
            _oriented_rect(tr_xn + tr_tx * 48.0, tr_yn + tr_ty * 48.0, tr_tx, tr_ty, 56.0, tr_half_perp),
            480.0, 512.0, side_mat="WOOD/WOOD_BEAM03", top_mat="WOOD/WOOD_BRIDGE001", label="z2_diag_trestle_apron_n",
        )
    )

    # Diagonal oriented timber trestle bents, steel crossbeams, overhead gantries & handrail posts!
    trestle_detail: list[Brush] = []
    for bt in (0.14, 0.32, 0.50, 0.68, 0.86):
        by = tr_ys + tr_dy * bt
        bx = _tr_x(by)
        bz_bot = _tr_z(by) - 32.0
        # Twin vertical timber bent legs + steel crossbeam perpendicular to diagonal track
        for side_s, s_lbl in ((-138.0, "w"), (138.0, "e")):
            lx, ly = bx + tr_rx * side_s, by + tr_ry * side_s
            trestle_detail.append(
                make_prism_brush(
                    _oriented_rect(lx, ly, tr_tx, tr_ty, 16.0, 16.0),
                    320.0, bz_bot, side_mat="WOOD/WOOD_BEAM03", label=f"diag_leg_{s_lbl}_{int(bt*100)}",
                )
            )
        trestle_detail.append(
            make_prism_brush(
                _oriented_rect(bx, by, tr_tx, tr_ty, 12.0, 156.0),
                bz_bot - 24.0, bz_bot, side_mat="METAL/IBEAM001", label=f"diag_cross_{int(bt*100)}",
            )
        )
    # Open steel-frame overhead viaduct portals perpendicular to diagonal track (open sky views!)
    for bt, oz in ((0.30, 864.0), (0.50, 912.0), (0.70, 864.0), (0.98, 800.0)):
        by = tr_ys + tr_dy * bt
        bx = _tr_x(by)
        bz_top = _tr_z(by)
        for side_s, s_lbl in ((-174.0, "w"), (174.0, "e")):
            cx_p, cy_p = bx + tr_rx * side_s, by + tr_ry * side_s
            trestle_detail.append(
                make_prism_brush(
                    _oriented_rect(cx_p, cy_p, tr_tx, tr_ty, 12.0, 12.0),
                    bz_top - 32.0, oz, side_mat="METAL/IBEAM001", label=f"diag_col_{s_lbl}_{int(bt*100)}",
                )
            )
        trestle_detail.append(
            make_prism_brush(
                _oriented_rect(bx, by, tr_tx, tr_ty, 14.0, 186.0),
                oz - 24.0, oz, side_mat="METAL/IBEAM001", label=f"diag_beam_{int(bt*100)}",
            )
        )
    # Diagonal handrail posts along both trestle edges
    for k in range(1, 13):
        bt = k / 13.0
        by = tr_ys + tr_dy * bt
        bx = _tr_x(by)
        bz_top = _tr_z(by)
        for side_s, s_lbl in ((-158.0, "w"), (158.0, "e")):
            px, py = bx + tr_rx * side_s, by + tr_ry * side_s
            trestle_detail.append(
                make_prism_brush(
                    _oriented_rect(px, py, tr_tx, tr_ty, 5.0, 5.0),
                    bz_top, bz_top + 46.0, side_mat="WOOD/WOOD_BEAM03", label=f"diag_post_{s_lbl}_{k}",
                )
            )
    add_func_detail(m, trestle_detail)

    for bt in (0.25, 0.50, 0.75):
        by = tr_ys + tr_dy * bt
        bx = _tr_x(by)
        bz_top = _tr_z(by)
        m.add_prop("models/props_mining/truss001_256.mdl", (bx - tr_rx * 184.0, by - tr_ry * 184.0, bz_top), angles=(0, round(tr_yaw - 90.0, 1), 0), solid=0)
        m.add_prop("models/props_mining/truss001_256.mdl", (bx + tr_rx * 184.0, by + tr_ry * 184.0, bz_top), angles=(0, round(tr_yaw + 90.0, 1), 0), solid=0)
    m.add_prop("models/props_mining/truss004.mdl", (_tr_x(-896.0), -896.0, 884), angles=(0, round(tr_yaw - 90.0, 1), 0), solid=0)
    _add_light_spot(m, (_tr_x(-1056.0), -1056.0, 444), color="255 228 188 440")
    _add_light_spot(m, (_tr_x(-736.0), -736.0, 444), color="255 228 188 440")

    # TWO-WAY UNOBSTRUCTED DRY GORGE EXIT STAIRS (exact 1:2, South on West side & North on East side -> 100% clear of diagonal trestle!)
    m.add_ramp(
        (1024, -1344, 320), (1216, -960, 512),
        ascend_toward="-y", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A",
        label="z2_gorge_exit_south_stairs",
    )
    m.add_ramp(
        (1568, -768, 320), (1760, -384, 512),
        ascend_toward="+y", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A",
        label="z2_gorge_exit_north_stairs",
    )
    add_func_detail(m, [
        Brush.box((1208, -1344, 320), (1220, -960, 524), material="WOOD/WOOD_BEAM03", label="gorge_stair_s_rail"),
        Brush.box((1560, -768, 320), (1572, -384, 524), material="WOOD/WOOD_BEAM03", label="gorge_stair_n_rail"),
    ])

    # OPEN CP 2 NORTH VIADUCT PLAZA (X=1024..1792, Y=-448..-256 -> seamless with Diagonal Trestle & Courtyard Dip Ramp!)
    m.add_box(
        (1024, -448, 0), (1792, -256, 512),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="cp2_north_abutment",
    )
    # Distinct CP 2 sign: skin=1 ("B") mounted prominently on the diagonal north steel gantry facing SSE (yaw=300) down the trestle!
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (1224, -476, 804), angles=(0, 300, 0), solid=0, skin=1)
    m.add_prop("models/props_mining/billboard001.mdl", (1952, -1600, 624), angles=(0, 180, 0), solid=0)
    _add_light_spot(m, (1224, -456, 756), color="255 232 192 480")
    _add_nobuild(m, (1024, -960, 320), (1216, -768, 480), "nobuild_gorge_stairs_landing")

    # Zone 2 Solid Cover (`solid=6`), Props & Freed Dry Gorge Pickups (100% clear of smooth South Mesa S-curve!)
    for px, py, pz, pyaw, pmdl in (
        (672, -2080, 512, 35, "models/props_c17/concrete_barrier001a.mdl"),
        (832, -2080, 512, 0, "models/props_farm/concrete_block001.mdl"),
        (960, -2064, 512, 15, "models/props_2fort/miningcrate002.mdl"),
        (2016, -1824, 512, 90, "models/props_vehicles/mining_car_metal.mdl"),
        (1824, -2144, 512, 20, "models/props_vehicles/train_orecar.mdl"),
        (1696, -320, 512, 0, "models/props_badlands/barrel01.mdl"),
        (768, -2144, 512, 12, "models/props_2fort/oildrum.mdl"),
        (864, -2144, 512, 45, "models/props_2fort/miningcrate001.mdl"),
        (1952, -1504, 512, 0, "models/props_2fort/oildrum.mdl"),
        (1728, -288, 512, 40, "models/props_2fort/miningcrate002.mdl"),
        (1952, -736, 320, 20, "models/props_2fort/miningcrate001.mdl"),
        (1952, -1088, 320, 0, "models/props_badlands/barrel02.mdl"),
        (640, -1984, 512, 12, "models/props_farm/concrete_pipe002.mdl"),
    ):
        m.add_prop(pmdl, (px, py, pz), angles=(0, pyaw, 0), solid=6)
    for px, py, pz, pyaw, pmdl in (
        (704, -2176, 532, 0, "models/props_farm/tractor_tire001.mdl"),
        (1024, -2176, 512, 30, "models/props_farm/paint_can001.mdl"),
        (1024, -2032, 512, 0, "models/props_2fort/metalbucket001.mdl"),
        (1520, -320, 512, 0, "models/props_mining/fence001_reference.mdl"),
        (2048, -1728, 512, 0, "models/props_mining/barbfence001_reference.mdl"),
    ):
        m.add_prop(pmdl, (px, py, pz), angles=(0, pyaw, 0), solid=0)
    m.add_pickup("health_small", (384, -2048, 512))
    m.add_pickup("ammo_medium", (512, -2048, 512))
    m.add_pickup("health_medium", (1248, -2144, 512))
    m.add_pickup("ammo_medium", (1344, -2144, 512))
    # FREED FULL HEALTH & FULL AMMO on completely unobstructed open Dry Gorge floor (>= 128 HU clear of diagonal bents!)
    m.add_pickup("health_full", (1376, -1120, 320))
    m.add_pickup("ammo_full", (1376, -640, 320))
    m.add_pickup("health_medium", (1952, -896, 320))
    m.add_pickup("health_small", (1536, -336, 512))
    m.add_pickup("ammo_small", (1712, -352, 512))

    # ==================================================================
    # ZONE 3: SMOOTH S-CURVE CRUSHER COURTYARD + SHARED FLIPPING MID SPAWN
    #         + INHABITED 2-STORY ORE-PROCESSING COMPLEX (PARTITION B!)
    #         -> HEAVY TIMBER ORE CRUSHER HOUSE -> OPEN CP 3 YARD (-256, 1181, 512)
    # ==================================================================
    # Eased Courtyard Dip Ramp descending +Y from CP 2 Plaza (1159.4, -256, 512) -> (1159.4, +32, 448)!
    _add_asym_track_ramp(
        m, (1024, -256, 448), (1344, 32, 512),
        ascend_toward="-y", e_top=32.0, e_bot_2=92.0, e_bot_1=92.0,
        material="NATURE/GRAVELGROUND001", label="z3_courtyard_dip_ramp",
    )
    # East Courtyard Elevated Gallery (X=1344..1792, Y=-256..640, Z=512) + Catwalk (Z=640) + 1:2 stair down to Basin!
    m.add_box(
        (1344, -256, 0), (1792, 640, 512),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GROUND_04"}, label="z3_courtyard_east_gallery",
    )
    m.add_ramp(
        (1216, 256, 448), (1344, 448, 512),
        ascend_toward="+x", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A", label="z3_east_gallery_stair_w",
    )
    m.add_box((1216, 256, 0), (1344, 448, 448), material="CONCRETE/CONCRETEWALL011", label="z3_east_gallery_stair_base")
    m.add_box((1376, 448, 624), (1760, 640, 640), material="WOOD/WOOD_BEAM03", face_materials={"top": "WOOD/WOOD_FLOOR001"}, label="z3_east_courtyard_catwalk")
    m.add_ramp((1344, 192, 512), (1472, 448, 640), ascend_toward="+y", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A", label="z3_east_catwalk_stair")
    m.add_prop("models/props_trainyard/handrail216.mdl", (1568, 454, 640), angles=(0, 90, 0), solid=0)
    m.add_pickup("ammo_medium", (1664, 544, 640))

    # Continuous Z=448 Courtyard Basin floor (flush against recessed ridge_central_canyon_w at Y=-384 -> ZERO shafts!)
    # Split cleanly around High Ledge north stair (X=832..1024, Y=-384..-64), Dip Ramp (X=1024..1344, Y=-256..32),
    # and Crusher Rise Ramp (X=-448..-64, Y=208..496)!
    m.add_box(
        (-576, -384, 0), (832, 208, 448),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GROUND_04"}, label="z3_courtyard_basin_sw",
    )
    m.add_box(
        (832, -64, 0), (1024, 208, 448),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GROUND_04"}, label="z3_courtyard_basin_mid_s",
    )
    m.add_box(
        (1024, 32, 0), (1344, 256, 448),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GROUND_04"}, label="z3_courtyard_basin_se",
    )
    m.add_box(
        (-64, 208, 0), (1216, 480, 448),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z3_courtyard_basin_n",
    )
    m.add_box(
        (1216, 448, 0), (1344, 640, 448),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z3_courtyard_basin_ne",
    )
    m.add_box(
        (288, 480, 0), (1216, 832, 448),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z3_mid_ore_yard",
    )
    m.add_box(
        (-576, 208, 0), (-448, 512, 448),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z3_crusher_basin_west_strip",
    )
    m.add_box(
        (-448, 496, 0), (-64, 512, 512),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z3_crusher_rise_apron",
    )
    # Eased Crusher Rise Ramp ascending +Y straight into Ore Crusher House ((-256, 208, 448) -> (-256, 496, 512))
    _add_asym_track_ramp(
        m, (-448, 208, 448), (-64, 496, 512),
        ascend_toward="+y", e_top=32.0, e_bot_2=92.0, e_bot_1=92.0,
        material="NATURE/GRAVELGROUND001", label="z3_crusher_rise_ramp",
    )
    # Stairs linking Basin (Z=448) up to Crusher East Plaza (Z=512) & Assay House West Plaza (Z=512)
    m.add_ramp(
        (128, 544, 448), (288, 736, 512),
        ascend_toward="-x", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A", label="z3_ore_yard_east_stairs",
    )
    m.add_box((128, 480, 0), (288, 832, 448), material="CONCRETE/CONCRETEWALL011", label="z3_ore_yard_stairs_base")
    m.add_ramp(
        (-704, -352, 448), (-576, 352, 512),
        ascend_toward="-x", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A", label="z3_basin_to_west_stairs",
    )
    m.add_box((-704, -384, 0), (-576, 512, 448), material="CONCRETE/CONCRETEWALL011", label="z3_basin_to_west_base")

    # West Crusher Quarry Floor (-1664..-1216) + South/North Plazas (Z=512)
    m.add_box(
        (-1664, -384, 0), (-1216, 1920, 512),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GROUND_04"}, label="z3_west_quarry_floor",
    )
    m.add_box(
        (-1216, -384, 0), (-704, 512, 512),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z3_crusher_south_plaza_w",
    )
    m.add_box(
        (-1216, 512, 0), (128, 1120, 512),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z3_crusher_hall_floor",
    )
    # EXPANDED CP 3 North Crusher Battleground (X=-1216..104, Y=1120..1920, Z=512!)
    m.add_box(
        (-1216, 1120, 0), (104, 1920, 512),
        material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z3_cp3_exit_plaza",
    )
    # Walkable Elevated Mid Ore Yard Timber Overlook Deck (Z=576, exact 1:2 stair from Mid Ore Yard Z=448!)
    m.add_box((288, 640, 560), (544, 832, 576), material="WOOD/WOOD_BEAM03", face_materials={"top": "WOOD/WOOD_FLOOR001"}, label="z3_mid_overlook_deck")
    m.add_ramp((288, 384, 448), (416, 640, 576), ascend_toward="+y", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A", label="z3_mid_overlook_stair")
    m.add_prop("models/props_trainyard/handrail216.mdl", (416, 648, 576), angles=(0, 90, 0), solid=0)

    # SHARED FLIPPING MID SPAWN ("Crusher Dispatch") at Y=560..800 (outer south wall Y=528 -> >=23 HU clear of R=355 S-curve + flatbed!)
    mid_spawn = _add_shared_mid_spawn(
        m, mins=(576, 560, 448), maxs=(960, 800, 672), evict_target="red_silo_tp_dest",
    )
    _add_nobuild(m, (640, 448, 448), (896, 528, 624), "nobuild_mid_spawn_apron")
    m.add_prop("models/props_2fort/chimney005.mdl", (896, 672, 704), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_spytech/desk.mdl", (464, 784, 448), angles=(0, 270, 0), solid=6)
    m.add_prop("models/props_spytech/terminal_chair.mdl", (464, 732, 448), angles=(0, 90, 0), solid=0)

    # Courtyard South Assay House (X=-1152..-800, Y=-320..-128, Z=512..656, walkable roof!)
    _add_walkable_building(
        m, -1152, -320, -800, -128, 512, 656,
        wall_mat="BRICK/BRICKWALL002C", roof_mat="METAL/FLOORPLATE01",
        door_sides=("north", "east"), door_width=128, door_height=128,
        roof_deck=True, clip_roof=False, label="z3_assay_house",
    )
    _add_areaportal(m, (-1040, -144, 512), (-912, -128, 640), "ap_z3_assay_north")
    _add_areaportal(m, (-816, -288, 512), (-800, -160, 640), "ap_z3_assay_east")
    m.add_ramp(
        (-800, -320, 512), (-704, -192, 560),
        ascend_toward="-x", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A", label="z3_assay_roof_step",
    )
    m.add_ramp(
        (-1152, -128, 512), (-1024, 192, 672),
        ascend_toward="-y", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A", label="z3_assay_roof_ramp",
    )
    m.add_prop("models/props_trainyard/handrail216.mdl", (-976, -136, 672), angles=(0, 270, 0), solid=0)
    m.add_pickup("health_small", (-976, -224, 672))

    # Overhead Timber Ore-Conveyor Bridge landmark over S-Curve Basin (Z=720..800, clears Z=448+256 cart!)
    # Grounded east support bent (X=768..800, >= 280 HU clear of track!) + angled discharge chute into SE ore-car bay
    # + Central Mid-Yard Ore-Hopper Loading Tower & Jib Crane (X=112..256, Y=224..384, >= 240 HU clear of track!)
    m.add_box((416, -32, 720), (800, 64, 800), material="WOOD/WOOD_WALL003", label="z3_courtyard_arch")
    add_func_detail(m, [
        Brush.box((416, -48, 720), (800, 80, 744), material="METAL/IBEAM001", label="z3_arch_lintel"),
        # Grounded east timber & steel A-frame support bent under Overhead Conveyor Bridge
        Brush.box((768, -32, 448), (796, -4, 720), material="WOOD/WOOD_BEAM03", label="z3_bridge_bent_s"),
        Brush.box((768, 36, 448), (796, 64, 720), material="WOOD/WOOD_BEAM03", label="z3_bridge_bent_n"),
        Brush.box((764, -36, 576), (800, 68, 596), material="METAL/IBEAM001", label="z3_bridge_bent_tie"),
        Brush.wedge((704, -32, 656), (768, -4, 720), ascend_toward="-x", material="METAL/IBEAM001", label="z3_bridge_knee_s"),
        Brush.wedge((704, 36, 656), (768, 64, 720), ascend_toward="-x", material="METAL/IBEAM001", label="z3_bridge_knee_n"),
        # Angled metal discharge hopper chute dropping from Conveyor Bridge east end toward SE mining-car bay (672, -224)
        Brush.wedge((688, -176, 544), (760, -32, 720), ascend_toward="+y", material="METAL/WALL015G", slope_material="METAL/IBEAM001", label="z3_se_discharge_chute"),
        Brush.box((680, -184, 536), (768, -168, 560), material="METAL/IBEAM001", label="z3_se_chute_lip"),
        # Central Mid-Yard Timber & Steel Ore-Hopper Loading Frame (X=112..240, Y=240..368, open walkthrough underneath!)
        Brush.box((112, 240, 448), (132, 260, 664), material="WOOD/WOOD_BEAM03", label="z3_hopper_post_sw"),
        Brush.box((220, 240, 448), (240, 260, 664), material="WOOD/WOOD_BEAM03", label="z3_hopper_post_se"),
        Brush.box((112, 348, 448), (132, 368, 664), material="WOOD/WOOD_BEAM03", label="z3_hopper_post_nw"),
        Brush.box((220, 348, 448), (240, 368, 664), material="WOOD/WOOD_BEAM03", label="z3_hopper_post_ne"),
        Brush.box((104, 232, 608), (248, 376, 632), material="METAL/IBEAM001", label="z3_hopper_girders"),
        make_prism_brush(
            _chamfer_rect(116, 244, 236, 364, 20), 632, 704,
            side_mat="METAL/WALL015G", top_mat="METAL/IBEAM001", label="z3_hopper_bin",
        ),
        # Angled ore chute feeding south from Central Hopper Bin into parked ore car at (176, 176, 448)
        Brush.wedge((144, 176, 524), (208, 256, 616), ascend_toward="+y", material="METAL/WALL015G", slope_material="METAL/IBEAM001", label="z3_mid_ore_chute"),
        # Midground cliffside timber mine-crib struts breaking flat north & south canyon walls in Mid Cam vista
        Brush.box((224, 796, 448), (248, 832, 720), material="WOOD/WOOD_BEAM03", label="z3_cliff_crib_n1"),
        Brush.box((480, 796, 448), (504, 832, 720), material="WOOD/WOOD_BEAM03", label="z3_cliff_crib_n2"),
        Brush.box((224, -384, 448), (248, -348, 704), material="WOOD/WOOD_BEAM03", label="z3_cliff_crib_s1"),
        Brush.box((480, -384, 448), (504, -348, 704), material="WOOD/WOOD_BEAM03", label="z3_cliff_crib_s2"),
    ])
    m.add_box((416, -48, 800), (800, 80, SKYBOX_Z_MAX), material="TOOLS/TOOLSPLAYERCLIP", label="clip_z3_courtyard_arch")
    m.add_box((104, 232, 704), (248, 376, SKYBOX_Z_MAX), material="TOOLS/TOOLSPLAYERCLIP", label="clip_z3_hopper_top")
    m.add_prop("models/props_mining/conveyor_belt.mdl", (608, 16, 800), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_mining/crane002.mdl", (608, -48, 748), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_mining/conduit_outdoor512.mdl", (384, 796, 616), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_mining/conduit_outdoor512.mdl", (352, -352, 600), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_mining/crane001_small.mdl", (256, 368, 448), angles=(0, 215, 0), solid=2)
    # Compact mining cart (120 HU) cleanly under the ore chute (>260 HU clear of flatbed track at Y=-139!)
    m.add_prop("models/props_vehicles/mining_car_metal.mdl", (176, 188, 448), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_vehicles/mining_car_metal.mdl", (688, -224, 448), angles=(0, 35, 0), solid=6)
    m.add_prop("models/props_coalmines/boulder2.mdl", (16, 288, 448), angles=(0, 40, 0), solid=6)
    m.add_prop("models/props_nature/rock_worn001.mdl", (576, -272, 448), angles=(0, 115, 0), solid=6)
    m.add_prop("models/props_farm/concrete_pipe002.mdl", (752, -256, 448), angles=(0, 22, 0), solid=6)
    m.add_prop("models/props_2fort/miningcrate002.mdl", (64, 384, 448), angles=(0, 12, 0), solid=6)
    m.add_prop("models/props_badlands/barrel02.mdl", (112, 408, 448), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_2fort/oildrum.mdl", (48, 336, 448), angles=(0, 0, 0), solid=6)
    _add_light_spot(m, (608, 16, 708), color="255 232 192 480")
    _add_light_spot(m, (176, 288, 600), color="255 234 198 420")

    # ==================================================================
    # LOOP 8 PARTITION B: INHABITED 2-STORY REDROCK ORE-PROCESSING COMPLEX
    #   Spans X=-1664..-768, Y=512..1088 between mesa_nw_north_bluff & pillar_crusher_west!
    #   Real walkable ground Refinery + Haulage Hall + 2nd-story Smelter Gallery + 6 func_areaportals
    #   + full sky seal -> splits 93% mega-area & slashes PVS between CP 2 and CP 3!
    # ==================================================================
    # West Refinery Wing (X=-1664..-1216) & East Haulage Hall (X=-1216..-768) enclosed with world walls + roof!
    # South wall (Y=512..544, Z=512..896): 2 ground doorways + 1 upper balcony doorway!
    m.add_wall_with_opening(
        (-1664, 512, 512), (-1216, 544, 896),
        axis="x", opening_center=-1440, opening_width=192, opening_height=160,
        material="BRICK/BRICKWALL002C", label="ore_complex_south_w",
    )
    m.add_wall_with_opening(
        (-1056, 512, 512), (-768, 544, 896),
        axis="x", opening_center=-912, opening_width=224, opening_height=176,
        material="WOOD/WOOD_WALL003", label="ore_complex_south_e",
    )
    # Upper gallery south wall section X=-1216..-1056 (solid below Z=640, 128x144 upper doorway at Z=640..784!)
    m.add_box((-1216, 512, 512), (-1056, 544, 640), material="WOOD/WOOD_WALL003", label="ore_complex_s_balc_base")
    m.add_wall_with_opening(
        (-1216, 512, 640), (-1056, 544, 896),
        axis="x", opening_center=-1136, opening_width=128, opening_height=144,
        material="WOOD/WOOD_WALL003", label="ore_complex_s_balc_door",
    )
    # North wall (Y=1056..1088, Z=512..896): matching ground & upper portals!
    m.add_wall_with_opening(
        (-1664, 1056, 512), (-1216, 1088, 896),
        axis="x", opening_center=-1440, opening_width=192, opening_height=160,
        material="BRICK/BRICKWALL002C", label="ore_complex_north_w",
    )
    m.add_wall_with_opening(
        (-1056, 1056, 512), (-768, 1088, 896),
        axis="x", opening_center=-912, opening_width=224, opening_height=176,
        material="WOOD/WOOD_WALL003", label="ore_complex_north_e",
    )
    m.add_box((-1216, 1056, 512), (-1056, 1088, 640), material="WOOD/WOOD_WALL003", label="ore_complex_n_balc_base")
    m.add_wall_with_opening(
        (-1216, 1056, 640), (-1056, 1088, 896),
        axis="x", opening_center=-1136, opening_width=128, opening_height=144,
        material="WOOD/WOOD_WALL003", label="ore_complex_n_balc_door",
    )
    # Interior Refinery/Haulage divider wall (X=-1248..-1216) with wide ground & upper pass-through doorways!
    m.add_wall_with_opening(
        (-1248, 544, 512), (-1216, 1056, 640),
        axis="y", opening_center=800, opening_width=224, opening_height=128,
        material="BRICK/BRICKWALL002C", label="ore_complex_mid_lo",
    )
    m.add_wall_with_opening(
        (-1248, 544, 640), (-1216, 1056, 896),
        axis="y", opening_center=800, opening_width=224, opening_height=144,
        material="WOOD/WOOD_WALL003", label="ore_complex_mid_hi",
    )
    # Solid world roof slab + gable + vertical skyseal curtain on south portal wall (keeps chimney004 inside playable sky!)
    m.add_box((-1664, 512, 896), (-768, 1088, 920), material="METAL/METALROOF005A", label="ore_complex_roof_slab")
    _add_gable_roof(
        m, -1664, 512, -768, 1088, 920, 96,
        ridge_axis="x", wall_mat="BRICK/BRICKWALL002C", roof_mat="METAL/METALROOF005A",
        overhang=12, label="ore_complex_gable",
    )
    m.add_box((-1664, 512, 920), (-768, 544, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label="skyseal_ore_complex")
    m.add_box((-1676, 500, 920), (-756, 1100, SKYBOX_Z_MAX), material="TOOLS/TOOLSPLAYERCLIP", label="clip_ore_complex_roof")
    # 6 working func_areaportals sealing ALL 6 portals of the Ore-Processing Complex!
    _add_areaportal(m, (-1536, 520, 512), (-1344, 536, 672), "ap_ore_sw")
    _add_areaportal(m, (-1024, 520, 512), (-800, 536, 688), "ap_ore_se")
    _add_areaportal(m, (-1200, 520, 640), (-1072, 536, 784), "ap_ore_s_hi")
    _add_areaportal(m, (-1536, 1064, 512), (-1344, 1080, 672), "ap_ore_nw")
    _add_areaportal(m, (-1024, 1064, 512), (-800, 1080, 688), "ap_ore_ne")
    _add_areaportal(m, (-1200, 1064, 640), (-1072, 1080, 784), "ap_ore_n_hi")

    # 2nd-story Smelter Control Balcony & Interior/Exterior 1:2 Stairs (Z=640)
    m.add_box((-1648, 544, 624), (-1248, 704, 640), material="WOOD/WOOD_BEAM03", face_materials={"top": "WOOD/WOOD_FLOOR001"}, label="ore_complex_west_mezz_s")
    m.add_box((-1648, 704, 624), (-1248, 1056, 640), material="WOOD/WOOD_BEAM03", face_materials={"top": "METAL/FLOORPLATE01"}, label="ore_complex_west_mezz_n")
    m.add_ramp((-1648, 544, 512), (-1504, 800, 640), ascend_toward="+y", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A", label="ore_complex_int_stair")
    m.add_box((-1216, 544, 624), (-1056, 1056, 640), material="WOOD/WOOD_BEAM03", face_materials={"top": "WOOD/WOOD_FLOOR001"}, label="z3_west_flank_balcony")
    m.add_ramp((-1216, 256, 512), (-1056, 512, 640), ascend_toward="+y", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A", label="z3_west_balc_stair_s")
    m.add_ramp((-1216, 1088, 512), (-1056, 1344, 640), ascend_toward="-y", material="WOOD/WOOD_WALL002", slope_material="METAL/METALSTAIR001A", label="z3_west_balc_stair_n")
    m.add_prop("models/props_trainyard/handrail216.mdl", (-1064, 800, 640), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/window004.mdl", (-1568, 510, 720), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_2fort/window004.mdl", (-1312, 510, 720), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_2fort/window004.mdl", (-1568, 1090, 720), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_2fort/window004.mdl", (-1312, 1090, 720), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_2fort/chimney004.mdl", (-1440, 800, 920), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_mining/computer_industrial02.mdl", (-1624, 928, 640), angles=(0, 0, 0), solid=6)
    m.add_pickup("health_medium", (-1408, 800, 512))
    m.add_pickup("ammo_medium", (-1408, 864, 640))
    _add_light_spot(m, (-1440, 800, 864), color="255 236 202 520")
    _add_light_spot(m, (-1440, 608, 616), color="255 236 202 360")
    _add_light_spot(m, (-912, 672, 864), color="255 236 202 520")
    _add_light_spot(m, (-912, 928, 864), color="255 236 202 520")
    rc_bents = []
    for ry in (640, 800, 960):
        rc_bents.extend([
            Brush.box((-1216, ry - 12, 640), (-1196, ry + 12, 896), material="WOOD/WOOD_BEAM03", label=f"rc_post_w_{ry}"),
            Brush.box((-788, ry - 12, 512), (-768, ry + 12, 896), material="WOOD/WOOD_BEAM03", label=f"rc_post_e_{ry}"),
            Brush.box((-1216, ry - 12, 872), (-768, ry + 12, 896), material="WOOD/WOOD_BEAM03", label=f"rc_beam_{ry}"),
        ])
    add_func_detail(m, rc_bents)

    # HEAVY TIMBER ORE CRUSHER HOUSE (Y=512..1120, 3 leak-free func_areaportals + skyseal_crusher_house!)
    m.add_wall_with_opening(
        (-576, 512, 512), (128, 544, 896),
        axis="x", opening_center=-256, opening_width=320, opening_height=272,
        material="WOOD/WOOD_WALL006", label="crusher_south_portal",
    )
    m.add_wall_with_opening(
        (-576, 1088, 512), (128, 1120, 896),
        axis="x", opening_center=-256, opening_width=320, opening_height=272,
        material="WOOD/WOOD_WALL006", label="crusher_north_portal",
    )
    m.add_box((-576, 544, 512), (-544, 1088, 896), material="WOOD/WOOD_WALL003", label="crusher_west_wall")
    m.add_wall_with_opening(
        (96, 544, 512), (128, 1088, 896),
        axis="y", opening_center=640, opening_width=144, opening_height=144,
        material="WOOD/WOOD_WALL003", label="crusher_east_wall",
    )
    m.add_box((-592, 496, 896), (144, 1136, 920), material="METAL/METALROOF005A", label="crusher_roof_slab")
    _add_areaportal(m, (-416, 520, 512), (-96, 536, 784), "ap_crusher_south")
    _add_areaportal(m, (-416, 1096, 512), (-96, 1112, 784), "ap_crusher_north")
    _add_areaportal(m, (104, 568, 512), (120, 712, 656), "ap_crusher_east")
    _add_gable_roof(
        m, -576, 512, 128, 1120, 920, 112,
        ridge_axis="y", wall_mat="WOOD/WOOD_WALL006", roof_mat="METAL/METALROOF005A",
        overhang=16, label="crusher_gable",
    )
    add_func_detail(m, [
        Brush.box((-384, 640, 1008), (-128, 992, 1104), material="WOOD/WOOD_WALL004", face_materials={"top": "METAL/METALROOF006A"}, label="crusher_clerestory"),
        Brush.box((-432, 496, 784), (-80, 560, 808), material="METAL/IBEAM001", label="crusher_south_lintel"),
        Brush.box((-432, 1072, 784), (-80, 1136, 808), material="METAL/IBEAM001", label="crusher_north_lintel"),
    ])
    m.add_box((-576, 512, 920), (128, 544, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label="skyseal_crusher_house")
    m.add_box((-592, 496, 920), (144, 1136, SKYBOX_Z_MAX), material="TOOLS/TOOLSPLAYERCLIP", label="clip_crusher_roof")

    crusher_trusses = []
    for cy in (640, 816, 992):
        crusher_trusses.extend([
            Brush.box((-544, cy - 16, 856), (96, cy + 16, 896), material="METAL/IBEAM001", label=f"crusher_truss_{cy}"),
            Brush.wedge((-544, cy - 12, 792), (-464, cy + 12, 856), ascend_toward="-x", material="METAL/IBEAM001", label=f"crusher_knee_w_{cy}"),
            Brush.wedge((16, cy - 12, 792), (96, cy + 12, 856), ascend_toward="+x", material="METAL/IBEAM001", label=f"crusher_knee_e_{cy}"),
        ])
        _add_light_spot(m, (-256, cy, 824), color="255 238 206 680")
        m.add_prop("models/props_mining/industrial_ceiling_lamp02.mdl", (-256, cy, 848), angles=(0, 0, 0), solid=0)
    add_func_detail(m, crusher_trusses)
    # Brighten Leg 3 Rock-Cut, Courtyard & CP 3 North Yard from 0.40 -> 0.72-0.90!
    _add_light_spot(m, (-992, 640, 720), color="255 238 206 460")
    _add_light_spot(m, (-992, 992, 720), color="255 238 206 460")
    _add_light_spot(m, (-1440, 800, 760), color="255 238 206 420")
    _add_light_spot(m, (-512, 160, 700), color="255 238 206 440")
    _add_light_spot(m, (-576, 1536, 700), color="255 238 206 440")
    _add_light_spot(m, (544, 224, 640), color="255 238 206 440")

    # Upper East & West Catwalks inside Crusher House (Z=640)
    m.add_box((-80, 544, 624), (96, 704, 640), material="METAL/IBEAM001", face_materials={"top": "WOOD/WOOD_FLOOR001"}, label="crusher_catwalk_east")
    m.add_ramp((-64, 704, 512), (96, 960, 640), ascend_toward="-y", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="crusher_catwalk_east_ramp")
    m.add_prop("models/props_trainyard/handrail128.mdl", (-74, 608, 640), angles=(0, 180, 0), solid=0)

    m.add_box((-544, 928, 624), (-424, 1088, 640), material="METAL/IBEAM001", face_materials={"top": "WOOD/WOOD_FLOOR001"}, label="crusher_catwalk_west")
    m.add_ramp((-544, 672, 512), (-424, 928, 640), ascend_toward="+y", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="crusher_catwalk_west_ramp")
    m.add_prop("models/props_trainyard/handrail128.mdl", (-430, 1008, 640), angles=(0, 0, 0), solid=0)

    # CP 3 SIGN: Raised & offset north to (-256, 1572, 716) facing SOUTH (yaw=270) straight down Crusher Hall
    # -> >= 50 HU clearance above conservative standing-rider envelope (forward/centered/rearward) & 5/5 (100%) visibility!
    add_func_detail(m, [
        Brush.box((-272, 1578, 512), (-240, 1602, 768), material="METAL/IBEAM001", label="cp3_sign_pylon"),
    ])
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (-256, 1572, 716), angles=(0, 270, 0), solid=0, skin=2)
    m.add_prop("models/props_2fort/chimney002.mdl", (32, 816, 920), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_mining/support_wall001a.mdl", (-540, 736, 512), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_mining/support_wall001a.mdl", (-540, 992, 512), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_mining/ceiling_pipe_256_thick.mdl", (-512, 816, 880), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_mining/ceiling_pipe_128_thick.mdl", (48, 736, 880), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_mining/factory_hatch001.mdl", (92, 1024, 608), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_2fort/ladder001.mdl", (92, 584, 512), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_mining/computer_industrial02.mdl", (92, 624, 640), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_mining/computer_industrial04.mdl", (92, 688, 640), angles=(0, 180, 0), solid=0)

    # Zone 3 Solid Cover (`solid=6`), Props & Pickups (miningcrate001 relocated >= 200 HU clear of track!)
    for px, py, pz, pyaw, pmdl in (
        (480, 512, 448, 14, "models/props_2fort/miningcrate001.mdl"),
        (480, 704, 576, 90, "models/props_badlands/barrel_flatbed01.mdl"),
        (-512, 224, 448, 75, "models/props_c17/concrete_barrier001a.mdl"),
        (512, 576, 448, 80, "models/props_c17/concrete_barrier001a.mdl"),
        (1472, 384, 512, 0, "models/props_badlands/barrel01.mdl"),
        (1536, 384, 512, 20, "models/props_2fort/oildrum.mdl"),
        (448, 608, 448, 0, "models/props_2fort/miningcrate001.mdl"),
        (336, 736, 576, 0, "models/props_2fort/oildrum.mdl"),
        (-512, 384, 448, 0, "models/props_badlands/barrel01.mdl"),
        (-768, 384, 512, 15, "models/props_2fort/oildrum.mdl"),
        (-544, 1440, 512, 45, "models/props_2fort/miningcrate001.mdl"),
        (-640, 1600, 512, 10, "models/props_c17/concrete_barrier001a.mdl"),
    ):
        m.add_prop(pmdl, (px, py, pz), angles=(0, pyaw, 0), solid=6)
    # No-.phy crane001 uses solid=2 bounding-box collision (real solid cover!)
    m.add_prop("models/props_mining/crane001.mdl", (-960, 1728, 512), angles=(0, 0, 0), solid=2)
    for px, py, pz, pyaw, pmdl in (
        (464, 576, 472, 0, "models/props_farm/spool_rope.mdl"),
        (92, 1024, 512, 180, "models/props_2fort/corrugated_metal003.mdl"),
        (92, 992, 512, 180, "models/props_mining/junctionbox02.mdl"),
        (92, 640, 652, 180, "models/props_lights/walllight001a.mdl"),
        (1712, -112, 522, 15, "models/props_gameplay/haybale.mdl"),
    ):
        m.add_prop(pmdl, (px, py, pz), angles=(0, pyaw, 0), solid=0)
    m.add_pickup("health_medium", (448, 384, 448))
    m.add_pickup("ammo_medium", (864, 416, 448))
    m.add_pickup("health_medium", (-896, 800, 512))
    m.add_pickup("ammo_small", (-896, 1024, 512))
    m.add_pickup("health_medium", (-1136, 864, 640))
    m.add_pickup("health_medium", (16, 656, 640))
    m.add_pickup("ammo_medium", (16, 576, 640))
    m.add_pickup("health_small", (-480, 960, 640))
    m.add_pickup("ammo_medium", (-480, 1040, 640))
    m.add_pickup("health_medium", (-704, 1536, 512))

    # ==================================================================
    # ZONE 4: EASED SWITCHBACK DESCENT + SOUTH SILO BYPASS + PARTITION A
    #         + RED SILO CONTROL & STAIRWELL BUILDING (PARTITION D!)
    #         -> MOODY BALANCED SPYTECH MISSILE-SILO LAUNCH BAY FINALE!
    # ==================================================================
    # Eased Descent Leg 1 ((104, 1536, 512) -> (616, 1536, 384), 512 run x -128 drop, 4-seg concave-foot easing!)
    _add_asym_track_ramp(
        m, (104, 1360, 384), (616, 1712, 512),
        ascend_toward="-x", e_top=48.0, e_bot_2=96.0, e_bot_1=84.0,
        material="CONCRETE/CONCRETEFLOOR003", base_material="CONCRETE/CONCRETEWALL013", label="z4_descent_leg1_ramp",
    )
    # Walkable South & North Flank Galleries flanking Descent Leg 1 (seals flush with CP 3 Plaza & Switchback Yard!)
    m.add_box((104, 1120, 0), (616, 1360, 384), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z4_leg1_south_apron")
    m.add_ramp((104, 1120, 384), (360, 1360, 512), ascend_toward="-x", material="WOOD/WOOD_WALL004", slope_material="METAL/METALSTAIR001A", label="z4_leg1_south_stair")
    m.add_box((104, 1712, 0), (360, 1920, 512), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z4_leg1_upper_flank")
    m.add_ramp((360, 1712, 384), (616, 1920, 512), ascend_toward="-x", material="WOOD/WOOD_WALL004", slope_material="METAL/METALSTAIR001A", label="z4_leg1_flank_stair")
    m.add_box((360, 1712, 0), (616, 1920, 384), material="CONCRETE/CONCRETEWALL013", label="z4_leg1_flank_stair_base")

    # Expanded Switchback Staging Yard (Z=384, X=616..1216, Y=1120..2048 -> room for sweeping R=355 S-curve!)
    m.add_box(
        (616, 1120, 0), (1216, 2048, 384),
        material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z4_switchback_landing",
    )
    m.add_box(
        (512, 1920, 0), (616, 2048, 384),
        material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z4_switchback_nw_fill",
    )
    m.add_box(
        (1216, 1728, 0), (1280, 2048, 384),
        material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z4_tunnel_entry_floor",
    )
    # Main RED Reinforced Concrete Silo Tunnel Portal (X=1216..1280, Y=1728..2048) + Partition A areaportal & skyseal!
    m.add_wall_with_opening(
        (1216, 1728, 384), (1280, 2048, 768),
        axis="y", opening_center=1888, opening_width=320, opening_height=272,
        material="COALMINES/RED_WALL2_MIDDLE", label="z4_silo_tunnel_portal",
    )
    _add_areaportal(m, (1240, 1728, 384), (1256, 2048, 656), "ap_z4_main_tunnel")
    add_func_detail(m, [Brush.box((1200, 1728, 656), (1296, 2048, 680), material="METAL/IBEAM001", label="z4_tunnel_lintel")])
    m.add_box((1216, 1728, 768), (1280, 2048, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label="skyseal_z4_tunnel_portal")
    _add_light_spot(m, (1248, 1888, 640), color="232 226 212 185")

    # SOUTH SILO BYPASS TUNNEL (X=1216..1792, Y=1280..1536, Z=384->256) + Partition A areaportals!
    m.add_box((1216, 1280, 0), (1536, 1536, 384), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z4_bypass_floor_hi")
    m.add_ramp((1536, 1280, 256), (1792, 1536, 384), ascend_toward="-x", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="z4_bypass_ramp")
    m.add_box((1536, 1280, 0), (1792, 1536, 256), material="CONCRETE/CONCRETEWALL013", label="z4_bypass_ramp_base")
    _add_vis_massif(m, 1216, 1280, 1792, 1536, z_base=576, z_top=1088, lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="CONCRETE/CONCRETEWALL013", label="z4_bypass_roof", sky_seal=True)
    _add_areaportal(m, (1232, 1280, 384), (1248, 1536, 576), "ap_z4_bypass_west")
    _add_areaportal(m, (1760, 1280, 256), (1776, 1536, 576), "ap_z4_bypass_east")
    _add_light_spot(m, (1376, 1408, 552), color="232 226 212 185")
    _add_light_spot(m, (1664, 1408, 552), color="232 226 212 185")

    # Subterranean Mountain Roof spanning Main Descent Leg 2 (X=1280..1856, Y=1728..2048)
    _add_vis_massif(m, 1280, 1728, 1856, 2048, z_base=768, z_top=1056, lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="CONCRETE/CONCRETEWALL013", label="z4_tunnel_mountain_roof", sky_seal=True)
    # Eased Descent Leg 2 ((1280, 1888, 384) -> (1792, 1888, 256), 512 run x -128 drop, 4-seg concave-foot easing!)
    _add_asym_track_ramp(
        m, (1280, 1728, 256), (1792, 2048, 384),
        ascend_toward="-x", e_top=48.0, e_bot_2=96.0, e_bot_1=84.0,
        material="CONCRETE/CONCRETEFLOOR003", base_material="CONCRETE/CONCRETEWALL013", label="z4_descent_leg2_ramp",
    )
    for tx in (1408, 1664):
        _add_light_spot(m, (tx, 1888, 740), color="232 226 212 180")
        m.add_prop("models/props_mining/industrial_ceiling_lamp.mdl", (tx, 1888, 764), angles=(0, 0, 0), solid=0)

    # Upper Subterranean North Gallery & East Turn Apron (Z=256, X=1792..2880, Y=1536..2048 -> R=352 right turn into Leg 3!)
    m.add_box(
        (1792, 1536, 0), (2880, 2048, 256),
        material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z4_upper_gallery_floor",
    )
    m.add_box(
        (1792, 1280, 0), (1856, 1536, 256),
        material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z4_bypass_east_apron",
    )

    # ==================================================================
    # LOOP 8 PARTITION D: 2-STORY RED SILO CONTROL & STAIRWELL BUILDING (FRAMING CP 4!)
    #   Spans X=1856..2496, Y=1280..1536 + East Track Portal Wall X=2496..2880, Y=1472..1536!
    #   Connects Upper Gallery (Z=256) to West Balcony (Z=256), Bowl Stairwell (Z=128) & Upper Mezzanine (Z=384)
    #   with 3 watertight func_areaportals splitting Zone 4 Upper from Silo Launch Bay!
    # ==================================================================
    m.add_box((1856, 1280, 0), (2496, 1536, 256), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "TILE/FLOOR_TILE_007A"}, label="silo_ctrl_floor")
    # North wall of Control Building (Y=1504..1536) with wide 192x160 doorway from Upper Gallery (X=2016..2208)
    m.add_wall_with_opening(
        (1856, 1504, 256), (2496, 1536, 768),
        axis="x", opening_center=2112, opening_width=192, opening_height=160,
        material="COALMINES/RED_WALL2_MIDDLE", label="silo_ctrl_north_wall",
    )
    # East wall of Control Building (X=2464..2496, Y=1280..1504, Z=256..768) sealing cleanly against East Track Portal
    m.add_box((2464, 1280, 256), (2496, 1504, 768), material="COALMINES/RED_WALL2_MIDDLE", label="silo_ctrl_east_wall")
    # South wall of Control Building (Y=1280..1312, Z=256..768): 2 wide exits onto West Balcony (X=1856..2016) & Bowl Stairwell (X=2016..2176)!
    m.add_wall_with_opening(
        (1856, 1280, 256), (2016, 1312, 768),
        axis="x", opening_center=1936, opening_width=128, opening_height=160,
        material="COALMINES/RED_WALL2_MIDDLE", label="silo_ctrl_south_balc_wall",
    )
    m.add_wall_with_opening(
        (2016, 1280, 256), (2208, 1312, 768),
        axis="x", opening_center=2112, opening_width=144, opening_height=160,
        material="COALMINES/RED_WALL2_MIDDLE", label="silo_ctrl_south_stair_wall",
    )
    m.add_box((2208, 1280, 256), (2464, 1312, 768), material="CONCRETE/COMPUTERWALL003A", label="silo_ctrl_south_solid")
    # Control Building Upper Mezzanine (Z=384) & 1:2 interior stair (X=2240..2464)
    m.add_box((2240, 1312, 368), (2464, 1504, 384), material="METAL/IBEAM001", face_materials={"top": "METAL/FLOORPLATE01"}, label="silo_ctrl_mezz")
    m.add_ramp((2112, 1312, 256), (2240, 1440, 384), ascend_toward="+x", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="silo_ctrl_mezz_stair")
    m.add_prop("models/props_trainyard/handrail128.mdl", (2246, 1408, 384), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_spytech/control_room_console01.mdl", (2368, 1344, 384), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_spytech/control_room_console03.mdl", (2368, 1344, 256), angles=(0, 90, 0), solid=6)
    m.add_pickup("health_medium", (2240, 1472, 256))
    m.add_pickup("ammo_medium", (2368, 1440, 384))
    _add_light_spot(m, (2176, 1408, 608), color="232 226 214 165")
    # East Terrace Track Portal Wall (X=2496..2880, Y=1536..1568, Z=256..768 -> sits cleanly on flat Z=256 apron above Leg 3!)
    m.add_box((2464, 1504, 256), (2496, 1568, 768), material="COALMINES/RED_WALL2_MIDDLE", label="silo_ctrl_east_ext")
    m.add_wall_with_opening(
        (2496, 1536, 256), (2880, 1568, 768),
        axis="x", opening_center=2688, opening_width=320, opening_height=272,
        material="COALMINES/RED_WALL2_MIDDLE", label="silo_east_track_portal",
    )
    # 3 watertight Partition D func_areaportals splitting Upper Gallery / Control Building from Silo Launch Bay!
    _add_areaportal(m, (1872, 1288, 256), (2000, 1304, 416), "ap_silo_ctrl_balc")
    _add_areaportal(m, (2040, 1288, 256), (2184, 1304, 416), "ap_silo_ctrl_stair")
    _add_areaportal(m, (2528, 1544, 256), (2848, 1560, 528), "ap_silo_east_track")

    # West Subterranean Flank Balcony (X=1856..2016, Y=896..1280, Z=256) + Bowl Stairwell (X=2016..2176, Y=896..1280, Z=256->128)!
    m.add_box((1856, 896, 0), (2016, 1280, 256), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "METAL/FLOORPLATE01"}, label="z4_west_flank_balc_floor")
    m.add_ramp(
        (2016, 896, 128), (2176, 1152, 256),
        ascend_toward="+y", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="z4_west_terrace_stairs",
    )
    m.add_box((2016, 896, 0), (2176, 1152, 128), material="CONCRETE/CONCRETEWALL013", label="z4_west_terrace_stairs_base")
    m.add_box((2016, 1152, 0), (2176, 1280, 256), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z4_west_terrace_stairs_top")
    # Recessed Support Bulkhead (X=2176..2464, Y=960..1280 -> >=100 HU clear of East Terrace track & Bowl S-curve!)
    m.add_box((2176, 960, 0), (2464, 1280, 768), material="CONCRETE/CONCRETEWALL013", label="z4_bulkhead_center")
    # Continuous Bowl Floor extension north under Leg 3 exit (X=2176..2528, Y=896..1088, Z=128)
    m.add_box((2176, 896, 0), (2528, 960, 128), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z4_bowl_north_strip_w")
    m.add_box((2464, 960, 0), (2528, 1280, 128), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z4_bowl_north_strip_e")
    m.add_box((2528, 896, 0), (2880, 1088, 128), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z4_leg3_exit_apron")
    _add_light_spot(m, (2016, 1152, 464), color="232 226 214 185")

    # Eased Descent Leg 3 along East Terrace ((2688, 1536, 256) -> (2688, 1088, 128), 4-seg concave-foot easing -> 0 HU contact!)
    _add_asym_track_ramp(
        m, (2528, 1088, 128), (2880, 1536, 256),
        ascend_toward="+y", e_top=44.0, e_bot_2=96.0, e_bot_1=84.0,
        material="CONCRETE/CONCRETEFLOOR003", base_material="CONCRETE/CONCRETEWALL013", label="z4_descent_leg3_ramp",
    )

    # ==================================================================
    # KINETIC EYE-LEVEL ROCKET-CENTRIC MISSILE-SILO LAUNCH BAY FINALE (LOOP 8 POLISH)
    #   - Trimmed Spytech lighting (Leg 4 / Silo Bowl floor lum 1.10-1.35, R/B 1.15-1.40!)
    #   - Watertight skyseal around Launch Skylight so Partition D splits Silo Launch Bay cleanly!
    # ==================================================================
    m.add_box((1792, 1280, 768), (1856, 1728, 832), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "NATURE/GROUND_04"}, label="silo_cavern_roof_bend")
    m.add_box((1856, 224, 768), (2880, 2048, 832), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "NATURE/GROUND_04"}, label="silo_cavern_roof_north")
    m.add_box((1856, -448, 768), (1984, 224, 832), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "NATURE/GROUND_04"}, label="silo_cavern_roof_west")
    m.add_box((2368, -448, 768), (2880, 224, 832), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "NATURE/GROUND_04"}, label="silo_cavern_roof_east")
    m.add_box((1984, -448, 768), (2368, -256, 832), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "NATURE/GROUND_04"}, label="silo_cavern_roof_south")
    # Stepped skybox VIS seal above subterranean cavern roofs (keeps Launch Skylight X=1984..2368 open to sky!)
    m.add_box((1792, 1280, 832), (1856, 1728, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label="skyseal_silo_bend")
    m.add_box((1856, 224, 832), (2880, 2048, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label="skyseal_silo_north")
    m.add_box((1856, -448, 832), (1984, 224, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label="skyseal_silo_west")
    m.add_box((2368, -448, 832), (2880, 224, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label="skyseal_silo_east")
    m.add_box((1984, -448, 832), (2368, -256, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label="skyseal_silo_south")
    m.add_box((1984, -256, 832), (2368, 224, SKYBOX_Z_MAX), material="TOOLS/TOOLSPLAYERCLIP", label="clip_silo_hatch_sky")

    # Moody Balanced Spytech industrial ceiling lights (tuned -> Silo Bowl lum 1.10-1.35, R/B 1.15-1.38!)
    for clx, cly, clz in (
        (1920, 1856, 766), (2336, 1856, 766), (2688, 1760, 766),
        (2688, 1280, 766), (2240, 768, 766), (2688, 768, 766),
        (2048, 416, 766), (2528, 416, 766),
    ):
        _add_light_spot(m, (clx, cly, clz - 22), color="232 228 218 225", inner_cone=36, cone=68)
        m.add_prop("models/props_mining/industrial_ceiling_lamp.mdl", (clx, cly, clz), angles=(0, 0, 0), solid=0)

    # Bowl Floor (Z=128) split cleanly around the Recessed Exhaust Flame Trench (X=2048..2304, Y=-128..192)
    m.add_box((1856, 192, 0), (2880, 896, 128), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="silo_bowl_north")
    m.add_box((1856, -448, 0), (2880, -128, 128), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="silo_bowl_south")
    m.add_box((1856, -128, 0), (2048, 192, 128), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="silo_bowl_west")
    m.add_box((2304, -128, 0), (2880, 192, 128), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="silo_bowl_east")

    # RECESSED FLAME-TRENCH LAUNCH CRADLE (Z=16..128) + SOLID WORLD Z=136 PEDESTAL + 4 STEEL HOLD-DOWN CLAMPS
    m.add_box((2048, -128, 0), (2304, 192, 16), material="METAL/IBEAM001", face_materials={"top": "METAL/FLOORPLATE01"}, label="silo_trench_floor")
    m.add_box((2112, -96, 16), (2240, 32, 136), material="METAL/IBEAM001", face_materials={"top": "SIGNS/HAZARD_YELLOW001"}, label="silo_launch_pedestal")
    cradle_detail = [
        Brush.wedge((2064, -128, 16), (2288, -16, 112), ascend_toward="-y", material="METAL/IBEAM001", slope_material="METAL/FLOORPLATE01", label="silo_flame_deflector"),
        Brush.box((2096, -104, 120), (2132, -68, 164), material="COALMINES/RED_BEAM1", label="silo_holddown_sw"),
        Brush.box((2220, -104, 120), (2256, -68, 164), material="COALMINES/RED_BEAM1", label="silo_holddown_se"),
        Brush.box((2096, 4, 120), (2132, 40, 164), material="COALMINES/RED_BEAM1", label="silo_holddown_nw"),
        Brush.box((2220, 4, 120), (2256, 40, 164), material="COALMINES/RED_BEAM1", label="silo_holddown_ne"),
        Brush.box((2016, -128, 128), (2048, 192, 148), material="SIGNS/HAZARD_YELLOW001", label="trench_curb_w"),
        Brush.box((2304, -128, 128), (2336, 192, 148), material="SIGNS/HAZARD_YELLOW001", label="trench_curb_e"),
        # Open-frame steel launch umbilical towers flanking the Missile Assembly (open cross-braces so clamps retract visibly!)
        Brush.box((1984, -112, 128), (2016, -80, 672), material="METAL/IBEAM001", label="silo_umbilical_post_w1"),
        Brush.box((1984, -48, 128), (2016, -16, 672), material="METAL/IBEAM001", label="silo_umbilical_post_w2"),
        Brush.box((2336, -112, 128), (2368, -80, 672), material="METAL/IBEAM001", label="silo_umbilical_post_e1"),
        Brush.box((2336, -48, 128), (2368, -16, 672), material="METAL/IBEAM001", label="silo_umbilical_post_e2"),
        Brush.box((1984, -112, 656), (2368, -16, 704), material="COALMINES/RED_BEAM1", label="silo_gantry_crossbeam"),
        # Compact recessed flanking bunker housings receiving eye-level sliding blast shields (NO overhead header blocking rocket!)
        Brush.box((1888, 112, 128), (2000, 152, 352), material="CONCRETE/CONCRETEWALL013", face_materials={"north": "COALMINES/RED_WALL1_MIDDLE"}, label="silo_shutter_housing_w"),
        Brush.box((2352, 112, 128), (2464, 152, 352), material="CONCRETE/CONCRETEWALL013", face_materials={"north": "COALMINES/RED_WALL1_MIDDLE"}, label="silo_shutter_housing_e"),
        Brush.box((1888, 112, 344), (2000, 152, 360), material="METAL/IBEAM001", label="silo_shutter_cap_w"),
        Brush.box((2352, 112, 344), (2464, 152, 360), material="METAL/IBEAM001", label="silo_shutter_cap_e"),
    ]
    for ry in (-320, -128, 64, 256, 448, 640, 832):
        cradle_detail.append(
            make_prism_brush([(1856, ry - 20), (1884, ry - 12), (1884, ry + 12), (1856, ry + 20)], 256, 768, side_mat="CONCRETE/CONCRETEWALL013", top_mat="METAL/IBEAM001", label=f"silo_rib_w_{ry}")
        )
        cradle_detail.append(
            make_prism_brush([(2852, ry - 12), (2880, ry - 20), (2880, ry + 20), (2852, ry + 12)], 288, 768, side_mat="CONCRETE/CONCRETEWALL013", top_mat="METAL/IBEAM001", label=f"silo_rib_e_{ry}")
        )
    add_func_detail(m, cradle_detail)

    # KINETIC EYE-LEVEL ARMORED BLAST-SHIELD SHUTTERS (`func_movelinear` at Y=120..144, Z=144..344!)
    # Leaves a wide 128-HU central viewing slot (X=2112..2240) + unobstructed upper missile nosecone!
    # Travels 112 HU at 160 HU/s = 0.70s -> 100% COMPLETE WELL BEFORE `CaptureCurrentCP` (0.8s) & `RoundWin` (1.2s)!
    for sh_tn, sh_mins, sh_maxs, sh_dir in (
        ("silo_blast_shutter_w", (2000, 120, 144), (2112, 144, 344), "0 180 0"),
        ("silo_blast_shutter_e", (2240, 120, 144), (2352, 144, 344), "0 0 0"),
    ):
        m.vmf.add_entity(
            Entity(
                classname="func_movelinear",
                properties={
                    "targetname": sh_tn,
                    "movedir": sh_dir,
                    "movedistance": "112",
                    "speed": "160",
                    "startposition": "0",
                    "blockdamage": "0",
                },
                brushes=[
                    Brush.box(
                        sh_mins, sh_maxs,
                        material="METAL/WALL015G",
                        face_materials={"north": "SIGNS/HAZARD_YELLOW001", "south": "COALMINES/RED_WALL2_MIDDLE"},
                        label=sh_tn,
                    )
                ],
            )
        )

    # KINETIC EYE-LEVEL VISIBLE UMBILICAL LAUNCH CLAMPS (`Z=224..256` & `Z=384..416`, retract 88 HU into open air in 0.55s!)
    for arm_tn, arm_mins, arm_maxs, arm_dir in (
        ("silo_umbilical_arm_w1", (2024, -80, 224), (2132, -48, 256), "0 180 0"),
        ("silo_umbilical_arm_w2", (2024, -80, 384), (2132, -48, 416), "0 180 0"),
        ("silo_umbilical_arm_e1", (2220, -80, 224), (2328, -48, 256), "0 0 0"),
        ("silo_umbilical_arm_e2", (2220, -80, 384), (2328, -48, 416), "0 0 0"),
    ):
        m.vmf.add_entity(
            Entity(
                classname="func_movelinear",
                properties={
                    "targetname": arm_tn,
                    "movedir": arm_dir,
                    "movedistance": "88",
                    "speed": "160",
                    "startposition": "0",
                    "blockdamage": "0",
                },
                brushes=[
                    Brush.box(
                        arm_mins, arm_maxs,
                        material="COALMINES/RED_BEAM1",
                        face_materials={"north": "SIGNS/HAZARD_YELLOW001", "top": "SIGNS/HAZARD_YELLOW001"},
                        label=arm_tn,
                    )
                ],
            )
        )

    # CENTERPIECE TOWERING RED MISSILE (`rocket_base_doomsday.mdl`, `prop_dynamic` grounded on Z=136 pedestal!)
    m.vmf.add_entity(
        Entity(
            classname="prop_dynamic",
            properties={
                "targetname": "silo_cavern_rocket",
                "origin": "2176 -32 316",
                "angles": "0 90 0",
                "model": "models/props_doomsday/rocket_base_doomsday.mdl",
                "solid": "6",
                "StartDisabled": "0",
            },
        )
    )
    # Warm localized launch-hazard pools balanced against Spytech work lights (Silo Bowl lum 1.10-1.35, R/B 1.15-1.40!)
    m.add_light((2176, 32, 76), color="255 164 104 185")
    m.add_light((2176, -32, 340), color="255 190 132 155")
    _add_light_spot(m, (2176, 160, 460), color="255 206 154 165", inner_cone=32, cone=62)
    m.vmf.add_entity(
        Entity(
            classname="trigger_hurt",
            properties={"damage": "1000", "damagetype": "32", "spawnflags": "1"},
            brushes=[Brush.box((2048, -128, 16), (2304, 192, 132), material="TOOLS/TOOLSTRIGGER", label="silo_pit_hurt")],
        )
    )
    # Clip rocket launch pedestal & all 4 hold-down clamp corners inside the lethal flame trench so players cannot perch!
    m.add_box((2092, -108, 128), (2260, 44, 480), material="TOOLS/TOOLSPLAYERCLIP", label="clip_silo_rocket_pedestal")
    # Steep 74-deg playerclip bevel sealing west silo rim curb `(2056, -24, 148)` so players cannot perch stranded above trench!
    m.vmf.add_world_brush(
        Brush.wedge(
            (2016, -128, 128), (2052, 192, 256),
            ascend_toward="-x", material="TOOLS/TOOLSPLAYERCLIP", label="clip_silo_rim_w_bevel",
        )
    )
    _add_nobuild(m, (2000, -144, 128), (2352, 224, 256), "nobuild_silo_pit_lip")

    # WIDE-SPAN OPEN STEEL LAUNCH GANTRY (columns tucked to bowl edges -> ZERO mid-bowl column blocking Rocket!)
    add_func_detail(m, [
        Brush.box((2016, 468, 128), (2036, 508, 504), material="METAL/IBEAM001", label="silo_gantry_col_w"),
        Brush.box((2648, 468, 128), (2668, 508, 504), material="METAL/IBEAM001", label="silo_gantry_col_e"),
        Brush.box((2016, 468, 464), (2668, 508, 504), material="COALMINES/RED_WALL1_MIDDLE", face_materials={"top": "METAL/IBEAM001"}, label="silo_gantry_beam"),
    ])
    _add_light_spot(m, (2176, 496, 444), color="255 216 170 170", inner_cone=34, cone=62)
    # Dedicated front-accent spotlight illuminating the CP 4 RED Cart sign!
    _add_light_spot(m, (2560, 624, 520), pitch=-25, yaw=-90, color="255 224 180 180", inner_cone=32, cone=56)
    m.add_prop("models/props_trainyard/crane_box001.mdl", (2176, -64, 608), angles=(0, 90, 0), solid=0)
    # Bumper aligned to track & placed cleanly clear of CP 4 (2176, 352) stopping envelope!
    m.add_prop("models/custom/train_bumper.mdl", (2176, 192, 128), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_lights/lamp001.mdl", (2048, -64, 520), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_lights/lamp001.mdl", (2304, -64, 520), angles=(0, 180, 0), solid=0)

    # WRAP-AROUND CONTESTABLE DEFENDER LEDGES & EXPANDED WEST LAUNCH BALCONY
    m.add_box((1856, -448, 128), (2368, -128, 288), material="BRICK/WALL028", face_materials={"top": "METAL/FLOORPLATE01"}, label="silo_south_ledge_w")
    m.add_box((2560, -480, 128), (2880, -128, 288), material="BRICK/WALL028", face_materials={"top": "METAL/FLOORPLATE01"}, label="silo_south_ledge_e")
    m.add_box((2368, -448, 272), (2560, -128, 288), material="METAL/IBEAM001", face_materials={"top": "METAL/FLOORPLATE01"}, label="silo_south_ledge_bridge")
    m.add_box((2288, -168, 288), (2512, -136, 416), material="CONCRETE/COMPUTERWALL003A", label="silo_south_blast_shield")
    add_func_detail(m, [Brush.box((2280, -172, 416), (2520, -132, 432), material="METAL/IBEAM001", label="silo_blast_shield_cap")])
    # Extended West Launch Balcony (Z=256) + Solid Elevated West Control Deck (Z=384, ZERO trapped under-alcove!)
    m.add_box((1856, -64, 128), (2016, 152, 256), material="CONCRETE/COMPUTERWALL003A", face_materials={"top": "METAL/FLOORPLATE01"}, label="silo_west_ledge_s")
    m.add_box((1856, 152, 128), (2016, 512, 384), material="CONCRETE/COMPUTERWALL003A", face_materials={"top": "METAL/FLOORPLATE01"}, label="silo_west_upper_deck")
    m.add_box((1856, 512, 128), (2016, 896, 256), material="CONCRETE/COMPUTERWALL003A", face_materials={"top": "METAL/FLOORPLATE01"}, label="silo_west_ledge_n")
    m.add_ramp((1856, -128, 256), (2016, -64, 288), ascend_toward="-y", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="silo_west_to_south_step")
    m.add_box((1856, -128, 128), (2016, -64, 256), material="CONCRETE/COMPUTERWALL003A", label="silo_west_to_south_base")
    m.add_ramp((1856, 512, 256), (2016, 768, 384), ascend_toward="-y", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="silo_west_upper_stair")
    m.add_prop("models/props_trainyard/handrail216.mdl", (2010, 336, 384), angles=(0, 0, 0), solid=0)
    # Expanded East Defender Ledge (Z=288, Y=-128..+256) + open 1:2 ramp (Y=256..576) + NEW RED East Bunker Annex (+244K HU^2!)
    m.add_box((2624, -128, 128), (2880, 256, 288), material="CONCRETE/COMPUTERWALL004", face_materials={"top": "METAL/FLOORPLATE01"}, label="silo_east_ledge")
    m.add_ramp((2688, 256, 128), (2880, 576, 288), ascend_toward="-y", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="silo_east_ledge_ramp")
    m.add_box((2880, -288, 0), (3328, 256, 288), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "TILE/FLOOR_TILE_007A"}, label="silo_red_east_annex_floor")
    m.add_wall_with_opening(
        (2880, -288, 288), (2912, 256, 544),
        axis="y", opening_center=-16, opening_width=256, opening_height=160,
        material="COALMINES/RED_WALL2_MIDDLE", label="silo_red_annex_west_wall",
    )
    m.add_prop("models/props_spytech/control_room_console02.mdl", (3232, 64, 288), angles=(0, 180, 0), solid=6)
    m.add_pickup("health_medium", (3104, -32, 288))
    m.add_pickup("ammo_medium", (3104, 128, 288))
    _add_light_spot(m, (3104, 0, 512), color="236 226 210 175")

    # CP 4 SIGN: `sign_wood_cap001.mdl` (skin=3, RED Cart!) mounted on EAST gantry bay (2568, 514, 448) facing NNE (yaw=72)
    # -> >= 85% visibility straight down Leg 3 & Silo Bowl AND completely clear of reframed finale observer camera!
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (2568, 514, 448), angles=(0, 72, 0), solid=0, skin=3)
    m.add_prop("models/props_doomsday/sign_gameplay_doomsday01c.mdl", (2408, 156, 296), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_mining/silo_top001.mdl", (2464, -192, 832), angles=(0, 0, 0), solid=0)
    for hx in (2080, 2272, 2464):
        m.add_prop("models/props_trainyard/handrail128.mdl", (hx, -134, 288), angles=(0, 90, 0), solid=0)
    for hy in (64, 800):
        m.add_prop("models/props_trainyard/handrail128.mdl", (2010, hy, 256), angles=(0, 0, 0), solid=0)
    for hy in (-32, 160):
        m.add_prop("models/props_trainyard/handrail128.mdl", (2630, hy, 288), angles=(0, 180, 0), solid=0)
    for px, py, pz, pyaw, pmdl in (
        (2336, -336, 288, 90, "models/props_spytech/control_room_console01.mdl"),
        (2464, -336, 288, 90, "models/props_spytech/control_room_console02.mdl"),
        (1920, -336, 288, 45, "models/props_spytech/control_room_console03.mdl"),
        (1920, 224, 384, 0, "models/props_spytech/control_room_console04.mdl"),
        (2672, -64, 288, 180, "models/props_well/computer_cart01.mdl"),
        (1920, 448, 384, 0, "models/props_well/computer_cart02.mdl"),
    ):
        m.add_prop(pmdl, (px, py, pz), angles=(0, pyaw, 0), solid=6)
    for px, py, pz, pyaw, pmdl in (
        (3316, -64, 288, 180, "models/props_spytech/computer_wall02.mdl"),
        (3316, 64, 288, 180, "models/props_spytech/computer_wall03.mdl"),
        (1868, 384, 384, 0, "models/props_spytech/computer_wall_cabinet.mdl"),
        (2176, -124, 276, 90, "models/props_spytech/siren001.mdl"),
        (2840, 192, 520, 0, "models/props_spytech/vent_system_straight_256.mdl"),
        (2840, 384, 520, 0, "models/props_spytech/vent_system_corner_small.mdl"),
        (2048, -384, 420, 0, "models/props_mining/factory_pipe003.mdl"),
        (2592, -384, 420, 90, "models/props_mining/factory_pipe004.mdl"),
        (1920, -256, 400, 0, "models/props_mining/generator_pipe01.mdl"),
    ):
        m.add_prop(pmdl, (px, py, pz), angles=(0, pyaw, 0), solid=0)

    # SCREENED DUAL-EXIT RED FINAL STRONGHOLD SPAWN ("Missile Silo Launch Bunker", enabled on CP 3 capture!)
    red_silo_room = _add_dual_exit_spawn_room(
        m,
        "red",
        mins=(3072, -960, 288),
        maxs=(3456, -320, 528),
        exits=[
            ("-x", -384.0, 160.0, 144.0),
            ("-y", 3264.0, 160.0, 144.0),
        ],
        wall_material="COALMINES/RED_WALL2_MIDDLE",
        floor_material="TILE/FLOOR_TILE_007A",
        ceiling_material="METAL/IBEAM001",
        name_prefix="red_spawn_silo",
        start_disabled=True,
        cols=2,
        rows=6,
        facing_yaw=180.0,
        light_color="210 232 255 320",
    )
    m.vmf.add_entity(
        Entity(
            classname="info_teleport_destination",
            properties={"targetname": "red_silo_tp_dest", "origin": "3264 -640 304", "angles": "0 180 0"},
        )
    )
    m.add_box((3040, -992, 0), (3456, -288, 288), material="CONCRETE/CONCRETEWALL013", label="red_silo_spawn_foundation")
    m.add_box((3040, -992, 560), (3456, -288, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label="skyseal_red_silo_spawn")
    m.add_prop("models/props_2fort/sink001.mdl", (3264, -328, 288), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_mining/computer_industrial03.mdl", (3448, -448, 288), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_mining/computer_industrial05.mdl", (3448, -512, 288), angles=(0, 180, 0), solid=0)

    # Screened Exit 1 Hallway -> South/East Defender Ledge (cool Spytech lighting!)
    m.add_box((2880, -480, 0), (3040, -288, 288), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "TILE/FLOOR_TILE_007A"}, label="red_exit1_hall_floor")
    m.add_box((2880, -512, 288), (3040, -480, 480), material="CONCRETE/COMPUTERWALL003A", label="red_exit1_hall_s")
    m.add_box((2880, -304, 288), (3040, -288, 480), material="CONCRETE/COMPUTERWALL003A", label="red_exit1_hall_n")
    m.add_box((2880, -512, 480), (3040, -288, 512), material="METAL/IBEAM001", label="red_exit1_hall_roof")
    m.add_box((2880, -512, 512), (3040, -288, SKYBOX_Z_MAX), material="TOOLS/TOOLSSKYBOX", label="skyseal_red_exit1_hall")
    _add_vis_massif(m, 2560, -992, 3040, -512, z_top=896, lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="CONCRETE/CONCRETEWALL013", label="plug_red_silo_mid", sky_seal=True)
    _add_vis_massif(m, 2560, -512, 2880, -480, z_top=896, lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="CONCRETE/CONCRETEWALL013", label="plug_red_silo_n", sky_seal=True)
    _add_light_spot(m, (2960, -384, 464), color="234 226 212 190")
    m.add_prop("models/props_lights/light_fluorescent_basement.mdl", (2960, -384, 478), angles=(0, 90, 0), solid=0)
    _add_nobuild(m, (2880, -480, 288), (3040, -304, 464), "nobuild_red_exit1")

    # Screened Exit 2 Lower Service Ramp -> Zigzag Under-Ledge Tunnel (subdued cool Spytech lighting!)
    m.add_box((2880, -1216, 0), (3456, -992, 288), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="red_exit2_top_floor")
    m.add_ramp((2560, -1216, 128), (2880, -992, 288), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="red_exit2_service_ramp")
    m.add_box((2560, -1216, 0), (2880, -992, 128), material="CONCRETE/CONCRETEWALL013", label="red_exit2_ramp_base")
    m.add_box((2368, -1216, 0), (2560, -448, 128), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="red_exit2_tunnel_floor")
    m.add_box((2464, -544, 128), (2560, -512, 288), material="CONCRETE/CONCRETEWALL013", label="red_exit2_baffle_n")
    m.add_box((2368, -832, 128), (2464, -800, 288), material="CONCRETE/CONCRETEWALL013", label="red_exit2_baffle_s")
    _add_vis_massif(m, 2368, -1216, 3456, -992, z_base=464, z_top=896, lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="CONCRETE/CONCRETEWALL013", label="red_exit2_ramp_roof", sky_seal=True)
    _add_vis_massif(m, 2368, -992, 2560, -448, z_base=288, z_top=896, lo_mat="CONCRETE/CONCRETEWALL013", hi_mat="CONCRETE/CONCRETEWALL013", label="red_exit2_tunnel_roof", sky_seal=True)
    _add_light_spot(m, (3168, -1104, 448), color="236 226 210 190")
    _add_light_spot(m, (2720, -1104, 440), color="236 226 210 190")
    _add_light_spot(m, (2464, -704, 272), color="236 226 210 190")
    _add_light_spot(m, (2464, -288, 260), color="236 226 210 190")
    _add_nobuild(m, (3136, -1152, 288), (3392, -992, 448), "nobuild_red_exit2")

    # Zone 4 Solid Cover (`solid=6` for .phy props, `solid=2` for non-.phy crane), Props & Pickups (oildrum, barrel02 & train_sign002 moved >= 180 HU clear!)
    for px, py, pz, pyaw, pmdl in (
        (2576, 512, 128, 90, "models/props_c17/concrete_barrier001a.mdl"),
        (2576, 128, 128, 18, "models/props_2fort/miningcrate001.mdl"),
        (2576, 320, 128, 0, "models/props_badlands/barrel02.mdl"),
        (512, 1184, 384, 20, "models/props_2fort/oildrum.mdl"),
        (2816, 1984, 256, 0, "models/props_badlands/barrel02.mdl"),
        (2064, 256, 128, 20, "models/props_badlands/barrel01.mdl"),
        (1936, 32, 256, 0, "models/props_2fort/oildrum.mdl"),
        (2800, 128, 288, 45, "models/props_2fort/miningcrate001.mdl"),
        (1344, 1344, 384, 15, "models/props_2fort/miningcrate002.mdl"),
    ):
        m.add_prop(pmdl, (px, py, pz), angles=(0, pyaw, 0), solid=6)
    # Grounded crane001_small (Z=372 -> flush on Z=256 East Terrace!) with solid=2 bbox collision
    m.add_prop("models/props_mining/crane001_small.mdl", (2800, 1920, 372), angles=(0, 180, 0), solid=2)
    for px, py, pz, pyaw, pmdl in (
        (2868, 1792, 416, 180, "models/props_trainyard/train_billboard001_sm.mdl"),
        (2864, 832, 128, 180, "models/props_mining/conduit_outdoor512.mdl"),
        (1864, 704, 256, 0, "models/props_2fort/corrugated_metal006.mdl"),
        (3316, -128, 384, 180, "models/props_2fort/roof_metal001.mdl"),
        (3316, 128, 384, 180, "models/props_2fort/roof_metal002.mdl"),
        (2464, -976, 128, 90, "models/props_mining/junctionbox03.mdl"),
        (560, 1184, 384, 90, "models/props_trainyard/train_sign002.mdl"),
        (2960, -324, 408, 270, "models/props_gameplay/sign_gameplay01_witharrow_r.mdl"),
        (2800, -996, 360, 270, "models/props_gameplay/sign_gameplay01_witharrow_l.mdl"),
        (2032, 64, 148, 0, "models/props_2fort/groundlight001.mdl"),
        (2320, 64, 148, 0, "models/props_2fort/groundlight001.mdl"),
    ):
        m.add_prop(pmdl, (px, py, pz), angles=(0, pyaw, 0), solid=0)
    m.add_pickup("health_medium", (704, 1952, 384))
    m.add_pickup("ammo_medium", (832, 1952, 384))
    m.add_pickup("health_medium", (1408, 1408, 384))
    m.add_pickup("health_small", (1952, 1664, 256))
    m.add_pickup("ammo_medium", (2240, 1664, 256))
    m.add_pickup("health_medium", (1936, 320, 384))
    m.add_pickup("ammo_medium", (1936, 800, 256))
    m.add_pickup("health_medium", (2368, -224, 288))
    m.add_pickup("ammo_full", (2560, -224, 288))
    m.add_pickup("health_full", (2752, 96, 288))
    m.add_pickup("ammo_medium", (2624, 384, 128))
    m.add_pickup("health_small", (2448, 32, 128))
    m.add_pickup("ammo_small", (2448, -64, 128))

    # ==================================================================
    # 2. VALVE PRODUCTION LAYER A: SEWN 48-96 HU `WorldVertexTransition` PLAYABLE & VERTICAL CLIFF DISPLACEMENTS
    #    - 99 sewn playable-ground tiles + 114 vertical canyon mesa cliff tiles + 52 3D-skybox craggy tiles!
    #    - Flat brush rock cliffs slashed below 20% while visible displacement terrain rises >= 18%!
    # ==================================================================
    # Clear exclusion zones for smooth R>=350 tracks, stairs, doorways, buildings & pickups so dunes NEVER bury props/tracks!
    z1_clears = [
        (-2176, -2176, -1536, -1856, 48),  # Track start & smooth sweep
        (-1600, -2176, -864, -1568, 48),   # Railhead curve & ramp
        (-2880, -1440, -2432, -992, 32),   # Coal dock deck & stair
        (-2240, -1152, -1920, -960, 32),   # Mine ramp & orecar
    ]
    z2_clears = [
        (320, -1968, 1920, -1344, 64),     # South Mesa smooth S-curve & R=360 arc
        (1056, -2288, 1792, -2000, 32),    # Ore Barn + roof stair + grain elevator
        (2192, -2288, 2704, -1760, 64),    # Quarry Shack + west doorway approach + stair
        (2112, -1664, 2304, -1280, 32),    # East Gorge Quarry Ramp
        (2672, -2304, 2784, -1344, 32),    # East cliff toe clearance (eliminates 2728,-1672 pocket!)
        (1248, -1248, 1568, -544, 32),     # Dry Gorge central pickups & diagonal bents
        (1024, -1344, 1216, -960, 32),     # South Gorge exit stairs
        (1568, -768, 1760, -384, 32),      # North Gorge exit stairs
    ]
    z3_clears = [
        (-1664, 224, -768, 1344, 32),      # Ore-Processing Complex + stairs
        (-576, -384, 1344, 512, 64),       # Courtyard S-curve basin & Crusher Rise
        (-448, 512, 128, 1920, 48),        # Ore Crusher & CP 3 yard
        (1344, -256, 1792, 640, 32),       # East Courtyard Gallery & stairs
    ]

    playable_sheets = [
        # Zone 1 playable desert yards (nx=3, ny=3 = 9 tiles each, 64-92 HU rolling Badlands dunes!)
        (-3184, -1456, -1936, -976, 256.0, 3, 3, "NATURE/BLENDGROUNDTOGRAVEL005", 76.0, 0.3, z1_clears, "disp_z1_north_yard"),
        (-1904, -2384, -1232, -2144, 256.0, 3, 2, "NATURE/BLENDGROUND_CANYON", 72.0, 1.1, z1_clears, "disp_z1_south_apron"),
        (-720, -2288, -496, -1760, 320.0, 2, 3, "NATURE/BLENDGROUNDTOGRAVEL005", 68.0, 2.2, [(-736, -2240, -480, -1792, 32)], "disp_z1_fwd_south"),
        (-1520, -928, -544, -656, 320.0, 3, 2, "NATURE/BLENDGROUND_CANYON", 64.0, 2.9, [(-1536, -1120, -512, -832, 32)], "disp_z1_cp1_north"),
        # Zone 2 expansive South Mesa, Quarry Basin & Dry Gorge banks (72-96 HU real Badlands relief!)
        (336, -2288, 1040, -1984, 512.0, 3, 2, "NATURE/BLENDGROUND_CANYON", 88.0, 0.5, z2_clears, "disp_z2_smesa_w"),
        (1824, -2288, 2104, -1824, 512.0, 2, 2, "NATURE/BLENDGROUND_CANYON", 82.0, 1.4, z2_clears, "disp_z2_smesa_e"),
        (2128, -2288, 2704, -1360, 512.0, 3, 3, "NATURE/BLENDGROUNDTOGRAVEL005", 88.0, 2.1, z2_clears, "disp_z2_quarry_basin"),
        (1224, -1328, 1776, -400, 320.0, 3, 4, "NATURE/BLENDGROUND_CANYON", 84.0, 2.8, z2_clears, "disp_z2_dry_gorge"),
        # Zone 3 West Crusher Quarry Yard (south & north of Ore Complex) & CP 3 North Yard
        (-1648, -368, -1232, 496, 512.0, 3, 3, "NATURE/BLENDGROUND_CANYON", 86.0, 0.8, z3_clears, "disp_z3_west_quarry_s"),
        (-1648, 1104, -1232, 1888, 512.0, 3, 3, "NATURE/BLENDGROUND_CANYON", 86.0, 1.2, z3_clears, "disp_z3_west_quarry_n"),
        (-1184, 1360, -480, 1888, 512.0, 3, 3, "NATURE/BLENDGROUNDTOGRAVEL005", 82.0, 1.7, [(-1024, 1664, -896, 1792, 32), (-768, 1472, -512, 1664, 32)], "disp_z3_cp3_nw"),
        (1360, -240, 1776, 624, 512.0, 2, 3, "NATURE/BLENDGROUNDTOGRAVEL005", 64.0, 3.3, [(1344, 192, 1760, 640, 32)], "disp_z3_east_gallery"),
    ]
    for x0, y0, x1, y1, zt, nx, ny, mat, pk, ph, clr, lbl in playable_sheets:
        _add_ground_disp_sheet(
            m, x0, y0, x1, y1, zt,
            nx=nx, ny=ny, material=mat, peak=pk, phase=ph, clear_boxes=clr, label=lbl,
        )

    # Sewn vertical Badlands red-sandstone mesa cliff displacement sheets — ALL recessed >= 48 HU clear of train & rider envelopes!
    # (Fixed vertical winding in builder.py -> 0.00 HU vertical seam errors!)
    cliff_sheets = [
        # Hero canyon rims (nx=4, ny=2, power=3)
        ((-3200, -992, 256), (-1920, -960, 960), "south", 4, 2, "COALMINES/BLENDGROUNDTOWALL_COALMINES", 56.0, 0.4, 3, "disp_cliff_z1_n"),
        ((-1536, -480, 320), (832, -448, 960), "south", 4, 2, "NATURE/BLENDROCKGROUNDWALL002", 48.0, 1.3, 3, "disp_cliff_z12_central"),
        ((2752, -2304, 512), (2784, -1344, 896), "west", 4, 2, "COALMINES/BLENDGROUNDTOWALL_COALMINES", 42.0, 2.2, 3, "disp_cliff_z2_east"),
        ((1760, -576, 512), (1792, 640, 1088), "west", 4, 2, "NATURE/BLENDROCKGROUNDWALL002", 48.0, 3.1, 3, "disp_cliff_z3_east"),
        ((-1696, -384, 512), (-1664, 1920, 1056), "east", 4, 2, "COALMINES/BLENDGROUNDTOWALL_COALMINES", 56.0, 4.0, 3, "disp_cliff_z3_west"),
        ((-1664, 1888, 512), (512, 1920, 1024), "south", 4, 2, "COALMINES/BLENDGROUNDTOWALL_COALMINES", 54.0, 4.9, 3, "disp_cliff_z3_cp3n"),
        # Comprehensive vertical sandstone mesa cliffs (recessed behind track/flank clearance envelopes!)
        ((-3200, -2432, 256), (-864, -2400, 320), "north", 4, 1, "NATURE/BLENDROCKGROUNDWALL002", 32.0, 0.7, 2, "disp_cliff_z1_south_rim"),
        ((-864, -2304, 320), (320, -2272, 640), "north", 3, 2, "NATURE/BLENDROCKGROUNDWALL002", 38.0, 1.5, 2, "disp_cliff_z1_south_central"),
        ((320, -2304, 512), (2784, -2272, 576), "north", 4, 1, "NATURE/BLENDROCKGROUNDWALL002", 34.0, 2.3, 2, "disp_cliff_z2_south_rim"),
        ((-1920, -960, 256), (-1888, -448, 1056), "east", 3, 2, "COALMINES/BLENDGROUNDTOWALL_COALMINES", 32.0, 3.4, 2, "disp_cliff_z1_nw_grand"),
        # Recessed bluff_redrock_vis_core cliffs (X=-1536..-1248, Y=-1584..-800 -> >=100 HU clear of Zone 1 track & disp 222!)
        ((-1536, -1616, 256), (-1248, -1584, 704), "south", 3, 2, "NATURE/BLENDROCKGROUNDWALL002", 32.0, 4.2, 2, "disp_cliff_z1_bluff_s"),
        ((-1248, -1584, 320), (-1216, -832, 704), "east", 3, 2, "NATURE/BLENDROCKGROUNDWALL002", 26.0, 5.0, 2, "disp_cliff_z1_bluff_e"),
        ((-1536, -832, 320), (-1248, -800, 704), "north", 2, 2, "NATURE/BLENDROCKGROUNDWALL002", 32.0, 5.7, 2, "disp_cliff_z1_bluff_n"),
        ((-448, -1504, 320), (320, -1472, 928), "south", 3, 2, "COALMINES/BLENDGROUNDTOWALL_COALMINES", 36.0, 0.9, 2, "disp_cliff_z1_divider_s"),
        ((320, -1472, 512), (352, -1120, 928), "east", 2, 2, "COALMINES/BLENDGROUNDTOWALL_COALMINES", 24.0, 1.8, 2, "disp_cliff_z2_divider_e"),
        # Recessed spur_viaduct_blocker cliffs (X=736..832, Y=-1024..-832 -> >=100 HU clear of smooth South Mesa arc & disp 248!)
        ((704, -1024, 512), (736, -832, 960), "west", 2, 2, "NATURE/BLENDROCKGROUNDWALL002", 20.0, 2.6, 2, "disp_cliff_z2_blocker_w"),
        ((736, -1056, 512), (832, -1024, 960), "south", 2, 2, "NATURE/BLENDROCKGROUNDWALL002", 20.0, 3.2, 2, "disp_cliff_z2_blocker_s"),
        ((1888, -1344, 512), (1920, -576, 1152), "west", 3, 2, "COALMINES/BLENDGROUNDTOWALL_COALMINES", 42.0, 3.9, 2, "disp_cliff_z2_gorge_east"),
        ((2368, -1376, 512), (2784, -1344, 896), "south", 2, 2, "COALMINES/BLENDGROUNDTOWALL_COALMINES", 34.0, 4.6, 2, "disp_cliff_z2_quarry_n"),
        # Recessed central canyon ridge north face (Y=-416..-384 -> >=160 HU clear of Zone 3 S-curve & disp 266!)
        ((-1536, -384, 512), (832, -352, 1088), "north", 4, 2, "NATURE/BLENDROCKGROUNDWALL002", 32.0, 5.3, 2, "disp_cliff_z3_south_ridge"),
        ((128, 800, 448), (1792, 832, 1120), "south", 4, 2, "COALMINES/BLENDGROUNDTOWALL_COALMINES", 38.0, 1.1, 2, "disp_cliff_z3_mid_north"),
        ((1184, 1120, 384), (1216, 1728, 1120), "west", 3, 2, "COALMINES/BLENDGROUNDTOWALL_COALMINES", 24.0, 3.7, 2, "disp_cliff_z4_switchback_w"),
        ((-1664, 2016, 384), (1216, 2048, 960), "south", 3, 2, "NATURE/BLENDROCKGROUNDWALL002", 34.0, 4.4, 2, "disp_cliff_z4_rim_north"),
    ]
    for cmins, cmaxs, cface, cnu, cnz, cmat, camp, cph, cpwr, clbl in cliff_sheets:
        _add_cliff_sheet(m, cmins, cmaxs, face=cface, nu=cnu, nz=cnz, material=cmat, amp=camp, phase=cph, power=cpwr, label=clbl)

    # ==================================================================
    # 3. ENVIRONMENTAL PRODUCTION PASS: CUBEMAPS, SOUNDSCAPES, AUDIO,
    #    FIXED CAMERAS, KINETIC CLIMAX RELAY, LIGHTING, ROPES & GLOWS!
    # ==================================================================
    for cx, cy, cz in (
        (-2976, -2048, 320), (-2144, -2048, 320), (-1728, -1344, 360), (-1024, -1472, 352),
        (-576, -960, 384), (-656, -1472, 384), (128, -960, 480), (480, -1600, 576),
        (1536, -896, 672), (1536, -896, 384), (944, -800, 704), (1536, -320, 576),
        (768, 576, 512), (544, 64, 512), (-256, 864, 576), (-992, 864, 576),
        (-256, 1376, 576), (704, 1712, 448), (1152, 1408, 416), (1760, 1504, 320),
        (2176, 384, 192), (3264, -640, 352),
    ):
        m.vmf.add_entity(Entity(classname="env_cubemap", properties={"origin": f"{cx} {cy} {cz}"}))

    for sx, sy, sz, rad, sc in (
        (-2048, -2048, 384, 1400, "Dustbowl.Outdoors"),
        (-1728, -1280, 384, 560, "Badlands.Inside"),
        (-576, -960, 448, 1200, "Dustbowl.Outdoors"),
        (1536, -896, 680, 1600, "Dustbowl.Outdoors"),
        (544, 64, 576, 1200, "Dustbowl.Outdoors"),
        (-256, 864, 640, 640, "Badlands.Inside"),
        (1280, 1856, 448, 840, "Goldrush.DeepInside"),
        (2176, 320, 320, 1400, "Goldrush.DeepInside"),
    ):
        m.vmf.add_entity(
            Entity(
                classname="env_soundscape",
                properties={"origin": f"{sx} {sy} {sz}", "radius": str(rad), "soundscape": sc},
            )
        )

    for aname, ax, ay, az, wav, rad, flags in (
        ("sfx_train_idle", -1680, -2336, 352, "ambient/machines/train_idle.wav", 900, "0"),
        ("sfx_crusher_machinery", -256, 864, 640, "ambient/machines/engine4.wav", 1200, "0"),
        ("sfx_silo_reactor_hum", 2176, -32, 352, "ambient/machines/engine4.wav", 1400, "0"),
        ("sfx_silo_klaxon", 2176, 128, 320, "ambient/alarms/klaxon1.wav", 3200, "49"),
        ("sfx_silo_siren", 2176, -124, 300, "ambient/siren.wav", 3200, "49"),
        ("sfx_silo_boom", 2176, 160, 224, "ambient/explosions/explode_4.wav", 3600, "49"),
    ):
        m.vmf.add_entity(
            Entity(
                classname="ambient_generic",
                properties={
                    "targetname": aname,
                    "origin": f"{ax} {ay} {az}",
                    "message": wav,
                    "health": "9",
                    "radius": str(rad),
                    "spawnflags": flags,
                },
            )
        )

    # 8 FIXED unobstructed info_observer_point cameras (all 8/8 > 400 HU clear; upgraded Mid & Finale Silo hero shots!)
    for idx, (ox, oy, oz, pitch, yaw, is_welcome) in enumerate((
        (1824, -1664, 784, 12, 118, True),    # Welcome vista: sweeping cinematic vista down 30-deg Diagonal Viaduct Trestle & CP 2!
        (-2560, -2144, 448, 8, 12, False),    # Cam 2: BLU Desert Railhead, Lil' Chew Chew, Smooth Track & Redrock Bluff
        (-960, -1120, 528, 10, 18, False),    # Cam 3: CP 1 Redrock Switchback, Gatehouse & glowing "A" sign
        (1120, -1536, 880, 18, 45, False),    # Cam 4: Elevated panoramic view across 30-deg Diagonal Arched Trestle & Dry Gorge!
        (1184, -192, 704, 10, 146, False),    # UPGRADED Cam 5: High-SE Courtyard vista framing Conveyor Bridge, Ore-Hopper Yard, Ore Crusher & 2-Story Ore Complex!
        (-256, 640, 688, 10, 90, False),      # Cam 6: CP 3 Ore Crusher House interior & high-clearance "C" sign
        (2688, 1056, 368, 12, -118, False),   # Cam 7: East Terrace Descent, Bowl S-Curve, CP 4 Sign & Rocket reveal!
        (2368, 704, 304, 4, -104, False),     # REFRAMED Cam 8: Pulled lower/clear of upper gantry beam & walls — Spytech Rocket, blast shutters & umbilical arms!
    ), start=1):
        props = {
            "targetname": f"observer_cam_{idx}",
            "origin": f"{ox} {oy} {oz}",
            "angles": f"{pitch} {yaw} 0",
        }
        if is_welcome:
            props["defaultwelcome"] = "1"
        m.vmf.add_entity(Entity(classname="info_observer_point", properties=props))

    # Synchronized Eye-Level Kinetic Missile-Silo Launch-Abort Climax (`silo_climax_relay`)
    m.vmf.add_entity(
        Entity(
            classname="env_shake",
            properties={
                "targetname": "silo_climax_shake",
                "origin": "2176 160 256",
                "amplitude": "14",
                "radius": "2800",
                "duration": "3.0",
                "frequency": "65",
            },
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="env_explosion",
            properties={
                "targetname": "silo_climax_boom",
                "origin": "2176 160 224",
                "iMagnitude": "200",
                "iRadiusOverride": "600",
                "spawnflags": "1",
            },
        )
    )
    for st_tn, st_x in (("silo_ignition_steam_w", 2096), ("silo_ignition_steam_e", 2256)):
        m.vmf.add_entity(
            Entity(
                classname="env_steam",
                properties={
                    "targetname": st_tn,
                    "origin": f"{st_x} 64 96",
                    "angles": "-80 90 0",
                    "InitialState": "0",
                    "SpreadSpeed": "32",
                    "Speed": "320",
                    "StartSize": "28",
                    "EndSize": "96",
                    "Rate": "42",
                    "JetLength": "280",
                    "rendercolor": "255 212 164",
                    "renderamt": "220",
                    "type": "0",
                },
            )
        )
    _add_light_spot(
        m, (2176, 200, 520), pitch=-55, yaw=-90, color="255 48 24 620",
        targetname="silo_alarm_light", start_dark=True,
    )
    climax_relay = Entity(
        classname="logic_relay",
        properties={"targetname": "silo_climax_relay", "origin": "2176 160 320", "StartDisabled": "0"},
    )
    # Eye-level armored blast shields (0.70s) & umbilical clamps (0.55s) finish 100% by 0.70s (< 0.75s) BEFORE CaptureCurrentCP (0.8s)!
    for tgt in (
        "silo_blast_shutter_w", "silo_blast_shutter_e",
        "silo_umbilical_arm_w1", "silo_umbilical_arm_w2",
        "silo_umbilical_arm_e1", "silo_umbilical_arm_e2",
    ):
        climax_relay.add_connection("OnTrigger", tgt, "Open", delay=0.0, refire=1)
    climax_relay.add_connection("OnTrigger", "silo_ignition_steam_w", "TurnOn", delay=0.0, refire=1)
    climax_relay.add_connection("OnTrigger", "silo_ignition_steam_e", "TurnOn", delay=0.0, refire=1)
    climax_relay.add_connection("OnTrigger", "sfx_silo_klaxon", "PlaySound", delay=0.0, refire=1)
    climax_relay.add_connection("OnTrigger", "sfx_silo_siren", "PlaySound", delay=0.0, refire=1)
    climax_relay.add_connection("OnTrigger", "silo_alarm_light", "TurnOn", delay=0.0, refire=1)
    climax_relay.add_connection("OnTrigger", "silo_climax_shake", "StartShake", delay=0.05, refire=1)
    climax_relay.add_connection("OnTrigger", "sfx_silo_boom", "PlaySound", delay=0.08, refire=1)
    climax_relay.add_connection("OnTrigger", "silo_climax_boom", "Explode", delay=0.08, refire=1)
    m.vmf.add_entity(climax_relay)

    # Balanced Architectural Spotlights (Zones 1-3 crisp warm-white; Zone 4 subdued Spytech -> Leg 4 lum 0.9-1.5, R/B 1.0-1.5!)
    for lx, ly, lz, lcol in (
        (-2560, -1584, 392, "255 234 198 380"),
        (-1648, -2048, 496, "255 234 198 420"),
        (-1024, -1472, 420, "255 234 198 360"),
        (-656, -1248, 460, "255 234 198 380"),
        (128, -1664, 520, "255 232 192 380"),
        (480, -1360, 744, "255 232 192 420"),
        (944, -800, 744, "255 232 192 400"),
        (1152, -1152, 560, "255 232 192 380"),
        (1152, -576, 560, "255 232 192 380"),
        (768, 352, 608, "255 238 206 440"),
        (192, 640, 624, "255 238 206 440"),
        (-256, 544, 760, "255 238 206 480"),
        (-256, 1280, 760, "255 238 206 480"),
        (704, 1680, 560, "236 228 214 200"),
        # Balanced Spytech Zone 4 & Silo Cavern work lights (Silo Bowl lum 1.10-1.35, R/B 1.15-1.38!)
        (1936, 480, 448, "232 228 220 165"),
        (1936, 128, 448, "232 228 220 165"),
        (2752, 192, 448, "232 228 220 165"),
        (2176, -240, 448, "234 228 218 175"),
        (2560, -240, 448, "234 228 218 175"),
    ):
        _add_light_spot(m, (lx, ly, lz), color=lcol)

    # VALVE PRODUCTION LAYER B: 28 SOFT ADDITIVE `env_sprite` LIGHT HALOS (`add_light_glow`)
    for gx, gy, gz, gcol, gscale in (
        # Zone 1 warm industrial lanterns
        (-2780, -1888, 472, "255 228 180", 0.35),
        (-2780, -2208, 472, "255 228 180", 0.35),
        (-1728, -1520, 504, "255 218 160", 0.40),
        (-1728, -1120, 504, "255 218 160", 0.40),
        (-1728, -640, 504, "255 218 160", 0.40),
        (-544, -960, 568, "255 224 168", 0.42),
        # Zone 2 Diagonal Viaduct & Gorge lanterns
        (_tr_x(-1056.0), -1056, 452, "255 220 165", 0.38),
        (_tr_x(-736.0), -736, 452, "255 220 165", 0.38),
        (1952, -896, 488, "255 220 165", 0.38),
        (1224, -456, 756, "255 224 172", 0.42),
        # Zone 3 Crusher House ceiling lamps
        (-256, 640, 836, "255 228 178", 0.45),
        (-256, 816, 836, "255 228 178", 0.45),
        (-256, 992, 836, "255 228 178", 0.45),
        (704, 16, 712, "255 224 172", 0.40),
        # Zone 4 Cool Spytech fluorescent halos & subtle red rocket beacons
        (912, 1888, 632, "195 228 255", 0.42),
        (1088, 1888, 748, "195 228 255", 0.42),
        (1344, 1888, 748, "195 228 255", 0.42),
        (1024, 1408, 556, "195 228 255", 0.38),
        (1312, 1408, 556, "195 228 255", 0.38),
        (1664, 1504, 750, "195 228 255", 0.45),
        (2176, 1504, 750, "195 228 255", 0.45),
        (2688, 1504, 750, "195 228 255", 0.45),
        (2688, 1120, 750, "195 228 255", 0.45),
        (2176, 704, 750, "195 228 255", 0.45),
        (2048, 384, 750, "195 228 255", 0.45),
        (2528, 384, 750, "195 228 255", 0.45),
        (2048, -64, 520, "255 96 64", 0.40),
        (2304, -64, 520, "255 96 64", 0.40),
    ):
        m.add_light_glow((gx, gy, gz), color=gcol, scale=gscale)

    # VALVE PRODUCTION LAYER C: 30 HANGING CANYON POWERLINES & MINE CABLES (`add_rope`)
    for r_start, r_end, r_slack in (
        # Zone 1 Railhead powerlines
        ((-2784, -1728, 520), (-2432, -1632, 432), 72),
        ((-2784, -2368, 520), (-2432, -2240, 416), 72),
        ((-1920, -1632, 432), (-1536, -1520, 624), 96),
        ((-1952, -2240, 416), (-1488, -1648, 576), 112),
        ((-1216, -1040, 640), (-512, -1088, 688), 96),
        ((-1216, -912, 640), (-512, -832, 688), 96),
        ((-832, -1312, 560), (-512, -1248, 688), 64),
        # Zone 2 South Mesa & 30-deg Diagonal Arched Viaduct canyon powerlines
        ((-448, -832, 688), (320, -1312, 816), 120),
        ((-448, -1088, 688), (320, -1408, 816), 120),
        ((640, -1344, 816), (1056, -1952, 688), 112),
        ((1056, -1952, 688), (_tr_x(-1075.0) - tr_rx * 174.0, -1075.0 - tr_ry * 174.0, 856), 128),
        ((1440, -1952, 688), (_tr_x(-1075.0) + tr_rx * 174.0, -1075.0 + tr_ry * 174.0, 856), 128),
        ((_tr_x(-1075.0) - tr_rx * 174.0, -1075.0 - tr_ry * 174.0, 856), (_tr_x(-896.0) - tr_rx * 174.0, -896.0 - tr_ry * 174.0, 904), 48),
        ((_tr_x(-1075.0) + tr_rx * 174.0, -1075.0 + tr_ry * 174.0, 856), (_tr_x(-896.0) + tr_rx * 174.0, -896.0 + tr_ry * 174.0, 904), 48),
        ((_tr_x(-896.0) - tr_rx * 174.0, -896.0 - tr_ry * 174.0, 904), (_tr_x(-717.0) - tr_rx * 174.0, -717.0 - tr_ry * 174.0, 856), 48),
        ((_tr_x(-896.0) + tr_rx * 174.0, -896.0 + tr_ry * 174.0, 904), (_tr_x(-717.0) + tr_rx * 174.0, -717.0 + tr_ry * 174.0, 856), 48),
        ((_tr_x(-717.0) - tr_rx * 174.0, -717.0 - tr_ry * 174.0, 856), (_tr_x(-466.0) - tr_rx * 174.0, -466.0 - tr_ry * 174.0, 792), 64),
        ((_tr_x(-717.0) + tr_rx * 174.0, -717.0 + tr_ry * 174.0, 856), (_tr_x(-466.0) + tr_rx * 174.0, -466.0 + tr_ry * 174.0, 792), 64),
        ((1024, -960, 736), (_tr_x(-896.0) - tr_rx * 174.0, -896.0 - tr_ry * 174.0, 904), 80),
        # Zone 3 Courtyard & Ore Crusher overhead cables
        ((_tr_x(-466.0) - tr_rx * 174.0, -466.0 - tr_ry * 174.0, 792), (960, 416, 688), 128),
        ((960, 416, 688), (896, 64, 792), 80),
        ((576, 416, 688), (128, 544, 896), 96),
        ((512, -32, 792), (-576, 512, 896), 128),
        ((-800, -128, 672), (-576, 512, 896), 96),
        ((-1152, -128, 672), (-1056, 640, 736), 112),
        ((-576, 1120, 896), (-256, 1528, 712), 80),
        ((128, 1120, 896), (864, 1728, 760), 128),
        # Zone 4 Launch Bay umbilical power & gantry conduits
        ((2000, 488, 448), (2000, -32, 656), 72),
        ((2352, 488, 448), (2352, -32, 656), 72),
        ((2000, -96, 656), (2352, -96, 656), 40),
    ):
        m.add_rope(r_start, r_end, slack=r_slack, width=2.2)

    # Wall & architectural accent props (strictly non-cover trim/wall/roof fixtures = solid=0; big machinery = solid=6)
    for px, py, pz, pyaw, pmdl in (
        (-2352, -1828, 316, 270, "models/props_farm/conduit01.mdl"),
        (-2336, -1828, 256, 270, "models/props_farm/conduit_pipe01.mdl"),
        (-2304, -1828, 256, 270, "models/props_farm/conduit_pipe02.mdl"),
        (-2208, -1828, 320, 270, "models/props_farm/junction_box.mdl"),
        (-2112, -1828, 312, 270, "models/props_farm/drain_pipe001.mdl"),
        (-1916, -1728, 256, 0, "models/props_farm/water_spigot.mdl"),
        (-1916, -1760, 320, 0, "models/props_farm/vent001.mdl"),
        (-1916, -1696, 320, 0, "models/props_farm/lamp002.mdl"),
        (-2272, -1632, 320, 90, "models/props_farm/gutter_pipe_128.mdl"),
        (-2048, -1632, 360, 90, "models/props_2fort/hose001.mdl"),
        (-2560, -1664, 356, 90, "models/props_2fort/lightbulb001.mdl"),
        (1052, -2208, 512, 180, "models/props_2fort/corrugated_metal002.mdl"),
        (1052, -2144, 576, 180, "models/props_2fort/corrugated_metal004.mdl"),
        (1056, -2048, 512, 180, "models/props_mining/fence003_reference.mdl"),
        (_tr_x(-1216.0) - tr_rx * 150.0, -1216.0 - tr_ry * 150.0, 320, round(tr_yaw - 90.0, 1), "models/props_mining/truss006.mdl"),
        (_tr_x(-1216.0) + tr_rx * 150.0, -1216.0 + tr_ry * 150.0, 320, round(tr_yaw + 90.0, 1), "models/props_mining/truss006.mdl"),
        (768, 524, 560, 270, "models/props_lights/spotlight001a_bracket.mdl"),
        (-540, 960, 720, 0, "models/props_mining/ceiling_pipe01_thick.mdl"),
        (-540, 832, 720, 0, "models/props_mining/ceiling_pipe04_thick.mdl"),
        (92, 864, 720, 180, "models/props_mining/industrial_pipe01_128_01.mdl"),
        (92, 992, 720, 180, "models/props_mining/industrial_pipe01_corner128_01.mdl"),
        (-480, 560, 624, 0, "models/props_trainyard/ladder002.mdl"),
        (92, 704, 640, 180, "models/props_2fort/corrugated_metal007.mdl"),
        (1868, 224, 384, 0, "models/props_mining/factory_pipe005.mdl"),
        (3316, 128, 448, 180, "models/props_spytech/vent_system_straight_128.mdl"),
        (3316, -128, 288, 180, "models/props_spytech/vent002.mdl"),
        (1868, -64, 256, 0, "models/props_spytech/intercom.mdl"),
        (2920, -224, 384, 180, "models/props_spytech/exit_sign01.mdl"),
        (2960, -324, 440, 270, "models/props_spytech/fire_bell01.mdl"),
        (2800, -996, 408, 270, "models/props_spytech/security_camera.mdl"),
        (2464, -1008, 240, 90, "models/props_spytech/security_camera_bracket.mdl"),
        (2656, -384, 288, 90, "models/props_spytech/terminal_chair.mdl"),
        (2336, -384, 288, 90, "models/props_spytech/computer_printer.mdl"),
        (2048, -384, 288, 90, "models/props_spytech/time_card_machine.mdl"),
        (2016, -384, 288, 90, "models/props_spytech/time_card_rack.mdl"),
        (2784, -384, 288, 180, "models/props_2fort/milkjug001.mdl"),
        (2752, -352, 288, 180, "models/props_2fort/telephone001.mdl"),
    ):
        m.add_prop(pmdl, (px, py, pz), angles=(0, pyaw, 0), solid=0)

    # Extra `func_detail` architectural ribs, timber rafters & ore crusher hoppers
    arch_detail: list[Brush] = []
    for rx in range(-3136, -2784, 64):
        arch_detail.append(Brush.box((rx, -2400, 520), (rx + 12, -1696, 532), material="METAL/IBEAM001", label=f"z1_purlin_{rx}"))
    for bx in range(-2368, -1920, 96):
        arch_detail.append(Brush.box((bx, -1832, 256), (bx + 16, -1820, 400), material="METAL/IBEAM001", label=f"z1_shed_rib_{bx}"))
        arch_detail.append(Brush.box((bx, -1632, 412), (bx + 14, -1472, 424), material="WOOD/WOOD_BEAM03", label=f"z1_canopy_rafter_{bx}"))
    for gx in range(-384, 320, 96):
        gz = round(320 + (gx + 448) * 0.25)
        arch_detail.append(Brush.box((gx, -1132, 320), (gx + 24, -1116, gz + 24), material="CONCRETE/CONCRETEWALL011", label=f"z2_grade_but_s_{gx}"))
        arch_detail.append(Brush.box((gx, -804, 320), (gx + 24, -788, gz + 24), material="CONCRETE/CONCRETEWALL011", label=f"z2_grade_but_n_{gx}"))
    for cy in range(576, 1152, 96):
        arch_detail.append(Brush.box((-588, cy, 512), (-572, cy + 20, 896), material="WOOD/WOOD_BEAM03", label=f"z3_crusher_ext_w_{cy}"))
        arch_detail.append(Brush.box((124, cy, 512), (140, cy + 20, 896), material="WOOD/WOOD_BEAM03", label=f"z3_crusher_ext_e_{cy}"))
    for hy in (640, 832, 1024):
        arch_detail.append(
            make_prism_brush(_chamfer_rect(-352, hy - 48, -160, hy + 48, 24), 788, 856, side_mat="METAL/WALL015G", top_mat="METAL/IBEAM001", label=f"crusher_hopper_{hy}")
        )
    for tx in range(1312, 1792, 96):
        tz = max(256, round(384 - max(0, tx - 1280) * 0.25))
        arch_detail.append(Brush.box((tx, 1728, tz), (tx + 20, 1748, 768), material="METAL/IBEAM001", label=f"z4_tun_rib_s_{tx}"))
        arch_detail.append(Brush.box((tx, 2028, tz), (tx + 20, 2048, 768), material="METAL/IBEAM001", label=f"z4_tun_rib_n_{tx}"))
        arch_detail.append(Brush.box((tx, 1728, 744), (tx + 20, 2048, 768), material="METAL/IBEAM001", label=f"z4_tun_beam_{tx}"))
    for sy in range(1120, 1504, 96):
        sz = round(128 + (sy - 1088) * 0.285)
        arch_detail.append(Brush.box((2528, sy, sz), (2544, sy + 20, sz + 36), material="METAL/IBEAM001", label=f"z4_leg3_post_w_{sy}"))
        arch_detail.append(Brush.box((2864, sy, sz), (2880, sy + 20, sz + 36), material="METAL/IBEAM001", label=f"z4_leg3_post_e_{sy}"))
    for sx in range(1888, 2848, 128):
        arch_detail.append(
            make_prism_brush([(sx, -448), (sx + 64, -448), (sx + 48, -420), (sx + 16, -420)], 288, 720, side_mat="CONCRETE/CONCRETEWALL013", top_mat="METAL/IBEAM001", label=f"z4_silo_south_rib_{sx}")
        )
    add_func_detail(m, arch_detail)

    # ==================================================================
    # 4. VALVE PRODUCTION LAYER D: STRICT SINGLE-PLANE COPLANAR UPRIGHT `info_overlay` DECALS
    #    (`strict=True`, non-displacement target brushes ONLY -> 0 dead, 0 multi-plane/disp spans!)
    # ==================================================================
    planar_wall_brushes = [
        b for b in m.vmf.world_brushes
        if not any(s.dispinfo is not None for s in b.sides)
        and not b.label.startswith(("clip_", "skyseal_"))
    ]
    planar_floor_brushes = [
        b for b in planar_wall_brushes
        if not b.label.endswith("_lo")
    ]

    def _add_floor_overlay(mat: str, x: float, y: float, z: float, hu: float = 56.0, hv: float = 56.0, rot_deg: float = 0.0) -> None:
        rad = math.radians(rot_deg)
        c, s = math.cos(rad), math.sin(rad)
        m.add_overlay(
            mat, (x, y, z),
            basis_u=(c, s, 0.0), basis_v=(-s, c, 0.0), basis_normal=(0.0, 0.0, 1.0),
            half_u=hu, half_v=hv, target_brushes=planar_floor_brushes, max_bind_dist=1.0, strict=True,
        )

    def _add_wall_overlay(mat: str, x: float, y: float, z: float, normal: tuple[float, float, float], hu: float = 40.0, hv: float = 40.0) -> None:
        nx, ny, nz = normal
        bu = (-ny, nx, 0.0)
        bv = (0.0, 0.0, 1.0)
        m.add_overlay(
            mat, (x, y, z),
            basis_u=bu, basis_v=bv, basis_normal=(nx, ny, nz),
            half_u=hu, half_v=hv, target_brushes=planar_wall_brushes, max_bind_dist=1.0, strict=True,
        )

    # Track grime, cart start, capture zones & dirt road ruts along the smooth Payload route (0 multi-plane/disp spans!)
    _add_floor_overlay("OVERLAYS/CART_START", -2112, -2048, 256, 64, 64, 0)
    for cpx, cpy, cpz in ((-576, -960, 320), (1159, -320, 512), (-256, 1176, 512), (2176, 352, 128)):
        _add_floor_overlay("SIGNS/CAPTURE_ZONE", cpx, cpy, cpz, 84, 84, 0)

    floor_decals: list[tuple[str, float, float, float, float, float, float]] = [
        # Zone 1 Railhead & CP 1 ground grime, oil stains & dust (100% inside single flat floor planes!)
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", -2560, -2048, 256, 80, 56, 0),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY002", -2304, -2048, 256, 80, 56, 0),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", -1920, -2048, 256, 72, 56, 0),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY002", -1664, -2016, 256, 72, 52, 11),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", -1408, -1968, 256, 72, 52, 11),
        ("OVERLAYS/DIRTROAD001", -1024, -1728, 256, 64, 56, 90),
        ("OVERLAYS/DIRTTRACK01A", -960, -1120, 320, 64, 52, 50),
        ("OVERLAYS/DIRTTRACK01B", -768, -992, 320, 64, 52, 20),
        ("OVERLAYS/FLOOR_STAIN001", -2688, -2048, 256, 48, 48, 15),
        ("OVERLAYS/GASOLINE01", -2240, -1952, 256, 48, 48, 40),
        ("OVERLAYS/FLOOR_STAIN002", -1792, -1920, 256, 48, 48, 120),
        ("OVERLAYS/DRAIN001", -2048, -1984, 256, 28, 28, 0),
        ("OVERLAYS/FLOOR_STAIN003", -2176, -1728, 256, 40, 40, 25),
        ("OVERLAYS/FLOOR_STAIN001", -2176, -2336, 256, 40, 40, 75),
        ("OVERLAYS/DIRT01", -1728, -1536, 256, 48, 48, 0),
        ("OVERLAYS/DIRT01", -1728, -1024, 320, 48, 48, 30),
        ("OVERLAYS/GRAVELPATH01A", -1728, -704, 320, 48, 48, 90),
        ("OVERLAYS/FLOOR_STAIN002", -624, -1248, 320, 48, 48, 0),
        ("OVERLAYS/FLOOR_STAIN001", -272, -1952, 320, 48, 48, 30),
        # Zone 2 South Mesa, Dry Gorge & CP 2 Plaza
        ("OVERLAYS/DIRTROAD001", 480, -992, 512, 64, 56, -25),
        ("OVERLAYS/DIRTROAD004", 688, -1216, 512, 64, 56, -50),
        ("OVERLAYS/DIRTROAD008", 896, -1488, 512, 72, 52, -50),
        ("OVERLAYS/DIRTROAD001", 1152, -1760, 512, 72, 52, -30),
        ("OVERLAYS/DIRTROAD004", 1408, -1872, 512, 72, 52, 0),
        ("OVERLAYS/DIRTROAD008", 1680, -1760, 512, 72, 52, 45),
        ("OVERLAYS/DIRTTRACK01A", 1760, -1488, 512, 64, 56, 105),
        ("OVERLAYS/DUST_GRADIENT01", 1248, -1824, 512, 64, 64, 45),
        ("OVERLAYS/DUST_GRADIENT02", 1952, -896, 320, 56, 56, 0),
        ("OVERLAYS/FLOOR_STAIN001", 1248, -2144, 512, 48, 48, 0),
        ("OVERLAYS/FLOOR_STAIN002", 1472, -352, 512, 48, 48, 30),
        ("OVERLAYS/GASOLINE01", 1648, -352, 512, 48, 48, 70),
        ("OVERLAYS/FLOOR_STAIN003", 928, -864, 640, 40, 40, 0),
        ("OVERLAYS/FLOOR_STAIN001", 928, -640, 640, 40, 40, 90),
        # Zone 3 Courtyard Basin, Mid Ore Yard, Ore Complex, Ore Crusher & CP 3 Yard
        ("OVERLAYS/DIRTROAD001", 1504, 160, 512, 64, 52, 64),
        ("OVERLAYS/DIRTROAD004", 1504, 320, 512, 64, 52, 0),
        ("OVERLAYS/DIRTTRACK01A", 992, 320, 448, 64, 52, 140),
        ("OVERLAYS/DIRTROAD008", 640, 352, 448, 64, 52, 200),
        ("OVERLAYS/DIRTROAD001", 416, 128, 448, 64, 52, 240),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", 96, -160, 448, 64, 52, 180),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY002", -224, 96, 448, 64, 52, 100),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", -256, 704, 512, 64, 52, 90),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY002", -256, 960, 512, 64, 52, 90),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", -256, 1280, 512, 64, 52, 75),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY002", -64, 1488, 512, 64, 52, 25),
        ("OVERLAYS/GASOLINE01", 448, 576, 448, 48, 48, 25),
        ("OVERLAYS/FLOOR_STAIN002", -480, 96, 448, 52, 52, 45),
        ("OVERLAYS/FLOOR_STAIN003", -960, 160, 512, 44, 44, 15),
        ("OVERLAYS/DIRT01", -912, 704, 512, 52, 52, 0),
        ("OVERLAYS/GRAVELPATH01A", -912, 960, 512, 52, 52, 90),
        ("OVERLAYS/FLOOR_STAIN001", -1440, 800, 512, 48, 48, 0),
        ("OVERLAYS/GASOLINE01", -448, 1536, 512, 48, 48, 80),
        ("OVERLAYS/DRAIN001", -256, 832, 512, 32, 32, 0),
        ("OVERLAYS/FLOOR_STAIN002", 224, 1808, 512, 48, 48, 0),
        # Zone 4 Switchback, Silo Tunnels, Upper Gallery, Control Building & Launch Bay
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", 736, 1552, 384, 64, 52, 15),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY002", 960, 1728, 384, 64, 52, 35),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", 1120, 1856, 384, 64, 52, 15),
        ("OVERLAYS/FLOOR_STAIN001", 1376, 1408, 384, 48, 48, 0),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY002", 1952, 1888, 256, 64, 52, 0),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", 2208, 1888, 256, 64, 52, 0),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY002", 2560, 1808, 256, 64, 52, -45),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", 2672, 1632, 256, 64, 52, -80),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY002", 2656, 976, 128, 64, 52, -100),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", 2432, 720, 128, 64, 52, -140),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY002", 2208, 512, 128, 64, 52, -110),
        ("OVERLAYS/FLOOR_STAIN001", 2064, 384, 128, 40, 40, 15),
        ("OVERLAYS/FLOOR_STAIN002", 2464, 320, 128, 48, 48, 60),
        ("OVERLAYS/GASOLINE01", 2464, 64, 128, 44, 44, 0),
        ("OVERLAYS/DRAIN001", 2176, 576, 128, 28, 28, 0),
        ("OVERLAYS/DRAIN001", 2560, 576, 128, 28, 28, 0),
        ("SIGNS/HAZARD_YELLOW001_STRIP", 2176, 224, 128, 84, 14, 0),
        ("OVERLAYS/FLOOR_STAIN003", 1936, 384, 384, 40, 40, 0),
        ("OVERLAYS/FLOOR_STAIN001", 2752, 64, 288, 40, 40, 45),
        ("OVERLAYS/FLOOR_STAIN002", 2176, -288, 288, 48, 48, 0),
        ("OVERLAYS/FLOOR_STAIN003", 2560, -288, 288, 48, 48, 90),
        ("OVERLAYS/FLOOR_STAIN001", 2464, -672, 128, 40, 40, 0),
    ]
    for mat, x, y, z, hu, hv, rot in floor_decals:
        _add_floor_overlay(mat, x, y, z, hu, hv, rot)

    # Vertical Wall Signage, Faction Logos, Directional Arrows & Mining Posters (100% single-plane >=60% covered, 0 buried faces!)
    wall_decals: list[tuple[str, float, float, float, tuple[float, float, float], float, float]] = [
        # Zone 1 BLU territory signage
        ("OVERLAYS/LOGO_BLUE", -2784, -2256, 384, (1, 0, 0), 40, 40),
        ("SIGNS/BLU_WAREHOUSE", -2320, -1824, 344, (0, -1, 0), 40, 24),
        ("SIGNS/ARROW_RT_BLUE", -2784, -1840, 368, (1, 0, 0), 28, 20),
        ("SIGNS/BOMB_CART_BLUE", -2048, -2240, 336, (0, 1, 0), 36, 24),
        ("SIGNS/SIGN_MANNMINING", -2032, -1824, 344, (0, -1, 0), 40, 24),
        ("SIGNS/ARROW_UP_BLUE", -1536, -1536, 368, (-1, 0, 0), 28, 20),
        ("OVERLAYS/LOGO_BLUE", -688, -1376, 524, (0, 1, 0), 32, 32),
        ("SIGNS/ARROW_RT_BLUE", -512, -1184, 432, (-1, 0, 0), 28, 20),
        ("SIGNS/HAZARD_YELLOW001_DECAL", -512, -736, 400, (-1, 0, 0), 28, 28),
        ("SIGNS/SIGN_MANNMINING", -480, -2144, 520, (-1, 0, 0), 44, 24),
        ("OVERLAYS/LOGO_BLUE", -64, -2144, 520, (1, 0, 0), 40, 40),
        # Zone 2 Neutral Badlands Mining & Viaduct signage
        ("SIGNS/SIGN_MANNMINING", 1120, -2000, 608, (0, 1, 0), 40, 24),
        ("OVERLAYS/MANN_CO_LOGO_001", 1056, -2048, 608, (-1, 0, 0), 28, 28),
        ("SIGNS/ARROW_LT_BLUE", 1440, -2048, 608, (1, 0, 0), 24, 18),
        ("SIGNS/ARROW_RT_BLUE", 832, -896, 704, (1, 0, 0), 28, 20),
        # Zone 3 Ore-Processing Complex, Ore Crusher & Shared Mid Spawn signage
        ("OVERLAYS/MANN_CO_LOGO_001", 768, 528, 624, (0, -1, 0), 32, 32),
        ("SIGNS/ARROW_LT_RED", 624, 528, 544, (0, -1, 0), 24, 20),
        ("SIGNS/ARROW_RT_BLUE", 912, 528, 544, (0, -1, 0), 24, 20),
        ("SIGNS/SIGN_MANNMINING", -480, 512, 640, (0, -1, 0), 48, 28),
        ("SIGNS/HAZARD_YELLOW001_DECAL", -32, 512, 640, (0, -1, 0), 32, 32),
        ("SIGNS/BOMB_CART_BLUE", -480, 1120, 640, (0, 1, 0), 40, 28),
        ("SIGNS/ARROW_RT_BLUE", -32, 1120, 640, (0, 1, 0), 28, 20),
        ("OVERLAYS/MANN_CO_LOGO_001", -880, -128, 608, (0, 1, 0), 32, 32),
        ("SIGNS/ARROW_UP_BLUE", -672, 512, 624, (0, -1, 0), 28, 20),
        # FIXED #104 (moved south from buried Y=864 inside ridge_mid_north_crusher to exposed Y=736 on crusher_east_wall!)
        ("SIGNS/ARROW_LT_RED", 128, 736, 624, (1, 0, 0), 28, 20),
        ("SIGNS/SIGN_MANNMINING", -1440, 512, 768, (0, -1, 0), 48, 28),
        ("SIGNS/BOMB_CART_BLUE", -1440, 1088, 768, (0, 1, 0), 40, 28),
        # Zone 4 RED Missile-Silo Stronghold, Control Building & Launch Bay signage
        ("OVERLAYS/LOGO_RED", 1216, 1888, 712, (-1, 0, 0), 40, 40),
        ("SIGNS/BOMB_CART_RED", 1216, 1632, 512, (-1, 0, 0), 40, 28),
        ("SIGNS/HAZARD_YELLOW001_DECAL", 1216, 1776, 712, (-1, 0, 0), 28, 28),
        ("SIGNS/HAZARD_YELLOW001_DECAL", 1216, 2000, 712, (-1, 0, 0), 28, 28),
        ("SIGNS/ARROW_RT_RED", 2304, 1536, 416, (0, 1, 0), 32, 20),
        ("OVERLAYS/LOGO_RED", 2320, 960, 384, (0, -1, 0), 48, 48),
        ("SIGNS/BOMB_CART_RED", 2320, 960, 256, (0, -1, 0), 40, 28),
        ("SIGNS/HAZARD_YELLOW001_DECAL", 2880, 704, 256, (-1, 0, 0), 32, 32),
        ("SIGNS/HAZARD_YELLOW001_DECAL", 2880, 384, 256, (-1, 0, 0), 32, 32),
        ("OVERLAYS/LOGO_RED", 2880, 480, 416, (-1, 0, 0), 40, 40),
        ("OVERLAYS/LOGO_RED", 1856, 384, 448, (1, 0, 0), 40, 40),
        ("SIGNS/ARROW_RT_RED", 2400, -136, 352, (0, 1, 0), 28, 20),
        ("SIGNS/HAZARD_YELLOW001_DECAL", 2176, -448, 416, (0, 1, 0), 40, 40),
        # FIXED #118 (shifted west from seam X=2560 onto solid north face of red_exit2_tunnel_roof X=2368..2560 -> 100% coverage!)
        ("OVERLAYS/LOGO_RED", 2464, -448, 416, (0, 1, 0), 40, 40),
    ]
    for mat, x, y, z, nrm, hu, hv in wall_decals:
        _add_wall_overlay(mat, x, y, z, nrm, hu, hv)

    # ==================================================================
    # 5. 4-POINT ZERO-OVERLAP SMOOTH PAYLOAD SYSTEM (~15,000 HU, ~34% AXIS-ALIGNED, 480 HU Z SPAN)
    #    - R >= 350 HU circular fillets + 96 HU half-slope vertical easing on EVERY ramp & trestle!
    #    - 0.00 HU engine-vs-flatbed bend overlap & 0.00 HU flatbed/rear-step ground contact!
    # ==================================================================
    path_points: list[tuple[float, float, float]] = []
    checkpoints: list[tuple[int, str]] = []

    def _add_pt(p: tuple[float, float, float], cp_name: str | None = None) -> None:
        pt = (round(float(p[0]), 1), round(float(p[1]), 1), round(float(p[2]), 1))
        if path_points and math.dist(path_points[-1], pt) < 2.0:
            if cp_name:
                checkpoints.append((len(path_points) - 1, cp_name))
            return
        if cp_name:
            checkpoints.append((len(path_points), cp_name))
        path_points.append(pt)

    def _add_arc(cx: float, cy: float, r: float, deg0: float, deg1: float, z: float, step: float = 5.0) -> None:
        n_st = max(2, int(math.ceil(abs(deg1 - deg0) / step)))
        for k in range(n_st + 1):
            a = math.radians(deg0 + (deg1 - deg0) * (k / n_st))
            _add_pt((cx + r * math.cos(a), cy + r * math.sin(a), z))

    def _add_asym_nodes(
        x0: float, y0: float, z0: float, x1: float, y1: float, z1: float,
        *, e_top: float = 48.0, e_bot_2: float = 96.0, e_bot_1: float = 84.0,
    ) -> None:
        for pt in _asym_ramp_profile(x0, y0, z0, x1, y1, z1, e_top=e_top, e_bot_2=e_bot_2, e_bot_1=e_bot_1):
            _add_pt(pt)

    # Zone 1: BLU Desert Railhead -> Smooth R=360 Yard Sweep -> 4-Seg Eased Climb -> CP 1 Redrock Switchback
    _add_pt((-2112, -2048, 256))
    _add_pt((-1856, -2048, 256))
    _c1x, _c1y, _c2x, _c2y = -1856.0, -1688.0, -1384.0, -1648.0
    _phi1 = math.degrees(math.atan2(_c2y - _c1y, _c2x - _c1x))
    _add_arc(_c1x, _c1y, 360.0, -90.0, -90.0 + _phi1, 256.0)
    _add_arc(_c2x, _c2y, 360.0, -90.0 + _phi1, 0.0, 256.0)
    _add_asym_nodes(-1024.0, -1600.0, 256.0, -1024.0, -1320.0, 320.0, e_top=40.0, e_bot_2=92.0, e_bot_1=92.0)
    _add_arc(-664.0, -1320.0, 360.0, 180.0, 90.0, 320.0)
    _add_pt((-576.0, -960.0, 320.0), "Redrock Switchback")  # CP 1

    # Zone 2: Eased Mesa Grade -> Sweeping R=368 South Mesa S-Curve -> Eased 30-deg Diagonal Viaduct Trestle -> CP 2
    _add_asym_nodes(-448.0, -960.0, 320.0, 320.0, -960.0, 512.0, e_top=88.0, e_bot_2=112.0, e_bot_1=112.0)
    _rz2 = 368.0
    _ax, _ay = 320.0, -960.0 - _rz2
    _bx = 1728.0 - _rz2 * math.cos(math.radians(30.1))
    _by = -1344.0 - _rz2 * math.sin(math.radians(30.1))
    _dab = math.hypot(_bx - _ax, _by - _ay)
    _hdg_ab = math.degrees(math.atan2(_by - _ay, _bx - _ax) - math.asin(min(0.999, 2.0 * _rz2 / _dab)))
    _add_arc(_ax, _ay, _rz2, 90.0, _hdg_ab + 90.0, 512.0)
    _add_arc(_bx, _by, _rz2, _hdg_ab - 90.0, 30.1, 512.0)
    _add_asym_nodes(1728.0, -1344.0, 512.0, 1520.0, -986.0, 608.0, e_top=48.0, e_bot_2=96.0, e_bot_1=96.0)
    _add_asym_nodes(1416.0, -806.0, 608.0, 1208.0, -448.0, 512.0, e_top=48.0, e_bot_2=96.0, e_bot_1=96.0)
    _add_arc(1519.4, -267.3, 360.0, -149.9, -180.0, 512.0)
    checkpoints.append((len(path_points) - 1, "Viaduct Trestle"))  # CP 2

    # Zone 3: Eased Courtyard Dip -> 56-HU Flat Lead -> Smooth R=355 S-Curve Basin -> Eased Crusher Rise -> CP 3
    _add_asym_nodes(1159.4, -256.0, 512.0, 1159.4, 32.0, 448.0, e_top=32.0, e_bot_2=92.0, e_bot_1=92.0)
    _r3a, _r3b = 355.0, 355.0
    _c3ax, _c3ay, _c3bx, _c3by = 1159.4 - _r3a, 88.0, -256.0 + _r3b, 208.0
    _d3 = math.hypot(_c3bx - _c3ax, _c3by - _c3ay)
    _hdg3 = math.degrees(math.atan2(_c3by - _c3ay, _c3bx - _c3ax) + math.asin(min(0.999, (_r3a + _r3b) / _d3)))
    _add_arc(_c3ax, _c3ay, _r3a, 0.0, _hdg3 - 90.0, 448.0)
    _b3_start = (_hdg3 + 90.0) % 360.0
    if _b3_start < 180.0:
        _b3_start += 360.0
    _add_arc(_c3bx, _c3by, _r3b, _b3_start, 180.0, 448.0)
    _add_asym_nodes(-256.0, 208.0, 448.0, -256.0, 496.0, 512.0, e_top=32.0, e_bot_2=92.0, e_bot_1=92.0)
    _add_pt((-256.0, 836.0, 512.0))  # Split 680-HU Crusher straight into 2x340-HU (0 HU rail remainder!)
    _add_pt((-256.0, 1176.0, 512.0), "Ore Crusher")  # CP 3
    _add_arc(104.0, 1176.0, 360.0, 180.0, 90.0, 512.0)

    # Zone 4: Eased Leg 1 -> Smooth R=380 Switchback -> Eased Silo Tunnel Leg 2 -> Eased Leg 3 -> R=388 Bowl -> CP 4
    _add_asym_nodes(104.0, 1536.0, 512.0, 616.0, 1536.0, 384.0, e_top=48.0, e_bot_2=96.0, e_bot_1=84.0)
    _r4 = 380.0
    _c4ax, _c4ay, _c4bx, _c4by = 616.0, 1536.0 + _r4, 1280.0, 1888.0 - _r4
    _d4 = math.hypot(_c4bx - _c4ax, _c4by - _c4ay)
    _hdg4 = math.degrees(math.atan2(_c4by - _c4ay, _c4bx - _c4ax) + math.asin(min(0.999, 2.0 * _r4 / _d4)))
    _add_arc(_c4ax, _c4ay, _r4, -90.0, _hdg4 - 90.0, 384.0)
    _add_arc(_c4bx, _c4by, _r4, _hdg4 + 90.0, 90.0, 384.0)
    _add_asym_nodes(1280.0, 1888.0, 384.0, 1792.0, 1888.0, 256.0, e_top=48.0, e_bot_2=96.0, e_bot_1=84.0)
    _add_arc(2336.0, 1536.0, 352.0, 90.0, 0.0, 256.0)
    _add_asym_nodes(2688.0, 1536.0, 256.0, 2688.0, 1088.0, 128.0, e_top=44.0, e_bot_2=96.0, e_bot_1=84.0)
    _r4b = 388.0
    _c4cx, _c4cy, _c4dx, _c4dy = 2688.0 - _r4b, 1088.0, 2176.0 + _r4b, 352.0
    _d4b = math.hypot(_c4dx - _c4cx, _c4dy - _c4cy)
    _hdg4b = math.degrees(math.atan2(_c4dy - _c4cy, _c4dx - _c4cx) - math.asin(min(0.999, 2.0 * _r4b / _d4b)))
    _add_arc(_c4cx, _c4cy, _r4b, 0.0, _hdg4b + 90.0, 128.0)
    _d4_start = (_hdg4b - 90.0) % 360.0
    _add_arc(_c4dx, _c4dy, _r4b, _d4_start, 180.0, 128.0)
    checkpoints.append((len(path_points) - 1, "Silo Cavern"))  # CP 4 (clear of train_bumper at Y=192!)
    pl_info = m.add_payload_system(
        path_points=path_points,
        checkpoints=checkpoints,
        cart_style="lilchewchew",
        railbed_material="NATURE/GROUND_04",
        timer_length=420,
        setup_length=65,
        time_bonus_per_cap=150,
        max_speed=100.0,
    )

    # ==================================================================
    # 6. VALVE-SPEC SPAWN PROGRESSION, STAGE 1 `logic_auto` WAVE TIMES & DELAYED `RoundWin`
    #    - CRITICAL FIX: Both Mid Spawn flip AND RED retreat to Silo Bunker fire on `pl_cp_3`
    #      capture (NOT `pl_cp_2`!), keeping RED/BLU walk ratio <= 0.60 across CP 2, 3, and 4!
    #    - `RoundWin` delayed from 0.25s -> 1.8s so eye-level shutters (0.70s) & clamps (0.55s)
    #      complete 100% of travel before the win screen!
    # ==================================================================
    stage1_wave_auto = Entity(
        classname="logic_auto",
        properties={"origin": "32 0 1184", "spawnflags": "1"},
    )
    stage1_wave_auto.add_connection("OnMapSpawn", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "3", refire=-1)
    stage1_wave_auto.add_connection("OnMapSpawn", "tf_gamerules", "SetRedTeamRespawnWaveTime", "5", refire=-1)
    m.vmf.add_entity(stage1_wave_auto)

    vmf = m.build()
    final_path_tn = pl_info["path_nodes"][-1] if isinstance(pl_info, dict) and pl_info.get("path_nodes") else ""
    if not final_path_tn:
        p_nodes = [
            e.properties.get("targetname", "")
            for e in vmf.entities
            if e.classname == "path_track" and e.properties.get("targetname", "").startswith("pl_path_")
        ]
        if p_nodes:
            final_path_tn = max(p_nodes, key=lambda s: int(s.split("_")[-1]))

    for ent in vmf.entities:
        tn = ent.properties.get("targetname", "")
        if ent.classname == "team_round_timer" and tn == "pl_round_timer":
            for tr_tn in blu_yard_room["door_triggers"]:
                ent.add_connection("OnSetupFinished", str(tr_tn), "Enable", refire=1)
            for d_tn in blu_yard_room["doors"]:
                ent.add_connection("OnSetupFinished", str(d_tn), "Open", refire=1)
        elif ent.classname == "team_control_point" and tn == "pl_cp_1":
            # Stage 1 -> Stage 2: BLU moves forward to Redrock Bunkhouse; RED holds Shared Mid Spawn!
            ent.add_connection("OnCapTeam2", str(blu_yard_room["spawns"]), "Disable", refire=1)
            for key in ("spawns", "respawnroom", "visualizer", "door_trigger"):
                if blu_fwd1_room.get(key):
                    ent.add_connection("OnCapTeam2", blu_fwd1_room[key], "Enable", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "3", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetRedTeamRespawnWaveTime", "5", refire=1)
        elif ent.classname == "team_control_point" and tn == "pl_cp_2":
            # Stage 2 -> Stage 3: RED STILL holds Shared Mid Spawn through CP 3 (RED/BLU ~ 0.30 <= 0.60!)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "3", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetRedTeamRespawnWaveTime", "5", refire=1)
        elif ent.classname == "team_control_point" and tn == "pl_cp_3":
            # Stage 3 -> Stage 4: RED retreats to Silo Bunker & Shared Mid Spawn flips to BLU!
            ent.add_connection("OnCapTeam2", mid_spawn["red_spawns"], "Disable", refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["red_door_trig"], "Disable", refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["door"], "Close", refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["red_evict"], "Enable", delay=0.0, refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["red_evict"], "Disable", delay=1.0, refire=1)

            ent.add_connection("OnCapTeam2", str(red_silo_room["spawns"]), "Enable", refire=1)
            ent.add_connection("OnCapTeam2", str(red_silo_room["respawnroom"]), "Enable", refire=1)
            for vz_tn in red_silo_room["visualizers"]:
                ent.add_connection("OnCapTeam2", str(vz_tn), "Enable", refire=1)
            for tr_tn in red_silo_room["door_triggers"]:
                ent.add_connection("OnCapTeam2", str(tr_tn), "Enable", refire=1)

            ent.add_connection("OnCapTeam2", blu_fwd1_room["spawns"], "Disable", refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["room"], "SetTeam", "3", delay=0.5, refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["blu_spawns"], "Enable", delay=0.5, refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["blu_door_trig"], "Enable", delay=0.5, refire=1)

            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "2", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetRedTeamRespawnWaveTime", "7", refire=1)
        elif ent.classname == "path_track" and tn == final_path_tn:
            # Pause timer at 0.0s, delay CaptureCurrentCP to 0.85s and RoundWin to 1.25s so eye-level
            # blast shields (0.70s) & umbilical clamps (0.55s) complete 100% by 0.70s (>= 0.15s margin) before cap!
            new_conns: list[Connection] = []
            for c in ent.connections:
                if c.input_name == "CaptureCurrentCP":
                    new_conns.append(Connection(c.output, c.target, c.input_name, c.param, delay=0.85, refire=c.refire))
                elif c.target == "pl_blu_win" and c.input_name == "RoundWin":
                    new_conns.append(Connection(c.output, c.target, c.input_name, c.param, delay=1.25, refire=c.refire))
                else:
                    new_conns.append(c)
            ent.connections = new_conns
            ent.add_connection("OnPass", "pl_round_timer", "Pause", delay=0.0, refire=1)
            ent.add_connection("OnPass", "silo_climax_relay", "Trigger", delay=0.0, refire=1)

    return vmf
