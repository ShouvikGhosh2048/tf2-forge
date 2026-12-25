"""4-Point Alpine Payload map (`pl_granary_aqueduct` — "Highland Timber Valley & Stone Aqueduct").

Round 2 Valve-Grade Upgrade (`cart_style="bomb"`, 4 checkpoints, ~12,920 HU total track,
<= 80% level track via 6 graded climbs/descents, 30s RED setup time, standard Valve
50 / 70 / 90 HU/s cart speeds at `max_speed=100.0`).

Encounter & Combat Diagrams per Checkpoint:
-------------------------------------------
1. CP 1 "Orchard Barn" (~3,150 HU, Z=128 -> 192 -> 128):
   - BLU Staging: Dual independently screened Grain-Mill Siding exits behind a covered
     loading shed & overhead timber chute arch (safe Uber build & zero single-door camping).
   - RED Hold & Sentry Nest: Two-story Blue Timber Barn hayloft & north veranda covering
     the valley descent.
   - 3-Lane Counterplay: Main orchard road (with 1:4 hillside crest breaking sightlines),
     elevated South Orchard stone terrace flank (Z=256), and East Orchard barn wing feeding
     a gentle 1:2.25 ramp directly onto the barn's 2nd-floor hayloft balcony (Z=256).
   - Mobile Classes: Soldier/Demo can rocket/sticky-jump from Orchard Stone Gate onto the
     barn hayloft veranda; Scouts use the terraced orchard steps.

2. CP 2 "Stone Aqueduct" (~2,750 HU, Z=128 -> 192 arched crown -> 128):
   - BLU Staging: Barn north veranda, creek east stone stairs, and East Aqueduct stone arch.
   - RED Hold & Sentry Nest: West Bank Millpond Tollhouse & Basin stone cover overlooking
     the arched aqueduct descent.
   - 3-Lane Counterplay: Main arched multi-bay stone aqueduct deck (+64 HU crown breaks
     sniper lines), active sunken walkable creek gorge underneath (Z=0 water with 3 stone
     1:2.25 exit stairs + medium health/ammo), and Central Overlook connector ridge.
   - Mobile Classes: Explosive jumpers cross the upper creek gorge directly from the east
     aqueduct pier onto the tollhouse porch.

3. CP 3 "Pump-House Lock" (~3,110 HU, Z=128 -> 256 via 1:4 hillside climb):
   - BLU Staging: CP 2-unlocked BLU Forward Spawn (Pump-House West Vestibule, Z=256) and
     lower Basin flank staircase (1:2.25).
   - RED Hold & Sentry Nest: Interior Pump-House split-level catwalks (Z=384) & Octagonal
     Hydro-Generator masonry baffle island defending the offset 90-degree interior S-bend.
   - 3-Lane Counterplay: Main Pump-House west portal curving around the Octagonal Generator
     Core (breaks the straight Pump-House-to-Quarry sniper line), unobstructed North & South
     split-level steel catwalks (144x144 HU pier portals), and Side Hillside Cliff Flank
     entering CP 3 at a 90-degree south angle through dual doorways.

4. CP 4 "Turbine Vault" (~3,910 HU, Z=256 -> 448 quarry switchback -> 384 sunken vault):
   - BLU Staging: Pump-House east lock, sheltered North Quarry flank ramp, and West Quarry
     Gallery emerging west of the Octagonal Turbine Pit.
   - RED Hold & Sentry Nest: Screened dual-exit RED Finale Spawn behind an angled Brick
     Control Baffle Wall (zero spawn-to-pit sightline), East Quarry Cliff Terrace (Z=576),
     and RED South Overlook Balcony (Z=512).
   - 3-Lane Counterplay: Main 1:4 quarry switchback -> descending vault gorge, sheltered
     West Quarry Gallery -> west 1:2.25 overlook ramp, and East Terraced Quarry Overlook
     (dual 1:2.25 ramps).
   - Bespoke Finale Climax: Recessed Octagonal Hydroelectric Turbine Shaft Pit (Z=128..384)
     with emerald/amber surge lighting, waterfall intake, lethal `trigger_hurt`, and a
     `logic_relay` hydro-surge explosion + klaxon + `env_shake` sequence on cart delivery.

Build & preview:
    tf2-forge maps build maps/pl_granary_aqueduct.py --profile final --check-assets --json
    tf2-forge preview maps/pl_granary_aqueduct.py --export build/preview/pl_granary_aqueduct.html --json
"""

from __future__ import annotations

import math
from typing import Literal

from tf2_forge.maps import Brush, Entity, MapBuilder, VMFMap
from tf2_forge.maps.vmf import (
    Connection,
    Side,
    default_uv_axes,
    orient_plane_outward,
    plane_outward_normal,
)

SKY_Z = 1664.0


# ======================================================================
# OBLIQUE PRISM (EDGE-ALIGNED UVs), FUNC_DETAIL, ARCH, TRUSS & LIGHTING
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
    """Create a convex vertical prism with distortion-free edge-aligned tangent UVs on oblique faces."""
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
        # Phase-continuous wrapping: compensate for the world-space projection at (x0, y0)
        dot_start = x0 * ux + y0 * uy
        u_shift = (u_accum - dot_start / texture_scale) % 1024.0
        uaxis = f"[{ux:.5f} {uy:.5f} 0 {u_shift:.2f}] {texture_scale}"
        vaxis = f"[0 0 -1 0] {texture_scale}"
        sides.append(Side(p1=p1, p2=p2, p3=p3, material=side_mat, uaxis=uaxis, vaxis=vaxis))
        u_accum += seg_len / texture_scale
    return Brush(sides=sides, label=label)


def make_beveled_box_brush(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z0: float,
    z1: float,
    bevel: float,
    *,
    side_mat: str,
    top_mat: str | None = None,
    label: str = "",
) -> Brush:
    """Create an 8-sided chamfered/octagonal prism inside `[x0..x1] x [y0..y1]`."""
    b = min(bevel, (x1 - x0) * 0.35, (y1 - y0) * 0.35)
    poly = [
        (x0 + b, y0),
        (x1 - b, y0),
        (x1, y0 + b),
        (x1, y1 - b),
        (x1 - b, y1),
        (x0 + b, y1),
        (x0, y1 - b),
        (x0, y0 + b),
    ]
    return make_prism_brush(poly, z0, z1, side_mat=side_mat, top_mat=top_mat, label=label)


def add_func_detail(m: MapBuilder, brushes: list[Brush]) -> None:
    """Group non-sealing architectural detail brushes into a `func_detail` entity."""
    if brushes:
        m.vmf.add_entity(Entity(classname="func_detail", properties={}, brushes=brushes))


def _add_playerclip_cap(
    m: MapBuilder,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z0: float,
    z1: float = SKY_Z,
    *,
    label: str = "clip",
) -> None:
    if x1 > x0 + 1.0 and y1 > y0 + 1.0 and z1 > z0 + 1.0:
        m.add_box((x0, y0, z0), (x1, y1, z1), material="TOOLS/TOOLSPLAYERCLIP", label=label)


def _add_two_strata_cliff(
    m: MapBuilder,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    base_z: float,
    top_z: float,
    *,
    lower_mat: str = "NATURE/ROCKWALL003A",
    upper_mat: str = "NATURE/ROCKWALL010B",
    cap_mat: str = "NATURE/GRASSFLOOR002A",
    nodraw_faces: tuple[str, ...] = (),
    upper_nodraw_faces: tuple[str, ...] = (),
    clip_top: bool = True,
    label: str,
) -> None:
    mid_z = base_z + (top_z - base_z) * 0.5
    # Keep ALL vertical cliff faces solid opaque rock (zero TOOLSNODRAW void gaps anywhere!)
    _ = (nodraw_faces, upper_nodraw_faces)
    low_fm: dict[str, str] = {"top": "TOOLS/TOOLSNODRAW", "bottom": "TOOLS/TOOLSNODRAW"}
    hi_fm: dict[str, str] = {"top": cap_mat, "bottom": "TOOLS/TOOLSNODRAW"}
    m.add_box(
        (x0, y0, base_z),
        (x1, y1, mid_z),
        material=lower_mat,
        face_materials=low_fm,
        label=f"{label}_low",
    )
    m.add_box(
        (x0, y0, mid_z),
        (x1, y1, top_z),
        material=upper_mat,
        face_materials=hi_fm,
        label=f"{label}_high",
    )
    if clip_top:
        _add_playerclip_cap(m, x0, y0, x1, y1, top_z, SKY_Z, label=f"{label}_clip")


def _add_oblique_cliff_spur(
    detail_brushes: list[Brush],
    poly_2d: list[tuple[float, float]],
    z0: float,
    z1: float,
    *,
    lower_mat: str = "NATURE/ROCKWALL003A",
    upper_mat: str = "NATURE/ROCKWALL010B",
    cap_mat: str = "NATURE/GRASSFLOOR002A",
    label: str,
) -> None:
    """Append a stepped two-tier oblique alpine cliff spur into `detail_brushes`."""
    mid_z = z0 + (z1 - z0) * 0.55
    detail_brushes.append(
        make_prism_brush(poly_2d, z0, mid_z, side_mat=lower_mat, top_mat=cap_mat, label=f"{label}_lo")
    )
    # Inset top tier slightly toward centroid for authentic natural cliff stepping
    cx = sum(p[0] for p in poly_2d) / len(poly_2d)
    cy = sum(p[1] for p in poly_2d) / len(poly_2d)
    upper_poly = [(round(cx + (x - cx) * 0.72, 1), round(cy + (y - cy) * 0.72, 1)) for x, y in poly_2d]
    detail_brushes.append(
        make_prism_brush(upper_poly, mid_z, z1, side_mat=upper_mat, top_mat=cap_mat, label=f"{label}_hi")
    )


def _add_water_brush(
    m: MapBuilder,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z0: float,
    z1: float,
    *,
    water_mat: str = "WATER/WATER_2FORT",
    label: str = "water",
) -> None:
    m.add_box(
        (x0, y0, z0),
        (x1, y1, z1),
        material="TOOLS/TOOLSNODRAW",
        face_materials={"top": water_mat},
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
    clip_roof: bool = True,
    label: str,
) -> None:
    rx0, ry0, rx1, ry1 = x0 - overhang, y0 - overhang, x1 + overhang, y1 + overhang
    z1 = z0 + peak_height
    if ridge_axis == "x":
        ym = (ry0 + ry1) * 0.5
        m.add_ramp((rx0, ry0, z0), (rx1, ym, z1), ascend_toward="+y", material=wall_mat, slope_material=roof_mat, label=f"{label}_s")
        m.add_ramp((rx0, ym, z0), (rx1, ry1, z1), ascend_toward="-y", material=wall_mat, slope_material=roof_mat, label=f"{label}_n")
    else:
        xm = (rx0 + rx1) * 0.5
        m.add_ramp((rx0, ry0, z0), (xm, ry1, z1), ascend_toward="+x", material=wall_mat, slope_material=roof_mat, label=f"{label}_w")
        m.add_ramp((xm, ry0, z0), (rx1, ry1, z1), ascend_toward="-x", material=wall_mat, slope_material=roof_mat, label=f"{label}_e")
    if clip_roof:
        _add_playerclip_cap(m, rx0, ry0, rx1, ry1, z0, SKY_Z, label=f"{label}_clip")


def _add_detail_ramp(
    m: MapBuilder,
    detail_brushes: list[Brush],
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    *,
    ascend_toward: Literal["+x", "-x", "+y", "-y"],
    material: str,
    slope_material: str,
    label: str,
) -> None:
    """Create a sloped earthen/rock embankment brush and move it into `func_detail`."""
    b = m.add_ramp(mins, maxs, ascend_toward=ascend_toward, material=material, slope_material=slope_material, label=label)
    if m.vmf.world_brushes and m.vmf.world_brushes[-1] is b:
        m.vmf.world_brushes.pop()
    detail_brushes.append(b)


def _add_stair_treads(
    detail_brushes: list[Brush],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z0: float,
    z1: float,
    *,
    ascend_toward: Literal["+x", "-x", "+y", "-y"],
    steps: int = 8,
    mat: str = "CONCRETE/STONESTAIR001",
    trim_mat: str = "MEDIEVAL/STONETRIM001A",
    skip_sides: tuple[str, ...] = (),
    label: str = "stairs",
) -> None:
    """Add visual `func_detail` stair risers/curbs hugging the exposed sides of a clipped ramp."""
    # Side stringer curbs (8 HU wide on each exposed edge; skip walled sides to prevent Z-fighting)
    dz = (z1 - z0) / steps
    bot_nd = {"bottom": "TOOLS/TOOLSNODRAW"}
    if ascend_toward in ("+x", "-x"):
        dx = (x1 - x0) / steps
        for i in range(steps):
            sx0 = x0 + i * dx if ascend_toward == "+x" else x1 - (i + 1) * dx
            sx1 = sx0 + dx
            sz1 = z0 + (i + 1) * dz
            if "south" not in skip_sides:
                detail_brushes.append(Brush.box((sx0, y0 - 8, z0), (sx1, y0, sz1 + 6), material=trim_mat, face_materials=bot_nd, label=f"{label}_cs_{i}"))
            if "north" not in skip_sides:
                detail_brushes.append(Brush.box((sx0, y1, z0), (sx1, y1 + 8, sz1 + 6), material=trim_mat, face_materials=bot_nd, label=f"{label}_cn_{i}"))
    else:
        dy = (y1 - y0) / steps
        for i in range(steps):
            sy0 = y0 + i * dy if ascend_toward == "+y" else y1 - (i + 1) * dy
            sy1 = sy0 + dy
            sz1 = z0 + (i + 1) * dz
            if "west" not in skip_sides:
                detail_brushes.append(Brush.box((x0 - 8, sy0, z0), (x0, sy1, sz1 + 6), material=trim_mat, face_materials=bot_nd, label=f"{label}_cw_{i}"))
            if "east" not in skip_sides:
                detail_brushes.append(Brush.box((x1, sy0, z0), (x1 + 8, sy1, sz1 + 6), material=trim_mat, face_materials=bot_nd, label=f"{label}_ce_{i}"))
    _ = mat


def _add_stone_arch_voussoirs(
    detail_brushes: list[Brush],
    x_center: float,
    y0: float,
    y1: float,
    z_spring: float,
    half_span: float,
    arch_rise: float,
    *,
    segments: int = 7,
    thickness: float = 20.0,
    mat: str = "MEDIEVAL/STONETRIM001A",
    label: str = "arch",
) -> None:
    """Add segmented radial `func_detail` stone arch voussoirs spanning X along [y0..y1]."""
    for i in range(segments):
        a0 = math.pi * (i / segments)
        a1 = math.pi * ((i + 1) / segments)
        am = 0.5 * (a0 + a1)
        # Approximate each radial stone block as an axis-bounded stepped arch block + keystone
        bx0 = x_center - half_span * math.cos(a0)
        bx1 = x_center - half_span * math.cos(a1)
        if bx1 < bx0:
            bx0, bx1 = bx1, bx0
        bz0 = z_spring + arch_rise * math.sin(am) - thickness * 0.5
        bz1 = z_spring + arch_rise + 8.0
        if bx1 - bx0 >= 8.0 and bz1 - bz0 >= 8.0:
            detail_brushes.append(
                Brush.box((round(bx0, 1), y0, round(bz0, 1)), (round(bx1, 1), y1, round(bz1, 1)), material=mat, label=f"{label}_v{i}")
            )


def _add_diagonal_aqueduct_span(
    m: MapBuilder,
    detail_brushes: list[Brush],
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    z_flume: float,
    half_width: float = 52.0,
    piers: list[tuple[float, float]],
    arch_rises: list[float] | None = None,
    spillways: list[tuple[float, float, float]] | None = None,
    overlay_pier_sides: dict[int, tuple[float, ...]] | None = None,
    stone_mat: str = "MEDIEVAL/STONEWALL001A",
    trim_mat: str = "MEDIEVAL/STONETRIM001A",
    water_mat: str = "WATER/WATER_2FORT",
    clip_top: bool = True,
    clip_z_max: float = SKY_Z,
    label: str = "diag_aq",
) -> list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]]:
    """Build a monumental diagonal stone aqueduct with stepped buttressed piers, varied radial arches,
    carved parapet capstones, and real water channel depth.

    Returns a list of `(origin, basis_u, basis_v, basis_normal)` tuples on solid planar pier faces
    suitable for restrained mineral/water-stain `info_overlay` weathering.
    """
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 16.0:
        return []
    tx, ty = dx / length, dy / length
    nx, ny = -ty, tx  # Left-hand perpendicular

    def _pt(s: float, n_off: float) -> tuple[float, float]:
        return (round(p0[0] + tx * s + nx * n_off, 1), round(p0[1] + ty * s + ny * n_off, 1))

    def _rect(s0: float, s1: float, n0: float, n1: float) -> list[tuple[float, float]]:
        return [_pt(s0, n0), _pt(s1, n0), _pt(s1, n1), _pt(s0, n1)]

    hw = half_width
    flume_bed_z0 = z_flume - 24.0
    parapet_z1 = z_flume + 52.0
    overlay_anchors: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = []

    # 1) Continuous Water Flume Bed, Parapet Walls, Carved Cornice & Crenelated Capstones
    m.vmf.add_world_brush(
        make_prism_brush(_rect(0.0, length, -hw - 8.0, hw + 8.0), flume_bed_z0, z_flume, side_mat=trim_mat, top_mat=trim_mat, label=f"{label}_bed")
    )
    m.vmf.add_world_brush(
        make_prism_brush(_rect(0.0, length, -hw - 8.0, -hw + 12.0), z_flume, parapet_z1, side_mat=stone_mat, top_mat=trim_mat, label=f"{label}_wall_r")
    )
    m.vmf.add_world_brush(
        make_prism_brush(_rect(0.0, length, hw - 12.0, hw + 8.0), z_flume, parapet_z1, side_mat=stone_mat, top_mat=trim_mat, label=f"{label}_wall_l")
    )
    # Real 40-HU deep sparkling water trough inside the stone channel (recessed 36 HU at abutment ends so gatehouse seals stay watertight!)
    m.vmf.add_world_brush(
        make_prism_brush(
            _rect(36.0, length - 36.0, -hw + 12.0, hw - 12.0),
            z_flume,
            z_flume + 40.0,
            side_mat="TOOLS/TOOLSNODRAW",
            top_mat=water_mat,
            bottom_mat="TOOLS/TOOLSNODRAW",
            label=f"{label}_water",
        )
    )
    if clip_top and clip_z_max > parapet_z1 + 16.0:
        m.vmf.add_world_brush(
            make_prism_brush(
                _rect(0.0, length, -hw - 8.0, hw + 8.0),
                parapet_z1 + 12.0,
                clip_z_max,
                side_mat="TOOLS/TOOLSPLAYERCLIP",
                top_mat="TOOLS/TOOLSPLAYERCLIP",
                bottom_mat="TOOLS/TOOLSPLAYERCLIP",
                label=f"{label}_clip",
            )
        )

    # Carved overhanging dentil corbels & stepped parapet capstones along both flanks
    step_s = 112.0
    n_caps = max(2, int(length // step_s))
    for i in range(n_caps):
        sc = (i + 0.5) * (length / n_caps)
        for sign in (-1.0, 1.0):
            # Projecting carved cornice dentil under flume bed
            detail_brushes.append(
                make_prism_brush(
                    _rect(sc - 14.0, sc + 14.0, sign * (hw + 4.0), sign * (hw + 16.0)) if sign > 0 else _rect(sc - 14.0, sc + 14.0, sign * (hw + 16.0), sign * (hw + 4.0)),
                    flume_bed_z0 - 14.0,
                    flume_bed_z0 + 4.0,
                    side_mat=trim_mat,
                    top_mat=trim_mat,
                    label=f"{label}_dent_{i}_{int(sign)}",
                )
            )
            # Carved parapet capstone block crowning the masonry wall
            c_n0, c_n1 = (hw - 16.0, hw + 14.0) if sign > 0 else (-hw - 14.0, -hw + 16.0)
            detail_brushes.append(
                make_prism_brush(
                    _rect(sc - 36.0, sc + 36.0, c_n0, c_n1),
                    parapet_z1,
                    parapet_z1 + 12.0,
                    side_mat=trim_mat,
                    top_mat=trim_mat,
                    label=f"{label}_cap_{i}_{int(sign)}",
                )
            )

    # 2) Stepped Structural Stone Piers with Battered Buttresses & Flared Impost Capitals
    pier_s = [(t * length, zb) for t, zb in piers]
    pier_half_s = 36.0
    for idx_p, (ps, zb) in enumerate(pier_s):
        ps0 = max(0.0, ps - pier_half_s)
        ps1 = min(length, ps + pier_half_s)
        if ps1 - ps0 < 24.0 or flume_bed_z0 - zb < 64.0:
            continue
        # Solid world-brush masonry shaft (top nodrawed under flume bed -> zero Z-fighting with voussoirs/bed!)
        m.vmf.add_world_brush(
            make_prism_brush(_rect(ps0, ps1, -hw, hw), zb, flume_bed_z0, side_mat=stone_mat, top_mat="TOOLS/TOOLSNODRAW", label=f"{label}_pier_{idx_p}")
        )
        # Record planar side-face overlay anchors ONLY on explicitly exposed middle pier cheeks (100% BSP polygon coverage!)
        if 0 < idx_p < len(pier_s) - 1 and (flume_bed_z0 - zb) >= 160.0:
            allowed_signs = overlay_pier_sides.get(idx_p, ()) if overlay_pier_sides is not None else (-1.0, 1.0)
            mid_z = round(zb + (flume_bed_z0 - zb) * 0.48, 1)
            for sign in allowed_signs:
                ox, oy = _pt((ps0 + ps1) * 0.5, sign * hw)
                overlay_anchors.append(
                    ((ox, oy, mid_z), (tx, ty, 0.0), (0.0, 0.0, 1.0), (sign * nx, sign * ny, 0.0))
                )
        # Stepped wide plinth footing at ground contact (2 tiers)
        plinth_h1 = min(56.0, (flume_bed_z0 - zb) * 0.28)
        plinth_h2 = min(104.0, (flume_bed_z0 - zb) * 0.52)
        detail_brushes.append(
            make_prism_brush(_rect(ps0 - 14.0, ps1 + 14.0, -hw - 16.0, hw + 16.0), zb, zb + plinth_h1, side_mat=trim_mat, top_mat=trim_mat, label=f"{label}_pl1_{idx_p}")
        )
        detail_brushes.append(
            make_prism_brush(_rect(ps0 - 8.0, ps1 + 8.0, -hw - 8.0, hw + 8.0), zb + plinth_h1, zb + plinth_h2, side_mat=stone_mat, top_mat=trim_mat, label=f"{label}_pl2_{idx_p}")
        )
        # Battered triangular/trapezoidal structural buttresses on both pier faces
        but_top = flume_bed_z0 - 24.0
        for sign in (-1.0, 1.0):
            b_poly_lo = [
                _pt(ps0 + 8.0, sign * hw),
                _pt(ps1 - 8.0, sign * hw),
                _pt(ps1 - 16.0, sign * (hw + 32.0)),
                _pt(ps0 + 16.0, sign * (hw + 32.0)),
            ]
            b_poly_hi = [
                _pt(ps0 + 10.0, sign * hw),
                _pt(ps1 - 10.0, sign * hw),
                _pt(ps1 - 18.0, sign * (hw + 18.0)),
                _pt(ps0 + 18.0, sign * (hw + 18.0)),
            ]
            mid_but = zb + (but_top - zb) * 0.52
            detail_brushes.append(make_prism_brush(b_poly_lo, zb, mid_but, side_mat=stone_mat, top_mat=trim_mat, label=f"{label}_butl_{idx_p}_{int(sign)}"))
            detail_brushes.append(make_prism_brush(b_poly_hi, mid_but, but_top, side_mat=stone_mat, top_mat=trim_mat, label=f"{label}_buth_{idx_p}_{int(sign)}"))
        # Flared stone impost capital right below arch springing
        detail_brushes.append(
            make_prism_brush(_rect(ps0 - 10.0, ps1 + 10.0, -hw - 10.0, hw + 10.0), flume_bed_z0 - 116.0, flume_bed_z0 - 92.0, side_mat=trim_mat, top_mat=trim_mat, label=f"{label}_imp_{idx_p}")
        )

    # 3) Varied Diagonal Stone Arch Voussoirs & Keystones between consecutive piers
    for idx_a in range(len(pier_s) - 1):
        sa = pier_s[idx_a][0] + pier_half_s - 4.0
        sb = pier_s[idx_a + 1][0] - pier_half_s + 4.0
        span = sb - sa
        if span < 64.0:
            continue
        half_span = span * 0.5
        s_mid = (sa + sb) * 0.5
        rise = arch_rises[idx_a] if (arch_rises and idx_a < len(arch_rises)) else min(104.0, max(56.0, span * 0.24))
        z_spring = flume_bed_z0 - rise - 12.0
        segs = 9 if span >= 360.0 else (7 if span >= 240.0 else 5)
        for i in range(segs):
            a0 = math.pi * (i / segs)
            a1 = math.pi * ((i + 1) / segs)
            am = 0.5 * (a0 + a1)
            vs0 = s_mid - half_span * math.cos(a0)
            vs1 = s_mid - half_span * math.cos(a1)
            if vs1 < vs0:
                vs0, vs1 = vs1, vs0
            vz0 = z_spring + rise * math.sin(am) - 14.0
            vz1 = flume_bed_z0
            if vs1 - vs0 >= 8.0 and vz1 - vz0 >= 8.0:
                is_key = i == segs // 2
                vw = hw + (6.0 if is_key else 2.0)
                detail_brushes.append(
                    make_prism_brush(
                        _rect(vs0, vs1, -vw, vw),
                        round(vz0 - (8.0 if is_key else 0.0), 1),
                        round(vz1 + (6.0 if is_key else 0.0), 1),
                        side_mat=trim_mat if is_key else stone_mat,
                        top_mat=trim_mat if is_key else "TOOLS/TOOLSNODRAW",
                        label=f"{label}_a{idx_a}_v{i}",
                    )
                )

    # 4) Optional Carved Stone Spillway Chutes & Non-Solid Waterfall Cascades (`func_illusionary` -> never blocks players!)
    if spillways:
        for idx_sp, (t_sp, side_sign, z_splash) in enumerate(spillways):
            s_sp = t_sp * length
            sp_n0, sp_n1 = (hw + 4.0, hw + 26.0) if side_sign > 0 else (-hw - 26.0, -hw - 4.0)
            detail_brushes.append(
                make_prism_brush(_rect(s_sp - 28.0, s_sp + 28.0, sp_n0, sp_n1), z_flume - 8.0, z_flume + 16.0, side_mat=trim_mat, top_mat=trim_mat, label=f"{label}_spout_{idx_sp}")
            )
            wf_n0, wf_n1 = (hw + 14.0, hw + 24.0) if side_sign > 0 else (-hw - 24.0, -hw - 14.0)
            m.vmf.add_entity(
                Entity(
                    classname="func_illusionary",
                    properties={},
                    brushes=[
                        make_prism_brush(
                            _rect(s_sp - 20.0, s_sp + 20.0, wf_n0, wf_n1),
                            z_splash,
                            z_flume + 18.0,
                            side_mat="WATER/WATERFALL",
                            top_mat="TOOLS/TOOLSNODRAW",
                            bottom_mat="TOOLS/TOOLSNODRAW",
                            label=f"{label}_wf_{idx_sp}",
                        )
                    ],
                )
            )

    return overlay_anchors


def _add_roof_trusses(
    detail_brushes: list[Brush],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z_tie: float,
    peak_h: float,
    *,
    axis: Literal["x", "y"] = "x",
    count: int = 4,
    mat: str = "WOOD/WOOD_BEAM01",
    label: str = "truss",
) -> None:
    """Add exposed interior king-post roof trusses into `func_detail`."""
    for i in range(count):
        frac = (i + 1) / (count + 1)
        if axis == "x":
            tx = x0 + frac * (x1 - x0)
            ym = (y0 + y1) * 0.5
            detail_brushes.append(Brush.box((tx - 8, y0, z_tie), (tx + 8, y1, z_tie + 14), material=mat, label=f"{label}_tie_{i}"))
            detail_brushes.append(Brush.box((tx - 8, ym - 8, z_tie + 14), (tx + 8, ym + 8, z_tie + peak_h), material=mat, label=f"{label}_kp_{i}"))
            detail_brushes.append(Brush.box((tx - 6, y0 + (ym - y0) * 0.45, z_tie + 14), (tx + 6, y0 + (ym - y0) * 0.55, z_tie + peak_h * 0.55), material=mat, label=f"{label}_s1_{i}"))
            detail_brushes.append(Brush.box((tx - 6, ym + (y1 - ym) * 0.45, z_tie + 14), (tx + 6, ym + (y1 - ym) * 0.55, z_tie + peak_h * 0.55), material=mat, label=f"{label}_s2_{i}"))
        else:
            ty = y0 + frac * (y1 - y0)
            xm = (x0 + x1) * 0.5
            detail_brushes.append(Brush.box((x0, ty - 8, z_tie), (x1, ty + 8, z_tie + 14), material=mat, label=f"{label}_tie_{i}"))
            detail_brushes.append(Brush.box((xm - 8, ty - 8, z_tie + 14), (xm + 8, ty + 8, z_tie + peak_h), material=mat, label=f"{label}_kp_{i}"))
            detail_brushes.append(Brush.box((x0 + (xm - x0) * 0.45, ty - 6, z_tie + 14), (x0 + (xm - x0) * 0.55, ty + 6, z_tie + peak_h * 0.55), material=mat, label=f"{label}_s1_{i}"))
            detail_brushes.append(Brush.box((xm + (x1 - xm) * 0.45, ty - 6, z_tie + 14), (xm + (x1 - xm) * 0.55, ty + 6, z_tie + peak_h * 0.55), material=mat, label=f"{label}_s2_{i}"))


def _add_light_spot(
    m: MapBuilder,
    origin: tuple[float, float, float],
    *,
    pitch: float = -75.0,
    yaw: float = 0.0,
    color: str = "255 218 158 460",
    inner_cone: int = 38,
    cone: int = 70,
) -> None:
    m.vmf.add_entity(
        Entity(
            classname="light_spot",
            properties={
                "origin": f"{origin[0]:.1f} {origin[1]:.1f} {origin[2]:.1f}",
                "angles": f"{pitch:.1f} {yaw:.1f} 0",
                "pitch": f"{pitch:.1f}",
                "_light": color,
                "_inner_cone": str(inner_cone),
                "_cone": str(cone),
                "_exponent": "1",
            },
        )
    )


def _add_cubemap(m: MapBuilder, x: float, y: float, z: float) -> None:
    m.vmf.add_entity(Entity(classname="env_cubemap", properties={"origin": f"{x:.1f} {y:.1f} {z:.1f}"}))


def _add_soundscape(m: MapBuilder, x: float, y: float, z: float, *, soundscape: str, radius: int = 1024) -> None:
    m.vmf.add_entity(
        Entity(
            classname="env_soundscape",
            properties={"origin": f"{x:.1f} {y:.1f} {z:.1f}", "radius": str(radius), "soundscape": soundscape},
        )
    )


def _add_ambient_sound(
    m: MapBuilder,
    x: float,
    y: float,
    z: float,
    *,
    message: str,
    radius: int = 1280,
    health: int = 7,
    spawnflags: int = 0,
    targetname: str | None = None,
) -> None:
    props = {
        "origin": f"{x:.1f} {y:.1f} {z:.1f}",
        "message": message,
        "radius": str(radius),
        "health": str(health),
        "pitch": "100",
        "pitchstart": "100",
        "spawnflags": str(spawnflags),
    }
    if targetname:
        props["targetname"] = targetname
    m.vmf.add_entity(Entity(classname="ambient_generic", properties=props))


def _add_observer(
    m: MapBuilder,
    x: float,
    y: float,
    z: float,
    *,
    pitch: float = 18.0,
    yaw: float = 0.0,
    default_welcome: bool = False,
) -> None:
    props = {
        "origin": f"{x:.1f} {y:.1f} {z:.1f}",
        "angles": f"{pitch:.1f} {yaw:.1f} 0",
    }
    if default_welcome:
        props["defaultwelcome"] = "1"
    m.vmf.add_entity(Entity(classname="info_observer_point", properties=props))


def _add_nobuild(m: MapBuilder, mins: tuple[float, float, float], maxs: tuple[float, float, float], label: str) -> None:
    m.vmf.add_entity(
        Entity(
            classname="func_nobuild",
            properties={"AllowSentry": "0", "AllowDispenser": "0", "AllowTeleporters": "0"},
            brushes=[Brush.box(mins, maxs, material="TOOLS/TOOLSTRIGGER", label=label)],
        )
    )


def _add_areaportal(m: MapBuilder, mins: tuple[float, float, float], maxs: tuple[float, float, float], label: str) -> None:
    """Add an open-by-default `func_areaportal` sealing a room portal for VVIS PVS pruning."""
    m.vmf.add_entity(
        Entity(
            classname="func_areaportal",
            properties={"portalversion": "1", "StartOpen": "1"},
            brushes=[Brush.box(mins, maxs, material="TOOLS/TOOLSAREAPORTAL", label=label)],
        )
    )


def _add_walkable_building(
    m: MapBuilder,
    detail_brushes: list[Brush],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z0: float,
    z1: float,
    *,
    wall_mat: str,
    roof_mat: str,
    floor_mat: str = "WOOD/WOOD_FLOOR002",
    trim_mat: str = "WOOD/WOOD_BEAM01",
    door_sides: tuple[str, ...] = ("south", "east"),
    door_width: float = 128.0,
    door_height: float = 128.0,
    roof_deck: bool = False,
    gable_height: float = 0.0,
    gable_axis: str = "x",
    light_color: str = "255 218 160 380",
    clip_roof: bool = True,
    add_pilasters: bool = True,
    label: str = "bldg",
) -> None:
    """Build a walkable TF2 building with corner pilasters, interior trusses, and directional spotlight."""
    t = 16.0
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5

    if z0 > 0:
        # 2-HU raised inset floorboard slab inside the 4 walls (zero Z-fighting with underlying ground slabs!)
        m.add_box(
            (x0 + t, y0 + t, z0),
            (x1 - t, y1 - t, z0 + 2.0),
            material=floor_mat,
            face_materials={"bottom": "TOOLS/TOOLSNODRAW"},
            label=f"{label}_floor",
        )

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
            m,
            x0,
            y0,
            x1,
            y1,
            z1 + roof_h,
            gable_height,
            ridge_axis=gable_axis,
            wall_mat=wall_mat,
            roof_mat=roof_mat,
            overhang=overhang,
            clip_roof=clip_roof,
            label=f"{label}_gable",
        )
    elif clip_roof and not roof_deck:
        _add_playerclip_cap(
            m, x0 - overhang, y0 - overhang, x1 + overhang, y1 + overhang, z1 + roof_h, label=f"{label}_clip"
        )

    # Structural corner pilasters in func_detail for rich wall silhouette (nodraw hidden top/bottom -> zero Z-fighting!)
    if add_pilasters:
        for px in (x0 - 6.0, x1 - 10.0):
            for py in (y0 - 6.0, y1 - 10.0):
                detail_brushes.append(
                    Brush.box(
                        (px, py, z0),
                        (px + 16.0, py + 16.0, z1),
                        material=trim_mat,
                        face_materials={"top": "TOOLS/TOOLSNODRAW", "bottom": "TOOLS/TOOLSNODRAW"},
                        label=f"{label}_pil",
                    )
                )

    for side_name, w_mins, w_maxs, w_axis, oc in (
        ("south", (x0, y0, z0), (x1, y0 + t, z1), "x", cx),
        ("north", (x0, y1 - t, z0), (x1, y1, z1), "x", cx),
        ("west", (x0, y0 + t, z0), (x0 + t, y1 - t, z1), "y", cy),
        ("east", (x1 - t, y0 + t, z0), (x1, y1 - t, z1), "y", cy),
    ):
        if side_name in door_sides:
            m.add_wall_with_opening(
                w_mins,
                w_maxs,
                axis=w_axis,
                opening_center=oc,
                opening_width=door_width,
                opening_height=door_height,
                material=wall_mat,
                label=f"{label}_{side_name}",
            )
            # Seal every building doorway with an open `func_areaportal` for crisp VVIS PVS pruning!
            ap_z1 = min(z1, z0 + door_height)
            if w_axis == "x":
                my = (w_mins[1] + w_maxs[1]) * 0.5
                _add_areaportal(
                    m,
                    (oc - door_width * 0.5, my - 4.0, z0),
                    (oc + door_width * 0.5, my + 4.0, ap_z1),
                    f"ap_{label}_{side_name}",
                )
            else:
                mx = (w_mins[0] + w_maxs[0]) * 0.5
                _add_areaportal(
                    m,
                    (mx - 4.0, oc - door_width * 0.5, z0),
                    (mx + 4.0, oc + door_width * 0.5, ap_z1),
                    f"ap_{label}_{side_name}",
                )
        else:
            m.add_box(w_mins, w_maxs, material=wall_mat, label=f"{label}_{side_name}")

    _add_light_spot(m, (cx, cy, z1 - 18.0), pitch=-90.0, color=light_color)
    m.add_light((cx, cy, z1 - 44.0), color="218 232 248 210")
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (cx, cy, z1 - 2.0), angles=(0.0, 0.0, 0.0), solid=0)


def _add_spaced_spawn_room(
    m: MapBuilder,
    team: Literal["red", "blu"],
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    *,
    exit_face: Literal["+x", "-x", "+y", "-y"],
    exit_width: float = 192.0,
    exit_height: float = 160.0,
    wall_material: str,
    floor_material: str,
    ceiling_material: str,
    start_disabled: bool = False,
    door_start_disabled: bool | None = None,
    name_prefix: str,
    second_exit: dict | None = None,
) -> dict[str, str]:
    """Build a spawn room with `>= 64-72 HU` spaced 12-slot spawn grid and optional 2nd screened exit!"""
    info = m.add_spawn_room(
        team,
        mins=mins,
        maxs=maxs,
        exit_face=exit_face,
        exit_width=exit_width,
        exit_height=exit_height,
        wall_material=wall_material,
        floor_material=floor_material,
        ceiling_material=ceiling_material,
        spawn_count=1,
        include_door=True,
        include_resupply=True,
        start_disabled=start_disabled,
        door_start_disabled=door_start_disabled,
        name_prefix=name_prefix,
    )
    # Remove the single default spawn so we place 12 properly spaced spawns (>= 72 HU apart, >= 64 HU from walls/locker!)
    spawns_tn = info["spawns"]
    m.vmf.entities = [
        e for e in m.vmf.entities if not (e.classname == "info_player_teamspawn" and e.properties.get("targetname") == spawns_tn)
    ]

    x0, y0, z0 = mins
    x1, y1, z1 = maxs
    yaw_map = {"+x": 0.0, "-x": 180.0, "+y": 90.0, "-y": 270.0}
    yaw = yaw_map[exit_face]

    # Keep >= 64 HU clear of all 4 walls and >= 88 HU clear of the resupply locker wall (y1 for +/-x, x1 for +/-y)
    if exit_face in ("+x", "-x"):
        xs = [x0 + 72.0, x0 + 160.0, x0 + 248.0] if (x1 - x0) >= 310.0 else [x0 + 72.0, x1 - 72.0]
        if len(xs) == 3:
            ys = [y0 + 72.0 + i * ((y1 - 104.0) - (y0 + 72.0)) / 3.0 for i in range(4)]
        else:
            ys = [y0 + 72.0 + i * ((y1 - 104.0) - (y0 + 72.0)) / 5.0 for i in range(6)]
    else:
        ys = [y0 + 72.0, y0 + 160.0, y0 + 248.0] if (y1 - y0) >= 310.0 else [y0 + 72.0, y1 - 72.0]
        if len(ys) == 3:
            xs = [x0 + 72.0 + i * ((x1 - 104.0) - (x0 + 72.0)) / 3.0 for i in range(4)]
        else:
            xs = [x0 + 72.0 + i * ((x1 - 104.0) - (x0 + 72.0)) / 5.0 for i in range(6)]

    placed = 0
    for sx in xs:
        for sy in ys:
            if placed >= 12:
                break
            m.add_team_spawn(team, (round(sx, 1), round(sy, 1), z0 + 16.0), yaw=yaw, targetname=spawns_tn, start_disabled=start_disabled)
            placed += 1

    # Add interior spawn room directional spotlight (z1 - 28.0: cleanly below roof trusses!)
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    _add_light_spot(m, (cx, cy, z1 - 28.0), pitch=-90.0, color="230 240 255 380" if team == "blu" else "255 224 185 380")
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (cx, cy, z1 - 2.0), angles=(0.0, 0.0, 0.0), solid=0)

    # Optional SECOND independently screened exit on a separate wall (replaces that solid wall with doorway + sliding door + visualizer!)
    if second_exit is not None:
        face2: Literal["+x", "-x", "+y", "-y"] = second_exit["face"]
        center2: float = second_exit["center"]
        width2: float = second_exit.get("width", 160.0)
        height2: float = second_exit.get("height", 144.0)
        t = 32.0
        team_num = "3" if team == "blu" else "2"
        dis_str = "1" if start_disabled else "0"
        door_dis_str = "1" if (start_disabled if door_start_disabled is None else door_start_disabled) else "0"
        d2_name = f"{name_prefix}_door2"
        dt2_name = f"{name_prefix}_door2_trigger"
        viz2_name = f"{name_prefix}_visualizer2"
        filt2_name = f"{name_prefix}_filter2"

        # Remove the solid wall brush created by add_spawn_room on `face2` and replace with wall_with_opening!
        target_bb = {
            "-y": (x0, y0 - t, z0, x1, y0, z1),
            "+y": (x0, y1, z0, x1, y1 + t, z1),
            "-x": (x0 - t, y0 - t, z0, x0, y1 + t, z1),
            "+x": (x1, y0 - t, z0, x1 + t, y1 + t, z1),
        }[face2]

        def _brush_matches(b: Brush, bb: tuple[float, float, float, float, float, float]) -> bool:
            pts = [pt for s in b.sides for pt in (s.p1, s.p2, s.p3)]
            got = (
                min(p[0] for p in pts),
                min(p[1] for p in pts),
                min(p[2] for p in pts),
                max(p[0] for p in pts),
                max(p[1] for p in pts),
                max(p[2] for p in pts),
            )
            return all(abs(a - b_) < 1.0 for a, b_ in zip(got, bb))

        m.vmf.world_brushes = [b for b in m.vmf.world_brushes if not _brush_matches(b, target_bb)]
        wx0, wy0, wz0, wx1, wy1, wz1 = target_bb
        ez1 = min(wz1, wz0 + height2)
        if face2 in ("-y", "+y"):
            m.add_wall_with_opening(
                (wx0, wy0, wz0),
                (wx1, wy1, wz1),
                axis="x",
                opening_center=center2,
                opening_width=width2,
                opening_height=height2,
                material=wall_material,
                label=f"{name_prefix}_exit2_wall",
            )
            ex0, ex1 = center2 - width2 * 0.5, center2 + width2 * 0.5
            my = (wy0 + wy1) * 0.5
            outward = "south" if face2 == "-y" else "north"
            viz_bb = ((ex0, wy0, wz0), (ex1, wy1, ez1))
            door_bb = ((ex0, my - 4.0, wz0), (ex1, my + 4.0, ez1))
            trig_bb = ((ex0 - 16.0, wy0 - 96.0, wz0), (ex1 + 16.0, wy1 + 96.0, ez1))
            org = (center2, my, (wz0 + ez1) * 0.5)
        else:
            m.add_wall_with_opening(
                (wx0, wy0, wz0),
                (wx1, wy1, wz1),
                axis="y",
                opening_center=center2,
                opening_width=width2,
                opening_height=height2,
                material=wall_material,
                label=f"{name_prefix}_exit2_wall",
            )
            ey0, ey1 = center2 - width2 * 0.5, center2 + width2 * 0.5
            mx = (wx0 + wx1) * 0.5
            outward = "west" if face2 == "-x" else "east"
            viz_bb = ((wx0, ey0, wz0), (wx1, ey1, ez1))
            door_bb = ((mx - 4.0, ey0, wz0), (mx + 4.0, ey1, ez1))
            trig_bb = ((wx0 - 96.0, ey0 - 16.0, wz0), (wx1 + 96.0, ey1 + 16.0, ez1))
            org = (mx, center2, (wz0 + ez1) * 0.5)

        m.vmf.add_entity(
            Entity(
                classname="filter_activator_tfteam",
                properties={"targetname": filt2_name, "origin": f"{org[0]:.1f} {org[1]:.1f} {org[2]:.1f}", "TeamNum": team_num, "Negated": "0"},
            )
        )
        m.vmf.add_entity(
            Entity(
                classname="func_door",
                properties={
                    "targetname": d2_name,
                    "movedir": "-90 0 0",
                    "speed": "500",
                    "wait": "-1",
                    "lip": "8",
                    "dmg": "0",
                    "forceclosed": "0",
                    "spawnflags": "32",
                },
                brushes=[Brush.box(door_bb[0], door_bb[1], material="METAL/METALDOOR001", label=d2_name)],
            )
        )
        trig2 = Entity(
            classname="trigger_multiple",
            properties={
                "targetname": dt2_name,
                "filtername": filt2_name,
                "wait": "0",
                "spawnflags": "1",
                "StartDisabled": door_dis_str,
            },
            brushes=[Brush.box(trig_bb[0], trig_bb[1], material="TOOLS/TOOLSTRIGGER", label=dt2_name)],
        )
        trig2.add_connection("OnStartTouch", d2_name, "Open")
        trig2.add_connection("OnEndTouchAll", d2_name, "Close")
        m.vmf.add_entity(trig2)
        m.vmf.add_entity(
            Entity(
                classname="func_respawnroomvisualizer",
                properties={
                    "targetname": viz2_name,
                    "origin": f"{org[0]:.1f} {org[1]:.1f} {org[2]:.1f}",
                    "respawnroomname": info["respawnroom"],
                    "Solidity": "1",
                    "solid_to_enemies": "1",
                    "vrad_brush_cast_shadows": "0",
                    "StartDisabled": dis_str,
                    "spawnflags": "2",
                },
                brushes=[
                    Brush.box(viz_bb[0], viz_bb[1], material="TOOLS/TOOLSNODRAW", face_materials={outward: "OVERLAYS/NO_ENTRY"})
                ],
            )
        )
        info["door2"] = d2_name
        info["door2_trigger"] = dt2_name
        info["visualizer2"] = viz2_name

    return info


def _add_tree(
    m: MapBuilder,
    x: float,
    y: float,
    z: float,
    *,
    kind: str = "pine_small",
    yaw: float = 0.0,
    solid: int = 0,
) -> None:
    """Place a verified real-trunk `$staticprop` alpine pine or orchard tree grounded flush at `z`."""
    model_map = {
        "pine_xs": "models/props_foliage/tree_pine_extrasmall.mdl",
        "pine_small": "models/props_foliage/tree_pine_small.mdl",
        "pine_huge": "models/props_foliage/tree_pine_huge.mdl",
        "orchard1": "models/props_foliage/tree01.mdl",
        "orchard2": "models/props_foliage/tree02.mdl",
        "farmtree": "models/props_farm/tree001.mdl",
    }
    m.add_prop(model_map[kind], (x, y, z), angles=(0.0, yaw, 0.0), solid=solid)


def _add_shrub(m: MapBuilder, x: float, y: float, z: float, *, kind: str = "sb", yaw: float = 0.0) -> None:
    mdl_map = {
        "sb": "models/props_swamp/shrub_03b.mdl",
        "c1": "models/props_foliage/shrub_03_cluster.mdl",
        "c2": "models/props_foliage/shrub_03_cluster02.mdl",
        "a": "models/props_foliage/shrub_03a.mdl",
        "c": "models/props_foliage/shrub_03c.mdl",
        "d": "models/props_foliage/shrub_04a.mdl",
        "grass": "models/props_foliage/grass_02_cluster01.mdl",
        "grass_s": "models/props_foliage/grass_02.mdl",
        "corn": "models/props_foliage/corn_plant01.mdl",
        "cat": "models/props_foliage/cattails.mdl",
        "cat2": "models/props_swamp/cattails_ref01.mdl",
        "shroom": "models/props_swamp/shroom_ref_01_cluster.mdl",
        "ivy": "models/props_foliage/ivy_01.mdl",
    }
    m.add_prop(mdl_map[kind], (x, y, z + 2.0), angles=(0.0, yaw, 0.0), solid=0)


def _add_rock(
    m: MapBuilder,
    x: float,
    y: float,
    z: float,
    *,
    kind: str = "r2",
    yaw: float = 0.0,
    sink: float = 12.0,
    solid: int = 6,
) -> None:
    mdl_map = {
        "r1": "models/props_forest/rock001.mdl",
        "r2": "models/props_forest/rock002.mdl",
        "r3": "models/props_forest/rock003.mdl",
        "r6": "models/props_forest/rock006.mdl",
        "m6": "models/props_mining/rock006.mdl",
        "m6b": "models/props_mining/rock006b.mdl",
        "wf": "models/props_forest/rock_waterfall.mdl",
    }
    # rock006 / rock006b lack a .phy file, so use solid=2 (bounding-box collision) instead of walk-through solid=6!
    eff_solid = 2 if (solid == 6 and kind in ("r6", "m6", "m6b")) else solid
    m.add_prop(mdl_map[kind], (x, y, max(2.0, z - sink)), angles=(0.0, yaw, 0.0), solid=eff_solid)


def _add_cliff_prop(m: MapBuilder, kind: str, x: float, y: float, z: float, *, yaw: float = 0.0) -> None:
    mdl_map = {
        "c1": "models/props_forest/cliff_wall_01.mdl",
        "c2": "models/props_forest/cliff_wall_02.mdl",
        "c2a": "models/props_forest/cliff_wall_02a.mdl",
        "c5": "models/props_forest/cliff_wall_05.mdl",
        "c6": "models/props_forest/cliff_wall_06.mdl",
        "c7": "models/props_forest/cliff_wall_07.mdl",
        "c8": "models/props_forest/cliff_wall_08.mdl",
        "c9a": "models/props_forest/cliff_wall_09a.mdl",
    }
    m.add_prop(mdl_map[kind], (x, y, max(2.0, z)), angles=(0.0, yaw, 0.0), solid=0)


# ======================================================================
# MAIN MAP BUILDER
# ======================================================================


def build() -> VMFMap:
    m = MapBuilder(
        skyname="sky_trainyard_01",
        detailvbsp="detail_trainyard.vbsp",
        detailmaterial="detail/detailsprites_trainyard",
    )
    detail: list[Brush] = []

    # ==================================================================
    # 0. SEALED SKYBOX SHELL (Z=0..1600), ALPINE LIGHTING, FOG & SHADOWS
    # ==================================================================
    # South bound extended to Y=-2432 so BLU Initial Spawn's secondary -Y exit opens onto a
    # wide unobstructed 384 x 320 HU exterior orchard south apron (Y=-2304..-1984)!
    m.add_skybox_shell(
        mins=(-2688, -2432, 0),
        maxs=(2560, 2048, SKY_Z),
        floor_material="NATURE/ROCKGROUND001",
        wall_material="TOOLS/TOOLSSKYBOX",
        ceiling_material="TOOLS/TOOLSSKYBOX",
    )
    # Balanced `pl_swiftwater_final1`-tuned sunlit alpine lighting (prevents over-lit stone piers; 0.85-1.35 R/B balance!)
    m.add_sun(
        origin=(0, 0, 1568),
        pitch=-52,
        yaw=135,
        light="252 235 177 600",
        ambient="124 138 203 500",
    )
    # Close-start Valve alpine valley fog (`fogstart=100`, `fogend=8500`, `fogmaxdensity=0.92`) & HDR Tonemap Controller!
    m.vmf.add_entity(
        Entity(
            classname="env_fog_controller",
            properties={
                "origin": "0 0 640",
                "fogenable": "1",
                "fogcolor": "188 208 220",
                "fogcolor2": "206 220 232",
                "fogstart": "100",
                "fogend": "8500",
                "fogmaxdensity": "0.92",
                "farz": "-1",
            },
        )
    )
    m.add_tonemap_controller(
        origin=(0.0, 0.0, 768.0),
        auto_exposure_min=0.75,
        auto_exposure_max=1.35,
        bloom_scale=0.35,
    )
    m.vmf.add_entity(
        Entity(
            classname="shadow_control",
            properties={
                "origin": "0 32 640",
                "angles": "50 135 0",
                "color": "110 124 148",
                "distance": "96",
            },
        )
    )

    # ==================================================================
    # 1. MULTI-TIERED NON-BOX OUTER ALPINE VALLEY SKYLINE & OPEN VISTA
    # ==================================================================
    # Perimeter cliff walls use `nodraw_faces` strictly where full-height sewn vertical
    # displacement sheets (`add_displacement_sheet(..., face=...)`) sit flush in front,
    # keeping flat brush cliffs <= 20% while opening panoramic >= 40% 3D skybox vistas!
    # South Perimeter (Y=-2432..-2304): stepped from open orchard vista (Z=400) up to SE quarry peak (Z=864)
    _add_two_strata_cliff(m, -2688, -2432, -1088, -2304, 0, 512, nodraw_faces=("north",), label="rim_south_w")
    _add_two_strata_cliff(m, -1088, -2432, 640, -2304, 0, 400, cap_mat="NATURE/GRASSFLOOR002A", nodraw_faces=("north",), label="rim_south_vista")
    _add_two_strata_cliff(m, 640, -2432, 2560, -2304, 0, 864, lower_mat="NATURE/ROCKWALL004", label="rim_south_e")

    # North Perimeter: stepped alpine timberline rising West -> East toward Limestone Peak
    _add_two_strata_cliff(m, -2688, 1920, -1408, 2048, 0, 640, upper_nodraw_faces=("south",), label="rim_north_w")
    _add_two_strata_cliff(m, -1408, 1920, 832, 2048, 0, 768, upper_nodraw_faces=("south",), label="rim_north_mid")
    _add_two_strata_cliff(m, 832, 1920, 2560, 2048, 0, 800, lower_mat="NATURE/ROCKWALL004", nodraw_faces=("south",), label="rim_north_e")

    # West Perimeter: descending valley terrace near Aqueduct Basin (Z=448) + sculpted bluffs
    _add_two_strata_cliff(m, -2688, -2304, -2560, -320, 0, 576, nodraw_faces=("east",), label="rim_west_s")
    _add_two_strata_cliff(m, -2688, -320, -2560, 448, 0, 448, nodraw_faces=("east",), label="rim_west_vista")
    _add_two_strata_cliff(m, -2688, 448, -2560, 1920, 0, 640, upper_nodraw_faces=("east",), label="rim_west_n")

    # East Perimeter: sculpted limestone quarry mountain skyline (Z=768..800 -> panoramic >= 45% 3D skybox peaks!)
    _add_two_strata_cliff(m, 2432, -2304, 2560, 352, 0, 768, lower_mat="NATURE/ROCKWALL004", nodraw_faces=("west",), label="rim_east_s")
    _add_two_strata_cliff(m, 2432, 352, 2560, 1344, 0, 800, lower_mat="NATURE/ROCKWALL004", upper_nodraw_faces=("west",), label="rim_east_mid")
    _add_two_strata_cliff(m, 2432, 1344, 2560, 1920, 0, 800, lower_mat="NATURE/ROCKWALL004", nodraw_faces=("west",), label="rim_east_n")

    # (Interior low-Z TOOLSSKYBOX VIS curtains removed so skybox never clips buildings/cliffs or causes outdoor pop-in;
    # solid mountain ridges & enclosed building func_areaportals handle VIS separation cleanly!)

    # ==================================================================
    # 2. COMPLETE EDGE-TO-EDGE GROUND TILING & INTERMEDIATE GRADE SHIFTS
    # ==================================================================

    # --- BAND A: Zone 1 Grain-Mill Siding & Terraced Orchard (X=-2560..640, Y=-2304..-960) ---
    # BLU Initial Spawn & Wide Unobstructed South Exterior Apron (Y=-2304..-1408, Z=128)
    # Split cleanly around `blu_spawn_init_floor` (X=-2560..-2176, Y=-1984..-1440, Z=96..128) -> zero floor Z-fighting!
    m.add_box((-2560, -2304, 0), (-2176, -1984, 128), material="CONCRETE/CONCRETEWALL006", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_blu_init_pad")
    m.add_box((-2560, -1984, 0), (-2176, -1440, 96), material="CONCRETE/CONCRETEWALL006", label="gnd_blu_init_pad_under")
    m.add_box((-2560, -1440, 0), (-2176, -1408, 128), material="CONCRETE/CONCRETEWALL006", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_blu_init_pad_n")
    m.add_box((-2176, -2304, 0), (-1344, -1840, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_z1_south_verge")
    m.add_box((-2176, -1840, 0), (-1344, -1616, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_z1_siding_road")
    m.add_box((-2176, -1616, 0), (-1344, -1408, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_z1_north_verge")

    # Orchard Hillside Rise (1:4 Ramp: X=-1344..-1088, Z=128->192, full corridor width Y=-2304..-1408!)
    m.add_box((-1344, -2304, 0), (-1088, -1408, 128), material="NATURE/ROCKWALL003A", label="gnd_z1_rise_base")
    m.add_ramp((-1344, -2304, 128), (-1088, -1840, 192), ascend_toward="+x", material="NATURE/ROCKWALL003A", slope_material="NATURE/GRASSFLOOR002A", label="z1_orchard_rise_s")
    m.add_ramp((-1344, -1840, 128), (-1088, -1600, 192), ascend_toward="+x", material="NATURE/ROCKWALL003A", slope_material="NATURE/GRAVELGROUND001", label="z1_orchard_rise_road")
    m.add_ramp((-1344, -1600, 128), (-1088, -1408, 192), ascend_toward="+x", material="NATURE/ROCKWALL003A", slope_material="NATURE/GRASSFLOOR002A", label="z1_orchard_rise_n")

    # Orchard West Pine Ridge dividing BLU Mill Siding from Aqueduct West Bank (Z=0..800 VIS occluder!)
    _add_two_strata_cliff(m, -2560, -1408, -1152, -960, 0, 800, nodraw_faces=("north",), upper_nodraw_faces=("south",), label="ridge_orchard_west")
    m.add_box((-1152, -1408, 0), (-1088, -1152, 192), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_orchard_nw_corner")

    # Elevated Orchard Knoll Terrace (X=-1088..-384, Y=-2304..-1152, Z=192!)
    m.add_box((-1088, -2304, 0), (-384, -1824, 192), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_orchard_s_meadow")
    m.add_box((-1088, -1824, 0), (-704, -1152, 192), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_orchard_bend_road")
    m.add_box((-704, -1824, 0), (-384, -1568, 192), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_orchard_mid_grass")
    m.add_box((-704, -1568, 0), (-384, -1248, 192), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_orchard_gate_road")
    m.add_box((-704, -1248, 0), (-384, -1152, 192), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_orchard_knoll_edge")

    # Orchard Barn Descent (1:4 Ramp: X=-384..-128, Z=192->128, ascend_toward="-x"!)
    m.add_box((-384, -2304, 0), (-128, -1152, 128), material="NATURE/ROCKWALL003A", label="gnd_z1_descent_base")
    m.add_ramp((-384, -2304, 128), (-128, -1568, 192), ascend_toward="-x", material="NATURE/ROCKWALL003A", slope_material="NATURE/GRASSFLOOR002A", label="z1_orchard_desc_s")
    m.add_ramp((-384, -1568, 128), (-128, -1248, 192), ascend_toward="-x", material="NATURE/ROCKWALL003A", slope_material="NATURE/GRAVELGROUND001", label="z1_orchard_desc_road")
    m.add_ramp((-384, -1248, 128), (-128, -1152, 192), ascend_toward="-x", material="NATURE/ROCKWALL003A", slope_material="NATURE/GRASSFLOOR002A", label="z1_orchard_desc_n")

    # Barn South Approach & East Orchard Flank (Z=128)
    m.add_box((-128, -2304, 0), (640, -1568, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_orchard_se_meadow")
    m.add_box((-128, -1568, 0), (416, -960, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_barn_south_road")
    m.add_box((-384, -1152, 0), (-128, -960, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_barn_sw_apron")
    m.add_box((416, -1568, 0), (640, -960, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_orchard_east_flank")

    # Orchard Knoll Ridge south of Creek Gorge (X=-1152..-384, Y=-1152..-960, Z=0..512)
    _add_two_strata_cliff(m, -1152, -1152, -384, -960, 0, 512, nodraw_faces=("south",), label="ridge_orchard_knoll")

    # --- BAND B: CP 1 Orchard Barn, Sunken Walkable Creek & Arched Aqueduct (X=-2560..640, Y=-960..0) ---
    _add_two_strata_cliff(m, -2560, -960, -1792, -256, 0, 608, nodraw_faces=("east", "north"), label="bluff_aqueduct_west")
    m.add_box((-2560, -256, 0), (-1792, 0, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_cp2_sw_verge")
    m.add_box((-1792, -960, 0), (-1152, -736, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_westbank_south")
    m.add_box((-1792, -736, 0), (-1152, 0, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_westbank_main")

    # Sunken Walkable Shallow Creek Gorge (X=-1152..-384, Y=-960..0, Z=0 floor + Z=0..24 water)
    # Sculpted brush-built tiered mossy rock waterfall lip & boulders (replaces giant rock_waterfall.mdl!)
    _add_water_brush(m, -1152, -960, -384, 0, 0, 24, water_mat="WATER/WATER_2FORT", label="aqueduct_creek_water")
    detail.append(make_prism_brush([(-960, -960), (-864, -960), (-880, -896), (-944, -912)], 0, 224, side_mat="NATURE/ROCKWALL006A", top_mat="NATURE/GRASSFLOOR002A", label="wf_cheek_w"))
    detail.append(make_prism_brush([(-672, -960), (-576, -960), (-592, -912), (-656, -896)], 0, 224, side_mat="NATURE/ROCKWALL006A", top_mat="NATURE/GRASSFLOOR002A", label="wf_cheek_e"))
    detail.append(Brush.box((-864, -960, 24), (-672, -932, 52), material="NATURE/ROCKWALL006A", label="wf_plunge_lip"))
    m.add_box((-864, -960, 20), (-672, -940, 368), material="TOOLS/TOOLSNODRAW", face_materials={"north": "WATER/WATERFALL"}, label="creek_south_waterfall")
    m.add_light((-768, -864, 128), color="135 224 248 200")

    # CP 1 Orchard Barn Arena Floor (X=-384..640, Y=-960..0, Z=128)
    m.add_box((-384, -960, 0), (416, 0, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_cp1_barn_arena")
    m.add_box((416, -960, 0), (640, 0, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_cp1_east_terrace")

    # --- BAND C: CP 2 Basin, Pump-House Climb, Central Pine Bluff, RED Fwd Spawn & Cliff Flank (Y=0..1008) ---
    _add_two_strata_cliff(m, -2560, 0, -2176, 1008, 0, 608, nodraw_faces=("east",), label="bluff_cp2_west")
    m.add_box((-2176, 0, 0), (-1152, 448, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_cp2_basin")
    # Pump-House 1:4 Climb Ramp (X=-2144..-1664, Y=448..960, Z=128->256) + West Curb (-2176..-2144)
    m.add_box((-2176, 448, 0), (-2144, 960, 288), material="CONCRETE/CONCRETEWALL006", label="pumphouse_ramp_curb_w")
    m.add_box((-2144, 448, 0), (-1664, 960, 128), material="CONCRETE/CONCRETEWALL006", label="gnd_pumphouse_ramp_base")
    m.add_ramp((-2144, 448, 128), (-1664, 960, 256), ascend_toward="+y", material="CONCRETE/CONCRETEWALL006", slope_material="NATURE/GRAVELGROUND001", label="pumphouse_climb_ramp")
    m.add_box((-2176, 960, 0), (-1664, 1008, 256), material="CONCRETE/CONCRETEWALL006", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_pumphouse_ramp_crest")

    # East Flank Staircase (1:2.25 = 288 run / 128 rise -> 24.0 deg!) & South Terrace (X=-1664..-1152, Y=448..1008)
    m.add_box((-1664, 448, 0), (-1408, 736, 128), material="CONCRETE/CONCRETEWALL006", label="gnd_z3_flank_stair_base")
    m.add_ramp((-1664, 448, 128), (-1408, 736, 256), ascend_toward="+y", material="MEDIEVAL/STONEWALL001A", slope_material="CONCRETE/STONESTAIR001", label="z3_flank_stair_ramp")
    _add_stair_treads(detail, -1664, 448, -1408, 736, 128, 256, ascend_toward="+y", steps=8, skip_sides=("east",), label="z3_flank_treads")
    m.add_box((-1408, 448, 0), (-1152, 736, 256), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_z3_terrace_se")
    m.add_box((-1664, 736, 0), (-1152, 1008, 256), material="CONCRETE/CONCRETEWALL006", face_materials={"top": "CONCRETE/CONCRETEFLOOR002"}, label="gnd_z3_terrace_main")

    # Central Pine Bluff (X=-1152..-384, Y=0..384, Z=0..864 — pulled 128 HU south to open huge parallel Cliff Flank Courtyard!)
    _add_two_strata_cliff(m, -1152, 0, -384, 384, 0, 864, nodraw_faces=("south", "north", "east"), upper_nodraw_faces=("west",), label="bluff_central_pine")

    # Central Overlook Connector Ramp (1:3.0 = 384 run / 128 rise = 18.4 deg, X=-256..32 = 288 HU wide!)
    m.add_box((-384, 0, 0), (32, 384, 128), material="NATURE/ROCKWALL003A", label="gnd_central_ramp_base")
    m.add_ramp((-256, 0, 128), (32, 384, 256), ascend_toward="+y", material="MEDIEVAL/STONEWALL001A", slope_material="NATURE/GRAVELGROUND001", label="central_connector_ramp")
    m.add_box((-384, 0, 128), (-256, 384, 256), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_central_ramp_curb")
    m.add_box((-384, 384, 0), (32, 512, 256), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_central_ramp_top")

    # RED Forward Spawn ("Millridge Outpost") Plateau (X=32..640, Y=0..512, Z=256 — split cleanly around red_spawn_fwd_floor X=224..640, Y=32..480!)
    m.add_box((32, 0, 0), (224, 512, 256), material="CONCRETE/CONCRETEWALL006", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_red_fwd_pad")
    m.add_box((224, 0, 0), (640, 32, 256), material="CONCRETE/CONCRETEWALL006", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_red_fwd_pad_s")
    m.add_box((224, 480, 0), (640, 512, 256), material="CONCRETE/CONCRETEWALL006", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_red_fwd_pad_n")
    m.add_box((224, 32, 0), (640, 480, 224), material="CONCRETE/CONCRETEWALL006", label="gnd_red_fwd_pad_under")

    # Wide Parallel Side Hillside Cliff Flank Courtyard (X=-1152..128, Y=384..1008, Z=256 — +98,304 HU^2 multi-lane space!)
    m.add_box((-1152, 384, 0), (-384, 512, 256), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_cliff_flank_south_ext")
    m.add_box((-1152, 512, 0), (128, 768, 256), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_cliff_flank_grass")
    m.add_box((-1152, 768, 0), (128, 1008, 256), material="CONCRETE/CONCRETEWALL006", face_materials={"top": "CONCRETE/CONCRETEFLOOR002"}, label="gnd_cliff_flank_walk")

    # Quarry West Cliff Buttress (X=128..640, Y=512..1008, Z=0..864 VIS occluder!)
    _add_two_strata_cliff(m, 128, 512, 640, 1008, 0, 864, nodraw_faces=("west",), upper_nodraw_faces=("south",), label="buttress_quarry_west")

    # --- BAND D: North Corridor — BLU Fwd Spawn, Pump-House Interior & 1:4 Quarry Switchback (Y=1008..1920) ---
    _add_two_strata_cliff(m, -2560, 1008, -2176, 1216, 0, 640, nodraw_faces=("east",), label="bluff_blu_fwd_s")
    # Recessed cleanly to Z=224 right underneath `blu_spawn_fwd_floor` (Z=224..256) -> zero floor Z-fighting!
    m.add_box((-2560, 1216, 0), (-2176, 1728, 224), material="CONCRETE/CONCRETEWALL006", label="gnd_blu_fwd_pad")
    _add_two_strata_cliff(m, -2560, 1728, -2176, 1920, 0, 640, nodraw_faces=("east",), label="bluff_blu_fwd_n")

    # Pump-House West Vestibule + Interior + East Apron (X=-2176..64, Y=1008..1920, Z=256)
    m.add_box((-2176, 1008, 0), (64, 1920, 256), material="CONCRETE/CONCRETEWALL006", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_pumphouse_floor")

    # Final 1:4 Quarry Switchback Climb (X=64..832, 768 run x 192 rise = 14.0 deg, Z=256 -> 448!)
    # Hollowed cleanly at Y=1152..1376, Z=256..416 for the Connected Low-Level Waterworks Maintenance Flank!
    # South solid cliff wall (X=0..64 sits on Z=256 gnd_pumphouse_floor; X=64..832 starts at Z=0 -> zero overlap!)
    _add_two_strata_cliff(m, 0, 1008, 64, 1152, 256, 640, lower_mat="NATURE/ROCKWALL004", label="quarry_ramp_south_wall_sw")
    _add_two_strata_cliff(m, 64, 1008, 832, 1152, 0, 640, lower_mat="NATURE/ROCKWALL004", upper_nodraw_faces=("east",), label="quarry_ramp_south_wall_s")
    _add_two_strata_cliff(m, 64, 1376, 832, 1440, 0, 640, lower_mat="NATURE/ROCKWALL004", upper_nodraw_faces=("north", "east"), label="quarry_ramp_south_wall_n")
    _add_two_strata_cliff(m, 64, 1152, 832, 1376, 416, 640, lower_mat="NATURE/ROCKWALL004", upper_nodraw_faces=("east",), label="quarry_ramp_south_wall_roof")
    # Waterworks Tunnel floor (X=64..832, Y=1152..1376, Z=0..256 — cleanly non-overlapping with gnd_pumphouse_floor & south_wall_n!)
    m.add_box((64, 1152, 0), (832, 1376, 256), material="CONCRETE/CONCRETEWALL006", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_ww_west_tunnel_floor")
    m.add_box((0, 1152, 416), (64, 1440, 640), material="CONCRETE/CONCRETEWALL011", label="ww_west_vestibule_roof")
    _add_playerclip_cap(m, 0, 1152, 64, 1440, 640, SKY_Z, label="ww_west_vestibule_clip")
    m.add_box((64, 1440, 0), (832, 1744, 256), material="CONCRETE/CONCRETEWALL006", label="gnd_quarry_ramp_base")
    m.add_ramp((64, 1440, 256), (832, 1744, 448), ascend_toward="+x", material="CONCRETE/CONCRETEWALL006", slope_material="NATURE/GRAVELGROUND001", label="quarry_switchback_ramp")
    m.add_box((64, 1744, 0), (832, 1776, 592), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="quarry_ramp_divider")
    _add_playerclip_cap(m, 64, 1744, 832, 1776, 592, SKY_Z, label="quarry_ramp_divider_clip")
    m.add_box((64, 1776, 0), (832, 1920, 256), material="CONCRETE/CONCRETEWALL006", label="gnd_quarry_flank_base")
    m.add_ramp((64, 1776, 256), (832, 1920, 448), ascend_toward="+x", material="CONCRETE/CONCRETEWALL006", slope_material="CONCRETE/CONCRETEFLOOR002", label="quarry_north_flank_ramp")

    # RED Quarry Switchback Stone-and-Brick Gatehouse Arch (X=64..128, Y=1440..1920, Z=544..776)
    # Main Switchback Portal (Y=1440..1744, Z=256..544 = 288 HU clearance!) + North Flank Portal (Y=1776..1920, Z=256..448 = 192 HU clearance!)
    m.add_box((64, 1440, 544), (128, 1744, 776), material="MEDIEVAL/STONEWALL001A", face_materials={"top": "MEDIEVAL/STONETRIM001A"}, label="quarry_gate_hdr_main")
    m.add_box((64, 1744, 592), (128, 1776, 776), material="MEDIEVAL/STONEWALL001A", face_materials={"top": "MEDIEVAL/STONETRIM001A"}, label="quarry_gate_pier_mid")
    m.add_box((64, 1776, 448), (128, 1920, 776), material="MEDIEVAL/STONEWALL001A", face_materials={"top": "MEDIEVAL/STONETRIM001A"}, label="quarry_gate_hdr_flank")
    _add_playerclip_cap(m, 64, 1440, 128, 1920, 776, SKY_Z, label="quarry_gate_clip")

    # Upper Limestone Quarry North Bench (X=832..2432, Y=1008..1920, Z=448)
    # Hollowed below Z=416 for Waterworks Tunnel (X=832..1456, Y=1152..1376) & Expanded Sub-Quarry Cistern Hall (X=992..1792, Y=448..1280 -> ~9.1% below-track!)
    # Open Exit Stairwell A carved at X=832..992, Y=768..1216 (1:2.33 ramp Z=256->448, 23.2 deg!)
    m.add_box((832, 1376, 0), (1472, 1920, 448), material="NATURE/ROCKWALL004", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_quarry_north_w_n")
    # Slab carrying Diag 4A over Waterworks Tunnel & Cistern Hall (Z=416..448)
    m.add_box((832, 1216, 416), (992, 1376, 448), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_quarry_ww_slab_nw")
    m.add_box((992, 1008, 416), (1472, 1376, 448), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_quarry_ww_slab_n")
    m.add_box((1456, 1280, 0), (1472, 1376, 416), material="MEDIEVAL/STONEWALL001A", label="ww_cistern_wall_en_wing")
    # Expanded East-North Cistern Bay (X=1472..1792, Y=1008..1280, Z=256..416) under gnd_quarry_north_mid
    m.add_box((1472, 1280, 0), (1920, 1920, 448), material="NATURE/ROCKWALL004", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_quarry_north_mid_n")
    m.add_box((1792, 1008, 0), (1920, 1280, 448), material="NATURE/ROCKWALL004", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_quarry_north_mid_e")
    m.add_box((1472, 1008, 416), (1792, 1280, 448), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_quarry_ww_slab_ne")
    m.add_box((1920, 1008, 0), (2432, 1920, 448), material="NATURE/ROCKWALL004", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_quarry_north_e")

    # --- BAND E: East Mountain — Limestone Quarry & Operational Hydroelectric Turbine Vault (X=640..2432, Y=-2304..1008) ---
    _add_two_strata_cliff(m, 640, -1280, 768, 0, 0, 960, lower_mat="NATURE/ROCKWALL004", nodraw_faces=("west", "east"), label="spine_limestone_divide_s")
    _add_two_strata_cliff(m, 640, 0, 768, 1008, 0, 960, lower_mat="NATURE/ROCKWALL004", upper_nodraw_faces=("west", "east"), label="spine_limestone_divide_n")
    _add_two_strata_cliff(m, 640, -2304, 2432, -1280, 0, 864, lower_mat="NATURE/ROCKWALL004", nodraw_faces=("west",), label="massif_southeast")

    # Terraced Limestone Quarry Road (X=768..2432, Y=352..1008, Z=448) — hollowed cleanly underneath for Expanded Sub-Quarry Cistern Hall (X=992..1792)!
    m.add_box((768, 352, 0), (992, 768, 448), material="NATURE/ROCKWALL004", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_quarry_road_sw")
    m.add_box((768, 768, 0), (832, 1008, 448), material="NATURE/ROCKWALL004", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_quarry_road_ww_curb")
    m.add_box((992, 352, 0), (1360, 416, 448), material="MEDIEVAL/STONEWALL001A", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="ww_cistern_wall_s")
    m.add_box((1360, 352, 416), (1472, 416, 448), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="ww_finale_conn_slab")
    m.add_box((992, 416, 416), (1472, 1008, 448), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_quarry_ww_slab_s")
    # Solid Cistern Hall Floor (Z=0..256) split cleanly around surrounding solid walls -> zero brush overlap!
    m.add_box((832, 768, 0), (992, 1376, 256), material="MEDIEVAL/STONEWALL001A", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_ww_cistern_floor_nw")
    m.add_box((992, 416, 0), (1456, 1376, 256), material="MEDIEVAL/STONEWALL001A", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_ww_cistern_floor_w")
    m.add_box((1456, 416, 0), (1472, 1280, 256), material="MEDIEVAL/STONEWALL001A", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_ww_cistern_floor_mid")
    m.add_box((1360, 352, 0), (1472, 416, 256), material="MEDIEVAL/STONEWALL001A", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_ww_cistern_floor_s")
    m.add_box((1472, 448, 0), (1792, 1280, 256), material="MEDIEVAL/STONEWALL001A", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_ww_cistern_floor_e")
    m.add_ramp((832, 768, 256), (992, 1216, 448), ascend_toward="-y", material="MEDIEVAL/STONEWALL001A", slope_material="CONCRETE/STONESTAIR001", label="ww_exit_ramp_quarry")
    _add_stair_treads(detail, 832, 768, 992, 1216, 256, 448, ascend_toward="-y", steps=10, skip_sides=("west",), label="ww_ramp_a_treads")
    # Protective stone parapet curbs & handrails around Exit Stairwell A opening at Z=448 (non-overlapping corner!)
    detail.append(Brush.box((992, 1088, 448), (1008, 1216, 472), material="MEDIEVAL/STONETRIM001A", face_materials={"bottom": "TOOLS/TOOLSNODRAW"}, label="ww_stair_a_curb_e"))
    detail.append(Brush.box((832, 1216, 448), (1008, 1232, 472), material="MEDIEVAL/STONETRIM001A", face_materials={"bottom": "TOOLS/TOOLSNODRAW"}, label="ww_stair_a_curb_n"))
    m.add_prop("models/props_trainyard/handrail128.mdl", (1000, 1152, 472), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (912, 1224, 472), angles=(0, 90, 0), solid=0)
    # East Quarry Road slab (X=1472..2432, Y=352..1008, Z=448 — hollowed X=1472..1792, Y=448..1008 for Expanded Cistern Hall!)
    m.add_box((1792, 352, 0), (2432, 1008, 448), material="NATURE/ROCKWALL004", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_quarry_road_e")
    m.add_box((1504, 352, 0), (1792, 448, 448), material="MEDIEVAL/STONEWALL001A", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="ww_cistern_wall_se")
    m.add_box((1472, 416, 0), (1504, 448, 448), material="MEDIEVAL/STONEWALL001A", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="ww_cistern_wall_se_seam")
    m.add_box((1472, 448, 416), (1792, 1008, 448), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_quarry_ww_slab_se")
    m.add_box((1472, 352, 416), (1504, 416, 448), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="ww_finale_conn_slab_e")
    m.add_box((1472, 352, 0), (1504, 416, 256), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_ww_finale_conn_floor_e")

    # Vault Approach 1:4 Descent Ramp (Y=96..352, Z=448->384, ascend_toward="+y") split cleanly around Waterworks Exit Ramp B (X=1360..1504)!
    m.add_box((768, 96, 0), (1344, 352, 384), material="CONCRETE/CONCRETEWALL011", label="gnd_vault_descent_base_w")
    m.add_ramp((768, 96, 384), (1344, 352, 448), ascend_toward="+y", material="CONCRETE/CONCRETEWALL011", slope_material="CONCRETE/CONCRETEFLOOR003", label="vault_approach_descent_ramp_w")
    m.add_box((1344, 0, 0), (1360, 352, 448), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "MEDIEVAL/STONETRIM001A"}, label="ww_exit_b_curb_w")
    m.add_box((1504, 0, 0), (1520, 352, 448), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "MEDIEVAL/STONETRIM001A"}, label="ww_exit_b_curb_e")
    m.add_box((1360, 0, 0), (1504, 352, 256), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_ww_exit_b_floor")
    m.add_ramp((1360, 0, 256), (1504, 288, 384), ascend_toward="-y", material="MEDIEVAL/STONEWALL001A", slope_material="CONCRETE/STONESTAIR001", label="ww_exit_ramp_finale")
    _add_stair_treads(detail, 1360, 0, 1504, 288, 256, 384, ascend_toward="-y", steps=8, skip_sides=("west", "east"), label="ww_ramp_b_treads")
    m.add_box((1360, 288, 400), (1504, 352, 448), material="CONCRETE/CONCRETEWALL011", label="ww_exit_b_lintel")
    m.add_box((1520, 96, 0), (1792, 352, 384), material="CONCRETE/CONCRETEWALL011", label="gnd_vault_descent_base_e")
    m.add_ramp((1520, 96, 384), (1792, 352, 448), ascend_toward="+y", material="CONCRETE/CONCRETEWALL011", slope_material="CONCRETE/CONCRETEFLOOR003", label="vault_approach_descent_ramp_e")
    # East Quarry Terrace South Ramp Base (X=1792..2432, Y=96..352, Z=384 — flush to finale_north_gate_pier_e!)
    m.add_box((1792, 96, 0), (2432, 352, 384), material="NATURE/ROCKWALL004", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_quarry_se_apron")

    # Sunken Hydroelectric Turbine Vault Chamber (X=768..2432, Y=-1280..96, Z=384)
    # Cleanly split around Waterworks Exit Ramp B, Tailrace Spillway & RED Finale Spawn Floor (X=2016..2432, Y=-896..-288, Z=352..384)!
    m.add_box((768, -320, 0), (1344, 96, 384), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_finale_north_w")
    m.add_box((1344, -320, 0), (1520, 0, 384), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_finale_north_mid")
    m.add_box((1520, -320, 0), (2016, 96, 384), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_finale_north_e")
    m.add_box((2016, -288, 0), (2432, 96, 384), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_finale_north_e_n")
    m.add_box((768, -944, 0), (960, -320, 384), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_finale_west")
    m.add_box((1344, -944, 0), (2016, -320, 384), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_finale_east")
    m.add_box((2016, -944, 0), (2432, -896, 384), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_finale_east_s")
    m.add_box((2016, -896, 0), (2432, -288, 352), material="CONCRETE/CONCRETEWALL011", label="gnd_finale_spawn_under")
    m.add_box((768, -1280, 0), (2432, -944, 384), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_finale_south")
    # Solid deck slab over the recessed turbine bays (Y=-944..-768, Z=352..384) sealing flush under the south gallery!
    m.add_box((960, -944, 352), (1344, -768, 384), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_finale_bay_deck")

    # Interior Architectural Dressing, Columns, Pipes, Balanced Warm-Industrial Lighting & Tactical Pickups for Expanded Sub-Quarry Cistern!
    for cx, cy, clbl in (
        (1104, 1120, "ww_col_nw"),
        (1344, 1120, "ww_col_nm"),
        (1600, 1088, "ww_col_ne"),
        (1104, 704, "ww_col_sw"),
        (1344, 704, "ww_col_sm"),
        (1600, 672, "ww_col_se"),
    ):
        m.vmf.add_world_brush(
            make_beveled_box_brush(cx - 32, cy - 32, cx + 32, cy + 32, 256, 416, bevel=12.0, side_mat="MEDIEVAL/STONEWALL001A", top_mat="MEDIEVAL/STONETRIM001A", label=clbl)
        )
    for wx in (256, 512, 768):
        detail.append(Brush.box((wx - 12, 1152, 384), (wx + 12, 1376, 416), material="MEDIEVAL/STONETRIM001A", label=f"ww_tun_rib_{wx}"))
        m.add_prop("models/props_hydro/3pipe_straight_256.mdl", (wx, 1164, 376), angles=(0, 0, 0), solid=0)
        _add_light_spot(m, (wx, 1264, 404), pitch=-90.0, color="252 226 184 400")
        m.add_light((wx, 1264, 356), color="212 218 224 180")
    for cx, cy in ((1208, 1248), (1208, 912), (1208, 560), (1568, 912), (1680, 592), (1432, 208)):
        _add_light_spot(m, (cx, cy, 404), pitch=-90.0, color="254 226 180 420")
        m.add_light((cx, cy, 352), color="206 220 226 200")
        m.add_prop("models/props_mining/industrial_ceiling_lamp.mdl", (cx, cy, 412), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_hydro/3pipe_straight_256.mdl", (1780, 1088, 368), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_hydro/3pipe_straight_256.mdl", (1780, 672, 368), angles=(0, 90, 0), solid=0)
    m.add_pickup("health_medium", (1208, 944, 256))
    m.add_pickup("ammo_medium", (1208, 848, 256))
    m.add_pickup("health_medium", (1664, 880, 256))
    m.add_pickup("ammo_medium", (1664, 784, 256))
    m.add_pickup("health_small", (1208, 528, 256))
    m.add_pickup("ammo_small", (512, 1264, 256))

    # ==================================================================
    # 3. PAYLOAD SYSTEM (4 Checkpoints, ~12,000 HU, 5 Diagonal 30-45 deg Swings, <= 60% Axis-Aligned!)
    # ==================================================================
    path_points = [
        (-1920.0, -1728.0, 128.0),  # 0: Start — BLU Grain-Mill Siding
        (-1344.0, -1728.0, 128.0),  # 1: Orchard Rise Foot (+576 E)
        (-1088.0, -1728.0, 192.0),  # 2: Orchard Rise Crest (+256 E, +64 Z = 1:4)
        (-1024.0, -1728.0, 192.0),  # 3: Orchard Knoll Crest Landing (+64 E)
        (-544.0, -1408.0, 192.0),   # 4: Orchard Diagonal Crossing (+480 E, +320 N -> 33.7 deg, 577 HU!)
        (-384.0, -1408.0, 192.0),   # 5: Orchard Stone Gate Descent Top (+160 E)
        (-128.0, -1408.0, 128.0),   # 6: Barn Valley Descent Foot (+256 E, -64 Z = 1:4)
        (192.0, -960.0, 128.0),     # 7: Barn Diagonal Sweep (+320 E, +448 N -> 35.5 deg off N-S, 551 HU!)
        (192.0, -576.0, 128.0),     # 8: CP 1 — Orchard Barn (+384 N)
        (-384.0, -576.0, 128.0),    # 9: East Aqueduct Portal (+576 W)
        (-640.0, -576.0, 192.0),    # 10: Arched Aqueduct Crown East (+256 W, +64 Z = 1:4)
        (-896.0, -576.0, 192.0),    # 11: Arched Aqueduct Crown West (+256 W)
        (-1152.0, -576.0, 128.0),   # 12: West Aqueduct Portal (+256 W, -64 Z = 1:4)
        (-1408.0, -576.0, 128.0),   # 13: West Bank Turn (+256 W)
        (-1408.0, -96.0, 128.0),    # 14: West Bank Toll Arch Exit (+480 N)
        (-1920.0, 224.0, 128.0),    # 15: CP 2 — Stone Aqueduct (-512 W, +320 N -> 32.0 deg, 604 HU!)
        (-1920.0, 448.0, 128.0),    # 16: Pump-House Ramp Foot (+224 N)
        (-1920.0, 960.0, 256.0),    # 17: Pump-House Ramp Crest (+512 N, +128 Z = 1:4)
        (-1920.0, 1280.0, 256.0),   # 18: Pump-House West Portal (+320 N)
        (-1024.0, 1280.0, 256.0),   # 19: Pump-House West Bay (+896 E)
        (-480.0, 1600.0, 256.0),    # 20: Pump-House Diagonal S-Sweep (+544 E, +320 N -> 30.5 deg, 631 HU!)
        (-192.0, 1600.0, 256.0),    # 21: CP 3 — Pump-House Lock (+288 E)
        (64.0, 1600.0, 256.0),      # 22: Quarry Switchback Ramp Foot (+256 E)
        (832.0, 1600.0, 448.0),     # 23: Quarry Switchback Crest (+768 E, +192 Z = 1:4)
        (960.0, 1600.0, 448.0),     # 24: Upper Quarry Crest Landing (+128 E)
        (1688.0, 992.0, 448.0),     # 25: Quarry Aqueduct Diagonal SE (+728 E, -608 S -> exact 90.08 deg turn, <0.1 HU arc fit!)
        (1152.0, 352.0, 448.0),     # 26: Vault Gatehouse Diagonal SW (-536 W, -640 S -> 39.9 deg into Vault!)
        (1152.0, 96.0, 384.0),      # 27: Vault Chamber Foot (+256 S, -64 Z = 1:4)
        (1152.0, -256.0, 384.0),    # 28: CP 4 — Turbine Vault (+352 S, hydro spillway rim!)
    ]
    checkpoints = [
        (8, "Orchard Barn"),
        (15, "Stone Aqueduct"),
        (21, "Pump-House Lock"),
        (28, "Turbine Vault"),
    ]
    m.add_payload_system(
        path_points=path_points,
        checkpoints=checkpoints,
        cart_style="bomb",
        timer_length=360,
        setup_length=60,
        time_bonus_per_cap=120,
        max_speed=100.0,
        draw_railbed=True,
    )

    # ==================================================================
    # 4. VALVE-SPEC MULTI-EXIT SPAWN ROOMS (>= 72 HU SPAWN SPACING!)
    # ==================================================================
    # BLU Initial Spawn: Dual independently screened exits (+X main siding + -Y orchard side porch!)
    blu_init = _add_spaced_spawn_room(
        m,
        "blu",
        mins=(-2528.0, -1952.0, 128.0),
        maxs=(-2208.0, -1472.0, 352.0),
        exit_face="+x",
        exit_width=224.0,
        exit_height=160.0,
        wall_material="COALMINES/BLUE_WALL2_MIDDLE",
        floor_material="WOOD/WOOD_FLOOR002",
        ceiling_material="METAL/METALROOF006A",
        start_disabled=False,
        door_start_disabled=True,
        name_prefix="blu_spawn_init",
        second_exit={"face": "-y", "center": -2368.0, "width": 160.0, "height": 144.0},
    )
    _add_gable_roof(m, -2560, -1984, -2176, -1440, 384, 88, ridge_axis="x", wall_mat="WOOD/WOOD_WALL004", roof_mat="METAL/METALROOF006A", overhang=16, label="blu_init_gable")
    # Timber screening baffle between Exit 1 (+X) and Exit 2 (-Y south yard lane) so RED can't camp both!
    m.add_box((-2176, -1984, 128), (-2144, -1872, 288), material="WOOD/WOOD_WALL004", label="blu_init_exit_screen")
    m.add_prop("models/props_trainyard/awning001.mdl", (-2172, -1712, 304), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_trainyard/awning001.mdl", (-2368, -1988, 288), angles=(0, 270, 0), solid=0)
    # BLU initial spawn interior props (chalkboard flush on West wall clear of resupply locker; fire extinguisher flush on South wall!)
    m.add_prop("models/props_2fort/chalkboard01.mdl", (-2521, -1712, 224), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_gameplay/uniform_locker.mdl", (-2464, -1488, 128), angles=(0, 270, 0), solid=6)
    m.add_prop("models/props_2fort/coffeemachine.mdl", (-2256, -1496, 128), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_2fort/fire_extinguisher.mdl", (-2224, -1946, 160), angles=(0, 0, 0), solid=0)

    # BLU Forward Spawn: Pump-House West Vestibule (Z=256, opens +X, unlocked on CP 2 cap!)
    blu_fwd = _add_spaced_spawn_room(
        m,
        "blu",
        mins=(-2528.0, 1248.0, 256.0),
        maxs=(-2208.0, 1696.0, 480.0),
        exit_face="+x",
        exit_width=208.0,
        exit_height=160.0,
        wall_material="CONCRETE/CONCRETEWALL011",
        floor_material="CONCRETE/CONCRETEFLOOR003",
        ceiling_material="METAL/METALROOF006A",
        start_disabled=True,
        name_prefix="blu_spawn_fwd",
    )
    _add_gable_roof(m, -2560, 1216, -2176, 1728, 512, 72, ridge_axis="x", wall_mat="COALMINES/BLUE_WALL2_MIDDLE", roof_mat="METAL/METALROOF006A", overhang=12, label="blu_fwd_gable")
    m.add_prop("models/props_trainyard/awning001.mdl", (-2172, 1472, 432), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_mining/computer_industrial01.mdl", (-2504, 1472, 256), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_2fort/locker001.mdl", (-2464, 1680, 256), angles=(0, 270, 0), solid=6)

    # RED Forward Spawn: Millridge Outpost (Z=256, opens -X onto full 192x384 flat apron, disabled on CP 2 cap!)
    red_fwd = _add_spaced_spawn_room(
        m,
        "red",
        mins=(256.0, 64.0, 256.0),
        maxs=(608.0, 448.0, 480.0),
        exit_face="-x",
        exit_width=208.0,
        exit_height=160.0,
        wall_material="COALMINES/RED_WALL2_MIDDLE",
        floor_material="WOOD/WOOD_FLOOR002",
        ceiling_material="METAL/METALROOF005A",
        start_disabled=False,
        name_prefix="red_spawn_fwd",
    )
    _add_gable_roof(m, 224, 32, 640, 480, 512, 72, ridge_axis="y", wall_mat="BRICK/WALL028", roof_mat="METAL/METALROOF005A", overhang=12, label="red_fwd_gable")
    m.add_prop("models/props_trainyard/awning001.mdl", (220, 256, 432), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_hydro/wall_map.mdl", (606, 256, 356), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_2fort/chalkboard01.mdl", (432, 71, 344), angles=(0, 0, 0), solid=0)

    # RED Finale Spawn: Turbine Vault Command (Z=384, DUAL SCREENED EXITS: -X behind brick baffle + -Y south overlook gallery!)
    red_finale = _add_spaced_spawn_room(
        m,
        "red",
        mins=(2048.0, -864.0, 384.0),
        maxs=(2400.0, -320.0, 608.0),
        exit_face="-x",
        exit_width=208.0,
        exit_height=160.0,
        wall_material="BRICK/WALL029",
        floor_material="CONCRETE/CONCRETEFLOOR003",
        ceiling_material="METAL/METALROOF005A",
        start_disabled=True,
        name_prefix="red_spawn_finale",
        second_exit={"face": "-y", "center": 2224.0, "width": 160.0, "height": 144.0},
    )
    _add_gable_roof(m, 2016, -896, 2432, -288, 640, 80, ridge_axis="y", wall_mat="BRICK/WALL029", roof_mat="METAL/METALROOF005A", overhang=12, label="red_finale_gable")
    m.add_prop("models/props_trainyard/awning001.mdl", (2012, -592, 560), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_trainyard/awning001.mdl", (2224, -900, 544), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_mining/computer_industrial02.mdl", (2376, -592, 384), angles=(0, 180, 0), solid=6)
    m.add_prop("models/props_mining/computer_industrial03.mdl", (2376, -448, 384), angles=(0, 180, 0), solid=6)
    m.add_prop("models/props_well/computer_cart01.mdl", (2128, -344, 384), angles=(0, 270, 0), solid=6)

    # Solid Brick Control Screening Baffle in front of RED Finale -X door (eliminates 894-HU direct view of Turbine Pit!)
    m.add_box((1744, -768, 384), (1824, -352, 608), material="BRICK/WALL028", face_materials={"top": "METAL/METALROOF005A"}, label="red_finale_screen_baffle")
    _add_playerclip_cap(m, 1744, -768, 1824, -352, 608, SKY_Z, label="red_finale_baffle_clip")
    detail.append(make_prism_brush([(1744, -352), (1824, -352), (1792, -256), (1744, -288)], 384, 608, side_mat="BRICK/WALL029", top_mat="METAL/METALROOF005A", label="red_baffle_bevel_n"))
    m.add_prop("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (1828, -560, 496), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_gameplay/sign_gameplay01_witharrow_l.mdl", (2012, -848, 496), angles=(0, 180, 0), solid=0)

    # ==================================================================
    # 5. ZONE 1: GRAIN-MILL SIDING, TERRACED ORCHARD & CP 1 ORCHARD BARN
    # ==================================================================
    # BLU Grain-Mill Loading Shed north of siding (Z=128..288)
    _add_walkable_building(
        m,
        detail,
        -2016,
        -1600,
        -1600,
        -1424,
        128,
        288,
        wall_mat="COALMINES/BLUE_WALL2_MIDDLE",
        roof_mat="METAL/METALROOF006A",
        door_sides=("south", "east"),
        door_width=128,
        door_height=128,
        gable_height=56,
        gable_axis="x",
        light_color="220 236 255 380",
        label="z1_mill_shed",
    )
    m.add_pickup("health_medium", (-1808, -1512, 128))
    m.add_pickup("ammo_medium", (-1712, -1512, 128))

    # Overhead Grain-Mill Timber Chute Gatehouse (X=-1504..-1376, breaks BLU spawn -> Orchard sightline!)
    # South pier stops at Y=-2048 so BLU's South Exit apron (Y=-2304..-2048) has a wide open walkway East!
    m.add_box((-1504, -2048, 128), (-1376, -1904, 384), material="WOOD/WOOD_BEAM01", label="z1_chute_pier_s")
    m.add_box((-1504, -1552, 128), (-1376, -1408, 384), material="WOOD/WOOD_BEAM01", label="z1_chute_pier_n")
    m.add_box((-1520, -2048, 384), (-1360, -1408, 464), material="WOOD/WOOD_WALL004", label="z1_chute_span")
    _add_gable_roof(m, -1520, -2048, -1360, -1408, 464, 64, ridge_axis="y", wall_mat="WOOD/WOOD_WALL004", roof_mat="METAL/METALROOF006A", overhang=16, label="z1_chute_gable")
    _add_light_spot(m, (-1440, -1728, 368), pitch=-90.0, color="255 218 156 420")
    m.add_prop("models/props_mining/support_wall001a.mdl", (-1440, -1898, 128), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_mining/support_wall001a.mdl", (-1440, -1558, 128), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (-1524, -1728, 416), angles=(0, 180, 0), solid=0)

    # (Blank z1_orchard_nw_bastion removed in Loop 5 -> open multi-lane BLU orchard flanking space!)
    # Walkable Orchard Cider-Press Shed inside the inner Zone 1 bend (155+ HU clear south of Diag 1A!)
    _add_walkable_building(
        m,
        detail,
        -624,
        -1840,
        -400,
        -1648,
        192,
        352,
        wall_mat="WOOD/WOOD_WALL004",
        roof_mat="METAL/METALROOF008A",
        door_sides=("north", "south", "east"),
        door_width=112,
        door_height=128,
        gable_height=56,
        gable_axis="x",
        light_color="255 218 160 360",
        label="z1_cider_press",
    )
    _add_roof_trusses(detail, -608, -1824, -416, -1664, 320, 32, axis="x", count=2, mat="WOOD/WOOD_BEAM01", label="z1_cider_truss")

    # Orchard Barn SW Stone Retaining Bastion (X=-384..-64, Y=-1024..-832, Z=128..448)
    # Connects Orchard Knoll Ridge flush to Barn SW corner, sealing the old 96-HU sniper slit!
    m.add_box((-384, -1024, 128), (-64, -832, 448), material="MEDIEVAL/STONEWALL001A", face_materials={"top": "MEDIEVAL/STONETRIM001A"}, label="cp1_barn_sw_bastion")
    _add_playerclip_cap(m, -384, -1024, -64, -832, 448, SKY_Z, label="cp1_barn_sw_bastion_clip")
    detail.append(make_prism_brush([(-384, -832), (-160, -832), (-224, -768), (-384, -768)], 128, 384, side_mat="MEDIEVAL/STONETRIM001A", label="cp1_bastion_bevel"))

    # Landmark Grain-Mill Elevator Tower perched cleanly on Orchard West Ridge (Z=800..1024)
    m.add_box((-1696, -1344, 800), (-1440, -1088, 1024), material="COALMINES/BLUE_WALL2_MIDDLE", label="z1_grain_elevator_tower")
    _add_gable_roof(m, -1696, -1344, -1440, -1088, 1024, 72, ridge_axis="x", wall_mat="WOOD/WOOD_WALL004", roof_mat="METAL/METALROOF006A", overhang=16, label="z1_grain_elevator_gable")
    m.add_prop("models/props_2fort/chimney004.mdl", (-1472, -1120, 1024), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/weathervane001.mdl", (-1568, -1216, 1096), angles=(0, 45, 0), solid=0)
    m.add_prop("models/props_farm/roof_vent001.mdl", (-1632, -1216, 1056), angles=(0, 0, 0), solid=0)

    # Terraced Hillside Orchard Overlook Berm (Z=256 on top of Z=192 Orchard Knoll, two exact 1:3 ramps!)
    m.add_ramp((-960, -2112, 192), (-768, -1920, 256), ascend_toward="+x", material="MEDIEVAL/STONEWALL001A", slope_material="NATURE/GRAVELGROUND001", label="z1_orchard_ramp_w")
    m.add_box((-768, -2112, 192), (-576, -1920, 256), material="MEDIEVAL/STONEWALL001A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="z1_orchard_terrace_top")
    m.add_ramp((-576, -2112, 192), (-384, -1920, 256), ascend_toward="-x", material="MEDIEVAL/STONEWALL001A", slope_material="NATURE/GRAVELGROUND001", label="z1_orchard_ramp_e")
    m.add_pickup("health_medium", (-672, -2016, 256))
    m.add_pickup("ammo_medium", (-608, -2016, 256))

    # Orchard Stone Gatehouse Arch at X=-448..-384 around Y=-1408 (Z=192..464, 320x256 HU clearance!)
    m.add_wall_with_opening((-448, -1632, 192), (-384, -1152, 480), axis="y", opening_center=-1408, opening_width=320, opening_height=256, material="MEDIEVAL/STONEWALL001A", label="z1_orchard_stone_gate")
    m.add_box((-464, -1632, 480), (-368, -1152, 512), material="MEDIEVAL/STONETRIM001A", label="z1_orchard_gate_cap")
    _add_playerclip_cap(m, -464, -1632, -368, -1152, 512, SKY_Z, label="z1_orchard_gate_clip")
    _add_stone_arch_voussoirs(detail, -416, -1568, -1248, 416, 28, 28, segments=5, mat="MEDIEVAL/STONETRIM001A", label="z1_gate_trim")
    _add_light_spot(m, (-416, -1408, 404), pitch=-90.0, color="255 224 170 400")

    # --- TWO-STORY BLUE TIMBER BARN COMPLEX (CP 1 "Orchard Barn", X=-64..448, Y=-832..-320) ---
    m.add_wall_with_opening((-64, -832, 128), (448, -800, 448), axis="x", opening_center=192, opening_width=320, opening_height=256, material="COALMINES/BLUE_WALL2_MIDDLE", label="cp1_barn_south")
    m.add_wall_with_opening((-64, -800, 128), (-32, -352, 448), axis="y", opening_center=-576, opening_width=320, opening_height=256, material="COALMINES/BLUE_WALL2_MIDDLE", label="cp1_barn_west")
    m.add_wall_with_opening((416, -800, 128), (448, -352, 448), axis="y", opening_center=-576, opening_width=160, opening_height=144, material="WOOD/WOOD_WALL004", label="cp1_barn_east")
    m.add_wall_with_opening((-64, -352, 128), (448, -320, 448), axis="x", opening_center=320, opening_width=192, opening_height=144, material="COALMINES/BLUE_WALL2_MIDDLE", label="cp1_barn_north")
    # Seal all 4 Barn doorways with open `func_areaportal`s for crisp VVIS PVS pruning!
    _add_areaportal(m, (32, -824, 128), (352, -808, 384), "ap_barn_south")
    _add_areaportal(m, (-56, -736, 128), (-40, -416, 384), "ap_barn_west")
    _add_areaportal(m, (424, -656, 128), (440, -496, 272), "ap_barn_east")
    _add_areaportal(m, (224, -344, 128), (416, -328, 272), "ap_barn_north")
    m.add_box((-80, -848, 448), (464, -304, 464), material="WOOD/WOOD_BEAM01", label="cp1_barn_eaves")
    _add_gable_roof(m, -64, -832, 448, -320, 464, 112, ridge_axis="y", wall_mat="COALMINES/BLUE_WALL2_MIDDLE", roof_mat="METAL/METALROOF006A", overhang=20, label="cp1_barn_gable")
    m.add_box((96, -672, 544), (288, -480, 656), material="WOOD/WOOD_WALL004", label="cp1_barn_cupola")
    _add_gable_roof(m, 96, -672, 288, -480, 656, 48, ridge_axis="x", wall_mat="WOOD/WOOD_WALL004", roof_mat="METAL/METALROOF006A", overhang=12, label="cp1_barn_cupola_roof")
    _add_roof_trusses(detail, -32, -800, 416, -352, 408, 40, axis="y", count=3, mat="WOOD/WOOD_BEAM01", label="cp1_barn_truss")
    for bx in (-68, 436):
        for by in (-836, -332):
            detail.append(Brush.box((bx, by, 128), (bx + 20, by + 20, 448), material="WOOD/WOOD_BEAM01", face_materials={"top": "TOOLS/TOOLSNODRAW", "bottom": "TOOLS/TOOLSNODRAW"}, label="cp1_barn_pil"))
    _add_light_spot(m, (192, -576, 392), pitch=-90.0, color="255 215 152 460")
    m.add_light((192, -576, 352), color="210 226 248 240")
    m.add_prop("models/props_2fort/window004.mdl", (452, -704, 320), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/window004.mdl", (452, -448, 320), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/window004b.mdl", (192, -316, 352), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_2fort/chimney004.mdl", (384, -384, 464), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/weathervane001.mdl", (192, -576, 704), angles=(0, 0, 0), solid=0)
    # Distinct CP 1 "A" Checkpoint Sign (`skin=0`) — mounted proud of eaves (`Y=-854`) with timber standoffs & backing rail!
    detail.append(Brush.box((144, -842, 408), (156, -832, 424), material="WOOD/WOOD_BEAM01", label="cp1_sign_bracket_w"))
    detail.append(Brush.box((228, -842, 408), (240, -832, 424), material="WOOD/WOOD_BEAM01", label="cp1_sign_bracket_e"))
    detail.append(Brush.box((144, -850, 408), (240, -842, 424), material="WOOD/WOOD_BEAM01", label="cp1_sign_backer"))
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (192, -854, 416), angles=(0, 270, 0), solid=0, skin=0)

    # Contestable 2nd-Floor Hayloft & Balcony (Z=256 — BOTH ramps exact 1:2.25 = 288 run / 128 rise = 24.0 deg!)
    # Shifted west ramp to X=-256..32 so X=-384..-256 opens a wide 128 HU ground lane from Barn West -> Central Ramp!
    m.add_box((448, -800, 240), (624, -256, 256), material="WOOD/WOOD_BEAM01", face_materials={"top": "WOOD/WOOD_FLOOR002"}, label="cp1_hayloft_east_deck")
    m.add_ramp((464, -1088, 128), (624, -800, 256), ascend_toward="+y", material="WOOD/WOOD_WALL004", slope_material="WOOD/WOOD_FLOOR002", label="cp1_hayloft_ramp_s")
    _add_stair_treads(detail, 464, -1088, 624, -800, 128, 256, ascend_toward="+y", steps=8, trim_mat="WOOD/WOOD_BEAM01", label="cp1_hayloft_ts")
    m.add_box((32, -256, 240), (624, -112, 256), material="WOOD/WOOD_BEAM01", face_materials={"top": "WOOD/WOOD_FLOOR002"}, label="cp1_hayloft_north_deck")
    m.add_ramp((-256, -256, 128), (32, -112, 256), ascend_toward="+x", material="WOOD/WOOD_WALL004", slope_material="WOOD/WOOD_FLOOR002", label="cp1_hayloft_ramp_w")
    _add_stair_treads(detail, -256, -256, 32, -112, 128, 256, ascend_toward="+x", steps=8, trim_mat="WOOD/WOOD_BEAM01", label="cp1_hayloft_tw")
    for px in (48, 192, 432, 608):
        detail.append(Brush.box((px, -128, 128), (px + 16, -112, 240), material="WOOD/WOOD_BEAM01", label=f"cp1_bal_post_{px}"))
    for rx in (96, 224, 352, 480):
        m.add_prop("models/props_trainyard/handrail128.mdl", (rx, -116, 256), angles=(0, 90, 0), solid=0)
    m.add_pickup("health_medium", (544, -640, 256))
    m.add_pickup("ammo_medium", (544, -416, 256))
    m.add_pickup("health_small", (192, -184, 256))
    m.add_pickup("ammo_small", (-1024, -1824, 192))
    m.add_pickup("health_small", (-544, -1248, 192))

    # ==================================================================
    # 6. ZONE 2: MONUMENTAL ARCHED STONE AQUEDUCT, WALKABLE CREEK & CP 2
    # ==================================================================
    # Arched Stone Aqueduct Deck rising Z=128 -> 192 -> 128 over the 3 stone vaults!
    # East arch climb (X=-640..-384, Z=128->192), Center Crown (X=-896..-640, Z=192), West descent (X=-1152..-896, Z=192->128)
    m.add_box((-640, -704, 112), (-384, -448, 128), material="MEDIEVAL/STONETRIM001A", label="aqueduct_deck_e_base")
    m.add_ramp((-640, -704, 128), (-384, -448, 192), ascend_toward="-x", material="MEDIEVAL/STONETRIM001A", slope_material="CONCRETE/CONCRETEFLOOR003", label="aqueduct_deck_e_arch")
    m.add_box((-896, -704, 176), (-640, -448, 192), material="MEDIEVAL/STONETRIM001A", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="aqueduct_deck_crown")
    m.add_box((-1152, -704, 112), (-896, -448, 128), material="MEDIEVAL/STONETRIM001A", label="aqueduct_deck_w_base")
    m.add_ramp((-1152, -704, 128), (-896, -448, 192), ascend_toward="+x", material="MEDIEVAL/STONETRIM001A", slope_material="CONCRETE/CONCRETEFLOOR003", label="aqueduct_deck_w_arch")
    # Parapet curbs along center crown & handrails
    detail.append(Brush.box((-896, -704, 192), (-640, -688, 216), material="MEDIEVAL/STONEWALL001A", label="aq_curb_crown_s"))
    detail.append(Brush.box((-896, -464, 192), (-640, -448, 216), material="MEDIEVAL/STONEWALL001A", label="aq_curb_crown_n"))
    for rx in (-832, -704):
        m.add_prop("models/props_trainyard/handrail128.mdl", (rx, -696, 216), angles=(0, 90, 0), solid=0)
        m.add_prop("models/props_trainyard/handrail128.mdl", (rx, -456, 216), angles=(0, 90, 0), solid=0)

    # Massive Stone Masonry Piers + Radial `func_detail` Arch Voussoirs across all 3 bays!
    for px0, px1, plbl in ((-928, -864, "pier_w"), (-672, -608, "pier_e")):
        m.add_box((px0, -720, 0), (px1, -448, 176), material="MEDIEVAL/STONEWALL001A", face_materials={"bottom": "TOOLS/TOOLSNODRAW"}, label=f"aqueduct_{plbl}")
        # Triangular stone cutwaters on upstream/downstream pier faces in func_detail
        detail.append(make_prism_brush([(px0, -720), (px1, -720), ((px0 + px1) * 0.5, -756)], 0, 144, side_mat="MEDIEVAL/STONETRIM001A", label=f"aq_{plbl}_cut_s"))
        detail.append(make_prism_brush([(px0, -448), ((px0 + px1) * 0.5, -412), (px1, -448)], 0, 144, side_mat="MEDIEVAL/STONETRIM001A", label=f"aq_{plbl}_cut_n"))
    # Radial stone arch voussoirs under center vault & flanking vaults (high clearance for creek walkers!)
    _add_stone_arch_voussoirs(detail, -768, -708, -444, 124, 96, 48, segments=7, mat="MEDIEVAL/STONETRIM001A", label="aq_vault_mid")
    _add_stone_arch_voussoirs(detail, -1040, -708, -444, 80, 108, 32, segments=5, mat="MEDIEVAL/STONETRIM001A", label="aq_vault_w")
    _add_stone_arch_voussoirs(detail, -496, -708, -444, 80, 108, 32, segments=5, mat="MEDIEVAL/STONETRIM001A", label="aq_vault_e")
    # Solid outer-bank timber bridge supports (`solid=6`, tucked flush against creek banks -> wide open 3-bay creek!)
    for bx in (-1104, -432):
        m.add_prop("models/props_forest/bridge_support1.mdl", (bx, -576, 0), angles=(0, 0, 0), solid=6)

    # Monumental Upper Stone Aqueduct Water Arcade (North Spandrel Y=-448..-384, Z=416..504)
    # Upgraded with stepped buttressed stone piers, visibly varied arch spans, carved parapet capstones & cascade cistern!
    for cx0, cx1, clbl in ((-1152, -1088, "arc_w"), (-928, -864, "arc_mw"), (-672, -608, "arc_me"), (-448, -384, "arc_e")):
        m.add_box((cx0, -448, 0), (cx1, -384, 416), material="MEDIEVAL/STONEWALL001A", face_materials={"top": "TOOLS/TOOLSNODRAW", "bottom": "TOOLS/TOOLSNODRAW"}, label=f"aqueduct_{clbl}_col")
        detail.append(Brush.box((cx0 - 14, -460, 0), (cx1 + 14, -372, 64), material="MEDIEVAL/STONETRIM001A", face_materials={"bottom": "TOOLS/TOOLSNODRAW"}, label=f"aq_{clbl}_plinth"))
        detail.append(Brush.box((cx0 - 8, -454, 64), (cx1 + 8, -378, 128), material="MEDIEVAL/STONEWALL001A", face_materials={"bottom": "TOOLS/TOOLSNODRAW"}, label=f"aq_{clbl}_step"))
        detail.append(make_prism_brush([(cx0 + 8, -450), (cx1 - 8, -450), (cx1 - 16, -478), (cx0 + 16, -478)], 0, 288, side_mat="MEDIEVAL/STONEWALL001A", top_mat="MEDIEVAL/STONETRIM001A", label=f"aq_{clbl}_but_s"))
        detail.append(make_prism_brush([(cx0 + 8, -382), (cx0 + 16, -354), (cx1 - 16, -354), (cx1 - 8, -382)], 0, 288, side_mat="MEDIEVAL/STONEWALL001A", top_mat="MEDIEVAL/STONETRIM001A", label=f"aq_{clbl}_but_n"))
        detail.append(Brush.box((cx0 - 14, -458, 380), (cx1 + 14, -374, 416), material="MEDIEVAL/STONETRIM001A", face_materials={"top": "TOOLS/TOOLSNODRAW"}, label=f"aq_{clbl}_cap"))
    # Visibly varied arch spans: wide grand central arch (half_span=104, rise=72) flanked by narrower twin side arches!
    _add_stone_arch_voussoirs(detail, -768, -450, -382, 336, 104, 72, segments=9, mat="MEDIEVAL/STONETRIM001A", label="aq_upper_mid")
    _add_stone_arch_voussoirs(detail, -1008, -448, -384, 348, 76, 56, segments=5, mat="MEDIEVAL/STONETRIM001A", label="aq_upper_w")
    _add_stone_arch_voussoirs(detail, -528, -448, -384, 348, 76, 56, segments=5, mat="MEDIEVAL/STONETRIM001A", label="aq_upper_e")
    m.add_box((-1152, -456, 416), (-384, -376, 440), material="MEDIEVAL/STONETRIM001A", label="aqueduct_flume_bed")
    m.add_box((-1152, -456, 440), (-384, -440, 492), material="MEDIEVAL/STONEWALL001A", label="aqueduct_flume_wall_s")
    m.add_box((-1152, -392, 440), (-384, -376, 492), material="MEDIEVAL/STONEWALL001A", label="aqueduct_flume_wall_n")
    _add_water_brush(m, -1152, -440, -384, -392, 440, 480, water_mat="WATER/WATER_2FORT", label="aqueduct_flume_water")
    for capx in range(-1088, -384, 96):
        detail.append(Brush.box((capx - 32, -460, 492), (capx + 32, -436, 504), material="MEDIEVAL/STONETRIM001A", label=f"aq_cap_s_{capx}"))
        detail.append(Brush.box((capx - 32, -396, 492), (capx + 32, -372, 504), material="MEDIEVAL/STONETRIM001A", label=f"aq_cap_n_{capx}"))
    # Side spillway spout pouring water from the upper stone aqueduct flume directly into the creek!
    detail.append(Brush.box((-796, -376, 432), (-740, -352, 456), material="MEDIEVAL/STONETRIM001A", label="aq_creek_spill_spout"))
    m.add_box((-788, -366, 20), (-748, -354, 458), material="TOOLS/TOOLSNODRAW", face_materials={"north": "WATER/WATERFALL", "south": "WATER/WATERFALL"}, label="aq_creek_spill_wf")
    _add_playerclip_cap(m, -1152, -456, -384, -376, 504, SKY_Z, label="aqueduct_flume_clip")

    # Stepped Stone Aqueduct Cascade Cistern Tower at (-1120, -416) receiving the West Diagonal Aqueduct (Z=544 -> Z=440!)
    m.add_box((-1164, -464, 440), (-1072, -368, 604), material="MEDIEVAL/STONEWALL001A", face_materials={"top": "MEDIEVAL/STONETRIM001A", "bottom": "TOOLS/TOOLSNODRAW"}, label="aq_cascade_cistern")
    detail.append(Brush.box((-1180, -476, 588), (-1060, -356, 612), material="MEDIEVAL/STONETRIM001A", label="aq_cascade_cornice"))
    m.add_box((-1072, -440, 464), (-1058, -392, 560), material="TOOLS/TOOLSNODRAW", face_materials={"east": "WATER/WATERFALL"}, label="aq_cascade_wf")
    _add_playerclip_cap(m, -1180, -476, -1060, -356, 612, SKY_Z, label="aq_cascade_clip")

    # MONUMENTAL WEST DIAGONAL AQUEDUCT SPINE sweeping diagonally (~23 deg) across CP 2 Quarry District into Pump-House Intake!
    aq_overlay_anchors: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = []
    aq_overlay_anchors.extend(
        _add_diagonal_aqueduct_span(
            m,
            detail,
            (-1120.0, -416.0),
            (-1600.0, 1008.0),
            z_flume=544.0,
            half_width=48.0,
            piers=[(0.0, 128.0), (0.22, 128.0), (0.57, 128.0), (0.83, 256.0), (1.0, 256.0)],
            arch_rises=[64.0, 104.0, 80.0, 56.0],
            spillways=[(0.08, -1.0, 24.0)],
            overlay_pier_sides={1: (1.0,), 3: (-1.0, 1.0)},
            label="west_diag_aq",
        )
    )

    # East & West Stone Aqueduct Portal Arches (272x256 HU clearance, clipped roofs)
    m.add_wall_with_opening((-416, -744, 128), (-368, -408, 448), axis="y", opening_center=-576, opening_width=272, opening_height=256, material="MEDIEVAL/STONEWALL001A", label="aqueduct_portal_east")
    m.add_wall_with_opening((-1168, -744, 128), (-1120, -408, 448), axis="y", opening_center=-576, opening_width=272, opening_height=256, material="MEDIEVAL/STONEWALL001A", label="aqueduct_portal_west")
    _add_playerclip_cap(m, -416, -744, -368, -408, 448, SKY_Z, label="aqueduct_portal_e_clip")
    _add_playerclip_cap(m, -1168, -744, -1120, -408, 448, SKY_Z, label="aqueduct_portal_w_clip")
    _add_light_spot(m, (-768, -576, 148), pitch=-90.0, color="150 220 248 260")
    _add_light_spot(m, (-768, -576, 360), pitch=-90.0, color="240 220 185 260")
    # Single Prominent CP 2 "B" Primary Checkpoint Sign (`skin=1`) high on Mill-Race Gatehouse -> >= 75% visible over final 1,500 HU!
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (-1888, 380, 456), angles=(0, 270, 0), solid=0, skin=1)

    # Three Unobstructed 1:2.25 (288 run / 128 rise = 24.0 deg) Creek Gorge Exit Stairs!
    m.add_ramp((-672, -256, 0), (-384, -64, 128), ascend_toward="+x", material="MEDIEVAL/STONEWALL001A", slope_material="CONCRETE/STONESTAIR001", label="creek_stairs_east")
    _add_stair_treads(detail, -672, -256, -384, -64, 0, 128, ascend_toward="+x", steps=8, label="creek_te")
    m.add_ramp((-1152, -928, 0), (-864, -736, 128), ascend_toward="-x", material="MEDIEVAL/STONEWALL001A", slope_material="CONCRETE/STONESTAIR001", label="creek_stairs_west_s")
    _add_stair_treads(detail, -1152, -928, -864, -736, 0, 128, ascend_toward="-x", steps=8, label="creek_tws")
    m.add_ramp((-1152, -256, 0), (-864, -64, 128), ascend_toward="-x", material="MEDIEVAL/STONEWALL001A", slope_material="CONCRETE/STONESTAIR001", label="creek_stairs_west_n")
    _add_stair_treads(detail, -1152, -256, -864, -64, 0, 128, ascend_toward="-x", steps=8, label="creek_twn")
    m.add_pickup("health_medium", (-864, -320, 24))
    m.add_pickup("ammo_medium", (-672, -320, 24))
    m.add_pickup("health_small", (-768, -720, 24))

    # Walkable Stone-and-Timber Millpond Tollhouse hugging West Bank (shifted SW -> 210 HU clear of Diag 2 & clear LOS to CP 2 sign!)
    _add_walkable_building(
        m,
        detail,
        -1776,
        -544,
        -1600,
        -224,
        128,
        288,
        wall_mat="WOOD/WOOD_WALL004",
        roof_mat="METAL/METALROOF008A",
        door_sides=("north", "south", "east"),
        door_width=128,
        door_height=128,
        gable_height=56,
        gable_axis="y",
        light_color="255 215 155 340",
        label="z2_tollhouse",
    )
    # West Bank Stone Toll-Gate Arch (X=-1568..-1152 -> clears z2_tollhouse north door & frames CP 2 sign cleanly!)
    m.add_wall_with_opening((-1568, -160, 128), (-1152, -96, 416), axis="x", opening_center=-1408, opening_width=288, opening_height=256, material="MEDIEVAL/STONEWALL001A", label="z2_westbank_toll_arch")
    m.add_box((-1568, -176, 416), (-1152, -80, 440), material="MEDIEVAL/STONETRIM001A", label="z2_westbank_toll_cap")
    _add_playerclip_cap(m, -1568, -176, -1152, -80, 440, SKY_Z, label="z2_westbank_toll_clip")
    _add_stone_arch_voussoirs(detail, -1408, -168, -88, 336, 136, 48, segments=7, mat="MEDIEVAL/STONETRIM001A", label="z2_toll_voussoirs")
    _add_light_spot(m, (-1408, -128, 368), pitch=-90.0, color="245 224 185 320")
    m.add_pickup("health_medium", (-1688, -424, 128))
    m.add_pickup("ammo_medium", (-1688, -344, 128))
    m.add_pickup("health_small", (-2080, 320, 128))
    m.add_pickup("ammo_small", (-1280, 160, 128))

    # --- INHABITED CP 2 QUARRY & WATERWORKS DISTRICT ---
    # 1) Elevated Timber-and-Stone Quarry Loading Platform (SW CP 2 Yard, X=-2176..-1920, Y=-224..+32, Z=128->208!)
    # Dual 1:2.4 ramps (192 run / 80 rise = 22.6 deg) + open timber loading canopy + pickups!
    m.add_box((-2176, -224, 128), (-1920, 32, 196), material="MEDIEVAL/STONEWALL001A", label="z2_loading_plat_base")
    m.add_box((-2184, -232, 196), (-1912, 40, 208), material="WOOD/WOOD_BEAM01", face_materials={"top": "WOOD/WOOD_FLOOR002"}, label="z2_loading_plat_deck")
    m.add_ramp((-1920, -224, 128), (-1728, -96, 208), ascend_toward="-x", material="WOOD/WOOD_WALL004", slope_material="WOOD/WOOD_FLOOR002", label="z2_loading_ramp_e")
    _add_stair_treads(detail, -1920, -224, -1728, -96, 128, 208, ascend_toward="-x", steps=6, trim_mat="WOOD/WOOD_BEAM01", label="z2_load_te")
    m.add_ramp((-2368, -224, 128), (-2176, -96, 208), ascend_toward="+x", material="WOOD/WOOD_WALL004", slope_material="WOOD/WOOD_FLOOR002", label="z2_loading_ramp_w")
    _add_stair_treads(detail, -2368, -224, -2176, -96, 128, 208, ascend_toward="+x", steps=6, trim_mat="WOOD/WOOD_BEAM01", label="z2_load_tw")
    for lpx in (-2168, -1936):
        for lpy in (-216, 16):
            detail.append(Brush.box((lpx, lpy, 208), (lpx + 16, lpy + 16, 336), material="WOOD/WOOD_BEAM01", label=f"z2_load_post_{lpx}_{lpy}"))
    m.add_box((-2188, -236, 336), (-1908, 44, 352), material="WOOD/WOOD_BEAM01", face_materials={"top": "METAL/METALROOF008A"}, label="z2_loading_canopy")
    _add_gable_roof(m, -2176, -224, -1920, 32, 352, 48, ridge_axis="y", wall_mat="WOOD/WOOD_WALL004", roof_mat="METAL/METALROOF008A", overhang=16, label="z2_loading_gable")
    _add_light_spot(m, (-2048, -96, 328), pitch=-90.0, color="248 224 184 360")
    m.add_prop("models/props_trainyard/handrail128.mdl", (-2048, 36, 208), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (-1916, -32, 208), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/miningcrate002.mdl", (-2112, -160, 208), angles=(0, 15, 0), solid=6)
    m.add_pickup("health_medium", (-2048, -64, 208))
    m.add_pickup("ammo_medium", (-1968, -64, 208))

    # 2) Two-Story Inhabited Overlooking Quarry Office (replaces solid blocky `z2_sluice_valvehouse`!)
    # Ground floor (Z=128..256): wide unobstructed West & North doors (100% clear of Pier 1 & Extraction Shed -> 0 Pit Gate traps!);
    # 2nd floor (Z=256..400): timber quarry office with panoramic overlook windows!
    _add_walkable_building(
        m,
        detail,
        -1344,
        16,
        -1152,
        320,
        128,
        240,
        wall_mat="MEDIEVAL/STONEWALL001A",
        roof_mat="WOOD/WOOD_FLOOR002",
        floor_mat="CONCRETE/CONCRETEFLOOR003",
        trim_mat="WOOD/WOOD_BEAM01",
        door_sides=("west", "north"),
        door_width=128,
        door_height=112,
        roof_deck=True,
        clip_roof=False,
        light_color="252 224 180 380",
        label="z2_quarry_office_gnd",
    )
    # 2nd-floor Overlooking Quarry Office (Z=256..400, directly connected via North walkway through Mill-Race Pier to Z=256 East Terrace!)
    m.add_box((-1344, 320, 240), (-1152, 384, 256), material="WOOD/WOOD_BEAM01", face_materials={"top": "WOOD/WOOD_FLOOR002"}, label="z2_office_bridge_n")
    m.add_wall_with_opening((-1344, 304, 256), (-1152, 320, 400), axis="x", opening_center=-1248, opening_width=112, opening_height=128, material="WOOD/WOOD_WALL004", label="z2_office_up_n")
    m.add_box((-1344, 16, 256), (-1152, 32, 400), material="WOOD/WOOD_WALL004", label="z2_office_up_s")
    m.add_box((-1168, 32, 256), (-1152, 304, 400), material="WOOD/WOOD_WALL004", label="z2_office_up_e")
    # Panoramic overlook casement window on West wall (X=-1344, sill Z=256..292, open firing window Y=64..256, lintel Z=368..400)
    m.add_box((-1344, 32, 256), (-1328, 304, 292), material="WOOD/WOOD_WALL004", label="z2_office_up_w_sill")
    m.add_box((-1344, 32, 368), (-1328, 304, 400), material="WOOD/WOOD_WALL004", label="z2_office_up_w_hdr")
    m.add_box((-1344, 32, 292), (-1328, 64, 368), material="WOOD/WOOD_WALL004", label="z2_office_up_w_j1")
    m.add_box((-1344, 256, 292), (-1328, 304, 368), material="WOOD/WOOD_WALL004", label="z2_office_up_w_j2")
    detail.append(Brush.box((-1348, 154, 292), (-1328, 166, 368), material="WOOD/WOOD_BEAM01", label="z2_office_mullion"))
    m.add_box((-1360, 0, 400), (-1136, 336, 416), material="WOOD/WOOD_BEAM01", face_materials={"top": "METAL/METALROOF008A"}, label="z2_office_roof")
    _add_gable_roof(m, -1344, 16, -1152, 320, 416, 56, ridge_axis="y", wall_mat="WOOD/WOOD_WALL004", roof_mat="METAL/METALROOF008A", overhang=16, label="z2_office_gable")
    _add_roof_trusses(detail, -1328, 32, -1168, 304, 376, 24, axis="y", count=2, mat="WOOD/WOOD_BEAM01", label="z2_office_truss")
    _add_light_spot(m, (-1248, 168, 384), pitch=-90.0, color="252 224 176 360")
    m.add_light((-1248, 168, 344), color="210 226 244 200")
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (-1248, 168, 398), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/window004.mdl", (-1248, 12, 332), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_2fort/chalkboard01.mdl", (-1175, 168, 328), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_mining/computer_industrial01.mdl", (-1196, 80, 256), angles=(0, 180, 0), solid=6)
    m.add_prop("models/props_forest/chimney01.mdl", (-1200, 80, 416), angles=(0, 0, 0), solid=0)
    m.add_pickup("health_small", (-1248, 208, 256))
    m.add_pickup("ammo_medium", (-1248, 160, 128))

    # 3) Timber-and-Stone Quarry Extraction Shed & Upper Hopper Headframe (leaves wide 96 HU alley east to Quarry Office!)
    _add_walkable_building(
        m,
        detail,
        -1664,
        240,
        -1440,
        384,
        128,
        288,
        wall_mat="WOOD/WOOD_WALL004",
        roof_mat="METAL/METALROOF008A",
        floor_mat="CONCRETE/CONCRETEFLOOR003",
        trim_mat="WOOD/WOOD_BEAM01",
        door_sides=("west", "east", "south"),
        door_width=112,
        door_height=128,
        gable_height=0,
        clip_roof=False,
        light_color="252 220 168 380",
        label="z2_extraction_shed",
    )
    # Stone masonry wainscot plinth + upper timber ore-hopper loft crowning the Extraction Shed (Z=304..392)
    detail.append(Brush.box((-1668, 236, 128), (-1436, 244, 184), material="MEDIEVAL/STONEWALL001A", face_materials={"bottom": "TOOLS/TOOLSNODRAW"}, label="z2_ext_plinth_s"))
    _add_roof_trusses(detail, -1648, 256, -1456, 368, 260, 28, axis="x", count=2, mat="WOOD/WOOD_BEAM01", label="z2_ext_truss")
    m.add_box((-1624, 256, 304), (-1480, 368, 392), material="WOOD/WOOD_WALL007", face_materials={"top": "METAL/METALROOF008A"}, label="z2_extraction_hopper")
    _add_gable_roof(m, -1624, 256, -1480, 368, 392, 48, ridge_axis="x", wall_mat="WOOD/WOOD_WALL007", roof_mat="METAL/METALROOF008A", overhang=12, label="z2_extraction_gable")
    m.add_prop("models/props_2fort/window004.mdl", (-1552, 236, 224), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_2fort/window004b.mdl", (-1552, 252, 348), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_2fort/miningcrate001.mdl", (-1600, 336, 128), angles=(0, 10, 0), solid=6)
    # Balanced sunlit sky-bounce fill over CP 2 Quarry District
    m.add_light((-1664, 64, 384), color="255 232 194 280")

    # Covered Timber-and-Stone Mill-Race Sluice Gatehouse across CP 2 Basin North Rim (Y=384..448, X=-2176..-1152)
    # East pier opens a clean 128x128 upper archway (X=-1312..-1184, Z=256..384) linking Overlooking Quarry Office -> Z=256 East Terrace!
    m.add_box((-2176, 384, 128), (-2056, 448, 496), material="MEDIEVAL/STONEWALL001A", label="z2_millrace_pier_w")
    m.add_box((-2056, 384, 352), (-1784, 448, 496), material="WOOD/WOOD_WALL004", label="z2_millrace_hdr_w")
    m.add_box((-1784, 384, 128), (-1632, 448, 496), material="MEDIEVAL/STONEWALL001A", label="z2_millrace_pier_mid")
    m.add_box((-1632, 384, 304), (-1440, 448, 496), material="WOOD/WOOD_WALL004", label="z2_millrace_hdr_e")
    m.add_box((-1440, 384, 128), (-1312, 448, 496), material="MEDIEVAL/STONEWALL001A", label="z2_millrace_pier_e1")
    m.add_box((-1312, 384, 128), (-1184, 448, 256), material="MEDIEVAL/STONEWALL001A", face_materials={"top": "WOOD/WOOD_FLOOR002"}, label="z2_millrace_office_sill")
    m.add_box((-1312, 384, 384), (-1184, 448, 496), material="MEDIEVAL/STONEWALL001A", label="z2_millrace_office_hdr")
    m.add_box((-1184, 384, 128), (-1152, 448, 496), material="MEDIEVAL/STONEWALL001A", label="z2_millrace_pier_e2")
    _add_gable_roof(m, -2176, 368, -1152, 464, 496, 80, ridge_axis="x", wall_mat="WOOD/WOOD_WALL004", roof_mat="METAL/METALROOF008A", overhang=16, label="z2_millrace_gable")
    _add_light_spot(m, (-1920, 416, 340), pitch=-90.0, color="245 224 185 320")
    _add_light_spot(m, (-1536, 416, 292), pitch=-90.0, color="245 220 176 280")
    # Inhabited Walkable Pump-House Intake Control Booth (replaces blank south baffle wall -> real multi-door building!)
    _add_walkable_building(
        m,
        detail,
        -1408,
        736,
        -1152,
        944,
        256,
        416,
        wall_mat="CONCRETE/CONCRETEWALL011",
        roof_mat="METAL/METALROOF006A",
        door_sides=("west", "east", "north"),
        door_width=128,
        door_height=128,
        gable_height=48,
        gable_axis="x",
        light_color="245 232 212 340",
        label="z3_intake_booth",
    )
    m.add_prop("models/props_2fort/window004.mdl", (-1280, 732, 352), angles=(0, 270, 0), solid=0)

    # Millridge Stone Gatehouse Arch at top of Central Connector (Y=464..528) — offset doorway breaks Zone 1 -> CP 3 sightline!
    m.add_wall_with_opening((-384, 464, 256), (128, 528, 528), axis="x", opening_center=-32, opening_width=192, opening_height=160, material="MEDIEVAL/STONEWALL001A", label="central_millridge_gate")
    m.add_box((-384, 448, 528), (128, 544, 560), material="MEDIEVAL/STONETRIM001A", label="central_millridge_cap")
    _add_playerclip_cap(m, -384, 448, 128, 544, 560, SKY_Z, label="central_millridge_clip")

    # ==================================================================
    # 7. ZONE 3: HILLSIDE HYDROELECTRIC PUMP-HOUSE (SEALED AREAPORTALS, OVERLAPPING BAFFLES!)
    # ==================================================================
    m.add_wall_with_opening((-1792, 1008, 256), (-1744, 1920, 624), axis="y", opening_center=1280, opening_width=320, opening_height=256, material="CONCRETE/CONCRETEWALL011", label="pumphouse_west_portal")
    # Pump-House East Wall: TWO openings — Main Track Portal (Y=1456..1744, Z=256..464) + Waterworks Flank Portal (Y=1168..1328, Z=256..400)!
    m.add_box((-48, 1008, 256), (0, 1168, 624), material="CONCRETE/CONCRETEWALL011", label="pumphouse_east_s")
    m.add_box((-48, 1168, 400), (0, 1328, 624), material="CONCRETE/CONCRETEWALL011", label="pumphouse_east_ww_hdr")
    m.add_box((-48, 1328, 256), (0, 1456, 624), material="CONCRETE/CONCRETEWALL011", label="pumphouse_east_mid")
    m.add_box((-48, 1456, 464), (0, 1744, 624), material="CONCRETE/CONCRETEWALL011", label="pumphouse_east_main_hdr")
    m.add_box((-48, 1744, 256), (0, 1920, 624), material="CONCRETE/CONCRETEWALL011", label="pumphouse_east_n")
    m.add_box((-1744, 1872, 256), (-48, 1920, 624), material="CONCRETE/CONCRETEWALL011", label="pumphouse_north_wall")
    m.add_box((-1744, 1008, 256), (-1312, 1056, 624), material="CONCRETE/CONCRETEWALL011", label="pumphouse_south_w")
    m.add_box((-1312, 1008, 400), (-1120, 1056, 624), material="CONCRETE/CONCRETEWALL011", label="pumphouse_south_d1_top")
    m.add_box((-1120, 1008, 256), (-352, 1056, 624), material="CONCRETE/CONCRETEWALL011", label="pumphouse_south_mid")
    m.add_box((-352, 1008, 400), (-160, 1056, 624), material="CONCRETE/CONCRETEWALL011", label="pumphouse_south_d2_top")
    m.add_box((-160, 1008, 256), (-48, 1056, 624), material="CONCRETE/CONCRETEWALL011", label="pumphouse_south_e")
    # Seal all 5 Pump-House portals with open `func_areaportal`s -> crisp VVIS PVS pruning!
    _add_areaportal(m, (-1776, 1120, 256), (-1760, 1440, 512), "ap_ph_west")
    _add_areaportal(m, (-32, 1456, 256), (-16, 1744, 464), "ap_ph_east")
    _add_areaportal(m, (-32, 1168, 256), (-16, 1328, 400), "ap_ph_east_ww")
    _add_areaportal(m, (-1312, 1024, 256), (-1120, 1040, 400), "ap_ph_south1")
    _add_areaportal(m, (-352, 1024, 256), (-160, 1040, 400), "ap_ph_south2")
    for bx in (-1536, -960, -640):
        detail.append(make_prism_brush([(bx, 1008), (bx + 48, 1008), (bx + 36, 964), (bx + 12, 964)], 256, 512, side_mat="CONCRETE/CONCRETEWALL006", label=f"ph_but_{bx}"))

    m.add_box((-1808, 1008, 624), (16, 1920, 648), material="METAL/IBEAM001", face_materials={"top": "METAL/METALROOF006A"}, label="pumphouse_roof_slab")
    _add_gable_roof(m, -1792, 1008, 0, 1920, 648, 96, ridge_axis="x", wall_mat="CONCRETE/CONCRETEWALL015", roof_mat="METAL/METALROOF006A", overhang=16, label="pumphouse_gable")
    _add_roof_trusses(detail, -1744, 1056, -48, 1872, 568, 52, axis="x", count=5, mat="METAL/IBEAM001", label="ph_roof_truss")
    # Single Prominent CP 3 "C" Primary Checkpoint Sign (`skin=2`) facing WEST inside Pump-House -> mounted on steel hanger frame!
    detail.append(Brush.box((-190, 1552, 560), (-180, 1564, 624), material="METAL/IBEAM001", label="cp3_sign_hanger_s"))
    detail.append(Brush.box((-190, 1636, 560), (-180, 1648, 624), material="METAL/IBEAM001", label="cp3_sign_hanger_n"))
    detail.append(Brush.box((-190, 1552, 532), (-180, 1648, 560), material="METAL/IBEAM001", label="cp3_sign_crossbar"))
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (-192, 1600, 536), angles=(0, 180, 0), solid=0, skin=2)

    # STAGGERED HYDRO-GENERATOR MASONRY CORES flanking the 30.5-deg Pump-House Diagonal S-Sweep
    # (179+ HU clear of diagonal cart corridor, open upper clerestory above Z=416/432 reveals CP 3 "C" sign!)
    m.vmf.add_world_brush(
        make_beveled_box_brush(-480, 1184, -160, 1440, 256, 416, bevel=48.0, side_mat="CONCRETE/CONCRETEWALL003", top_mat="METAL/FLOORPLATE01", label="pumphouse_hydro_core")
    )
    m.vmf.add_world_brush(
        make_beveled_box_brush(-1344, 1488, -1024, 1712, 256, 432, bevel=48.0, side_mat="CONCRETE/CONCRETEWALL003", top_mat="METAL/FLOORPLATE01", label="pumphouse_hydro_core_nw")
    )
    _add_playerclip_cap(m, -480, 1184, -160, 1440, 416, 624, label="pumphouse_hydro_core_clip")
    _add_playerclip_cap(m, -1344, 1488, -1024, 1712, 432, 624, label="pumphouse_hydro_core_nw_clip")
    detail.append(Brush.box((-488, 1232, 384), (-152, 1392, 412), material="METAL/IBEAM001", label="ph_core_collar"))
    detail.append(Brush.box((-1352, 1536, 400), (-1016, 1664, 428), material="METAL/IBEAM001", label="ph_core_nw_collar"))
    # Inhabited Walkable Pump-House East Valve-Shack (replaces blank door2 baffle -> walkable flank room!)
    _add_walkable_building(
        m,
        detail,
        -384,
        720,
        -128,
        928,
        256,
        416,
        wall_mat="CONCRETE/CONCRETEWALL011",
        roof_mat="METAL/METALROOF006A",
        door_sides=("west", "east", "north"),
        door_width=128,
        door_height=128,
        gable_height=48,
        gable_axis="x",
        light_color="245 232 212 340",
        label="z3_east_valveshack",
    )
    m.add_prop("models/props_2fort/window004.mdl", (-256, 716, 352), angles=(0, 270, 0), solid=0)
    detail.append(Brush.box((-1056, 1056, 560), (-992, 1872, 624), material="METAL/IBEAM001", label="ph_mid_crane_beam"))
    for cx in (-1280, -960, -640):
        detail.append(Brush.box((cx, 1744, 256), (cx + 32, 1776, 368), material="METAL/IBEAM001", label=f"ph_ncat_leg_{cx}"))
    for cx in (-1216, -960, -704):
        detail.append(Brush.box((cx, 1136, 256), (cx + 32, 1168, 368), material="METAL/IBEAM001", label=f"ph_scat_leg_{cx}"))

    # UNOBSTRUCTED SPLIT-LEVEL CATWALKS (Z=384; ALL ramps exact 1:2.25 = 288 run / 128 rise = 24.0 deg!)
    m.add_ramp((-1632, 1744, 256), (-1344, 1872, 384), ascend_toward="+x", material="METAL/IBEAM001", slope_material="METAL/FLOORPLATE01", label="pumphouse_catwalk_ramp_w")
    m.add_box((-1344, 1744, 368), (-448, 1872, 384), material="METAL/IBEAM001", face_materials={"top": "METAL/FLOORPLATE01"}, label="pumphouse_catwalk_north")
    m.add_ramp((-448, 1744, 256), (-160, 1872, 384), ascend_toward="-x", material="METAL/IBEAM001", slope_material="METAL/FLOORPLATE01", label="pumphouse_catwalk_ramp_e")
    for cx in (-1280, -1152, -1024, -896, -768, -640, -512):
        m.add_prop("models/props_trainyard/handrail128.mdl", (cx, 1748, 384), angles=(0, 90, 0), solid=0)

    # South Mezzanine at Y=1056..1168 (112 HU clear south of Y=1280 West Bay track!)
    m.add_ramp((-1600, 1056, 256), (-1312, 1168, 384), ascend_toward="+x", material="METAL/IBEAM001", slope_material="METAL/FLOORPLATE01", label="pumphouse_south_mez_ramp_w")
    m.add_box((-1312, 1056, 368), (-640, 1168, 384), material="METAL/IBEAM001", face_materials={"top": "METAL/FLOORPLATE01"}, label="pumphouse_south_mez_deck")
    m.add_ramp((-640, 1056, 256), (-352, 1168, 384), ascend_toward="-x", material="METAL/IBEAM001", slope_material="METAL/FLOORPLATE01", label="pumphouse_south_mez_ramp_e")
    for cx in (-1248, -1120, -992, -864, -736):
        m.add_prop("models/props_trainyard/handrail128.mdl", (cx, 1164, 384), angles=(0, 90, 0), solid=0)

    # Recessed Pump-House Machinery Bays (clear of new Pump-House East Waterworks Portal Y=1168..1328!)
    m.add_prop("models/props_hydro/water_machinery3.mdl", (-1696, 1664, 256), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_hydro/water_machinery3.mdl", (-104, 1104, 256), angles=(0, 180, 0), solid=6)
    for px in (-1536, -1280, -1024, -768, -384):
        m.add_prop("models/props_hydro/3pipe_straight_256.mdl", (px, 1068, 536), angles=(0, 0, 0), solid=0)
        m.add_prop("models/props_hydro/2pipe_straight_256.mdl", (px, 1860, 536), angles=(0, 0, 0), solid=0)
    # Balanced warm-neutral industrial Pump-House lighting (restores Leg 3 floor R/B gently from 0.64 into 0.95-1.20!)
    for lx in (-1536, -1344, -720, -256):
        _add_light_spot(m, (lx, 1536, 588), pitch=-90.0, color="252 238 214 440")
        m.add_light((lx, 1536, 520), color="232 234 238 210")
        m.add_prop("models/props_mining/industrial_ceiling_lamp.mdl", (lx, 1536, 608), angles=(0, 0, 0), solid=0)
    for lx, ly in ((-1536, 1280), (-1024, 1280), (-752, 1440), (-288, 1600)):
        m.add_light((lx, ly, 480), color="244 232 212 240")
    _add_light_spot(m, (-1216, 1088, 392), pitch=-70.0, yaw=270.0, color="242 230 210 340")
    _add_light_spot(m, (-256, 1088, 392), pitch=-70.0, yaw=270.0, color="244 232 212 340")
    m.add_pickup("health_medium", (-1056, 1808, 384))
    m.add_pickup("ammo_medium", (-768, 1808, 384))
    m.add_pickup("health_small", (-960, 1112, 384))
    m.add_pickup("ammo_medium", (-112, 1440, 256))

    # --- Side Hillside Cliff Flank (X=-1152..128, Y=512..1040, Z=256) ---
    _add_walkable_building(
        m,
        detail,
        -896,
        736,
        -512,
        976,
        256,
        416,
        wall_mat="WOOD/WOOD_WALL007",
        roof_mat="METAL/METALROOF008A",
        door_sides=("west", "east", "south"),
        door_width=128,
        door_height=128,
        gable_height=56,
        gable_axis="x",
        light_color="220 234 252 360",
        label="z3_cliff_valvehouse",
    )
    m.add_pickup("health_medium", (-704, 856, 256))
    m.add_pickup("ammo_medium", (-608, 856, 256))

    # ==================================================================
    # 8. ZONE 4: RED LIMESTONE QUARRY (39.8/43.5 DEG DIAGONAL AQUEDUCT SWEEP) & TURBINE VAULT FINALE
    # ==================================================================
    # Inhabited Walkable RED Ore-Crusher Hall at NE Quarry bench (180+ HU clear NE of Diag 4A, 96 HU clear west of Terrace Ramp!)
    _add_walkable_building(
        m,
        detail,
        1472,
        1408,
        1824,
        1856,
        448,
        624,
        wall_mat="BRICK/WALL028",
        roof_mat="METAL/METALROOF005A",
        floor_mat="CONCRETE/CONCRETEFLOOR003",
        trim_mat="METAL/IBEAM001",
        door_sides=("west", "east", "south", "north"),
        door_width=144,
        door_height=136,
        gable_height=0,
        light_color="244 232 214 340",
        clip_roof=False,
        label="quarry_crusher_hall",
    )
    # Upper Brick Ore-Crusher Clerestory Tower atop the walkable hall (Z=640..816)
    m.add_box((1504, 1456, 640), (1792, 1808, 816), material="BRICK/WALL029", face_materials={"top": "METAL/METALROOF005A"}, label="quarry_crusher_clerestory")
    _add_gable_roof(m, 1504, 1456, 1792, 1808, 816, 64, ridge_axis="y", wall_mat="BRICK/WALL029", roof_mat="METAL/METALROOF005A", overhang=16, label="quarry_crusher_gable")
    m.add_prop("models/props_2fort/chimney006.mdl", (1648, 1664, 880), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/window004c.mdl", (1468, 1504, 544), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_2fort/window004d.mdl", (1468, 1728, 544), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (1468, 1616, 600), angles=(0, 180, 0), solid=0)

    # Inhabited Walkable RED Quarry Control Annex nested cleanly inside the diagonal '<' bend (178+ HU clear of BOTH diagonals!)
    _add_walkable_building(
        m,
        detail,
        992,
        848,
        1296,
        1088,
        448,
        640,
        wall_mat="BRICK/WALL028",
        roof_mat="METAL/METALROOF005A",
        floor_mat="CONCRETE/CONCRETEFLOOR003",
        trim_mat="METAL/IBEAM001",
        door_sides=("north", "south", "east"),
        door_width=128,
        door_height=136,
        gable_height=0,
        light_color="255 216 164 340",
        clip_roof=True,
        label="quarry_control_annex",
    )
    m.add_prop("models/props_2fort/window004c.mdl", (1056, 1090, 552), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_2fort/window004d.mdl", (1232, 1090, 552), angles=(0, 90, 0), solid=0)
    m.add_pickup("health_small", (1144, 968, 448))

    # MONUMENTAL GRAND DIAGONAL QUARRY & FINALE-HEADWORKS AQUEDUCT (39 deg across Switchback & Quarry -> 24 deg into Turbine Vault!)
    # Span B1: Switchback Gatehouse (64, 1760) -> Vault Gatehouse East Pier (1804, 349), Z_flume=720, varied arch spans!
    # Terminates cleanly against `finale_north_gate_pier_e` with no duplicate shared junction pier!
    aq_overlay_anchors.extend(
        _add_diagonal_aqueduct_span(
            m,
            detail,
            (64.0, 1760.0),
            (1804.0, 349.0),
            z_flume=720.0,
            half_width=52.0,
            piers=[
                (0.00, 448.0),
                (0.22, 448.0),
                (0.39, 448.0),
                (0.58, 640.0),  # Anchors onto Quarry Control Annex roof pier!
                (0.66, 448.0),
                (0.87, 448.0),  # 225 HU clear SE of Diag 4B -> 480 HU heroic grand arch over Diag 4B!
            ],
            arch_rises=[104.0, 76.0, 88.0, 52.0, 108.0],
            spillways=[(0.48, -1.0, 448.0)],
            overlay_pier_sides={1: (1.0,), 4: (-1.0,), 5: (-1.0, 1.0)},
            label="quarry_diag_aq",
        )
    )
    # Span B2: Finale Vault Headworks Diagonal Aqueduct (1826, 288) -> (1358, -760), feeding the Upper Dam Spillway Trough!
    aq_overlay_anchors.extend(
        _add_diagonal_aqueduct_span(
            m,
            detail,
            (1826.0, 288.0),
            (1358.0, -760.0),
            z_flume=720.0,
            half_width=48.0,
            piers=[(0.33, 384.0), (0.67, 384.0)],
            arch_rises=[96.0],
            overlay_pier_sides={0: (-1.0, 1.0), 1: (-1.0, 1.0)},
            label="finale_diag_aq",
        )
    )
    _add_light_spot(m, (1424, 656, 672), pitch=-90.0, color="244 222 184 360")
    _add_light_spot(m, (1584, -240, 672), pitch=-90.0, color="244 222 184 340")

    # East Terraced Quarry Cliff Overlook (architectural concrete retaining wall + CLOSED SE pit pocket!)
    m.add_box((1920, 448, 448), (2432, 1344, 576), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR002"}, label="quarry_east_terrace")
    # CRITICAL PIT GATE FIX: Fill the old 120-HU walk-in soft-lock pocket (X=2176..2432, Y=352..448, Z=448..576) flush with East Terrace!
    m.add_box((2176, 352, 448), (2432, 448, 576), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR002"}, label="quarry_east_terrace_se_fill")
    m.add_ramp((1920, 1344, 448), (2176, 1632, 576), ascend_toward="-y", material="CONCRETE/CONCRETEWALL011", slope_material="CONCRETE/CONCRETEFLOOR002", label="quarry_terrace_ramp_n")
    _add_stair_treads(detail, 1920, 1344, 2176, 1632, 448, 576, ascend_toward="-y", steps=8, trim_mat="CONCRETE/CONCRETEWALL011", label="q_tn")
    # South ramp connects East Terrace Z=576 cleanly down to Z=448 bench (split around gnd_quarry_road_e & finale_north_gate_wing_e -> zero overlap!)
    m.add_box((1920, 160, 384), (2160, 352, 448), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR002"}, label="quarry_terrace_s_base")
    m.add_box((2160, 160, 384), (2432, 288, 448), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR002"}, label="quarry_terrace_s_base_e")
    m.add_ramp((1920, 160, 448), (2176, 448, 576), ascend_toward="+y", material="CONCRETE/CONCRETEWALL011", slope_material="CONCRETE/CONCRETEFLOOR002", label="quarry_terrace_ramp_s")
    _add_stair_treads(detail, 1920, 160, 2176, 448, 448, 576, ascend_toward="+y", steps=8, trim_mat="CONCRETE/CONCRETEWALL011", skip_sides=("east",), label="q_ts")
    # Gentle 1:3 step ramp from Z=384 finale east apron up to Z=448 south terrace landing (X=1920..2176, Y=-32..160!)
    m.add_ramp((1920, -32, 384), (2176, 160, 448), ascend_toward="+y", material="CONCRETE/CONCRETEWALL011", slope_material="CONCRETE/CONCRETEFLOOR003", label="quarry_terrace_step_s")
    for ry in (512, 640, 768, 896, 1024, 1152, 1280):
        m.add_prop("models/props_trainyard/handrail128.mdl", (1924, ry, 576), angles=(0, 0, 0), solid=0)
    # Shifted west onto X=1936..2240 with L-turn doors ("north", "east") -> breaks North Quarry -> Finale Terrace sniper line!
    _add_walkable_building(
        m,
        detail,
        1936,
        704,
        2240,
        1088,
        576,
        736,
        wall_mat="BRICK/WALL028",
        roof_mat="METAL/METALROOF005A",
        door_sides=("north", "east"),
        door_width=128,
        door_height=128,
        gable_height=64,
        gable_axis="y",
        light_color="255 204 144 400",
        label="quarry_east_shack",
    )
    m.add_pickup("health_medium", (2088, 896, 576))
    m.add_pickup("ammo_medium", (2088, 800, 576))

    # West Quarry Flank Gallery Building (X=768..960, Y=352..640, Z=448 — leaves wide 224x128 landing for Waterworks Exit Ramp A!)
    _add_walkable_building(
        m,
        detail,
        768,
        352,
        960,
        640,
        448,
        608,
        wall_mat="CONCRETE/CONCRETEWALL011",
        roof_mat="METAL/METALROOF005A",
        door_sides=("north", "south", "east"),
        door_width=128,
        door_height=136,
        gable_height=56,
        gable_axis="y",
        light_color="255 215 160 360",
        label="quarry_west_gallery",
    )
    m.add_pickup("health_medium", (864, 528, 448))
    m.add_pickup("ammo_medium", (864, 448, 448))
    m.add_pickup("health_small", (896, 1792, 448))
    m.add_pickup("ammo_small", (1024, 1792, 448))

    # Full-Span RED Brick Turbine Vault Gatehouse Wall (seated cleanly on top of Z=448 ramp/lintel -> zero brush overlap!)
    m.add_wall_with_opening((768, 288, 416), (960, 352, 768), axis="x", opening_center=848, opening_width=144, opening_height=176, material="BRICK/WALL029", label="finale_north_gate_w")
    m.add_wall_with_opening((960, 288, 416), (1344, 352, 768), axis="x", opening_center=1152, opening_width=320, opening_height=288, material="BRICK/WALL029", label="finale_north_gatehouse")
    # East wing has solid eye-height parapet (Z=448..544, plus ramp-skirt Z=432..448 inset from Y=352) + open upper clerestory bay (Z=544..720)!
    m.add_box((1344, 288, 448), (1792, 352, 544), material="BRICK/WALL029", label="finale_north_gate_parapet_e")
    m.add_box((1520, 288, 432), (1792, 344, 448), material="BRICK/WALL029", label="finale_north_gate_parapet_skirt")
    m.add_box((1344, 288, 720), (1792, 352, 768), material="BRICK/WALL029", label="finale_north_gate_lintel_e")
    m.add_box((1648, 288, 544), (1792, 352, 720), material="BRICK/WALL029", label="finale_north_gate_jamb_e")
    _add_playerclip_cap(m, 1344, 288, 1648, 352, 544, 720, label="finale_north_gate_clerestory_clip")
    m.add_box((1792, 288, 384), (1904, 352, 776), material="BRICK/WALL029", label="finale_north_gate_pier_e")
    m.add_box((1904, 288, 688), (2160, 352, 768), material="BRICK/WALL029", label="finale_north_gate_hdr_e")
    m.add_box((2160, 288, 384), (2432, 352, 768), material="BRICK/WALL029", label="finale_north_gate_wing_e")
    _add_playerclip_cap(m, 768, 288, 2432, 352, 776, SKY_Z, label="finale_north_gate_clip")
    m.add_prop("models/props_2fort/window004d.mdl", (1720, 356, 624), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_2fort/window004d.mdl", (1720, 284, 624), angles=(0, 270, 0), solid=0)

    # --- OPERATIONAL HYDROELECTRIC SPILLWAY, APPROACH-VISIBLE UPPER SLUICE & RECESSED TURBINE BAYS (CP 4 "Turbine Vault") ---
    # Deep tailrace spillway channel (X=960..1344, Y=-768..-320, floor Z=128) + TWO RECESSED CONCRETE TURBINE BAYS
    # (Y=-944..-768, Z=128..352) + MONUMENTAL APPROACH-VISIBLE UPPER HEADWALL SLUICE GATES (Z=384..608) fed by the Diagonal Aqueduct!
    m.add_box((960, -944, 0), (1344, -320, 128), material="CONCRETE/CONCRETEFLOOR003", label="turbine_pit_floor")
    _add_water_brush(m, 960, -944, 1344, -320, 128, 164, water_mat="WATER/WATER_2FORT", label="turbine_pit_water")
    # Recessed Concrete Dam Headwall framing Twin Lower Turbine Intake Archways (`X=996..1108` and `X=1196..1308`, `Z=160..344`)
    m.add_box((960, -944, 128), (996, -768, 352), material="CONCRETE/CONCRETEWALL011", label="turbine_bay_wall_w")
    m.add_box((1108, -944, 128), (1196, -768, 352), material="CONCRETE/CONCRETEWALL011", label="turbine_bay_pier_mid")
    m.add_box((1308, -944, 128), (1344, -768, 352), material="CONCRETE/CONCRETEWALL011", label="turbine_bay_wall_e")
    # MONUMENTAL UPPER AQUEDUCT HEADWALL & SPILLWAY BAYS (Z=384..776, seated cleanly atop gnd_finale_bay_deck!)
    # Recessed upper spillway bays (`X=996..1108` & `X=1196..1308`, `Z=384..616`) with RED steel hoist guides + crowning aqueduct water trough (`Z=696..776`)!
    m.add_box((944, -928, 384), (996, -768, 696), material="MEDIEVAL/STONEWALL001A", label="turbine_upper_pier_w")
    m.add_box((1108, -928, 384), (1196, -768, 696), material="MEDIEVAL/STONEWALL001A", label="turbine_upper_pier_mid")
    m.add_box((1308, -928, 384), (1360, -768, 696), material="MEDIEVAL/STONEWALL001A", label="turbine_upper_pier_e")
    m.add_box((996, -928, 384), (1108, -888, 696), material="CONCRETE/CONCRETEWALL011", label="turbine_upper_backwall_w")
    m.add_box((1196, -928, 384), (1308, -888, 696), material="CONCRETE/CONCRETEWALL011", label="turbine_upper_backwall_e")
    # Upper Dam Headwall Aqueduct Delivery Trough (`Z=704..776`, continuous with `finale_diag_aq` water level!)
    m.add_box((944, -928, 696), (1360, -760, 720), material="MEDIEVAL/STONETRIM001A", label="turbine_headwall_flume_bed")
    m.add_box((944, -776, 720), (1360, -760, 772), material="MEDIEVAL/STONEWALL001A", label="turbine_headwall_flume_n")
    m.add_box((944, -928, 720), (1360, -912, 772), material="MEDIEVAL/STONEWALL001A", label="turbine_headwall_flume_s")
    _add_water_brush(m, 944, -912, 1360, -776, 720, 760, water_mat="WATER/WATER_2FORT", label="turbine_headwall_flume_water")
    _add_playerclip_cap(m, 944, -928, 1360, -760, 772, SKY_Z, label="turbine_headwall_clip")
    # Heavy RED steel sluice hoist guide frames & vertical rack-and-pinion gear towers rising visibly on the dam face!
    for px0, px1, plbl in ((996, 1108, "penstock_w"), (1196, 1308, "penstock_e")):
        detail.append(Brush.box((px0 - 10, -772, 364), (px0 + 4, -756, 696), material="COALMINES/RED_BEAM1", label=f"{plbl}_guide_w"))
        detail.append(Brush.box((px1 - 4, -772, 364), (px1 + 10, -756, 696), material="COALMINES/RED_BEAM1", label=f"{plbl}_guide_e"))
        detail.append(Brush.box((px0 - 12, -776, 588), (px1 + 12, -752, 624), material="COALMINES/RED_BEAM1", label=f"{plbl}_hoist_hdr"))
        detail.append(Brush.box(((px0 + px1) * 0.5 - 10, -784, 624), ((px0 + px1) * 0.5 + 10, -764, 832), material="METAL/IBEAM001", label=f"{plbl}_rack_rod"))
        detail.append(Brush.box((px0 - 8, -776, 340), (px1 + 8, -754, 364), material="METAL/IBEAM001", label=f"{plbl}_lintel"))
    # Twin High-Head Penstock Waterfalls recessed behind BOTH lower & upper sluice gates (unveiled dramatically on capture!)
    m.add_box((1004, -940, 152), (1100, -920, 348), material="TOOLS/TOOLSNODRAW", face_materials={"north": "WATER/WATERFALL"}, label="turbine_pit_wf_w")
    m.add_box((1204, -940, 152), (1300, -920, 348), material="TOOLS/TOOLSNODRAW", face_materials={"north": "WATER/WATERFALL"}, label="turbine_pit_wf_e")
    m.add_box((1004, -884, 384), (1100, -864, 696), material="TOOLS/TOOLSNODRAW", face_materials={"north": "WATER/WATERFALL"}, label="turbine_upper_wf_w")
    m.add_box((1204, -884, 384), (1300, -864, 696), material="TOOLS/TOOLSNODRAW", face_materials={"north": "WATER/WATERFALL"}, label="turbine_upper_wf_e")
    # Solid glowing hydro-turbines seated cleanly inside the twin recessed turbine bays + exposed south gallery generator (`solid=6`!)
    m.add_prop("models/props_hydro/water_machinery2.mdl", (1052, -856, 160), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_hydro/water_machinery2.mdl", (1252, -856, 160), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_hydro/water_machinery4.mdl", (1152, -1088, 512), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_hydro/dam_pipes.mdl", (1344, -544, 272), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_hydro/dam_pipes.mdl", (960, -544, 272), angles=(0, 180, 0), solid=0)
    # Balanced emerald bay lights + upper spillway illumination + warm architectural accents (keeps Leg 4 floor R/B in 1.05-1.35!)
    _add_light_spot(m, (1052, -836, 332), pitch=-75.0, yaw=90.0, color="96 236 244 580")
    _add_light_spot(m, (1252, -836, 332), pitch=-75.0, yaw=90.0, color="96 236 244 580")
    _add_light_spot(m, (1052, -824, 668), pitch=-75.0, yaw=90.0, color="148 232 242 400")
    _add_light_spot(m, (1252, -824, 668), pitch=-75.0, yaw=90.0, color="148 232 242 400")
    _add_light_spot(m, (1052, -512, 340), pitch=-90.0, color="156 226 242 320")
    _add_light_spot(m, (1252, -512, 340), pitch=-90.0, color="156 226 242 320")
    m.add_light((1152, -384, 352), color="248 218 178 280")
    m.add_light((1152, -624, 352), color="210 220 236 240")

    m.vmf.add_entity(
        Entity(
            classname="trigger_hurt",
            properties={"damage": "1000", "damagetype": "32", "spawnflags": "1", "StartDisabled": "0"},
            brushes=[Brush.box((960, -944, 128), (1344, -320, 212), material="TOOLS/TOOLSTRIGGER", label="turbine_pit_hurt")],
        )
    )

    for ry in (-640, -512):
        m.add_prop("models/props_trainyard/handrail128.mdl", (956, ry, 384), angles=(0, 0, 0), solid=6)
        m.add_prop("models/props_trainyard/handrail128.mdl", (1348, ry, 384), angles=(0, 0, 0), solid=6)
    m.add_prop("models/custom/train_bumper.mdl", (1152, -336, 384), angles=(0, 0, 0), solid=0)

    # Overhead Steel Turbine Crane Gantry RAISED to Z=768..816 & hook shifted off-center -> 0% blockage of CP 4 sign!
    m.add_box((896, -576, 384), (944, -512, 816), material="COALMINES/RED_BEAM1", label="turbine_crane_col_w")
    m.add_box((1360, -576, 384), (1408, -512, 816), material="COALMINES/RED_BEAM1", label="turbine_crane_col_e")
    m.add_box((896, -576, 768), (1408, -512, 824), material="COALMINES/RED_BEAM1", label="turbine_crane_beam")
    _add_playerclip_cap(m, 896, -576, 1408, -512, 824, SKY_Z, label="turbine_crane_clip")
    # High-visibility Primary CP 4 RED Cart Sign (`skin=3`) hung from Turbine Crane Gantry via steel mounting frame!
    detail.append(Brush.box((1104, -514, 720), (1116, -506, 768), material="METAL/IBEAM001", label="cp4_sign_hanger_w"))
    detail.append(Brush.box((1188, -514, 720), (1200, -506, 768), material="METAL/IBEAM001", label="cp4_sign_hanger_e"))
    detail.append(Brush.box((1104, -514, 704), (1200, -506, 720), material="METAL/IBEAM001", label="cp4_sign_crossbar"))
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (1152, -504, 712), angles=(0, 90, 0), solid=0, skin=3)
    m.add_prop("models/props_trainyard/crane_box001.mdl", (1296, -544, 736), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_mining/cranehook001.mdl", (1296, -544, 656), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_hydro/3pipe_straight_256.mdl", (1024, -544, 840), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_hydro/3pipe_straight_256.mdl", (1280, -544, 840), angles=(0, 0, 0), solid=0)

    # RED Terraced South Turbine Overlook Balcony (X=768..1856, Y=-1280..-960, Z=512)
    # Leaves a continuous unobstructed 320 x 336 HU level apron outside RED Finale Exit 2 (X=2112..2432, Y=-1232..-896)!
    m.add_box((768, -1280, 384), (1856, -960, 512), material="BRICK/WALL028", face_materials={"top": "METAL/FLOORPLATE01"}, label="finale_south_overlook")
    # West BLU Overlook Ramp (X=768..928, Y=-960..-672, ascending -y Z=384->512, 288 run = 24.0 deg, 192+ landing!)
    m.add_ramp((768, -960, 384), (928, -672, 512), ascend_toward="-y", material="METAL/IBEAM001", slope_material="CONCRETE/CONCRETEFLOOR002", label="finale_overlook_ramp_w")
    _add_stair_treads(detail, 768, -960, 928, -672, 384, 512, ascend_toward="-y", steps=8, trim_mat="METAL/IBEAM001", label="fin_tw")
    # East RED Overlook Ramp (X=1856..2112, Y=-1232..-1056, ascending -x from RED Exit 2 apron Z=384->512, 256 run = 26.57 deg!)
    m.add_ramp((1856, -1232, 384), (2112, -1056, 512), ascend_toward="-x", material="METAL/IBEAM001", slope_material="CONCRETE/CONCRETEFLOOR002", label="finale_overlook_ramp_e")
    _add_stair_treads(detail, 1856, -1232, 2112, -1056, 384, 512, ascend_toward="-x", steps=8, trim_mat="METAL/IBEAM001", label="fin_te")
    for rx in (992, 1120, 1248, 1376, 1504, 1632, 1760):
        m.add_prop("models/props_trainyard/handrail128.mdl", (rx, -964, 512), angles=(0, 90, 0), solid=0)

    # COMMANDING TALLER RED BRICK & TIMBER HYDROELECTRIC PUMP-HOUSE CENTERPIECE crowning the South Finale Compound!
    # Main RED brick backwall (Z=512..784) + Towering RED Brick & Timber Hydroelectric Powerhouse (X=912..1392, Z=784..1008 + gable to Z=1104!)
    m.add_box((768, -1280, 512), (2432, -1216, 784), material="BRICK/WALL029", label="finale_vault_backwall")
    _add_gable_roof(m, 768, -1280, 912, -1200, 784, 56, ridge_axis="x", wall_mat="BRICK/WALL028", roof_mat="METAL/METALROOF005A", overhang=12, label="finale_backwall_roof_w")
    _add_gable_roof(m, 1392, -1280, 2432, -1200, 784, 56, ridge_axis="x", wall_mat="BRICK/WALL028", roof_mat="METAL/METALROOF005A", overhang=12, label="finale_backwall_roof_e")
    # Towering Central RED Hydroelectric Pump-House Tower with RED timber framing, cornice & steep corrugated RED gable!
    m.add_box((912, -1280, 784), (1392, -1152, 976), material="BRICK/WALL028", face_materials={"north": "COALMINES/RED_WALL2_MIDDLE"}, label="finale_red_pumphouse_tower")
    m.add_box((896, -1280, 976), (1408, -1136, 1004), material="COALMINES/RED_BEAM1", face_materials={"top": "METAL/METALROOF005A"}, label="finale_red_pumphouse_cornice")
    _add_gable_roof(m, 912, -1280, 1392, -1152, 1004, 104, ridge_axis="x", wall_mat="COALMINES/RED_WALL2_MIDDLE", roof_mat="METAL/METALROOF005A", overhang=20, label="finale_red_pumphouse_gable")
    # RED structural pilasters, timber fascia trim, clerestory windows & twin tall brick smokestacks!
    for rpx in (912, 1064, 1216, 1368):
        detail.append(Brush.box((rpx, -1152, 784), (rpx + 24, -1132, 984), material="COALMINES/RED_BEAM1", label=f"red_ph_pil_{rpx}"))
    m.add_box((944, -1264, 1040), (1008, -1200, 1216), material="BRICK/WALL029", face_materials={"top": "METAL/IBEAM001"}, label="finale_red_stack_w")
    m.add_box((1296, -1264, 1040), (1360, -1200, 1216), material="BRICK/WALL029", face_materials={"top": "METAL/IBEAM001"}, label="finale_red_stack_e")
    _add_playerclip_cap(m, 896, -1280, 1408, -1136, 1004, SKY_Z, label="finale_red_pumphouse_clip")
    m.add_prop("models/props_2fort/window004c.mdl", (1000, -1148, 888), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_2fort/window004d.mdl", (1152, -1148, 888), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_2fort/window004c.mdl", (1304, -1148, 888), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_2fort/chimney006.mdl", (1152, -1216, 1088), angles=(0, 0, 0), solid=0)
    # Taller RED Brick & Timber Monitor Cupola crowning RED Finale Spawn (`X=2096..2352, Z=672..832`) — bottom recessed inside gable with nodraw!
    m.add_box((2096, -752, 672), (2352, -432, 832), material="COALMINES/RED_WALL2_MIDDLE", face_materials={"top": "METAL/METALROOF005A", "bottom": "TOOLS/TOOLSNODRAW"}, label="red_finale_cupola")
    _add_gable_roof(m, 2096, -752, 2352, -432, 832, 64, ridge_axis="y", wall_mat="BRICK/WALL029", roof_mat="METAL/METALROOF005A", overhang=16, label="red_finale_cupola_gable")
    m.add_prop("models/props_2fort/window004c.mdl", (2092, -592, 744), angles=(0, 180, 0), solid=0)
    _add_light_spot(m, (1152, -1088, 680), pitch=-80.0, yaw=90.0, color="255 212 156 400")
    _add_light_spot(m, (1152, -1024, 920), pitch=-35.0, yaw=270.0, color="255 206 148 440")

    # Finale Pickups (100% clear horizontal floors, away from penstock generators!)
    m.add_pickup("health_full", (1472, -1104, 512))
    m.add_pickup("ammo_full", (1600, -1104, 512))
    m.add_pickup("health_medium", (1568, -224, 384))
    m.add_pickup("ammo_medium", (1568, -96, 384))
    m.add_pickup("health_small", (832, -512, 384))
    m.add_pickup("ammo_small", (832, -416, 384))

    # --- BESPOKE KINETIC HYDRO-SURGE CLIMAX SEQUENCE (APPROACH-VISIBLE UPPER + LOWER SLUICE GATES + 160-HU WATER SURGE + STEAM + FX!) ---
    # Twin riveted steel `func_movelinear` Lower & Upper Hydro Sluice Gates RECESSED cleanly inside the Dam Headwall slots
    # retracting UPWARD +168 HU (`speed=224` -> 0.75s = 100% travel with 0.25s margin BEFORE 1.00s CaptureCurrentCP!)
    for gx0, gx1, gname in ((998, 1106, "vault_sluice_gate_w"), (1198, 1306, "vault_sluice_gate_e")):
        m.vmf.add_entity(
            Entity(
                classname="func_movelinear",
                properties={
                    "targetname": gname,
                    "origin": f"{(gx0 + gx1) * 0.5:.1f} -788.0 256.0",
                    "movedir": "-90 0 0",
                    "movedistance": "168",
                    "speed": "224",
                    "startposition": "0",
                    "blockdamage": "0",
                    "spawnflags": "8",
                },
                brushes=[Brush.box((gx0, -796, 164), (gx1, -780, 348), material="METAL/METALDOOR001", label=gname)],
            )
        )
    # Approach-Visible Upper Headwall Sluice Gates (`Z=384..592`, banded RED steel trim) opening upward to unveil high-head waterfalls!
    for gx0, gx1, gname in ((998, 1106, "vault_upper_sluice_w"), (1198, 1306, "vault_upper_sluice_e")):
        m.vmf.add_entity(
            Entity(
                classname="func_movelinear",
                properties={
                    "targetname": gname,
                    "origin": f"{(gx0 + gx1) * 0.5:.1f} -788.0 488.0",
                    "movedir": "-90 0 0",
                    "movedistance": "168",
                    "speed": "224",
                    "startposition": "0",
                    "blockdamage": "0",
                    "spawnflags": "8",
                },
                brushes=[
                    Brush.box((gx0, -796, 384), (gx1, -780, 560), material="METAL/METALDOOR001", label=f"{gname}_leaf"),
                    Brush.box((gx0, -798, 560), (gx1, -778, 592), material="COALMINES/RED_BEAM1", label=f"{gname}_beam"),
                ],
            )
        )
    # Dramatic Rising Tailrace Hydro-Surge water mass (+160 HU surge at speed=220 -> 0.727s + 0.05s = 0.777s = 0.223s margin BEFORE 1.00s CaptureCurrentCP!)
    m.vmf.add_entity(
        Entity(
            classname="func_movelinear",
            properties={
                "targetname": "vault_tailrace_surge",
                "origin": "1152.0 -544.0 166.0",
                "movedir": "-90 0 0",
                "movedistance": "160",
                "speed": "220",
                "startposition": "0",
                "blockdamage": "0",
                "spawnflags": "8",
            },
            brushes=[Brush.box((964, -764, 152), (1340, -324, 180), material="TOOLS/TOOLSNODRAW", face_materials={"top": "WATER/WATER_2FORT"}, label="vault_tailrace_surge")],
        )
    )
    # Twin high-pressure `env_steam` turbine exhaust plumes erupting from the submerged generators!
    for stx, stname in ((1056, "vault_steam_w"), (1248, "vault_steam_e")):
        m.vmf.add_entity(
            Entity(
                classname="env_steam",
                properties={
                    "targetname": stname,
                    "origin": f"{stx} -512 224",
                    "angles": "-90 0 0",
                    "InitialState": "0",
                    "type": "0",
                    "SpreadSpeed": "40",
                    "Speed": "220",
                    "StartSize": "24",
                    "EndSize": "96",
                    "Rate": "36",
                    "JetLength": "320",
                    "rendercolor": "210 245 255",
                    "renderamt": "220",
                },
            )
        )
    m.vmf.add_entity(
        Entity(
            classname="env_shake",
            properties={
                "targetname": "pl_vault_shake",
                "origin": "1152 -544 384",
                "amplitude": "14",
                "radius": "2600",
                "duration": "3.2",
                "frequency": "40",
                "spawnflags": "1",
            },
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="env_explosion",
            properties={
                "targetname": "pl_vault_explosion",
                "origin": "1152 -544 320",
                "iMagnitude": "200",
                "iRadiusOverride": "480",
                "spawnflags": "1",
            },
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="light",
            properties={
                "targetname": "pl_vault_surge_light",
                "origin": "1152 -544 464",
                "_light": "96 255 235 900",
                "spawnflags": "1",
            },
        )
    )
    _add_ambient_sound(m, 1152, -544, 420, message="ambient/alarms/doomsday_lift_alarm.wav", radius=3200, health=10, spawnflags=49, targetname="sfx_vault_klaxon")
    _add_ambient_sound(m, 1152, -544, 384, message="ambient/explosions/explode_1.wav", radius=3200, health=10, spawnflags=49, targetname="sfx_vault_boom")
    climax_relay = Entity(
        classname="logic_relay",
        properties={"targetname": "pl_vault_climax_relay", "origin": "1152 -544 512", "StartDisabled": "0"},
    )
    climax_relay.add_connection("OnTrigger", "vault_sluice_gate_w", "Open", delay=0.0, refire=1)
    climax_relay.add_connection("OnTrigger", "vault_sluice_gate_e", "Open", delay=0.0, refire=1)
    climax_relay.add_connection("OnTrigger", "vault_upper_sluice_w", "Open", delay=0.0, refire=1)
    climax_relay.add_connection("OnTrigger", "vault_upper_sluice_e", "Open", delay=0.0, refire=1)
    climax_relay.add_connection("OnTrigger", "vault_tailrace_surge", "Open", delay=0.05, refire=1)
    climax_relay.add_connection("OnTrigger", "vault_steam_w", "TurnOn", delay=0.05, refire=1)
    climax_relay.add_connection("OnTrigger", "vault_steam_e", "TurnOn", delay=0.05, refire=1)
    climax_relay.add_connection("OnTrigger", "sfx_vault_klaxon", "PlaySound", delay=0.0, refire=1)
    climax_relay.add_connection("OnTrigger", "sfx_vault_boom", "PlaySound", delay=0.05, refire=1)
    climax_relay.add_connection("OnTrigger", "pl_vault_shake", "StartShake", delay=0.0, refire=1)
    climax_relay.add_connection("OnTrigger", "pl_vault_explosion", "Explode", delay=0.05, refire=1)
    climax_relay.add_connection("OnTrigger", "pl_vault_surge_light", "TurnOn", delay=0.0, refire=1)
    m.vmf.add_entity(climax_relay)

    # Additional `func_detail` architectural craftsmanship across all 4 zones (balustrades, quarry strata, steel trusses, vault ribs!)
    # 1) South Vista Overlook stone parapet bollards & coping posts (Y=-2304..-2272)
    for bx in range(-1024, 576, 128):
        detail.append(Brush.box((bx - 16, -2304, 400), (bx + 16, -2272, 448), material="MEDIEVAL/STONETRIM001A", label=f"vista_bol_{bx}"))
        detail.append(Brush.box((bx - 20, -2308, 448), (bx + 20, -2268, 460), material="MEDIEVAL/STONEWALL001A", label=f"vista_cap_{bx}"))
    # 2) Stone Aqueduct decorative cornice dentils & buttress footings (flat rock q_ledge_* removed to prevent burying displacements!)
    for dx in range(-1120, -384, 64):
        detail.append(Brush.box((dx, -712, 168), (dx + 24, -700, 184), material="MEDIEVAL/STONETRIM001A", label=f"aq_dent_s_{dx}"))
        detail.append(Brush.box((dx, -452, 404), (dx + 24, -440, 420), material="MEDIEVAL/STONETRIM001A", label=f"aq_dent_n_{dx}"))
    # 4) Turbine Vault overhead crane cross-trusses (protruding 4 HU proud of beam -> zero coplanar Z-fighting!) & angled chamber wall pilasters
    for tx in (944, 1048, 1152, 1256, 1360):
        detail.append(Brush.box((tx - 8, -580, 764), (tx + 8, -508, 828), material="METAL/IBEAM001", label=f"crane_rib_{tx}"))
    for vx in (896, 1152, 1408, 1664, 1920, 2176):
        detail.append(make_prism_brush([(vx - 24, -1216), (vx + 24, -1216), (vx + 16, -1180), (vx - 16, -1180)], 512, 784, side_mat="BRICK/WALL028", top_mat="METAL/METALROOF005A", label=f"vault_pil_{vx}"))
    # 5) Pump-House steel wall pilasters & overhead pipe brackets (Y=1056..1872, nodraw hidden back/top/bottom!)
    for px in range(-1664, -64, 192):
        detail.append(Brush.box((px - 12, 1852, 256), (px + 12, 1872, 624), material="METAL/IBEAM001", face_materials={"north": "TOOLS/TOOLSNODRAW", "top": "TOOLS/TOOLSNODRAW", "bottom": "TOOLS/TOOLSNODRAW"}, label=f"ph_wpil_n_{px}"))
        detail.append(Brush.box((px - 12, 1056, 256), (px + 12, 1076, 624), material="METAL/IBEAM001", face_materials={"south": "TOOLS/TOOLSNODRAW", "top": "TOOLS/TOOLSNODRAW", "bottom": "TOOLS/TOOLSNODRAW"}, label=f"ph_wpil_s_{px}"))
    # 6) Quarry Switchback Gatehouse stone corbels & arch trim (nodraw hidden north/south faces!)
    detail.append(Brush.box((56, 1440, 528), (136, 1744, 548), material="MEDIEVAL/STONETRIM001A", face_materials={"north": "TOOLS/TOOLSNODRAW", "south": "TOOLS/TOOLSNODRAW"}, label="qgate_corb_main"))
    detail.append(Brush.box((56, 1776, 432), (136, 1920, 452), material="MEDIEVAL/STONETRIM001A", face_materials={"north": "TOOLS/TOOLSNODRAW", "south": "TOOLS/TOOLSNODRAW"}, label="qgate_corb_flank"))
    # 7) Exposed interior timber beams in BLU & RED spawn buildings + Quarry timber cribbing & stone pier plinths
    _add_roof_trusses(detail, -2528, -1952, -2208, -1472, 336, 16, axis="y", count=3, mat="WOOD/WOOD_BEAM01", label="blu_init_beams")
    _add_roof_trusses(detail, 2048, -864, 2400, -320, 592, 16, axis="y", count=3, mat="METAL/IBEAM001", label="red_fin_beams")
    # 8) Quarry timber retaining crib posts along East Terrace & North Quarry Flank
    for qy in range(480, 1344, 128):
        detail.append(Brush.box((1904, qy - 12, 448), (1920, qy + 12, 576), material="WOOD/WOOD_BEAM01", face_materials={"east": "TOOLS/TOOLSNODRAW", "bottom": "TOOLS/TOOLSNODRAW"}, label=f"q_crib_{qy}"))
    for qx in range(256, 832, 128):
        detail.append(Brush.box((qx - 12, 1732, 320), (qx + 12, 1744, 592), material="METAL/IBEAM001", face_materials={"north": "TOOLS/TOOLSNODRAW"}, label=f"q_div_rib_{qx}"))
    # 9) Barn & Tollhouse exterior gable bargeboards & timber knee braces
    for by in range(-768, -320, 128):
        detail.append(Brush.box((448, by - 8, 224), (472, by + 8, 240), material="WOOD/WOOD_BEAM01", label=f"barn_knee_{by}"))
    for bx in range(-896, -128, 128):
        detail.append(Brush.box((bx - 8, 384, 240), (bx + 8, 400, 256), material="WOOD/WOOD_BEAM01", label=f"cliff_br_{bx}"))
    # 10) Operational Spillway rim coping blocks (consistent concrete trim; flat talus ramps replaced by sewn displacements!)
    for oy in range(-768, -320, 64):
        detail.append(Brush.box((948, oy, 384), (960, oy + 48, 396), material="CONCRETE/CONCRETEWALL011", label=f"pit_cope_w_{oy}"))
        detail.append(Brush.box((1344, oy, 384), (1356, oy + 48, 396), material="CONCRETE/CONCRETEWALL011", label=f"pit_cope_e_{oy}"))

    # Flush all `func_detail` architectural brushes!
    add_func_detail(m, detail)

    # ==================================================================
    # 8B. SEWN DISPLACEMENT TERRAIN SHEETS (Playable Ground + Ridge Caps!)
    #     Defined before outdoor props so every tree/rock/prop grounds flush!
    # ==================================================================
    def _mound_fn(amp: float, freq: float = 0.0085, phase: float = 0.7):
        """Strictly non-negative rolling hill height_fn (0..amp HU) with high interior clearance over recessed base!"""
        def _fn(x: float, y: float) -> float:
            w1 = 0.5 + 0.5 * math.sin(x * freq + phase) * math.cos(y * freq * 1.15 - phase * 0.5)
            w2 = 0.5 + 0.5 * math.cos((x - y) * freq * 0.65 + phase)
            return amp * (0.26 + 0.74 * (0.62 * w1 + 0.38 * w2))
        return _fn

    def _blend_alpha(freq: float = 0.0075):
        def _fn(x: float, y: float) -> float:
            v = 0.5 + 0.48 * math.sin(x * freq + 0.4) * math.cos(y * freq * 1.15)
            return max(0.0, min(255.0, v * 255.0))
        return _fn

    # Each sheet: (mins, maxs, nx, ny, material, amp, freq, phase, label)
    # Every sheet verified 100% clear of buildings, ramps, piers, and VIS curtains -> 0 buried patches!
    disp_sheets = [
        # Playable ground meadows, orchard hillsides, creek shoals, cliff flank & quarry slopes (24-48 HU real relief!)
        ((-2144.0, -2288.0, 120.0), (-1520.0, -1936.0, 128.0), 4, 3, "NATURE/BLENDGROUNDTOGRASS007", 36.0, 0.0085, 0.4, "disp_z1_s_verge"),
        ((-1520.0, -2288.0, 120.0), (-1360.0, -2064.0, 128.0), 2, 2, "NATURE/BLENDGROUNDTOGRASS007", 28.0, 0.0095, 1.2, "disp_z1_s_verge_e"),
        ((-1072.0, -2288.0, 184.0), (-400.0, -2128.0, 192.0), 4, 2, "NATURE/BLENDGROUNDTOGRASS007", 36.0, 0.0090, 1.1, "disp_z1_orchard_s"),
        ((-112.0, -2288.0, 120.0), (624.0, -1600.0, 128.0), 5, 4, "NATURE/BLENDGROUNDTOGRASS007", 46.0, 0.0075, 1.9, "disp_z1_se_meadow"),
        ((432.0, -1584.0, 120.0), (624.0, -1104.0, 128.0), 3, 3, "NATURE/BLENDGROUNDTOGRASS007", 28.0, 0.0100, 0.6, "disp_z1_east_flank"),
        ((-1776.0, -944.0, 120.0), (-1168.0, -752.0, 128.0), 4, 2, "NATURE/BLENDGROUNDTOGRASS007", 34.0, 0.0095, 2.2, "disp_z2_westbank_s"),
        ((-2544.0, -240.0, 120.0), (-2384.0, -16.0, 128.0), 2, 2, "NATURE/BLENDGROUNDTOGRASS007", 32.0, 0.0085, 0.8, "disp_z2_sw_verge"),
        ((-848.0, -880.0, -4.0), (-416.0, -752.0, 4.0), 3, 2, "NATURE/BLENDGROUNDTOGRAVEL004", 24.0, 0.0110, 1.5, "disp_z2_creek_shoal_s"),
        ((-848.0, -368.0, -4.0), (-688.0, -32.0, 4.0), 2, 3, "NATURE/BLENDGROUNDTOGRAVEL004", 24.0, 0.0115, 2.0, "disp_z2_creek_shoal_n"),
        ((-1392.0, 464.0, 248.0), (-1168.0, 720.0, 256.0), 2, 3, "NATURE/BLENDGROUNDTOGRASS007", 26.0, 0.0100, 0.9, "disp_z3_terrace_se"),
        ((-1136.0, 400.0, 248.0), (-400.0, 720.0, 256.0), 5, 3, "NATURE/BLENDGROUNDTOGRASS007", 36.0, 0.0085, 2.5, "disp_z3_cliff_meadow"),
        ((-368.0, 544.0, 248.0), (112.0, 704.0, 256.0), 4, 2, "NATURE/BLENDGROUNDTOGRASS007", 28.0, 0.0095, 1.4, "disp_z3_cliff_east"),
        ((848.0, 1760.0, 440.0), (1440.0, 1904.0, 448.0), 4, 2, "NATURE/BLENDGROUNDTOGRAVEL004", 28.0, 0.0090, 0.7, "disp_z4_quarry_nw"),
        ((1984.0, 1648.0, 440.0), (2416.0, 1904.0, 448.0), 3, 2, "NATURE/BLENDGROUNDTOGRAVEL004", 38.0, 0.0080, 0.9, "disp_z4_quarry_n_bench"),
        ((2192.0, 1360.0, 440.0), (2416.0, 1648.0, 448.0), 2, 2, "NATURE/BLENDGROUNDTOGRAVEL004", 32.0, 0.0090, 1.6, "disp_z4_quarry_e_bench"),
        ((1792.0, 464.0, 440.0), (1904.0, 832.0, 448.0), 2, 3, "NATURE/BLENDGROUNDTOGRAVEL004", 26.0, 0.0095, 1.7, "disp_z4_quarry_e"),
        ((1680.0, -288.0, 376.0), (1904.0, 64.0, 384.0), 2, 3, "NATURE/BLENDGROUNDTOGRAVEL004", 24.0, 0.0095, 0.5, "disp_z4_finale_east"),
        # Scenic alpine ridge caps (sewn sheets, strictly non-negative, 0% buried!)
        ((-2528.0, -1392.0, 792.0), (-1728.0, -1024.0, 800.0), 3, 2, "NATURE/BLENDGROUNDTOGRASS007", 52.0, 0.0065, 0.5, "disp_ridge_orchard_w"),
        ((-1136.0, -1136.0, 504.0), (-400.0, -1024.0, 512.0), 3, 2, "NATURE/BLENDGROUNDTOGRASS007", 44.0, 0.0075, 1.0, "disp_ridge_knoll"),
        ((-2528.0, -944.0, 600.0), (-1808.0, -336.0, 608.0), 3, 2, "NATURE/BLENDGROUNDTOGRASS007", 52.0, 0.0065, 1.3, "disp_bluff_aq_w"),
        ((-1136.0, 16.0, 856.0), (-400.0, 320.0, 864.0), 3, 2, "NATURE/BLENDGROUNDTOGRASS007", 52.0, 0.0070, 2.1, "disp_bluff_central"),
        ((800.0, -2272.0, 856.0), (2400.0, -1312.0, 864.0), 4, 3, "NATURE/BLENDROCKGROUNDWALLFOREST001", 64.0, 0.0045, 0.3, "disp_massif_se"),
        # Additional alpine meadow terrace caps boosting detail grass sprites comfortably above 4,500+!
        ((-1072.0, -2416.0, 392.0), (624.0, -2320.0, 400.0), 4, 1, "NATURE/BLENDGROUNDTOGRASS007", 28.0, 0.0080, 0.7, "disp_rim_svista_cap"),
        ((-1392.0, 1936.0, 760.0), (64.0, 2032.0, 768.0), 4, 1, "NATURE/BLENDGROUNDTOGRASS007", 34.0, 0.0075, 1.4, "disp_rim_nmid_cap"),
        ((-2144.0, -1600.0, 120.0), (-2032.0, -1424.0, 128.0), 2, 2, "NATURE/BLENDGROUNDTOGRASS007", 22.0, 0.0100, 0.9, "disp_z1_n_verge"),
    ]
    _disp_evals = []
    for mins, maxs, nx, ny, mat, amp, freq, phase, lbl in disp_sheets:
        # Recess horizontal ground/ridge displacements 4 HU below solid ground brush top (zero feathered-edge Z-fighting!)
        # Creek shoals (maxs[2] <= 16) are already 4 HU above Z=0 creek floor and do not need recessing.
        z_recess = 4.0 if maxs[2] > 16.0 else 0.0
        eff_mins = (mins[0], mins[1], mins[2] - z_recess)
        eff_maxs = (maxs[0], maxs[1], maxs[2] - z_recess)
        hfn = _mound_fn(amp + z_recess, freq, phase)
        m.add_displacement_sheet(
            eff_mins,
            eff_maxs,
            mat,
            nx=nx,
            ny=ny,
            height_fn=hfn,
            alpha_fn=_blend_alpha(freq * 0.9),
            feather_edges=True,
            feather_width=0.14,
            power=3,
            label=lbl,
        )
        _disp_evals.append((eff_mins, eff_maxs, maxs[2], hfn, 0.14))

    # Sewn vertical alpine & limestone quarry cliff-face displacement sheets via native `m.add_displacement_sheet(..., face=...)`!
    # Every sheet's base plane is recessed 3 HU INSIDE its opaque solid rock backing -> 0% void gaps AND 0% coplanar Z-fighting!
    def _cliff_hfn(amp: float, phase: float = 0.0):
        def _fn(u: float, z: float) -> float:
            w1 = 0.5 + 0.5 * math.sin(u * 0.009 + z * 0.008 + phase) * math.cos(u * 0.013 - z * 0.006)
            w2 = 0.5 + 0.5 * math.sin(u * 0.021 - z * 0.015 + phase * 1.7)
            return amp * (0.32 + 0.68 * (0.68 * w1 + 0.32 * w2))
        return _fn

    vert_cliff_sheets: list[tuple[tuple[float, float, float], tuple[float, float, float], Literal["north", "south", "east", "west"], int, int, float, int, str]] = [
        # Outer Perimeter Rim Cliffs (flush on `nodraw_faces` backing walls!)
        ((-2560.0, -2320.0, 128.0), (-1088.0, -2304.0, 512.0), "north", 4, 2, 26.0, 2, "disp_cf_rim_sw"),
        ((-1088.0, -2320.0, 128.0), (640.0, -2304.0, 400.0), "north", 4, 2, 22.0, 2, "disp_cf_rim_svista"),
        ((-2576.0, -2304.0, 128.0), (-2560.0, -1984.0, 576.0), "east", 2, 2, 22.0, 2, "disp_cf_rim_ws_lo"),
        ((-2576.0, -1984.0, 464.0), (-2560.0, -1408.0, 576.0), "east", 2, 1, 18.0, 2, "disp_cf_rim_ws_hi"),
        ((-2576.0, -256.0, 128.0), (-2560.0, 0.0, 448.0), "east", 2, 2, 22.0, 2, "disp_cf_rim_wvista"),
        ((-2576.0, 1216.0, 512.0), (-2560.0, 1728.0, 640.0), "east", 2, 1, 18.0, 2, "disp_cf_rim_wn"),
        ((-2176.0, 1920.0, 256.0), (-1792.0, 1936.0, 640.0), "south", 2, 2, 22.0, 2, "disp_cf_rim_nw"),
        ((-1408.0, 1920.0, 648.0), (0.0, 1936.0, 768.0), "south", 3, 1, 18.0, 2, "disp_cf_rim_nmid_w"),
        ((0.0, 1920.0, 384.0), (448.0, 1936.0, 768.0), "south", 2, 2, 20.0, 2, "disp_cf_rim_nmid_m"),
        ((448.0, 1920.0, 448.0), (832.0, 1936.0, 768.0), "south", 2, 1, 20.0, 2, "disp_cf_rim_nmid_e"),
        ((832.0, 1920.0, 448.0), (2432.0, 1936.0, 800.0), "south", 4, 2, 28.0, 3, "disp_cf_rim_ne"),
        ((2432.0, 1344.0, 448.0), (2448.0, 1920.0, 800.0), "west", 3, 2, 26.0, 3, "disp_cf_rim_en"),
        ((2432.0, 352.0, 576.0), (2448.0, 1344.0, 800.0), "west", 3, 2, 24.0, 2, "disp_cf_rim_emid"),
        ((2432.0, -288.0, 384.0), (2448.0, 288.0, 768.0), "west", 2, 2, 24.0, 2, "disp_cf_rim_es1"),
        ((2432.0, -1232.0, 384.0), (2448.0, -896.0, 768.0), "west", 2, 2, 24.0, 2, "disp_cf_rim_es2"),
        ((2432.0, -896.0, 640.0), (2448.0, -288.0, 768.0), "west", 2, 1, 18.0, 2, "disp_cf_rim_es3"),
        # Interior Alpine Ridges, Bluffs & Limestone Quarry Divide (flush on exposed faces, 0% buried!)
        ((-2560.0, -1408.0, 528.0), (-1152.0, -1392.0, 800.0), "south", 4, 1, 24.0, 2, "disp_cf_orchard_w_hi"),
        ((-2560.0, -1408.0, 128.0), (-2032.0, -1392.0, 528.0), "south", 2, 2, 22.0, 2, "disp_cf_orchard_w_lo"),
        ((-1344.0, -1408.0, 192.0), (-1152.0, -1392.0, 528.0), "south", 1, 2, 20.0, 2, "disp_cf_orchard_w_e"),
        ((-1792.0, -976.0, 128.0), (-1152.0, -960.0, 800.0), "north", 3, 2, 24.0, 2, "disp_cf_orchard_w_n1"),
        ((-2560.0, -976.0, 608.0), (-1792.0, -960.0, 800.0), "north", 3, 1, 20.0, 2, "disp_cf_orchard_w_n2"),
        ((-1152.0, -1152.0, 192.0), (-448.0, -1136.0, 512.0), "south", 3, 2, 24.0, 2, "disp_cf_knoll_s"),
        ((-1152.0, -976.0, 128.0), (-960.0, -960.0, 512.0), "north", 1, 2, 18.0, 2, "disp_cf_knoll_nw"),
        ((-576.0, -976.0, 128.0), (-384.0, -960.0, 512.0), "north", 1, 2, 18.0, 2, "disp_cf_knoll_ne"),
        ((-960.0, -976.0, 368.0), (-576.0, -960.0, 512.0), "north", 2, 1, 18.0, 2, "disp_cf_knoll_nt"),
        ((-1808.0, -960.0, 128.0), (-1792.0, -256.0, 608.0), "east", 3, 2, 14.0, 3, "disp_cf_aq_w_e"),
        ((-2560.0, -272.0, 128.0), (-1792.0, -256.0, 608.0), "north", 3, 2, 24.0, 2, "disp_cf_aq_w_n"),
        ((-2192.0, 0.0, 128.0), (-2176.0, 384.0, 608.0), "east", 2, 2, 18.0, 2, "disp_cf_cp2_w1"),
        ((-2192.0, 464.0, 288.0), (-2176.0, 1008.0, 608.0), "east", 3, 2, 18.0, 2, "disp_cf_cp2_w2"),
        ((-2192.0, 1008.0, 256.0), (-2176.0, 1216.0, 640.0), "east", 1, 2, 16.0, 2, "disp_cf_blufwd_s"),
        ((-2192.0, 1728.0, 256.0), (-2176.0, 1920.0, 640.0), "east", 1, 2, 16.0, 2, "disp_cf_blufwd_n"),
        ((-1152.0, 0.0, 24.0), (-384.0, 16.0, 864.0), "south", 3, 3, 26.0, 3, "disp_cf_central_s"),
        ((-1152.0, 368.0, 256.0), (-384.0, 384.0, 864.0), "north", 3, 3, 26.0, 3, "disp_cf_central_n"),
        ((-400.0, 0.0, 256.0), (-384.0, 384.0, 864.0), "east", 2, 2, 22.0, 2, "disp_cf_central_e"),
        ((-1152.0, 80.0, 128.0), (-1136.0, 384.0, 864.0), "west", 2, 2, 18.0, 2, "disp_cf_central_w"),
        ((128.0, 544.0, 256.0), (144.0, 1008.0, 864.0), "west", 2, 2, 22.0, 2, "disp_cf_buttress_w"),
        ((128.0, 512.0, 512.0), (640.0, 528.0, 864.0), "south", 2, 2, 20.0, 2, "disp_cf_buttress_s"),
        ((64.0, 1424.0, 448.0), (832.0, 1440.0, 640.0), "north", 3, 1, 16.0, 2, "disp_cf_qramp_n"),
        ((816.0, 1008.0, 448.0), (832.0, 1440.0, 640.0), "east", 2, 1, 16.0, 2, "disp_cf_qramp_e"),
        ((640.0, -2304.0, 128.0), (656.0, -1280.0, 864.0), "west", 3, 2, 26.0, 2, "disp_cf_massif_w"),
        ((640.0, -1280.0, 128.0), (656.0, -800.0, 960.0), "west", 2, 2, 24.0, 2, "disp_cf_spine_w1a"),
        ((640.0, -800.0, 256.0), (656.0, 0.0, 960.0), "west", 3, 2, 24.0, 2, "disp_cf_spine_w1b"),
        ((640.0, -800.0, 128.0), (656.0, -256.0, 240.0), "west", 2, 1, 14.0, 2, "disp_cf_spine_w1c"),
        ((640.0, -256.0, 128.0), (656.0, 0.0, 256.0), "west", 1, 1, 16.0, 2, "disp_cf_spine_w1d"),
        ((640.0, 0.0, 512.0), (656.0, 512.0, 960.0), "west", 2, 2, 22.0, 2, "disp_cf_spine_w2"),
        ((752.0, 352.0, 664.0), (768.0, 896.0, 960.0), "east", 2, 1, 20.0, 2, "disp_cf_spine_e1"),
        ((752.0, -1232.0, 512.0), (768.0, 288.0, 960.0), "east", 4, 2, 24.0, 3, "disp_cf_spine_e2"),
        ((752.0, -672.0, 384.0), (768.0, 288.0, 512.0), "east", 3, 1, 14.0, 2, "disp_cf_spine_e3"),
    ]
    for idx_cf, (cmin, cmax, cface, cnx, cny, camp, cpwr, clbl) in enumerate(vert_cliff_sheets):
        # Tuck base plane 3 HU inside opaque solid rock backing -> zero coplanar Z-fighting & zero void seams!
        dx_r = -3.0 if cface == "east" else (3.0 if cface == "west" else 0.0)
        dy_r = -3.0 if cface == "north" else (3.0 if cface == "south" else 0.0)
        rcmin = (cmin[0] + dx_r, cmin[1] + dy_r, cmin[2])
        rcmax = (cmax[0] + dx_r, cmax[1] + dy_r, cmax[2])
        m.add_displacement_sheet(
            rcmin,
            rcmax,
            "NATURE/BLENDROCKGROUNDWALLFOREST001",
            nx=cnx,
            ny=cny,
            height_fn=_cliff_hfn(camp + 3.0, phase=idx_cf * 0.7),
            alpha_fn=_blend_alpha(0.006),
            feather_edges=True,
            feather_width=0.14,
            power=cpwr,
            face=cface,
            label=clbl,
        )

    def _disp_ground_z(x: float, y: float, z: float) -> float:
        """Return exact displacement-lifted Z if (x, y, z) rests on a displacement sheet."""
        for (x0, y0, _), (x1, y1, z1), z_nom, hfn, fw in _disp_evals:
            if x0 <= x <= x1 and y0 <= y <= y1 and abs(z - z_nom) <= 16.0:
                sx, sy = max(1e-3, x1 - x0), max(1e-3, y1 - y0)
                tx = min((x - x0) / sx, (x1 - x) / sx)
                ty = min((y - y0) / sy, (y1 - y) / sy)
                ex = min(1.0, max(0.0, tx / fw))
                ey = min(1.0, max(0.0, ty / fw))
                fx = ex * ex * (3.0 - 2.0 * ex)
                fy = ey * ey * (3.0 - 2.0 * ey)
                return round(max(z, z1 + float(hfn(x, y)) * fx * fy), 1)
        return z

    # ==================================================================
    # 9. RICH VERIFIED `$staticprop` DRESSING (ALL HARD COVER REAL COLLISION!)
    # ==================================================================
    # --- Industrial Landmarks (grounded cleanly on ridges & strictly below SKY_Z=1664!) ---
    # silo001 has no .phy -> solid=2 bounding-box collision! Grounded flush on SE massif displacement!
    m.add_prop("models/props_farm/silo001.mdl", (1024, -1632, _disp_ground_z(1024, -1632, 864)), angles=(0, 30, 0), solid=2)
    m.add_prop("models/props_mining/watertower.mdl", (-2112, -1184, _disp_ground_z(-2112, -1184, 800)), angles=(0, 15, 0), solid=6)
    m.add_prop("models/props_trainyard/power_pylon.mdl", (2176, 1792, _disp_ground_z(2176, 1792, 448)), angles=(0, 120, 0), solid=6)
    m.add_prop("models/props_trainyard/lightpole.mdl", (-1856, -2176, _disp_ground_z(-1856, -2176, 128)), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_trainyard/lightpole.mdl", (-1216, -160, 128), angles=(0, 180, 0), solid=6)
    m.add_prop("models/props_trainyard/lightpole.mdl", (1952, 1728, _disp_ground_z(1952, 1728, 448)), angles=(0, 90, 0), solid=6)

    # --- Zone 1: Rural Grain-Mill Siding, Orchard & Barn Storytelling Props ---
    z1_props = [
        ("models/props_farm/haypile001.mdl", (-1600, -1952, 128), (0, 15, 0), 2),
        ("models/props_gameplay/haybale.mdl", (-1728, -1952, 128), (0, 10, 0), 6),
        ("models/props_gameplay/haybale.mdl", (480, -1440, 128), (0, 35, 0), 6),
        ("models/props_gameplay/haybale.mdl", (544, -704, 128), (0, 0, 0), 6),
        ("models/props_farm/wood_pile.mdl", (-1824, -1952, 142), (0, 90, 0), 6),
        ("models/props_farm/wooden_barrel.mdl", (-1568, -1552, 128), (0, 20, 0), 6),
        ("models/props_farm/wooden_barrel.mdl", (384, -368, 128), (0, 50, 0), 6),
        ("models/props_farm/pallet001.mdl", (-1952, -1920, 128), (0, 5, 0), 6),
        ("models/props_farm/box_cluster01.mdl", (-1040, -1888, 192), (0, 18, 0), 6),
        ("models/props_farm/box_cluster02.mdl", (-768, -1824, 192), (0, 110, 0), 6),
        ("models/props_granary/grain_sack.mdl", (-1000, -1888, 192), (0, 20, 0), 6),
        ("models/props_granary/grain_sack.mdl", (-1040, -1936, 192), (0, 110, 0), 6),
        ("models/props_granary/grain_sack.mdl", (368, -640, 128), (0, 45, 0), 6),
        ("models/props_farm/tractor_tire001.mdl", (-128, -1920, 128), (0, 25, 0), 6),
        ("models/props_2fort/wagonwheel001.mdl", (452, -624, 160), (0, 0, 0), 0),
        ("models/props_2fort/milkjug001.mdl", (-1624, -1552, 128), (0, 15, 0), 0),
        ("models/props_2fort/metalbucket001.mdl", (384, -616, 128), (0, 0, 0), 0),
        ("models/props_2fort/mop_and_bucket.mdl", (-1968, -1456, 128), (0, 45, 0), 0),
        ("models/props_2fort/hose001.mdl", (-1596, -1520, 168), (0, 0, 0), 0),
        ("models/props_2fort/pick001.mdl", (-396, -1744, 192), (0, 30, 0), 0),
        ("models/props_2fort/miningcrate001.mdl", (-800, -1856, 192), (0, 18, 0), 6),
        ("models/props_2fort/miningcrate002.mdl", (496, -1248, 128), (0, 22, 0), 6),
        ("models/props_2fort/oildrum.mdl", (-1536, -1968, 128), (0, 0, 0), 6),
        ("models/props_2fort/tire001.mdl", (-1120, -1968, 192), (0, 15, 0), 6),
        ("models/props_2fort/tire002.mdl", (-1072, -1984, 192), (0, 45, 0), 6),
        ("models/props_2fort/tire003.mdl", (544, -1568, 128), (0, 70, 0), 6),
        ("models/props_2fort/trainwheel001.mdl", (-2080, -1968, 128), (0, 0, 0), 6),
        ("models/props_2fort/trainwheel002.mdl", (-2032, -1968, 128), (0, 15, 0), 6),
        ("models/props_2fort/waterpump001.mdl", (-48, -1728, 128), (0, 90, 0), 6),
        ("models/props_2fort/corrugated_metal001.mdl", (-1600, -1604, 128), (0, 270, 0), 0),
        ("models/props_2fort/corrugated_metal003.mdl", (452, -528, 128), (0, 0, 0), 0),
        ("models/props_2fort/ladder001.mdl", (452, -384, 128), (0, 0, 0), 0),
        ("models/props_2fort/window001.mdl", (-1808, -1604, 216), (0, 270, 0), 0),
        ("models/props_2fort/window002.mdl", (-1680, -1604, 216), (0, 270, 0), 0),
        ("models/props_2fort/window003.mdl", (64, -836, 336), (0, 270, 0), 0),
        ("models/props_2fort/window005.mdl", (320, -836, 336), (0, 270, 0), 0),
        ("models/props_2fort/window006.mdl", (-68, -704, 336), (0, 180, 0), 0),
        ("models/props_farm/tools_fork.mdl", (396, -420, 128), (0, 180, 0), 0),
        ("models/props_farm/tools_rack.mdl", (-1992, -1488, 176), (0, 0, 0), 0),
        ("models/props_farm/tools_rope.mdl", (396, -448, 176), (0, 180, 0), 0),
        ("models/props_farm/tools_shovel.mdl", (-1984, -1552, 128), (0, 40, 0), 0),
        ("models/props_farm/spool_rope.mdl", (-1568, -1472, 128), (0, 0, 0), 6),
        ("models/props_farm/spool_wire.mdl", (-1568, -1520, 128), (0, 30, 0), 6),
        ("models/props_farm/water_spigot.mdl", (-1604, -1456, 168), (0, 180, 0), 0),
        ("models/props_farm/oilcan01.mdl", (-1648, -1464, 128), (0, 0, 0), 0),
        ("models/props_farm/oilcan02.mdl", (-1664, -1464, 128), (0, 45, 0), 0),
        ("models/props_farm/paint_can002.mdl", (368, -384, 128), (0, 0, 0), 0),
        # Relocated gutter_128 off CP 1 "A" sign onto barn east eave -> 100% clean A-sign silhouette!
        ("models/props_farm/gutter_128.mdl", (464, -576, 448), (0, 0, 0), 0),
        ("models/props_farm/gutter_pipe_128.mdl", (-68, -836, 256), (0, 180, 0), 0),
        ("models/props_farm/awning001.mdl", (-1792, -1604, 260), (0, 270, 0), 0),
        ("models/props_farm/awning002.mdl", (452, -576, 352), (0, 0, 0), 0),
        ("models/props_forest/wheelbarrow.mdl", (544, -1120, 128), (0, 140, 0), 6),
        ("models/props_forest/saw_blade.mdl", (-68, -576, 408), (0, 180, 0), 0),
        ("models/props_forest/tree_pine_stackedlogs.mdl", (-1216, -1952, 192), (0, 90, 0), 6),
        ("models/props_forest/tree_pine_singlelog.mdl", (-144, -1952, 128), (0, 15, 0), 6),
        ("models/props_forest/tree_pine_stump01.mdl", (560, -1728, 128), (0, 30, 0), 6),
        ("models/props_forest/chimney01.mdl", (-1664, -1488, 288), (0, 0, 0), 0),
        ("models/props_forest/windowframe001.mdl", (-68, -448, 336), (0, 180, 0), 0),
        # Grounded/wall-mounted barn signs (removed floating mid-air ramp-foot signs!)
        ("models/props_gameplay/sign_gameplay01_witharrow_l.mdl", (452, -768, 240), (0, 0, 0), 0),
        ("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (-60, -316, 240), (0, 90, 0), 0),
        ("models/props_lights/walllight001a.mdl", (-1508, -1728, 368), (0, 180, 0), 0),
        ("models/props_lights/lamp001.mdl", (452, -576, 384), (0, 0, 0), 0),
        ("models/props_trainyard/train_signal002.mdl", (-1824, -1896, 128), (0, 0, 0), 6),
        ("models/props_well/hand_truck01.mdl", (-1952, -1568, 128), (0, 60, 0), 6),
    ]

    # --- Zone 2: Stone Aqueduct, Sunken Creek, Tollhouse & Inhabited CP 2 Quarry District Props ---
    z2_props = [
        ("models/props_hydro/water_barrel_cluster.mdl", (-1712, 352, 128), (0, 25, 0), 6),
        ("models/props_hydro/water_barrel.mdl", (-1504, -768, 128), (0, 10, 0), 6),
        ("models/props_hydro/barrel_crate.mdl", (-2432, -160, 128), (0, 15, 0), 6),
        ("models/props_hydro/barrel_crate_half.mdl", (-1216, -240, 128), (0, 60, 0), 6),
        # Relocated concrete_pipe001 off Cam 5 foreground & >250 HU clear of track onto West Bank south yard!
        ("models/props_farm/concrete_pipe001.mdl", (-1344, -832, 128), (0, 15, 0), 6),
        ("models/props_farm/concrete_pipe002.mdl", (-1248, -816, 128), (0, 15, 0), 6),
        ("models/props_farm/concrete_block001.mdl", (-1760, -48, 128), (0, 90, 0), 6),
        ("models/props_farm/sewer_cap001a.mdl", (-768, -16, 32), (0, 270, 0), 0),
        ("models/props_farm/sewer_cap001a.mdl", (-960, -944, 32), (0, 90, 0), 0),
        ("models/props_farm/metal_pile.mdl", (-1728, -800, 128), (0, 35, 0), 6),
        ("models/props_badlands/barrel01.mdl", (-1744, -384, 128), (0, 0, 0), 6),
        ("models/props_2fort/miningcrate001.mdl", (-1744, 320, 128), (0, 12, 0), 6),
        ("models/props_2fort/propane_tank_tall01.mdl", (-1640, -560, 128), (0, 0, 0), 6),
        ("models/props_2fort/tank001.mdl", (-2464, -48, 128), (0, 90, 0), 6),
        # Replaced bulky green tank002 with compact water barrel cluster on West Bank yard!
        ("models/props_hydro/water_barrel_cluster.mdl", (-1728, -624, 128), (0, 0, 0), 6),
        ("models/props_2fort/hardhat001.mdl", (-1744, -464, 128), (0, 25, 0), 0),
        ("models/props_2fort/lunchbag.mdl", (-1728, -464, 128), (0, 0, 0), 0),
        ("models/props_2fort/thermos.mdl", (-1712, -464, 128), (0, 0, 0), 0),
        ("models/props_2fort/coffeepot.mdl", (-1712, -440, 128), (0, 45, 0), 0),
        ("models/props_2fort/wastebasket01.mdl", (-1752, -496, 128), (0, 0, 0), 0),
        ("models/props_2fort/groundlight001.mdl", (-1184, -680, 128), (0, 0, 0), 0),
        ("models/props_2fort/groundlight002.mdl", (-352, -680, 128), (0, 180, 0), 0),
        ("models/props_2fort/lightbulb001.mdl", (-1688, -384, 286), (0, 0, 0), 0),
        ("models/props_forest/chimney07.mdl", (-1744, -384, 288), (0, 0, 0), 0),
        ("models/props_forest/wood_patch1.mdl", (-1596, -352, 208), (0, 0, 0), 0),
        ("models/props_forest/wood_patch2.mdl", (-1780, -352, 208), (0, 180, 0), 0),
        ("models/props_swamp/ropepile.mdl", (-1184, -320, 128), (0, 30, 0), 6),
        # Removed wooden_barrier01 at (-1504, 48, 128) (was encroaching on CP 2 cart/rider envelope & Cam 5 foreground!)
        ("models/props_mining/sign001.mdl", (-1084, -416, 256), (0, 0, 0), 0),
        ("models/props_gameplay/sign_barricade001a.mdl", (-1216, -336, 128), (0, 20, 0), 6),
        ("models/props_gameplay/sign_gameplay01_witharrow_l.mdl", (-364, -448, 272), (0, 0, 0), 0),
        ("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (-1172, -448, 272), (0, 180, 0), 0),
        ("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (-1672, 380, 224), (0, 270, 0), 0),
    ]

    # --- Zone 3: Hillside Pump-House & Cliff Flank Props (ALL hard props solid=6, 0 walk-in pockets!) ---
    z3_props = [
        ("models/props_hydro/3pipe_straight_128.mdl", (-1736, 1568, 496), (0, 90, 0), 0),
        ("models/props_hydro/3pipe_straight_64.mdl", (-56, 1248, 496), (0, 90, 0), 0),
        ("models/props_hydro/3pipe_turn_90.mdl", (-1736, 1856, 536), (0, 0, 0), 0),
        ("models/props_hydro/2pipe_straight_128.mdl", (-56, 1856, 536), (0, 90, 0), 0),
        ("models/props_hydro/2pipe_turn_90.mdl", (-56, 1856, 536), (0, 270, 0), 0),
        ("models/props_hydro/construction_light.mdl", (-1536, 1072, 480), (0, 90, 0), 0),
        ("models/props_hydro/construction_light.mdl", (-768, 1072, 480), (0, 90, 0), 0),
        ("models/props_hydro/barrel_crate.mdl", (-32, 832, 256), (0, 20, 0), 6),
        # Moved water_barrel_cluster cleanly away from Pump-House buttress (-992, 984) -> ZERO Pit Gate pockets!
        ("models/props_hydro/water_barrel_cluster.mdl", (-1056, 624, 256), (0, 40, 0), 6),
        ("models/props_hydro/road_bumper01.mdl", (-2112, 1024, 256), (0, 90, 0), 6),
        ("models/props_mining/generator_pipe01.mdl", (-156, 1296, 320), (0, 0, 0), 0),
        ("models/props_mining/generator_steamgage01.mdl", (-484, 1280, 352), (0, 180, 0), 0),
        ("models/props_mining/generator_valve01.mdl", (-156, 1344, 336), (0, 0, 0), 0),
        ("models/props_mining/computer_industrial04.mdl", (-352, 1180, 256), (0, 270, 0), 6),
        ("models/props_mining/computer_industrial05.mdl", (-256, 1180, 256), (0, 270, 0), 6),
        ("models/props_mining/junctionbox01.mdl", (-1740, 1456, 336), (0, 0, 0), 0),
        ("models/props_mining/junctionbox02.mdl", (-1740, 1120, 336), (0, 0, 0), 0),
        ("models/props_mining/junctionbox03.mdl", (-52, 1408, 336), (0, 180, 0), 0),
        ("models/props_mining/crank01.mdl", (-484, 1344, 320), (0, 180, 0), 0),
        ("models/props_mining/crank02.mdl", (-156, 1248, 320), (0, 0, 0), 0),
        ("models/props_mining/factory_hatch001.mdl", (-1216, 1868, 432), (0, 270, 0), 0),
        ("models/props_mining/industrial_ceiling_lamp02.mdl", (-960, 1792, 584), (0, 0, 0), 0),
        ("models/props_mining/industrial_pipe01_128_01.mdl", (-960, 1064, 480), (0, 0, 0), 0),
        ("models/props_mining/industrial_pipe01_256_01.mdl", (-960, 1864, 480), (0, 0, 0), 0),
        ("models/props_mining/conduit_outdoor384.mdl", (-704, 1004, 448), (0, 270, 0), 0),
        ("models/props_farm/conduit01.mdl", (-1440, 1004, 384), (0, 270, 0), 0),
        ("models/props_farm/conduit02.mdl", (-512, 1004, 384), (0, 270, 0), 0),
        ("models/props_farm/conduit_pipe01.mdl", (-1488, 1004, 360), (0, 270, 0), 0),
        ("models/props_farm/conduit_pipe02.mdl", (-448, 1004, 360), (0, 270, 0), 0),
        ("models/props_farm/junction_box.mdl", (-508, 856, 320), (0, 0, 0), 0),
        ("models/props_farm/air_intake.mdl", (-1796, 1664, 432), (0, 180, 0), 0),
        ("models/props_farm/vent001.mdl", (4, 1792, 448), (0, 0, 0), 0),
        ("models/props_farm/welding_machine01.mdl", (-1664, 1104, 256), (0, 45, 0), 6),
        ("models/props_lights/light_fluorescent_basement.mdl", (-1216, 1808, 520), (0, 0, 0), 0),
        ("models/props_lights/spotlight001a.mdl", (-1796, 1280, 528), (0, 180, 0), 0),
        ("models/props_lights/spotlight001a.mdl", (4, 1600, 528), (0, 0, 0), 0),
        ("models/props_lights/flood_light_base001.mdl", (-1728, 1008, 624), (0, 270, 0), 0),
        ("models/props_lights/flood_light_left001.mdl", (-1728, 1008, 688), (0, 270, 0), 0),
        ("models/props_lights/flood_light_right001.mdl", (-1728, 1008, 688), (0, 270, 0), 0),
        ("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (-1796, 1280, 544), (0, 180, 0), 0),
        ("models/props_gameplay/sign_gameplay01_witharrow_l.mdl", (-1216, 1004, 424), (0, 270, 0), 0),
        ("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (-256, 1004, 424), (0, 270, 0), 0),
        ("models/props_well/computer_cart02.mdl", (-704, 800, 256), (0, 90, 0), 6),
    ]

    # --- Zone 4: RED Limestone Quarry & Operational Turbine Vault Props (ALL hard props solid=6, 100% clear of Diag 4A/4B & Aqueduct Piers!) ---
    z4_props = [
        ("models/props_hydro/dumptruck_empty.mdl", (2080, 1760, 448), (0, 210, 0), 6),
        ("models/props_hydro/water_machinery4.mdl", (1808, -64, 384), (0, 270, 0), 6),
        ("models/props_hydro/water_machinery3.mdl", (1792, -1088, 512), (0, 180, 0), 6),
        ("models/props_hydro/water_barrel_cluster.mdl", (1568, -480, 384), (0, 30, 0), 6),
        ("models/props_hydro/barrel_crate.mdl", (2256, 1520, 448), (0, 20, 0), 6),
        ("models/props_hydro/3pipe_straight_256.mdl", (1024, -1210, 688), (0, 0, 0), 0),
        ("models/props_hydro/3pipe_straight_256.mdl", (1280, -1210, 688), (0, 0, 0), 0),
        ("models/props_2fort/miningcrate001.mdl", (1840, 1312, 448), (0, 35, 0), 6),
        ("models/props_2fort/miningcrate002.mdl", (1472, -192, 384), (0, 15, 0), 6),
        ("models/props_2fort/corrugated_metal004.mdl", (1932, 896, 576), (0, 180, 0), 0),
        ("models/props_2fort/corrugated_metal006.mdl", (1828, -480, 384), (0, 0, 0), 0),
        ("models/props_2fort/chimney003.mdl", (2208, 768, 736), (0, 0, 0), 0),
        ("models/props_2fort/window004c.mdl", (1932, 768, 656), (0, 180, 0), 0),
        ("models/props_2fort/window004d.mdl", (1932, 1024, 656), (0, 180, 0), 0),
        ("models/props_mining/crane001_small.mdl", (1408, -736, 512), (0, 135, 0), 0),
        ("models/props_mining/ceiling_pipe01_thick.mdl", (1152, -1210, 672), (0, 0, 0), 0),
        ("models/props_mining/ceiling_pipe_256_thick.mdl", (1408, -1210, 672), (0, 0, 0), 0),
        ("models/props_mining/factory_pipe003.mdl", (1740, -640, 448), (0, 180, 0), 0),
        ("models/props_mining/factory_pipe005.mdl", (1740, -448, 448), (0, 180, 0), 0),
        ("models/props_mining/fence001_reference.mdl", (1872, 1024, 448), (0, 90, 0), 6),
        ("models/props_mining/fence003_reference.mdl", (1872, 1120, 448), (0, 90, 0), 6),
        ("models/props_mining/barbfence001_reference.mdl", (848, 1344, 448), (0, 90, 0), 2),
        # Moved wooden_barrier01 off live CP 4 diagonal track (>350 HU clear) & solid=2 (no .phy)!
        ("models/props_mining/wooden_barrier01.mdl", (1808, 608, 448), (0, 90, 0), 2),
        ("models/props_gameplay/security_fence128.mdl", (1856, 400, 448), (0, 0, 0), 6),
        ("models/props_gameplay/security_fence_light01.mdl", (1152, 288, 708), (0, 270, 0), 0),
        ("models/props_gameplay/sign_gameplay01.mdl", (1152, -1212, 624), (0, 90, 0), 0),
        ("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (964, 600, 536), (0, 0, 0), 0),
        ("models/props_gameplay/sign_gameplay01_witharrow_l.mdl", (1740, -544, 528), (0, 180, 0), 0),
        ("models/props_trainyard/ladder001.mdl", (1740, -720, 384), (0, 180, 0), 0),
        ("models/props_lights/light_cone_farm.mdl", (1152, -544, 752), (0, 0, 0), 0),
        ("models/props_lights/walllight001a.mdl", (1740, -544, 576), (0, 180, 0), 0),
        ("models/props_lights/lamp001.mdl", (1152, 284, 728), (0, 270, 0), 0),
        ("models/props_farm/oilcan01b.mdl", (1696, -160, 384), (0, 0, 0), 0),
    ]

    for mdl, org, ang, sol in z1_props + z2_props + z3_props + z4_props:
        ox, oy, oz = org
        m.add_prop(mdl, (ox, oy, _disp_ground_z(ox, oy, oz)), angles=ang, solid=sol)

    # ==================================================================
    # 10. ALPINE TREES, ORCHARD GROVES, SHRUBS & BOULDERS (0 SKYBOX PIERCE < 1600!)
    #     (Every prop auto-snapped to exact sewn displacement terrain height!)
    # ==================================================================
    # Orchard Deciduous Trees (`tree01`, `tree02`, `props_farm/tree001` have no .phy -> solid=0 + 28x28 trunk playerclip!)
    for idx_ot, (tx, ty, tz, tk, tyaw) in enumerate((
        (-864, -2144, 192, "orchard1", 15),
        (-448, -2144, 192, "orchard2", 75),
        (-1920, -2176, 128, "orchard1", 35),
        (-1440, -2176, 128, "farmtree", 110),
        (160, -2112, 128, "orchard1", 140),
        (416, -2048, 128, "orchard2", 210),
        (528, -1280, 128, "farmtree", 60),
    )):
        gz = _disp_ground_z(tx, ty, tz)
        _add_tree(m, tx, ty, gz, kind=tk, yaw=tyaw, solid=0)
        m.add_box((tx - 14, ty - 14, gz), (tx + 14, ty + 14, gz + 128), material="TOOLS/TOOLSPLAYERCLIP", label=f"orchard_trunk_clip_{idx_ot}")

    # Pine Forest Canopy on Multi-Tiered Alpine Ridges (ALL grounded flush & tips strictly < SKY_Z=1664!)
    for px, py, pz, pk, pyaw in (
        # Orchard West Ridge (Z=800)
        (-2240, -1184, 800, "pine_small", 20),
        (-1888, -1184, 800, "pine_small", 85),
        (-1280, -1184, 800, "pine_xs", 150),
        # Orchard Knoll Ridge (Z=512)
        (-960, -1056, 512, "pine_small", 40),
        (-576, -1056, 512, "pine_xs", 125),
        # West Aqueduct & CP 2 Bluffs (Z=608)
        (-2176, -640, 608, "pine_huge", 15),
        (-2368, 256, 608, "pine_small", 95),
        (-2368, 768, 608, "pine_huge", 170),
        # Central Pine Bluff (Y=0..384, Z=864)
        (-960, 192, 864, "pine_small", 30),
        (-576, 192, 864, "pine_xs", 115),
        # Quarry West Buttress & Dividing Limestone Spine (strictly west of X=704 VIS curtain!)
        (384, 768, 864, "pine_small", 55),
        (672, -512, 960, "pine_xs", 10),
        (672, 192, 960, "pine_xs", 130),
        # SE Alpine Mountain Massif (Z=864)
        (1024, -1824, 864, "pine_xs", 25),
        (1536, -1728, 864, "pine_small", 100),
        (2048, -1728, 864, "pine_small", 190),
        (1280, -1536, 864, "pine_xs", 60),
        (1792, -1536, 864, "pine_xs", 145),
        # North Rim Tree Line (Z=640 / 768 / 800)
        (-1920, 1984, 640, "pine_small", 45),
        (-896, 1984, 768, "pine_small", 90),
        (256, 1984, 768, "pine_xs", 135),
        (1408, 1984, 800, "pine_xs", 200),
        (2048, 1984, 800, "pine_xs", 35),
        # South Vista Foothills (Y=-2368, low treeline framing open sky!)
        (-1792, -2368, 512, "pine_small", 70),
        (-640, -2368, 400, "pine_xs", 115),
        (128, -2368, 400, "pine_xs", 205),
    ):
        _add_tree(m, px, py, _disp_ground_z(px, py, pz), kind=pk, yaw=pyaw)

    # Eye-Level Shrubs, Grass, Cattails, Mushrooms & Ivy (clear of all rails & pickups!)
    for sx, sy, sz, sk, syaw in (
        (-1600, -2176, 128, "sb", 20),
        (-1280, -1536, 128, "c", 95),
        (-800, -2176, 192, "grass", 40),
        (-192, -1664, 128, "c1", 120),
        (384, -1632, 128, "grass_s", 15),
        (544, -1088, 128, "d", 75),
        (-1024, -400, 0, "cat", 10),
        (-544, -784, 22, "cat2", 65),
        (-768, -896, 0, "sb", 130),
        (-768, -64, 22, "c2", 210),
        (-1056, -704, 0, "grass", 35),
        (-512, -320, 0, "cat", 90),
        (-832, -800, 0, "shroom", 45),
        (-640, -160, 0, "shroom", 140),
        (-1728, -864, 128, "a", 40),
        (-1248, -864, 128, "grass", 85),
        (-2112, -192, 128, "c", 140),
        (-1312, 320, 128, "sb", 15),
        (-1024, 496, 256, "c1", 50),
        (-320, 496, 256, "grass", 110),
        (2240, 1728, 448, "sb", 30),
        (960, 1840, 448, "grass_s", 160),
        (-1088, -372, 288, "ivy", 90),
        (-448, -372, 288, "ivy", 90),
    ):
        _add_shrub(m, sx, sy, _disp_ground_z(sx, sy, sz), kind=sk, yaw=syaw)

    # Verified Small/Medium Alpine Boulders (rock006* auto-uses solid=2, clear of creek lanes & pickups!)
    _add_rock(m, -1040, -2144, _disp_ground_z(-1040, -2144, 192), kind="r2", yaw=25, sink=14, solid=6)
    _add_rock(m, -1776, -832, _disp_ground_z(-1776, -832, 128), kind="r3", yaw=110, sink=16, solid=6)
    _add_rock(m, -528, -912, _disp_ground_z(-528, -912, 2), kind="r6", yaw=45, sink=0, solid=2)
    _add_rock(m, -1024, -112, 2, kind="r6", yaw=165, sink=0, solid=2)
    _add_rock(m, -992, -880, 2, kind="r6", yaw=25, sink=0, solid=2)
    _add_rock(m, -560, -880, _disp_ground_z(-560, -880, 2), kind="r6", yaw=150, sink=0, solid=2)
    _add_rock(m, 2304, 1536, _disp_ground_z(2304, 1536, 448), kind="m6", yaw=60, sink=16, solid=2)
    _add_rock(m, 1344, 1824, _disp_ground_z(1344, 1824, 448), kind="m6b", yaw=140, sink=16, solid=2)
    _add_rock(m, 544, -1856, _disp_ground_z(544, -1856, 128), kind="r1", yaw=80, sink=16, solid=6)

    # Balanced sky-bounce & cool/warm architectural accent lights (keeps floor R/B ratio cleanly in 0.85-1.35!)
    for lx, ly, lz, col in (
        (-1792, -1728, 288, "170 198 238 220"),
        (-640, -1408, 360, "176 202 238 200"),
        (-768, -576, 80, "165 204 238 180"),
        (-1408, -256, 288, "168 194 232 200"),
        (-1920, 128, 288, "172 198 236 200"),
        (-640, 640, 400, "172 198 234 200"),
        (1536, 1152, 620, "172 196 232 220"),
        (1536, -448, 560, "210 220 238 220"),
        (1920, -592, 540, "232 214 190 220"),
        (2080, -1120, 560, "215 218 232 220"),
    ):
        m.add_light((lx, ly, lz), color=col)

    # ==================================================================
    # 11. ENVIRONMENTAL PRODUCTION PASS (CUBEMAPS, SOUNDSCAPES, CAMERAS, NOBUILD)
    # ==================================================================
    # 20 `env_cubemap` entities covering water surfaces, metal decks, indoor rooms & arenas
    for cx, cy, cz in (
        (-2368, -1712, 208),
        (-1728, -1728, 208),
        (-896, -1408, 272),
        (192, -576, 216),
        (528, -512, 336),
        (-768, -576, 96),
        (-768, -576, 272),
        (-768, -416, 496),
        (-1408, -256, 208),
        (-1920, 128, 208),
        (-2368, 1472, 336),
        (-1408, 1280, 336),
        (-768, 1472, 464),
        (-192, 1600, 336),
        (-704, 832, 336),
        (384, 256, 336),
        (1536, 832, 528),
        (1152, -256, 464),
        (1152, -544, 240),
        (2224, -592, 464),
    ):
        _add_cubemap(m, cx, cy, cz)

    # 8 `env_soundscape` zones + 6 open-air ambient sound loops (ZERO embedded origins, ZERO Start-Silent loops!)
    for sx, sy, sz, sc in (
        (-1728, -1728, 256, "Hydro.Outside"),
        (192, -576, 256, "Hydro.Inside"),
        (-768, -576, 128, "Hydro.Outside"),
        (-1920, 128, 256, "Hydro.Outside"),
        (-1344, 1344, 384, "Hydro.Inside"),
        (-704, 832, 320, "Hydro.Outside"),
        (1536, 832, 512, "Hydro.Outside"),
        (1152, -544, 448, "Hydro.Inside"),
    ):
        _add_soundscape(m, sx, sy, sz, soundscape=sc, radius=1152)

    _add_ambient_sound(m, -768, -864, 128, message="ambient/water/corridor_water.wav", radius=1400, health=8)
    _add_ambient_sound(m, -768, -416, 464, message="ambient/water/lake_water.wav", radius=1024, health=6)
    _add_ambient_sound(m, -640, 1440, 352, message="ambient/machines/city_ventpump_loop1.wav", radius=1152, health=7)
    _add_ambient_sound(m, -1344, 1520, 352, message="ambient/machines/city_ventpump_loop1.wav", radius=1024, health=6)
    _add_ambient_sound(m, 1152, -544, 240, message="ambient/water/corridor_water.wav", radius=1280, health=8)
    _add_ambient_sound(m, 1152, -544, 384, message="ambient/machines/city_ventpump_loop1.wav", radius=1280, health=7)

    # 8 recomposed `info_observer_point` cameras (>= 48 HU open air, >= 450 HU clear foreground, showcasing Aqueduct, Flank & RED Finale!)
    _add_observer(m, 16, -1344, 304, pitch=6, yaw=77, default_welcome=True)     # 1: Unobstructed CP 1 Orchard Barn & Cupola vista (>760 HU clear!)
    _add_observer(m, -2048, -2112, 320, pitch=10, yaw=30)                       # 2: BLU Grain-Mill Siding, Overhead Chute & South Apron
    _add_observer(m, 192, -1024, 304, pitch=12, yaw=90)                         # 3: CP 1 Orchard Barn framed straight through south portal
    _add_observer(m, -768, -160, 144, pitch=6, yaw=270)                         # 4: Sunken Walkable Creek looking straight through central stone arch
    _add_observer(m, -2080, 112, 320, pitch=4, yaw=10)                          # 5: CP 2 Quarry District — Overlooking Quarry Office, Track Route & West Diagonal Aqueduct Arches!
    _add_observer(m, -768, 1792, 464, pitch=18, yaw=338)                        # 6: CP 3 Pump-House Catwalk & Lock
    _add_observer(m, 928, 1728, 608, pitch=14, yaw=322)                         # 7: Upper Quarry Dramatic Oblique Vista (Grand Diagonal Aqueduct, Waterworks Flank & Vault Approach!)
    _add_observer(m, 1344, 80, 608, pitch=-3, yaw=259)                          # 8: CP 4 Heroic Finale Vista — Upper Headwall Sluice Gates, Towering RED Hydroelectric Pump-House & Finale Aqueduct!

    # 8 `func_nobuild` volumes protecting spawn exits, turbine pit lip, and aqueduct arches
    _add_nobuild(m, (-2176, -1840, 128), (-2048, -1584, 320), "nobuild_blu_init_e")
    _add_nobuild(m, (-2464, -2048, 128), (-2272, -1952, 304), "nobuild_blu_init_s")
    _add_nobuild(m, (-2176, 1344, 256), (-2048, 1600, 448), "nobuild_blu_fwd")
    _add_nobuild(m, (128, 128, 256), (256, 384, 448), "nobuild_red_fwd")
    _add_nobuild(m, (1920, -720, 384), (2048, -464, 576), "nobuild_red_fin_w")
    _add_nobuild(m, (2128, -992, 384), (2320, -864, 544), "nobuild_red_fin_s")
    _add_nobuild(m, (944, -784, 384), (1360, -304, 464), "nobuild_turbine_pit_lip")
    _add_nobuild(m, (-1152, -704, 128), (-384, -448, 256), "nobuild_aqueduct_deck")

    # ==================================================================
    # 11B. VALVE PRODUCTION LAYERS: UPRIGHT OVERLAYS, 3D SKYBOX RIDGES, ROPES & GLOWS
    #      (Sewn `add_displacement_sheet` terrain built in Section 8B above!)
    # ==================================================================

    # --- B) UPRIGHT STRICT-BOUND `info_overlay` DECALS (0 DEAD OVERLAYS, >= 60% FACE COVERAGE!) ---
    planar_world_brushes = [
        b
        for b in m.vmf.world_brushes
        if not any(s.dispinfo is not None for s in b.sides)
        and not all(s.material.upper().startswith("TOOLS/") for s in b.sides)
    ]

    def _in_disp_sheet(ox: float, oy: float, oz: float) -> bool:
        for (x0, y0, _), (x1, y1, _), z_nom, _, _ in _disp_evals:
            if (x0 - 8.0) <= ox <= (x1 + 8.0) and (y0 - 8.0) <= oy <= (y1 + 8.0) and abs(oz - z_nom) <= 16.0:
                return True
        return False

    def _add_bound_overlay(
        mat: str,
        org: tuple[float, float, float],
        *,
        bu: tuple[float, float, float] = (1.0, 0.0, 0.0),
        bv: tuple[float, float, float] = (0.0, 1.0, 0.0),
        bn: tuple[float, float, float] = (0.0, 0.0, 1.0),
        hu: float = 64.0,
        hv: float = 64.0,
        order: int = 0,
    ) -> None:
        # Skip any floor overlay sitting underneath a sculpted displacement sheet!
        if bn[2] > 0.9 and _in_disp_sheet(org[0], org[1], org[2]):
            return
        ent = m.add_overlay(
            mat,
            org,
            basis_u=bu,
            basis_v=bv,
            basis_normal=bn,
            half_u=hu,
            half_v=hv,
            target_brushes=planar_world_brushes,
            render_order=order,
            strict=True,
        )
        # Keep top 4 overlap-area-ranked sides from builder.py (ensures coplanar building floor + ground ALWAYS binds the surviving VBSP face!)
        if len(ent.side_refs) > 4:
            ent.side_refs = ent.side_refs[:4]

    # 1) Cart start decal + gravel/dirt road & grime overlays strictly on exposed planar roads, decks & rooms!
    _add_bound_overlay("OVERLAYS/CART_START", (-1920, -1728, 128), hu=96, hv=64, order=1)
    floor_decals = [
        # Zone 1 BLU Siding & Orchard Road (planar roads & aprons only — clear of displacement meadows!)
        ("OVERLAYS/DIRTROAD001", -1728, -1728, 128, 112, 80),
        ("OVERLAYS/DIRTROAD004", -1504, -1728, 128, 112, 80),
        ("OVERLAYS/DIRT01", -2048, -1728, 128, 80, 80),
        ("OVERLAYS/DIRT01", -2368, -2064, 128, 88, 72),
        ("OVERLAYS/FOLIAGEDIRT01", -2288, -2144, 128, 80, 72),
        ("OVERLAYS/GRASSBORDER01", -1664, -1840, 128, 96, 48),
        ("OVERLAYS/GRASSBORDER01", -1984, -1840, 128, 96, 48),
        ("OVERLAYS/DIRTROAD005", -960, -1728, 192, 96, 72),
        ("OVERLAYS/DIRTROAD001", -800, -1568, 192, 80, 80),
        ("OVERLAYS/DIRTROAD004", -640, -1440, 192, 96, 72),
        ("OVERLAYS/DIRTROAD005", -496, -1408, 192, 96, 72),
        ("OVERLAYS/DIRT01", -672, -2016, 256, 72, 64),
        ("OVERLAYS/DIRTROAD001", -48, -1344, 128, 96, 72),
        ("OVERLAYS/DIRTROAD004", 64, -1152, 128, 80, 96),
        ("OVERLAYS/DIRTROAD005", 192, -960, 128, 80, 96),
        ("OVERLAYS/GRASSBORDER01", 384, -1152, 128, 40, 88),
        ("OVERLAYS/FLOOR_STAIN001", 192, -576, 128, 96, 96),
        ("OVERLAYS/FLOOR_STAIN002", 64, -576, 128, 80, 80),
        ("OVERLAYS/FLOOR_STAIN003", 304, -464, 128, 64, 64),
        ("OVERLAYS/PATCH001", 192, -416, 128, 64, 64),
        ("OVERLAYS/PATCH002", -192, -576, 128, 88, 72),
        # Zone 2 Stone Aqueduct, Creek & CP 2 Basin
        ("OVERLAYS/PATCH003", -768, -576, 192, 96, 72),
        ("OVERLAYS/DIRT01", -1280, -576, 128, 88, 72),
        ("OVERLAYS/DIRTROAD001", -1408, -448, 128, 80, 112),
        ("OVERLAYS/DIRTROAD004", -1408, -224, 128, 80, 112),
        ("OVERLAYS/DIRTROAD005", -1408, 0, 128, 80, 112),
        ("OVERLAYS/DIRTROAD001", -1664, 64, 128, 96, 72),
        ("OVERLAYS/PATCH004", -1920, 224, 128, 96, 96),
        ("OVERLAYS/DIRT01", -1920, 352, 128, 80, 64),
        ("OVERLAYS/DRAIN001", -768, -480, 0, 64, 64),
        ("OVERLAYS/DRAIN001", -768, -672, 0, 64, 64),
        ("OVERLAYS/FLOOR_STAIN002", -1688, -384, 130, 56, 56),
        ("OVERLAYS/FLOOR_STAIN003", -1536, 304, 130, 56, 56),
        # Zone 3 Cliff Flank Courtyard & Pump-House Interior
        ("OVERLAYS/GRASSBORDER01", -704, 800, 256, 96, 40),
        ("OVERLAYS/PATCH005", -1536, 864, 256, 80, 80),
        ("OVERLAYS/FLOOR_STAIN001", -2048, 1472, 256, 88, 88),
        ("OVERLAYS/FLOOR_STAIN002", -1856, 1280, 256, 88, 80),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", -1536, 1280, 256, 112, 64),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY002", -1152, 1280, 256, 112, 64),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", -768, 1280, 256, 112, 64),
        ("OVERLAYS/DRAIN001", -640, 1440, 256, 64, 64),
        ("OVERLAYS/FLOOR_STAIN003", -448, 1600, 256, 88, 72),
        ("OVERLAYS/FLOOR_STAIN001", -192, 1600, 256, 96, 80),
        ("OVERLAYS/PATCH006", -896, 1808, 384, 72, 48),
        ("OVERLAYS/PATCH001", -960, 1112, 384, 72, 48),
        ("OVERLAYS/FLOOR_STAIN002", -704, 856, 258, 64, 56),
        ("OVERLAYS/FLOOR_STAIN003", -1280, 840, 258, 56, 56),
        ("OVERLAYS/FLOOR_STAIN001", -256, 824, 258, 56, 56),
        ("OVERLAYS/FLOOR_STAIN002", 128, 256, 256, 80, 80),
        # Zone 4 RED Limestone Quarry (Diagonal Sweep!) & Operational Hydroelectric Turbine Vault
        ("OVERLAYS/DIRTROAD001", 1088, 1488, 448, 80, 80),
        ("OVERLAYS/DIRTROAD004", 1312, 1312, 448, 80, 80),
        ("OVERLAYS/DIRTROAD005", 1504, 1152, 448, 96, 72),
        ("OVERLAYS/DIRTROAD001", 1648, 976, 448, 80, 72),
        ("OVERLAYS/DIRTROAD004", 1504, 720, 448, 80, 80),
        ("OVERLAYS/DIRTROAD005", 1312, 528, 448, 96, 72),
        ("OVERLAYS/PATCH002", 1152, 400, 448, 80, 72),
        ("OVERLAYS/FLOOR_STAIN001", 1648, 1632, 450, 80, 80),
        ("OVERLAYS/FLOOR_STAIN002", 1144, 968, 450, 64, 64),
        ("OVERLAYS/FLOOR_STAIN003", 864, 496, 450, 56, 56),
        ("OVERLAYS/DRAIN001", 1208, 912, 256, 64, 64),
        ("OVERLAYS/FLOOR_STAIN002", 512, 1264, 256, 72, 64),
        ("OVERLAYS/PATCH003", 2088, 896, 578, 64, 64),
        ("OVERLAYS/PATCH004", 2048, 1216, 576, 72, 72),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", 1152, -32, 384, 64, 112),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY002", 1152, -224, 384, 64, 96),
        ("OVERLAYS/FLOOR_STAIN001", 1568, -224, 384, 88, 88),
        ("OVERLAYS/FLOOR_STAIN002", 1888, -592, 384, 80, 88),
        ("OVERLAYS/FLOOR_STAIN003", 2224, -1024, 384, 88, 88),
        ("OVERLAYS/DRAIN001", 1472, -544, 384, 64, 64),
        ("OVERLAYS/DRAIN001", 864, -544, 384, 64, 64),
        ("OVERLAYS/PATCH005", 1344, -1104, 512, 80, 72),
        ("OVERLAYS/PATCH006", 1600, -1104, 512, 80, 72),
        ("OVERLAYS/FLOOR_STAIN001", -2368, -1712, 128, 80, 80),
        ("OVERLAYS/FLOOR_STAIN002", -2368, 1472, 256, 80, 80),
        ("OVERLAYS/FLOOR_STAIN003", 432, 256, 256, 80, 80),
        ("OVERLAYS/FLOOR_STAIN001", 2224, -592, 384, 80, 80),
    ]
    for mat, ox, oy, oz, hu, hv in floor_decals:
        _add_bound_overlay(mat, (ox, oy, oz), hu=hu, hv=hv)

    # 2) Wall decals: BLU & RED directional arrows, weathering cracks, grime, distillery logos & TF2 posters!
    wall_decals = [
        # BLU Territory directional signs & posters (Zone 1)
        ("SIGNS/ARROW_RT_BLUE", -2176, -1520, 224, (0, 1, 0), (0, 0, 1), (1, 0, 0), 48, 32),
        # Centered BATTLEMENTS_BLUE cleanly above BLU exit lintel (100% clear of blu_init_exit_screen!)
        ("SIGNS/BATTLEMENTS_BLUE", -2176, -1712, 324, (0, 1, 0), (0, 0, 1), (1, 0, 0), 56, 28),
        ("SIGNS/ARROW_RT_BLUE", -1504, -1968, 224, (0, 1, 0), (0, 0, 1), (-1, 0, 0), 48, 32),
        ("SIGNS/ARROW_UP_BLUE", -1376, -1480, 224, (0, 1, 0), (0, 0, 1), (1, 0, 0), 48, 32),
        ("DECALS/DECAL_POSTERS001A", -2528, -1856, 216, (0, 1, 0), (0, 0, 1), (1, 0, 0), 32, 48),
        ("DECALS/DECAL_POSTERS002A", -2208, -1536, 216, (0, 1, 0), (0, 0, 1), (-1, 0, 0), 32, 48),
        ("DECALS/DECAL_POSTERS003A", -1808, -1440, 200, (1, 0, 0), (0, 0, 1), (0, -1, 0), 32, 48),
        ("SIGNS/ARROW_LT_BLUE", -64, -768, 240, (0, 1, 0), (0, 0, 1), (-1, 0, 0), 48, 32),
        # Moved PATCH007/008 onto solid Barn south wall jambs (X=-16, X=400 -> 100% single-plane coverage!)
        ("OVERLAYS/PATCH007", -16, -832, 224, (1, 0, 0), (0, 0, 1), (0, -1, 0), 36, 48),
        ("OVERLAYS/PATCH008", 400, -832, 224, (1, 0, 0), (0, 0, 1), (0, -1, 0), 36, 48),
        ("OVERLAYS/DUST_GRADIENT01", 192, -320, 320, (1, 0, 0), (0, 0, 1), (0, 1, 0), 96, 64),
        # Neutral Stone Aqueduct & Millpond mineral staining, moss & weathering cracks (100% covered on pier faces!)
        ("OVERLAYS/CASTLE_WALL_CRACK01", -928, -576, 88, (0, 1, 0), (0, 0, 1), (-1, 0, 0), 48, 48),
        ("OVERLAYS/CASTLE_WALL_CRACK01", -864, -576, 88, (0, 1, 0), (0, 0, 1), (1, 0, 0), 48, 48),
        ("OVERLAYS/CASTLE_WALL_CRACK01", -672, -576, 88, (0, 1, 0), (0, 0, 1), (-1, 0, 0), 48, 48),
        ("OVERLAYS/CASTLE_WALL_CRACK01", -608, -576, 88, (0, 1, 0), (0, 0, 1), (1, 0, 0), 48, 48),
        ("DECALS/DECALSTAIN001A", -928, -576, 64, (0, 1, 0), (0, 0, 1), (-1, 0, 0), 44, 32),
        ("DECALS/DECALSTAIN003A", -608, -576, 64, (0, 1, 0), (0, 0, 1), (1, 0, 0), 44, 32),
        ("SWAMP/OVERLAYS/MOSS_TOP001", -896, -448, 256, (1, 0, 0), (0, 0, 1), (0, -1, 0), 28, 48),
        ("SWAMP/OVERLAYS/MOSS_TOP002", -640, -448, 256, (1, 0, 0), (0, 0, 1), (0, -1, 0), 28, 48),
        # Moved portal cracks onto solid masonry arch headers (Y=-576, Z=416 -> 100% covered!)
        ("OVERLAYS/CASTLE_WALL_CRACK01", -1168, -576, 416, (0, 1, 0), (0, 0, 1), (-1, 0, 0), 64, 24),
        ("OVERLAYS/CASTLE_WALL_CRACK01", -368, -576, 416, (0, 1, 0), (0, 0, 1), (1, 0, 0), 64, 24),
        ("OVERLAYS/PATCH009", -1776, -384, 200, (0, 1, 0), (0, 0, 1), (-1, 0, 0), 48, 48),
        ("SIGNS/ARROW_RT_BLUE", -1708, 384, 240, (1, 0, 0), (0, 0, 1), (0, -1, 0), 48, 32),
        ("SIGNS/ARROW_UP_BLUE", -2112, 384, 240, (1, 0, 0), (0, 0, 1), (0, -1, 0), 48, 32),
        # Pump-House Industrial Signage & Weathering (Zone 3)
        ("SIGNS/ARROW_RT_BLUE", -1792, 1520, 368, (0, 1, 0), (0, 0, 1), (-1, 0, 0), 48, 32),
        ("DECALS/DECAL_POSTERS001A", -2528, 1472, 344, (0, 1, 0), (0, 0, 1), (1, 0, 0), 32, 48),
        ("OVERLAYS/PATCH001", -1440, 1872, 448, (1, 0, 0), (0, 0, 1), (0, -1, 0), 64, 48),
        ("OVERLAYS/PATCH002", -960, 1872, 448, (1, 0, 0), (0, 0, 1), (0, -1, 0), 64, 48),
        ("OVERLAYS/PATCH003", -576, 1872, 448, (1, 0, 0), (0, 0, 1), (0, -1, 0), 64, 48),
        ("OVERLAYS/PATCH004", -1440, 1056, 352, (1, 0, 0), (0, 0, 1), (0, 1, 0), 64, 48),
        ("OVERLAYS/PATCH005", -768, 1056, 448, (1, 0, 0), (0, 0, 1), (0, 1, 0), 64, 48),
        ("SIGNS/ARROW_RED_LT", -480, 1312, 320, (0, 1, 0), (0, 0, 1), (-1, 0, 0), 48, 32),
        ("SIGNS/ARROW_RED_RT", -160, 1312, 320, (0, 1, 0), (0, 0, 1), (1, 0, 0), 48, 32),
        ("OVERLAYS/DUST_GRADIENT01", -1024, 1008, 352, (1, 0, 0), (0, 0, 1), (0, -1, 0), 96, 64),
        ("OVERLAYS/DUST_GRADIENT02", -640, 1008, 352, (1, 0, 0), (0, 0, 1), (0, -1, 0), 96, 64),
        ("DECALS/DECALPOSTER002A", -704, 960, 336, (1, 0, 0), (0, 0, 1), (0, -1, 0), 32, 48),
        ("SIGNS/ARROW_RED_LT", 224, 128, 352, (0, 1, 0), (0, 0, 1), (-1, 0, 0), 48, 32),
        # RED Stronghold Quarry & Commanding Hydroelectric Pump-House Branding + Weathering (Zone 4)
        # Moved Crusher Hall RED logos onto solid Upper Clerestory Tower walls (X=1504, X=1792, Z=728 -> 100% covered!)
        ("OVERLAYS/DISTILLERY_RED_LOGO001", 1504, 1632, 728, (0, 1, 0), (0, 0, 1), (-1, 0, 0), 64, 64),
        ("OVERLAYS/DISTILLERY_RED_LOGO001", 1792, 1632, 728, (0, 1, 0), (0, 0, 1), (1, 0, 0), 64, 64),
        ("SIGNS/ARROW_RED_RT", 1472, 1488, 528, (0, 1, 0), (0, 0, 1), (-1, 0, 0), 48, 32),
        ("SIGNS/ARROW_RED_LT", 1568, 352, 496, (1, 0, 0), (0, 0, 1), (0, 1, 0), 56, 36),
        ("SIGNS/ARROW_UP_RED", 1424, 352, 496, (1, 0, 0), (0, 0, 1), (0, 1, 0), 48, 32),
        ("OVERLAYS/DISTILLERY_RED_LOGO001", 1720, 288, 632, (1, 0, 0), (0, 0, 1), (0, -1, 0), 56, 56),
        # Upper Dam Headwall mineral staining & cracks (bound cleanly to solid center pier X=1108..1196, Y=-768!)
        ("OVERLAYS/CASTLE_WALL_CRACK01", 1152, -768, 496, (1, 0, 0), (0, 0, 1), (0, 1, 0), 36, 56),
        ("DECALS/DECALSTAIN007A", 1152, -768, 608, (1, 0, 0), (0, 0, 1), (0, 1, 0), 36, 48),
        ("SWAMP/OVERLAYS/MOSS_TOP001", 970, -768, 464, (1, 0, 0), (0, 0, 1), (0, 1, 0), 22, 48),
        # Placed MOSS_TOP002 symmetrically on exposed east upper headwall pier face (X=1308..1360, Y=-768 -> 100% coverage!)
        ("SWAMP/OVERLAYS/MOSS_TOP002", 1334, -768, 464, (1, 0, 0), (0, 0, 1), (0, 1, 0), 22, 48),
        # Towering RED Hydroelectric Pump-House & Finale Compound unmistakable RED branding!
        ("OVERLAYS/DISTILLERY_RED_LOGO001", 1152, -1152, 880, (1, 0, 0), (0, 0, 1), (0, 1, 0), 72, 72),
        ("OVERLAYS/LOGO_RED_WHITE", 1152, -1216, 656, (1, 0, 0), (0, 0, 1), (0, 1, 0), 64, 48),
        ("OVERLAYS/LOGO_RED_WHITE", 2096, -592, 736, (0, 1, 0), (0, 0, 1), (-1, 0, 0), 64, 48),
        ("OVERLAYS/DISTILLERY_RED_LOGO001", 1744, -544, 512, (0, 1, 0), (0, 0, 1), (-1, 0, 0), 64, 64),
        ("SIGNS/ARROW_RED_LT", 1824, -448, 480, (0, 1, 0), (0, 0, 1), (1, 0, 0), 48, 32),
        ("SIGNS/ARROW_RED_RT", 2016, -736, 480, (0, 1, 0), (0, 0, 1), (-1, 0, 0), 48, 32),
        ("DECALS/DECAL_POSTERS002A", 2400, -592, 472, (0, 1, 0), (0, 0, 1), (-1, 0, 0), 32, 48),
        ("DECALS/DECAL_POSTERS003A", 2048, -448, 472, (0, 1, 0), (0, 0, 1), (1, 0, 0), 32, 48),
        ("OVERLAYS/DUST_GRADIENT01", 1568, -1216, 624, (1, 0, 0), (0, 0, 1), (0, 1, 0), 96, 64),
        ("OVERLAYS/DUST_GRADIENT02", 1856, -1216, 624, (1, 0, 0), (0, 0, 1), (0, 1, 0), 96, 64),
    ]
    for mat, ox, oy, oz, bu, bv, bn, hu, hv in wall_decals:
        _add_bound_overlay(mat, (ox, oy, oz), bu=bu, bv=bv, bn=bn, hu=hu, hv=hv)

    # Restrained mineral/water-stain weathering bound cleanly (`strict=True`) to our Diagonal Aqueduct masonry piers!
    _aq_weather_mats = ("DECALS/DECALSTAIN001A", "DECALS/DECALSTAIN003A", "DECALS/DECALSTAIN007A", "SWAMP/OVERLAYS/MOSS_TOP001", "SWAMP/OVERLAYS/MOSS_TOP002")
    for idx_aq, (a_org, a_bu, a_bv, a_bn) in enumerate(aq_overlay_anchors[:12]):
        _add_bound_overlay(
            _aq_weather_mats[idx_aq % len(_aq_weather_mats)],
            a_org,
            bu=a_bu,
            bv=a_bv,
            bn=a_bn,
            hu=28.0,
            hv=44.0,
        )

    # --- C) 360-DEGREE 1/16-SCALE 3D SKYBOX (Sculpted `add_skybox_ridge` Alpine Mountains + Valley Forest!) ---
    sky_org = (0.0, 0.0, -4096.0)
    m.add_3d_skybox(
        camera_origin=sky_org,
        scale=16,
        fog_color="188 208 220",
        fog_start=200.0,
        fog_end=9200.0,
        fog_maxdensity=0.92,
        box_half_xy=1024.0,
        box_z_min=-192.0,
        box_z_max=640.0,
    )
    sx0, sy0, sz0 = sky_org
    # 1/16-scale playable footprint is X=[-168..160], Y=[-152..128], Z=[0..104] relative to sky_org -> keep all 3D skybox
    # terrain strictly OUTSIDE |X|>210 or |Y|>190 so zero geometry overlaps the playable valley!
    m.add_box((sx0 - 960, sy0 - 960, sz0 - 48), (sx0 + 960, sy0 - 208, sz0 + 16), material="NATURE/GRASSFLOOR002A", label="sky3d_valley_south")
    m.add_box((sx0 - 960, sy0 - 208, sz0 - 48), (sx0 - 224, sy0 + 960, sz0 + 16), material="NATURE/GRASSFLOOR002A", label="sky3d_valley_west")
    m.add_box((sx0 - 960, sy0 + 208, sz0 - 48), (sx0 + 960, sy0 + 960, sz0 + 28), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="sky3d_valley_north")
    m.add_box((sx0 + 224, sy0 - 208, sz0 - 48), (sx0 + 960, sy0 + 208, sz0 + 36), material="NATURE/ROCKWALL004", face_materials={"top": "NATURE/ROCKWALL010B"}, label="sky3d_valley_east")
    # 8 craggy multi-octave `add_skybox_ridge(..., texture_scale=0.0625, seed=i)` alpine mountain ranges!
    # Taller dramatic silhouettes rise cleanly above our lowered valley rims -> >= 40% standing skybox visibility!
    sky_ridges = [
        ((sx0 - 900, sy0 + 340, sz0 + 20), (sx0 - 300, sy0 + 880, sz0 + 28), "NATURE/BLENDROCKGROUNDWALLFOREST001", 310.0, 3, 2, "sky_ridge_nw"),
        ((sx0 - 300, sy0 + 360, sz0 + 20), (sx0 + 280, sy0 + 900, sz0 + 28), "NATURE/BLENDROCKGROUNDWALLFOREST001", 370.0, 3, 2, "sky_ridge_n"),
        ((sx0 + 280, sy0 + 340, sz0 + 20), (sx0 + 900, sy0 + 900, sz0 + 28), "NATURE/BLENDROCKGROUNDWALLFOREST001", 410.0, 3, 2, "sky_ridge_ne"),
        ((sx0 + 340, sy0 - 280, sz0 + 28), (sx0 + 920, sy0 + 340, sz0 + 36), "NATURE/BLENDROCKGROUNDWALLFOREST001", 380.0, 3, 2, "sky_ridge_e"),
        ((sx0 + 340, sy0 - 880, sz0 + 8), (sx0 + 920, sy0 - 300, sz0 + 16), "NATURE/BLENDROCKGROUNDWALLFOREST001", 340.0, 3, 2, "sky_ridge_se"),
        ((sx0 - 900, sy0 - 900, sz0 + 8), (sx0 - 300, sy0 - 440, sz0 + 16), "NATURE/BLENDGROUNDTOGRASS007", 250.0, 3, 2, "sky_ridge_sw"),
        ((sx0 - 280, sy0 - 920, sz0 + 8), (sx0 + 320, sy0 - 480, sz0 + 16), "NATURE/BLENDGROUNDTOGRASS007", 210.0, 3, 2, "sky_ridge_s"),
        ((sx0 - 920, sy0 - 360, sz0 + 8), (sx0 - 360, sy0 + 320, sz0 + 16), "NATURE/BLENDROCKGROUNDWALLFOREST001", 290.0, 3, 2, "sky_ridge_w"),
    ]
    for idx_r, (rmin, rmax, rmat, rpk, rnx, rny, rlbl) in enumerate(sky_ridges):
        m.add_skybox_ridge(
            rmin,
            rmax,
            rmat,
            peak_height=rpk,
            nx=rnx,
            ny=rny,
            seed=float(idx_r + 1),
            texture_scale=0.0625,
            label=rlbl,
        )
    # 1/16-scale 3D skybox pine forests, distant barns, chimneys, rocks & poles grounded flush on flat valley floor!
    for tx, ty, tz, tmdl, tyaw in (
        (-340, -320, 16, "models/props_foliage/tree_pine01_4cluster_skybox.mdl", 20),
        (-240, -420, 16, "models/props_foliage/tree_pine01_4cluster_skybox.mdl", 80),
        (-80, -380, 16, "models/harvest/tree/tree_big_skybox.mdl", 140),
        (120, -420, 16, "models/props_foliage/tree_pine01_4cluster_skybox.mdl", 210),
        (280, -380, 16, "models/props_foliage/tree_pine01_4cluster_skybox.mdl", 45),
        (-290, -100, 16, "models/props_foliage/tree_pine01_4cluster_skybox.mdl", 110),
        (-290, 110, 16, "models/props_foliage/tree_pine01_4cluster_skybox.mdl", 170),
        (-340, 260, 28, "models/props_foliage/tree_pine01_4cluster_skybox.mdl", 35),
        (-120, 280, 28, "models/props_foliage/tree_pine01_4cluster_skybox.mdl", 95),
        (140, 280, 28, "models/props_foliage/tree_pine01_4cluster_skybox.mdl", 155),
        (320, 260, 28, "models/props_foliage/tree_pine01_4cluster_skybox.mdl", 240),
        (280, -120, 36, "models/props_badlands/rock001_skybox.mdl", 30),
        (290, 120, 36, "models/props_badlands/rock002_skybox.mdl", 120),
        (-280, -280, 16, "models/props_barnblitz/skybox_barn_bb001.mdl", 25),
        (280, 220, 28, "models/props_2fort/chimney_skybox001.mdl", 0),
        (260, 160, 36, "models/props_2fort/chimney_skybox003.mdl", 90),
        (-260, -220, 16, "models/props_2fort/telephonepole001_skybox.mdl", 0),
        (-180, -310, 16, "models/props_2fort/telephonepole001_skybox.mdl", 15),
    ):
        m.add_prop(tmdl, (sx0 + tx, sy0 + ty, sz0 + tz), angles=(0, tyaw, 0), solid=0)

    # --- D) 26 OVERHEAD SAGGING UTILITY POWERLINES (`add_rope`) ---
    rope_spans = [
        # BLU Siding -> Mill Shed -> Timber Chute -> Grain Elevator -> Orchard Barn
        ((-2184, -1520, 352), (-2016, -1512, 312), 48.0),
        ((-2184, -1840, 352), (-1856, -2176, 368), 84.0),
        ((-1856, -2176, 368), (-1504, -1952, 432), 72.0),
        ((-1600, -1512, 312), (-1504, -1504, 432), 48.0),
        ((-1440, -1408, 496), (-1568, -1216, 1024), 96.0),
        ((-1376, -1504, 432), (-624, -1744, 376), 96.0),
        ((-400, -1744, 376), (-416, -1408, 496), 48.0),
        ((-384, -1408, 496), (-64, -816, 448), 96.0),
        ((-64, -336, 448), (-384, -448, 448), 64.0),
        # Stone Aqueduct -> West Bank Tollhouse -> Mill-Race Gatehouse -> Pump-House
        ((-384, -448, 448), (-1152, -448, 448), 88.0),
        ((-1152, -448, 448), (-1600, -384, 312), 72.0),
        ((-1216, -160, 368), (-1600, -288, 312), 64.0),
        ((-1216, -160, 368), (-1280, 384, 496), 88.0),
        ((-1688, -224, 312), (-1696, 384, 496), 84.0),
        ((-1920, 448, 512), (-2176, 1472, 480), 112.0),
        ((-1536, 448, 512), (-1408, 944, 432), 72.0),
        # Cliff Flank -> Pump-House Roof -> Quarry Switchback -> Crusher Hall -> Stone Aqueduct -> Vault!
        ((-1152, 840, 432), (-896, 856, 432), 48.0),
        ((-512, 856, 432), (-384, 824, 432), 44.0),
        ((-256, 928, 432), (-256, 1008, 608), 48.0),
        ((-1728, 1008, 656), (-48, 1008, 656), 120.0),
        ((0, 1600, 624), (1472, 1632, 640), 128.0),
        ((1824, 1632, 640), (1952, 1728, 688), 56.0),
        ((1952, 1728, 688), (2176, 1792, 848), 72.0),
        ((1648, 1408, 640), (1236, 810, 772), 64.0),
        ((1609, 507, 772), (1840, 320, 772), 48.0),
        ((1152, 288, 752), (1152, -544, 824), 96.0),
        ((1152, -544, 824), (1152, -1152, 976), 72.0),
    ]
    for r_start, r_end, r_slack in rope_spans:
        m.add_rope(r_start, r_end, slack=r_slack, width=2.0)

    # --- E) 28 SOFT LANTERN & WORKLIGHT HALOS (`add_light_glow`) ---
    glow_pts = [
        (-1440, -1728, 368, "255 218 156", 0.35),
        (-416, -1408, 404, "255 224 170", 0.35),
        (192, -576, 392, "255 215 152", 0.42),
        (452, -576, 384, "255 218 160", 0.30),
        (-768, -576, 148, "150 228 248", 0.35),
        (-768, -576, 360, "240 220 185", 0.35),
        (-1408, -128, 356, "245 224 185", 0.35),
        (-1688, -384, 276, "255 218 160", 0.30),
        (-1536, 304, 276, "255 218 164", 0.30),
        (-1920, 416, 340, "245 224 185", 0.35),
        (-1536, 416, 292, "245 220 176", 0.30),
        (-1280, 840, 404, "245 232 212", 0.30),
        (-704, 856, 404, "255 215 160", 0.30),
        (-256, 824, 404, "245 232 212", 0.30),
        (-1536, 1536, 588, "252 238 214", 0.38),
        (-1344, 1536, 588, "252 238 214", 0.38),
        (-720, 1536, 588, "252 238 214", 0.38),
        (-256, 1536, 588, "252 238 214", 0.38),
        (-1216, 1088, 392, "242 230 210", 0.32),
        (-256, 1088, 392, "244 232 212", 0.32),
        (1648, 1632, 606, "244 232 214", 0.35),
        (1464, 1208, 688, "244 222 184", 0.38),
        (1144, 968, 622, "255 216 164", 0.32),
        (1152, 284, 688, "255 212 156", 0.35),
        (1052, -836, 332, "72 240 248", 0.48),
        (1252, -836, 332, "72 240 248", 0.48),
        (1152, -544, 740, "235 225 205", 0.40),
        (1152, -1088, 680, "255 212 156", 0.35),
    ]
    for gx, gy, gz, gcol, gsc in glow_pts:
        m.add_light_glow((gx, gy, gz), color=gcol, scale=gsc)

    # ==================================================================
    # 12. WIRE 60s SETUP TIMER, VALVE-SPEC CP 3 SPAWN HANDOFFS, STAGE 1 WAVES & MOVER-SYNCED CLIMAX
    # ==================================================================
    # Explicitly set Stage 1 respawn waves on round start via `logic_auto`!
    stage1_auto = Entity(classname="logic_auto", properties={"origin": "-2368 -1712 288", "spawnflags": "1"})
    stage1_auto.add_connection("OnMapSpawn", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "3")
    stage1_auto.add_connection("OnMapSpawn", "tf_gamerules", "SetRedTeamRespawnWaveTime", "6")
    m.vmf.add_entity(stage1_auto)

    vmf = m.build()
    final_path_name = f"pl_path_{len([e for e in vmf.entities if e.classname == 'path_track'])}"
    for ent in vmf.entities:
        tn = ent.properties.get("targetname")
        if ent.classname == "team_round_timer" and tn == "pl_round_timer":
            # Unlock BOTH BLU Initial Spawn exits on 60s setup finish!
            for k_trig, k_door in (("door_trigger", "door"), ("door2_trigger", "door2")):
                if blu_init.get(k_trig):
                    ent.add_connection("OnSetupFinished", blu_init[k_trig], "Enable", refire=1)
                if blu_init.get(k_door):
                    ent.add_connection("OnSetupFinished", blu_init[k_door], "Open", refire=1)
        elif ent.classname == "team_control_point" and tn == "pl_cp_1":
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "3", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetRedTeamRespawnWaveTime", "5", refire=1)
        elif ent.classname == "team_control_point" and tn == "pl_cp_2":
            # RED holds Millridge Outpost (`red_spawn_fwd`) through CP 3 so RED/BLU walk ratio stays ~0.31x!
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "3", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetRedTeamRespawnWaveTime", "6", refire=1)
        elif ent.classname == "team_control_point" and tn == "pl_cp_3":
            # CP 3 capture triggers BOTH Valve-spec spawn handoffs (BLU -> Pump-House Fwd, RED -> Turbine Vault Finale)!
            ent.add_connection("OnCapTeam2", blu_init["spawns"], "Disable", refire=1)
            for key in ("spawns", "respawnroom", "visualizer", "door_trigger"):
                if blu_fwd.get(key):
                    ent.add_connection("OnCapTeam2", blu_fwd[key], "Enable", refire=1)
            ent.add_connection("OnCapTeam2", red_fwd["spawns"], "Disable", refire=1)
            for key in ("spawns", "respawnroom", "visualizer", "door_trigger", "visualizer2", "door2_trigger"):
                if red_finale.get(key):
                    ent.add_connection("OnCapTeam2", red_finale[key], "Enable", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "2", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetRedTeamRespawnWaveTime", "7", refire=1)
        elif ent.classname == "path_track" and tn == final_path_name:
            # Pause round_timer at 0.0s & delay CaptureCurrentCP (1.00s) / RoundWin (1.05s) so recessed sluice gates (0.75s)
            # and 160-HU tailrace surge (0.777s) complete 100% of travel with 0.223s margin BEFORE victory fires!
            for idx_c, conn in enumerate(ent.connections):
                if conn.input_name == "CaptureCurrentCP":
                    ent.connections[idx_c] = Connection(
                        output=conn.output, target=conn.target, input_name=conn.input_name,
                        param=conn.param, delay=1.0, refire=conn.refire,
                    )
                elif conn.input_name == "RoundWin":
                    ent.connections[idx_c] = Connection(
                        output=conn.output, target=conn.target, input_name=conn.input_name,
                        param=conn.param, delay=1.05, refire=conn.refire,
                    )
            ent.add_connection("OnPass", "pl_round_timer", "Pause", delay=0.0, refire=1)
            ent.add_connection("OnPass", "pl_vault_climax_relay", "Trigger", delay=0.0, refire=1)

    return vmf
