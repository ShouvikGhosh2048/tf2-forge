"""4-Point Single-Stage Payload map (`pl_glacier_relay`) — "Arctic Weather Station & Ice-Cavern Tunnel" (Round 2).

Full Valve-scale Payload (~13,700 HU track, `cart_style="bomb"`, standard 50/70/90 HU/s cart speeds,
352 HU elevation span across 5 elevation tiers: Z=0 -> 160 -> 64 -> 160 -> 224 -> 352 -> 256, ~19% sloped)
transitioning from an alpine snowbound BLU logistics outpost into warm Spytech subterranean interiors
and RED's octagonal geothermal reactor dome.

Pre-Authoring Combat Diagrams:
  - CP 1 "Outpost Ridge" (~3,004 HU, Z=0 -> 160):
      * BLU Staging: Dual-exit snowbound logistics outpost (`+x` yard gate + screened `+y` North Logistics Alley)
        with cover behind fuel tank, concrete barrier, and BLU Snow-Shed Depot (`Z=160` deck).
      * RED Hold / Sentry: Outpost Ridge Timber Gatehouse + contestable Outpost Watch-Lodge (`Z=320` roof deck).
      * 3-Lane Separation: Center 1:4 cart ramp; occluded North Timber Snow-Shed flank ramp (forces 90-deg
        defender turn); South snow-bank climb; two-sided `24.4-deg` ramps onto Watch-Lodge high ground.
      * Pickups: Medium H+A inside BLU Snow-Shed; Medium A at north flank crest; Medium H + Small A in Watch-Lodge.
  - CP 2 "Relay Courtyard" (~3,760 HU, Z=160 -> 64 -> 160):
      * BLU Staging: Protected South Snow-Gully dip (`Z=64`) beneath Timber Ridge Overpass & South Gully Bridge.
      * RED Hold / Sentry: Two-level L-shaped Weather Station House (`Z=320` balcony + `Z=480` loft) and
        Radar Relay Pavilion (`Z=320` deck) under the signature Spytech Satellite Dish.
      * 3-Lane Separation: Center 1:4 climb (`Z=64->160`) bending around the sightline-breaking Relay Generator
        Annex; recessed East Snow-Trench flank (`Z=64`) with 1:4 north exit ramp behind Relay Pavilion;
        two-sided `24.4-deg` ramps onto Weather Station balcony.
      * Pickups: Full H+A tucked deep in East Snow-Trench; Medium H+A inside Weather Station & Relay Pavilion.
  - CP 3 "Glacier Conduit" (~3,260 HU, Z=160 -> 224 -> 352):
      * BLU Staging: Relay Forward Base (unlocks on CP 2) pushing through Spytech Security Bulkhead to `Z=224` portal.
      * RED Hold / Sentry: Mid-Tunnel Spytech Bulkhead + Upper Maintenance Duct (`Z=496` grating overlooking CP 3).
      * 3-Lane Separation: Center 1:4 ice-cavern cart ramp (`Z=224->352`); parallel East Spytech Maintenance Flank
        behind a solid bulkhead; contestable Upper Maintenance Duct with opposing BLU/RED `24.2-deg` metal stairs.
      * Pickups: Medium H+A on Upper Maintenance Duct; Medium H+A at East Maintenance Flank crest.
  - CP 4 "Geothermal Core" (~3,750 HU, Z=352 -> 256, recessed octagonal pit to Z=64):
      * BLU Staging: Conduit Forward Post (unlocks on CP 3) descending the dramatic 1:4 Reactor Approach ramp
        (`Z=352->256`) around the walkable Reactor Shield House.
      * RED Hold / Sentry: Multi-tiered South Reactor Observation Balcony (`Z=416`), East Turbine Wing (`Z=416`),
        and screened dual-exit Geothermal Stronghold spawn (`~850 HU` sheltered walk, zero door-to-pit sightline).
      * 3-Lane Separation: Center chicane under Overhead Spytech Catwalk Bridge (`Z=416`); west flank through
        Reactor Shield House onto South Balcony west ramp; east high-ground push via Overhead Catwalk -> East Wing.
      * Finale Climax: Octagonal Geothermal Cooling-Shaft Pit (`Z=64` floor, lethal `trigger_hurt`, dynamic
        `powerhouse_turbine.mdl` core + coolant pipes) with `logic_relay` meltdown (klaxon + explosion + shake + surge light).

Build & inspect:
    tf2-forge maps build maps/pl_glacier_relay.py --profile final --check-assets --timeout 240 --json
    tf2-forge preview maps/pl_glacier_relay.py --export build/preview/pl_glacier_relay.html --json
"""

from __future__ import annotations

from dataclasses import replace
import math

from tf2_forge.maps import Brush, Entity, MapBuilder, VMFMap
from tf2_forge.maps.vmf import (
    Side,
    default_uv_axes,
    orient_plane_outward,
    plane_outward_normal,
)


# ==============================================================================
# GEOMETRY, OBLIQUE TERRAIN & DETAIL HELPERS
# ==============================================================================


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
        # Phase-continuous wrapping: compensate for world-space projection at (x0, y0)
        dot_start = x0 * ux + y0 * uy
        u_shift = (u_accum - dot_start / texture_scale) % 1024.0
        uaxis = f"[{ux:.5f} {uy:.5f} 0 {u_shift:.2f}] {texture_scale}"
        vaxis = f"[0 0 -1 0] {texture_scale}"
        sides.append(Side(p1=p1, p2=p2, p3=p3, material=side_mat, uaxis=uaxis, vaxis=vaxis))
        u_accum += seg_len / texture_scale
    return Brush(sides=sides, label=label)


def add_func_detail(m: MapBuilder, brushes: list[Brush]) -> None:
    """Group non-VIS-blocking detail brushes (trusses, rafters, mullions, rock bevels) into func_detail."""
    if brushes:
        m.vmf.add_entity(Entity(classname="func_detail", properties={}, brushes=brushes))


def _make_oct_poly(cx: float, cy: float, r: float, rot_deg: float = 22.5) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(8):
        ang = math.radians(rot_deg + i * 45.0)
        pts.append((round(cx + r * math.cos(ang), 1), round(cy + r * math.sin(ang), 1)))
    return pts


def _add_oblique_crag(
    m: MapBuilder,
    poly_2d: list[tuple[float, float]],
    z0: float,
    z_mid: float,
    z_top: float,
    *,
    sky_top: float = 1600.0,
    clip: bool = True,
    as_detail: bool = False,
    label: str = "crag",
) -> None:
    """Tiered two-strata oblique alpine rock crag topped with snow (optionally player-clipped)."""
    brushes: list[Brush] = []
    if z_mid > z0:
        brushes.append(
            make_prism_brush(
                poly_2d,
                z0,
                z_mid,
                side_mat="NATURE/CLIFFFACE002A",
                top_mat="NATURE/SNOWWALL002A",
                label=f"{label}_low",
            )
        )
    if z_top > z_mid:
        cx = sum(p[0] for p in poly_2d) / len(poly_2d)
        cy = sum(p[1] for p in poly_2d) / len(poly_2d)
        upper_poly = [(round(cx + (x - cx) * 0.86, 1), round(cy + (y - cy) * 0.86, 1)) for x, y in poly_2d]
        brushes.append(
            make_prism_brush(
                upper_poly,
                z_mid,
                z_top,
                side_mat="NATURE/SNOWWALL002A",
                top_mat="NATURE/SNOW_FULL001",
                label=f"{label}_high",
            )
        )
    if as_detail:
        add_func_detail(m, brushes)
    else:
        for b in brushes:
            m.vmf.add_world_brush(b)
    if clip and z_top < sky_top:
        m.vmf.add_world_brush(
            make_prism_brush(
                poly_2d,
                z_top,
                sky_top,
                side_mat="TOOLS/TOOLSPLAYERCLIP",
                top_mat="TOOLS/TOOLSPLAYERCLIP",
                bottom_mat="TOOLS/TOOLSPLAYERCLIP",
                label=f"clip_{label}",
            )
        )


def _add_glacier_mass(
    m: MapBuilder,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    z_low: float = -192.0,
    z_mid: float = 384.0,
    z_top: float = 688.0,
    sky_top: float = 1280.0,
    slope_dir: str | None = None,
    slope_rise: float = 144.0,
    vis_curtain_axis: str | None = None,
    label: str,
) -> None:
    """Solid VIS-sealing glacier massif with watertight peaked alpine ridge (no interior TOOLSSKYBOX curtains)."""
    m.add_box((x0, y0, z_low), (x1, y1, z_mid), material="NATURE/CLIFFFACE002A", label=f"{label}_low")
    m.add_box(
        (x0, y0, z_mid),
        (x1, y1, z_top),
        material="NATURE/SNOWWALL002A",
        face_materials={"top": "NATURE/SNOWWALL003A" if (slope_dir or vis_curtain_axis) else "NATURE/SNOW_FULL001"},
        label=f"{label}_high",
    )
    clip_base = z_top
    if vis_curtain_axis == "y":
        xm = (x0 + x1) * 0.5
        if slope_rise > 0 and (x1 - x0) >= 96.0:
            # Watertight peaked alpine ridge: two opposing snow slopes meeting a 32-HU solid crest spine!
            m.add_box(
                (xm - 16.0, y0, z_top),
                (xm + 16.0, y1, z_top + slope_rise),
                material="NATURE/SNOWWALL003A",
                face_materials={"top": "NATURE/SNOW_FULL001"},
                label=f"{label}_ridge_crest",
            )
            m.add_ramp(
                (x0, y0, z_top),
                (xm - 16.0, y1, z_top + slope_rise),
                ascend_toward="+x",
                material="NATURE/SNOWWALL003A",
                slope_material="NATURE/SNOW_FULL001",
                label=f"{label}_slope_w",
            )
            m.add_ramp(
                (xm + 16.0, y0, z_top),
                (x1, y1, z_top + slope_rise),
                ascend_toward="-x",
                material="NATURE/SNOWWALL003A",
                slope_material="NATURE/SNOW_FULL001",
                label=f"{label}_slope_e",
            )
            clip_base = z_top + slope_rise
    elif vis_curtain_axis == "x":
        ym = (y0 + y1) * 0.5
        if slope_rise > 0 and (y1 - y0) >= 96.0:
            m.add_box(
                (x0, ym - 16.0, z_top),
                (x1, ym + 16.0, z_top + slope_rise),
                material="NATURE/SNOWWALL003A",
                face_materials={"top": "NATURE/SNOW_FULL001"},
                label=f"{label}_ridge_crest",
            )
            m.add_ramp(
                (x0, y0, z_top),
                (x1, ym - 16.0, z_top + slope_rise),
                ascend_toward="+y",
                material="NATURE/SNOWWALL003A",
                slope_material="NATURE/SNOW_FULL001",
                label=f"{label}_slope_s",
            )
            m.add_ramp(
                (x0, ym + 16.0, z_top),
                (x1, y1, z_top + slope_rise),
                ascend_toward="-y",
                material="NATURE/SNOWWALL003A",
                slope_material="NATURE/SNOW_FULL001",
                label=f"{label}_slope_n",
            )
            clip_base = z_top + slope_rise
    elif slope_dir in ("+x", "-x", "+y", "-y") and slope_rise > 0:
        m.add_ramp(
            (x0, y0, z_top),
            (x1, y1, z_top + slope_rise),
            ascend_toward=slope_dir,  # type: ignore[arg-type]
            material="NATURE/SNOWWALL003A",
            slope_material="NATURE/SNOW_FULL001",
            label=f"{label}_snowbank",
        )
        clip_base = z_top + slope_rise
    m.add_box((x0, y0, clip_base), (x1, y1, sky_top), material="TOOLS/TOOLSPLAYERCLIP", label=f"clip_{label}")


def _add_asymmetric_roof(
    m: MapBuilder,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z0: float,
    peak_height: float,
    *,
    ridge_axis: str = "x",
    ridge_bias: float = 0.34,
    wall_mat: str,
    roof_mat: str,
    overhang: float = 16.0,
    rafters: bool = True,
    label: str,
) -> None:
    """Asymmetric saltbox/alpine pitched roof breaking flat snow-slab silhouettes."""
    rx0, ry0, rx1, ry1 = x0 - overhang, y0 - overhang, x1 + overhang, y1 + overhang
    z1 = z0 + peak_height
    detail: list[Brush] = []
    if ridge_axis == "x":
        ym = round(ry0 + (ry1 - ry0) * ridge_bias, 1)
        m.add_ramp(
            (rx0, ry0, z0),
            (rx1, ym, z1),
            ascend_toward="+y",
            material=wall_mat,
            slope_material=roof_mat,
            label=f"{label}_s",
        )
        m.add_ramp(
            (rx0, ym, z0),
            (rx1, ry1, z1),
            ascend_toward="-y",
            material=wall_mat,
            slope_material=roof_mat,
            label=f"{label}_n",
        )
        if rafters:
            detail.append(Brush.box((rx0 - 6, ym - 8, z1 - 4), (rx1 + 6, ym + 8, z1 + 12), material="WOOD/WOOD_BEAM03"))
            step = max(96.0, (rx1 - rx0) / 5.0)
            cx = rx0 + 24.0
            while cx < rx1 - 12.0:
                detail.append(Brush.box((cx - 6, ry0 - 4, z0 - 13), (cx + 6, ry0 + 15, z0 - 1), material="WOOD/WOOD_BEAM03"))
                detail.append(Brush.box((cx - 6, ry1 - 15, z0 - 13), (cx + 6, ry1 + 4, z0 - 1), material="WOOD/WOOD_BEAM03"))
                cx += step
    else:
        xm = round(rx0 + (rx1 - rx0) * ridge_bias, 1)
        m.add_ramp(
            (rx0, ry0, z0),
            (xm, ry1, z1),
            ascend_toward="+x",
            material=wall_mat,
            slope_material=roof_mat,
            label=f"{label}_w",
        )
        m.add_ramp(
            (xm, ry0, z0),
            (rx1, ry1, z1),
            ascend_toward="-x",
            material=wall_mat,
            slope_material=roof_mat,
            label=f"{label}_e",
        )
        if rafters:
            detail.append(Brush.box((xm - 8, ry0 - 6, z1 - 4), (xm + 8, ry1 + 6, z1 + 12), material="WOOD/WOOD_BEAM03"))
            step = max(96.0, (ry1 - ry0) / 5.0)
            cy = ry0 + 24.0
            while cy < ry1 - 12.0:
                detail.append(Brush.box((rx0 - 4, cy - 6, z0 - 13), (rx0 + 15, cy + 6, z0 - 1), material="WOOD/WOOD_BEAM03"))
                detail.append(Brush.box((rx1 - 15, cy - 6, z0 - 13), (rx1 + 4, cy + 6, z0 - 1), material="WOOD/WOOD_BEAM03"))
                cy += step
    add_func_detail(m, detail)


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
    rafters: bool = True,
    label: str,
) -> None:
    """Pitched gable roof built from opposing wedges plus func_detail timber ridge & eave rafters."""
    rx0, ry0, rx1, ry1 = x0 - overhang, y0 - overhang, x1 + overhang, y1 + overhang
    z1 = z0 + peak_height
    detail: list[Brush] = []
    if ridge_axis == "x":
        ym = (ry0 + ry1) * 0.5
        m.add_ramp(
            (rx0, ry0, z0),
            (rx1, ym, z1),
            ascend_toward="+y",
            material=wall_mat,
            slope_material=roof_mat,
            label=f"{label}_s",
        )
        m.add_ramp(
            (rx0, ym, z0),
            (rx1, ry1, z1),
            ascend_toward="-y",
            material=wall_mat,
            slope_material=roof_mat,
            label=f"{label}_n",
        )
        if rafters:
            detail.append(Brush.box((rx0 - 4, ym - 8, z1 - 4), (rx1 + 4, ym + 8, z1 + 10), material="WOOD/WOOD_BEAM03"))
            step = max(96.0, (rx1 - rx0) / 5.0)
            cx = rx0 + 16.0
            while cx < rx1 - 8.0:
                detail.append(Brush.box((cx - 6, ry0 - 4, z0 - 13), (cx + 6, ry0 + 13, z0 - 1), material="WOOD/WOOD_BEAM03"))
                detail.append(Brush.box((cx - 6, ry1 - 13, z0 - 13), (cx + 6, ry1 + 4, z0 - 1), material="WOOD/WOOD_BEAM03"))
                cx += step
    else:
        xm = (rx0 + rx1) * 0.5
        m.add_ramp(
            (rx0, ry0, z0),
            (xm, ry1, z1),
            ascend_toward="+x",
            material=wall_mat,
            slope_material=roof_mat,
            label=f"{label}_w",
        )
        m.add_ramp(
            (xm, ry0, z0),
            (rx1, ry1, z1),
            ascend_toward="-x",
            material=wall_mat,
            slope_material=roof_mat,
            label=f"{label}_e",
        )
        if rafters:
            detail.append(Brush.box((xm - 8, ry0 - 4, z1 - 4), (xm + 8, ry1 + 4, z1 + 10), material="WOOD/WOOD_BEAM03"))
            step = max(96.0, (ry1 - ry0) / 5.0)
            cy = ry0 + 16.0
            while cy < ry1 - 8.0:
                detail.append(Brush.box((rx0 - 4, cy - 6, z0 - 13), (rx0 + 13, cy + 6, z0 - 1), material="WOOD/WOOD_BEAM03"))
                detail.append(Brush.box((rx1 - 13, cy - 6, z0 - 13), (rx1 + 4, cy + 6, z0 - 1), material="WOOD/WOOD_BEAM03"))
                cy += step
    add_func_detail(m, detail)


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
    floor_mat: str = "WOOD/WOOD_FLOOR002",
    trim_mat: str = "METAL/IBEAM001B",
    door_sides: tuple[str, ...] = ("south", "east"),
    door_width: float = 128.0,
    door_height: float = 136.0,
    roof_deck: bool = False,
    gable_height: float = 0.0,
    gable_axis: str = "x",
    light_color: str = "240 226 204 320",
    add_trim: bool = True,
    floor_mode: str = "raised",
    label: str = "bldg",
) -> None:
    """Walkable TF2 building with doorway cutouts, func_detail pilasters/rafters, and interior light."""
    t = 16.0
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5

    if z0 > 0:
        if floor_mode == "slab":
            m.add_box((x0, y0, z0 - 16.0), (x1, y1, z0), material=floor_mat, label=f"{label}_floor")
        elif floor_mode == "raised":
            m.add_box((x0 + t, y0 + t, z0), (x1 - t, y1 - t, z0 + 2.0), material=floor_mat, label=f"{label}_floor")

    roof_h = 16.0
    overhang = 0.0 if roof_deck else 16.0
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
            label=f"{label}_gable",
        )

    for side_name, wmins, wmaxs, axis, center_val in (
        ("south", (x0, y0, z0), (x1, y0 + t, z1), "x", cx),
        ("north", (x0, y1 - t, z0), (x1, y1, z1), "x", cx),
        ("west", (x0, y0 + t, z0), (x0 + t, y1 - t, z1), "y", cy),
        ("east", (x1 - t, y0 + t, z0), (x1, y1 - t, z1), "y", cy),
    ):
        if side_name in door_sides:
            m.add_wall_with_opening(
                wmins,
                wmaxs,
                axis=axis,
                opening_center=center_val,
                opening_width=door_width,
                opening_height=door_height,
                material=wall_mat,
                label=f"{label}_{side_name}",
            )
        else:
            m.add_box(wmins, wmaxs, material=wall_mat, label=f"{label}_{side_name}")

    if add_trim:
        detail: list[Brush] = []
        for px in (x0 - 4, x1 - 12):
            for py in (y0 - 4, y1 - 12):
                detail.append(Brush.box((px, py, z0 + 1), (px + 16, py + 16, z1 - 1), material=trim_mat))
        if x1 - x0 >= y1 - y0:
            jx = x0 + 80.0
            while jx < x1 - 48.0:
                detail.append(Brush.box((jx - 6, y0 + t + 1, z1 - 10), (jx + 6, y1 - t - 1, z1 - 1), material=trim_mat))
                jx += 128.0
        else:
            jy = y0 + 80.0
            while jy < y1 - 48.0:
                detail.append(Brush.box((x0 + t + 1, jy - 6, z1 - 10), (x1 - t - 1, jy + 6, z1 - 1), material=trim_mat))
                jy += 128.0
        add_func_detail(m, detail)

    m.add_light((cx, cy, z1 - 24.0), color=light_color)
    m.add_prop("models/props_lights/light_fluorescent_basement.mdl", (cx, cy, z1 - 1.0), angles=(0, 0, 0), solid=0)


# ==============================================================================
# ENVIRONMENTAL PRODUCTION ENTITY HELPERS
# ==============================================================================


def _add_spot(
    m: MapBuilder,
    origin: tuple[float, float, float],
    *,
    pitch: float = -75.0,
    yaw: float = 0.0,
    color: str = "255 215 155 480",
    inner_cone: int = 35,
    cone: int = 68,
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


def _add_cubemap(m: MapBuilder, origin: tuple[float, float, float]) -> None:
    m.vmf.add_entity(
        Entity(
            classname="env_cubemap",
            properties={"origin": f"{origin[0]:.1f} {origin[1]:.1f} {origin[2]:.1f}"},
        )
    )


def _add_soundscape(m: MapBuilder, origin: tuple[float, float, float], soundscape: str, radius: int = 1024) -> None:
    m.vmf.add_entity(
        Entity(
            classname="env_soundscape",
            properties={
                "origin": f"{origin[0]:.1f} {origin[1]:.1f} {origin[2]:.1f}",
                "radius": str(radius),
                "soundscape": soundscape,
            },
        )
    )


def _add_ambient(
    m: MapBuilder,
    origin: tuple[float, float, float],
    message: str,
    *,
    targetname: str = "",
    health: int = 7,
    radius: int = 1250,
    spawnflags: int = 0,
) -> None:
    props = {
        "origin": f"{origin[0]:.1f} {origin[1]:.1f} {origin[2]:.1f}",
        "message": message,
        "health": str(health),
        "radius": str(radius),
        "spawnflags": str(spawnflags),
    }
    if targetname:
        props["targetname"] = targetname
    m.vmf.add_entity(Entity(classname="ambient_generic", properties=props))


def _add_observer(
    m: MapBuilder,
    origin: tuple[float, float, float],
    angles: tuple[float, float, float],
    *,
    defaultwelcome: bool = False,
) -> None:
    props = {
        "origin": f"{origin[0]:.1f} {origin[1]:.1f} {origin[2]:.1f}",
        "angles": f"{angles[0]:.1f} {angles[1]:.1f} {angles[2]:.1f}",
    }
    if defaultwelcome:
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


def _add_areaportal(
    m: MapBuilder,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    *,
    label: str = "areaportal",
) -> None:
    """Add a leak-free open `func_areaportal` sealing a watertight interior doorway."""
    m.vmf.add_entity(
        Entity(
            classname="func_areaportal",
            properties={"portalversion": "1", "StartOpen": "1"},
            brushes=[Brush.box(mins, maxs, material="TOOLS/TOOLSAREAPORTAL", label=label)],
        )
    )


# ==============================================================================
# MULTI-EXIT SPAWN ROOM HELPER WITH >= 72 HU GRID SPAWN SPACING
# ==============================================================================


def _add_grid_spawn_room(
    m: MapBuilder,
    team: str,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    *,
    exit_face: str,
    exit_width: float = 192.0,
    exit_height: float = 160.0,
    second_exit_face: str | None = None,
    second_exit_width: float = 144.0,
    wall_material: str,
    floor_material: str,
    ceiling_material: str,
    start_disabled: bool = False,
    door_start_disabled: bool | None = None,
    name_prefix: str,
) -> dict[str, str]:
    """Build a TF2 spawn room with 12 well-spaced spawns (>= 72 HU apart!) and optional 2nd screened exit."""
    x0, y0, z0 = mins
    x1, y1, z1 = maxs
    t = 32.0
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    dis_str = "1" if start_disabled else "0"
    door_dis_str = "1" if (start_disabled if door_start_disabled is None else door_start_disabled) else "0"

    info = m.add_spawn_room(
        team,  # type: ignore[arg-type]
        mins=mins,
        maxs=maxs,
        exit_face=exit_face,  # type: ignore[arg-type]
        exit_width=exit_width,
        exit_height=exit_height,
        wall_material=wall_material,
        floor_material=floor_material,
        ceiling_material=ceiling_material,
        spawn_count=12,
        include_door=True,
        include_resupply=True,
        start_disabled=start_disabled,
        door_start_disabled=door_start_disabled,
        name_prefix=name_prefix,
    )

    # Replace add_spawn_room's narrowly packed slots with a wide >= 72 HU grid across the room floor!
    spawns_tn = info["spawns"]
    m.vmf.entities = [
        e
        for e in m.vmf.entities
        if not (e.classname == "info_player_teamspawn" and e.properties.get("targetname") == spawns_tn)
    ]
    yaw_map = {"+x": 0.0, "-x": 180.0, "+y": 90.0, "-y": 270.0}
    yaw = yaw_map[exit_face]

    # Guarantee >= 28 HU clear margin between EVERY spawn slot hull and the solid resupply locker!
    # Note: add_spawn_room puts locker on y1-20 for +/-x exits and x1-20 for +/-y exits;
    # second_exit_face=="+y" relocates the locker to the south wall (y0+20)!
    gx0 = x0 + 64.0
    gx1 = (x1 - 104.0) if exit_face in ("+y", "-y") else (x1 - 64.0)
    if second_exit_face == "+y":
        gy0 = y0 + 104.0
        gy1 = y1 - 64.0
    else:
        gy0 = y0 + 64.0
        gy1 = (y1 - 104.0) if exit_face in ("+x", "-x") else (y1 - 64.0)

    dx_span = gx1 - gx0
    dy_span = gy1 - gy0
    nx, ny = (4, 3) if dx_span >= dy_span else (3, 4)
    for ix in range(nx):
        sx = gx0 + (ix / max(1, nx - 1)) * dx_span
        for iy in range(ny):
            sy = gy0 + (iy / max(1, ny - 1)) * dy_span
            m.add_team_spawn(
                team,  # type: ignore[arg-type]
                (round(sx, 1), round(sy, 1), z0 + 16.0),
                yaw=yaw,
                targetname=spawns_tn,
                start_disabled=start_disabled,
            )

    # Seal primary spawn doorway with a real leak-free `func_areaportal`!
    ez1_p = min(z1, z0 + exit_height)
    if exit_face == "+x":
        _add_areaportal(m, (x1 + 8, cy - exit_width * 0.5, z0), (x1 + 24, cy + exit_width * 0.5, ez1_p), label=f"ap_{name_prefix}_1")
    elif exit_face == "-x":
        _add_areaportal(m, (x0 - 24, cy - exit_width * 0.5, z0), (x0 - 8, cy + exit_width * 0.5, ez1_p), label=f"ap_{name_prefix}_1")
    elif exit_face == "+y":
        _add_areaportal(m, (cx - exit_width * 0.5, y1 + 8, z0), (cx + exit_width * 0.5, y1 + 24, ez1_p), label=f"ap_{name_prefix}_1")
    elif exit_face == "-y":
        _add_areaportal(m, (cx - exit_width * 0.5, y0 - 24, z0), (cx + exit_width * 0.5, y0 - 8, ez1_p), label=f"ap_{name_prefix}_1")

    info["door2"] = ""
    info["door2_trigger"] = ""
    info["visualizer2"] = ""
    if second_exit_face:
        door2_name = f"{name_prefix}_door2"
        trig2_name = f"{name_prefix}_door2_trigger"
        viz2_name = f"{name_prefix}_visualizer2"
        filt_name = f"{name_prefix}_filter"
        info["door2"] = door2_name
        info["door2_trigger"] = trig2_name
        info["visualizer2"] = viz2_name

        def _matches_box(b: Brush, bx0: float, by0: float, bz0: float, bx1: float, by1: float, bz1: float) -> bool:
            pts = [p for s in b.sides for p in (s.p1, s.p2, s.p3)]
            return (
                abs(min(p[0] for p in pts) - bx0) < 1.0
                and abs(min(p[1] for p in pts) - by0) < 1.0
                and abs(min(p[2] for p in pts) - bz0) < 1.0
                and abs(max(p[0] for p in pts) - bx1) < 1.0
                and abs(max(p[1] for p in pts) - by1) < 1.0
                and abs(max(p[2] for p in pts) - bz1) < 1.0
            )

        ez1 = min(z1, z0 + exit_height)
        if second_exit_face == "+y":
            # Move resupply locker to south wall (y0+20) so north wall +y exit is 100% clear!
            for ent in m.vmf.entities:
                if ent.properties.get("targetname") == info["resupply_model"]:
                    ent.properties["origin"] = f"{cx:.1f} {y0 + 20.0:.1f} {z0:.1f}"
                    ent.properties["angles"] = "0 90 0"
                elif ent.properties.get("targetname") == info["resupply"]:
                    ent.brushes = [
                        Brush.box((cx - 48.0, y0, z0), (cx + 48.0, y0 + 72.0, z0 + 112.0), material="TOOLS/TOOLSTRIGGER")
                    ]
            m.vmf.world_brushes = [b for b in m.vmf.world_brushes if not _matches_box(b, x0, y1, z0, x1, y1 + t, z1)]
            dx_c = cx
            ex0, ex1 = dx_c - second_exit_width * 0.5, dx_c + second_exit_width * 0.5
            m.add_wall_with_opening(
                (x0, y1, z0),
                (x1, y1 + t, z1),
                axis="x",
                opening_center=dx_c,
                opening_width=second_exit_width,
                opening_height=exit_height,
                material=wall_material,
                label=f"{name_prefix}_exit2_wall",
            )
            my = y1 + t * 0.5
            d_mins, d_maxs = (ex0, my - 4.0, z0), (ex1, my + 4.0, ez1)
            t_mins, t_maxs = (ex0 - 16.0, y1 - 80.0, z0), (ex1 + 16.0, y1 + t + 80.0, ez1)
            v_mins, v_maxs = (ex0, y1, z0), (ex1, y1 + t, ez1)
            v_face = "north"
            v_org = (dx_c, my, (z0 + ez1) * 0.5)
            _add_areaportal(m, (ex0, y1 + 8, z0), (ex1, y1 + 24, ez1), label=f"ap_{name_prefix}_2")
        elif second_exit_face == "-x":
            # Solid west wall created by add_spawn_room("+y") is (x0-t, y0-t, z0)..(x0, y1+t, z1)
            m.vmf.world_brushes = [
                b for b in m.vmf.world_brushes if not _matches_box(b, x0 - t, y0 - t, z0, x0, y1 + t, z1)
            ]
            dy_c = cy
            ey0, ey1 = dy_c - second_exit_width * 0.5, dy_c + second_exit_width * 0.5
            m.add_wall_with_opening(
                (x0 - t, y0 - t, z0),
                (x0, y1 + t, z1),
                axis="y",
                opening_center=dy_c,
                opening_width=second_exit_width,
                opening_height=exit_height,
                material=wall_material,
                label=f"{name_prefix}_exit2_wall",
            )
            mx = x0 - t * 0.5
            d_mins, d_maxs = (mx - 4.0, ey0, z0), (mx + 4.0, ey1, ez1)
            t_mins, t_maxs = (x0 - t - 80.0, ey0 - 16.0, z0), (x0 + 80.0, ey1 + 16.0, ez1)
            v_mins, v_maxs = (x0 - t, ey0, z0), (x0, ey1, ez1)
            v_face = "west"
            v_org = (mx, dy_c, (z0 + ez1) * 0.5)
            _add_areaportal(m, (x0 - 24, ey0, z0), (x0 - 8, ey1, ez1), label=f"ap_{name_prefix}_2")
        else:
            raise ValueError(f"Unsupported second_exit_face: {second_exit_face}")

        m.vmf.add_entity(
            Entity(
                classname="func_door",
                properties={
                    "targetname": door2_name,
                    "movedir": "-90 0 0",
                    "speed": "500",
                    "wait": "-1",
                    "lip": "8",
                    "dmg": "0",
                    "forceclosed": "0",
                    "spawnflags": "32",
                },
                brushes=[Brush.box(d_mins, d_maxs, material="METAL/METALDOOR001", label=door2_name)],
            )
        )
        trig2 = Entity(
            classname="trigger_multiple",
            properties={
                "targetname": trig2_name,
                "filtername": filt_name,
                "wait": "0",
                "spawnflags": "1",
                "StartDisabled": door_dis_str,
            },
            brushes=[Brush.box(t_mins, t_maxs, material="TOOLS/TOOLSTRIGGER", label=trig2_name)],
        )
        trig2.add_connection("OnStartTouch", door2_name, "Open")
        trig2.add_connection("OnEndTouchAll", door2_name, "Close")
        m.vmf.add_entity(trig2)

        m.vmf.add_entity(
            Entity(
                classname="func_respawnroomvisualizer",
                properties={
                    "targetname": viz2_name,
                    "origin": f"{v_org[0]:.1f} {v_org[1]:.1f} {v_org[2]:.1f}",
                    "respawnroomname": info["respawnroom"],
                    "Solidity": "1",
                    "solid_to_enemies": "1",
                    "vrad_brush_cast_shadows": "0",
                    "StartDisabled": dis_str,
                    "spawnflags": "2",
                },
                brushes=[
                    Brush.box(
                        v_mins,
                        v_maxs,
                        material="TOOLS/TOOLSNODRAW",
                        face_materials={v_face: "OVERLAYS/NO_ENTRY"},
                    )
                ],
            )
        )

    return info


def _add_shared_mid_spawn(
    m: MapBuilder,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    *,
    exit_width: float = 192.0,
    exit_height: float = 160.0,
    wall_material: str = "CONCRETE/COMPUTERWALL005C",
    floor_material: str = "TILE/FLOOR_TILE_007A",
    ceiling_material: str = "METAL/IBEAM001B",
    evict_dest: str = "red_finale_tp_dest",
    name_prefix: str = "mid_conduit_spawn",
) -> dict[str, str]:
    """Valve `pl_upward` shared flipping mid spawn (starts RED on CP 2, flips BLU via SetTeam 3 on CP 3!)."""
    # Build shell & primary RED respawnroom/visualizer/door/locker using add_spawn_room("-y")
    info = _add_grid_spawn_room(
        m,
        "red",
        mins=mins,
        maxs=maxs,
        exit_face="-y",
        exit_width=exit_width,
        exit_height=exit_height,
        wall_material=wall_material,
        floor_material=floor_material,
        ceiling_material=ceiling_material,
        start_disabled=True,
        name_prefix=name_prefix,
    )
    x0, y0, z0 = mins
    x1, y1, z1 = maxs
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    ez1 = min(z1, z0 + exit_height)
    t = 32.0

    # Add matching 12 BLU spawns on the exact same >=72 HU clear grid (disabled until CP 3 flips the room!)
    blu_spawns_tn = f"{name_prefix}_blu_spawns"
    gx0, gx1 = x0 + 64.0, x1 - 104.0
    gy0, gy1 = y0 + 64.0, y1 - 64.0
    dx_span, dy_span = gx1 - gx0, gy1 - gy0
    nx, ny = (4, 3) if dx_span >= dy_span else (3, 4)
    for ix in range(nx):
        sx = gx0 + (ix / max(1, nx - 1)) * dx_span
        for iy in range(ny):
            sy = gy0 + (iy / max(1, ny - 1)) * dy_span
            m.add_team_spawn(
                "blu",
                (round(sx, 1), round(sy, 1), z0 + 16.0),
                yaw=270.0,
                targetname=blu_spawns_tn,
                start_disabled=True,
            )

    # BLU filter + BLU door trigger + BLU resupply trigger sharing the SAME door & locker model!
    blu_filt = f"{name_prefix}_blu_filter"
    blu_trig = f"{name_prefix}_blu_door_trigger"
    blu_regen = f"{name_prefix}_blu_resupply"
    evict_tp = f"{name_prefix}_evict_tp"
    tp_dest = f"{name_prefix}_tp_dest"

    m.vmf.add_entity(
        Entity(
            classname="filter_activator_tfteam",
            properties={"targetname": blu_filt, "origin": f"{cx:.1f} {cy:.1f} {z0 + 96:.1f}", "TeamNum": "3", "Negated": "0"},
        )
    )
    b_trig = Entity(
        classname="trigger_multiple",
        properties={
            "targetname": blu_trig,
            "filtername": blu_filt,
            "wait": "0",
            "spawnflags": "1",
            "StartDisabled": "1",
        },
        brushes=[
            Brush.box(
                (cx - exit_width * 0.5 - 16.0, y0 - t - 80.0, z0),
                (cx + exit_width * 0.5 + 16.0, y0 + 80.0, ez1),
                material="TOOLS/TOOLSTRIGGER",
            )
        ],
    )
    b_trig.add_connection("OnStartTouch", info["door"], "Open")
    b_trig.add_connection("OnEndTouchAll", info["door"], "Close")
    m.vmf.add_entity(b_trig)

    m.vmf.add_entity(
        Entity(
            classname="func_regenerate",
            properties={
                "targetname": blu_regen,
                "TeamNum": "3",
                "associatedmodel": info["resupply_model"],
                "StartDisabled": "1",
            },
            brushes=[
                Brush.box((x1 - 72.0, cy - 48.0, z0), (x1, cy + 48.0, z0 + 112.0), material="TOOLS/TOOLSTRIGGER")
            ],
        )
    )
    # Teleport destination (for RED evicted from red_init_room on CP 2) + eviction trigger (for RED on CP 3 -> finale)
    m.vmf.add_entity(
        Entity(
            classname="info_teleport_destination",
            properties={"targetname": tp_dest, "origin": f"{cx:.1f} {cy:.1f} {z0 + 16:.1f}", "angles": "0 270 0"},
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="trigger_teleport",
            properties={
                "targetname": evict_tp,
                "filtername": f"{name_prefix}_filter",
                "target": evict_dest,
                "spawnflags": "1",
                "StartDisabled": "1",
            },
            brushes=[Brush.box((x0, y0, z0), (x1, y1, z1), material="TOOLS/TOOLSTRIGGER")],
        )
    )
    info["blu_spawns"] = blu_spawns_tn
    info["blu_door_trigger"] = blu_trig
    info["blu_resupply"] = blu_regen
    info["evict_tp"] = evict_tp
    info["tp_dest"] = tp_dest
    return info


def _build_3d_skybox(m: MapBuilder) -> None:
    """Build a 360-deg 1/16-scale craggy alpine displacement mountain range & grounded skybox props."""
    cam_org = (0.0, 0.0, -4096.0)
    m.add_3d_skybox(
        camera_origin=cam_org,
        scale=16,
        fog_color="185 208 228",
        fog_start=1200.0,
        fog_end=8200.0,
        fog_maxdensity=0.88,
        box_half_xy=1024.0,
        box_z_min=-256.0,
        box_z_max=896.0,
        floor_material="NATURE/SNOWFLOOR001A",
    )
    cx, cy, cz = cam_org

    # Unified deterministic valley-floor height function so skybox props snap flush (0 floating units!)
    valley_base_z = cz - 88.0

    def _valley_h(x: float, y: float) -> float:
        r = math.hypot(x - cx, y - cy)
        t = max(0.0, min(1.0, (r - 250.0) / 560.0))
        return round(26.0 * t * (0.65 + 0.35 * math.sin(x * 0.011) * math.cos(y * 0.013)), 2)

    def _valley_alpha(x: float, y: float) -> float:
        return round(220.0 * (0.5 + 0.5 * math.sin(x * 0.014 + y * 0.011)), 1)

    # Sewn 1/16-scale snowy valley floor sheets outside playable footprint (lightmapscale=32 for crisp fast VRAD!)
    for vx0, vy0, vx1, vy1, nx, ny, lbl in (
        (-520, -520, 520, -256, 3, 2, "sky3d_valley_s"),
        (-520, 224, 520, 448, 3, 2, "sky3d_valley_n"),
        (-520, -256, -280, 224, 2, 2, "sky3d_valley_w"),
        (280, -256, 520, 224, 2, 2, "sky3d_valley_e"),
    ):
        m.add_displacement_sheet(
            (cx + vx0, cy + vy0, cz - 240.0),
            (cx + vx1, cy + vy1, valley_base_z),
            "PL_BARNBLITZ/BLENDSNOWTODIRT001",
            nx=nx,
            ny=ny,
            height_fn=_valley_h,
            alpha_fn=_valley_alpha,
            feather_edges=False,
            power=3,
            texture_scale=0.0625,
            lightmapscale=32,
            label=lbl,
        )

    # 360-degree ring of craggy, multi-octave alpine snow-rock peaks via upgraded add_skybox_ridge (texture_scale=0.0625!)
    # Towering +410..+495 local (~+5,200..+6,500 HU world) so jagged alpine summits crown >= 50% of standing positions!
    ridge_specs = [
        (-992, -992, -32, -400, 415.0, 4, 2, 0.7, "sky3d_ridge_sw"),
        (-32, -992, 992, -400, 445.0, 4, 2, 1.9, "sky3d_ridge_se"),
        (-992, 304, 0, 992, 470.0, 4, 2, 2.8, "sky3d_ridge_nw"),
        (0, 304, 992, 992, 495.0, 4, 2, 3.6, "sky3d_ridge_ne"),
        (-992, -416, -368, 320, 425.0, 3, 2, 4.5, "sky3d_ridge_w"),
        (368, -416, 992, 320, 455.0, 3, 2, 5.3, "sky3d_ridge_e"),
    ]
    for rx0, ry0, rx1, ry1, rpeak, rnx, rny, rseed, rlbl in ridge_specs:
        rcx, rcy = cx + (rx0 + rx1) * 0.5, cy + (ry0 + ry1) * 0.5
        rrx, rry = max(1.0, (rx1 - rx0) * 0.5), max(1.0, (ry1 - ry0) * 0.5)

        def _make_rock_snow_alpha(c_x: float = rcx, c_y: float = rcy, rad_x: float = rrx, rad_y: float = rry, sd: float = rseed):
            def _a(x: float, y: float) -> float:
                u = (x - c_x) / rad_x
                v = (y - c_y) / rad_y
                env = max(0.0, 1.0 - u * u) * max(0.0, 1.0 - v * v)
                band = 0.75 * (env ** 0.5) + 0.25 * (0.5 + 0.5 * math.sin(u * 5.2 + v * 3.8 + sd))
                return round(max(0.0, min(255.0, band * 255.0)), 1)

            return _a

        m.add_skybox_ridge(
            (cx + rx0, cy + ry0, cz - 240.0),
            (cx + rx1, cy + ry1, valley_base_z),
            "NATURE/BLENDROCKGROUNDWALLSNOW",
            peak_height=rpeak,
            nx=rnx,
            ny=rny,
            seed=rseed,
            alpha_fn=_make_rock_snow_alpha(),
            power=3,
            texture_scale=0.0625,
            label=rlbl,
        )

    # Grounded distant 1/16-scale arctic outpost silos, barns, power poles & ridge forest cards!
    # Every prop Z is computed directly from valley_base_z + _valley_h(px, py) - hull_min_z - 1.0 (0 floating skybox props!).
    for mdl, ox, oy, hull_min_z, yaw in (
        ("models/props_skybox/farm_silo.mdl", -220, -350, 0.0, 25),
        ("models/props_skybox/farm_barn.mdl", -310, -340, 0.0, 40),
        ("models/props_skybox/farm_silo.mdl", 340, -350, 0.0, 150),
        ("models/props_2fort/telephonepole001_skybox.mdl", -360, -390, 0.0, 15),
        ("models/props_2fort/telephonepole001_skybox.mdl", -240, -410, 0.0, 15),
        ("models/props_2fort/telephonepole001_skybox.mdl", -120, -420, 0.0, 15),
        ("models/props_2fort/telephonepole001_skybox.mdl", 160, -410, 0.0, 165),
        ("models/props_2fort/telephonepole001_skybox.mdl", 290, -390, 0.0, 165),
        ("models/props_skybox/skycards_forest512bump.mdl", -320, -445, -69.93, 0),
        ("models/props_skybox/skycards_forest512bump.mdl", 0, -445, -69.93, 90),
        ("models/props_skybox/skycards_forest512bump.mdl", 320, -445, -69.93, 135),
        ("models/props_skybox/skycards_forest512bump.mdl", -395, 0, -69.93, 0),
        ("models/props_skybox/skycards_forest512bump.mdl", 395, 0, -69.93, 180),
        ("models/props_skybox/skycards_forest512bump.mdl", 0, 330, -69.93, 270),
    ):
        px, py = cx + ox, cy + oy
        gz = valley_base_z + _valley_h(px, py)
        pz = round(gz - hull_min_z - 1.5, 2)
        m.add_prop(mdl, (px, py, pz), angles=(0, yaw, 0), solid=0)


# ==============================================================================
# MAIN MAP BUILDER
# ==============================================================================


def build() -> VMFMap:
    m = MapBuilder(skyname="sky_morningsnow_01")

    SKY_Z = 1280.0
    RIM_Z = 704.0

    # Leak-proof skybox shell positioned OUTSIDE visible alpine terrain, Meltwater Gorge & Shared Mid Spawn!
    m.add_skybox_shell(
        mins=(-3392, -2944, -256),
        maxs=(3200, 2048, SKY_Z),
        floor_material="NATURE/SNOWFLOOR001A",
        wall_material="TOOLS/TOOLSSKYBOX",
        ceiling_material="TOOLS/TOOLSSKYBOX",
    )
    # 360-deg 1/16-scale arctic 3D skybox + HDR tonemap controller + Stage 1 respawn wave initializer!
    _build_3d_skybox(m)
    m.add_tonemap_controller((0, 0, 640), auto_exposure_min=0.75, auto_exposure_max=1.35, bloom_scale=0.32)
    stage1_auto = Entity(classname="logic_auto", properties={"origin": "32 0 640", "spawnflags": "1"})
    stage1_auto.add_connection("OnMapSpawn", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "2")
    stage1_auto.add_connection("OnMapSpawn", "tf_gamerules", "SetRedTeamRespawnWaveTime", "6")
    m.vmf.add_entity(stage1_auto)

    # Crisp GLACIAL arctic sunlight + cool alpine sky fill + close-start arctic mist fog!
    m.add_sun(
        origin=(0, 0, 1152),
        pitch=-42,
        yaw=32,
        light="236 242 254 740",
        ambient="172 200 235 430",
    )
    m.vmf.add_entity(
        Entity(
            classname="env_fog_controller",
            properties={
                "origin": "0 0 512",
                "fogenable": "1",
                "fogcolor": "185 208 228",
                "fogstart": "120",
                "fogend": "8200",
                "fogmaxdensity": "0.88",
                "farz": "-1",
            },
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="shadow_control",
            properties={
                "origin": "0 0 544",
                "angles": "38 32 0",
                "color": "95 118 152",
                "distance": "96",
            },
        )
    )

    # ==================================================================
    # SEPARATED BOUNDARY LAYERS (LOOP 7):
    # - Lowered outdoor rim silhouettes (448-528 HU!) so towering craggy 3D skybox peaks crown >= 50% of standing positions!
    # - Sealed Zone 3 Glacier Conduit backing walls kept full Z=720 so all Conduit areaportals remain 100% watertight!
    # ==================================================================
    _add_glacier_mass(
        m, -3392, 1536, -896, 2048, z_low=-256, z_mid=320, z_top=496, sky_top=SKY_Z,
        slope_dir="+y", slope_rise=80, label="rim_north_w_open",
    )
    _add_glacier_mass(
        m, -896, 1536, 1120, 2048, z_low=-256, z_mid=384, z_top=720, sky_top=SKY_Z,
        slope_dir="+y", slope_rise=64, label="rim_north_w_conduit",
    )
    _add_glacier_mass(
        m, 1536, 1536, 3200, 2048, z_low=-256, z_mid=384, z_top=720, sky_top=SKY_Z,
        slope_dir="+y", slope_rise=64, label="rim_north_e",
    )
    _add_glacier_mass(
        m, 1120, 1920, 1536, 2048, z_low=-256, z_mid=384, z_top=720, sky_top=SKY_Z,
        slope_dir="+y", slope_rise=64, label="rim_north_back",
    )
    _add_glacier_mass(
        m, 2944, -2560, 3200, 1536, z_low=-256, z_mid=368, z_top=528, sky_top=SKY_Z,
        slope_dir="+x", slope_rise=64, label="rim_east",
    )
    # Interior TOOLSSKYBOX VIS curtains removed so Source PVS never slices buildings/cliffs or causes mesh pop-in!
    # North-west upper glacier rim (lowered to 448+64 so 3D skybox western peaks shine cleanly!)
    _add_glacier_mass(
        m, -3392, -1664, -3072, 1536, z_low=-256, z_mid=288, z_top=448, sky_top=SKY_Z,
        slope_dir="-x", slope_rise=64, label="rim_west_north",
    )
    # Open Western Descending Alpine Slope beside BLU Outpost (X=-3392..-3072, Y=-2304..-1664) with distant comms/radar silhouettes!
    m.add_box(
        (-3136, -2304, -256),
        (-3072, -1664, 56),
        material="BRICK/COBBLEWALL001_SNOW",
        face_materials={"top": "NATURE/SNOW_FULL001"},
        label="west_parapet_z1",
    )
    m.add_box((-3392, -2304, 56), (-3072, -1664, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_west_vista_z1")
    m.add_ramp(
        (-3392, -2304, -128),
        (-3136, -1664, 32),
        ascend_toward="+x",
        material="NATURE/CLIFFFACE002A",
        slope_material="NATURE/SNOW_FULL001",
        label="west_descending_snowslope",
    )
    # Distant western alpine comms outpost & rocky crag silhouette (clearly readable looking west from BLU yard!)
    _add_oblique_crag(
        m,
        [(-3392, -2272), (-3200, -2240), (-3232, -1856), (-3392, -1824)],
        -256,
        112,
        240,
        sky_top=SKY_Z,
        clip=False,
        label="vista_west_radar_crag",
    )
    m.add_prop("models/props_spytech/radar001.mdl", (-3288, -2048, 402), angles=(0, 35, 0), solid=0)
    m.add_prop("models/props_rooftop/antenna01a.mdl", (-3248, -1920, 362), angles=(0, 15, 0), solid=0)
    m.add_prop("models/props_foliage/tree_pine_extrasmall_snow.mdl", (-3264, -2176, 240), angles=(0, 80, 0), solid=0)

    # Low cobble/snow south retaining parapets framing the Lower Meltwater Gorge (Z1), Expanded Snow-Gully (Z2) & Expanded Reactor Vista (Z4)
    m.add_box(
        (-3072, -2624, -256),
        (-1216, -2560, -24),
        material="BRICK/COBBLEWALL001_SNOW",
        face_materials={"top": "NATURE/SNOW_FULL001"},
        label="south_parapet_z1",
    )
    m.add_box(
        (-3136, -2560, -256),
        (-3072, -2304, 56),
        material="BRICK/COBBLEWALL001_SNOW",
        face_materials={"top": "NATURE/SNOW_FULL001"},
        label="west_parapet_z1_gorge",
    )
    m.add_box((-3392, -2560, 56), (-3072, -2304, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_west_vista_z1_gorge")
    m.add_box(
        (-256, -2624, -256),
        (1536, -2560, 112),
        material="BRICK/COBBLEWALL001_SNOW",
        face_materials={"top": "NATURE/SNOW_FULL001"},
        label="south_parapet_z2",
    )
    m.add_box(
        (1664, -2624, -256),
        (2944, -2560, 832),
        material="BRICK/WALL028",
        face_materials={"north": "COALMINES/RED_WALL3_MIDDLE", "top": "METAL/METALROOF005A"},
        label="z4_hall_wall_south",
    )
    m.add_box((-3392, -2944, -24), (-1216, -2560, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_south_vista_z1")
    m.add_box((-256, -2944, 112), (1536, -2560, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_south_vista_z2")

    # Low south-west & south-east corner rock abutments + eastern alpine terrace (open horizon straight to 3D skybox peaks!)
    _add_oblique_crag(
        m,
        [(-3392, -2944), (-2944, -2944), (-3072, -2560), (-3392, -2560)],
        -256,
        144,
        288,
        sky_top=SKY_Z,
        label="vista_sw_buttress",
    )
    _add_oblique_crag(
        m,
        [(2944, -2560), (3200, -2560), (3200, -2944), (2752, -2944)],
        -256,
        256,
        464,
        sky_top=SKY_Z,
        label="vista_se_buttress",
    )
    _add_oblique_crag(
        m,
        [(1600, -2848), (2752, -2816), (2880, -2624), (1664, -2624)],
        -256,
        64,
        160,
        sky_top=SKY_Z,
        clip=False,
        label="vista_terrace_e",
    )

    # ==================================================================
    # CARVED INTERIOR GLACIER MASSIFS (LOOP 7: Lowered 448-560 HU crowns + TOOLSSKYBOX VIS Curtains -> PVS <= 45% & 3D Sky >= 50%!)
    # Exposed vertical cliff faces are clad in real sculpted vertical displacement sheets below!
    # ==================================================================
    for mx0, my0, mx1, my1, mtop, sdir, srise, vax, mlbl in (
        # NW Glacier Massif lowered to 480+64 so northern 3D skybox peaks shine over BLU Outpost!
        (-3072, -1664, -2944, 1536, 480, "-x", 64, "y", "massif_nw_west_rim"),
        (-2944, -1024, -2688, 1536, 480, "+y", 64, "x", "massif_nw_west"),
        (-2688, -768, -1728, 1536, 480, "+y", 64, "x", "massif_nw"),
        # NW Divider Ridge lowered to 480+64 west of West Substation Bay; tunnel buffer sealed to 720 behind Y=320!
        (-1728, -768, -896, 1536, 480, "+y", 64, "x", "ridge_nw_divider_w"),
        (-896, -768, -608, 992, 496, "+y", 64, "x", "ridge_nw_divider_s"),
        (-896, 1472, -608, 1536, 720, None, 0, None, "seal_west_bay_north_ext"),
        (-608, -448, -256, 320, 496, "-x", 64, "y", "ridge_west_tunnel_buf_s"),
        (-608, 320, -256, 992, 720, "-x", 64, "y", "ridge_west_tunnel_buf_n"),
        (-608, 1472, -256, 1536, 720, None, 0, None, "seal_blu_fwd2_north"),
        # South-Central Glacier Spur lowered to 448+64 with full Y VIS curtain sealing Zone 1 <-> Zone 2!
        (-1216, -2624, -256, -1472, 448, "+y", 64, "y", "spur_south_central"),
        # Central Relay Spine framing BLU Forward Spawn 1 (lowered to 464+64 -> crisp skyline + tight VIS!)
        (-256, -448, 16, -64, 464, "-y", 64, "y", "spine_central_west"),
        (-32, -768, 16, -448, 464, "-x", 48, "y", "spine_central_sw_pier"),
        (16, -768, 512, -704, 464, "+x", 48, "x", "spine_central_south"),
        (16, -320, 512, -64, 464, "+y", 64, "x", "spine_central_north"),
        # Mid-Tunnel Glacier Ridge sealing Conduit South Wall & South Server Alcove (full Z=720 + X VIS curtain!)
        (448, 320, 704, 960, 720, "+y", 64, "x", "ridge_mid_tunnel_w"),
        (704, 320, 1152, 576, 720, "+y", 64, "x", "ridge_mid_tunnel_e"),
        # East Glacier Spine dividing Zone 2 completely from Zone 4 (outdoor Y=-2624..512 lowered to 528; Conduit seal Y=512..768 at 720!)
        (1536, -2624, 1664, 512, 528, "+x", 64, "y", "spine_east_glacier_s"),
        (1536, 512, 1664, 768, 720, "+x", 64, "y", "spine_east_glacier_n"),
        # NE Glacier Massif sealing Zone 3 East Server Wing (full Z=720!) & Zone 4 NE Yard
        (2240, 704, 2944, 768, 720, "+y", 64, "x", "massif_ne_divider"),
        (2560, 768, 2944, 1536, 720, "+y", 80, "x", "massif_ne_east"),
        (2240, 1472, 2560, 1536, 720, None, 0, None, "seal_ne_server_north"),
    ):
        _add_glacier_mass(
            m, mx0, my0, mx1, my1,
            z_low=208 if mlbl.startswith("seal_") else -256,
            z_mid=320,
            z_top=mtop,
            sky_top=SKY_Z,
            slope_dir=sdir, slope_rise=srise, vis_curtain_axis=vax, label=mlbl,
        )

    # Compact oblique rock buttresses only at key corners (removed giant 900-1120 HU flat peak_* slabs blocking 3D skybox!)
    oblique_shoulders: list[tuple[list[tuple[float, float]], float, float, float, bool, str]] = [
        ([(-2943, -1023), (-2688, -1023), (-2720, -768), (-2943, -800)], 0, 272, 464, True, "crag_z1_nw1"),
        ([(-1727, -1184), (-1664, -1088), (-1672, -832), (-1727, -768)], 0, 256, 448, True, "crag_z1_canyon_w"),
        ([(1665, 128), (1712, 192), (1712, 448), (1665, 512)], 256, 415, 528, True, "crag_z4_west_rib"),
        ([(2896, 128), (2943, 64), (2943, 480), (2896, 416)], 256, 415, 528, True, "crag_z4_east_rib"),
    ]
    for poly, z0, zm, zt, is_det, lbl in oblique_shoulders:
        _add_oblique_crag(m, poly, z0, zm, zt, sky_top=SKY_Z, clip=not is_det, as_detail=is_det, label=lbl)

    # ==================================================================
    # SEWN PLAYABLE SNOWDRIFT & ALPINE VALLEY DISPLACEMENT SHEETS (Loop 6!)
    # 0% buried, >= 70% on playable ground, >= 65% sewn shared edges, 24-68 HU sculpted alpine relief!
    # Every playable sheet replaces the flat snow cap on top of a sealed solid subfloor brush 16 HU below.
    # ==================================================================
    def _smooth_mask(dist: float, r_flat: float, r_full: float) -> float:
        t = max(0.0, min(1.0, (dist - r_flat) / max(1.0, r_full - r_flat)))
        return t * t * (3.0 - 2.0 * t)

    def _rect_clear_mask(x: float, y: float, boxes: list[tuple[float, float, float, float]], pad: float = 96.0) -> float:
        """Return 0.0 inside any protected corridor/prop box, ramping smoothly to 1.0 outside `pad` HU."""
        mval = 1.0
        for bx0, by0, bx1, by1 in boxes:
            dx = max(bx0 - x, 0.0, x - bx1)
            dy = max(by0 - y, 0.0, y - by1)
            d = math.hypot(dx, dy)
            mval = min(mval, _smooth_mask(d, 0.0, pad))
        return mval

    # 1. Zone 1 Expanded BLU North Logistics Flank Yard (nx=4, ny=3 -> 12 sewn tiles, playable Z=0!)
    z1_nyard_clear = [
        (-2600, -1664, -1728, -1480),  # clear of BLU alley & snow-shed north edge + barrier
        (-2580, -1320, -2400, -1040),  # clear of small_substation1 & ammo_medium
        (-2380, -1480, -2100, -1260),  # clear of miningcrate002 & health_small
        (-2060, -1420, -1900, -1260),  # clear of barrel_crate
    ]
    def _z1_nyard_h(x: float, y: float) -> float:
        mk = _rect_clear_mask(x, y, z1_nyard_clear, pad=88.0)
        wave = 0.55 + 0.45 * math.sin(x * 0.009 + y * 0.007) * math.cos(y * 0.011 - x * 0.004)
        return round(44.0 * mk * wave, 1)

    def _z1_nyard_a(x: float, y: float) -> float:
        return round(240.0 * max(0.0, min(1.0, 0.35 + 0.65 * math.sin(x * 0.008 + y * 0.009))), 1)

    m.add_displacement_sheet(
        (-2688, -1664, -16),
        (-1728, -768, 0),
        "PL_BARNBLITZ/BLENDSNOWTODIRT001",
        nx=4,
        ny=3,
        height_fn=_z1_nyard_h,
        alpha_fn=_z1_nyard_a,
        feather_edges=True,
        feather_width=0.14,
        power=3,
        lightmapscale=24,
        label="disp_play_z1_nyard",
    )

    # 2. Zone 1 Lower Meltwater Gorge Basin (nx=4, ny=2 -> 8 sewn tiles, playable Z=-96!)
    z1_gorge_clear = [
        (-2496, -2496, -1472, -2368),  # central gorge lane, crates, pickups & ground overlays!
    ]
    def _z1_gorge_h(x: float, y: float) -> float:
        mk = _rect_clear_mask(x, y, z1_gorge_clear, pad=64.0)
        return round(32.0 * mk * (0.6 + 0.4 * math.sin(x * 0.012 + y * 0.014)), 1)

    m.add_displacement_sheet(
        (-2496, -2560, -112),
        (-1472, -2304, -96),
        "PL_BARNBLITZ/BLENDSNOWTODIRT001",
        nx=4,
        ny=2,
        height_fn=_z1_gorge_h,
        alpha_fn=_z1_nyard_a,
        feather_edges=True,
        feather_width=0.14,
        power=3,
        lightmapscale=24,
        label="disp_play_z1_gorge",
    )

    # 3. Zone 1 Canyon Road Snowbanks (nx=3, ny=3 -> 9 sewn tiles, playable Z=0; trimmed at X=-1216 for Ramp 1 easing apron!)
    # Smoothly grades Disp 91 cart lane (X=-1344..-1216, Y=-1296..-1008) down to -3.0 HU flush with Ramp 1 apron (0 cart hits!)
    z1_canyon_clear = [
        (-1680, -1504, -1200, -1008),  # diagonal canyon S-curve + Ramp 1 cart approach
        (-1280, -1008, -1200, -768),   # Ramp 1 north flank snow-shed entry!
        (-1728, -1472, -1632, -1120),  # west crates & construction light
        (-1344, -1504, -1216, -1344),  # east wood pile
    ]
    def _z1_canyon_h(x: float, y: float) -> float:
        # Manual outer-edge feathering matching feather_width=0.14 on W/S/N and non-ramp E borders
        tx = min((x - (-1728.0)) / 512.0, ((-1216.0) - x) / 512.0)
        ty = min((y - (-1504.0)) / 736.0, ((-768.0) - y) / 736.0)
        ex = min(1.0, max(0.0, tx / 0.14))
        ey = min(1.0, max(0.0, ty / 0.14))
        edge_f = (ex * ex * (3.0 - 2.0 * ex)) * (ey * ey * (3.0 - 2.0 * ey))
        # Smooth -3.0 HU depressed roadbed trough approaching Ramp 1 (X=-1344..-1216, Y=-1312..-992)
        if x >= -1344.0 and -1312.0 <= y <= -992.0:
            fx_dep = _smooth_mask(x - (-1344.0), 0.0, 32.0)  # 0 at -1344 -> 1 by -1312..-1216
            dy_in = min(y - (-1312.0), (-992.0) - y)
            fy_dep = _smooth_mask(dy_in, 0.0, 16.0)          # 0 at curbs -> 1 inside Y=-1296..-1008
            dep = -3.0 * fx_dep * fy_dep
            if dep < -0.05:
                return round(dep, 2)
        mk = _rect_clear_mask(x, y, z1_canyon_clear, pad=64.0)
        return round(42.0 * mk * edge_f * (0.6 + 0.4 * math.cos(x * 0.011 - y * 0.009)), 1)

    m.add_displacement_sheet(
        (-1728, -1504, -16),
        (-1216, -768, 0),
        "PL_BARNBLITZ/BLENDSNOWTODIRT001",
        nx=3,
        ny=3,
        height_fn=_z1_canyon_h,
        alpha_fn=_z1_nyard_a,
        feather_edges=False,
        power=3,
        lightmapscale=24,
        label="disp_play_z1_canyon",
    )

    # 3B. Zone 1 South Canyon Diagonal Snowbanks (nx=3, ny=3 -> 9 sewn tiles, playable Z=0!)
    z1_canyon_s_clear = [
        (-1728, -2096, -1248, -1504),  # diagonal canyon sweep & props!
        (-1728, -2256, -1216, -2048),  # south cover crates & tire
    ]
    def _z1_canyon_s_h(x: float, y: float) -> float:
        mk = _rect_clear_mask(x, y, z1_canyon_s_clear, pad=64.0)
        return round(36.0 * mk * (0.6 + 0.4 * math.sin(x * 0.010 + y * 0.012)), 1)

    m.add_displacement_sheet(
        (-1728, -2304, -16),
        (-1216, -1504, 0),
        "PL_BARNBLITZ/BLENDSNOWTODIRT001",
        nx=3,
        ny=3,
        height_fn=_z1_canyon_s_h,
        alpha_fn=_z1_nyard_a,
        feather_edges=True,
        feather_width=0.14,
        power=3,
        lightmapscale=24,
        label="disp_play_z1_canyon_s",
    )

    # 4. CP 1 Outpost Ridge West Snowfield (nx=3, ny=3 -> 9 sewn tiles, playable Z=160!)
    cp1_clear = [
        (-512, -1296, 96, -1008),   # cart track & CP 1 cap zone!
        (-288, -1472, -96, -896),   # CP 1 ridge gatehouse!
        (-512, -1024, 96, -896),    # Watch-Lodge west ramp & overlays!
        (-448, -1472, -320, -1344), # wooden barrel
        (-112, -1440, 20, -1312),   # barrel01
    ]
    def _cp1_h(x: float, y: float) -> float:
        mk = _rect_clear_mask(x, y, cp1_clear, pad=64.0)
        return round(34.0 * mk * (0.6 + 0.4 * math.sin(x * 0.012 + y * 0.011)), 1)

    m.add_displacement_sheet(
        (-512, -1472, 144),
        (96, -896, 160),
        "PL_BARNBLITZ/BLENDSNOWTODIRT001",
        nx=3,
        ny=3,
        height_fn=_cp1_h,
        alpha_fn=_z1_nyard_a,
        feather_edges=True,
        feather_width=0.14,
        power=3,
        lightmapscale=24,
        label="disp_play_cp1_field",
    )

    # 4B. CP 1 Alpine Watch Yard Snowfield (nx=3, ny=2 -> 6 sewn tiles, seals X=-608..-32, Y=-768..-448 flush at Z=160!)
    cp1_watch_clear = [
        (-448, -672, -64, -496),  # crates, health kit & north lodge door apron
    ]
    def _cp1_watch_h(x: float, y: float) -> float:
        mk = _rect_clear_mask(x, y, cp1_watch_clear, pad=56.0)
        return round(28.0 * mk * (0.6 + 0.4 * math.cos(x * 0.013 + y * 0.011)), 1)

    m.add_displacement_sheet(
        (-608, -768, 144),
        (-32, -448, 160),
        "PL_BARNBLITZ/BLENDSNOWTODIRT001",
        nx=3,
        ny=2,
        height_fn=_cp1_watch_h,
        alpha_fn=_z1_nyard_a,
        feather_edges=True,
        feather_width=0.14,
        power=3,
        lightmapscale=24,
        label="disp_play_cp1_watch_yard",
    )

    # 4C. CP 1 East Plateau Snowfield (nx=2, ny=3 -> 6 sewn tiles, playable Z=160!)
    cp1_east_clear = [
        (96, -1344, 384, -1024),   # cart track & turn into Ramp 1B + overlays!
        (96, -928, 448, -768),     # Watch-Lodge east ramp!
        (368, -1200, 496, -1040),  # barrel_crate_half
    ]
    def _cp1_east_h(x: float, y: float) -> float:
        mk = _rect_clear_mask(x, y, cp1_east_clear, pad=56.0)
        return round(30.0 * mk * (0.6 + 0.4 * math.sin(x * 0.011 - y * 0.012)), 1)

    m.add_displacement_sheet(
        (96, -1344, 144),
        (512, -768, 160),
        "PL_BARNBLITZ/BLENDSNOWTODIRT001",
        nx=2,
        ny=3,
        height_fn=_cp1_east_h,
        alpha_fn=_z1_nyard_a,
        feather_edges=True,
        feather_width=0.14,
        power=3,
        lightmapscale=24,
        label="disp_play_cp1_east",
    )

    # 5. Zone 2 Expanded South Snow-Gully Basin (nx=4, ny=3 -> 12 sewn tiles, playable Z=64, cleared for diagonal gully sweep!)
    z2_gully_clear = [
        (96, -2256, 1312, -1824),   # diagonal snow-gully cart corridor & turn!
        (768, -2560, 960, -1824),   # South Gully Bridge piers!
        (40, -2400, 720, -2100),    # crates, urban_crate001, barrel_flatbed & health_small!
        (920, -2400, 1360, -2080),  # concrete barrier, oildrum & mining_cart!
        (1100, -2420, 1264, -2240), # mining_cart_supplies001
        (128, -2384, 1312, -2120),  # snow patch ground overlays!
    ]
    def _z2_gully_h(x: float, y: float) -> float:
        mk = _rect_clear_mask(x, y, z2_gully_clear, pad=72.0)
        return round(54.0 * mk * (0.58 + 0.42 * math.sin(x * 0.008 + y * 0.009) * math.cos(x * 0.005 - y * 0.007)), 1)

    m.add_displacement_sheet(
        (-256, -2560, 48),
        (1376, -1856, 64),
        "PL_BARNBLITZ/BLENDSNOWTODIRT001",
        nx=4,
        ny=3,
        height_fn=_z2_gully_h,
        alpha_fn=_z1_nyard_a,
        feather_edges=True,
        feather_width=0.13,
        power=3,
        lightmapscale=24,
        label="disp_play_z2_gully",
    )

    # 6. Zone 2 East Snow-Trench Snowbanks (nx=2, ny=5 -> 10 sewn tiles, playable Z=64!)
    z2_trench_clear = [
        (1376, -2560, 1488, -384),  # full 112 HU west walkable lane, pickups & ground overlays!
    ]
    def _z2_trench_h(x: float, y: float) -> float:
        mk = _rect_clear_mask(x, y, z2_trench_clear, pad=40.0)
        return round(28.0 * mk * (0.65 + 0.35 * math.sin(y * 0.011)), 1)

    m.add_displacement_sheet(
        (1376, -2560, 48),
        (1536, -384, 64),
        "PL_BARNBLITZ/BLENDSNOWTODIRT001",
        nx=2,
        ny=5,
        height_fn=_z2_trench_h,
        alpha_fn=_z1_nyard_a,
        feather_edges=True,
        feather_width=0.10,
        power=3,
        lightmapscale=24,
        label="disp_play_z2_trench",
    )

    # 6B. Zone 4 NE Staging Yard Snowdrift (nx=3, ny=2 -> 6 sewn tiles, playable Z=256!)
    z4_ne_clear = [
        (2464, 128, 2816, 544),  # east balcony ramp & landing!
        (2288, 240, 2608, 448),  # tank001 & snow patch overlay!
    ]
    def _z4_ne_h(x: float, y: float) -> float:
        mk = _rect_clear_mask(x, y, z4_ne_clear, pad=56.0)
        return round(32.0 * mk * (0.6 + 0.4 * math.sin(x * 0.010 + y * 0.011)), 1)

    m.add_displacement_sheet(
        (2240, 128, 240),
        (2944, 704, 256),
        "PL_BARNBLITZ/BLENDSNOWTODIRT001",
        nx=3,
        ny=2,
        height_fn=_z4_ne_h,
        alpha_fn=_z1_nyard_a,
        feather_edges=True,
        feather_width=0.14,
        power=3,
        lightmapscale=24,
        label="disp_play_z4_ne_yard",
    )

    # 7 & 8. Unburied Descending Alpine South Valley Sheets (0.0% buried!)
    def _valley_w_h(x: float, y: float) -> float:
        return round(56.0 * (0.5 + 0.5 * math.sin(x * 0.0045 + y * 0.007) * math.cos(x * 0.003 - y * 0.006)), 1)

    def _valley_m_h(x: float, y: float) -> float:
        return round(64.0 * (0.5 + 0.5 * math.sin(x * 0.004 + y * 0.0065 + 0.8) * math.cos(x * 0.0035 - y * 0.005)), 1)

    m.add_displacement_sheet(
        (-2976, -2752, -160),
        (-1216, -2624, -96),
        "NATURE/BLENDROCKGROUNDWALLSNOW",
        nx=4,
        ny=2,
        height_fn=_valley_w_h,
        alpha_fn=_z1_nyard_a,
        feather_edges=True,
        feather_width=0.14,
        power=3,
        lightmapscale=32,
        label="disp_vista_valley_w",
    )
    m.add_displacement_sheet(
        (-1216, -2752, -96),
        (1536, -2624, -16),
        "NATURE/BLENDROCKGROUNDWALLSNOW",
        nx=4,
        ny=2,
        height_fn=_valley_m_h,
        alpha_fn=_z1_nyard_a,
        feather_edges=True,
        feather_width=0.14,
        power=3,
        lightmapscale=32,
        label="disp_vista_valley_mid",
    )

    # ==================================================================
    # LOOP 7 BREAKTHROUGH: SCULPTED VERTICAL DISPLACED GLACIER CLIFFS (face="north"|"south"|"east"|"west"!)
    # Replaces flat rock/snow brush cliff faces across Zones 1, 2 & 4 with real craggy WorldVertexTransition
    # rock-and-ice glacier walls (boosting visible terrain from 4% -> >= 20% and slashing flat brush cliffs < 15%!)
    # ==================================================================
    def _make_cliff_fns(amp: float, z_bot: float, z_top: float, seed: float):
        z_span = max(1.0, z_top - z_bot)

        def _h(u: float, z: float) -> float:
            # Multi-octave vertical glacial rock ledges & horizontal wind-scoured ice strata (always >= 6 HU proud!)
            s1 = 0.5 + 0.5 * math.sin(u * 0.0085 + seed + 0.45 * math.cos(z * 0.012))
            s2 = 0.5 + 0.5 * math.cos(u * 0.019 - z * 0.017 + seed * 1.7)
            strata = 0.5 + 0.5 * math.sin(z * 0.028 + seed * 0.8)
            return round(6.0 + (amp - 6.0) * (0.50 * s1 + 0.30 * s2 + 0.20 * strata), 1)

        def _a(u: float, z: float) -> float:
            # Dark craggy alpine cliff rock near the base transitioning into sunlit snow strata higher up
            tz = max(0.0, min(1.0, (z - z_bot) / z_span))
            wob = 0.14 * math.sin(u * 0.012 + seed)
            return round(max(0.0, min(255.0, (tz + wob) * 265.0)), 1)

        return _h, _a

    vert_cliff_specs: list[tuple[tuple[float, float, float], tuple[float, float, float], str, int, int, float, float, str]] = [
        # 1. Zone 1 North Glacier Cliff (massif_nw south face, framing BLU North Logistics Yard!)
        ((-2688, -768, 0), (-1728, -752, 480), "south", 4, 2, 34.0, 0.5, "disp_cliff_z1_nw"),
        # 2. Zone 1 Canyon North-East Glacier Cliff (ridge_nw_divider_w south face, hugging Zone 1 diagonal curve!)
        ((-1728, -768, 0), (-896, -752, 480), "south", 4, 2, 34.0, 1.3, "disp_cliff_z1_canyon_n"),
        # 3. Zone 1 Spur West Glacier Cliff (spur_south_central west face, monumental diagonal-curve rock wall!)
        ((-1216, -2560, -96), (-1200, -1472, 448), "west", 4, 2, 32.0, 2.1, "disp_cliff_z1_spur_w"),
        # 4. Zone 1 West North-Rim Cliff (rim_west_north east face!)
        ((-3088, -1664, 0), (-3072, -1024, 448), "east", 3, 2, 28.0, 2.9, "disp_cliff_z1_west"),
        # 5. Zone 2 Spur East Glacier Cliff (spur_south_central east face, framing diagonal Snow-Gully!)
        ((-272, -2560, 64), (-256, -1536, 448), "east", 4, 2, 32.0, 3.7, "disp_cliff_z2_spur_e"),
        # 6. Zone 2 East Glacier Spine West Face — South Half (lining diagonal Snow-Gully & East Trench!)
        ((1536, -2560, 64), (1552, -1152, 528), "west", 4, 2, 26.0, 4.4, "disp_cliff_z2_spine_s"),
        # 7. Zone 2 East Glacier Spine West Face — North Half (hugging CP 2 diagonal Relay Courtyard!)
        ((1536, -1152, 64), (1552, 320, 528), "west", 4, 2, 26.0, 5.1, "disp_cliff_z2_spine_n"),
        # 8. Zone 2 Mid-Tunnel Ridge South Cliff (crowning north side of CP 2 Relay Courtyard!)
        ((448, 320, 160), (1152, 336, 720), "south", 4, 2, 32.0, 5.9, "disp_cliff_z2_mid_s"),
        # 9. Zone 1/2 Central Spine South Cliff (overlooking CP 1 Watch-Lodge & East Plateau!)
        ((16, -768, 160), (512, -752, 464), "south", 3, 2, 26.0, 6.6, "disp_cliff_cp1_central_s"),
        # 10. Zone 4 NE East Rim Glacier Cliff (rim_east west face above NE Staging Yard!)
        ((2944, 128, 256), (2960, 704, 528), "west", 3, 2, 26.0, 7.2, "disp_cliff_z4_east_ne"),
        # 11. Zone 4 West Reactor Upper Glacier Cliff (spine_east_glacier east face above West Catwalk!)
        ((1648, -1536, 416), (1664, -512, 528), "east", 4, 2, 24.0, 8.0, "disp_cliff_z4_west_hi"),
        # 12. Zone 4 East Rim Upper Glacier Cliff (rim_east west face above East Garrison Balcony!)
        ((2944, -1632, 416), (2960, -768, 528), "west", 3, 2, 24.0, 8.7, "disp_cliff_z4_east_hi"),
    ]
    for cmins, cmaxs, cface, cnx, cny, camp, cseed, clbl in vert_cliff_specs:
        chf, caf = _make_cliff_fns(camp, cmins[2], cmaxs[2], cseed)
        m.add_displacement_sheet(
            cmins,
            cmaxs,
            "NATURE/BLENDROCKGROUNDWALLSNOW",
            nx=cnx,
            ny=cny,
            height_fn=chf,
            alpha_fn=caf,
            feather_edges=True,
            feather_width=0.10,
            power=3,
            face=cface,  # type: ignore[arg-type]
            lightmapscale=24,
            label=clbl,
        )

    # ==================================================================
    # LAYERED ALPINE EVERGREEN GROVES (Snapped cleanly onto valley sheets & lowered ridge crowns — 0 floating trees!)
    # ==================================================================
    for tx, ty, tz, tyaw, tmdl in (
        # Lower descending alpine valley evergreen banks (seated solidly on valley displacement sheets!)
        (-2848, -2704, -96, 15, "models/props_foliage/tree_pine_small_snow.mdl"),
        (-2560, -2688, -96, 85, "models/props_foliage/tree_pine_extrasmall_snow.mdl"),
        (-2240, -2704, -96, 140, "models/props_foliage/tree_pine_small_snow.mdl"),
        (-1856, -2704, -96, 45, "models/props_foliage/tree_pine_extrasmall_snow.mdl"),
        (-1536, -2688, -96, 200, "models/props_foliage/tree_pine_small_snow.mdl"),
        (-960, -2688, -16, 30, "models/props_foliage/tree_pine_extrasmall_snow.mdl"),
        (-576, -2704, -16, 110, "models/props_foliage/tree_pine_small_snow.mdl"),
        (-192, -2688, -16, 170, "models/props_foliage/tree_pine_extrasmall_snow.mdl"),
        (256, -2704, -16, 60, "models/props_foliage/tree_pine_small_snow.mdl"),
        (640, -2688, -16, 130, "models/props_foliage/tree_pine_extrasmall_snow.mdl"),
        (1024, -2704, -16, 215, "models/props_foliage/tree_pine_small_snow.mdl"),
        (1248, -2688, -16, 75, "models/props_foliage/tree_pine_extrasmall_snow.mdl"),
        (1856, -2720, 160, 25, "models/props_foliage/tree_pine_extrasmall_snow.mdl"),
        (2304, -2720, 160, 150, "models/props_foliage/tree_pine_small_snow.mdl"),
        # Ridge-shoulder clusters seated flush on peaked massif snowbank slopes (0 inside VIS curtains, 0 floating!)
        (-2816, -896, 480, 40, "models/props_foliage/tree_pine_extrasmall_snow.mdl"),
        (-2560, -640, 480, 20, "models/props_foliage/tree_pine_small_snow.mdl"),
        (-2112, -576, 484, 115, "models/props_foliage/tree_pine_extrasmall_snow.mdl"),
        (-2432, 128, 524, 55, "models/props_foliage/tree_pine_small_snow.mdl"),
        (-1472, -128, 512, 75, "models/props_foliage/tree_pine_extrasmall_snow.mdl"),
        (-1024, 192, 520, 180, "models/props_foliage/tree_pine_small_snow.mdl"),
        (-640, -1984, 496, 95, "models/props_foliage/tree_pine_extrasmall_snow.mdl"),
        (-448, -1728, 472, 160, "models/props_foliage/tree_pine_extrasmall_snow.mdl"),
        (-192, -256, 488, 35, "models/props_foliage/tree_pine_extrasmall_snow.mdl"),
        (832, 384, 744, 140, "models/props_foliage/tree_pine_extrasmall_snow.mdl"),
        (1560, -1280, 544, 65, "models/props_foliage/tree_pine_extrasmall_snow.mdl"),
        (1560, -256, 544, 210, "models/props_foliage/tree_pine_extrasmall_snow.mdl"),
        (2720, 960, 756, 125, "models/props_foliage/tree_pine_small_snow.mdl"),
        (2688, 1344, 756, 10, "models/props_foliage/tree_pine_extrasmall_snow.mdl"),
    ):
        m.add_prop(tmdl, (tx, ty, tz), angles=(0, tyaw, 0), solid=0)

    # Valley rock formations, shrubs & VERIFIED .phy solid cover (clear of new diagonal Zone 1 canyon curve!)
    for rx, ry, rz, ryaw, rmdl, rsol in (
        (-2400, -2688, -96, 20, "models/props_forest/cliff_wall_07.mdl", 0),
        (-1664, -2688, -96, 115, "models/props_forest/cliff_wall_08.mdl", 0),
        (-768, -2688, -16, 55, "models/props_forest/cliff_wall_06.mdl", 0),
        (512, -2688, -16, 175, "models/props_forest/cliff_wall_07.mdl", 0),
        (1152, -2688, -16, 90, "models/props_forest/cliff_wall_08.mdl", 0),
        (-2048, -2688, -96, 35, "models/props_foliage/shrub_03b.mdl", 0),
        (-384, -2688, -16, 120, "models/props_foliage/shrub_03c.mdl", 0),
        (832, -2688, -16, 65, "models/props_foliage/shrub_03b.mdl", 0),
        (-1680, -1024, 0, 45, "models/props_c17/concrete_barrier001a.mdl", 6),
        (-1264, -1456, 4, 130, "models/props_forest/wood_pile_short.mdl", 6),
        (48, -1536, 160, 80, "models/props_c17/concrete_barrier001a.mdl", 6),
        (1248, -2384, 64, 25, "models/props_2fort/miningcrate001.mdl", 6),
        (-2176, -2688, -96, 15, "models/props_forest/cliff_wall_09a.mdl", 0),
        (960, -2688, -16, 145, "models/props_forest/cliff_wall_09b.mdl", 0),
    ):
        m.add_prop(rmdl, (rx, ry, rz), angles=(0, ryaw, 0), solid=rsol)

    # ==================================================================
    # ZONE 1: BLU SNOWBOUND LOGISTICS OUTPOST + LOWER MELTWATER GORGE (Z=-96) -> CP 1
    # ==================================================================
    m.add_box(
        (-3072, -2304, -256),
        (-1728, -1664, 0),
        material="NATURE/CLIFFFACE002A",
        face_materials={"top": "NATURE/SNOWFLOOR001A"},
        label="z1_yard_subfloor",
    )
    m.add_box(
        (-1728, -2304, -256),
        (-1216, -1504, -16),
        material="NATURE/CLIFFFACE002A",
        face_materials={"top": "TOOLS/TOOLSNODRAW"},
        label="z1_canyon_south_subfloor_disp",
    )
    # LOWER FROZEN MELTWATER GORGE FLANK (Z=-96 = 96 HU BELOW TRACK!) — solid subfloor capped at -112 under sewn snowdrift sheet!
    m.add_box(
        (-3072, -2560, -256),
        (-2752, -2304, 0),
        material="NATURE/CLIFFFACE002A",
        face_materials={"top": "NATURE/SNOWFLOOR001A"},
        label="z1_gorge_west_apron",
    )
    m.add_box(
        (-2752, -2560, -256),
        (-2496, -2304, -96),
        material="NATURE/CLIFFFACE002A",
        face_materials={"top": "NATURE/SNOWFLOOR001A"},
        label="z1_meltwater_gorge_floor_w",
    )
    m.add_box(
        (-2496, -2560, -256),
        (-1472, -2304, -112),
        material="NATURE/CLIFFFACE002A",
        face_materials={"top": "TOOLS/TOOLSNODRAW"},
        label="z1_meltwater_gorge_subfloor_mid",
    )
    m.add_box(
        (-1472, -2560, -256),
        (-1216, -2304, -96),
        material="NATURE/CLIFFFACE002A",
        face_materials={"top": "NATURE/SNOWFLOOR001A"},
        label="z1_meltwater_gorge_floor_e",
    )
    # West descent ramp (X=-2752..-2496, 256 run x 96 drop = 20.6 deg <= 1:2!) & East climb ramp (X=-1472..-1216, 20.6 deg!)
    m.add_ramp(
        (-2752, -2528, -96),
        (-2496, -2320, 0),
        ascend_toward="-x",
        material="WOOD/WOOD_FLOOR002",
        label="z1_gorge_ramp_west",
    )
    m.add_ramp(
        (-1472, -2528, -96),
        (-1216, -2320, 0),
        ascend_toward="+x",
        material="WOOD/WOOD_FLOOR002",
        label="z1_gorge_ramp_east",
    )
    # Gorge solid cover & flanking pickups!
    m.add_prop("models/props_2fort/miningcrate001.mdl", (-2176, -2432, -96), angles=(0, 15, 0), solid=6)
    m.add_prop("models/props_hydro/barrel_crate_half.mdl", (-1792, -2432, -96), angles=(0, 32, 0), solid=6)
    m.add_prop("models/props_trainyard/handrail128.mdl", (-2240, -2296, 0), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (-1728, -2296, 0), angles=(0, 90, 0), solid=0)
    m.add_pickup("health_medium", (-2016, -2432, -96))
    m.add_pickup("ammo_medium", (-1920, -2432, -96))
    # EXPANDED BLU NORTH LOGISTICS FLANK YARD (X=-2944..-1728, Y=-1664..-1024 + X=-2688..-1728, Y=-1024..-768 -> >1.0M HU^2 off-track!)
    # Solid subfloor capped at Z=-16 underneath sewn disp_play_z1_nyard (0% buried, 100% sealed!)
    m.add_box(
        (-2944, -1664, -256),
        (-2688, -1024, 0),
        material="NATURE/CLIFFFACE002A",
        face_materials={"top": "NATURE/SNOWFLOOR001A"},
        label="z1_north_logistics_yard_west",
    )
    m.add_box(
        (-2688, -1664, -256),
        (-1728, -768, -16),
        material="NATURE/CLIFFFACE002A",
        face_materials={"top": "TOOLS/TOOLSNODRAW"},
        label="z1_north_logistics_yard_subfloor",
    )
    # BLU corrugated steel logistics wall trim reinforcing BLU territory identity along North Yard West!
    add_func_detail(
        m,
        [
            Brush.box((-2944, -1040, 0), (-2688, -1024, 160), material="PL_BARNBLITZ/METALSIDING_BLUE001C"),
            Brush.box((-2944, -1664, 0), (-2928, -1040, 144), material="PL_BARNBLITZ/METALSIDING_BLUE001D"),
        ],
    )
    m.add_prop("models/props_hydro/small_substation1.mdl", (-2496, -1184, 94), angles=(0, 90, 0), solid=2)
    m.add_prop("models/props_2fort/miningcrate002.mdl", (-2304, -1408, 0), angles=(0, 22, 0), solid=6)
    m.add_prop("models/props_hydro/barrel_crate.mdl", (-1984, -1344, 0), angles=(0, 40, 0), solid=6)
    m.add_prop("models/props_c17/concrete_barrier001a.mdl", (-2144, -1536, 0), angles=(0, 10, 0), solid=6)
    m.add_pickup("health_small", (-2176, -1344, 0))
    m.add_pickup("ammo_medium", (-2432, -1344, 0))
    m.add_box(
        (-1728, -1504, -256),
        (-1216, -768, -16),
        material="NATURE/CLIFFFACE002A",
        face_materials={"top": "TOOLS/TOOLSNODRAW"},
        label="z1_canyon_subfloor_disp",
    )
    # Flanking flat Z=0 snow pads alongside Ramp 1 easing apron (X=-1216..-1152)
    m.add_box(
        (-1216, -1504, -256),
        (-1152, -1312, 0),
        material="NATURE/CLIFFFACE002A",
        face_materials={"top": "NATURE/SNOWFLOOR001A"},
        label="z1_ramp1_apron_south_pad",
    )
    m.add_box(
        (-1216, -992, -256),
        (-1152, -768, 0),
        material="NATURE/CLIFFFACE002A",
        face_materials={"top": "NATURE/SNOWFLOOR001A"},
        label="z1_ramp1_apron_north_pad",
    )
    # Split blu_yard_apron cleanly around blu_spawn_outpost_floor (-3040..-2688, -2272..-1824) -> ZERO Z-fighting!
    m.add_box(
        (-2688, -2304, 0),
        (-1728, -1664, 2),
        material="CONCRETE/CONCRETEFLOOR003",
        label="blu_yard_apron",
    )
    m.add_box(
        (-3072, -1824, 0),
        (-2688, -1664, 2),
        material="CONCRETE/CONCRETEFLOOR003",
        label="blu_yard_apron_north_alley",
    )
    m.add_box(
        (-3072, -2304, 0),
        (-2688, -2272, 2),
        material="CONCRETE/CONCRETEFLOOR003",
        label="blu_yard_apron_south_lip",
    )
    m.add_box(
        (-3072, -2272, 0),
        (-3040, -1824, 2),
        material="CONCRETE/CONCRETEFLOOR003",
        label="blu_yard_apron_west_lip",
    )

    # DUAL-EXIT INITIAL BLU SPAWN ("Outpost Logistics Spawn", >= 74 HU grid spacing!)
    # Exit 1 (+x): main yard exit; Exit 2 (+y): screened North Logistics Alley (Y=-1824..-1664)!
    blu_init_room = _add_grid_spawn_room(
        m,
        "blu",
        mins=(-3008, -2240, 2),
        maxs=(-2720, -1856, 240),
        exit_face="+x",
        exit_width=208,
        exit_height=176,
        second_exit_face="+y",
        second_exit_width=144,
        wall_material="PL_BARNBLITZ/METALSIDING_BLUE001C",
        floor_material="CONCRETE/CONCRETEFLOOR003",
        ceiling_material="METAL/IBEAM001B",
        start_disabled=False,
        door_start_disabled=True,
        name_prefix="blu_spawn_outpost",
    )
    _add_gable_roof(
        m,
        -3040,
        -2272,
        -2688,
        -1824,
        272,
        64,
        ridge_axis="y",
        wall_mat="PL_BARNBLITZ/METALSIDING_BLUE001D",
        roof_mat="PL_BARNBLITZ/METALROOF_PANELS001",
        overhang=12,
        label="blu_init_gable",
    )
    m.add_box((-3056, -2288, 272), (-2672, -1808, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_blu_init_roof")
    # Timber snow-canopy sheltering BLU's North Logistics Alley exit
    add_func_detail(
        m,
        [
            Brush.box((-3040, -1824, 216), (-2688, -1664, 232), material="PL_BARNBLITZ/METALROOF_PANELS001"),
            Brush.box((-2704, -1680, 2), (-2688, -1664, 216), material="WOOD/WOOD_BEAM03"),
        ],
    )
    m.add_box((-3040, -1824, 232), (-2688, -1664, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_blu_alley_canopy")
    _add_nobuild(m, (-2688, -2240, 2), (-2560, -1664, 240), "nobuild_blu_outpost")

    # BLU Outpost Spawn Interior & Exterior Dressing (clear of all 12 spawn hulls >= 24 HU!)
    m.add_prop("models/props_trainyard/awning001.mdl", (-2686, -2048, 192), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/chimney006.mdl", (-2864, -1968, 334), angles=(0, 0, 0))
    m.add_prop("models/props_forest/chimney03.mdl", (-2864, -2144, 334), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_lights/lamp002.mdl", (-2684, -1888, 2), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_lights/walllight001a.mdl", (-2686, -2192, 168), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/fire_extinguisher.mdl", (-2736, -2224, 2), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_spytech/bench001a.mdl", (-2768, -2224, 2), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_spytech/wall_clock.mdl", (-2724, -2048, 196), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (-2686, -1920, 144), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_farm/junction_box.mdl", (-2686, -2208, 96), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_farm/gutter_pipe_128.mdl", (-2684, -1828, 128), angles=(0, 0, 0), solid=0)

    # BLU North Snow-Shed Logistics Depot (Z=2..144 -> roof deck Z=160; smooth 24.2-deg ramp)
    _add_walkable_building(
        m,
        -2208,
        -1824,
        -1728,
        -1664,
        2,
        144,
        wall_mat="PL_BARNBLITZ/METALSIDING_BLUE001D",
        roof_mat="METAL/FLOORPLATE01",
        door_sides=("west", "south", "east"),
        door_width=128,
        door_height=120,
        roof_deck=True,
        label="z1_blu_snow_shed",
    )
    # 352 HU run x 158 HU rise = 24.2 deg (<= 1:2!), with >= 160 HU unobstructed west landing from BLU spawn!
    m.add_ramp(
        (-2560, -1808, 2),
        (-2208, -1680, 160),
        ascend_toward="+x",
        material="PL_BARNBLITZ/WOODWALL_BROWNSLATS001",
        slope_material="WOOD/WOOD_FLOOR002",
        label="z1_shed_roof_ramp",
    )
    m.add_prop("models/props_trainyard/handrail128.mdl", (-2112, -1816, 160), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (-1856, -1816, 160), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_coalmines/window2b.mdl", (-2096, -1826, 88), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_coalmines/window2b.mdl", (-1840, -1826, 88), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_farm/vent001.mdl", (-1726, -1744, 96), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_farm/conduit01.mdl", (-2188, -1826, 80), angles=(0, 270, 0), solid=0)

    # BLU Snow-Shed Logistics Gate spanning initial straightaway at X=-1984..-1888 (taller asymmetric alpine gate!)
    m.add_wall_with_opening(
        (-1984, -2304, 2),
        (-1888, -1824, 344),
        axis="y",
        opening_center=-1984,
        opening_width=288,
        opening_height=264,
        material="PL_BARNBLITZ/METALSIDING_BLUE001C",
        label="z1_snow_shed_gate",
    )
    add_func_detail(
        m,
        [
            Brush.box((-2000, -2144, 264), (-1872, -1824, 288), material="WOOD/WOOD_BEAM03"),
            Brush.box((-1996, -2144, 2), (-1972, -2120, 264), material="WOOD/WOOD_BEAM03"),
            Brush.box((-1900, -2144, 2), (-1876, -2120, 264), material="WOOD/WOOD_BEAM03"),
        ],
    )
    _add_asymmetric_roof(
        m,
        -1984,
        -2304,
        -1888,
        -1824,
        344,
        76,
        ridge_axis="y",
        ridge_bias=0.35,
        wall_mat="PL_BARNBLITZ/METALSIDING_BLUE001D",
        roof_mat="PL_BARNBLITZ/METALROOF_PANELS001",
        overhang=18,
        label="z1_gate_gable",
    )
    m.add_box((-2016, -2320, 344), (-1856, -1808, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_z1_gate")
    m.add_prop("models/props_forest/icicle_lrg_straight.mdl", (-1886, -1984, 264), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_forest/icicle_med_straight.mdl", (-1986, -1984, 264), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_trainyard/train_signal004.mdl", (-1990, -1840, 248), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_trainyard/train_sign001.mdl", (-2024, -2160, 2), angles=(0, 180, 0), solid=0)

    # Zone 1 Rich Logistics Props & Cover (all cleanly clear of new diagonal canyon S-curve!)
    for pmdl, porg, pang, psol in (
        ("models/props_2fort/tank002.mdl", (-2240, -2192, 2), (0, 90, 0), 6),
        ("models/props_vehicles/pickup03.mdl", (-2560, -2192, 2), (0, 12, 0), 6),
        ("models/props_c17/concrete_barrier001a.mdl", (-1600, -2176, 0), (0, 15, 0), 6),
        ("models/props_hydro/barrel_crate.mdl", (-1280, -2048, 0), (0, 25, 0), 6),
        ("models/props_hydro/barrel_crate_half.mdl", (-1408, -2160, 0), (0, 45, 0), 6),
        ("models/props_2fort/miningcrate001.mdl", (-1696, -1184, 0), (0, 12, 0), 6),
        ("models/props_2fort/miningcrate002.mdl", (-1696, -1296, 0), (0, 38, 0), 6),
        ("models/props_2fort/oildrum.mdl", (-2064, -2208, 2), (0, 0, 0), 6),
        ("models/props_2fort/propane_tank_tall01.mdl", (-1744, -1840, 2), (0, 0, 0), 6),
        ("models/props_farm/wood_pile.mdl", (-1688, -1728, 14), (0, 0, 0), 6),
        ("models/props_forest/wood_pile_short.mdl", (-1280, -1424, 4), (0, 90, 0), 6),
        ("models/props_farm/pallet001.mdl", (-2144, -1696, 8), (0, 5, 0), 6),
        ("models/props_farm/box_cluster01.mdl", (-1984, -1696, 2), (0, 20, 0), 6),
        ("models/props_farm/box_cluster02.mdl", (-1776, -1696, 2), (0, 110, 0), 6),
        ("models/props_farm/spool_wire.mdl", (-2336, -2208, 26), (0, 35, 0), 6),
        ("models/props_farm/welding_machine01.mdl", (-1760, -1784, 2), (0, 180, 0), 6),
        ("models/props_farm/oilcan01b.mdl", (-1952, -1692, 2), (0, 15, 0), 0),
        ("models/props_2fort/tire002.mdl", (-1344, -2240, 4), (0, 30, 0), 6),
        ("models/props_mvm/construction_light02.mdl", (-1696, -1472, 0), (0, 45, 0), 6),
        ("models/props_barnblitz/track_switchbox_bb.mdl", (-1536, -1968, 0), (0, 90, 0), 2),
        ("models/props_gameplay/sign_barricade001a.mdl", (-1760, -2176, 2), (0, 180, 0), 6),
        ("models/props_hydro/road_bumper01.mdl", (-2048, -2272, 14), (0, 0, 0), 6),
        ("models/props_hydro/road_bumper01.mdl", (-1664, -2272, 14), (0, 0, 0), 6),
        ("models/props_well/hand_truck01.mdl", (-2160, -1792, 2), (0, 25, 0), 6),
        ("models/props_forest/milk_crate.mdl", (-1824, -1692, 2), (0, 12, 0), 6),
    ):
        m.add_prop(pmdl, porg, angles=pang, solid=psol)

    # Clear of ALL crates/pallets inside BLU Snow-Shed (Fix #5!)
    m.add_pickup("health_medium", (-2064, -1768, 2))
    m.add_pickup("ammo_medium", (-1888, -1768, 2))

    # --- RAMP 1: TRUE 3-LANE CLIMB TO CP 1 "OUTPOST RIDGE" (Z=0 -> Z=160, smooth parabolic easing apron!) ---
    # Flanking subbases for North & South flank lanes (X=-1152..-512, Z=0) + Cart lane subbase (X=-1216..-512, Z=-3)
    m.add_box((-1152, -1472, -256), (-512, -1312, 0), material="NATURE/CLIFFFACE002A", label="ramp1_subbase_s")
    m.add_box((-1152, -992, -256), (-512, -768, 0), material="NATURE/CLIFFFACE002A", label="ramp1_subbase_n")
    m.add_box((-1216, -1312, -256), (-512, -992, -3), material="NATURE/CLIFFFACE002A", label="ramp1_subbase_cart")
    # Lane 1 (Center): Smooth 6-segment parabolic eased Cart Ramp (X=-1216..-512, Z=-3 -> +1 -> +9 -> +21 -> +37 -> +149 -> +159)
    # Guarantees >= +3.3 HU front & rear corner clearance across forward, centered, AND rearward 50-HU wheelbase models!
    for rx0, rx1, rz0, rz1, rlbl in (
        (-1216, -1152, -3, 1, "ramp1_cart_ease_1"),
        (-1152, -1088, 1, 9, "ramp1_cart_ease_2"),
        (-1088, -1024, 9, 21, "ramp1_cart_ease_3"),
        (-1024, -960, 21, 37, "ramp1_cart_ease_4"),
        (-960, -576, 37, 149, "ramp1_cart_main"),
        (-576, -512, 149, 159, "ramp1_cart_crest"),
    ):
        if rz0 > -3:
            m.add_box((rx0, -1312, -3), (rx1, -992, rz0), material="CONCRETE/CONCRETEWALL009", label=f"{rlbl}_base")
        m.add_ramp(
            (rx0, -1312, rz0),
            (rx1, -992, rz1),
            ascend_toward="+x",
            material="CONCRETE/CONCRETEFLOOR003",
            label=rlbl,
        )
    m.add_box((-1152, -1344, 0), (-512, -1312, 176), material="BRICK/COBBLEWALL001_SNOW", label="ramp1_curb_south")
    # LOOP 8 FIX #1: Extend north timber snow-shed divider cleanly to X=-512 -> SEALS confirmed walk-in pit (-544, -960, 0) 100%!
    m.add_box(
        (-1152, -992, 0),
        (-512, -928, 304),
        material="PL_BARNBLITZ/WOODWALL_DARKBROWN001",
        label="ramp1_north_divider",
    )
    # Lane 2 (North): Occluded Timber Snow-Shed Flank Ramp finishing at X=-672 (giving 192 HU flat landing before Lodge ramp!)
    m.add_ramp(
        (-1152, -928, 0),
        (-672, -768, 160),
        ascend_toward="+x",
        material="WOOD/WOOD_FLOOR002",
        label="ramp1_north_flank",
    )
    m.add_box(
        (-672, -928, 0),
        (-512, -768, 160),
        material="BRICK/COBBLEWALL001_SNOW",
        face_materials={"top": "WOOD/WOOD_FLOOR002"},
        label="ramp1_north_flank_landing",
    )
    # Asymmetric pitched timber-and-steel snow-shed roof sheltering North Flank Trail (breaks flat roof slab!)
    m.add_box(
        (-1152, -992, 304),
        (-512, -768, 320),
        material="WOOD/WOOD_BEAM03",
        face_materials={"top": "PL_BARNBLITZ/METALROOF_PANELS001"},
        label="ramp1_north_shed_roof",
    )
    m.add_ramp(
        (-1168, -1008, 320),
        (-496, -752, 412),
        ascend_toward="+y",
        material="PL_BARNBLITZ/WOODWALL_DARKBROWN001",
        slope_material="PL_BARNBLITZ/METALROOF_PANELS001",
        label="ramp1_north_shed_pitch",
    )
    m.add_box((-1168, -1008, 412), (-496, -752, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_ramp1_north_shed")
    add_func_detail(
        m,
        [Brush.box((bx, -927, 288), (bx + 16, -769, 303), material="WOOD/WOOD_BEAM03") for bx in (-1088, -928, -768, -608)],
    )
    m.add_light((-832, -848, 280), color="255 215 155 320")
    m.add_prop("models/props_lights/light_cone_farm.mdl", (-832, -848, 288), angles=(0, 0, 0), solid=0)
    # Lane 3 (South): South Snow-Bank Climb (640 run x 160 rise = 14.0 deg)
    m.add_ramp(
        (-1152, -1472, 0),
        (-512, -1344, 160),
        ascend_toward="+x",
        material="NATURE/SNOW_FULL001",
        label="ramp1_south_flank",
    )

    # ==================================================================
    # CP 1 PLATEAU (Z=160) -> ZONE 2 SNOW-GULLY DIP (Z=64) -> RELAY COURTYARD (Z=160)
    # ==================================================================
    # CP 1 Plateau (X=-512..512, Y=-1472..-768, Z=160) + New CP 1 Alpine Watch Yard (X=-512..-32, Y=-768..-448, Z=160)!
    # West half capped at Z=144 underneath sewn disp_play_cp1_field (0% buried, 100% sealed!)
    m.add_box(
        (-512, -1472, -192),
        (96, -896, 144),
        material="BRICK/COBBLEWALL001_SNOW",
        face_materials={"top": "TOOLS/TOOLSNODRAW"},
        label="cp1_plateau_west_subfloor",
    )
    m.add_box(
        (-512, -896, -192),
        (96, -768, 160),
        material="BRICK/COBBLEWALL001_SNOW",
        face_materials={"top": "NATURE/SNOW_FULL001"},
        label="cp1_plateau_lodge_strip",
    )
    # LOOP 7 CRITICAL FIX #1: Seal the X=-608..-512, Y=-768..-448 subfloor pit FLUSH at Z=160!
    # Capped at Z=144 underneath sewn disp_play_cp1_watch_yard & disp_play_cp1_east (0% buried, 0 soft-lock pits!)
    m.add_box(
        (-608, -768, -256),
        (-32, -448, 144),
        material="BRICK/COBBLEWALL001_SNOW",
        face_materials={"top": "TOOLS/TOOLSNODRAW"},
        label="cp1_alpine_watch_yard",
    )
    m.add_prop("models/props_2fort/miningcrate001.mdl", (-352, -576, 160), angles=(0, 18, 0), solid=6)
    m.add_prop("models/props_hydro/barrel_crate_half.mdl", (-160, -560, 160), angles=(0, 35, 0), solid=6)
    m.add_pickup("health_small", (-272, -544, 160))
    m.add_box(
        (96, -1344, -192),
        (512, -768, 144),
        material="BRICK/COBBLEWALL001_SNOW",
        face_materials={"top": "TOOLS/TOOLSNODRAW"},
        label="cp1_plateau_east",
    )
    m.add_box(
        (416, -1728, -192),
        (512, -1344, 160),
        material="BRICK/COBBLEWALL001_SNOW",
        face_materials={"top": "NATURE/SNOW_FULL001"},
        label="cp1_plateau_se_shoulder",
    )
    # West edge beside Ramp 1B (X=-256..96, Y=-1728..-1472) steps smoothly down via snow flank into expanded Snow-Gully!
    m.add_box((-256, -1856, -256), (416, -1344, 64), material="NATURE/CLIFFFACE002A", face_materials={"top": "NATURE/SNOWFLOOR001A"}, label="ramp1b_subbase")
    m.add_ramp(
        (96, -1728, 64),
        (416, -1344, 160),
        ascend_toward="+y",
        material="CONCRETE/CONCRETEFLOOR003",
        label="ramp1b_gully_descent",
    )
    m.add_ramp(
        (0, -1728, 64),
        (96, -1472, 160),
        ascend_toward="+y",
        material="NATURE/SNOW_FULL001",
        label="ramp1b_west_snow_flank",
    )

    # Expanded South Snow-Gully Basin (Z=64, X=-256..1376, Y=-2560..-1728) + Recessed East Snow-Trench (Z=64, X=1376..1536, Y=-2560..-384)!
    # Subfloors capped at Z=48 underneath sewn disp_play_z2_gully & disp_play_z2_trench (0% buried, 100% sealed!)
    m.add_box(
        (-256, -2560, -256),
        (1376, -1856, 48),
        material="BRICK/COBBLEWALL001_SNOW",
        face_materials={"top": "TOOLS/TOOLSNODRAW"},
        label="z2_snow_gully_subfloor_disp",
    )
    m.add_box(
        (816, -1856, -256),
        (1376, -1728, 64),
        material="BRICK/COBBLEWALL001_SNOW",
        face_materials={"top": "NATURE/SNOWFLOOR001A"},
        label="z2_snow_gully_north_strip",
    )
    m.add_box(
        (1376, -2560, -256),
        (1536, -384, 48),
        material="BRICK/COBBLEWALL001_SNOW",
        face_materials={"top": "TOOLS/TOOLSNODRAW"},
        label="z2_snow_trench_subfloor_disp",
    )
    # Ramp 1C: Main Cart Climb from South Snow-Gully (Z=64) up into Relay Courtyard (Z=160)!
    # Runs X=992..1312, Y=-1792..-1408 (384 run x 96 rise = exact 1:4.0 = 14.0 deg!)
    m.add_box((992, -1728, -256), (1376, -1408, 64), material="NATURE/CLIFFFACE002A", label="ramp1c_subbase")
    m.add_ramp(
        (992, -1792, 64),
        (1312, -1408, 160),
        ascend_toward="+y",
        material="CONCRETE/CONCRETEFLOOR003",
        label="ramp1c_courtyard_climb",
    )
    m.add_box((1312, -1792, 64), (1376, -1408, 176), material="BRICK/COBBLEWALL001_SNOW", label="ramp1c_curb_east")
    # Weather Station solid plateau foundation (X=512..992, Y=-1728..-1408, Z=160)
    # PLUS extended continuous Z=160 South Porch (X=416..816, Y=-1856..-1728) serving BOTH the 128-HU South Door & West Ramp!
    m.add_box(
        (512, -1728, -192),
        (992, -1408, 160),
        material="BRICK/COBBLEWALL001_SNOW",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR007"},
        label="z2_weather_foundation_slab",
    )
    m.add_box(
        (416, -1856, -256),
        (816, -1728, 160),
        material="BRICK/COBBLEWALL001_SNOW",
        face_materials={"top": "WOOD/WOOD_FLOOR002"},
        label="z2_weather_west_lower_landing",
    )
    m.add_prop("models/props_trainyard/handrail128.mdl", (512, -1848, 160), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (704, -1848, 160), angles=(0, 90, 0), solid=0)
    # Main Relay Courtyard Floor (Z=160) + LOOP 8 SHELTERED SUB-GLACIER ICE-PIPE UNDERCROFT (Z=16, 144 HU BELOW TRACK!)
    # Answers the dramatic Zone 2 Glacier-Basin elevated vista with a sheltered sub-glacier flank pushing below-track area to ~9%!
    m.add_box(
        (512, -1408, -192),
        (992, 320, 160),
        material="BRICK/COBBLEWALL001_SNOW",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR007"},
        label="cp2_relay_courtyard_west",
    )
    m.add_box(
        (992, -384, -192),
        (1376, 320, 160),
        material="BRICK/COBBLEWALL001_SNOW",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR007"},
        label="cp2_relay_courtyard_ne",
    )
    # Sub-Glacier Ice-Pipe Undercroft Floor (Z=16, X=992..1376, Y=-1408..-384 -> +393,000 HU^2 sheltered below-track counter-route!)
    m.add_box(
        (992, -1408, -192),
        (1376, -384, 16),
        material="NATURE/CLIFFFACE002A",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR003"},
        label="z2_subglacier_undercroft_floor",
    )
    # Undercroft structural ceiling deck (Z=144..160 west of ramps; thin Z=152..160 over ramp portals for >= 96 HU headroom!)
    # Non-overlapping around cp2_relay_pavilion (1024..1344, -896..-384) & cp2_relay_comms_wing (1152..1344, -1024..-896)!
    m.add_box(
        (992, -1408, 144),
        (1152, -896, 160),
        material="METAL/IBEAM001B",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR007", "bottom": "METAL/IMETAL001"},
        label="z2_undercroft_deck_sw",
    )
    m.add_box(
        (1152, -1408, 144),
        (1248, -1024, 160),
        material="METAL/IBEAM001B",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR007", "bottom": "METAL/IMETAL001"},
        label="z2_undercroft_deck_sw_south",
    )
    m.add_box(
        (992, -896, 144),
        (1024, -384, 160),
        material="METAL/IBEAM001B",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR007", "bottom": "METAL/IMETAL001"},
        label="z2_undercroft_deck_nw",
    )
    m.add_box(
        (1248, -1408, 152),
        (1344, -1024, 160),
        material="METAL/IBEAM001B",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR007", "bottom": "METAL/IMETAL001"},
        label="z2_undercroft_deck_se_portal",
    )
    m.add_box(
        (1344, -1408, 152),
        (1376, -1344, 160),
        material="METAL/IBEAM001B",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR007", "bottom": "METAL/IMETAL001"},
        label="z2_undercroft_deck_e_s",
    )
    m.add_box(
        (1344, -1184, 152),
        (1376, -640, 160),
        material="METAL/IBEAM001B",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR007", "bottom": "METAL/IMETAL001"},
        label="z2_undercroft_deck_e_mid",
    )
    m.add_box(
        (1344, -480, 152),
        (1376, -384, 160),
        material="METAL/IBEAM001B",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR007", "bottom": "METAL/IMETAL001"},
        label="z2_undercroft_deck_e_n",
    )
    # East wall segments sealing between the two wide 160-HU Undercroft <-> East Snow-Trench entry ramps
    m.add_box((1344, -1408, 16), (1376, -1344, 152), material="NATURE/SNOWWALL002A", label="z2_undercroft_ewall_s")
    m.add_box((1344, -1184, 16), (1376, -640, 152), material="NATURE/SNOWWALL002A", label="z2_undercroft_ewall_mid")
    m.add_box((1344, -480, 16), (1376, -384, 152), material="NATURE/SNOWWALL002A", label="z2_undercroft_ewall_n")
    # Two 20.6-deg ramps (128 HU run x 48 HU rise, >= 96 HU headroom everywhere!) linking East Snow-Trench (Z=64) <-> Undercroft (Z=16)
    m.add_ramp(
        (1248, -1344, 16),
        (1376, -1184, 64),
        ascend_toward="+x",
        material="METAL/METALSTAIR001A",
        label="z2_undercroft_ramp_s",
    )
    m.add_ramp(
        (1248, -640, 16),
        (1376, -480, 64),
        ascend_toward="+x",
        material="METAL/METALSTAIR001A",
        label="z2_undercroft_ramp_n",
    )
    # Two leak-free func_areaportals sealing the Sub-Glacier Ice-Pipe Undercroft into its own compiled area!
    _add_areaportal(m, (1352, -1344, 16), (1368, -1184, 160), label="ap_z2_undercroft_s")
    _add_areaportal(m, (1352, -640, 16), (1368, -480, 160), label="ap_z2_undercroft_n")
    # Undercroft structural piers, glacial cyan lighting, pipes & flanking pickups!
    m.add_box((1088, -1120, 16), (1136, -1072, 144), material="CONCRETE/CONCRETEWALL008", label="z2_undercroft_pier_s")
    m.add_box((1088, -736, 16), (1136, -688, 144), material="CONCRETE/CONCRETEWALL008", label="z2_undercroft_pier_n")
    m.add_light((1168, -1248, 128), color="165 224 255 520")
    m.add_light((1168, -912, 128), color="210 232 252 540")
    m.add_light((1168, -560, 128), color="165 224 255 520")
    m.add_prop("models/props_mining/industrial_pipe01_256_01.mdl", (1008, -960, 124), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_mining/industrial_pipe01_256_01.mdl", (1008, -640, 124), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_2fort/miningcrate001.mdl", (1056, -960, 16), angles=(0, 18, 0), solid=6)
    m.add_pickup("health_medium", (1184, -960, 16))
    m.add_pickup("ammo_medium", (1184, -832, 16))
    # Sheltered pitched timber snow-shed canopies over East Snow-Trench (real Sniper shelter along lower counter-route!)
    for ty0, ty1, tlbl in ((-1408, -1088, "z2_trench_canopy_s"), (-960, -480, "z2_trench_canopy_n")):
        m.add_ramp(
            (1360, ty0, 240),
            (1536, ty1, 296),
            ascend_toward="+x",
            material="PL_BARNBLITZ/WOODWALL_DARKBROWN001",
            slope_material="PL_BARNBLITZ/METALROOF_PANELS001",
            label=tlbl,
        )
        m.add_box((1360, ty0, 296), (1536, ty1, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label=f"clip_{tlbl}")
    # East Snow-Trench North Exit Ramp (Z=64 -> 160, 384 HU run = 14.0 deg!) + North Landing (Y=0..320, Z=160)
    m.add_box((1376, -384, -256), (1536, 0, 64), material="NATURE/CLIFFFACE002A", label="z2_trench_ramp_subbase")
    m.add_ramp(
        (1376, -384, 64),
        (1536, 0, 160),
        ascend_toward="+y",
        material="WOOD/WOOD_FLOOR002",
        label="z2_trench_ramp_north",
    )
    m.add_box(
        (1376, 0, -192),
        (1536, 320, 160),
        material="BRICK/COBBLEWALL001_SNOW",
        face_materials={"top": "NATURE/SNOW_FULL001"},
        label="z2_east_north_of_trench",
    )
    # Parapet wall separating East Snow-Trench from Relay Courtyard
    m.add_box((1344, -1408, 160), (1376, -384, 240), material="BRICK/COBBLEWALL001_SNOW", label="z2_trench_parapet")
    # BLU Forward Spawn 1 Solid Foundation (Z=-192..128 under spawn floor) & Outdoor Vestibule (X=432..512, Z=-192..160)
    m.add_box(
        (16, -704, -192),
        (432, -320, 128),
        material="CONCRETE/CONCRETEWALL009",
        face_materials={"top": "TOOLS/TOOLSNODRAW"},
        label="blu_fwd1_foundation",
    )
    m.add_box(
        (432, -704, -192),
        (512, -320, 160),
        material="CONCRETE/CONCRETEWALL009",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR003"},
        label="blu_fwd1_vestibule",
    )

    # --- CP 1 LANDMARKS: OUTPOST RIDGE GATEHOUSE & WATCH-LODGE (FIXED <= 1:2 RAMPS + CLEAR LANDINGS!) ---
    m.add_wall_with_opening(
        (-256, -1472, 160),
        (-128, -896, 480),
        axis="y",
        opening_center=-1152,
        opening_width=240,
        opening_height=256,
        material="PL_BARNBLITZ/WOODWALL_BROWNSLATS001",
        label="cp1_ridge_gatehouse",
    )
    add_func_detail(
        m,
        [
            Brush.box((-272, -1328, 415), (-112, -976, 439), material="WOOD/WOOD_BEAM03"),
            Brush.box((-272, -1328, 161), (-248, -1304, 414), material="WOOD/WOOD_BEAM03"),
            Brush.box((-272, -1000, 161), (-248, -976, 414), material="WOOD/WOOD_BEAM03"),
        ],
    )
    _add_asymmetric_roof(
        m,
        -256,
        -1472,
        -128,
        -896,
        480,
        84,
        ridge_axis="y",
        ridge_bias=0.35,
        wall_mat="PL_BARNBLITZ/WOODWALL_BROWNSLATS001",
        roof_mat="PL_BARNBLITZ/METALROOF_PANELS001",
        overhang=18,
        label="cp1_gate_gable",
    )
    m.add_box((-288, -1488, 480), (-96, -880, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_cp1_gate")
    # LOOP 9 FIX #4: Project CP 1 sign cleanly WEST of both gable overhang (-274) and header beam (-272), below Z=480 fascia!
    add_func_detail(
        m,
        [Brush.box((-278, -1160, 440), (-256, -1144, 448), material="WOOD/WOOD_BEAM03")],
    )
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (-282, -1152, 444), angles=(0, 180, 0), solid=0, skin=0)
    m.add_prop("models/props_forest/icicle_lrg_straight.mdl", (-258, -1152, 416), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_forest/icicle_lrg_corner.mdl", (-258, -1320, 416), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_2fort/weathervane001.mdl", (-216, -1152, 578), angles=(0, 35, 0), solid=0)
    m.add_prop("models/props_forest/chimney02.mdl", (-212, -1392, 560), angles=(0, 0, 0), solid=0)

    # Contestable Outpost Watch-Lodge (X=-160..64, Y=-896..-768, Z=160..304 -> roof deck Z=320!)
    # BOTH west & east ramps are 352 HU run x 160 HU rise = 24.4 deg (<= 1:2!) with >= 160 HU clear landings!
    _add_walkable_building(
        m,
        -160,
        -896,
        64,
        -768,
        160,
        304,
        wall_mat="PL_BARNBLITZ/WOODWALL_GRAYWORN001",
        roof_mat="WOOD/WOOD_FLOOR002",
        door_sides=("west", "south", "east", "north"),
        door_width=96,
        door_height=120,
        roof_deck=True,
        label="cp1_watch_lodge",
    )
    m.add_ramp(
        (-512, -896, 160),
        (-160, -768, 320),
        ascend_toward="+x",
        material="WOOD/WOOD_FLOOR002",
        label="cp1_lodge_ramp_west",
    )
    m.add_ramp(
        (64, -896, 160),
        (416, -768, 320),
        ascend_toward="-x",
        material="WOOD/WOOD_FLOOR002",
        label="cp1_lodge_ramp_east",
    )
    m.add_prop("models/props_trainyard/handrail128.mdl", (-48, -888, 320), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_coalmines/window3b.mdl", (-104, -898, 232), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_coalmines/window3b.mdl", (8, -898, 232), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (256, -900, 260), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_lights/walllight001a.mdl", (-48, -898, 256), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_farm/wooden_barrel.mdl", (-384, -1408, 190), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_badlands/barrel01.mdl", (-48, -1376, 160), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_hydro/barrel_crate_half.mdl", (432, -1120, 160), angles=(0, 18, 0), solid=6)
    m.add_pickup("ammo_medium", (-576, -848, 160))
    m.add_pickup("health_medium", (-48, -832, 160))
    m.add_pickup("ammo_small", (24, -832, 160))
    m.add_pickup("health_small", (-48, -832, 320))

    # LOOP 6 FIX #2: INHABITED TIMBER-AND-STEEL RELAY OBSERVATION BOOTH (replaces blank wood wall 650 HU before CP 2!)
    # Walkable interior (X=496..640, Y=-1216..-912, Z=160..320) with 3 generous doorways (North 96, East/West 112 HU)
    # AND real carved framed glass observation windows on BOTH East (facing CP 2 cart approach!) & West walls!
    # Roof at Z=320 + pitched gable to 368 keeps CP 2 'B' sign (Z=448) >= 85% unobstructed!
    rb_x0, rb_y0, rb_x1, rb_y1, rb_z0, rb_z1 = 496.0, -1216.0, 640.0, -912.0, 160.0, 320.0
    m.add_box((rb_x0 + 16, rb_y0 + 16, rb_z0), (rb_x1 - 16, rb_y1 - 16, rb_z0 + 2), material="WOOD/WOOD_FLOOR002", label="z2_relay_booth_floor")
    m.add_box(
        (rb_x0 - 12, rb_y0 - 12, rb_z1),
        (rb_x1 + 12, rb_y1 + 12, rb_z1 + 16),
        material="METAL/IBEAM001B",
        face_materials={"top": "PL_BARNBLITZ/METALROOF_PANELS001"},
        label="z2_relay_booth_roof",
    )
    _add_gable_roof(
        m, rb_x0, rb_y0, rb_x1, rb_y1, rb_z1 + 16, 44,
        ridge_axis="y", wall_mat="PL_BARNBLITZ/WOODWALL_BROWNSLATS001", roof_mat="PL_BARNBLITZ/METALROOF_PANELS001",
        overhang=12, label="z2_relay_booth_gable",
    )
    m.add_box((rb_x0 - 16, rb_y0 - 16, rb_z1 + 16), (rb_x1 + 16, rb_y1 + 16, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_relay_booth")
    # South solid wall + North wall with 96-HU doorway (X=520..616)
    m.add_box((rb_x0, rb_y0, rb_z0), (rb_x1, rb_y0 + 16, rb_z1), material="PL_BARNBLITZ/WOODWALL_BROWNSLATS001", label="z2_relay_booth_south")
    m.add_wall_with_opening(
        (rb_x0, rb_y1 - 16, rb_z0), (rb_x1, rb_y1, rb_z1),
        axis="x", opening_center=568, opening_width=96, opening_height=128,
        material="PL_BARNBLITZ/WOODWALL_BROWNSLATS001", label="z2_relay_booth_north",
    )
    # East & West walls: North half (Y=-1048..-928) has 112-HU walkable flank doorway; South half (Y=-1200..-1048) has real carved glass window!
    booth_detail: list[Brush] = []
    for wx0, wx1, wside in ((rb_x0, rb_x0 + 16, "west"), (rb_x1 - 16, rb_x1, "east")):
        # Corner pier + window sill (Z=160..212) + window lintel (Z=292..320) + center mullion pier (Y=-1072..-1048)
        m.add_box((wx0, rb_y0 + 16, rb_z0), (wx1, -1184, rb_z1), material="PL_BARNBLITZ/WOODWALL_BROWNSLATS001", label=f"z2_relay_booth_{wside}_spier")
        m.add_box((wx0, -1184, rb_z0), (wx1, -1072, 212), material="PL_BARNBLITZ/WOODWALL_DARKBROWN001", label=f"z2_relay_booth_{wside}_sill")
        m.add_box((wx0, -1184, 292), (wx1, -1072, rb_z1), material="PL_BARNBLITZ/WOODWALL_BROWNSLATS001", label=f"z2_relay_booth_{wside}_wtop")
        m.add_box((wx0, -1072, rb_z0), (wx1, -1048, rb_z1), material="PL_BARNBLITZ/WOODWALL_BROWNSLATS001", label=f"z2_relay_booth_{wside}_mpier")
        m.add_box((wx0, -1048, 288), (wx1, -928, rb_z1), material="PL_BARNBLITZ/WOODWALL_BROWNSLATS001", label=f"z2_relay_booth_{wside}_dtop")
        # Real transparent framed glass pane + steel window mullions!
        wmid = (wx0 + wx1) * 0.5
        booth_detail.append(Brush.box((wmid - 2, -1184, 212), (wmid + 2, -1072, 292), material="GLASS/GLASSWINDOW002A"))
        booth_detail.append(Brush.box((wx0 - 2, -1132, 212), (wx1 + 2, -1124, 292), material="METAL/IBEAM001B"))
        booth_detail.append(Brush.box((wx0 - 2, -1184, 208), (wx1 + 2, -1072, 216), material="METAL/IBEAM001B"))
        booth_detail.append(Brush.box((wx0 - 2, -1184, 288), (wx1 + 2, -1072, 296), material="METAL/IBEAM001B"))
    for px in (rb_x0 - 4, rb_x1 - 12):
        for py in (rb_y0 - 4, rb_y1 - 12):
            booth_detail.append(Brush.box((px, py, rb_z0), (px + 16, py + 16, rb_z1 + 16), material="METAL/IBEAM001B"))
    add_func_detail(m, booth_detail)
    m.add_light((568, -1088, 296), color="255 224 185 360")
    m.add_prop("models/props_lights/light_fluorescent_basement.mdl", (568, -1088, 319), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_rooftop/roof_dish001.mdl", (568, -1088, 380), angles=(0, 135, 0), solid=0)
    m.add_prop("models/props_spytech/control_room_console04.mdl", (568, -1172, 160), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_spytech/terminal_chair.mdl", (568, -1112, 160), angles=(0, 260, 0), solid=0)
    m.add_pickup("ammo_small", (568, -992, 160))

    # ==================================================================
    # ZONE 2: SNOW-GULLY BRIDGE, WIDE-DOOR WEATHER STATION & CP 2
    # ==================================================================
    # Timber Ridge Overpass spanning Ramp 1B descent at Y=-1440..-1344
    m.add_box((0, -1440, 160), (112, -1344, 512), material="PL_BARNBLITZ/WOODWALL_DARKBROWN001", label="z2_timber_overpass_west_pier")
    m.add_box((112, -1440, 448), (544, -1344, 512), material="PL_BARNBLITZ/WOODWALL_DARKBROWN001", label="z2_timber_overpass_span")
    add_func_detail(
        m,
        [
            Brush.box((96, -1448, 432), (544, -1336, 448), material="WOOD/WOOD_BEAM03"),
            Brush.box((520, -1440, 368), (544, -1344, 448), material="WOOD/WOOD_BEAM03"),
        ],
    )
    _add_gable_roof(
        m,
        0,
        -1440,
        544,
        -1344,
        512,
        56,
        ridge_axis="x",
        wall_mat="PL_BARNBLITZ/WOODWALL_DARKBROWN001",
        roof_mat="PL_BARNBLITZ/METALROOF_PANELS001",
        overhang=16,
        label="z2_overpass_gable",
    )
    m.add_box((-16, -1456, 512), (560, -1328, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_z2_overpass")
    m.add_prop("models/props_forest/icicle_med_straight.mdl", (256, -1442, 432), angles=(0, 270, 0), solid=0)

    # LOOP 8 PRESCRIPTION #4: OPEN GLACIER-BASIN TIMBER TRESTLE (replaces solid wall across South Snow-Gully!)
    # Wide 640-HU open panorama under high overhead timber truss (Z=336..416) -> opens dramatic 2,400-HU Glacier-Basin Vista!
    m.add_box((816, -2560, 64), (912, -2416, 368), material="PL_BARNBLITZ/WOODWALL_BROWNSLATS001", label="z2_gully_trestle_pier_s")
    m.add_box((816, -1824, 64), (912, -1728, 368), material="PL_BARNBLITZ/WOODWALL_BROWNSLATS001", label="z2_gully_trestle_pier_n")
    m.add_box((816, -2416, 336), (912, -1824, 368), material="WOOD/WOOD_BEAM03", label="z2_gully_trestle_span")
    _add_asymmetric_roof(
        m,
        816,
        -2560,
        912,
        -1728,
        368,
        56,
        ridge_axis="y",
        ridge_bias=0.36,
        wall_mat="PL_BARNBLITZ/WOODWALL_BROWNSLATS001",
        roof_mat="PL_BARNBLITZ/METALROOF_PANELS001",
        overhang=16,
        label="z2_gully_bridge_gable",
    )
    m.add_box((800, -2576, 368), (928, -1712, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_z2_gully_bridge")
    m.add_prop("models/props_mining/truss001b_256.mdl", (864, -2056, 336), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_mining/truss001b_256.mdl", (864, -2288, 336), angles=(0, 0, 0), solid=0)

    # LOOP 6 FIX #1: TWO-LEVEL WEATHER STATION HOUSE (X=544..864, Y=-1728..-1344, Z=160..288)
    # Generous UNOBSTRUCTED 128x120 HU East & South doorways (removed pinching generator annex & shifted gully bridge!):
    # - East Door (X=848..864, Y=-1600..-1472): 128 HU wide onto 128 HU East Promenade (X=864..992) into CP 2 Courtyard!
    # - South Door (X=640..768, Y=-1728..-1712): 128 HU wide onto continuous Z=160 South Porch (X=416..816) -> West Ramp!
    # - West & North walls stay solid behind the exterior ramps, giving a 100% watertight 2-portal areaportal seal!
    _add_walkable_building(
        m,
        544,
        -1728,
        864,
        -1344,
        160,
        288,
        wall_mat="PL_BARNBLITZ/WOODWALL_GRAYWORN001",
        roof_mat="WOOD/WOOD_FLOOR002",
        door_sides=("south", "east"),
        door_width=128,
        door_height=120,
        roof_deck=True,
        label="z2_weather_station_gnd",
    )
    # 2 leak-free func_areaportals sealing the 2 wide 128-HU doorways of the Weather Station House!
    _add_areaportal(m, (852, -1600, 160), (860, -1472, 280), label="ap_weather_e")
    _add_areaportal(m, (640, -1724, 160), (768, -1716, 280), label="ap_weather_s")
    m.add_prop("models/props_farm/roof_vent001.mdl", (704, -1600, 544), angles=(0, 0, 0), solid=0)

    # Upper Weather Observation Loft (asymmetric saltbox alpine pitched roof breaking flat silhouettes!)
    _add_walkable_building(
        m,
        560,
        -1712,
        848,
        -1472,
        304,
        448,
        wall_mat="PL_BARNBLITZ/WOODWALL_BROWNSLATS001",
        roof_mat="PL_BARNBLITZ/METALROOF_PANELS001",
        door_sides=("north",),
        door_width=128,
        door_height=120,
        gable_height=0,
        label="z2_weather_station_loft",
    )
    _add_asymmetric_roof(
        m,
        560,
        -1712,
        848,
        -1472,
        464,
        84,
        ridge_axis="x",
        ridge_bias=0.32,
        wall_mat="PL_BARNBLITZ/WOODWALL_BROWNSLATS001",
        roof_mat="PL_BARNBLITZ/METALROOF_PANELS001",
        overhang=20,
        label="z2_weather_loft_saltbox",
    )
    m.add_box((528, -1744, 464), (880, -1440, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_weather_loft")
    # West ramp runs +Y along west wall (X=416..544, Y=-1664..-1344, Z=160..304 -> 24.2 deg!)
    m.add_ramp(
        (416, -1664, 160),
        (544, -1344, 304),
        ascend_toward="+y",
        material="WOOD/WOOD_FLOOR002",
        label="z2_weather_ramp_west",
    )
    m.add_box(
        (416, -1344, 288),
        (544, -1216, 304),
        material="METAL/IBEAM001B",
        face_materials={"top": "WOOD/WOOD_FLOOR002"},
        label="z2_weather_west_landing",
    )
    # North ramp runs -X along north face (X=544..864, Y=-1344..-1216, Z=160..304 -> 320 run = 24.2 deg <= 26.6 deg!)
    m.add_ramp(
        (544, -1344, 160),
        (864, -1216, 304),
        ascend_toward="-x",
        material="WOOD/WOOD_FLOOR002",
        label="z2_weather_ramp_north",
    )
    # Timber snow-shed windbreak parapet on west edge of upper landing
    m.add_box(
        (416, -1344, 304),
        (432, -1216, 392),
        material="PL_BARNBLITZ/WOODWALL_BROWNSLATS001",
        label="z2_weather_west_windbreak",
    )
    # Weather Station Props & Storytelling (cleanly aligned to X=544..864 & 128-HU doorways!)
    m.add_prop("models/props_trainyard/handrail128.mdl", (608, -1352, 304), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_rooftop/roof_dish001.mdl", (704, -1636, 546), angles=(0, 45, 0), solid=0)
    m.add_prop("models/props_rooftop/antenna01a.mdl", (816, -1648, 544), angles=(0, 20, 0), solid=0)
    m.add_prop("models/props_2fort/chimney001.mdl", (608, -1648, 464), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_spytech/control_room_console02.mdl", (704, -1632, 304), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_spytech/work_table001.mdl", (792, -1584, 304), angles=(0, 180, 0), solid=6)
    m.add_prop("models/props_spytech/terminal_chair.mdl", (704, -1568, 304), angles=(0, 250, 0), solid=0)
    m.add_prop("models/props_spytech/tv001.mdl", (792, -1584, 342), angles=(0, 200, 0), solid=0)
    m.add_prop("models/props_spytech/corkboard01.mdl", (578, -1584, 368), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_coalmines/window1.mdl", (866, -1664, 232), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_barnblitz/window009_ext.mdl", (592, -1730, 232), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_farm/awning002.mdl", (704, -1734, 288), angles=(0, 270, 0), solid=0)

    # RADAR RELAY PAVILION & SIGNATURE SATELLITE DISH on East side of CP 2 (X=1024..1344, Y=-896..-384)
    _add_walkable_building(
        m,
        1024,
        -896,
        1344,
        -384,
        160,
        304,
        wall_mat="CONCRETE/CONCRETEWALL008",
        roof_mat="METAL/FLOORPLATE01",
        floor_mat="CONCRETE/CONCRETEFLOOR003",
        door_sides=("west", "north", "south"),
        door_width=128,
        door_height=128,
        roof_deck=True,
        floor_mode="slab",
        label="cp2_relay_pavilion",
    )
    # FIXED Pavilion North Ramp: 352 HU run x 160 HU rise = 24.4 deg (Y=-384..-32, clear 256+ HU landing north!)
    m.add_ramp(
        (1024, -384, 160),
        (1152, -32, 320),
        ascend_toward="-y",
        material="METAL/METALSTAIR001A",
        label="cp2_pavilion_ramp_north",
    )
    m.add_prop("models/props_trainyard/handrail128.mdl", (1032, -640, 320), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (1032, -480, 320), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_spytech/computer_wall.mdl", (1320, -640, 160), angles=(0, 180, 0), solid=6)
    m.add_prop("models/props_spytech/computer_wall02.mdl", (1320, -560, 160), angles=(0, 180, 0), solid=6)
    m.add_prop("models/props_spytech/computer_wall_cabinet.mdl", (1320, -480, 160), angles=(0, 180, 0), solid=6)
    m.add_prop("models/props_spytech/control_room_console04.mdl", (1232, -768, 160), angles=(0, 180, 0), solid=6)
    m.add_prop("models/props_spytech/reel_rack02.mdl", (1184, -870, 160), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_spytech/computer_printer.mdl", (1072, -768, 160), angles=(0, 45, 0), solid=0)
    m.add_prop("models/props_well/computer_cart01.mdl", (1088, -512, 160), angles=(0, 120, 0), solid=6)
    m.add_prop("models/props_spytech/fire_bell02.mdl", (1022, -768, 256), angles=(0, 180, 0), solid=0)

    # LOOP 8 PRESCRIPTION #4: Trim Relay Comms Wing east to X=1152..1344 so the Glacier-Basin Vista opens dramatically
    # from Relay Courtyard & Radar Pavilion all the way across Ramp 1C & South Snow-Gully (2,400+ HU vista!)
    _add_walkable_building(
        m,
        1152,
        -1024,
        1344,
        -896,
        160,
        304,
        wall_mat="PL_BARNBLITZ/WOODWALL_GRAYSLATS001",
        roof_mat="METAL/FLOORPLATE01",
        floor_mat="WOOD/WOOD_FLOOR002",
        door_sides=("west", "north", "south"),
        door_width=96,
        door_height=120,
        roof_deck=True,
        floor_mode="slab",
        label="cp2_relay_comms_wing",
    )
    m.add_prop("models/props_trainyard/handrail128.mdl", (1160, -960, 320), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_coalmines/window2b.mdl", (1346, -960, 236), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_spytech/control_room_console02.mdl", (1280, -960, 160), angles=(0, 180, 0), solid=6)
    m.add_prop("models/props_farm/awning002.mdl", (1346, -960, 288), angles=(0, 0, 0), solid=0)

    # Octagonal Concrete Radar Pedestal & Towering Satellite Dish crowning CP 2 (X=1184..1344, Y=-224..96!)
    m.vmf.add_world_brush(
        make_prism_brush(
            _make_oct_poly(1264, -64, 112),
            160,
            384,
            side_mat="CONCRETE/CONCRETEWALL008",
            top_mat="METAL/FLOORPLATE01",
            label="cp2_radar_pedestal_oct",
        )
    )
    m.vmf.add_world_brush(
        make_prism_brush(
            _make_oct_poly(1264, -64, 118),
            384,
            SKY_Z,
            side_mat="TOOLS/TOOLSPLAYERCLIP",
            top_mat="TOOLS/TOOLSPLAYERCLIP",
            bottom_mat="TOOLS/TOOLSPLAYERCLIP",
            label="clip_cp2_radar_pedestal",
        )
    )
    m.add_prop("models/props_spytech/satellite_dish001.mdl", (1264, -64, 384), angles=(0, 210, 0), solid=0)
    m.add_prop("models/props_spytech/radar_top002.mdl", (1184, -768, 320), angles=(0, 225, 0), solid=2)

    # FIX #7: OPEN ALPINE RADAR COURTYARD AT CP 2 (NO gate-over-rail cliché!)
    # Tall timber-and-steel Relay Sign Tower mounted cleanly beside CP 2 (X=992..1024, Y=-656..-624)
    # holding sign 'B' boldly at Z=448 (above Relay Wing roof -> >=80% unobstructed across final 1,500 HU approach!)
    add_func_detail(
        m,
        [
            Brush.box((996, -652, 160), (1024, -628, 512), material="METAL/IBEAM001B"),
            Brush.box((868, -648, 468), (1024, -632, 492), material="METAL/IBEAM001B"),
            Brush.box((936, -644, 428), (1000, -636, 468), material="METAL/IBEAM002"),
        ],
    )
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (896, -650, 480), angles=(0, 270, 0), solid=0, skin=1)
    m.add_prop("models/props_spytech/security_camera.mdl", (1020, -656, 336), angles=(0, 225, 0), solid=0)
    m.add_prop("models/props_spytech/siren001.mdl", (1020, -656, 388), angles=(0, 270, 0), solid=0)

    # BLU FORWARD SPAWN 1 ("Relay Forward Base", >= 74 HU grid spacing) — UNLOCKS ON CP 2 CAPTURE!
    blu_fwd1_room = _add_grid_spawn_room(
        m,
        "blu",
        mins=(48, -672, 160),
        maxs=(400, -352, 384),
        exit_face="+x",
        exit_width=192,
        exit_height=160,
        wall_material="PL_BARNBLITZ/METALSIDING_BLUE001C",
        floor_material="CONCRETE/CONCRETEFLOOR003",
        ceiling_material="METAL/IBEAM001B",
        start_disabled=True,
        name_prefix="blu_spawn_relay",
    )
    m.add_box((16, -704, 416), (432, -320, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_blu_fwd1_roof")
    m.add_prop("models/props_trainyard/awning001.mdl", (434, -512, 344), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_spytech/bench001b.mdl", (224, -652, 160), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_doomsday/corkboard_doomsday.mdl", (56, -512, 248), angles=(0, 0, 0), solid=0)
    _add_nobuild(m, (432, -672, 160), (544, -352, 384), "nobuild_blu_fwd1")

    # RED INITIAL SPAWN ("Relay North Garrison", >= 80 HU grid spacing!) — DISABLES ON CP 2 CAPTURE!
    m.add_box(
        (1152, 320, -192),
        (1536, 768, 128),
        material="CONCRETE/CONCRETEWALL009",
        face_materials={"top": "TOOLS/TOOLSNODRAW"},
        label="red_init_foundation",
    )
    red_init_room = _add_grid_spawn_room(
        m,
        "red",
        mins=(1184, 352, 160),
        maxs=(1504, 736, 384),
        exit_face="-y",
        exit_width=192,
        exit_height=160,
        wall_material="COALMINES/RED_WALL3_MIDDLE",
        floor_material="TILE/FLOOR_TILE_007A",
        ceiling_material="METAL/IBEAM001B",
        start_disabled=False,
        name_prefix="red_spawn_relay",
    )
    m.add_box(
        (1152, 320, 416),
        (1536, 768, 720),
        material="NATURE/SNOWWALL002A",
        face_materials={"top": "NATURE/SNOWWALL003A"},
        label="red_init_glacier_cap",
    )
    m.add_ramp(
        (1152, 320, 720),
        (1536, 768, 848),
        ascend_toward="+y",
        material="NATURE/SNOWWALL003A",
        slope_material="NATURE/SNOW_FULL001",
        label="red_init_glacier_snowbank",
    )
    m.add_box((1152, 320, 848), (1536, 768, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_red_init_cap")
    m.add_prop("models/props_trainyard/awning001.mdl", (1344, 318, 344), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_spytech/exit_sign01.mdl", (1344, 356, 336), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_spytech/time_card_rack.mdl", (1192, 544, 160), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_spytech/time_card_machine.mdl", (1192, 608, 208), angles=(0, 0, 0), solid=0)
    _add_nobuild(m, (1184, 224, 160), (1504, 320, 384), "nobuild_red_init")

    m.vmf.add_entity(
        Entity(
            classname="filter_activator_tfteam",
            properties={
                "targetname": "red_init_evict_filter",
                "origin": "1344 544 256",
                "TeamNum": "2",
                "Negated": "0",
            },
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="trigger_teleport",
            properties={
                "targetname": "red_init_evict_tp",
                "filtername": "red_init_evict_filter",
                "target": "mid_conduit_spawn_tp_dest",
                "spawnflags": "1",
                "StartDisabled": "1",
            },
            brushes=[Brush.box((1184, 352, 160), (1504, 736, 384), material="TOOLS/TOOLSTRIGGER")],
        )
    )

    # Zone 2 Cover, Props & Pickups (Snow-Gully, Trench, Weather Station, Relay Courtyard — all clear of diagonal bends!)
    for pmdl, porg, pang, psol in (
        ("models/props_c17/concrete_barrier001a.mdl", (992, -2272, 64), (0, 15, 0), 6),
        ("models/props_2fort/miningcrate001.mdl", (128, -2144, 64), (0, 20, 0), 6),
        ("models/props_urban/urban_crate001.mdl", (480, -2288, 68), (0, 5, 0), 2),
        ("models/props_badlands/barrel_flatbed01.mdl", (640, -2368, 64), (0, 90, 0), 6),
        ("models/props_vehicles/mining_cart_supplies001.mdl", (1184, -2320, 64), (0, 0, 0), 2),
        ("models/props_hydro/barrel_crate.mdl", (576, -320, 160), (0, 10, 0), 6),
        ("models/props_c17/concrete_barrier001a.mdl", (992, 96, 160), (0, 12, 0), 6),
        ("models/props_farm/concrete_pipe001.mdl", (1456, -1536, 64), (0, 90, 0), 6),
        ("models/props_farm/spool_rope.mdl", (1456, -640, 88), (0, 45, 0), 6),
        ("models/props_2fort/metalbucket001.mdl", (592, -1408, 160), (0, 0, 0), 0),
        ("models/props_2fort/mop_and_bucket.mdl", (824, -1408, 160), (0, 130, 0), 0),
        ("models/props_manor/cardboard_box_set_01.mdl", (592, -1664, 160), (0, 15, 0), 6),
        ("models/props_farm/paint_can001.mdl", (944, -1440, 160), (0, 40, 0), 0),
        ("models/props_farm/paint_can002.mdl", (976, -1408, 160), (0, 10, 0), 0),
        ("models/props_2fort/oildrum.mdl", (1280, -1888, 64), (0, 0, 0), 6),
        ("models/props_mining/sign001.mdl", (488, -1120, 160), (0, 0, 0), 0),
        ("models/props_gameplay/sign_gameplay01_witharrow_l_sm.mdl", (1342, -1088, 224), (0, 180, 0), 0),
        ("models/props_2fort/ladder001.mdl", (1374, -896, 64), (0, 180, 0), 0),
        ("models/props_lights/flood_light_base001.mdl", (1024, -640, 320), (0, 270, 0), 0),
        ("models/props_lights/flood_light_left001.mdl", (1024, -648, 320), (0, 270, 0), 0),
        ("models/props_lights/flood_light_right001.mdl", (1320, -648, 320), (0, 270, 0), 0),
        ("models/props_mining/junctionbox02.mdl", (1022, -576, 160), (0, 180, 0), 0),
        ("models/props_mining/junctionbox03.mdl", (1022, -704, 160), (0, 180, 0), 0),
        ("models/props_2fort/locker001.mdl", (584, -1440, 160), (0, 0, 0), 6),
    ):
        m.add_prop(pmdl, porg, angles=pang, solid=psol)

    m.add_pickup("health_medium", (704, -1584, 160))
    m.add_pickup("ammo_medium", (704, -1440, 160))
    m.add_pickup("health_medium", (704, -1408, 304))
    m.add_pickup("health_full", (1456, -1248, 64))
    m.add_pickup("ammo_full", (1456, -960, 64))
    m.add_pickup("health_medium", (1184, -640, 160))
    m.add_pickup("ammo_medium", (1184, -480, 160))
    m.add_pickup("health_small", (352, -2144, 64))

    # ==================================================================
    # ZONE 3: STEPPED GLACIER PORTAL (Z=160->224) -> ICE-CAVERN SPYTECH TUNNEL (Z=352) -> CP 3
    # ==================================================================
    # Ramp 2A: Intermediate grade climb Z=160 -> Z=224 (256 HU run x 64 HU rise = 1:4.0!) along X=512..256!
    m.add_box((-256, -64, -192), (512, 320, 160), material="CONCRETE/CONCRETEWALL009", label="z3_approach_subbase")
    m.add_ramp(
        (256, -64, 160),
        (512, 320, 224),
        ascend_toward="-x",
        material="CONCRETE/CONCRETEFLOOR003",
        label="ramp2a_portal_climb",
    )
    # Z=224 Glacier Portal Staging Apron (X=-256..256, Y=-64..320)
    m.add_box(
        (-256, -64, 160),
        (256, 320, 224),
        material="CONCRETE/CONCRETEWALL009",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR003"},
        label="z3_portal_staging_floor",
    )
    # East Maintenance Flank approach pad (X=256..448, Y=256..320 rises cleanly via Ramp 2A — wait: Ramp 2A spans Y=-64..320!)
    # Let's make Ramp 2A span X=256..512, Y=-64..256, and place an elevated Z=224 flank deck at X=256..448, Y=256..384?
    # Even cleaner: let Ramp 2A span the FULL width Y=-64..320 so at X=256 EVERYTHING west is at Z=224,
    # and start the East Maintenance Flank at X=240..448, Y=384..896 ascending from Z=160?
    # Wait: if Ramp 2A is X=256..512, then X=240..448 at Y=320 is ON the slope of Ramp 2A!
    # SOLUTION: Put Ramp 2A at **X=448..704** (256 HU run x 64 HU rise = 1:4.0!), so the ENTIRE portal plaza X=-256..448, Y=-64..384 is flat Z=224!!
    # Let's replace those two brushes right above — actually let's write them cleanly without overwriting!
    m.vmf.world_brushes = [
        b for b in m.vmf.world_brushes if b.label not in ("z3_approach_subbase", "ramp2a_portal_climb", "z3_portal_staging_floor")
    ]
    # Trim cp2_relay_courtyard_main? No, Ramp 2A starts at X=640 -> X=384?Wait: CP 2 track turns -X at X=768, Y=128!
    # Track goes (768, 128, 160) -> (640, 128, 160) -> (384, 128, 224) -> (0, 128, 224)!
    # Check X=768 to X=640: 128 HU flat (wait, 90-deg R=100 arc uses 100 HU -> need >= 128 HU! Make X=576..320 -> 192 HU flat from X=768!)
    #Wait: X=320..576 for Ramp 2A means East Maint Flank (X=224..384) overlaps X=320..384!
    # Place East Maint Flank cleanly at **X=208..352**? No, make Ramp 2A at **X=384..640** (`128 HU` from `768`, wait `768 - 640 = 128 >= 120`!) and keep **X=-256..384** ALL FLAT `Z=224`!
    # Even better: turn -X at `X=832`? No, CP 2 is at `X=768`, `768 - 608 = 160 HU` flat! So **Ramp 2A = `X=352..608`** (`256 HU` run x `64 HU` rise = `1:4.0`, `160 HU` flat landing at `X=608..768`!), and **X=-256..352** is ALL FLAT `Z=224`!
    # Check East Maint Flank: `X=208..352` (`144 HU` wide? Make it `160 HU` wide: `X=192..352`, with divider `X=144..192` -> cart ramp `X=-144..144` (`288 HU` wide!), west rock `X=-256..-144`, and `X=352..448` joins `ridge_mid_tunnel` solid rock!).
    # DOUBLE CHECK THAT MATH:
    # - `X=608..768`: flat `Z=160` (`160 HU` >= 120 HU for R=100 arc at `(768, 128)`!)
    # - `X=352..608, Y=-64..320`: Ramp 2A climbing `-x` from `Z=160` to `Z=224` (exact 1:4.0 grade!)
    # - `X=-256..352, Y=-64..384`: FLAT `Z=224` Glacier Portal Staging Plaza! (ZERO overlap with Ramp 2A!)
    # - `X=-144..144, Y=384..896`: Ramp 2B Main Cart Climb (`512 HU` run x `128 HU` rise = exact `1:4.0`, `Z=224 -> 352`!)
    # - `X=144..192, Y=384..896`: Solid Spytech Bulkhead Divider
    # - `X=192..352, Y=384..896`: Parallel East Spytech Maintenance Flank (`160 HU` wide, `512 HU` run x `128 HU` rise = `14.0 deg`!)
    # - `X=352..448, Y=320..960`: Solid rock filling flush to `ridge_mid_tunnel` (`X=448`)!
    # THAT IS SURGICALLY CLEAN — ZERO OVERLAPS, ZERO GAPS!

    m.add_box((-256, -64, -192), (512, 320, 160), material="CONCRETE/CONCRETEWALL009", label="z3_approach_subbase")
    m.add_ramp(
        (352, -64, 160),
        (608, 320, 224),
        ascend_toward="-x",
        material="CONCRETE/CONCRETEFLOOR003",
        label="ramp2a_portal_climb",
    )
    m.add_box(
        (-256, -64, 160),
        (352, 384, 224),
        material="CONCRETE/CONCRETEWALL009",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR003"},
        label="z3_portal_staging_floor",
    )
    m.add_box((-256, 320, -256), (352, 960, 160), material="NATURE/CLIFFFACE002A", label="ramp2b_deep_subbase")
    m.add_box((-256, 384, 160), (352, 960, 224), material="NATURE/CLIFFFACE002A", label="ramp2b_foundation")
    # Fill X=352..448, Y=320..960 solidly to match ridge_mid_tunnel (Z=-256..720 + clip)
    _add_glacier_mass(m, 352, 320, 448, 960, z_low=-256, z_mid=384, z_top=720, sky_top=SKY_Z, label="ridge_mid_tunnel_west_ext")

    # Spytech Security Bulkhead Arch on the -X approach to Ramp 2A (X=608..672, Y=-64..320, Z=160)
    m.add_wall_with_opening(
        (608, -64, 160),
        (672, 320, 480),
        axis="y",
        opening_center=128,
        opening_width=288,
        opening_height=240,
        material="CONCRETE/COMPUTERWALL005C",
        label="z3_approach_bulkhead",
    )
    add_func_detail(m, [Brush.box((592, -32, 399), (688, 288, 423), material="METAL/IBEAM001B")])
    m.add_box((592, -80, 480), (688, 336, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_z3_approach")
    m.add_prop("models/props_spytech/siren001.mdl", (674, 240, 432), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/blast_door_frame.mdl", (640, -24, 160), angles=(0, 0, 0), solid=0)
    # FIXED Zone 3 Approach Pickups (placed cleanly on flat Z=224 staging apron, 100% clear of portals & snowdrifts!)
    m.add_pickup("health_small", (208, 192, 224))
    m.add_pickup("ammo_small", (240, 0, 224))

    # --- RAMP 2B: ICE-CAVERN SPYTECH CLIMB (Z=224 -> Z=352, 512 run x 128 rise = 1:4.0 grade!) ---
    m.add_ramp(
        (-144, 384, 224),
        (144, 896, 352),
        ascend_toward="+y",
        material="CONCRETE/CONCRETEFLOOR003",
        label="ramp2_main_cart",
    )
    m.add_box((-256, 384, 224), (-144, 960, 704), material="NATURE/SNOWWALL002A", label="ramp2_west_rock")
    m.add_box((144, 384, 224), (192, 896, 704), material="CONCRETE/COMPUTERWALL004", label="ramp2_flank_divider")
    m.add_ramp(
        (192, 384, 224),
        (352, 896, 352),
        ascend_toward="+y",
        material="METAL/METALSTAIR001A",
        label="ramp2_east_maint_flank",
    )
    # Flat Z=352 crest connecting Ramp 2B & East Maint Flank cleanly into the Glacier Conduit (Y=896..960)
    m.add_box((-144, 896, 224), (352, 960, 352), material="NATURE/CLIFFFACE002A", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="ramp2b_crest_join")

    # Glacial Tunnel Portals placed on flat Z=224 ground at Y=320..384 (sealed with leak-free func_areaportals!)
    m.add_wall_with_opening(
        (-256, 320, 224),
        (144, 384, 704),
        axis="x",
        opening_center=0,
        opening_width=272,
        opening_height=240,
        material="NATURE/SNOWWALL002A",
        label="ramp2_cart_portal",
    )
    _add_areaportal(m, (-136, 344, 224), (136, 360, 464), label="ap_conduit_cart_in")
    m.add_box((144, 320, 224), (192, 384, 704), material="CONCRETE/COMPUTERWALL004", label="ramp2_portal_divider")
    m.add_wall_with_opening(
        (192, 320, 224),
        (352, 384, 704),
        axis="x",
        opening_center=272,
        opening_width=128,
        opening_height=160,
        material="CONCRETE/COMPUTERWALL005C",
        label="ramp2_flank_portal",
    )
    _add_areaportal(m, (208, 344, 224), (336, 360, 384), label="ap_conduit_flank_in")
    m.add_box(
        (-256, 320, 704),
        (352, 960, 784),
        material="NATURE/SNOWWALL003A",
        face_materials={"top": "NATURE/SNOWWALL003A", "bottom": "METAL/IMETAL001"},
        label="ramp2_glacier_roof",
    )
    m.add_ramp(
        (-256, 320, 784),
        (352, 960, 896),
        ascend_toward="+y",
        material="NATURE/SNOWWALL003A",
        slope_material="NATURE/SNOW_FULL001",
        label="ramp2_glacier_snowbank",
    )
    m.add_box((-256, 320, 896), (352, 960, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_ramp2_roof")
    m.add_prop("models/props_forest/icicle_lrg_straight.mdl", (0, 318, 464), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_forest/icicle_sml_corner.mdl", (-128, 318, 464), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_spytech/doorframe002a.mdl", (272, 318, 224), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_spytech/exit_mounted.mdl", (272, 316, 400), angles=(0, 270, 0), solid=0)
    # FIX #3: Tunnel trusses raised cleanly to Z=648 (bottom beam at Z=556.2 > 548 standing rider crest -> ZERO rider hits!)
    m.add_prop("models/props_mining/tunnel_truss03b.mdl", (0, 576, 648), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_mining/tunnel_truss03b.mdl", (0, 768, 648), angles=(0, 90, 0), solid=0)

    # --- SUBTERRANEAN GLACIER CONDUIT FLOOR (Z=352), LOWER PIPE UNDERPASS (Z=208) & GLACIER CAP (Z=704..784) ---
    # Deep solid sub-floor beneath Conduit, Underpass, Expanded West Bay, South Server Alcove & East Server Wing (Z=-256..208)
    m.add_box((-896, 960, -256), (704, 1536, 208), material="NATURE/CLIFFFACE002A", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="tunnel_subfloor_west")
    m.add_box((704, 576, -256), (1152, 768, 352), material="NATURE/CLIFFFACE002A", face_materials={"top": "TILE/FLOOR_TILE_007A"}, label="tunnel_south_alcove_floor")
    m.add_box((704, 768, -256), (2560, 1536, 208), material="NATURE/CLIFFFACE002A", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="tunnel_subfloor_east")
    m.add_box((1664, 512, -256), (2240, 768, 352), material="NATURE/CLIFFFACE002A", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="tunnel_floor_south_leg")
    # Solid east seal separating Tunnel South Leg from Expanded Zone 4 NE Yard (keeps Conduit areaportals 100% watertight!)
    m.add_box((2240, 512, 256), (2272, 704, 784), material="NATURE/SNOWWALL002A", label="tunnel_south_leg_east_seal")
    # Solid Conduit floor flanking the Sub-Conduit Pipe Underpass (Y=1024..1152, X=-544..1792!)
    m.add_box((-256, 960, 208), (704, 1024, 352), material="CONCRETE/CONCRETEWALL009", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="tunnel_floor_w_south")
    m.add_box((704, 768, 208), (2240, 1024, 352), material="CONCRETE/CONCRETEWALL009", face_materials={"top": "TILE/FLOOR_TILE_007A"}, label="tunnel_floor_e_south")
    m.add_box((-256, 1152, 208), (704, 1536, 352), material="CONCRETE/CONCRETEWALL009", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="tunnel_floor_w_north")
    m.add_box((704, 1152, 208), (2240, 1536, 352), material="CONCRETE/CONCRETEWALL009", face_materials={"top": "TILE/FLOOR_TILE_007A"}, label="tunnel_floor_e_north")
    m.add_box((1984, 1024, 208), (2240, 1152, 352), material="CONCRETE/CONCRETEWALL009", face_materials={"top": "TILE/FLOOR_TILE_007A"}, label="tunnel_floor_e_end")
    # East Conduit Server Wing + LOOP 8 STEPPED RED INDUSTRIAL EXHAUST PENTHOUSE (breaks flat snow slab!)
    m.add_box((2240, 768, 208), (2560, 1472, 352), material="CONCRETE/CONCRETEWALL009", face_materials={"top": "TILE/FLOOR_TILE_007A"}, label="tunnel_east_server_wing_floor")
    m.add_box((2528, 768, 352), (2560, 1472, 704), material="COALMINES/RED_WALL3_MIDDLE", label="tunnel_east_wing_wall_e")
    m.add_box((2240, 768, 704), (2560, 1472, 784), material="NATURE/SNOWWALL003A", face_materials={"top": "METAL/METALROOF005A", "bottom": "METAL/IMETAL001"}, label="tunnel_east_wing_cap")
    # Stepped RED Geothermal Exhaust Penthouse crowning East Conduit Wing (non-playable skyline landmark!)
    m.add_box((2288, 832, 784), (2528, 1408, 880), material="COALMINES/RED_WALL3_MIDDLE", face_materials={"top": "METAL/METALROOF005A"}, label="skyline_east_exhaust_penthouse")
    _add_asymmetric_roof(
        m, 2288, 832, 2528, 1408, 880, 72,
        ridge_axis="y", ridge_bias=0.35, wall_mat="COALMINES/RED_WALL3_MIDDLE", roof_mat="PL_BARNBLITZ/METALROOF_PANELS001",
        overhang=16, label="skyline_east_exhaust_roof",
    )
    m.add_prop("models/props_2fort/chimney006.mdl", (2372, 960, 950), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/chimney006.mdl", (2372, 1280, 950), angles=(0, 0, 0), solid=0)
    m.add_box((2240, 768, 784), (2560, 1472, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_tunnel_east_wing")
    m.add_light((2400, 1120, 624), color="252 222 188 680")
    m.add_light((2400, 920, 624), color="245 224 196 580")
    m.add_prop("models/props_2fort/miningcrate001.mdl", (2368, 1280, 352), angles=(0, 20, 0), solid=6)
    m.add_prop("models/props_spytech/computer_wall.mdl", (2512, 1024, 352), angles=(0, 180, 0), solid=6)
    m.add_prop("models/props_spytech/computer_wall02.mdl", (2512, 1184, 352), angles=(0, 180, 0), solid=6)
    m.add_pickup("health_small", (2400, 960, 352))
    # South Server Alcove roof cap (X=704..1152, Y=576..768)
    m.add_box((704, 576, 704), (1152, 768, 784), material="NATURE/SNOWWALL003A", face_materials={"top": "NATURE/SNOW_FULL001", "bottom": "METAL/IMETAL001"}, label="tunnel_south_alcove_cap")
    m.add_box((704, 576, 784), (1152, 768, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_tunnel_south_alcove")
    m.add_light((928, 672, 624), color="245 230 202 620")
    # Thick steel slab (Z=336..352) carrying the CP 3 floor directly over the Z=208..336 Sub-Conduit Underpass!
    m.add_box(
        (-224, 1024, 336),
        (1664, 1152, 352),
        material="METAL/IBEAM001B",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR003", "bottom": "METAL/IMETAL001"},
        label="tunnel_underpass_deck",
    )
    # West & East 24.2-deg metal stairs connecting Z=352 Conduit floor cleanly down into Z=208 Lower Pipe Underpass!
    m.add_ramp((-544, 1024, 208), (-224, 1152, 352), ascend_toward="-x", material="METAL/METALSTAIR001A", label="underpass_stair_west")
    m.add_ramp((1664, 1024, 208), (1984, 1152, 352), ascend_toward="+x", material="METAL/METALSTAIR001A", label="underpass_stair_east")
    # Guardrails along East Stair cutout so players on the Y=960 track never slip sideways
    m.add_prop("models/props_trainyard/handrail128.mdl", (1728, 1020, 352), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (1888, 1020, 352), angles=(0, 90, 0), solid=0)
    # Underpass lighting & tactical flank pickups (144 HU below CP 3!)
    m.add_light((128, 1088, 316), color="180 226 255 520")
    m.add_light((640, 1088, 316), color="246 228 198 520")
    m.add_light((1152, 1088, 316), color="180 226 255 520")
    m.add_pickup("health_medium", (480, 1088, 208))
    m.add_pickup("ammo_medium", (960, 1088, 208))

    # Expanded Glacier Conduit West Substation Bay (X=-896..-256, Y=992..1472, Z=352..704 -> +138k HU^2 extra combat bay!)
    m.add_box((-896, 992, 208), (-256, 1024, 352), material="CONCRETE/CONCRETEWALL009", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="west_bay_floor_s")
    m.add_box((-896, 1152, 208), (-256, 1472, 352), material="CONCRETE/CONCRETEWALL009", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="west_bay_floor_n")
    m.add_box((-896, 1024, 208), (-544, 1152, 352), material="CONCRETE/CONCRETEWALL009", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="west_bay_floor_w")
    m.add_box((-896, 992, 352), (-864, 1472, 704), material="CONCRETE/COMPUTERWALL003C", label="west_bay_wall_w")
    m.add_box((-864, 992, 352), (-256, 1024, 704), material="CONCRETE/COMPUTERWALL003C", label="west_bay_wall_s")
    m.add_box((-864, 1440, 352), (-256, 1472, 704), material="CONCRETE/COMPUTERWALL003C", label="west_bay_wall_n")
    m.add_box((-896, 992, 704), (-256, 1472, 784), material="NATURE/SNOWWALL003A", face_materials={"top": "PL_BARNBLITZ/METALROOF_PANELS001", "bottom": "METAL/IMETAL001"}, label="west_bay_cap")
    # LOOP 8 PRESCRIPTION #5: Stepped Alpine Relay Lodge crowning West Bay Cap (breaks flat white snow plane in isometric view!)
    m.add_box((-848, 1040, 784), (-320, 1424, 888), material="PL_BARNBLITZ/WOODWALL_DARKBROWN001", face_materials={"top": "PL_BARNBLITZ/METALROOF_PANELS001"}, label="skyline_nw_relay_lodge")
    _add_asymmetric_roof(
        m, -848, 1040, -320, 1424, 888, 96,
        ridge_axis="x", ridge_bias=0.32, wall_mat="PL_BARNBLITZ/WOODWALL_DARKBROWN001", roof_mat="PL_BARNBLITZ/METALROOF_PANELS001",
        overhang=20, label="skyline_nw_relay_lodge_roof",
    )
    m.add_prop("models/props_forest/chimney02.mdl", (-720, 1156, 976), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_rooftop/antenna01a.mdl", (-448, 1156, 1102), angles=(0, 25, 0), solid=0)
    m.add_box((-896, 992, 784), (-256, 1472, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_west_bay")
    m.add_light((-416, 1280, 624), color="210 232 255 620")
    m.add_light((-704, 1248, 624), color="220 236 254 620")
    m.add_prop("models/props_2fort/miningcrate001.mdl", (-480, 1344, 352), angles=(0, 15, 0), solid=6)
    m.add_prop("models/props_hydro/barrel_crate.mdl", (-720, 1184, 352), angles=(0, 30, 0), solid=6)
    m.add_prop("models/props_spytech/computer_wall.mdl", (-852, 1280, 352), angles=(0, 0, 0), solid=6)
    m.add_pickup("health_small", (-384, 1344, 352))
    m.add_pickup("ammo_small", (-384, 1248, 352))

    # LOOP 8: Watertight peaked glacier ridge crowns over Conduit + Stepped Central Alpine Relay House & Steel Radio Tower!
    # South & North snow slopes meet the solid Y=1136..1168 crest spine at Z=896 -> ZERO gap beneath vis_glacier_conduit_ridge!
    for cx0, cy0, cx1, cy1, clbl in (
        (-256, 960, 704, 1536, "tunnel_cap_west"),
        (704, 768, 2240, 1536, "tunnel_cap_east"),
    ):
        m.add_box(
            (cx0, cy0, 704),
            (cx1, cy1, 784),
            material="NATURE/SNOWWALL003A",
            face_materials={"top": "NATURE/SNOWWALL003A", "bottom": "METAL/IMETAL001"},
            label=clbl,
        )
        m.add_box(
            (cx0, 1136, 784),
            (cx1, 1168, 896),
            material="NATURE/SNOWWALL003A",
            face_materials={"top": "NATURE/SNOW_FULL001"},
            label=f"{clbl}_ridge_spine",
        )
        m.add_ramp(
            (cx0, cy0, 784),
            (cx1, 1136, 896),
            ascend_toward="+y",
            material="NATURE/SNOWWALL003A",
            slope_material="NATURE/SNOW_FULL001",
            label=f"{clbl}_slope_s",
        )
        m.add_ramp(
            (cx0, 1168, 784),
            (cx1, cy1, 896),
            ascend_toward="-y",
            material="NATURE/SNOWWALL003A",
            slope_material="NATURE/SNOW_FULL001",
            label=f"{clbl}_slope_n",
        )
        m.add_box((cx0, cy0, 896), (cx1, cy1, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label=f"clip_{clbl}")
    m.add_box(
        (1664, 512, 704),
        (2240, 768, 784),
        material="NATURE/SNOWWALL003A",
        face_materials={"top": "METAL/METALROOF005A", "bottom": "METAL/IMETAL001"},
        label="tunnel_cap_south",
    )
    _add_asymmetric_roof(
        m, 1680, 528, 2224, 752, 784, 88,
        ridge_axis="x", ridge_bias=0.38, wall_mat="CONCRETE/COMPUTERWALL005C", roof_mat="PL_BARNBLITZ/METALROOF_PANELS001",
        overhang=12, label="tunnel_cap_south_roof",
    )
    m.add_box((1664, 512, 784), (2240, 768, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_tunnel_cap_south")
    # Stepped Central Alpine Relay Station & Exposed Steel Radio Tower crowning the Conduit ridge (breaks pale white roof!)
    m.add_box((192, 834, 722), (960, 1134, 912), material="PL_BARNBLITZ/WOODWALL_BROWNSLATS001", face_materials={"top": "PL_BARNBLITZ/METALROOF_PANELS001"}, label="skyline_central_relay_lodge")
    _add_asymmetric_roof(
        m, 192, 834, 960, 1134, 912, 104,
        ridge_axis="x", ridge_bias=0.34, wall_mat="PL_BARNBLITZ/WOODWALL_BROWNSLATS001", roof_mat="PL_BARNBLITZ/METALROOF_PANELS001",
        overhang=20, label="skyline_central_relay_roof",
    )
    # Exposed steel lattice relay mast + radar dish + antenna crowning the central alpine ridge (all < SKY_Z=1280, 0 floating!)
    add_func_detail(
        m,
        [
            Brush.box((1184, 928, 785), (1200, 944, 943), material="METAL/IBEAM001B"),
            Brush.box((1296, 928, 785), (1312, 944, 943), material="METAL/IBEAM001B"),
            Brush.box((1184, 1040, 785), (1200, 1056, 943), material="METAL/IBEAM001B"),
            Brush.box((1296, 1040, 785), (1312, 1056, 943), material="METAL/IBEAM001B"),
            Brush.box((1201, 929, 864), (1295, 1055, 880), material="METAL/IBEAM002"),
            Brush.box((1183, 927, 944), (1313, 1057, 956), material="METAL/FLOORPLATE01"),
        ],
    )
    m.add_prop("models/props_spytech/radar001.mdl", (1248, 992, 1102), angles=(0, 210, 0), solid=0)
    m.add_prop("models/props_rooftop/roof_dish001.mdl", (576, 929, 1014), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_rooftop/antenna01a.mdl", (832, 929, 1134), angles=(0, 45, 0), solid=0)

    # ==================================================================
    # FIX #1: SHARED FLIPPING MID SPAWN ("Conduit Garrison", pl_upward single-visualizer pattern!)
    # Carved flush into North Glacier Wall WEST of tunnel_mid_bulkhead (X=1152..1504, Y=1568..1888, exit -y at Y=1536)!
    # - Stage 3 (CP 3): RED owns it (~900 HU RED walk vs ~2,519 HU BLU walk = 0.36x Valve ratio!)
    # - Stage 4 (CP 4): Flips to BLU (SetTeam 3 + RED evicted to red_spawn_finale -> ~1,472 RED / ~3,450 BLU = 0.43x!)
    # ==================================================================
    m.add_box((1120, 1536, -256), (1536, 1920, 320), material="NATURE/CLIFFFACE002A", face_materials={"top": "TOOLS/TOOLSNODRAW"}, label="mid_conduit_foundation")
    mid_conduit_room = _add_shared_mid_spawn(
        m,
        mins=(1152, 1568, 352),
        maxs=(1504, 1888, 576),
        exit_width=192,
        exit_height=160,
        wall_material="CONCRETE/COMPUTERWALL005C",
        floor_material="TILE/FLOOR_TILE_007A",
        ceiling_material="METAL/IBEAM001B",
        evict_dest="red_finale_tp_dest",
        name_prefix="mid_conduit_spawn",
    )
    m.add_box(
        (1120, 1536, 608),
        (1536, 1920, 720),
        material="NATURE/SNOWWALL002A",
        face_materials={"top": "NATURE/SNOWWALL003A"},
        label="mid_conduit_glacier_cap",
    )
    m.add_ramp(
        (1120, 1536, 720),
        (1536, 1920, 880),
        ascend_toward="+y",
        material="NATURE/SNOWWALL003A",
        slope_material="NATURE/SNOW_FULL001",
        label="mid_conduit_glacier_snowbank",
    )
    m.add_box((1120, 1536, 880), (1536, 1920, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_mid_conduit")
    _add_nobuild(m, (1152, 1408, 352), (1504, 1536, 576), "nobuild_mid_conduit")
    m.add_prop("models/props_trainyard/awning001.mdl", (1328, 1534, 520), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_spytech/exit_sign01.mdl", (1328, 1572, 528), angles=(0, 90, 0), solid=0)

    # --- SUBTERRANEAN SPYTECH TUNNEL ARCHITECTURE, OBLIQUE RIBS & UPPER MAINTENANCE DUCT ---
    # Mid-Tunnel Spytech Bulkhead dividing CP 3 & Shared Mid Spawn from RED East Tunnel Bend (RED territory transition!)
    m.add_wall_with_opening(
        (1568, 768, 352),
        (1648, 1376, 704),
        axis="y",
        opening_center=960,
        opening_width=240,
        opening_height=256,
        material="COALMINES/RED_WALL3_MIDDLE",
        label="tunnel_mid_bulkhead",
    )
    add_func_detail(m, [Brush.box((1552, 792, 607), (1664, 1128, 631), material="METAL/IBEAM001B")])

    # Spytech Chicane Server Pillar (X=768..864, Y=944..1128, Z=352..704) — severs ALL >1,800-HU tunnel diagonal sightlines!
    # Clear of CP 3 track (Y=1216 -> 88 HU south of centerline, 56 HU clear of bomb cart!) and X=960 turn (96 HU east).
    m.vmf.add_world_brush(
        make_prism_brush(
            [(768, 960), (784, 944), (848, 944), (864, 960), (864, 1112), (848, 1128), (784, 1128), (768, 1112)],
            352,
            704,
            side_mat="CONCRETE/COMPUTERWALL003C",
            top_mat="METAL/IBEAM001B",
            label="tunnel_chicane_server_pillar",
        )
    )
    m.add_prop("models/props_mining/computer_industrial01.mdl", (766, 1036, 352), angles=(0, 180, 0), solid=6)
    m.add_prop("models/props_mining/computer_industrial03.mdl", (866, 1036, 352), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_spytech/wall_clock.mdl", (816, 1130, 496), angles=(0, 90, 0), solid=0)

    # Tunnel South Exit Portal into Geothermal Reactor Dome (X=1664..2240, Y=512..576) + leak-free func_areaportal!
    m.add_wall_with_opening(
        (1664, 512, 352),
        (2240, 576, 704),
        axis="x",
        opening_center=1984,
        opening_width=320,
        opening_height=256,
        material="CONCRETE/COMPUTERWALL005C",
        label="tunnel_south_exit_portal",
    )
    _add_areaportal(m, (1824, 536, 352), (2144, 552, 608), label="ap_conduit_south_out")
    add_func_detail(m, [Brush.box((1816, 496, 607), (2152, 592, 631), material="METAL/IBEAM001B")])
    m.add_prop("models/props_forest/icicle_lrg_straight.mdl", (1984, 510, 608), angles=(0, 270, 0), solid=0)

    # Contestable Upper Maintenance Duct along Tunnel North Wall (Z=480 = +128 HU rise; 288 HU ramps = 24.0 deg <= 1:2!)
    # Lands cleanly west of mid_conduit_spawn (X=1120..1536, Y=1536 -> 416x256 HU unobstructed spawn apron!)
    m.add_box(
        (352, 1376, 464),
        (832, 1536, 480),
        material="METAL/IBEAM001B",
        face_materials={"top": "METAL/FLOORPLATE01"},
        label="tunnel_upper_duct_deck",
    )
    m.add_ramp(
        (64, 1376, 352),
        (352, 1536, 480),
        ascend_toward="+x",
        material="METAL/IBEAM001B",
        slope_material="METAL/METALSTAIR001A",
        label="tunnel_duct_ramp_west",
    )
    m.add_ramp(
        (832, 1376, 352),
        (1120, 1536, 480),
        ascend_toward="-x",
        material="METAL/IBEAM001B",
        slope_material="METAL/METALSTAIR001A",
        label="tunnel_duct_ramp_east",
    )

    # Rich func_detail Spytech server-room ceiling ribs, oblique glacial ice buttresses & cable trays!
    tunnel_detail: list[Brush] = []
    for rx in (192, 320, 448, 576, 704, 832, 960, 1088, 1216, 1536, 1664, 1792, 1920, 2048):
        tunnel_detail.append(Brush.box((rx, 961, 672), (rx + 28, 1535, 702), material="METAL/IBEAM001B"))
        tunnel_detail.append(Brush.box((rx + 4, 961, 656), (rx + 24, 1535, 671), material="METAL/IMETAL001"))
        # Diagonal chamfer haunches connecting steel ribs to north & south tunnel walls (clear of mid_conduit_spawn!)
        if not (1120 <= rx <= 1536):
            tunnel_detail.append(
                make_prism_brush(
                    [(rx, 1504), (rx + 28, 1504), (rx + 28, 1533), (rx, 1533)],
                    616,
                    655,
                    side_mat="METAL/IBEAM002",
                    label=f"tunnel_haunch_n_{rx}",
                )
            )
    # Oblique COLD GLACIAL ICE-ROCK ribs protruding from north/south tunnel walls (skipping mid_conduit_spawn doorway!)
    for rx in (320, 640, 832, 1664, 1984):
        tunnel_detail.append(
            make_prism_brush(
                [(rx - 48, 1534), (rx + 48, 1534), (rx + 24, 1500), (rx - 24, 1500)],
                353,
                701,
                side_mat="NATURE/SNOWWALL002A",
                label=f"tunnel_ice_rib_n_{rx}",
            )
        )
    for rx in (1280, 1760, 1888):
        tunnel_detail.append(
            make_prism_brush(
                [(rx - 48, 769), (rx + 48, 769), (rx + 24, 804), (rx - 24, 804)],
                353,
                701,
                side_mat="NATURE/SNOWWALL002A",
                label=f"tunnel_ice_rib_s_{rx}",
            )
        )
    # Overhead cable-tray spines & Spytech wall paneling rails along the tunnel
    tunnel_detail.append(Brush.box((1, 1200, 679), (1983, 1232, 700), material="CONCRETE/COMPUTERWALL004"))
    tunnel_detail.append(Brush.box((1968, 577, 679), (2000, 1199, 700), material="CONCRETE/COMPUTERWALL004"))
    for sx in (448, 640, 800):
        tunnel_detail.append(Brush.box((sx, 1377, 452), (sx + 16, 1535, 463), material="METAL/IBEAM002"))
    # Overhead steel bracket suspending CP 3 'C' sign cleanly ABOVE standing riders (extends to Z=624 so sign is 0 HU flush!)
    tunnel_detail.append(Brush.box((696, 1208, 624), (712, 1224, 678), material="METAL/IBEAM001B"))
    # Timber & steel snow-shed exterior trim, parapet copings, balcony joists & octagonal dome ribs
    for bx in range(-2880, -1344, 256):
        tunnel_detail.append(Brush.box((bx, -2623, -23), (bx + 24, -2561, -8), material="WOOD/WOOD_BEAM03"))
    for bx in range(-192, 1472, 256):
        tunnel_detail.append(Brush.box((bx, -2623, 113), (bx + 24, -2561, 128), material="WOOD/WOOD_BEAM03"))
    # Under-balcony steel ceiling joists beneath Expanded South Reactor Balcony (Z=388..399)
    for jx in range(1728, 2496, 128):
        tunnel_detail.append(Brush.box((jx, -2559, 388), (jx + 16, -1537, 399), material="METAL/IBEAM002"))
    # Overhead Spytech Blast Overpass underside bracing joists (Z=456..463 -> 200 HU floor-to-joist clearance!)
    for jx in range(2176, 2496, 96):
        tunnel_detail.append(Brush.box((jx, -415, 456), (jx + 12, -289, 463), material="METAL/IBEAM002"))
    # Octagonal dome skylight ring frames centered above the Geothermal Core (raised to Z=768..824 for taller Turbine Hall!)
    for i in range(8):
        a0 = math.radians(22.5 + i * 45.0)
        a1 = math.radians(22.5 + (i + 1) * 45.0)
        r_in, r_out = 256.0, 296.0
        p0 = (round(1984 + r_in * math.cos(a0), 1), round(-1248 + r_in * math.sin(a0), 1))
        p1 = (round(1984 + r_out * math.cos(a0), 1), round(-1248 + r_out * math.sin(a0), 1))
        p2 = (round(1984 + r_out * math.cos(a1), 1), round(-1248 + r_out * math.sin(a1), 1))
        p3 = (round(1984 + r_in * math.cos(a1), 1), round(-1248 + r_in * math.sin(a1), 1))
        tunnel_detail.append(make_prism_brush([p0, p1, p2, p3], 768, 824, side_mat="METAL/IBEAM001B", label=f"dome_oct_ring_{i}"))
    # Side stringer rails on pedestrian ramps (purely visual trim along ramp outer edges, clear of walking width!)
    for ry0, ry1, rx, rz0, rz1 in (
        (-1664, -1344, 411, 160, 304),
        (-1536, -1184, 1796, 256, 416),
        (-1536, -1184, 2235, 256, 416),
        (-384, -32, 1019, 160, 320),
        (-224, 128, 1828, 256, 416),
        (128, 480, 2523, 256, 416),
    ):
        for s_i in range(8):
            fy0 = ry0 + (ry1 - ry0) * (s_i / 8.0)
            fy1 = ry0 + (ry1 - ry0) * ((s_i + 1) / 8.0)
            fz = rz0 + (rz1 - rz0) * ((s_i + 0.5) / 8.0)
            tunnel_detail.append(Brush.box((rx - 3, fy0 + 0.5, fz), (rx + 3, fy1 - 0.5, fz + 24), material="METAL/IBEAM002"))
    # Architectural timber snow-fence posts & horizontal rails crowning the South Vista Retaining Parapets
    for fx in range(-2944, -1280, 128):
        tunnel_detail.append(Brush.box((fx, -2600, -23), (fx + 10, -2590, 28), material="WOOD/WOOD_BEAM03"))
        tunnel_detail.append(Brush.box((fx + 10, -2598, 2), (fx + 128, -2592, 10), material="WOOD/WOOD_BEAM03"))
        tunnel_detail.append(Brush.box((fx + 10, -2598, 18), (fx + 128, -2592, 26), material="WOOD/WOOD_BEAM03"))
    for fx in range(-192, 1408, 128):
        tunnel_detail.append(Brush.box((fx, -2600, 113), (fx + 10, -2590, 164), material="WOOD/WOOD_BEAM03"))
        tunnel_detail.append(Brush.box((fx + 10, -2598, 138), (fx + 128, -2592, 146), material="WOOD/WOOD_BEAM03"))
        tunnel_detail.append(Brush.box((fx + 10, -2598, 154), (fx + 128, -2592, 162), material="WOOD/WOOD_BEAM03"))
    # Spytech vertical wall pilasters & baseboard trim lining the Glacier Conduit & Reactor Dome walls (clear of ice ribs & shield house!)
    for px in (144, 392, 528, 704, 912, 1040, 1584, 1744, 1872, 2112):
        tunnel_detail.append(Brush.box((px, 1524, 353), (px + 16, 1535, 614), material="METAL/IBEAM001B"))
    for py in (-1408, -1216, -1024, -640, -160, 0):
        tunnel_detail.append(Brush.box((1665, py, 257), (1680, py + 16, 703), material="METAL/IBEAM001B"))
    add_func_detail(m, tunnel_detail)

    # Rich Spytech Tunnel Props (ALL gameplay-height cabinets/consoles/carts use solid=6 — zero fake cover!)
    for hx in (448, 704):
        m.add_prop("models/props_trainyard/handrail128.mdl", (hx, 1384, 480), angles=(0, 90, 0), solid=0)
    for cx, cmdl in (
        (448, "models/props_spytech/computer_wall.mdl"),
        (512, "models/props_spytech/computer_wall02.mdl"),
        (576, "models/props_mining/computer_industrial01.mdl"),
        (704, "models/props_mining/computer_industrial02.mdl"),
        (768, "models/props_mining/computer_industrial03.mdl"),
    ):
        m.add_prop(cmdl, (cx, 1522, 480), angles=(0, 270, 0), solid=6)
    for cx, cy_c, cmdl in (
        (800, 586, "models/props_powerhouse/powerhouse_industrial_computer02.mdl"),
        (864, 586, "models/props_powerhouse/powerhouse_industrial_computer05.mdl"),
        (1152, 778, "models/props_spytech/computer_wall.mdl"),
        (1216, 778, "models/props_spytech/computer_wall02.mdl"),
        (1344, 778, "models/props_mining/computer_industrial04.mdl"),
        (1408, 778, "models/props_mining/computer_industrial05.mdl"),
    ):
        m.add_prop(cmdl, (cx, cy_c, 352), angles=(0, 90, 0), solid=6)
    for pmdl, porg, pang, psol in (
        ("models/props_spytech/control_room_console02.mdl", (704, 1000, 352), (0, 90, 0), 6),
        ("models/props_spytech/computer_low.mdl", (1280, 1280, 352), (0, 180, 0), 6),
        ("models/props_spytech/reel_rack03.mdl", (1744, 1344, 352), (0, 270, 0), 6),
        ("models/props_well/computer_cart02.mdl", (1840, 1248, 352), (0, 45, 0), 6),
        ("models/props_spytech/vent_system_straight_256_small.mdl", (640, 1456, 680), (0, 90, 0), 0),
        ("models/props_spytech/vent_system_straight_256_small.mdl", (1152, 1456, 680), (0, 90, 0), 0),
        ("models/props_spytech/vent_system_vent02.mdl", (896, 1456, 704), (0, 0, 0), 0),
        ("models/props_spytech/vent_system_vent03.mdl", (1408, 1456, 704), (0, 0, 0), 0),
        ("models/props_spytech/vent.mdl", (1566, 1248, 560), (0, 180, 0), 0),
        ("models/props_spytech/vent002.mdl", (1650, 1248, 560), (0, 0, 0), 0),
        ("models/props_mining/ceiling_pipe_256_thick.mdl", (448, 1120, 700), (0, 0, 0), 0),
        ("models/props_mining/ceiling_pipe_256_thick.mdl", (1024, 880, 700), (0, 0, 0), 0),
        ("models/props_mining/ceiling_pipe_128_thick.mdl", (1600, 880, 700), (0, 0, 0), 0),
        ("models/props_mining/ceiling_pipe04_thick.mdl", (1856, 880, 700), (0, 0, 0), 0),
        ("models/props_mining/industrial_pipe01_256_01.mdl", (1668, 704, 624), (0, 90, 0), 0),
        ("models/props_mining/industrial_pipe01_128_01.mdl", (2224, 704, 624), (0, 90, 0), 0),
        ("models/props_hydro/2pipe_straight_256.mdl", (2520, 1152, 544), (0, 90, 0), 0),
        ("models/props_hydro/2pipe_turn_90.mdl", (2520, 1296, 544), (0, 90, 0), 0),
        ("models/props_mining/tunnel_truss02.mdl", (2512, 960, 352), (0, 180, 0), 0),
        ("models/props_mining/tunnel_truss02.mdl", (2512, 1280, 352), (0, 180, 0), 0),
        ("models/props_mining/tunnel_truss01b.mdl", (1566, 1120, 480), (0, 180, 0), 0),
        ("models/props_spytech/intercom.mdl", (1566, 1184, 416), (0, 180, 0), 0),
        ("models/props_spytech/fire_bell01.mdl", (1650, 1184, 416), (0, 0, 0), 0),
        ("models/props_spytech/security_camera_bracket.mdl", (1650, 816, 592), (0, 0, 0), 0),
        ("models/props_powerhouse/moon_corkboard.mdl", (576, 1528, 548), (0, 270, 0), 0),
        ("models/props_mining/factory_hatch001.mdl", (2522, 1152, 432), (0, 180, 0), 0),
        ("models/props_spytech/hanging_ceiling_lamp.mdl", (704, 1216, 672), (0, 0, 0), 0),
        ("models/props_mining/industrial_ceiling_lamp.mdl", (1728, 960, 660), (0, 0, 0), 0),
        ("models/props_mining/industrial_ceiling_lamp02.mdl", (1984, 704, 628), (0, 0, 0), 0),
    ):
        m.add_prop(pmdl, porg, angles=pang, solid=psol)
    # CP 3 'C' sign suspended cleanly at Z=624 (bottom Z=561 > 548 standing riders -> 0 hits, >=70% visible!)
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (704, 1216, 624), angles=(0, 180, 0), solid=0, skin=2)

    # Zone 3 Pickups
    m.add_pickup("health_medium", (352, 992, 352))
    m.add_pickup("ammo_medium", (480, 992, 352))
    m.add_pickup("health_medium", (512, 1456, 480))
    m.add_pickup("ammo_medium", (736, 1456, 480))
    m.add_pickup("health_small", (1792, 832, 352))
    m.add_pickup("ammo_medium", (2144, 1344, 352))

    # ==================================================================
    # ZONE 4: RED GEOTHERMAL PRESSURE CHAMBER, PIPE GALLERY & FINALE (CP 4)
    # FIX #3, #4 & #8: Distinct Recessed Geothermal Pressure Chamber & Illuminated Pipe Gallery!
    # Cart stops at (1984, -1088, 256) with >= 135 HU clearance from the recessed dynamic rotor at (1984, -1384, 196)!
    # ==================================================================
    m.add_box((1664, 128, -192), (2240, 512, 256), material="CONCRETE/CONCRETEWALL009", label="ramp3_subbase")
    m.add_ramp(
        (1664, 128, 256),
        (2240, 512, 352),
        ascend_toward="+y",
        material="CONCRETE/CONCRETEFLOOR003",
        label="ramp3_reactor_descent",
    )
    # Z=256 Reactor Amphitheater Floor (NE Yard capped at Z=240 underneath disp_play_z4_ne_yard!)
    m.add_box(
        (2240, 128, -192),
        (2944, 704, 240),
        material="CONCRETE/CONCRETEWALL009",
        face_materials={"top": "TOOLS/TOOLSNODRAW"},
        label="reactor_floor_ne",
    )
    m.add_box(
        (1664, -1152, -192),
        (2944, 128, 256),
        material="CONCRETE/CONCRETEWALL009",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR003"},
        label="reactor_floor_north",
    )
    # Z=256 Reactor Floor split cleanly around the NEW Lower Geothermal Coolant Vault (Z=112, 144 HU below CP 4 track!)
    m.add_box(
        (1664, -2560, -192),
        (1792, -1152, 256),
        material="CONCRETE/CONCRETEWALL009",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR003"},
        label="reactor_floor_west_of_pit",
    )
    m.add_box(
        (1792, -1920, -192),
        (1808, -1152, 256),
        material="CONCRETE/CONCRETEWALL009",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR003"},
        label="reactor_floor_west_strip",
    )
    # Split reactor_floor_east_of_pit cleanly around red_spawn_finale_floor (2528..2912, -2208..-1632, Z=224..256) -> ZERO Z-fighting!
    m.add_box(
        (2432, -1632, -192),
        (2944, -1152, 256),
        material="CONCRETE/CONCRETEWALL009",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR003"},
        label="reactor_floor_east_of_pit_n",
    )
    m.add_box(
        (2432, -2560, -192),
        (2528, -1632, 256),
        material="CONCRETE/CONCRETEWALL009",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR003"},
        label="reactor_floor_east_of_pit_w",
    )
    m.add_box(
        (2528, -2560, -192),
        (2944, -2208, 256),
        material="CONCRETE/CONCRETEWALL009",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR003"},
        label="reactor_floor_east_of_pit_s",
    )
    m.add_box(
        (2912, -2208, -192),
        (2944, -1632, 256),
        material="CONCRETE/CONCRETEWALL009",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR003"},
        label="reactor_floor_east_of_pit_e",
    )
    m.add_box(
        (2528, -2208, -192),
        (2912, -1632, 224),
        material="CONCRETE/CONCRETEWALL009",
        face_materials={"top": "TOOLS/TOOLSNODRAW"},
        label="reactor_floor_east_of_pit_sub",
    )
    m.add_box(
        (2160, -1920, -192),
        (2432, -1152, 256),
        material="CONCRETE/CONCRETEWALL009",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR003"},
        label="reactor_floor_east_north_strip",
    )
    m.add_box(
        (1808, -1920, -192),
        (2160, -1504, 256),
        material="CONCRETE/CONCRETEWALL009",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR003"},
        label="reactor_floor_south_of_pit",
    )
    m.add_box(
        (1792, -2560, -192),
        (2432, -2496, 256),
        material="CONCRETE/CONCRETEWALL009",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR003"},
        label="reactor_floor_far_south_lip",
    )
    # LOOP 8 LOWER GEOTHERMAL COOLANT VAULT (Z=112, 144 HU BELOW TRACK -> +287,000 HU^2 sheltered below-track flank!)
    m.add_box(
        (1792, -2496, -192),
        (2432, -1920, 112),
        material="METAL/IBEAM001B",
        face_materials={"top": "METAL/FLOORPLATE01"},
        label="z4_coolant_vault_floor",
    )
    # Central Z=240..256 steel walkway bridge over the north half of the Lower Coolant Vault (128 HU headroom underneath!)
    m.add_box(
        (1920, -2240, 240),
        (2304, -1920, 256),
        material="METAL/IBEAM001B",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR003", "bottom": "METAL/IMETAL001"},
        label="z4_coolant_vault_bridge",
    )
    # Two opposing 24.2-deg metal stairs (320 run x 144 rise) connecting Z=256 Under-Gallery <-> Z=112 Coolant Vault!
    m.add_ramp(
        (1792, -2240, 112),
        (1920, -1920, 256),
        ascend_toward="+y",
        material="METAL/METALSTAIR001A",
        label="z4_coolant_stair_west",
    )
    m.add_ramp(
        (2304, -2240, 112),
        (2432, -1920, 256),
        ascend_toward="+y",
        material="METAL/METALSTAIR001A",
        label="z4_coolant_stair_east",
    )
    m.add_prop("models/props_trainyard/handrail128.mdl", (1928, -2080, 256), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (2296, -2080, 256), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (2112, -2232, 256), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_mining/industrial_pipe01_256_01.mdl", (2112, -2488, 224), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/miningcrate001.mdl", (2016, -2368, 112), angles=(0, 15, 0), solid=6)
    m.add_light((2112, -2368, 224), color="140 228 255 520")
    m.add_light((2112, -2080, 224), color="254 214 166 520")
    m.add_pickup("health_medium", (2112, -2368, 112))
    m.add_pickup("ammo_medium", (2112, -2112, 112))

    # --- RECESSED GEOTHERMAL PRESSURE CHAMBER & VIVID CYAN GLOWING CORE (Z=64..256, 192 HU deep!) ---
    m.add_box(
        (1808, -1504, -192),
        (2160, -1152, 64),
        material="METAL/IBEAM001B",
        face_materials={"top": "METAL/FLOORPLATE01"},
        label="geothermal_pit_floor",
    )
    # Recessed south geothermal pressure vault back-wall & angled pipe-gallery flanks (trimmed flush under vent stacks!)
    for poly, plbl in (
        ([(1808, -1504), (1856, -1504), (1808, -1440)], "chamber_flank_sw"),
        ([(2160, -1504), (2160, -1440), (2112, -1504)], "chamber_flank_se"),
    ):
        m.vmf.add_world_brush(
            make_prism_brush(
                poly, 64, 256, side_mat="CONCRETE/COMPUTERWALL005C", top_mat="SIGNS/HAZARD_YELLOW001", label=plbl,
            )
        )
    # LOOP 9 FIX #2: Clean PLAYERCLIP bevels sealing both SW/SE finale pit ledges ((1880,-1464,256) & (2088,-1464,256))
    # plus octagonal clip over geothermal_reactor_column so 0 stranded ledges exist anywhere around the lethal pit!
    for cpoly, clbl in (
        ([(1808, -1504), (1872, -1504), (1808, -1424)], "clip_chamber_flank_sw"),
        ([(2160, -1504), (2160, -1424), (2096, -1504)], "clip_chamber_flank_se"),
    ):
        m.vmf.add_world_brush(
            make_prism_brush(
                cpoly,
                256,
                528,
                side_mat="TOOLS/TOOLSPLAYERCLIP",
                top_mat="TOOLS/TOOLSPLAYERCLIP",
                bottom_mat="TOOLS/TOOLSPLAYERCLIP",
                label=clbl,
            )
        )
    m.vmf.add_world_brush(
        make_prism_brush(
            _make_oct_poly(1984, -1384, 56),
            196,
            528,
            side_mat="TOOLS/TOOLSPLAYERCLIP",
            top_mat="TOOLS/TOOLSPLAYERCLIP",
            bottom_mat="TOOLS/TOOLSPLAYERCLIP",
            label="clip_geothermal_core_column",
        )
    )
    # Twin vertical Geothermal Steam Vent Stacks (taller for Turbine Hall!) + Overhead Illuminated Coolant Pipe Manifold!
    for vx, vlbl in ((1792, "vent_stack_w"), (2112, "vent_stack_e")):
        m.add_box((vx, -1504, 256), (vx + 64, -1440, 688), material="METAL/WALL026", label=vlbl)
        m.add_box((vx, -1504, 688), (vx + 64, -1440, 832), material="TOOLS/TOOLSPLAYERCLIP", label=f"clip_{vlbl}")
    # LOOP 8 FIX #1B: Solid Turbine-Hall safety parapet sealing the narrow west pit rim (eliminates (1824, -1296, 280) pocket!)
    m.add_box(
        (1792, -1440, 256),
        (1808, -1232, 448),
        material="CONCRETE/COMPUTERWALL005C",
        face_materials={"top": "METAL/IBEAM001B"},
        label="pit_west_safety_parapet",
    )
    m.add_box((1792, -1440, 448), (1808, -1232, 528), material="TOOLS/TOOLSPLAYERCLIP", label="clip_pit_west_parapet")
    # Hazard curbs (16 HU <= sv_stepsize 18!) + pipe gallery manifold + EMISSIVE CYAN CORE LIGHT PANELS & COOLANT CONDUIT STRIPS + EXPOSED CIRCULATION PIPES!
    add_func_detail(
        m,
        [
            Brush.box((1792, -1536, 256), (2192, -1504, 272), material="SIGNS/HAZARD_YELLOW001"),
            Brush.box((2160, -1440, 256), (2192, -1232, 272), material="SIGNS/HAZARD_YELLOW001"),
            # Pipe gallery manifold header spanning between the twin steam vent stacks above the pressure core
            Brush.box((1856, -1496, 560), (2112, -1448, 608), material="CONCRETE/COMPUTERWALL005C"),
            Brush.box((1856, -1488, 540), (2112, -1456, 560), material="METAL/IBEAM002"),
            # Tall red/steel geothermal circulation headers feeding East Turbine Wing & South Balcony!
            Brush.box((1808, -1488, 688), (2944, -1456, 720), material="COALMINES/RED_WALL3_MIDDLE"),
            Brush.box((1664, -1488, 688), (1808, -1456, 720), material="COALMINES/RED_WALL3_MIDDLE"),
            Brush.box((2464, -1456, 688), (2496, -352, 720), material="METAL/WALL026"),
            Brush.box((1714, -1456, 688), (1746, -352, 720), material="METAL/WALL026"),
            # Glowing vertical cyan reactor core energy bars (north + east faces lit for dramatic 3/4 Turbine Hall reveal!)
            Brush.box((1950, -1356, 176), (1966, -1340, 444), material="METAL/IBEAM001B", face_materials={"north": "LIGHTS/BLUE002", "east": "LIGHTS/BLUE002"}),
            Brush.box((2002, -1356, 176), (2018, -1340, 444), material="METAL/IBEAM001B", face_materials={"north": "LIGHTS/BLUE002", "east": "LIGHTS/BLUE002"}),
            Brush.box((1972, -1428, 176), (1996, -1412, 444), material="METAL/IBEAM001B", face_materials={"north": "LIGHTS/FLUORESCENTCOOL001A", "east": "LIGHTS/FLUORESCENTCOOL001A"}),
            # Glowing cyan coolant conduit bands lining the recessed chamber back wall (north face only) & lowered cooling fins (Z=240 < 256!)
            Brush.box((1864, -1504, 276), (2104, -1494, 304), material="METAL/IBEAM002", face_materials={"north": "LIGHTS/BLUE001"}),
            Brush.box((1864, -1504, 368), (2104, -1494, 396), material="METAL/IBEAM002", face_materials={"north": "LIGHTS/BLUE002"}),
            Brush.box((1808, -1376, 80), (1820, -1344, 240), material="METAL/IBEAM002"),
            Brush.box((1808, -1264, 80), (1820, -1232, 240), material="METAL/IBEAM002"),
            Brush.box((2148, -1376, 80), (2160, -1344, 240), material="METAL/IBEAM002"),
            Brush.box((2148, -1264, 80), (2160, -1232, 240), material="METAL/IBEAM002"),
        ],
    )
    # LOOP 7 FIX #2: REAL DOUBLE-WALL SPYTECH REACTOR CONTAINMENT BULKHEAD (X=1808..2160, Y=-1232..-1184, Z=256..528)
    # Recessed 96-HU pockets on west (1808..1904) & east (2064..2160) around a 160x192 armored viewport!
    # Closed shutters leave ONLY a dramatic 16-HU glowing cyan viewport slit (X=1976..1992) BEFORE arrival,
    # then retract 72 HU cleanly at speed=96 (0.750s -> 100% open BEFORE CaptureCurrentCP at 0.85s!) into the 80-HU pockets!
    for px0, px1, plbl in ((1808, 1904, "reactor_pocket_w"), (2064, 2160, "reactor_pocket_e")):
        m.add_box((px0, -1200, 256), (px1, -1184, 448), material="CONCRETE/COMPUTERWALL005C", label=f"{plbl}_front")
        m.add_box((px0, -1232, 256), (px1, -1216, 448), material="CONCRETE/COMPUTERWALL005C", label=f"{plbl}_back")
        # Cap outer edge of each pocket (leaving 80 HU clear interior 1824..1904 & 2064..2144!)
        cap_x0, cap_x1 = (px0, px0 + 16) if px0 == 1808 else (px1 - 16, px1)
        m.add_box((cap_x0, -1216, 256), (cap_x1, -1200, 448), material="METAL/IBEAM001B", label=f"{plbl}_cap")
    m.add_box(
        (1808, -1232, 448),
        (2160, -1184, 528),
        material="CONCRETE/COMPUTERWALL005A",
        face_materials={"top": "METAL/METALROOF005A", "bottom": "METAL/IBEAM001B"},
        label="reactor_bulkhead_lintel",
    )
    m.add_box((1808, -1232, 528), (2160, -1184, 832), material="TOOLS/TOOLSPLAYERCLIP", label="clip_reactor_bulkhead")
    # CP 4 RED Cart Sign mounted boldly on upper Reactor Bulkhead fascia above viewport (clear of shutters & curbs, >=78% visible!)
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (1984, -1180, 504), angles=(0, 90, 0), solid=0, skin=3)
    # Recessed Geothermal Rotor Plinth (top Z=196) + DYNAMIC `powerhouse_turbine.mdl` seated cleanly at Z=196!
    m.vmf.add_world_brush(
        make_prism_brush(
            _make_oct_poly(1984, -1384, 52),
            64,
            196,
            side_mat="METAL/IBEAM001B",
            top_mat="METAL/FLOORPLATE01",
            label="geothermal_reactor_column",
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="prop_dynamic",
            properties={
                "targetname": "geothermal_core_turbine",
                "origin": "1984 -1384 196",
                "angles": "0 0 0",
                "model": "models/props_powerhouse/powerhouse_turbine.mdl",
                "solid": "0",
                "skin": "0",
            },
        )
    )
    # Supporting verified `$staticprop` geothermal pipe gallery, bumper & machinery (all >= 64 HU clear of CP 4 cart stop!)
    m.add_prop("models/custom/train_bumper.mdl", (1984, -1168, 256), angles=(0, 0, 0))
    m.add_prop("models/props_mining/factory_pipe003.mdl", (1984, -1504, 176), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_mining/generator_pipe01.mdl", (1824, -1384, 168), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_mining/generator_pipe01.mdl", (2144, -1384, 168), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_mining/industrial_pipe01_256_01.mdl", (1856, -1472, 520), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_hydro/water_machinery2.mdl", (2336, -1376, 256), angles=(0, 180, 0), solid=6)
    m.add_prop("models/props_spytech/raygun003.mdl", (1984, -1384, 592), angles=(90, 0, 0), solid=0)
    _add_nobuild(m, (1776, -1536, 256), (2192, -1088, 384), "nobuild_geothermal_pit_lip")

    # Lethal cooling-shaft hazard (`trigger_hurt`) so no player can ever get trapped in the pressure chamber!
    m.vmf.add_entity(
        Entity(
            classname="trigger_hurt",
            properties={"damage": "1000", "damagetype": "32", "spawnflags": "1"},
            brushes=[
                Brush.box(
                    (1808, -1504, 64),
                    (2160, -1152, 144),
                    material="TOOLS/TOOLSTRIGGER",
                    label="geothermal_pit_hurt",
                )
            ],
        )
    )

    # LOOP 8 FIX #6: RECESSED GEOTHERMAL CONTAINMENT IRIS SHUTTERS & VENT LOUVERS (0.692s travel -> >= 0.20s capture margin!)
    # Closed shutters seal the bulkhead down to a dramatic 16-HU glowing cyan viewport slit (X=1976..1992) BEFORE cap,
    # then retract 72 HU smoothly at speed=104 (0.692s -> 100% open!) INTO the 80-HU pockets BEFORE CaptureCurrentCP at 0.90s!
    for sname, smins, smaxs, sdir in (
        ("geothermal_shutter_west", (1904, -1214, 256), (1976, -1202, 448), "0 180 0"),
        ("geothermal_shutter_east", (1992, -1214, 256), (2064, -1202, 448), "0 0 0"),
    ):
        m.vmf.add_entity(
            Entity(
                classname="func_movelinear",
                properties={
                    "targetname": sname,
                    "movedir": sdir,
                    "movedistance": "72",
                    "speed": "104",
                    "startposition": "0",
                    "blockdamage": "0",
                    "spawnflags": "8",
                },
                brushes=[
                    Brush.box(
                        smins,
                        smaxs,
                        material="METAL/METALDOOR001",
                        face_materials={"north": "SIGNS/HAZARD_YELLOW001", "south": "METAL/WALL026"},
                        label=sname,
                    )
                ],
            )
        )
    # Twin overhead pressure-vent louvers atop the tall Steam Vent Stacks rising smoothly (+64 HU at speed=96 -> 0.667s!) on meltdown!
    for lname, lx in (("geothermal_louver_w", 1792), ("geothermal_louver_e", 2112)):
        m.vmf.add_entity(
            Entity(
                classname="func_movelinear",
                properties={
                    "targetname": lname,
                    "movedir": "-90 0 0",
                    "movedistance": "64",
                    "speed": "96",
                    "startposition": "0",
                    "blockdamage": "0",
                    "spawnflags": "8",
                },
                brushes=[
                    Brush.box(
                        (lx - 8, -1512, 688),
                        (lx + 72, -1432, 704),
                        material="SIGNS/HAZARD_YELLOW001",
                        label=lname,
                    )
                ],
            )
        )

    # BESPOKE GEOTHERMAL MELTDOWN CLIMAX SEQUENCE (Kinetic shutters + louvers + multi-stage explosions + surging cyan-to-white beam + erupting steam + layered shakes!)
    meltdown = Entity(
        classname="logic_relay",
        properties={"targetname": "pl_geothermal_meltdown", "origin": "1984 -1312 464", "StartDisabled": "0"},
    )
    meltdown.add_connection("OnTrigger", "geothermal_shutter_west", "Open", delay=0.0, refire=1)
    meltdown.add_connection("OnTrigger", "geothermal_shutter_east", "Open", delay=0.0, refire=1)
    meltdown.add_connection("OnTrigger", "geothermal_louver_w", "Open", delay=0.02, refire=1)
    meltdown.add_connection("OnTrigger", "geothermal_louver_e", "Open", delay=0.02, refire=1)
    meltdown.add_connection("OnTrigger", "sfx_geothermal_klaxon", "PlaySound", delay=0.0, refire=1)
    meltdown.add_connection("OnTrigger", "sfx_geothermal_alarm_2", "PlaySound", delay=0.0, refire=1)
    meltdown.add_connection("OnTrigger", "geothermal_shake", "StartShake", delay=0.0, refire=1)
    meltdown.add_connection("OnTrigger", "geothermal_core_beam_cyan", "TurnOn", delay=0.0, refire=1)
    meltdown.add_connection("OnTrigger", "geothermal_core_spot", "LightOn", delay=0.0, refire=1)
    meltdown.add_connection("OnTrigger", "geothermal_spark_w", "StartSpark", delay=0.0, refire=1)
    meltdown.add_connection("OnTrigger", "geothermal_spark_e", "StartSpark", delay=0.0, refire=1)
    meltdown.add_connection("OnTrigger", "geothermal_surge_light", "TurnOn", delay=0.05, refire=1)
    meltdown.add_connection("OnTrigger", "geothermal_steam_w", "TurnOn", delay=0.05, refire=1)
    meltdown.add_connection("OnTrigger", "geothermal_steam_e", "TurnOn", delay=0.05, refire=1)
    meltdown.add_connection("OnTrigger", "sfx_geothermal_boom", "PlaySound", delay=0.10, refire=1)
    meltdown.add_connection("OnTrigger", "geothermal_explosion", "Explode", delay=0.10, refire=1)
    meltdown.add_connection("OnTrigger", "geothermal_steam_core_w", "TurnOn", delay=0.15, refire=1)
    meltdown.add_connection("OnTrigger", "geothermal_steam_core_e", "TurnOn", delay=0.15, refire=1)
    meltdown.add_connection("OnTrigger", "geothermal_core_flash", "ShowSprite", delay=0.40, refire=1)
    meltdown.add_connection("OnTrigger", "geothermal_core_beam_cyan", "Color", "255 255 255", delay=0.45, refire=1)
    meltdown.add_connection("OnTrigger", "geothermal_shake_peak", "StartShake", delay=0.45, refire=1)
    meltdown.add_connection("OnTrigger", "sfx_geothermal_boom_2", "PlaySound", delay=0.45, refire=1)
    meltdown.add_connection("OnTrigger", "geothermal_explosion_2", "Explode", delay=0.45, refire=1)
    meltdown.add_connection("OnTrigger", "sfx_geothermal_boom_3", "PlaySound", delay=0.85, refire=1)
    meltdown.add_connection("OnTrigger", "geothermal_explosion_3", "Explode", delay=0.85, refire=1)
    m.vmf.add_entity(meltdown)
    _add_ambient(
        m,
        (1984, -1312, 432),
        "ambient/alarms/citadel_alert_loop2.wav",
        targetname="sfx_geothermal_klaxon",
        health=10,
        radius=3200,
        spawnflags=49,
    )
    _add_ambient(
        m,
        (1984, -1248, 464),
        "mvm/mvm_cpoint_klaxon.wav",
        targetname="sfx_geothermal_alarm_2",
        health=10,
        radius=3600,
        spawnflags=49,
    )
    _add_ambient(
        m,
        (1984, -1312, 384),
        "ambient/explosions/citadel_end_explosion1.wav",
        targetname="sfx_geothermal_boom",
        health=10,
        radius=3600,
        spawnflags=49,
    )
    _add_ambient(
        m,
        (1984, -1384, 464),
        "mvm/mvm_tank_explode.wav",
        targetname="sfx_geothermal_boom_2",
        health=10,
        radius=3600,
        spawnflags=49,
    )
    _add_ambient(
        m,
        (1984, -1248, 320),
        "weapons/explode1.wav",
        targetname="sfx_geothermal_boom_3",
        health=10,
        radius=3600,
        spawnflags=49,
    )
    m.vmf.add_entity(
        Entity(
            classname="env_shake",
            properties={
                "targetname": "geothermal_shake",
                "origin": "1984 -1312 400",
                "amplitude": "14",
                "radius": "3000",
                "duration": "3.5",
                "frequency": "40",
            },
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="env_shake",
            properties={
                "targetname": "geothermal_shake_peak",
                "origin": "1984 -1384 448",
                "amplitude": "16",
                "radius": "3600",
                "duration": "2.5",
                "frequency": "60",
            },
        )
    )
    for ename, eorg, emag in (
        ("geothermal_explosion", "1984 -1312 368", "220"),
        ("geothermal_explosion_2", "1984 -1384 464", "260"),
        ("geothermal_explosion_3", "1984 -1248 320", "300"),
    ):
        m.vmf.add_entity(
            Entity(
                classname="env_explosion",
                properties={
                    "targetname": ename,
                    "origin": eorg,
                    "iMagnitude": emag,
                    "spawnflags": "1",
                },
            )
        )
    for stname, storg, stang, stlen, stcol in (
        ("geothermal_steam_w", "1824 -1472 688", "-90 0 0", "280", "200 245 255"),
        ("geothermal_steam_e", "2144 -1472 688", "-90 0 0", "280", "200 245 255"),
        ("geothermal_steam_core_w", "1912 -1312 340", "-35 90 0", "220", "255 220 175"),
        ("geothermal_steam_core_e", "2056 -1312 340", "-35 90 0", "220", "255 220 175"),
    ):
        m.vmf.add_entity(
            Entity(
                classname="env_steam",
                properties={
                    "targetname": stname,
                    "origin": storg,
                    "angles": stang,
                    "InitialState": "0",
                    "Type": "0",
                    "SpreadSpeed": "32",
                    "Speed": "240",
                    "StartSize": "18",
                    "EndSize": "68",
                    "Rate": "38",
                    "JetLength": stlen,
                    "rendercolor": stcol,
                    "renderamt": "220",
                },
            )
        )
    for spk_name, spk_org in (
        ("geothermal_spark_w", "1912 -1208 416"),
        ("geothermal_spark_e", "2056 -1208 416"),
    ):
        m.vmf.add_entity(
            Entity(
                classname="env_spark",
                properties={
                    "targetname": spk_name,
                    "origin": spk_org,
                    "Magnitude": "6",
                    "TrailLength": "3",
                    "MaxDelay": "0.25",
                    "spawnflags": "128",
                },
            )
        )
    m.vmf.add_entity(
        Entity(
            classname="info_target",
            properties={"targetname": "geothermal_beam_bot", "origin": "1984 -1384 196"},
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="info_target",
            properties={"targetname": "geothermal_beam_top", "origin": "1984 -1384 784"},
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="env_beam",
            properties={
                "targetname": "geothermal_core_beam_cyan",
                "origin": "1984 -1384 480",
                "LightningStart": "geothermal_beam_bot",
                "LightningEnd": "geothermal_beam_top",
                "texture": "sprites/laserbeam.vmt",
                "rendercolor": "80 235 255",
                "renderamt": "255",
                "BoltWidth": "18",
                "NoiseAmplitude": "10",
                "life": "0",
                "spawnflags": "0",
            },
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="point_spotlight",
            properties={
                "targetname": "geothermal_core_spot",
                "origin": "1984 -1384 240",
                "angles": "-90 0 0",
                "rendercolor": "160 245 255",
                "spotlightlength": "640",
                "spotlightwidth": "96",
                "HDRColorScale": "1.0",
                "spawnflags": "2",
            },
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="env_sprite",
            properties={
                "targetname": "geothermal_core_flash",
                "origin": "1984 -1352 352",
                "model": "sprites/glow01.vmt",
                "rendermode": "9",
                "renderamt": "255",
                "rendercolor": "220 250 255",
                "scale": "3.2",
                "GlowProxySize": "12",
                "HDRColorScale": "1.0",
                "spawnflags": "0",
            },
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="light",
            properties={
                "targetname": "geothermal_surge_light",
                "origin": "1984 -1312 352",
                "_light": "255 150 50 950",
                "spawnflags": "1",
            },
        )
    )

    # --- REACTOR SHIELD HOUSE, EAST WING & TURBINE HALL NORTH PARTITION (Y=-352..-320, outdoor areaportals removed!) ---
    _add_walkable_building(
        m,
        1664,
        -512,
        2048,
        -224,
        256,
        400,
        wall_mat="COALMINES/RED_WALL3_MIDDLE",
        roof_mat="METAL/FLOORPLATE01",
        floor_mat="TILE/FLOOR_TILE_007A",
        door_sides=("north", "south"),
        door_width=128,
        door_height=128,
        roof_deck=True,
        label="z4_reactor_shield_house",
    )
    m.add_box(
        (1808, -352, 258),
        (2032, -320, 400),
        material="CONCRETE/COMPUTERWALL005C",
        label="z4_shield_interior_blast_baffle",
    )
    # Opening 1 (Shield House ground pass-through): X=1680..1808, Z=256..384 + lintel 384..400
    m.add_box((1680, -352, 384), (1808, -320, 400), material="CONCRETE/COMPUTERWALL005C", label="z4_hall_part_west_gnd_top")
    # Pier sealing gap between Shield House east wall (2048) and Overhead Bridge (2064)
    m.add_box((2048, -352, 256), (2064, -320, 416), material="METAL/IBEAM001B", label="z4_hall_part_mid_pier")
    m.add_ramp(
        (1664, -224, 256),
        (1824, 128, 416),
        ascend_toward="-y",
        material="METAL/METALSTAIR001A",
        label="z4_shield_roof_ramp_n",
    )
    # Elevated RED Spytech Blast Penthouse & High Overhead Pipe Gallery + Walkable West Reactor Observation Catwalk (Z=416)!
    m.add_box(
        (1824, -392, 416),
        (2064, -312, 640),
        material="COALMINES/RED_WALL3_MIDDLE",
        face_materials={"top": "METAL/METALROOF005A"},
        label="z4_shield_roof_blast_penthouse",
    )
    m.add_box(
        (2064, -416, 464),
        (2496, -288, 640),
        material="CONCRETE/COMPUTERWALL005A",
        face_materials={"top": "METAL/METALROOF005A", "bottom": "METAL/IBEAM001B"},
        label="z4_overhead_spytech_bridge",
    )
    # Opening 2 (West Catwalk upper portal: X=1680..1824, Z=416..576) + Opening 3 (Main Cart Archway: X=2064..2496, Z=256..464)!
    m.add_box((1632, -352, 528), (1664, -320, 832), material="COALMINES/RED_WALL3_MIDDLE", face_materials={"bottom": "TOOLS/TOOLSNODRAW"}, label="z4_hall_part_outer_w")
    m.add_box((1664, -352, 416), (1680, -320, 832), material="COALMINES/RED_WALL3_MIDDLE", label="z4_hall_part_west_hi_l")
    m.add_box((1680, -352, 576), (1824, -320, 832), material="COALMINES/RED_WALL3_MIDDLE", label="z4_hall_part_west_hi_top")
    m.add_box((1824, -352, 640), (2496, -320, 832), material="COALMINES/RED_WALL3_MIDDLE", label="z4_hall_part_center_top")
    m.add_box((1824, -416, 640), (2496, -288, 832), material="TOOLS/TOOLSPLAYERCLIP", label="clip_z4_overhead_gallery")
    # Walkable West Reactor Observation Catwalk (X=1664..1808, Y=-1184..-512, Z=416 -> +96k HU^2 continuous west high-ground!)
    m.add_box(
        (1664, -1184, 400),
        (1808, -512, 416),
        material="METAL/IBEAM001B",
        face_materials={"top": "METAL/FLOORPLATE01"},
        label="z4_west_reactor_catwalk",
    )
    m.add_prop("models/props_trainyard/handrail128.mdl", (1800, -1056, 416), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (1800, -640, 416), angles=(0, 0, 0), solid=0)
    # Containment Portal Bulkhead Arch raised to Z=544..640 so players on the Z=416 West Catwalk walk underneath with 128 HU headroom!
    m.add_box(
        (1664, -832, 544),
        (2496, -768, 640),
        material="COALMINES/RED_WALL3_MIDDLE",
        face_materials={"top": "METAL/METALROOF005A", "bottom": "METAL/IBEAM001B"},
        label="z4_containment_portal_header",
    )
    m.add_box((1664, -832, 256), (1696, -768, 400), material="METAL/IBEAM001B", label="z4_containment_pier_w")
    m.add_box((2448, -832, 256), (2496, -768, 544), material="METAL/IBEAM001B", label="z4_containment_pier_e")
    m.add_box((1664, -832, 640), (2496, -768, 832), material="TOOLS/TOOLSPLAYERCLIP", label="clip_z4_containment_header")

    # East Spytech Turbine Control Wing & Multi-Tiered North-East Balcony (X=2496..2944, Y=-768..128, deck Z=416!)
    # Solid west wall keeps the Y=-352..-320 Turbine Hall partition 100% watertight with Opening 4 (gnd) & Opening 5 (hi)!
    _add_walkable_building(
        m,
        2496,
        -768,
        2944,
        128,
        256,
        400,
        wall_mat="BRICK/WALL028",
        roof_mat="METAL/FLOORPLATE01",
        floor_mat="TILE/FLOOR_TILE_007A",
        door_sides=("south", "north"),
        door_width=144,
        door_height=136,
        roof_deck=True,
        label="z4_east_turbine_wing",
    )
    # Opening 4 (East Wing ground pass-through: X=2640..2800, Z=256..392) & Opening 5 (East Balcony upper archway: X=2592..2848, Z=416..576)!
    m.add_wall_with_opening(
        (2512, -352, 258),
        (2928, -320, 400),
        axis="x",
        opening_center=2720,
        opening_width=160,
        opening_height=134,
        material="BRICK/WALL028",
        label="z4_hall_part_east_gnd",
    )
    m.add_wall_with_opening(
        (2496, -352, 416),
        (2944, -320, 832),
        axis="x",
        opening_center=2720,
        opening_width=256,
        opening_height=160,
        material="BRICK/WALL028",
        label="z4_hall_part_east_hi",
    )
    m.add_box((2944, -352, 528), (2976, -320, 832), material="BRICK/WALL028", face_materials={"bottom": "TOOLS/TOOLSNODRAW"}, label="z4_hall_part_outer_e")
    # 352 HU run x 160 HU rise = 24.4 deg! Ascending -Y cleanly onto East Wing Z=416 balcony (Y=128..480)
    m.add_ramp(
        (2528, 128, 256),
        (2752, 480, 416),
        ascend_toward="-y",
        material="METAL/METALSTAIR001A",
        label="z4_east_balcony_ramp",
    )
    m.add_prop("models/props_trainyard/handrail128.mdl", (2504, -640, 416), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (2504, -448, 416), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (2504, -128, 416), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_spytech/computer_wall.mdl", (2920, -256, 256), angles=(0, 180, 0), solid=6)
    m.add_prop("models/props_spytech/computer_wall02.mdl", (2920, -176, 256), angles=(0, 180, 0), solid=6)
    m.add_prop("models/props_mining/factory_pipe004.mdl", (2784, -32, 372), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_granary/grain_machinery_set2.mdl", (2784, -448, 356), angles=(0, 180, 0), solid=6)

    # ==================================================================
    # SCREENED DUAL-EXIT RED FINALE SPAWN ("Geothermal Stronghold") — UNLOCKS ON CP 2!
    # Tucked in SE Bastion (X=2560..2880, Y=-2176..-1664, Z=256..480) with >= 96 HU spawn spacing,
    # ZERO direct door-to-pit sightline, and 2 independent screened exits (+y Hall & -x Balcony Gallery)!
    # ==================================================================
    red_finale_room = _add_grid_spawn_room(
        m,
        "red",
        mins=(2560, -2176, 256),
        maxs=(2880, -1664, 480),
        exit_face="+y",
        exit_width=192,
        exit_height=160,
        second_exit_face="-x",
        second_exit_width=160,
        wall_material="COALMINES/RED_WALL3_MIDDLE",
        floor_material="TILE/FLOOR_TILE_007A",
        ceiling_material="METAL/IBEAM001B",
        start_disabled=True,
        name_prefix="red_spawn_finale",
    )
    m.vmf.add_entity(
        Entity(
            classname="info_teleport_destination",
            properties={
                "targetname": "red_finale_tp_dest",
                "origin": "2720 -1920 272",
                "angles": "0 90 0",
            },
        )
    )
    _add_gable_roof(
        m,
        2528,
        -2208,
        2912,
        -1632,
        512,
        72,
        ridge_axis="y",
        wall_mat="COALMINES/RED_WALL3_MIDDLE",
        roof_mat="METAL/METALROOF005A",
        overhang=12,
        label="red_finale_gable",
    )
    m.add_box((2512, -2224, 512), (2928, -1616, 832), material="TOOLS/TOOLSPLAYERCLIP", label="clip_red_finale_roof")
    _add_nobuild(m, (2528, -1632, 256), (2912, -1472, 480), "nobuild_red_finale_north")
    _add_nobuild(m, (2368, -2176, 256), (2528, -1664, 480), "nobuild_red_finale_west")

    # Screened East Garrison Baffle Wall & WALKABLE Z=416 East Reactor Balcony Deck (387,000 HU^2 >512 HU off-track!)
    # Links z4_east_turbine_wing (Z=416) seamlessly south into red_reactor_south_balcony_deck (Z=416)!
    m.add_box(
        (2496, -1632, 256),
        (2528, -960, 400),
        material="COALMINES/RED_WALL3_MIDDLE",
        label="red_garrison_screen_wall",
    )
    m.add_box(
        (2496, -1632, 400),
        (2944, -768, 416),
        material="METAL/IBEAM001B",
        face_materials={"top": "METAL/FLOORPLATE01"},
        label="red_garrison_hall_roof",
    )
    m.add_prop("models/props_trainyard/handrail128.mdl", (2504, -1408, 416), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (2504, -1088, 416), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_2fort/miningcrate001.mdl", (2752, -1152, 416), angles=(0, 20, 0), solid=6)
    m.add_prop("models/props_hydro/barrel_crate_half.mdl", (2752, -1408, 416), angles=(0, 35, 0), solid=6)
    m.add_pickup("health_small", (2688, -1280, 416))
    m.add_light((2720, -1280, 376), color="252 224 192 540")
    m.add_prop("models/props_lights/light_fluorescent_basement.mdl", (2720, -1280, 399), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_trainyard/awning001.mdl", (2720, -1630, 396), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/awning001.mdl", (2526, -1920, 448), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_gameplay/sign_gameplay01_witharrow_l.mdl", (2530, -1280, 352), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_gameplay/uniform_locker.mdl", (2856, -1728, 256), angles=(0, 180, 0), solid=6)

    # EXPANDED SOUTH REACTOR OBSERVATION BALCONY (Z=416, Y=-2560..-1536 -> meets red_garrison_hall_roof flush at X=2496!)
    m.add_box(
        (1664, -2560, 400),
        (2496, -1536, 416),
        material="METAL/IBEAM001B",
        face_materials={"top": "METAL/FLOORPLATE01"},
        label="red_reactor_south_balcony_deck",
    )
    # Support columns under South Balcony (leaving wide 256+ HU open under-gallery corridors!)
    for cx in (1824, 2176):
        m.add_box((cx, -1600, 256), (cx + 48, -1552, 400), material="METAL/IBEAM001B", label=f"south_balcony_col_{cx}")
    # West Balcony Ramp (BLU/RED contestable): X=1664..1792, Y=-1536..-1184 (352 run x 160 rise = 24.4 deg!)
    m.add_ramp(
        (1664, -1536, 256),
        (1792, -1184, 416),
        ascend_toward="-y",
        material="METAL/METALSTAIR001A",
        label="z4_balcony_ramp_west",
    )
    # East Balcony Ramp (RED/BLU contestable): X=2240..2400, Y=-1536..-1184 (352 run x 160 rise = 24.4 deg!)
    m.add_ramp(
        (2240, -1536, 256),
        (2400, -1184, 416),
        ascend_toward="-y",
        material="METAL/METALSTAIR001A",
        label="z4_balcony_ramp_east",
    )
    # Upper Tier RED Stronghold Control Booth overlooking the South Balcony (Z=416..592, non-playable roof clipped!)
    _add_walkable_building(
        m,
        1824,
        -2240,
        2432,
        -1920,
        416,
        592,
        wall_mat="COALMINES/RED_WALL3_MIDDLE",
        roof_mat="METAL/METALROOF005A",
        floor_mat="TILE/FLOOR_TILE_007A",
        door_sides=("north", "west", "east"),
        door_width=128,
        door_height=136,
        gable_height=48,
        gable_axis="x",
        label="z4_reactor_control_booth",
    )
    m.add_box((1808, -2256, 608), (2448, -1904, 832), material="TOOLS/TOOLSPLAYERCLIP", label="clip_reactor_booth")
    m.add_prop("models/props_spytech/control_room_console02.mdl", (2048, -2080, 416), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_spytech/control_room_console04.mdl", (2208, -2080, 416), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_powerhouse/emergency_launch_button.mdl", (2128, -1968, 432), angles=(0, 90, 0), solid=0)
    for hx in (1856, 2048, 2240):
        m.add_prop("models/props_trainyard/handrail128.mdl", (hx, -1544, 416), angles=(0, 90, 0), solid=0)

    # LOOP 8 PRESCRIPTION #3 & #6: TALLER, GRANDER ENCLOSED GEOTHERMAL TURBINE HALL (Z=832..896 VAULTED MONITOR ROOF!)
    # Seals the entire Geothermal Finale into its own dedicated compiled area (slashing PVS & largest-area cluster share!)
    # while framing soaring vaulted trusses, clerestory monitor lighting, exposed circulation pipes & asymmetric industrial rooflines!
    m.add_box((1632, -2560, 528), (1664, -352, 832), material="COALMINES/RED_WALL3_MIDDLE", face_materials={"bottom": "TOOLS/TOOLSNODRAW"}, label="z4_hall_wall_west")
    m.add_box((2944, -2560, 528), (2976, -352, 832), material="BRICK/WALL028", face_materials={"bottom": "TOOLS/TOOLSNODRAW"}, label="z4_hall_wall_east")
    # Side aisle roofs (Z=832..864) + raised central monitor lantern (X=1856..2496, Z=832..928) + asymmetric exterior gable!
    m.add_box(
        (1632, -2624, 832),
        (1856, -320, 864),
        material="METAL/METALROOF005A",
        face_materials={"bottom": "METAL/IMETAL001"},
        label="z4_hall_roof_west",
    )
    m.add_box(
        (2496, -2624, 832),
        (2976, -320, 864),
        material="METAL/METALROOF005A",
        face_materials={"bottom": "METAL/IMETAL001"},
        label="z4_hall_roof_east",
    )
    m.add_box((1856, -2624, 832), (1888, -320, 896), material="COALMINES/RED_WALL3_MIDDLE", label="z4_hall_monitor_w")
    m.add_box((2464, -2624, 832), (2496, -320, 896), material="COALMINES/RED_WALL3_MIDDLE", label="z4_hall_monitor_e")
    m.add_box((1888, -2624, 832), (2464, -2560, 896), material="COALMINES/RED_WALL3_MIDDLE", label="z4_hall_monitor_s")
    m.add_box((1888, -352, 832), (2464, -320, 896), material="COALMINES/RED_WALL3_MIDDLE", label="z4_hall_monitor_n")
    m.add_box(
        (1856, -2624, 896),
        (2496, -320, 928),
        material="METAL/METALROOF005A",
        face_materials={"bottom": "METAL/IMETAL001"},
        label="z4_hall_monitor_cap",
    )
    _add_asymmetric_roof(
        m,
        1856,
        -2624,
        2496,
        -320,
        928,
        88,
        ridge_axis="y",
        ridge_bias=0.38,
        wall_mat="COALMINES/RED_WALL3_MIDDLE",
        roof_mat="PL_BARNBLITZ/METALROOF_PANELS001",
        overhang=16,
        label="z4_hall_monitor_gable",
    )
    m.add_box((1632, -2624, 864), (2976, -320, SKY_Z), material="TOOLS/TOOLSPLAYERCLIP", label="clip_z4_hall_roof")

    # Soaring Vaulted Turbine Hall Steel Arch Trusses (Z=768..832), Clerestory Light Panels & Overhead Gantry Crane!
    dome_detail: list[Brush] = []
    for gy in (-2176, -1792, -1440, -1056, -640):
        m.add_box((1664, gy, 768), (2944, gy + 48, 832), material="METAL/IBEAM001B", label=f"reactor_dome_truss_{gy}")
        # Deep steel knee-braces anchoring every truss into the RED turbine hall walls
        dome_detail.append(Brush.box((1664, gy + 8, 608), (1712, gy + 40, 768), material="METAL/IBEAM002"))
        dome_detail.append(Brush.box((2896, gy + 8, 608), (2944, gy + 40, 768), material="METAL/IBEAM002"))
    # Clerestory illuminated monitor strips along inner monitor curbs (warm-cool industrial turbine skylight glow!)
    for my in (-2240, -1728, -1216, -704):
        dome_detail.append(Brush.box((1888, my, 844), (1896, my + 320, 884), material="METAL/IBEAM001B", face_materials={"east": "LIGHTS/FLUORESCENTCOOL001A"}))
        dome_detail.append(Brush.box((2456, my, 844), (2464, my + 320, 884), material="METAL/IBEAM001B", face_materials={"west": "LIGHTS/FLUORESCENTCOOL001A"}))
    # Longitudinal gantry rails & crane hanger anchoring crane_box001 at soaring Z=712!
    for gx in (1856, 2112, 2496):
        dome_detail.append(Brush.box((gx, -2528, 784), (gx + 24, -368, 816), material="METAL/IBEAM001B"))
    dome_detail.append(Brush.box((1976, -1096, 704), (1992, -1080, 816), material="METAL/IBEAM002"))
    add_func_detail(m, dome_detail)
    m.add_prop("models/props_trainyard/crane_box001.mdl", (1984, -1088, 708), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/loading_tower.mdl", (2720, -1888, 862), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_2fort/tank002.mdl", (2864, -1248, 416), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_2fort/spytech_roofbeam03.mdl", (2496, -960, 744), angles=(0, 0, 0), solid=0)
    # Visible Geothermal Turbine Hall Circulation Pipes & Exposed Balcony Machinery!
    m.add_prop("models/props_hydro/2pipe_straight_256.mdl", (1696, -1152, 656), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_hydro/2pipe_straight_256.mdl", (1696, -896, 656), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_hydro/2pipe_straight_256.mdl", (2912, -1152, 656), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_hydro/2pipe_straight_256.mdl", (2912, -896, 656), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_mining/industrial_pipe01_256_01.mdl", (2240, -1472, 656), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_hydro/water_machinery2.mdl", (2864, -992, 416), angles=(0, 180, 0), solid=6)
    m.add_prop("models/props_granary/grain_machinery_set2.mdl", (1744, -2368, 516), angles=(0, 0, 0), solid=6)

    # Zone 4 Cover, Props & Pickups
    for pmdl, porg, pang, psol in (
        ("models/props_c17/concrete_barrier001a.mdl", (2208, -832, 256), (0, 15, 0), 6),
        ("models/props_2fort/miningcrate001.mdl", (2368, -960, 256), (0, 28, 0), 6),
        ("models/props_hydro/water_barrel_cluster3.mdl", (1744, -672, 256), (0, 45, 0), 6),
        ("models/props_2fort/tank001.mdl", (2368, 352, 256), (0, 0, 0), 6),
        ("models/props_trainyard/train_billboard001_sm.mdl", (2492, -1248, 384), (0, 180, 0), 0),
        ("models/props_gameplay/security_fence_section01.mdl", (2128, -1856, 256), (0, 0, 0), 6),
        ("models/props_mining/fence001_reference.mdl", (1840, -504, 416), (0, 90, 0), 6),
        ("models/props_mining/truss006.mdl", (1696, -832, 512), (0, 0, 0), 0),
        ("models/props_mvm/sack_stack_pallet.mdl", (2384, -672, 260), (0, 15, 0), 6),
        ("models/props_vehicles/mining_car_metal.mdl", (2432, -96, 256), (0, 12, 0), 6),
        ("models/props_2fort/oilcan01b.mdl" if False else "models/props_farm/oilcan02.mdl", (1744, -384, 256), (0, 0, 0), 0),
        ("models/props_farm/air_intake.mdl", (2492, -320, 352), (0, 180, 0), 0),
        ("models/props_2fort/corrugated_metal004.mdl", (1668, -960, 352), (0, 0, 0), 0),
        ("models/props_2fort/corrugated_metal005.mdl", (1668, -1088, 352), (0, 0, 0), 0),
        ("models/props_mining/conduit_outdoor384.mdl", (1668, -640, 256), (0, 0, 0), 0),
        ("models/props_2fort/window005.mdl", (2050, -368, 336), (0, 0, 0), 0),
        ("models/props_2fort/window006.mdl", (2494, -512, 336), (0, 180, 0), 0),
        ("models/props_lights/spotlight001a.mdl", (1984, -1424, 512), (35, 90, 0), 0),
        ("models/props_lights/hangingbulb.mdl", (2048, -1728, 396), (0, 0, 0), 0),
    ):
        m.add_prop(pmdl, porg, angles=pang, solid=psol)
    m.add_prop("models/props_gameplay/sign_wood_cap002.mdl", (2490, -1088, 288), angles=(0, 180, 0), solid=0, skin=3)

    m.add_pickup("health_medium", (2656, -64, 256))
    m.add_pickup("ammo_medium", (2688, -448, 256))
    m.add_pickup("health_small", (1728, -368, 416))
    m.add_pickup("health_medium", (1920, -1728, 416))
    m.add_pickup("ammo_full", (2176, -1728, 416))
    m.add_pickup("health_full", (1744, -832, 256))
    m.add_pickup("ammo_medium", (1744, -992, 256))
    m.add_pickup("health_small", (2112, -1728, 256))

    # ==================================================================
    # LAYERED ARCTIC-BALANCED ENVIRONMENTAL LIGHTING (Loop 7: Legs 3 & 4 lifted to 0.72-1.02 Lum, R/B 0.75-1.02!)
    # Crisp glacial blue-white exterior daylight + bright well-lit Conduit & Reactor Dome + vivid CYAN Reactor Core!
    # ==================================================================
    for lx, ly, lz, lcol in (
        # Zone 1 Exterior Bounce Fill
        (-2240, -1984, 240, "222 235 250 480"),
        (-1472, -1408, 240, "224 236 250 460"),
        (-2048, -2432, 96, "202 228 252 440"),
        (-2240, -1280, 224, "215 234 250 440"),
        # Ramp 2B & Glacier Conduit (lifted ~1.7x -> crisp 0.75-0.95 luminance, cool arctic R/B ~0.80-0.90!)
        (0, 544, 560, "185 228 254 660"),
        (0, 832, 584, "240 242 250 680"),
        (272, 640, 544, "250 230 198 580"),
        (192, 1216, 648, "196 230 254 660"),
        (576, 1216, 648, "244 244 252 720"),
        (960, 1088, 648, "200 232 254 680"),
        (1280, 960, 648, "252 232 202 700"),
        (1728, 960, 648, "236 242 252 680"),
        (1984, 736, 648, "196 230 254 660"),
        (832, 1456, 640, "250 232 200 580"),
        (1648, 1408, 608, "232 240 252 640"),
        (1328, 1344, 624, "242 236 226 620"),
        # Recessed Geothermal Core Chamber — UNMISTAKABLE VIVID CYAN CORE GLOW behind the 16-HU slit & open iris!
        (1920, -1336, 168, "85 232 255 520"),
        (2048, -1336, 168, "95 232 255 500"),
        (1984, -1360, 344, "95 230 255 560"),
        (1984, -1432, 288, "80 238 255 480"),
        # Taller Geothermal Turbine Hall Industrial Fill (gently trimmed ~10% to keep hotspots < 1.80 lum!)
        (1984, -640, 624, "255 224 190 980"),
        (2304, -192, 560, "246 238 224 920"),
        (1984, -992, 512, "255 222 188 940"),
        (1984, 32, 560, "234 242 254 880"),
        (2272, -576, 608, "255 226 194 920"),
        (2560, 320, 480, "238 242 250 840"),
        (2720, -1120, 624, "255 224 188 920"),
        (2720, -448, 376, "255 226 192 780"),
        (2720, -128, 376, "252 234 208 780"),
        (1824, -832, 376, "250 232 212 780"),
        (2304, -1088, 376, "254 226 196 840"),
        (2048, -1728, 368, "255 226 190 880"),
        (2304, -1920, 368, "255 226 190 860"),
        (2048, -2368, 368, "255 224 186 860"),
        (1824, -2176, 368, "255 224 186 840"),
        (2048, -1728, 640, "252 232 206 940"),
        (2304, -1728, 640, "252 232 206 940"),
        (2176, -1280, 744, "226 238 254 980"),
        (2176, -640, 744, "226 238 254 940"),
        (2720, -1920, 440, "255 226 192 720"),
        (2720, -1408, 624, "254 226 194 820"),
        (1744, -368, 368, "246 234 216 640"),
    ):
        m.add_light((lx, ly, lz), color=lcol)
        if 640 <= lz <= 700 and ly > 320:
            m.add_prop("models/props_lights/light_fluorescent_basement.mdl", (lx, ly, 703), angles=(0, 0, 0), solid=0)

    # Directed `light_spot` pools guiding players through doorways, arches, flanks & focal landmarks!
    for sx, sy, sz, spitch, syaw, scol in (
        # Zone 1 doorway & gatehouse pools
        (-2664, -2048, 224, -65, 0, "215 232 252 520"),
        (-2864, -1800, 208, -70, 90, "215 232 252 480"),
        (-1936, -1984, 232, -80, 0, "248 228 198 500"),
        (-288, -1152, 400, -75, 180, "250 230 200 520"),
        (-192, -1152, 400, -85, 0, "222 236 252 500"),
        # Zone 2 Snow-Gully, Weather Station & Relay Courtyard pools
        (256, -1392, 392, -78, 270, "222 236 252 480"),
        (864, -2056, 296, -80, 0, "222 236 252 480"),
        (704, -1408, 448, -60, 90, "246 226 198 460"),
        (1456, -1248, 224, -85, 0, "170 222 255 480"),
        (1456, -896, 224, -85, 0, "170 222 255 480"),
        (848, -640, 384, -82, 0, "220 234 252 540"),
        (448, -512, 336, -65, 0, "175 222 255 480"),
        (1344, 304, 336, -65, 270, "250 212 175 480"),
        # Zone 3 Spytech Bulkhead, Portal & Conduit CP 3 pools (brightened for Leg 3 >= 0.72!)
        (640, 128, 392, -80, 180, "222 236 252 680"),
        (0, 352, 456, -75, 90, "165 224 255 760"),
        (272, 352, 376, -75, 90, "248 230 202 640"),
        (664, 1216, 656, -85, 0, "232 240 254 840"),
        (1608, 960, 600, -80, 0, "250 226 196 760"),
        (1984, 544, 600, -80, 270, "170 226 255 820"),
        # Zone 4 Geothermal Reactor Dome & Vivid Cyan Core pools (brightened for Leg 4 >= 0.72!)
        (1984, 256, 544, -75, 270, "234 238 246 720"),
        (2272, -352, 392, -85, 0, "252 230 200 760"),
        (1984, -1344, 580, -90, 0, "95 232 255 680"),
        (1984, -1088, 544, -80, 270, "255 220 176 760"),
        (2720, -1600, 384, -70, 90, "252 222 184 680"),
        (2496, -1920, 440, -70, 180, "252 222 184 680"),
    ):
        _add_spot(m, (sx, sy, sz), pitch=spitch, yaw=syaw, color=scol)

    # ==================================================================
    # VALVE PRODUCTION LAYERS: 132 OVERLAYS + 28 CATENARY ROPES + 28 LIGHT GLOWS
    # ==================================================================
    # 1. Ground & Wall Overlays (`info_overlay`, bound strictly to real world brush faces!)
    ground_overlays: list[tuple[str, tuple[float, float, float], float, float]] = [
        # Zone 1: BLU Yard, Snow Tracks, Snow Patches, Meltwater Gorge, Ramp 1
        ("SIGNS/BOMB_CART_BLUE", (-2496, -1984, 2), 48, 48),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", (-2304, -1984, 2), 96, 48),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY002", (-2048, -1984, 2), 96, 48),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", (-1824, -1984, 2), 80, 48),
        ("OVERLAYS/SNOW_FOOTSTEPS", (-2624, -1872, 2), 40, 56),
        ("OVERLAYS/SNOW_FOOTSTEPS", (-2304, -1824, 2), 48, 64),
        ("OVERLAYS/SNOW_FOOTSTEPS", (-2048, -2144, 2), 48, 64),
        ("OVERLAYS/SNOW_PATCH", (-2432, -2176, 2), 80, 80),
        ("OVERLAYS/SNOW_PATCH", (-1856, -2176, 2), 80, 80),
        ("OVERLAYS/SNOW_PATCH", (-1536, -1824, 0), 80, 80),
        ("OVERLAYS/SNOW_PATCH", (-1344, -1344, 0), 80, 80),
        ("OVERLAYS/FLOOR_STAIN001", (-2624, -2048, 2), 64, 64),
        ("OVERLAYS/FLOOR_STAIN002", (-2144, -1760, 4), 64, 64),
        ("OVERLAYS/GASOLINE01", (-2240, -2128, 2), 56, 56),
        ("OVERLAYS/DRAIN001", (-2400, -1900, 2), 28, 28),
        ("OVERLAYS/DRAIN001", (-1600, -1900, 0), 28, 28),
        ("OVERLAYS/SNOW_FOOTSTEPS", (-2240, -2432, -96), 64, 48),
        ("OVERLAYS/SNOW_FOOTSTEPS", (-1920, -2432, -96), 64, 48),
        ("OVERLAYS/SNOW_PATCH", (-2080, -2464, -96), 72, 72),
        ("OVERLAYS/SNOW_PATCH", (-1664, -2400, -96), 72, 72),
        ("OVERLAYS/DIRTTRACK01A", (-1472, -1728, 0), 48, 96),
        ("OVERLAYS/DIRTTRACK01B", (-1472, -1376, 0), 48, 96),
        ("OVERLAYS/PATCH001", (-1472, -1280, 0), 56, 56),
        ("OVERLAYS/PATCH002", (-1536, -1376, 0), 56, 56),
        # CP 1 Outpost Ridge & Zone 2 Snow-Gully + East Trench + Relay Courtyard
        ("SIGNS/CAPTURE_ZONE", (-192, -1152, 160), 72, 72),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", (-352, -1152, 160), 80, 48),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY002", (64, -1152, 160), 80, 48),
        ("OVERLAYS/SNOW_PATCH", (-384, -992, 160), 72, 72),
        ("OVERLAYS/SNOW_PATCH", (160, -1024, 160), 72, 72),
        ("OVERLAYS/SNOW_FOOTSTEPS", (-48, -960, 160), 48, 64),
        ("OVERLAYS/FLOOR_STAIN003", (-48, -832, 320), 48, 48),
        ("OVERLAYS/SNOW_PATCH", (192, -2176, 64), 80, 80),
        ("OVERLAYS/SNOW_PATCH", (512, -2304, 64), 80, 80),
        ("OVERLAYS/SNOW_PATCH", (640, -2304, 64), 80, 80),
        ("OVERLAYS/SNOW_PATCH", (1216, -2176, 64), 80, 80),
        ("OVERLAYS/SNOW_FOOTSTEPS", (448, -1984, 64), 64, 48),
        ("OVERLAYS/SNOW_FOOTSTEPS", (928, -1984, 64), 64, 48),
        ("OVERLAYS/DIRTTRACK01A", (768, -1984, 64), 96, 48),
        ("OVERLAYS/SNOW_FOOTSTEPS", (1456, -1728, 64), 48, 64),
        ("OVERLAYS/SNOW_FOOTSTEPS", (1456, -1152, 64), 48, 64),
        ("OVERLAYS/SNOW_PATCH", (1456, -768, 64), 64, 64),
        ("OVERLAYS/FLOOR_STAIN001", (704, -1536, 162), 64, 64),
        ("OVERLAYS/FLOOR_STAIN002", (704, -1408, 304), 56, 56),
        ("SIGNS/CAPTURE_ZONE", (848, -640, 160), 72, 72),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", (816, -832, 160), 48, 80),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY002", (880, -384, 160), 48, 80),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", (832, -64, 160), 48, 80),
        ("OVERLAYS/PATCH003", (640, -768, 160), 64, 64),
        ("OVERLAYS/PATCH004", (896, -448, 160), 64, 64),
        ("OVERLAYS/PATCH005", (640, -192, 160), 64, 64),
        ("OVERLAYS/DRAIN001", (640, -512, 160), 28, 28),
        ("OVERLAYS/DRAIN001", (960, -256, 160), 28, 28),
        ("OVERLAYS/GASOLINE01", (1184, -640, 160), 48, 48),
        ("OVERLAYS/FLOOR_STAIN003", (1120, -960, 160), 56, 56),
        ("OVERLAYS/SNOW_PATCH", (1024, 192, 160), 80, 80),
        ("OVERLAYS/SNOW_FOOTSTEPS", (1344, 160, 160), 48, 64),
        ("OVERLAYS/SNOW_FOOTSTEPS", (480, -512, 160), 64, 48),
        # Zone 3: Glacier Portal, Conduit, Lower Pipe Underpass & Upper Duct
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", (192, 128, 224), 96, 48),
        ("OVERLAYS/SNOW_PATCH", (160, 0, 224), 64, 64),
        ("OVERLAYS/DRAIN001", (0, 256, 224), 28, 28),
        ("SIGNS/CAPTURE_ZONE", (704, 1216, 352), 72, 72),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY002", (256, 1216, 352), 96, 48),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", (512, 1216, 352), 96, 48),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY002", (1152, 960, 352), 96, 48),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", (1600, 960, 352), 96, 48),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY002", (1984, 768, 352), 48, 96),
        ("OVERLAYS/FLOOR_STAIN001", (320, 1088, 208), 56, 56),
        ("OVERLAYS/FLOOR_STAIN002", (768, 1088, 208), 56, 56),
        ("OVERLAYS/DRAIN001", (512, 1088, 208), 28, 28),
        ("OVERLAYS/DRAIN001", (1088, 1088, 208), 28, 28),
        ("OVERLAYS/GASOLINE01", (1280, 1088, 208), 48, 48),
        ("OVERLAYS/FLOOR_STAIN003", (-384, 1280, 352), 64, 64),
        ("OVERLAYS/FLOOR_STAIN001", (688, 1456, 480), 48, 48),
        ("OVERLAYS/FLOOR_STAIN002", (448, 1456, 480), 48, 48),
        ("OVERLAYS/PATCH006", (1648, 1344, 352), 64, 64),
        ("OVERLAYS/PATCH007", (1984, 1216, 352), 64, 64),
        # Zone 4: Reactor Amphitheater, Shield House, Balconies & Geothermal Core
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", (1984, 32, 256), 48, 80),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY002", (2272, -320, 256), 48, 88),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY001", (2272, -480, 256), 48, 88),
        ("OVERLAYS/CONCRETE_TRACK_OVERLAY002", (1984, -896, 256), 48, 96),
        ("SIGNS/CAPTURE_ZONE", (1984, -1088, 256), 80, 80),
        ("SIGNS/HAZARD_YELLOW001_STRIP", (1984, -1136, 256), 96, 16),
        ("SIGNS/HAZARD_RED001", (1984, -992, 256), 72, 24),
        ("OVERLAYS/FLOOR_STAIN001", (1856, -704, 256), 64, 64),
        ("OVERLAYS/FLOOR_STAIN002", (2368, -768, 256), 64, 64),
        ("OVERLAYS/FLOOR_STAIN003", (2656, -256, 258), 64, 64),
        ("OVERLAYS/DRAIN001", (1760, -960, 256), 28, 28),
        ("OVERLAYS/DRAIN001", (2304, -1088, 256), 28, 28),
        ("OVERLAYS/GASOLINE01", (2368, -128, 256), 56, 56),
        ("OVERLAYS/PATCH001", (1984, -1664, 416), 64, 64),
        ("OVERLAYS/PATCH002", (2240, -1664, 416), 64, 64),
        ("OVERLAYS/FLOOR_STAIN001", (2112, -1728, 256), 64, 64),
        ("OVERLAYS/FLOOR_STAIN002", (2720, -1280, 256), 64, 64),
        ("OVERLAYS/SNOW_PATCH", (2496, 320, 256), 80, 80),
        ("OVERLAYS/SNOW_PATCH", (1904, 0, 256), 64, 64),
    ]
    for omat, oorg, ohu, ohv in ground_overlays:
        m.add_overlay(omat, oorg, basis_u=(1, 0, 0), basis_v=(0, 1, 0), basis_normal=(0, 0, 1), half_u=ohu, half_v=ohv, strict=True)

    # 2. Wall Directional Arrows, Team Logos, Caution Stripes, Cracks & Snow-Roof Decals (`info_overlay`, strict=True -> 0 dead!)
    wall_overlays: list[tuple[str, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], float, float]] = [
        # +X / -X facing walls (normal=(+/-1,0,0), basis_u=(0,1,0), basis_v=(0,0,1)) — ALL >= 60% single-plane covered!
        ("SIGNS/BLU_WAREHOUSE", (-2688, -2200, 128), (0, 1, 0), (0, 0, 1), (1, 0, 0), 44, 28),
        ("SIGNS/BLUFREIGHT", (-2688, -1892, 128), (0, 1, 0), (0, 0, 1), (1, 0, 0), 44, 28),
        ("SIGNS/ARROW_RT_BLUE", (-1984, -2176, 128), (0, 1, 0), (0, 0, 1), (-1, 0, 0), 32, 24),
        ("SIGNS/CAPTURE_BLUE", (-256, -1376, 288), (0, 1, 0), (0, 0, 1), (-1, 0, 0), 36, 36),
        ("SIGNS/BATTLEMENTS_BLUE", (-256, -936, 288), (0, 1, 0), (0, 0, 1), (-1, 0, 0), 36, 22),
        ("SIGNS/ARROW_RT_BLUE", (432, -368, 256), (0, 1, 0), (0, 0, 1), (1, 0, 0), 32, 24),
        ("SIGNS/BLU_WAREHOUSE", (432, -656, 256), (0, 1, 0), (0, 0, 1), (1, 0, 0), 40, 28),
        ("SIGNS/HAZARD_BLUE001", (672, 128, 452), (0, 1, 0), (0, 0, 1), (1, 0, 0), 48, 20),
        ("SIGNS/BOMB_CART_BLUE", (672, 296, 256), (0, 1, 0), (0, 0, 1), (1, 0, 0), 22, 22),
        ("SIGNS/ARROW_LT_BLUE", (1024, -448, 240), (0, 1, 0), (0, 0, 1), (-1, 0, 0), 32, 24),
        ("SIGNS/HAZARD_YELLOW001_STRIP", (1568, 1248, 448), (0, 1, 0), (0, 0, 1), (-1, 0, 0), 48, 16),
        ("SIGNS/ARROW_RT_BLUE", (1568, 1184, 448), (0, 1, 0), (0, 0, 1), (-1, 0, 0), 32, 24),
        ("SIGNS/ARROW_LT_RED", (1648, 1184, 448), (0, 1, 0), (0, 0, 1), (1, 0, 0), 32, 24),
        ("SIGNS/BATTLEMENTS_RED", (2048, -440, 336), (0, 1, 0), (0, 0, 1), (1, 0, 0), 40, 24),
        ("SIGNS/BOMB_CART_RED", (2496, -128, 352), (0, 1, 0), (0, 0, 1), (-1, 0, 0), 40, 40),
        ("SIGNS/CAPTURE_RED", (2496, -640, 352), (0, 1, 0), (0, 0, 1), (-1, 0, 0), 40, 40),
        ("SIGNS/ARROW_LT_RED", (2496, -1152, 352), (0, 1, 0), (0, 0, 1), (-1, 0, 0), 32, 24),
        ("SIGNS/HAZARD_RED001", (2496, -1408, 352), (0, 1, 0), (0, 0, 1), (-1, 0, 0), 48, 24),
        ("PL_BARNBLITZ/SIGN_LOCKER_ROOM001", (-2720, -2196, 112), (0, 1, 0), (0, 0, 1), (-1, 0, 0), 36, 24),
        ("PL_BARNBLITZ/SIGN_LOCKER_ROOM001", (2560, -1792, 352), (0, 1, 0), (0, 0, 1), (1, 0, 0), 36, 24),
        # +Y / -Y facing walls (normal=(0,+/-1,0), basis_u=(1,0,0), basis_v=(0,0,1))
        ("SIGNS/ARROW_RT_BLUE", (-2112, -1824, 96), (1, 0, 0), (0, 0, 1), (0, -1, 0), 32, 24),
        ("SIGNS/ARROW_LT_BLUE", (24, -896, 268), (1, 0, 0), (0, 0, 1), (0, -1, 0), 22, 16),
        ("SIGNS/ARROW_RT_RED", (1314, -1024, 240), (1, 0, 0), (0, 0, 1), (0, -1, 0), 16, 14),
        ("SIGNS/CAPTURE_RED", (1200, 320, 264), (1, 0, 0), (0, 0, 1), (0, -1, 0), 36, 36),
        ("SIGNS/BATTLEMENTS_RED", (1488, 320, 264), (1, 0, 0), (0, 0, 1), (0, -1, 0), 40, 24),
        ("SIGNS/HAZARD_YELLOW001_STRIP", (0, 320, 480), (1, 0, 0), (0, 0, 1), (0, -1, 0), 96, 16),
        ("SIGNS/BOMB_CART_BLUE", (-176, 320, 336), (1, 0, 0), (0, 0, 1), (0, -1, 0), 40, 40),
        ("SIGNS/HAZARD_YELLOW001_STRIP", (1984, 512, 664), (1, 0, 0), (0, 0, 1), (0, -1, 0), 96, 16),
        ("SIGNS/CAPTURE_RED", (1744, 512, 464), (1, 0, 0), (0, 0, 1), (0, -1, 0), 40, 40),
        ("SIGNS/BOMB_CART_RED", (2192, 512, 464), (1, 0, 0), (0, 0, 1), (0, -1, 0), 36, 36),
        ("SIGNS/HAZARD_RED001", (1984, -312, 528), (1, 0, 0), (0, 0, 1), (0, 1, 0), 64, 24),
        ("SIGNS/HAZARD_YELLOW001_STRIP", (1984, -768, 592), (1, 0, 0), (0, 0, 1), (0, 1, 0), 112, 20),
        ("SIGNS/HAZARD_RED001", (1848, -1184, 352), (1, 0, 0), (0, 0, 1), (0, 1, 0), 32, 32),
        ("SIGNS/HAZARD_RED001", (2120, -1184, 352), (1, 0, 0), (0, 0, 1), (0, 1, 0), 32, 32),
        ("SIGNS/CAPTURE_RED", (2312, -1920, 512), (1, 0, 0), (0, 0, 1), (0, 1, 0), 48, 48),
        ("OVERLAYS/CASTLE_WALL_CRACK01", (-1816, -1824, 80), (1, 0, 0), (0, 0, 1), (0, -1, 0), 36, 36),
        ("OVERLAYS/CASTLE_WALL_CRACK01", (596, -1728, 224), (1, 0, 0), (0, 0, 1), (0, -1, 0), 32, 32),
        ("OVERLAYS/CASTLE_WALL_CRACK01", (1984, -512, 336), (1, 0, 0), (0, 0, 1), (0, -1, 0), 40, 40),
        ("OVERLAYS/CASTLE_WALL_CRACK01", (752, 1536, 560), (1, 0, 0), (0, 0, 1), (0, -1, 0), 28, 28),
        ("OVERLAYS/CASTLE_WALL_CRACK01", (1820, 1536, 448), (1, 0, 0), (0, 0, 1), (0, -1, 0), 32, 32),
        ("PL_BARNBLITZ/SIGN_LOCKER_ROOM001", (1328, 1536, 540), (1, 0, 0), (0, 0, 1), (0, -1, 0), 40, 24),
    ]
    for omat, oorg, obu, obv, obn, ohu, ohv in wall_overlays:
        m.add_overlay(omat, oorg, basis_u=obu, basis_v=obv, basis_normal=obn, half_u=ohu, half_v=ohv, strict=True)

    # 3. Catenary Powerlines, Radio-Dish Guy Wires & Conduit Ceiling Cables (`move_rope` / `keyframe_rope` x 28!)
    for r_start, r_end, r_slack in (
        # Zone 1 BLU Outpost & Snow-Shed overhead powerlines
        ((-2688, -2144, 240), (-1984, -2144, 296), 84),
        ((-2688, -1904, 240), (-1984, -1904, 296), 76),
        ((-1888, -1984, 296), (-1216, -1536, 352), 96),
        ((-1888, -1840, 296), (-1152, -992, 304), 104),
        ((-1216, -1536, 352), (-256, -1312, 440), 112),
        ((-512, -928, 320), (-192, -928, 448), 64),
        # Zone 2 Snow-Gully, Weather Station & Radar Satellite Dish guy wires
        ((-128, -1312, 448), (112, -1392, 480), 64),
        ((544, -1440, 480), (864, -1728, 368), 72),
        ((864, -1728, 368), (864, -2368, 368), 96),
        ((704, -1636, 546), (1024, -1472, 384), 80),
        ((704, -1636, 546), (1184, -896, 320), 108),
        ((816, -1648, 544), (568, -1088, 380), 84),
        ((1264, -64, 512), (1024, -384, 320), 68),
        ((1264, -64, 512), (1344, 320, 384), 76),
        ((1264, -64, 512), (672, 128, 464), 110),
        ((432, -512, 384), (672, -64, 448), 88),
        # Zone 3 Subterranean Glacier Conduit overhead power cable runs
        ((0, 384, 656), (0, 960, 656), 48),
        ((192, 1216, 668), (704, 1216, 668), 44),
        ((704, 1216, 668), (1376, 1216, 668), 52),
        ((960, 960, 668), (1984, 960, 668), 64),
        ((1984, 960, 668), (1984, 576, 668), 40),
        # Zone 4 Reactor Dome high-tension cables & Geothermal Core suspension lines
        ((1984, 512, 608), (1984, -288, 624), 96),
        ((2496, 128, 416), (2496, -288, 624), 72),
        ((1792, -416, 624), (1824, -1472, 640), 104),
        ((2064, -416, 624), (2144, -1472, 640), 104),
        ((1856, -1472, 640), (2112, -1472, 640), 42),
        ((2496, -768, 624), (2720, -1632, 512), 96),
    ):
        m.add_rope(r_start, r_end, slack=r_slack, width=2.2)

    # 4. Lamp & Reactor Core Additive Light Glow Halos (`env_sprite` x 28!)
    for gx, gy, gz, gcol, gscale in (
        (-2664, -2048, 218, "190 225 255", 0.35),
        (-2684, -2192, 168, "255 215 160", 0.30),
        (-1936, -1984, 234, "255 215 160", 0.38),
        (-1472, -1552, 234, "255 215 160", 0.38),
        (-832, -848, 282, "255 210 150", 0.34),
        (-264, -1152, 412, "255 220 165", 0.40),
        (-48, -898, 256, "255 215 160", 0.30),
        (256, -1392, 424, "200 228 255", 0.36),
        (864, -1984, 296, "200 228 255", 0.36),
        (704, -1536, 260, "255 215 165", 0.32),
        (1024, -640, 344, "190 225 255", 0.42),
        (448, -512, 336, "150 215 255", 0.35),
        (1344, 304, 336, "255 185 135", 0.35),
        (640, 128, 392, "190 225 255", 0.38),
        (0, 352, 456, "130 215 255", 0.42),
        (0, 832, 584, "205 230 255", 0.40),
        (576, 1216, 672, "205 230 255", 0.42),
        (704, 1216, 656, "150 220 255", 0.45),
        (1280, 960, 672, "255 210 155", 0.40),
        (1328, 1528, 512, "180 225 255", 0.38),
        (1728, 960, 656, "200 228 255", 0.42),
        (1984, 544, 600, "135 215 255", 0.45),
        (1984, -640, 560, "190 225 255", 0.42),
        (2240, -352, 448, "205 230 255", 0.38),
        (1984, -1360, 344, "90 235 255", 0.78),
        (1984, -1344, 272, "100 230 255", 0.68),
        (1984, -1248, 360, "110 235 255", 0.56),
        (1984, -1184, 464, "95 225 255", 0.45),
        (2720, -1280, 392, "255 205 150", 0.34),
    ):
        m.add_light_glow((gx, gy, gz), color=gcol, scale=gscale)

    # ==================================================================
    # REFLECTIONS (`env_cubemap` x 20), AUDIO (`env_soundscape` x 7 + `ambient_generic` x 8),
    # AND SPECTATOR FRAMING (`info_observer_point` x 7)
    # ==================================================================
    for cm_org in (
        (-2864, -2048, 80),   # BLU Outpost Spawn
        (-2240, -1984, 80),   # BLU Yard
        (-1472, -1600, 80),   # Snowy Canyon Road
        (-832, -1152, 160),   # Ramp 1
        (-192, -1152, 240),   # CP 1 Outpost Ridge
        (256, -1856, 144),    # South Snow-Gully
        (720, -1536, 240),    # Weather Station Interior
        (1456, -1088, 144),   # East Snow-Trench
        (768, -640, 240),     # CP 2 Relay Courtyard
        (1184, -640, 240),    # Relay Pavilion
        (224, -512, 240),     # BLU Forward 1
        (1344, 544, 240),     # RED Initial Spawn
        (192, 128, 304),      # Glacier Portal Staging
        (0, 640, 368),        # Ice-Cavern Ramp 2B
        (704, 1216, 432),     # CP 3 Glacier Conduit
        (1088, 1456, 560),    # Upper Maintenance Duct
        (1792, 960, 432),     # East Tunnel Bend
        (2240, -256, 336),    # Reactor Chicane
        (1984, -1088, 352),   # CP 4 Geothermal Core
        (2720, -1920, 336),   # RED Finale Spawn
    ):
        _add_cubemap(m, cm_org)

    # Authentic TF2 Soundscapes across all environmental zones
    for sx, sy, sz, sc_name, sc_rad in (
        (-2240, -1984, 128, "barnblitz.outside", 1280),
        (-192, -1152, 256, "stormfront.Outside", 1280),
        (720, -1536, 256, "barnblitz.inside", 640),
        (768, -512, 256, "barnblitz.outside", 1280),
        (704, 1216, 448, "stormfront.Underground", 1280),
        (1984, 832, 448, "stormfront.Underground", 1024),
        (1984, -1088, 384, "Hydro.Inside", 1536),
    ):
        _add_soundscape(m, (sx, sy, sz), sc_name, sc_rad)

    # Localized ambient loops (arctic wind outdoors, Spytech server hums in conduit, geothermal turbine roar)
    for ax, ay, az, wav, h, rad in (
        (-2048, -1984, 256, "ambient/wind/wasteland_wind.wav", 6, 1600),
        (512, -1984, 256, "ambient/wind/wind_med1.wav", 6, 1600),
        (1184, -640, 240, "ambient/computer_working.wav", 5, 640),
        (704, 1216, 480, "ambient/computer_tape.wav", 6, 960),
        (1408, 1456, 560, "ambient/computer_working.wav", 6, 800),
        (1984, -1312, 368, "ambient/machines/city_ventpump_loop1.wav", 8, 1400),
        (1984, -1216, 400, "ambient/machines/combine_shield_loop3.wav", 7, 1200),
    ):
        _add_ambient(m, (ax, ay, az), wav, health=h, radius=rad, spawnflags=0)

    # Spectator Observer Cameras (8 unobstructed views: alpine vista + every CP + Glacier Basin + commanding Turbine Hall Finale!)
    _add_observer(m, (-704, -1344, 480), (18, 22, 0), defaultwelcome=True)   # 1. Establishing vista: Outpost Ridge & Alpine Valley
    _add_observer(m, (-2496, -2176, 224), (16, 25, 0))                       # 2. BLU Outpost Snow-Shed Launch
    _add_observer(m, (-560, -1344, 384), (16, 22, 0))                        # 3. CP 1 Outpost Ridge Gatehouse & Clear Sign
    _add_observer(m, (480, -2240, 272), (10, 32, 0))                         # 4. South Snow-Gully, Glacier Basin Vista & 3D Skybox Peaks
    _add_observer(m, (576, -1248, 544), (16, 52, 0))                         # 5. Mid Cam: Alpine Basin Vista, Stepped Lodges, Relay Yard & Satellite Dish
    _add_observer(m, (192, 1088, 560), (14, 12, 0))                          # 6. CP 3 Subterranean Glacier Conduit
    _add_observer(m, (1824, 320, 520), (18, -68, 0))                         # 7. Zone 4 Turbine Hall Approach & NE Staging Reveal
    _add_observer(m, (2448, -1088, 688), (27, -146, 0))                      # 8. Finale Cam: High 3/4 Geothermal Turbine Hall, Cyan Core, Iris Shutters & Pipes

    # ==================================================================
    # 4-POINT VALVE-SCALE PAYLOAD SYSTEM (LOOP 7: OFF-AXIS DIAGONAL GLACIER BENDS <= 58% AXIS-ALIGNED!)
    # 5 Elevation Tiers: Z=0 -> 160 -> 64 -> 160 -> 224 -> 352 -> 256!
    # ==================================================================
    path_points = [
        (-2432, -1984, 0),    # 0: Start in BLU Snowbound Logistics Outpost (+X)
        (-1824, -1984, 0),    # 1: Clear BLU Snow-Shed Gate straight (+X)
        (-1360, -1696, 0),    # 2: Diagonal NE sweep (31.8 deg!) hugging Spur West Glacier Cliff
        (-1552, -1312, 0),    # 3: Diagonal NW bend (26.6 deg off N!) across alpine canyon
        (-1312, -1152, 0),    # 4: Diagonal NE turn (33.7 deg!) aligning into Ramp 1
        (-1216, -1152, 0),    # 5: Ramp 1 smooth parabolic easing apron start (Z=0)
        (-1152, -1152, 4),    # 6: Ramp 1 ease seg 1 (64 HU, 1:16)
        (-1088, -1152, 12),   # 7: Ramp 1 ease seg 2 (64 HU, 1:8)
        (-1024, -1152, 24),   # 8: Ramp 1 ease seg 3 (64 HU, 3:16)
        (-960, -1152, 40),    # 9: Ramp 1 ease seg 4 (64 HU, 1:4)
        (-576, -1152, 152),   # 10: Ramp 1 main climb end (384 HU, 16.3 deg)
        (-512, -1152, 160),   # 11: Ramp 1 crest easing (64 HU, 1:8 -> Z=160)
        (-192, -1152, 160),   # 12: CP 1 — Outpost Ridge
        (256, -1152, 160),    # 8: Turn -Y around Outpost Watch-Lodge
        (256, -1344, 160),    # 9: Ramp 1B descent foot (Z=160; 192 HU flat landing)
        (256, -1728, 64),     # 10: South Snow-Gully floor (Z=64; 384x96 = -1:4.0)
        (256, -1872, 64),     # 11: 144 HU straight landing off Ramp 1B
        (640, -2144, 64),     # 12: Diagonal SE sweep (-35.3 deg!) into panoramic Snow-Gully
        (1152, -1952, 64),    # 13: Diagonal NE bend (+20.6 deg!) under South Gully Bridge
        (1152, -1792, 64),    # 14: Ramp 1C climb foot (Z=64; 160 HU straight entry)
        (1152, -1408, 160),   # 15: Relay Courtyard crest (Z=160; 384x96 = +1:4.0)
        (1152, -1248, 160),   # 16: 160 HU straight landing off Ramp 1C
        (768, -1024, 160),    # 17: Diagonal NW Glacier-Wall Bend (30.3 deg!) past Weather Station & Booth
        (848, -640, 160),     # 18: CP 2 — Relay Courtyard (11.8 deg off N curve!)
        (896, -256, 160),     # 19: Gentle NE alpine curve (7.1 deg off N!) past Radar Pavilion
        (768, 128, 160),      # 20: Diagonal NW sweep (18.4 deg off N!) toward Glacier Portal
        (608, 128, 160),      # 21: Ramp 2A climb foot (Z=160; 160 HU straight through bulkhead)
        (352, 128, 224),      # 22: Glacier Portal Staging (Z=224; 256x64 = +1:4.0)
        (0, 128, 224),        # 23: Turn +Y into Ice-Cavern Tunnel Portal
        (0, 384, 224),        # 24: Ramp 2B climb foot (Z=224; 256 HU flat landing)
        (0, 896, 352),        # 25: Glacier Conduit crest (Z=352; 512x128 = +1:4.0)
        (0, 1216, 352),       # 26: Turn +X inside Glacier Conduit (320 HU flat landing)
        (704, 1216, 352),     # 27: CP 3 — Glacier Conduit
        (960, 1216, 352),     # 28: Enter Spytech Diagonal Conduit Bend
        (1440, 960, 352),     # 29: Diagonal SE Spytech Conduit (28.1 deg!)
        (1984, 960, 352),     # 30: Turn -Y inside East Tunnel Bend
        (1984, 512, 352),     # 31: Exit Tunnel South Portal -> Ramp 3 foot (Z=352)
        (1984, 128, 256),     # 32: Reactor Amphitheater floor (Z=256; 384x96 = -1:4.0)
        (1984, 0, 256),       # 33: 128 HU straight landing off Ramp 3
        (2272, -192, 256),    # 34: Diagonal SE sweep (-33.7 deg!) around Reactor Shield House
        (2272, -544, 256),    # 35: Pass under Overhead Spytech Catwalk
        (1984, -768, 256),    # 36: Diagonal SW final bend (-37.9 deg!) into Reactor Core sightline
        (1984, -1088, 256),   # 37: CP 4 — Geothermal Core (320 HU straight final push!)
    ]
    checkpoints = [
        (12, "Outpost Ridge"),
        (23, "Relay Courtyard"),
        (32, "Glacier Conduit"),
        (42, "Geothermal Core"),
    ]
    pl_info = m.add_payload_system(
        path_points=path_points,
        checkpoints=checkpoints,
        cart_style="bomb",
        railbed_material="CONCRETE/CONCRETEFLOOR003",
        timer_length=420,
        setup_length=60,
        time_bonus_per_cap=150,
        max_speed=100.0,
    )

    # ==================================================================
    # KINETIC CHECKPOINT CAPTURE PAYOFFS (CP 1, CP 2, CP 3):
    # Signal beacon swaps (RED -> BLU) + sky spotlights + power beams + retracting/rotating
    # machinery + staggered steam/spark bursts + verified TF2 industrial klaxon audio!
    # ==================================================================
    # --- CP 1 (Outpost Ridge): Beacon swap + spotlight + retracting archway blast shutters + rising signal mast + steam/sparks + klaxon ---
    for sp_name, sp_org, sp_col, sp_scale, sp_on in (
        ("cp1_beacon_red", "-278 -1152 464", "255 85 45", "0.65", "1"),
        ("cp1_beacon_blu", "-278 -1152 464", "60 195 255", "0.90", "0"),
        ("cp1_beacon_blu_east", "-124 -1152 464", "60 195 255", "0.85", "0"),
        ("cp2_beacon_red", "1010 -640 520", "255 80 40", "0.75", "1"),
        ("cp2_beacon_blu", "1010 -640 520", "60 195 255", "1.00", "0"),
        ("cp2_radar_beacon_blu", "1264 -64 520", "75 215 255", "1.15", "0"),
        ("cp3_beacon_red", "704 1216 656", "255 80 40", "0.75", "1"),
        ("cp3_beacon_blu", "704 1216 656", "60 205 255", "1.00", "0"),
        ("cp3_bulkhead_beacon_blu", "1560 960 620", "60 215 255", "0.95", "0"),
    ):
        m.vmf.add_entity(
            Entity(
                classname="env_sprite",
                properties={
                    "targetname": sp_name,
                    "origin": sp_org,
                    "model": "sprites/glow01.vmt",
                    "rendermode": "9",
                    "renderamt": "255",
                    "rendercolor": sp_col,
                    "scale": sp_scale,
                    "GlowProxySize": "10",
                    "HDRColorScale": "0.9",
                    "spawnflags": sp_on,
                },
            )
        )
    for spot_name, spot_org, spot_ang, spot_col, spot_len, spot_w in (
        ("cp1_spot_blu", "-260 -1152 476", "-50 180 0", "80 195 255", "512", "48"),
        ("cp2_spot_blu", "1264 -64 480", "-28 140 0", "80 205 255", "768", "64"),
        ("cp3_spot_blu", "704 1216 668", "25 0 0", "80 210 255", "640", "56"),
    ):
        m.vmf.add_entity(
            Entity(
                classname="point_spotlight",
                properties={
                    "targetname": spot_name,
                    "origin": spot_org,
                    "angles": spot_ang,
                    "rendercolor": spot_col,
                    "spotlightlength": spot_len,
                    "spotlightwidth": spot_w,
                    "HDRColorScale": "0.9",
                    "spawnflags": "2",
                },
            )
        )
    for mv_name, mv_mins, mv_maxs, mv_dir, mv_dist, mv_spd, mv_mat in (
        ("cp1_gate_shutter_l", (-200, -1272, 384), (-184, -1152, 414), "0 270 0", "96", "120", "SIGNS/HAZARD_YELLOW001"),
        ("cp1_gate_shutter_r", (-200, -1152, 384), (-184, -1032, 414), "0 90 0", "96", "120", "SIGNS/HAZARD_YELLOW001"),
        ("cp1_relay_mast", (-220, -1048, 496), (-204, -1032, 572), "-90 0 0", "88", "110", "METAL/IBEAM001B"),
        ("cp2_relay_fin", (1002, -648, 424), (1018, -632, 508), "-90 0 0", "88", "110", "METAL/IBEAM001B"),
        ("cp3_bulkhead_shutter", (1596, 844, 568), (1620, 1076, 606), "-90 0 0", "64", "96", "SIGNS/HAZARD_YELLOW001"),
    ):
        m.vmf.add_entity(
            Entity(
                classname="func_movelinear",
                properties={
                    "targetname": mv_name,
                    "movedir": mv_dir,
                    "movedistance": mv_dist,
                    "speed": mv_spd,
                    "startposition": "0",
                    "blockdamage": "0",
                    "spawnflags": "8",
                },
                brushes=[Brush.box(mv_mins, mv_maxs, material=mv_mat, label=mv_name)],
            )
        )
    # CP 2 rotating radar beacon armature atop pedestal rim (spins up on CP 2 capture!)
    m.vmf.add_entity(
        Entity(
            classname="func_rotating",
            properties={
                "targetname": "cp2_beacon_spinner",
                "origin": "1264 -64 396",
                "maxspeed": "110",
                "fanfriction": "20",
                "spawnflags": "64",
            },
            brushes=[
                Brush.box((1216, -72, 390), (1312, -56, 402), material="SIGNS/HAZARD_YELLOW001", label="cp2_beacon_spinner_arm"),
            ],
        )
    )
    # CP 2 & CP 3 telemetry power beams lighting up toward the next objective!
    for tgt_name, tgt_org in (
        ("cp2_beam_start", "1010 -640 512"),
        ("cp2_beam_end", "1264 -64 464"),
        ("cp3_beam_start", "704 1216 660"),
        ("cp3_beam_end", "1564 960 620"),
    ):
        m.vmf.add_entity(Entity(classname="info_target", properties={"targetname": tgt_name, "origin": tgt_org}))
    for bm_name, bm_org, bm_s, bm_e, bm_col, bm_w, bm_noise in (
        ("cp2_relay_beam", "1136 -352 488", "cp2_beam_start", "cp2_beam_end", "70 215 255", "8", "4"),
        ("cp3_conduit_beam", "1134 1088 640", "cp3_beam_start", "cp3_beam_end", "80 215 255", "7", "6"),
    ):
        m.vmf.add_entity(
            Entity(
                classname="env_beam",
                properties={
                    "targetname": bm_name,
                    "origin": bm_org,
                    "LightningStart": bm_s,
                    "LightningEnd": bm_e,
                    "texture": "sprites/laserbeam.vmt",
                    "rendercolor": bm_col,
                    "renderamt": "240",
                    "BoltWidth": bm_w,
                    "NoiseAmplitude": bm_noise,
                    "life": "0",
                    "spawnflags": "0",
                },
            )
        )
    for st_name, st_org, st_ang, st_len in (
        ("cp1_steam_l", "-264 -1296 412", "-35 180 0", "140"),
        ("cp1_steam_r", "-264 -1008 412", "-35 180 0", "140"),
        ("cp2_steam_1", "1008 -640 384", "-45 180 0", "160"),
        ("cp2_steam_2", "1168 -140 384", "-45 225 0", "160"),
        ("cp3_steam_1", "704 1344 592", "45 270 0", "150"),
        ("cp3_steam_2", "1152 1184 592", "45 180 0", "150"),
        ("cp3_steam_3", "1560 1080 560", "35 180 0", "150"),
    ):
        m.vmf.add_entity(
            Entity(
                classname="env_steam",
                properties={
                    "targetname": st_name,
                    "origin": st_org,
                    "angles": st_ang,
                    "InitialState": "0",
                    "Type": "0",
                    "SpreadSpeed": "24",
                    "Speed": "185",
                    "StartSize": "12",
                    "EndSize": "40",
                    "Rate": "32",
                    "JetLength": st_len,
                    "rendercolor": "210 238 255",
                    "renderamt": "210",
                },
            )
        )
    for sk_name, sk_org in (
        ("cp1_spark_l", "-264 -1272 404"),
        ("cp1_spark_r", "-264 -1032 404"),
        ("cp2_spark_1", "1008 -640 480"),
        ("cp2_spark_2", "1264 -144 384"),
        ("cp3_spark_1", "704 1216 648"),
        ("cp3_spark_2", "1560 960 604"),
    ):
        m.vmf.add_entity(
            Entity(
                classname="env_spark",
                properties={
                    "targetname": sk_name,
                    "origin": sk_org,
                    "Magnitude": "4",
                    "TrailLength": "2",
                    "MaxDelay": "0.35",
                    "spawnflags": "128",
                },
            )
        )
    m.vmf.add_entity(
        Entity(
            classname="env_shake",
            properties={
                "targetname": "cp3_shake",
                "origin": "704 1216 448",
                "amplitude": "5",
                "radius": "1800",
                "duration": "2.0",
                "frequency": "30",
            },
        )
    )
    _add_ambient(m, (-192, -1152, 320), "mvm/mvm_cpoint_klaxon.wav", targetname="cp1_sfx_klaxon", health=10, radius=2400, spawnflags=49)
    _add_ambient(m, (-192, -1152, 420), "misc/doomsday_cap_open_start.wav", targetname="cp1_sfx_mech", health=10, radius=2000, spawnflags=49)
    _add_ambient(m, (848, -640, 320), "ambient/alarms/klaxon1.wav", targetname="cp2_sfx_klaxon", health=10, radius=2800, spawnflags=49)
    _add_ambient(m, (1264, -64, 400), "misc/doomsday_cap_open_start.wav", targetname="cp2_sfx_mech", health=10, radius=2400, spawnflags=49)
    _add_ambient(m, (704, 1216, 520), "ambient/alarms/doomsday_lift_alarm.wav", targetname="cp3_sfx_klaxon", health=10, radius=2800, spawnflags=49)
    _add_ambient(m, (1568, 960, 520), "misc/doomsday_cap_open_start.wav", targetname="cp3_sfx_mech", health=10, radius=2400, spawnflags=49)

    cp1_relay = Entity(classname="logic_relay", properties={"targetname": "cp1_cap_relay", "origin": "-192 -1152 384", "StartDisabled": "0"})
    cp1_relay.add_connection("OnTrigger", "cp1_beacon_red", "HideSprite", delay=0.0, refire=1)
    cp1_relay.add_connection("OnTrigger", "cp1_beacon_blu", "ShowSprite", delay=0.0, refire=1)
    cp1_relay.add_connection("OnTrigger", "cp1_beacon_blu_east", "ShowSprite", delay=0.0, refire=1)
    cp1_relay.add_connection("OnTrigger", "cp1_spot_blu", "LightOn", delay=0.0, refire=1)
    cp1_relay.add_connection("OnTrigger", "cp1_gate_shutter_l", "Open", delay=0.0, refire=1)
    cp1_relay.add_connection("OnTrigger", "cp1_gate_shutter_r", "Open", delay=0.0, refire=1)
    cp1_relay.add_connection("OnTrigger", "cp1_relay_mast", "Open", delay=0.10, refire=1)
    cp1_relay.add_connection("OnTrigger", "cp1_steam_l", "TurnOn", delay=0.0, refire=1)
    cp1_relay.add_connection("OnTrigger", "cp1_steam_r", "TurnOn", delay=0.0, refire=1)
    cp1_relay.add_connection("OnTrigger", "cp1_steam_l", "TurnOff", delay=3.5, refire=1)
    cp1_relay.add_connection("OnTrigger", "cp1_steam_r", "TurnOff", delay=3.5, refire=1)
    cp1_relay.add_connection("OnTrigger", "cp1_spark_l", "StartSpark", delay=0.0, refire=1)
    cp1_relay.add_connection("OnTrigger", "cp1_spark_r", "StartSpark", delay=0.0, refire=1)
    cp1_relay.add_connection("OnTrigger", "cp1_spark_l", "StopSpark", delay=3.0, refire=1)
    cp1_relay.add_connection("OnTrigger", "cp1_spark_r", "StopSpark", delay=3.0, refire=1)
    cp1_relay.add_connection("OnTrigger", "cp1_sfx_klaxon", "PlaySound", delay=0.0, refire=1)
    cp1_relay.add_connection("OnTrigger", "cp1_sfx_mech", "PlaySound", delay=0.15, refire=1)
    m.vmf.add_entity(cp1_relay)

    cp2_relay = Entity(classname="logic_relay", properties={"targetname": "cp2_cap_relay", "origin": "848 -640 384", "StartDisabled": "0"})
    cp2_relay.add_connection("OnTrigger", "cp2_beacon_red", "HideSprite", delay=0.0, refire=1)
    cp2_relay.add_connection("OnTrigger", "cp2_beacon_blu", "ShowSprite", delay=0.0, refire=1)
    cp2_relay.add_connection("OnTrigger", "cp2_radar_beacon_blu", "ShowSprite", delay=0.10, refire=1)
    cp2_relay.add_connection("OnTrigger", "cp2_spot_blu", "LightOn", delay=0.10, refire=1)
    cp2_relay.add_connection("OnTrigger", "cp2_relay_fin", "Open", delay=0.0, refire=1)
    cp2_relay.add_connection("OnTrigger", "cp2_beacon_spinner", "Start", delay=0.0, refire=1)
    cp2_relay.add_connection("OnTrigger", "cp2_relay_beam", "TurnOn", delay=0.15, refire=1)
    cp2_relay.add_connection("OnTrigger", "cp2_steam_1", "TurnOn", delay=0.0, refire=1)
    cp2_relay.add_connection("OnTrigger", "cp2_steam_2", "TurnOn", delay=0.20, refire=1)
    cp2_relay.add_connection("OnTrigger", "cp2_steam_1", "TurnOff", delay=4.0, refire=1)
    cp2_relay.add_connection("OnTrigger", "cp2_steam_2", "TurnOff", delay=4.0, refire=1)
    cp2_relay.add_connection("OnTrigger", "cp2_spark_1", "StartSpark", delay=0.0, refire=1)
    cp2_relay.add_connection("OnTrigger", "cp2_spark_2", "StartSpark", delay=0.15, refire=1)
    cp2_relay.add_connection("OnTrigger", "cp2_spark_1", "StopSpark", delay=3.5, refire=1)
    cp2_relay.add_connection("OnTrigger", "cp2_spark_2", "StopSpark", delay=3.5, refire=1)
    cp2_relay.add_connection("OnTrigger", "cp2_sfx_klaxon", "PlaySound", delay=0.0, refire=1)
    cp2_relay.add_connection("OnTrigger", "cp2_sfx_klaxon", "PlaySound", delay=0.80, refire=1)
    cp2_relay.add_connection("OnTrigger", "cp2_sfx_mech", "PlaySound", delay=0.15, refire=1)
    m.vmf.add_entity(cp2_relay)

    cp3_relay = Entity(classname="logic_relay", properties={"targetname": "cp3_cap_relay", "origin": "704 1216 544", "StartDisabled": "0"})
    cp3_relay.add_connection("OnTrigger", "cp3_beacon_red", "HideSprite", delay=0.0, refire=1)
    cp3_relay.add_connection("OnTrigger", "cp3_beacon_blu", "ShowSprite", delay=0.0, refire=1)
    cp3_relay.add_connection("OnTrigger", "cp3_bulkhead_beacon_blu", "ShowSprite", delay=0.25, refire=1)
    cp3_relay.add_connection("OnTrigger", "cp3_spot_blu", "LightOn", delay=0.0, refire=1)
    cp3_relay.add_connection("OnTrigger", "cp3_conduit_beam", "TurnOn", delay=0.10, refire=1)
    cp3_relay.add_connection("OnTrigger", "cp3_bulkhead_shutter", "Open", delay=0.0, refire=1)
    cp3_relay.add_connection("OnTrigger", "cp3_steam_1", "TurnOn", delay=0.0, refire=1)
    cp3_relay.add_connection("OnTrigger", "cp3_steam_2", "TurnOn", delay=0.30, refire=1)
    cp3_relay.add_connection("OnTrigger", "cp3_steam_3", "TurnOn", delay=0.60, refire=1)
    cp3_relay.add_connection("OnTrigger", "cp3_steam_1", "TurnOff", delay=4.0, refire=1)
    cp3_relay.add_connection("OnTrigger", "cp3_steam_2", "TurnOff", delay=4.0, refire=1)
    cp3_relay.add_connection("OnTrigger", "cp3_steam_3", "TurnOff", delay=4.0, refire=1)
    cp3_relay.add_connection("OnTrigger", "cp3_spark_1", "StartSpark", delay=0.0, refire=1)
    cp3_relay.add_connection("OnTrigger", "cp3_spark_2", "StartSpark", delay=0.20, refire=1)
    cp3_relay.add_connection("OnTrigger", "cp3_spark_1", "StopSpark", delay=3.5, refire=1)
    cp3_relay.add_connection("OnTrigger", "cp3_spark_2", "StopSpark", delay=3.5, refire=1)
    cp3_relay.add_connection("OnTrigger", "cp3_shake", "StartShake", delay=0.0, refire=1)
    cp3_relay.add_connection("OnTrigger", "cp3_sfx_klaxon", "PlaySound", delay=0.0, refire=1)
    cp3_relay.add_connection("OnTrigger", "cp3_sfx_mech", "PlaySound", delay=0.15, refire=1)
    m.vmf.add_entity(cp3_relay)

    # ==================================================================
    # VALVE-SPEC SHARED FLIPPING MID SPAWN (`pl_upward` pattern!), 60s SETUP & 1.5s FINALE CLIMAX WIRING
    # ==================================================================
    final_path_node = pl_info["path_nodes"][-1] if isinstance(pl_info, dict) and "path_nodes" in pl_info else ""
    vmf = m.build()
    if not final_path_node:
        for ent in vmf.entities:
            if ent.classname == "path_track" and not ent.properties.get("target"):
                final_path_node = ent.properties.get("targetname", "")

    for ent in vmf.entities:
        tn = ent.properties.get("targetname")
        if ent.classname == "team_round_timer" and tn == "pl_round_timer":
            # Unlock & open BOTH initial BLU spawn exits at 60s setup finish!
            ent.add_connection("OnSetupFinished", blu_init_room["door_trigger"], "Enable", refire=1)
            ent.add_connection("OnSetupFinished", blu_init_room["door"], "Open", refire=1)
            ent.add_connection("OnSetupFinished", blu_init_room["door2_trigger"], "Enable", refire=1)
            ent.add_connection("OnSetupFinished", blu_init_room["door2"], "Open", refire=1)
        elif ent.classname == "team_control_point" and tn == "pl_cp_1":
            ent.add_connection("OnCapTeam2", "cp1_cap_relay", "Trigger", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "3", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetRedTeamRespawnWaveTime", "5", refire=1)
        elif ent.classname == "team_control_point" and tn == "pl_cp_2":
            ent.add_connection("OnCapTeam2", "cp2_cap_relay", "Trigger", refire=1)
            # BLU advances Outpost -> Relay Forward Base
            ent.add_connection("OnCapTeam2", blu_init_room["spawns"], "Disable", refire=1)
            for key in ("spawns", "respawnroom", "visualizer", "door_trigger"):
                if blu_fwd1_room.get(key):
                    ent.add_connection("OnCapTeam2", blu_fwd1_room[key], "Enable", refire=1)
            # RED falls back Relay Garrison -> Shared Conduit Mid Spawn (RED owns Stage 3 -> 0.40x walk ratio!)
            ent.add_connection("OnCapTeam2", red_init_room["spawns"], "Disable", refire=1)
            ent.add_connection("OnCapTeam2", red_init_room["door_trigger"], "Disable", refire=1)
            ent.add_connection("OnCapTeam2", red_init_room["door"], "Close", refire=1)
            ent.add_connection("OnCapTeam2", "red_init_evict_tp", "Enable", delay=0.0, refire=1)
            ent.add_connection("OnCapTeam2", "red_init_evict_tp", "Disable", delay=1.0, refire=1)
            for key in ("spawns", "respawnroom", "visualizer", "door_trigger", "resupply"):
                if mid_conduit_room.get(key):
                    ent.add_connection("OnCapTeam2", mid_conduit_room[key], "Enable", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "3", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetRedTeamRespawnWaveTime", "6", refire=1)
        elif ent.classname == "team_control_point" and tn == "pl_cp_3":
            ent.add_connection("OnCapTeam2", "cp3_cap_relay", "Trigger", refire=1)
            # Shared Conduit Mid Spawn FLIPS from RED -> BLU (`pl_upward` single-visualizer SetTeam 3 pattern!)
            ent.add_connection("OnCapTeam2", blu_fwd1_room["spawns"], "Disable", refire=1)
            ent.add_connection("OnCapTeam2", mid_conduit_room["spawns"], "Disable", refire=1)
            ent.add_connection("OnCapTeam2", mid_conduit_room["door_trigger"], "Disable", refire=1)
            ent.add_connection("OnCapTeam2", mid_conduit_room["resupply"], "Disable", refire=1)
            ent.add_connection("OnCapTeam2", mid_conduit_room["respawnroom"], "SetTeam", "3", refire=1)
            ent.add_connection("OnCapTeam2", mid_conduit_room["visualizer"], "SetTeam", "3", refire=1)
            ent.add_connection("OnCapTeam2", mid_conduit_room["blu_spawns"], "Enable", refire=1)
            ent.add_connection("OnCapTeam2", mid_conduit_room["blu_door_trigger"], "Enable", refire=1)
            ent.add_connection("OnCapTeam2", mid_conduit_room["blu_resupply"], "Enable", refire=1)
            # Evict any RED players in Conduit Mid Spawn -> Dual-Exit Geothermal Stronghold (0.33x walk ratio!)
            ent.add_connection("OnCapTeam2", mid_conduit_room["evict_tp"], "Enable", delay=0.0, refire=1)
            ent.add_connection("OnCapTeam2", mid_conduit_room["evict_tp"], "Disable", delay=1.0, refire=1)
            for key in ("spawns", "respawnroom", "visualizer", "visualizer2", "door_trigger", "door2_trigger"):
                if red_finale_room.get(key):
                    ent.add_connection("OnCapTeam2", red_finale_room[key], "Enable", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "2", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetRedTeamRespawnWaveTime", "7", refire=1)
        elif ent.classname == "path_track" and tn == final_path_node:
            # LOOP 8 FIX #6: Pause round timer at 0.0s, delay CaptureCurrentCP to 0.90s (100% of 0.692s shutter & 0.687s louver
            # travel completes visibly with > 0.20s spare margin BEFORE cap!), and fire RoundWin at 1.25s!
            new_conns = []
            for conn in ent.connections:
                if conn.input_name == "CaptureCurrentCP":
                    new_conns.append(replace(conn, delay=0.90))
                elif conn.input_name == "RoundWin":
                    new_conns.append(replace(conn, delay=1.25))
                else:
                    new_conns.append(conn)
            ent.connections = new_conns
            ent.add_connection("OnPass", "pl_round_timer", "Pause", delay=0.0, refire=1)
            ent.add_connection("OnPass", "pl_geothermal_meltdown", "Trigger", delay=0.0, refire=1)

    # Promote non-sealing sloped/angled/decorative world brushes (pitched roofs, snow slopes,
    # ramps, stairs, octagonal pedestals, trusses, skyline houses) to func_detail so VVIS runs
    # cleanly and fast without needing interior TOOLSSKYBOX VIS curtains!
    _detail_suffixes = (
        "_slope_w", "_slope_e", "_slope_s", "_slope_n",
        "_ridge_crest", "_ridge_spine", "_snowbank", "_snowslope",
        "_gable_w", "_gable_e", "_gable_s", "_gable_n",
        "_saltbox_s", "_saltbox_n",
        "_roof_w", "_roof_e", "_roof_s", "_roof_n",
    )
    _detail_prefixes = (
        "vista_west_radar_crag_", "vista_sw_buttress_", "vista_se_buttress_", "vista_terrace_e_",
        "ramp1_cart_", "ramp1_north_flank", "ramp1_north_shed_pitch", "ramp1_south_flank",
        "ramp1b_gully_descent", "ramp1b_west_snow_flank",
        "ramp2a_portal_climb", "ramp2_main_cart", "ramp2_east_maint_flank", "ramp3_reactor_descent",
        "z1_gorge_ramp_", "z1_shed_roof_ramp", "cp1_lodge_ramp_", "z2_undercroft_ramp_",
        "z2_trench_canopy_", "z2_trench_ramp_north", "z2_weather_ramp_", "cp2_pavilion_ramp_north",
        "underpass_stair_", "tunnel_duct_ramp_", "z4_coolant_stair_",
        "z4_shield_roof_ramp_n", "z4_east_balcony_ramp", "z4_balcony_ramp_",
        "cp2_radar_pedestal_oct", "tunnel_chicane_server_pillar", "chamber_flank_",
        "geothermal_reactor_column", "reactor_dome_truss_", "south_balcony_col_",
        "z2_undercroft_pier_", "z2_gully_trestle_", "skyline_",
    )
    kept_world: list[Brush] = []
    promoted_detail: list[Brush] = []
    for br in vmf.world_brushes:
        lbl = br.label or ""
        if lbl and not lbl.startswith("clip_") and (
            lbl.endswith(_detail_suffixes) or lbl.startswith(_detail_prefixes)
        ):
            promoted_detail.append(br)
        else:
            kept_world.append(br)
    if promoted_detail:
        vmf.world_brushes = kept_world
        vmf.add_entity(Entity(classname="func_detail", brushes=promoted_detail))

    # Valve-standard lightmap optimization: use coarser lightmapscale (32/64) on gigantic
    # non-playable skybox floors, 3D skybox terrain, outer glacier rims, and high roofs while
    # preserving crisp lightmapscale=16 on all playable floors, walls, cover, and interiors!
    _coarse_64 = ("shell_floor", "sky3d_")
    _coarse_32 = (
        "rim_", "massif_", "ridge_", "spine_", "spur_", "seal_", "vista_",
        "tunnel_cap_", "z4_hall_roof_", "z4_hall_monitor_", "skyline_",
        "subfloor", "subbase",
    )
    all_brushes_for_lm: list[Brush] = list(vmf.world_brushes)
    for ent in vmf.entities:
        if ent.classname == "func_detail":
            all_brushes_for_lm.extend(ent.brushes)
    for br in all_brushes_for_lm:
        lbl = br.label or ""
        min_z = min(p[2] for s in br.sides for p in (s.p1, s.p2, s.p3))
        if min_z < -1000 or lbl.startswith(_coarse_64):
            lm = 64
        elif any(k in lbl for k in _coarse_32):
            lm = 32
        else:
            continue
        for s in br.sides:
            if s.dispinfo is None and not s.material.upper().startswith("TOOLS/"):
                s.lightmapscale = lm

    return vmf
