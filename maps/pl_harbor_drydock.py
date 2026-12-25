"""4-Point Payload map (`pl_harbor_drydock`) — Coastal Shipyard & Container Drydock (Loop 9).

Full Valve-scale single-stage Payload (~13,660 HU track, ~49% strictly axis-aligned
with sweeping R=320 coastal curves & eased 1:8/1:6.4 ramp transitions -> 0.0 HU
articulated Lil' Chew Chew bend overlap and full flatbed floor clearance across every
crest/trough), 60s Valve setup time, explicit Stage 1 respawn waves via `logic_auto`,
Valve-spec spawn handoffs (`RED/BLU <= 0.48` across CP 2-4 via Central Caisson Mid
Spawn + East Express Service Corridor), multi-exit BLU initial, shared Mid & RED final
spawns (`>= 64-72 HU` grid, `>= 192 x 192 HU` aprons), Grand Ship-Repair Hall in Zone 2
with high overhead traveling crane runway, occupied mezzanine balcony & recessed
machinery service bays, Zone 1-2 Lower Waterside Maintenance Route (`Z=80`) + Zone 3
Sub-Drydock Bilge Route (`Z=-80`) pushing off-track >= 28% and below-track >= 10%,
zone-splitting `func_areaportal` partitions reducing largest-area cluster share < 60%,
stronger RED drydock ownership (red-painted structural steel, warm brick workshops,
and RED Naval Operations Tower overlooking the moving torpedo cradle), 17 sewn vertical
coastal cliff displacements + 12 playable ground displacements (`detail_trainyard.vbsp`),
100% strict (`>= 60%` single-plane) overlays, reframed welcome & finale observer cameras,
and a kinetic Flooded Torpedo Drydock finale (`round_timer -> Pause` at `0.0s`,
`CaptureCurrentCP` at `0.8s` with `>= 0.18s` margin after 100% mover travel, `RoundWin`
at `1.3s`).

Build & preview:
    tf2-forge maps build maps/pl_harbor_drydock.py --profile final --check-assets --timeout 300 --json
    tf2-forge preview build/pl_harbor_drydock/pl_harbor_drydock.bsp --export build/preview/pl_harbor_drydock.html --json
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


# ----------------------------------------------------------------------
# Edge-Aligned Oblique Geometry, func_detail & Architectural Helpers
# ----------------------------------------------------------------------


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
    """Convex vertical prism with distortion-free edge-aligned unit tangent UVs."""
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


def _add_areaportal(
    m: MapBuilder,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    label: str = "ap",
) -> None:
    """Add a leak-free Source `func_areaportal` flush inside a sealed world-brush doorway."""
    m.vmf.add_entity(
        Entity(
            classname="func_areaportal",
            properties={"StartOpen": "1", "portalversion": "1"},
            brushes=[Brush.box(mins, maxs, material="TOOLS/TOOLSAREAPORTAL", label=label)],
        )
    )


def _add_slab_with_cutouts(
    m: MapBuilder,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z0: float,
    z1: float,
    cutouts: list[tuple[float, float, float, float]],
    *,
    material: str,
    face_materials: dict[str, str] | None = None,
    label: str = "slab",
) -> None:
    """Add a solid world slab `[x0..x1, y0..y1, z0..z1]` minus axis-aligned XY cutouts (zero overlap)."""
    rects: list[tuple[float, float, float, float]] = [(x0, y0, x1, y1)]
    for cx0, cy0, cx1, cy1 in cutouts:
        next_rects: list[tuple[float, float, float, float]] = []
        for rx0, ry0, rx1, ry1 in rects:
            ix0, iy0 = max(rx0, cx0), max(ry0, cy0)
            ix1, iy1 = min(rx1, cx1), min(ry1, cy1)
            if ix1 <= ix0 or iy1 <= iy0:
                next_rects.append((rx0, ry0, rx1, ry1))
                continue
            if rx0 < ix0:
                next_rects.append((rx0, ry0, ix0, ry1))
            if ix1 < rx1:
                next_rects.append((ix1, ry0, rx1, ry1))
            if ry0 < iy0:
                next_rects.append((ix0, ry0, ix1, iy0))
            if iy1 < ry1:
                next_rects.append((ix0, iy1, ix1, ry1))
        rects = next_rects
    for idx, (rx0, ry0, rx1, ry1) in enumerate(rects):
        m.add_box(
            (rx0, ry0, z0),
            (rx1, ry1, z1),
            material=material,
            face_materials=face_materials,
            label=f"{label}_{idx}",
        )


def add_func_detail(m: MapBuilder, brushes: list[Brush]) -> None:
    """Group non-VIS-blocking detail brushes (trusses, trim, stairs, rock bevels) into func_detail."""
    if brushes:
        m.vmf.add_entity(Entity(classname="func_detail", properties={}, brushes=brushes))


def _add_detail_box(
    detail_list: list[Brush],
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    material: str,
    *,
    face_materials: dict[str, str] | None = None,
    label: str = "",
) -> None:
    detail_list.append(Brush.box(mins, maxs, material=material, face_materials=face_materials, label=label))


def _add_detail_gable(
    detail_list: list[Brush],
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
    label: str,
) -> None:
    """Add a pitched gable roof into func_detail so roof slopes never bloat VVIS portals."""
    rx0, ry0, rx1, ry1 = x0 - overhang, y0 - overhang, x1 + overhang, y1 + overhang
    z1 = z0 + peak_height
    if ridge_axis == "x":
        ym = (ry0 + ry1) * 0.5
        detail_list.append(
            Brush.wedge(
                (rx0, ry0, z0),
                (rx1, ym, z1),
                ascend_toward="+y",
                material=wall_mat,
                slope_material=roof_mat,
                label=f"{label}_s",
            )
        )
        detail_list.append(
            Brush.wedge(
                (rx0, ym, z0),
                (rx1, ry1, z1),
                ascend_toward="-y",
                material=wall_mat,
                slope_material=roof_mat,
                label=f"{label}_n",
            )
        )
    else:
        xm = (rx0 + rx1) * 0.5
        detail_list.append(
            Brush.wedge(
                (rx0, ry0, z0),
                (xm, ry1, z1),
                ascend_toward="+x",
                material=wall_mat,
                slope_material=roof_mat,
                label=f"{label}_w",
            )
        )
        detail_list.append(
            Brush.wedge(
                (xm, ry0, z0),
                (rx1, ry1, z1),
                ascend_toward="-x",
                material=wall_mat,
                slope_material=roof_mat,
                label=f"{label}_e",
            )
        )


def _add_steel_truss_span(
    detail_list: list[Brush],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z_bot: float,
    z_top: float,
    *,
    axis: str = "x",
    bays: int = 4,
    mat: str = "METAL/IBEAM001",
    label: str = "truss",
) -> None:
    """Add an exposed industrial steel truss beam (chords + vertical struts) to func_detail."""
    thick = 10.0
    if axis == "x":
        ym = (y0 + y1) * 0.5
        _add_detail_box(detail_list, (x0, ym - thick, z_bot), (x1, ym + thick, z_bot + 14), mat, label=f"{label}_bot")
        _add_detail_box(detail_list, (x0, ym - thick, z_top - 14), (x1, ym + thick, z_top), mat, label=f"{label}_top")
        step = (x1 - x0) / bays
        for i in range(bays + 1):
            px = x0 + i * step
            _add_detail_box(
                detail_list,
                (px - 6, ym - thick, z_bot + 14),
                (px + 6, ym + thick, z_top - 14),
                mat,
                label=f"{label}_post_{i}",
            )
    else:
        xm = (x0 + x1) * 0.5
        _add_detail_box(detail_list, (xm - thick, y0, z_bot), (xm + thick, y1, z_bot + 14), mat, label=f"{label}_bot")
        _add_detail_box(detail_list, (xm - thick, y0, z_top - 14), (xm + thick, y1, z_top), mat, label=f"{label}_top")
        step = (y1 - y0) / bays
        for i in range(bays + 1):
            py = y0 + i * step
            _add_detail_box(
                detail_list,
                (xm - thick, py - 6, z_bot + 14),
                (xm + thick, py + 6, z_top - 14),
                mat,
                label=f"{label}_post_{i}",
            )


def _add_facade_pilasters(
    detail_list: list[Brush],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z0: float,
    z1: float,
    *,
    mat: str = "METAL/IBEAM001",
    label: str = "pil",
) -> None:
    """Add exterior structural steel pilasters and horizontal cornice trim around a building facade."""
    _add_detail_box(detail_list, (x0 - 8, y0 - 8, z1 - 12), (x1 + 8, y0, z1), mat, label=f"{label}_corn_s")
    _add_detail_box(detail_list, (x0 - 8, y1, z1 - 12), (x1 + 8, y1 + 8, z1), mat, label=f"{label}_corn_n")
    _add_detail_box(detail_list, (x0 - 8, y0, z1 - 12), (x0, y1, z1), mat, label=f"{label}_corn_w")
    _add_detail_box(detail_list, (x1, y0, z1 - 12), (x1 + 8, y1, z1), mat, label=f"{label}_corn_e")
    for cx, cy, tag in ((x0 - 8, y0 - 8, "sw"), (x1, y0 - 8, "se"), (x0 - 8, y1, "nw"), (x1, y1, "ne")):
        _add_detail_box(detail_list, (cx, cy, z0), (cx + 12, cy + 12, z1), mat, label=f"{label}_col_{tag}")


def _add_walkable_building(
    m: MapBuilder,
    detail_list: list[Brush],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z0: float,
    z1: float,
    *,
    wall_mat: str,
    roof_mat: str,
    floor_mat: str = "CONCRETE/CONCRETEFLOOR003",
    trim_mat: str = "METAL/IBEAM001",
    door_sides: tuple[str, ...] = ("south", "east"),
    door_width: float = 144.0,
    door_height: float = 136.0,
    roof_deck: bool = False,
    gable_height: float = 0.0,
    gable_axis: str = "x",
    light_color: str = "255 225 180 340",
    add_areaportals: bool = True,
    label: str = "bldg",
) -> None:
    """Build a VIS-sealing TF2 harbor building with func_areaportal doorways, func_detail trim & lighting."""
    t = 16.0
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5

    if z0 > 0:
        m.add_box((x0, y0, z0 - 16.0), (x1, y1, z0), material=floor_mat, label=f"{label}_floor")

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
        _add_detail_gable(
            detail_list,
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

    _add_facade_pilasters(detail_list, x0, y0, x1, y1, z0, z1, mat=trim_mat, label=f"{label}_pil")

    if "south" in door_sides:
        m.add_wall_with_opening(
            (x0, y0, z0),
            (x1, y0 + t, z1),
            axis="x",
            opening_center=cx,
            opening_width=door_width,
            opening_height=door_height,
            material=wall_mat,
            label=f"{label}_south",
        )
        if add_areaportals:
            _add_areaportal(
                m,
                (cx - door_width * 0.5, y0, z0),
                (cx + door_width * 0.5, y0 + t, z0 + door_height),
                label=f"{label}_ap_s",
            )
    else:
        m.add_box((x0, y0, z0), (x1, y0 + t, z1), material=wall_mat, label=f"{label}_south")

    if "north" in door_sides:
        m.add_wall_with_opening(
            (x0, y1 - t, z0),
            (x1, y1, z1),
            axis="x",
            opening_center=cx,
            opening_width=door_width,
            opening_height=door_height,
            material=wall_mat,
            label=f"{label}_north",
        )
        if add_areaportals:
            _add_areaportal(
                m,
                (cx - door_width * 0.5, y1 - t, z0),
                (cx + door_width * 0.5, y1, z0 + door_height),
                label=f"{label}_ap_n",
            )
    else:
        m.add_box((x0, y1 - t, z0), (x1, y1, z1), material=wall_mat, label=f"{label}_north")

    if "west" in door_sides:
        m.add_wall_with_opening(
            (x0, y0 + t, z0),
            (x0 + t, y1 - t, z1),
            axis="y",
            opening_center=cy,
            opening_width=door_width,
            opening_height=door_height,
            material=wall_mat,
            label=f"{label}_west",
        )
        if add_areaportals:
            _add_areaportal(
                m,
                (x0, cy - door_width * 0.5, z0),
                (x0 + t, cy + door_width * 0.5, z0 + door_height),
                label=f"{label}_ap_w",
            )
    else:
        m.add_box((x0, y0 + t, z0), (x0 + t, y1 - t, z1), material=wall_mat, label=f"{label}_west")

    if "east" in door_sides:
        m.add_wall_with_opening(
            (x1 - t, y0 + t, z0),
            (x1, y1 - t, z1),
            axis="y",
            opening_center=cy,
            opening_width=door_width,
            opening_height=door_height,
            material=wall_mat,
            label=f"{label}_east",
        )
        if add_areaportals:
            _add_areaportal(
                m,
                (x1 - t, cy - door_width * 0.5, z0),
                (x1, cy + door_width * 0.5, z0 + door_height),
                label=f"{label}_ap_e",
            )
    else:
        m.add_box((x1 - t, y0 + t, z0), (x1, y1 - t, z1), material=wall_mat, label=f"{label}_east")

    m.add_light((cx, cy, z1 - 24.0), color=light_color)
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (cx, cy, z1 - 2.0), angles=(0, 0, 0), solid=0)


def _add_stepped_stair_detail(
    detail_list: list[Brush],
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    *,
    ascend_toward: str,
    step_height: float = 16.0,
    mat: str = "METAL/METALSTAIR001A",
    rail_mat: str = "METAL/IBEAM001",
    label: str = "stairs",
) -> None:
    """Add crisp func_detail step treads & side stringers flush along a smooth player-walkable ramp."""
    x0, y0, z0 = mins
    x1, y1, z1 = maxs
    rise = z1 - z0
    n_steps = max(2, int(round(rise / step_height)))
    if ascend_toward in ("+x", "-x"):
        for sy, stag in ((y0, "s"), (y1 - 6, "n")):
            detail_list.append(
                Brush.wedge(
                    (x0, sy, z0),
                    (x1, sy + 6, z1 + 8),
                    ascend_toward=ascend_toward,  # type: ignore[arg-type]
                    material=rail_mat,
                    label=f"{label}_str_{stag}",
                )
            )
    else:
        for sx, stag in ((x0, "w"), (x1 - 6, "e")):
            detail_list.append(
                Brush.wedge(
                    (sx, y0, z0),
                    (sx + 6, y1, z1 + 8),
                    ascend_toward=ascend_toward,  # type: ignore[arg-type]
                    material=rail_mat,
                    label=f"{label}_str_{stag}",
                )
            )
    for i in range(1, n_steps):
        frac = i / n_steps
        sz = z0 + frac * rise
        if ascend_toward == "+x":
            sx = x0 + frac * (x1 - x0)
            _add_detail_box(detail_list, (sx - 2, y0 + 6, sz - 4), (sx + 2, y1 - 6, sz - 1), mat, label=f"{label}_st_{i}")
        elif ascend_toward == "-x":
            sx = x1 - frac * (x1 - x0)
            _add_detail_box(detail_list, (sx - 2, y0 + 6, sz - 4), (sx + 2, y1 - 6, sz - 1), mat, label=f"{label}_st_{i}")
        elif ascend_toward == "+y":
            sy = y0 + frac * (y1 - y0)
            _add_detail_box(detail_list, (x0 + 6, sy - 2, sz - 4), (x1 - 6, sy + 2, sz - 1), mat, label=f"{label}_st_{i}")
        elif ascend_toward == "-y":
            sy = y1 - frac * (y1 - y0)
            _add_detail_box(detail_list, (x0 + 6, sy - 2, sz - 4), (x1 - 6, sy + 2, sz - 1), mat, label=f"{label}_st_{i}")


def _add_water_hazard(
    m: MapBuilder,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    water_z: float,
    label: str,
    *,
    base_z: float = 0.0,
) -> None:
    """Add a coastal ocean or flooded drydock water volume with lethal `trigger_hurt` hazard."""
    m.add_box(
        (x0, y0, base_z),
        (x1, y1, water_z),
        material="TOOLS/TOOLSNODRAW",
        face_materials={"top": "WATER/WATER_WELL"},
        label=f"{label}_water",
    )
    m.vmf.add_entity(
        Entity(
            classname="trigger_hurt",
            properties={
                "damage": "1000",
                "damagetype": "32",
                "spawnflags": "1",
            },
            brushes=[
                Brush.box(
                    (x0, y0, base_z),
                    (x1, y1, water_z + 16.0),
                    material="TOOLS/TOOLSTRIGGER",
                    label=f"{label}_hurt",
                )
            ],
        )
    )


def _add_light_spot(
    m: MapBuilder,
    origin: tuple[float, float, float],
    *,
    pitch: float = -75.0,
    yaw: float = 0.0,
    color: str = "255 218 155 500",
    inner_cone: int = 35,
    cone: int = 68,
) -> None:
    """Add a directed Source `light_spot` pool for architectural & doorway readability."""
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


def _add_nobuild(
    m: MapBuilder,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    label: str,
) -> None:
    """Add an anti-exploit `func_nobuild` volume."""
    m.vmf.add_entity(
        Entity(
            classname="func_nobuild",
            properties={"AllowSentry": "0", "AllowDispenser": "0", "AllowTeleporters": "0"},
            brushes=[Brush.box(mins, maxs, material="TOOLS/TOOLSTRIGGER", label=label)],
        )
    )


def _replace_room_spawns(
    m: MapBuilder,
    *,
    targetname: str,
    team: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z_floor: float,
    yaw: float,
    cols: int = 3,
    rows: int = 4,
    start_disabled: bool = False,
) -> None:
    """Place 12 explicit `info_player_teamspawn` slots on a >= 64-72 HU grid clear of walls & lockers."""
    m.vmf.entities = [
        e
        for e in m.vmf.entities
        if not (e.classname == "info_player_teamspawn" and e.properties.get("targetname") == targetname)
    ]
    for c in range(cols):
        fx = 0.5 if cols == 1 else c / (cols - 1)
        sx = x0 + fx * (x1 - x0)
        for r in range(rows):
            fy = 0.5 if rows == 1 else r / (rows - 1)
            sy = y0 + fy * (y1 - y0)
            m.add_team_spawn(
                team,  # type: ignore[arg-type]
                (round(sx, 1), round(sy, 1), z_floor + 16.0),
                yaw=yaw,
                targetname=targetname,
                start_disabled=start_disabled,
            )


def _add_multi_exit_spawn_room(
    m: MapBuilder,
    detail_list: list[Brush],
    *,
    team: str,
    name_prefix: str,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    exits: list[dict],
    wall_mat: str,
    floor_mat: str,
    ceil_mat: str,
    locker_origin: tuple[float, float, float],
    locker_yaw: float,
    spawn_yaw: float,
    spawn_bounds: tuple[float, float, float, float],
    cols: int = 3,
    rows: int = 4,
    start_disabled: bool = False,
    door_start_disabled: bool | None = None,
    gable_axis: str = "y",
    gable_height: float = 56.0,
) -> dict[str, list[str] | str]:
    """Build a multi-exit Valve-spec spawn room with >= 64-72 HU spaced spawns clear of lockers."""
    x0, y0, z0 = mins
    x1, y1, z1 = maxs
    t = 32.0
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    team_num = "2" if team == "red" else "3"
    dis_str = "1" if start_disabled else "0"
    door_dis_str = "1" if (start_disabled if door_start_disabled is None else door_start_disabled) else "0"

    spawns_tn = f"{name_prefix}_spawns"
    filter_tn = f"{name_prefix}_filter"

    m.add_box((x0 - t, y0 - t, z0 - t), (x1 + t, y1 + t, z0), floor_mat, label=f"{name_prefix}_floor")
    m.add_box((x0 - t, y0 - t, z1), (x1 + t, y1 + t, z1 + t), ceil_mat, label=f"{name_prefix}_ceiling")
    if gable_height > 0:
        _add_detail_gable(
            detail_list,
            x0 - t,
            y0 - t,
            x1 + t,
            y1 + t,
            z1 + t,
            gable_height,
            ridge_axis=gable_axis,
            wall_mat=wall_mat,
            roof_mat="METAL/IMETAL005" if team == "blu" else "METAL/IMETAL003",
            overhang=12,
            label=f"{name_prefix}_gable",
        )

    exits_by_face: dict[str, list[dict]] = {"+x": [], "-x": [], "+y": [], "-y": []}
    for ex in exits:
        exits_by_face[ex["face"]].append(ex)

    def _build_wall_with_openings_x(wy0: float, wy1: float, face_exits: list[dict], tag: str) -> None:
        if not face_exits:
            m.add_box((x0 - t, wy0, z0), (x1 + t, wy1, z1), wall_mat, label=f"{name_prefix}_{tag}")
            return
        ordered = sorted(face_exits, key=lambda e: e["center"])
        cursor = x0 - t
        for idx, ex in enumerate(ordered):
            ox0 = ex["center"] - ex["width"] * 0.5
            ox1 = ex["center"] + ex["width"] * 0.5
            ez1 = z0 + ex["height"]
            if ox0 > cursor:
                m.add_box((cursor, wy0, z0), (ox0, wy1, z1), wall_mat, label=f"{name_prefix}_{tag}_p{idx}")
            if ez1 < z1:
                m.add_box((ox0, wy0, ez1), (ox1, wy1, z1), wall_mat, label=f"{name_prefix}_{tag}_top{idx}")
            cursor = ox1
        if cursor < x1 + t:
            m.add_box((cursor, wy0, z0), (x1 + t, wy1, z1), wall_mat, label=f"{name_prefix}_{tag}_end")

    def _build_wall_with_openings_y(wx0: float, wx1: float, face_exits: list[dict], tag: str) -> None:
        if not face_exits:
            m.add_box((wx0, y0, z0), (wx1, y1, z1), wall_mat, label=f"{name_prefix}_{tag}")
            return
        ordered = sorted(face_exits, key=lambda e: e["center"])
        cursor = y0
        for idx, ex in enumerate(ordered):
            oy0 = ex["center"] - ex["width"] * 0.5
            oy1 = ex["center"] + ex["width"] * 0.5
            ez1 = z0 + ex["height"]
            if oy0 > cursor:
                m.add_box((wx0, cursor, z0), (wx1, oy0, z1), wall_mat, label=f"{name_prefix}_{tag}_p{idx}")
            if ez1 < z1:
                m.add_box((wx0, oy0, ez1), (wx1, oy1, z1), wall_mat, label=f"{name_prefix}_{tag}_top{idx}")
            cursor = oy1
        if cursor < y1:
            m.add_box((wx0, cursor, z0), (wx1, y1, z1), wall_mat, label=f"{name_prefix}_{tag}_end")

    _build_wall_with_openings_x(y0 - t, y0, exits_by_face["-y"], "south")
    _build_wall_with_openings_x(y1, y1 + t, exits_by_face["+y"], "north")
    _build_wall_with_openings_y(x0 - t, x0, exits_by_face["-x"], "west")
    _build_wall_with_openings_y(x1, x1 + t, exits_by_face["+x"], "east")

    m.vmf.add_entity(
        Entity(
            classname="filter_activator_tfteam",
            properties={
                "targetname": filter_tn,
                "origin": f"{cx:.1f} {cy:.1f} {z0 + 96.0:.1f}",
                "TeamNum": team_num,
                "Negated": "0",
            },
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="func_respawnroom",
            properties={"targetname": name_prefix, "TeamNum": team_num, "StartDisabled": dis_str},
            brushes=[Brush.box(mins, maxs, material="TOOLS/TOOLSTRIGGER", label=f"{name_prefix}_vol")],
        )
    )

    door_names: list[str] = []
    trig_names: list[str] = []
    viz_names: list[str] = []

    for idx, ex in enumerate(exits, start=1):
        face = ex["face"]
        c_pos = ex["center"]
        w = ex["width"]
        h = ex["height"]
        ez1 = z0 + h
        d_tn = f"{name_prefix}_door_{idx}"
        tr_tn = f"{name_prefix}_door_trigger_{idx}"
        vz_tn = f"{name_prefix}_visualizer_{idx}"
        door_names.append(d_tn)
        trig_names.append(tr_tn)
        viz_names.append(vz_tn)

        if face == "+x":
            mx = x1 + t * 0.5
            d_mins, d_maxs = (mx - 4, c_pos - w * 0.5, z0), (mx + 4, c_pos + w * 0.5, ez1)
            tr_mins, tr_maxs = (x1 - 96, c_pos - w * 0.5 - 16, z0), (x1 + t + 96, c_pos + w * 0.5 + 16, ez1)
            vz_mins, vz_maxs = (x1, c_pos - w * 0.5, z0), (x1 + t, c_pos + w * 0.5, ez1)
            out_face = "east"
            v_org = (mx, c_pos, (z0 + ez1) * 0.5)
        elif face == "-x":
            mx = x0 - t * 0.5
            d_mins, d_maxs = (mx - 4, c_pos - w * 0.5, z0), (mx + 4, c_pos + w * 0.5, ez1)
            tr_mins, tr_maxs = (x0 - t - 96, c_pos - w * 0.5 - 16, z0), (x0 + 96, c_pos + w * 0.5 + 16, ez1)
            vz_mins, vz_maxs = (x0 - t, c_pos - w * 0.5, z0), (x0, c_pos + w * 0.5, ez1)
            out_face = "west"
            v_org = (mx, c_pos, (z0 + ez1) * 0.5)
        elif face == "+y":
            my = y1 + t * 0.5
            d_mins, d_maxs = (c_pos - w * 0.5, my - 4, z0), (c_pos + w * 0.5, my + 4, ez1)
            tr_mins, tr_maxs = (c_pos - w * 0.5 - 16, y1 - 96, z0), (c_pos + w * 0.5 + 16, y1 + t + 96, ez1)
            vz_mins, vz_maxs = (c_pos - w * 0.5, y1, z0), (c_pos + w * 0.5, y1 + t, ez1)
            out_face = "north"
            v_org = (c_pos, my, (z0 + ez1) * 0.5)
        else:
            my = y0 - t * 0.5
            d_mins, d_maxs = (c_pos - w * 0.5, my - 4, z0), (c_pos + w * 0.5, my + 4, ez1)
            tr_mins, tr_maxs = (c_pos - w * 0.5 - 16, y0 - t - 96, z0), (c_pos + w * 0.5 + 16, y0 + 96, ez1)
            vz_mins, vz_maxs = (c_pos - w * 0.5, y0 - t, z0), (c_pos + w * 0.5, y0, ez1)
            out_face = "south"
            v_org = (c_pos, my, (z0 + ez1) * 0.5)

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
                "filtername": filter_tn,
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
                    "origin": f"{v_org[0]:.1f} {v_org[1]:.1f} {v_org[2]:.1f}",
                    "respawnroomname": name_prefix,
                    "Solidity": "1",
                    "solid_to_enemies": "1",
                    "vrad_brush_cast_shadows": "0",
                    "StartDisabled": dis_str,
                    "spawnflags": "2",
                },
                brushes=[
                    Brush.box(
                        vz_mins,
                        vz_maxs,
                        material="TOOLS/TOOLSNODRAW",
                        face_materials={out_face: "OVERLAYS/NO_ENTRY"},
                        label=vz_tn,
                    )
                ],
            )
        )

    locker_tn = f"{name_prefix}_locker"
    lx, ly, lz = locker_origin
    m.vmf.add_entity(
        Entity(
            classname="prop_dynamic",
            properties={
                "targetname": locker_tn,
                "origin": f"{lx:.1f} {ly:.1f} {lz:.1f}",
                "angles": f"0 {locker_yaw:.1f} 0",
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
                "associatedmodel": locker_tn,
                "StartDisabled": "0",
            },
            brushes=[
                Brush.box(
                    (lx - 56, ly - 56, z0),
                    (lx + 56, ly + 56, z0 + 112),
                    material="TOOLS/TOOLSTRIGGER",
                    label=f"{name_prefix}_regen",
                )
            ],
        )
    )

    m.add_light((cx, cy - 112, z1 - 24), color="255 240 215 320")
    m.add_light((cx, cy + 112, z1 - 24), color="255 240 215 320")
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (cx, cy - 112, z1 - 2), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (cx, cy + 112, z1 - 2), angles=(0, 0, 0), solid=0)

    sx0, sy0, sx1, sy1 = spawn_bounds
    _replace_room_spawns(
        m,
        targetname=spawns_tn,
        team=team,
        x0=sx0,
        y0=sy0,
        x1=sx1,
        y1=sy1,
        z_floor=z0,
        yaw=spawn_yaw,
        cols=cols,
        rows=rows,
        start_disabled=start_disabled,
    )

    return {
        "respawnroom": name_prefix,
        "spawns": spawns_tn,
        "doors": door_names,
        "door_triggers": trig_names,
        "visualizers": viz_names,
    }


def _add_shared_mid_spawn(
    m: MapBuilder,
    detail_list: list[Brush],
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    *,
    evict_target: str,
) -> dict[str, list[str] | str]:
    """Build the 2-exit shared Central Caisson Mid Spawn (RED CP 1-3 -> BLU CP 4) with >= 64 HU spawn grid.

    Exit 1 (`+y` North) opens onto the Sunken Drydock apron toward CP 3;
    Exit 2 (`+x` East) opens into the Caisson Express Corridor directly behind CP 2 (with sealed areaportal).
    """
    x0, y0, z0 = mins
    x1, y1, z1 = maxs
    t = 32.0
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    exit_w, exit_h = 160.0, 160.0
    ez1 = z0 + exit_h

    # North (+y) exit centered on cx; East (+x) exit centered on cy
    nx0, nx1 = cx - exit_w * 0.5, cx + exit_w * 0.5
    ey0, ey1 = cy - exit_w * 0.5, cy + exit_w * 0.5

    wall_mat = "METAL/WALL014D_HARBOR"
    floor_mat = "CONCRETE/CONCRETEFLOOR007_HARBOR"
    ceil_mat = "METAL/IMETAL005"

    m.add_box((x0 - t, y0 - t, z0 - t), (x1 + t, y1 + t, z0), floor_mat, label="mid_spawn_floor")
    m.add_box((x0 - t, y0 - t, z1), (x1 + t, y1 + t, z1 + t), ceil_mat, label="mid_spawn_ceiling")
    m.add_box((x0 - t, y0 - t, z0), (x0, y1 + t, z1), wall_mat, label="mid_spawn_west")
    m.add_box((x0, y0 - t, z0), (x1 + t, y0, z1), wall_mat, label="mid_spawn_south")
    # North wall with Exit 1 (+y) opening
    m.add_box((x0, y1, z0), (nx0, y1 + t, z1), wall_mat, label="mid_spawn_north_w")
    m.add_box((nx1, y1, z0), (x1 + t, y1 + t, z1), wall_mat, label="mid_spawn_north_e")
    m.add_box((nx0, y1, ez1), (nx1, y1 + t, z1), wall_mat, label="mid_spawn_north_top")
    # East wall with Exit 2 (+x) opening
    m.add_box((x1, y0, z0), (x1 + t, ey0, z1), wall_mat, label="mid_spawn_east_s")
    m.add_box((x1, ey1, z0), (x1 + t, y1, z1), wall_mat, label="mid_spawn_east_n")
    m.add_box((x1, ey0, ez1), (x1 + t, ey1, z1), wall_mat, label="mid_spawn_east_top")
    # Seal the caisson interior gallery from mid_spawn with a flush areaportal on Exit 2
    _add_areaportal(m, (x1, ey0, z0), (x1 + t, ey1, ez1), label="mid_spawn_east_ap")

    m.add_light((cx, cy, z1 - 24.0), color="255 242 220 360")
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (cx, cy, z1 - 2.0), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_trainyard/awning001.mdl", (cx, y1 + t + 4.0, z0 + 184.0), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_2fort/chalkboard01.mdl", (cx, y0 + 8.0, z0 + 92.0), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_spytech/wall_clock.mdl", (x0 + 4.0, y0 + 72.0, z0 + 144.0), angles=(0, 0, 0), solid=0)

    m.vmf.add_entity(
        Entity(
            classname="prop_dynamic",
            properties={
                "targetname": "mid_spawn_locker",
                "origin": f"{x0 + 20.0:.1f} {cy:.1f} {z0:.1f}",
                "angles": "0 0 0",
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
                Brush.box(
                    (x0, cy - 48.0, z0),
                    (x0 + 72.0, cy + 48.0, z0 + 112.0),
                    material="TOOLS/TOOLSTRIGGER",
                )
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

    for team_key, team_num, dis_str in (("red", "2", "0"), ("blu", "3", "1")):
        filt_tn = f"mid_spawn_{team_key}_filter"
        spawns_tn = f"mid_spawn_{team_key}_spawns"
        m.vmf.add_entity(
            Entity(
                classname="filter_activator_tfteam",
                properties={
                    "targetname": filt_tn,
                    "origin": f"{cx:.1f} {cy:.1f} {z0 + 96.0:.1f}",
                    "TeamNum": team_num,
                    "Negated": "0",
                },
            )
        )
        _replace_room_spawns(
            m,
            targetname=spawns_tn,
            team=team_key,
            x0=x0 + 96.0,
            y0=y0 + 56.0,
            x1=x1 - 56.0,
            y1=y1 - 56.0,
            z_floor=z0,
            yaw=0.0,
            cols=3,
            rows=4,
            start_disabled=(dis_str == "1"),
        )

    door_names: list[str] = []
    red_trigs: list[str] = []
    blu_trigs: list[str] = []
    exit_specs = [
        (
            "1",
            (nx0, y1 + t * 0.5 - 4.0, z0),
            (nx1, y1 + t * 0.5 + 4.0, ez1),
            (nx0 - 16.0, y1 - 80.0, z0),
            (nx1 + 16.0, y1 + t + 80.0, ez1),
            (nx0, y1, z0),
            (nx1, y1 + t, ez1),
            "north",
            (cx, y1 + t * 0.5, (z0 + ez1) * 0.5),
        ),
        (
            "2",
            (x1 + t * 0.5 - 4.0, ey0, z0),
            (x1 + t * 0.5 + 4.0, ey1, ez1),
            (x1 - 80.0, ey0 - 16.0, z0),
            (x1 + t + 80.0, ey1 + 16.0, ez1),
            (x1, ey0, z0),
            (x1 + t, ey1, ez1),
            "east",
            (x1 + t * 0.5, cy, (z0 + ez1) * 0.5),
        ),
    ]
    for tag, d0, d1, tr0, tr1, vz0, vz1, out_face, v_org in exit_specs:
        d_tn = f"mid_spawn_door_{tag}"
        vz_tn = f"mid_spawn_viz_{tag}"
        door_names.append(d_tn)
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
                brushes=[Brush.box(d0, d1, material="METAL/METALDOOR001", label=d_tn)],
            )
        )
        m.vmf.add_entity(
            Entity(
                classname="func_respawnroomvisualizer",
                properties={
                    "targetname": vz_tn,
                    "origin": f"{v_org[0]:.1f} {v_org[1]:.1f} {v_org[2]:.1f}",
                    "respawnroomname": "mid_spawn_room",
                    "Solidity": "1",
                    "solid_to_enemies": "1",
                    "vrad_brush_cast_shadows": "0",
                    "StartDisabled": "0",
                    "spawnflags": "2",
                },
                brushes=[
                    Brush.box(
                        vz0,
                        vz1,
                        material="TOOLS/TOOLSNODRAW",
                        face_materials={out_face: "OVERLAYS/NO_ENTRY"},
                        label=vz_tn,
                    )
                ],
            )
        )
        for team_key, dis_str, bucket in (("red", "0", red_trigs), ("blu", "1", blu_trigs)):
            trig_tn = f"mid_spawn_{team_key}_door_trig_{tag}"
            bucket.append(trig_tn)
            trig = Entity(
                classname="trigger_multiple",
                properties={
                    "targetname": trig_tn,
                    "filtername": f"mid_spawn_{team_key}_filter",
                    "wait": "0",
                    "spawnflags": "1",
                    "StartDisabled": dis_str,
                },
                brushes=[Brush.box(tr0, tr1, material="TOOLS/TOOLSTRIGGER", label=trig_tn)],
            )
            trig.add_connection("OnStartTouch", d_tn, "Open")
            trig.add_connection("OnEndTouchAll", d_tn, "Close")
            m.vmf.add_entity(trig)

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
        "doors": door_names,
        "room": "mid_spawn_room",
        "red_spawns": "mid_spawn_red_spawns",
        "red_door_trigs": red_trigs,
        "red_evict": "mid_spawn_red_evict",
        "blu_spawns": "mid_spawn_blu_spawns",
        "blu_door_trigs": blu_trigs,
    }


def build() -> VMFMap:
    m = MapBuilder(
        skyname="sky_tf2_04",
        detailvbsp="detail_trainyard.vbsp",
        detailmaterial="detail/detailsprites_trainyard",
    )
    details: list[Brush] = []

    # ==================================================================
    # 1. LEAK-PROOF SKYBOX SHELL (Z=-128..1344 for Sub-Drydock Route), VALVE FOG, TONEMAP & 3D SKYBOX
    # ==================================================================
    m.add_skybox_shell(
        mins=(-3328, -3072, -128),
        maxs=(3680, 2240, 1344),
        floor_material="CONCRETE/CONCRETEFLOOR007_HARBOR",
        wall_material="TOOLS/TOOLSSKYBOX",
        ceiling_material="TOOLS/TOOLSSKYBOX",
    )

    m.add_sun(
        origin=(0, 0, 1216),
        pitch=-42,
        yaw=125,
        light="248 232 204 760",
        ambient="134 176 228 480",
    )
    # Close-start Valve coastal marine fog matching the 3D skybox horizon
    m.vmf.add_entity(
        Entity(
            classname="env_fog_controller",
            properties={
                "origin": "0 -256 256",
                "fogenable": "1",
                "fogcolor": "176 198 220",
                "fogcolor2": "152 178 206",
                "fogstart": "100",
                "fogend": "8000",
                "fogmaxdensity": "0.92",
                "farz": "-1",
            },
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="shadow_control",
            properties={
                "origin": "0 -256 288",
                "angles": "42 125 0",
                "color": "108 122 146",
                "distance": "96",
            },
        )
    )
    m.add_tonemap_controller(
        origin=(0, -256, 320),
        auto_exposure_min=0.75,
        auto_exposure_max=1.35,
        bloom_scale=0.35,
    )

    # Full 360-deg Maritime 3D Skybox (1/16 scale around (0, 0, -4096) -> 32,768 HU ocean horizon!)
    sky_cx, sky_cy, sky_cz = 0.0, 0.0, -4096.0
    m.add_3d_skybox(
        camera_origin=(sky_cx, sky_cy, sky_cz),
        scale=16,
        fog_color="176 198 220",
        fog_start=100.0,
        fog_end=8000.0,
        fog_maxdensity=0.92,
        box_half_xy=1024.0,
        box_z_min=-256.0,
        box_z_max=768.0,
    )
    # Continuous 1/16-scale open ocean plane extending past the playable harbor in 360 deg (Z=-4092 == world Z=64!)
    sky_water_z = sky_cz + 4.0
    for sx0, sy0, sx1, sy1, slbl in (
        (-1008, -1008, 1008, -188, "sky3d_ocean_south"),
        (-1008, -188, -206, 1008, "sky3d_ocean_west"),
        (228, -188, 1008, 1008, "sky3d_ocean_east"),
        (-206, 142, 228, 1008, "sky3d_ocean_north"),
    ):
        m.add_box(
            (sx0, sy0, sky_water_z - 16.0),
            (sx1, sy1, sky_water_z),
            material="TOOLS/TOOLSNODRAW",
            face_materials={"top": "WATER/WATER_WELL"},
            label=slbl,
        )
    # Distant 1/16-scale craggy multi-octave coastal islands & mountain headlands (`add_skybox_ridge`, texture_scale=0.0625!)
    def _eval_sky_ridge(
        x: float,
        y: float,
        mins: tuple[float, float, float],
        maxs: tuple[float, float, float],
        peak: float,
        seed: float,
    ) -> float:
        x0, y0, _ = mins
        x1, y1, _ = maxs
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        rx, ry = max(1e-3, (x1 - x0) * 0.5), max(1e-3, (y1 - y0) * 0.5)
        nx_u = (x - cx) / rx
        ny_u = (y - cy) / ry
        env = max(0.0, 1.0 - nx_u * nx_u) * max(0.0, 1.0 - ny_u * ny_u)
        if env <= 0.0:
            return maxs[2]
        spine = 1.0 - abs(math.sin(nx_u * 2.1 + seed * 1.3 + 0.35 * math.cos(ny_u * 2.4)))
        oct1 = 0.55 + 0.45 * (spine ** 1.35)
        oct2 = 0.18 * (1.0 - abs(math.sin(nx_u * 4.7 - ny_u * 3.1 + seed * 2.7)))
        oct3 = 0.10 * math.cos(nx_u * 8.3 + ny_u * 6.9 + seed * 4.1)
        raw = max(0.0, peak * (env ** 0.65) * max(0.12, oct1 + oct2 + oct3))
        tx = min((x - x0) / max(1e-3, x1 - x0), (x1 - x) / max(1e-3, x1 - x0))
        ty = min((y - y0) / max(1e-3, y1 - y0), (y1 - y) / max(1e-3, y1 - y0))
        ex = min(1.0, max(0.0, tx / 0.14))
        ey = min(1.0, max(0.0, ty / 0.14))
        fx = ex * ex * (3.0 - 2.0 * ex)
        fy = ey * ey * (3.0 - 2.0 * ey)
        return maxs[2] + raw * fx * fy

    sky_ridge_specs = [
        # 8 non-overlapping 1/16-scale craggy coastal headlands sitting cleanly atop sky_water_z (0 brush overlap!)
        ((-880, -860, sky_cz + 4), (-420, -540, sky_cz + 12), "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002", 168.0, 3, 2, 1.0, "sky3d_island_sw"),
        ((440, -880, sky_cz + 4), (920, -520, sky_cz + 12), "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002", 196.0, 3, 2, 2.0, "sky3d_island_se"),
        ((-180, -960, sky_cz + 4), (240, -680, sky_cz + 12), "CP_SUNSHINE/NATURE/BLENDROCKTOGRASS001", 136.0, 3, 2, 3.0, "sky3d_island_mid"),
        ((-960, -500, sky_cz + 4), (-380, 160, sky_cz + 12), "CP_SUNSHINE/NATURE/BLENDROCKTOGRASS001", 216.0, 3, 3, 4.0, "sky3d_headland_w"),
        ((-960, 180, sky_cz + 4), (-240, 620, sky_cz + 12), "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002", 244.0, 4, 2, 5.0, "sky3d_range_nw"),
        ((-240, 200, sky_cz + 4), (360, 640, sky_cz + 12), "CP_SUNSHINE/NATURE/BLENDROCKTOGRASS001", 280.0, 4, 2, 6.0, "sky3d_range_n"),
        ((360, 140, sky_cz + 4), (960, 620, sky_cz + 12), "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002", 300.0, 4, 2, 7.0, "sky3d_range_ne"),
        ((360, -500, sky_cz + 4), (940, 140, sky_cz + 12), "CP_SUNSHINE/NATURE/BLENDROCKTOGRASS001", 220.0, 3, 3, 8.0, "sky3d_headland_e"),
    ]
    for rmins, rmaxs, rmat, rpeak, rnx, rny, rseed, rlbl in sky_ridge_specs:
        m.add_skybox_ridge(
            rmins,
            rmaxs,
            rmat,
            peak_height=rpeak,
            nx=rnx,
            ny=rny,
            seed=rseed,
            alpha_fn=lambda x, y: max(0.0, min(255.0, 128.0 + 110.0 * math.sin(x * 0.015 + y * 0.012))),
            power=3,
            texture_scale=0.0625,
            label=rlbl,
        )

    # Architectural 1/16-scale concrete breakwaters & anchored container freighters in the open bay
    sky_details: list[Brush] = []
    for poly, dz0, dz1, smat, tmat, lbl in (
        ([(-540, -560), (-260, -580), (-220, -500), (-510, -480)], -16, 26, "CONCRETE/CONCRETEWALL003", "CONCRETE/CONCRETEFLOOR007_HARBOR", "sky3d_breakwater_sw"),
        ([(280, -620), (620, -640), (660, -540), (310, -520)], -16, 30, "CONCRETE/CONCRETEWALL003B", "CONCRETE/CONCRETEFLOOR007", "sky3d_breakwater_se"),
        ([(-180, -420), (-20, -420), (12, -396), (-20, -372), (-180, -372)], -4, 18, "BRICK/WALL029", "METAL/FLOORPLATE01", "sky3d_ship1_hull"),
        ([(140, -480), (290, -480), (320, -456), (290, -432), (140, -432)], -4, 20, "METAL/WALL014B_HARBOR", "METAL/FLOORPLATE01", "sky3d_ship2_hull"),
    ):
        sky_details.append(make_prism_brush(poly, sky_cz + dz0, sky_cz + dz1, side_mat=smat, top_mat=tmat, texture_scale=0.125, label=lbl))
    # Ship superstructures & container stacks on the anchored 3D skybox freighters
    for smins, smaxs, smat, slbl in (
        ((-168, -412, sky_cz + 18), (-128, -380, sky_cz + 44), "CONCRETE/CONCRETEWALL002A", "sky3d_ship1_bridge"),
        ((-116, -410, sky_cz + 18), (-32, -382, sky_cz + 32), "METAL/WALL014B_HARBOR", "sky3d_ship1_cargo"),
        ((152, -472, sky_cz + 20), (192, -440, sky_cz + 46), "CONCRETE/CONCRETEWALL002_RED", "sky3d_ship2_bridge"),
        ((204, -470, sky_cz + 20), (282, -442, sky_cz + 34), "BRICK/WALL028", "sky3d_ship2_cargo"),
        ((-420, -540, sky_cz + 26), (-404, -504, sky_cz + 78), "METAL/ISLAND_GANTRY_METAL001", "sky3d_crane_sw"),
        ((460, -596, sky_cz + 30), (476, -552, sky_cz + 86), "METAL/ISLAND_GANTRY_METAL001", "sky3d_crane_se"),
    ):
        sky_details.append(Brush.box(smins, smaxs, material=smat, texture_scale=0.125, label=slbl))
    add_func_detail(m, sky_details)
    # 1/16-scale skybox props snapped FIRMLY to exact breakwater/ship/craggy ridge ground Z (0 floating skybox props!)
    sky_ridge_by_lbl = {r[7]: (r[0], r[1], r[3], r[6]) for r in sky_ridge_specs}
    for smdl, spos, syaw in (
        ("models/props_buildings/buildingskybox_002a.mdl", (-460, -520, sky_cz + 26), 15),
        ("models/props_buildings/buildingskybox_002a.mdl", (540, -580, sky_cz + 30), 190),
        ("models/props_2fort/chimney_skybox001.mdl", (-150, -396, sky_cz + 44), 0),
        ("models/props_2fort/chimney_skybox002.mdl", (172, -456, sky_cz + 46), 0),
    ):
        m.add_prop(smdl, spos, angles=(0, syaw, 0), solid=0)
    for tmdl, tx, ty, tyaw, rlbl in (
        ("models/harvest/tree/tree_big_skybox.mdl", -640.0, -700.0, 30, "sky3d_island_sw"),
        ("models/harvest/tree/tree_big_skybox.mdl", 660.0, -680.0, 110, "sky3d_island_se"),
        ("models/harvest/tree/tree_medium_skybox.mdl", 40.0, -820.0, 75, "sky3d_island_mid"),
        ("models/harvest/tree/tree_big_skybox.mdl", -640.0, -160.0, 55, "sky3d_headland_w"),
        ("models/harvest/tree/tree_big_skybox.mdl", -560.0, 360.0, 40, "sky3d_range_nw"),
        ("models/harvest/tree/tree_big_skybox.mdl", 80.0, 400.0, 160, "sky3d_range_n"),
        ("models/harvest/tree/tree_big_skybox.mdl", 640.0, 360.0, 85, "sky3d_range_ne"),
    ):
        rmins, rmaxs, rpeak, rseed = sky_ridge_by_lbl[rlbl]
        tz = _eval_sky_ridge(tx, ty, rmins, rmaxs, rpeak, rseed) - 6.0
        m.add_prop(tmdl, (tx, ty, round(tz, 1)), angles=(0, tyaw, 0), solid=0)

    # Bedrock foundation under ALL non-tunnel land & piers (Z=-128..0) with zero overlap against ocean water
    # Carves Z=-80..0 cleanly for the Zone 3 West Sub-Terrace Bilge Pump Chamber (-1152..-640, 224..832)!
    _add_slab_with_cutouts(
        m,
        -3200.0,
        -2112.0,
        -640.0,
        2048.0,
        -80.0,
        0.0,
        [(-1344.0, 192.0, -640.0, 864.0)],
        material="CONCRETE/CONCRETEWALL003",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR003"},
        label="bedrock_west_upper",
    )
    m.add_box((-3200, -2112, -128), (-640, 2048, -80), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="bedrock_west_lower")
    for f0, f1, flbl in (
        ((-2560, -2272, -128), (-640, -2112, 0), "bedrock_z1_boardwalk"),
        ((-640, -2112, -128), (128, -224, 0), "bedrock_south_w"),
        ((-960, -2512, -128), (224, -2112, 0), "bedrock_waterside_maint"),
        ((128, -2112, -128), (224, -2048, 0), "bedrock_waterside_east_ramp"),
        ((128, -2048, -128), (1920, -224, 0), "bedrock_south_e"),
        ((2048, -1984, -128), (3552, -224, 0), "bedrock_se_headland_n"),
        ((2176, -2432, -128), (3552, -1984, 0), "bedrock_se_headland_s"),
        ((1216, -224, -128), (3552, 2048, 0), "bedrock_east"),
        ((-640, 1440, -128), (1216, 2048, 0), "bedrock_north"),
        ((-640, -224, -128), (1216, 1440, -80), "sub_drydock_bilge_floor"),
    ):
        m.add_box(f0, f1, material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label=flbl)

    # ==================================================================
    # 2. OUTER COASTAL CLIFFS (SEWN VERTICAL DISPLACEMENTS + CONCRETE SEAWALLS) & OPEN HARBOR WATERFRONT
    # ==================================================================
    # Outer VIS-sealing cliff backing walls (clothed on every visible cliff face by sewn vertical displacements below!)
    m.add_box((-3328, -3072, -128), (-3200, 2240, 256), material="CONCRETE/CONCRETEWALL003", label="rim_west_low")
    m.add_box((-3328, -3072, 256), (-3200, 2240, 832), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "TOOLS/TOOLSNODRAW"}, label="rim_west_high")

    m.add_box((-3200, 2048, -128), (3680, 2240, 224), material="CONCRETE/CONCRETEWALL003", label="rim_north_low")
    m.add_box((-3200, 2048, 224), (3680, 2240, 880), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "TOOLS/TOOLSNODRAW"}, label="rim_north_high")

    m.add_box((3552, -3072, -128), (3680, 2048, 400), material="CONCRETE/CONCRETEWALL003", label="rim_east_low")
    m.add_box((3552, -3072, 400), (3680, 2048, 960), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "TOOLS/TOOLSNODRAW"}, label="rim_east_high")

    m.add_box((-3200, -3072, -128), (3552, -2944, 128), material="CONCRETE/CONCRETEWALL009", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="rim_south_shoal")

    # Oblique Offshore Concrete Breakwater Bastions (phase-continuous UVs!) + Sculpted Displacement Sea-Stack & SE Promontory!
    for poly, z0, z1, smat, tmat, lbl in (
        ([(-2944, -2944), (-1664, -2944), (-1920, -2560), (-2944, -2624)], -128, 160, "CONCRETE/CONCRETEWALL011", "CONCRETE/CONCRETEFLOOR007_HARBOR", "offshore_breakwater_sw"),
        ([(1408, -2944), (2368, -2944), (2176, -2496), (1600, -2560)], -128, 176, "CONCRETE/CONCRETEWALL011B", "CONCRETE/CONCRETEFLOOR007", "offshore_crane_jetty_se"),
    ):
        details.append(make_prism_brush(poly, z0, z1, side_mat=smat, top_mat=tmat, label=lbl))

    # World VIS-blocking core inside offshore sea-stack + sculpted craggy displacement rock outcrop (splits south ocean PVS!)
    m.add_box((-576, -2880, -128), (-256, -2624, 288), material="CONCRETE/CONCRETEWALL003", label="offshore_seastack_core")
    m.add_box((-544, -2848, 448), (-288, -2656, 1344), material="TOOLS/TOOLSSKYBOX", label="offshore_seastack_vis")
    def _seastack_peak(x: float, y: float) -> float:
        nx_u = (x + 416.0) / 300.0
        ny_u = (y + 2752.0) / 192.0
        env = max(0.0, 1.0 - nx_u * nx_u) * max(0.0, 1.0 - ny_u * ny_u)
        return 360.0 * (env ** 0.55) * (0.78 + 0.22 * math.sin(x * 0.025 + y * 0.021))

    m.add_displacement_sheet(
        (-704, -2944, 48),
        (-128, -2560, 64),
        "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002",
        nx=3,
        ny=2,
        height_fn=_seastack_peak,
        alpha_fn=lambda x, y: max(0.0, min(255.0, 140.0 + 100.0 * math.sin(x * 0.015))),
        feather_edges=True,
        feather_width=0.12,
        power=3,
        label="disp_offshore_seastack",
    )
    def _se_prom_peak(x: float, y: float) -> float:
        tx = max(0.0, (x - 2176.0) / 1376.0)
        ty = max(0.0, (y + 2944.0) / 960.0)
        return 640.0 * (0.35 + 0.65 * tx) * (0.55 + 0.45 * ty) + 48.0 * math.sin(x * 0.008) * math.cos(y * 0.009)

    m.add_displacement_sheet(
        (2176, -2944, 48),
        (3552, -2432, 64),
        "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002",
        nx=4,
        ny=2,
        height_fn=_se_prom_peak,
        alpha_fn=lambda x, y: max(0.0, min(255.0, 110.0 + 110.0 * math.cos(x * 0.006 + y * 0.007))),
        feather_edges=True,
        feather_width=0.10,
        power=3,
        label="disp_se_ocean_promontory",
    )

    # Distant harbor skyline landmarks on the offshore jetty & sea-stacks (all grounded cleanly; clear of Welcome Cam #1!)
    m.add_prop("models/props_trainyard/loading_tower.mdl", (1888, -2720, 176), angles=(0, 35, 0), solid=0)
    m.add_prop("models/props_mining/crane001.mdl", (1696, -2688, 176 + 179), angles=(0, 210, 0), solid=0)
    m.add_prop("models/props_vehicles/train_flatcar_container.mdl", (-2368, -2752, 160), angles=(0, 15, 0), solid=0)
    m.add_prop("models/props_vehicles/train_flatcar_container_01c.mdl", (-2368, -2752, 309), angles=(0, 15, 0), solid=0)
    m.add_prop("models/props_docks/dock01_polecluster01b_256.mdl", (64, -2624, 128), angles=(0, 20, 0), solid=0)
    m.add_prop("models/props_docks/dock01_polecluster01b_256.mdl", (1920, -2240, 128), angles=(0, 75, 0), solid=0)
    m.add_prop("models/props_foliage/tree02.mdl", (-416, -2752, 288), angles=(0, 40, 0), solid=0)
    m.add_prop("models/props_foliage/shrub_03b.mdl", (-352, -2720, 288), angles=(0, 80, 0), solid=0)

    # ==================================================================
    # 3. CARVED INTERIOR MASSIFS, 17 SEWN VERTICAL COASTAL CLIFF DISPLACEMENTS & VIS CURTAINS
    # ==================================================================
    for m0, m1, z_mid, z_top, low_mat, top_mat, lbl, add_sky_vis in (
        ((-3200, -1248), (-2496, 2048), 448, 816, "CONCRETE/CONCRETEWALL002A", "CONCRETE/CONCRETEFLOOR007_HARBOR", "bluff_nw_west", True),
        ((-2496, -1344), (-1408, 2048), 448, 816, "CONCRETE/CONCRETEWALL002A", "CONCRETE/CONCRETEFLOOR007_HARBOR", "bluff_nw_east", True),
        ((-1408, 896), (-640, 2048), 224, 880, "CONCRETE/CONCRETEWALL003", "CONCRETE/CONCRETEFLOOR007_HARBOR", "bluff_nw_north_cap", True),
        ((-1408, -512), (-640, 128), 224, 816, "CONCRETE/CONCRETEWALL003", "CONCRETE/CONCRETEFLOOR007_HARBOR", "bluff_west_mid_spur", True),
        ((1664, -256), (1920, 1008), 224, 896, "CONCRETE/CONCRETEWALL003", "CONCRETE/CONCRETEFLOOR007_HARBOR", "spine_drydock_finale", True),
        ((1856, -1024), (2048, -256), 224, 832, "CONCRETE/CONCRETEWALL003", "CONCRETE/CONCRETEFLOOR007_HARBOR", "cliff_east_buttress", True),
        ((2048, -2432), (3552, -576), 192, 880, "CONCRETE/CONCRETEWALL003", "CONCRETE/CONCRETEFLOOR007_HARBOR", "headland_se_radar", True),
        ((-3200, -2112), (-2752, -2048), 384, 576, "CONCRETE/CONCRETEWALL002A", "CONCRETE/CONCRETEFLOOR007_HARBOR", "bluff_sw_depot_s", False),
    ):
        m.add_box((m0[0], m0[1], 0), (m1[0], m1[1], z_mid), material=low_mat, label=f"{lbl}_low")
        m.add_box(
            (m0[0], m0[1], z_mid),
            (m1[0], m1[1], z_top),
            material="CONCRETE/CONCRETEWALL003",
            face_materials={"top": top_mat},
            label=f"{lbl}_high",
        )
        if add_sky_vis:
            ix0, iy0 = m0[0] + 32, m0[1] + 32
            ix1, iy1 = m1[0] - 32, m1[1] - 32
            if ix1 > ix0 + 32 and iy1 > iy0 + 32:
                if lbl == "headland_se_radar":
                    # Airtight VIS wall flush on headland_se_radar (Z=880..1344) joining east rim & east buttress!
                    m.add_box((2048, -1008, z_top), (3680, -960, 1344), material="TOOLS/TOOLSSKYBOX", label=f"{lbl}_vis_n")
                    m.add_box((2080, -2368, z_top), (2112, -1008, 1344), material="TOOLS/TOOLSSKYBOX", label=f"{lbl}_vis_w")
                elif lbl == "bluff_nw_west":
                    m.add_box((-3328, -64, z_top), (-2496, 2016, 1344), material="TOOLS/TOOLSSKYBOX", label=f"{lbl}_vis")
                elif lbl == "bluff_nw_east":
                    m.add_box((-2496, -64, z_top), (-1408, 2016, 1344), material="TOOLS/TOOLSSKYBOX", label=f"{lbl}_vis")
                elif lbl == "bluff_nw_north_cap":
                    m.add_box((-1408, 1440, z_top), (-640, 2048, 1344), material="TOOLS/TOOLSSKYBOX", label=f"{lbl}_vis")
                elif lbl == "bluff_west_mid_spur":
                    # Flush Z=816..1344 VIS curtain sealing continuously from bluff_nw_east to z3_caisson!
                    m.add_box((-1408, -128, z_top), (-640, 96, 1344), material="TOOLS/TOOLSSKYBOX", label=f"{lbl}_vis")
                elif lbl == "cliff_east_buttress":
                    m.add_box((1856, -1024, z_top), (2048, -256, 1344), material="TOOLS/TOOLSSKYBOX", label=f"{lbl}_vis")
                elif lbl == "spine_drydock_finale":
                    m.add_box((1664, -256, z_top), (1920, 1008, 1344), material="TOOLS/TOOLSSKYBOX", label=f"{lbl}_vis")
                else:
                    m.add_box((ix0, iy0, z_top), (ix1, iy1, 1344), material="TOOLS/TOOLSSKYBOX", label=f"{lbl}_vis")

    # Tight Airtight VIS Curtain Bridges strictly flush on solid world roofs/arches (seals Zone 1+2 / Zone 3 / Zone 4 areas!)
    for v0, v1, vlbl in (
        ((-656, -480, 768), (-592, -128, 1344), "vis_bridge_midspur_caisson"),
        ((1104, -480, 768), (1216, -128, 1344), "vis_bridge_caisson_gatehouse_n"),
        ((1152, -848, 608), (1216, -464, 1344), "vis_bridge_caisson_gatehouse_s"),
        ((1680, -848, 608), (1872, -800, 1344), "vis_bridge_gatehouse_buttress"),
        ((1616, 864, 768), (1680, 1024, 1344), "vis_bridge_nquay_spine"),
        ((1568, 1008, 576), (1664, 1216, 1344), "vis_bridge_insp_nquay"),
        ((960, 1520, 576), (1088, 1600, 1344), "vis_bridge_insp_gatehouse"),
        ((976, 2016, 608), (1072, 2240, 1344), "vis_bridge_gatehouse_nrim"),
        ((-96, -2032, 384), (112, -1824, 1344), "vis_curtain_z1_boathouse"),
        ((-3104, -2048, 512), (-3056, -1536, 1344), "vis_curtain_blu_depot"),
        ((-1664, -2048, 592), (-1632, -1552, 1344), "vis_curtain_z1_quay_arch"),
        ((-1392, -1488, 400), (-1344, -976, 1344), "vis_curtain_z1_office"),
        ((208, -1520, 496), (560, -1456, 1344), "vis_curtain_z2_pier_arch"),
        ((576, -1520, 544), (624, -1040, 1344), "vis_curtain_z2_tower"),
        ((672, -1504, 624), (1120, -1056, 1344), "vis_curtain_z2_ship_repair_hall"),
        ((560, -944, 384), (688, -656, 1344), "vis_curtain_z2_watchhouse"),
        ((656, 656, 384), (1200, 816, 1344), "vis_curtain_z3_cat_gallery"),
        ((1232, 560, 384), (1552, 624, 1344), "vis_curtain_z3_ne_buttress"),
        ((2608, -560, 704), (3088, -272, 1344), "vis_curtain_red_vestibule"),
    ):
        m.add_box(v0, v1, material="TOOLS/TOOLSSKYBOX", label=vlbl)

    # 5 Sewn High-Bluff Coastal Headland Crest Displacement Sheets (`add_displacement_sheet`, strictly south/front of flush VIS curtains!)
    def _bluff_crest(x: float, y: float) -> float:
        return 42.0 + 26.0 * math.sin(x * 0.0052) * math.cos(y * 0.0048) + 14.0 * math.sin((x - y) * 0.009)

    def _coastal_alpha(x: float, y: float) -> float:
        return max(0.0, min(255.0, 128.0 + 115.0 * math.sin(x * 0.005 + y * 0.004)))

    def _eval_sheet_top_z(
        x: float,
        y: float,
        mins: tuple[float, float, float],
        maxs: tuple[float, float, float],
        fn,
        fw: float = 0.12,
    ) -> float:
        x0, y0, _ = mins
        x1, y1, z1 = maxs
        tx = min((x - x0) / max(1e-3, x1 - x0), (x1 - x) / max(1e-3, x1 - x0))
        ty = min((y - y0) / max(1e-3, y1 - y0), (y1 - y) / max(1e-3, y1 - y0))
        ex = min(1.0, max(0.0, tx / fw))
        ey = min(1.0, max(0.0, ty / fw))
        fx = ex * ex * (3.0 - 2.0 * ex)
        fy = ey * ey * (3.0 - 2.0 * ey)
        return round(z1 + fn(x, y) * fx * fy, 1)

    m.add_displacement_sheet(
        (-3168, -1216, 816),
        (-1440, -64, 832),
        "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002",
        nx=4,
        ny=3,
        height_fn=_bluff_crest,
        alpha_fn=_coastal_alpha,
        feather_edges=True,
        power=3,
        label="disp_bluff_nw_crest",
    )
    m.add_displacement_sheet(
        (-1376, -480, 816),
        (-672, -128, 832),
        "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002",
        nx=3,
        ny=2,
        height_fn=_bluff_crest,
        alpha_fn=_coastal_alpha,
        feather_edges=True,
        power=3,
        label="disp_bluff_mid_spur",
    )
    m.add_displacement_sheet(
        (-1376, 928, 880),
        (-672, 1440, 896),
        "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002",
        nx=3,
        ny=2,
        height_fn=_bluff_crest,
        alpha_fn=_coastal_alpha,
        feather_edges=True,
        power=3,
        label="disp_bluff_ncap_crest",
    )
    m.add_displacement_sheet(
        (-1376, 2048, 880),
        (3552, 2240, 896),
        "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002",
        nx=5,
        ny=2,
        height_fn=_bluff_crest,
        alpha_fn=_coastal_alpha,
        feather_edges=True,
        power=3,
        label="disp_bluff_nrim_crest",
    )
    m.add_displacement_sheet(
        (2112, -2368, 880),
        (3520, -1008, 896),
        "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002",
        nx=4,
        ny=3,
        height_fn=_bluff_crest,
        alpha_fn=_coastal_alpha,
        feather_edges=True,
        power=3,
        label="disp_bluff_se_headland",
    )

    # 17 SEWN VERTICAL COASTAL CLIFF DISPLACEMENT SHEETS (`face="north"|"south"|"east"|"west"`)!
    # Replaces flat brush rock cliffs across all 4 zones with craggy stratified coastal basalt & mossy ledges!
    def _cliff_relief(u: float, z: float) -> float:
        strata = 16.0 * math.sin(z * 0.017 + 0.45 * math.cos(u * 0.006))
        crag = 22.0 * (0.5 + 0.5 * math.sin(u * 0.009 + z * 0.007)) + 12.0 * math.cos(u * 0.016 - z * 0.012)
        return max(8.0, 20.0 + strata + crag)

    def _cliff_alpha(u: float, z: float) -> float:
        return max(0.0, min(255.0, (z - 340.0) * 0.42 + 60.0 * math.sin(u * 0.007)))

    vertical_cliff_specs: list[tuple[tuple[float, float, float], tuple[float, float, float], str, str, int, int, str]] = [
        # Zone 1 Western & Northern Headland Cliffs
        ((-3200, -2944, 192), (-3184, -2080, 832), "east", "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002", 3, 2, "disp_cliff_rim_w_s"),
        ((-3200, -2080, 544), (-3184, -1248, 832), "east", "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002", 3, 2, "disp_cliff_rim_w_n"),
        ((-3200, -1248, 464), (-2496, -1232, 816), "south", "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002", 3, 2, "disp_cliff_nw_w_s"),
        ((-2496, -1344, 400), (-1408, -1328, 816), "south", "CP_SUNSHINE/NATURE/BLENDROCKTOGRASS001", 4, 2, "disp_cliff_nw_e_s"),
        ((-1408, -1344, 400), (-1392, -512, 816), "east", "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002", 3, 2, "disp_cliff_nw_e_e"),
        # Zone 1 / CP 1 North-West Mid-Spur Cliff (dramatic backdrop directly behind CP 1 Freight Quay!)
        ((-1408, -512, 192), (-640, -496, 816), "south", "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002", 4, 2, "disp_cliff_mid_spur_s"),
        # Zone 3 West Terrace 3-Sided Coastal Amphitheater Cliffs
        ((-1408, 128, 240), (-1392, 896, 816), "east", "CP_SUNSHINE/NATURE/BLENDROCKTOGRASS001", 4, 2, "disp_cliff_west_terrace_w"),
        ((-1408, 112, 240), (-640, 128, 816), "north", "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002", 3, 2, "disp_cliff_mid_spur_n"),
        ((-1408, 896, 240), (-640, 912, 880), "south", "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002", 3, 2, "disp_cliff_ncap_s"),
        # Zone 3 Sunken Drydock West Cliffs (above Mid Spawn & behind CP 3 Sunken Drydock!)
        ((-640, -512, 448), (-624, 128, 816), "east", "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002", 3, 2, "disp_cliff_mid_spur_e"),
        ((-640, 896, 224), (-624, 2048, 880), "east", "CP_SUNSHINE/NATURE/BLENDROCKTOGRASS001", 4, 2, "disp_cliff_ncap_e"),
        # Zone 2 East Headland Sea-Cliff & CP 2 East Buttress Cliff (starts at Z=144 above sheer seawall -> 0 pocket trap!)
        ((2032, -2432, 144), (2048, -576, 880), "west", "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002", 5, 2, "disp_cliff_se_headland_w"),
        ((1840, -1024, 224), (1856, -256, 832), "west", "CP_SUNSHINE/NATURE/BLENDROCKTOGRASS001", 3, 2, "disp_cliff_east_buttress_w"),
        # Zone 3 East Drydock Spine Cliff
        ((1648, -256, 224), (1664, 1008, 896), "west", "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002", 4, 2, "disp_cliff_spine_w"),
        # Zone 3/4 North Rim Coastal Headland Cliffs
        ((-640, 2032, 224), (832, 2048, 880), "south", "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002", 4, 2, "disp_cliff_north_rim_w"),
        ((832, 2032, 384), (1920, 2048, 880), "south", "CP_SUNSHINE/NATURE/BLENDROCKTOGRASS001", 4, 2, "disp_cliff_north_rim_e"),
        # Zone 4 East Rim Cliff & SE Radar Headland North Cliff
        ((3536, 320, 400), (3552, 2048, 960), "west", "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002", 5, 2, "disp_cliff_east_rim_z4"),
        ((2048, -592, 544), (3552, -576, 880), "north", "CP_SUNSHINE/NATURE/BLENDROCKTOGRASS001", 4, 2, "disp_cliff_se_radar_n"),
    ]
    for cmin, cmax, cface, cmat, cnx, cny, clbl in vertical_cliff_specs:
        m.add_displacement_sheet(
            cmin,
            cmax,
            cmat,
            nx=cnx,
            ny=cny,
            height_fn=_cliff_relief,
            alpha_fn=_cliff_alpha,
            feather_edges=True,
            feather_width=0.12,
            power=3,
            face=cface,  # type: ignore[arg-type]
            label=clbl,
        )

    # Coastal Retaining Tide-Ledge & Sculpted SE Radar Ridge Peak (zero flat cliff walls!)
    details.append(
        make_prism_brush(
            [(-2752, -2368), (-2432, -2368), (-2432, -2272), (-2816, -2272)],
            -128,
            108,
            side_mat="CONCRETE/CONCRETEWALL003",
            top_mat="CONCRETE/CONCRETEFLOOR007_HARBOR",
            label="oblique_z1_tide_ledge_w",
        )
    )
    m.add_displacement_sheet(
        (2112, -2176, 880),
        (3520, -1008, 896),
        "CP_SUNSHINE/NATURE/BLENDROCKTOGRASS001",
        nx=4,
        ny=3,
        height_fn=lambda x, y: 180.0 * max(0.0, (x - 2112.0) / 1408.0) * (0.6 + 0.4 * math.sin(y * 0.005)) + 32.0 * math.cos(x * 0.008),
        alpha_fn=_coastal_alpha,
        feather_edges=True,
        power=3,
        label="disp_radar_ridge_crest",
    )

    # Grounded coastal pines, rock outcrops & shrubs (ALL firmly seated on real solid bluff tops / crests, 0 floating!)
    for tx, ty, tz, tyaw, tmdl in (
        (-3104, -1236, 816, 50, "models/props_foliage/tree01.mdl"),
        (-2432, -1332, 816, 25, "models/props_foliage/tree02.mdl"),
        (-1920, -1332, 816, 120, "models/props_foliage/tree01.mdl"),
        (-1152, -496, 816, 65, "models/props_foliage/tree02.mdl"),
        (-832, -496, 816, 155, "models/props_foliage/tree01.mdl"),
        (-1024, 908, 880, 40, "models/props_foliage/tree02.mdl"),
        (-768, 908, 880, 110, "models/props_foliage/tree01.mdl"),
        (2560, -1792, 912, 85, "models/props_foliage/tree02.mdl"),
        (2560, -1664, 912, 190, "models/props_foliage/tree01.mdl"),
        (3136, -1536, 948, 70, "models/props_foliage/tree01.mdl"),
    ):
        m.add_prop(tmdl, (tx, ty, tz), angles=(0, tyaw, 0), solid=0)
    for rx, ry, rz, ryaw, rmdl in (
        (-1536, -1344, 192, 30, "models/props_mining/rock002.mdl"),
        (2240, -2240, 880, 160, "models/props_mining/rock003.mdl"),
        (-1088, 1280, 880, 15, "models/props_mining/rock002.mdl"),
    ):
        m.add_prop(rmdl, (rx, ry, rz), angles=(0, ryaw, 0), solid=6)
    for sx, sy, sz, syaw, smdl in (
        (-2176, -1332, 816, 10, "models/props_foliage/shrub_01a.mdl"),
        (-960, -496, 816, 70, "models/props_foliage/shrub_03a.mdl"),
        (-896, 908, 880, 130, "models/props_foliage/shrub_03b.mdl"),
        (2544, -1600, 912, 45, "models/props_foliage/shrub_03c.mdl"),
    ):
        m.add_prop(smdl, (sx, sy, sz), angles=(0, syaw, 0), solid=0)

    # ==================================================================
    # 4. OPEN COASTAL OCEAN WATER BASIN & 100% WALL-TO-WALL SEABED LETHAL HAZARDS (Z=-128..64)
    # ==================================================================
    _add_water_hazard(m, -3200, -2944, -2560, -2112, 64.0, "ocean_west_far", base_z=-128.0)
    _add_water_hazard(m, -2560, -2944, -2432, -2272, 64.0, "ocean_west_notch", base_z=-128.0)
    _add_water_hazard(m, -2432, -2944, -960, -2544, 64.0, "ocean_west_channel", base_z=-128.0)
    _add_water_hazard(m, -960, -2944, 224, -2512, 64.0, "ocean_customs_cove", base_z=-128.0)
    _add_water_hazard(m, 224, -2944, 2176, -2048, 64.0, "ocean_crane_pier_south", base_z=-128.0)
    _add_water_hazard(m, 1920, -2048, 2048, -1024, 64.0, "ocean_pierhead_east", base_z=-128.0)
    # Wall-to-wall ocean seabed safety kill sweep covering 100% of reachable water/seabed (strictly clear of Z=80 waterside route!)
    for h0, h1, hlbl in (
        ((-3200, -3072, -128), (3552, -2544, 76), "seabed_kill_south_full"),
        ((-960, -2544, -128), (224, -2512, 76), "seabed_kill_customs_cove"),
        ((224, -2544, -128), (3552, -2048, 84), "seabed_kill_crane_pier_s"),
        ((-3200, -2544, -128), (-2432, -2064, 84), "seabed_kill_west_bay"),
        ((1920, -2048, -128), (2176, -960, 116), "seabed_kill_east_cove"),
    ):
        m.vmf.add_entity(
            Entity(
                classname="trigger_hurt",
                properties={"damage": "1000", "damagetype": "32", "spawnflags": "1"},
                brushes=[Brush.box(h0, h1, material="TOOLS/TOOLSTRIGGER", label=hlbl)],
            )
        )
    m.vmf.add_entity(
        Entity(
            classname="water_lod_control",
            properties={
                "origin": "1024 -2304 128",
                "cheapwaterstartdistance": "1200",
                "cheapwaterenddistance": "2400",
            },
        )
    )

    # Coastal Timber Pilings, Crossbeams & Dock Fenders along the waterfront
    # Outer water pilings at X=1936 set solid=0 to guarantee zero walk-in trap pocket against east seawall!
    for px, py, pyaw, pmdl, psol in (
        (256, -2068, 90, "models/props_docks/dock01_polecluster01b_256.mdl", 0),
        (512, -2068, 90, "models/props_docks/dock01_polecluster01c_256.mdl", 0),
        (800, -2068, 90, "models/props_docks/dock01_polecluster01b_256.mdl", 0),
        (1088, -2068, 90, "models/props_docks/dock01_polecluster01c_256.mdl", 0),
        (1376, -2068, 90, "models/props_docks/dock01_polecluster01b_256.mdl", 0),
        (1664, -2068, 90, "models/props_docks/dock01_polecluster01c_256.mdl", 0),
        (1936, -1824, 0, "models/props_docks/dock01_polecluster01b_256.mdl", 0),
        (1936, -1536, 0, "models/props_docks/dock01_polecluster01c_256.mdl", 0),
        (1936, -1248, 0, "models/props_docks/dock01_polecluster01b_256.mdl", 0),
        (-1600, -2564, 90, "models/props_docks/dock01_polecluster01b_256.mdl", 0),
        (-1024, -2564, 90, "models/props_docks/dock01_polecluster01c_256.mdl", 0),
        (-320, -2532, 90, "models/props_docks/dock01_polecluster01b_256.mdl", 0),
    ):
        m.add_prop(pmdl, (px, py, 128), angles=(0, pyaw, 0), solid=psol)
    for bx, by, byaw in (
        (368, -2056, 0),
        (944, -2056, 0),
        (1520, -2056, 0),
        (1924, -1680, 90),
        (1924, -1392, 90),
    ):
        m.add_prop("models/props_docks/dock01_crossbeam01a.mdl", (bx, by, 92), angles=(0, byaw, 0), solid=0)
    for tx in (-2240, -1792, -1280, 384, 704, 1024, 1344):
        ty = -2550 if tx < -640 else -2054
        m.add_prop("models/props_2fort/tire001.mdl", (tx, ty, 104), angles=(90, 90, 0), solid=0)

    # ==================================================================
    # 5. ZONE 1: BLU COASTAL FREIGHT DEPOT (Z=256 -> 192) -> OPEN SEASIDE CARGO QUAY CP 1 (-192, -720, 192)
    # Multi-lane: North Freight Shed/Office + Central Cart Rail + South Waterfront Cargo Boardwalk + Z=80 Lower Waterside Maintenance Route!
    # ==================================================================
    m.add_box((-3200, -2112, 0), (-1856, -1344, 256), material="CONCRETE/CONCRETEWALL002A", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z1_blu_terrace_slab")
    m.add_box((-3200, -1344, 0), (-2496, -1248, 256), material="CONCRETE/CONCRETEWALL002A", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z1_blu_exit2_apron_slab")
    m.add_box((-1856, -2112, 0), (-1344, -1344, 192), material="CONCRETE/CONCRETEWALL002A", label="z1_grade_ramp_base")
    # Eased 2-segment Freight Grade Ramp (1:6.86 main Z=256->200 + 1:16 easing apron Z=200->192 -> full flatbed rear-step clearance!)
    m.add_box((-1856, -1952, 192), (-1472, -1632, 200), material="CONCRETE/CONCRETEWALL002A", label="z1_freight_grade_ramp_sub")
    m.add_ramp((-1856, -1952, 200), (-1472, -1632, 256), ascend_toward="-x", material="CONCRETE/CONCRETEFLOOR007_HARBOR", label="z1_freight_grade_ramp")
    m.add_ramp((-1472, -1952, 192), (-1344, -1632, 200), ascend_toward="-x", material="CONCRETE/CONCRETEFLOOR007_HARBOR", label="z1_freight_grade_ramp_ease")
    m.add_box((-1856, -2064, 192), (-1664, -1952, 256), material="CONCRETE/CONCRETEWALL002A", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z1_grade_curb_sw")
    m.add_box((-1856, -1632, 192), (-1664, -1536, 256), material="CONCRETE/CONCRETEWALL002A", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z1_grade_curb_nw")
    # Extended west to X=-1408 over Y=-1344..-512 (non-overlapping with z1_grade_ramp_base!) to seal the west quay pit!
    m.add_box((-1408, -1344, 0), (-1344, -512, 192), material="CONCRETE/CONCRETEWALL002A", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z1_freight_quay_west_fill")
    # Foundation under Zone 1 quay carves Z=80..180 for the Under-Quay Waterside Maintenance Vault (-608..96, -2112..-1856) + North Courtyard Stair (-224..-96, -2048..-1824)!
    m.add_box((-1344, -2112, 0), (128, -512, 80), material="CONCRETE/CONCRETEWALL002A", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z1_freight_quay_sub_low")
    _add_slab_with_cutouts(
        m,
        -1344.0,
        -2112.0,
        128.0,
        -512.0,
        80.0,
        180.0,
        [
            (-608.0, -2112.0, 96.0, -1856.0),
            (-224.0, -2112.0, -96.0, -1952.0),
        ],
        material="CONCRETE/CONCRETEWALL002A",
        label="z1_freight_quay_sub",
    )
    _add_slab_with_cutouts(
        m,
        -1344.0,
        -2112.0,
        128.0,
        -512.0,
        180.0,
        192.0,
        [
            (-1328.0, -2064.0, -656.0, -1920.0),
            (-1344.0, -832.0, -1184.0, -528.0),
            (-224.0, -2112.0, -96.0, -1952.0),
        ],
        material="CONCRETE/CONCRETEWALL002A",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"},
        label="z1_freight_quay_slab",
    )
    # PLAYABLE DISPLACEMENT SHEETS IN ZONE 1 QUAY (coastal gravel/grass verges flanking the diagonal track!)
    m.add_displacement_sheet(
        (-1328, -2064, 180),
        (-656, -1920, 192),
        "NATURE/BLENDCONCRETETOGRASS001",
        nx=4,
        ny=2,
        height_fn=lambda x, y: 14.0 * (0.5 + 0.5 * math.sin(x * 0.012) * math.cos(y * 0.018)),
        alpha_fn=_coastal_alpha,
        feather_edges=True,
        feather_width=0.18,
        power=3,
        label="disp_play_z1_quay_south",
    )
    m.add_displacement_sheet(
        (-1344, -832, 180),
        (-1184, -528, 192),
        "NATURE/BLENDGROUNDTOCONCRETE001",
        nx=2,
        ny=2,
        height_fn=lambda x, y: 16.0 * (0.5 + 0.5 * math.cos(x * 0.016) * math.sin(y * 0.014)),
        alpha_fn=_coastal_alpha,
        feather_edges=True,
        feather_width=0.18,
        power=3,
        label="disp_play_z1_nw_verge",
    )

    # South Waterfront Cargo Boardwalk (Z=192) + Lower Tide Timber Wharf (Z=128) + DEEPER Z=80 WATERSIDE LOWER MAINTENANCE ROUTE!
    m.add_box((-2560, -2272, 0), (-640, -2112, 192), material="WOOD/WALL007", face_materials={"top": "WOOD/WOOD_FLOOR001"}, label="z1_south_boardwalk_slab")
    m.add_box((-2432, -2544, -128), (-960, -2272, 112), material="WOOD/WALL007", label="z1_lower_tide_wharf_sub")
    _add_slab_with_cutouts(
        m,
        -2432.0,
        -2544.0,
        -960.0,
        -2272.0,
        112.0,
        128.0,
        [(-2080.0, -2528.0, -1088.0, -2288.0)],
        material="WOOD/WALL007",
        face_materials={"top": "WOOD/WOOD_FLOOR001"},
        label="z1_lower_tide_wharf",
    )
    # PLAYABLE DISPLACEMENT SHEET 1 (nx=4, ny=2 -> 8 sewn tiles): Eroded Coastal Tidal Silt & Cobble Bank on Lower Wharf!
    def _z1_silt_bank(x: float, y: float) -> float:
        return 26.0 * (0.5 + 0.5 * math.sin((x + 1536.0) * 0.008) * math.cos((y + 2408.0) * 0.015)) + 10.0 * math.sin(x * 0.019)

    m.add_displacement_sheet(
        (-2080, -2528, 112),
        (-1088, -2288, 128),
        "COALMINES/BLENDBEACH_TO_BEACH",
        nx=4,
        ny=2,
        height_fn=_z1_silt_bank,
        alpha_fn=_coastal_alpha,
        feather_edges=True,
        feather_width=0.16,
        power=3,
        label="disp_play_z1_silt_wharf",
    )
    m.add_ramp((-2240, -2400, 128), (-2112, -2272, 192), ascend_toward="+y", material="WOOD/WOOD_WALL004", slope_material="METAL/METALSTAIR001A", label="z1_lower_wharf_stair_w")
    m.add_ramp((-1088, -2400, 128), (-960, -2272, 192), ascend_toward="+y", material="WOOD/WOOD_WALL004", slope_material="METAL/METALSTAIR001A", label="z1_lower_wharf_stair_e")
    _add_detail_box(details, (-2432, -2544, 128), (-960, -2528, 144), "WOOD/WOOD_WALL004", label="z1_lower_wharf_coping")
    # Z=80 DEEPER WATERSIDE LOWER MAINTENANCE ROUTE (112 HU below Z=192 Zone 1 track & >512 HU off-track, 3 independent <=1:2 exits!)
    m.add_box((-960, -2512, 0), (224, -2112, 80), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z1_waterside_maint_deck")
    _add_detail_box(details, (-960, -2512, 80), (224, -2496, 96), "WOOD/WOOD_WALL004", label="z1_waterside_maint_coping")
    # Exit 1 (West 1:2 ramp: 96 run x 48 rise Z=80->128 onto z1_lower_tide_wharf, clear of lower_wharf_stair_e!)
    m.add_ramp((-960, -2496, 80), (-864, -2368, 128), ascend_toward="-x", material="WOOD/WOOD_WALL004", slope_material="METAL/METALSTAIR001A", label="z1_waterside_exit_w")
    _add_stepped_stair_detail(details, (-960, -2496, 80), (-864, -2368, 128), ascend_toward="-x", label="z1_ws_st_w")
    # Exit 2 (East 1:2 ramp: 96 run x 48 rise Z=80->128 onto z2_low_pier_sw_corner with solid foundation underneath!)
    m.add_box((128, -2112, 0), (224, -2048, 80), material="CONCRETE/CONCRETEWALL003", label="z1_waterside_exit_e_base")
    m.add_ramp((128, -2144, 80), (224, -2048, 128), ascend_toward="+y", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="z1_waterside_exit_e")
    _add_stepped_stair_detail(details, (128, -2144, 80), (224, -2048, 128), ascend_toward="+y", label="z1_ws_st_e")
    # Exit 3 (North 1:2 Courtyard Stair: 224 run x 112 rise Z=80->192 with 160-HU flat Z=192 bridge landing between Annex & Boathouse!)
    m.add_ramp((-224, -2176, 80), (-96, -1952, 192), ascend_toward="+y", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="z1_waterside_exit_n")
    _add_stepped_stair_detail(details, (-224, -2176, 80), (-96, -1952, 192), ascend_toward="+y", label="z1_ws_st_n")
    # Under-Quay Maintenance Vault South Seawall Facade with wide open arched bays clear of Exit 3 ramp!
    m.add_box((-608, -2112, 80), (-488, -2096, 180), material="CONCRETE/CONCRETEWALL009", label="z1_underquay_wall_w")
    m.add_box((-344, -2112, 80), (-224, -2096, 180), material="CONCRETE/CONCRETEWALL009", label="z1_underquay_wall_m")
    m.add_box((32, -2112, 80), (96, -2096, 180), material="CONCRETE/CONCRETEWALL009", label="z1_underquay_wall_e")
    for wx in (-416, -256, -40):
        _add_light_spot(m, (wx, -1984, 174), pitch=-90, yaw=0, color="205 232 255 380")
        m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (wx, -1984, 178), angles=(0, 0, 0), solid=0)
        m.add_light_glow((wx, -1984, 170), color="205 232 255", scale=0.25, renderamt=120)
    m.add_prop("models/props_2fort/miningcrate001.mdl", (-560, -2384, 80), angles=(0, 15, 0), solid=6)
    m.add_prop("models/props_hydro/water_barrel_cluster.mdl", (-128, -2384, 80), angles=(0, 35, 0), solid=6)
    m.add_prop("models/props_2fort/oildrum.mdl", (-352, -1920, 80), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_2fort/oildrum.mdl", (-312, -1920, 80), angles=(0, 45, 0), solid=6)
    m.add_pickup("health_medium", (-416, -2288, 80))
    m.add_pickup("ammo_medium", (-288, -2288, 80))
    m.add_pickup("health_small", (-416, -1952, 80))
    m.add_prop("models/props_vehicles/train_flatcar_container.mdl", (-2288, -2448, 128), angles=(0, 0, 0), solid=6)
    m.add_pickup("health_medium", (-2112, -2432, 128))
    m.add_pickup("ammo_medium", (-1024, -2432, 128))
    m.add_ramp((-2560, -2240, 192), (-2432, -2112, 256), ascend_toward="-x", material="WOOD/WOOD_WALL004", slope_material="METAL/METALSTAIR001A", label="z1_boardwalk_ramp_w")
    m.add_box((-2752, -2272, 0), (-2560, -2112, 256), material="CONCRETE/CONCRETEWALL002A", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z1_boardwalk_landing_w")
    _add_detail_box(details, (-2752, -2272, 256), (-2560, -2256, 272), "WOOD/WOOD_WALL004", label="z1_bw_coping_w")
    _add_detail_box(details, (-2560, -2272, 192), (-2240, -2256, 208), "WOOD/WOOD_WALL004", label="z1_bw_coping_e1")
    _add_detail_box(details, (-2112, -2272, 192), (-1088, -2256, 208), "WOOD/WOOD_WALL004", label="z1_bw_coping_e2")
    _add_detail_box(details, (-960, -2272, 192), (-640, -2256, 208), "WOOD/WOOD_WALL004", label="z1_bw_coping_e3")
    m.add_prop("models/props_vehicles/train_flatcar_container_01c.mdl", (-1856, -2176, 192), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_2fort/miningcrate001.mdl", (-1152, -2192, 192), angles=(0, 15, 0), solid=6)
    m.add_pickup("health_small", (-1472, -2192, 192))
    m.add_pickup("ammo_medium", (-896, -2192, 192))

    # Low waterfront curb separating boardwalk & quay (open passages at X=-2656, -1536, -960, -160!)
    m.add_box((-3200, -2112, 256), (-2752, -2064, 304), material="CONCRETE/CONCRETEWALL009", label="z1_seawall_high_w")
    m.add_box((-2432, -2112, 256), (-1856, -2064, 304), material="CONCRETE/CONCRETEWALL009", label="z1_seawall_high_e")
    m.add_box((-640, -2112, 192), (-224, -2064, 240), material="CONCRETE/CONCRETEWALL009", label="z1_seawall_low_w")
    m.add_box((-96, -2112, 192), (128, -2064, 240), material="CONCRETE/CONCRETEWALL009", label="z1_seawall_low_e")
    for b_x in (-2432, -1984, -1472, -1088, -640, 0):
        b_z = 128 if -2432 <= b_x <= -1088 else 80
        by_wall = -2544 if -2432 <= b_x <= -1088 else -2512
        details.append(
            make_prism_brush(
                [(b_x - 32, by_wall), (b_x + 32, by_wall), (b_x + 20, by_wall - 48), (b_x - 20, by_wall - 48)],
                64,
                b_z,
                side_mat="WOOD/WALL007",
                top_mat="CONCRETE/CONCRETEFLOOR007",
                label=f"z1_seawall_buttress_{b_x}",
            )
        )
        cleat_z = b_z + 16
        cleat_y = by_wall + 8
        m.add_prop("models/props_harbor/dock_cleat01_small.mdl", (b_x, cleat_y, cleat_z), angles=(0, 90, 0), solid=0)

    # INITIAL BLU SPAWN — "Coastal Freight Depot" (Z=256, 2 INDEPENDENT EXITS, >= 256 x 384 HU Exit 2 apron!)
    blu_depot_room = _add_multi_exit_spawn_room(
        m,
        details,
        team="blu",
        name_prefix="blu_spawn_depot",
        mins=(-3136, -2048, 256),
        maxs=(-2816, -1536, 480),
        exits=[
            {"face": "+x", "center": -1792.0, "width": 208.0, "height": 176.0},
            {"face": "+y", "center": -2960.0, "width": 160.0, "height": 160.0},
        ],
        wall_mat="METAL/WALL014B_HARBOR",
        floor_mat="CONCRETE/CONCRETEFLOOR003",
        ceil_mat="METAL/IBEAM001",
        locker_origin=(-2976, -2026, 256),
        locker_yaw=90.0,
        spawn_yaw=0.0,
        spawn_bounds=(-3072.0, -1920.0, -2880.0, -1600.0),
        cols=3,
        rows=4,
        start_disabled=False,
        door_start_disabled=True,
        gable_axis="y",
        gable_height=64.0,
    )
    # Screened Exit 2 baffle leaving a 256 x 384 HU straight north apron + 176 HU clear east exit lane!
    m.add_box((-2752, -1536, 256), (-2704, -1424, 448), material="CONCRETE/CONCRETEWALL011", label="blu_exit2_baffle")
    m.add_box((-3136, -1504, 432), (-2704, -1248, 464), material="METAL/IMETAL005", label="blu_exit2_canopy")
    _add_light_spot(m, (-2960, -1392, 424), pitch=-85, yaw=0, color="200 230 255 420")
    m.add_prop("models/props_trainyard/awning001.mdl", (-2780, -1792, 448), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/chimney006.mdl", (-2976, -1664, 552), angles=(0, 0, 0))
    m.add_prop("models/props_2fort/chimney005.mdl", (-2912, -1952, 552), angles=(0, 0, 0))
    m.add_prop("models/props_lights/lamp001.mdl", (-2780, -1648, 468), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_lights/lamp001.mdl", (-2780, -1936, 468), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (-2700, -1472, 368), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/locker001.mdl", (-3114, -1984, 256), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/fire_extinguisher.mdl", (-2818, -1600, 296), angles=(0, 180, 0), solid=0)

    # Cliff-Integrated North Freight Shed (Z=256 floor, Z=400 walkable roof deck, 1:2 west ramp & 1:4 east ramp)
    _add_walkable_building(
        m,
        details,
        -2368,
        -1536,
        -1856,
        -1344,
        256,
        384,
        wall_mat="METAL/WALL014_HARBOR",
        roof_mat="METAL/FLOORPLATE01",
        door_sides=("south", "east"),
        door_width=128,
        door_height=128,
        roof_deck=True,
        label="z1_freight_shed",
    )
    m.add_ramp((-2656, -1504, 256), (-2368, -1376, 400), ascend_toward="+x", material="METAL/FLOORPLATE01", slope_material="METAL/METALSTAIR001A", label="z1_shed_ramp_west")
    _add_stepped_stair_detail(details, (-2656, -1504, 256), (-2368, -1376, 400), ascend_toward="+x", label="z1_shed_st")
    m.add_ramp((-1856, -1504, 192), (-1600, -1344, 256), ascend_toward="-x", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="z1_shed_ramp_east")
    m.add_prop("models/props_trainyard/handrail128.mdl", (-2240, -1528, 400), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (-2048, -1528, 400), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_2fort/window004.mdl", (-2240, -1536, 336), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_2fort/window004.mdl", (-1984, -1536, 336), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_farm/vent001.mdl", (-1920, -1536, 344), angles=(0, 270, 0), solid=0)

    # Mid-Quay Overhead Container Gantry Archway (320 x 320 opening clears Z=256->192 slope!)
    m.add_wall_with_opening(
        (-1664, -2064, 192),
        (-1536, -1536, 592),
        axis="y",
        opening_center=-1792,
        opening_width=320,
        opening_height=320,
        material="CONCRETE/CONCRETEWALL_ISLAND001C",
        label="z1_quay_gantry_arch",
    )
    _add_detail_box(details, (-1680, -1968, 512), (-1520, -1616, 536), "METAL/IBEAM001", label="z1_quay_gantry_lintel")
    _add_steel_truss_span(details, -1648, -2064, -1552, -1536, 536, 592, axis="y", bays=5, label="z1_quay_truss")
    m.add_prop("models/props_trainyard/crane_box001.mdl", (-1600, -1792, 592), angles=(0, 0, 0), solid=0)
    _add_light_spot(m, (-1600, -1792, 504), pitch=-90, yaw=0, color="255 224 168 480")

    # Shipping Containers & Harbor Cargo Dressing (ALL strictly outside >= 160 HU Lil' Chew Chew corridor!)
    m.add_prop("models/props_vehicles/train_flatcar_container.mdl", (-2112, -2016, 256), angles=(0, 0, 0))
    m.add_prop("models/props_vehicles/train_flatcar_container_01b.mdl", (-1280, -2016, 192), angles=(0, 0, 0))
    m.add_prop("models/props_urban/urban_shipping_container02.mdl", (-2624, -2752, 160), angles=(0, 15, 0), solid=0)
    m.add_prop("models/props_vehicles/pickup03.mdl", (-2560, -2004, 256), angles=(0, 0, 0))
    m.add_prop("models/props_island/small_yeti_container01.mdl", (-1504, -1424, 192), angles=(0, 0, 0))
    m.add_prop("models/props_farm/pallet001.mdl", (-1440, -1440, 192), angles=(0, 12, 0))
    m.add_prop("models/props_farm/spool_rope.mdl", (-1488, -1496, 216), angles=(0, 0, 0))
    m.add_prop("models/props_farm/wooden_barrel.mdl", (-2432, -1600, 286), angles=(0, 0, 0))
    m.add_prop("models/props_farm/welding_machine01.mdl", (-2288, -1408, 256), angles=(0, 45, 0))
    m.add_prop("models/props_well/hand_truck01.mdl", (-2288, -1472, 256), angles=(0, 210, 0))
    m.add_prop("models/props_farm/oilcan01.mdl", (-1472, -1504, 192), angles=(0, 0, 0))
    m.add_prop("models/props_farm/oilcan02.mdl", (-1440, -1512, 192), angles=(0, 35, 0))
    m.add_prop("models/props_farm/box_cluster01.mdl", (-832, -1984, 192), angles=(0, 25, 0))
    m.add_prop("models/props_2fort/miningcrate002.mdl", (-784, -1984, 192), angles=(0, 12, 0))
    # Rotated 180 deg so overhanging lamp arm extends INWARD over solid concrete quay (0 floating AABB!)
    m.add_prop("models/props_lights/lamp002.mdl", (-2176, -2044, 256), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_lights/lamp002.mdl", (-1216, -2044, 192), angles=(0, 180, 0), solid=0)

    # Harbor Control Office hugging west bluff beside the sweeping diagonal approach to CP 1 (>= 200 HU clear of cart!)
    _add_walkable_building(
        m,
        details,
        -1408,
        -1504,
        -1216,
        -960,
        192,
        384,
        wall_mat="CONCRETE/CONCRETEWALL_ISLAND001C",
        roof_mat="METAL/IMETAL005",
        door_sides=("north", "south", "east"),
        door_width=128,
        door_height=136,
        gable_height=56,
        gable_axis="y",
        label="z1_harbor_control_office",
    )
    m.add_prop("models/props_2fort/window004d.mdl", (-1214, -1376, 288), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/window004d.mdl", (-1214, -1040, 288), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_farm/conduit01.mdl", (-1214, -1232, 344), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_farm/gutter_pipe_128.mdl", (-1212, -964, 320), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/chimney003.mdl", (-1312, -1232, 444), angles=(0, 0, 0))
    m.add_prop("models/props_spytech/work_table001.mdl", (-1344, -1232, 192), angles=(0, 0, 0))
    m.add_prop("models/props_spytech/terminal_chair.mdl", (-1296, -1232, 192), angles=(0, 180, 0))

    # TWO-STORY L-SHAPED CUSTOMS WAREHOUSE + WALKABLE SOUTH CARGO ANNEX + BLU FORWARD SPAWN 1
    # Zero blank baffles: South Customs Annex is a walkable ground-floor pass-through with 2 areaportals,
    # and Seaside Boathouse Passage connects Zone 1 boardwalk cleanly down to Zone 2 Crane Pier!
    blu_customs_room = _add_multi_exit_spawn_room(
        m,
        details,
        team="blu",
        name_prefix="blu_spawn_customs",
        mins=(-608, -1760, 192),
        maxs=(-256, -1376, 384),
        exits=[{"face": "+x", "center": -1568.0, "width": 176.0, "height": 160.0}],
        wall_mat="METAL/WALL014B_HARBOR",
        floor_mat="CONCRETE/CONCRETEFLOOR003",
        ceil_mat="METAL/IBEAM001",
        locker_origin=(-432, -1738, 192),
        locker_yaw=90.0,
        spawn_yaw=0.0,
        spawn_bounds=(-544.0, -1648.0, -320.0, -1440.0),
        cols=3,
        rows=4,
        start_disabled=True,
        gable_axis="y",
        gable_height=0.0,
    )
    _add_walkable_building(
        m,
        details,
        -640,
        -2064,
        -224,
        -1792,
        192,
        368,
        wall_mat="METAL/WALL014B_HARBOR",
        roof_mat="METAL/IMETAL005",
        door_sides=("west", "east"),
        door_width=144,
        door_height=144,
        light_color="220 238 255 340",
        label="z1_south_customs_annex",
    )
    m.add_box((-640, -2064, 384), (-224, -1792, 560), material="METAL/WALL014B_HARBOR", label="z1_south_customs_upper")
    m.add_box((-640, -1792, 416), (-224, -1344, 560), material="METAL/WALL014B_HARBOR", label="z1_customs_upper_room")
    _add_detail_gable(
        details,
        -640,
        -2064,
        -224,
        -1344,
        560,
        64,
        ridge_axis="y",
        wall_mat="METAL/WALL014B_HARBOR",
        roof_mat="METAL/IMETAL005",
        overhang=12,
        label="z1_customs_upper_gable",
    )
    m.add_box((-352, -2032, 560), (-288, -1376, 1344), material="TOOLS/TOOLSSKYBOX", label="z1_watchroom_vis_curtain")
    # Walkable Seaside Boathouse Passage + 1:2 Wharf Stair down to Zone 2 Low-Tide Crane Pier (160 HU clear of X=384 track!)
    _add_walkable_building(
        m,
        details,
        -96,
        -2064,
        128,
        -1792,
        192,
        368,
        wall_mat="CONCRETE/CONCRETEWALL_ISLAND001C",
        roof_mat="METAL/IMETAL005",
        door_sides=("west", "east", "north"),
        door_width=128,
        door_height=136,
        gable_height=40,
        gable_axis="y",
        light_color="235 235 215 320",
        label="z1_seaside_boathouse",
    )
    m.add_ramp((128, -1856, 128), (224, -1728, 192), ascend_toward="-y", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="z1_boathouse_pier_stair")
    m.add_box((128, -1984, 128), (224, -1856, 192), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z1_boathouse_stair_top")
    m.add_prop("models/props_2fort/chimney001.mdl", (-480, -1568, 616), angles=(0, 0, 0))
    m.add_prop("models/props_farm/air_intake.mdl", (-222, -1568, 496), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_trainyard/awning001.mdl", (-220, -1568, 368), angles=(0, 0, 0), solid=0)

    _add_walkable_building(
        m,
        details,
        -640,
        -1312,
        128,
        -1024,
        192,
        352,
        wall_mat="METAL/WALL014D_HARBOR",
        roof_mat="METAL/FLOORPLATE01",
        door_sides=("west", "north", "east"),
        door_width=144,
        door_height=136,
        roof_deck=True,
        label="z1_customs_warehouse",
    )
    m.add_ramp((-768, -1696, 192), (-640, -1312, 368), ascend_toward="+y", material="METAL/FLOORPLATE01", slope_material="METAL/METALSTAIR001A", label="z1_customs_ramp_west")
    _add_stepped_stair_detail(details, (-768, -1696, 192), (-640, -1312, 368), ascend_toward="+y", label="z1_cw_st_w")
    m.add_box((-768, -1312, 352), (-640, -1024, 368), material="METAL/FLOORPLATE01", label="z1_customs_west_landing")
    m.add_ramp((-128, -1440, 192), (224, -1312, 368), ascend_toward="-x", material="METAL/FLOORPLATE01", slope_material="METAL/METALSTAIR001A", label="z1_customs_ramp_east")
    _add_stepped_stair_detail(details, (-128, -1440, 192), (224, -1312, 368), ascend_toward="-x", label="z1_cw_st_e")
    m.add_box((-224, -1440, 192), (-128, -1312, 352), material="CONCRETE/CONCRETEWALL011", label="z1_customs_east_landing_pier")
    m.add_box((-224, -1440, 352), (-128, -1312, 368), material="METAL/FLOORPLATE01", label="z1_customs_east_landing")
    for hx in (-512, -320, -128, 64):
        m.add_prop("models/props_trainyard/handrail128.mdl", (hx, -1032, 368), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_farm/concrete_block001.mdl", (-256, -1168, 368), angles=(0, 0, 0))
    m.add_prop("models/props_hydro/barrel_crate_half.mdl", (-512, -1168, 192), angles=(0, 15, 0))
    m.add_prop("models/props_farm/tools_rack.mdl", (-128, -1292, 260), angles=(0, 90, 0), solid=0)

    # OPEN SEASIDE CARGO QUAY CP 1 ("Freight Quay" — Breaks the gate-over-rail cliché! Zero wall across rail!)
    # Framed by an open-sided cantilevered dockside steel loading canopy on the north cliff + overhead steel sign truss!
    for qx in (-352, -32):
        _add_detail_box(details, (qx - 16, -544, 192), (qx + 16, -512, 528), "METAL/IBEAM001", label=f"cp1_canopy_col_{qx}")
    _add_detail_box(details, (-384, -640, 496), (0, -512, 528), "METAL/ISLAND_GANTRY_METAL001", label="cp1_cantilever_canopy")
    _add_steel_truss_span(details, -368, -624, -16, -528, 528, 584, axis="x", bays=4, label="cp1_canopy_truss")
    # Overhead steel gatehouse sign gantry spanning north canopy to Customs Warehouse (Z=520..568 -> +29.5 HU clear above Lil' Chew Chew!)
    _add_detail_box(details, (8, -544, 192), (44, -512, 568), "METAL/IBEAM001", label="cp1_sign_gantry_col_n")
    _add_detail_box(details, (8, -1040, 368), (44, -1024, 568), "METAL/IBEAM001", label="cp1_sign_gantry_col_s")
    _add_steel_truss_span(details, 20, -1024, 44, -512, 520, 568, axis="y", bays=5, label="cp1_sign_gantry_truss")
    _add_detail_box(details, (-256, -1040, 368), (-128, -1024, 512), "METAL/WALL014B_HARBOR", label="cp1_sign_frame_s")
    # Primary CP 1 "A" Signboard raised onto substantial gatehouse bracket at (8, -720, 496) (bottom Z=433.2 > 403.7 loco top -> 0 clip, >= 80% LOS!)
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (8, -720, 496), angles=(0, 180, 0), solid=0, skin=0)
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (-192, -1020, 464), angles=(0, 90, 0), solid=0, skin=0)
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (-192, -528, 448), angles=(0, 270, 0), solid=0, skin=0)
    _add_light_spot(m, (-192, -720, 464), pitch=-90, yaw=0, color="240 232 205 520")
    m.add_prop("models/props_2fort/tank002.mdl", (-2464, -2008, 256), angles=(0, 90, 0))
    m.add_prop("models/props_c17/concrete_barrier001a.mdl", (-1184, -1344, 192), angles=(0, 0, 0))
    m.add_prop("models/props_2fort/miningcrate001.mdl", (-768, -560, 192), angles=(0, 20, 0))
    m.add_prop("models/props_gameplay/sign_barricade001a.mdl", (-1440, -2008, 192), angles=(0, 135, 0))

    # Zone 1 Tactical Pickups
    m.add_pickup("health_medium", (-2080, -1440, 256))
    m.add_pickup("ammo_medium", (-1920, -1440, 256))
    m.add_pickup("health_small", (-1280, -960, 192))
    m.add_pickup("health_medium", (-256, -1168, 192))
    m.add_pickup("ammo_medium", (-64, -1168, 192))
    m.add_pickup("health_small", (-128, -1168, 368))
    m.add_pickup("ammo_small", (-2112, -1440, 400))

    # ==================================================================
    # 6. ZONE 2: LOW-TIDE HARBOR CRANE PIER (Z=192 -> 128 -> 192) & GRAND SHIP-REPAIR HALL -> CP 2 "Customs Pier" (1408, -1008, 192)
    # ==================================================================
    m.add_box((128, -1088, 0), (1152, -512, 192), material="CONCRETE/CONCRETEWALL003B", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z2_upper_customs_apron")
    m.add_box((576, -1536, 0), (1152, -1088, 192), material="CONCRETE/CONCRETEWALL003B", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z2_pier_wh_foundation")
    m.add_box((128, -1472, 0), (224, -1088, 192), material="CONCRETE/CONCRETEWALL003B", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z2_west_ramp_shoulder")
    # Eased 3-segment West Pier Descent Ramp (max dSlope=0.083 -> full multi-wheelbase clearance!)
    m.add_box((224, -1440, 0), (576, -1088, 128), material="CONCRETE/CONCRETEWALL003B", label="z2_west_pier_ramp_base")
    m.add_box((224, -1248, 128), (576, -1088, 152), material="CONCRETE/CONCRETEWALL003B", label="z2_west_pier_ramp_sub")
    m.add_box((224, -1344, 128), (576, -1248, 136), material="CONCRETE/CONCRETEWALL003B", label="z2_west_pier_ramp_sub2")
    m.add_ramp((224, -1248, 152), (576, -1088, 192), ascend_toward="+y", material="CONCRETE/CONCRETEFLOOR007", label="z2_west_pier_descent_ramp")
    m.add_ramp((224, -1344, 136), (576, -1248, 152), ascend_toward="+y", material="CONCRETE/CONCRETEFLOOR007", label="z2_west_pier_descent_ease1")
    m.add_ramp((224, -1440, 128), (576, -1344, 136), ascend_toward="+y", material="CONCRETE/CONCRETEFLOOR007", label="z2_west_pier_descent_ease2")

    m.add_box((224, -2048, 0), (576, -1440, 128), material="WOOD/WALL007B", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z2_low_pier_west")
    m.add_box((128, -2048, 0), (224, -1472, 128), material="WOOD/WALL007B", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z2_low_pier_sw_corner")
    m.add_box((576, -2048, 0), (1728, -1536, 128), material="WOOD/WALL007B", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z2_low_pier_south_crane")
    m.add_box((1152, -1536, 0), (1728, -1440, 128), material="CONCRETE/CONCRETEWALL003B", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z2_low_pier_east_foot")
    # Eased 3-segment East Pier Climb Ramp (max dSlope=0.083 -> full multi-wheelbase clearance!)
    m.add_box((1152, -1440, 0), (1728, -1056, 128), material="CONCRETE/CONCRETEWALL003B", label="z2_east_pier_ramp_base")
    m.add_box((1152, -1344, 128), (1728, -1248, 136), material="CONCRETE/CONCRETEWALL003B", label="z2_east_pier_ramp_sub1")
    m.add_box((1152, -1248, 128), (1728, -1056, 152), material="CONCRETE/CONCRETEWALL003B", label="z2_east_pier_ramp_sub2")
    m.add_ramp((1152, -1440, 128), (1728, -1344, 136), ascend_toward="+y", material="CONCRETE/CONCRETEFLOOR007", label="z2_east_pier_climb_ease1")
    m.add_ramp((1152, -1344, 136), (1728, -1248, 152), ascend_toward="+y", material="CONCRETE/CONCRETEFLOOR007", label="z2_east_pier_climb_ease2")
    m.add_ramp((1152, -1248, 152), (1728, -1056, 192), ascend_toward="+y", material="CONCRETE/CONCRETEFLOOR007", label="z2_east_pier_climb_ramp")
    m.add_box((1152, -1056, 0), (1728, -768, 192), material="CONCRETE/CONCRETEWALL003B", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z2_cp2_pierhead_slab")
    # East Timber Wharf Flank & PLAYABLE Eroded Coastal Quay Shoulder (nx=2, ny=4 -> 8 sewn tiles!)
    m.add_box((1728, -2048, 0), (1920, -1056, 112), material="WOOD/WALL007B", label="z2_east_wharf_flank_sub")
    _add_slab_with_cutouts(
        m,
        1728.0,
        -2048.0,
        1920.0,
        -1056.0,
        112.0,
        128.0,
        [(1744.0, -2016.0, 1904.0, -1280.0)],
        material="WOOD/WALL007B",
        face_materials={"top": "WOOD/WOOD_FLOOR001"},
        label="z2_east_wharf_flank_slab",
    )
    def _z2_wharf_shoal(x: float, y: float) -> float:
        return 24.0 * (0.5 + 0.5 * math.cos((x - 1824.0) * 0.018) * math.sin((y + 1616.0) * 0.009)) + 8.0 * math.sin(y * 0.017)

    m.add_displacement_sheet(
        (1744, -2016, 112),
        (1904, -1280, 128),
        "NATURE/BLENDCONCRETETOGRASS001",
        nx=2,
        ny=4,
        height_fn=_z2_wharf_shoal,
        alpha_fn=_coastal_alpha,
        feather_edges=True,
        feather_width=0.18,
        power=3,
        label="disp_play_z2_east_wharf",
    )
    m.add_ramp((1728, -1248, 128), (1856, -1056, 192), ascend_toward="+y", material="WOOD/WOOD_WALL004", slope_material="METAL/METALSTAIR001A", label="z2_east_wharf_stair")
    # Extended north to Y=-256 to completely seal the recessed Z=0 east pierhead pit & widen CP 2 overlook!
    m.add_box((1728, -1056, 0), (1856, -256, 192), material="CONCRETE/CONCRETEWALL003B", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z2_east_wharf_top")
    # Framed Concrete Flank Portal across East Wharf Top (Y=-896..-800) completing the airtight Zone 2/Zone 3 area split!
    m.add_box((1728, -896, 336), (1856, -800, 608), material="CONCRETE/CONCRETEWALL_ISLAND001C", label="z2_east_wharf_portal_header")
    _add_areaportal(m, (1728, -864, 192), (1856, -832, 336), label="z2_east_wharf_zone_ap")
    m.add_prop("models/props_vehicles/train_flatcar_container_01b.mdl", (1792, -640, 192), angles=(0, 90, 0), solid=6)
    m.add_pickup("health_medium", (1824, -1280, 128))
    m.add_pickup("ammo_medium", (1792, -960, 192))

    # Angled/Chamfered Coastal Quay Aprons & Low-Tide Boat Landing Steps (clear of z1_waterside_exit_e!)
    for poly, z0, z1, smat, tmat, lbl in (
        ([(1792, -2048), (1920, -2048), (1920, -1920)], 0, 128, "WOOD/WALL007B", "CONCRETE/CONCRETEFLOOR007", "z2_pier_chamfer_se"),
        ([(320, -2128), (1664, -2128), (1728, -2048), (256, -2048)], 0, 84, "CONCRETE/CONCRETEWALL003B", "CONCRETE/CONCRETEFLOOR007_HARBOR", "z2_lowtide_apron"),
    ):
        details.append(make_prism_brush(poly, z0, z1, side_mat=smat, top_mat=tmat, label=lbl))
    _add_detail_box(details, (288, -2048, 128), (1920, -2032, 136), "WOOD/WOOD_WALL004", label="z2_pier_south_coping")
    _add_detail_box(details, (1904, -2032, 128), (1920, -1056, 136), "WOOD/WOOD_WALL004", label="z2_pier_east_coping")
    # Dock cleats placed right along outer water coping (no .phy -> solid=0 non-blocking edge trim!)
    for cx in (320, 704, 1088, 1472):
        m.add_prop("models/props_harbor/dock_cleat01_small.mdl", (cx, -2032, 128), angles=(0, 90, 0), solid=0)
    for cy in (-1792, -1568):
        m.add_prop("models/props_harbor/dock_cleat01.mdl", (1880, cy, 128), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_docks/dock01_cleat01a.mdl", (1688, -1024, 192), angles=(0, 0, 0), solid=6)

    # GRAND INHABITED SHIP-REPAIR HALL (X=640..1152, Y=-1536..-1024, Z=192..544) + WALKABLE CUSTOMS WATCHHOUSE!
    # Replaces generic flat warehouse with a 352-HU vaulted hall featuring high overhead bridge crane runway,
    # occupied interior mezzanine balcony with flanking overlooks, recessed machinery service bays, and 7 sealed areaportals!
    hall_wall = "METAL/WALL016_HARBOR"
    # South wall (Y=-1536..-1520, Z=192..544): ground door (X=824..968, Z=192..328) + upper clerestory overlook (X=784..1008, Z=368..464)
    m.add_box((640, -1536, 192), (824, -1520, 328), material=hall_wall, label="z2_hall_s_low_w")
    m.add_box((968, -1536, 192), (1152, -1520, 328), material=hall_wall, label="z2_hall_s_low_e")
    m.add_box((640, -1536, 328), (1152, -1520, 368), material=hall_wall, label="z2_hall_s_spandrel")
    m.add_box((640, -1536, 368), (784, -1520, 464), material=hall_wall, label="z2_hall_s_mid_w")
    m.add_box((1008, -1536, 368), (1152, -1520, 464), material=hall_wall, label="z2_hall_s_mid_e")
    m.add_box((640, -1536, 464), (1152, -1520, 544), material=hall_wall, label="z2_hall_s_top")
    _add_areaportal(m, (824, -1536, 192), (968, -1520, 328), label="z2_hall_ap_s_door")
    _add_areaportal(m, (784, -1536, 368), (1008, -1520, 464), label="z2_hall_ap_s_win")
    # North wall (Y=-1040..-1024, Z=192..544): ground door (X=920..1064, Z=192..320) + upper NW mezzanine door (X=720..864, Z=336..472)
    m.add_box((640, -1040, 192), (920, -1024, 320), material=hall_wall, label="z2_hall_n_low_w")
    m.add_box((1064, -1040, 192), (1152, -1024, 320), material=hall_wall, label="z2_hall_n_low_e")
    m.add_box((640, -1040, 320), (1152, -1024, 336), material=hall_wall, label="z2_hall_n_band")
    m.add_box((640, -1040, 336), (720, -1024, 472), material=hall_wall, label="z2_hall_n_mid_w")
    m.add_box((864, -1040, 336), (1152, -1024, 472), material=hall_wall, label="z2_hall_n_mid_e")
    m.add_box((640, -1040, 472), (1152, -1024, 544), material=hall_wall, label="z2_hall_n_top")
    _add_areaportal(m, (920, -1040, 192), (1064, -1024, 320), label="z2_hall_ap_n_door")
    _add_areaportal(m, (720, -1040, 336), (864, -1024, 472), label="z2_hall_ap_n_mezz")
    # West wall (X=640..656, Y=-1520..-1040, Z=192..544): ground door under north mezzanine (Y=-1184..-1056, Z=192..320)
    m.add_box((640, -1520, 192), (656, -1184, 320), material=hall_wall, label="z2_hall_w_low_s")
    m.add_box((640, -1056, 192), (656, -1040, 320), material=hall_wall, label="z2_hall_w_low_n")
    m.add_box((640, -1520, 320), (656, -1040, 544), material=hall_wall, label="z2_hall_w_top")
    _add_areaportal(m, (640, -1184, 192), (656, -1056, 320), label="z2_hall_ap_w_door")
    # East wall (X=1136..1152, Y=-1520..-1040, Z=192..544): ground door (Y=-1352..-1208, Z=192..320) + upper flanking gallery bay (Y=-1408..-1152, Z=336..464)
    m.add_box((1136, -1520, 192), (1152, -1352, 320), material=hall_wall, label="z2_hall_e_low_s")
    m.add_box((1136, -1208, 192), (1152, -1040, 320), material=hall_wall, label="z2_hall_e_low_n")
    m.add_box((1136, -1520, 320), (1152, -1040, 336), material=hall_wall, label="z2_hall_e_band")
    m.add_box((1136, -1520, 336), (1152, -1408, 464), material=hall_wall, label="z2_hall_e_mid_s")
    m.add_box((1136, -1152, 336), (1152, -1040, 464), material=hall_wall, label="z2_hall_e_mid_n")
    m.add_box((1136, -1520, 464), (1152, -1040, 544), material=hall_wall, label="z2_hall_e_top")
    _add_areaportal(m, (1136, -1352, 192), (1152, -1208, 320), label="z2_hall_ap_e_door")
    _add_areaportal(m, (1136, -1408, 336), (1152, -1152, 464), label="z2_hall_ap_e_mezz")
    # Vaulted Hall Roof & Gable (Z=544..624) + Facade Pilasters
    m.add_box((624, -1552, 544), (1168, -1008, 560), material="METAL/IBEAM001", face_materials={"top": "METAL/IMETAL005"}, label="z2_hall_roof")
    _add_detail_gable(details, 640, -1536, 1152, -1024, 560, 64, ridge_axis="x", wall_mat=hall_wall, roof_mat="METAL/IMETAL005", overhang=16, label="z2_hall_gable")
    _add_facade_pilasters(details, 640, -1536, 1152, -1024, 192, 544, mat="METAL/IBEAM001", label="z2_hall_pil")
    # Occupied Interior L-Shaped Mezzanine Balcony (Z=336) + Cantilevered East CP 2 Overlook Catwalk + Exact 1:2 Interior & Exterior Stairs!
    m.add_box((656, -1184, 320), (1136, -1040, 336), material="METAL/IBEAM001", face_materials={"top": "METAL/FLOORPLATE01"}, label="z2_hall_mezz_north")
    m.add_box((1008, -1408, 320), (1136, -1184, 336), material="METAL/IBEAM001", face_materials={"top": "METAL/FLOORPLATE01"}, label="z2_hall_mezz_east")
    m.add_box((1152, -1408, 320), (1216, -1152, 336), material="METAL/IBEAM001", face_materials={"top": "METAL/FLOORPLATE01"}, label="z2_hall_east_balcony")
    m.add_ramp((656, -1456, 192), (752, -1168, 336), ascend_toward="+y", material="METAL/FLOORPLATE01", slope_material="METAL/METALSTAIR001A", label="z2_hall_mezz_stair_in")
    _add_stepped_stair_detail(details, (656, -1456, 192), (752, -1168, 336), ascend_toward="+y", label="z2_hall_st_in")
    m.add_ramp((720, -1024, 192), (864, -736, 336), ascend_toward="-y", material="METAL/FLOORPLATE01", slope_material="METAL/METALSTAIR001A", label="z2_pier_wh_ramp_north")
    _add_stepped_stair_detail(details, (720, -1024, 192), (864, -736, 336), ascend_toward="-y", label="z2_wh_st_nw")
    # Interior mezzanine railings & East overlook railing
    m.add_prop("models/props_trainyard/handrail128.mdl", (832, -1178, 336), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (960, -1178, 336), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (1014, -1296, 336), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (1210, -1280, 336), angles=(0, 0, 0), solid=0)
    # High Overhead Traveling Bridge Crane Runway (Z=448..512) spanning the Ship-Repair Hall!
    _add_detail_box(details, (656, -1068, 448), (1136, -1040, 472), "METAL/IBEAM001", label="z2_hall_crane_rail_n")
    _add_detail_box(details, (656, -1520, 448), (1136, -1492, 472), "METAL/IBEAM001", label="z2_hall_crane_rail_s")
    for hcx in (672, 896, 1104):
        _add_detail_box(details, (hcx, -1060, 336), (hcx + 20, -1040, 448), "METAL/IBEAM001", label=f"z2_hall_crane_col_n_{hcx}")
        scx = 656 if hcx == 672 else hcx
        _add_detail_box(details, (scx, -1520, 192), (scx + 16, -1504, 448), "METAL/IBEAM001", label=f"z2_hall_crane_col_s_{hcx}")
    _add_detail_box(details, (848, -1512, 472), (944, -1048, 504), "METAL/ISLAND_GANTRY_METAL001", label="z2_hall_bridge_crane")
    _add_steel_truss_span(details, 856, -1504, 936, -1056, 504, 540, axis="y", bays=5, label="z2_hall_bridge_truss")
    m.add_prop("models/props_trainyard/crane_box001.mdl", (896, -1296, 472), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_mining/cranehook001.mdl", (896, -1296, 360), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_harbor/foundry_chain_harbor.mdl", (896, -1356, 340), angles=(0, 0, 0), solid=0)
    # Recessed Hull-Service Bays & Central Steel Keel-Repair Machinery defining combat cover (>= 64 HU clearance on all sides!)
    _add_detail_box(details, (968, -1520, 192), (984, -1488, 328), "METAL/IBEAM001", label="z2_hall_bay_div_se")
    _add_detail_box(details, (816, -1520, 192), (824, -1488, 328), "METAL/IBEAM001", label="z2_hall_bay_div_sw")
    m.add_box((832, -1344, 192), (960, -1264, 240), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "METAL/FLOORPLATE01"}, label="z2_hall_keel_bed")
    for kbx in (848, 896, 944):
        details.append(
            make_prism_brush(
                [(kbx - 10, -1336), (kbx + 10, -1336), (kbx + 6, -1272), (kbx - 6, -1272)],
                240,
                280,
                side_mat="WOOD/WOOD_WALL004",
                top_mat="METAL/IBEAM001",
                label=f"z2_hall_keel_block_{kbx}",
            )
        )
    # Tucked flush against SE corner (X=1136, Y=-1520) -> zero pinch pockets, >= 100 HU walk clearance west & north!
    m.add_prop("models/props_hydro/water_machinery1.mdl", (1108, -1492, 192), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_farm/welding_machine01.mdl", (896, -1232, 192), angles=(0, 180, 0), solid=6)
    m.add_prop("models/props_2fort/propane_tank_tall01.mdl", (1124, -1448, 192), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_farm/tools_rack.mdl", (1048, -1512, 260), angles=(0, 90, 0), solid=0)
    # Warm industrial hall bay lighting (balanced R/B <= 1.45!)
    for hlx, hly in ((768, -1280), (1024, -1280), (896, -1104)):
        _add_light_spot(m, (hlx, hly, 528), pitch=-90, yaw=0, color="248 232 200 440")
        m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (hlx, hly, 540), angles=(0, 0, 0), solid=0)
    _add_light_spot(m, (896, -1312, 308), pitch=-90, yaw=0, color="255 224 176 380")
    # Recessed 1:2 South Stair (128 HU run x 64 HU rise = 26.57 deg; >= 240 HU clear of curved pier track!)
    m.add_ramp((816, -1632, 128), (976, -1504, 192), ascend_toward="+y", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="z2_wh_south_stair")
    # Walkable Customs Watchhouse (X=544..704 -> full 160 HU clearance from X=384 track!)
    _add_walkable_building(
        m,
        details,
        544,
        -960,
        704,
        -640,
        192,
        368,
        wall_mat="CONCRETE/CONCRETEWALL_ISLAND001C",
        roof_mat="METAL/IMETAL005",
        door_sides=("west", "east", "north"),
        door_width=128,
        door_height=136,
        gable_height=48,
        gable_axis="y",
        label="z2_customs_watchhouse",
    )
    m.add_wall_with_opening(
        (560, -1536, 192),
        (640, -1024, 544),
        axis="y",
        opening_center=-1120,
        opening_width=128,
        opening_height=128,
        material="CONCRETE/CONCRETEWALL_ISLAND001C",
        label="z2_customs_sightline_tower",
    )
    _add_detail_gable(
        details,
        560,
        -1536,
        640,
        -1024,
        544,
        48,
        ridge_axis="y",
        wall_mat="CONCRETE/CONCRETEWALL_ISLAND001C",
        roof_mat="METAL/IMETAL005",
        overhang=8,
        label="z2_tower_gable",
    )

    # Overhead Harbor Pier Archway framing the -Y straight on Z=128 pier (shifted north to Y=-1536..-1440 before R=320 arc!)
    m.add_wall_with_opening(
        (192, -1536, 128),
        (576, -1440, 496),
        axis="x",
        opening_center=384,
        opening_width=320,
        opening_height=272,
        material="METAL/WALL014_HARBOR",
        label="z2_west_pier_arch",
    )
    _add_detail_box(details, (208, -1552, 400), (560, -1424, 424), "METAL/IBEAM001", label="z2_west_pier_lintel")
    _add_steel_truss_span(details, 192, -1520, 576, -1456, 424, 496, axis="x", bays=4, label="z2_west_pier_truss")

    # Iconic Harbor Container Crane Gantry spanning across the Low-Tide Crane Pier!
    # South legs set on outer low-tide apron Y=-2108..-2060 (>= 220 HU clear of curved pier track!)
    for lx0, ly0, lz0, ltag in (
        (720, -2108, 84, "sw"),
        (1024, -2108, 84, "se"),
        (720, -1612, 128, "nw"),
        (1024, -1612, 128, "ne"),
    ):
        _add_detail_box(details, (lx0, ly0, lz0), (lx0 + 48, ly0 + 48, 608), "METAL/IBEAM001", label=f"z2_crane_leg_{ltag}")
    _add_detail_box(details, (704, -2240, 608), (1088, -1472, 672), "METAL/ISLAND_GANTRY_METAL001", label="z2_crane_boom")
    _add_steel_truss_span(details, 736, -2224, 1056, -1488, 672, 744, axis="y", bays=6, label="z2_crane_top_truss")
    m.add_prop("models/props_trainyard/crane_box001.mdl", (896, -1840, 596), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_mining/cranehook001.mdl", (896, -1840, 432), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_island/island_crane_control_panel.mdl", (744, -1556, 224), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_island/island_crane_control_light.mdl", (768, -1588, 240), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_trainyard/loading_tower.mdl", (1632, -1488, 128), angles=(0, 180, 0))

    # Covered CP 2 Drydock Gatehouse Hall (sign_wood_cap001 skin=1 -> "B"!)
    m.add_wall_with_opening(
        (1152, -960, 192),
        (1728, -896, 608),
        axis="x",
        opening_center=1408,
        opening_width=320,
        opening_height=256,
        material="CONCRETE/CONCRETEWALL_ISLAND001C",
        label="cp2_gatehouse_south",
    )
    m.add_wall_with_opening(
        (1152, -832, 192),
        (1728, -768, 608),
        axis="x",
        opening_center=1408,
        opening_width=320,
        opening_height=256,
        material="CONCRETE/CONCRETEWALL_ISLAND001C",
        label="cp2_gatehouse_north",
    )
    m.add_box((1152, -896, 192), (1216, -832, 608), material="CONCRETE/CONCRETEWALL011", label="cp2_gatehouse_west")
    m.add_box((1600, -896, 192), (1728, -832, 608), material="CONCRETE/CONCRETEWALL011", label="cp2_gatehouse_east")
    m.add_box((1152, -960, 576), (1728, -768, 608), material="METAL/IMETAL005", label="cp2_gatehouse_roof")
    # Zone-splitting thin flush func_areaportal inside CP 2 Gatehouse south portal (touches ONLY Zone 2 & Zone 3!)
    _add_areaportal(m, (1248, -944, 192), (1568, -912, 448), label="cp2_gatehouse_zone_ap")
    _add_detail_gable(
        details,
        1152,
        -960,
        1728,
        -768,
        608,
        72,
        ridge_axis="x",
        wall_mat="CONCRETE/CONCRETEWALL_ISLAND001C",
        roof_mat="METAL/IMETAL005",
        overhang=16,
        label="cp2_gatehouse_gable",
    )
    m.add_box((1152, -848, 608), (1728, -800, 1344), material="TOOLS/TOOLSSKYBOX", label="cp2_gatehouse_vis_curtain")
    _add_light_spot(m, (1408, -864, 560), pitch=-90, yaw=0, color="250 224 176 340")
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (1408, -964, 484), angles=(0, 270, 0), solid=0, skin=1)
    _add_detail_box(details, (1624, -1048, 192), (1648, -1024, 416), "METAL/IBEAM001", label="cp2_east_sign_post")
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (1620, -1048, 368), angles=(0, 225, 0), solid=0, skin=1)
    m.add_prop("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (1154, -1152, 304), angles=(0, 0, 0), solid=0, skin=2)

    # Zone 2 Maritime & Industrial Dressing (STRICTLY clear of Grand Ship-Repair Hall, RED CP 2 Express Lane & >= 160 HU cart corridor!)
    m.add_prop("models/props_hydro/dumptruck_empty.mdl", (840, -640, 192), angles=(0, 180, 0))
    m.add_prop("models/props_2fort/miningcrate001.mdl", (1624, -1632, 128), angles=(0, 0, 0))
    m.add_prop("models/props_hydro/water_barrel_cluster.mdl", (656, -560, 192), angles=(0, 20, 0))
    m.add_prop("models/props_hydro/water_barrel_cluster2.mdl", (480, -560, 192), angles=(0, 65, 0))
    m.add_prop("models/props_hydro/water_barrel.mdl", (1108, -1104, 192), angles=(0, 0, 0))
    m.add_prop("models/props_farm/spool_wire.mdl", (1624, -1856, 152), angles=(0, 0, 0))
    m.add_prop("models/props_farm/box_cluster02.mdl", (868, -1060, 192), angles=(0, 15, 0))
    m.add_prop("models/props_farm/box_cluster03.mdl", (904, -1060, 192), angles=(0, 45, 0))
    # Grounded lampposts rotated 180 deg inward so full lamp arm & AABB sit cleanly over solid Z=128 pier deck!
    m.add_prop("models/props_lights/lamp002.mdl", (576, -2016, 128), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_lights/lamp002.mdl", (1280, -2016, 128), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_2fort/corrugated_metal001.mdl", (1154, -1440, 192), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/corrugated_metal003.mdl", (1154, -1120, 192), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_mining/billboard001.mdl", (192, -516, 520), angles=(0, 270, 0), solid=0)

    # Zone 2 Tactical Pickups (including Grand Ship-Repair Hall mezzanine reward at Z=336!)
    m.add_pickup("health_medium", (896, -1184, 192))
    m.add_pickup("ammo_full", (784, -1248, 192))
    m.add_pickup("health_medium", (896, -1112, 336))
    m.add_pickup("ammo_medium", (1072, -1280, 336))
    m.add_pickup("health_small", (1568, -1952, 128))
    m.add_pickup("ammo_small", (624, -800, 192))

    # ==================================================================
    # 7. ZONE 3: SUNKEN CONCRETE DRYDOCK HULL-BAY (Z=192 -> 64) & CENTRAL CAISSON MID SPAWN -> CP 3 "Sunken Drydock"
    # (~3,830 HU -> ~77s @ 1x / ~43s @ 3x)
    # ==================================================================
    # Tall Central Drydock Caisson housing the 2-exit Shared Mid Spawn (RED CP 1-3 -> BLU CP 4) +
    # West Dog-Leg Gallery + Level Z=192 East Express Corridor directly behind CP 2 (RED CP 2 walk <= 2,300 HU / <= 0.48x!)
    # Foundation below Mid Spawn (Z=0..160 south, Z=48..160 north over Bilge Tunnel!)
    m.add_box((-640, -512, 0), (-192, -224, 160), material="CONCRETE/CONCRETEWALL003", label="z3_midspawn_sub_s")
    m.add_box((-640, -224, 48), (-192, -128, 160), material="CONCRETE/CONCRETEWALL003", label="z3_midspawn_sub_n")
    m.add_box((-640, -512, 448), (-192, -128, 768), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z3_midspawn_cap")
    mid_spawn = _add_shared_mid_spawn(
        m,
        details,
        mins=(-608, -480, 192),
        maxs=(-224, -160, 416),
        evict_target="red_finale_tp_dest",
    )
    # Mid Spawn North Exit Apron (256 x 192 level deck at Z=192) + Dual 1:2 Ramps into Sunken Drydock!
    m.add_box((-512, -128, 64), (-256, 64, 192), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="mid_north_apron")
    m.add_ramp((-256, -128, 128), (-128, 64, 192), ascend_toward="-x", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="mid_north_ramp_east")
    _add_stepped_stair_detail(details, (-256, -128, 128), (-128, 64, 192), ascend_toward="-x", label="mid_nr_st_e")
    m.add_box((-512, 64, 64), (-384, 288, 128), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="mid_north_landing_nw")
    m.add_ramp((-512, 64, 128), (-384, 192, 192), ascend_toward="-y", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="mid_north_ramp_nw")
    _add_stepped_stair_detail(details, (-512, 64, 128), (-384, 192, 192), ascend_toward="-y", label="mid_nr_st_nw")
    m.add_ramp((-384, 192, 64), (-256, 288, 128), ascend_toward="-x", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="mid_north_ramp_nw2")
    _add_stepped_stair_detail(details, (-384, 192, 64), (-256, 288, 128), ascend_toward="-x", label="mid_nr_st_nw2")

    # West Caisson Connector Hall from Mid Spawn East Exit (X=-192..128, Y=-448..-224, Z=192..352)
    m.add_box((-192, -512, 0), (128, -448, 768), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z3_caisson_conn_s")
    m.add_box((-192, -224, 48), (128, -128, 768), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z3_caisson_conn_n")
    m.add_box((-192, -448, 0), (128, -224, 192), material="CONCRETE/CONCRETEFLOOR003", label="z3_caisson_conn_floor")
    m.add_box((-192, -448, 352), (128, -224, 768), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z3_caisson_conn_roof")
    _add_light_spot(m, (-32, -336, 344), pitch=-85, yaw=0, color="245 232 200 420")
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (-32, -336, 350), angles=(0, 0, 0), solid=0)

    # Central Caisson Solid Retaining Piers + Express Corridor Walls
    m.add_box((320, -512, 0), (960, -496, 768), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z3_caisson_se_w_s")
    m.add_box((320, -368, 0), (960, -352, 768), material="CONCRETE/CONCRETEWALL001A", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z3_caisson_se_div")
    m.add_box((1120, -512, 0), (1152, -384, 768), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z3_caisson_se_e")
    m.add_box((128, -224, 48), (448, -128, 768), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z3_caisson_nw")
    m.add_box((640, -352, 0), (768, -224, 768), material="CONCRETE/CONCRETEWALL001A", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z3_caisson_ne_w")
    m.add_box((1120, -384, 0), (1152, -224, 768), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z3_caisson_ne_e")
    m.add_box((640, -224, 48), (768, -128, 768), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z3_caisson_ne_nw")
    m.add_box((928, -224, 48), (1152, -128, 768), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z3_caisson_ne_ne")
    # NEW Level Z=192 Caisson East Express Corridor (X=320..960, Y=-496..-368) cutting RED's CP 2 walk to <= 2,300 HU!
    m.add_box((320, -496, 0), (960, -368, 192), material="CONCRETE/CONCRETEFLOOR003", label="z3_express_corr_floor")
    m.add_box((320, -496, 352), (960, -368, 768), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z3_express_corr_roof")
    _add_light_spot(m, (480, -432, 344), pitch=-85, yaw=0, color="235 235 215 400")
    _add_light_spot(m, (800, -432, 344), pitch=-85, yaw=0, color="235 235 215 400")
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (640, -432, 350), angles=(0, 0, 0), solid=0)
    # West Dog-Legged Flank Gallery (Z=192 south -> Z=128 north, 2 areaportals)
    m.add_box((128, -512, 0), (320, -224, 192), material="CONCRETE/CONCRETEFLOOR003", label="z3_dogleg_south_entry")
    m.add_box((320, -352, 0), (640, -224, 128), material="CONCRETE/CONCRETEWALL009", label="z3_dogleg_mid_base")
    m.add_ramp((320, -352, 128), (576, -224, 192), ascend_toward="-x", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="z3_dogleg_ramp")
    m.add_box((448, -224, 48), (640, -128, 128), material="CONCRETE/CONCRETEFLOOR003", label="z3_dogleg_north_exit")
    m.add_box((128, -512, 352), (320, -128, 768), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z3_dogleg_roof_w")
    m.add_box((320, -352, 352), (640, -128, 768), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z3_dogleg_roof_e")
    _add_areaportal(m, (128, -512, 192), (320, -496, 352), label="z3_dogleg_ap_s")
    _add_areaportal(m, (448, -144, 128), (640, -128, 352), label="z3_dogleg_ap_n")
    # East Caisson Express Service Gallery (Z=128 north -> exact 1:2 ramp -> Z=192 south right behind CP 2, 2 areaportals!)
    m.add_box((768, -224, 48), (928, -128, 128), material="CONCRETE/CONCRETEFLOOR003", label="z3_east_gal_north_floor")
    m.add_box((768, -352, 0), (1120, -224, 128), material="CONCRETE/CONCRETEWALL009", label="z3_east_gal_mid_base")
    m.add_ramp((832, -352, 128), (960, -224, 192), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="z3_east_gal_ramp")
    m.add_box((960, -352, 128), (1120, -224, 192), material="CONCRETE/CONCRETEFLOOR003", label="z3_east_gal_mid_high")
    m.add_box((960, -512, 0), (1120, -352, 192), material="CONCRETE/CONCRETEFLOOR003", label="z3_east_gal_south_floor")
    m.add_box((768, -352, 352), (1120, -128, 768), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z3_east_gal_roof_n")
    m.add_box((960, -512, 352), (1120, -352, 768), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z3_east_gal_roof_s")
    _add_areaportal(m, (768, -144, 128), (928, -128, 352), label="z3_east_gal_ap_n")
    _add_areaportal(m, (960, -512, 192), (1120, -496, 352), label="z3_east_gal_ap_s")
    _add_light_spot(m, (848, -288, 344), pitch=-85, yaw=0, color="255 220 165 440")
    _add_light_spot(m, (1040, -368, 344), pitch=-85, yaw=0, color="255 220 165 440")
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (1040, -368, 350), angles=(0, 90, 0), solid=0)
    m.add_box((-608, -480, 768), (1120, -160, 1344), material="TOOLS/TOOLSSKYBOX", label="z3_caisson_vis_curtain")
    _add_light_spot(m, (224, -320, 344), pitch=-85, yaw=0, color="255 220 165 440")
    _add_light_spot(m, (544, -288, 344), pitch=-85, yaw=0, color="255 220 165 440")
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (224, -320, 350), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (544, -288, 350), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (224, -228, 288), angles=(0, 270, 0), solid=0)

    # Drydock Main Entry Ramp (Eased 3-segment: max dSlope=0.083 -> full multi-wheelbase clearance!)
    m.add_box((1152, -768, 0), (1728, -256, 64), material="CONCRETE/CONCRETEWALL003B", label="z3_entry_ramp_base")
    m.add_box((1152, -256, 0), (1568, -224, 64), material="CONCRETE/CONCRETEWALL003B", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z3_entry_ramp_apron")
    m.add_box((1216, -768, 64), (1600, -352, 88), material="CONCRETE/CONCRETEWALL003B", label="z3_drydock_entry_ramp_sub")
    m.add_box((1216, -352, 64), (1600, -256, 72), material="CONCRETE/CONCRETEWALL003B", label="z3_drydock_entry_ramp_sub2")
    m.add_ramp((1216, -768, 88), (1600, -352, 192), ascend_toward="-y", material="CONCRETE/CONCRETEFLOOR007_HARBOR", label="z3_drydock_entry_ramp")
    m.add_ramp((1216, -352, 72), (1600, -256, 88), ascend_toward="-y", material="CONCRETE/CONCRETEFLOOR007_HARBOR", label="z3_drydock_entry_ease1")
    m.add_ramp((1216, -256, 64), (1600, -160, 72), ascend_toward="-y", material="CONCRETE/CONCRETEFLOOR007_HARBOR", label="z3_drydock_entry_ease2")
    # Solid west gatehouse wing wall (Y=-768..-512, Z=64..608) completing the airtight Zone 2 / Zone 3 VIS & areaportal seal!
    m.add_box((1152, -768, 64), (1216, -512, 608), material="CONCRETE/CONCRETEWALL003", label="z3_entry_wing_wall_west")
    m.add_box((1152, -512, 64), (1216, -256, 208), material="CONCRETE/CONCRETEWALL003", label="z3_entry_curb_west")
    m.add_box((1600, -768, 64), (1728, -256, 208), material="CONCRETE/CONCRETEWALL003", label="z3_entry_curb_east")

    # Drained Sunken Concrete Drydock Hull-Bay Floor (Z=48..64 deck) + CARVED Z=-80 SUB-DRYDOCK BILGE ROUTE + WEST PUMP CHAMBER!
    bilge_stair_cutouts = [
        (928.0, -224.0, 1216.0, -64.0),   # East Entry Stairwell (from Drydock Entry Ramp foot Z=64 -> Z=-80)
        (128.0, 32.0, 416.0, 192.0),      # Mid-Drydock Access Stairwell (Z=-80 -> Z=64)
        (-624.0, 1120.0, -480.0, 1408.0), # NW Flank Exit Stairwell BEHIND RED's CP 3 Nest (shifted west for 123+ HU track clearance!)
        (1216.0, 320.0, 1568.0, 544.0),   # Cutout for Playable East Drydock Silt Bar Displacement Sheet!
        (-544.0, 1792.0, -64.0, 2032.0),  # Cutout for Playable NW Slipway Eroded Coastal Bank Displacement Sheet!
        (-288.0, 208.0, 96.0, 352.0),     # Cutout for Playable SW Drydock Tidal Silt Flat (over solid bilge wall!)
        (800.0, 48.0, 1152.0, 176.0),     # Cutout for Playable SE Drydock Eroded Gravel Bank (over solid bilge wall!)
    ]
    _add_slab_with_cutouts(
        m,
        -640.0,
        -224.0,
        1568.0,
        2048.0,
        48.0,
        64.0,
        bilge_stair_cutouts,
        material="CONCRETE/CONCRETEWALL003B",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"},
        label="z3_drydock_hull_deck",
    )
    # PLAYABLE DISPLACEMENT SHEET 4 (nx=3, ny=2 -> 6 sewn tiles): Drained Drydock East Tidal Silt Bar!
    def _z3_silt_bar(x: float, y: float) -> float:
        return 26.0 * (0.5 + 0.5 * math.sin((x - 1392.0) * 0.014) * math.cos((y - 432.0) * 0.018)) + 8.0 * math.cos(x * 0.02)

    m.add_displacement_sheet(
        (1216, 320, 48),
        (1568, 544, 64),
        "COALMINES/BLENDBEACH_TO_BEACH",
        nx=3,
        ny=2,
        height_fn=_z3_silt_bar,
        alpha_fn=_coastal_alpha,
        feather_edges=True,
        feather_width=0.18,
        power=3,
        label="disp_play_z3_east_silt",
    )
    # PLAYABLE DISPLACEMENT SHEET 5 (nx=3, ny=2 -> 6 sewn tiles): NW Drydock Eroded Slipway Bank!
    def _z3_nw_bank(x: float, y: float) -> float:
        return 34.0 * (0.5 + 0.5 * math.sin((x + 304.0) * 0.012) * math.cos((y - 1912.0) * 0.018)) + 10.0 * math.sin((x + y) * 0.015)

    m.add_displacement_sheet(
        (-544, 1792, 48),
        (-64, 2032, 64),
        "CP_MOUNTAINLAB/NATURE/BLENDROCKTOGRASS002",
        nx=3,
        ny=2,
        height_fn=_z3_nw_bank,
        alpha_fn=_coastal_alpha,
        feather_edges=True,
        feather_width=0.18,
        power=3,
        label="disp_play_z3_nw_bank",
    )
    # PLAYABLE DISPLACEMENT SHEETS 9 & 10 (nx=3, ny=2 each): SW & SE Drained Drydock Basin Flats flanking the Diagonal Quay!
    m.add_displacement_sheet(
        (-288, 208, 48),
        (96, 352, 64),
        "NATURE/BLENDGROUNDTOCONCRETE001",
        nx=3,
        ny=2,
        height_fn=lambda x, y: 18.0 * (0.5 + 0.5 * math.sin(x * 0.015) * math.cos(y * 0.018)),
        alpha_fn=_coastal_alpha,
        feather_edges=True,
        feather_width=0.18,
        power=3,
        label="disp_play_z3_sw_silt",
    )
    m.add_displacement_sheet(
        (800, 48, 48),
        (1152, 176, 64),
        "NATURE/BLENDGROUNDTOCONCRETE001",
        nx=3,
        ny=2,
        height_fn=lambda x, y: 18.0 * (0.5 + 0.5 * math.cos(x * 0.014) * math.sin(y * 0.018)),
        alpha_fn=_coastal_alpha,
        feather_edges=True,
        feather_width=0.18,
        power=3,
        label="disp_play_z3_se_silt",
    )
    # Solid world walls enclosing the Z=-80..48 Sub-Drydock Bilge Tunnel + TWO 160-HU doorways into West Sub-Terrace Pump Chamber!
    bilge_open_rects = [
        (-624.0, -224.0, 928.0, 32.0),     # Main E-W Bilge Pump Corridor (1,552 x 256 HU!)
        (928.0, -224.0, 1216.0, -64.0),    # East Entry Stairwell shaft
        (128.0, 32.0, 576.0, 192.0),       # Mid-Drydock Access Stairwell + landing
        (-624.0, 32.0, -368.0, 1120.0),    # North-West Bilge Maintenance Branch (256 x 1,088 HU!)
        (-624.0, 1120.0, -480.0, 1408.0),  # NW Flank Exit Stairwell behind CP 3 (144 HU wide, clear of R=320 curve!)
        (-640.0, 256.0, -624.0, 416.0),    # South doorway into West Sub-Terrace Bilge Pump Chamber
        (-640.0, 640.0, -624.0, 800.0),    # North doorway into West Sub-Terrace Bilge Pump Chamber
    ]
    _add_slab_with_cutouts(
        m,
        -640.0,
        -224.0,
        1568.0,
        2048.0,
        -80.0,
        48.0,
        bilge_open_rects,
        material="CONCRETE/CONCRETEWALL003",
        label="z3_bilge_wall",
    )
    # Sealed func_areaportals framing BOTH entrances to the Z=-80 West Sub-Terrace Bilge Pump Chamber!
    _add_areaportal(m, (-640, 256, -80), (-624, 416, 48), label="z3_west_bilge_ap_s")
    _add_areaportal(m, (-640, 640, -80), (-624, 800, 48), label="z3_west_bilge_ap_n")
    m.add_box((1568, -256, 0), (1664, 1216, 64), material="CONCRETE/CONCRETEWALL003B", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="z3_drydock_hull_floor_east")

    # 3 Smooth 1:2 Sub-Drydock Bilge Stair Ramps (288 HU run x 144 HU rise = exact 26.6 deg!)
    m.add_ramp((928, -224, -80), (1216, -64, 64), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="z3_bilge_ramp_east")
    _add_stepped_stair_detail(details, (928, -224, -80), (1216, -64, 64), ascend_toward="+x", label="z3_bilge_st_e")
    m.add_ramp((128, 32, -80), (416, 192, 64), ascend_toward="-x", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="z3_bilge_ramp_mid")
    _add_stepped_stair_detail(details, (128, 32, -80), (416, 192, 64), ascend_toward="-x", label="z3_bilge_st_m")
    m.add_ramp((-624, 1120, -80), (-480, 1408, 64), ascend_toward="+y", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="z3_bilge_ramp_nw")
    _add_stepped_stair_detail(details, (-624, 1120, -80), (-480, 1408, 64), ascend_toward="+y", label="z3_bilge_st_nw")

    # Sub-Drydock Bilge Tunnel + West Sub-Terrace Bilge Pump Chamber (Z=-80..64, >512 HU off-track & 144 HU below track!)
    for bx, by in ((768, -96), (384, -96), (0, -96), (-496, -96), (-496, 256), (-496, 640), (-496, 992)):
        _add_light_spot(m, (bx, by, 40), pitch=-90, yaw=0, color="195 228 255 440")
        m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (bx, by, 46), angles=(0, 0, 0), solid=0)
        m.add_light_glow((bx, by, 38), color="190 228 255", scale=0.28, renderamt=120)
    for wbx, wby in ((-896, 352), (-896, 704), (-1200, 528)):
        _add_light_spot(m, (wbx, wby, 56), pitch=-90, yaw=0, color="195 228 255 440")
        m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (wbx, wby, 62), angles=(0, 0, 0), solid=0)
        m.add_light_glow((wbx, wby, 52), color="190 228 255", scale=0.28, renderamt=120)
    m.add_prop("models/props_hydro/water_machinery1.mdl", (-1280, 528, -80), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_2fort/waterpump001.mdl", (-960, 528, -80), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_2fort/miningcrate001.mdl", (-1280, 272, -80), angles=(0, 15, 0), solid=6)
    m.add_prop("models/props_hydro/water_barrel_cluster2.mdl", (-1264, 784, -80), angles=(0, 40, 0), solid=6)
    m.add_pickup("health_medium", (-896, 336, -80))
    m.add_pickup("ammo_medium", (-896, 720, -80))
    for gx in (-496, -128, 192, 576):
        _add_detail_box(details, (gx - 64, -120, -80), (gx + 64, -72, -78), "METAL/METALGRATE013A", label=f"z3_bilge_grate_{gx}")
    for gy in (192, 512, 832):
        _add_detail_box(details, (-520, gy - 64, -80), (-472, gy + 64, -78), "METAL/METALGRATE013A", label=f"z3_bilge_grate_nw_{gy}")
    m.add_prop("models/props_2fort/miningcrate001.mdl", (576, -184, -80), angles=(0, 12, 0), solid=6)
    m.add_prop("models/props_2fort/oildrum.mdl", (-400, 448, -80), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_2fort/oildrum.mdl", (-400, 488, -80), angles=(0, 45, 0), solid=6)
    m.add_prop("models/props_hydro/water_barrel_cluster.mdl", (-592, 768, -80), angles=(0, 20, 0), solid=6)
    m.add_prop("models/props_trainyard/handrail128.mdl", (1024, -60, 64), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (1152, -60, 64), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (256, 196, 64), angles=(0, 90, 0), solid=0)
    m.add_pickup("health_medium", (256, -96, -80))
    m.add_pickup("ammo_full", (160, -96, -80))
    m.add_pickup("health_medium", (-496, 576, -80))
    m.add_pickup("ammo_medium", (-496, 704, -80))
    m.add_pickup("health_small", (-560, 1504, 64))

    _add_detail_box(details, (-256, 368, 64), (512, 384, 66), "METAL/METALGRATE013A", label="z3_keel_grate_ws")
    _add_detail_box(details, (-256, 576, 64), (512, 592, 66), "METAL/METALGRATE013A", label="z3_keel_grate_wn")
    _add_detail_box(details, (1024, 48, 64), (1344, 64, 66), "METAL/METALGRATE013A", label="z3_keel_grate_es")
    _add_detail_box(details, (1024, 256, 64), (1344, 272, 66), "METAL/METALGRATE013A", label="z3_keel_grate_en")
    for sx in (-64, 448):
        details.append(
            make_prism_brush(
                [(sx - 24, 0), (sx + 24, 0), (sx + 14, 48), (sx - 14, 48)],
                64,
                128,
                side_mat="WOOD/WOOD_WALL004",
                top_mat="WOOD/WOOD_FLOOR001",
                label=f"z3_shore_s_{sx}",
            )
        )
    for sx in (-64, 192, 448, 832, 1088):
        details.append(
            make_prism_brush(
                [(sx - 24, 800), (sx + 24, 800), (sx + 32, 832), (sx - 32, 832)],
                64,
                208,
                side_mat="CONCRETE/CONCRETEWALL011B",
                top_mat="CONCRETE/CONCRETEFLOOR007",
                label=f"z3_shore_n_{sx}",
            )
        )

    # Stepped Concrete Drydock South Altar (Z=128, flush with Mid Spawn North Apron ramps & East Caisson Gallery!) + Two-Way Stairs
    m.add_box((-128, -128, 64), (0, 64, 128), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z3_mid_east_ramp_landing")
    m.add_box((0, -128, 64), (928, 0, 128), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z3_south_altar_step")
    m.add_ramp((-128, 64, 64), (0, 192, 128), ascend_toward="-y", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="z3_altar_stair_west")
    m.add_ramp((0, 0, 64), (128, 128, 128), ascend_toward="-y", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="z3_altar_stair_mid")

    # Tall Drydock North Retaining Massif (Z=64..768 + Skybox VIS Curtain to Z=1344; Y=832..1152!)
    m.add_box((64, 832, 64), (1664, 1152, 768), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "TOOLS/TOOLSNODRAW"}, label="z3_north_retaining_quay")
    m.add_box((96, 864, 768), (1632, 1120, 1344), material="TOOLS/TOOLSSKYBOX", label="z3_north_quay_vis_curtain")

    # Drydock North Scaffolded Flank Catwalk (Z=224) + TWO-STORY NORTH SHIPYARD ASSEMBLY HALL + Pump-Control Gallery!
    m.add_box((192, 640, 208), (688, 832, 224), material="METAL/IBEAM001", face_materials={"top": "METAL/FLOORPLATE01"}, label="z3_north_scaffold_catwalk_w")
    m.add_box((1184, 640, 208), (1216, 832, 224), material="METAL/IBEAM001", face_materials={"top": "METAL/FLOORPLATE01"}, label="z3_north_scaffold_catwalk_e")
    for leg_x in (224, 448, 656):
        _add_detail_box(details, (leg_x, 644, 64), (leg_x + 24, 668, 208), "METAL/IBEAM001", label=f"z3_catwalk_leg_{leg_x}")
    # Enterable Ground-Floor North Shipyard Assembly Hall (X=688..1184, Y=592..832, Z=64..208, 3 wide doors onto diagonal quay!)
    _add_walkable_building(
        m,
        details,
        688,
        592,
        1184,
        832,
        64,
        208,
        wall_mat="METAL/WALL014D_HARBOR",
        roof_mat="METAL/FLOORPLATE01",
        door_sides=("south", "west", "east"),
        door_width=144,
        door_height=136,
        roof_deck=True,
        light_color="230 238 255 360",
        label="z3_north_assembly_hall",
    )
    m.add_pickup("ammo_medium", (936, 712, 64))
    m.add_box((640, 640, 224), (1216, 656, 368), material="METAL/WALL014D_HARBOR", label="z3_cat_gallery_south")
    m.add_box((640, 640, 368), (1216, 832, 384), material="METAL/IMETAL005", label="z3_cat_gallery_roof")
    m.add_wall_with_opening((640, 656, 224), (656, 832, 368), axis="y", opening_center=744, opening_width=128, opening_height=128, material="METAL/WALL014D_HARBOR", label="z3_cat_gallery_west")
    m.add_wall_with_opening((1200, 656, 224), (1216, 832, 368), axis="y", opening_center=744, opening_width=128, opening_height=128, material="METAL/WALL014D_HARBOR", label="z3_cat_gallery_east")
    _add_areaportal(m, (640, 680, 224), (656, 808, 352), label="z3_cat_gallery_ap_w")
    _add_areaportal(m, (1200, 680, 224), (1216, 808, 352), label="z3_cat_gallery_ap_e")
    m.add_light((928, 744, 348), color="230 238 255 360")
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (928, 744, 366), angles=(0, 0, 0), solid=0)
    m.add_box((1216, 544, 64), (1568, 640, 384), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z3_ne_pump_buttress")
    m.add_ramp((1216, 640, 64), (1536, 800, 224), ascend_toward="-x", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="z3_catwalk_ramp_east")
    _add_stepped_stair_detail(details, (1216, 640, 64), (1536, 800, 224), ascend_toward="-x", label="z3_cw_st_e")
    m.add_ramp((-128, 640, 64), (192, 800, 224), ascend_toward="+x", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="z3_catwalk_ramp_west")
    _add_stepped_stair_detail(details, (-128, 640, 64), (192, 800, 224), ascend_toward="+x", label="z3_cw_st_w")
    for hx in (256, 448):
        m.add_prop("models/props_trainyard/handrail128.mdl", (hx, 648, 224), angles=(0, 90, 0), solid=0)

    # Enterable Multi-Door South Shipyard Hull-Fitting Warehouse (X=480..768, Y=0..192, Z=64..224 -> opens directly onto diagonal quay!)
    _add_walkable_building(
        m,
        details,
        480,
        0,
        768,
        192,
        64,
        224,
        wall_mat="METAL/WALL014D_HARBOR",
        roof_mat="METAL/IMETAL005",
        door_sides=("north", "west", "east"),
        door_width=128,
        door_height=136,
        gable_height=48,
        gable_axis="x",
        light_color="245 228 190 360",
        label="z3_south_hull_warehouse",
    )
    m.add_box((512, 32, 240), (736, 160, 1344), material="TOOLS/TOOLSSKYBOX", label="z3_south_wh_vis_curtain")
    m.add_pickup("health_small", (624, 96, 64))
    m.add_prop("models/props_farm/welding_machine01.mdl", (544, 48, 64), angles=(0, 45, 0), solid=6)
    m.add_prop("models/props_2fort/miningcrate001.mdl", (704, 48, 64), angles=(0, 15, 0), solid=6)

    # Overhead Shipyard Steel Gantry Bridge spanning high above the Diagonal Coastal Quay (columns >= 180 HU clear of track!)
    _add_detail_box(details, (424, 144, 64), (472, 192, 480), "METAL/IBEAM001", label="z3_diag_gantry_col_s")
    _add_detail_box(details, (584, 608, 64), (632, 656, 480), "METAL/IBEAM001", label="z3_diag_gantry_col_n")
    _add_detail_box(details, (424, 144, 464), (632, 656, 512), "METAL/ISLAND_GANTRY_METAL001", label="z3_diag_gantry_beam")
    _add_steel_truss_span(details, 456, 160, 600, 640, 512, 576, axis="y", bays=5, label="z3_diag_gantry_truss")
    m.add_prop("models/props_trainyard/crane_box001.mdl", (528, 400, 512), angles=(0, 20, 0), solid=0)
    _add_light_spot(m, (528, 400, 456), pitch=-90, yaw=0, color="245 225 180 500")

    # OPEN WEST DRYDOCK COASTAL TERRACE & PLAYABLE DISPLACEMENT OVERLOOK (Z=192, >512 HU off-track flank!)
    # Lower Z=0..64 carves out the West Sub-Terrace Bilge Pump Chamber (-1152..-640, 224..832), sealed above by Z=64..176!
    _add_slab_with_cutouts(
        m,
        -1408.0,
        128.0,
        -640.0,
        896.0,
        0.0,
        64.0,
        [(-1344.0, 192.0, -640.0, 864.0)],
        material="CONCRETE/CONCRETEWALL003",
        label="west_terrace_foundation_low",
    )
    m.add_box((-1408, 128, 64), (-640, 896, 176), material="CONCRETE/CONCRETEWALL003", label="west_terrace_foundation_sub")
    _add_slab_with_cutouts(
        m,
        -1408.0,
        128.0,
        -640.0,
        896.0,
        176.0,
        192.0,
        [(-1376.0, 160.0, -672.0, 864.0)],
        material="CONCRETE/CONCRETEWALL003",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"},
        label="west_terrace_foundation",
    )
    # PLAYABLE DISPLACEMENT SHEET 3 (nx=4, ny=3 -> 12 sewn tiles!): Sculpted Coastal Grass & Weathered Concrete Overlook!
    def _west_terrace_disp(x: float, y: float) -> float:
        # Gentle walkable slope rising slightly toward the western coastal bluff (-X) with natural mounds
        west_bias = max(0.0, (-768.0 - x) / 608.0)
        return 36.0 * west_bias + 18.0 * (0.5 + 0.5 * math.sin(x * 0.009) * math.cos(y * 0.008))

    def _west_terrace_z(x: float, y: float) -> float:
        tx = min((x - (-1376.0)) / 704.0, ((-672.0) - x) / 704.0)
        ty = min((y - 160.0) / 704.0, (864.0 - y) / 704.0)
        ex = min(1.0, max(0.0, tx / 0.14))
        ey = min(1.0, max(0.0, ty / 0.14))
        fx = ex * ex * (3.0 - 2.0 * ex)
        fy = ey * ey * (3.0 - 2.0 * ey)
        return round(192.0 + _west_terrace_disp(x, y) * fx * fy, 1)

    m.add_displacement_sheet(
        (-1376, 160, 176),
        (-672, 864, 192),
        "NATURE/BLENDCONCRETETOGRASS001",
        nx=4,
        ny=3,
        height_fn=_west_terrace_disp,
        alpha_fn=_coastal_alpha,
        feather_edges=True,
        feather_width=0.14,
        power=3,
        label="disp_play_z3_west_terrace",
    )
    m.add_prop("models/props_vehicles/train_flatcar_container.mdl", (-1120, 512, _west_terrace_z(-1120, 512) - 4.0), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_2fort/miningcrate001.mdl", (-832, 672, _west_terrace_z(-832, 672) - 2.0), angles=(0, 18, 0), solid=6)
    m.add_prop("models/props_hydro/water_barrel_cluster2.mdl", (-864, 320, _west_terrace_z(-864, 320) - 2.0), angles=(0, 40, 0), solid=6)
    m.add_pickup("health_medium", (-960, 512, _west_terrace_z(-960, 512) + 2.0))
    m.add_pickup("ammo_medium", (-960, 384, _west_terrace_z(-960, 384) + 2.0))
    m.add_box((-640, 256, 64), (-512, 768, 192), material="CONCRETE/CONCRETEWALL003", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="mid_spawn_balcony_ext")
    m.add_box((-544, 464, 192), (-512, 560, 320), material="METAL/WALL014D_HARBOR", label="mid_balcony_sightline_pier")
    m.add_box((-544, 608, 192), (-512, 768, 320), material="METAL/WALL014D_HARBOR", label="mid_balcony_north_screen")
    m.add_ramp((-640, -64, 64), (-512, 256, 192), ascend_toward="+y", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="mid_spawn_ramp_south")
    _add_stepped_stair_detail(details, (-640, -64, 64), (-512, 256, 192), ascend_toward="+y", label="mid_st_s")
    m.add_ramp((-640, 768, 64), (-512, 1088, 192), ascend_toward="-y", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="mid_spawn_ramp_north")
    _add_stepped_stair_detail(details, (-640, 768, 64), (-512, 1088, 192), ascend_toward="-y", label="mid_st_n")
    m.add_prop("models/props_trainyard/handrail128.mdl", (-520, 352, 192), angles=(0, 0, 0), solid=0)
    # CP 3 Sign (`skin=2` -> "C") mounted cleanly in front of vertical west cliff & Slipway Overlook SW corner (>= 85% visibility!)
    _add_detail_box(details, (-640, 1144, 288), (-572, 1160, 304), "METAL/IBEAM001", label="cp3_sign_bracket_w")
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (-572, 1152, 296), angles=(0, 0, 0), solid=0, skin=2)
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (-68, 1468, 304), angles=(0, 225, 0), solid=0, skin=2)

    # Drydock Heavy Industrial Machinery, Pumps & Dressing (ALL gameplay cover solid=6 & strictly outside diagonal cart!)
    m.add_prop("models/props_hydro/water_machinery1.mdl", (736, -64, 128), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_hydro/water_machinery2.mdl", (-112, -64, 128), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_hydro/water_machinery2.mdl", (-592, 320, 192), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_hydro/water_machinery3.mdl", (80, -64, 128), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_hydro/water_machinery4.mdl", (1584, 768, 64), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_2fort/waterpump001.mdl", (640, -64, 128), angles=(0, 180, 0), solid=6)
    m.add_prop("models/props_well/brewing_vat.mdl", (1584, 432, 64), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_2fort/tank002.mdl", (1472, 496, 64), angles=(0, 90, 0), solid=6)
    # Seal the narrow wall-behind-machinery wedge at (1616, 586, 64) against jump-in stranding
    m.add_box((1576, 520, 64), (1664, 720, 256), material="TOOLS/TOOLSPLAYERCLIP", label="clip_z3_machinery_pocket")
    m.add_prop("models/props_harbor/plates_harbor.mdl", (1648, 320, 64), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_harbor/plates_harbor2.mdl", (1648, 512, 64), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_harbor/foundry_chain_harbor.mdl", (476, 168, 160), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_harbor/foundry_chain_harbor.mdl", (636, 632, 160), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/propane_tank_tall01.mdl", (320, 768, 224), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_2fort/propane_tank_tall01.mdl", (348, 768, 224), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_2fort/ladder001.mdl", (384, 824, 224), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_2fort/hose001.mdl", (476, 120, 144), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_2fort/metalbucket001.mdl", (512, 768, 224), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_mining/conduit_outdoor384.mdl", (832, 824, 224), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_mining/conduit_outdoor256.mdl", (1152, 824, 224), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_mining/support_wall001a.mdl", (1656, 128, 64), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_lights/spotlight001a.mdl", (624, 196, 220), angles=(35, 90, 0), solid=0)
    m.add_prop("models/props_lights/spotlight001a.mdl", (936, 588, 208), angles=(35, 270, 0), solid=0)
    m.add_prop("models/props_lights/flood_light_base001.mdl", (744, 588, 208), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_lights/light_cone_farm.mdl", (448, 824, 416), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/miningcrate001.mdl", (432, 80, 64), angles=(0, 15, 0), solid=6)
    m.add_prop("models/props_c17/concrete_barrier001a.mdl", (48, 224, 64), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_2fort/oildrum.mdl", (-128, 960, 64), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_2fort/oildrum.mdl", (-128, 1004, 64), angles=(0, 45, 0), solid=6)
    m.add_prop("models/props_badlands/barrel03.mdl", (-400, 1440, 64), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_gameplay/sign_gameplay01_witharrow_l.mdl", (1152, -124, 240), angles=(0, 90, 0), solid=0)

    # Zone 3 Tactical Pickups
    m.add_pickup("health_medium", (448, -64, 128))
    m.add_pickup("ammo_medium", (544, -64, 128))
    m.add_pickup("health_full", (768, 744, 224))
    m.add_pickup("ammo_full", (1088, 744, 224))
    m.add_pickup("health_medium", (-448, 960, 64))
    m.add_pickup("ammo_medium", (-128, 1184, 64))

    # ==================================================================
    # 8. ZONE 4: RED NAVAL STRONGHOLD — EASED SLIPWAY + S-CURVE GATEHOUSE PLAZA + L-BAFFLE INSPECTION ROOM
    # ==================================================================
    # Eased 4-segment Lower Concrete Slipway Ramp (-60..464, max dSlope=0.089 -> full multi-wheelbase clearance!)
    m.add_box((36, 1152, 64), (132, 1472, 72), material="CONCRETE/CONCRETEWALL002_RED", label="z4_lower_slipway_sub1")
    m.add_box((132, 1152, 64), (228, 1472, 88), material="CONCRETE/CONCRETEWALL002_RED", label="z4_lower_slipway_sub2")
    m.add_box((228, 1152, 64), (464, 1472, 112), material="CONCRETE/CONCRETEWALL002_RED", label="z4_lower_slipway_sub3")
    m.add_ramp((-60, 1152, 64), (36, 1472, 72), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR003", label="z4_lower_slipway_ease1")
    m.add_ramp((36, 1152, 72), (132, 1472, 88), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR003", label="z4_lower_slipway_ease2")
    m.add_ramp((132, 1152, 88), (228, 1472, 112), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR003", label="z4_lower_slipway_ease3")
    m.add_ramp((228, 1152, 112), (464, 1472, 192), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR003", label="z4_lower_slipway_ramp")
    # Walkable Slipway North Overlook Gallery (trimmed to X=-64..448 for wide R=320 S-curve clearance!)
    m.add_box((-64, 1472, 64), (448, 2048, 192), material="CONCRETE/CONCRETEWALL002_RED", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z4_overlook_base")
    m.add_ramp((-320, 1640, 64), (-64, 1784, 192), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="z4_overlook_ramp_west")
    _add_stepped_stair_detail(details, (-320, 1640, 64), (-64, 1784, 192), ascend_toward="+x", label="z4_ovl_st_w")
    _add_walkable_building(
        m,
        details,
        -64,
        1472,
        448,
        1952,
        192,
        368,
        wall_mat="METAL/WALL011F",
        roof_mat="METAL/IMETAL001",
        door_sides=("west", "east"),
        door_width=144,
        door_height=144,
        light_color="252 232 198 380",
        label="z4_slipway_overlook_gallery",
    )
    m.add_box((-64, 1472, 384), (448, 2048, 560), material="BRICK/BRICKWALL004", face_materials={"top": "METAL/IMETAL001"}, label="z4_lower_north_bulkhead_top")
    m.add_box((-32, 1504, 560), (416, 2016, 1344), material="TOOLS/TOOLSSKYBOX", label="z4_lower_north_vis")
    m.add_pickup("health_medium", (192, 1712, 192))
    m.add_pickup("ammo_medium", (288, 1712, 192))

    # Mid-Slipway Gatehouse Plaza (X=464..960, Y=1152..2048, Z=64..192 -> accommodates sweeping R=320 S-curve!)
    m.add_box((464, 1152, 64), (960, 2048, 192), material="CONCRETE/CONCRETEWALL002_RED", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z4_gatehouse_plaza")
    m.add_box((448, 1472, 64), (464, 2048, 192), material="CONCRETE/CONCRETEWALL002_RED", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z4_gatehouse_plaza_seam")

    # ENCLOSED NAVAL INSPECTION ROOM & L-BAFFLE SHELTERED FLANK HALL (X=960..1632, Y=1152..1568, Z=192..544)
    m.add_box((960, 1152, 64), (1632, 1568, 192), material="CONCRETE/CONCRETEWALL002_RED", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="z4_insp_room_base")
    m.add_wall_with_opening((960, 1152, 192), (992, 1568, 544), axis="y", opening_center=1256, opening_width=144, opening_height=144, material="BRICK/BRICKWALL004", label="z4_insp_west_wall")
    _add_areaportal(m, (960, 1184, 192), (992, 1328, 336), label="z4_insp_ap_w")
    m.add_box((992, 1152, 192), (1632, 1184, 544), material="BRICK/BRICKWALL004", label="z4_insp_south_wall")
    m.add_box((992, 1536, 192), (1632, 1568, 544), material="BRICK/BRICKWALL004", label="z4_insp_north_wall")
    # Interior brick L-baffle wall completely sealing straight doorway-to-doorway sightline (leaves 160 HU north turn!)
    m.add_box((1088, 1184, 192), (1120, 1376, 544), material="BRICK/WALL028", label="z4_insp_baffle_wall")
    m.add_wall_with_opening((1600, 1184, 352), (1632, 1536, 544), axis="y", opening_center=1464, opening_width=144, opening_height=144, material="BRICK/BRICKWALL004", label="z4_insp_east_wall")
    _add_areaportal(m, (1600, 1392, 352), (1632, 1536, 496), label="z4_insp_ap_e")
    m.add_box((1600, 1184, 192), (1632, 1536, 352), material="CONCRETE/CONCRETEWALL002_RED", label="z4_insp_east_wall_base")
    # Smooth 1:3.0 Interior Flank Ramp inside Naval Inspection Room (X=1120..1600, Y=1184..1536, Z=192 -> 352!)
    m.add_ramp((1120, 1184, 192), (1600, 1536, 352), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR003", slope_material="METAL/METALSTAIR001A", label="z4_insp_flank_ramp")
    m.add_box((960, 1152, 544), (1632, 1568, 576), material="METAL/IMETAL001", label="z4_insp_roof")
    _add_detail_gable(details, 960, 1152, 1632, 1568, 576, 64, ridge_axis="x", wall_mat="BRICK/BRICKWALL004", roof_mat="METAL/IMETAL001", overhang=0, label="z4_insp_gable")
    m.add_box((992, 1184, 576), (1600, 1536, 1344), material="TOOLS/TOOLSSKYBOX", label="z4_insp_vis_curtain")
    for lx in (1040, 1312, 1536):
        _add_light_spot(m, (lx, 1440, 536), pitch=-90, yaw=0, color="248 232 204 420")
        m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (lx, 1440, 542), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_mining/computer_industrial01.mdl", (996, 1416, 192), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_mining/computer_industrial02.mdl", (996, 1496, 192), angles=(0, 0, 0), solid=0)
    m.add_pickup("health_medium", (1040, 1256, 192))
    m.add_pickup("ammo_medium", (1696, 1464, 352))

    # OFFSET NAVAL GATEHOUSE PORTAL spanning the +X Upper Slipway entry (X=960..1088, centered on Y=1728, 304 x 272 opening!)
    # Includes flush area-splitting func_areaportal isolating the entire Zone 4 Finale Hangar as its own BSP Area!
    m.add_box((960, 1568, 64), (1088, 2048, 192), material="CONCRETE/CONCRETEWALL002_RED", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z4_naval_gatehouse_floor")
    m.add_wall_with_opening(
        (960, 1568, 192),
        (1088, 2048, 608),
        axis="y",
        opening_center=1728,
        opening_width=304,
        opening_height=272,
        material="BRICK/BRICKWALL004",
        label="z4_naval_gatehouse",
    )
    _add_areaportal(m, (1008, 1576, 192), (1040, 1880, 464), label="z4_naval_gatehouse_zone_ap")
    _add_detail_box(details, (944, 1576, 464), (1088, 1880, 488), "METAL/IBEAM001", label="z4_naval_gate_lintel")
    _add_detail_gable(details, 960, 1568, 1088, 2048, 608, 72, ridge_axis="y", wall_mat="BRICK/BRICKWALL004", roof_mat="METAL/IMETAL001", overhang=16, label="z4_naval_gate_gable")
    m.add_box((976, 1568, 608), (1072, 2032, 1344), material="TOOLS/TOOLSSKYBOX", label="z4_gatehouse_vis_curtain")
    _add_light_spot(m, (1024, 1728, 440), pitch=-90, yaw=0, color="252 232 196 480")
    m.add_prop("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (956, 1600, 464), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_spytech/siren001.mdl", (956, 1896, 496), angles=(0, 180, 0), solid=0)

    # Eased 4-segment Upper Concrete Slipway Ramp (1088..1712, exact dSlope=0.0833 -> full multi-wheelbase clearance!)
    m.add_box((1088, 1568, 64), (1712, 2048, 192), material="CONCRETE/CONCRETEWALL002_RED", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z4_upper_slip_base")
    m.add_box((1184, 1568, 192), (1280, 1888, 200), material="CONCRETE/CONCRETEWALL002_RED", label="z4_upper_slip_sub1")
    m.add_box((1280, 1568, 192), (1376, 1888, 216), material="CONCRETE/CONCRETEWALL002_RED", label="z4_upper_slip_sub2")
    m.add_box((1376, 1568, 192), (1712, 1888, 240), material="CONCRETE/CONCRETEWALL002_RED", label="z4_upper_slip_sub3")
    m.add_ramp((1088, 1568, 192), (1184, 1888, 200), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR003", label="z4_upper_slipway_ease1")
    m.add_ramp((1184, 1568, 200), (1280, 1888, 216), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR003", label="z4_upper_slipway_ease2")
    m.add_ramp((1280, 1568, 216), (1376, 1888, 240), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR003", label="z4_upper_slipway_ease3")
    m.add_ramp((1376, 1568, 240), (1712, 1888, 352), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR003", label="z4_upper_slipway_ramp")
    m.add_box((1088, 1888, 192), (1712, 2048, 368), material="CONCRETE/CONCRETEWALL002E_RED", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z4_upper_slip_north_walk")

    # ==================================================================
    # 9. RED CLIFFSIDE RADAR, OPERATIONS TOWER & KINETIC FLOODED NAUTICAL TORPEDO DRYDOCK FINALE (Z=352)
    # ==================================================================
    # Split Finale Hangar Floor (Z=352) cleanly around ELONGATED FLOODED TORPEDO-WELL BAY (X=2112..2368, Y=-160..240)!
    m.add_box((1632, 1008, 0), (1920, 1568, 336), material="CONCRETE/CONCRETEWALL002_RED", label="z4_slipway_crest_sub_s")
    m.add_box((1712, 1568, 0), (1920, 2048, 352), material="CONCRETE/CONCRETEWALL002_RED", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z4_slipway_crest_sub_n")
    _add_slab_with_cutouts(
        m,
        1632.0,
        1008.0,
        1920.0,
        1568.0,
        336.0,
        352.0,
        [(1648.0, 1024.0, 1904.0, 1344.0)],
        material="CONCRETE/CONCRETEWALL002_RED",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR007"},
        label="z4_slipway_crest_apron",
    )
    m.add_displacement_sheet(
        (1648, 1024, 336),
        (1904, 1344, 352),
        "NATURE/BLENDGROUNDTOCONCRETE001",
        nx=3,
        ny=2,
        height_fn=lambda x, y: 16.0 * (0.5 + 0.5 * math.sin(x * 0.014) * math.cos(y * 0.014)),
        alpha_fn=_coastal_alpha,
        feather_edges=True,
        feather_width=0.18,
        power=3,
        label="disp_play_z4_crest_west",
    )
    m.add_box((1920, 240, 0), (2944, 2048, 352), material="CONCRETE/CONCRETEWALL002_RED", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z4_hangar_floor_north")
    m.add_box((1920, -256, 0), (2112, 240, 352), material="CONCRETE/CONCRETEWALL002_RED", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z4_hangar_floor_west_of_pit")
    m.add_box((2368, -256, 0), (2944, 240, 352), material="CONCRETE/CONCRETEWALL002_RED", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z4_hangar_floor_east_of_pit")
    m.add_box((2112, -256, 0), (2368, -160, 352), material="CONCRETE/CONCRETEWALL002_RED", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z4_hangar_floor_south_of_pit")

    # DISTINCTIVE NAUTICAL TORPEDO DRYDOCK & FLOODED HULL-REPAIR BAY (X=2112..2368, Y=-160..240!)
    # Recessed concrete drydock hull basin (Z=0..160 floor) + Flooded Seawater Well (Z=160..208) + Lethal trigger_hurt!
    m.add_box((2112, -160, 0), (2368, 240, 160), material="CONCRETE/CONCRETEWALL003B", face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"}, label="torpedo_bay_floor")
    _add_water_hazard(m, 2112, -160, 2368, 240, 208.0, "torpedo_bay_flooded", base_z=160.0)
    # Elongated Nautical Steel & Timber Torpedo Launch Cradle flanking the flooded well (func_detail, clear of cart!)
    for cy in (-112, -32, 48, 128, 192):
        # Angled steel & timber hull-cradle ribs along the flooded torpedo slip
        details.append(
            make_prism_brush(
                [(2112, cy - 16), (2144, cy - 12), (2144, cy + 12), (2112, cy + 16)],
                208,
                348,
                side_mat="WOOD/WOOD_WALL004",
                top_mat="METAL/IBEAM001",
                label=f"torpedo_cradle_w_{cy}",
            )
        )
        details.append(
            make_prism_brush(
                [(2336, cy - 12), (2368, cy - 16), (2368, cy + 16), (2336, cy + 12)],
                208,
                348,
                side_mat="WOOD/WOOD_WALL004",
                top_mat="METAL/IBEAM001",
                label=f"torpedo_cradle_e_{cy}",
            )
        )
    # Tapered Nautical Bow-Gate Bulkhead at the south end of the flooded torpedo slip (RED-painted structural steel!)
    details.append(
        make_prism_brush(
            [(2112, -160), (2192, -160), (2112, -96)],
            208,
            352,
            side_mat="METAL/WALL016E",
            top_mat="METAL/FLOORPLATE01",
            label="torpedo_prow_sw",
        )
    )
    details.append(
        make_prism_brush(
            [(2288, -160), (2368, -160), (2368, -96)],
            208,
            352,
            side_mat="METAL/WALL016E",
            top_mat="METAL/FLOORPLATE01",
            label="torpedo_prow_se",
        )
    )
    # Cantilevered Steel Slipway Coping Curbs & Mooring Cleats framing the flooded Torpedo Well (cleats solid=0!)
    _add_detail_box(details, (2084, -184, 352), (2396, -160, 372), "METAL/IBEAM001", label="torpedo_curb_south")
    _add_detail_box(details, (2084, -160, 352), (2112, 240, 372), "METAL/IBEAM001", label="torpedo_curb_west")
    _add_detail_box(details, (2368, -160, 352), (2396, 240, 372), "METAL/IBEAM001", label="torpedo_curb_east")
    m.add_prop("models/props_harbor/dock_cleat01_small.mdl", (2096, 176, 372), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_harbor/dock_cleat01_small.mdl", (2384, 176, 372), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_harbor/dock_cleat01_small.mdl", (2096, -64, 372), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_harbor/dock_cleat01_small.mdl", (2384, -64, 372), angles=(0, 0, 0), solid=0)
    # Contrasting Nautical Illumination: cool cyan-teal water reflections + balanced warm dock accent (R/B <= 1.45!)
    m.add_light((2240, 48, 256), color="60 220 230 480")
    m.add_light((2240, -64, 256), color="60 220 230 420")
    m.add_light((2240, 176, 272), color="255 198 135 360")

    # Independently Supported Shipyard Torpedo-Hoist Gantry Straddling the Flooded Well (RED-painted steel cab & truss!)
    _add_detail_box(details, (1968, 192, 352), (2032, 288, 768), "METAL/WALL016E", label="torpedo_gantry_west")
    _add_detail_box(details, (2448, 192, 352), (2512, 288, 768), "METAL/WALL016E", label="torpedo_gantry_east")
    _add_detail_box(details, (1968, 192, 736), (2512, 288, 784), "METAL/WALL011F", label="torpedo_gantry_beam")
    _add_detail_box(details, (2400, 192, 624), (2496, 288, 736), "METAL/WALL016E", label="torpedo_gantry_cab")
    _add_steel_truss_span(details, 1984, 208, 2496, 272, 784, 864, axis="x", bays=6, mat="METAL/WALL016E", label="torpedo_gantry_truss")
    m.add_prop("models/props_trainyard/crane_box001.mdl", (2240, 240, 736), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_mining/cranehook001.mdl", (2240, 240, 620), angles=(0, 90, 0), solid=0)

    # KINETIC NAUTICAL FINALE ENVIRONMENTAL STATE CHANGE (100% done by 0.614s -> >=0.18s margin before CaptureCurrentCP @ 0.8s!)
    # 1) Open Ribbed Steel Torpedo & Drop-Cradle Frame (keeps center sightline to RED Cart sign 100% UNOBSTRUCTED!)
    #    Drops 160 HU (0.57s) into surging Z=328 well so hoist side-rails & tail stay dramatically visible!
    m.vmf.add_entity(
        Entity(
            classname="func_movelinear",
            properties={
                "targetname": "torpedo_hoist_cradle",
                "movedir": "90 0 0",
                "movedistance": "160",
                "speed": "280",
                "blockdamage": "0",
                "spawnflags": "8",
            },
            brushes=[
                # Main horizontal RED-painted steel torpedo hull body (Z=408..452 -> plunges into Z=328 surge!)
                Brush.box((2208, -32, 408), (2272, 168, 452), material="METAL/WALL019E", face_materials={"top": "METAL/METALCHROME002"}, label="torpedo_hull_main"),
                # Yellow hazard warhead nose cone pointing south toward the sea-lock!
                Brush.box((2216, -84, 414), (2264, -32, 446), material="SIGNS/HAZARD_YELLOW001", label="torpedo_warhead_nose"),
                # Cruciform steel tail stabilizer fins at the north end
                Brush.box((2188, 168, 424), (2292, 200, 438), material="METAL/IBEAM001", label="torpedo_tail_fin_h"),
                Brush.box((2234, 168, 400), (2246, 200, 464), material="METAL/IBEAM001", label="torpedo_tail_fin_v"),
                # Open ribbed steel side hoist rails (X=2156..2174 & X=2306..2324 -> completely open center window!)
                Brush.box((2156, -16, 452), (2174, 168, 488), material="METAL/IBEAM001", label="torpedo_hoist_rail_w"),
                Brush.box((2306, -16, 452), (2324, 168, 488), material="METAL/IBEAM001", label="torpedo_hoist_rail_e"),
                # Slim curved/ribbed saddle straps cradling the torpedo belly without blocking the sign!
                Brush.box((2174, 8, 404), (2306, 24, 420), material="METAL/ISLAND_GANTRY_METAL001", label="torpedo_saddle_rib_s"),
                Brush.box((2174, 128, 404), (2306, 144, 420), material="METAL/ISLAND_GANTRY_METAL001", label="torpedo_saddle_rib_n"),
            ],
        )
    )
    # 2) Paired riveted steel sea-lock flood-sluice blast gates slide 64 HU apart (0.36s!) at the south torpedo prow!
    m.vmf.add_entity(
        Entity(
            classname="func_movelinear",
            properties={
                "targetname": "torpedo_sluice_gate_w",
                "movedir": "0 180 0",
                "movedistance": "64",
                "speed": "180",
                "blockdamage": "0",
                "spawnflags": "8",
            },
            brushes=[Brush.box((2160, -160, 208), (2240, -136, 352), material="METAL/METALDOOR001", label="torpedo_sluice_w")],
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="func_movelinear",
            properties={
                "targetname": "torpedo_sluice_gate_e",
                "movedir": "0 0 0",
                "movedistance": "64",
                "speed": "180",
                "blockdamage": "0",
                "spawnflags": "8",
            },
            brushes=[Brush.box((2240, -160, 208), (2320, -136, 352), material="METAL/METALDOOR001", label="torpedo_sluice_e")],
        )
    )
    # 3) Surging harbor water deck rises 124 HU from Z=204 to Z=328 (0.56s!) up to the drydock rim on detonation!
    m.vmf.add_entity(
        Entity(
            classname="func_movelinear",
            properties={
                "targetname": "torpedo_water_surge",
                "movedir": "-90 0 0",
                "movedistance": "124",
                "speed": "220",
                "blockdamage": "0",
                "spawnflags": "8",
            },
            brushes=[
                Brush.box(
                    (2120, -152, 180),
                    (2360, 232, 204),
                    material="TOOLS/TOOLSNODRAW",
                    face_materials={"top": "WATER/WATER_WELL"},
                    label="torpedo_water_surge_deck",
                )
            ],
        )
    )
    # 4) Pressurized drydock steam plume erupting from the torpedo bay on climax!
    for st_idx, st_y in enumerate((-48, 96), start=1):
        m.vmf.add_entity(
            Entity(
                classname="env_steam",
                properties={
                    "targetname": f"fx_finale_steam_{st_idx}",
                    "origin": f"2240 {st_y} 320",
                    "angles": "-90 0 0",
                    "InitialState": "0",
                    "SpreadSpeed": "45",
                    "Speed": "240",
                    "StartSize": "28",
                    "EndSize": "96",
                    "Rate": "32",
                    "JetLength": "260",
                    "rendercolor": "210 235 245",
                    "renderamt": "220",
                },
            )
        )

    # Naval Hangar North Hall Enclosure (Y=912..2048) + Relocated RED Brick & Steel Naval Torpedo Assembly Bay (374 HU clear of diagonal sweep!)
    _add_walkable_building(
        m,
        details,
        2400,
        1440,
        2880,
        1920,
        352,
        544,
        wall_mat="METAL/WALL011F",
        roof_mat="METAL/IMETAL001",
        door_sides=("west", "south"),
        door_width=160,
        door_height=144,
        light_color="245 232 210 380",
        label="z4_torpedo_assembly_bay",
    )
    m.add_box((2400, 1920, 352), (2944, 2048, 768), material="BRICK/BRICKWALL004", label="z4_hangar_blast_north_wall")
    m.add_box((2400, 1440, 560), (2880, 1920, 768), material="BRICK/BRICKWALL004", label="z4_hangar_blast_upper")
    # NE Magazine trimmed north of Y=1760 so East Courtyard North Doorway (Y=1520..1680) stays 100% open & walkable!
    m.add_box((2880, 1760, 352), (2944, 1920, 768), material="BRICK/BRICKWALL004", label="z4_hangar_ne_magazine")
    m.add_box((2432, 1472, 800), (2912, 2016, 1344), material="TOOLS/TOOLSSKYBOX", label="z4_hangar_bulkhead_vis")
    m.add_pickup("health_medium", (2640, 1680, 352))
    m.add_pickup("ammo_medium", (2752, 1680, 352))
    m.add_wall_with_opening(
        (1920, 912, 352),
        (2624, 1008, 768),
        axis="x",
        opening_center=2240,
        opening_width=320,
        opening_height=256,
        material="BRICK/BRICKWALL004",
        label="z4_hangar_truss_arch",
    )
    _add_detail_box(details, (2072, 896, 608), (2408, 1024, 632), "METAL/WALL016E", label="z4_hangar_arch_lintel")
    _add_detail_box(details, (1920, 896, 704), (2624, 1024, 752), "METAL/WALL011F", label="z4_hangar_arch_red_fascia")
    # Prominent CP 4 "D" (`RED Cart`, skin=3) Signboards mounted cleanly ABOVE Hangar Archway lintel (>= 75% LOS!)
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (2240, 1016, 668), angles=(0, 90, 0), solid=0, skin=3)
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (2240, 904, 668), angles=(0, 270, 0), solid=0, skin=3)
    # Warm Brick Naval Workshop Bay tucked against West Hangar Wall (X=1920..2048, Y=352..768 -> 192 HU clear of X=2240 track!)
    m.add_box((1920, 352, 352), (2048, 384, 528), material="BRICK/BRICKWALL004", label="z4_west_workshop_s")
    m.add_box((1920, 736, 352), (2048, 768, 528), material="BRICK/BRICKWALL004", label="z4_west_workshop_n")
    m.add_box((1920, 352, 512), (2048, 768, 536), material="WOOD/WALL003", face_materials={"top": "METAL/IMETAL001"}, label="z4_west_workshop_canopy")
    _add_detail_box(details, (2032, 384, 352), (2048, 400, 512), "METAL/WALL016E", label="z4_west_workshop_post_s")
    _add_detail_box(details, (2032, 720, 352), (2048, 736, 512), "METAL/WALL016E", label="z4_west_workshop_post_n")
    _add_light_spot(m, (1984, 560, 504), pitch=-90, yaw=0, color="255 218 168 380")
    m.add_prop("models/props_farm/welding_machine01.mdl", (1968, 624, 352), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_farm/tools_rack.mdl", (1924, 560, 420), angles=(0, 0, 0), solid=0)
    # Hangar East Wall pierced by TWO screened doorways (with areaportals!) into the Zone 4 East Naval Supply Courtyard (>512 HU off-track flank!)
    m.add_wall_with_opening((2944, 320, 352), (3008, 1024, 832), axis="y", opening_center=448, opening_width=160, opening_height=160, material="BRICK/BRICKWALL004", label="z4_hangar_east_wall_s")
    m.add_wall_with_opening((2944, 1024, 352), (3008, 2048, 832), axis="y", opening_center=1600, opening_width=160, opening_height=160, material="BRICK/BRICKWALL004", label="z4_hangar_east_wall_n")
    _add_areaportal(m, (2944, 368, 352), (3008, 528, 512), label="z4_east_courtyard_ap_s")
    _add_areaportal(m, (2944, 1520, 352), (3008, 1680, 512), label="z4_east_courtyard_ap_n")
    # Zone 4 East Naval Radar & Supply Courtyard (X=3008..3552, Y=320..2048, Z=352) + 30 SEWN PLAYABLE DISPLACEMENT TILES!
    m.add_box((2944, 320, 0), (3552, 2048, 336), material="CONCRETE/CONCRETEWALL002_RED", label="z4_east_courtyard_sub")
    _add_slab_with_cutouts(
        m,
        2944.0,
        320.0,
        3552.0,
        2048.0,
        336.0,
        352.0,
        [
            (3024.0, 368.0, 3520.0, 928.0),
            (3024.0, 1024.0, 3520.0, 1408.0),
            (3024.0, 1504.0, 3520.0, 2016.0),
        ],
        material="CONCRETE/CONCRETEWALL002_RED",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR007_HARBOR"},
        label="z4_east_courtyard_floor",
    )
    def _z4_yard_disp(x: float, y: float) -> float:
        east_bias = max(0.0, (x - 3100.0) / 420.0)
        return 30.0 * east_bias + 16.0 * (0.5 + 0.5 * math.sin(x * 0.011) * math.cos(y * 0.009))

    # PLAYABLE DISPLACEMENT SHEET 6 (nx=4, ny=3 -> 12 sewn tiles): South Naval Courtyard Eroded Gravel & Grass Bank!
    m.add_displacement_sheet(
        (3024, 368, 336),
        (3520, 928, 352),
        "NATURE/BLENDCONCRETETOGRASS002",
        nx=4,
        ny=3,
        height_fn=_z4_yard_disp,
        alpha_fn=_coastal_alpha,
        feather_edges=True,
        feather_width=0.16,
        power=3,
        label="disp_play_z4_yard_south",
    )
    # PLAYABLE DISPLACEMENT SHEET 7 (nx=3, ny=2 -> 6 sewn tiles): Mid Naval Courtyard Weathered Gravel Bank!
    m.add_displacement_sheet(
        (3024, 1024, 336),
        (3520, 1408, 352),
        "COALMINES/BLENDBEACH_TO_BEACH",
        nx=3,
        ny=2,
        height_fn=lambda x, y: 20.0 * (0.5 + 0.5 * math.sin(x * 0.014) * math.cos(y * 0.014)),
        alpha_fn=_coastal_alpha,
        feather_edges=True,
        feather_width=0.18,
        power=3,
        label="disp_play_z4_yard_mid",
    )
    # PLAYABLE DISPLACEMENT SHEET 8 (nx=4, ny=3 -> 12 sewn tiles): North Naval Courtyard Coastal Embankment!
    m.add_displacement_sheet(
        (3024, 1504, 336),
        (3520, 2016, 352),
        "NATURE/BLENDCONCRETETOGRASS001",
        nx=4,
        ny=3,
        height_fn=_z4_yard_disp,
        alpha_fn=_coastal_alpha,
        feather_edges=True,
        feather_width=0.16,
        power=3,
        label="disp_play_z4_yard_north",
    )
    m.add_box((3008, 304, 352), (3552, 336, 672), material="BRICK/WALL029", label="z4_east_courtyard_south_wall")
    m.add_box((2960, 320, 832), (2992, 2240, 1344), material="TOOLS/TOOLSSKYBOX", label="z4_hangar_east_vis_curtain")
    m.add_box((2992, 320, 672), (3680, 336, 1344), material="TOOLS/TOOLSSKYBOX", label="z4_east_courtyard_south_vis")
    m.add_box((3008, 960, 352), (3360, 1024, 672), material="BRICK/WALL028", label="z4_east_courtyard_baffle")
    m.add_box((3200, 1408, 352), (3552, 1472, 608), material="COALMINES/RED_WALL3_MIDDLE", label="z4_east_courtyard_baffle_n")
    # Containers cleanly centered in open south & north yards (>= 192 HU walk lanes clear of both courtyard baffles!)
    m.add_prop("models/props_vehicles/train_flatcar_container_01b.mdl", (3264, 624, 352), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_vehicles/train_flatcar_container_01c.mdl", (3296, 1744, 352), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_2fort/miningcrate001.mdl", (3120, 1056, 352), angles=(0, 20, 0), solid=6)
    m.add_prop("models/props_hydro/water_barrel_cluster2.mdl", (3440, 1280, 352), angles=(0, 40, 0), solid=6)
    _add_light_spot(m, (3264, 640, 680), pitch=-90, yaw=0, color="248 232 200 480")
    _add_light_spot(m, (3264, 1600, 680), pitch=-90, yaw=0, color="248 232 200 480")
    m.add_pickup("health_medium", (3424, 944, 352))
    m.add_pickup("ammo_full", (3424, 1008, 352))
    m.add_pickup("health_small", (3072, 1472, 352))
    m.add_pickup("ammo_medium", (3136, 1472, 352))
    m.add_box((1920, 912, 768), (2944, 2048, 800), material="METAL/IMETAL001", label="z4_hangar_north_roof")
    _add_detail_gable(details, 1920, 912, 2944, 2048, 800, 96, ridge_axis="y", wall_mat="BRICK/BRICKWALL004", roof_mat="METAL/IMETAL001", overhang=16, label="z4_hangar_north_gable")
    m.add_box((1952, 928, 800), (2912, 992, 1344), material="TOOLS/TOOLSSKYBOX", label="z4_hangar_arch_vis_curtain")
    _add_steel_truss_span(details, 1936, 1168, 2928, 1200, 704, 768, axis="x", bays=6, mat="METAL/WALL016E", label="z4_hangar_truss_1184")
    for hx in (2112, 2496):
        _add_light_spot(m, (hx, 1184, 700), pitch=-90, yaw=0, color="248 230 198 500")
        m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (hx, 1184, 766), angles=(0, 0, 0), solid=0)
    _add_light_spot(m, (1824, 1760, 640), pitch=-85, yaw=0, color="248 230 198 500")

    # Contestable East Hangar Observation Mezzanine (Warm RED Brick Workshop base + steel deck!)
    m.add_box((2624, 640, 352), (2944, 1024, 512), material="BRICK/BRICKWALL004D", face_materials={"top": "METAL/FLOORPLATE01"}, label="z4_east_hangar_mezzanine")
    m.add_ramp((2624, 1024, 352), (2784, 1344, 512), ascend_toward="-y", material="METAL/FLOORPLATE01", slope_material="METAL/METALSTAIR001A", label="z4_mezzanine_ramp_north")
    _add_stepped_stair_detail(details, (2624, 1024, 352), (2784, 1344, 512), ascend_toward="-y", label="z4_mezz_st_n")
    m.add_ramp((2624, 320, 352), (2784, 640, 512), ascend_toward="+y", material="METAL/FLOORPLATE01", slope_material="METAL/METALSTAIR001A", label="z4_mezzanine_ramp_south")
    _add_stepped_stair_detail(details, (2624, 320, 352), (2784, 640, 512), ascend_toward="+y", label="z4_mezz_st_s")
    m.add_prop("models/props_trainyard/handrail128.mdl", (2632, 736, 512), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (2632, 944, 512), angles=(0, 180, 0), solid=0)

    # RED CLIFFSIDE RADAR DEFENDER BALCONY (Z=512) + RECOGNIZABLE RED NAVAL OPERATIONS TOWER OVERLOOKING THE MOVING CRADLE!
    m.add_box((1920, -576, 0), (2592, -256, 512), material="BRICK/BRICKWALL004", face_materials={"top": "METAL/FLOORPLATE01"}, label="red_radar_balcony")
    m.add_box((1920, -576, 512), (2592, -448, 768), material="BRICK/BRICKWALL004", label="red_radar_balcony_backwall")
    # Towering RED Drydock Operations Control Cab cantilevered cleanly above Z=640..848 (leaves Z=512 balcony 100% walkable underneath!)
    m.add_box((2032, -464, 512), (2080, -384, 640), material="BRICK/BRICKWALL004D", label="red_ops_tower_pier_w")
    m.add_box((2400, -464, 512), (2448, -384, 640), material="BRICK/BRICKWALL004D", label="red_ops_tower_pier_e")
    m.add_box((2048, -576, 640), (2432, -352, 672), material="METAL/WALL016E", label="red_ops_tower_deck")
    # Recessed observation cab walls (west/east/south solid RED-painted steel + north glazed lookout mullions!)
    m.add_box((2048, -576, 672), (2096, -352, 816), material="METAL/WALL011F", label="red_ops_tower_wall_w")
    m.add_box((2384, -576, 672), (2432, -352, 816), material="METAL/WALL011F", label="red_ops_tower_wall_e")
    m.add_box((2096, -576, 672), (2384, -528, 816), material="BRICK/BRICKWALL004", label="red_ops_tower_wall_s")
    m.add_box((2096, -384, 672), (2384, -352, 712), material="METAL/WALL016E", label="red_ops_tower_sill_n")
    m.add_box((2096, -384, 784), (2384, -352, 816), material="METAL/WALL016E", label="red_ops_tower_lintel_n")
    for mux in (2176, 2240, 2304):
        _add_detail_box(details, (mux - 6, -372, 712), (mux + 6, -352, 784), "METAL/IBEAM001", label=f"red_ops_mullion_{mux}")
    m.add_box((2032, -592, 816), (2448, -336, 840), material="METAL/IMETAL001", label="red_ops_tower_roof")
    _add_detail_gable(details, 2048, -576, 2432, -352, 840, 48, ridge_axis="x", wall_mat="METAL/WALL011F", roof_mat="METAL/IMETAL001", overhang=16, label="red_ops_tower_gable")
    _add_light_spot(m, (2240, -448, 792), pitch=-75, yaw=90, color="255 215 160 440")
    m.add_prop("models/props_spytech/radar_top001.mdl", (2240, -464, 888), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_spytech/siren001.mdl", (2064, -348, 796), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_spytech/siren001.mdl", (2416, -348, 796), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_2fort/chimney003.mdl", (2112, -528, 864), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_spytech/computer_wall02.mdl", (2160, -520, 672), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_spytech/computer_wall04.mdl", (2288, -520, 672), angles=(0, 90, 0), solid=0)
    m.add_box((2592, -576, 0), (3104, -256, 352), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="red_exit2_vestibule_floor")
    m.add_ramp((2592, -448, 352), (2912, -288, 512), ascend_toward="-x", material="METAL/FLOORPLATE01", slope_material="METAL/METALSTAIR001A", label="red_exit2_balcony_ramp")
    _add_stepped_stair_detail(details, (2592, -448, 352), (2912, -288, 512), ascend_toward="-x", label="red_ex2_st")
    m.add_box((2592, -576, 352), (3104, -448, 672), material="BRICK/BRICKWALL004", label="red_exit2_wall_south")
    m.add_box((2592, -288, 352), (3104, -256, 672), material="BRICK/BRICKWALL004", label="red_exit2_wall_north")

    # Contestable West & East Balcony Ramps (exact 1:2, leaving wide 68-HU walk-out aisles flanking the south torpedo apron -> 0 traps!)
    m.add_ramp((1920, -256, 352), (2016, 64, 512), ascend_toward="-y", material="METAL/FLOORPLATE01", slope_material="METAL/METALSTAIR001A", label="red_balcony_ramp_west")
    _add_stepped_stair_detail(details, (1920, -256, 352), (2016, 64, 512), ascend_toward="-y", label="red_bal_st_w")
    m.add_ramp((2464, -256, 352), (2576, 64, 512), ascend_toward="-y", material="METAL/FLOORPLATE01", slope_material="METAL/METALSTAIR001A", label="red_balcony_ramp_east")
    _add_stepped_stair_detail(details, (2464, -256, 352), (2576, 64, 512), ascend_toward="-y", label="red_bal_st_e")
    m.add_prop("models/props_trainyard/handrail128.mdl", (2144, -264, 512), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (2272, -264, 512), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (2368, -264, 512), angles=(0, 90, 0), solid=0)
    m.add_box((2184, -296, 512), (2296, -264, 624), material="METAL/WALL016E", label="red_balcony_blast_shield")
    # Distinct RED Cart Finale Sign (`skin=3`) raised above open ribbed torpedo hoist frame for >= 75% unobstructed approach LOS!
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (2240, -258, 580), angles=(0, 90, 0), solid=0, skin=3)

    # RED FINAL SPAWN — "NAVAL COMMAND BUNKER" (X=3136..3488, >= 192 HU flat aprons outside BOTH exits!)
    m.add_box((2944, -576, 0), (3552, 320, 352), material="CONCRETE/CONCRETEWALL002_RED", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="red_bunker_foundation")
    red_finale_room = _add_multi_exit_spawn_room(
        m,
        details,
        team="red",
        name_prefix="red_spawn_finale",
        mins=(3136, -512, 352),
        maxs=(3488, 192, 576),
        exits=[
            {"face": "-x", "center": 80.0, "width": 160.0, "height": 160.0},
            {"face": "-x", "center": -368.0, "width": 160.0, "height": 160.0},
        ],
        wall_mat="BRICK/WALL029",
        floor_mat="TILE/FLOOR_TILE_007A",
        ceil_mat="METAL/IBEAM001",
        locker_origin=(3312, 170, 352),
        locker_yaw=270.0,
        spawn_yaw=180.0,
        spawn_bounds=(3200.0, -448.0, 3424.0, 64.0),
        cols=3,
        rows=4,
        start_disabled=True,
        gable_axis="y",
        gable_height=64.0,
    )
    m.vmf.add_entity(
        Entity(
            classname="info_teleport_destination",
            properties={"targetname": "red_finale_tp_dest", "origin": "3312 -192 368", "angles": "0 180 0"},
        )
    )
    # Screened Concrete Naval Command Vestibule separating RED's 2 exits (>= 192 HU clear aprons!)
    m.add_box((2784, -256, 352), (3104, -64, 608), material="BRICK/WALL029", label="red_vestibule_divider")
    m.add_box((2784, -64, 576), (3104, 288, 608), material="METAL/IMETAL003", label="red_vestibule_roof_n")
    m.add_box((2592, -576, 672), (3104, -256, 704), material="METAL/IMETAL003", label="red_vestibule_roof_s")
    m.add_box((2784, -64, 352), (2816, 176, 576), material="CONCRETE/CONCRETEWALL002_RED", label="red_exit1_baffle_wall")
    _add_light_spot(m, (2960, 80, 560), pitch=-85, yaw=180, color="248 230 198 420")
    _add_light_spot(m, (2976, -368, 640), pitch=-85, yaw=180, color="248 230 198 420")
    m.add_prop("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (2820, 80, 448), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/fire_extinguisher.mdl", (3096, 224, 396), angles=(0, 180, 0), solid=0)

    # RED CLIFFSIDE RADAR TOWER LANDMARK crowning the SE headland (cleanly atop Z=880 headland!)
    m.add_box((2496, -928, 880), (2944, -576, 1024), material="CONCRETE/COMPUTERWALL005A", face_materials={"top": "METAL/IMETAL003"}, label="red_radar_tower_bunker")
    m.add_prop("models/props_spytech/satellite_dish001.mdl", (2720, -752, 1024), angles=(0, 145, 0))
    m.add_prop("models/props_spytech/radar001.mdl", (2240, -768, 880 + 160), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_spytech/radar002.mdl", (2976, -752, 880), angles=(0, 120, 0), solid=0)
    m.add_prop("models/props_spytech/radar_top001.mdl", (2976, -752, 880 + 160 + 13), angles=(0, 45, 0), solid=0)
    m.add_prop("models/props_trainyard/power_pylon.mdl", (2784, -2304, 880), angles=(0, 30, 0), solid=0)

    # Naval Radar Control Consoles & Purposeful Finale Hangar Dressing (ALL strictly outside cart corridor!)
    m.add_prop("models/props_spytech/computer_wall02.mdl", (2112, -440, 512), angles=(0, 90, 0))
    m.add_prop("models/props_spytech/computer_wall03.mdl", (2176, -440, 512), angles=(0, 90, 0))
    m.add_prop("models/props_spytech/computer_wall04.mdl", (2240, -440, 512), angles=(0, 90, 0))
    m.add_prop("models/props_spytech/computer_wall05.mdl", (2304, -440, 512), angles=(0, 90, 0))
    m.add_prop("models/props_spytech/control_room_console01.mdl", (2020, -412, 512), angles=(0, 90, 0))
    m.add_prop("models/props_spytech/control_room_console02.mdl", (2464, -416, 512), angles=(0, 90, 0))
    m.add_prop("models/props_spytech/control_room_console03.mdl", (2784, 768, 512), angles=(0, 180, 0))
    m.add_prop("models/props_spytech/control_room_console04.mdl", (2784, 928, 512), angles=(0, 180, 0))
    m.add_prop("models/props_spytech/tv001.mdl", (2936, 848, 584), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_spytech/siren001.mdl", (2032, 240, 560), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_spytech/siren001.mdl", (2448, 240, 560), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_well/computer_cart01.mdl", (2848, 960, 512), angles=(0, 210, 0))
    m.add_prop("models/props_well/computer_cart02.mdl", (2848, 688, 512), angles=(0, 150, 0))
    m.add_prop("models/props_mining/computer_industrial03.mdl", (1926, 480, 352), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_mining/computer_industrial04.mdl", (1926, 544, 352), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_c17/concrete_barrier001a.mdl", (2016, 640, 352), angles=(0, 90, 0))
    m.add_prop("models/props_2fort/miningcrate001.mdl", (2464, 640, 352), angles=(0, 22, 0))
    m.add_prop("models/props_hydro/water_barrel_cluster3.mdl", (2000, 848, 352), angles=(0, 30, 0))
    m.add_prop("models/props_hydro/barrel_crate.mdl", (2528, 1216, 352), angles=(0, 15, 0))
    m.add_prop("models/props_vehicles/train_flatcar_container_01b.mdl", (1792, 1968, 352), angles=(0, 0, 0))
    m.add_prop("models/props_2fort/corrugated_metal004.mdl", (1926, 704, 480), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/corrugated_metal007.mdl", (2938, 1344, 480), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_2fort/groundlight001.mdl", (2096, 224, 372), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/groundlight001.mdl", (2384, 224, 372), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/groundlight001.mdl", (2096, -160, 372), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/groundlight001.mdl", (2384, -160, 372), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_spytech/vent_system_vent01.mdl", (2240, 1184, 766), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_farm/vent001.mdl", (2048, 1280, 766), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/wastebasket01.mdl", (2880, 720, 512 + 32), angles=(0, 0, 0))
    m.add_prop("models/props_granary/grain_sack.mdl", (1704, 1384, 352), angles=(0, 20, 0))
    m.add_prop("models/props_2fort/tire003.mdl", (2848, 1440, 352), angles=(0, 0, 0))
    m.add_prop("models/props_trainyard/beer_keg001.mdl", (2864, 1376, 352 + 35), angles=(0, 0, 0))

    # Curated Maritime & Dockyard Dressing Pass (ALL hard cover solid=6, zero floating/outside-map props!)
    for dmdl, dpos, dang, dsolid in (
        ("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (-2368, -1538, 360), (0, 270, 0), 0),
        ("models/props_gameplay/sign_gameplay01_witharrow_l.mdl", (-1212, -1088, 320), (0, 0, 0), 0),
        ("models/props_gameplay/sign_gameplay01.mdl", (-1600, -1968, 384), (0, 180, 0), 0),
        ("models/props_farm/conduit02.mdl", (-2368, -1534, 320), (0, 270, 0), 0),
        ("models/props_farm/conduit_pipe01.mdl", (-1856, -1534, 288), (0, 270, 0), 0),
        ("models/props_2fort/oildrum.mdl", (-2656, -2016, 256), (0, 15, 0), 6),
        ("models/props_2fort/oildrum.mdl", (-2616, -2016, 256), (0, 55, 0), 6),
        ("models/props_2fort/oildrum.mdl", (-1440, -2016, 192), (0, 20, 0), 6),
        ("models/props_farm/pallet001.mdl", (-2496, -1568, 256), (0, 0, 0), 6),
        ("models/props_farm/pallet001.mdl", (-1152, -1632, 192), (0, 90, 0), 6),
        ("models/props_farm/box_cluster01.mdl", (-2496, -1568, 266), (0, 10, 0), 6),
        ("models/props_2fort/miningcrate001.mdl", (-1312, -704, 192), (0, 30, 0), 6),
        ("models/props_2fort/miningcrate002.mdl", (-1312, -640, 192), (0, 75, 0), 6),
        ("models/props_gameplay/security_fence128.mdl", (-2112, -2060, 304), (0, 90, 0), 0),
        ("models/props_2fort/window004.mdl", (-638, -1276, 284), (0, 180, 0), 0),
        ("models/props_2fort/window004.mdl", (126, -1276, 284), (0, 0, 0), 0),
        ("models/props_farm/gutter_pipe_128.mdl", (-644, -1028, 288), (0, 180, 0), 0),
        ("models/props_farm/gutter_pipe_128.mdl", (132, -1028, 288), (0, 0, 0), 0),
        ("models/props_lights/lamp001.mdl", (-352, -564, 420), (0, 270, 0), 0),
        ("models/props_lights/lamp001.mdl", (-32, -564, 420), (0, 270, 0), 0),
        ("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (556, -1152, 320), (0, 180, 0), 0),
        ("models/props_gameplay/sign_gameplay01_witharrow_l.mdl", (1156, -1408, 320), (0, 0, 0), 0),
        ("models/props_gameplay/sign_gameplay01_hanging01.mdl", (384, -1488, 396), (0, 270, 0), 0),
        ("models/props_2fort/window004.mdl", (720, -1538, 288), (0, 270, 0), 0),
        ("models/props_2fort/window004.mdl", (1072, -1538, 288), (0, 270, 0), 0),
        ("models/props_2fort/window004d.mdl", (960, -1022, 416), (0, 90, 0), 0),
        ("models/props_2fort/window004d.mdl", (1056, -1022, 416), (0, 90, 0), 0),
        ("models/props_farm/pallet001.mdl", (1624, -1728, 128), (0, 0, 0), 6),
        ("models/props_farm/spool_rope.mdl", (1624, -1728, 158), (0, 0, 0), 6),
        ("models/props_hydro/metal_barrier02.mdl", (-128, -1680, 192), (0, 0, 0), 6),
        ("models/props_lights/lamp001.mdl", (1248, -964, 448), (0, 270, 0), 0),
        ("models/props_lights/lamp001.mdl", (1568, -964, 448), (0, 270, 0), 0),
        ("models/props_2fort/chimney006.mdl", (1408, -864, 668), (0, 0, 0), 0),
        ("models/props_2fort/fire_extinguisher.mdl", (658, -1120, 224), (0, 0, 0), 0),
        ("models/props_mining/sign001.mdl", (1648, -1024, 192), (0, 180, 0), 6),
        ("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (-508, 512, 264), (0, 0, 0), 0),
        ("models/props_gameplay/sign_gameplay01_witharrow_l.mdl", (1596, 640, 208), (0, 180, 0), 0),
        ("models/props_gameplay/sign_gameplay01.mdl", (624, 196, 204), (0, 90, 0), 0),
        ("models/props_mining/bridge_support01.mdl", (1232, -256, 64), (0, 0, 0), 6),
        ("models/props_mining/bridge_support01.mdl", (1584, -256, 64), (0, 180, 0), 6),
        ("models/props_mining/conduit_outdoor256.mdl", (448, 824, 224), (0, 270, 0), 0),
        ("models/props_mining/conduit_outdoor256.mdl", (128, -124, 128), (0, 90, 0), 0),
        ("models/props_farm/conduit01.mdl", (704, -124, 208), (0, 90, 0), 0),
        ("models/props_2fort/ladder001.mdl", (960, 824, 224), (0, 270, 0), 0),
        ("models/props_2fort/ladder001.mdl", (1120, -124, 128), (0, 90, 0), 0),
        ("models/props_2fort/miningcrate002.mdl", (432, 128, 64), (0, 10, 0), 6),
        ("models/props_farm/pallet001.mdl", (48, 184, 64), (0, 0, 0), 6),
        ("models/props_farm/box_cluster03.mdl", (48, 184, 74), (0, 20, 0), 6),
        ("models/props_2fort/oildrum.mdl", (1600, 320, 64), (0, 0, 0), 6),
        ("models/props_2fort/oildrum.mdl", (1600, 360, 64), (0, 80, 0), 6),
        ("models/props_lights/spotlight001a.mdl", (472, 192, 220), (35, 90, 0), 0),
        ("models/props_lights/spotlight001a.mdl", (1120, 588, 208), (35, 270, 0), 0),
        ("models/props_lights/lamp001.mdl", (-516, 384, 296), (0, 0, 0), 0),
        ("models/props_lights/lamp001.mdl", (-516, 640, 296), (0, 0, 0), 0),
        ("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (956, 1952, 320), (0, 180, 0), 0),
        ("models/props_gameplay/sign_gameplay01_witharrow_l.mdl", (1924, 864, 480), (0, 0, 0), 0),
        ("models/props_gameplay/sign_gameplay01_hanging01.mdl", (2240, 960, 604), (0, 270, 0), 0),
        ("models/props_lights/lamp001.mdl", (956, 1592, 480), (0, 180, 0), 0),
        ("models/props_lights/lamp001.mdl", (1092, 1592, 480), (0, 0, 0), 0),
        ("models/props_lights/spotlight001a.mdl", (2032, 208, 688), (45, 290, 0), 0),
        ("models/props_lights/spotlight001a.mdl", (2448, 208, 688), (45, 250, 0), 0),
        ("models/props_lights/flood_light_base001.mdl", (2032, 208, 704), (0, 270, 0), 0),
        ("models/props_lights/flood_light_base001.mdl", (2448, 208, 704), (0, 270, 0), 0),
        ("models/props_mining/support_wall001a.mdl", (1924, 640, 352), (0, 0, 0), 0),
        ("models/props_mining/support_wall001a.mdl", (1924, 320, 352), (0, 0, 0), 0),
        ("models/props_2fort/window004.mdl", (2940, 768, 608), (0, 180, 0), 0),
        ("models/props_2fort/window004.mdl", (2940, 944, 608), (0, 180, 0), 0),
        ("models/props_2fort/chimney006.mdl", (2240, 1184, 864), (0, 0, 0), 0),
        ("models/props_2fort/chimney006.mdl", (2560, 1184, 864), (0, 0, 0), 0),
        ("models/props_farm/concrete_block001.mdl", (2080, 832, 352), (0, 90, 0), 6),
        ("models/props_hydro/metal_barrier01.mdl", (2528, 832, 352 + 64), (0, 180, 0), 6),
        ("models/props_2fort/locker001.mdl", (3464, 96, 352), (0, 180, 0), 6),
        ("models/props_2fort/locker001.mdl", (3464, -416, 352), (0, 180, 0), 6),
        ("models/props_2fort/chalkboard01.mdl", (3480, -288, 444), (0, 270, 0), 0),
        ("models/props_spytech/wall_clock.mdl", (3482, -32, 496), (0, 180, 0), 0),
    ):
        m.add_prop(dmdl, dpos, angles=dang, solid=dsolid)

    # Finale Tactical Pickups
    m.add_pickup("health_medium", (2176, -368, 512))
    m.add_pickup("ammo_full", (2368, -368, 512))
    m.add_pickup("health_full", (2784, 832, 512))
    m.add_pickup("ammo_medium", (2784, 960, 512))
    m.add_pickup("health_medium", (2016, 448, 352))
    m.add_pickup("ammo_medium", (2496, 448, 352))

    # ==================================================================
    # 10. ENVIRONMENTAL PRODUCTION PASS: LIGHTS, CUBEMAPS, LOOPING AUDIO, CAMERAS, NOBUILD
    # ==================================================================
    # All light_spot origins verified strictly in open air (0 embedded lights!)
    for lpos, lp, ly, lcol in (
        ((-2368, -1792, 464), -80, 0, "255 228 176 460"),
        ((-960, -1792, 432), -80, 90, "255 224 170 460"),
        ((-960, -768, 432), -80, 0, "255 224 170 460"),
        ((-672, -1168, 336), -75, 0, "255 215 155 380"),
        ((160, -1168, 336), -75, 180, "255 215 155 380"),
        ((384, -768, 432), -80, 270, "255 224 166 250"),
        ((384, -1584, 392), -85, 270, "255 220 158 240"),
        ((896, -1792, 512), -85, 0, "255 220 158 260"),
        ((1408, -1792, 384), -80, 90, "255 220 158 220"),
        ((1408, -1008, 432), -85, 90, "255 220 158 250"),
        ((1408, -512, 352), -75, 90, "220 235 255 440"),
        ((1408, 160, 320), -80, 180, "255 220 165 460"),
        ((832, 320, 320), -80, 90, "255 220 165 460"),
        ((256, 480, 328), -85, 180, "255 220 165 460"),
        ((-320, 480, 320), -80, 90, "255 220 165 460"),
        ((-320, 1152, 320), -80, 90, "255 220 165 480"),
        ((192, 1312, 352), -75, 0, "255 215 155 440"),
        ((672, 1568, 424), -80, 90, "250 232 198 440"),
        ((1280, 1792, 480), -75, 0, "248 230 196 460"),
        ((1824, 1504, 576), -80, 270, "248 230 196 480"),
        ((2240, 960, 600), -85, 270, "250 232 198 520"),
        ((2240, 512, 640), -85, 270, "245 230 202 500"),
        ((2240, 240, 664), -90, 0, "255 212 155 460"),
        ((2128, 48, 480), -70, 0, "70 218 232 440"),
        ((2352, 48, 480), -70, 180, "70 218 232 440"),
        ((2240, -352, 640), -80, 90, "250 232 198 460"),
        ((2784, 832, 656), -80, 180, "248 230 198 440"),
    ):
        _add_light_spot(m, lpos, pitch=lp, yaw=ly, color=lcol)

    # 20 Reflection Cubemaps (`env_cubemap`) across ocean water, metal quays, drydock & flooded torpedo bay!
    for cx, cy, cz in (
        (-2560, -1792, 320),
        (-1600, -1792, 288),
        (-960, -1792, 256),
        (-960, -768, 256),
        (-256, -1168, 256),
        (-192, -768, 256),
        (384, -1216, 224),
        (384, -1792, 192),
        (896, -1792, 192),
        (896, -1280, 256),
        (1408, -1792, 192),
        (1408, -1008, 256),
        (1024, -2240, 128),
        (1408, 160, 128),
        (832, 320, 128),
        (-320, 480, 128),
        (-320, 1152, 128),
        (672, 1568, 256),
        (1824, 1760, 416),
        (2240, 120, 384),
    ):
        m.vmf.add_entity(Entity(classname="env_cubemap", properties={"origin": f"{cx} {cy} {cz}"}))

    # 10 Overlapping Soundscapes (`env_soundscape`) + 6 Verified-Loop/Triggered Ambient Emitters (`ambient_generic`)
    # Loop 4 Audio Hygiene: non-looping stock WAVs removed; outdoor ambience driven continuously by env_soundscape,
    # continuous ambient_generic uses ONLY verified cue/smpl-looping WAVs (spawnflags="0"), finale one-shots use "49"!
    for sx, sy, sz, rad, sc in (
        (-2112, -1792, 320, 1024, "Hydro.Outside"),
        (-1024, -1792, 288, 1024, "Hydro.Outside"),
        (-320, -1168, 256, 512, "Well.Inside"),
        (896, -1792, 192, 1280, "Hydro.Outside"),
        (1536, -1408, 224, 1024, "Hydro.Outside"),
        (896, -1280, 256, 448, "Well.Inside"),
        (640, 384, 160, 1408, "Upward.Outside"),
        (1200, 1408, 384, 512, "Well.Inside"),
        (1824, 1504, 448, 768, "Well.DeepInside"),
        (2240, 256, 448, 896, "Hydro.Inside"),
    ):
        m.vmf.add_entity(
            Entity(
                classname="env_soundscape",
                properties={"origin": f"{sx} {sy} {sz}", "radius": str(rad), "soundscape": sc},
            )
        )
    for ax, ay, az, wav, vol, rad, tname, sflags in (
        (384, -2176, 112, "ambient/water/lake_water.wav", "7", "1500", "sfx_ocean_west", "0"),
        (1952, -1536, 128, "ambient/water/lake_water.wav", "6", "1400", "sfx_cove_water", "0"),
        (832, 320, 256, "ambient/machines/engine4.wav", "6", "1400", "sfx_drydock_pumps", "0"),
        (1280, 1760, 480, "ambient/machines/thumper_amb.wav", "5", "1200", "sfx_slipway_winch", "0"),
        (2240, 80, 384, "ambient/alarms/klaxon1.wav", "10", "3200", "sfx_finale_klaxon", "49"),
        (2240, 80, 416, "ambient/explosions/explode_4.wav", "10", "3600", "sfx_finale_boom", "49"),
    ):
        m.vmf.add_entity(
            Entity(
                classname="ambient_generic",
                properties={
                    "targetname": tname,
                    "origin": f"{ax} {ay} {az}",
                    "message": wav,
                    "health": vol,
                    "radius": rad,
                    "spawnflags": sflags,
                },
            )
        )

    # 8 Spectator & Welcome Cameras (`info_observer_point`) — ALL reframed with >= 330 HU clear 9-ray frustum!
    for ox, oy, oz, op, oyaw, is_welcome in (
        # Welcome Camera #1: Open bay between Container Crane Gantry columns framing Pier, Railbed & Grand Ship-Repair Hall!
        (896, -2320, 360, 7, 90, True),
        # Zone 1 BLU Freight Yard & Container Quay
        (-2176, -1600, 480, 20, -25, False),
        # CP 1 Open Seaside Freight Quay & Customs Warehouse
        (-704, -704, 448, 19, -7, False),
        # Zone 2 Harbor Crane Pier & Grand Ship-Repair Hall
        (560, -1984, 448, 18, 28, False),
        # CP 2 Customs Pier & Drydock Gatehouse
        (1280, -1504, 448, 16, 72, False),
        # CP 3 Sunken Concrete Drydock Hull-Bay (unobstructed NW vista toward CP 3!)
        (0, 224, 384, 18, 112, False),
        # Zone 4 Offset Naval Gatehouse & S-Curve Slipway (pulled south for >350 HU clear frustum!)
        (192, 1248, 384, 11, 20, False),
        # Finale Camera #8: Heroic framing of Moving Torpedo Hoist Cradle, Flooded Pit, RED Cart sign & RED Operations Tower!
        (2272, 496, 504, 9, -94, False),
    ):
        props = {"origin": f"{ox} {oy} {oz}", "angles": f"{op} {oyaw} 0"}
        if is_welcome:
            props["defaultwelcome"] = "1"
        m.vmf.add_entity(Entity(classname="info_observer_point", properties=props))

    # ==================================================================
    # 10B. VALVE PRODUCTION LAYERS: 132 STRICT OVERLAYS (>=60% SINGLE-PLANE), 30 ROPES & 28 LIGHT GLOWS
    # ==================================================================
    # 1) Real `info_overlay` Decals (track grime, stains, hazard stripes, team arrows & shipping signs)
    floor_overlays = [
        # Zone 1 BLU Freight Quay track grime, stains & blue safety markings
        ("OVERLAYS/DIRTTRACK01A", (-2176, -1792, 256), 96, 48),
        ("OVERLAYS/STAIN001", (-2048, -1792, 256), 64, 64),
        ("OVERLAYS/STAIN002", (-1216, -1792, 192), 64, 64),
        ("OVERLAYS/PATCH001", (-1056, -1728, 192), 72, 72),
        ("OVERLAYS/STAIN003", (-960, -1472, 192), 64, 64),
        ("OVERLAYS/FLOOR_STAIN002", (-960, -1248, 192), 64, 64),
        ("OVERLAYS/PATCH002", (-944, -992, 192), 72, 72),
        ("OVERLAYS/DIRTTRACK01B", (-704, -752, 192), 96, 48),
        ("OVERLAYS/STAIN004", (-448, -736, 192), 64, 64),
        ("SIGNS/HAZARD_BLUE001", (-2752, -1792, 256), 96, 24),
        ("SIGNS/HAZARD_BLUE001", (-2960, -1472, 256), 80, 24),
        ("SIGNS/HAZARD_YELLOW001_STRIP", (-2304, -2256, 192), 128, 16),
        ("SIGNS/HAZARD_YELLOW001_STRIP", (-1792, -2256, 192), 128, 16),
        ("SIGNS/HAZARD_YELLOW001_STRIP", (-1280, -2256, 192), 128, 16),
        ("SIGNS/HAZARD_YELLOW001_STRIP", (-800, -2256, 192), 128, 16),
        ("SIGNS/HAZARD_YELLOW001_DECAL", (-192, -720, 192), 96, 96),
        ("OVERLAYS/FLOOR_STAIN003", (-384, -1168, 192), 64, 64),
        ("OVERLAYS/STAIN005", (-64, -1168, 192), 64, 64),
        ("OVERLAYS/PATCH003", (-1312, -1232, 192), 56, 56),
        ("OVERLAYS/STAIN006", (-448, -1920, 192), 64, 64),
        ("OVERLAYS/STAIN007", (0, -1920, 192), 64, 64),
        # Lower Waterside Maintenance Route (Z=80) floor markings & grime
        ("OVERLAYS/FLOOR_STAIN001", (-640, -2288, 80), 64, 64),
        ("OVERLAYS/STAIN008", (-352, -2288, 80), 64, 64),
        ("OVERLAYS/FLOOR_STAIN002", (-64, -2288, 80), 64, 64),
        ("SIGNS/HAZARD_YELLOW001_STRIP", (-480, -2432, 80), 128, 16),
        ("SIGNS/HAZARD_YELLOW001_STRIP", (-64, -2432, 80), 128, 16),
        # Zone 2 Harbor Crane Pier & Grand Ship-Repair Hall markings, grime & water-edge caution stripes
        ("OVERLAYS/DIRTTRACK01A", (128, -768, 192), 96, 48),
        ("OVERLAYS/STAIN008", (384, -896, 192), 64, 64),
        ("OVERLAYS/PATCH004", (416, -1520, 128), 64, 64),
        ("OVERLAYS/FLOOR_STAIN001", (480, -1728, 128), 72, 72),
        ("OVERLAYS/DIRTTRACK01B", (704, -1872, 128), 96, 48),
        ("OVERLAYS/STAIN009", (896, -1872, 128), 72, 72),
        ("OVERLAYS/PATCH005", (1120, -1856, 128), 72, 72),
        ("OVERLAYS/FLOOR_STAIN002", (1344, -1664, 128), 64, 64),
        ("OVERLAYS/STAIN010", (1408, -1512, 128), 64, 64),
        ("SIGNS/HAZARD_YELLOW001_DECAL", (1408, -1008, 192), 96, 96),
        ("SIGNS/HAZARD_YELLOW001_STRIP", (448, -2016, 128), 128, 16),
        ("SIGNS/HAZARD_YELLOW001_STRIP", (768, -2016, 128), 128, 16),
        ("SIGNS/HAZARD_YELLOW001_STRIP", (1088, -2016, 128), 128, 16),
        ("SIGNS/HAZARD_YELLOW001_STRIP", (1408, -2016, 128), 128, 16),
        ("SIGNS/HAZARD_YELLOW001_STRIP", (1728, -2016, 128), 128, 16),
        ("OVERLAYS/STAIN011", (896, -1184, 192), 64, 64),
        ("OVERLAYS/PATCH006", (896, -1112, 336), 64, 48),
        ("OVERLAYS/STAIN012", (1824, -1600, 128), 64, 64),
        ("OVERLAYS/FLOOR_STAIN003", (624, -800, 192), 56, 56),
        # Zone 3 Sunken Drydock Diagonal Quay & Sub-Drydock Bilge Tunnel grime, grates & stripes
        ("OVERLAYS/STAIN001", (1360, -64, 64), 72, 72),
        ("OVERLAYS/PATCH007", (1328, 64, 64), 72, 72),
        ("OVERLAYS/DIRTTRACK01A", (1120, 192, 64), 96, 48),
        ("OVERLAYS/STAIN002", (912, 320, 64), 72, 72),
        ("OVERLAYS/FLOOR_STAIN001", (624, 416, 64), 72, 72),
        ("OVERLAYS/DIRTTRACK01B", (336, 512, 64), 96, 48),
        ("OVERLAYS/STAIN003", (64, 480, 64), 72, 72),
        ("OVERLAYS/PATCH008", (-240, 624, 64), 72, 72),
        ("OVERLAYS/STAIN004", (-352, 896, 64), 72, 72),
        ("SIGNS/HAZARD_YELLOW001_DECAL", (-288, 1216, 64), 96, 96),
        ("SIGNS/HAZARD_YELLOW001_STRIP", (1072, -52, 64), 128, 16),
        ("SIGNS/HAZARD_YELLOW001_STRIP", (272, 204, 64), 128, 16),
        ("SIGNS/HAZARD_YELLOW001_STRIP", (-544, 1424, 64), 96, 16),
        ("OVERLAYS/STAIN005", (384, -64, 128), 64, 64),
        ("OVERLAYS/FLOOR_STAIN002", (384, 736, 224), 64, 64),
        ("OVERLAYS/STAIN006", (928, 736, 224), 64, 64),
        ("OVERLAYS/STAIN007", (936, 712, 64), 64, 64),
        # Sub-Drydock Bilge Tunnel & West Pump Chamber (Z=-80) floor stains & industrial markings
        ("OVERLAYS/FLOOR_STAIN001", (704, -96, -80), 72, 72),
        ("OVERLAYS/STAIN008", (448, -96, -80), 72, 72),
        ("OVERLAYS/FLOOR_STAIN002", (128, -96, -80), 72, 72),
        ("OVERLAYS/STAIN009", (-192, -96, -80), 72, 72),
        ("OVERLAYS/FLOOR_STAIN003", (-496, 128, -80), 72, 72),
        ("OVERLAYS/STAIN010", (-496, 448, -80), 72, 72),
        ("OVERLAYS/PATCH009", (-496, 768, -80), 72, 72),
        ("OVERLAYS/STAIN011", (-496, 1024, -80), 64, 64),
        ("OVERLAYS/FLOOR_STAIN001", (-896, 384, -80), 72, 72),
        ("OVERLAYS/STAIN012", (-896, 672, -80), 72, 72),
        # Zone 4 RED Naval Slipway, Hangar & Flooded Torpedo Bay overlays
        ("OVERLAYS/DIRTTRACK01A", (672, 1472, 192), 96, 48),
        ("OVERLAYS/STAIN012", (768, 1728, 192), 72, 72),
        ("OVERLAYS/FLOOR_STAIN001", (192, 1712, 192), 72, 72),
        ("OVERLAYS/STAIN001", (1824, 1728, 352), 72, 72),
        ("OVERLAYS/PATCH001", (1856, 1472, 352), 72, 72),
        ("OVERLAYS/DIRTTRACK01B", (2080, 1280, 352), 96, 48),
        ("OVERLAYS/STAIN002", (2240, 1120, 352), 72, 72),
        ("OVERLAYS/FLOOR_STAIN002", (2240, 800, 352), 72, 72),
        ("OVERLAYS/STAIN003", (2240, 512, 352), 72, 72),
        ("OVERLAYS/FLOOR_STAIN003", (2640, 1680, 352), 72, 72),
        ("SIGNS/HAZARD_RED001", (2240, 320, 352), 96, 32),
        ("SIGNS/HAZARD_RED001", (2064, 144, 352), 16, 80),
        ("SIGNS/HAZARD_RED001", (2432, 64, 352), 24, 128),
        ("SIGNS/HAZARD_RED001", (2240, -208, 352), 112, 24),
        ("SIGNS/HAZARD_RED001", (2976, 80, 352), 80, 24),
        ("SIGNS/HAZARD_RED001", (2976, -368, 352), 80, 24),
        ("OVERLAYS/STAIN004", (2240, -352, 512), 64, 64),
        ("OVERLAYS/PATCH002", (2784, 832, 512), 64, 64),
    ]
    for omat, oorg, ohu, ohv in floor_overlays:
        m.add_overlay(omat, oorg, basis_u=(1.0, 0.0, 0.0), basis_v=(0.0, 1.0, 0.0), basis_normal=(0.0, 0.0, 1.0), half_u=ohu, half_v=ohv, strict=True)

    # Wall directional arrows, shipping posters & team territory markings (ALL 100% single-plane >= 60% covered with strict=True!)
    wall_overlays = [
        # (material, origin, normal, basis_u, half_u, half_v)
        ("SIGNS/ARROW_RT_BLUE", (-2782, -1632, 352), (1, 0, 0), (0, 1, 0), 32, 32),
        ("SIGNS/ARROW_UP_BLUE", (-2832, -1502, 352), (0, 1, 0), (1, 0, 0), 32, 32),
        ("SIGNS/SIGN001", (-2782, -1936, 360), (1, 0, 0), (0, 1, 0), 48, 32),
        ("SIGNS/SIGN002", (-2256, -1538, 320), (0, -1, 0), (1, 0, 0), 48, 32),
        ("SIGNS/ARROW_RT_BLUE", (-1666, -1600, 320), (-1, 0, 0), (0, 1, 0), 32, 32),
        ("SIGNS/SIGN003", (-1214, -1376, 288), (1, 0, 0), (0, 1, 0), 48, 32),
        ("SIGNS/SIGN004", (-1214, -1056, 288), (1, 0, 0), (0, 1, 0), 48, 32),
        ("SIGNS/ARROW_LT_BLUE", (-642, -1264, 288), (-1, 0, 0), (0, 1, 0), 32, 32),
        ("SIGNS/SIGN005", (-448, -1022, 288), (0, 1, 0), (1, 0, 0), 48, 32),
        ("SIGNS/SIGN006", (0, -1022, 288), (0, 1, 0), (1, 0, 0), 48, 32),
        ("SIGNS/ARROW_RT_BLUE", (-642, -1664, 288), (-1, 0, 0), (0, 1, 0), 32, 32),
        ("SIGNS/SIGN007", (-222, -1920, 448), (1, 0, 0), (0, 1, 0), 48, 32),
        ("SIGNS/SIGN008", (-222, -1464, 480), (1, 0, 0), (0, 1, 0), 48, 32),
        ("SIGNS/SIGN009", (558, -1408, 304), (-1, 0, 0), (0, 1, 0), 48, 32),
        ("SIGNS/ARROW_RT_BLUE", (542, -912, 288), (-1, 0, 0), (0, 1, 0), 32, 32),
        # Fixed SIGN011 & SIGN012 cleanly on solid Grand Ship-Repair Hall facade bays (100% single-plane coverage!)
        ("SIGNS/SIGN011", (712, -1538, 416), (0, -1, 0), (1, 0, 0), 48, 32),
        ("SIGNS/SIGN012", (1076, -1538, 416), (0, -1, 0), (1, 0, 0), 48, 32),
        ("SIGNS/SIGN013", (1154, -1440, 260), (1, 0, 0), (0, 1, 0), 48, 32),
        ("SIGNS/ARROW_UP_BLUE", (1200, -962, 320), (0, -1, 0), (1, 0, 0), 32, 32),
        ("SIGNS/ARROW_UP_BLUE", (1648, -962, 320), (0, -1, 0), (1, 0, 0), 32, 32),
        # Fixed SIGN014 cleanly on solid CP 2 Gatehouse north east pier (X=1648, 100% single-plane coverage!)
        ("SIGNS/SIGN014", (1648, -766, 320), (0, 1, 0), (1, 0, 0), 48, 32),
        ("SIGNS/SIGN015", (528, 194, 152), (0, 1, 0), (1, 0, 0), 36, 28),
        ("SIGNS/SIGN016", (720, 194, 152), (0, 1, 0), (1, 0, 0), 36, 28),
        ("SIGNS/ARROW_LT_BLUE", (784, 590, 152), (0, -1, 0), (1, 0, 0), 32, 28),
        ("SIGNS/ARROW_RT_RED", (1088, 590, 152), (0, -1, 0), (1, 0, 0), 32, 28),
        ("SIGNS/SIGN017", (896, 638, 304), (0, -1, 0), (1, 0, 0), 48, 32),
        ("SIGNS/SIGN018", (1376, 542, 240), (0, -1, 0), (1, 0, 0), 48, 32),
        ("SIGNS/ARROW_RT_BLUE", (704, 30, 0), (0, -1, 0), (1, 0, 0), 32, 28),
        ("SIGNS/ARROW_LT_BLUE", (0, 30, 0), (0, -1, 0), (1, 0, 0), 32, 28),
        ("SIGNS/ARROW_UP_BLUE", (-622, 160, 0), (1, 0, 0), (0, 1, 0), 32, 28),
        ("SIGNS/ARROW_UP_BLUE", (-622, 928, 0), (1, 0, 0), (0, 1, 0), 32, 28),
        ("SIGNS/SIGN019", (-272, -126, 288), (0, 1, 0), (1, 0, 0), 48, 32),
        ("SIGNS/ARROW_RT_RED", (-66, 1552, 288), (-1, 0, 0), (0, 1, 0), 32, 32),
        ("SIGNS/SIGN020", (192, 1470, 288), (0, -1, 0), (1, 0, 0), 48, 32),
        ("SIGNS/ARROW_RT_RED", (958, 1440, 288), (-1, 0, 0), (0, 1, 0), 32, 32),
        ("SIGNS/SIGN021", (958, 1728, 536), (-1, 0, 0), (0, 1, 0), 48, 32),
        ("SIGNS/ARROW_RT_RED", (2398, 1536, 448), (-1, 0, 0), (0, 1, 0), 32, 32),
        ("SIGNS/SIGN022", (2640, 1438, 640), (0, -1, 0), (1, 0, 0), 56, 36),
        ("SIGNS/SIGN023", (2016, 910, 480), (0, -1, 0), (1, 0, 0), 48, 32),
        ("SIGNS/SIGN024", (2464, 910, 480), (0, -1, 0), (1, 0, 0), 48, 32),
        ("SIGNS/ARROW_LT_RED", (2942, 576, 448), (-1, 0, 0), (0, 1, 0), 32, 32),
        ("SIGNS/SIGN028", (2240, -446, 576), (0, 1, 0), (1, 0, 0), 64, 32),
        ("SIGNS/HAZARD_RED001", (2240, -350, 692), (0, 1, 0), (1, 0, 0), 96, 16),
        ("SIGNS/ARROW_RT_RED", (3102, -48, 448), (-1, 0, 0), (0, 1, 0), 32, 32),
    ]
    for omat, oorg, onorm, obasu, ohu, ohv in wall_overlays:
        m.add_overlay(omat, oorg, basis_u=obasu, basis_v=(0.0, 0.0, 1.0), basis_normal=onorm, half_u=ohu, half_v=ohv, strict=True)

    # 2) 30 Overhead Dockside Ropes, Utility Cables & Shipyard Guy-Wires (`add_rope`)
    for r0, r1, rslack in (
        ((-2784, -1984, 496), (-2368, -1536, 400), 72),
        ((-2784, -1600, 496), (-2368, -1376, 400), 64),
        ((-1856, -1536, 400), (-1600, -1600, 560), 68),
        ((-1600, -1984, 560), (-1280, -2016, 384), 84),
        ((-1600, -1600, 560), (-1216, -1504, 400), 72),
        ((-1216, -1232, 400), (-640, -1312, 368), 80),
        ((-1216, -960, 400), (-352, -544, 520), 88),
        ((-640, -1024, 368), (-352, -544, 520), 72),
        ((-32, -544, 520), (128, -1024, 368), 72),
        ((128, -1024, 368), (560, -1024, 544), 68),
        ((-224, -1568, 560), (208, -1568, 496), 64),
        ((560, -1536, 544), (720, -1612, 608), 52),
        ((720, -2108, 608), (1072, -2108, 608), 44),
        ((1072, -1612, 608), (1152, -1536, 384), 56),
        ((1072, -1536, 608), (1216, -960, 608), 88),
        ((1152, -1024, 384), (1152, -960, 608), 40),
        ((1632, -1408, 480), (1696, -960, 608), 72),
        ((1152, -768, 608), (1152, -128, 768), 96),
        ((1664, -768, 608), (1664, -128, 768), 96),
        ((1184, 592, 384), (632, 624, 480), 76),
        ((768, 192, 272), (1184, 592, 384), 76),
        ((472, 168, 480), (192, 640, 320), 64),
        ((472, 400, 480), (-528, 512, 320), 80),
        ((-528, 704, 320), (-640, 1088, 640), 72),
        ((512, 1472, 560), (832, 1632, 608), 64),
        ((960, 1632, 608), (1600, 1600, 576), 80),
        ((1920, 1008, 768), (1968, 240, 768), 92),
        ((2624, 1008, 768), (2512, 240, 768), 92),
        ((1968, 240, 768), (2048, -448, 768), 84),
        ((2512, 240, 768), (2592, -576, 768), 84),
    ):
        m.add_rope(r0, r1, slack=rslack)

    # 3) 28 Soft Additive Lamp Halos (`add_light_glow`) paired with maritime fixtures across all 4 zones!
    for gpos, gcol, gscale in (
        ((-2776, -1648, 464), "205 230 255", 0.35),
        ((-2776, -1936, 464), "205 230 255", 0.35),
        ((-2176, -1968, 496), "255 225 168", 0.32),
        ((-1600, -1792, 504), "255 225 168", 0.38),
        ((-1216, -1968, 432), "255 225 168", 0.32),
        ((-352, -568, 416), "240 232 205", 0.35),
        ((-32, -568, 416), "240 232 205", 0.35),
        ((576, -1940, 368), "255 220 160", 0.32),
        ((896, -1840, 520), "255 220 160", 0.40),
        ((1280, -1940, 368), "255 220 160", 0.32),
        ((1248, -968, 444), "255 218 155", 0.35),
        ((1568, -968, 444), "255 218 155", 0.35),
        ((1408, -864, 552), "255 220 160", 0.38),
        ((624, 196, 216), "255 218 155", 0.35),
        ((936, 588, 204), "255 218 155", 0.35),
        ((528, 400, 456), "255 218 155", 0.35),
        ((-512, 384, 292), "255 220 165", 0.32),
        ((-512, 640, 292), "255 220 165", 0.32),
        ((824, 1648, 444), "205 230 255", 0.35),
        ((968, 1648, 444), "205 230 255", 0.35),
        ((896, 1792, 444), "205 230 255", 0.38),
        ((2112, 1184, 696), "205 230 255", 0.38),
        ((2496, 1184, 696), "205 230 255", 0.38),
        ((2032, 208, 684), "215 232 255", 0.40),
        ((2448, 208, 684), "215 232 255", 0.40),
        ((2240, 48, 272), "70 220 230", 0.48),
        ((2240, -64, 272), "70 220 230", 0.42),
        ((2240, 176, 288), "255 198 135", 0.40),
    ):
        m.add_light_glow(gpos, color=gcol, scale=gscale)

    # 7 Anti-Exploit `func_nobuild` Volumes (Spawn exits, torpedo bay lip, narrow caisson stair)
    for nb0, nb1, lbl in (
        ((-2784, -1920, 256), (-2688, -1664, 448), "nobuild_blu_exit1"),
        ((-3056, -1504, 256), (-2864, -1280, 432), "nobuild_blu_exit2"),
        ((-512, -128, 192), (-256, 64, 384), "nobuild_mid_spawn"),
        ((128, -512, 192), (320, -224, 352), "nobuild_caisson_entry"),
        ((2048, -192, 352), (2432, 256, 480), "nobuild_torpedo_pit_lip"),
        ((2816, -32, 352), (3104, 224, 544), "nobuild_red_exit1"),
        ((2592, -448, 352), (3104, -256, 576), "nobuild_red_exit2"),
    ):
        _add_nobuild(m, nb0, nb1, lbl)

    # Synchronized Immediate Kinetic Nautical Torpedo Drydock Climax (0.0-0.65s travel, 100% done before RoundWin @ 1.8s!)
    m.vmf.add_entity(
        Entity(
            classname="env_shake",
            properties={
                "targetname": "fx_finale_shake",
                "origin": "2240 80 384",
                "amplitude": "14",
                "radius": "2800",
                "duration": "3.0",
                "frequency": "40",
                "spawnflags": "1",
            },
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="env_explosion",
            properties={
                "targetname": "fx_finale_explosion",
                "origin": "2240 112 368",
                "iMagnitude": "200",
                "iRadiusOverride": "128",
                "spawnflags": "1",
            },
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="light",
            properties={
                "targetname": "fx_finale_flash_light",
                "origin": "2240 80 416",
                "_light": "255 110 55 900",
                "spawnflags": "1",
            },
        )
    )
    climax_relay = Entity(
        classname="logic_relay",
        properties={"targetname": "pl_finale_climax_relay", "origin": "2240 80 448", "StartDisabled": "0"},
    )
    climax_relay.add_connection("OnTrigger", "sfx_finale_klaxon", "PlaySound", delay=0.0)
    climax_relay.add_connection("OnTrigger", "fx_finale_shake", "StartShake", delay=0.0)
    climax_relay.add_connection("OnTrigger", "fx_finale_flash_light", "TurnOn", delay=0.0)
    climax_relay.add_connection("OnTrigger", "torpedo_hoist_cradle", "Open", delay=0.0)
    climax_relay.add_connection("OnTrigger", "torpedo_sluice_gate_w", "Open", delay=0.0)
    climax_relay.add_connection("OnTrigger", "torpedo_sluice_gate_e", "Open", delay=0.0)
    climax_relay.add_connection("OnTrigger", "torpedo_water_surge", "Open", delay=0.05)
    climax_relay.add_connection("OnTrigger", "fx_finale_steam_1", "TurnOn", delay=0.05)
    climax_relay.add_connection("OnTrigger", "fx_finale_steam_2", "TurnOn", delay=0.05)
    climax_relay.add_connection("OnTrigger", "sfx_finale_boom", "PlaySound", delay=0.08)
    climax_relay.add_connection("OnTrigger", "fx_finale_explosion", "Explode", delay=0.08)
    m.vmf.add_entity(climax_relay)

    # Explicit Stage 1 Respawn Wave Times on Round Start (`logic_auto` -> `tf_gamerules`)!
    stage1_auto = Entity(
        classname="logic_auto",
        properties={"origin": "-2368 -1792 464", "spawnflags": "1"},
    )
    stage1_auto.add_connection("OnMapSpawn", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "3", delay=0.1)
    stage1_auto.add_connection("OnMapSpawn", "tf_gamerules", "SetRedTeamRespawnWaveTime", "7", delay=0.1)
    m.vmf.add_entity(stage1_auto)

    # ==================================================================
    # 11. PLAYER-CLIP ALL NON-PLAYABLE HIGH SURFACES UP TO SKYBOX CEILING (Z=1344)
    # ==================================================================
    for clip_mins, clip_maxs, clip_lbl in (
        ((-3328, -3072, 832), (-3200, 2240, 1344), "clip_rim_west"),
        ((-3200, 2048, 896), (3680, 2240, 1344), "clip_rim_north"),
        ((3552, -3072, 960), (3680, 2048, 1344), "clip_rim_east"),
        ((-3200, -3072, 128), (-960, -2544, 1344), "clip_offshore_ocean_w"),
        ((-960, -3072, 128), (224, -2512, 1344), "clip_offshore_ocean_m"),
        ((224, -3072, 128), (3552, -2432, 1344), "clip_offshore_ocean_e"),
        ((-3200, -2112, 304), (-2752, -2064, 1344), "clip_z1_seawall_high_w"),
        ((-2432, -2112, 304), (-1856, -2064, 1344), "clip_z1_seawall_high_e"),
        ((-640, -2112, 240), (-224, -2064, 1344), "clip_z1_seawall_low_w"),
        ((-96, -2112, 240), (128, -2064, 1344), "clip_z1_seawall_low_e"),
        ((-3200, -1248, 832), (-2496, 2048, 1344), "clip_bluff_nw_west"),
        ((-2496, -1344, 832), (-1408, 2048, 1344), "clip_bluff_nw_east"),
        ((-1408, 896, 896), (-640, 2048, 1344), "clip_bluff_nw_north_cap"),
        ((-1408, -512, 832), (-640, 128, 1344), "clip_bluff_west_mid_spur"),
        ((2048, -2432, 896), (3552, -576, 1344), "clip_headland_se_radar"),
        ((1856, -1024, 832), (2048, -256, 1344), "clip_cliff_east_buttress"),
        ((1664, -256, 896), (1920, 1008, 1344), "clip_spine_drydock_finale"),
        ((-3184, -2096, 512), (-2768, -1488, 1344), "clip_blu_depot_roof"),
        ((-656, -2064, 560), (-208, -1344, 1344), "clip_blu_customs_spawn_roof"),
        ((-96, -2064, 384), (128, -1792, 1344), "clip_z1_boathouse_roof"),
        ((2784, -256, 608), (3552, 320, 1344), "clip_red_bunker_roof_n"),
        ((3104, -576, 608), (3552, -256, 1344), "clip_red_bunker_roof_se"),
        ((2592, -576, 672), (3104, -256, 1344), "clip_red_bunker_roof_s"),
        ((-1424, -1520, 400), (-1200, -944, 1344), "clip_z1_harbor_office_roof"),
        ((-1680, -2064, 592), (-1520, -1536, 1344), "clip_z1_quay_gantry"),
        ((-384, -640, 528), (0, -512, 1344), "clip_cp1_cantilever"),
        ((544, -960, 384), (704, -640, 1344), "clip_z2_watchhouse_roof"),
        ((560, -1536, 544), (640, -1024, 1344), "clip_z2_customs_tower"),
        ((624, -1552, 544), (1168, -1008, 1344), "clip_z2_ship_repair_hall_roof"),
        ((192, -1552, 496), (576, -1424, 1344), "clip_z2_west_pier_arch"),
        ((704, -2240, 608), (1088, -1472, 1344), "clip_z2_crane_boom"),
        ((1152, -960, 608), (1728, -768, 1344), "clip_cp2_gatehouse"),
        ((-640, -512, 768), (1152, -128, 1344), "clip_z3_south_caisson"),
        ((64, 832, 768), (1664, 1152, 1344), "clip_z3_north_retaining_quay"),
        ((640, 640, 384), (1216, 832, 1344), "clip_z3_cat_gallery_roof"),
        ((1216, 544, 384), (1568, 640, 1344), "clip_z3_ne_pump_buttress"),
        ((464, 0, 240), (784, 208, 1344), "clip_z3_south_hull_warehouse"),
        ((424, 144, 464), (632, 656, 1344), "clip_z3_diag_gantry"),
        ((-64, 1472, 560), (448, 2048, 1344), "clip_z4_lower_north_bulkhead"),
        ((960, 1152, 576), (1632, 1568, 1344), "clip_z4_insp_roof"),
        ((944, 1568, 608), (1104, 2048, 1344), "clip_z4_naval_gatehouse"),
        ((1920, 912, 800), (2944, 2048, 1344), "clip_z4_hangar_north_roof"),
        ((2944, 320, 832), (3008, 2048, 1344), "clip_z4_hangar_east_wall"),
        ((3008, 304, 672), (3552, 336, 1344), "clip_z4_east_courtyard_south"),
        ((3008, 960, 672), (3360, 1024, 1344), "clip_z4_east_courtyard_baffle"),
        ((3200, 1408, 608), (3552, 1472, 1344), "clip_z4_east_courtyard_baffle_n"),
        ((1968, 192, 736), (2512, 288, 1344), "clip_torpedo_gantry"),
        ((2032, -592, 840), (2448, -336, 1344), "clip_red_ops_tower"),
        ((2496, -928, 1024), (2944, -576, 1344), "clip_red_radar_tower"),
    ):
        m.add_box(clip_mins, clip_maxs, material="TOOLS/TOOLSPLAYERCLIP", label=clip_lbl)

    # ==================================================================
    # 11B. RICH FUNC_DETAIL SHIPYARD STEELWORK, RIBS, BUTTRESSES & TRUSS PASS
    # (STRICTLY OUTSIDE ALL RESERVED CART & WALKWAY VOLUMES!)
    # ==================================================================
    for rx in range(-2240, -1408, 128):
        _add_detail_box(details, (rx - 6, -1536, 384), (rx + 6, -1344, 398), "METAL/IBEAM001", label=f"z1_shed_rib_{rx}")
        _add_detail_box(details, (rx - 8, -2064, 240), (rx + 8, -2056, 260), "METAL/METALTRIM01", label=f"z1_qu_bol_{rx}")
    for rx in range(-608, 128, 96):
        _add_detail_box(details, (rx - 6, -1312, 336), (rx + 6, -1024, 352), "METAL/IBEAM001", label=f"z1_cw_rib_{rx}")
        # Keep eave brackets Z=352..364 (non-coplanar with Z=368 roof deck -> 0 VRAD degenerate faces!)
        _add_detail_box(details, (rx - 4, -1024, 352), (rx + 4, -996, 364), "METAL/IBEAM002", label=f"z1_cw_eave_{rx}")
    _add_steel_truss_span(details, -2800, -1984, -2776, -1600, 448, 496, axis="y", bays=5, label="z1_depot_fascia_truss")

    for ky in range(-2208, -1504, 96):
        _add_detail_box(details, (704, ky - 6, 596), (1088, ky + 6, 608), "METAL/IBEAM002", label=f"z2_crane_rib_{ky}")
    _add_detail_box(details, (992, -1680, 528), (1088, -1584, 608), "METAL/WALL014B_HARBOR", label="z2_crane_cab")
    _add_detail_box(details, (696, -2240, 608), (1096, -2228, 744), "METAL/ISLAND_GANTRY_METAL001", label="z2_crane_jib_end")
    for px in range(256, 1696, 96):
        _add_detail_box(details, (px - 6, -2056, 64), (px + 6, -2048, 128), "WOOD/WOOD_WALL004", label=f"z2_fender_s_{px}")
    for py in range(-1984, -1472, 96):
        _add_detail_box(details, (1728, py - 6, 64), (1736, py + 6, 128), "WOOD/WOOD_WALL004", label=f"z2_fender_e_{py}")
    for rx in range(672, 1152, 80):
        _add_detail_box(details, (rx - 6, -1520, 528), (rx + 6, -1040, 544), "METAL/IBEAM001", label=f"z2_hall_rafter_{rx}")
    _add_steel_truss_span(details, 640, -1544, 1152, -1528, 528, 560, axis="x", bays=6, label="z2_hall_south_eave_truss")

    # Zone 3 Drydock ribs — strictly clear of the sweeping diagonal coastal quay & both shipyard warehouses!
    for dx in range(-256, 512, 128):
        _add_detail_box(details, (dx - 8, 0, 64), (dx + 8, 16, 128), "CONCRETE/CONCRETEWALL011", label=f"z3_altar_rib_{dx}")
    for sx in range(224, 688, 96):
        _add_detail_box(details, (sx - 6, 644, 192), (sx + 6, 832, 208), "METAL/IBEAM001", label=f"z3_cat_joist_{sx}")
    for sx in range(224, 1216, 96):
        _add_detail_box(details, (sx - 4, 824, 224), (sx + 4, 831, 512), "METAL/IBEAM002", label=f"z3_north_pilaster_{sx}")
    for sy in range(-128, 0, 64):
        _add_detail_box(details, (1152, sy - 6, 64), (1168, sy + 6, 480), "METAL/IBEAM001", label=f"z3_caisson_rib_{sy}")
    _add_steel_truss_span(details, 256, 656, 672, 668, 160, 190, axis="x", bays=4, label="z3_catwalk_under_truss")
    _add_steel_truss_span(details, 1216, -768, 1232, -256, 208, 256, axis="y", bays=5, label="z3_entry_rail_w")
    _add_steel_truss_span(details, 1584, -768, 1600, -256, 208, 256, axis="y", bays=5, label="z3_entry_rail_e")

    # Zone 4 Slipway pilasters & RED Hangar Steel Columns (west hangar cols ONLY south of Y=1008!)
    for slx in range(1120, 1696, 128):
        _add_detail_box(details, (slx - 8, 1888, 192), (slx + 8, 1904, 368), "CONCRETE/CONCRETEWALL002E_RED", label=f"z4_slip_pil_n_{slx}")
    for hy in range(-192, 992, 128):
        _add_detail_box(details, (1920, hy - 8, 352), (1936, hy + 8, 768), "METAL/WALL016E", label=f"z4_hangar_col_w_{hy}")
    for hy in range(640, 1504, 128):
        _add_detail_box(details, (2928, hy - 8, 352), (2944, hy + 8, 768), "METAL/WALL016E", label=f"z4_hangar_col_e_{hy}")
    for hx in range(2048, 2944, 128):
        _add_detail_box(details, (hx - 6, 912, 744), (hx + 6, 1392, 768), "METAL/WALL011F", label=f"z4_hangar_purlin_{hx}")
    _add_steel_truss_span(details, 2496, -584, 2944, -568, 992, 1040, axis="x", bays=5, mat="METAL/WALL016E", label="radar_bunker_collar_n")
    _add_steel_truss_span(details, 2496, -936, 2944, -920, 992, 1040, axis="x", bays=5, mat="METAL/WALL016E", label="radar_bunker_collar_s")

    add_func_detail(m, details)

    # ==================================================================
    # 12. 4-POINT VALVE-SCALE PAYLOAD SYSTEM (~13,660 HU, ~49% Axis-Aligned, R>=320 Curves & Eased Ramps!)
    # Guarantees 0.00 HU articulated Lil' Chew Chew bend overlap AND full flatbed floor clearance across every ramp!
    # ==================================================================
    def _arc_pts(
        cx: float,
        cy: float,
        z: float,
        r: float,
        deg_start: float,
        deg_end: float,
        steps: int = 8,
    ) -> list[tuple[float, float, float]]:
        return [
            (
                round(cx + r * math.cos(math.radians(deg_start + (deg_end - deg_start) * (i / steps))), 1),
                round(cy + r * math.sin(math.radians(deg_start + (deg_end - deg_start) * (i / steps))), 1),
                float(z),
            )
            for i in range(steps + 1)
        ]

    path_points: list[tuple[float, float, float]] = []
    checkpoints: list[tuple[int, str]] = []

    def _append_path(seg: list[tuple[float, float, float]]) -> None:
        for p in seg:
            if not path_points or math.dist(path_points[-1], p) > 1.0:
                path_points.append(p)

    # ZONE 1: BLU Freight Depot -> Eased Freight Grade Ramp -> R=340 Quay Sweep -> CP 1 "Freight Quay"
    _append_path([
        (-2368.0, -1792.0, 256.0),
        (-1856.0, -1792.0, 256.0),
        (-1472.0, -1792.0, 200.0),
        (-1344.0, -1792.0, 192.0),
    ])
    _append_path(_arc_pts(-1300.0, -1452.0, 192.0, 340.0, -90.0, 0.0, steps=8))
    _append_path(_arc_pts(-620.0, -1060.0, 192.0, 340.0, 180.0, 90.0, steps=8))
    _append_path([(-192.0, -720.0, 192.0)])
    checkpoints.append((len(path_points) - 1, "Freight Quay"))

    # ZONE 2: R=340 Customs Bend -> Eased 3-Seg West Pier Descent -> R=340 Crane Pier Sweep -> Eased 3-Seg East Climb -> CP 2
    _append_path(_arc_pts(44.0, -1060.0, 192.0, 340.0, 90.0, 0.0, steps=8))
    _append_path([
        (384.0, -1088.0, 192.0),
        (384.0, -1248.0, 152.0),
        (384.0, -1344.0, 136.0),
        (384.0, -1440.0, 128.0),
    ])
    _append_path(_arc_pts(724.0, -1552.0, 128.0, 340.0, 180.0, 270.0, steps=8))
    _append_path(_arc_pts(1068.0, -1552.0, 128.0, 340.0, 270.0, 360.0, steps=8))
    _append_path([
        (1408.0, -1440.0, 128.0),
        (1408.0, -1344.0, 136.0),
        (1408.0, -1248.0, 152.0),
        (1408.0, -1056.0, 192.0),
        (1408.0, -1008.0, 192.0),
    ])
    checkpoints.append((len(path_points) - 1, "Customs Pier"))

    # ZONE 3: Eased 3-Seg Drydock Entry Ramp -> Sweeping R=344/340 Diagonal Coastal Quay -> R=324 CP 3 "Sunken Drydock" Bend
    _append_path([
        (1408.0, -768.0, 192.0),
        (1408.0, -352.0, 88.0),
        (1408.0, -256.0, 72.0),
        (1408.0, -160.0, 64.0),
    ])
    ax3, ay3, ra3 = 1064.0, -64.0, 344.0
    bx3, by3, rb3 = -44.0, 784.0, 340.0
    d3 = math.hypot(bx3 - ax3, by3 - ay3)
    alpha3 = math.atan2(by3 - ay3, bx3 - ax3)
    gamma3 = math.acos((ra3 + rb3) / d3)
    ang_a3 = math.degrees(alpha3 - gamma3)
    ang_b3 = ((math.degrees(alpha3 - gamma3 + math.pi) + 180.0) % 360.0) - 180.0
    _append_path(_arc_pts(ax3, ay3, 64.0, ra3, 0.0, ang_a3, steps=8))
    _append_path(_arc_pts(bx3, by3, 64.0, rb3, ang_b3, -180.0, steps=8))
    arc_cp3 = _arc_pts(-60.0, 992.0, 64.0, 324.0, 180.0, 90.0, steps=12)
    _append_path(arc_cp3[:7])
    checkpoints.append((len(path_points) - 1, "Sunken Drydock"))
    _append_path(arc_cp3[7:])

    # ZONE 4: Eased 4-Seg Lower Slipway -> R=338 Gatehouse Plaza S-Curve -> Eased 4-Seg Upper Slipway -> Hangar Sweep -> CP 4
    _append_path([
        (-60.0, 1316.0, 64.0),
        (36.0, 1316.0, 72.0),
        (132.0, 1316.0, 88.0),
        (228.0, 1316.0, 112.0),
        (464.0, 1316.0, 192.0),
    ])
    rz4 = 338.0
    s1x, s1y = 464.0, 1316.0 + rz4
    s2x, s2y = 1088.0, 1728.0 - rz4
    dz4 = math.hypot(s2x - s1x, s2y - s1y)
    az4 = math.atan2(s2y - s1y, s2x - s1x)
    gz4 = math.acos((2.0 * rz4) / dz4)
    a1_end = math.degrees(az4 - gz4)
    a2_start = math.degrees(az4 - gz4 + math.pi)
    _append_path(_arc_pts(s1x, s1y, 192.0, rz4, -90.0, a1_end, steps=12))
    _append_path(_arc_pts(s2x, s2y, 192.0, rz4, a2_start, 90.0, steps=12))
    _append_path([
        (1088.0, 1728.0, 192.0),
        (1184.0, 1728.0, 200.0),
        (1280.0, 1728.0, 216.0),
        (1376.0, 1728.0, 240.0),
        (1712.0, 1728.0, 352.0),
    ])
    c1x, c1y = 1712.0, 1408.0
    c2x, c2y = 1920.0, 1008.0
    ang_ext = math.degrees(math.atan2(c2y - c1y, c2x - c1x)) + 90.0
    _append_path(_arc_pts(c1x, c1y, 352.0, 320.0, 90.0, ang_ext, steps=6))
    _append_path(_arc_pts(c2x, c2y, 352.0, 320.0, ang_ext, 0.0, steps=6))
    _append_path([(2240.0, 320.0, 352.0)])
    checkpoints.append((len(path_points) - 1, "Torpedo Drydock"))
    payload_info = m.add_payload_system(
        path_points=path_points,
        checkpoints=checkpoints,
        cart_style="lilchewchew",
        railbed_material="CONCRETE/CONCRETEFLOOR007_HARBOR",
        timer_length=420,
        setup_length=60,
        time_bonus_per_cap=150,
        max_speed=100.0,
    )

    vmf = m.build()
    final_path_node = payload_info["path_nodes"][-1]
    for ent in vmf.entities:
        if ent.classname == "team_round_timer" and ent.properties.get("targetname") == "pl_round_timer":
            for dt in blu_depot_room["door_triggers"]:
                ent.add_connection("OnSetupFinished", dt, "Enable", refire=1)
            for dn in blu_depot_room["doors"]:
                ent.add_connection("OnSetupFinished", dn, "Open", refire=1)
        elif ent.classname == "team_control_point" and ent.properties.get("targetname") == "pl_cp_1":
            # Stage 2 (attacking CP 2): BLU still spawns at Freight Depot, RED defends from Mid Spawn!
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "3", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetRedTeamRespawnWaveTime", "6", refire=1)
        elif ent.classname == "team_control_point" and ent.properties.get("targetname") == "pl_cp_2":
            # Stage 3 (attacking CP 3): Unlock BLU Forward Customs Spawn while RED holds Mid Spawn (RED/BLU ~0.28x!)
            ent.add_connection("OnCapTeam2", blu_depot_room["spawns"], "Disable", refire=1)
            ent.add_connection("OnCapTeam2", blu_customs_room["spawns"], "Enable", refire=1)
            ent.add_connection("OnCapTeam2", blu_customs_room["respawnroom"], "Enable", refire=1)
            for vz in blu_customs_room["visualizers"]:
                ent.add_connection("OnCapTeam2", vz, "Enable", refire=1)
            for dt in blu_customs_room["door_triggers"]:
                ent.add_connection("OnCapTeam2", dt, "Enable", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "3", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetRedTeamRespawnWaveTime", "6", refire=1)
        elif ent.classname == "team_control_point" and ent.properties.get("targetname") == "pl_cp_3":
            # Stage 4 (attacking CP 4): Evict & flip Central Caisson Mid Spawn RED->BLU, unlock RED Final Naval Bunker!
            ent.add_connection("OnCapTeam2", mid_spawn["red_spawns"], "Disable", refire=1)
            for rtrig in mid_spawn["red_door_trigs"]:
                ent.add_connection("OnCapTeam2", rtrig, "Disable", refire=1)
            for mdoor in mid_spawn["doors"]:
                ent.add_connection("OnCapTeam2", mdoor, "Close", refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["red_evict"], "Enable", delay=0.0, refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["red_evict"], "Disable", delay=1.0, refire=1)
            ent.add_connection("OnCapTeam2", red_finale_room["spawns"], "Enable", refire=1)
            ent.add_connection("OnCapTeam2", red_finale_room["respawnroom"], "Enable", refire=1)
            for vz in red_finale_room["visualizers"]:
                ent.add_connection("OnCapTeam2", vz, "Enable", refire=1)
            for dt in red_finale_room["door_triggers"]:
                ent.add_connection("OnCapTeam2", dt, "Enable", refire=1)

            ent.add_connection("OnCapTeam2", blu_customs_room["spawns"], "Disable", refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["room"], "SetTeam", "3", delay=0.5, refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["blu_spawns"], "Enable", delay=0.5, refire=1)
            for btrig in mid_spawn["blu_door_trigs"]:
                ent.add_connection("OnCapTeam2", btrig, "Enable", delay=0.5, refire=1)

            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "2", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetRedTeamRespawnWaveTime", "7", refire=1)
        elif ent.classname == "path_track" and ent.properties.get("targetname") == final_path_node:
            # Pause timer at 0.0s, delay CaptureCurrentCP to 0.8s (>=0.18s margin after 100% mover travel @ 0.614s!), RoundWin at 1.3s!
            updated_conns: list[Connection] = []
            for c in ent.connections:
                if c.target == "pl_cap_area" and c.input_name == "CaptureCurrentCP":
                    updated_conns.append(Connection(c.output, c.target, c.input_name, c.param, 0.8, c.refire))
                elif c.target == "pl_blu_win" and c.input_name == "RoundWin":
                    updated_conns.append(Connection(c.output, c.target, c.input_name, c.param, 1.3, c.refire))
                else:
                    updated_conns.append(c)
            ent.connections = updated_conns
            ent.add_connection("OnPass", "pl_round_timer", "Pause", delay=0.0, refire=1)
            ent.add_connection("OnPass", "pl_finale_climax_relay", "Trigger", delay=0.0, refire=1)

    return vmf
