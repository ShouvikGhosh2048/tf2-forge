"""4-Point Payload map (`pl_foundry_vertigo`) — "Smelting Foundry & Sky-Bridge Kiln" (Round 2).

Full Valve-scale single-stage Payload (~14,160 HU, `cart_style="bomb"`) inspired by
`cp_foundry`, `pl_badwater`, `pl_upward`, and `pl_frontier_final`.

Combat Diagram & Zone Design:
  - Zone 1 / CP 1 "Ore Hopper Yard" (~2,930 HU, Z=64 -> 0):
      * BLU staging: Dual-exit Iron-Ore Dispatch Deck (main east rail apron + north ore tunnel)
        behind an L-shaped Ore-Processing Building & recessed loading dock (breaks opening sightlines).
      * RED hold: Heavy Steel Gatehouse & elevated South Ore-Bunker ramp overlooking CP 1;
        plausible Engineer nest behind the Gatehouse north bay.
      * 3-lane separation: Gatehouse main cart lane, roofed North Ore-Sorting Flank Gallery
        (forces 90-deg defender facing change), contestable Ore-Prep roof deck (Z=160) & South
        Ore-Bunker ramp up to the Z=160 South Kiln Terrace.
  - Zone 2 / CP 2 "Molten Sky-Bridge" (~3,800 HU, Z=0 -> 160 -> 224):
      * BLU staging: Ramp 1 crest Kiln Portal & South Kiln Terrace (forward BLU spawn after CP 2).
      * RED hold: Split-height Kiln Mill high ground (Z=320) & Sky-Bridge South Gatehouse;
        plausible Sentry on north bridgehead plaza covering the bridge climb.
      * 3-lane separation: Molten Sky-Bridge 1:5 climb main span, Kiln Mill upper deck (1:2.2 ramp,
        >=192x192 landings), and Z=0 Steam-Duct Underpass flank with two-way 1:2.2 exit ramps + full kits.
  - Zone 3 / CP 3 "Turbine Hall" (~3,570 HU, Z=224 -> 160, catwalks Z=288 & Z=408):
      * BLU staging: East Turbine Intake & South Catwalk (1:3 ramp, wide 224x160 unobstructed landing).
      * RED hold: Central Blast-Furnace Island & West Turbine Mezzanine backed by Turbine Mid Spawn.
      * 3-lane separation: S-bend main track through East/West Gantry Arches, lower Central Island
        tunnel, and connected 3-tier vertical catwalk circuit (South Catwalk Z=288, NE Ramp ->
        Overhead Gantry Skywalk Z=408 -> SW Ramp -> Central Island Z=288, dual-ramp West Mezzanine).
  - Zone 4 / CP 4 "Crucible Core" (~3,865 HU, Z=160 -> 320 -> 384, shaft Z=160, balcony Z=544):
      * BLU staging: Flipped Turbine Mid Spawn + Ramp 2 crest & East Foundry Flank Annex.
      * RED hold: Screened dual-exit Refractory Bastion Spawn (>=820-940 HU walk, zero pit sightline)
        feeding Lower East Maintenance Corridor & Upper Z=544 Defender Balcony behind brick parapets.
      * 3-lane separation: Warm-lit Smelting Corridor switchback main lane, occluded North Smelting
        Flank -> East Foundry Annex (90-deg side entry), and contestable BLU West Balcony Ramp (1:2.2).
      * Climax: Octagonal recessed 224-HU molten-slag crucible shaft with `crucible_finale_relay`
        (klaxon, `env_shake`, dual `env_explosion`, molten flare light, and dedicated observer camera).

Build & inspect:
    tf2-forge maps build maps/pl_foundry_vertigo.py --profile final --check-assets --timeout 240 --json
    tf2-forge preview maps/pl_foundry_vertigo.py --export build/preview/pl_foundry_vertigo.html --json
"""

from __future__ import annotations

import math

from tf2_forge.maps import Brush, Entity, MapBuilder, VMFMap
from tf2_forge.maps.vmf import Side, default_uv_axes, orient_plane_outward, plane_outward_normal


# ======================================================================
# OBLIQUE GEOMETRY, FUNC_DETAIL & ARCHITECTURAL PREFAB HELPERS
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
    """Convex vertical prism with distortion-free edge-aligned tangent UVs on oblique side faces."""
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


def _add_cp_number_plaque(
    detail: list[Brush],
    cx: float,
    cy: float,
    z0: float,
    *,
    facing: str,
    num_mat: str,
    label: str,
) -> None:
    """Add a steel-framed 64x64 HU industrial Foundry Stage Plaque (`signs/number_01`..`04`)."""
    t = 6.0
    hw, hh = 32.0, 32.0
    if facing in ("+x", "-x"):
        x0, x1 = (cx, cx + t) if facing == "+x" else (cx - t, cx)
        face_key = "east" if facing == "+x" else "west"
        detail.append(Brush.box((x0, cy - hw - 6, z0 - 6), (x1, cy + hw + 6, z0 + hh * 2 + 6), material="METAL/IBEAM001", label=f"{label}_frame"))
        detail.append(Brush.box((x0 + (2 if facing == "+x" else -2), cy - hw, z0), (x1 + (2 if facing == "+x" else -2), cy + hw, z0 + hh * 2), material="METAL/IBEAM001", face_materials={face_key: num_mat}, texture_scale=0.25, label=f"{label}_sign"))
    else:
        y0, y1 = (cy, cy + t) if facing == "+y" else (cy - t, cy)
        face_key = "north" if facing == "+y" else "south"
        detail.append(Brush.box((cx - hw - 6, y0, z0 - 6), (cx + hw + 6, y1, z0 + hh * 2 + 6), material="METAL/IBEAM001", label=f"{label}_frame"))
        detail.append(Brush.box((cx - hw, y0 + (2 if facing == "+y" else -2), z0), (cx + hw, y1 + (2 if facing == "+y" else -2), z0 + hh * 2), material="METAL/IBEAM001", face_materials={face_key: num_mat}, texture_scale=0.25, label=f"{label}_sign"))


def add_func_detail(m: MapBuilder, brushes: list[Brush]) -> None:
    """Emit a batch of non-VIS-blocking brushes as `func_detail` (split into chunks of 32)."""
    for i in range(0, len(brushes), 32):
        chunk = brushes[i : i + 32]
        if chunk:
            m.vmf.add_entity(Entity(classname="func_detail", properties={}, brushes=chunk))


def _add_light_spot(
    m: MapBuilder,
    origin: tuple[float, float, float],
    *,
    pitch: float = -75.0,
    yaw: float = 0.0,
    color: str = "255 215 150 480",
    inner_cone: int = 32,
    cone: int = 68,
) -> Entity:
    return m.vmf.add_entity(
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
    detail: list[Brush] | None = None,
    label: str,
) -> None:
    """Add a pitched industrial gable roof (optionally routed to `func_detail` for clean VIS)."""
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
    if detail is not None:
        detail.extend([b1, b2])
    else:
        m.vmf.add_world_brush(b1)
        m.vmf.add_world_brush(b2)


def _add_sawtooth_roof(
    detail: list[Brush],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z0: float,
    *,
    bays: int = 4,
    tooth_height: float = 96.0,
    axis: str = "x",
    wall_mat: str = "METAL/WALL011D",
    roof_mat: str = "METAL/METALROOF005A",
    glass_mat: str = "glass/glasswindow001a",
    label: str = "sawtooth",
) -> None:
    """Add multi-bay industrial sawtooth clerestory roof monitors (`func_detail`)."""
    if axis == "x":
        span = (x1 - x0) / bays
        for i in range(bays):
            bx0 = x0 + i * span
            bx1 = bx0 + span
            # Sloped sawtooth wedge + vertical glazed clerestory mullion ribs
            detail.append(
                Brush.wedge(
                    (bx0, y0, z0),
                    (bx1 - 12.0, y1, z0 + tooth_height),
                    ascend_toward="+x",
                    material=wall_mat,
                    slope_material=roof_mat,
                    label=f"{label}_bay_{i}",
                )
            )
            detail.append(
                Brush.box(
                    (bx1 - 12.0, y0 + 16.0, z0 + 8.0),
                    (bx1, y1 - 16.0, z0 + tooth_height - 8.0),
                    material=glass_mat,
                    label=f"{label}_glass_{i}",
                )
            )
            detail.append(
                Brush.box(
                    (bx1 - 16.0, y0, z0 + tooth_height - 12.0),
                    (bx1 + 4.0, y1, z0 + tooth_height + 4.0),
                    material="METAL/IBEAM001",
                    label=f"{label}_ridge_{i}",
                )
            )
    else:
        span = (y1 - y0) / bays
        for i in range(bays):
            by0 = y0 + i * span
            by1 = by0 + span
            detail.append(
                Brush.wedge(
                    (x0, by0, z0),
                    (x1, by1 - 12.0, z0 + tooth_height),
                    ascend_toward="+y",
                    material=wall_mat,
                    slope_material=roof_mat,
                    label=f"{label}_bay_{i}",
                )
            )
            detail.append(
                Brush.box(
                    (x0 + 16.0, by1 - 12.0, z0 + 8.0),
                    (x1 - 16.0, by1, z0 + tooth_height - 8.0),
                    material=glass_mat,
                    label=f"{label}_glass_{i}",
                )
            )
            detail.append(
                Brush.box(
                    (x0, by1 - 16.0, z0 + tooth_height - 12.0),
                    (x1, by1 + 4.0, z0 + tooth_height + 4.0),
                    material="METAL/IBEAM001",
                    label=f"{label}_ridge_{i}",
                )
            )


def _add_steel_truss_span(
    detail: list[Brush],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z0: float,
    z1: float,
    *,
    axis: str = "y",
    panels: int = 4,
    mat: str = "METAL/IBEAM001",
    label: str = "truss",
) -> None:
    """Build an authentic open-web steel I-beam overhead truss in `func_detail`."""
    # Bottom and top chords
    detail.append(Brush.box((x0, y0, z0), (x1, y1, z0 + 16.0), material=mat, label=f"{label}_bot"))
    detail.append(Brush.box((x0, y0, z1 - 16.0), (x1, y1, z1), material=mat, label=f"{label}_top"))
    if axis == "y":
        step = (y1 - y0) / panels
        for i in range(panels + 1):
            py = y0 + i * step
            detail.append(Brush.box((x0 + 4, py - 8, z0 + 16), (x1 - 4, py + 8, z1 - 16), material=mat, label=f"{label}_v{i}"))
        for i in range(panels):
            py0, py1 = y0 + i * step + 8, y0 + (i + 1) * step - 8
            asc = "+y" if i % 2 == 0 else "-y"
            detail.append(Brush.wedge((x0 + 6, py0, z0 + 16), (x1 - 6, py1, z1 - 16), ascend_toward=asc, material=mat, label=f"{label}_d{i}"))
    else:
        step = (x1 - x0) / panels
        for i in range(panels + 1):
            px = x0 + i * step
            detail.append(Brush.box((px - 8, y0 + 4, z0 + 16), (px + 8, y1 - 4, z1 - 16), material=mat, label=f"{label}_v{i}"))
        for i in range(panels):
            px0, px1 = x0 + i * step + 8, x0 + (i + 1) * step - 8
            asc = "+x" if i % 2 == 0 else "-x"
            detail.append(Brush.wedge((px0, y0 + 6, z0 + 16), (px1, y1 - 6, z1 - 16), ascend_toward=asc, material=mat, label=f"{label}_d{i}"))


def _add_beveled_buttress(
    detail: list[Brush],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z0: float,
    z1: float,
    *,
    chamfer: float = 20.0,
    mat: str = "CONCRETE/CONCRETEWALL013B",
    top_mat: str = "METAL/IBEAM001",
    label: str = "buttress",
) -> None:
    """Add an octagonal chamfered masonry/steel structural pier (`func_detail`)."""
    c = min(chamfer, (x1 - x0) * 0.3, (y1 - y0) * 0.3)
    poly = [
        (x0 + c, y0),
        (x1 - c, y0),
        (x1, y0 + c),
        (x1, y1 - c),
        (x1 - c, y1),
        (x0 + c, y1),
        (x0, y1 - c),
        (x0, y0 + c),
    ]
    detail.append(make_prism_brush(poly, z0, z1, side_mat=mat, top_mat=top_mat, label=label))


def _add_stair_stringers(
    detail: list[Brush],
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    *,
    ascend_toward: str,
    mat: str = "METAL/IBEAM001",
    step_mat: str = "METAL/METALSTAIR001A",
    sides: tuple[str, ...] | None = None,
    label: str = "stair_trim",
) -> None:
    """Add architectural side stringers & industrial curb lip along a smooth pedestrian ramp."""
    x0, y0, z0 = mins
    x1, y1, z1 = maxs
    if ascend_toward in ("+x", "-x"):
        active = ("s", "n") if sides is None else sides
        if "s" in active:
            detail.append(Brush.wedge((x0, y0 - 8, z0), (x1, y0, z1 + 12), ascend_toward=ascend_toward, material=mat, slope_material=step_mat, label=f"{label}_s"))
        if "n" in active:
            detail.append(Brush.wedge((x0, y1, z0), (x1, y1 + 8, z1 + 12), ascend_toward=ascend_toward, material=mat, slope_material=step_mat, label=f"{label}_n"))
    else:
        active = ("w", "e") if sides is None else sides
        if "w" in active:
            detail.append(Brush.wedge((x0 - 8, y0, z0), (x0, y1, z1 + 12), ascend_toward=ascend_toward, material=mat, slope_material=step_mat, label=f"{label}_w"))
        if "e" in active:
            detail.append(Brush.wedge((x1, y0, z0), (x1 + 8, y1, z1 + 12), ascend_toward=ascend_toward, material=mat, slope_material=step_mat, label=f"{label}_e"))


def _add_recessed_furnace_mouth(
    m: MapBuilder,
    detail: list[Brush],
    cx: float,
    cy: float,
    z0: float,
    *,
    facing: str = "+y",
    width: float = 160.0,
    height: float = 144.0,
    label: str = "furnace",
) -> None:
    """Add an architectural steel-framed recessed blast-furnace mouth with glowing molten spill."""
    hw = width * 0.5
    if facing in ("+y", "-y"):
        d = 16.0 if facing == "+y" else -16.0
        y_front = cy + d
        y_min, y_max = min(cy, y_front), max(cy, y_front)
        detail.append(Brush.box((cx - hw - 16, y_min, z0), (cx - hw, y_max, z0 + height), material="METAL/IBEAM001", label=f"{label}_l"))
        detail.append(Brush.box((cx + hw, y_min, z0), (cx + hw + 16, y_max, z0 + height), material="METAL/IBEAM001", label=f"{label}_r"))
        detail.append(Brush.box((cx - hw - 16, y_min, z0 + height), (cx + hw + 16, y_max, z0 + height + 24), material="COALMINES/RED_BEAM1", label=f"{label}_top"))
        detail.append(Brush.box((cx - hw, y_min, z0), (cx + hw, y_max, z0 + 16), material="SIGNS/HAZARD_YELLOW001", label=f"{label}_sill"))
        ly = cy + (48.0 if facing == "+y" else -48.0)
        yaw = 90.0 if facing == "+y" else 270.0
        _add_light_spot(m, (cx, ly, z0 + height * 0.65), pitch=-25.0, yaw=yaw, color="255 155 75 240", inner_cone=24, cone=48)
    else:
        d = 16.0 if facing == "+x" else -16.0
        x_front = cx + d
        x_min, x_max = min(cx, x_front), max(cx, x_front)
        detail.append(Brush.box((x_min, cy - hw - 16, z0), (x_max, cy - hw, z0 + height), material="METAL/IBEAM001", label=f"{label}_s"))
        detail.append(Brush.box((x_min, cy + hw, z0), (x_max, cy + hw + 16, z0 + height), material="METAL/IBEAM001", label=f"{label}_n"))
        detail.append(Brush.box((x_min, cy - hw - 16, z0 + height), (x_max, cy + hw + 16, z0 + height + 24), material="COALMINES/RED_BEAM1", label=f"{label}_top"))
        detail.append(Brush.box((x_min, cy - hw, z0), (x_max, cy + hw, z0 + 16), material="SIGNS/HAZARD_YELLOW001", label=f"{label}_sill"))
        lx = cx + (48.0 if facing == "+x" else -48.0)
        yaw = 0.0 if facing == "+x" else 180.0
        _add_light_spot(m, (lx, cy, z0 + height * 0.65), pitch=-25.0, yaw=yaw, color="255 155 75 240", inner_cone=24, cone=48)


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
    floor_mat: str = "CONCRETE/CONCRETEFLOOR007",
    trim_mat: str = "METAL/IBEAM001",
    door_sides: tuple[str, ...] = ("south", "east"),
    door_width: float = 128.0,
    door_height: float = 128.0,
    roof_deck: bool = False,
    roof_overhang: float | None = None,
    include_floor: bool = False,
    gable_height: float = 0.0,
    gable_axis: str = "x",
    light_color: str = "255 224 175 340",
    detail: list[Brush] | None = None,
    label: str = "bldg",
) -> None:
    """Build a walkable TF2 industrial building with doorways, trim, roof, and interior lighting."""
    t = 16.0
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5

    if include_floor and z0 > 0:
        m.add_box((x0, y0, z0 - 16.0), (x1, y1, z0), material=floor_mat, label=f"{label}_floor")

    roof_h = 16.0
    overhang = (0.0 if roof_deck else 16.0) if roof_overhang is None else roof_overhang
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
            detail=detail,
            label=f"{label}_gable",
        )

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
    _add_light_spot(m, (cx, cy, z1 - 12.0), pitch=-90.0, yaw=0.0, color=light_color)
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (cx, cy, z1 - 2.0), angles=(0, 0, 0), solid=0)


# ======================================================================
# VALVE-SPEC MULTI-EXIT SPAWN ROOM & >=72 HU GRID HELPERS
# ======================================================================


def _replace_spawn_grid(
    m: MapBuilder,
    targetname: str,
    team: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z_floor: float,
    *,
    yaw: float,
    cols: int = 3,
    rows: int = 4,
    start_disabled: bool = False,
) -> None:
    """Replace narrow doorway-clamped `add_spawn_room` spawns with a >=72 HU spaced floor grid."""
    m.vmf.entities = [
        e for e in m.vmf.entities
        if not (e.classname == "info_player_teamspawn" and e.properties.get("targetname") == targetname)
    ]
    xs = [x0 + (x1 - x0) * (c / max(1, cols - 1)) for c in range(cols)] if cols > 1 else [(x0 + x1) * 0.5]
    ys = [y0 + (y1 - y0) * (r / max(1, rows - 1)) for r in range(rows)] if rows > 1 else [(y0 + y1) * 0.5]
    for sx in xs:
        for sy in ys:
            m.add_team_spawn(
                team,
                (round(sx, 1), round(sy, 1), z_floor + 16.0),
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
    exits: list[dict],
    wall_material: str,
    floor_material: str,
    ceiling_material: str,
    name_prefix: str,
    start_disabled: bool = False,
    door_start_disabled: bool | None = None,
    spawn_grid: tuple[int, int] = (3, 4),
    spawn_yaw: float = 0.0,
    locker_pos: tuple[float, float, float, float],
    include_floor: bool = False,
) -> dict[str, str | list[str]]:
    """Build a multi-exit TF2 spawn room with >=72 HU spawn grid and 2+ independently screened doors."""
    x0, y0, z0 = mins
    x1, y1, z1 = maxs
    t = 32.0
    team_num = "2" if team == "red" else "3"
    dis_str = "1" if start_disabled else "0"
    door_dis_str = "1" if (start_disabled if door_start_disabled is None else door_start_disabled) else "0"
    spawns_name = f"{name_prefix}_spawns"
    filter_name = f"{name_prefix}_filter"

    # Floor (optional when room sits atop a continuous foundation slab) & ceiling
    if include_floor:
        m.add_box((x0 - t, y0 - t, z0 - t), (x1 + t, y1 + t, z0), floor_material, label=f"{name_prefix}_floor")
    m.add_box((x0 - t, y0 - t, z1), (x1 + t, y1 + t, z1 + t), ceiling_material, label=f"{name_prefix}_ceiling")

    # Group exits by face ("+x", "-x", "+y", "-y")
    exits_by_face: dict[str, list[dict]] = {"+x": [], "-x": [], "+y": [], "-y": []}
    for ex in exits:
        exits_by_face[ex["face"]].append(ex)

    # Shared team filter for all doors in this room
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    m.vmf.add_entity(
        Entity(
            classname="filter_activator_tfteam",
            properties={
                "targetname": filter_name,
                "origin": f"{cx:.1f} {cy:.1f} {z0 + 80.0:.1f}",
                "TeamNum": team_num,
                "Negated": "0",
            },
        )
    )

    door_names: list[str] = []
    trig_names: list[str] = []
    viz_names: list[str] = []

    def _build_wall_with_exits(face: str) -> None:
        face_exits = sorted(exits_by_face[face], key=lambda d: d["center"])
        if face in ("+x", "-x"):
            wx0, wx1 = (x1, x1 + t) if face == "+x" else (x0 - t, x0)
            out_face = "east" if face == "+x" else "west"
            if not face_exits:
                m.add_box((wx0, y0 - t, z0), (wx1, y1 + t, z1), wall_material, label=f"{name_prefix}_w_{face}")
                return
            cur_y = y0 - t
            for idx, ex in enumerate(face_exits):
                ey0 = ex["center"] - ex["width"] * 0.5
                ey1 = ex["center"] + ex["width"] * 0.5
                ez1 = min(z1, z0 + ex["height"])
                if ey0 > cur_y:
                    m.add_box((wx0, cur_y, z0), (wx1, ey0, z1), wall_material, label=f"{name_prefix}_w_{face}_{idx}")
                if ez1 < z1:
                    m.add_box((wx0, ey0, ez1), (wx1, ey1, z1), wall_material, label=f"{name_prefix}_top_{face}_{idx}")
                cur_y = ey1
                d_name = f"{name_prefix}_door_{len(door_names) + 1}"
                tr_name = f"{name_prefix}_door_trig_{len(trig_names) + 1}"
                vz_name = f"{name_prefix}_viz_{len(viz_names) + 1}"
                door_names.append(d_name)
                trig_names.append(tr_name)
                viz_names.append(vz_name)
                mx = (wx0 + wx1) * 0.5
                m.vmf.add_entity(
                    Entity(
                        classname="func_respawnroomvisualizer",
                        properties={
                            "targetname": vz_name,
                            "origin": f"{mx:.1f} {ex['center']:.1f} {(z0 + ez1) * 0.5:.1f}",
                            "respawnroomname": name_prefix,
                            "Solidity": "1",
                            "solid_to_enemies": "1",
                            "vrad_brush_cast_shadows": "0",
                            "StartDisabled": dis_str,
                            "spawnflags": "2",
                        },
                        brushes=[
                            Brush.box((wx0, ey0, z0), (wx1, ey1, ez1), material="TOOLS/TOOLSNODRAW", face_materials={out_face: "OVERLAYS/NO_ENTRY"})
                        ],
                    )
                )
                m.vmf.add_entity(
                    Entity(
                        classname="func_door",
                        properties={
                            "targetname": d_name,
                            "movedir": "-90 0 0",
                            "speed": "500",
                            "wait": "-1",
                            "lip": "8",
                            "dmg": "0",
                            "forceclosed": "0",
                            "spawnflags": "32",
                        },
                        brushes=[Brush.box((mx - 4.0, ey0, z0), (mx + 4.0, ey1, ez1), material="METAL/METALDOOR001", label=d_name)],
                    )
                )
                trig = Entity(
                    classname="trigger_multiple",
                    properties={
                        "targetname": tr_name,
                        "filtername": filter_name,
                        "wait": "0",
                        "spawnflags": "1",
                        "StartDisabled": door_dis_str,
                    },
                    brushes=[Brush.box((wx0 - 96.0, ey0 - 12.0, z0), (wx1 + 96.0, ey1 + 12.0, ez1), material="TOOLS/TOOLSTRIGGER")],
                )
                trig.add_connection("OnStartTouch", d_name, "Open")
                trig.add_connection("OnEndTouchAll", d_name, "Close")
                m.vmf.add_entity(trig)
            if cur_y < y1 + t:
                m.add_box((wx0, cur_y, z0), (wx1, y1 + t, z1), wall_material, label=f"{name_prefix}_w_{face}_end")
        else:
            wy0, wy1 = (y1, y1 + t) if face == "+y" else (y0 - t, y0)
            out_face = "north" if face == "+y" else "south"
            if not face_exits:
                m.add_box((x0, wy0, z0), (x1, wy1, z1), wall_material, label=f"{name_prefix}_w_{face}")
                return
            cur_x = x0
            for idx, ex in enumerate(face_exits):
                ex0 = ex["center"] - ex["width"] * 0.5
                ex1 = ex["center"] + ex["width"] * 0.5
                ez1 = min(z1, z0 + ex["height"])
                if ex0 > cur_x:
                    m.add_box((cur_x, wy0, z0), (ex0, wy1, z1), wall_material, label=f"{name_prefix}_w_{face}_{idx}")
                if ez1 < z1:
                    m.add_box((ex0, wy0, ez1), (ex1, wy1, z1), wall_material, label=f"{name_prefix}_top_{face}_{idx}")
                cur_x = ex1
                d_name = f"{name_prefix}_door_{len(door_names) + 1}"
                tr_name = f"{name_prefix}_door_trig_{len(trig_names) + 1}"
                vz_name = f"{name_prefix}_viz_{len(viz_names) + 1}"
                door_names.append(d_name)
                trig_names.append(tr_name)
                viz_names.append(vz_name)
                my = (wy0 + wy1) * 0.5
                m.vmf.add_entity(
                    Entity(
                        classname="func_respawnroomvisualizer",
                        properties={
                            "targetname": vz_name,
                            "origin": f"{ex['center']:.1f} {my:.1f} {(z0 + ez1) * 0.5:.1f}",
                            "respawnroomname": name_prefix,
                            "Solidity": "1",
                            "solid_to_enemies": "1",
                            "vrad_brush_cast_shadows": "0",
                            "StartDisabled": dis_str,
                            "spawnflags": "2",
                        },
                        brushes=[
                            Brush.box((ex0, wy0, z0), (ex1, wy1, ez1), material="TOOLS/TOOLSNODRAW", face_materials={out_face: "OVERLAYS/NO_ENTRY"})
                        ],
                    )
                )
                m.vmf.add_entity(
                    Entity(
                        classname="func_door",
                        properties={
                            "targetname": d_name,
                            "movedir": "-90 0 0",
                            "speed": "500",
                            "wait": "-1",
                            "lip": "8",
                            "dmg": "0",
                            "forceclosed": "0",
                            "spawnflags": "32",
                        },
                        brushes=[Brush.box((ex0, my - 4.0, z0), (ex1, my + 4.0, ez1), material="METAL/METALDOOR001", label=d_name)],
                    )
                )
                trig = Entity(
                    classname="trigger_multiple",
                    properties={
                        "targetname": tr_name,
                        "filtername": filter_name,
                        "wait": "0",
                        "spawnflags": "1",
                        "StartDisabled": door_dis_str,
                    },
                    brushes=[Brush.box((ex0 - 12.0, wy0 - 96.0, z0), (ex1 + 12.0, wy1 + 96.0, ez1), material="TOOLS/TOOLSTRIGGER")],
                )
                trig.add_connection("OnStartTouch", d_name, "Open")
                trig.add_connection("OnEndTouchAll", d_name, "Close")
                m.vmf.add_entity(trig)
            if cur_x < x1:
                m.add_box((cur_x, wy0, z0), (x1, wy1, z1), wall_material, label=f"{name_prefix}_w_{face}_end")

    for fc in ("-x", "+x", "-y", "+y"):
        _build_wall_with_exits(fc)

    # Single func_respawnroom spanning full interior
    m.vmf.add_entity(
        Entity(
            classname="func_respawnroom",
            properties={"targetname": name_prefix, "TeamNum": team_num, "StartDisabled": dis_str},
            brushes=[Brush.box(mins, maxs, material="TOOLS/TOOLSTRIGGER")],
        )
    )

    # Spaced >=72 HU spawn grid (keep >=64 HU from walls & resupply locker!)
    cols, rows = spawn_grid
    gx0, gy0, gx1, gy1 = x0 + 68.0, y0 + 68.0, x1 - 68.0, y1 - 68.0
    # Avoid locker zone on south/west wall
    lx, ly, lz, lyaw = locker_pos
    if abs(ly - y0) < 48:
        gy0 = max(gy0, y0 + 96.0)
    elif abs(ly - y1) < 48:
        gy1 = min(gy1, y1 - 96.0)
    if abs(lx - x0) < 48:
        gx0 = max(gx0, x0 + 96.0)
    elif abs(lx - x1) < 48:
        gx1 = min(gx1, x1 - 96.0)

    _replace_spawn_grid(
        m, spawns_name, team, gx0, gy0, gx1, gy1, z0,
        yaw=spawn_yaw, cols=cols, rows=rows, start_disabled=start_disabled,
    )

    # Resupply locker
    locker_name = f"{name_prefix}_locker"
    regen_name = f"{name_prefix}_resupply"
    m.vmf.add_entity(
        Entity(
            classname="prop_dynamic",
            properties={
                "targetname": locker_name,
                "origin": f"{lx:.1f} {ly:.1f} {lz:.1f}",
                "angles": f"0 {lyaw:.1f} 0",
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
                "targetname": regen_name,
                "TeamNum": team_num,
                "associatedmodel": locker_name,
                "StartDisabled": "0",
            },
            brushes=[Brush.box((lx - 48.0, ly - 48.0, lz), (lx + 48.0, ly + 48.0, lz + 112.0), material="TOOLS/TOOLSTRIGGER")],
        )
    )

    # Warm/cool interior ceiling lights
    lcol = "215 235 255 320" if team == "blu" else "255 225 180 320"
    m.add_light((cx - 80.0, cy, z1 - 24.0), color=lcol)
    m.add_light((cx + 80.0, cy, z1 - 24.0), color=lcol)
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (cx - 80.0, cy, z1 - 2.0), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (cx + 80.0, cy, z1 - 2.0), angles=(0, 0, 0), solid=0)

    return {
        "respawnroom": name_prefix,
        "spawns": spawns_name,
        "visualizers": viz_names,
        "doors": door_names,
        "door_triggers": trig_names,
    }


def _add_shared_turbine_spawn(
    m: MapBuilder,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    *,
    evict_target: str,
    detail: list[Brush],
) -> dict[str, str]:
    """Shared Turbine Mid Spawn (RED owns for CP 2-3; flips to BLU after CP 3 via single visualizer)."""
    x0, y0, z0 = mins
    x1, y1, z1 = maxs
    t = 32.0
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    exit_w, exit_h = 224.0, 168.0
    ey0, ey1 = cy - exit_w * 0.5, cy + exit_w * 0.5
    ez1 = z0 + exit_h

    wall_mat = "METAL/WALL014D_HARBOR"
    ceil_mat = "METAL/IMETAL005"

    # Sits cleanly atop `mid_spawn_foundation` (Z=0..160) with zero floor Z-fighting!
    m.add_box((x0 - t, y0 - t, z1), (x1 + t, y1 + t, z1 + t), ceil_mat, label="mid_spawn_ceiling")
    m.add_box((x0 - t, y0 - t, z0), (x0, y1 + t, z1), wall_mat, label="mid_spawn_west")
    m.add_box((x0, y0 - t, z0), (x1, y0, z1), wall_mat, label="mid_spawn_south")
    m.add_box((x0, y1, z0), (x1, y1 + t, z1), wall_mat, label="mid_spawn_north")
    m.add_box((x1, y0 - t, z0), (x1 + t, ey0, z1), wall_mat, label="mid_spawn_east_s")
    m.add_box((x1, ey1, z0), (x1 + t, y1 + t, z1), wall_mat, label="mid_spawn_east_n")
    m.add_box((x1, ey0, ez1), (x1 + t, ey1, z1), wall_mat, label="mid_spawn_east_top")
    m.add_light((cx, cy, z1 - 24.0), color="255 240 215 320")
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (cx, cy, z1 - 2.0), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_trainyard/awning001.mdl", (x1 + t + 4.0, cy, z0 + 188.0), angles=(0, 0, 0), solid=0)

    mx = x1 + t * 0.5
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
            brushes=[Brush.box((mx - 4.0, ey0, z0), (mx + 4.0, ey1, ez1), material="METAL/METALDOOR001", label="mid_spawn_door")],
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="prop_dynamic",
            properties={
                "targetname": "mid_spawn_locker",
                "origin": f"{cx:.1f} {y1 - 20.0:.1f} {z0:.1f}",
                "angles": "0 270 0",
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
            brushes=[Brush.box((cx - 48.0, y1 - 72.0, z0), (cx + 48.0, y1, z0 + 112.0), material="TOOLS/TOOLSTRIGGER")],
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
                "origin": f"{mx:.1f} {cy:.1f} {(z0 + ez1) * 0.5:.1f}",
                "respawnroomname": "mid_spawn_room",
                "Solidity": "1",
                "solid_to_enemies": "1",
                "vrad_brush_cast_shadows": "0",
                "StartDisabled": "0",
                "spawnflags": "2",
            },
            brushes=[Brush.box((x1, ey0, z0), (x1 + t, ey1, ez1), material="TOOLS/TOOLSNODRAW", face_materials={"east": "OVERLAYS/NO_ENTRY"})],
        )
    )

    # Per-team filter, door trigger, and well-spaced 3x4 (>=72 HU!) spawn grid
    for team_key, team_num in (("red", "2"), ("blu", "3")):
        filt_tn = f"mid_spawn_{team_key}_filter"
        trig_tn = f"mid_spawn_{team_key}_door_trig"
        spawns_tn = f"mid_spawn_{team_key}_spawns"
        m.vmf.add_entity(
            Entity(
                classname="filter_activator_tfteam",
                properties={
                    "targetname": filt_tn,
                    "origin": f"{mx:.1f} {cy:.1f} {(z0 + ez1) * 0.5:.1f}",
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
                "StartDisabled": "1",
            },
            brushes=[Brush.box((x1 - 96.0, ey0 - 16.0, z0), (x1 + t + 96.0, ey1 + 16.0, ez1), material="TOOLS/TOOLSTRIGGER")],
        )
        trig.add_connection("OnStartTouch", "mid_spawn_door", "Open")
        trig.add_connection("OnEndTouchAll", "mid_spawn_door", "Close")
        m.vmf.add_entity(trig)
        _replace_spawn_grid(
            m, spawns_tn, team_key,
            x0 + 68.0, y0 + 68.0, x1 - 68.0, y1 - 104.0, z0,
            yaw=0.0, cols=3, rows=4, start_disabled=True,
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


def _add_areaportal(
    m: MapBuilder,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    label: str,
    *,
    target_door: str | None = None,
) -> None:
    """Add a watertight `func_areaportal` sealing a world-brush doorway between VIS areas."""
    props: dict[str, str] = {"portalversion": "1", "StartOpen": "0" if target_door else "1"}
    if target_door:
        props["target"] = target_door
    m.vmf.add_entity(
        Entity(
            classname="func_areaportal",
            properties=props,
            brushes=[Brush.box(mins, maxs, material="TOOLS/TOOLSAREAPORTAL", label=label)],
        )
    )


def build() -> VMFMap:
    m = MapBuilder(skyname="sky_gravel_01")
    detail: list[Brush] = []

    # ==================================================================
    # LAYER 1: LEAK-PROOF SKYBOX SHELL (Placed OUTSIDE the composed landscape silhouette!)
    # Ceiling Z=1536 gives generous headroom for furnace towers, smokestacks & oblique rock peaks.
    # ==================================================================
    m.add_skybox_shell(
        mins=(-3328, -2560, 0),
        maxs=(3200, 1984, 1536),
        floor_material="CONCRETE/CONCRETEFLOOR007",
        wall_material="TOOLS/TOOLSSKYBOX",
        ceiling_material="TOOLS/TOOLSSKYBOX",
    )
    m.add_sun(
        origin=(0, 0, 1360),
        pitch=-42,
        yaw=132,
        light="246 238 224 680",
        ambient="138 158 192 480",
    )

    # Close-start Valve industrial haze fog + sun-matched shadow control + HDR tonemap controller
    m.vmf.add_entity(
        Entity(
            classname="env_fog_controller",
            properties={
                "origin": "0 0 320",
                "fogenable": "1",
                "fogcolor": "192 200 212",
                "fogcolor2": "168 182 202",
                "fogstart": "150",
                "fogend": "8000",
                "fogmaxdensity": "0.90",
                "farz": "-1",
            },
        )
    )
    m.add_tonemap_controller((0, 0, 320), auto_exposure_min=0.75, auto_exposure_max=1.35, bloom_scale=0.35)
    m.vmf.add_entity(
        Entity(
            classname="shadow_control",
            properties={
                "origin": "0 0 352",
                "angles": "42 132 0",
                "color": "94 102 126",
                "distance": "96",
            },
        )
    )

    # ==================================================================
    # LAYER 2: COMPOSED VISIBLE LANDSCAPE — LOWERED VISTA PARAPETS & FRAMED 3D SKYBOX CUTS
    # Lowers non-blocking outer perimeter silhouettes over Zone 1 Ore Yard, Zone 2 Sky-Bridge,
    # and Zone 4 Crucible Vista so >= 45% of standing positions clearly see the sculpted 3D skybox!
    # All exposed rock cliff zones use industrial concrete/brick backing sheathed by sewn vertical
    # displacement cliff sheets (`add_displacement_sheet(..., face=...)`) -> <= 20% flat brush cliffs!
    # ==================================================================
    for rim_mins_xy, rim_maxs_xy, z_mid, z_top, low_mat, high_mat, rim_lbl in (
        # South rim: lowered industrial parapets opening dramatic SW/S 3D skybox mountain vistas (>=45% standing visibility!)
        ((-3072, -2304), (-1408, -2176), 192, 256, "CONCRETE/CONCRETEWALL013", "METAL/WALL014B_HARBOR", "rim_south_w"),
        ((-1408, -2304), (448, -2176), 192, 256, "CONCRETE/CONCRETEWALL011A", "CONCRETE/CONCRETEWALL013", "rim_south_mid"),
        ((448, -2304), (1920, -2176), 192, 240, "CONCRETE/CONCRETEWALL009", "METAL/IBEAM001", "rim_south_vista_parapet"),
        ((1920, -2304), (2944, -2176), 384, 704, "BRICK/WALL029", "CONCRETE/CONCRETEWALL013B", "rim_south_bastion"),
        # North rim: tiered foundry wall lowering over East Foundry courtyard for N/NE 3D skybox peaks
        ((-3072, 1600), (-960, 1728), 384, 720, "CONCRETE/CONCRETEWALL013", "CONCRETE/CONCRETEWALL013B", "rim_north_w"),
        ((-960, 1600), (1024, 1728), 384, 672, "CONCRETE/CONCRETEWALL013B", "BRICK/BRICKWALL002B", "rim_north_mid"),
        ((1024, 1600), (2368, 1728), 384, 544, "BRICK/WALL028", "CONCRETE/CONCRETEWALL013B", "rim_north_e_flank"),
        ((2368, 1600), (2944, 1728), 384, 464, "BRICK/WALL028", "CONCRETE/CONCRETEWALL013B", "rim_north_e_yard"),
        # West perimeter: BLU Yard sign parapet (Y=-2176..-1600) + lowered west skyline north of Y=-1600
        ((-3072, -2176), (-2944, -1600), 320, 512, "CONCRETE/CONCRETEWALL013", "COALMINES/BLUE_WALL1_MIDDLE", "rim_west_blu_sign"),
        ((-3072, -1600), (-2944, 1600), 224, 288, "CONCRETE/CONCRETEWALL013", "CONCRETE/CONCRETEWALL011A", "rim_west"),
        # East perimeter: SE Bastion tower & Red Vestibule seal (Y=-2176..-64) + lowered East Yard parapet (Y=-64..1600)
        ((2816, -2176), (2944, -1408), 448, 704, "BRICK/WALL029", "CONCRETE/CONCRETEWALL013B", "rim_east_bastion"),
        ((2816, -1408), (2944, -64), 448, 560, "BRICK/WALL029", "CONCRETE/CONCRETEWALL013B", "rim_east_vestibule"),
        ((2816, -64), (2944, 1600), 416, 480, "BRICK/WALL029", "CONCRETE/CONCRETEWALL013B", "rim_east"),
    ):
        m.add_box((rim_mins_xy[0], rim_mins_xy[1], 0), (rim_maxs_xy[0], rim_maxs_xy[1], z_mid), material=low_mat, label=f"{rim_lbl}_low")
        m.add_box(
            (rim_mins_xy[0], rim_mins_xy[1], z_mid),
            (rim_maxs_xy[0], rim_maxs_xy[1], z_top),
            material=high_mat,
            face_materials={"top": "CONCRETE/CONCRETEFLOOR007"},
            label=f"{rim_lbl}_high",
        )

    # Framed Scenic Molten-Slag Gorge strictly behind South Vista Parapet (X=448..1920, Y=-2560..-2304).
    # Grounded steel cauldron cradle supports `foundry_cauldron_harbor` cleanly over the glowing molten pour!
    m.add_box((-3328, -2560, 0), (448, -2304, 1536), material="TOOLS/TOOLSSKYBOX", label="vis_sky_oob_south_sw")
    m.add_box((1920, -2560, 0), (3200, -2304, 1536), material="TOOLS/TOOLSSKYBOX", label="vis_sky_oob_south_se")
    m.add_box((448, -2560, 0), (1920, -2304, 48), material="CONCRETE/CONCRETEWALL013", label="oob_south_valley_subfloor")
    m.add_box((768, -2544, 64), (1792, -2320, 80), material="METAL/METALFLOOR001A", label="oob_slag_channel")
    # Solid steel pouring cradle grounding `foundry_cauldron_harbor` (0 HU floating gap!)
    detail.append(Brush.box((1168, -2512, 80), (1200, -2352, 224), material="METAL/IBEAM001", label="oob_cauldron_leg_w"))
    detail.append(Brush.box((1360, -2512, 80), (1392, -2352, 224), material="METAL/IBEAM001", label="oob_cauldron_leg_e"))
    detail.append(Brush.box((1168, -2448, 80), (1392, -2416, 128), material="METAL/IBEAM001", label="oob_cauldron_saddle"))
    m.add_light((1280, -2432, 160), color="255 135 52 380")
    m.add_prop("models/props_harbor/foundry_molten_harbor.mdl", (1280, -2432, 42), angles=(0, 90, 0), solid=0)

    # ==================================================================
    # CARVED INTERIOR INDUSTRIAL SPINES (Expanded West Ore-Quarry, Monumental CP 3 West Turbine Wing
    # & SW Turbine Sub-Bay pushing walkable space >= 1,100 HU^2/HU while keeping p95 PVS <= 46%!)
    # ==================================================================
    for spine_mins_xy, spine_maxs_xy, z_mid, z_top, low_mat, high_mat, spine_lbl in (
        # West Iron-Ore Massif (carved open at SW Ore Quarry Y=-1408..-512 & West Turbine Cathedral Wing X=-1920..-1408, Y=768..1600!)
        ((-2944, -512), (-2048, 1600), 384, 704, "CONCRETE/CONCRETEWALL013", "CONCRETE/CONCRETEWALL013B", "mesa_west_outer"),
        ((-2944, -1408), (-2816, -512), 224, 288, "CONCRETE/CONCRETEWALL013", "CONCRETE/CONCRETEWALL011A", "mesa_west_sw_rim"),
        ((-2048, -512), (-1408, 256), 320, 560, "CONCRETE/CONCRETEWALL013", "METAL/WALL014D_HARBOR", "mesa_west_mid_low"),
        ((-2048, 256), (-1408, 768), 384, 832, "CONCRETE/CONCRETEWALL013B", "BRICK/BRICKWALL002B", "mesa_west_tower_base_s"),
        ((-2048, 768), (-1920, 1600), 384, 832, "CONCRETE/CONCRETEWALL013B", "BRICK/BRICKWALL002B", "mesa_west_tower_base_n"),
        # West Ore-Sorting Abutment & Central-West Retaining Massif (carved open at Y=128..384 for SW Turbine Sub-Bay!)
        ((-1408, -512), (-960, 128), 360, 640, "CONCRETE/CONCRETEWALL013", "CONCRETE/CONCRETEWALL013B", "mesa_central_west"),
        # South-Central Slag Ridge (sheathed on west/north by vertical cliff displacements!)
        ((-864, -2176), (0, -1792), 240, 352, "CONCRETE/CONCRETEWALL009", "CONCRETE/CONCRETEWALL011A", "ridge_south_slag"),
        ((-256, -768), (0, -512), 288, 480, "CONCRETE/CONCRETEWALL011A", "CONCRETE/CONCRETEWALL009", "abut_z1_ne"),
        # Central Blast-Furnace Spine (stepped two-height industrial massif separating Zone 1 & Zone 3!)
        ((-960, -512), (-128, 128), 360, 608, "CONCRETE/CONCRETEWALL013B", "CONCRETE/CONCRETEWALL011A", "spine_central_w"),
        ((-128, -512), (640, 128), 384, 768, "BRICK/BRICKWALL002B", "METAL/WALL011D", "spine_central_e_furnace"),
        ((0, -864), (640, -512), 320, 544, "CONCRETE/CONCRETEWALL009", "CONCRETE/CONCRETEWALL011A", "spine_ramp1_north"),
        # East Foundry Dividing Spine separating Sky-Bridge & Turbine Bay from RED Crucible Core
        ((1536, -1408), (1664, 768), 448, 768, "BRICK/WALL028", "CONCRETE/CONCRETEWALL013B", "spine_east_foundry"),
        # South & North Collar Masonry embedding RED Kiln Spawn flush into SE Bastion
        ((1536, -2176), (1920, -2048), 320, 544, "BRICK/WALL028", "CONCRETE/CONCRETEWALL013B", "collar_red_kiln_s"),
        ((1536, -1504), (1920, -1408), 384, 672, "BRICK/WALL028", "CONCRETE/CONCRETEWALL013B", "collar_red_kiln_n"),
        # Solid masonry west of RED Finale Spawn (X=1920..2144, Y=-2176..-1408) & east collar (X=2720..2816)
        ((1920, -2176), (2144, -1408), 448, 768, "BRICK/WALL029", "CONCRETE/CONCRETEWALL013B", "bastion_se_west_core"),
        ((2720, -2176), (2816, -1760), 448, 768, "BRICK/WALL029", "CONCRETE/CONCRETEWALL013B", "bastion_se_east_wall"),
    ):
        m.add_box((spine_mins_xy[0], spine_mins_xy[1], 0), (spine_maxs_xy[0], spine_maxs_xy[1], z_mid), material=low_mat, label=f"{spine_lbl}_low")
        m.add_box(
            (spine_mins_xy[0], spine_mins_xy[1], z_mid),
            (spine_maxs_xy[0], spine_maxs_xy[1], z_top),
            material=high_mat,
            face_materials={"top": "CONCRETE/CONCRETEFLOOR007"},
            label=f"{spine_lbl}_high",
        )

    # OBLIQUE FACETED INDUSTRIAL TOWERS, BASTION SPURS & DOMINANT TALL BLAST-FURNACE STACK (Z=1440!)
    for poly, pz0, pz1, pmat, ptmat, plbl in (
        # Oblique industrial skyline spires crowning West Massif & Central Spine (multi-height skyline Z=704..1088!)
        ([(-2880, -480), (-2240, -448), (-2112, -128), (-2496, 64), (-2880, -128)], 704, 1024, "CONCRETE/CONCRETEWALL013B", "METAL/METALROOF005A", "oblique_west_peak_s"),
        ([(-2880, 128), (-2304, 64), (-2112, 704), (-2432, 1344), (-2880, 1216)], 704, 1088, "METAL/WALL014D_HARBOR", "METAL/IMETAL005", "oblique_west_peak_n"),
        ([(-896, -448), (-256, -480), (-160, -64), (-448, 96), (-864, 32)], 608, 864, "CONCRETE/CONCRETEWALL013B", "METAL/METALROOF005A", "oblique_central_ridge"),
        # Angled masonry furnace headhouse crowning Central-East Spine (visible landmark from CP 1, CP 2 & CP 3!)
        ([(-64, -448), (448, -448), (576, -256), (576, 64), (384, 96), (-64, 64)], 768, 1040, "BRICK/WALL028", "METAL/METALROOF005A", "oblique_central_furnace_tower"),
        # Beveled industrial smelter headhouse atop West-North Mesa (adjusted clear of carved West Turbine Wing X=-1920..-1408!)
        ([(-2016, 320), (-1472, 320), (-1472, 720), (-2016, 720)], 832, 1056, "METAL/WALL014D_HARBOR", "METAL/IMETAL005", "oblique_nw_smelter_tower"),
        # Angled masonry parapet cap along East Foundry Dividing Spine (sealed full Y=-1408..768 for Zone 2 <-> Zone 4 VIS!)
        ([(1544, -1408), (1656, -1408), (1656, 768), (1544, 768)], 768, 912, "BRICK/WALL029", "METAL/METALROOF005A", "oblique_east_spine_crown"),
        # Oblique RED Crucible Blast-Furnace Bastion Tower crowning SE corner
        ([(1984, -2112), (2752, -2112), (2784, -1664), (2560, -1472), (1984, -1472)], 768, 1024, "BRICK/WALL029", "METAL/METALROOF005A", "oblique_se_bastion_tower"),
    ):
        m.vmf.add_world_brush(make_prism_brush(poly, pz0, pz1, side_mat=pmat, top_mat=ptmat, label=plbl))

    # DOMINANT TALL CENTRAL BLAST-FURNACE SMOKESTACK (Map-wide vertical architectural anchor, Z=1040..1440!)
    # Stepped octagonal refractory-brick shaft with steel tension bands & glowing exhaust crown (framed by Welcome Camera!)
    _stack_cx, _stack_cy = 224.0, -192.0
    for st_r, st_z0, st_z1, st_mat, st_lbl in (
        (132.0, 1040.0, 1184.0, "BRICK/WALL029", "hero_furnace_stack_base"),
        (108.0, 1184.0, 1328.0, "BRICK/BRICKWALL002B", "hero_furnace_stack_mid"),
        (86.0, 1328.0, 1440.0, "BRICK/WALL029", "hero_furnace_stack_top"),
    ):
        st_poly = [
            (_stack_cx + st_r * math.cos(math.radians(a + 22.5)), _stack_cy + st_r * math.sin(math.radians(a + 22.5)))
            for a in range(0, 360, 45)
        ]
        detail.append(make_prism_brush(st_poly, st_z0, st_z1, side_mat=st_mat, top_mat="METAL/IBEAM001", label=st_lbl))
    for band_r, band_z, b_lbl in ((138.0, 1172.0, "band1"), (114.0, 1316.0, "band2"), (94.0, 1416.0, "band3")):
        b_poly = [
            (_stack_cx + band_r * math.cos(math.radians(a + 22.5)), _stack_cy + band_r * math.sin(math.radians(a + 22.5)))
            for a in range(0, 360, 45)
        ]
        detail.append(make_prism_brush(b_poly, band_z, band_z + 20.0, side_mat="METAL/IBEAM001", top_mat="METAL/METALTRIM02", label=f"hero_stack_{b_lbl}"))
    m.add_light_glow((_stack_cx, _stack_cy, 1456.0), color="255 155 64", scale=0.85)
    # Stepped Boiler Headhouse Monitor beside the Central Furnace Stack (Z=1040..1152)
    _add_sawtooth_roof(detail, -48, -416, 416, -24, 1040, bays=3, tooth_height=80, axis="x", wall_mat="BRICK/WALL028", label="central_furnace_monitor")

    # OPAQUE EAST-KILN MASONRY SEPARATOR atop RED Kiln Spawn (strictly between south/north collars & above gable -> 0 Z-fighting!)
    # Natural VVIS blocking comes from solid opaque spines, ridges & roofed halls (ZERO interior low-Z TOOLSSKYBOX curtains!)
    m.add_box((1536, -2048, 480), (1664, -1504, 672), material="BRICK/WALL029", face_materials={"top": "METAL/METALROOF005A"}, label="z2_z4_red_kiln_vis_wall")

    # ==================================================================
    # IN-PLAY DISPLACEMENT HEIGHT HELPERS (Defined early so props/pickups snap to exact terrain Z!)
    # 9 sewn playable & gorge sheets + 14 vertical rock cliff sheets -> >= 14% visible sculpted terrain, <= 15% flat cliffs!
    # ==================================================================
    def _smooth_feather(x: float, y: float, x0: float, y0: float, x1: float, y1: float, fw: float = 0.14) -> float:
        tx = min((x - x0) / max(1e-3, x1 - x0), (x1 - x) / max(1e-3, x1 - x0))
        ty = min((y - y0) / max(1e-3, y1 - y0), (y1 - y) / max(1e-3, y1 - y0))
        ex = min(1.0, max(0.0, tx / fw))
        ey = min(1.0, max(0.0, ty / fw))
        return (ex * ex * (3.0 - 2.0 * ex)) * (ey * ey * (3.0 - 2.0 * ey))

    def _dist_seg_2d(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
        vx, vy = bx - ax, by - ay
        l2 = vx * vx + vy * vy
        t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / max(1e-6, l2)))
        return math.hypot(px - (ax + t * vx), py - (ay + t * vy))

    def _disp_sw_courtyard_h(x: float, y: float) -> float:
        # Keep SW ramp (-2720..-2528, -1408..-1216) flat
        if x < -2496.0 and y < -1184.0:
            return 0.0
        return 22.0 + 16.0 * math.sin((x + 2400.0) * 0.009) * math.cos((y + 980.0) * 0.010)

    def _disp_west_bay_h(x: float, y: float) -> float:
        # Keep z1_west_bay_ramp footprint (-1888..-1568, -1024..-896) completely flat (0.0)
        if x < -1520.0 and -1072.0 <= y <= -848.0:
            return 0.0
        return 20.0 + 14.0 * math.sin((x + 1650.0) * 0.010) * math.cos((y + 960.0) * 0.010)

    def _disp_z1_south_yard_h(x: float, y: float) -> float:
        # Feather smoothly to 0.0 along the Zone 1 diagonal cart corridor (-1792,-1920)->(-1344,-1920)->(-832,-1088)
        d_tr = min(
            _dist_seg_2d(x, y, -1792.0, -1920.0, -1344.0, -1920.0),
            _dist_seg_2d(x, y, -1344.0, -1920.0, -832.0, -1088.0),
        )
        if d_tr < 120.0:
            return 0.0
        blend = min(1.0, (d_tr - 120.0) / 96.0)
        return blend * (20.0 + 14.0 * math.sin((x + 1280.0) * 0.010) * math.cos((y + 1850.0) * 0.012))

    def _disp_z1_se_bank_h(x: float, y: float) -> float:
        return 22.0 + 16.0 * math.sin((x + 288.0) * 0.012) * math.cos((y + 1392.0) * 0.016)

    def _disp_z2_kiln_apron_h(x: float, y: float) -> float:
        # Feather smoothly to 0.0 near wide Kiln U-turn arc (center 1100,-1584 R=244 -> south apex 1100,-1828) & Kiln Mill
        if x < 752.0 and y > -1960.0:
            return 0.0
        d_tr = abs(math.hypot(x - 1100.0, y + 1584.0) - 244.0)
        if d_tr < 120.0:
            return 0.0
        blend = min(1.0, (d_tr - 120.0) / 80.0)
        return blend * (18.0 + 14.0 * math.sin((x - 960.0) * 0.008) * math.cos((y + 2064.0) * 0.018))

    def _disp_z2_ravine_h(x: float, y: float) -> float:
        # Keep Steam Pump House pier (864..1024, -544..-384) and bridge supports flush
        if 832.0 <= x <= 1056.0 and -576.0 <= y <= -352.0:
            return 0.0
        return 24.0 + 18.0 * math.sin((x - 1184.0) * 0.009) * math.cos((y + 544.0) * 0.010)

    def _disp_z4_east_yard_h(x: float, y: float) -> float:
        # Keep north annex doorway apron (2464..2720, 768..896) gentle & clear
        if y < 912.0:
            return 0.0
        return 24.0 + 16.0 * math.sin((x - 2592.0) * 0.012) * math.cos((y - 1200.0) * 0.009)

    def _inplay_disp_z(x: float, y: float, default_z: float) -> float:
        sheets = (
            (-2784.0, -1408.0, -2048.0, -544.0, 2.0, _disp_sw_courtyard_h),
            (-1888.0, -1408.0, -1408.0, -544.0, 2.0, _disp_west_bay_h),
            (-1728.0, -2144.0, -896.0, -1536.0, 2.0, _disp_z1_south_yard_h),
            (-576.0, -1536.0, 0.0, -1248.0, 2.0, _disp_z1_se_bank_h),
            (416.0, -2144.0, 1536.0, -1920.0, 160.0, _disp_z2_kiln_apron_h),
            (832.0, -896.0, 1504.0, -192.0, 2.0, _disp_z2_ravine_h),
            (2368.0, 768.0, 2784.0, 1568.0, 320.0, _disp_z4_east_yard_h),
        )
        for sx0, sy0, sx1, sy1, z_base, fn in sheets:
            if sx0 <= x <= sx1 and sy0 <= y <= sy1:
                return round(z_base + fn(x, y) * _smooth_feather(x, y, sx0, sy0, sx1, sy1, 0.14), 1)
        return default_z

    # ==================================================================
    # ZONE 1: BLU IRON-ORE DISPATCH DECK (Z=64 -> 0) -> DIAGONAL ORE YARD -> WIDENED GATEHOUSE -> CP 1
    # ==================================================================
    # Elevated BLU Iron-Ore Dispatch Deck (Z=64) descending smoothly (1:6 + 1:12 foot easing) into Z=2 Ore-Crusher Yard!
    # Split cleanly around `z1_north_exit_ramp` (X=-2432..-2048, Y=-1552..-1408) and `z1_ore_shed_ramp` (Y=-1664..-1552)!
    m.add_box((-2944, -2176, 0), (-2176, -1664, 64), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z1_blu_dispatch_deck")
    m.add_box((-2944, -1664, 0), (-2432, -1408, 64), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z1_blu_dispatch_deck_n")
    m.add_box((-2432, -1664, 0), (-2048, -1552, 2), material="CONCRETE/CONCRETEFLOOR007", label="z1_ore_shed_ramp_apron")
    m.add_box((-2176, -2176, 0), (-1856, -1664, 12), material="CONCRETE/CONCRETEFLOOR007", label="z1_dispatch_ramp_sub")
    m.add_ramp((-2176, -2176, 12), (-1856, -1664, 64), ascend_toward="-x", material="CONCRETE/CONCRETEFLOOR007", slope_material="METAL/METALFLOOR001A", label="z1_dispatch_ramp")
    m.add_box((-1856, -2176, 0), (-1824, -1664, 2), material="CONCRETE/CONCRETEFLOOR007", label="z1_dispatch_ease_sub_w")
    m.add_box((-1824, -2096, 0), (-1728, -1744, 2), material="CONCRETE/CONCRETEFLOOR007", label="z1_dispatch_ease_sub")
    m.add_box((-1824, -1744, 0), (-1728, -1664, 2), material="CONCRETE/CONCRETEFLOOR007", label="z1_dispatch_ease_sub_n")
    m.add_ramp((-1856, -2096, 2), (-1728, -1744, 12), ascend_toward="-x", material="CONCRETE/CONCRETEFLOOR007", slope_material="METAL/METALFLOOR001A", label="z1_dispatch_ease")
    # Gentle north flank descent from BLU North Exit Tunnel (Z=64 -> 2, 384 HU run = 1:6, Y=-1552..-1408 clear of Ore Shed Ramp!)
    m.add_box((-2432, -1552, 0), (-2048, -1408, 2), material="CONCRETE/CONCRETEFLOOR007", label="z1_north_exit_ramp_sub")
    m.add_ramp((-2432, -1552, 2), (-2048, -1408, 64), ascend_toward="-x", material="CONCRETE/CONCRETEFLOOR007", label="z1_north_exit_ramp")
    # Main Z=2 Ore Yard Apron (carved cleanly with ZERO overlap under Zone 1 disp sheets, South Slag Ridge, Bunker Ramp & NE Abutment!)
    m.add_box((-1792, -1664, 0), (-1728, -1408, 2), material="CONCRETE/CONCRETEFLOOR007", label="z1_yard_apron_sw_ease_n")
    m.add_box((-1728, -1536, 0), (-1408, -1408, 2), material="CONCRETE/CONCRETEFLOOR007", label="z1_yard_apron_sw_w")
    m.add_box((-1728, -2176, 0), (-896, -2144, 2), material="CONCRETE/CONCRETEFLOOR007", label="z1_yard_apron_south_lip")
    m.add_box((-896, -1760, 0), (-448, -1536, 2), material="CONCRETE/CONCRETEFLOOR007", label="z1_yard_apron_se_s")
    m.add_box((-896, -1536, 0), (-576, -1248, 2), material="CONCRETE/CONCRETEFLOOR007", label="z1_yard_apron_se_w")
    m.add_box((-1408, -1536, 0), (-896, -512, 2), material="CONCRETE/CONCRETEFLOOR007", label="z1_yard_apron_nw")
    m.add_box((-896, -1248, 0), (-256, -512, 2), material="CONCRETE/CONCRETEFLOOR007", label="z1_yard_apron_ne")
    m.add_box((-256, -1248, 0), (-64, -768, 2), material="CONCRETE/CONCRETEFLOOR007", label="z1_yard_apron_ne_s")
    m.add_box((-64, -896, 0), (0, -768, 2), material="CONCRETE/CONCRETEFLOOR007", label="z1_yard_apron_ne_strip")
    m.add_box((-2048, -1664, 0), (-1792, -1408, 2), material="CONCRETE/CONCRETEFLOOR007", label="z1_nw_yard_apron")
    # Flat concrete border under west catwalk; X=-1888..-1408 & -2784..-2048 are carved open for huge Ore-Quarry disp sheets!
    m.add_box((-2048, -1408, 0), (-1888, -544, 2), material="CONCRETE/CONCRETEFLOOR007", label="z1_west_loading_bay_strip")
    m.add_box((-2816, -544, 0), (-2784, -512, 2), material="CONCRETE/CONCRETEFLOOR007", label="z1_sw_ore_quarry_west_edge")
    m.add_box((-2784, -544, 0), (-1408, -512, 2), material="CONCRETE/CONCRETEFLOOR007", label="z1_sw_ore_quarry_north_edge")
    m.add_ramp((-2720, -1408, 2), (-2528, -1216, 64), ascend_toward="-y", material="CONCRETE/CONCRETEFLOOR007", label="z1_sw_courtyard_ramp")
    _add_light_spot(m, (-2432, -960, 260), pitch=-80, color="210 232 255 320")
    # Elevated BLU Ore-Transfer Gantry connecting Ore-Prep Roof (Z=160) across the West Loading Bay & Expanded Ore Quarry!
    m.add_box((-2048, -1408, 144), (-1888, -896, 160), material="METAL/IBEAM001", face_materials={"top": "METAL/METALFLOOR001A"}, label="z1_west_bay_catwalk")
    m.add_box((-2752, -1056, 144), (-2048, -896, 160), material="METAL/IBEAM001", face_materials={"top": "METAL/METALFLOOR001A"}, label="z1_sw_courtyard_catwalk")
    m.add_ramp((-1888, -1024, 2), (-1568, -896, 160), ascend_toward="-x", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="z1_west_bay_ramp")
    _add_stair_stringers(detail, (-1888, -1024, 2), (-1568, -896, 160), ascend_toward="-x", label="z1_wbay_trim")
    # Overhead Steel-Trussed Brick & Glazed Coal-Conveyor Bridge spanning south yard (Z=176..384: leaves 174-HU open arch below!)
    m.add_box((-672, -1856, 176), (-576, -1536, 384), material="BRICK/BRICKWALL002B", face_materials={"top": "METAL/METALROOF005A"}, label="z1_south_conveyor_bridge")
    _add_gable_roof(m, -672, -1856, -576, -1536, 384, 40, ridge_axis="y", wall_mat="METAL/WALL011D", roof_mat="METAL/METALROOF005A", overhang=8, detail=detail, label="z1_south_conv_gable")
    detail.append(Brush.box((-684, -1824, 224), (-672, -1568, 320), material="METAL/IBEAM001", face_materials={"west": "glass/glasswindow001a"}, label="z1_south_conv_win_w"))
    detail.append(Brush.box((-576, -1824, 224), (-564, -1568, 320), material="METAL/IBEAM001", face_materials={"east": "glass/glasswindow001a"}, label="z1_south_conv_win_e"))
    detail.append(Brush.box((-684, -1840, 168), (-564, -1552, 192), material="METAL/IBEAM001", label="z1_south_conv_girder"))

    # INITIAL BLU SPAWN — DUAL INDEPENDENTLY SCREENED EXITS (+X Main Yard & +Y North Ore Tunnel!)
    # 12 spawns on a 3x4 (>=72 HU) grid! Locked for 30s RED setup -> BOTH doors unlock & open!
    blu_yard_room = _add_dual_exit_spawn_room(
        m,
        "blu",
        mins=(-2912, -2144, 64),
        maxs=(-2592, -1664, 304),
        exits=[
            {"face": "+x", "center": -1920.0, "width": 224.0, "height": 176.0},
            {"face": "+y", "center": -2752.0, "width": 160.0, "height": 160.0},
        ],
        wall_material="METAL/WALL014B_HARBOR",
        floor_material="CONCRETE/CONCRETEFLOOR007",
        ceiling_material="METAL/IBEAM001",
        name_prefix="blu_spawn_yard",
        start_disabled=False,
        door_start_disabled=True,
        spawn_grid=(3, 4),
        spawn_yaw=0.0,
        locker_pos=(-2872.0, -1904.0, 64.0, 0.0),
    )
    _add_gable_roof(
        m, -2944, -2176, -2560, -1632, 336, 72,
        ridge_axis="y", wall_mat="METAL/WALL014B_HARBOR", roof_mat="METAL/IMETAL005",
        overhang=12, detail=detail, label="blu_spawn_gable",
    )
    # Screened North Ore-Tunnel Vestibule outside BLU Exit 2 (+Y at X=-2752, Y=-1632)
    m.add_box((-2944, -1632, 64), (-2912, -1408, 272), material="METAL/WALL014D_HARBOR", label="blu_exit2_west")
    m.add_box((-2944, -1632, 272), (-2432, -1408, 304), material="METAL/IMETAL005", label="blu_exit2_roof")
    m.add_box((-2560, -1632, 64), (-2432, -1600, 272), material="METAL/WALL014B_HARBOR", label="blu_exit2_screen")
    m.add_light((-2688, -1520, 244), color="215 235 255 320")
    m.add_prop("models/props_trainyard/awning001.mdl", (-2556, -1920, 328), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/chimney006.mdl", (-2816, -1760, 340), angles=(0, 0, 0))
    m.add_prop("models/props_2fort/chimney001.mdl", (-2816, -2048, 340), angles=(0, 0, 0))
    m.add_prop("models/props_lights/lamp001.mdl", (-2558, -1776, 288), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_lights/lamp001.mdl", (-2558, -2064, 288), angles=(0, 0, 0), solid=0)

    # FIX #1 (ASTRA): L-SHAPED BLU ORE-PROCESSING BUILDING, RECESSED LOADING DOCK & CRUSHER DIVIDER PIER
    # Completely destroys the 3,287-HU opening diagonal sightline (-2432,-1920,68) -> (832,-1565,228)!
    # North Wing with walkable roof deck (Z=160) & <=1:2 west ramp (320 run / 158 rise = 26.2 deg!)
    _add_walkable_building(
        m,
        -2048, -1728, -1408, -1472, 2, 144,
        wall_mat="COALMINES/BLUE_WALL1_MIDDLE",
        roof_mat="METAL/METALFLOOR001A",
        door_sides=("south", "east", "north"),
        door_width=128,
        door_height=120,
        roof_deck=True,
        roof_overhang=0.0,
        light_color="215 235 255 340",
        detail=detail,
        label="z1_ore_prep_shed",
    )
    m.add_ramp(
        (-2368, -1664, 2), (-2048, -1552, 160),
        ascend_toward="+x", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A",
        label="z1_ore_shed_ramp",
    )
    # Stepped Boiler Cupola & Clerestory Monitor crowning Ore-Prep Shed west roof (breaks flat-box massing!)
    detail.append(Brush.box((-2032, -1712, 160), (-1840, -1488, 256), material="METAL/WALL014B_HARBOR", face_materials={"top": "METAL/IMETAL005"}, label="z1_ore_shed_cupola"))
    _add_sawtooth_roof(detail, -2032, -1712, -1840, -1488, 256, bays=2, tooth_height=48, axis="x", wall_mat="METAL/WALL014B_HARBOR", label="z1_ore_cupola_monitor")
    # L-Shaped South-East Loading Dock Extension (flush against south wall Y=-1728 of Ore-Prep Shed -> 0 Z-fighting!)
    m.add_box((-1600, -1744, 2), (-1408, -1728, 304), material="COALMINES/BLUE_WALL1_MIDDLE", label="z1_loading_dock_wing")
    _add_beveled_buttress(detail, -1616, -1760, -1568, -1728, 2, 304, mat="CONCRETE/CONCRETEWALL013", label="z1_dock_pier_w")
    _add_beveled_buttress(detail, -1424, -1760, -1376, -1728, 2, 304, mat="CONCRETE/CONCRETEWALL013", label="z1_dock_pier_e")
    # Slimmed oblique loading bay wall along south rim (Y=-2176..-2112 -> 368 HU clear cart corridor!)
    m.vmf.add_world_brush(
        make_prism_brush(
            [(-1568, -2176), (-1312, -2176), (-1344, -2112), (-1520, -2112)],
            2, 288, side_mat="CONCRETE/CONCRETEWALL013", top_mat="METAL/IMETAL005", label="z1_south_loading_baffle",
        )
    )

    # Mid-Yard Ore-Conveyor Overpass framing the initial descent & carrying overhead ore hopper (widened 352 HU!)
    m.add_wall_with_opening(
        (-1824, -2176, 2), (-1728, -1728, 352),
        axis="y", opening_center=-1920, opening_width=352, opening_height=256,
        material="METAL/WALL014B_HARBOR", label="z1_ore_overpass",
    )
    detail.append(Brush.box((-1840, -2104, 256), (-1712, -1736, 284), material="METAL/IBEAM001", label="z1_overpass_lintel"))
    _add_steel_truss_span(detail, -1824, -2176, -1728, -1728, 352, 432, axis="y", panels=4, label="z1_overpass_truss")
    m.add_prop("models/props_harbor/hopper_harbor.mdl", (-1776, -1920, 775), angles=(0, 0, 0), solid=0)

    # Zone 1 Bend Control Boiler House framing the diagonal Ore Yard sweep (stepped clerestory monitor!)
    _add_walkable_building(
        m,
        -1408, -1472, -1280, -1184, 2, 192,
        wall_mat="COALMINES/BLUE_WALL1_MIDDLE",
        roof_mat="METAL/IMETAL005",
        door_sides=("north", "south"),
        door_width=96,
        door_height=128,
        gable_height=48,
        gable_axis="y",
        light_color="220 238 255 220",
        detail=detail,
        label="z1_bend_house",
    )
    detail.append(Brush.box((-1384, -1440, 224), (-1304, -1216, 272), material="METAL/WALL014B_HARBOR", face_materials={"west": "glass/glasswindow001a", "east": "glass/glasswindow001a", "top": "METAL/IMETAL005"}, label="z1_bend_clerestory"))

    # North Ore-Sorting Flank Gallery (true 90-deg perpendicular flank bypassing CP 1 Gatehouse)
    m.add_box((-1024, -800, 2), (-384, -768, 288), material="METAL/WALL014B_HARBOR", label="z1_north_flank_divider")
    m.add_box((-1280, -768, 256), (-256, -512, 288), material="METAL/IBEAM001", face_materials={"top": "METAL/IMETAL005"}, label="z1_north_flank_roof")
    _add_sawtooth_roof(detail, -1280, -768, -256, -512, 288, bays=4, tooth_height=56, axis="x", wall_mat="METAL/WALL014B_HARBOR", label="z1_flank_sawtooth")
    _add_light_spot(m, (-960, -640, 244), pitch=-80, color="215 235 255 300")
    _add_light_spot(m, (-576, -640, 244), pitch=-80, color="255 215 160 300")

    # CP 1 Heavy Steel Gatehouse Choke (X=-704..-576, Y=-1536..-800, raised 352x320 portal -> 100% clear CP 1 sign!)
    m.add_wall_with_opening(
        (-704, -1536, 2), (-576, -800, 400),
        axis="y", opening_center=-1088, opening_width=352, opening_height=320,
        material="CONCRETE/CONCRETEWALL013B", label="cp1_gatehouse_wall",
    )
    detail.append(Brush.box((-720, -1272, 320), (-560, -904, 348), material="METAL/IBEAM001", label="cp1_gatehouse_lintel"))
    _add_gable_roof(
        m, -704, -1536, -576, -800, 400, 64,
        ridge_axis="y", wall_mat="CONCRETE/CONCRETEWALL013B", roof_mat="METAL/IMETAL005",
        overhang=16, detail=detail, label="cp1_gatehouse_gable",
    )
    # Clerestory roof monitor ridge crowning CP 1 Gatehouse
    detail.append(Brush.box((-672, -1424, 448), (-608, -912, 504), material="METAL/WALL011D", face_materials={"west": "glass/glasswindow001a", "east": "glass/glasswindow001a", "top": "METAL/IMETAL005"}, label="cp1_gatehouse_clerestory"))
    _add_beveled_buttress(detail, -736, -1304, -704, -1264, 2, 400, label="cp1_buttress_sw")
    _add_beveled_buttress(detail, -736, -912, -704, -872, 2, 400, label="cp1_buttress_nw")
    # CP 1 Prominent Sign mounted flush on west face of Gatehouse header (4 HU from solid wall -> 0 float!)
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (-708, -1088, 360), angles=(0, 180, 0), solid=0, skin=0)
    _add_cp_number_plaque(detail, -708, -960, 272, facing="-x", num_mat="signs/number_01", label="cp1_plaque")
    _add_light_spot(m, (-736, -1088, 248), pitch=-65, yaw=0, color="225 235 250 320")
    # CP 1 Landmark Ore Hopper & South Blast Baffle
    detail.append(Brush.box((-320, -864, 2), (-192, -768, 256), material="METAL/IBEAM001", label="cp1_hopper_pier"))
    m.add_prop("models/props_harbor/hopper_harbor.mdl", (-256, -768, 598), angles=(0, 90, 0), solid=0)

    # South Ore-Bunker Flank Ramp (Z=2 -> 160, 448x158 = 19.4 deg, starts at Y=-1760 clear of Slag Ridge cliff!)
    m.add_box((-448, -1760, 0), (0, -1536, 2), material="CONCRETE/CONCRETEFLOOR007", label="z1_south_bunker_ramp_sub")
    m.add_ramp((-448, -1760, 2), (0, -1536, 160), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR007", label="z1_south_bunker_ramp")
    detail.append(Brush.box((-448, -1536, 0), (0, -1504, 176), material="CONCRETE/CONCRETEWALL009", label="z1_south_ramp_curb"))

    # ==================================================================
    # ZONE 2: WIDENED 384-HU SMOOTH-EASED RAMP -> SW KILN BOILER HOUSE -> DIAGONAL KILN SWEEP
    # -> OVERHEAD ORE-CONVEYOR BRIDGE -> WIDENED 384-HU SKY-BRIDGE -> CP 2 "Molten Sky-Bridge" (1344, -128, 208)
    # ==================================================================
    # 1:8 vertical easing wedge at Ramp 1 foot (-64..64, Z=2->18) + 1:4.06 main ramp (64..640, Z=18->160) -> ZERO cart grade contact!
    m.add_box((-64, -1280, 0), (64, -896, 2), material="CONCRETE/CONCRETEFLOOR007", label="ramp1_ease_sub")
    m.add_ramp((-64, -1280, 2), (64, -896, 18), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR007", slope_material="METAL/METALFLOOR001A", label="ramp1_ease")
    m.add_box((64, -1280, 0), (640, -896, 18), material="CONCRETE/CONCRETEWALL009", label="ramp1_main_sub")
    m.add_ramp((64, -1280, 18), (640, -896, 160), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR007", slope_material="METAL/METALFLOOR001A", label="ramp1_main")
    m.add_box((0, -1312, 0), (640, -1280, 184), material="METAL/IBEAM001", face_materials={"top": "METAL/METALTRIM02"}, label="ramp1_curb_south")
    m.add_box((0, -896, 0), (640, -864, 184), material="METAL/IBEAM001", face_materials={"top": "METAL/METALTRIM02"}, label="ramp1_curb_north")

    # Ramp-1 Crest Kiln Portal Arch (X=640..736, Y=-1280..-896, widened 352x256 portal!)
    m.add_wall_with_opening(
        (640, -1280, 160), (736, -896, 480),
        axis="y", opening_center=-1088, opening_width=352, opening_height=256,
        material="BRICK/BRICKWALL002B", label="ramp1_crest_portal",
    )
    detail.append(Brush.box((624, -1272, 412), (752, -904, 440), material="METAL/IBEAM001", label="ramp1_crest_lintel"))

    # Ramp-1 South Retaining Pier (raised to Z=512 for Zone 1 <-> Zone 2 VIS separation!) + L-Shaped Z=2 Lower Ore-Chute Culvert
    m.add_box((0, -1504, 0), (1120, -1312, 2), material="CONCRETE/CONCRETEFLOOR007", label="z2_ore_chute_floor_ew")
    m.add_box((896, -1312, 0), (1120, -896, 2), material="CONCRETE/CONCRETEFLOOR007", label="z2_ore_chute_floor_ns")
    m.add_box((0, -1536, 144), (576, -1312, 512), material="CONCRETE/CONCRETEWALL011A", face_materials={"top": "METAL/METALROOF005A"}, label="z2_ramp1_divider_pier")
    m.add_box((0, -1536, 0), (640, -1504, 144), material="CONCRETE/CONCRETEWALL011A", label="z2_ore_chute_south_wall")
    m.add_box((576, -1536, 144), (640, -1504, 160), material="CONCRETE/CONCRETEWALL011A", label="z2_ore_chute_south_wall_cap")
    m.add_box((576, -1504, 144), (1120, -1280, 160), material="METAL/IBEAM001", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z2_ore_chute_roof_ew")
    m.add_box((896, -1280, 144), (1120, -896, 160), material="METAL/IBEAM001", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z2_ore_chute_roof_ns")
    _add_light_spot(m, (192, -1392, 134), pitch=-85, color="195 225 255 420")
    _add_light_spot(m, (576, -1392, 134), pitch=-85, color="195 225 255 420")
    _add_light_spot(m, (1008, -1392, 134), pitch=-85, color="195 225 255 440")
    _add_light_spot(m, (1008, -1088, 134), pitch=-85, color="195 225 255 420")
    m.add_pickup("ammo_medium", (1008, -1392, 10))
    _add_recessed_furnace_mouth(m, detail, 288, -1536, 160, facing="-y", width=160, height=144, label="z2_kiln_furnace_s")

    # South Kiln Terrace & Main Kiln Yard Plateau (Z=160, carved cleanly around BLU Kiln Spawn floor, Culvert & Kiln Disp Sheet!)
    m.add_box((0, -2176, 0), (32, -1696, 160), material="CONCRETE/CONCRETEWALL009", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z2_south_kiln_terrace_w_strip")
    m.add_box((32, -2176, 0), (416, -1696, 128), material="CONCRETE/CONCRETEWALL009", label="z2_south_kiln_terrace_sub")
    m.add_box((0, -1696, 0), (416, -1536, 160), material="CONCRETE/CONCRETEWALL009", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z2_south_kiln_terrace_w")
    m.add_box((416, -1920, 0), (640, -1536, 160), material="CONCRETE/CONCRETEWALL009", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z2_south_kiln_terrace_e")
    m.add_box((640, -1920, 0), (1536, -1504, 160), material="CONCRETE/CONCRETEWALL009", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z2_kiln_yard_plateau_s")
    # Sealed sub-foundation under Kiln Gravel Displacement Sheet #5 (416..1536, -2144..-1920, Z=144..160 -> 0% buried!)
    m.add_box((416, -2176, 0), (1536, -1920, 144), material="CONCRETE/CONCRETEWALL009", label="z2_kiln_disp_subfloor")
    m.add_box((416, -2176, 144), (1536, -2144, 160), material="CONCRETE/CONCRETEFLOOR007", label="z2_kiln_south_lip")
    m.add_box((640, -1280, 0), (896, -896, 160), material="CONCRETE/CONCRETEWALL009", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z2_kiln_yard_plateau_nw")
    m.add_box((1120, -1504, 0), (1536, -896, 160), material="CONCRETE/CONCRETEWALL009", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="z2_kiln_yard_plateau_e")

    # BLU Forward Spawn 1 (unlocks on CP 2 cap, disabling BLU Yard Spawn!) — 3x4 >=72 HU spawn grid!
    m.add_box((0, -2176, 160), (32, -1696, 416), material="CONCRETE/CONCRETEWALL011A", label="blu_kiln_west_collar")
    blu_kiln_room = m.add_spawn_room(
        "blu",
        mins=(64, -2144, 160),
        maxs=(384, -1728, 384),
        exit_face="+x",
        exit_width=192,
        exit_height=160,
        wall_material="METAL/WALL014B_HARBOR",
        floor_material="CONCRETE/CONCRETEFLOOR007",
        ceiling_material="METAL/IBEAM001",
        spawn_count=12,
        include_door=True,
        start_disabled=True,
        name_prefix="blu_spawn_kiln",
    )
    _replace_spawn_grid(m, blu_kiln_room["spawns"], "blu", 132, -2076, 316, -1824, 160, yaw=0.0, cols=3, rows=4, start_disabled=True)
    _add_gable_roof(m, 32, -2176, 416, -1696, 416, 64, ridge_axis="y", wall_mat="METAL/WALL014B_HARBOR", roof_mat="METAL/IMETAL005", overhang=12, detail=detail, label="blu_kiln_gable")
    # Overhead South Kiln Ore-Conveyor Bridge linking BLU Kiln Spawn to Ramp-1 Divider Pier (upgraded truss + gable monitor!)
    m.add_box((192, -1712, 368), (320, -1520, 512), material="BRICK/BRICKWALL002B", face_materials={"top": "METAL/METALROOF005A"}, label="z2_south_kiln_conveyor_bridge")
    _add_gable_roof(m, 192, -1712, 320, -1520, 512, 40, ridge_axis="y", wall_mat="BRICK/WALL028", roof_mat="METAL/METALROOF005A", overhang=8, detail=detail, label="z2_south_kiln_conv_gable")
    detail.append(Brush.box((184, -1696, 360), (328, -1536, 384), material="METAL/IBEAM001", label="z2_south_kiln_conv_girder"))
    # NEW Overhead Kiln-Yard Ore-Conveyor Bridge spanning East-West across Zone 2 (X=640..1536, Y=-1536..-1408, Z=416..528 -> 256 HU clear headroom, slashes PVS!)
    m.add_box((640, -1536, 416), (1536, -1408, 528), material="METAL/WALL011D", face_materials={"top": "METAL/METALROOF005A", "bottom": "METAL/IBEAM001"}, label="z2_kiln_yard_conveyor_bridge")
    _add_sawtooth_roof(detail, 640, -1536, 1536, -1408, 528, bays=4, tooth_height=48, axis="x", wall_mat="BRICK/WALL028", label="z2_kiln_conv_sawtooth")
    detail.append(Brush.box((640, -1544, 404), (1536, -1400, 424), material="METAL/IBEAM001", label="z2_kiln_conv_girder"))
    detail.append(Brush.box((688, -1548, 444), (1488, -1536, 504), material="METAL/IBEAM001", face_materials={"south": "glass/glasswindow001a"}, label="z2_kiln_conv_win_s"))
    detail.append(Brush.box((688, -1408, 444), (1488, -1396, 504), material="METAL/IBEAM001", face_materials={"north": "glass/glasswindow001a"}, label="z2_kiln_conv_win_n"))
    m.add_prop("models/props_trainyard/awning001.mdl", (420, -1936, 336), angles=(0, 0, 0), solid=0)

    # RED Forward Spawn 1 (Active at start for CP 1; disables on CP 1 cap!) — 3x4 >=72 HU spawn grid!
    # Foundation stops at Z=128 flush under `red_spawn_kiln_floor` (Z=128..160 -> 0 Z-fighting!)
    m.add_box((1536, -2048, 0), (1920, -1504, 128), material="BRICK/WALL028", label="red_kiln_foundation")
    red_kiln_room = m.add_spawn_room(
        "red",
        mins=(1568, -2016, 160),
        maxs=(1888, -1536, 384),
        exit_face="-x",
        exit_width=224,
        exit_height=168,
        wall_material="BRICK/WALL028",
        floor_material="CONCRETE/CONCRETEFLOOR007B",
        ceiling_material="METAL/IBEAM001",
        spawn_count=12,
        include_door=True,
        start_disabled=False,
        name_prefix="red_spawn_kiln",
    )
    _replace_spawn_grid(m, red_kiln_room["spawns"], "red", 1636, -1948, 1820, -1632, 160, yaw=180.0, cols=3, rows=4, start_disabled=False)
    _add_gable_roof(m, 1536, -2048, 1920, -1504, 416, 64, ridge_axis="y", wall_mat="BRICK/WALL028", roof_mat="METAL/METALROOF005A", overhang=12, detail=detail, label="red_kiln_gable")
    m.add_prop("models/props_trainyard/awning001.mdl", (1532, -1776, 344), angles=(0, 180, 0), solid=0)

    # SPLIT-HEIGHT KILN MILL REPOSITIONED TO SW KILN YARD (X=448..720, Y=-1952..-1536, Z=160..320)!
    # Strictly south of `z2_ramp1_divider_pier` (Y=-1536) with west/south doors -> 0 outside-the-map & 0 Pit Gate traps!
    _add_walkable_building(
        m,
        448, -1952, 592, -1600, 160, 304,
        wall_mat="METAL/WALL011",
        roof_mat="METAL/METALFLOOR001A",
        door_sides=("west", "south"),
        door_width=112,
        door_height=128,
        roof_deck=True,
        roof_overhang=0.0,
        light_color="220 232 248 380",
        detail=detail,
        label="z2_kiln_control_house",
    )
    m.add_ramp(
        (592, -1952, 160), (720, -1600, 320),
        ascend_toward="+y", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A",
        label="z2_kiln_house_ramp",
    )
    # Upper deck landing strictly south of `z2_ramp1_divider_pier` (Y=-1600..-1536 + west wing X=160..448, Y=-1696..-1536!)
    m.add_box((448, -1600, 304), (720, -1536, 320), material="METAL/IBEAM001", face_materials={"top": "METAL/METALFLOOR001A"}, label="z2_kiln_upper_landing")
    m.add_box((160, -1696, 304), (448, -1536, 320), material="METAL/IBEAM001", face_materials={"top": "METAL/METALFLOOR001A"}, label="z2_kiln_west_overlook")
    detail.append(Brush.box((696, -1560, 160), (720, -1536, 304), material="METAL/IBEAM001", label="z2_kiln_col_ne"))
    detail.append(Brush.box((160, -1696, 160), (184, -1672, 304), material="METAL/IBEAM001", label="z2_kiln_col_sw"))

    # Sky-Bridge South Gatehouse (widened 352-HU framed portal -> 0 narrow lane!; raised header Z=464 for >=260 HU clearance!)
    m.add_wall_with_opening(
        (832, -960, 160), (1536, -864, 560),
        axis="x", opening_center=1344, opening_width=352, opening_height=304,
        material="BRICK/BRICKWALL002B", label="skybridge_south_gate",
    )
    detail.append(Brush.box((1160, -976, 460), (1528, -848, 488), material="METAL/IBEAM001", label="skybridge_gate_lintel"))
    _add_gable_roof(
        m, 832, -960, 1536, -864, 560, 72,
        ridge_axis="x", wall_mat="BRICK/BRICKWALL002B", roof_mat="METAL/METALROOF005A",
        overhang=16, detail=detail, label="skybridge_gate_gable",
    )

    # WIDENED 384-HU ARCHED-CROWN MOLTEN SKY-BRIDGE (flush to X=1536 east spine + 1:8 easing wedges at BOTH ends -> ZERO cart grade contacts!)
    # 1:8 ease Z=160->176 over Y=-1024..-896, 1:4 climb Z=176->272 over Y=-896..-512, crown Z=272 at Y=-512..-448,
    # 1:4 descent Z=272->224 over Y=-448..-256, 1:8 ease Z=224->208 over Y=-256..-128!
    m.add_ramp(
        (1152, -1024, 160), (1536, -896, 176),
        ascend_toward="+y", material="METAL/IBEAM001", slope_material="METAL/METALFLOOR001A",
        label="skybridge_ease_s",
    )
    m.add_box((1152, -896, 160), (1536, -512, 176), material="METAL/IBEAM001", label="skybridge_asc_soffit")
    m.add_ramp(
        (1152, -896, 176), (1536, -512, 272),
        ascend_toward="+y", material="METAL/IBEAM001", slope_material="METAL/METALFLOOR001A",
        label="skybridge_ramp_ascent",
    )
    m.add_box(
        (1152, -512, 240), (1536, -448, 272),
        material="METAL/IBEAM001", face_materials={"top": "METAL/METALFLOOR001A"},
        label="skybridge_crown_deck",
    )
    m.add_box((1152, -448, 176), (1536, -256, 224), material="METAL/IBEAM001", label="skybridge_desc_soffit")
    m.add_ramp(
        (1152, -448, 224), (1536, -256, 272),
        ascend_toward="-y", material="METAL/IBEAM001", slope_material="METAL/METALFLOOR001A",
        label="skybridge_ramp_descent",
    )
    m.add_box((1152, -256, 176), (1536, -192, 208), material="METAL/IBEAM001", label="skybridge_ease_n_soffit")
    m.add_ramp(
        (1152, -256, 208), (1536, -128, 224),
        ascend_toward="-y", material="METAL/IBEAM001", slope_material="METAL/METALFLOOR001A",
        label="skybridge_ease_n",
    )
    detail.append(Brush.wedge((1136, -896, 176), (1152, -544, 304), ascend_toward="+y", material="METAL/IBEAM001", slope_material="METAL/METALTRIM02", label="skybridge_ramp_curb_w"))

    # Overhead Slag-Pouring Truss Gantry mid-bridge (legs end cleanly at Z=528 under truss!)
    detail.append(Brush.box((1104, -544, 0), (1152, -448, 528), material="METAL/IBEAM001", label="skybridge_gantry_leg_w"))
    detail.append(Brush.box((1504, -544, 272), (1536, -448, 528), material="METAL/IBEAM001", label="skybridge_gantry_leg_e"))
    _add_steel_truss_span(detail, 1104, -544, 1536, -448, 528, 608, axis="x", panels=4, label="skybridge_truss")
    # Foundry cauldron grounded cleanly on steel pouring cradle inside scenic molten gorge (Z=190 -> base Z=79.2 flush on Z=80!)
    m.add_prop("models/props_harbor/foundry_cauldron_harbor.mdl", (1280, -2432, 190), angles=(0, 0, 0), solid=0)
    m.add_light((832, -608, 272), color="232 234 238 260")
    _add_light_spot(m, (1344, -480, 512), pitch=-85, color="240 232 218 280")

    # Solid masonry backing behind `vcliff_z2_ravine_east` (Z=0..160 flush below `skybridge_asc_soffit`!)
    m.add_box((1504, -896, 0), (1536, -192, 160), material="CONCRETE/CONCRETEWALL013", label="z2_ravine_east_cliff_backing")
    # REAL EXPANDED Z=0 STEAM-DUCT & SLAG-DRAINAGE UNDER-BRIDGE BASIN (carved cleanly between ramps & bridgehead!)
    m.add_box((640, -544, 0), (832, -224, 2), material="CONCRETE/CONCRETEFLOOR007", label="z2_ravine_floor_west")
    m.add_box((832, -192, 0), (1536, 32, 2), material="CONCRETE/CONCRETEFLOOR007", label="z2_ravine_floor_north")
    _add_light_spot(m, (1056, -640, 148), pitch=-80, color="195 225 255 260")
    _add_light_spot(m, (1344, -640, 148), pitch=-80, color="195 225 255 260")
    _add_light_spot(m, (1088, -320, 148), pitch=-80, color="195 225 255 260")

    # STEPPED TWIN-TIER BOILER & STEAM-MANIFOLD PUMP HOUSE (replaces plain box mass with stepped clerestory silhouette!)
    m.add_box((864, -544, 0), (1024, -384, 512), material="BRICK/BRICKWALL002B", label="z2_steam_pumphouse_pier")
    m.add_box((640, -544, 144), (864, -384, 512), material="METAL/WALL011D", label="z2_steam_pumphouse_bridge")
    detail.append(Brush.box((704, -520, 512), (976, -408, 592), material="BRICK/WALL028", face_materials={"south": "glass/glasswindow001a", "north": "glass/glasswindow001a", "top": "METAL/METALROOF005A"}, label="z2_pumphouse_clerestory"))
    _add_sawtooth_roof(detail, 704, -520, 976, -408, 592, bays=2, tooth_height=56, axis="x", wall_mat="METAL/WALL011", label="z2_pumphouse_sawtooth")
    _add_light_spot(m, (752, -464, 132), pitch=-85, color="195 225 255 280")

    # Steam-Duct Underpass Flank (Z=0) with TWO-WAY <=1:2 Exit Ramps (352 HU run / 160 HU rise = 24.4 deg!)
    m.add_ramp((640, -896, 0), (832, -544, 160), ascend_toward="-y", material="CONCRETE/CONCRETEFLOOR007", label="underpass_south_ramp")
    m.add_ramp((640, -224, 0), (832, 128, 160), ascend_toward="+y", material="CONCRETE/CONCRETEFLOOR007", label="underpass_north_ramp")
    _add_stair_stringers(detail, (640, -896, 0), (832, -544, 160), ascend_toward="-y", sides=("e",), label="underpass_s_trim")
    _add_light_spot(m, (768, -320, 144), pitch=-75, color="195 225 255 280")
    _add_light_spot(m, (1344, -384, 164), pitch=-75, color="205 228 252 280")

    # CP 2 Bridgehead Plaza (Z=208, elevated steel-and-concrete deck at Y=-192..32 opening Z=2..176 Under-Bridge Basin!)
    m.add_box(
        (832, -192, 176), (1152, 32, 208),
        material="METAL/IBEAM001", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"},
        label="cp2_bridgehead_deck_w",
    )
    m.add_box(
        (1152, -128, 176), (1536, 32, 208),
        material="METAL/IBEAM001", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"},
        label="cp2_bridgehead_deck_e",
    )
    m.add_box(
        (832, 32, 0), (1536, 128, 208),
        material="CONCRETE/CONCRETEWALL011A", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"},
        label="cp2_bridgehead_east",
    )
    _add_light_spot(m, (1184, -80, 164), pitch=-85, color="195 225 255 260")
    # Prominent CP 2 Sign dead-center above Sky-Bridge axis on Turbine Intake Arch (visible 100% across final 1,500 HU!)
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (1344, 24, 504), angles=(0, 270, 0), solid=0, skin=1)
    _add_cp_number_plaque(detail, 1528, -32, 320, facing="-x", num_mat="signs/number_02", label="cp2_plaque")

    # ==================================================================
    # ZONE 3: MULTILEVEL CENTRAL MOLTEN CROSSING & 4-TIER BLAST-FURNACE TURBINE CATHEDRAL
    # Features a carved Z=32 Lower Molten Maintenance Underpass (128 HU below Z=160 diagonal rail viaduct!),
    # 3 smooth <=1:2.25 access ramps, West Cathedral Wing, Z=288 Upper Gallery & Z=408 Overhead Skywalk!
    # ==================================================================
    # East Turbine Upper Floor (Z=208: X=960..1536) with smooth-eased 1:5.33 + 1:10.7 descent into Z=160 Cathedral!
    # Trimmed cleanly at Y=736 (north retaining wall) and Y=592 (NE ramp pedestal) for ZERO floor/wall overlap!
    m.add_box((960, 128, 0), (1536, 736, 208), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="turbine_east_upper_floor")
    m.add_box((768, 128, 0), (960, 592, 172), material="CONCRETE/CONCRETEWALL013", label="turbine_step_base_upper")
    m.add_ramp((768, 128, 172), (960, 592, 208), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR007", slope_material="METAL/METALFLOOR001A", label="turbine_east_grade_ramp")
    m.add_box((640, 128, 0), (768, 592, 160), material="CONCRETE/CONCRETEWALL013", label="turbine_step_base_ease")
    m.add_ramp((640, 128, 160), (768, 592, 172), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR007", slope_material="METAL/METALFLOOR001A", label="turbine_east_grade_ease")
    m.add_box((576, 128, 0), (640, 592, 160), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="turbine_split_threshold")
    m.add_box((576, 592, 0), (608, 736, 160), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="turbine_split_threshold_n")

    # Surrounding Z=160 Cathedral Floors carved cleanly around the Z=32 Lower Molten Maintenance Underpass & Mid Spawn!
    m.add_box((-960, 128, 0), (0, 576, 160), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="turbine_floor_sw_apron")
    m.add_box((-960, 576, 0), (-768, 784, 160), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="turbine_floor_midspawn_apron")
    m.add_box((-960, 784, 0), (-896, 1200, 160), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="turbine_floor_nw_outer")
    m.add_box((-960, 1200, 0), (576, 1600, 160), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="turbine_floor_cp3_north")
    m.add_box((-768, 1024, 0), (576, 1200, 160), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="turbine_floor_cp3_mid")
    m.add_box((192, 640, 0), (576, 1024, 160), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="turbine_floor_ne_bay")
    m.add_box((-1408, 128, 0), (-960, 384, 160), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="turbine_sw_subbay_floor")
    m.add_box((-1920, 768, 0), (-1408, 1600, 160), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="turbine_nw_wing_floor")
    m.add_box((-1408, 960, 0), (-960, 1600, 160), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="turbine_nw_wing_floor_e")

    # LOWER MOLTEN MAINTENANCE UNDERPASS LAYER (Z=32 floor -> 128 HU below Z=160 rail viaduct, lifts below-track to ~9-10%!)
    m.add_box((0, 128, 0), (576, 640, 32), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="molten_basin_east")
    m.add_box((-768, 576, 0), (0, 640, 32), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="molten_basin_sw_ext")
    m.add_box((-768, 640, 0), (192, 1024, 32), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="molten_basin_mid")
    m.add_box((-896, 784, 0), (-768, 1200, 32), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="molten_basin_nw_stub")
    # 3 Wide Smooth <=1:2.25 (24.0 deg) Maintenance Access Ramps connecting both ends of the underpass cleanly!
    m.add_ramp((0, 128, 32), (288, 256, 160), ascend_toward="-x", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="molten_ramp_a_se")
    _add_stair_stringers(detail, (0, 128, 32), (288, 256, 160), ascend_toward="-x", sides=("n",), label="molten_ramp_a_trim")
    m.add_ramp((-768, 576, 32), (-480, 704, 160), ascend_toward="-x", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="molten_ramp_b_w")
    _add_stair_stringers(detail, (-768, 576, 32), (-480, 704, 160), ascend_toward="-x", sides=("n",), label="molten_ramp_b_trim")
    m.add_ramp((-896, 912, 32), (-768, 1200, 160), ascend_toward="+y", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="molten_ramp_c_nw")

    # SMOOTHED NON-OVERLAPPING MITERED RAIL VIADUCT DECK (Z=144..160 -> carries the wide R=256 Zone 3 sweep with 0 Z-fighting!)
    _z3_viaduct_cl = [
        (576.0, 384.0),
        (544.0, 384.0),
        (416.0, 432.0),
        (256.0, 520.0),
        (80.0, 624.0),
        (-96.0, 688.0),
        (-240.0, 720.0),
    ] + [
        (
            round(-384.0 + 256.0 * math.cos(math.radians(270.0 - 100.8 * (k / 5.0))), 1),
            round(976.0 + 256.0 * math.sin(math.radians(270.0 - 100.8 * (k / 5.0))), 1),
        )
        for k in range(6)
    ]
    _v_hw = 70.0
    _v_left: list[tuple[float, float]] = []
    _v_right: list[tuple[float, float]] = []
    for _vi, _vp in enumerate(_z3_viaduct_cl):
        if _vi == 0:
            _dx, _dy = _z3_viaduct_cl[1][0] - _vp[0], _z3_viaduct_cl[1][1] - _vp[1]
            _vl = math.hypot(_dx, _dy)
            _nx, _ny = -_dy / _vl, _dx / _vl
            _lx, _ly = _vp[0] + _nx * _v_hw, _vp[1] + _ny * _v_hw
            _rx, _ry = _vp[0] - _nx * _v_hw, _vp[1] - _ny * _v_hw
        elif _vi == len(_z3_viaduct_cl) - 1:
            # End cleanly flush against `turbine_floor_cp3_mid` at Y=1024.0 (0 overlap, 0 gap!)
            _lx, _ly = -706.0, 1024.0
            _rx, _ry = -566.0, 1024.0
        else:
            _dx1, _dy1 = _vp[0] - _z3_viaduct_cl[_vi - 1][0], _vp[1] - _z3_viaduct_cl[_vi - 1][1]
            _dx2, _dy2 = _z3_viaduct_cl[_vi + 1][0] - _vp[0], _z3_viaduct_cl[_vi + 1][1] - _vp[1]
            _l1, _l2 = math.hypot(_dx1, _dy1), math.hypot(_dx2, _dy2)
            _n1x, _n1y = -_dy1 / _l1, _dx1 / _l1
            _n2x, _n2y = -_dy2 / _l2, _dx2 / _l2
            _mx, _my = _n1x + _n2x, _n1y + _n2y
            _ml = math.hypot(_mx, _my)
            _mx, _my = _mx / _ml, _my / _ml
            _sc = _v_hw / max(0.5, _mx * _n1x + _my * _n1y)
            _lx, _ly = _vp[0] + _mx * _sc, _vp[1] + _my * _sc
            _rx, _ry = _vp[0] - _mx * _sc, _vp[1] - _my * _sc
        _v_left.append((round(_lx, 1), round(_ly, 1)))
        _v_right.append((round(_rx, 1), round(_ry, 1)))
    for _vi in range(len(_z3_viaduct_cl) - 1):
        _vpoly = [_v_left[_vi], _v_left[_vi + 1], _v_right[_vi + 1], _v_right[_vi]]
        m.vmf.add_world_brush(
            make_prism_brush(
                _vpoly, 144, 160,
                side_mat="METAL/IBEAM001", top_mat="CONCRETE/CONCRETEFLOOR007", bottom_mat="METAL/IBEAM001B",
                label=f"molten_viaduct_seg_{_vi}",
            )
        )
    # Structural beveled viaduct piers + recessed molten-slag inspection grates & warm atmospheric underpass lighting
    for px0, py0, plbl in ((396, 412, "p1"), (124, 564, "p2"), (-260, 700, "p3"), (-616, 856, "p4")):
        _add_beveled_buttress(detail, px0, py0, px0 + 40, py0 + 40, 32, 144, chamfer=10.0, mat="BRICK/WALL028", top_mat="METAL/IBEAM001", label=f"viaduct_pier_{plbl}")
    for gx0, gy0, gx1, gy1, glbl in ((144, 336, 208, 560, "e"), (-320, 720, -256, 944, "w")):
        detail.append(Brush.box((gx0, gy0, 30), (gx1, gy1, 34), material="METAL/IBEAM001", face_materials={"top": "METAL/METALGRATE011A"}, label=f"underpass_slag_grate_{glbl}"))
        m.add_light(((gx0 + gx1) * 0.5, (gy0 + gy1) * 0.5, 48), color="255 138 42 180")
        m.add_light_glow(((gx0 + gx1) * 0.5, (gy0 + gy1) * 0.5, 44), color="255 142 48", scale=0.45)
    for ulx, uly in ((416, 448), (128, 448), (-160, 816), (-416, 848), (-832, 848)):
        _add_light_spot(m, (ulx, uly, 134), pitch=-85, color="205 224 246 150")

    # SW Turbine Sub-Bay Upper Overlook Deck (Z=288) + 1:2.2 access ramp overlooking SW Blast-Furnace Island!
    m.add_box((-1408, 128, 272), (-1024, 384, 288), material="METAL/IBEAM001", face_materials={"top": "METAL/METALFLOOR001A"}, label="turbine_sw_subbay_deck")
    m.add_ramp((-1024, 128, 160), (-736, 256, 288), ascend_toward="-x", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="turbine_sw_subbay_ramp")
    _add_stair_stringers(detail, (-1024, 128, 160), (-736, 256, 288), ascend_toward="-x", sides=("n",), label="turbine_swsb_trim")

    # MONUMENTAL CP 3 WRAP-AROUND UPPER COMBAT GALLERY (Z=288) + ENTERABLE WEST TURBINE CONTROL ROOM!
    # Enterable ground-floor West Turbine Control Room beneath West Gallery (X=-1920..-1600, Y=1152..1568, Z=160..272)
    _add_walkable_building(
        m,
        -1920, 1152, -1600, 1568, 160, 272,
        wall_mat="METAL/WALL014D_HARBOR",
        roof_mat="METAL/METALFLOOR001A",
        door_sides=("east", "south"),
        door_width=160,
        door_height=112,
        roof_deck=True,
        roof_overhang=0.0,
        light_color="215 230 248 180",
        detail=detail,
        label="turbine_west_control_room",
    )
    # West Gallery South Deck (X=-1920..-1600, Y=1056..1152) + North Wrap-Around Deck (X=-1600..-896, Y=1376..1600, Z=288!)
    m.add_box((-1920, 1056, 272), (-1600, 1152, 288), material="METAL/IBEAM001", face_materials={"top": "METAL/METALFLOOR001A"}, label="turbine_west_gallery_south")
    m.add_box((-1600, 1376, 272), (-896, 1600, 288), material="METAL/IBEAM001", face_materials={"top": "METAL/METALFLOOR001A"}, label="turbine_nw_upper_gallery")
    # Two smooth 1:2.25 access ramps into the Wrap-Around CP 3 Upper Gallery!
    m.add_ramp((-1920, 768, 160), (-1728, 1056, 288), ascend_toward="+y", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="turbine_west_gallery_ramp")
    _add_stair_stringers(detail, (-1920, 768, 160), (-1728, 1056, 288), ascend_toward="+y", sides=("e",), label="turbine_wg_trim")
    m.add_ramp((-896, 1440, 160), (-608, 1600, 288), ascend_toward="-x", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="turbine_nw_gallery_east_ramp")
    _add_stair_stringers(detail, (-896, 1440, 160), (-608, 1600, 288), ascend_toward="-x", sides=("s",), label="turbine_nwg_trim")
    # Seal wall above mid_spawn north & west faces (starts at Z=416 above `mid_spawn_ceiling` & Y=768 north of `mesa_west_tower_base_s_high`!)
    m.add_box((-1408, 928, 416), (-1024, 960, 672), material="CONCRETE/CONCRETEWALL013B", label="turbine_mid_spawn_north_seal")
    m.add_box((-1440, 768, 384), (-1408, 960, 672), material="CONCRETE/CONCRETEWALL013B", label="turbine_mid_spawn_west_seal")

    # SHARED FLIPPING MID SPAWN (RED for CP 2-3; flips to BLU after CP 3 via single visualizer!)
    m.add_box((-1408, 384, 0), (-960, 960, 160), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "CONCRETE/CONCRETEFLOOR007"}, label="mid_spawn_foundation")
    mid_spawn = _add_shared_turbine_spawn(
        m,
        mins=(-1376, 416, 160),
        maxs=(-1024, 928, 384),
        evict_target="red_finale_tp_dest",
        detail=detail,
    )

    # Retaining brick wall separating East Turbine Bay from Upper Smelting Corridor (Y=736..768, Z=0..672)
    m.add_box((576, 736, 0), (1536, 768, 672), material="BRICK/BRICKWALL002B", label="turbine_north_retaining_wall")
    _add_recessed_furnace_mouth(m, detail, 1152, 736, 208, facing="-y", width=160, height=144, label="turbine_furnace_n")

    # TURBINE EAST INTAKE ARCH (widened 352x256 cart portal + 192x160 underpass tunnel portal; NO outdoor areaportals!)
    m.add_wall_with_opening(
        (832, 32, 208), (1536, 128, 672),
        axis="x", opening_center=1344, opening_width=352, opening_height=256,
        material="BRICK/BRICKWALL002B", label="turbine_east_intake_arch",
    )
    detail.append(Brush.box((1160, 16, 460), (1528, 144, 488), material="METAL/IBEAM001", label="turbine_intake_lintel"))
    m.add_box((640, 96, 288), (832, 128, 672), material="BRICK/BRICKWALL002B", label="turbine_underpass_portal_hdr")
    detail.append(Brush.box((632, 88, 284), (840, 136, 304), material="METAL/IBEAM001", label="turbine_underpass_lintel"))

    # SOLID WORLD MACHINERY CORE PARTITION WALL (widened 352-HU cart portal Y=208..560 -> 0 narrow lane!)
    m.add_box((576, 128, 160), (608, 208, 672), material="CONCRETE/CONCRETEWALL013B", label="turbine_split_wall_s")
    m.add_box((576, 208, 392), (608, 560, 672), material="CONCRETE/CONCRETEWALL013B", label="turbine_split_cart_hdr")
    detail.append(Brush.box((576, 204, 384), (616, 564, 408), material="METAL/IBEAM001", label="turbine_split_lintel"))
    m.add_box((576, 560, 160), (608, 576, 672), material="CONCRETE/CONCRETEWALL013B", label="turbine_split_pier_mid")
    m.add_box((576, 576, 160), (608, 704, 392), material="CONCRETE/CONCRETEWALL013B", label="turbine_split_under_ne")
    m.add_box((576, 576, 544), (608, 704, 672), material="CONCRETE/CONCRETEWALL013B", label="turbine_split_over_ne")
    m.add_box((576, 704, 160), (608, 736, 672), material="CONCRETE/CONCRETEWALL013B", label="turbine_split_wall_n")
    # Perimeter roof-meeting seals for West Blast-Furnace Turbine Cathedral (trimmed cleanly to avoid all spine/ceiling overlaps!)
    m.add_box((-1408, 96, 640), (-960, 128, 672), material="CONCRETE/CONCRETEWALL013B", label="turbine_west_south_seal_w")
    m.add_box((-960, 96, 608), (-128, 128, 672), material="CONCRETE/CONCRETEWALL013B", label="turbine_west_south_seal")
    m.add_box((-1440, 128, 560), (-1408, 256, 672), material="CONCRETE/CONCRETEWALL013B", label="turbine_west_subbay_seal")
    m.add_box((-1024, 384, 416), (-960, 960, 672), material="CONCRETE/CONCRETEWALL013B", label="turbine_mid_spawn_top_seal")
    m.add_box((-992, 384, 384), (-960, 960, 416), material="CONCRETE/CONCRETEWALL013B", label="turbine_mid_spawn_top_band")
    m.add_box((-992, 384, 160), (-960, 560, 384), material="METAL/WALL014D_HARBOR", label="turbine_mid_spawn_cheek_s")
    m.add_box((-992, 784, 160), (-960, 960, 384), material="METAL/WALL014D_HARBOR", label="turbine_mid_spawn_cheek_n")
    _add_areaportal(m, (-1020, 560, 160), (-1012, 784, 328), "ap_mid_spawn", target_door="mid_spawn_door")
    # Concrete machinery pedestal grounding `grain_machinery_set2` cleanly at Z=208..292 (0 HU floating gap!)
    detail.append(Brush.box((1408, 544, 208), (1536, 736, 292), material="CONCRETE/CONCRETEWALL013", face_materials={"top": "METAL/METALFLOOR001A"}, label="turbine_machinery_pedestal"))

    # Open Multi-Level CP 3 Turbine Hall Divider (aligned cleanly south of widened 352-HU Ramp 2 at Y=1056..1408!)
    m.add_box((-64, 1024, 160), (576, 1056, 672), material="CONCRETE/CONCRETEWALL013B", label="turbine_cp3_gallery_wall")
    # High Cathedral Truss Arch framing CP 3 at Z=560..640 (100% ABOVE CP 3 sign sightline!)
    _add_steel_truss_span(detail, -960, 1024, -64, 1056, 560, 640, axis="x", panels=6, label="cp3_cathedral_truss")

    # Widened East Steel Gantry Arch inside East Turbine Bay (columns stop at Z=464 under lintel; ties split around beam -> 0 Z-fighting!)
    m.add_box((768, 176, 160), (864, 208, 464), material="METAL/IBEAM001", label="turbine_gantry_east_col_s")
    m.add_box((768, 560, 160), (864, 592, 464), material="METAL/IBEAM001", label="turbine_gantry_east_col_n")
    m.add_box((768, 176, 480), (864, 592, 672), material="CONCRETE/CONCRETEWALL013B", label="turbine_gantry_east_beam")
    detail.append(Brush.box((768, 128, 560), (864, 176, 672), material="METAL/IBEAM001", label="turbine_gantry_east_tie_s"))
    detail.append(Brush.box((768, 592, 560), (864, 736, 672), material="METAL/IBEAM001", label="turbine_gantry_east_tie_n"))
    detail.append(Brush.box((752, 160, 464), (880, 608, 480), material="METAL/IBEAM001", label="turbine_east_arch_lintel"))

    # --- 3-TIER CONTESTABLE TURBINE CATWALK CIRCUIT FRAMING THE GRAND DIAGONAL SWEEP! ---
    # 1. South Turbine Catwalk (Z=288) climbing from Z=208 East Turbine Floor (80 HU rise over 192 HU = 22.6 deg!)
    m.add_ramp(
        (864, 128, 208), (1056, 208, 288),
        ascend_toward="-x", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A",
        label="turbine_south_ramp_low",
    )
    _add_stair_stringers(detail, (864, 128, 208), (1056, 208, 288), ascend_toward="-x", sides=("n",), label="turbine_s_trim")
    m.add_box(
        (608, 128, 272), (864, 208, 288),
        material="METAL/IBEAM001", face_materials={"top": "METAL/METALFLOOR001A"},
        label="turbine_south_catwalk_mid",
    )
    for bx in (624, 736, 848):
        detail.append(Brush.box((bx, 128, 160), (bx + 16, 152, 272), material="METAL/IBEAM001", label=f"turbine_sc_col_{bx}"))

    # 2. Tier-3 Overhead Gantry Skywalk (Z=408, slab Z=392..408 -> 232 HU clear headroom over Z=160 diagonal track!)
    #    Flush to `turbine_north_retaining_wall` (Y=736) with solid support pedestal from Z=0 -> 0 Z-fighting!
    m.add_box((608, 592, 0), (960, 736, 208), material="CONCRETE/CONCRETEWALL013", label="turbine_ne_ramp_pedestal")
    m.add_ramp(
        (608, 592, 208), (1024, 736, 408),
        ascend_toward="-x", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A",
        label="turbine_ne_upper_ramp",
    )
    m.add_box(
        (448, 224, 392), (576, 736, 408),
        material="METAL/IBEAM001B", face_materials={"top": "METAL/METALFLOOR001A"},
        label="turbine_overhead_skywalk",
    )
    m.add_box(
        (576, 576, 392), (608, 704, 408),
        material="METAL/IBEAM001B", face_materials={"top": "METAL/METALFLOOR001A"},
        label="turbine_ne_door_threshold",
    )
    m.add_box(
        (448, 128, 392), (576, 224, 408),
        material="METAL/IBEAM001B", face_materials={"top": "METAL/METALFLOOR001A"},
        label="turbine_skywalk_south_landing",
    )
    # SW Ramp descending -X from Overhead Skywalk (Z=408) -> Z=288 South Bridge -> SW Blast-Furnace Island!
    m.add_ramp(
        (192, 128, 288), (448, 224, 408),
        ascend_toward="+x", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A",
        label="turbine_sw_connect_ramp",
    )
    _add_stair_stringers(detail, (192, 128, 288), (448, 224, 408), ascend_toward="+x", sides=("n",), label="turbine_sw_trim")
    m.add_box(
        (-128, 128, 272), (192, 240, 288),
        material="METAL/IBEAM001", face_materials={"top": "METAL/METALFLOOR001A"},
        label="turbine_south_island_bridge",
    )

    # 3. SW Blast-Furnace Turbine Island (repositioned to X=-640..-128, Y=160..512 -> 300+ HU clear of grand diagonal track!)
    _add_walkable_building(
        m,
        -640, 160, -128, 512, 160, 272,
        wall_mat="METAL/WALL011D",
        roof_mat="METAL/METALFLOOR001A",
        door_sides=("east", "north", "west"),
        door_width=144,
        door_height=112,
        roof_deck=True,
        roof_overhang=0.0,
        light_color="215 230 250 180",
        detail=detail,
        label="turbine_central_island",
    )
    # Central Blast-Furnace Core Shaft rising above SW Island (clear of diagonal track & CP 3 sign sightline!)
    m.add_box((-512, 256, 288), (-288, 400, 672), material="BRICK/BRICKWALL002B", label="turbine_core_furnace_shaft")
    _add_recessed_furnace_mouth(m, detail, -400, 400, 288, facing="+y", width=128, height=120, label="turbine_core_mouth_n")
    _add_recessed_furnace_mouth(m, detail, -288, 328, 288, facing="+x", width=96, height=120, label="turbine_core_mouth_e")
    # Solid steel workbenches inside SW Island grounding tabletop props cleanly (0 HU gap!)
    detail.append(Brush.box((-608, 280, 160), (-520, 328, 194), material="METAL/IBEAM001", face_materials={"top": "METAL/METALFLOOR001A"}, label="island_desk_plinth"))
    detail.append(Brush.box((-608, 416, 160), (-536, 480, 198), material="METAL/IBEAM001", face_materials={"top": "METAL/METALFLOOR001A"}, label="island_bench_plinth"))
    m.add_ramp(
        (-912, 384, 160), (-640, 512, 288),
        ascend_toward="+x", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A",
        label="turbine_island_west_ramp",
    )
    _add_stair_stringers(detail, (-912, 384, 160), (-640, 512, 288), ascend_toward="+x", label="turbine_isl_trim")

    # 4. NE Turbine Machinery Bay & Upper Gallery (X=192..576, Y=768..1024, Z=160..272 enterable room + Z=288 deck!)
    _add_walkable_building(
        m,
        192, 768, 576, 1024, 160, 272,
        wall_mat="METAL/WALL011",
        roof_mat="METAL/METALFLOOR001A",
        door_sides=("west", "south"),
        door_width=144,
        door_height=112,
        roof_deck=True,
        roof_overhang=0.0,
        light_color="225 232 244 180",
        detail=detail,
        label="turbine_ne_machinery_bay",
    )
    # Smooth 1:2.25 ramp ascending +Y up to NE Machinery Bay Z=288 deck along X=448..576, Y=480..768?
    # Keep Y=480..768 clear of diagonal track (track at x=480 is y=384, at x=448 is y=407 -> 73 HU south; start at Y=576 -> 169 HU clear!)
    m.add_ramp((192, 1024, 160), (480, 1056, 288), ascend_toward="-x", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="turbine_ne_dummy_skip") if False else None
    # Put NE Machinery Bay ramp cleanly along Y=640..768, X=256..544 ascending +x (288 run / 128 rise = 24.0 deg, landing at X=448..576, Y=768..1024!)
    m.add_ramp((256, 640, 160), (544, 768, 288), ascend_toward="+x", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="turbine_ne_bay_ramp")
    _add_stair_stringers(detail, (256, 640, 160), (544, 768, 288), ascend_toward="+x", sides=("s",), label="turbine_neb_trim")
    m.add_box((544, 640, 272), (576, 768, 288), material="METAL/IBEAM001", face_materials={"top": "METAL/METALFLOOR001A"}, label="turbine_ne_bay_landing")

    # Turbine Hall Industrial Cathedral Roof (extended west over Monumental West Cathedral Wing X=-1920..576)
    m.add_box((-1408, 128, 672), (1536, 768, 704), material="METAL/IMETAL005", face_materials={"top": "METAL/METALROOF005A"}, label="turbine_hall_roof_south")
    m.add_box((-1920, 768, 672), (576, 1600, 704), material="METAL/IMETAL005", face_materials={"top": "METAL/METALROOF005A"}, label="turbine_hall_roof_north")
    _add_sawtooth_roof(detail, -1408, 128, 1536, 768, 704, bays=7, tooth_height=112, axis="x", wall_mat="METAL/WALL011D", label="turbine_sawtooth_s")
    _add_sawtooth_roof(detail, -1920, 768, 576, 1568, 704, bays=6, tooth_height=96, axis="x", wall_mat="METAL/WALL011D", label="turbine_sawtooth_n")
    for rx in (-896, -256, 256, 704):
        _add_steel_truss_span(detail, rx, 128, rx + 32, 1024, 608, 672, axis="y", panels=5, label=f"turbine_truss_{rx}")
    # Calibrated balanced steel-mill skylights & fixtures (glass panels + controlled lights -> Leg 3 CP 3 lum 0.75-1.15!)
    for lx, ly in ((1024, 384), (320, 384), (-256, 832), (-448, 1248), (-1152, 1248), (-1696, 1248), (0, 592), (0, 1184)):
        detail.append(Brush.box((lx - 96, ly - 24, 660), (lx + 96, ly + 24, 672), material="METAL/IBEAM001", face_materials={"bottom": "glass/glasswindow001a"}, label=f"turbine_skylight_{lx}_{ly}"))
        m.add_light((lx, ly, 584), color="232 230 226 260")
        _add_light_spot(m, (lx, ly, 600), pitch=-85, color="236 234 228 300")
    # Prominent UNOBSTRUCTED CP 3 Sign mounted flush (6 HU from north wall Y=1600 -> 0 float!)
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (-320, 1594, 268), angles=(0, 270, 0), solid=0, skin=2)
    _add_cp_number_plaque(detail, -480, 1592, 320, facing="-y", num_mat="signs/number_03", label="cp3_plaque")

    # ==================================================================
    # ZONE 4: SMOOTH-EASED SMELTING RAMP -> RED REFRACTORY SMELTING HALL -> 1:5 CRUCIBLE RISE (Z=384)
    # -> OCTAGONAL MOLTEN CRUCIBLE SHAFT & RED REFRACTORY COMPOUND!
    # ==================================================================
    # 1:8 vertical easing wedge at Ramp 2 foot (-128..0, Z=160->176) + 1:4 main ramp (0..576, Z=176->320) -> ZERO cart grade contact!
    m.add_ramp((-128, 1056, 160), (0, 1408, 176), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR007", slope_material="METAL/METALFLOOR001A", label="ramp2_ease")
    m.add_box((0, 1056, 160), (576, 1408, 176), material="BRICK/WALL028", label="ramp2_main_sub")
    m.add_ramp((0, 1056, 176), (576, 1408, 320), ascend_toward="+x", material="BRICK/WALL028", slope_material="METAL/METALFLOOR001A", label="ramp2_main")

    # Occluded North Smelting Flank Ramp (640x160 = 14 deg, 160 HU wide!) behind Refractory Brick Divider Wall
    m.add_ramp((-64, 1440, 160), (576, 1600, 320), ascend_toward="+x", material="BRICK/WALL028", slope_material="METAL/METALSTAIR001A", label="z4_north_smelting_flank_ramp")
    m.add_box((-64, 1408, 160), (576, 1440, 512), material="BRICK/WALL029", label="z4_smelting_ramp_divider")

    # Upper Smelting Corridor Floor (RED refractory brick retaining walls + carved East Foundry Courtyard Disp Sheet!)
    m.add_box((576, 768, 0), (2368, 1600, 320), material="BRICK/WALL029", face_materials={"top": "CONCRETE/CONCRETEFLOOR007B"}, label="upper_smelting_floor")
    m.add_box((2368, 768, 0), (2816, 1600, 304), material="BRICK/WALL029", label="z4_east_yard_disp_subfloor")
    m.add_box((2784, 768, 304), (2816, 1600, 320), material="CONCRETE/CONCRETEFLOOR007B", label="z4_east_yard_east_lip")
    m.add_box((2368, 1568, 304), (2784, 1600, 320), material="CONCRETE/CONCRETEFLOOR007B", label="z4_east_yard_north_lip")
    m.add_box((1664, 320, 0), (2816, 768, 320), material="BRICK/WALL029", face_materials={"top": "CONCRETE/CONCRETEFLOOR007B"}, label="finale_approach_floor")

    # Full-Width Smooth-Eased Crucible Core Approach Rise (1:10.7 ease Y=384..256, Z=320->332 + 1:4.92 climb Y=256..0, Z=332->384!)
    m.add_box((1664, 0, 0), (2816, 320, 320), material="BRICK/WALL029", label="finale_rise_base")
    m.add_ramp((1760, 256, 320), (2272, 384, 332), ascend_toward="-y", material="BRICK/WALL028", slope_material="METAL/METALFLOOR001A", label="finale_crucible_ease_ramp")
    m.add_box((1664, 0, 320), (2368, 256, 332), material="BRICK/WALL029", label="finale_crucible_ramp_sub")
    m.add_ramp((1664, 0, 332), (2368, 256, 384), ascend_toward="-y", material="BRICK/WALL028", slope_material="METAL/METALFLOOR001A", label="finale_crucible_approach_ramp")
    # Matching 1:5 ramp strictly inside East Foundry Flank Annex interior (X=2384..2800 -> 0 wall Z-fighting!)
    m.add_ramp((2384, 0, 320), (2800, 320, 384), ascend_toward="-y", material="BRICK/WALL028", slope_material="METAL/METALSTAIR001A", label="finale_annex_flank_ramp")

    # Elevated RED Refractory Crucible Core Finale Arena (Z=384), split cleanly around 224-HU Recessed Crucible Shaft
    # AND recessed Glowing Molten-Slag Floor Channels topped with steel grates (deep refractory brick + warm molten lights!)
    m.add_box((1664, -384, 0), (1792, 0, 384), material="BRICK/WALL029", face_materials={"top": "CONCRETE/CONCRETEFLOOR007B"}, label="finale_core_nw_apron")
    m.add_box((1856, -384, 0), (2112, 0, 384), material="BRICK/WALL029", face_materials={"top": "CONCRETE/CONCRETEFLOOR007B"}, label="finale_core_track_spine")
    m.add_box((2176, -384, 0), (2368, 0, 384), material="BRICK/WALL029", face_materials={"top": "CONCRETE/CONCRETEFLOOR007B"}, label="finale_core_ne_apron")
    m.add_box((2368, -384, 0), (2816, -64, 384), material="BRICK/WALL029", face_materials={"top": "CONCRETE/CONCRETEFLOOR007B"}, label="finale_core_ne_apron_e")
    m.add_box((2384, -64, 0), (2800, 0, 384), material="BRICK/WALL029", face_materials={"top": "CONCRETE/CONCRETEFLOOR007B"}, label="finale_core_annex_thresh")
    # Recessed Molten-Slag Floor Channels (dark charred refractory brick + calibrated molten glow under steel grates!)
    for tx0, tx1, tlbl in ((1792, 1856, "west"), (2112, 2176, "east")):
        m.add_box((tx0, -384, 0), (tx1, 0, 320), material="COALMINES/RED_BEAM1", face_materials={"top": "BRICK/WALL029"}, label=f"crucible_slag_trough_{tlbl}")
        m.add_box((tx0, -384, 320), (tx1, 0, 376), material="TOOLS/TOOLSPLAYERCLIP", label=f"clip_crucible_trough_{tlbl}")
        detail.append(Brush.box((tx0, -384, 376), (tx1, 0, 384), material="METAL/IBEAM001", face_materials={"top": "METAL/METALGRATE011A", "bottom": "METAL/METALGRATE011A"}, label=f"crucible_slag_grate_{tlbl}"))
        m.add_light(((tx0 + tx1) * 0.5, -192, 356), color="255 124 34 240")
        m.add_light(((tx0 + tx1) * 0.5, -192, 412), color="255 140 44 85")
    m.add_box((1664, -1408, 0), (1856, -384, 384), material="BRICK/WALL029", face_materials={"top": "CONCRETE/CONCRETEFLOOR007B"}, label="finale_core_west_of_pit")
    m.add_box((2112, -1408, 0), (2816, -384, 384), material="BRICK/WALL029", face_materials={"top": "CONCRETE/CONCRETEFLOOR007B"}, label="finale_core_east_of_pit")
    m.add_box((1856, -1408, 0), (2112, -960, 384), material="BRICK/WALL029", face_materials={"top": "CONCRETE/CONCRETEFLOOR007B"}, label="finale_core_south_back")
    # Recessed kiln chamber floor (Z=348) so `foundry_molten_harbor.mdl` at Z=352 sits 4 HU above solid floor (0 embedding!)
    m.add_box((1856, -960, 0), (2112, -768, 348), material="BRICK/WALL029", face_materials={"top": "CONCRETE/CONCRETEFLOOR007B"}, label="finale_core_kiln_floor")
    m.add_box((1856, -768, 0), (2112, -640, 384), material="BRICK/WALL029", face_materials={"top": "CONCRETE/CONCRETEFLOOR007B"}, label="finale_core_south_of_pit")

    # Roof & watertight areaportal-sealed North Smelting Flank (Y=1440..1600, X=576..2368) to seal Zone 3 <-> Zone 4 PVS!
    m.add_box((576, 1440, 512), (2368, 1600, 544), material="METAL/IMETAL005", face_materials={"top": "METAL/METALROOF005A"}, label="north_smelting_flank_roof")
    m.add_box((576, 1440, 544), (640, 1600, 672), material="BRICK/WALL028", label="north_smelting_flank_west_hdr")
    m.add_box((576, 1408, 320), (640, 1440, 672), material="BRICK/WALL028", label="z4_smelting_divider_seal")
    m.add_wall_with_opening((1216, 1440, 320), (1248, 1600, 512), axis="y", opening_center=1520, opening_width=128, opening_height=144, material="BRICK/WALL028", label="north_smelting_flank_portal")
    _add_areaportal(m, (588, 1440, 320), (596, 1600, 512), "ap_north_flank_west")
    _add_areaportal(m, (1228, 1456, 320), (1236, 1584, 464), "ap_north_flank_mid")
    _add_areaportal(m, (2356, 1440, 320), (2364, 1600, 512), "ap_north_flank_east")
    _add_light_spot(m, (896, 1520, 496), pitch=-85, color="255 198 134 220")
    _add_light_spot(m, (1664, 1520, 496), pitch=-85, color="255 198 134 220")

    # Warm-Lit RED Refractory Smelting Corridor Enclosure (widened 352-HU west portal & 384-HU south portal!)
    m.add_wall_with_opening((576, 768, 320), (640, 1408, 672), axis="y", opening_center=1232, opening_width=352, opening_height=240, material="BRICK/WALL029", label="smelting_west_portal")
    detail.append(Brush.box((560, 1048, 556), (656, 1416, 584), material="COALMINES/RED_BEAM1", label="smelting_west_lintel"))
    m.add_wall_with_opening((640, 1408, 320), (2368, 1440, 672), axis="x", opening_center=1152, opening_width=160, opening_height=144, material="BRICK/WALL029", label="smelting_north_wall")
    # NE Kiln Baffle placed at X=1344..1664, Y=1232..1408 (leaves >=400 HU clear corridor for diagonal track!)
    m.add_box((1344, 1232, 320), (1664, 1408, 672), material="COALMINES/RED_WALL1_MIDDLE", label="smelting_kiln_baffle")
    _add_recessed_furnace_mouth(m, detail, 1504, 1232, 320, facing="-y", width=128, height=128, label="smelting_baffle_furnace")
    m.add_wall_with_opening((2304, 768, 320), (2368, 1408, 672), axis="y", opening_center=1152, opening_width=160, opening_height=144, material="BRICK/WALL029", label="smelting_east_wall")
    m.add_wall_with_opening((640, 768, 320), (2304, 800, 672), axis="x", opening_center=1984, opening_width=384, opening_height=240, material="BRICK/WALL029", label="smelting_south_portal")
    detail.append(Brush.box((1784, 752, 556), (2184, 816, 584), material="COALMINES/RED_BEAM1", label="smelting_south_lintel"))
    _add_areaportal(m, (604, 1056, 320), (612, 1408, 560), "ap_smelting_west")
    _add_areaportal(m, (1072, 1420, 320), (1232, 1428, 464), "ap_smelting_north")
    _add_areaportal(m, (2332, 1072, 320), (2340, 1232, 464), "ap_smelting_east")
    _add_areaportal(m, (1792, 780, 320), (2176, 788, 560), "ap_smelting_south")

    m.add_box((576, 768, 672), (2384, 1456, 704), material="METAL/IMETAL005", face_materials={"top": "METAL/METALROOF005A"}, label="smelting_corridor_roof")
    _add_sawtooth_roof(detail, 576, 768, 2368, 1440, 704, bays=5, tooth_height=96, axis="x", wall_mat="BRICK/WALL029", label="smelting_sawtooth")
    for rx in (896, 1680, 1984):
        _add_steel_truss_span(detail, rx, 800, rx + 32, 1408, 608, 672, axis="y", panels=3, mat="COALMINES/RED_BEAM1", label=f"smelting_truss_{rx}")
    # Calibrated warm-neutral foundry fixtures in Smelting Corridor (balances red brick radiosity -> Leg 4 R/B 1.30-1.55!)
    for lx, ly in ((832, 1232), (1088, 992), (1536, 960), (1984, 960)):
        detail.append(Brush.box((lx - 80, ly - 20, 660), (lx + 80, ly + 20, 672), material="METAL/IBEAM001", face_materials={"bottom": "glass/glasswindow001a"}, label=f"smelt_skylight_{lx}_{ly}"))
        m.add_light((lx, ly, 576), color="242 232 218 310")
        _add_light_spot(m, (lx, ly, 592), pitch=-85, color="245 232 212 340")

    # East Foundry Refractory Service Annex (connects North Smelting Flank -> Z=384 East side of Crucible Core, clerestory ridge!)
    _add_walkable_building(
        m,
        2368, -64, 2816, 768, 320, 576,
        wall_mat="BRICK/WALL029",
        roof_mat="METAL/METALROOF005A",
        door_sides=("north", "west", "south"),
        door_width=160,
        door_height=192,
        gable_height=64,
        gable_axis="y",
        light_color="255 196 128 210",
        detail=detail,
        label="z4_east_foundry_annex",
    )
    # Clerestory roof monitor crowning RED East Foundry Annex
    detail.append(Brush.box((2528, 32, 624), (2656, 672, 696), material="BRICK/WALL029", face_materials={"west": "glass/glasswindow001a", "east": "glass/glasswindow001a", "top": "METAL/METALROOF005A"}, label="z4_annex_clerestory"))
    _add_areaportal(m, (2512, 756, 320), (2672, 764, 512), "ap_annex_north")
    _add_areaportal(m, (2372, 272, 320), (2380, 432, 512), "ap_annex_west")
    _add_areaportal(m, (2512, -60, 384), (2672, -52, 512), "ap_annex_south")

    # Crucible Core West Elevated Observation Catwalk (Z=544 extending north from BLU Balcony -> +100k HU^2 vertical combat!)
    m.add_box((1664, -416, 528), (1792, 224, 544), material="METAL/IBEAM001", face_materials={"top": "METAL/METALFLOOR001A"}, label="crucible_west_upper_catwalk")
    detail.append(Brush.box((1664, -192, 384), (1688, -168, 528), material="METAL/IBEAM001", label="crucible_wcat_col1"))
    detail.append(Brush.box((1664, 192, 352), (1688, 216, 528), material="METAL/IBEAM001", label="crucible_wcat_col2"))
    # East Foundry Flank Annex Upper Combat Gallery (Z=448 inside annex + 1:2.2 ramp -> +160k HU^2 walkable space!)
    m.add_box((2528, 128, 432), (2800, 752, 448), material="METAL/IBEAM001", face_materials={"top": "METAL/METALFLOOR001A"}, label="annex_upper_gallery")
    m.add_ramp((2656, -48, 384), (2800, 128, 448), ascend_toward="+y", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="annex_upper_ramp")
    # Open-Web Steel Finale Approach Crane Gantry (breaks gate-over-rail cliché & reveals CP 4 Exhaust Hood + RED Cart sign!)
    m.add_box((1664, 256, 320), (1760, 352, 672), material="BRICK/WALL029", label="finale_gantry_pier_w")
    m.add_box((2272, 256, 320), (2368, 352, 672), material="BRICK/WALL029", label="finale_gantry_pier_e")
    _add_steel_truss_span(detail, 1760, 272, 2272, 336, 608, 672, axis="x", panels=5, mat="METAL/IBEAM001", label="finale_approach_truss")

    # SCREENED DUAL-EXIT RED FINALE SPAWN WITH >=160 HU LEVEL EXTERIOR STAGING APRON!
    # Carved cleanly around `bastion_se_east_wall` (X=2720..2816, Y=-2176..-1760 -> 0 Z-fighting!)
    m.add_box((2144, -2176, 0), (2720, -1760, 384), material="BRICK/WALL029", face_materials={"top": "CONCRETE/CONCRETEFLOOR007B"}, label="red_finale_bastion_floor")
    m.add_box((2144, -1760, 0), (2816, -1408, 384), material="BRICK/WALL029", face_materials={"top": "CONCRETE/CONCRETEFLOOR007B"}, label="red_finale_bastion_floor_n")
    red_finale_room = _add_dual_exit_spawn_room(
        m,
        "red",
        mins=(2176, -2144, 384),
        maxs=(2688, -1792, 624),
        exits=[
            {"face": "+y", "center": 2272.0, "width": 160.0, "height": 160.0},
            {"face": "+y", "center": 2592.0, "width": 160.0, "height": 160.0},
        ],
        wall_material="BRICK/WALL029",
        floor_material="CONCRETE/CONCRETEFLOOR007B",
        ceiling_material="METAL/IBEAM001",
        name_prefix="red_spawn_finale",
        start_disabled=True,
        spawn_grid=(4, 3),
        spawn_yaw=90.0,
        locker_pos=(2432.0, -2120.0, 384.0, 90.0),
    )
    m.vmf.add_entity(
        Entity(
            classname="info_teleport_destination",
            properties={"targetname": "red_finale_tp_dest", "origin": "2432 -1968 400", "angles": "0 90 0"},
        )
    )

    # Exit A: Refractory-Brick East Maintenance Vestibule (X=2496..2784, Y=-1760..-128, Z=384 -> 544 ceiling, areaportal-sealed!)
    m.add_box((2464, -1760, 384), (2496, -320, 544), material="BRICK/WALL029", label="red_vestibule_west_wall")
    m.add_box((2464, -1760, 544), (2816, -64, 576), material="METAL/IBEAM001", face_materials={"top": "METAL/METALFLOOR001A"}, label="red_vestibule_roof")
    m.add_box((2464, -128, 384), (2816, -64, 544), material="BRICK/WALL029", label="red_vestibule_north_cap")
    m.add_box((2384, -448, 384), (2464, -224, 544), material="BRICK/WALL028", label="red_vestibule_exit_baffle")
    _add_areaportal(m, (2512, -1788, 384), (2672, -1780, 544), "ap_red_spawn_exit_a")
    _add_areaportal(m, (2192, -1788, 384), (2352, -1780, 544), "ap_red_spawn_exit_b")
    _add_areaportal(m, (2476, -320, 384), (2484, -128, 544), "ap_red_vestibule_exit")
    for vy in (-1536, -1120, -640, -256):
        _add_light_spot(m, (2640, vy, 524), pitch=-85, color="255 196 132 230")

    # Exit B: Full 256x192 HU Level Staging Apron (Y=-1760..-1568) -> West Refractory Stairwell (Y=-1568..-1216, 352x160 = 24.4 deg!)
    m.add_box((2144, -1760, 384), (2176, -1216, 688), material="BRICK/WALL029", label="red_stairwell_west_wall")
    m.add_box((2432, -1760, 384), (2464, -1216, 688), material="BRICK/WALL029", label="red_stairwell_east_wall")
    m.add_box((2144, -1760, 688), (2464, -1216, 720), material="METAL/METALROOF005A", label="red_stairwell_roof")
    m.add_ramp((2176, -1568, 384), (2432, -1216, 544), ascend_toward="+y", material="BRICK/WALL028", slope_material="METAL/METALSTAIR001A", label="red_finale_balcony_stair")
    _add_light_spot(m, (2304, -1664, 668), pitch=-85, color="255 196 132 230")
    _add_light_spot(m, (2304, -1392, 668), pitch=-80, color="255 196 132 230")
    m.add_box((2112, -1056, 544), (2432, -1024, 672), material="BRICK/WALL028", label="red_balcony_blast_parapet")

    # --- OCTAGONAL RECESSED 256-HU MOLTEN-SLAG CRUCIBLE SHAFT (X=1856..2112, Y=-640..-384, Z=128 floor -> 0 molten prop embed!) ---
    m.add_box((1856, -640, 0), (2112, -384, 128), material="METAL/IBEAM001", face_materials={"top": "METAL/METALFLOOR001A"}, label="crucible_pit_floor")
    for corner_poly, clbl in (
        ([(1856, -640), (1920, -640), (1856, -576)], "crucible_oct_sw"),
        ([(2112, -640), (2112, -576), (2048, -640)], "crucible_oct_se"),
        ([(1856, -384), (1856, -448), (1920, -384)], "crucible_oct_nw"),
        ([(2112, -384), (2048, -384), (2112, -448)], "crucible_oct_ne"),
    ):
        detail.append(make_prism_brush(corner_poly, 128, 384, side_mat="COALMINES/RED_BEAM1", top_mat="SIGNS/HAZARD_YELLOW001", label=clbl))
    # Molten metal pour prop grounded cleanly 4 HU above Z=128 pit floor (0 embedding!)
    m.add_prop("models/props_harbor/foundry_molten_harbor.mdl", (1984, -512, 132), angles=(0, 0, 0), solid=0)
    m.add_light((1984, -512, 232), color="255 120 34 340")
    m.add_light((1984, -512, 344), color="255 136 44 240")
    m.add_light((1816, -512, 424), color="255 144 52 160")
    m.add_light((2152, -512, 424), color="255 144 52 160")
    m.vmf.add_entity(
        Entity(
            classname="trigger_hurt",
            properties={"damage": "1000", "damagetype": "32", "spawnflags": "1"},
            brushes=[Brush.box((1856, -640, 128), (2112, -384, 248), material="TOOLS/TOOLSTRIGGER", label="crucible_pit_hurt")],
        )
    )
    detail.append(Brush.box((1824, -672, 384), (2144, -640, 408), material="SIGNS/HAZARD_YELLOW001", label="crucible_curb_s"))
    detail.append(Brush.box((1824, -640, 384), (1856, -384, 408), material="SIGNS/HAZARD_YELLOW001", label="crucible_curb_w"))
    detail.append(Brush.box((2112, -640, 384), (2144, -384, 408), material="SIGNS/HAZARD_YELLOW001", label="crucible_curb_e"))
    # Train bumper positioned cleanly BEYOND the cart's stopping nose (Y=-444.8): rotated yaw=90 -> Y=[-556.6, -463.7] (18.9 HU clear!)
    detail.append(Brush.box((1856, -560, 368), (2112, -456, 384), material="METAL/IBEAM001", face_materials={"top": "METAL/METALFLOOR001A"}, label="crucible_bumper_girder"))
    m.add_prop("models/custom/train_bumper.mdl", (1984, -472, 384), angles=(0, 90, 0))

    # --- CONTESTABLE RED DEFENDER BALCONY (Z=544) + AUTHENTIC RECESSED MOLTEN SMELTING CORE CHAMBER ---
    # Carves a deep 192-HU dark slag-brick kiln chamber (X=1856..2112, Y=-960..-744, Z=348..528) directly behind
    # the sliding steel shutters, housing tilted glowing `foundry_molten_harbor.mdl`, fiery spotlights, steam & embers!
    m.add_box((1664, -1408, 528), (2144, -768, 544), material="COALMINES/RED_WALL1_MIDDLE", face_materials={"top": "METAL/METALFLOOR001A"}, label="red_crucible_balcony_w_deck")
    m.add_box((1664, -1408, 384), (1856, -768, 528), material="COALMINES/RED_WALL1_MIDDLE", label="red_crucible_balcony_w_pier")
    m.add_box((1856, -1408, 384), (2144, -960, 528), material="BRICK/WALL029", label="crucible_kiln_back_mass")
    m.add_box((2112, -960, 384), (2144, -768, 528), material="BRICK/WALL029", label="crucible_kiln_east_cheek")
    m.add_box((2144, -1216, 384), (2464, -768, 544), material="COALMINES/RED_WALL1_MIDDLE", face_materials={"top": "METAL/METALFLOOR001A"}, label="red_crucible_balcony_mid")
    # Solid refractory masonry filling dead-end drop-in alley behind East Balcony Ramp (X=2368..2464, Y=-768..-448 -> 0 Pit Gate traps!)
    m.add_box((2368, -768, 384), (2464, -448, 544), material="BRICK/WALL028", face_materials={"top": "METAL/METALFLOOR001A"}, label="red_balcony_east_fill")
    # BLU West Balcony Contest Ramp (352 run x 160 rise = 24.4 deg, 100% clear of Crucible Shaft!)
    m.add_ramp((1664, -768, 384), (1792, -416, 544), ascend_toward="-y", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="balcony_ramp_west_blu")
    _add_stair_stringers(detail, (1664, -768, 384), (1792, -416, 544), ascend_toward="-y", sides=("e",), label="balc_w_trim")
    # RED East Balcony Contest Ramp (352 run x 160 rise = 24.4 deg, 100% clear of Crucible Shaft & Vestibule Baffle!)
    m.add_ramp((2240, -768, 384), (2368, -416, 544), ascend_toward="-y", material="METAL/IBEAM001", slope_material="METAL/METALSTAIR001A", label="balcony_ramp_east_red")
    _add_stair_stringers(detail, (2240, -768, 384), (2368, -416, 544), ascend_toward="-y", sides=("w",), label="balc_e_trim")
    # Monumental Blast-Furnace Mouth framing the deep recessed slag-brick molten smelting chamber (height=120 -> lintel flush under Z=528 deck!)
    _add_recessed_furnace_mouth(m, detail, 1984, -768, 384, facing="+y", width=192, height=120, label="crucible_south_furnace")
    # Steep dark slag-brick kiln hearth chute (Z=348..456) + playerclip + tilted glowing `foundry_molten_harbor.mdl` cleanly above hearth!
    detail.append(Brush.wedge((1856, -960, 348), (2112, -768, 456), ascend_toward="-y", material="BRICK/WALL029", label="crucible_kiln_hearth"))
    # Invisible clip across kiln mouth so players cannot walk into the fiery smelting chamber (0 Pit Gate traps; light/steam/sparks pass freely!)
    m.add_box((1856, -960, 348), (2112, -744, 528), material="TOOLS/TOOLSPLAYERCLIP", label="clip_crucible_kiln_chamber")
    # Tilted vertical blazing molten metal curtain inside kiln chamber (8 HU above hearth -> 0 embedding!)
    m.add_prop("models/props_harbor/foundry_molten_harbor.mdl", (1984, -952, 464), angles=(80, 90, 0), solid=0)
    # Secondary glowing molten slag pour pool on recessed Z=348 kiln chamber floor (4 HU above floor -> 0 embedding!)
    m.add_prop("models/props_harbor/foundry_molten_harbor.mdl", (1984, -856, 352), angles=(0, 90, 0), solid=0)
    # Calibrated localized molten orange-gold kiln spotlights + fiery heat steam jets + incandescent `env_spark` embers!
    m.add_light((1984, -792, 456), color="255 130 34 320")
    _add_light_spot(m, (1928, -776, 464), pitch=-12, yaw=90, color="255 138 38 360", inner_cone=30, cone=64)
    _add_light_spot(m, (2040, -776, 464), pitch=-12, yaw=90, color="255 138 38 360", inner_cone=30, cone=64)
    for s_lbl, sx in (("crucible_core_steam_w", 1928), ("crucible_core_steam_e", 2040)):
        m.vmf.add_entity(
            Entity(
                classname="env_steam",
                properties={
                    "targetname": s_lbl,
                    "origin": f"{sx} -756 432",
                    "angles": "-15 90 0",
                    "InitialState": "0",
                    "SpreadSpeed": "24",
                    "Speed": "180",
                    "StartSize": "18",
                    "EndSize": "56",
                    "Rate": "36",
                    "JetLength": "220",
                    "rendercolor": "255 190 110",
                    "renderamt": "220",
                    "type": "0",
                },
            )
        )
    for sp_lbl, sx in (("crucible_core_sparks_w", 1936), ("crucible_core_sparks_e", 2032)):
        m.vmf.add_entity(
            Entity(
                classname="env_spark",
                properties={
                    "targetname": sp_lbl,
                    "origin": f"{sx} -758 468",
                    "angles": "-10 90 0",
                    "MaxDelay": "2",
                    "Magnitude": "4",
                    "TrailLength": "3",
                    "spawnflags": "192",
                },
            )
        )
    m.vmf.add_entity(
        Entity(
            classname="func_movelinear",
            properties={
                "targetname": "crucible_shutter_w",
                "movedir": "0 180 0",
                "movedistance": "112",
                "speed": "240",
                "startposition": "0",
                "blockdamage": "0",
                "startsound": "doors/door_metal_large_open1.wav",
            },
            brushes=[
                Brush.box(
                    (1864, -744, 384), (1984, -720, 528),
                    material="METAL/WALL011D",
                    face_materials={"north": "METAL/METALDOOR001", "top": "SIGNS/HAZARD_YELLOW001"},
                    label="crucible_shutter_w",
                )
            ],
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="func_movelinear",
            properties={
                "targetname": "crucible_shutter_e",
                "movedir": "0 0 0",
                "movedistance": "112",
                "speed": "240",
                "startposition": "0",
                "blockdamage": "0",
            },
            brushes=[
                Brush.box(
                    (1984, -744, 384), (2104, -720, 528),
                    material="METAL/WALL011D",
                    face_materials={"north": "METAL/METALDOOR001", "top": "SIGNS/HAZARD_YELLOW001"},
                    label="crucible_shutter_e",
                )
            ],
        )
    )
    # Blazing furnace-core surge light ignited behind the sliding steel shutters on climax!
    m.vmf.add_entity(
        Entity(
            classname="light",
            properties={
                "targetname": "crucible_core_surge_light",
                "origin": "1984 -756 456",
                "_light": "255 180 72 1400",
                "style": "0",
                "spawnflags": "1",
            },
        )
    )
    detail.append(Brush.box((1824, -768, 528), (2144, -704, 544), material="COALMINES/RED_BEAM1", label="crucible_furnace_hood"))

    # --- MONUMENTAL SUSPENDED BLAST-FURNACE EXHAUST HOOD, GANTRY CRANE & CP 4 RED CART SIGN ---
    m.add_box((1760, -616, 544), (2208, -456, 864), material="METAL/WALL011D", face_materials={"bottom": "METAL/METALFLOOR001A", "top": "METAL/METALROOF005A"}, label="crucible_exhaust_hood")
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (1984, -452, 608), angles=(0, 90, 0), solid=0, skin=3)
    _add_cp_number_plaque(detail, 1824, -456, 576, facing="+y", num_mat="signs/number_04", label="cp4_plaque")
    detail.append(Brush.box((1800, -560, 384), (1848, -464, 544), material="METAL/IBEAM001", label="crucible_gantry_west"))
    detail.append(Brush.box((2120, -560, 384), (2168, -464, 544), material="METAL/IBEAM001", label="crucible_gantry_east"))
    _add_steel_truss_span(detail, 1760, -560, 2208, -464, 864, 928, axis="x", panels=4, mat="METAL/IBEAM002", label="crucible_gantry_truss")
    for ry in (-320, 0, 320):
        _add_steel_truss_span(detail, 1664, ry, 2464, ry + 32, 768, 832, axis="x", panels=5, mat="METAL/IBEAM001", label=f"finale_rafter_{ry}")
    m.add_prop("models/props_trainyard/crane_box001.mdl", (1984, -320, 716), angles=(0, 90, 0), solid=0)
    # Asymmetric Industrial Framing in Crucible Core (breaks stair mirror symmetry cleanly in Finale Camera!)
    # East Overhead Cantilevered Ladle Hoist Trolley + Pulley Block (high clear Z=648..768 off finale_rafter_-320!)
    detail.append(Brush.box((2208, -344, 728), (2352, -296, 768), material="COALMINES/RED_BEAM1", face_materials={"top": "METAL/METALTRIM02"}, label="crucible_east_hoist_boom"))
    detail.append(Brush.box((2256, -336, 680), (2304, -304, 728), material="METAL/IBEAM001", label="crucible_east_hoist_drum"))
    detail.append(Brush.box((2268, -328, 636), (2292, -312, 680), material="SIGNS/HAZARD_YELLOW001", label="crucible_east_hoist_hook"))
    # West Upper Catwalk Operator Control Console Shelter Hood + Console Props (breaks symmetry on west flank!)
    detail.append(Brush.box((1664, -272, 664), (1776, -112, 680), material="METAL/IBEAM001", face_materials={"top": "METAL/METALROOF005A"}, label="crucible_west_console_canopy"))
    detail.append(Brush.box((1760, -272, 544), (1776, -256, 664), material="METAL/IBEAM001", label="crucible_west_console_post_s"))
    detail.append(Brush.box((1760, -128, 544), (1776, -112, 664), material="METAL/IBEAM001", label="crucible_west_console_post_n"))
    m.add_prop("models/props_spytech/control_room_console01.mdl", (1708, -192, 544), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_mining/computer_industrial02.mdl", (1670, -320, 544), angles=(0, 0, 0), solid=6)
    # Foundry chains anchored flush to underside of `crucible_exhaust_hood` (Z=172 + maxs.z 372.7 = 544.7 -> 0 HU gap!)
    m.add_prop("models/props_harbor/foundry_chain_harbor.mdl", (1888, -512, 172), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_harbor/foundry_chain_harbor.mdl", (2080, -512, 172), angles=(0, 0, 0), solid=0)
    # Towering playable-scale skyline landmarks (grounded flush & well below Z=1536 skybox ceiling!)
    m.add_prop("models/props_trainyard/loading_tower.mdl", (2624, -1216, 576), angles=(0, 180, 0))
    m.add_prop("models/props_farm/grain_elevator01.mdl", (1840, -1184, 554), angles=(0, 0, 0))
    m.add_prop("models/props_harbor/bucket_elevator_harbor.mdl", (1668, 480, 488.2), angles=(0, 90, 0), solid=2)
    m.add_prop("models/props_trainyard/train_loader001.mdl", (-1728, -256, 560), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_mining/silo_top001.mdl", (256, -192, 1040), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_farm/grain_elevator02.mdl", (-2688, 1440, 1022), angles=(0, 0, 0), solid=0)

    # Flush all architectural detail brushes into `func_detail` entities!
    add_func_detail(m, detail)

    # ==================================================================
    # RICH CURATED PROP DRESSING (100+ UNIQUE VERIFIED $STATICPROP VALVE MODELS!)
    # Every single model verified directly from Valve's compiled BSP `sprp` lumps.
    # ==================================================================
    # Zone 1: BLU Iron-Ore Yard, Carved West Ore-Quarry, Ore-Prep Shed, North Flank & CP 1
    z1_props = [
        # Ore car & mining carts placed cleanly with REAL solid=6 .phy cover (clear of diagonal track (-1344,-1920)->(-832,-1088)!)
        ("models/props_vehicles/train_orecar.mdl", (1280, -2432, 66), (0, 0, 0), 6),
        ("models/props_vehicles/mining_car_metal.mdl", (-1568, -1184, _inplay_disp_z(-1568, -1184, 2)), (0, 90, 0), 6),
        ("models/props_vehicles/mining_car_metal.mdl", (-720, -1664, 2), (0, 72, 0), 6),
        ("models/props_hydro/dumptruck.mdl", (960, -2432, 64), (0, 12, 0), 6),
        ("models/props_2fort/tank002.mdl", (-1344, -1600, _inplay_disp_z(-1344, -1600, 2)), (0, 0, 0), 6),
        ("models/props_farm/concrete_block001.mdl", (-1024, -1984, _inplay_disp_z(-1024, -1984, 2)), (0, 90, 0), 6),
        ("models/props_2fort/miningcrate001.mdl", (-1216, -1344, 2), (0, 24, 0), 6),
        ("models/props_2fort/miningcrate002.mdl", (-1216, -1248, 2), (0, 62, 0), 6),
        # Tactical solid cover inside the sculpted West Ore-Quarry & Loading Bay (snapped flush to disp terrain!)
        ("models/props_2fort/miningcrate001.mdl", (-1664, -1216, _inplay_disp_z(-1664, -1216, 2)), (0, 18, 0), 6),
        ("models/props_2fort/oildrum.mdl", (-1632, -1184, _inplay_disp_z(-1632, -1184, 2)), (0, 0, 0), 6),
        ("models/props_2fort/oildrum.mdl", (-448, -1344, _inplay_disp_z(-448, -1344, 2)), (0, 0, 0), 6),
        ("models/props_badlands/barrel01.mdl", (-480, -1344, _inplay_disp_z(-480, -1344, 2)), (0, 35, 0), 6),
        ("models/props_badlands/barrel02.mdl", (-448, -1312, _inplay_disp_z(-448, -1312, 2)), (0, 110, 0), 6),
        ("models/props_c17/concrete_barrier001a.mdl", (-384, -896, 2), (0, 12, 0), 6),
        ("models/props_hydro/metal_barrier01.mdl", (-1632, -2096, _inplay_disp_z(-1632, -2096, 2)), (0, 90, 0), 6),
        ("models/props_c17/concrete_barrier001a.mdl", (-800, -896, 2), (0, 0, 0), 6),
        ("models/props_farm/pallet001.mdl", (-1968, -1520, 2), (0, 15, 0), 6),
        ("models/props_farm/spool_wire.mdl", (-1536, -1520, 26), (0, 45, 0), 6),
        ("models/props_farm/spool_rope.mdl", (-1472, -1520, 26), (0, 12, 0), 6),
        ("models/props_farm/box_cluster01.mdl", (-640, -1744, 2), (0, 20, 0), 6),
        ("models/props_farm/metal_pile.mdl", (-512, -1664, 17), (0, 40, 0), 6),
        ("models/props_farm/welding_machine01.mdl", (-1952, -1632, 2), (0, 90, 0), 6),
        ("models/props_farm/tools_rack.mdl", (-2016, -1504, 2), (0, 270, 0), 0),
        ("models/props_farm/tools_shovel.mdl", (-1984, -1504, 37), (0, 270, 0), 0),
        ("models/props_well/hand_truck01.mdl", (-1472, -1632, 2), (0, 180, 0), 6),
        ("models/props_2fort/tire001.mdl", (-1664, -2144, 2), (0, 0, 0), 6),
        ("models/props_2fort/tire002.mdl", (-1632, -2144, 2), (0, 45, 0), 6),
        ("models/props_2fort/corrugated_metal001.mdl", (-2240, -1412, 64), (0, 270, 0), 0),
        ("models/props_2fort/corrugated_metal002.mdl", (-2048, -1412, 2), (0, 270, 0), 0),
        ("models/props_2fort/window004.mdl", (-1920, -1730, 84), (0, 270, 0), 0),
        ("models/props_2fort/window006.mdl", (-1664, -1730, 84), (0, 270, 0), 0),
        ("models/props_coalmines/window3.mdl", (-1280, -1328, 96), (0, 0, 0), 0),
        ("models/props_trainyard/handrail128.mdl", (-1920, -1720, 160), (0, 90, 0), 0),
        ("models/props_trainyard/handrail216.mdl", (-1712, -1720, 160), (0, 90, 0), 0),
        ("models/props_harbor/blue_letter_sign_harbor01_ref.mdl", (-2938, -1888, 432), (0, 0, 0), 0),
        ("models/props_harbor/blue_steam_whistle_harbor_ref.mdl", (-2016, -1536, 300), (0, 0, 0), 0),
        ("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (-2558, -1792, 168), (0, 0, 0), 0),
        ("models/props_gameplay/sign_gameplay01_witharrow_l.mdl", (-1336, -2108, 128), (0, 90, 0), 0),
        ("models/props_gameplay/sign_barricade001a.mdl", (-1152, -2120, 2), (0, 90, 0), 6),
        ("models/props_trainyard/train_sign002.mdl", (-1726, -1744, 240), (0, 0, 0), 0),
        ("models/props_mining/billboard001.mdl", (-1280, -514, 240), (0, 270, 0), 0),
        ("models/props_mining/junctionbox01.mdl", (-1280, -514, 96), (0, 270, 0), 0),
        ("models/props_mining/junctionbox02.mdl", (-1020, -784, 96), (0, 270, 0), 0),
        ("models/props_farm/conduit01.mdl", (-1024, -514, 128), (0, 270, 0), 0),
        ("models/props_farm/conduit02.mdl", (-640, -514, 128), (0, 270, 0), 0),
        ("models/props_hydro/2pipe_straight_256.mdl", (-896, -514, 212), (0, 0, 0), 6),
        ("models/props_hydro/2pipe_straight_128.mdl", (-576, -514, 212), (0, 0, 0), 6),
        ("models/props_lights/walllight001a.mdl", (-1152, -514, 192), (0, 270, 0), 0),
        ("models/props_lights/flood_light_base001.mdl", (-1440, -1536, 160), (0, 180, 0), 0),
        ("models/props_lights/flood_light_left001.mdl", (-1440, -1536, 160), (0, 180, 0), 0),
        ("models/props_spytech/corkboard01.mdl", (-2752, -2142, 152), (0, 90, 0), 0),
        ("models/props_spytech/wall_clock.mdl", (-2752, -2142, 216), (0, 90, 0), 0),
        ("models/props_2fort/fire_extinguisher.mdl", (-2558, -1744, 64), (0, 0, 0), 0),
        ("models/props_mining/rock005.mdl", (-1600, -1344, _inplay_disp_z(-1600, -1344, 2)), (0, 110, 0), 6),
    ]

    # Zone 2: Ramp 1, Diagonal Kiln Yard, Repositioned SW Kiln Mill, Widened Sky-Bridge & Sculpted Ravine
    z2_props = [
        ("models/props_mining/bridge_support01.mdl", (1184, -688, _inplay_disp_z(1184, -688, 2)), (0, 0, 0), 6),
        ("models/props_mining/bridge_support01.mdl", (1472, -688, _inplay_disp_z(1472, -688, 2)), (0, 180, 0), 6),
        ("models/props_mining/bridge_support01.mdl", (1184, -384, _inplay_disp_z(1184, -384, 2)), (0, 0, 0), 6),
        ("models/props_mining/bridge_support01.mdl", (1472, -384, _inplay_disp_z(1472, -384, 2)), (0, 180, 0), 6),
        ("models/props_farm/concrete_pipe002.mdl", (672, -384, 2), (0, 0, 0), 6),
        ("models/props_farm/concrete_pipe001.mdl", (896, -704, _inplay_disp_z(896, -704, 2)), (0, 90, 0), 6),
        ("models/props_hydro/3pipe_straight_256.mdl", (642, -384, 112), (0, 90, 0), 6),
        ("models/props_hydro/3pipe_turn_90.mdl", (642, -256, 112), (0, 90, 0), 6),
        ("models/props_mining/factory_pipe001.mdl", (1534, -640, 112), (0, 180, 0), 6),
        ("models/props_mining/factory_pipe002.mdl", (1534, -384, 112), (0, 180, 0), 6),
        ("models/props_mining/industrial_pipe01_256_01.mdl", (936, -962, 288), (0, 0, 0), 6),
        ("models/props_mining/industrial_pipe01_corner128_01.mdl", (1120, -962, 288), (0, 0, 0), 6),
        ("models/props_2fort/miningcrate001.mdl", (1024, -2064, _inplay_disp_z(1024, -2064, 160)), (0, 18, 0), 6),
        ("models/props_hydro/barrel_crate.mdl", (1328, -2080, _inplay_disp_z(1328, -2080, 160)), (0, 12, 0), 6),
        ("models/props_hydro/barrel_crate_half.mdl", (1024, -1088, 160), (0, 75, 0), 6),
        ("models/props_badlands/barrel03.mdl", (1072, -1088, 160), (0, 22, 0), 6),
        # Inside relocated SW Kiln Control House (X=448..592, Y=-1920..-1568, Z=160)
        ("models/props_2fort/propane_tank_tall01.mdl", (480, -1872, 160), (0, 0, 0), 6),
        ("models/props_farm/oilcan01b.mdl", (544, -1872, 160), (0, 30, 0), 0),
        ("models/props_farm/oilcan02.mdl", (564, -1872, 160), (0, 80, 0), 0),
        ("models/props_c17/concrete_barrier001a.mdl", (1024, -160, 208), (0, 8, 0), 6),
        ("models/props_trainyard/handrail128.mdl", (320, -1688, 320), (0, 90, 0), 0),
        ("models/props_trainyard/handrail128.mdl", (712, -1568, 320), (0, 0, 0), 0),
        ("models/props_trainyard/handrail128.mdl", (576, -1544, 320), (0, 90, 0), 0),
        ("models/props_farm/roof_vent001.mdl", (256, -1920, 420), (0, 0, 0), 0),
        ("models/props_farm/air_intake.mdl", (1728, -1776, 444), (0, 90, 0), 0),
        ("models/props_2fort/chimney004.mdl", (256, -1440, 512), (0, 0, 0), 0),
        ("models/props_2fort/chimney002.mdl", (1152, -912, 632), (0, 0, 0), 0),
        ("models/props_mining/crane001.mdl", (1024, -2200, 416), (0, 90, 0), 0),
        ("models/props_mining/crane002.mdl", (1920, -2192, 448), (0, 180, 0), 0),
        # Mounted flush on solid wall north of west doorway of Kiln Control House (0 HU float!)
        ("models/props_gameplay/sign_gameplay01_witharrow_l.mdl", (446, -1632, 248), (0, 180, 0), 0),
        ("models/props_gameplay/sign_gameplay01_witharrow_r_sm.mdl", (578, -1408, 240), (0, 0, 0), 0),
        ("models/props_harbor/signage002.mdl", (1534, -1344, 288), (0, 180, 0), 0),
        ("models/props_hydro/construction_light.mdl", (704, -512, 31.4), (0, 45, 0), 6),
        ("models/props_lights/spotlight001a.mdl", (1144, -862, 480), (0, 90, 0), 0),
        ("models/props_spytech/computer_wall.mdl", (520, -1588, 160), (0, 270, 0), 6),
        ("models/props_spytech/control_room_console01.mdl", (476, -1760, 160), (0, 0, 0), 6),
        ("models/props_spytech/siren001.mdl", (1144, -862, 488), (0, 90, 0), 0),
        ("models/props_mining/rock002.mdl", (592, -576, 2), (0, 35, 0), 6),
        ("models/props_coalmines/boulder2.mdl", (600, -256, 2), (0, 120, 0), 6),
    ]

    # Zone 3: Monumental Multi-Story Blast-Furnace Turbine Cathedral, 3-Tier Catwalks, West Wing & Unobstructed CP 3!
    z3_props = [
        ("models/props_trainyard/crane_box001.mdl", (512, 384, 600), (0, 0, 0), 0),
        ("models/props_harbor/foundry_vent_harbor.mdl", (-512, 640, 560), (0, 0, 0), 0),
        ("models/props_granary/grain_machinery_set1.mdl", (-1312, 240, 348), (0, 0, 0), 6),
        ("models/props_granary/grain_machinery_set2.mdl", (1472, 640, 393), (0, 180, 0), 6),
        ("models/props_mining/support_wall001a.mdl", (-952, 256, 160), (0, 0, 0), 0),
        ("models/props_mining/support_wall001a.mdl", (-1912, 1024, 160), (0, 0, 0), 0),
        # Grounded flush on Z=160 floor (`mins.z = -80 / -91.8` -> Z=240 / 251.8, 0 HU floating/sunk!)
        ("models/props_mining/tunnel_truss03a.mdl", (-448, 1584, 240), (0, 270, 0), 0),
        ("models/props_mining/tunnel_truss03b.mdl", (-192, 1584, 252), (0, 270, 0), 0),
        # Ceiling beams & pipes anchored flush against Z=672 Turbine Cathedral ceiling (0 HU gap!)
        ("models/props_2fort/spytech_roofbeam01.mdl", (-448, 640, 644), (0, 0, 0), 0),
        ("models/props_2fort/spytech_roofbeam02.mdl", (0, 640, 644), (0, 0, 0), 0),
        ("models/props_2fort/spytech_roofbeam03.mdl", (448, 640, 644), (0, 0, 0), 0),
        ("models/props_mining/ceiling_pipe_256_thick.mdl", (128, 384, 668), (0, 0, 0), 0),
        ("models/props_mining/ceiling_pipe_128_thick.mdl", (-256, 832, 668), (0, 0, 0), 0),
        ("models/props_mining/ceiling_pipe01_thick.mdl", (576, 384, 668), (0, 90, 0), 0),
        ("models/props_mining/ceiling_pipe04_thick.mdl", (-640, 1088, 684), (0, 0, 0), 0),
        ("models/props_spytech/vent_system_straight_256.mdl", (768, 728, 512), (0, 0, 0), 0),
        ("models/props_spytech/vent_system_straight_128.mdl", (960, 728, 512), (0, 0, 0), 0),
        ("models/props_spytech/vent_system_vent01.mdl", (1088, 728, 512), (0, 270, 0), 0),
        ("models/props_spytech/vent_system_vent02.mdl", (1216, 728, 512), (0, 270, 0), 0),
        # Working Turbine Control Stations inside relocated SW Island, NE Machinery Bay & West Control Wing (all solid=6!)
        ("models/props_mining/computer_industrial02.mdl", (-512, 336, 160), (0, 0, 0), 6),
        ("models/props_mining/computer_industrial03.mdl", (-224, 336, 160), (0, 180, 0), 6),
        ("models/props_mining/computer_industrial04.mdl", (-224, 224, 288), (0, 90, 0), 6),
        ("models/props_mining/computer_industrial05.mdl", (384, 928, 288), (0, 270, 0), 6),
        ("models/props_mining/computer_industrial02.mdl", (-1760, 1488, 288), (0, 270, 0), 6),
        ("models/props_2fort/miningcrate002.mdl", (-1440, 1120, 160), (0, 35, 0), 6),
        ("models/props_spytech/desk.mdl", (-564, 304, 160), (0, 0, 0), 6),
        ("models/props_spytech/terminal_chair.mdl", (-516, 304, 160), (0, 180, 0), 6),
        ("models/props_spytech/work_table001.mdl", (-576, 448, 160), (0, 0, 0), 6),
        ("models/props_well/computer_cart02.mdl", (-1760, 1344, 160), (0, 90, 0), 6),
        ("models/props_spytech/fire_bell01.mdl", (-958, 544, 288), (0, 0, 0), 0),
        ("models/props_spytech/security_camera.mdl", (1532, 192, 464), (0, 180, 0), 0),
        ("models/props_spytech/exit_sign01.mdl", (-992, 672, 344), (0, 0, 0), 0),
        ("models/props_trainyard/handrail128.mdl", (456, 384, 408), (0, 180, 0), 0),
        ("models/props_trainyard/handrail128.mdl", (568, 384, 408), (0, 0, 0), 0),
        ("models/props_trainyard/handrail128.mdl", (720, 200, 288), (0, 90, 0), 0),
        ("models/props_trainyard/handrail128.mdl", (-384, 504, 288), (0, 90, 0), 0),
        ("models/props_trainyard/handrail128.mdl", (-136, 336, 288), (0, 0, 0), 0),
        ("models/props_trainyard/handrail128.mdl", (384, 776, 288), (0, 270, 0), 0),
        ("models/props_trainyard/handrail128.mdl", (-1280, 1384, 288), (0, 270, 0), 0),
        ("models/props_trainyard/handrail128.mdl", (-1608, 1280, 288), (0, 0, 0), 0),
        # CRITICAL LOOP 7 FIX: Relocated `tank001` cleanly into West Cathedral Wing (100% clear of CP 3 Sign sightline!)
        ("models/props_2fort/tank001.mdl", (-1488, 1216, 160), (0, 90, 0), 6),
        # Lower Molten Maintenance Underpass solid cover & industrial piping (grounded cleanly on Z=32!)
        ("models/props_2fort/miningcrate001.mdl", (64, 320, 32), (0, 15, 0), 6),
        ("models/props_2fort/miningcrate002.mdl", (320, 480, 32), (0, 60, 0), 6),
        ("models/props_badlands/barrel01.mdl", (-224, 688, 32), (0, 20, 0), 6),
        ("models/props_2fort/oildrum.mdl", (-928, 1024, 160), (0, 0, 0), 6),
        ("models/props_farm/wooden_barrel.mdl", (-928, 1072, 190.3), (0, 40, 0), 6),
        ("models/props_gameplay/sign_gameplay01.mdl", (572, 384, 432), (0, 180, 0), 0),
        ("models/props_mining/industrial_ceiling_lamp.mdl", (1024, 384, 664), (0, 0, 0), 0),
        ("models/props_mining/industrial_ceiling_lamp02.mdl", (320, 384, 664), (0, 0, 0), 0),
        ("models/props_spytech/spytech_hanging_light_52.mdl", (-256, 832, 664), (0, 0, 0), 0),
        ("models/props_lights/light_fluorescent_basement.mdl", (-384, 336, 270), (0, 0, 0), 0),
        ("models/props_mining/junctionbox03.mdl", (576, 728, 288), (0, 270, 0), 0),
        ("models/props_mining/conduit_outdoor256.mdl", (1088, 728, 352), (0, 0, 0), 0),
        ("models/props_mining/conduit_outdoor384.mdl", (-576, 1592, 352), (0, 0, 0), 0),
    ]

    # Zone 4: Smelting Corridor, East Foundry Annex, Crucible Core Finale & RED Bastion Spawn
    z4_props = [
        # Mounted 0-HU flush against lowered rim_east (X=2816, Z=0..560) facing -X into Crucible Core!
        ("models/props_harbor/red_letter_sign_harbor01_ref.mdl", (2816, -160, 444), (0, 180, 0), 0),
        ("models/props_harbor/red_steam_whistle_harbor_ref.mdl", (2464, -768, 680), (0, 90, 0), 0),
        # Grounded flush onto sculpted East Foundry Courtyard Disp Sheet #6 (floor + 16.1!)
        ("models/props_farm/grain_elevator04.mdl", (2688, 960, _inplay_disp_z(2688, 960, 320) + 16.1), (0, 180, 0), 6),
        # Grounded flush onto smelting_corridor_roof (Z=704 -> 0 HU gap!)
        ("models/props_2fort/chimney003.mdl", (1088, 1120, 704), (0, 0, 0), 0),
        ("models/props_2fort/chimney005.mdl", (1792, 1120, 704), (0, 0, 0), 0),
        # Wall-mounted louver vent flush inside East Foundry Annex east wall (X=2799 inside room -> 0 outside the map!)
        ("models/props_farm/vent001.mdl", (2799, 384, 480), (0, 180, 0), 0),
        ("models/props_mining/factory_pipe003.mdl", (1666, 480, 480), (0, 0, 0), 6),
        ("models/props_mining/factory_pipe004.mdl", (1666, 160, 480), (0, 0, 0), 6),
        ("models/props_mining/factory_pipe005.mdl", (2368, 480, 480), (0, 180, 0), 6),
        ("models/props_mining/generator_pipe01.mdl", (1672, -320, 512), (0, 0, 0), 6),
        ("models/props_mining/truss006.mdl", (1800, -512, 480), (0, 0, 0), 0),
        ("models/props_mining/truss008.mdl", (2168, -512, 480), (0, 180, 0), 0),
        ("models/props_trainyard/handrail128.mdl", (1856, -784, 544), (0, 90, 0), 0),
        ("models/props_trainyard/handrail128.mdl", (2048, -784, 544), (0, 90, 0), 0),
        ("models/props_trainyard/handrail216.mdl", (2240, -784, 544), (0, 90, 0), 0),
        ("models/props_trainyard/ladder002.mdl", (2384, -320, 480), (0, 180, 0), 0),
        ("models/props_c17/concrete_barrier001a.mdl", (1792, -64, 384), (0, 90, 0), 6),
        ("models/props_2fort/miningcrate001.mdl", (2240, -256, 384), (0, 20, 0), 6),
        ("models/props_hydro/water_barrel_cluster3.mdl", (2240, 32, 384), (0, 45, 0), 6),
        ("models/props_farm/box_cluster02.mdl", (2560, 624, 320), (0, 10, 0), 6),
        ("models/props_farm/concrete_block001.mdl", (704, 960, 320), (0, 0, 0), 6),
        ("models/props_2fort/oildrum.mdl", (1792, 1280, 320), (0, 0, 0), 6),
        ("models/props_2fort/metalbucket001.mdl", (1824, 1280, 320), (0, 30, 0), 6),
        ("models/props_2fort/corrugated_metal004.mdl", (1666, -896, 544), (0, 0, 0), 0),
        ("models/props_2fort/corrugated_metal005.mdl", (1666, -1088, 544), (0, 0, 0), 0),
        ("models/props_coalmines/window2.mdl", (2368, 512, 464), (0, 180, 0), 0),
        ("models/props_coalmines/window5.mdl", (2368, 256, 464), (0, 180, 0), 0),
        ("models/props_gameplay/sign_gameplay01_witharrow_r.mdl", (2496, -1280, 480), (0, 0, 0), 0),
        ("models/props_gameplay/sign_gameplay01_witharrow_l.mdl", (2462, -224, 480), (0, 180, 0), 0),
        # Wall-mounted RED spawn dressing strictly clear of spawn slots (>=24 HU margin!)
        ("models/props_spytech/exit_mounted.mdl", (2592, -1792, 552), (0, 270, 0), 0),
        ("models/props_spytech/siren.mdl", (2210, -512, 624), (0, 0, 0), 0),
        ("models/props_spytech/pipes_wall001.mdl", (2782, -896, 448), (0, 180, 0), 6),
        ("models/props_hydro/wall_map.mdl", (2432, -2142, 496), (0, 90, 0), 0),
        ("models/props_2fort/chalkboard01.mdl", (2304, -2142, 496), (0, 90, 0), 0),
        # Computer cart + RED Refractory Service Room oxidized machinery & signage inside East Foundry Annex & Balcony
        ("models/props_well/computer_cart01.mdl", (2464, 640, 320), (0, 180, 0), 6),
        ("models/props_mining/computer_industrial03.mdl", (2640, 224, 448), (0, 270, 0), 6),
        ("models/props_mining/computer_industrial04.mdl", (2736, 480, 448), (0, 180, 0), 6),
        ("models/props_2fort/tank002.mdl", (1744, -992, 544), (0, 0, 0), 6),
        ("models/props_farm/junction_box.mdl", (2498, -1120, 464), (0, 0, 0), 0),
        ("models/props_mining/junctionbox01.mdl", (2780, -640, 464), (0, 180, 0), 0),
        ("models/props_lights/hangingbulb.mdl", (2640, -1152, 536), (0, 0, 0), 0),
        # Mounted flush under `finale_rafter_0` (Z=768, 0 HU floating gap!)
        ("models/props_lights/light_cone_farm.mdl", (1984, 16, 728), (0, 0, 0), 0),
        ("models/props_mining/crank01.mdl", (1856, -720, 384), (0, 0, 0), 6),
        ("models/props_mining/crank02.mdl", (2112, -720, 384), (0, 180, 0), 6),
        ("models/props_mining/rock003.mdl", (1568, -2144, 544), (0, 25, 0), 6),
        ("models/props_mining/rock004.mdl", (-2432, -256, 1024), (0, 90, 0), 0),
        ("models/props_coalmines/boulder1.mdl", (-2240, 1152, 704), (0, 30, 0), 0),
        ("models/props_coalmines/boulder3.mdl", (2112, -1984, 1024), (0, 120, 0), 0),
        ("models/props_coalmines/boulder5.mdl", (128, -704, 544), (0, 70, 0), 6),
    ]

    # Additional exterior pipe runs, conduit clusters, roof vents, structural trusses & skyline props
    extra_industrial = [
        ("models/props_hydro/2pipe_straight_256.mdl", (-2432, -2174, 224), (0, 0, 0), 6),
        ("models/props_hydro/2pipe_straight_256.mdl", (-2176, -2174, 224), (0, 0, 0), 6),
        ("models/props_hydro/2pipe_turn_90.mdl", (-1920, -2136, 224), (0, 0, 0), 0),
        # Overhead cliff-mounted pipes moved outward & solid=0 (eliminates (-1728,-536,280) & (-2792,-600,216) Pit Gate pockets!)
        ("models/props_hydro/3pipe_straight_256.mdl", (-2768, -1120, 256), (0, 90, 0), 0),
        ("models/props_hydro/3pipe_straight_128.mdl", (-1728, -560, 240), (0, 0, 0), 0),
        ("models/props_farm/gutter_128.mdl", (-2048, -1730, 152), (0, 0, 0), 0),
        ("models/props_farm/gutter_pipe_128.mdl", (-2050, -1730, 66), (0, 270, 0), 0),
        ("models/props_farm/drain_pipe001.mdl", (-1406, -1472, 24), (0, 0, 0), 0),
        ("models/props_farm/junction_box.mdl", (-706, -1408, 112), (0, 180, 0), 0),
        ("models/props_farm/conduit_pipe01.mdl", (-706, -1392, 112), (0, 180, 0), 0),
        ("models/props_farm/conduit_pipe02.mdl", (-706, -1376, 112), (0, 180, 0), 0),
        # Skyline chimneys, smokestacks & industrial towers on non-playable roofs/spines
        ("models/props_2fort/chimney001.mdl", (160, -256, 1040), (0, 0, 0), 0),
        ("models/props_2fort/chimney002.mdl", (384, -256, 1040), (0, 90, 0), 0),
        ("models/props_2fort/chimney004.mdl", (2304, -1856, 1024), (0, 0, 0), 0),
        ("models/props_2fort/chimney005.mdl", (2560, -1856, 1024), (0, 90, 0), 0),
        ("models/props_2fort/chimney006.mdl", (-1664, 576, 1056), (0, 0, 0), 0),
        ("models/props_forest/chimney01.mdl", (-1840, 576, 1172), (0, 0, 0), 0),
        ("models/props_forest/chimney05.mdl", (1624, -640, 912), (0, 0, 0), 0),
        ("models/props_mining/smoke_stack_skybox001.mdl", (1280, -2464, 64), (0, 0, 0), 0),
        ("models/props_mining/smoke_stack_skybox001.mdl", (1536, -2464, 64), (0, 45, 0), 0),
        # Exterior industrial lights & wall sconces (snapped flush <=2 HU to solid wall jambs outside widened portals!)
        ("models/props_lights/lamp001.mdl", (-574, -880, 248), (0, 0, 0), 0),
        ("models/props_lights/lamp001.mdl", (-574, -1296, 248), (0, 0, 0), 0),
        ("models/props_lights/lamp001.mdl", (738, -912, 408), (0, 0, 0), 0),
        ("models/props_lights/lamp001.mdl", (1136, -962, 432), (0, 270, 0), 0),
        ("models/props_lights/lamp001.mdl", (1528, -962, 432), (0, 270, 0), 0),
        ("models/props_lights/lamp001.mdl", (1136, 130, 448), (0, 90, 0), 0),
        ("models/props_lights/lamp001.mdl", (1528, 130, 448), (0, 90, 0), 0),
        ("models/props_lights/lamp001.mdl", (642, 1136, 584), (0, 0, 0), 0),
        ("models/props_lights/lamp001.mdl", (1768, 766, 560), (0, 270, 0), 0),
        ("models/props_lights/lamp001.mdl", (2200, 766, 560), (0, 270, 0), 0),
        ("models/props_lights/lamp001.mdl", (1762, 304, 560), (0, 0, 0), 0),
        ("models/props_lights/lamp001.mdl", (2270, 304, 560), (0, 180, 0), 0),
        # Security fencing grounded flush on lowered South Rim vista parapet (Z=240!)
        ("models/props_gameplay/security_fence256.mdl", (896, -2174, 256), (0, 90, 0), 6),
        ("models/props_gameplay/security_fence256.mdl", (1152, -2174, 256), (0, 90, 0), 6),
        ("models/props_gameplay/security_fence256.mdl", (1408, -2174, 256), (0, 90, 0), 6),
        ("models/props_gameplay/security_fence_pole01.mdl", (768, -2174, 276), (0, 90, 0), 6),
        ("models/props_gameplay/security_fence_light01.mdl", (1024, -2174, 256), (0, 90, 0), 0),
        ("models/props_gameplay/security_fence_light01.mdl", (1280, -2174, 256), (0, 90, 0), 0),
        # Grounded atop raised z2_ramp1_divider_pier (X=0..576, Z=512) with solid=2 real collision (no .phy!)
        ("models/props_mining/barbfence001_reference.mdl", (480, -1408, 512), (0, 90, 0), 2),
        ("models/props_mining/barbfence002_reference.mdl", (320, -1408, 512), (0, 90, 0), 2),
        ("models/props_mining/fence001_reference.mdl", (-2304, -1416, 64), (0, 90, 0), 6),
        ("models/props_mining/fence002_reference.mdl", (-2048, -1416, 2), (0, 90, 0), 6),
        # Mounted flush on exterior industrial retaining walls (ZERO rail-crossing steel plates!)
        ("models/props_harbor/plates_harbor.mdl", (-1392, -1088, 2), (0, 0, 0), 0),
        ("models/props_harbor/plates_harbor4.mdl", (1520, -192, 210), (0, 0, 0), 0),
        # Decorative doorway threshold floorplates offset completely clear of the moving cart hull (0 VBSP drops, 0 cart contact!)
        ("models/props_gameplay/door_grate001_floorplate.mdl", (2592, -56, 384.5), (0, 90, 0), 0),
        ("models/props_gameplay/door_grate002_floorplate.mdl", (-1600, 1360, 160.5), (0, 0, 0), 0),
        ("models/props_2fort/trainwheel002.mdl", (-1536, -1496, 2), (0, 15, 0), 6),
        ("models/props_2fort/trainwheel003.mdl", (-1504, -1496, 2), (0, 65, 0), 6),
        ("models/props_2fort/groundlight001.mdl", (1840, -396, 384), (0, 0, 0), 0),
        ("models/props_2fort/groundlight001.mdl", (2128, -396, 384), (0, 180, 0), 0),
        ("models/props_2fort/groundlight001.mdl", (1840, -628, 384), (0, 0, 0), 0),
        ("models/props_2fort/groundlight001.mdl", (2128, -628, 384), (0, 180, 0), 0),
        # Grounded cleanly on flat floor inside relocated SW Kiln Control House
        ("models/props_2fort/lantern001_off.mdl", (520, -1840, 160), (0, 0, 0), 0),
        ("models/props_2fort/hose001.mdl", (464, -1840, 224), (0, 0, 0), 0),
        ("models/props_2fort/pick001.mdl", (-1344, -1664, _inplay_disp_z(-1344, -1664, 2)), (0, 45, 0), 0),
        # Grounded flush on relocated SW Island steel workbenches (Z=198 & Z=194, 0 HU gap!)
        ("models/props_2fort/thermos.mdl", (-584, 448, 198), (0, 15, 0), 0),
        ("models/props_2fort/lunchbag.mdl", (-560, 448, 198), (0, 40, 0), 0),
        ("models/props_farm/paint_can001.mdl", (2528, 640, 320), (0, 0, 0), 0),
        ("models/props_farm/paint_can002.mdl", (2548, 640, 320), (0, 35, 0), 0),
        ("models/props_farm/tractor_tire001.mdl", (1184, -2064, _inplay_disp_z(1184, -2064, 160) + 20.2), (0, 20, 0), 6),
        ("models/props_farm/sewer_grate_end01.mdl", (1056, -704, _inplay_disp_z(1056, -704, 2) + 62), (0, 90, 0), 6),
        ("models/props_mining/factory_hatch001.mdl", (256, 1022, 214.2), (0, 270, 0), 0),
        ("models/props_mining/ceiling_pipe03.mdl", (1536, 1184, 670), (0, 0, 0), 0),
        ("models/props_mining/ceiling_pipe05.mdl", (1792, 960, 670), (0, 0, 0), 0),
        ("models/props_mining/ceiling_pipe06.mdl", (960, 1088, 670), (0, 90, 0), 0),
        ("models/props_mining/conduit_outdoor512.mdl", (1666, -128, 592), (0, 90, 0), 0),
        ("models/props_spytech/vent.mdl", (-1374, 768, 288), (0, 0, 0), 0),
        ("models/props_spytech/vent002.mdl", (2496, -1472, 480), (0, 0, 0), 0),
        ("models/props_spytech/intercom.mdl", (2498, -1568, 448), (0, 0, 0), 0),
        ("models/props_spytech/binder001.mdl", (-544, 304, 194), (0, 25, 0), 0),
        ("models/props_spytech/computer_printer.mdl", (-580, 304, 194), (0, 270, 0), 0),
        ("models/props_spytech/radar001.mdl", (1624, 384, 912), (0, 180, 0), 0),
        ("models/props_spytech/satellite_dish001.mdl", (-1728, 576, 1056), (0, 315, 0), 0),
        ("models/props_2fort/window001.mdl", (1664, 512, 480), (0, 0, 0), 0),
        ("models/props_2fort/window002.mdl", (1664, 0, 512), (0, 0, 0), 0),
        ("models/props_2fort/window005.mdl", (576, 1024, 480), (0, 180, 0), 0),
        ("models/props_coalmines/window7.mdl", (960, -960, 368), (0, 270, 0), 0),
        ("models/props_gameplay/sewer_door01.mdl", (642, -448, 8), (0, 0, 0), 6),
        ("models/props_farm/wood_support001.mdl", (-1920, -1632, 62), (0, 0, 0), 0),
        ("models/props_farm/wood_support001.mdl", (-1536, -1632, 62), (0, 0, 0), 0),
        ("models/props_mining/sign001.mdl", (1344, -862, 488), (0, 90, 0), 0),
        ("models/props_2fort/metalbucket001.mdl", (-1856, -1520, 2), (0, 0, 0), 6),
        # Rooftop & wall-mounted vents seated flush (moved `roof_vent001` UP off walkable Ore-Prep deck onto non-walkable roof!)
        ("models/props_farm/roof_vent001.mdl", (-768, -640, 288), (0, 0, 0), 2),
        ("models/props_farm/roof_vent001.mdl", (832, -464, 514), (0, 90, 0), 2),
        ("models/props_farm/air_intake.mdl", (1472, 1520, 580), (0, 180, 0), 0),
        ("models/props_farm/vent001.mdl", (960, 1600, 448), (0, 270, 0), 0),
    ]

    for mdl, org, ang, sol in z1_props + z2_props + z3_props + z4_props + extra_industrial:
        m.add_prop(mdl, org, angles=ang, solid=sol)

    # ==================================================================
    # TACTICAL HEALTH & AMMO PICKUPS (30 total across all 4 zones, flanks & high ground!)
    # Pickups over sculpted in-play displacement sheets snap automatically to `_inplay_disp_z`!
    # ==================================================================
    for kind, pos in (
        # Zone 1
        ("health_medium", (-1856, -1600, 2)),
        ("ammo_medium", (-1664, -1600, 2)),
        ("health_medium", (-1760, -1088, _inplay_disp_z(-1760, -1088, 2))),
        ("ammo_medium", (-1952, -1088, 160)),
        ("health_small", (-896, -640, 2)),
        ("ammo_medium", (-576, -640, 2)),
        ("health_medium", (-704, -1664, 2)),
        ("ammo_small", (-448, -1408, _inplay_disp_z(-448, -1408, 2))),
        # Zone 2
        ("health_medium", (520, -1744, 160)),
        ("ammo_medium", (520, -1680, 160)),
        ("health_medium", (576, -1568, 320)),
        ("health_full", (768, -288, 2)),
        ("ammo_full", (784, -464, 2)),
        ("health_small", (1344, -640, _inplay_disp_z(1344, -640, 2))),
        ("health_small", (1120, -48, 208)),
        ("ammo_medium", (976, -48, 208)),
        # Zone 3
        ("health_medium", (-384, 336, 160)),
        ("ammo_medium", (-288, 336, 160)),
        ("health_medium", (-384, 448, 288)),
        ("ammo_small", (-192, 256, 288)),
        ("health_small", (736, 168, 288)),
        ("ammo_medium", (512, 608, 408)),
        ("health_medium", (384, 896, 288)),
        ("ammo_medium", (384, 896, 160)),
        ("health_medium", (-1216, 1488, 288)),
        ("ammo_medium", (-1760, 1408, 288)),
        ("health_small", (-1216, 256, 288)),
        ("ammo_small", (-1152, 256, 160)),
        # Lower Molten Maintenance Underpass tactical pickups (Z=32 -> rewards underpass flanks!)
        ("health_medium", (256, 416, 32)),
        ("ammo_medium", (416, 384, 32)),
        ("health_small", (-256, 832, 32)),
        ("ammo_small", (-416, 896, 32)),
        # Zone 4
        ("health_medium", (896, 1504, 320)),
        ("ammo_medium", (1344, 1504, 320)),
        ("health_medium", (2592, 512, 320)),
        ("ammo_medium", (2592, -16, 384)),
        ("health_full", (1920, -1088, 544)),
        ("ammo_full", (2048, -1088, 544)),
        ("health_medium", (1760, -128, 384)),
        ("ammo_medium", (2240, -192, 384)),
    ):
        m.add_pickup(kind, pos)

    # ==================================================================
    # ENVIRONMENTAL PRODUCTION PASS: CUBEMAPS, SOUNDSCAPES, AMBIENT AUDIO, OBSERVERS & NOBUILD
    # ==================================================================
    # 20 env_cubemap placed at eye height across every outdoor yard, indoor hall, spawn & crucible
    for cx, cy, cz in (
        (-2752, -1920, 128),  # BLU Yard Spawn
        (-2240, -1920, 128),  # BLU Dispatch Deck
        (-1600, -1920, 72),   # Ore Overpass Yard
        (-1152, -1344, 72),   # Zone 1 Bend
        (-768, -640, 72),     # North Ore-Sorting Flank
        (-256, -1088, 72),    # CP 1 Ore Hopper Yard
        (320, -1088, 160),    # Ramp 1
        (832, -1408, 228),    # Kiln Yard West
        (1088, -1088, 388),   # Kiln Mill Deck
        (1344, -512, 296),    # Molten Sky-Bridge
        (896, -448, 72),      # Steam-Duct Underpass
        (1344, -192, 296),    # CP 2 Bridgehead
        (1152, 384, 296),     # East Turbine Upper
        (320, 576, 232),      # Central Turbine Hall
        (512, 384, 480),      # Overhead Gantry Skywalk
        (-320, 832, 232),     # West Turbine Bay
        (-320, 1280, 232),    # CP 3 Turbine Hall
        (1088, 1120, 392),    # Warm-Lit Smelting Corridor
        (1984, -192, 456),    # Crucible Core Arena
        (1984, -960, 616),    # RED Defender Balcony
    ):
        m.vmf.add_entity(Entity(classname="env_cubemap", properties={"origin": f"{cx} {cy} {cz}"}))

    # 8 env_soundscape zones
    for sx, sy, sz, rad, sc in (
        (-2176, -1920, 192, 1200, "Hydro.Outside"),
        (-512, -1088, 192, 1100, "Dustbowl.Outdoors"),
        (1152, -1408, 320, 1100, "Hydro.Outside"),
        (768, -384, 96, 800, "2Fort.Underground"),
        (512, 512, 320, 1200, "Hydro.Inside"),
        (-384, 1024, 320, 1100, "Dustbowl.Indoors"),
        (1344, 1120, 480, 1000, "Goldrush.Inside"),
        (1984, -384, 512, 1200, "Hydro.Inside"),
    ):
        m.vmf.add_entity(
            Entity(
                classname="env_soundscape",
                properties={"origin": f"{sx} {sy} {sz}", "radius": str(rad), "soundscape": sc},
            )
        )

    # 8 localized ambient_generic industrial sound beds (looping machinery, steam & molten roar)
    for ax, ay, az, wav, rad, vol, tname in (
        (-2240, -1920, 160, "ambient/machines/diesel_engine_idle1.wav", 1200, 6, "sfx_yard_diesel"),
        (-256, -1088, 256, "ambient/machines/courtyard_mach_loop.wav", 1400, 7, "sfx_cp1_hopper"),
        (1120, -528, 256, "ambient/fire/fire_big_loop1.wav", 1200, 8, "sfx_skybridge_slag"),
        (832, -448, 96, "ambient/gas/steam_loop1.wav", 900, 7, "sfx_underpass_steam"),
        (192, 512, 384, "ambient/machines/city_ventpump_loop1.wav", 1600, 7, "sfx_turbine_vent"),
        (-128, 448, 224, "ambient/machines/electric_machine.wav", 900, 6, "sfx_turbine_core"),
        (1344, 1120, 480, "ambient/fire/fire_med_loop1.wav", 1400, 7, "sfx_smelting_corridor"),
        (1984, -512, 256, "ambient/fire/fire_big_loop1.wav", 1800, 9, "sfx_crucible_molten"),
    ):
        m.vmf.add_entity(
            Entity(
                classname="ambient_generic",
                properties={
                    "targetname": tname,
                    "origin": f"{ax} {ay} {az}",
                    "message": wav,
                    "health": str(vol),
                    "radius": str(rad),
                    "spawnflags": "0",
                },
            )
        )

    # 8 unobstructed open-air info_observer_point cameras (>320 HU clear multi-ray framing across every hero vista!)
    for ox, oy, oz, op, oyaw, is_welcome in (
        (-1216, -1664, 240, 6, 38, True),      # Dramatic exterior Welcome Vista: open right-side sightline through CP 1 Gatehouse into Ore Hopper Yard!
        (-2240, -2048, 240, 14, 18, False),    # BLU Iron-Ore Rail Yard launch
        (-1088, -1184, 240, 10, 8, False),     # CP 1 Ore Hopper Yard Gatehouse -> (-256,-1088,114)
        (1152, -832, 384, 14, 56, False),      # CP 2 Molten Sky-Bridge span
        (-640, 800, 320, 18, 348, False),      # Commanding Open Central Molten Crossing Vista: Z=32 Molten Underpass, Diagonal Viaduct & Turbine Hall!
        (-640, 1280, 320, 12, 0, False),       # CP 3 Turbine Hall Gallery & Smelting Ramp ascent
        (832, 1184, 480, 14, 330, False),      # Warm-Lit RED Refractory Smelting Corridor
        (1888, 192, 520, 7, 278, False),       # CP 4 Blast-Furnace Crucible Core: uncropped RED Cart Sign, Asymmetric Crane/Console & Sliding Shutters!
    ):
        props = {"origin": f"{ox} {oy} {oz}", "angles": f"{op} {oyaw} 0"}
        if is_welcome:
            props["defaultwelcome"] = "1"
        m.vmf.add_entity(Entity(classname="info_observer_point", properties=props))

    # 6 func_nobuild anti-exploit volumes (spawn exits, crucible pit lip, narrow doorways)
    _add_nobuild(m, (-2592, -2064, 64), (-2432, -1776, 256), "nobuild_blu_yard_exit1")
    _add_nobuild(m, (-2864, -1632, 64), (-2624, -1472, 256), "nobuild_blu_yard_exit2")
    _add_nobuild(m, (416, -2048, 160), (528, -1824, 352), "nobuild_blu_kiln_exit")
    _add_nobuild(m, (-992, 528, 160), (-864, 816, 352), "nobuild_mid_spawn_exit")
    _add_nobuild(m, (1824, -672, 384), (2144, -352, 480), "nobuild_crucible_lip")
    _add_nobuild(m, (2464, -1664, 384), (2800, -1440, 560), "nobuild_red_vestibule")

    # Calibrated BLU -> Neutral -> Warm Molten RED Foundry directional spotlights (NO global light change; Leg 3/4 lum 1.15-1.45, R/B 1.25-1.55!)
    for lx, ly, lz, lp, lyaw, lcol in (
        (-1776, -1920, 248, -75, 0, "215 235 255 320"),
        (-1728, -1120, 260, -80, 0, "215 235 255 300"),
        (-1152, -1536, 256, -75, 90, "222 238 255 300"),
        (-256, -1088, 320, -85, 0, "236 238 242 320"),
        (688, -1088, 408, -75, 0, "242 230 210 300"),
        (1344, -912, 408, -75, 90, "244 228 206 300"),
        (1344, 160, 440, -75, 90, "238 230 216 280"),
        # Zone 4 Crucible Core & RED Refractory Compound: neutral/warm-white deck fill balancing local molten orange pit glow (R/B 1.35-1.55, lum 1.10-1.35!)
        (1984, 304, 560, -75, 270, "242 234 224 360"),
        (1984, -192, 640, -80, 270, "242 232 220 390"),
        (1744, -480, 620, -75, 0, "240 232 222 360"),
        (2224, -480, 620, -75, 180, "240 232 222 360"),
        (1984, -960, 704, -75, 90, "242 234 224 310"),
        (2592, 1184, 520, -80, 0, "242 234 224 280"),
    ):
        _add_light_spot(m, (lx, ly, lz), pitch=lp, yaw=lyaw, color=lcol)
    # Controlled neutral/warm-white fill lights over Finale walkable deck & stairs (preserves warm orange inside pit!)
    for flx, fly, flz, flcol in (
        (1744, -224, 520, "240 232 222 250"),
        (2240, -224, 520, "240 232 222 250"),
        (1984, -688, 520, "242 232 220 225"),
        (1984, 128, 544, "242 234 224 260"),
        (1728, -592, 544, "240 232 222 220"),
        (2304, -592, 544, "240 232 222 220"),
    ):
        m.add_light((flx, fly, flz), color=flcol)

    # ==================================================================
    # VALVE PRODUCTION LAYERS: IN-PLAY HORIZONTAL & VERTICAL CLIFF DISPLACEMENTS (~220+ TILES!),
    # UPRIGHT STRICT OVERLAYS (0 DEAD), ROPES (32), LIGHT GLOWS (40), CRAGGY 3D SKYBOX
    # ==================================================================
    # 1A. IN-PLAY HORIZONTAL SEWN DISPLACEMENT TERRAIN (8 multi-tile sheets -> 0% buried, >=70% sewn!)
    def _slag_alpha(x: float, y: float) -> float:
        return 128.0 + 115.0 * math.sin(x * 0.0045 + y * 0.0055)

    def _oob_gorge_h(x: float, y: float) -> float:
        # Leave central molten slag channel (768..1792, -2544..-2320) recessed
        if 736.0 <= x <= 1824.0:
            return 10.0 + 8.0 * math.sin(x * 0.014) * math.cos(y * 0.018)
        return 42.0 + 24.0 * math.sin(x * 0.012) * math.cos(y * 0.015)

    for s_mins, s_maxs, s_mat, s_nx, s_ny, s_fn, s_lbl in (
        ((-2784, -1408, 0), (-2048, -544, 2), "NATURE/BLENDGROUNDTOGRAVEL006", 5, 5, _disp_sw_courtyard_h, "disp_play_z1_west_quarry"),
        ((-1888, -1408, 0), (-1408, -544, 2), "NATURE/BLENDGROUNDTOGRAVEL007", 4, 5, _disp_west_bay_h, "disp_play_z1_west_bay"),
        ((-1728, -2144, 0), (-896, -1536, 2), "NATURE/BLENDGROUNDTOCONCRETE003", 5, 4, _disp_z1_south_yard_h, "disp_play_z1_south_yard"),
        ((-576, -1536, 0), (0, -1248, 2), "NATURE/BLENDGROUNDTOCONCRETE003", 4, 3, _disp_z1_se_bank_h, "disp_play_z1_se_bank"),
        ((416, -2144, 144), (1536, -1920, 160), "NATURE/BLENDGROUNDTOGRAVEL007", 6, 2, _disp_z2_kiln_apron_h, "disp_play_z2_kiln_apron"),
        ((832, -896, 0), (1504, -192, 2), "NATURE/BLENDGROUNDTOGRAVEL006", 5, 5, _disp_z2_ravine_h, "disp_play_z2_ravine"),
        ((2368, 768, 304), (2784, 1568, 320), "NATURE/BLENDGROUNDTOCONCRETE003", 4, 5, _disp_z4_east_yard_h, "disp_play_z4_east_yard"),
        ((448, -2560, 48), (1920, -2304, 64), "NATURE/BLENDGROUNDTOGRAVEL008", 6, 2, _oob_gorge_h, "disp_scenic_south_gorge"),
    ):
        m.add_displacement_sheet(
            s_mins, s_maxs, s_mat,
            nx=s_nx, ny=s_ny, height_fn=s_fn, alpha_fn=_slag_alpha,
            feather_edges=True, feather_width=0.14, power=3, label=s_lbl,
        )

    # 1B. VERTICAL SCULPTED ROCK CLIFF DISPLACEMENT SHEETS (14 sewn vertical cliff walls -> <= 15% flat brush cliffs, >= 12% visible terrain!)
    def _make_cliff_fn(amp: float, seed: float):
        def _fn(u: float, v: float) -> float:
            o1 = 0.55 + 0.45 * math.sin(u * 0.0085 + seed) * math.cos(v * 0.011 - seed * 0.7)
            o2 = 0.25 * math.sin(u * 0.021 - v * 0.017 + seed * 1.9)
            return max(0.0, amp * (o1 + o2))
        return _fn

    for c_mins, c_maxs, c_face, c_mat, c_nx, c_ny, c_amp, c_seed, c_lbl in (
        # Zone 1 West Ore-Quarry, North Quarry Wall, South Rim & South-Central Slag Ridge Cliffs
        ((-2816, -1408, 0), (-2784, -544, 288), "east", "NATURE/ROCKWALL004", 4, 2, 34.0, 0.3, "vcliff_z1_west_quarry"),
        ((-2784, -544, 0), (-1408, -512, 560), "south", "COALMINES/BLENDGROUNDTOWALL_COALMINES", 5, 2, 40.0, 1.1, "vcliff_z1_north_quarry"),
        ((-2048, -2176, 0), (-864, -2144, 256), "north", "NATURE/ROCKWALL006", 5, 2, 28.0, 1.8, "vcliff_z1_south_rim"),
        ((-896, -2144, 0), (-864, -1792, 352), "west", "NATURE/ROCKWALL004", 3, 2, 30.0, 2.4, "vcliff_z1_slag_ridge_w"),
        ((-864, -1792, 0), (0, -1760, 352), "north", "COALMINES/BLENDGROUNDTOWALL_COALMINES", 4, 2, 34.0, 3.1, "vcliff_z1_slag_ridge_n"),
        ((-1408, -544, 344), (-256, -512, 608), "south", "NATURE/ROCKWALL006", 5, 2, 36.0, 3.9, "vcliff_z1_central_spine_s"),
        # Zone 2 Ramp 1 North Cliff, Upper Ravine West Cliff & South Kiln Rim Parapet Cliff
        ((0, -896, 224), (640, -864, 544), "south", "NATURE/ROCKWALL004", 4, 2, 32.0, 4.5, "vcliff_z2_ramp1_north"),
        ((608, -896, 208), (640, 96, 544), "east", "COALMINES/BLENDGROUNDTOWALL_COALMINES", 4, 2, 28.0, 5.2, "vcliff_z2_ravine_west"),
        ((416, -2176, 160), (1536, -2144, 240), "north", "NATURE/ROCKWALL006", 5, 1, 22.0, 6.4, "vcliff_z2_south_rim"),
        ((1504, -896, 0), (1536, -192, 176), "west", "COALMINES/BLENDGROUNDTOWALL_COALMINES", 4, 2, 26.0, 7.1, "vcliff_z2_ravine_east"),
        # Zone 4 East Foundry Yard & Crucible Outer Cliffs (matched cleanly to lowered skybox parapets!)
        ((2784, 768, 320), (2816, 1568, 480), "west", "NATURE/ROCKWALL004", 4, 2, 32.0, 7.8, "vcliff_z4_east_yard_e"),
        ((2368, 1568, 320), (2784, 1600, 464), "south", "NATURE/ROCKWALL006", 3, 2, 30.0, 8.5, "vcliff_z4_east_yard_n"),
        ((1632, -1408, 560), (1664, 768, 768), "east", "COALMINES/BLENDGROUNDTOWALL_COALMINES", 6, 2, 36.0, 9.2, "vcliff_z4_spine_high"),
    ):
        # Emit airtight solid structural backing 2 HU behind every vertical displacement face (skip where solid masonry already backs!)
        bx0, by0, bz0 = c_mins
        bx1, by1, bz1 = c_maxs
        if bz0 == 0 and c_lbl == "vcliff_z1_north_quarry":
            bz0 = 2
        if c_face == "east":
            b_mins, b_maxs = (bx0, by0, bz0), (bx1 - 2, by1, bz1)
        elif c_face == "west":
            b_mins, b_maxs = (bx0 + 2, by0, bz0), (bx1, by1, bz1)
        elif c_face == "south":
            b_mins, b_maxs = (bx0, by0 + 2, bz0), (bx1, by1, bz1)
        else:  # north
            b_mins, b_maxs = (bx0, by0, bz0), (bx1, by1 - 2, bz1)
        if c_lbl not in ("vcliff_z2_ravine_east", "vcliff_z1_south_rim", "vcliff_z2_ravine_west", "vcliff_z4_spine_high"):
            m.add_box(b_mins, b_maxs, material="CONCRETE/CONCRETEWALL013", label=f"{c_lbl}_backing")
        m.add_displacement_sheet(
            c_mins, c_maxs, c_mat,
            nx=c_nx, ny=c_ny, face=c_face,
            height_fn=_make_cliff_fn(c_amp, c_seed),
            alpha_fn=_slag_alpha,
            feather_edges=True, feather_width=0.14, power=3, label=c_lbl,
        )

    # 2. INDUSTRIAL OVERLAYS (strict=True upright decals, 0 dead overlays, thinned Valve-spec hazard accents!)
    # Every floor overlay sits strictly on flat concrete aprons (outside displacement sheets & walls)!
    floor_overlays: list[tuple[str, tuple[float, float, float], float, float]] = [
        # Track grime & rail wear along flat concrete track sections
        ("overlays/concrete_track_overlay001", (-2304, -1920, 64), 96, 48),
        ("overlays/concrete_track_overlay001", (-768, -1088, 2), 96, 48),
        ("overlays/concrete_track_overlay002", (-416, -1088, 2), 96, 48),
        ("overlays/concrete_track_overlay001", (-128, -1088, 2), 96, 48),
        ("overlays/concrete_track_overlay002", (856, -1384, 160), 48, 96),
        ("overlays/concrete_track_overlay001", (1100, -1828, 160), 96, 48),
        ("overlays/concrete_track_overlay001", (1344, -1408, 160), 48, 96),
        ("overlays/concrete_track_overlay002", (1344, -1120, 160), 48, 96),
        ("overlays/concrete_track_overlay001", (1344, -64, 208), 48, 64),
        ("overlays/concrete_track_overlay002", (1344, 192, 208), 48, 96),
        ("overlays/concrete_track_overlay001", (1152, 384, 208), 96, 48),
        ("overlays/concrete_track_overlay002", (480, 384, 160), 48, 48),
        ("overlays/concrete_track_overlay001", (80, 624, 160), 48, 48),
        ("overlays/concrete_track_overlay002", (-320, 720, 160), 48, 48),
        ("overlays/concrete_track_overlay001", (-448, 1232, 160), 96, 48),
        ("overlays/concrete_track_overlay002", (-192, 1232, 160), 96, 48),
        ("overlays/concrete_track_overlay001", (736, 1232, 320), 96, 48),
        ("overlays/concrete_track_overlay002", (1280, 992, 320), 96, 48),
        ("overlays/concrete_track_overlay001", (1664, 960, 320), 96, 48),
        ("overlays/concrete_track_overlay002", (1984, 640, 320), 48, 96),
        ("overlays/concrete_track_overlay001", (1984, 448, 320), 48, 96),
        ("overlays/concrete_track_overlay002", (1984, -160, 384), 48, 96),
        # Industrial oil stains, soot patches, drains & floor hatches on flat concrete aprons (0 buried/dead!)
        ("overlays/floor_stain001", (-2464, -1824, 64), 48, 48),
        ("overlays/floor_stain002", (-1968, -1184, 2), 48, 48),
        ("overlays/floor_stain003", (-1968, -960, 2), 48, 48),
        ("overlays/drain001", (-1968, -1280, 2), 32, 32),
        ("overlays/drain001", (-1152, -1120, 2), 32, 32),
        ("overlays/metalhatch02", (-768, -640, 2), 40, 40),
        ("overlays/floor_stain001", (-512, -640, 2), 56, 56),
        ("overlays/patch001", (-256, -1152, 2), 64, 64),
        ("overlays/patch002", (-128, -960, 2), 56, 56),
        ("overlays/dirt01", (-768, -1472, 2), 56, 56),
        ("overlays/floor_stain002", (320, -1728, 160), 64, 64),
        ("overlays/drain001", (736, -384, 2), 36, 36),
        ("overlays/drain001", (1152, -64, 2), 36, 36),
        ("overlays/floor_stain003", (736, -288, 2), 56, 56),
        ("overlays/floor_stain001", (1024, -64, 2), 56, 56),
        ("overlays/floor_stain002", (1344, -64, 2), 56, 56),
        ("overlays/patch004", (1024, -1664, 160), 64, 64),
        ("overlays/metalhatch01", (1152, -1600, 160), 40, 40),
        ("overlays/floor_stain001", (1024, -48, 208), 56, 56),
        ("overlays/patch005", (1216, -64, 208), 56, 56),
        ("overlays/floor_stain002", (1216, 256, 208), 64, 64),
        ("overlays/drain001", (1216, 512, 208), 36, 36),
        ("overlays/metalhatch02", (736, 168, 288), 32, 32),
        ("overlays/floor_stain003", (448, 576, 32), 56, 56),
        ("overlays/floor_stain001", (128, 736, 32), 56, 56),
        ("overlays/patch006", (-384, 336, 160), 56, 56),
        ("overlays/drain001", (-256, 736, 32), 36, 36),
        ("overlays/floor_stain002", (-832, 672, 160), 48, 48),
        ("overlays/floor_stain003", (-1152, 1152, 160), 64, 64),
        ("overlays/metalhatch01", (-1216, 1488, 288), 40, 40),
        ("overlays/floor_stain002", (-1760, 1408, 288), 56, 56),
        ("overlays/patch001", (-512, 1440, 160), 64, 64),
        ("overlays/floor_stain001", (-192, 1440, 160), 64, 64),
        ("overlays/drain001", (768, 1088, 320), 36, 36),
        ("overlays/floor_stain002", (1152, 960, 320), 64, 64),
        ("overlays/floor_stain003", (1536, 1088, 320), 64, 64),
        ("overlays/patch002", (1792, 1152, 320), 64, 64),
        ("overlays/metalhatch02", (1024, 1520, 320), 40, 40),
        ("overlays/floor_stain001", (1664, 1520, 320), 56, 56),
        ("overlays/patch003", (2176, 1152, 320), 64, 64),
        ("overlays/drain001", (2592, 448, 320), 36, 36),
        ("overlays/floor_stain002", (2592, -32, 384), 48, 24),
        ("overlays/floor_stain003", (1744, -224, 384), 56, 56),
        ("overlays/floor_stain001", (2240, -224, 384), 56, 56),
        ("overlays/drain001", (1824, -480, 384), 24, 24),
        ("overlays/drain001", (2208, -512, 384), 36, 36),
        ("overlays/metalhatch01", (1984, -928, 544), 40, 40),
        ("overlays/floor_stain002", (2304, -928, 544), 56, 56),
        ("overlays/patch004", (2640, -1408, 384), 56, 56),
        ("overlays/patch005", (2640, -832, 384), 56, 56),
        ("overlays/floor_stain003", (2304, -1664, 384), 56, 56),
        # Thinned Valve-spec hazard floor strips (6 crisp doorway/crucible accents!)
        ("signs/hazard_yellow001_strip", (-2520, -1920, 64), 24, 96),
        ("signs/hazard_yellow001_strip", (-640, -1088, 2), 24, 112),
        ("signs/hazard_yellow001_strip", (1344, -1056, 160), 112, 24),
        ("signs/hazard_yellow001_strip", (-320, 1232, 160), 24, 112),
        ("signs/hazard_yellow001_strip", (1984, -336, 384), 128, 24),
        ("signs/hazard_yellow001_strip", (2608, -1728, 384), 80, 20),
    ]
    for mat_ov, org_ov, hu, hv in floor_overlays:
        m.add_overlay(
            mat_ov, org_ov,
            basis_u=(1.0, 0.0, 0.0), basis_v=(0.0, 1.0, 0.0), basis_normal=(0.0, 0.0, 1.0),
            half_u=hu, half_v=hv, max_bind_dist=1.0, strict=True,
        )

    # Vertical wall overlays (ALL bound with strict=True on solid world walls, 0 dead overlays, upright!)
    wall_overlays: list[tuple[str, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], float, float]] = [
        # Facing +X (normal 1,0,0; u=0,1,0; v=0,0,1)
        ("overlays/logo_blue", (-2560, -1744, 192), (0, 1, 0), (1, 0, 0), 48, 48),
        ("signs/bomb_cart_blue", (-2560, -2080, 184), (0, 1, 0), (1, 0, 0), 40, 40),
        ("signs/arrow_rt_blue", (-1280, -1328, 112), (0, 1, 0), (1, 0, 0), 32, 32),
        ("overlays/castle_wall_crack01", (-576, -1376, 128), (0, 1, 0), (1, 0, 0), 48, 48),
        ("overlays/dust_gradient01", (416, -1760, 260), (0, 1, 0), (1, 0, 0), 48, 48),
        ("overlays/logo_blue", (640, -640, 96), (0, 1, 0), (1, 0, 0), 40, 40),
        ("signs/arrow_lt_blue", (608, 168, 344), (0, 1, 0), (1, 0, 0), 32, 32),
        ("overlays/mann_co_logo_001", (-1920, 1408, 368), (0, 1, 0), (1, 0, 0), 56, 56),
        ("overlays/castle_wall_crack01", (-1408, 256, 368), (0, 1, 0), (1, 0, 0), 48, 48),
        ("signs/arrow_rt_red", (1664, 576, 448), (0, 1, 0), (1, 0, 0), 36, 36),
        ("overlays/logo_red", (1664, -192, 480), (0, 1, 0), (1, 0, 0), 56, 56),
        ("overlays/castle_wall_crack01", (1664, -1088, 624), (0, 1, 0), (1, 0, 0), 56, 56),
        ("signs/bomb_cart_red", (2496, -1408, 464), (0, 1, 0), (1, 0, 0), 40, 40),
        # Facing -X (normal -1,0,0; u=0,-1,0; v=0,0,1)
        ("signs/arrow_lt_blue", (-704, -1392, 144), (0, -1, 0), (-1, 0, 0), 36, 36),
        ("overlays/dust_gradient01", (-704, -856, 128), (0, -1, 0), (-1, 0, 0), 40, 48),
        # Fixed strict coverage: moved onto solid RED Kiln Spawn north wall cheek (Y=-1664..-1504 -> 100% coverage!)
        ("overlays/logo_red", (1536, -1584, 288), (0, -1, 0), (-1, 0, 0), 40, 40),
        ("signs/arrow_rt_red", (1536, -1152, 272), (0, -1, 0), (-1, 0, 0), 36, 36),
        ("overlays/castle_wall_crack01", (1536, -640, 320), (0, -1, 0), (-1, 0, 0), 56, 56),
        ("overlays/mann_co_logo_001", (1536, 448, 384), (0, -1, 0), (-1, 0, 0), 64, 64),
        ("overlays/dust_gradient01", (576, 384, 464), (0, -1, 0), (-1, 0, 0), 56, 48),
        ("signs/arrow_lt_blue", (576, 928, 464), (0, -1, 0), (-1, 0, 0), 36, 36),
        ("overlays/logo_red", (2368, 128, 464), (0, -1, 0), (-1, 0, 0), 48, 48),
        ("overlays/logo_red", (2816, -512, 444), (0, -1, 0), (-1, 0, 0), 36, 36),
        # RED Refractory Finale Compound operational signage (100% single-plane coverage on exposed faces!)
        ("signs/arrow_red_lt", (2384, -336, 464), (0, -1, 0), (-1, 0, 0), 36, 36),
        ("signs/arrow_red_rt", (2496, -768, 464), (0, 1, 0), (1, 0, 0), 36, 36),
        ("overlays/mann_co_logo_001", (2816, -1152, 464), (0, -1, 0), (-1, 0, 0), 48, 48),
        # Facing -Y (normal 0,-1,0; u=1,0,0; v=0,0,1)
        # Fixed strict coverage: moved onto solid Ore-Prep Shed west-south wall (X=-2048..-1792 -> 100% coverage!)
        ("overlays/logo_blue", (-1920, -1728, 84), (1, 0, 0), (0, -1, 0), 40, 40),
        ("signs/arrow_rt_blue", (-1504, -1744, 160), (1, 0, 0), (0, -1, 0), 36, 36),
        ("overlays/castle_wall_crack01", (-640, -512, 160), (1, 0, 0), (0, -1, 0), 56, 56),
        ("overlays/logo_red", (1024, -960, 320), (1, 0, 0), (0, -1, 0), 48, 48),
        ("overlays/dust_gradient01", (832, -544, 288), (1, 0, 0), (0, -1, 0), 64, 48),
        ("signs/bomb_cart_red", (1024, 32, 368), (1, 0, 0), (0, -1, 0), 44, 44),
        ("overlays/mann_co_logo_001", (1152, 736, 464), (1, 0, 0), (0, -1, 0), 64, 64),
        ("overlays/castle_wall_crack01", (256, 1024, 384), (1, 0, 0), (0, -1, 0), 56, 56),
        ("overlays/logo_red", (-128, 1600, 320), (1, 0, 0), (0, -1, 0), 56, 56),
        ("signs/arrow_rt_red", (1504, 1232, 464), (1, 0, 0), (0, -1, 0), 40, 40),
        ("overlays/logo_red", (1728, 768, 480), (1, 0, 0), (0, -1, 0), 56, 56),
        # Facing +Y (normal 0,1,0; u=-1,0,0; v=0,0,1)
        ("overlays/dust_gradient01", (288, -1312, 272), (-1, 0, 0), (0, 1, 0), 64, 48),
        ("overlays/mann_co_logo_001", (256, 128, 368), (-1, 0, 0), (0, 1, 0), 64, 64),
        ("overlays/logo_red", (1984, -456, 736), (-1, 0, 0), (0, 1, 0), 56, 56),
        ("signs/bomb_cart_red", (2120, -456, 608), (-1, 0, 0), (0, 1, 0), 40, 40),
    ]
    for mat_ov, org_ov, bu, bn, hu, hv in wall_overlays:
        m.add_overlay(
            mat_ov, org_ov,
            basis_u=bu, basis_v=(0.0, 0.0, 1.0), basis_normal=bn,
            half_u=hu, half_v=hv, max_bind_dist=4.0, strict=True,
        )

    # 3. OVERHEAD FACTORY POWERLINES & GANTRY CRANE CABLES (32 `add_rope` spans!)
    for r0, r1, rslack in (
        # Zone 1 BLU Ore Yard powerlines
        ((-2560, -2064, 320), (-1776, -2064, 368), 64),
        ((-2560, -1776, 320), (-1776, -1776, 368), 64),
        ((-1776, -1776, 400), (-1408, -1600, 296), 72),
        ((-1776, -2064, 400), (-1344, -2080, 288), 72),
        ((-1408, -1600, 296), (-640, -1408, 368), 96),
        ((-1408, -1280, 240), (-640, -960, 368), 88),
        ((-2048, -1408, 320), (-1408, -896, 288), 96),
        ((-640, -1280, 368), (0, -1280, 384), 84),
        ((-640, -896, 368), (0, -896, 384), 84),
        # Zone 2 Kiln Yard & Molten Sky-Bridge overhead powerlines + crane cables
        ((0, -1280, 384), (688, -1280, 464), 88),
        ((688, -960, 464), (1152, -912, 544), 72),
        ((1152, -912, 544), (1152, -512, 592), 64),
        ((1520, -912, 544), (1520, -512, 592), 64),
        ((1152, -512, 592), (1152, 64, 560), 76),
        ((1520, -512, 592), (1520, 64, 560), 76),
        ((688, -1408, 448), (1536, -1536, 416), 112),
        ((384, -1856, 416), (1536, -1856, 416), 128),
        ((832, -464, 512), (1152, -480, 560), 56),
        # Zone 3 Blast-Furnace Turbine Hall ceiling crane & conduit cables
        ((1472, 256, 624), (832, 256, 624), 48),
        ((1472, 512, 624), (832, 512, 624), 48),
        ((512, 256, 624), (-144, 640, 624), 64),
        ((512, 512, 624), (-144, 928, 624), 64),
        ((-144, 640, 624), (-896, 640, 624), 64),
        ((-144, 928, 624), (-896, 1280, 624), 72),
        ((-896, 1280, 624), (-1344, 1408, 624), 56),
        # Zone 4 Smelting Corridor & Crucible Core crane cables
        ((640, 1280, 624), (1536, 1280, 624), 56),
        ((896, 960, 624), (1984, 960, 624), 64),
        ((1760, 320, 640), (1760, -464, 848), 88),
        ((2272, 320, 640), (2272, -464, 848), 88),
        ((1824, -512, 544), (1824, -400, 408), 16),
        ((2144, -512, 544), (2144, -400, 408), 16),
        ((1984, -320, 740), (1984, -464, 864), 32),
    ):
        m.add_rope(r0, r1, slack=rslack, width=2.5)

    # 4. SOFT ADDITIVE INDUSTRIAL LAMP HALOS (34 `add_light_glow` sprites!)
    for gx, gy, gz, gcol, gscale in (
        (-2552, -1776, 280, "215 235 255", 0.35),
        (-2552, -2064, 280, "215 235 255", 0.35),
        (-1776, -1920, 248, "215 235 255", 0.40),
        (-1152, -516, 192, "215 235 255", 0.30),
        (-568, -912, 244, "230 238 252", 0.35),
        (-568, -1264, 244, "230 238 252", 0.35),
        (-256, -1088, 316, "235 240 250", 0.40),
        (744, -912, 404, "230 238 252", 0.35),
        (1168, -968, 428, "230 238 252", 0.35),
        (1520, -968, 428, "230 238 252", 0.35),
        (1344, -480, 508, "235 242 255", 0.45),
        (752, -464, 132, "195 225 255", 0.35),
        (1056, -640, 148, "195 225 255", 0.35),
        (1168, 136, 444, "220 234 252", 0.35),
        (1520, 136, 444, "220 234 252", 0.35),
        (1024, 384, 650, "205 226 255", 0.45),
        (320, 384, 650, "205 226 255", 0.45),
        (-320, 832, 650, "205 226 255", 0.45),
        (-512, 1280, 650, "205 226 255", 0.45),
        (-1152, 1280, 650, "205 226 255", 0.45),
        (0, 592, 650, "205 226 255", 0.40),
        (832, 1280, 650, "215 230 252", 0.40),
        (1536, 960, 650, "215 230 252", 0.40),
        (1984, 960, 650, "215 230 252", 0.40),
        (1816, 760, 556, "215 230 252", 0.35),
        (2152, 760, 556, "215 230 252", 0.35),
        (1984, 16, 718, "210 228 252", 0.45),
        (1984, -192, 632, "210 228 252", 0.45),
        (2640, -1152, 528, "225 235 250", 0.30),
        # Warm molten glow sprites inside pit, slag troughs & recessed molten core behind shutters
        (1984, -512, 232, "255 135 45", 0.78),
        (1984, -512, 344, "255 152 58", 0.55),
        (1824, -192, 364, "255 142 50", 0.45),
        (2144, -192, 364, "255 142 50", 0.45),
        (1984, -764, 456, "255 150 42", 0.90),
        (1928, -764, 456, "255 135 38", 0.65),
        (2040, -764, 456, "255 135 38", 0.65),
        (1984, -792, 424, "255 178 64", 0.85),
        (1280, -2432, 160, "255 135 48", 0.65),
    ):
        m.add_light_glow((gx, gy, gz), color=gcol, scale=gscale)

    # 5. 360-DEGREE 1/16-SCALE 3D INDUSTRIAL SKYBOX — CRAGGY MULTI-OCTAVE `add_skybox_ridge` PEAKS & GROUNDED SMELTERS
    # Uses builder.py's craggy multi-octave silhouette generator (`texture_scale=0.0625`, unique `seed` per range)!
    sky_cam = (0.0, 0.0, -4096.0)
    m.add_3d_skybox(
        camera_origin=sky_cam,
        scale=16,
        fog_color="192 200 212",
        fog_start=150.0,
        fog_end=8000.0,
        fog_maxdensity=0.90,
        box_half_xy=1280.0,
        box_z_min=-256.0,
        box_z_max=896.0,
    )
    sx0, sy0, sz0 = sky_cam

    def _craggy_ridge_eval(x: float, y: float, rx0: float, ry0: float, rx1: float, ry1: float, peak_h: float, seed: float) -> float:
        cx, cy = (rx0 + rx1) * 0.5, (ry0 + ry1) * 0.5
        hx, hy = max(1e-3, (rx1 - rx0) * 0.5), max(1e-3, (ry1 - ry0) * 0.5)
        nx_u = (x - cx) / hx
        ny_u = (y - cy) / hy
        env = max(0.0, 1.0 - nx_u * nx_u) * max(0.0, 1.0 - ny_u * ny_u)
        if env <= 0.0:
            return 0.0
        spine = 1.0 - abs(math.sin(nx_u * 2.1 + seed * 1.3 + 0.35 * math.cos(ny_u * 2.4)))
        oct1 = 0.55 + 0.45 * (spine ** 1.35)
        oct2 = 0.18 * (1.0 - abs(math.sin(nx_u * 4.7 - ny_u * 3.1 + seed * 2.7)))
        oct3 = 0.10 * math.cos(nx_u * 8.3 + ny_u * 6.9 + seed * 4.1)
        return max(0.0, peak_h * (env ** 0.65) * max(0.12, oct1 + oct2 + oct3))

    # 4 craggy multi-octave mountain ranges encircling 360° (each nx=3, ny=3 -> 36 sewn skybox tiles, texture_scale=0.0625!)
    sky_ridges = (
        (-1240.0, -1240.0, 1240.0, -240.0, -48.0, 390.0, 1.0, "sky3d_ridge_south"),
        (-1240.0, 220.0, 1240.0, 1240.0, -48.0, 420.0, 2.0, "sky3d_ridge_north"),
        (240.0, -880.0, 1240.0, 880.0, -48.0, 400.0, 3.0, "sky3d_ridge_east"),
        (-1240.0, -880.0, -240.0, 880.0, -48.0, 370.0, 4.0, "sky3d_ridge_west"),
    )
    for rx0, ry0, rx1, ry1, base_z, peak_h, seed_val, rlbl in sky_ridges:
        w_rx0, w_ry0, w_rx1, w_ry1 = sx0 + rx0, sy0 + ry0, sx0 + rx1, sy0 + ry1
        m.add_skybox_ridge(
            (w_rx0, w_ry0, sz0 + base_z - 32.0),
            (w_rx1, w_ry1, sz0 + base_z),
            "NATURE/BLENDGROUNDTOGRAVEL006",
            peak_height=peak_h,
            nx=3, ny=3,
            seed=seed_val,
            alpha_fn=lambda x, y: 128.0 + 105.0 * math.sin(x * 0.012 + y * 0.010),
            power=3,
            texture_scale=0.0625,
            label=rlbl,
        )

    def _sky_ground_z(px: float, py: float) -> float:
        best = sz0 - 48.0
        for rx0, ry0, rx1, ry1, base_z, peak_h, seed_val, _ in sky_ridges:
            w_rx0, w_ry0, w_rx1, w_ry1 = sx0 + rx0, sy0 + ry0, sx0 + rx1, sy0 + ry1
            if w_rx0 <= px <= w_rx1 and w_ry0 <= py <= w_ry1:
                fe = _smooth_feather(px, py, w_rx0, w_ry0, w_rx1, w_ry1, 0.14)
                z = sz0 + base_z + _craggy_ridge_eval(px, py, w_rx0, w_ry0, w_rx1, w_ry1, peak_h, seed_val) * fe
                if z > best:
                    best = z
        return best

    # Pitched-roof 1/16-scale distant industrial smelter complexes embedded into ridges (NO flat boxes!)
    sky_smelters = (
        (-520.0, -560.0, 140.0, 96.0, 112.0, 44.0, "BRICK/WALL028", "METAL/METALROOF005A", "sky3d_smelter_sw"),
        (460.0, -600.0, 160.0, 112.0, 128.0, 48.0, "BRICK/WALL029", "METAL/METALROOF005A", "sky3d_smelter_se"),
        (560.0, -64.0, 144.0, 128.0, 136.0, 52.0, "BRICK/WALL029", "METAL/METALROOF005A", "sky3d_smelter_e"),
        (520.0, 520.0, 152.0, 104.0, 132.0, 48.0, "METAL/WALL011D", "METAL/IMETAL005", "sky3d_smelter_ne"),
        (-520.0, 520.0, 152.0, 104.0, 124.0, 44.0, "CONCRETE/CONCRETEWALL013B", "METAL/IMETAL005", "sky3d_smelter_nw"),
        (-560.0, -80.0, 136.0, 112.0, 118.0, 44.0, "METAL/WALL014B_HARBOR", "METAL/IMETAL005", "sky3d_smelter_w"),
    )
    for scx, scy, sw, sd, sh, sgable, wmat, rmat, slbl in sky_smelters:
        wx, wy = sx0 + scx, sy0 + scy
        gz = _sky_ground_z(wx, wy)
        top_z = gz + sh
        # Foundation sinks deeply into the ridge (sz0 - 160 .. top_z) -> 0 floating gaps!
        m.add_box((wx - sw * 0.5, wy - sd * 0.5, sz0 - 160.0), (wx + sw * 0.5, wy + sd * 0.5, top_z), material=wmat, label=slbl)
        _add_gable_roof(
            m, wx - sw * 0.5, wy - sd * 0.5, wx + sw * 0.5, wy + sd * 0.5, top_z, sgable,
            ridge_axis="x", wall_mat=wmat, roof_mat=rmat, overhang=6.0, label=f"{slbl}_gable",
        )
        # Twin grounded skybox smokestacks planted directly into the smelter roof ridge (embedded 8 units -> 0 floating!)
        m.add_prop("models/props_mining/smoke_stack_skybox001.mdl", (wx - sw * 0.24, wy, top_z + sgable - 10.0), angles=(0, 0, 0), solid=0)
        m.add_prop("models/props_mining/smoke_stack_skybox001.mdl", (wx + sw * 0.24, wy, top_z + sgable - 10.0), angles=(0, 90, 0), solid=0)
        m.add_prop("models/props_2fort/chimney_skybox002.mdl", (wx, wy + sd * 0.22, top_z + sgable * 0.5 - 4.0), angles=(0, 0, 0), solid=0)

    # Additional ridge-grounded skybox rock outcrops & smokestacks snapped mathematically to `_sky_ground_z` (0 floating!)
    for sp_mdl, rpx, rpy, ryaw in (
        ("models/props_mining/smoke_stack_skybox001.mdl", 64.0, -560.0, 20),
        ("models/props_mining/smoke_stack_skybox001.mdl", -192.0, -580.0, 110),
        ("models/props_mining/smoke_stack_skybox001.mdl", 160.0, 620.0, 35),
        ("models/props_2fort/chimney_skybox004.mdl", -240.0, 600.0, 150),
        ("models/props_badlands/rock001_skybox.mdl", -260.0, -780.0, 35),
        ("models/props_badlands/rock002_skybox.mdl", 280.0, -760.0, 145),
        ("models/props_badlands/rock001_skybox.mdl", 780.0, -280.0, 80),
        ("models/props_badlands/rock002_skybox.mdl", 760.0, 260.0, 210),
        ("models/props_badlands/rock001_skybox.mdl", -780.0, -320.0, 120),
        ("models/props_badlands/rock002_skybox.mdl", -760.0, 300.0, 290),
    ):
        wpx, wpy = sx0 + rpx, sy0 + rpy
        wpz = _sky_ground_z(wpx, wpy) - 6.0
        m.add_prop(sp_mdl, (wpx, wpy, wpz), angles=(0, ryaw, 0), solid=0)

    # ==================================================================
    # BESPOKE CRUCIBLE CORE FINALE CLIMAX ENTITIES (`crucible_finale_relay`)
    # ==================================================================
    m.vmf.add_entity(
        Entity(
            classname="ambient_generic",
            properties={
                "targetname": "sfx_crucible_klaxon",
                "origin": "1984 -512 520",
                "message": "ambient/alarms/doomsday_lift_alarm.wav",
                "health": "10",
                "radius": "3600",
                "spawnflags": "49",
            },
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="ambient_generic",
            properties={
                "targetname": "sfx_crucible_detonate",
                "origin": "1984 -512 420",
                "message": "ambient/explosions/citadel_end_explosion1.wav",
                "health": "10",
                "radius": "4096",
                "spawnflags": "49",
            },
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="env_shake",
            properties={
                "targetname": "crucible_quake",
                "origin": "1984 -512 420",
                "amplitude": "14",
                "radius": "2800",
                "duration": "3.5",
                "frequency": "60",
                "spawnflags": "1",
            },
        )
    )
    for idx, bz in ((1, 416), (2, 512)):
        m.vmf.add_entity(
            Entity(
                classname="env_explosion",
                properties={
                    "targetname": f"crucible_boom_{idx}",
                    "origin": f"1984 -512 {bz}",
                    "iMagnitude": "200",
                    "iRadiusOverride": "0",
                    "spawnflags": "1",
                },
            )
        )
    m.vmf.add_entity(
        Entity(
            classname="light",
            properties={
                "targetname": "crucible_flare_light",
                "origin": "1984 -512 448",
                "_light": "255 185 80 1200",
                "style": "0",
                "spawnflags": "1",  # Initially dark; ignited on climax!
            },
        )
    )
    finale_relay = Entity(
        classname="logic_relay",
        properties={"targetname": "crucible_finale_relay", "origin": "1984 -352 560", "StartDisabled": "0"},
    )
    # Kinetic environmental state change (steel furnace shutters open in 0.47s revealing blazing molten core!)
    finale_relay.add_connection("OnTrigger", "crucible_shutter_w", "Open", delay=0.0, refire=1)
    finale_relay.add_connection("OnTrigger", "crucible_shutter_e", "Open", delay=0.0, refire=1)
    finale_relay.add_connection("OnTrigger", "sfx_crucible_klaxon", "PlaySound", delay=0.0, refire=1)
    finale_relay.add_connection("OnTrigger", "crucible_quake", "StartShake", delay=0.0, refire=1)
    finale_relay.add_connection("OnTrigger", "crucible_core_surge_light", "TurnOn", delay=0.05, refire=1)
    finale_relay.add_connection("OnTrigger", "crucible_flare_light", "TurnOn", delay=0.05, refire=1)
    finale_relay.add_connection("OnTrigger", "crucible_core_steam_w", "TurnOn", delay=0.05, refire=1)
    finale_relay.add_connection("OnTrigger", "crucible_core_steam_e", "TurnOn", delay=0.05, refire=1)
    finale_relay.add_connection("OnTrigger", "crucible_core_sparks_w", "StartSpark", delay=0.05, refire=1)
    finale_relay.add_connection("OnTrigger", "crucible_core_sparks_e", "StartSpark", delay=0.05, refire=1)
    finale_relay.add_connection("OnTrigger", "crucible_boom_1", "Explode", delay=0.10, refire=1)
    finale_relay.add_connection("OnTrigger", "sfx_crucible_detonate", "PlaySound", delay=0.10, refire=1)
    finale_relay.add_connection("OnTrigger", "crucible_boom_2", "Explode", delay=0.45, refire=1)
    m.vmf.add_entity(finale_relay)

    # ==================================================================
    # LAYER 3: TARGETED PLAYER-CLIPPING OVER INACCESSIBLE ROOFS, SPINES, ARCHES & GANTRIES
    # Intentional walkable high-ground decks remain 100% open & walkable!
    # ==================================================================
    for clip_mins, clip_maxs, clip_lbl in (
        # Outer perimeter containment up to Z=1536 (matched cleanly to lowered 3D skybox vista parapets!)
        ((-3072, -2304, 256), (-1408, -2176, 1536), "clip_rim_south_w"),
        ((-1408, -2304, 256), (448, -2176, 1536), "clip_rim_south_mid"),
        ((448, -2304, 240), (1920, -2176, 1536), "clip_rim_south_vista"),
        ((1920, -2304, 704), (2944, -2176, 1536), "clip_rim_south_bastion"),
        ((-3072, 1600, 464), (2944, 1728, 1536), "clip_rim_north"),
        ((-3072, -2176, 288), (-2944, 1600, 1536), "clip_rim_west"),
        ((2816, -2176, 480), (2944, 1600, 1536), "clip_rim_east"),
        # Interior mesas, spines & towers (open cleanly above carved West Ore-Quarry, SW Turbine Sub-Bay & West Turbine Wing!)
        ((-2944, -512, 704), (-2048, 1600, 1536), "clip_mesa_west_outer"),
        ((-2944, -1408, 288), (-2784, -512, 1536), "clip_mesa_west_sw_rim"),
        ((-2048, -544, 560), (-1408, 768, 1536), "clip_mesa_west_inner_s"),
        ((-2048, 768, 832), (-1920, 1600, 1536), "clip_mesa_west_inner_n"),
        ((-1408, -512, 640), (-960, 128, 1536), "clip_mesa_central_west"),
        ((-864, -2176, 352), (0, -1792, 1536), "clip_ridge_south_slag"),
        ((-256, -768, 480), (0, -512, 1536), "clip_abut_z1_ne"),
        ((-960, -512, 608), (640, 128, 1536), "clip_spine_central"),
        ((0, -864, 544), (640, -512, 1536), "clip_spine_ramp1_north"),
        ((1536, -1408, 768), (1664, 768, 1536), "clip_spine_east_foundry"),
        ((1536, -2176, 544), (1920, -2048, 1536), "clip_collar_red_kiln_s"),
        ((1536, -1504, 672), (1920, -1408, 1536), "clip_collar_red_kiln_n"),
        ((1920, -2176, 720), (2816, -1408, 1536), "clip_se_bastion_roof"),
        ((2144, -2176, 656), (2720, -1760, 720), "clip_red_finale_spawn_roof"),
        # Spawn roofs & non-walkable building roofs/overpasses/arches
        ((-2956, -2188, 336), (-2548, -1620, 1536), "clip_blu_yard_spawn_roof"),
        ((-2944, -1632, 304), (-2432, -1408, 1536), "clip_blu_exit2_roof"),
        ((0, -2188, 416), (428, -1684, 1536), "clip_blu_kiln_spawn_roof"),
        ((1524, -2060, 416), (1932, -1492, 1536), "clip_red_kiln_spawn_roof"),
        ((-1420, 372, 416), (-980, 972, 1536), "clip_mid_spawn_roof"),
        ((-1840, -2176, 352), (-1712, -1728, 1536), "clip_z1_ore_overpass"),
        ((-1600, -1744, 304), (-1408, -1680, 1536), "clip_z1_loading_dock_wing"),
        ((-1568, -2176, 288), (-1312, -2112, 1536), "clip_z1_south_baffle"),
        ((-1424, -1488, 208), (-1264, -1168, 1536), "clip_z1_bend_house"),
        ((-1280, -800, 288), (-256, -512, 1536), "clip_z1_north_flank_roof"),
        ((-720, -1552, 400), (-560, -784, 1536), "clip_cp1_gatehouse"),
        ((640, -1280, 480), (736, -896, 1536), "clip_ramp1_crest_portal"),
        ((0, -1536, 512), (576, -1312, 1536), "clip_z2_ramp1_divider"),
        ((192, -1712, 512), (320, -1520, 1536), "clip_z2_south_kiln_bridge"),
        ((640, -1536, 528), (1536, -1408, 1536), "clip_z2_kiln_yard_conveyor"),
        ((-2032, -1712, 256), (-1840, -1488, 1536), "clip_z1_ore_shed_cupola"),
        ((816, -976, 560), (1552, -848, 1536), "clip_skybridge_south_gate"),
        ((640, -544, 512), (1024, -384, 1536), "clip_steam_pumphouse"),
        ((1104, -544, 528), (1536, -448, 1536), "clip_skybridge_gantry"),
        ((832, 16, 672), (1536, 144, 1536), "clip_turbine_east_intake"),
        ((-1408, 128, 704), (1536, 768, 1536), "clip_turbine_hall_roof_s"),
        ((-1920, 768, 704), (576, 1600, 1536), "clip_turbine_hall_roof_n"),
        ((-64, 1408, 512), (576, 1440, 1536), "clip_z4_ramp2_divider"),
        ((576, 1440, 544), (2368, 1600, 1536), "clip_north_smelting_flank_roof"),
        ((560, 752, 704), (2384, 1456, 1536), "clip_smelting_corridor_roof"),
        ((2352, -80, 592), (2832, 784, 1536), "clip_z4_east_annex_roof"),
        ((1760, -616, 864), (2208, -456, 1536), "clip_crucible_gantry"),
        ((2464, -1408, 576), (2816, -64, 1536), "clip_red_vestibule_roof"),
    ):
        m.add_box(clip_mins, clip_maxs, material="TOOLS/TOOLSPLAYERCLIP", label=clip_lbl)

    # ==================================================================
    # 4-POINT VALVE-SCALE PAYLOAD SYSTEM (`cart_style="bomb"`, ~13,800 HU, <= 59% Axis-Aligned!)
    # Features 4 dramatic off-axis diagonal sweeps (Zone 1 Ore Yard 32 deg, Zone 2 Kiln Sweep 32/27 deg,
    # Zone 3 Grand Turbine Cathedral 35/41 deg, Zone 4 Smelting Hall 21 deg)!
    # ==================================================================
    def _track_arc(cx: float, cy: float, r: float, a0_deg: float, a1_deg: float, n_steps: int, z: float) -> list[tuple[float, float, float]]:
        return [
            (
                round(cx + r * math.cos(math.radians(a0_deg + (a1_deg - a0_deg) * (k / n_steps))), 1),
                round(cy + r * math.sin(math.radians(a0_deg + (a1_deg - a0_deg) * (k / n_steps))), 1),
                z,
            )
            for k in range(n_steps + 1)
        ]

    path_points = (
        [
            (-2432, -1920, 64),   # Start on elevated BLU Iron-Ore Dispatch Deck (+X)
            (-2176, -1920, 64),   # Dispatch descent top
            (-1856, -1920, 12),   # Dispatch 1:6 descent -> 1:12 easing
            (-1728, -1920, 2),    # Dispatch easing foot onto Z=2 apron (ZERO grade contact!)
            (-1408, -1920, 2),    # Begin 35-deg NE diagonal sweep across Ore Yard!
            (-832, -1088, 2),     # Enter widened 352-HU CP 1 Gatehouse Choke
            (-256, -1088, 2),     # CP 1 - Ore Hopper Yard
            (-64, -1088, 2),      # Ramp 1 smooth 1:8 easing foot
            (64, -1088, 18),      # Ramp 1 easing crest -> 1:4.06 main ramp
            (640, -1088, 160),    # Ramp 1 crest
            (736, -1088, 160),    # Exit Ramp 1 Crest Portal -> smooth R=120 right sweep into Kiln Yard
        ]
        + _track_arc(736, -1208, 120, 90, 0, 4, 160)[1:]
        + [(856, -1384, 160)]
        + _track_arc(1100, -1584, 244, 180, 360, 8, 160)
        + [
            (1344, -1312, 160),   # Straighten North toward Sky-Bridge South Gatehouse
            (1344, -1024, 160),   # Sky-Bridge smooth 1:8 easing foot
            (1344, -896, 176),    # Sky-Bridge easing crest -> 1:4 climb
            (1344, -512, 272),    # Sky-Bridge arched crown
            (1344, -448, 272),    # Crown crest end
            (1344, -256, 224),    # Sky-Bridge 1:4 descent -> 1:8 easing
            (1344, -128, 208),    # CP 2 - Molten Sky-Bridge
            (1344, 384, 208),     # Turn -X into widened East Turbine Bay
            (960, 384, 208),      # East Turbine descent top
            (768, 384, 172),      # East Turbine 1:5.33 -> 1:10.7 easing
            (640, 384, 160),      # East Turbine descent foot into Multilevel Turbine Cathedral!
            (544, 384, 160),      # Begin wide smooth S-sweep across Multilevel Molten Crossing Viaduct!
            (416, 432, 160),
            (256, 520, 160),
            (80, 624, 160),
            (-96, 688, 160),
            (-240, 720, 160),
        ]
        + _track_arc(-384, 976, 256, 270, 90, 8, 160)
        + [
            (-320, 1232, 160),    # CP 3 - Turbine Hall
            (-128, 1232, 160),    # Ramp 2 smooth 1:8 easing foot
            (0, 1232, 176),       # Ramp 2 easing crest -> 1:4 main climb
            (576, 1232, 320),     # Ramp 2 crest
            (704, 1232, 320),     # Begin full-span SE diagonal across Warm-Lit RED Refractory Smelting Hall!
            (1856, 960, 320),     # East Smelting Hall bend
            (1984, 832, 320),     # Diagonal entry into widened 384-HU Smelting South Portal
            (1984, 384, 320),     # Crucible Core approach smooth 1:10.7 easing foot
            (1984, 256, 332),     # Crucible Core easing crest -> 1:4.92 climb
            (1984, 0, 384),       # Crucible Core deck crest
            (1984, -384, 384),    # CP 4 - Crucible Core (Octagonal Molten Shaft!)
        ]
    )
    checkpoints = [
        (path_points.index((-256, -1088, 2)), "Ore Hopper Yard"),
        (path_points.index((1344, -128, 208)), "Molten Sky-Bridge"),
        (path_points.index((-320, 1232, 160)), "Turbine Hall"),
        (len(path_points) - 1, "Crucible Core"),
    ]
    pl_info = m.add_payload_system(
        path_points=path_points,
        checkpoints=checkpoints,
        cart_style="bomb",
        railbed_material="CONCRETE/CONCRETEFLOOR007",
        timer_length=360,
        setup_length=60,
        time_bonus_per_cap=150,
        max_speed=100.0,
    )

    # Explicit Stage 1 Valve-spec respawn waves on round start (`logic_auto` -> `tf_gamerules`)!
    round_init = Entity(
        classname="logic_auto",
        properties={"targetname": "foundry_round_init", "origin": "-2368 -1920 256", "spawnflags": "0"},
    )
    for out_evt in ("OnMapSpawn", "OnMultiNewRound"):
        round_init.add_connection(out_evt, "tf_gamerules", "SetBlueTeamRespawnWaveTime", "3", delay=0.1)
        round_init.add_connection(out_evt, "tf_gamerules", "SetRedTeamRespawnWaveTime", "7", delay=0.1)
    m.vmf.add_entity(round_init)

    # ==================================================================
    # WIRE 60s DUAL-EXIT SETUP UNLOCK, 4-CP SPAWN PROGRESSION & CRUCIBLE FINALE CLIMAX!
    # ==================================================================
    vmf = m.build()
    final_path_node = pl_info["path_nodes"][-1]
    for ent in vmf.entities:
        tname = ent.properties.get("targetname")
        if ent.classname == "team_round_timer" and tname == "pl_round_timer":
            for trig_n in blu_yard_room["door_triggers"]:
                ent.add_connection("OnSetupFinished", trig_n, "Enable", refire=1)
            for door_n in blu_yard_room["doors"]:
                ent.add_connection("OnSetupFinished", door_n, "Open", refire=1)
        elif ent.classname == "team_control_point" and tname == "pl_cp_1":
            ent.add_connection("OnCapTeam2", red_kiln_room["spawns"], "Disable", refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["red_spawns"], "Enable", refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["red_door_trig"], "Enable", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "3", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetRedTeamRespawnWaveTime", "6", refire=1)
        elif ent.classname == "team_control_point" and tname == "pl_cp_2":
            ent.add_connection("OnCapTeam2", blu_yard_room["spawns"], "Disable", refire=1)
            for key in ("spawns", "respawnroom", "visualizer", "door_trigger"):
                if blu_kiln_room.get(key):
                    ent.add_connection("OnCapTeam2", blu_kiln_room[key], "Enable", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "3", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetRedTeamRespawnWaveTime", "6", refire=1)
        elif ent.classname == "team_control_point" and tname == "pl_cp_3":
            # RED leaves Turbine Mid Spawn -> Dual-Exit Screened RED Bastion Spawn
            ent.add_connection("OnCapTeam2", mid_spawn["red_spawns"], "Disable", refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["red_door_trig"], "Disable", refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["door"], "Close", refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["red_evict"], "Enable", delay=0.0, refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["red_evict"], "Disable", delay=1.0, refire=1)
            ent.add_connection("OnCapTeam2", red_finale_room["spawns"], "Enable", refire=1)
            ent.add_connection("OnCapTeam2", red_finale_room["respawnroom"], "Enable", refire=1)
            for vz_n in red_finale_room["visualizers"]:
                ent.add_connection("OnCapTeam2", vz_n, "Enable", refire=1)
            for tr_n in red_finale_room["door_triggers"]:
                ent.add_connection("OnCapTeam2", tr_n, "Enable", refire=1)

            # BLU leaves Kiln Forward Spawn -> captures Turbine Mid Spawn
            ent.add_connection("OnCapTeam2", blu_kiln_room["spawns"], "Disable", refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["room"], "SetTeam", "3", delay=0.5, refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["blu_spawns"], "Enable", delay=0.5, refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["blu_door_trig"], "Enable", delay=0.5, refire=1)

            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "2", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetRedTeamRespawnWaveTime", "7", refire=1)
        elif ent.classname == "path_track" and tname == final_path_node:
            # Pause timer immediately at 0.0s, trigger molten core shutter reveal (full open in 0.47s!),
            # delay CaptureCurrentCP to 0.7s (100% shutter travel complete!), and fire RoundWin at 1.2s!
            from tf2_forge.maps.vmf import Connection
            ent.add_connection("OnPass", "pl_round_timer", "Pause", delay=0.0, refire=1)
            ent.add_connection("OnPass", "crucible_finale_relay", "Trigger", delay=0.0, refire=1)
            updated_conns = []
            for c in ent.connections:
                if c.input_name == "CaptureCurrentCP":
                    updated_conns.append(Connection(c.output, c.target, c.input_name, c.param, delay=0.7, refire=c.refire))
                elif c.target == "pl_blu_win" and c.input_name == "RoundWin":
                    updated_conns.append(Connection(c.output, c.target, c.input_name, c.param, delay=1.2, refire=c.refire))
                else:
                    updated_conns.append(c)
            ent.connections = updated_conns

    return vmf
