"""3-Point Pacific Northwest Alpine Payload map (`pl_pinecrest_sluice`).

Inspired by `pl_swiftwater_final1`, built around a tight double-S alpine timber &
hydroelectric canal layout (~9,470 HU total track length, ~3,000-3,260 HU per CP)
using Valve's standard 50 / 70 / 90 HU/s cart speeds (`max_speed=100.0`):

  - CP 1 "Timber Yard Gatehouse"      : ~2,986 HU (~60s @ 1x / ~33s @ 3x)
  - CP 2 "Emerald Creek Hydro Lock"   : ~3,262 HU (~65s @ 1x / ~36s @ 3x)
  - CP 3 "Pinecrest Hydro Spillway"   : ~3,221 HU (~64s @ 1x / ~36s @ 3x)
  - Full uncontested push             : ~3m 09s @ 1x / ~1m 45s @ 3x

Features:
  - Crisp alpine daylight (`sky_trainyard_01`) with solid `LightmappedGeneric`
    grass (`NATURE/GRASS_01`), gravel (`NATURE/GRAVELGROUND001`), mossy rock
    cliffs (`NATURE/ROCKWALL006`/`003`), cedar timber (`WOOD/WOOD_WALL004`/`007`),
    and hydroelectric concrete/brick (`CONCRETE/CONCRETEWALL011`, `BRICK/WALL028`).
  - Dense Pacific Northwest greenery: pine clusters, varied individual pines,
    shrub clusters, fallen logs, stumps, and mossy forest boulders.
  - Sunken walkable Emerald Creek gorge (`Z=0`) with shallow water under a
    timber-and-steel logging trestle (`bridge_support1`), full-width unobstructed
    exit stairs on both banks, and health/ammo pickups (genuine through-flank).
  - 1:4 hillside switchback climb (`14.0 deg`, +160 HU over 640 HU run) past a
    gabled Lumber Mill Watchtower into the Concrete Hydro Lock.
  - CP 2-unlocked BLU Forward Spawn tucked into the hillside north of CP 2.
  - Warm-lit concrete Hydro Intake Tunnel lined with `props_hydro` pipes, a
    mid-tunnel gantry arch, elevated defender catwalk, and a sheltered south
    flank tunnel emerging at a second angle in RED's powerhouse courtyard.
  - Real recessed Spillway Pit (`Z=64..288`) carved out of the powerhouse deck
    with glowing emerald water, `water_machinery2` turbines, `dam_pipes`, overhead
    steel gantry, hazard handrails, teal/amber pit lighting, and kill trigger.

Build & play:
    tf2-forge maps build maps/pl_pinecrest_sluice.py --profile fast --check-assets --install --json
    tf2-forge play maps/pl_pinecrest_sluice.py --json
"""

from __future__ import annotations

from tf2_forge.maps import Brush, Entity, MapBuilder, VMFMap


def _add_alpine_cliff(
    m: MapBuilder,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    base_z: float,
    top_z: float,
    *,
    recess_side: str = "none",
    recess_depth: float = 96.0,
    lower_mat: str = "NATURE/ROCKWALL003A",
    upper_mat: str = "NATURE/ROCKWALL010B",
    cap_mat: str = "NATURE/GRASSFLOOR002A",
    label: str,
) -> None:
    """Create a recessed two-tier mossy alpine cliff wall with a grassy mid-ledge."""
    mid_z = base_z + (top_z - base_z) * 0.52
    m.add_box(
        (x0, y0, base_z),
        (x1, y1, mid_z),
        material=lower_mat,
        face_materials={"top": cap_mat},
        label=f"{label}_low",
    )
    hx0, hy0, hx1, hy1 = x0, y0, x1, y1
    if recess_side == "+y":
        hy0 = min(hy1 - 48.0, hy0 + recess_depth)
    elif recess_side == "-y":
        hy1 = max(hy0 + 48.0, hy1 - recess_depth)
    elif recess_side == "+x":
        hx0 = min(hx1 - 48.0, hx0 + recess_depth)
    elif recess_side == "-x":
        hx1 = max(hx0 + 48.0, hx1 - recess_depth)
    elif recess_side == "all":
        hx0 = min(hx1 - 48.0, hx0 + recess_depth)
        hx1 = max(hx0 + 48.0, hx1 - recess_depth)
        hy0 = min(hy1 - 48.0, hy0 + recess_depth)
        hy1 = max(hy0 + 48.0, hy1 - recess_depth)
    if hx1 > hx0 + 8.0 and hy1 > hy0 + 8.0:
        m.add_box(
            (hx0, hy0, mid_z),
            (hx1, hy1, top_z),
            material=upper_mat,
            face_materials={"top": cap_mat},
            label=f"{label}_high",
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
    """Add a world-brush water volume with nodraw on hidden faces."""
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
    label: str,
) -> None:
    """Add a pitched gable roof built from two opposing wedge brushes."""
    rx0, ry0, rx1, ry1 = x0 - overhang, y0 - overhang, x1 + overhang, y1 + overhang
    z1 = z0 + peak_height
    if ridge_axis == "x":
        ym = (ry0 + ry1) * 0.5
        m.add_ramp(
            (rx0, ry0, z0), (rx1, ym, z1),
            ascend_toward="+y", material=wall_mat, slope_material=roof_mat, label=f"{label}_s",
        )
        m.add_ramp(
            (rx0, ym, z0), (rx1, ry1, z1),
            ascend_toward="-y", material=wall_mat, slope_material=roof_mat, label=f"{label}_n",
        )
    else:
        xm = (rx0 + rx1) * 0.5
        m.add_ramp(
            (rx0, ry0, z0), (xm, ry1, z1),
            ascend_toward="+x", material=wall_mat, slope_material=roof_mat, label=f"{label}_w",
        )
        m.add_ramp(
            (xm, ry0, z0), (rx1, ry1, z1),
            ascend_toward="-x", material=wall_mat, slope_material=roof_mat, label=f"{label}_e",
        )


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
    trim_mat: str = "WOOD/WOOD_BEAM01",
    door_sides: tuple[str, ...] = ("south", "east"),
    door_width: float = 128.0,
    door_height: float = 128.0,
    roof_deck: bool = False,
    gable_height: float = 0.0,
    gable_axis: str = "x",
    light_color: str = "255 218 160 360",
    label: str = "bldg",
) -> None:
    """Build a walkable TF2 building with openings, trim, flat/gabled roof, and interior light."""
    t = 16.0
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5

    if z0 > 0:
        m.add_box((x0, y0, z0 - 16.0), (x1, y1, z0), material=floor_mat, label=f"{label}_floor")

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

    m.add_light((cx, cy, z1 - 36.0), color=light_color)
    # `light_fluorescent_farm_124.mdl` extends +117.5 HU upward from origin
    m.add_prop(
        "models/props_lights/light_fluorescent_farm_124.mdl",
        (cx, cy, z1 - 117.0),
        angles=(0, 0, 0),
        solid=0,
    )


def _add_pine_tree(m: MapBuilder, x: float, y: float, z: float, *, kind: str = "small", yaw: float = 0.0, solid: int = 0) -> None:
    """Place a grounded pine tree model (non-solid by default for clean rim silhouettes)."""
    model_map = {
        "xs": ("models/props_foliage/tree_pine_extrasmall.mdl", 8.0),
        "small": ("models/props_foliage/tree_pine_small.mdl", 10.0),
        "std": ("models/props_foliage/tree_pine01.mdl", 8.0),
        "huge": ("models/props_foliage/tree_pine_huge.mdl", 14.0),
        "4c": ("models/props_foliage/tree_pine01_4cluster.mdl", 12.0),
        "8c": ("models/props_foliage/tree_pine01_8cluster.mdl", 16.0),
    }
    mdl, sink = model_map[kind]
    m.add_prop(mdl, (x, y, z - sink), angles=(0.0, yaw, 0.0), solid=solid)


def _add_shrub(m: MapBuilder, x: float, y: float, z: float, *, kind: str = "sb", yaw: float = 0.0) -> None:
    """Place a grounded foliage shrub/plant (non-solid for smooth combat movement)."""
    mdl_map = {
        "sb": "models/props_swamp/shrub_03b.mdl",
        "sc": "models/props_swamp/shrub_03c.mdl",
        "sw": "models/props_swamp/shrub_03_cluster.mdl",
        "c1": "models/props_foliage/shrub_03_cluster.mdl",
        "c2": "models/props_foliage/shrub_03_cluster02.mdl",
        "a": "models/props_foliage/shrub_03a.mdl",
        "b": "models/props_foliage/shrub_04a.mdl",
        "grass": "models/props_foliage/grass_02_cluster01.mdl",
        "grass2": "models/props_foliage/grass_02_cluster02.mdl",
        "cat": "models/props_foliage/cattails.mdl",
        "ivy": "models/props_foliage/ivy_01.mdl",
    }
    m.add_prop(mdl_map[kind], (x, y, z + 2.0), angles=(0.0, yaw, 0.0), solid=0)


def _add_green_planter(
    m: MapBuilder,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z0: float,
    height: float = 28.0,
    *,
    curb_mat: str = "CONCRETE/CONCRETEWALL003",
    label: str = "planter",
) -> None:
    """Add a raised lush forest-green terraced planter bed with stone/concrete curb."""
    m.add_box(
        (x0, y0, z0),
        (x1, y1, z0 + height),
        material=curb_mat,
        face_materials={"top": "NATURE/GRASSFLOOR002A"},
        label=label,
    )


def _add_cliff_prop(
    m: MapBuilder,
    kind: str,
    x: float,
    y: float,
    z: float,
    *,
    yaw: float = 0.0,
    solid: int = 0,
) -> None:
    """Place a Swiftwater organic forest cliff wall model (non-solid dressing over brush seams)."""
    mdl_map = {
        "c2a": "models/props_forest/cliff_wall_02a.mdl",
        "c2b": "models/props_forest/cliff_wall_02b.mdl",
        "c6": "models/props_forest/cliff_wall_06.mdl",
        "c7": "models/props_forest/cliff_wall_07.mdl",
        "c8": "models/props_forest/cliff_wall_08.mdl",
        "c9": "models/props_forest/cliff_wall_09.mdl",
        "c9a": "models/props_forest/cliff_wall_09a.mdl",
        "c10": "models/props_forest/cliff_wall_10.mdl",
    }
    m.add_prop(mdl_map[kind], (x, y, z), angles=(0.0, yaw, 0.0), solid=solid)


def _add_forest_rock(m: MapBuilder, x: float, y: float, z: float, *, kind: str = "r1", yaw: float = 0.0, sink: float = 16.0, solid: int = 6) -> None:
    """Place a grounded forest boulder prop."""
    mdl_map = {
        "r1": "models/props_forest/rock001.mdl",
        "r2": "models/props_forest/rock002.mdl",
        "r3": "models/props_forest/rock003.mdl",
        "r4": "models/props_forest/rock004.mdl",
        "r6": "models/props_forest/rock006.mdl",
    }
    m.add_prop(mdl_map[kind], (x, y, z - sink), angles=(0.0, yaw, 0.0), solid=solid)


def _add_blu_forward_spawn(
    m: MapBuilder,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    *,
    cp2_name: str,
    init_spawn_names: list[str],
) -> None:
    """Build a BLU forward spawn room opening South (-Y), unlocked when CP 2 is captured."""
    x0, y0, z0 = mins
    x1, y1, z1 = maxs
    t = 32.0
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    exit_w, exit_h = 160.0, 144.0
    room_name = "respawnroom_blu_fwd"
    viz_name = "viz_blu_fwd"
    door_name = "door_blu_fwd"
    locker_name = "prop_resupply_blu_fwd"

    wall_mat = "CONCRETE/CONCRETEWALL011"
    trim_mat = "COALMINES/BLUE_WALL2_MIDDLE"
    floor_mat = "CONCRETE/CONCRETEFLOOR003"
    ceil_mat = "METAL/METALROOF006A"

    # Floor, ceiling, north/west/east walls
    m.add_box((x0 - t, y0 - t, z0 - t), (x1 + t, y1 + t, z0), floor_mat, label="fwd_blu_floor")
    m.add_box((x0 - t, y0 - t, z1), (x1 + t, y1 + t, z1 + t), ceil_mat, label="fwd_blu_ceiling")
    m.add_box((x0 - t, y0 - t, z0), (x0, y1 + t, z1), wall_mat, label="fwd_blu_west")
    m.add_box((x1, y0 - t, z0), (x1 + t, y1 + t, z1), wall_mat, label="fwd_blu_east")
    m.add_box((x0, y1, z0), (x1, y1 + t, z1), trim_mat, label="fwd_blu_north")

    # South exit wall with doorway opening
    ex0 = cx - exit_w * 0.5
    ex1 = cx + exit_w * 0.5
    ez1 = z0 + exit_h
    m.add_box((x0 - t, y0 - t, z0), (ex0, y0, z1), trim_mat, label="fwd_blu_south_w")
    m.add_box((ex1, y0 - t, z0), (x1 + t, y0, z1), trim_mat, label="fwd_blu_south_e")
    m.add_box((ex0, y0 - t, ez1), (ex1, y0, z1), trim_mat, label="fwd_blu_south_top")

    # Blast door blocking doorway until CP 2 is captured
    m.vmf.add_entity(
        Entity(
            classname="func_door",
            properties={
                "targetname": door_name,
                "origin": f"{cx} {y0 - t * 0.5} {(z0 + ez1) * 0.5}",
                "movedir": "-90 0 0",
                "speed": "200",
                "wait": "-1",
                "lip": "8",
                "dmg": "0",
                "spawnflags": "32",
            },
            brushes=[
                Brush.box((ex0, y0 - 20.0, z0), (ex1, y0 - 8.0, ez1), material="METAL/WALL011")
            ],
        )
    )

    # Respawn room trigger (starts disabled until CP 2 captured)
    m.vmf.add_entity(
        Entity(
            classname="func_respawnroom",
            properties={
                "targetname": room_name,
                "TeamNum": "3",
                "StartDisabled": "1",
            },
            brushes=[Brush.box(mins, maxs, material="TOOLS/TOOLSTRIGGER")],
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="func_respawnroomvisualizer",
            properties={
                "targetname": viz_name,
                "origin": f"{cx} {y0 - t * 0.5} {(z0 + ez1) * 0.5}",
                "respawnroomname": room_name,
                "Solidity": "1",
                "solid_to_enemies": "1",
                "vrad_brush_cast_shadows": "0",
                "StartDisabled": "1",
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

    # Forward BLU spawn points (disabled until CP 2 cap)
    fwd_spawn_names: list[str] = []
    for i in range(4):
        sname = f"spawn_blu_fwd_{i + 1}"
        fwd_spawn_names.append(sname)
        sx = (x0 + 64.0) + (i / 3.0) * ((x1 - x0) - 128.0)
        m.vmf.add_entity(
            Entity(
                classname="info_player_teamspawn",
                properties={
                    "targetname": sname,
                    "origin": f"{sx} {y1 - 64.0} {z0 + 16.0}",
                    "angles": "0 270 0",
                    "TeamNum": "3",
                    "StartDisabled": "1",
                    "SpawnMode": "0",
                },
            )
        )

    # Resupply locker
    m.vmf.add_entity(
        Entity(
            classname="prop_dynamic",
            properties={
                "targetname": locker_name,
                "origin": f"{x1 - 20.0} {cy} {z0}",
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
                "targetname": "regen_blu_fwd",
                "TeamNum": "3",
                "associatedmodel": locker_name,
                "StartDisabled": "1",
            },
            brushes=[Brush.box((x1 - 72.0, cy - 48.0, z0), (x1, cy + 48.0, z0 + 112.0), material="TOOLS/TOOLSTRIGGER")],
        )
    )
    m.add_light((cx, cy, z1 - 28.0), color="210 232 255 300")

    # Wire CP 2 `OnCapTeam2` to switch BLU spawns from initial yard to forward lock
    cp2_ent = next((e for e in m.vmf.entities if e.properties.get("targetname") == cp2_name), None)
    if cp2_ent is not None:
        cp2_ent.add_connection("OnCapTeam2", door_name, "Open", delay=0.2, refire=1)
        cp2_ent.add_connection("OnCapTeam2", room_name, "Enable", delay=0.1, refire=1)
        cp2_ent.add_connection("OnCapTeam2", viz_name, "Enable", delay=0.1, refire=1)
        cp2_ent.add_connection("OnCapTeam2", "regen_blu_fwd", "Enable", delay=0.1, refire=1)
        for sname in fwd_spawn_names:
            cp2_ent.add_connection("OnCapTeam2", sname, "Enable", delay=0.1, refire=1)
        for sname in init_spawn_names:
            cp2_ent.add_connection("OnCapTeam2", sname, "Disable", delay=0.1, refire=1)


def _add_initial_blu_spawn_room(
    m: MapBuilder,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
) -> list[str]:
    """Build initial BLU cedar logging depot spawn room opening East (+X); returns spawn targetnames."""
    x0, y0, z0 = mins
    x1, y1, z1 = maxs
    t = 32.0
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    exit_w, exit_h = 288.0, 144.0
    room_name = "respawnroom_blu_init"
    locker_name = "prop_resupply_blu_init"
    wall_mat = "COALMINES/BLUE_WALL2_MIDDLE"
    floor_mat = "WOOD/WOOD_FLOOR002"
    ceil_mat = "METAL/METALROOF006A"

    m.add_box((x0 - t, y0 - t, z0 - t), (x1 + t, y1 + t, z0), floor_mat, label="blu_init_floor")
    m.add_box((x0 - t, y0 - t, z1), (x1 + t, y1 + t, z1 + t), ceil_mat, label="blu_init_ceiling")
    m.add_box((x0 - t, y0 - t, z0), (x0, y1 + t, z1), wall_mat, label="blu_init_west")
    m.add_box((x0, y0 - t, z0), (x1, y0, z1), wall_mat, label="blu_init_south")
    m.add_box((x0, y1, z0), (x1, y1 + t, z1), wall_mat, label="blu_init_north")

    ey0, ey1, ez1 = cy - exit_w * 0.5, cy + exit_w * 0.5, z0 + exit_h
    m.add_box((x1, y0 - t, z0), (x1 + t, ey0, z1), wall_mat, label="blu_init_east_s")
    m.add_box((x1, ey1, z0), (x1 + t, y1 + t, z1), wall_mat, label="blu_init_east_n")
    m.add_box((x1, ey0, ez1), (x1 + t, ey1, z1), wall_mat, label="blu_init_east_top")

    # Timber overhang & pitched roof outside the spawn facade
    _add_gable_roof(
        m, x0 - t, y0 - t, x1 + t, y1 + t, z1 + t, 96.0,
        ridge_axis="x", wall_mat="WOOD/WOOD_WALL004", roof_mat="METAL/METALROOF006A",
        overhang=24.0, label="blu_init_gable",
    )

    m.vmf.add_entity(
        Entity(
            classname="func_respawnroom",
            properties={"targetname": room_name, "TeamNum": "3", "StartDisabled": "0"},
            brushes=[Brush.box(mins, maxs, material="TOOLS/TOOLSTRIGGER")],
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="func_respawnroomvisualizer",
            properties={
                "origin": f"{x1 + t * 0.5} {cy} {(z0 + ez1) * 0.5}",
                "respawnroomname": room_name,
                "Solidity": "1",
                "solid_to_enemies": "1",
                "vrad_brush_cast_shadows": "0",
                "StartDisabled": "0",
                "spawnflags": "2",
            },
            brushes=[
                Brush.box(
                    (x1, ey0, z0),
                    (x1 + t, ey1, ez1),
                    material="TOOLS/TOOLSNODRAW",
                    face_materials={"east": "OVERLAYS/NO_ENTRY"},
                )
            ],
        )
    )

    init_names: list[str] = []
    for i in range(4):
        sname = f"spawn_blu_init_{i + 1}"
        init_names.append(sname)
        sy = (cy - 96.0) + (i / 3.0) * 192.0
        m.vmf.add_entity(
            Entity(
                classname="info_player_teamspawn",
                properties={
                    "targetname": sname,
                    "origin": f"{x0 + 64.0} {sy} {z0 + 16.0}",
                    "angles": "0 0 0",
                    "TeamNum": "3",
                    "StartDisabled": "0",
                    "SpawnMode": "0",
                },
            )
        )

    m.vmf.add_entity(
        Entity(
            classname="prop_dynamic",
            properties={
                "targetname": locker_name,
                "origin": f"{cx} {y1 - 20.0} {z0}",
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
                "TeamNum": "3",
                "associatedmodel": locker_name,
                "StartDisabled": "0",
            },
            brushes=[Brush.box((cx - 48.0, y1 - 72.0, z0), (cx + 48.0, y1, z0 + 112.0), material="TOOLS/TOOLSTRIGGER")],
        )
    )
    m.add_light((cx, cy, z1 - 32.0), color="230 240 255 340")
    return init_names


def build() -> VMFMap:
    m = MapBuilder(skyname="sky_trainyard_01")

    # Compact double-S alpine skybox: 4864 x 3840 x 1664 HU packing ~9,470 HU of track
    # Floor at Z=0 so Emerald Creek gorge sits naturally at Z=0 while main ground sits at Z=128/288.
    m.add_skybox_shell(
        mins=(-2432, -1920, 0),
        maxs=(2432, 1920, 1664),
        floor_material="NATURE/ROCKGROUND001",
        wall_material="TOOLS/TOOLSSKYBOX",
        ceiling_material="TOOLS/TOOLSSKYBOX",
    )
    m.add_sun(
        origin=(0, 0, 1500),
        pitch=-50,
        yaw=132,
        light="252 236 184 720",
        ambient="124 148 210 460",
    )

    # Outer recessed two-tier mossy alpine perimeter cliffs (zero flat box walls!)
    _add_alpine_cliff(m, -2432, -1920, 2432, -1728, 0, 672, recess_side="-y", recess_depth=96, label="rim_south")
    _add_alpine_cliff(m, -2432, 1792, 2432, 1920, 0, 768, recess_side="+y", recess_depth=64, label="rim_north")
    _add_alpine_cliff(m, -2432, -1728, -2304, 1792, 0, 704, recess_side="-x", recess_depth=64, label="rim_west")
    _add_alpine_cliff(m, 2304, -1728, 2432, 1792, 0, 800, recess_side="+x", recess_depth=64, label="rim_east")

    # ==================================================================
    # 1. BASE GROUND SLABS (Narrow gravel track strips + wide lush green verges!)
    # ==================================================================
    # Zone 1 South Yard: BLU depot + south rail corridor (Z=128)
    m.add_box((-2304, -1728, 0), (-1664, -1152, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_blu_apron")
    m.add_box((-1664, -1728, 0), (-384, -1520, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_z1_south_grass")
    m.add_box((-1664, -1520, 0), (256, -1296, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_z1_track_strip")
    m.add_box((-384, -1728, 0), (256, -1520, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_z1_se_grass")
    m.add_box((-1664, -1296, 0), (-384, -1152, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_z1_north_grass")

    # Zone 1 Forest Gully & CP 1 East approach (Z=128) — narrow 240 HU gravel road framed by lush grass!
    m.add_box((-384, -1296, 0), (-248, 128, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_gully_west_grass")
    m.add_box((-248, -1296, 0), (-8, 128, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_gully_road")
    m.add_box((-8, -1296, 0), (256, 128, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_gully_east_grass")
    m.add_box((-768, -576, 0), (-384, 256, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_cp1_pad")
    m.add_box((-768, 256, 0), (256, 448, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_cp1_north_grass")

    # Zone 2 West bank of Emerald Creek & Switchback base (Z=128)
    m.add_box((-2304, -576, 0), (-1280, 384, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_z2_west_bank")
    m.add_box((-1792, 384, 0), (-1280, 1024, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_z2_ramp_base")
    # Green meadow framing west trestle exit
    m.add_box((-2304, -1152, 0), (-1280, -576, 128), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gnd_z2_sw_meadow")

    # Emerald Creek Gorge bed (Z=0, open sky above, X=-1280..-768, Y=-576..256)
    _add_water_brush(m, -1280, -576, -768, 256, 0, 24, water_mat="WATER/WATER_2FORT", label="emerald_creek_water")
    # Banked mossy walls south & north of creek gorge
    m.add_box((-1280, -608, 0), (-768, -576, 128), material="NATURE/ROCKWALL006A", label="creek_south_retainer")
    m.add_box((-1280, 256, 0), (-768, 288, 128), material="NATURE/ROCKWALL006A", label="creek_north_retainer")

    # Upper Plateau: CP 2 Hydro Lock & Hydro Intake Tunnel (Z=288)
    m.add_box((-2304, 1024, 0), (-768, 1792, 288), material="CONCRETE/CONCRETEWALL006", face_materials={"top": "NATURE/GRAVELGROUND001"}, label="gnd_cp2_west_plateau")
    m.add_box((-768, 960, 0), (768, 1792, 288), material="CONCRETE/CONCRETEWALL006", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_cp2_lock_and_tunnel")
    # Flank tunnel corridor floor south of Intake Tunnel (Z=288)
    m.add_box((-768, 704, 0), (768, 960, 288), material="CONCRETE/CONCRETEWALL006", face_materials={"top": "CONCRETE/CONCRETEFLOOR002"}, label="gnd_flank_corridor")

    # RED Powerhouse Upper Deck (Z=288) — CLEANLY SPLIT AROUND SPILLWAY PIT (1088..1728, -448..128)!
    m.add_box((768, 128, 0), (2304, 1792, 288), material="CONCRETE/CONCRETEWALL006", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_red_north_deck")
    m.add_box((768, -640, 0), (1088, 128, 288), material="CONCRETE/CONCRETEWALL006", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_red_west_deck")
    m.add_box((1728, -640, 0), (2304, 128, 288), material="CONCRETE/CONCRETEWALL006", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_red_east_deck")
    m.add_box((1088, -640, 0), (1728, -448, 288), material="CONCRETE/CONCRETEWALL006", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="gnd_red_south_deck")

    # ==================================================================
    # 2. CARVED INTERIOR MOUNTAIN BLUFFS (Staggered spurs — zero ruler-straight slabs!)
    # ==================================================================
    # South Pine Ridge dividing Zone 1 South Yard from CP 1 / Creek Gorge
    _add_alpine_cliff(m, -1664, -1152, -384, -576, 128, 640, recess_side="all", recess_depth=96, label="ridge_south_pine")
    # Staggered rocky shoulders & grassy spurs breaking up South Pine Ridge's south face
    m.add_box((-1664, -1152, 128), (-1408, -576, 384), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="ridge_south_west_shoulder")
    m.add_box((-1280, -1200, 128), (-1024, -1152, 240), material="NATURE/ROCKWALL006A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="ridge_south_spur_1")
    m.add_box((-704, -1208, 128), (-448, -1152, 296), material="NATURE/ROCKWALL006A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="ridge_south_spur_2")
    # Staggered south rim rock spurs breaking the straight southern wall
    m.add_box((-1824, -1728, 128), (-1536, -1656, 264), material="NATURE/ROCKWALL006A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="rim_south_spur_w")
    m.add_box((-1152, -1728, 128), (-768, -1648, 224), material="NATURE/ROCKWALL006A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="rim_south_spur_c")
    m.add_box((-448, -1728, 128), (-160, -1656, 288), material="NATURE/ROCKWALL006A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="rim_south_spur_e")

    # East Forest Massif filling entire SE quadrant (X=256..2304, Y=-1728..-640)
    _add_alpine_cliff(m, 256, -1728, 2304, -640, 0, 768, recess_side="all", recess_depth=128, label="massif_southeast")
    # East wall hugging Zone 1 Forest Gully (X=256..768, Y=-640..256)
    _add_alpine_cliff(m, 256, -640, 768, 256, 0, 672, recess_side="-x", recess_depth=96, label="bluff_gully_east")
    m.add_box((192, -1024, 128), (256, -704, 240), material="NATURE/ROCKWALL006A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gully_east_spur_s")
    m.add_box((184, -320, 128), (256, -64, 264), material="NATURE/ROCKWALL006A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="gully_east_spur_n")

    # Central Pine Bluff dividing Zone 1 / CP 1 from CP 2 / Hydro Tunnel (solid core)
    _add_alpine_cliff(m, -768, 256, 768, 704, 128, 608, recess_side="all", recess_depth=96, label="bluff_central_core")
    m.add_box((-256, 200, 128), (96, 256, 248), material="NATURE/ROCKWALL006A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="central_bluff_spur")
    # West hillside shoulder under Lumber Mill Watchtower (X=-1280..-768, Y=288..1024, flat deck Z=288)
    m.add_box((-1280, 288, 0), (-768, 1024, 288), material="NATURE/ROCKWALL003A", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="hillside_watchtower_base")

    # West Switchback Mountain Wall (X=-2304..-1792, Y=-576..1792) hugging ramp & CP 2
    _add_alpine_cliff(m, -2304, -576, -1792, 1792, 128, 768, recess_side="+x", recess_depth=112, label="ridge_west_switchback")
    # Extra lower green bank between SW meadow & switchback base
    _add_alpine_cliff(m, -2304, -1152, -1664, -576, 128, 544, recess_side="all", recess_depth=96, label="ridge_sw_corner")

    # NE Powerhouse Alpine Backdrop (X=1856..2304, Y=1408..1792)
    _add_alpine_cliff(m, 1856, 1408, 2304, 1792, 288, 832, recess_side="all", recess_depth=64, label="bluff_ne_backdrop")

    # Swiftwater organic forest cliff models dressing boxy rock seams across every zone!
    _add_cliff_prop(m, "c8", -1024, -1140, 128, yaw=270)
    _add_cliff_prop(m, "c6", -1500, -1650, 128, yaw=90)
    _add_cliff_prop(m, "c7", -576, -1660, 128, yaw=180)
    _add_cliff_prop(m, "c8", 236, -832, 128, yaw=180)
    _add_cliff_prop(m, "c6", 240, -180, 128, yaw=190)
    _add_cliff_prop(m, "c7", -80, 236, 128, yaw=270)
    _add_cliff_prop(m, "c8", -1780, -320, 128, yaw=0)
    _add_cliff_prop(m, "c7", 1984, -608, 312, yaw=90)
    _add_cliff_prop(m, "c6", 1920, 1480, 288, yaw=225)
    _add_cliff_prop(m, "c8", -1536, 1776, 288, yaw=270)
    _add_cliff_prop(m, "c9", -1780, 1184, 288, yaw=0)

    # ==================================================================
    # 3. PAYLOAD TRACK & LOGIC (3 Checkpoints, ~9,470 HU, Lil' Chew Chew)
    # ==================================================================
    path_points = [
        (-1664.0, -1408.0, 128.0),  # 0: Start (BLU Timber Yard apron)
        (-128.0,  -1408.0, 128.0),  # 1: SE corner (+1536 East)
        (-128.0,  -256.0,  128.0),  # 2: Gully NE corner (+1152 North)
        (-512.0,  -256.0,  128.0),  # 3: CP 1 Timber Yard Gatehouse (+384 West)
        (-1536.0, -256.0,  128.0),  # 4: Post-Trestle SW corner (+1024 West)
        (-1536.0,  384.0,  128.0),  # 5: Switchback ramp base (+640 North)
        (-1536.0, 1024.0,  288.0),  # 6: Switchback ramp crest (+640 run, +160 rise = 14.0 deg)
        (-1536.0, 1280.0,  288.0),  # 7: Hydro Lock NW corner (+256 North)
        (-768.0,  1280.0,  288.0),  # 8: CP 2 Emerald Creek Hydro Lock (+768 East)
        (1408.0,  1280.0,  288.0),  # 9: Powerhouse NE corner (+2176 East thru Intake Tunnel)
        (1408.0,   192.0,  288.0),  # 10: CP 3 Pinecrest Hydro Spillway (+1088 South)
    ]
    checkpoints = [
        (3, "Timber Yard Gatehouse"),
        (8, "Emerald Creek Hydro Lock"),
        (10, "Pinecrest Hydro Spillway"),
    ]
    m.add_payload_system(
        path_points,
        checkpoints,
        cart_style="lilchewchew",
        timer_length=360,
        setup_length=0,
        time_bonus_per_cap=120,
        max_speed=100.0,
        draw_railbed=True,
    )

    # ==================================================================
    # 4. SPAWN ROOMS (Initial BLU Depot, CP2-Unlocked BLU Forward, RED Powerhouse)
    # ==================================================================
    init_blu_spawns = _add_initial_blu_spawn_room(
        m,
        mins=(-2304.0, -1664.0, 128.0),
        maxs=(-2080.0, -1152.0, 320.0),
    )
    _add_blu_forward_spawn(
        m,
        mins=(-1408.0, 1536.0, 288.0),
        maxs=(-1024.0, 1760.0, 480.0),
        cp2_name="pl_cp_2",
        init_spawn_names=init_blu_spawns,
    )
    # RED Powerhouse Spawn Room (East of Spillway Pit, protected wide exit west)
    m.add_spawn_room(
        "red",
        mins=(1920.0, -128.0, 288.0),
        maxs=(2272.0, 256.0, 480.0),
        exit_face="-x",
        exit_width=320.0,
        exit_height=144.0,
        wall_material="COALMINES/RED_WALL2_MIDDLE",
        floor_material="CONCRETE/CONCRETEFLOOR003",
        ceiling_material="METAL/METALROOF005A",
        spawn_count=4,
        include_resupply=True,
    )
    # Timber-framed overhang over RED spawn facade
    _add_gable_roof(
        m, 1888, -160, 2304, 288, 512, 88,
        ridge_axis="y", wall_mat="BRICK/WALL028", roof_mat="METAL/METALROOF005A",
        overhang=24.0, label="red_spawn_gable",
    )

    # ==================================================================
    # 5. ZONE 1: BLU TIMBER YARD, FOREST GULLY & CP 1 GATEHOUSE
    # ==================================================================
    # Cedar logging office shed framing the north edge of BLU yard (50+ HU north of flatbed)
    _add_walkable_building(
        m, -1408, -1296, -1024, -1152, 128, 288,
        wall_mat="WOOD/WOOD_WALL004", roof_mat="METAL/METALROOF006A",
        door_sides=("south", "east"), door_width=128, door_height=128,
        gable_height=64, gable_axis="x", light_color="255 224 176 340", label="z1_blu_shed",
    )
    m.add_pickup("health_medium", (-1216, -1224, 128))
    m.add_pickup("ammo_medium", (-1096, -1224, 128))

    # Zone 1 mid-yard covered timber logging conveyor arch (breaks 1,536-HU sightline; 320x288 HU clearance!)
    m.add_box((-960, -1616, 128), (-832, -1568, 416), material="WOOD/WOOD_BEAM01", label="z1_arch_bent_s")
    m.add_box((-960, -1248, 128), (-832, -1200, 416), material="WOOD/WOOD_BEAM01", label="z1_arch_bent_n")
    m.add_box((-976, -1632, 416), (-816, -1184, 448), material="WOOD/WOOD_WALL004", face_materials={"top": "METAL/METALROOF008A"}, label="z1_arch_deck")
    _add_gable_roof(
        m, -976, -1632, -816, -1184, 448, 64,
        ridge_axis="y", wall_mat="WOOD/WOOD_WALL004", roof_mat="METAL/METALROOF008A",
        overhang=16.0, label="z1_arch_gable",
    )
    m.add_light((-896, -1408, 396), color="255 218 156 280")
    m.add_prop("models/props_mining/support_wall001a.mdl", (-896, -1562, 128), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_mining/support_wall001a.mdl", (-896, -1254, 128), angles=(0, 270, 0), solid=0)

    # Stacked logs, stumps, barrels, and rock cover along BLU Timber Yard (zero prop overlap!)
    m.add_prop("models/props_forest/tree_pine_stackedlogs.mdl", (-640, -1616, 128), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_forest/tree_pine_stackedlogs.mdl", (-1440, -1616, 128), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_farm/wood_pile.mdl", (-1120, -1616, 142), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_forest/tree_pine_singlelog.mdl", (-520, -1216, 146), angles=(0, 82, 0), solid=6)
    m.add_prop("models/props_forest/tree_pine_stump01.mdl", (-1720, -1620, 128), angles=(0, 20, 0), solid=6)
    m.add_prop("models/props_forest/tree_pine_stump02.mdl", (-352, -1590, 128), angles=(0, 60, 0), solid=6)
    m.add_prop("models/props_hydro/water_barrel_cluster.mdl", (-1568, -1184, 128), angles=(0, 15, 0), solid=6)
    m.add_prop("models/props_hydro/barrel_crate.mdl", (-288, -1580, 128), angles=(0, 45, 0), solid=6)
    m.add_prop("models/props_trainyard/awning001.mdl", (-2080, -1408, 288), angles=(0, 0, 0), solid=0)
    m.add_pickup("ammo_small", (-640, -1548, 128))
    m.add_pickup("health_small", (-48, -1520, 128))

    # Forest gully soft sky-bounce fills (eliminates black shadows on rock outcrops & east cliff seams!)
    m.add_light((-128, -960, 320), color="165 190 230 280")
    m.add_light((-128, -500, 320), color="165 190 230 240")
    m.add_light((48, -280, 340), color="165 190 230 220")
    m.add_light((128, -960, 280), color="165 190 230 200")
    _add_forest_rock(m, 144, -928, 128, kind="r2", yaw=30, sink=20)
    _add_forest_rock(m, -304, -896, 128, kind="r2", yaw=200, sink=28, solid=6)
    m.add_prop("models/props_forest/tree_pine_stackedlogs.mdl", (132, -520, 128), angles=(0, 0, 0), solid=6)
    m.add_pickup("health_medium", (144, -736, 128))
    m.add_pickup("ammo_medium", (144, -672, 128))

    # Timber-framed overhead gully pipe/beam frame (breaks sightline, clearance 288 HU high!)
    m.add_box((-384, -768, 416), (256, -704, 464), material="WOOD/WOOD_BEAM01", label="gully_overhead_beam")
    m.add_box((64, -768, 128), (112, -704, 416), material="WOOD/WOOD_BEAM01", label="gully_overhead_post_e")
    m.add_box((-384, -768, 128), (-336, -704, 416), material="WOOD/WOOD_BEAM01", label="gully_overhead_post_w")

    # CP 1 "Timber Yard Gatehouse" — timber portal straddling X=-640..-384 around Y=-256
    # Portal opening: Y=-432..-80 (352 HU wide), Z=128..400 (272 HU high) — generous for Lil' Chew Chew!
    m.add_wall_with_opening(
        (-416, -544, 128), (-384, 32, 400),
        axis="y", opening_center=-256, opening_width=352, opening_height=272,
        material="WOOD/WOOD_WALL004", label="cp1_gate_east",
    )
    m.add_wall_with_opening(
        (-640, -544, 128), (-608, 32, 400),
        axis="y", opening_center=-256, opening_width=352, opening_height=272,
        material="WOOD/WOOD_WALL004", label="cp1_gate_west",
    )
    m.add_box((-640, -544, 400), (-384, 32, 480), material="WOOD/WOOD_WALL007", label="cp1_gate_loft_body")
    _add_gable_roof(
        m, -640, -544, -384, 32, 480, 96,
        ridge_axis="y", wall_mat="WOOD/WOOD_WALL007", roof_mat="METAL/METALROOF008A",
        overhang=24.0, label="cp1_gate_gable",
    )
    m.add_light((-512, -256, 384), color="255 210 140 420")
    # Landmark giant sawmill blade on the east gable face of CP 1 Gatehouse!
    m.add_prop("models/props_forest/saw_blade_large.mdl", (-376, -256, 488), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_2fort/window004.mdl", (-380, 0, 320), angles=(0, 0, 0), solid=0)

    # Accessible North Loft Flank overlooking CP 1 & Forest Gully (platform Z=256, clear of track!)
    m.add_box((-640, 32, 128), (-320, 224, 256), material="WOOD/WOOD_WALL004", face_materials={"top": "WOOD/WOOD_FLOOR002"}, label="cp1_loft_deck")
    m.add_ramp((-320, 64, 128), (-64, 224, 256), ascend_toward="-x", material="WOOD/WOOD_WALL004", slope_material="WOOD/WOOD_FLOOR002", label="cp1_loft_ramp_e")
    m.add_box((-640, 32, 256), (-320, 48, 272), material="WOOD/WOOD_BEAM01", label="cp1_loft_rail")
    m.add_prop("models/props_trainyard/handrail128.mdl", (-416, 40, 272), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_trainyard/handrail128.mdl", (-544, 40, 272), angles=(0, 90, 0), solid=6)
    m.add_pickup("health_small", (-480, 144, 256))
    m.add_pickup("ammo_small", (-416, 144, 256))

    # ==================================================================
    # 6. ZONE 2: EMERALD CREEK TRESTLE, WALKABLE GORGE & HILL SWITCHBACK
    # ==================================================================
    # Timber logging trestle deck spanning X=-1280..-768 at Y=-352..-160 (192 HU wide, Z=112..128)
    m.add_box((-1280, -352, 112), (-768, -160, 128), material="WOOD/WOOD_BEAM01", face_materials={"top": "WOOD/WOOD_FLOOR001"}, label="trestle_deck")
    # Timber edge curbs outside Lil' Chew Chew clearance
    m.add_box((-1280, -352, 128), (-768, -336, 144), material="WOOD/WOOD_BEAM02", label="trestle_curb_s")
    m.add_box((-1280, -176, 128), (-768, -160, 144), material="WOOD/WOOD_BEAM02", label="trestle_curb_n")
    # Handrails along trestle outer edges
    for rx in (-1216, -1088, -960, -832):
        m.add_prop("models/props_trainyard/handrail128.mdl", (rx, -344, 144), angles=(0, 90, 0), solid=0)
        m.add_prop("models/props_trainyard/handrail128.mdl", (rx, -168, 144), angles=(0, 90, 0), solid=0)
    # Authentic TF2 forest timber trestle bents (120.5 HU tall x 176.6 HU wide — exact fit!)
    for bx in (-1184, -1024, -864):
        m.add_prop("models/props_forest/bridge_support1.mdl", (bx, -256, 0), angles=(0, 0, 0), solid=6)

    # Unobstructed full-width creek gorge exit ramps INSIDE the open gorge (zero slab overlap!)
    # East ramp climbs +X flush to gnd_cp1_pad (X=-768, Z=128) north of trestle
    m.add_ramp((-1024, 32, 0), (-768, 224, 128), ascend_toward="+x", material="NATURE/ROCKWALL006A", slope_material="WOOD/WOOD_FLOOR002", label="creek_ramp_east")
    # West ramp climbs -X flush to gnd_z2_west_bank (X=-1280, Z=128) south of trestle
    m.add_ramp((-1280, -544, 0), (-1024, -384, 128), ascend_toward="-x", material="NATURE/ROCKWALL006A", slope_material="WOOD/WOOD_FLOOR002", label="creek_ramp_west")

    m.add_pickup("health_medium", (-1024, -120, 24))
    m.add_pickup("ammo_medium", (-1024, -40, 24))
    _add_forest_rock(m, -1120, -480, 0, kind="r6", yaw=15, sink=8, solid=0)
    _add_forest_rock(m, -912, 160, 0, kind="r6", yaw=120, sink=8, solid=0)

    # Cascading Emerald Creek Waterfall pouring off South Pine Ridge into the creek gorge!
    m.add_box(
        (-1112, -576, 16), (-936, -552, 352),
        material="TOOLS/TOOLSNODRAW",
        face_materials={"north": "WATER/WATERFALL"},
        label="emerald_creek_waterfall",
    )
    _add_cliff_prop(m, "c7", -1124, -560, 0, yaw=0, solid=0)
    _add_cliff_prop(m, "c6", -908, -560, 0, yaw=180, solid=0)
    m.add_light((-1024, -496, 112), color="130 225 250 260")

    # Hillside Switchback Climb Ramp (Z=128 -> Z=288, +160 HU rise / 640 HU run = 14.0 deg grade!)
    m.add_ramp(
        (-1792, 384, 128), (-1280, 1024, 288),
        ascend_toward="+y", material="CONCRETE/CONCRETEWALL006", slope_material="NATURE/GRAVELGROUND001",
        label="switchback_ramp",
    )
    # Retaining rock curb on west edge of ramp
    m.add_box((-1824, 384, 128), (-1792, 1024, 320), material="CONCRETE/CONCRETEWALL006", label="switchback_curb_w")
    m.add_light((-1536, 704, 352), color="255 228 180 300")

    # Gabled Lumber Mill Watchtower overlooking switchback ramp (Z=288 deck)
    _add_walkable_building(
        m, -1248, 384, -832, 864, 288, 480,
        wall_mat="WOOD/WOOD_WALL004", roof_mat="METAL/METALROOF008A",
        floor_mat="WOOD/WOOD_FLOOR002", trim_mat="WOOD/WOOD_BEAM01",
        door_sides=("west", "north"), door_width=144, door_height=136,
        gable_height=96, gable_axis="y", light_color="255 215 155 400", label="z2_watchtower",
    )
    # Timber balcony extending west toward the ramp (contestable high ground!)
    m.add_box((-1312, 480, 272), (-1248, 768, 288), material="WOOD/WOOD_BEAM01", face_materials={"top": "WOOD/WOOD_FLOOR002"}, label="z2_watchtower_balcony")
    m.add_prop("models/props_trainyard/handrail128.mdl", (-1308, 544, 288), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_trainyard/handrail128.mdl", (-1308, 672, 288), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_2fort/chimney004.mdl", (-864, 520, 480), angles=(0, 0, 0), solid=0)
    m.add_pickup("health_medium", (-1040, 624, 288))
    m.add_pickup("ammo_medium", (-960, 624, 288))

    # ==================================================================
    # 7. CP 2: CONCRETE HYDRO LOCK COURTYARD & PROPS
    # ==================================================================
    # Lockhouse control shelter along north wall east of BLU forward spawn
    _add_walkable_building(
        m, -768, 1536, -320, 1760, 288, 448,
        wall_mat="CONCRETE/CONCRETEWALL011", roof_mat="METAL/METALROOF006A",
        floor_mat="CONCRETE/CONCRETEFLOOR003", trim_mat="METAL/IBEAM001",
        door_sides=("south", "east"), door_width=144, door_height=128,
        roof_deck=True, light_color="210 235 255 340", label="cp2_lockhouse",
    )
    m.add_prop("models/props_hydro/barrel_crate.mdl", (-960, 1088, 288), angles=(0, 35, 0), solid=6)
    m.add_prop("models/props_hydro/water_barrel_cluster.mdl", (-480, 1040, 288), angles=(0, 25, 0), solid=6)
    m.add_prop("models/props_hydro/barrel_crate.mdl", (-1120, 1460, 288), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_hydro/dam_pipes.mdl", (-192, 1600, 384), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_2fort/window004.mdl", (-704, 1532, 368), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_2fort/window004.mdl", (-384, 1532, 368), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_trainyard/awning001.mdl", (-544, 1536, 416), angles=(0, 270, 0), solid=0)
    m.add_pickup("health_medium", (-544, 1648, 288))
    m.add_pickup("ammo_medium", (-448, 1648, 288))

    # Concrete retaining wing connecting CP 2 lockhouse cleanly into Hydro Intake Tunnel portal
    m.add_box((-320, 1536, 288), (-64, 1792, 608), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="cp2_north_buttress")

    # ==================================================================
    # 8. ZONE 3: HYDRO INTAKE TUNNEL, CATWALK & SHELTERED FLANK
    # ==================================================================
    # Concrete tunnel spanning X=-64..768 around Y=1280
    # Clear track lane: Y=1088..1472 (384 HU wide), interior height Z=288..576 (288 HU high!)
    m.add_box((-64, 1024, 288), (768, 1088, 640), material="CONCRETE/CONCRETEWALL011", label="tunnel_south_wall")
    m.add_box((-64, 1536, 288), (768, 1600, 640), material="CONCRETE/CONCRETEWALL011", label="tunnel_north_wall")
    m.add_box((-64, 1024, 576), (768, 1600, 640), material="CONCRETE/CONCRETEWALL015", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="tunnel_roof")
    # Tunnel portals (darker concrete + steel I-beam framing — eliminates yellow blowout!)
    m.add_box((-96, 1024, 544), (-64, 1600, 672), material="CONCRETE/CONCRETEWALL003", label="tunnel_portal_w")
    m.add_box((768, 1024, 544), (800, 1600, 672), material="CONCRETE/CONCRETEWALL003", label="tunnel_portal_e")
    m.add_box((768, 1024, 288), (800, 1088, 544), material="METAL/IBEAM001", label="tunnel_portal_e_col_s")
    m.add_box((768, 1440, 288), (800, 1600, 544), material="METAL/IBEAM001", label="tunnel_portal_e_col_n")
    m.add_prop("models/props_hydro/dam_pipes.mdl", (796, 1600, 416), angles=(0, 90, 0), solid=0)
    # Mid-tunnel concrete gantry arch at X=336..368 (bottom Z=544 -> 256 HU clearance for Lil' Chew Chew!)
    m.add_box((336, 1088, 544), (368, 1536, 576), material="METAL/IBEAM001", label="tunnel_mid_gantry")
    # Raised north defender catwalk inside tunnel (Y=1440..1536, Z=384 — 98 HU clear of cart!)
    m.add_box((-64, 1440, 368), (768, 1536, 384), material="METAL/IBEAM001", face_materials={"top": "CONCRETE/CONCRETEFLOOR002"}, label="tunnel_catwalk")
    m.add_ramp((768, 1440, 288), (992, 1536, 384), ascend_toward="-x", material="METAL/IBEAM001", slope_material="CONCRETE/CONCRETEFLOOR002", label="tunnel_catwalk_ramp_e")
    for cx in (64, 192, 320, 448, 576, 704):
        m.add_prop("models/props_trainyard/handrail128.mdl", (cx, 1444, 384), angles=(0, 90, 0), solid=0)
    # Hydro pipes & balanced warm industrial lighting lining the intake tunnel
    for px in (64, 320, 576):
        m.add_prop("models/props_hydro/3pipe_straight_256.mdl", (px, 1098, 496), angles=(0, 0, 0), solid=0)
        m.add_prop("models/props_hydro/2pipe_straight_256.mdl", (px, 1526, 512), angles=(0, 0, 0), solid=0)
    for lx in (96, 352, 560):
        m.add_light((lx, 1280, 544), color="245 205 155 240")
        m.add_prop("models/props_hydro/construction_light.mdl", (lx, 1096, 464), angles=(0, 90, 0), solid=0)

    # Sheltered BLU Flank Tunnel south of Intake Tunnel (X=-64..768, Y=704..960, roof Z=448)
    m.add_box((-64, 704, 448), (768, 960, 496), material="CONCRETE/CONCRETEWALL011", face_materials={"top": "NATURE/GRASSFLOOR002A"}, label="flank_tunnel_roof")
    m.add_box((-64, 960, 288), (768, 1024, 608), material="CONCRETE/CONCRETEWALL003", label="flank_divider_wall")
    m.add_light((192, 832, 424), color="210 235 255 260")
    m.add_light((544, 832, 424), color="240 210 165 220")
    m.add_pickup("health_medium", (352, 832, 288))
    m.add_pickup("ammo_medium", (416, 832, 288))

    # ==================================================================
    # 9. CP 3: RED POWERHOUSE COURTYARD & REAL RECESSED SPILLWAY PIT
    # ==================================================================
    # Real recessed Spillway Pit walls (pit opening: X=1088..1728, Y=-448..128, Z=64..288)
    m.add_box((1088, -448, 0), (1728, 128, 64), material="CONCRETE/CONCRETEFLOOR003", label="spillway_pit_floor")
    _add_water_brush(m, 1088, -448, 1728, 128, 64, 96, water_mat="WATER/WATER_2FORT", label="spillway_pit_water")
    # Active water inflow waterfall pouring down the south wall into the Spillway Pit
    m.add_box(
        (1280, -448, 88), (1536, -434, 240),
        material="TOOLS/TOOLSNODRAW",
        face_materials={"north": "WATER/WATERFALL"},
        label="spillway_inflow_waterfall",
    )
    # Glowing submerged hydroelectric turbines & dam pipes inside pit
    m.add_prop("models/props_hydro/water_machinery2.mdl", (1264, -192, 64), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_hydro/water_machinery2.mdl", (1552, -192, 64), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_hydro/dam_pipes.mdl", (1728, -160, 192), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_hydro/dam_pipes.mdl", (1088, -160, 192), angles=(0, 180, 0), solid=0)
    # Teal water glow + warm amber industrial pit lights
    m.add_light((1280, -160, 168), color="88 225 250 480")
    m.add_light((1536, -160, 168), color="88 225 250 480")
    m.add_light((1408, 64, 240), color="255 186 112 360")
    m.add_light((1408, -384, 240), color="255 186 112 360")
    # Subtle outdoor sky-bounce fills for clean shading on powerhouse corners
    m.add_light((1024, 1440, 440), color="165 190 230 200")
    # Subtle warm highlight washing the brick backwall above the Spillway Pit waterfall
    m.add_light((1408, -512, 340), color="255 215 160 220")

    # Safety kill trigger at bottom of Spillway Pit so players don't get trapped
    m.vmf.add_entity(
        Entity(
            classname="trigger_hurt",
            properties={
                "damage": "500",
                "damagetype": "32",
                "spawnflags": "1",
                "StartDisabled": "0",
            },
            brushes=[Brush.box((1088, -448, 64), (1728, 128, 112), material="TOOLS/TOOLSTRIGGER")],
        )
    )

    # Rim handrails around East, West, and South sides of Spillway Pit (north open for cart overhang!)
    for ry in (-384, -256, -128, 0):
        m.add_prop("models/props_trainyard/handrail128.mdl", (1084, ry, 288), angles=(0, 0, 0), solid=6)
        m.add_prop("models/props_trainyard/handrail128.mdl", (1732, ry, 288), angles=(0, 0, 0), solid=6)
    for rx in (1152, 1280, 1408, 1536, 1664):
        m.add_prop("models/props_trainyard/handrail128.mdl", (rx, -452, 288), angles=(0, 90, 0), solid=6)

    # Overhead steel crane gantry framing the Spillway Pit (high Z=640 for crisp landmark silhouette!)
    m.add_box((1024, -192, 288), (1072, -144, 672), material="COALMINES/RED_BEAM1", label="gantry_col_w")
    m.add_box((1744, -192, 288), (1792, -144, 672), material="COALMINES/RED_BEAM1", label="gantry_col_e")
    m.add_box((1024, -192, 624), (1792, -144, 688), material="COALMINES/RED_BEAM1", label="gantry_beam_main")
    m.add_prop("models/props_hydro/3pipe_straight_256.mdl", (1248, -168, 696), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_hydro/3pipe_straight_256.mdl", (1504, -168, 696), angles=(0, 0, 0), solid=0)

    # Mid-courtyard Overhead Hydro Pipe & Steel Gantry Bridge (breaks 1,088-HU finale sightline!)
    # Clear 272 HU vertical x 528 HU horizontal above track centerline X=1408
    m.add_box((1088, 672, 288), (1136, 768, 560), material="COALMINES/RED_BEAM1", label="mid_gantry_col_w")
    m.add_box((1664, 672, 288), (1712, 768, 560), material="COALMINES/RED_BEAM1", label="mid_gantry_col_e")
    m.add_box((1088, 672, 560), (1712, 768, 608), material="METAL/IBEAM001", label="mid_gantry_span")
    m.add_prop("models/props_hydro/3pipe_straight_256.mdl", (1248, 720, 624), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_hydro/3pipe_straight_256.mdl", (1504, 720, 624), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_hydro/dam_pipes.mdl", (1712, 720, 520), angles=(0, 180, 0), solid=0)
    m.add_light((1408, 720, 540), color="255 196 128 240")

    # Elevated RED Control Gallery (ground room + real 2nd-floor Z=432 balcony & exterior stair ramp!)
    _add_walkable_building(
        m, 1824, 640, 2272, 1280, 288, 512,
        wall_mat="BRICK/WALL028", roof_mat="METAL/METALROOF005A",
        floor_mat="CONCRETE/CONCRETEFLOOR003", trim_mat="COALMINES/RED_BEAM1",
        door_sides=("west", "south"), door_width=144, door_height=128,
        gable_height=88, gable_axis="y", light_color="255 200 140 380", label="red_control_gallery",
    )
    # 2nd-floor defender balcony at Z=432 (128 HU headroom below for ground-floor doorway!)
    m.add_box((1728, 640, 416), (1824, 1216, 432), material="COALMINES/RED_BEAM1", face_materials={"top": "CONCRETE/CONCRETEFLOOR002"}, label="red_gallery_balcony")
    m.add_ramp((1728, 384, 288), (1856, 640, 432), ascend_toward="+y", material="METAL/IBEAM001", slope_material="CONCRETE/CONCRETEFLOOR002", label="red_gallery_ramp_s")
    for by in (704, 832, 960, 1088, 1152):
        m.add_prop("models/props_trainyard/handrail128.mdl", (1732, by, 432), angles=(0, 0, 0), solid=6)
    m.add_prop("models/props_hydro/water_barrel_cluster.mdl", (1768, 1152, 432), angles=(0, 15, 0), solid=6)
    m.add_pickup("health_medium", (2048, 960, 288))
    m.add_pickup("ammo_medium", (2048, 864, 288))

    # Concrete cover bunker & Hydro industrial machinery breaking up the CP 3 powerhouse courtyard
    m.add_box((1088, 960, 288), (1216, 1040, 368), material="CONCRETE/CONCRETEWALL003", label="cp3_cover_bunker")
    m.add_prop("models/props_hydro/water_machinery4.mdl", (1024, 1520, 288), angles=(0, 270, 0), solid=6)
    m.add_prop("models/props_hydro/water_machinery4.mdl", (1696, 1580, 288), angles=(0, 90, 0), solid=6)
    m.add_prop("models/props_hydro/water_machinery3.mdl", (2144, 512, 288), angles=(0, 180, 0), solid=6)
    m.add_prop("models/props_hydro/water_machinery3.mdl", (912, -320, 288), angles=(0, 0, 0), solid=6)
    # Structural wall ribs breaking flat concrete walls along north & west powerhouse rim
    for rx in (928, 1280, 1600):
        m.add_box((rx, 1744, 288), (rx + 48, 1792, 672), material="METAL/IBEAM001", label=f"cp3_north_rib_{rx}")

    # Terraced green planters framing CP 3 courtyard perimeters
    _add_green_planter(m, 784, 1552, 1184, 1792, 288, 32, label="cp3_planter_nw")
    _add_green_planter(m, 1824, -640, 2304, -320, 288, 32, label="cp3_planter_se")
    _add_green_planter(m, 768, -640, 1024, -352, 288, 32, label="cp3_planter_sw")

    # Sheltered BLU west staging porch emerging from the flank tunnel
    m.add_box((768, 640, 288), (1056, 960, 304), material="CONCRETE/CONCRETEFLOOR002", label="red_flank_porch")
    m.add_prop("models/props_hydro/water_barrel_cluster.mdl", (960, 768, 304), angles=(0, 15, 0), solid=6)
    m.add_prop("models/props_hydro/water_barrel_cluster.mdl", (1696, 1480, 288), angles=(0, 40, 0), solid=6)
    m.add_prop("models/props_hydro/barrel_crate.mdl", (1120, 1080, 288), angles=(0, 15, 0), solid=6)
    # Break up plain brick/concrete facades around CP 3 spillway courtyard
    m.add_prop("models/props_2fort/window004.mdl", (1820, 768, 368), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_2fort/window004.mdl", (1820, 1152, 368), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_trainyard/awning001.mdl", (1824, 960, 400), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_2fort/chimney004.mdl", (2144, 1216, 512), angles=(0, 0, 0), solid=0)
    m.add_pickup("health_small", (992, 576, 288))
    m.add_pickup("ammo_small", (992, 512, 288))

    # RED brick turbine wall behind the Spillway Pit closing the south vista
    m.add_box((1024, -640, 288), (1792, -592, 608), material="BRICK/WALL029", label="red_spillway_backwall")
    _add_gable_roof(
        m, 1008, -640, 1808, -576, 608, 64,
        ridge_axis="x", wall_mat="BRICK/WALL028", roof_mat="METAL/METALROOF005A",
        overhang=16.0, label="red_spillway_backroof",
    )

    # ==================================================================
    # 10. LUSH PACIFIC NORTHWEST EYE-LEVEL & CANOPY GREENERY (Swiftwater style!)
    # ==================================================================
    # South Pine Ridge canopy + mid-ledge & eye-level Zone 1 verges
    _add_pine_tree(m, -1344, -864, 640, kind="4c", yaw=15)
    _add_pine_tree(m, -832, -832, 640, kind="huge", yaw=40)
    _add_pine_tree(m, -608, -960, 640, kind="small", yaw=110)
    _add_pine_tree(m, -1120, -768, 640, kind="std", yaw=200)
    _add_pine_tree(m, -1760, -1664, 128, kind="xs", yaw=60)  # Cleanly 320 HU west of log pile!
    _add_pine_tree(m, -1248, -1648, 128, kind="xs", yaw=25)
    _add_pine_tree(m, -512, -1632, 128, kind="xs", yaw=140)
    _add_pine_tree(m, -1024, -1056, 384, kind="xs", yaw=135)
    _add_pine_tree(m, -608, -1216, 128, kind="xs", yaw=85)
    _add_shrub(m, -1520, -1100, 384, kind="sb", yaw=35)
    _add_shrub(m, -1568, -1248, 128, kind="sb", yaw=18)
    _add_shrub(m, -1320, -1600, 128, kind="sb", yaw=55)
    _add_shrub(m, -1160, -1560, 128, kind="grass", yaw=20)
    _add_shrub(m, -928, -1584, 128, kind="sc", yaw=110)
    _add_shrub(m, -768, -1568, 128, kind="grass", yaw=35)
    _add_shrub(m, -520, -1192, 128, kind="sb", yaw=80)
    _add_shrub(m, -800, -1220, 128, kind="sc", yaw=15)
    _add_shrub(m, -448, -1568, 128, kind="sb", yaw=150)
    _add_shrub(m, -1600, -1216, 128, kind="grass", yaw=12)

    # Forest Gully eye-level deep green shrubs, ivy & pine accents flanking road!
    _add_shrub(m, -320, -1080, 128, kind="sb", yaw=12)
    _add_shrub(m, -310, -840, 128, kind="sc", yaw=90)
    _add_shrub(m, -320, -640, 128, kind="sb", yaw=180)
    _add_shrub(m, 96, -1080, 128, kind="sb", yaw=45)
    _add_shrub(m, 112, -800, 128, kind="grass", yaw=15)
    _add_shrub(m, 96, -420, 128, kind="sb", yaw=130)
    _add_shrub(m, 120, -140, 128, kind="sc", yaw=220)
    _add_pine_tree(m, 128, -1184, 128, kind="xs", yaw=30)
    _add_pine_tree(m, 128, 32, 128, kind="xs", yaw=115)
    _add_shrub(m, 236, -640, 260, kind="ivy", yaw=180)
    _add_shrub(m, -364, -960, 260, kind="ivy", yaw=0)

    # West Switchback & SW Meadow pine forest (eye-level + upper canopy)
    _add_pine_tree(m, -2048, -864, 544, kind="4c", yaw=90)
    _add_pine_tree(m, -2048, 0, 768, kind="4c", yaw=12)
    _add_pine_tree(m, -2048, 640, 768, kind="huge", yaw=65)
    _add_pine_tree(m, -2048, 1280, 768, kind="4c", yaw=175)
    _add_pine_tree(m, -2048, 320, 768, kind="small", yaw=24)
    _add_pine_tree(m, -1952, -320, 128, kind="std", yaw=140)
    _add_pine_tree(m, -1728, -480, 128, kind="xs", yaw=55)
    _add_forest_rock(m, -1920, -160, 128, kind="r1", yaw=70, sink=24)
    _add_shrub(m, -1760, -420, 128, kind="sb", yaw=20)
    _add_shrub(m, -1760, 192, 128, kind="sc", yaw=95)
    _add_shrub(m, -1344, 288, 128, kind="sb", yaw=160)
    _add_shrub(m, -1680, 48, 128, kind="grass", yaw=40)

    # Emerald Creek lush bank foliage + cattails + waterfall framing (clear of ramps!)
    _add_shrub(m, -1168, -288, 0, kind="sb", yaw=10)
    _add_shrub(m, -832, -480, 0, kind="sc", yaw=130)
    _add_shrub(m, -1184, 160, 0, kind="cat", yaw=20)
    _add_shrub(m, -864, -96, 0, kind="cat", yaw=75)
    _add_shrub(m, -920, -496, 0, kind="cat", yaw=140)
    _add_shrub(m, -1152, -40, 0, kind="sb", yaw=210)
    _add_shrub(m, -896, 128, 0, kind="grass", yaw=30)
    # Moved watchtower pine CLEANLY outside south wall (now at grassy NE corner!)
    _add_pine_tree(m, -864, 944, 288, kind="xs", yaw=45)

    # Central Pine Bluff & Tunnel roof forest
    _add_pine_tree(m, -320, 480, 608, kind="4c", yaw=100)
    _add_pine_tree(m, 256, 480, 608, kind="huge", yaw=20)
    _add_pine_tree(m, 192, 1344, 640, kind="small", yaw=55)
    _add_pine_tree(m, 512, 1248, 640, kind="std", yaw=150)
    _add_pine_tree(m, 256, 832, 496, kind="xs", yaw=10)
    _add_pine_tree(m, 128, 384, 608, kind="xs", yaw=18)
    _add_shrub(m, -640, 212, 128, kind="sb", yaw=45)
    _add_shrub(m, 0, 200, 128, kind="sb", yaw=120)
    _add_shrub(m, -92, 1088, 360, kind="ivy", yaw=180)
    _add_forest_rock(m, 192, 192, 128, kind="r3", yaw=40, sink=20)

    # CP 2 & CP 3 eye-level green planter pines & lush shrubs!
    _add_pine_tree(m, -1856, 1536, 288, kind="small", yaw=18)
    _add_shrub(m, -1728, 1568, 288, kind="sb", yaw=35)
    _add_shrub(m, -1600, 1664, 288, kind="grass", yaw=75)
    _add_pine_tree(m, 928, 1664, 320, kind="xs", yaw=22)
    _add_shrub(m, 1088, 1632, 320, kind="sb", yaw=95)
    _add_shrub(m, 848, 1632, 320, kind="grass", yaw=15)
    _add_pine_tree(m, 2144, -480, 320, kind="xs", yaw=64)
    _add_shrub(m, 1920, -448, 320, kind="sb", yaw=130)
    _add_shrub(m, 2048, -560, 320, kind="sc", yaw=40)
    _add_pine_tree(m, 896, -512, 320, kind="xs", yaw=118)
    _add_shrub(m, 864, -384, 320, kind="sb", yaw=25)
    _add_shrub(m, 960, -544, 320, kind="grass", yaw=88)

    # East Forest Massif (lush wall of pines closing the entire SE vista!)
    _add_pine_tree(m, 896, -1280, 768, kind="8c", yaw=90)
    _add_pine_tree(m, 1664, -1280, 768, kind="8c", yaw=85)
    _add_pine_tree(m, 512, -192, 672, kind="4c", yaw=30)
    _add_pine_tree(m, 512, -960, 768, kind="huge", yaw=110)
    _add_pine_tree(m, 384, -1280, 768, kind="small", yaw=72)
    _add_pine_tree(m, 1280, -832, 768, kind="small", yaw=200)
    _add_pine_tree(m, 2048, -896, 768, kind="std", yaw=45)
    _add_pine_tree(m, 2048, 1600, 832, kind="huge", yaw=15)
    _add_shrub(m, 192, -1536, 128, kind="sb", yaw=65)
    _add_shrub(m, 192, -1088, 128, kind="sc", yaw=190)

    # North Rim alpine tree line behind BLU forward spawn & CP 2
    _add_pine_tree(m, -1728, 1856, 768, kind="4c", yaw=90)
    _add_pine_tree(m, -640, 1856, 768, kind="4c", yaw=95)
    _add_pine_tree(m, 384, 1856, 768, kind="4c", yaw=88)
    _add_pine_tree(m, 1344, 1856, 768, kind="4c", yaw=92)

    return m.build()
