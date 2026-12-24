"""3-Point Payload map (`pl_frontier_odyssey`) — Full Valve-scale (~14,300 HU) carved canyon build.

Uses 100% authentic materials & props from Valve's `pl_frontier_final` and `pl_odyssey`,
with 30s RED setup time, a single shared flipping Mid Spawn (RED until CP 2 -> BLU after CP 2),
and Valve's standard 50 / 70 / 90 HU/s cart speeds (`max_speed=100.0`):
  - CP 1 "Timber Mill Crossing"   : ~4,312 HU (~48s @ 3x)
  - CP 2 "Coastal Overlook Plaza" : ~4,800 HU (~53s @ 3x; right in front of Mid Spawn!)
  - CP 3 "Refinery Core"          : ~5,272 HU (~58s @ 3x; Finale bomb pit)

Build & play:
    tf2-forge maps build maps/pl_frontier_odyssey.py --check-assets
    tf2-forge play maps/pl_frontier_odyssey.py --check-assets
"""

from tf2_forge.maps import Brush, Entity, MapBuilder, VMFMap


def _add_stepped_cliff_wall(
    m: MapBuilder,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    base_z: float,
    top_z: float,
    *,
    recess_side: str = "none",
    recess_depth: float = 64.0,
    label: str,
) -> None:
    """Create a genuinely recessed two-tier cliff wall with a visible mid-height ledge."""
    mid_z = base_z + (top_z - base_z) * 0.50
    m.add_box(
        (x0, y0, base_z),
        (x1, y1, mid_z),
        material="NATURE/ROCKWALL004",
        face_materials={"top": "NATURE/DIRTGROUND_CANYON4"},
        label=f"{label}_low",
    )
    hx0, hy0, hx1, hy1 = x0, y0, x1, y1
    if recess_side == "+y":
        hy0 = min(hy1 - 32.0, hy0 + recess_depth)
    elif recess_side == "-y":
        hy1 = max(hy0 + 32.0, hy1 - recess_depth)
    elif recess_side == "+x":
        hx0 = min(hx1 - 32.0, hx0 + recess_depth)
    elif recess_side == "-x":
        hx1 = max(hx0 + 32.0, hx1 - recess_depth)
    m.add_box((hx0, hy0, mid_z), (hx1, hy1, top_z), material="NATURE/ROCKWALL006", label=f"{label}_high")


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
    """Add a real pitched gable roof built from two opposing `add_ramp` wedges."""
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
    floor_mat: str = "CONCRETE/CONCRETEFLOOR003",
    trim_mat: str = "METAL/IBEAM001",
    door_sides: tuple[str, ...] = ("south", "east"),
    door_width: float = 128.0,
    door_height: float = 128.0,
    roof_deck: bool = False,
    gable_height: float = 0.0,
    gable_axis: str = "x",
    light_color: str = "255 230 185 340",
    label: str = "bldg",
) -> None:
    """Build a walkable TF2 building with doorway openings, trim, flat/gabled roof, and interior light."""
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

    m.add_light((cx, cy, z1 - 24.0), color=light_color)
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (cx, cy, z1 - 2.0), angles=(0, 0, 0), solid=0)


def _add_shared_mid_spawn(
    m: MapBuilder,
    mins: tuple[float, float, float],
    maxs: tuple[float, float, float],
    *,
    evict_target: str,
) -> dict[str, str]:
    """Build the shared Coastal Mid Spawn: RED owns it for CP 1-2, then BLU owns it after CP 2.

    Follows Valve's `pl_upward` pattern: ONE `func_respawnroom` (`mid_spawn_room`, starts RED `TeamNum=2`)
    and ONE `func_respawnroomvisualizer` (`mid_spawn_viz`) that flips automatically via `SetTeam 3` on CP 2 cap
    (never two overlapping visualizers, since TF2 `func_respawnroomvisualizer` ignores `StartDisabled` for collision).
    """
    x0, y0, z0 = mins
    x1, y1, z1 = maxs
    t = 32.0
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    exit_w, exit_h = 192.0, 160.0
    ey0, ey1 = cy - exit_w * 0.5, cy + exit_w * 0.5
    ez1 = z0 + exit_h

    wall_mat = "METAL/WALL014D_HARBOR"
    floor_mat = "CONCRETE/CONCRETEFLOOR003"
    ceil_mat = "METAL/IMETAL005"

    # Floor, ceiling, and 4 walls (east exit toward Coastal Overlook Plaza)
    m.add_box((x0 - t, y0 - t, z0 - t), (x1 + t, y1 + t, z0), floor_mat, label="mid_spawn_floor")
    m.add_box((x0 - t, y0 - t, z1), (x1 + t, y1 + t, z1 + t), ceil_mat, label="mid_spawn_ceiling")
    m.add_box((x0 - t, y0 - t, z0), (x0, y1 + t, z1), wall_mat, label="mid_spawn_west")
    m.add_box((x0, y0 - t, z0), (x1, y0, z1), wall_mat, label="mid_spawn_south")
    m.add_box((x0, y1, z0), (x1, y1 + t, z1), wall_mat, label="mid_spawn_north")
    m.add_box((x1, y0 - t, z0), (x1 + t, ey0, z1), wall_mat, label="mid_spawn_east_s")
    m.add_box((x1, ey1, z0), (x1 + t, y1 + t, z1), wall_mat, label="mid_spawn_east_n")
    m.add_box((x1, ey0, ez1), (x1 + t, ey1, z1), wall_mat, label="mid_spawn_east_top")
    _add_gable_roof(
        m, x0 - t, y0 - t, x1 + t, y1 + t, z1 + t, 56,
        ridge_axis="y", wall_mat=wall_mat, roof_mat=ceil_mat, overhang=12, label="mid_spawn_gable",
    )
    m.add_light((cx, cy, z1 - 24.0), color="255 245 225 280")
    m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (cx, cy, z1 - 2.0), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_trainyard/awning001.mdl", (x1 + t + 4.0, cy, z0 + 184.0), angles=(0, 0, 0), solid=0)

    # Shared physical sliding door (matches Valve pl_upward: spawnflags=32, wait=-1)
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

    # Always-enabled resupply locker (works cleanly for whichever team owns the room)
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

    # Single shared respawnroom + visualizer (starts RED TeamNum=2; flips via `SetTeam 3` on CP 2 cap!)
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

    # Per-team door filter+trigger and 12 spawns
    for team_key, team_num, dis_str in (("red", "2", "0"), ("blu", "3", "1")):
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
                "StartDisabled": dis_str,
            },
            brushes=[Brush.box((x1 - 96.0, ey0 - 16.0, z0), (x1 + t + 96.0, ey1 + 16.0, ez1), material="TOOLS/TOOLSTRIGGER")],
        )
        trig.add_connection("OnStartTouch", "mid_spawn_door", "Open")
        trig.add_connection("OnEndTouchAll", "mid_spawn_door", "Close")
        m.vmf.add_entity(trig)

        for rx in (x0 + 64.0, x0 + 136.0):
            for i in range(6):
                sy = (ey0 + 48.0) + (i / 5.0) * ((ey1 - 48.0) - (ey0 + 48.0))
                m.add_team_spawn(
                    team_key,
                    (rx, sy, z0 + 16.0),
                    yaw=0.0,
                    targetname=spawns_tn,
                    start_disabled=(dis_str == "1"),
                )

    # Brief RED eviction teleport triggered when CP 2 flips Mid Spawn to BLU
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


def build() -> VMFMap:
    m = MapBuilder(skyname="sky_tf2_04")

    # Compact double-S canyon skybox: 6144 x 3968 x 1280 HU packing ~13,500 HU of track!
    m.add_skybox_shell(
        mins=(-3200, -2368, 0),
        maxs=(2944, 1600, 1280),
        floor_material="NATURE/DIRTGROUND_CANYON4",
        wall_material="TOOLS/TOOLSSKYBOX",
        ceiling_material="TOOLS/TOOLSSKYBOX",
    )
    m.add_sun(
        origin=(0, 0, 1152),
        pitch=-40,
        yaw=128,
        light="255 224 180 820",
        ambient="138 175 232 420",
    )

    # Outer sheer two-strata canyon perimeter cliffs — uniform 720 HU height, zero narrow edge ledges, sealed corners
    for rim_mins_xy, rim_maxs_xy, rim_lbl in (
        ((-3200, -2368), (2944, -2240), "rim_south"),
        ((-3200, 1472), (2944, 1600), "rim_north"),
        ((-3200, -2240), (-3104, 1472), "rim_west"),
        ((2816, -2240), (2944, 1472), "rim_east"),
    ):
        m.add_box(
            (rim_mins_xy[0], rim_mins_xy[1], 0),
            (rim_maxs_xy[0], rim_maxs_xy[1], 360),
            material="NATURE/ROCKWALL004",
            label=f"{rim_lbl}_low",
        )
        m.add_box(
            (rim_mins_xy[0], rim_mins_xy[1], 360),
            (rim_maxs_xy[0], rim_maxs_xy[1], 720),
            material="NATURE/ROCKWALL006",
            face_materials={"top": "NATURE/DIRTGROUND_CANYON4"},
            label=f"{rim_lbl}_high",
        )

    # ==================================================================
    # CARVED INTERIOR MOUNTAIN MESAS (Full 720 HU sheer canyon walls — zero narrow edge ledges!)
    # ==================================================================
    for mesa_mins_xy, mesa_maxs_xy, mesa_lbl in (
        # Pocket A: West Canyon Mesa filling the NW corner (-3104..-1280, -1664..1472)
        ((-3104, -1664), (-1280, 1472), "mesa_west"),
        # Pocket A Spur: dividing Zone 1, West Mesa, Central Peak & Coastal Plaza
        ((-1280, -768), (-256, 128), "mesa_west_mid_spur"),
        # Pocket B: South-Central Quarry Ridge separating Zone 1 south bend from Zone 2 south rim
        ((-768, -2240), (256, -1344), "ridge_south_central"),
        # Pocket C: Central Canyon Peak dividing Ramp 1, Viaduct Underpass & Coastal Plaza
        ((-256, -896), (640, 128), "peak_central"),
        # Pocket D: East Refinery Spine dividing CP 2 / Viaduct from RED Refinery Finale all the way to rim_south
        ((1344, -1088), (1664, 640), "spine_east"),
        ((1408, -2240), (1664, -1088), "spine_east_south"),
        # Pocket E: NW Bluff Rock Fill north of Mid Spawn (-1280..-768, 672..1472)
        ((-1280, 672), (-768, 1472), "mesa_nw_bluff"),
    ):
        m.add_box(
            (mesa_mins_xy[0], mesa_mins_xy[1], 0),
            (mesa_maxs_xy[0], mesa_maxs_xy[1], 360),
            material="NATURE/ROCKWALL004",
            label=f"{mesa_lbl}_low",
        )
        m.add_box(
            (mesa_mins_xy[0], mesa_mins_xy[1], 360),
            (mesa_maxs_xy[0], mesa_maxs_xy[1], 720),
            material="NATURE/ROCKWALL006",
            face_materials={"top": "NATURE/DIRTGROUND_CANYON4"},
            label=f"{mesa_lbl}_high",
        )

    # Invisible player-clip ceilings (`TOOLS/TOOLSPLAYERCLIP`) across the entire map over every
    # non-playable mountain mesa, outer canyon rim ledge (blocking narrow edge paths from first spawn
    # to last spawn), spawn gable roof, non-walkable shed/annex roof, and overhead archway/gantry up
    # to the skybox ceiling (Z=1280). Intentional high-ground decks with ramps (`z1_north_freight_shed`,
    # `z2_timber_mill`, `z3_harbor_boathouse`, `tunnel_catwalk`, `red_finale_battlements`) stay walkable.
    for clip_mins, clip_maxs, clip_lbl in (
        # Interior mountain mesas, ridges, peaks & spines (Z=720..1280)
        ((-3104, -1664, 720), (-1280, 1472, 1280), "clip_mesa_west"),
        ((-1280, -768, 720), (-256, 128, 1280), "clip_mesa_west_mid_spur"),
        ((-768, -2240, 720), (256, -1344, 1280), "clip_ridge_south_central"),
        ((-256, -896, 720), (640, 128, 1280), "clip_peak_central"),
        ((1344, -1088, 720), (1664, 640, 1280), "clip_spine_east"),
        ((1408, -2240, 720), (1664, -1088, 1280), "clip_spine_east_south"),
        ((-1280, 672, 720), (-768, 1472, 1280), "clip_mesa_nw_bluff"),
        # Outer canyon perimeter walls (Z=720..1280)
        ((-3200, -2368, 720), (2944, -2240, 1280), "clip_rim_south"),
        ((-3200, 1472, 720), (2944, 1600, 1280), "clip_rim_north"),
        ((-3200, -2240, 720), (-3104, 1472, 1280), "clip_rim_west"),
        ((2816, -2240, 720), (2944, 1472, 1280), "clip_rim_east"),
        # Spawn gable roofs
        ((-3084, -2252, 272), (-2708, -1684, 1280), "clip_blu_spawn_roof"),
        ((-1260, 148, 416), (-788, 684, 1280), "clip_mid_spawn_roof"),
        ((2388, -1452, 592), (2796, -724, 1280), "clip_red_spawn_roof"),
        # Non-walkable shed, customs, watchtower & refinery annex roofs
        ((-1296, -1552, 208), (-1136, -1200, 1280), "clip_z1_bend_house_roof"),
        ((-1168, -912, 208), (-496, -752, 1280), "clip_z1_north_customs_roof"),
        ((688, -1808, 512), (912, -1520, 1280), "clip_z2_mill_tower_roof"),
        ((1232, -2256, 368), (1424, -1584, 1280), "clip_z2_east_shed_roof"),
        ((-784, 752, 368), (-592, 1360, 1280), "clip_z4_west_shed_roof"),
        ((2224, -528, 528), (2832, 592, 1280), "clip_z5_east_annex_roof"),
        # Overhead archways, gatehouses, dividers, tunnel roof, conveyor & finale gantry
        ((-1808, -2240, 336), (-1680, -1792, 1280), "clip_z1_mid_archway"),
        ((-720, -1360, 352), (-560, -880, 1280), "clip_cp1_gatehouse"),
        ((256, -1536, 448), (672, -1440, 1280), "clip_z2_mill_archway"),
        ((816, -976, 480), (1360, -848, 1280), "clip_viaduct_gatehouse"),
        ((372, 116, 464), (524, 588, 1280), "clip_cp3_coastal_arch"),
        ((-192, 1184, 496), (320, 1312, 1280), "clip_z4_pump_divider"),
        ((224, 736, 672), (352, 1552, 1280), "clip_z4_conveyor_top"),
        ((624, 688, 672), (2256, 1360, 1280), "clip_tunnel_roof"),
        ((1664, -16, 624), (2368, 112, 1280), "clip_z5_refinery_bridge"),
        ((1696, -1136, 720), (2144, -1040, 1280), "clip_finale_gantry"),
    ):
        m.add_box(clip_mins, clip_maxs, material="TOOLS/TOOLSPLAYERCLIP", label=clip_lbl)

    # Rock outcrops & pine skyline groves crowning every mesa & canyon rim
    for rx, ry, rz, ryaw, rmdl in (
        (-1248, -1632, 0, 20, "models/props_mining/rock005.mdl"),
        (-736, -1440, 0, 110, "models/props_mining/rock001.mdl"),
        (224, -1472, 160, 45, "models/props_mining/rock003.mdl"),
        (-768, 192, 160, 95, "models/props_mining/rock001.mdl"),
    ):
        m.add_prop(rmdl, (rx, ry, rz), angles=(0, ryaw, 0))

    for tx, ty, tz, tyaw, tmdl in (
        (-2240, -1024, 720, 25, "models/props_foliage/tree02.mdl"),
        (-1792, -1152, 720, 115, "models/props_foliage/tree01.mdl"),
        (-1920, 320, 720, 60, "models/props_foliage/tree02.mdl"),
        (-2176, 960, 720, 140, "models/props_foliage/tree01.mdl"),
        (-768, -320, 720, 45, "models/props_foliage/tree02.mdl"),
        (-256, -1824, 720, 150, "models/props_foliage/tree02.mdl"),
        (192, -352, 720, 35, "models/props_foliage/tree02.mdl"),
        (448, -512, 720, 190, "models/props_foliage/tree01.mdl"),
        (1504, -256, 720, 80, "models/props_foliage/tree02.mdl"),
    ):
        m.add_prop(tmdl, (tx, ty, tz), angles=(0, tyaw, 0), solid=0)

    # ==================================================================
    # ZONE 1: BLU Coastal Rail Yard -> Bend +Y -> CP 1 "Harbor Freight Gate" (-640, -1088, 0)
    # (~2,560 HU -> ~51s @ 1x / ~28s @ 3x!)
    # ==================================================================
    m.add_box((-3104, -2240, 0), (-384, -768, 2), material="CONCRETE/CONCRETEFLOOR003", label="blu_yard_apron")

    # Initial BLU Spawn — Door locked during 30s RED setup; disabled when CP 2 flips Mid Spawn to BLU!
    blu_yard_room = m.add_spawn_room(
        "blu",
        mins=(-3040, -2208, 2),
        maxs=(-2752, -1728, 240),
        exit_face="+x",
        exit_width=224,
        exit_height=176,
        wall_material="METAL/WALL014B_HARBOR",
        floor_material="CONCRETE/CONCRETEFLOOR003",
        ceiling_material="METAL/IBEAM001",
        spawn_count=12,
        include_door=True,
        start_disabled=False,
        door_start_disabled=True,
        name_prefix="blu_spawn_yard",
    )
    _add_gable_roof(
        m, -3072, -2240, -2720, -1696, 272, 64,
        ridge_axis="y", wall_mat="METAL/WALL014B_HARBOR", roof_mat="METAL/IMETAL005",
        overhang=12, label="blu_spawn_gable",
    )
    m.add_prop("models/props_trainyard/awning001.mdl", (-2720, -1968, 192), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/chimney006.mdl", (-2944, -1824, 312), angles=(0, 0, 0))
    m.add_prop("models/props_lights/lamp001.mdl", (-2716, -1824, 224), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_lights/lamp001.mdl", (-2716, -2112, 224), angles=(0, 0, 0), solid=0)

    # Tight BLU Rail Corridor Buildings hugging the initial 1,408-HU run!
    # North Freight Shed hugging Y=-1792..-1664 (only 192 HU from rails!)
    _add_walkable_building(
        m,
        -2240, -1792, -1408, -1600, 2, 176,
        wall_mat="METAL/WALL014_HARBOR",
        roof_mat="METAL/FLOORPLATE01",
        door_sides=("west", "south", "east"),
        door_width=128,
        door_height=128,
        roof_deck=True,
        label="z1_north_freight_shed",
    )
    m.add_ramp((-2464, -1760, 2), (-2240, -1632, 176), ascend_toward="+x", material="WOOD/WOOD_WALL002", label="z1_shed_ramp")
    m.add_prop("models/props_trainyard/handrail128.mdl", (-2048, -1784, 192), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (-1664, -1784, 192), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_2fort/window004.mdl", (-2064, -1792, 92), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_2fort/window004.mdl", (-1584, -1792, 92), angles=(0, 270, 0), solid=0)

    # Mid-Yard Overhead Industrial Pipe Archway framing the long initial straightaway (breaks sightline!)
    m.add_wall_with_opening(
        (-1792, -2240, 2), (-1696, -1792, 336),
        axis="y", opening_center=-1984, opening_width=320, opening_height=256,
        material="CONCRETE/CONCRETEWALL009", label="z1_mid_archway",
    )
    m.add_box((-1808, -2152, 256), (-1680, -1816, 280), material="METAL/IBEAM001", label="z1_mid_arch_lintel")

    # Zone 1 Bend Warehouse hugging the +Y turn (-1280..-1184 on west, -832..-768 on east!)
    _add_walkable_building(
        m,
        -1280, -1536, -1152, -1216, 2, 192,
        wall_mat="CONCRETE/CONCRETEWALL_ISLAND001C",
        roof_mat="METAL/IMETAL005",
        door_sides=("north", "south"),
        door_width=96,
        door_height=128,
        gable_height=48,
        gable_axis="y",
        label="z1_bend_control_house",
    )
    # North Harbor Customs House hugging north edge of CP 1 (-1152..-512, Y=-896..-768)
    _add_walkable_building(
        m,
        -1152, -896, -512, -768, 2, 192,
        wall_mat="METAL/WALL014B_HARBOR",
        roof_mat="METAL/IMETAL005",
        door_sides=("west", "south", "east"),
        door_width=128,
        door_height=128,
        gable_height=48,
        gable_axis="x",
        label="z1_north_customs",
    )

    # CP 1 Choke: Harbor Freight Gatehouse (-704..-576, centered on Y=-1088)
    m.add_wall_with_opening(
        (-704, -1344, 2), (-576, -896, 352),
        axis="y", opening_center=-1088, opening_width=320, opening_height=256,
        material="CONCRETE/CONCRETEWALL_ISLAND001C", label="cp1_gatehouse_wall",
    )
    m.add_box((-720, -1264, 256), (-560, -912, 280), material="METAL/IBEAM001", label="cp1_gate_header")
    _add_gable_roof(
        m, -704, -1344, -576, -896, 352, 56,
        ridge_axis="y", wall_mat="CONCRETE/CONCRETEWALL_ISLAND001C", roof_mat="METAL/IMETAL005",
        overhang=16, label="cp1_gate_gable",
    )
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (-712, -1088, 308), angles=(0, 180, 0), solid=0)
    m.add_light((-736, -1088, 232), color="255 225 170 280")

    # Zone 1 Cover & Pickups
    m.add_prop("models/props_2fort/tank002.mdl", (-2112, -2144, 2), angles=(0, 90, 0))
    m.add_prop("models/props_c17/concrete_barrier001a.mdl", (-1312, -2144, 2), angles=(0, 15, 0))
    m.add_prop("models/props_2fort/miningcrate001.mdl", (-896, -1536, 2), angles=(0, 22, 0))
    m.add_pickup("health_medium", (-1824, -1696, 2))
    m.add_pickup("ammo_medium", (-1536, -1696, 2))
    m.add_pickup("health_small", (-960, -832, 2))
    m.add_pickup("ammo_medium", (-800, -832, 2))

    # ==================================================================
    # ZONE 2: Quarry Ramp 1 (Z=0 -> 160) -> East Turn -Y -> CP 2 "Timber Mill Switchback" (1088, -1984, 160)
    # (~2,520 HU -> ~50s @ 1x / ~28s @ 3x!)
    # ==================================================================
    # Smooth 1:3.2 climb ramp (512 run x 160 rise)
    m.add_ramp((-384, -1248, 0), (128, -928, 160), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR003", label="ramp1_main")
    m.add_box((-384, -1280, 0), (128, -1248, 176), material="CONCRETE/CONCRETEWALL009", label="ramp1_curb_south")
    m.add_box((-384, -928, 0), (128, -896, 176), material="CONCRETE/CONCRETEWALL009", label="ramp1_curb_north")

    # Elevated Quarry Plateau Z=160 covering Ramp 1 crest, South Quarry Rim & CP 2 Switchback!
    m.add_box((128, -2240, 0), (1408, -896, 160), material="CONCRETE/CONCRETEWALL009", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="cp2_quarry_plateau")

    # Connected 2-Story Frontier Timber Mill Complex hugging the inner corner of the -Y/+X switchback!
    _add_walkable_building(
        m,
        672, -1824, 928, -1216, 160, 336,
        wall_mat="WOOD/WOOD_WALL002",
        roof_mat="METAL/FLOORPLATE01",
        door_sides=("west", "south", "east"),
        door_width=128,
        door_height=136,
        roof_deck=True,
        label="z2_timber_mill",
    )
    # Full-width ramp ascending -Y cleanly onto the north edge of the Timber Mill roof deck!
    m.add_ramp((704, -1216, 160), (896, -960, 352), ascend_toward="-y", material="WOOD/WOOD_WALL004", label="z2_mill_deck_ramp")
    # Upper Mill Watchtower on south end with real pitched gable roof!
    m.add_box((704, -1792, 352), (896, -1536, 512), material="WOOD/WOOD_WALL004", label="z2_mill_tower")
    _add_gable_roof(
        m, 704, -1792, 896, -1536, 512, 64,
        ridge_axis="y", wall_mat="WOOD/WOOD_WALL004", roof_mat="METAL/IMETAL003",
        overhang=16, label="z2_mill_tower_gable",
    )
    m.add_prop("models/props_trainyard/handrail128.mdl", (680, -1344, 352), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (920, -1408, 352), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_2fort/chimney006.mdl", (800, -1664, 560), angles=(0, 0, 0))
    m.add_prop("models/props_gameplay/sign_gameplay01_witharrow_l.mdl", (664, -1472, 288), angles=(0, 180, 0), solid=0)

    # Overhead Timber Archway framing the -Y corridor past the Mill (breaks Ramp 1 -> CP 2 sightline!)
    m.add_wall_with_opening(
        (256, -1536, 160), (672, -1440, 448),
        axis="x", opening_center=512, opening_width=320, opening_height=256,
        material="WOOD/WOOD_WALL004", label="z2_mill_archway",
    )

    # East Quarry Retaining Shed hugging CP 2 east rim (X=1248..1408, Y=-2240..-1600)
    _add_walkable_building(
        m,
        1248, -2240, 1408, -1600, 160, 352,
        wall_mat="WOOD/WOOD_WALL004",
        roof_mat="METAL/IMETAL003",
        door_sides=("west", "north"),
        door_width=128,
        door_height=136,
        gable_height=48,
        gable_axis="y",
        label="z2_east_quarry_shed",
    )
    m.add_prop("models/props_2fort/miningcrate001.mdl", (320, -1984, 160), angles=(0, 16, 0))
    m.add_prop("models/props_c17/concrete_barrier001a.mdl", (800, -2144, 160), angles=(0, 5, 0))
    m.add_pickup("health_medium", (800, -1504, 160))
    m.add_pickup("ammo_medium", (800, -1344, 160))
    m.add_pickup("health_medium", (800, -1408, 352))
    m.add_pickup("ammo_small", (1328, -1920, 160))

    # ==================================================================
    # ZONE 3: Viaduct Gatehouse -> Steel Truss Bridge -> Coastal Plaza -> CP 3 (448, 384, 160)
    # (~2,880 HU -> ~58s @ 1x / ~32s @ 3x!)
    # ==================================================================
    # Viaduct South Timber Gatehouse (breaks CP 2 <-> Viaduct sniper sightline!)
    m.add_wall_with_opening(
        (832, -960, 160), (1344, -864, 480),
        axis="x", opening_center=1088, opening_width=320, opening_height=256,
        material="WOOD/WOOD_WALL002", label="viaduct_south_gatehouse",
    )
    m.add_box((920, -976, 416), (1256, -848, 440), material="METAL/IBEAM001", label="viaduct_gate_lintel")
    _add_gable_roof(
        m, 832, -960, 1344, -864, 480, 64,
        ridge_axis="x", wall_mat="WOOD/WOOD_WALL002", roof_mat="METAL/IMETAL003",
        overhang=16, label="viaduct_gate_gable",
    )

    # Elevated Steel Viaduct Bridge (X=928..1248, Y=-864..-192, Z=128..160 over Z=0 canyon ravine!)
    m.add_box((928, -864, 128), (1248, -192, 160), material="METAL/IBEAM001", face_materials={"top": "METAL/FLOORPLATE01"}, label="viaduct_deck")
    m.add_box((928, -864, 160), (948, -192, 192), material="METAL/WALL014B_HARBOR", label="viaduct_curb_west")
    m.add_box((1228, -864, 160), (1248, -192, 192), material="METAL/WALL014B_HARBOR", label="viaduct_curb_east")
    m.add_prop("models/props_mining/bridge_support01.mdl", (960, -704, 0), angles=(0, 0, 0))
    m.add_prop("models/props_mining/bridge_support01.mdl", (1216, -704, 0), angles=(0, 180, 0))
    m.add_prop("models/props_mining/bridge_support01.mdl", (960, -384, 0), angles=(0, 0, 0))
    m.add_prop("models/props_mining/bridge_support01.mdl", (1216, -384, 0), angles=(0, 180, 0))
    m.add_prop("models/props_mining/truss001_256.mdl", (944, -688, 160), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_mining/truss001_256.mdl", (944, -384, 160), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_mining/truss001_256.mdl", (1232, -688, 160), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_mining/truss001_256.mdl", (1232, -384, 160), angles=(0, 180, 0), solid=0)

    # Canyon Ravine Underpass flank & unobstructed TWO-WAY exit ramps (North to CP 3 Plaza, South to CP 2 Quarry!)
    m.add_pickup("health_full", (1088, -544, 0))
    m.add_pickup("ammo_full", (864, -544, 0))
    m.add_ramp((640, -192, 0), (832, 128, 160), ascend_toward="+y", material="CONCRETE/CONCRETEFLOOR003", label="canyon_underpass_exit_ramp")
    m.add_ramp((640, -896, 0), (832, -576, 160), ascend_toward="-y", material="CONCRETE/CONCRETEFLOOR003", label="canyon_underpass_south_ramp")

    # Coastal Overlook Plaza (Z=160) split cleanly around the recessed underpass stairwell (X=640..832, Y=-192..128)
    m.add_box((832, -192, 0), (1344, 128, 160), material="CONCRETE/CONCRETEWALL_ISLAND001C", face_materials={"top": "TILE/FLOOR_TILE_007A"}, label="cp3_plaza_east_wing")
    m.add_box((-800, 128, 0), (1344, 704, 160), material="CONCRETE/CONCRETEWALL_ISLAND001C", face_materials={"top": "TILE/FLOOR_TILE_007A"}, label="cp3_coastal_plaza_main")
    m.add_box((-768, 704, 0), (320, 1472, 160), material="CONCRETE/CONCRETEWALL_ISLAND001C", face_materials={"top": "TILE/FLOOR_TILE_007A"}, label="cp3_north_bluff_plaza")

    # SHARED FLIPPING MID SPAWN (ONLY mid spawn!) — RED owns it for CP 1-2; flips to BLU when CP 2 is capped!
    # Solid foundation down to Z=0 (zero edge pits); full sliding door, visualizers, working resupply, 12 spawns/team.
    m.add_box((-1280, 128, 0), (-800, 672, 160), material="CONCRETE/CONCRETEWALL_ISLAND001C", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="mid_spawn_foundation")
    mid_spawn = _add_shared_mid_spawn(
        m,
        mins=(-1216, 192, 160),
        maxs=(-832, 640, 384),
        evict_target="red_finale_tp_dest",
    )

    # Odyssey Harbor Boathouse & Clockhouse hugging CP 3 NE corner (X=448..1344, Y=576..704 + X=0..448, Y=576..768)
    _add_walkable_building(
        m,
        -192, 576, 320, 832, 160, 336,
        wall_mat="METAL/WALL014_HARBOR",
        roof_mat="METAL/IMETAL005",
        door_sides=("south", "west", "east"),
        door_width=128,
        door_height=136,
        roof_deck=True,
        label="z3_harbor_boathouse",
    )
    m.add_ramp((320, 608, 160), (544, 768, 352), ascend_toward="-x", material="WOOD/WOOD_WALL002", label="z3_boathouse_ramp")
    m.add_prop("models/props_trainyard/awning001.mdl", (64, 568, 304), angles=(0, 270, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (64, 584, 352), angles=(0, 90, 0), solid=0)

    # Coastal Overlook Stone Archway & Cover Pillar framing CP 3
    m.add_wall_with_opening(
        (384, 128, 160), (512, 576, 464),
        axis="y", opening_center=384, opening_width=320, opening_height=256,
        material="CONCRETE/CONCRETEWALL_ISLAND001C", label="cp3_coastal_arch",
    )
    _add_gable_roof(
        m, 384, 128, 512, 576, 464, 56,
        ridge_axis="y", wall_mat="CONCRETE/CONCRETEWALL_ISLAND001C", roof_mat="METAL/IMETAL005",
        overhang=12, label="cp3_arch_gable",
    )
    m.add_prop("models/props_2fort/miningcrate001.mdl", (832, 224, 160), angles=(0, 20, 0))
    m.add_prop("models/props_c17/concrete_barrier001a.mdl", (-128, 224, 160), angles=(0, 12, 0))
    m.add_pickup("health_medium", (64, 704, 160))
    m.add_pickup("ammo_medium", (224, 704, 160))
    m.add_pickup("health_small", (64, 704, 352))

    # ==================================================================
    # ZONE 4: North Bluff Switchback -> Ramp 2 (Z=160 -> 320) -> CP 4 "RED Foundry Tunnel" (832, 1024, 320)
    # (~2,710 HU -> ~54s @ 1x / ~30s @ 3x!)
    # ==================================================================
    # West Bluff Retaining Shed hugging the +Y turn (-768..-608, Y=704..1472)
    _add_walkable_building(
        m,
        -768, 768, -608, 1344, 160, 352,
        wall_mat="BRICK/WALL028",
        roof_mat="METAL/IMETAL003",
        door_sides=("east", "south"),
        door_width=128,
        door_height=136,
        gable_height=48,
        gable_axis="y",
        label="z4_west_bluff_shed",
    )
    # Main climb ramp heading +X (512 run x 160 rise = smooth 1:3.2 slope!)
    m.add_ramp((-192, 864, 160), (320, 1184, 320), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR003", label="ramp2_main")
    m.add_box((-192, 864, 0), (320, 1184, 160), material="CONCRETE/CONCRETEWALL009", label="ramp2_base")
    m.add_box((-192, 832, 160), (320, 864, 336), material="CONCRETE/CONCRETEWALL009", label="ramp2_curb_south")

    # Occluded North Flank Ramp parallel behind brick pump house
    m.add_ramp((-192, 1312, 160), (320, 1472, 320), ascend_toward="+x", material="WOOD/WOOD_WALL004", label="z4_north_flank_ramp")
    m.add_box((-192, 1312, 0), (320, 1472, 160), material="CONCRETE/CONCRETEWALL009", label="z4_north_flank_base")
    m.add_box((-192, 1184, 160), (320, 1312, 496), material="BRICK/WALL028", label="z4_pump_divider")

    # Overhead Industrial Conveyor Bridge spanning across Ramp 2 crest (Z=592..672), anchored on steel gantry columns + north cliff
    m.add_box((224, 736, 592), (352, 1552, 672), material="METAL/ISLAND_GANTRY_METAL001", label="z4_overhead_conveyor")
    m.add_box((232, 744, 352), (320, 824, 592), material="METAL/IBEAM001", label="z4_conveyor_leg_south")
    m.add_box((232, 1200, 496), (320, 1296, 592), material="METAL/IBEAM001", label="z4_conveyor_leg_mid")
    m.add_prop("models/props_trainyard/crane_box001.mdl", (288, 1024, 520), angles=(0, 0, 0), solid=0)

    # Upper Foundry Plateau (Z=320, X=320..2816, Y=640..1472) + Finale Plateau (X=1664..2816, Y=-2240..640)
    # Split cleanly around REAL recessed Refinery Core Bomb Pit (X=1792..2048, Y=-1408..-1152, Z=160)!
    m.add_box((320, 640, 0), (2816, 1472, 320), material="CONCRETE/CONCRETEWALL_ISLAND001C", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="upper_foundry_north")
    m.add_box((1664, -1152, 0), (2816, 640, 320), material="CONCRETE/CONCRETEWALL_ISLAND001C", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="upper_refinery_mid")
    m.add_box((1664, -2240, 0), (1792, -1152, 320), material="CONCRETE/CONCRETEWALL_ISLAND001C", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="upper_refinery_west_of_pit")
    m.add_box((2048, -2240, 0), (2816, -1152, 320), material="CONCRETE/CONCRETEWALL_ISLAND001C", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="upper_refinery_east_of_pit")
    m.add_box((1792, -2240, 0), (2048, -1408, 320), material="CONCRETE/CONCRETEWALL_ISLAND001C", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="upper_refinery_south_of_pit")
    # Recessed Refinery Core Pit floor (Z=160) + glowing amber core light + lethal core hazard trigger (no stuck players!)
    m.add_box((1792, -1408, 0), (2048, -1152, 160), material="METAL/IBEAM001", face_materials={"top": "METAL/FLOORPLATE01"}, label="finale_pit_floor")
    m.add_light((1920, -1280, 240), color="255 120 40 400")
    m.vmf.add_entity(
        Entity(
            classname="trigger_hurt",
            properties={"damage": "1000", "damagetype": "32", "spawnflags": "1"},
            brushes=[Brush.box((1792, -1408, 160), (2048, -1152, 224), material="TOOLS/TOOLSTRIGGER", label="finale_pit_hurt")],
        )
    )

    # RED Brick Foundry Tunnel enclosing CP 4 AND the East Bend (X=640..2240, Y=704..1344, Z=320..672)
    m.add_wall_with_opening(
        (640, 704, 320), (704, 1344, 672),
        axis="y", opening_center=1024, opening_width=320, opening_height=256,
        material="BRICK/WALL028", label="tunnel_west_portal",
    )
    m.add_box((624, 856, 576), (720, 1192, 600), material="METAL/IBEAM001", label="tunnel_west_lintel")
    m.add_wall_with_opening(
        (704, 1280, 320), (2240, 1344, 672),
        axis="x", opening_center=1024, opening_width=160, opening_height=144,
        material="BRICK/WALL028", label="tunnel_north_wall",
    )
    m.add_box((2176, 704, 320), (2240, 1280, 672), material="BRICK/WALL028", label="tunnel_east_wall")
    m.add_wall_with_opening(
        (704, 704, 320), (2176, 768, 672),
        axis="x", opening_center=1920, opening_width=320, opening_height=256,
        material="BRICK/WALL028", label="tunnel_south_portal",
    )
    m.add_box((1752, 688, 576), (2088, 784, 600), material="METAL/IBEAM001", label="tunnel_south_lintel")
    m.add_box((624, 688, 672), (2256, 1360, 704), material="METAL/IMETAL003", label="tunnel_roof")
    _add_gable_roof(
        m, 640, 704, 2240, 1344, 704, 96,
        ridge_axis="x", wall_mat="BRICK/WALL028", roof_mat="METAL/IMETAL003",
        overhang=16, label="tunnel_gable_roof",
    )
    # Interior Foundry steel ribs, unobstructed timber defender catwalk + metal stair ramp, and warm industrial lighting!
    for rx in (1024, 1408, 1792):
        m.add_box((rx, 768, 640), (rx + 32, 1280, 672), material="METAL/IBEAM001", label=f"tunnel_rib_{rx}")
    m.add_box(
        (704, 1152, 448),
        (1472, 1280, 464),
        material="METAL/IBEAM001",
        face_materials={"top": "WOOD/WOOD_FLOOR001"},
        label="tunnel_catwalk",
    )
    m.add_ramp(
        (1472, 1152, 320),
        (1792, 1280, 464),
        ascend_toward="-x",
        material="METAL/IBEAM001",
        slope_material="METAL/METALSTAIR001A",
        label="tunnel_catwalk_ramp",
    )
    m.add_prop("models/props_trainyard/handrail128.mdl", (896, 1158, 464), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (1216, 1158, 464), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_mining/support_wall001a.mdl", (2168, 864, 320), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_mining/support_wall001a.mdl", (2168, 1216, 320), angles=(0, 180, 0), solid=0)
    for lx in (896, 1280, 1664, 1984):
        m.add_light((lx, 1024, 616), color="255 208 145 420")
        m.add_prop("models/props_lights/light_fluorescent_farm.mdl", (lx, 1024, 670), angles=(0, 0, 0), solid=0)
    m.add_pickup("health_medium", (1024, 1216, 464))
    m.add_pickup("ammo_medium", (1280, 1216, 464))
    m.add_pickup("health_small", (2048, 864, 320))

    # ==================================================================
    # ZONE 5: RED Refinery Core Corridor & Finale Amphitheater (Z=320) -> CP 5 (1920, -1088, 320)
    # (~3,100 HU -> ~62s @ 1x / ~34s @ 3x!)
    # ==================================================================
    # Overhead Refinery Steel Bridge halfway down the -Y finale approach (breaks long sightline!)
    m.add_wall_with_opening(
        (1664, 0, 320), (2368, 96, 624),
        axis="x", opening_center=1920, opening_width=320, opening_height=256,
        material="BRICK/WALL029", label="z5_mid_refinery_bridge",
    )
    m.add_box((1752, -16, 576), (2088, 112, 600), material="METAL/IBEAM001", label="z5_bridge_lintel")

    # East RED Refinery Annex hugging east side of the -Y approach (X=2240..2816, Y=-512..640)
    _add_walkable_building(
        m,
        2240, -512, 2816, 576, 320, 512,
        wall_mat="BRICK/WALL028",
        roof_mat="METAL/IMETAL003",
        door_sides=("west", "south"),
        door_width=144,
        door_height=144,
        gable_height=64,
        gable_axis="y",
        label="z5_east_refinery_annex",
    )

    # RED Stronghold Spawn (Finale) — Enabled when CP 2 flips Mid Spawn to BLU!
    red_finale_room = m.add_spawn_room(
        "red",
        mins=(2432, -1408, 320),
        maxs=(2752, -768, 560),
        exit_face="-x",
        exit_width=224,
        exit_height=176,
        wall_material="BRICK/WALL029",
        floor_material="TILE/FLOOR_TILE_007A",
        ceiling_material="METAL/IBEAM001",
        spawn_count=12,
        include_door=True,
        start_disabled=True,
        name_prefix="red_spawn_finale",
    )
    m.vmf.add_entity(
        Entity(
            classname="info_teleport_destination",
            properties={
                "targetname": "red_finale_tp_dest",
                "origin": "2624 -1088 336",
                "angles": "0 180 0",
            },
        )
    )
    _add_gable_roof(
        m, 2400, -1440, 2784, -736, 592, 72,
        ridge_axis="y", wall_mat="BRICK/WALL029", roof_mat="METAL/IMETAL003",
        overhang=12, label="red_spawn_gable",
    )
    m.add_prop("models/props_trainyard/awning001.mdl", (2400, -1088, 512), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_lights/lamp001.mdl", (2396, -896, 544), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_lights/lamp001.mdl", (2396, -1280, 544), angles=(0, 180, 0), solid=0)

    # RED Upper Defense Battlements wrapping south of the Recessed Finale Pit (Z=480)
    m.add_box(
        (1664, -2240, 320),
        (2816, -1536, 480),
        material="BRICK/BRICKWALL004",
        face_materials={"top": "METAL/FLOORPLATE01"},
        label="red_finale_battlements",
    )
    m.add_ramp((2176, -1536, 320), (2368, -1376, 480), ascend_toward="-x", material="METAL/FLOORPLATE01", label="red_battlements_ramp_east")
    m.add_prop("models/props_trainyard/handrail128.mdl", (1792, -1544, 480), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (2048, -1544, 480), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (2240, -1544, 480), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (1920, -1528, 432), angles=(0, 90, 0), solid=0)

    # Finale Landmark Installation: Recessed Pit Rim + Train Bumper + Overhead Steel Gantry Crane + Blast Furnace!
    m.add_box((1760, -1440, 320), (2080, -1408, 344), material="METAL/IBEAM001", label="finale_pit_curb_south")
    m.add_box((1760, -1408, 320), (1792, -1152, 344), material="METAL/IBEAM001", label="finale_pit_curb_west")
    m.add_box((2048, -1408, 320), (2080, -1152, 344), material="METAL/IBEAM001", label="finale_pit_curb_east")
    m.add_prop("models/custom/train_bumper.mdl", (1920, -1156, 320), angles=(0, 0, 0))
    m.add_prop("models/props_trainyard/loading_tower.mdl", (2560, -1856, 480), angles=(0, 180, 0))
    m.add_prop("models/props_trainyard/crane_box001.mdl", (1920, -1088, 672), angles=(0, 90, 0), solid=0)
    m.add_box((1696, -1136, 320), (1760, -1040, 720), material="METAL/IBEAM001", label="finale_gantry_west")
    m.add_box((2080, -1136, 320), (2144, -1040, 720), material="METAL/IBEAM001", label="finale_gantry_east")
    m.add_box((1696, -1136, 704), (2144, -1040, 752), material="METAL/ISLAND_GANTRY_METAL001", label="finale_gantry_beam")

    # Finale Cover & Pickups
    m.add_prop("models/props_c17/concrete_barrier001a.mdl", (2176, -704, 320), angles=(0, 90, 0))
    m.add_prop("models/props_2fort/miningcrate001.mdl", (2240, -960, 320), angles=(0, 22, 0))
    m.add_prop("models/props_hydro/water_barrel_cluster.mdl", (2240, -1280, 320), angles=(0, 45, 0))
    m.add_pickup("health_medium", (1856, -1728, 480))
    m.add_pickup("ammo_full", (2080, -1728, 480))
    m.add_pickup("health_full", (2496, -192, 320))
    m.add_pickup("ammo_medium", (2496, 64, 320))

    # ==================================================================
    # 3-Point Valve-Scale Payload System (~14,300 HU, 30s RED setup, Standard 50/70/90 HU/s!)
    # ==================================================================
    path_points = [
        (-2432, -1984, 0),    # 0: Start in BLU Freight Yard (+X)
        (-1024, -1984, 0),    # 1: Turn +Y around BLU Warehouse
        (-1024, -1088, 0),    # 2: Turn +X through Harbor Freight Gatehouse
        (-384, -1088, 0),     # 3: Ramp 1 foot
        (128, -1088, 160),    # 4: Ramp 1 crest (512x160 = 1:3.2)
        (512, -1088, 160),    # 5: Turn -Y around Timber Mill
        (512, -1536, 160),    # 6: CP 1 - Timber Mill Crossing (condensed CP 1+2!)
        (512, -1984, 160),    # 7: Turn +X along South Quarry Rim
        (1088, -1984, 160),   # 8: Turn +Y toward Viaduct
        (1088, -864, 160),    # 9: Viaduct south gatehouse entrance
        (1088, -192, 160),    # 10: Viaduct north exit
        (1088, 384, 160),     # 11: Turn -X across Coastal Overlook Plaza
        (-320, 384, 160),     # 12: CP 2 - Coastal Overlook Plaza (directly in front of Mid Spawn!)
        (-448, 384, 160),     # 13: Turn +Y at West Coastal Bluff
        (-448, 1024, 160),    # 14: Turn +X at North Bluff
        (-192, 1024, 160),    # 15: Ramp 2 foot
        (320, 1024, 320),     # 16: Ramp 2 crest (512x160 = 1:3.2)
        (1920, 1024, 320),    # 17: Turn -Y inside Foundry East Bend
        (1920, -1088, 320),   # 18: CP 3 - Refinery Core Pit (Finale)
    ]
    checkpoints = [
        (6, "Timber Mill Crossing"),
        (12, "Coastal Overlook Plaza"),
        (18, "Refinery Core"),
    ]
    m.add_payload_system(
        path_points=path_points,
        checkpoints=checkpoints,
        cart_style="lilchewchew",
        railbed_material="CONCRETE/CONCRETEFLOOR003",
        timer_length=420,
        setup_length=30,
        time_bonus_per_cap=150,
        max_speed=100.0,
    )

    # Wire 30s setup unlock + shared Mid Spawn flip on CP 2!
    # - Setup finished (30s): unlock BLU Yard Spawn door trigger so BLU can exit
    # - CP 1 capped: tune respawn waves slightly (BLU 3s / RED 5s)
    # - CP 2 capped (in front of Mid Spawn):
    #     * RED leaves Mid Spawn -> RED Stronghold Spawn (with 1s eviction teleport for stragglers)
    #     * BLU leaves Yard Spawn -> captures Mid Spawn (after 0.5s clearout delay)
    vmf = m.build()
    for ent in vmf.entities:
        if ent.classname == "team_round_timer" and ent.properties.get("targetname") == "pl_round_timer":
            ent.add_connection("OnSetupFinished", blu_yard_room["door_trigger"], "Enable", refire=1)
            ent.add_connection("OnSetupFinished", blu_yard_room["door"], "Open", refire=1)
        elif ent.classname == "team_control_point" and ent.properties.get("targetname") == "pl_cp_1":
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "3", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetRedTeamRespawnWaveTime", "5", refire=1)
        elif ent.classname == "team_control_point" and ent.properties.get("targetname") == "pl_cp_2":
            # RED loses Mid Spawn & falls back to RED Stronghold Spawn
            ent.add_connection("OnCapTeam2", mid_spawn["red_spawns"], "Disable", refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["red_door_trig"], "Disable", refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["door"], "Close", refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["red_evict"], "Enable", delay=0.0, refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["red_evict"], "Disable", delay=1.0, refire=1)
            for key in ("spawns", "respawnroom", "visualizer", "door_trigger"):
                if red_finale_room.get(key):
                    ent.add_connection("OnCapTeam2", red_finale_room[key], "Enable", refire=1)

            # BLU leaves Yard Spawn & captures Mid Spawn (`SetTeam 3` flips the single visualizer cleanly!)
            ent.add_connection("OnCapTeam2", blu_yard_room["spawns"], "Disable", refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["room"], "SetTeam", "3", delay=0.5, refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["blu_spawns"], "Enable", delay=0.5, refire=1)
            ent.add_connection("OnCapTeam2", mid_spawn["blu_door_trig"], "Enable", delay=0.5, refire=1)

            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetBlueTeamRespawnWaveTime", "2", refire=1)
            ent.add_connection("OnCapTeam2", "tf_gamerules", "SetRedTeamRespawnWaveTime", "6", refire=1)

    return vmf
