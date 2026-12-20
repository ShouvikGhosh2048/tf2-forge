"""5-Point Payload map (`pl_frontier_odyssey`) — Full Valve-scale (~13,500 HU) carved canyon build.

Tuned to real Valve single-stage Payload pacing (`pl_badwater` 11.8k HU / `pl_upward` 14.4k HU)
using Valve's standard 50 / 70 / 90 HU/s cart speeds (`max_speed=100.0`):
  - CP 1 "Harbor Freight Gate"    : ~2,560 HU (~51s @ 1x / ~28s @ 3x)
  - CP 2 "Timber Mill Switchback" : ~2,520 HU (~50s @ 1x / ~28s @ 3x)
  - CP 3 "Coastal Overlook Plaza" : ~2,880 HU (~58s @ 1x / ~32s @ 3x)
  - CP 4 "RED Foundry Tunnel"     : ~2,710 HU (~54s @ 1x / ~30s @ 3x)
  - CP 5 "Refinery Core Pit"      : ~3,100 HU (~62s @ 1x / ~34s @ 3x)
  - Full uncontested push         : ~4m 35s @ 1x / ~2m 32s @ 3x

Features tightly carved double-S corridors (zero dead outer fields), stepped mountain mesas,
connected multi-wing pitched-roof buildings, Viaduct sightline gatehouse, unobstructed recessed
underpass flank, CP 2-unlocked BLU Forward Spawn, and a real recessed glowing Refinery Core pit.

Build & play:
    tf2-forge maps build maps/pl_frontier_odyssey.py --check-assets
    tf2-forge play maps/pl_frontier_odyssey.py --check-assets
"""

from tf2_forge.maps import Entity, MapBuilder, VMFMap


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
        material="NATURE/ROCKWALL001",
        face_materials={"top": "NATURE/DIRTGROUND_CANYON"},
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
    m.add_box((hx0, hy0, mid_z), (hx1, hy1, top_z), material="NATURE/ROCKWALL002", label=f"{label}_high")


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
    m.add_prop("models/props_lights/light_fluorescent_farm_124.mdl", (cx, cy, z1 - 2.0), angles=(0, 0, 0), solid=0)


def build() -> VMFMap:
    m = MapBuilder(skyname="sky_tf2_04")

    # Compact double-S canyon skybox: 6144 x 3968 x 1280 HU packing ~13,500 HU of track!
    m.add_skybox_shell(
        mins=(-3200, -2368, 0),
        maxs=(2944, 1600, 1280),
        floor_material="NATURE/DIRTGROUND_CANYON",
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

    # Outer recessed two-tier canyon perimeter cliffs
    _add_stepped_cliff_wall(m, -3200, -2368, 2944, -2240, 0, 560, recess_side="-y", recess_depth=64, label="rim_south")
    _add_stepped_cliff_wall(m, -3200, 1472, 2944, 1600, 0, 680, recess_side="+y", recess_depth=64, label="rim_north")
    _add_stepped_cliff_wall(m, -3200, -2240, -3104, 1472, 0, 560, recess_side="-x", recess_depth=48, label="rim_west")
    _add_stepped_cliff_wall(m, 2816, -2240, 2944, 1472, 0, 740, recess_side="+x", recess_depth=48, label="rim_east")

    # ==================================================================
    # CARVED INTERIOR MOUNTAIN MESAS (Pack the double-S bends tightly — zero dead space!)
    # ==================================================================
    # Pocket A: West Canyon Mesa filling the NW corner (-3104..-1280, -1664..1472)
    m.add_box(
        (-3104, -1664, 0),
        (-1280, 1472, 448),
        material="NATURE/ROCKWALL001",
        face_materials={"top": "NATURE/DIRTGROUND_CANYON"},
        label="mesa_west_base",
    )
    m.add_box(
        (-2944, -1536, 448),
        (-1408, 1344, 672),
        material="NATURE/ROCKWALL002",
        face_materials={"top": "NATURE/DIRTGROUND_CANYON"},
        label="mesa_west_peak",
    )
    # Recessed rock buttress between Zone 1 and CP 3 NW bluff (-1280..-768, -768..128)
    m.add_box(
        (-1280, -768, 0),
        (-768, 128, 416),
        material="NATURE/ROCKWALL001",
        face_materials={"top": "NATURE/DIRTGROUND_CANYON"},
        label="mesa_west_mid_spur",
    )
    # Pocket B: South-Central Quarry Ridge separating Zone 1 south bend from Zone 2 south rim
    m.add_box(
        (-768, -2240, 0),
        (256, -1344, 448),
        material="NATURE/ROCKWALL001",
        face_materials={"top": "NATURE/DIRTGROUND_CANYON"},
        label="ridge_south_central_base",
    )
    m.add_box(
        (-640, -2176, 448),
        (128, -1472, 608),
        material="NATURE/ROCKWALL002",
        label="ridge_south_central_peak",
    )
    # Pocket C: Central Canyon Peak dividing Ramp 1, Viaduct, and Coastal Plaza
    m.add_box(
        (-256, -832, 0),
        (832, 128, 480),
        material="NATURE/ROCKWALL001",
        face_materials={"top": "NATURE/DIRTGROUND_CANYON"},
        label="peak_central_base",
    )
    m.add_box(
        (-128, -704, 480),
        (704, 0, 672),
        material="NATURE/ROCKWALL002",
        label="peak_central_top",
    )
    # Pocket D: East Refinery Spine dividing Viaduct (Z=160) from RED Refinery Finale (Z=320)
    m.add_box(
        (1344, -1088, 0),
        (1664, 640, 560),
        material="NATURE/ROCKWALL001",
        face_materials={"top": "NATURE/DIRTGROUND_CANYON"},
        label="spine_east_base",
    )
    m.add_box(
        (1408, -960, 560),
        (1600, 512, 720),
        material="NATURE/ROCKWALL002",
        label="spine_east_crest",
    )

    # Rock outcrops & pine skyline groves crowning every mesa & canyon rim
    for rx, ry, rz, ryaw, rmdl in (
        (-1248, -1632, 0, 20, "models/props_mining/rock005.mdl"),
        (-736, -1440, 0, 110, "models/props_mining/rock001.mdl"),
        (224, -1472, 160, 45, "models/props_mining/rock003.mdl"),
        (800, -768, 0, 75, "models/props_mining/rock005.mdl"),
        (1344, -832, 160, 15, "models/props_mining/rock003.mdl"),
        (-768, 192, 160, 95, "models/props_mining/rock001.mdl"),
    ):
        m.add_prop(rmdl, (rx, ry, rz), angles=(0, ryaw, 0))

    for tx, ty, tz, tyaw, tmdl in (
        (-2240, -1024, 610, 25, "models/props_foliage/tree_pine_huge.mdl"),
        (-1792, -1344, 580, 115, "models/props_foliage/tree_pine01.mdl"),
        (-1792, 256, 610, 60, "models/props_foliage/tree_pine_huge.mdl"),
        (-256, -1856, 540, 150, "models/props_foliage/tree_pine_huge.mdl"),
        (256, -384, 610, 35, "models/props_foliage/tree_pine_huge.mdl"),
        (576, -576, 560, 190, "models/props_foliage/tree_pine01.mdl"),
        (1504, -256, 660, 80, "models/props_foliage/tree_pine_huge.mdl"),
        (1088, 1520, 560, 12, "models/props_foliage/tree_pine01.mdl"),
        (-192, 1520, 560, 140, "models/props_foliage/tree_pine_huge.mdl"),
    ):
        m.add_prop(tmdl, (tx, ty, tz), angles=(0, tyaw, 0), solid=0)

    # ==================================================================
    # ZONE 1: BLU Coastal Rail Yard -> Bend +Y -> CP 1 "Harbor Freight Gate" (-640, -1088, 0)
    # (~2,560 HU -> ~51s @ 1x / ~28s @ 3x!)
    # ==================================================================
    m.add_box((-3104, -2240, 0), (-384, -768, 2), material="CONCRETE/CONCRETEFLOOR003", label="blu_yard_apron")

    # Initial BLU Spawn (interior X=-3040..-2752; spawns at X=-2976, 128 HU clear of rim_west!)
    m.add_spawn_room(
        "blu",
        mins=(-3040, -2208, 2),
        maxs=(-2752, -1728, 240),
        exit_face="+x",
        exit_width=224,
        exit_height=176,
        wall_material="COALMINES/BLUE_WALL2_MIDDLE",
        floor_material="METAL/FLOORPLATE01",
        ceiling_material="METAL/IBEAM001",
        spawn_count=6,
    )
    _add_gable_roof(
        m, -3072, -2240, -2720, -1696, 272, 64,
        ridge_axis="y", wall_mat="COALMINES/BLUE_WALL2_MIDDLE", roof_mat="METAL/METALROOF004A",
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
        wall_mat="COALMINES/BLUE_WALL1_MIDDLE",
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
    m.add_prop("models/props_2fort/window004.mdl", (-1856, -1796, 96), angles=(0, 270, 0), solid=0)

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
        roof_mat="METAL/METALROOF004A",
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
        wall_mat="COALMINES/BLUE_WALL2_MIDDLE",
        roof_mat="METAL/METALROOF004A",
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
        ridge_axis="y", wall_mat="CONCRETE/CONCRETEWALL_ISLAND001C", roof_mat="METAL/METALROOF004A",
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
        ridge_axis="y", wall_mat="WOOD/WOOD_WALL004", roof_mat="METAL/METALROOF005A",
        overhang=16, label="z2_mill_tower_gable",
    )
    m.add_prop("models/props_2fort/sniper_fence01.mdl", (688, -1408, 352), angles=(0, 180, 0))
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
        roof_mat="METAL/METALROOF005A",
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
        ridge_axis="x", wall_mat="WOOD/WOOD_WALL002", roof_mat="METAL/METALROOF005A",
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
    m.add_prop("models/props_mining/truss001.mdl", (944, -528, 160), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_mining/truss001.mdl", (1232, -528, 160), angles=(0, 180, 0), solid=0)

    # Canyon Ravine Underpass flank & unobstructed climb ramp recessed into CP 3 south edge!
    m.add_pickup("health_full", (1088, -544, 0))
    m.add_pickup("ammo_full", (864, -544, 0))
    m.add_ramp((640, -192, 0), (832, 128, 160), ascend_toward="+y", material="CONCRETE/CONCRETEFLOOR003", label="canyon_underpass_exit_ramp")

    # Coastal Overlook Plaza (Z=160) split cleanly around the recessed underpass stairwell (X=640..832, Y=-192..128)
    m.add_box((832, -192, 0), (1344, 128, 160), material="CONCRETE/CONCRETEWALL_ISLAND001C", face_materials={"top": "TILE/FLOOR_TILE_007A"}, label="cp3_plaza_east_wing")
    m.add_box((-768, 128, 0), (1344, 704, 160), material="CONCRETE/CONCRETEWALL_ISLAND001C", face_materials={"top": "TILE/FLOOR_TILE_007A"}, label="cp3_coastal_plaza_main")
    m.add_box((-768, 704, 0), (320, 1472, 160), material="CONCRETE/CONCRETEWALL_ISLAND001C", face_materials={"top": "TILE/FLOOR_TILE_007A"}, label="cp3_north_bluff_plaza")

    # CP-2 UNLOCKED BLU FORWARD SPAWN tucked cleanly into the west bluff of Coastal Plaza!
    # Interior: X=-1216..-832, Y=192..640, Z=160..384 (100% clear of mesa_west & CP 3 plaza!)
    m.add_box((-1248, 160, 144), (-800, 672, 160), material="METAL/FLOORPLATE01", label="blu_fwd_floor")
    m.add_box((-1248, 160, 384), (-800, 672, 416), material="METAL/METALROOF004A", label="blu_fwd_roof")
    m.add_box((-1248, 160, 160), (-1216, 672, 384), material="COALMINES/BLUE_WALL2_MIDDLE", label="blu_fwd_west")
    m.add_box((-1216, 160, 160), (-800, 192, 384), material="COALMINES/BLUE_WALL2_MIDDLE", label="blu_fwd_south")
    m.add_box((-1216, 640, 160), (-800, 672, 384), material="COALMINES/BLUE_WALL2_MIDDLE", label="blu_fwd_north")
    m.add_wall_with_opening(
        (-832, 192, 160), (-800, 640, 384),
        axis="y", opening_center=416, opening_width=192, opening_height=160,
        material="COALMINES/BLUE_WALL2_MIDDLE", label="blu_fwd_east_door",
    )
    m.add_light((-1024, 416, 352), color="255 245 225 260")
    m.add_prop("models/props_trainyard/awning001.mdl", (-796, 416, 344), angles=(0, 0, 0), solid=0)
    # Initially disabled BLU forward spawn points — enabled by `pl_cp_2` OnCapTeam2!
    for fi, sy in enumerate((256.0, 352.0, 480.0, 576.0)):
        m.vmf.add_entity(
            Entity(
                classname="info_player_teamspawn",
                properties={
                    "targetname": "blu_fwd_spawns",
                    "origin": f"-1152 {sy:.1f} 176",
                    "angles": "0 0 0",
                    "TeamNum": "3",
                    "StartDisabled": "1",
                    "SpawnMode": "0",
                },
            )
        )

    # Odyssey Harbor Boathouse & Clockhouse hugging CP 3 NE corner (X=448..1344, Y=576..704 + X=0..448, Y=576..768)
    _add_walkable_building(
        m,
        -192, 576, 320, 832, 160, 336,
        wall_mat="METAL/WALL014_HARBOR",
        roof_mat="METAL/METALROOF004A",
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
        ridge_axis="y", wall_mat="CONCRETE/CONCRETEWALL_ISLAND001C", roof_mat="METAL/METALROOF004A",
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
        roof_mat="METAL/METALROOF005A",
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

    # Overhead Industrial Conveyor Bridge spanning across Ramp 2 crest (Z=592..672)
    m.add_box((224, 640, 592), (352, 1472, 672), material="METAL/ISLAND_GANTRY_METAL001", label="z4_overhead_conveyor")
    m.add_prop("models/props_trainyard/crane_box001.mdl", (288, 1024, 520), angles=(0, 0, 0), solid=0)

    # Upper Foundry Plateau (Z=320, X=320..2816, Y=640..1472) + Finale Plateau (X=1664..2816, Y=-2240..640)
    # Split cleanly around REAL recessed Refinery Core Bomb Pit (X=1792..2048, Y=-1408..-1152, Z=160)!
    m.add_box((320, 640, 0), (2816, 1472, 320), material="CONCRETE/CONCRETEWALL_ISLAND001C", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="upper_foundry_north")
    m.add_box((1664, -1152, 0), (2816, 640, 320), material="CONCRETE/CONCRETEWALL_ISLAND001C", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="upper_refinery_mid")
    m.add_box((1664, -2240, 0), (1792, -1152, 320), material="CONCRETE/CONCRETEWALL_ISLAND001C", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="upper_refinery_west_of_pit")
    m.add_box((2048, -2240, 0), (2816, -1152, 320), material="CONCRETE/CONCRETEWALL_ISLAND001C", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="upper_refinery_east_of_pit")
    m.add_box((1792, -2240, 0), (2048, -1408, 320), material="CONCRETE/CONCRETEWALL_ISLAND001C", face_materials={"top": "CONCRETE/CONCRETEFLOOR003"}, label="upper_refinery_south_of_pit")
    # Recessed Refinery Core Pit floor (Z=160) + glowing amber core light!
    m.add_box((1792, -1408, 0), (2048, -1152, 160), material="METAL/IBEAM001", face_materials={"top": "METAL/FLOORPLATE01"}, label="finale_pit_floor")
    m.add_light((1920, -1280, 240), color="255 120 40 400")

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
    m.add_box((624, 688, 672), (2256, 1360, 704), material="METAL/METALROOF005A", label="tunnel_roof")
    _add_gable_roof(
        m, 640, 704, 2240, 1344, 704, 96,
        ridge_axis="x", wall_mat="BRICK/WALL028", roof_mat="METAL/METALROOF005A",
        overhang=16, label="tunnel_gable_roof",
    )
    # Interior Foundry steel ribs, defender catwalk, and warm industrial lighting!
    for rx in (1024, 1408, 1792):
        m.add_box((rx, 768, 640), (rx + 32, 1280, 672), material="METAL/IBEAM001", label=f"tunnel_rib_{rx}")
    m.add_box((704, 1152, 448), (1664, 1280, 464), material="METAL/FLOORPLATE01", label="tunnel_catwalk")
    m.add_ramp((1472, 1152, 320), (1664, 1280, 464), ascend_toward="-x", material="METAL/IBEAM001", label="tunnel_catwalk_ramp")
    m.add_prop("models/props_trainyard/handrail128.mdl", (896, 1158, 464), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_trainyard/handrail128.mdl", (1216, 1158, 464), angles=(0, 90, 0), solid=0)
    m.add_prop("models/props_mining/support_wall001a.mdl", (2168, 960, 320), angles=(0, 180, 0), solid=0)
    m.add_prop("models/props_mining/support_wall001a.mdl", (2168, 1152, 320), angles=(0, 180, 0), solid=0)
    for lx in (896, 1280, 1664, 1984):
        m.add_light((lx, 1024, 616), color="255 208 145 420")
        m.add_prop("models/props_lights/light_fluorescent_farm_124.mdl", (lx, 1024, 670), angles=(0, 0, 0), solid=0)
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
        material="COALMINES/RED_BEAM2_MIDDLE", label="z5_mid_refinery_bridge",
    )
    m.add_box((1752, -16, 576), (2088, 112, 600), material="METAL/IBEAM001", label="z5_bridge_lintel")

    # East RED Refinery Annex hugging east side of the -Y approach (X=2240..2816, Y=-512..640)
    _add_walkable_building(
        m,
        2240, -512, 2816, 576, 320, 512,
        wall_mat="BRICK/WALL028",
        roof_mat="METAL/METALROOF005A",
        door_sides=("west", "south"),
        door_width=144,
        door_height=144,
        gable_height=64,
        gable_axis="y",
        label="z5_east_refinery_annex",
    )

    # RED Stronghold Spawn (interior X=2432..2752; spawns at X=2688, 128 HU clear of rim_east!)
    m.add_spawn_room(
        "red",
        mins=(2432, -1408, 320),
        maxs=(2752, -768, 560),
        exit_face="-x",
        exit_width=224,
        exit_height=176,
        wall_material="COALMINES/RED_BEAM2_MIDDLE",
        floor_material="TILE/FLOOR_TILE_007A",
        ceiling_material="METAL/IBEAM001",
        spawn_count=6,
    )
    _add_gable_roof(
        m, 2400, -1440, 2784, -736, 592, 72,
        ridge_axis="y", wall_mat="COALMINES/RED_BEAM2_MIDDLE", roof_mat="METAL/METALROOF005A",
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
    m.add_prop("models/props_2fort/sniper_fence01.mdl", (2240, -1568, 480), angles=(0, 90, 0))
    m.add_prop("models/props_gameplay/sign_wood_cap001.mdl", (1920, -1528, 432), angles=(0, 90, 0), solid=0)

    # Finale Landmark Installation: Recessed Pit Rim + Train Bumper + Overhead Steel Gantry Crane + Blast Furnace!
    m.add_box((1760, -1440, 320), (2080, -1408, 344), material="METAL/IBEAM001", label="finale_pit_curb_south")
    m.add_box((1760, -1408, 320), (1792, -1152, 344), material="METAL/IBEAM001", label="finale_pit_curb_west")
    m.add_box((2048, -1408, 320), (2080, -1152, 344), material="METAL/IBEAM001", label="finale_pit_curb_east")
    m.add_prop("models/custom/train_bumper.mdl", (1920, -1156, 320), angles=(0, 0, 0))
    m.add_prop("models/props_trainyard/blast_furnace001.mdl", (2560, -1856, 480), angles=(0, 180, 0))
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
    # 5-Point Valve-Scale Payload System (~13,500 HU, Standard 50/70/90 HU/s!)
    # ==================================================================
    path_points = [
        (-2432, -1984, 0),    # 0: Start in BLU Freight Yard (+X; flatbed_start=-2650, clear of BLU spawn X=-2720)
        (-1024, -1984, 0),    # 1: Turn +Y around BLU Warehouse (1,408 HU)
        (-1024, -1088, 0),    # 2: Turn +X into Harbor Freight Gatehouse (896 HU)
        (-640, -1088, 0),     # 3: CP 1 - Harbor Freight Gate
        (-384, -1088, 0),     # 4: Ramp 1 foot
        (128, -1088, 160),    # 5: Ramp 1 crest (512x160 = 1:3.2)
        (512, -1088, 160),    # 6: Turn -Y around Timber Mill
        (512, -1984, 160),    # 7: Turn +X along South Quarry Rim
        (1088, -1984, 160),   # 8: CP 2 - Timber Mill Switchback (turn +Y)
        (1088, -864, 160),    # 9: Viaduct south gatehouse entrance
        (1088, -192, 160),    # 10: Viaduct north exit
        (1088, 384, 160),     # 11: Turn -X across Coastal Overlook Plaza
        (448, 384, 160),      # 12: CP 3 - Coastal Overlook Plaza
        (-448, 384, 160),     # 13: Turn +Y at West Coastal Bluff
        (-448, 1024, 160),    # 14: Turn +X at North Bluff
        (-192, 1024, 160),    # 15: Ramp 2 foot
        (320, 1024, 320),     # 16: Ramp 2 crest (512x160 = 1:3.2)
        (832, 1024, 320),     # 17: CP 4 - RED Foundry Tunnel
        (1920, 1024, 320),    # 18: Turn -Y inside Foundry East Bend
        (1920, -1088, 320),   # 19: CP 5 - Refinery Core Pit (Finale)
    ]
    checkpoints = [
        (3, "Harbor Freight Gate"),
        (8, "Timber Mill Switchback"),
        (12, "Coastal Overlook Plaza"),
        (17, "RED Foundry Tunnel"),
        (19, "Refinery Core"),
    ]
    m.add_payload_system(
        path_points=path_points,
        checkpoints=checkpoints,
        cart_style="lilchewchew",
        timer_length=420,
        setup_length=0,
        time_bonus_per_cap=120,
        max_speed=100.0,
    )

    # Wire CP 2 capture to unlock BLU Forward Spawn on Coastal Plaza!
    vmf = m.build()
    for ent in vmf.entities:
        if ent.classname == "team_control_point" and ent.properties.get("targetname") == "pl_cp_2":
            ent.add_connection("OnCapTeam2", "blu_fwd_spawns", "Enable", refire=1)
            break

    return vmf
