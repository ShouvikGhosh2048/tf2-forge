"""Compact two-point Payload greybox (`pl_forge_quarry`) demonstrating ``tf2_forge.maps.kit``.

Layout overview (+X East, +Y North, +Z Up; ~3,150 HU bomb-cart track, 60s setup):
- Stage 1 (BLU Yard -> CP A "Crusher Bend"):
  - BLU starts in a 2-exit, setup-locked yard spawn (`blu_spawn_yard`) with glazed window
    overlooking the standard bomb cart (`cart_style="bomb"`).
  - Track runs east past an ore-loader archway and bends north along the west cutaway of
    the 2-story **Crusher House**, which doubles as a deliberate cross-map sightline block.
  - RED defends from a 2-exit forward quarry spawn (`red_spawn_quarry`).
- CP A Capture Handoff (named hook ``"A"``):
  - BLU advances to `blu_spawn_forward`; `blu_spawn_yard` closes/locks and evicts stragglers.
  - RED falls back to `red_spawn_pit` on the Upper Plateau; `red_spawn_quarry` closes/locks
    and evicts stragglers.
  - The elevated North Flank gate (`flank_gate_a`) opens, adding a high overlook/flank on B.
- Stage 2 (CP A -> CP B "Quarry Pit"):
  - Main bomb cart climbs the 1:3.5 Quarry Ramp (Z=0 -> 128) onto the Upper Plateau.
  - Attackers pressure B from three angles so defenders must turn to answer:
    1. West main cart ramp (`Y=448`)
    2. Permanently open Lower Quarry Flank climbing up from the South (`Y=128`)
    3. CP-A-unlocked Elevated North Flank overlooking & descending from the North (`Y=704`)

Build & verify (no install):
    tf2-forge maps build maps/pl_forge_quarry.py --profile fast --check-assets --json
"""

from __future__ import annotations

from tf2_forge.maps.builder import MapBuilder
from tf2_forge.maps.kit import (
    MAT_TRIGGER,
    MovingGate,
    Opening,
    PayloadStage,
    ResupplySpec,
    SpawnExit,
    SpawnRoom,
    TrackPlan,
    abox,
    add_beam,
    add_deck,
    add_detail,
    add_gable_roof,
    add_moving_gate,
    add_multi_exit_spawn,
    add_playerclip,
    add_prism,
    add_railing,
    add_shell,
    add_stairs,
    add_wall_cutouts,
    carve_boxes,
    configure_payload_stages,
    emit_boxes,
    hook_on_capture,
    hook_on_reset,
    place_pickup_on_ground,
    place_prop_on_ground,
)
from tf2_forge.maps.vmf import Brush, Entity, VMFMap

# Stock TF2 material palette (quarry greybox with clear BLU/neutral/RED reading)
MAT_GROUND = "NATURE/DIRTGROUND001"
MAT_FLOOR = "CONCRETE/CONCRETEFLOOR003"
MAT_FLOOR_DARK = "CONCRETE/CONCRETEFLOOR007"
MAT_ROCK = "NATURE/ROCKWALL004"
MAT_WALL_NEUTRAL = "CONCRETE/CONCRETEWALL011"
MAT_WALL_BLU = "CONCRETE/CONCRETEWALL011B"
MAT_WALL_RED = "CONCRETE/CONCRETEWALL011C"
MAT_METAL_BLU = "METAL/WALL016_HARBOR"
MAT_METAL_RED = "METAL/WALL014D_HARBOR"
MAT_ROOF = "METAL/IMETAL005"
MAT_DECK = "METAL/FLOORPLATE01"
MAT_BEAM = "METAL/IBEAM001"
MAT_RAIL = "METAL/ISLAND_GANTRY_METAL003"
MAT_HAZARD = "PROPS/HAZARDSTRIP001A"
MAT_DOOR = "METAL/METALDOOR001"
MAT_GLASS = "GLASS/GLASSWINDOW001A"
MAT_CURB = "CONCRETE/CONCRETEWALL009"
MAT_STAIR_TREAD = "METAL/METALSTAIR001A"


def _build_perimeter_and_terrain(m: MapBuilder) -> None:
    """Seal playable quarry bounds, add outer rock cliffs, cart ramp, and carved CP B plateau."""
    m.add_skybox_shell(
        mins=(-1600, -1088, 0),
        maxs=(1792, 1088, 896),
        floor_material=MAT_FLOOR,
    )
    m.add_sun(
        origin=(0, 0, 800),
        pitch=-42,
        yaw=130,
        light="255 232 196 760",
        ambient="145 178 224 340",
    )

    # Outer quarry rock walls + corner massing bluffs (clipped up to Z=896)
    rock_blocks = (
        ((-1600, -1088, 0), (1792, -960, 512), "rim_south"),
        ((-1600, 960, 0), (1792, 1088, 512), "rim_north"),
        ((-1600, -960, 0), (-1472, 960, 512), "rim_west"),
        ((1696, -960, 0), (1792, 960, 512), "rim_east"),
        ((-1472, -288, 0), (-1120, 960, 512), "bluff_nw"),
        ((1504, -960, 0), (1696, 128, 512), "bluff_se"),
    )
    for lo, hi, lbl in rock_blocks:
        m.add_box(lo, hi, material=MAT_ROCK, face_materials={"top": MAT_GROUND}, label=lbl)
        add_playerclip(m, (lo[0], lo[1], hi[2]), (hi[0], hi[1], 896), label=f"clip_{lbl}")

    # Upper Quarry Plateau (Z=0..128) carved cleanly around the recessed CP B Quarry Pit
    plateau = abox(
        (640, 128, 0),
        (1696, 960, 128),
        material=MAT_WALL_RED,
        face_materials={"top": MAT_FLOOR_DARK},
        label="upper_plateau",
    )
    pit_hole = (1120, 352, -1, 1280, 544, 130, MAT_BEAM)
    emit_boxes(m, carve_boxes([plateau], [pit_hole]), detail=False, label="upper_plateau")

    # Recessed Quarry Pit floor, glowing furnace light, lethal pit trigger, and hazard rim
    m.add_box((1120, 352, 0), (1280, 544, 16), material=MAT_DECK, label="pit_floor")
    m.add_light((1200, 448, 88), color="255 128 48 360")
    m.vmf.add_entity(
        Entity(
            classname="trigger_hurt",
            properties={"targetname": "quarry_pit_hurt", "damage": "1000", "damagetype": "32", "spawnflags": "1"},
            brushes=[Brush.box((1120, 352, 16), (1280, 544, 80), material=MAT_TRIGGER, label="quarry_pit_hurt")],
        )
    )
    add_detail(
        m,
        [
            Brush.box((1120, 544, 128), (1296, 560, 144), material=MAT_HAZARD, label="pit_curb_n"),
            Brush.box((1120, 336, 128), (1296, 352, 144), material=MAT_HAZARD, label="pit_curb_s"),
            Brush.box((1280, 352, 128), (1296, 544, 144), material=MAT_HAZARD, label="pit_curb_e"),
        ],
        label="pit_curbs",
    )

    # Main cart climb ramp (Z=0 -> 128 over 448 HU = 1:3.5 slope) + side retaining curbs
    m.add_ramp(
        (192, 288, 0),
        (640, 608, 128),
        ascend_toward="+x",
        material=MAT_CURB,
        slope_material=MAT_FLOOR,
        label="cart_climb_ramp",
    )
    m.add_box((192, 256, 0), (640, 288, 140), material=MAT_CURB, label="ramp_curb_s")
    m.add_box((192, 608, 0), (640, 640, 140), material=MAT_CURB, label="ramp_curb_n")


def _build_spawns(m: MapBuilder) -> dict[str, SpawnRoom]:
    """Build 4 disjoint multi-exit spawn rooms for real Stage 0 -> Stage 1 handoff at CP A."""
    blu_yard = add_multi_exit_spawn(
        m,
        "blu",
        mins=(-1440, -896, 0),
        maxs=(-1120, -320, 224),
        name="blu_spawn_yard",
        include_floor=False,
        spawn_count=12,
        wall_material=MAT_WALL_BLU,
        inner_material=MAT_WALL_NEUTRAL,
        floor_material=MAT_FLOOR,
        ceiling_material=MAT_ROOF,
        exits=[
            SpawnExit.centered("e", center=-656, width=192, z0=0, z1=144, label="main"),
            SpawnExit.centered("e", center=-392, width=112, z0=0, z1=144, label="north"),
        ],
        windows=[
            Opening("e", a0=-544, a1=-464, z0=64, z1=144, sill=True, glass_material=MAT_GLASS, label="setup_win"),
        ],
        lockers=[ResupplySpec("w", pos=-608)],
        start_disabled=False,
        lock_during_setup=True,
    )

    blu_forward = add_multi_exit_spawn(
        m,
        "blu",
        mins=(-1088, 384, 0),
        maxs=(-704, 832, 224),
        name="blu_spawn_forward",
        include_floor=False,
        spawn_count=12,
        wall_material=MAT_METAL_BLU,
        inner_material=MAT_WALL_NEUTRAL,
        floor_material=MAT_FLOOR,
        ceiling_material=MAT_ROOF,
        exits=[
            SpawnExit.centered("e", center=496, width=160, z0=0, z1=144, label="cart"),
            SpawnExit.centered("e", center=728, width=144, z0=0, z1=144, label="flank"),
        ],
        lockers=[ResupplySpec("w", pos=608)],
        start_disabled=True,
    )

    red_quarry = add_multi_exit_spawn(
        m,
        "red",
        mins=(1152, -768, 0),
        maxs=(1472, -256, 224),
        name="red_spawn_quarry",
        include_floor=False,
        spawn_count=12,
        wall_material=MAT_WALL_RED,
        inner_material=MAT_WALL_NEUTRAL,
        floor_material=MAT_FLOOR,
        ceiling_material=MAT_ROOF,
        exits=[
            SpawnExit.centered("w", center=-560, width=160, z0=0, z1=144, label="yard"),
            SpawnExit.centered("n", center=1296, width=160, z0=0, z1=144, label="trench"),
        ],
        lockers=[ResupplySpec("e", pos=-512)],
        start_disabled=False,
    )

    # Sits directly on top of Upper Plateau Z=128 (include_floor=False avoids overlapping world slabs)
    red_pit = add_multi_exit_spawn(
        m,
        "red",
        mins=(1344, 192, 128),
        maxs=(1664, 768, 352),
        name="red_spawn_pit",
        spawn_count=12,
        wall_material=MAT_METAL_RED,
        inner_material=MAT_WALL_NEUTRAL,
        floor_material=MAT_FLOOR_DARK,
        ceiling_material=MAT_ROOF,
        include_floor=False,
        exits=[
            SpawnExit.centered("w", center=320, width=160, z0=128, z1=272, label="south"),
            SpawnExit.centered("w", center=640, width=160, z0=128, z1=272, label="north"),
        ],
        lockers=[ResupplySpec("e", pos=480, z=128)],
        start_disabled=True,
    )

    # Clip all four spawn roofs up to the skybox ceiling
    for sp in (blu_yard, blu_forward, red_quarry, red_pit):
        t = 32.0
        add_playerclip(
            m,
            (sp.mins[0] - t, sp.mins[1] - t, sp.maxs[2] + t),
            (sp.maxs[0] + t, sp.maxs[1] + t, 896),
            label=f"clip_{sp.name}_roof",
        )

    return {
        "blu_yard": blu_yard,
        "blu_forward": blu_forward,
        "red_quarry": red_quarry,
        "red_pit": red_pit,
    }


def _build_crusher_house(m: MapBuilder) -> None:
    """Enterable 2-story cutaway Crusher House at the bend acting as a deliberate sightline block."""
    # Single opening table drives all 4 walls AND matching func_detail steel frames!
    crusher_openings = [
        Opening("w", a0=-192, a1=-32, z0=0, z1=144, label="crusher_w_door"),
        Opening("s", a0=144, a1=304, z0=0, z1=144, label="crusher_s_door"),
        Opening("e", a0=-240, a1=-80, z0=0, z1=144, label="crusher_e_door"),
        Opening("w", a0=-320, a1=96, z0=160, z1=288, label="crusher_w_cutaway"),
        Opening("n", a0=80, a1=416, z0=160, z1=288, label="crusher_n_cutaway"),
    ]
    add_shell(
        m,
        mins=(0, -448, 0),
        maxs=(512, 192, 320),
        wall_thickness=16.0,
        openings=crusher_openings,
        wall_material=MAT_WALL_NEUTRAL,
        inner_material=MAT_CURB,
        frame_material=MAT_BEAM,
        label="crusher_house",
    )

    # Interior 2nd-story crusher decks (L-shaped around the SE stairwell) + railings
    add_deck(
        m,
        16,
        -96,
        496,
        176,
        z=160,
        skirt=0,
        top_material=MAT_DECK,
        edge_material=MAT_BEAM,
        label="crusher_deck_n",
    )
    add_deck(
        m,
        16,
        -432,
        240,
        -96,
        z=160,
        skirt=0,
        top_material=MAT_DECK,
        edge_material=MAT_BEAM,
        rails="e",
        rail_material=MAT_RAIL,
        label="crusher_deck_w",
    )

    # Open-stringer structural stairs climbing from ground floor to the upper cutaway deck
    add_stairs(
        m,
        mins=(272, -352, 0),
        maxs=(432, -96, 160),
        ascend_toward="+y",
        material=MAT_BEAM,
        tread_material=MAT_STAIR_TREAD,
        step_height=12.0,
        solid=False,
        rails="l",
        rail_material=MAT_RAIL,
        label="crusher_stairs",
    )

    # Central crusher hopper & angled chute (world core blocks cross-map sniper sightlines)
    m.add_box(
        (272, -32, 160), (432, 128, 320), material=MAT_CURB, face_materials={"west": MAT_HAZARD}, label="crusher_core"
    )
    add_prism(
        m,
        [(288, 128), (416, 128), (432, 160), (272, 160)],
        a0=-32,
        a1=128,
        axis="y",
        material=MAT_BEAM,
        label="crusher_hopper_chute",
    )

    # Diagonal roof/gallery steel truss beams
    for y_truss in (-256, -64, 112):
        add_beam(m, (16, y_truss, 304), (496, y_truss, 304), 10, 14, MAT_BEAM, label=f"crusher_tie_{y_truss}")
    add_beam(m, (24, -320, 160), (24, -240, 288), 8, 10, MAT_RAIL, label="crusher_brace_sw")
    add_beam(m, (24, 96, 160), (24, 16, 288), 8, 10, MAT_RAIL, label="crusher_brace_nw")

    # Pitched industrial gable roof + playerclip up to skybox
    add_gable_roof(
        m,
        0,
        -448,
        512,
        192,
        z=320,
        rise=72,
        ridge_axis="y",
        roof_material=MAT_ROOF,
        wall_material=MAT_WALL_NEUTRAL,
        trim_material=MAT_BEAM,
        overhang=16,
        label="crusher_gable",
    )
    add_playerclip(m, (-16, -464, 320), (528, 208, 896), label="clip_crusher_roof")

    # Interior lights on both floors so the cutaway reads cleanly against outdoor sunlight
    m.add_light((160, -128, 136), color="255 224 176 280")
    m.add_light((384, -192, 136), color="255 224 176 260")
    m.add_light((144, 16, 296), color="255 232 192 320")


def _build_stage_a_yard_and_lower_flank(m: MapBuilder) -> None:
    """Build Stage 1 sightline archway, yard cover, and the permanently open Lower Quarry Flank."""
    # Stage 1 ore-loader archway breaking BLU spawn -> Bend sniper line
    add_wall_cutouts(
        m,
        mins=(-672, -960, 0),
        maxs=(-576, -288, 320),
        side="w",
        openings=[
            Opening.centered("w", center=-640, width=288, z0=0, z1=224, label="yard_arch_track"),
            Opening.centered("w", center=-384, width=144, z0=0, z1=160, label="yard_arch_flank"),
        ],
        material=MAT_WALL_BLU,
        inner_material=MAT_WALL_NEUTRAL,
        frame_material=MAT_BEAM,
        label="yard_loader_arch",
    )
    add_playerclip(m, (-672, -960, 320), (-576, -288, 896), label="clip_yard_arch")

    # Low quarry cover block in the NW yard pocket between BLU spawns
    m.add_box((-832, -64, 0), (-704, 128, 128), material=MAT_CURB, label="yard_nw_cover")

    # Permanently open Lower Quarry Flank (South trench -> stairs emerging South of CP B)
    add_stairs(
        m,
        mins=(896, -64, 0),
        maxs=(1088, 128, 128),
        ascend_toward="+y",
        material=MAT_CURB,
        tread_material=MAT_FLOOR,
        step_height=12.0,
        solid=True,
        rails="lr",
        rail_material=MAT_RAIL,
        label="lower_flank_stairs",
    )
    # Framed overhead ore-conveyor lintel marking the lower trench mouth + cover block at stair crest
    m.add_box((640, -192, 0), (704, -128, 160), material=MAT_BEAM, label="trench_pillar_w")
    m.add_box((640, -192, 160), (896, 128, 208), material=MAT_CURB, label="trench_overhang")
    add_playerclip(m, (640, -192, 208), (896, 128, 896), label="clip_trench_overhang")
    m.add_box((896, 224, 128), (1056, 272, 208), material=MAT_CURB, label="b_south_cover")
    m.add_light((768, -64, 136), color="255 216 164 260")


def _build_elevated_north_flank(m: MapBuilder) -> tuple[MovingGate, str]:
    """Build the elevated North Flank unlocked on CP A capture by a moving gate."""
    # West approach stairs (convenient from BLU Forward Spawn 2 and behind CP A)
    add_stairs(
        m,
        mins=(-576, 704, 0),
        maxs=(-320, 896, 160),
        ascend_toward="+x",
        material=MAT_BEAM,
        tread_material=MAT_STAIR_TREAD,
        step_height=12.0,
        solid=False,
        rails="r",
        rail_material=MAT_RAIL,
        label="north_flank_stairs_w",
    )
    # West catwalk deck leading up to the CP-A security gatehouse
    add_deck(
        m,
        -320,
        672,
        224,
        928,
        z=160,
        joist_spacing=128,
        top_material=MAT_DECK,
        edge_material=MAT_BEAM,
        rails="s",
        rail_material=MAT_RAIL,
        label="north_flank_deck_w",
    )
    # Support piers under the west catwalk
    for px in (-288, -32, 192):
        m.add_box((px, 680, 0), (px + 24, 704, 152), material=MAT_BEAM, label=f"catwalk_pier_{px}")

    # Gatehouse wall across the elevated catwalk + moving gate opened at CP A
    add_wall_cutouts(
        m,
        mins=(224, 640, 160),
        maxs=(288, 960, 448),
        side="w",
        openings=[Opening("w", a0=704, a1=896, z0=160, z1=304, label="flank_gate_opening")],
        material=MAT_WALL_NEUTRAL,
        inner_material=MAT_CURB,
        frame_material=MAT_BEAM,
        label="flank_gatehouse",
    )
    flank_gate = add_moving_gate(
        m,
        mins=(248, 704, 160),
        maxs=(264, 896, 304),
        name="flank_gate_a",
        movedir="-90 0 0",
        speed=120.0,
        lip=8.0,
        material=MAT_DOOR,
        face_materials={"bottom": MAT_HAZARD},
        label="flank_gate_a",
    )
    # Seal above and beside the gatehouse so players cannot jump around the locked flank before A
    add_playerclip(m, (224, 608, 160), (288, 640, 896), label="clip_gatehouse_s")
    add_playerclip(m, (224, 640, 448), (288, 960, 896), label="clip_gatehouse_top")

    # Visual unlock beacon sprite above the gatehouse opening (shown when CP A caps)
    beacon_name = "flank_gate_beacon"
    m.vmf.add_entity(
        Entity(
            classname="env_sprite",
            properties={
                "targetname": beacon_name,
                "origin": "216 800 336",
                "model": "sprites/light_glow03.vmt",
                "rendermode": "9",
                "rendercolor": "110 255 130",
                "renderamt": "220",
                "scale": "0.6",
                "GlowProxySize": "8",
                "spawnflags": "0",
            },
        )
    )

    # East catwalk deck overlooking the Quarry Ramp and North flank of CP B
    add_deck(
        m,
        288,
        672,
        1088,
        928,
        z=160,
        joist_spacing=128,
        top_material=MAT_DECK,
        edge_material=MAT_BEAM,
        label="north_flank_deck_e",
    )
    # Railing along the west half of the east catwalk, leaving an open overlook drop near CP B
    add_railing(m, [(292, 676, 160), (832, 676, 160)], material=MAT_RAIL, label="north_flank_rail_e")
    for px in (352, 608):
        m.add_box((px, 680, 0), (px + 24, 704, 152), material=MAT_BEAM, label=f"catwalk_pier_e_{px}")

    # Short descent stairs onto the Upper Plateau (Z=160 -> 128) north-east of CP B
    add_stairs(
        m,
        mins=(1088, 704, 128),
        maxs=(1152, 896, 160),
        ascend_toward="-x",
        material=MAT_CURB,
        tread_material=MAT_STAIR_TREAD,
        step_height=11.0,
        solid=True,
        label="north_flank_stairs_e",
    )
    return flank_gate, beacon_name


def _place_cover_and_pickups(m: MapBuilder) -> None:
    """Seat cover props and health/ammo pickups cleanly using ground contact queries."""
    # Tactical cover props seated automatically on exact floor heights
    props = (
        ("models/props_c17/concrete_barrier001a.mdl", -864, -448, (0, 15, 0)),
        ("models/props_2fort/miningcrate001.mdl", -448, -768, (0, 20, 0)),
        ("models/props_2fort/miningcrate001.mdl", -448, 128, (0, -15, 0)),
        ("models/props_c17/concrete_barrier001a.mdl", 800, 560, (0, 90, 0)),
        ("models/props_2fort/miningcrate001.mdl", 768, -224, (0, 10, 0)),
        ("models/props_mining/rock001.mdl", -1040, -160, (0, 45, 0)),
    )
    for mdl, px, py, ang in props:
        place_prop_on_ground(m, mdl, px, py, angles=ang, below_z=240.0)

    # Balanced pickups rewarding yard control, Crusher balcony, lower flank, elevated flank, and B hold
    pickups = (
        ("health_small", -768, 224, 120.0),
        ("ammo_medium", -768, 288, 120.0),
        ("health_medium", 96, -256, 260.0),  # Crusher upper west balcony (Z=160)
        ("ammo_medium", 96, -176, 260.0),  # Crusher upper west balcony (Z=160)
        ("health_medium", 736, -64, 120.0),  # Permanently open Lower Quarry Flank (Z=0)
        ("ammo_medium", 816, -64, 120.0),  # Permanently open Lower Quarry Flank (Z=0)
        ("health_medium", 576, 800, 260.0),  # CP-A Elevated North Flank catwalk (Z=160)
        ("ammo_small", 672, 800, 260.0),  # CP-A Elevated North Flank catwalk (Z=160)
        ("health_medium", 1216, 704, 240.0),  # Upper Plateau North-East hold (Z=128)
        ("ammo_full", 1216, 224, 240.0),  # Upper Plateau South-East hold (Z=128)
    )
    for kind, x, y, ceiling_z in pickups:
        place_pickup_on_ground(m, kind, x, y, below_z=ceiling_z)

    # Welcome spectator camera overlooking the Crusher House bend & CP A
    m.vmf.add_entity(
        Entity(
            classname="info_observer_point",
            properties={
                "targetname": "cam_welcome",
                "origin": "-640 -288 384",
                "angles": "24 25 0",
                "defaultwelcome": "1",
                "StartDisabled": "0",
            },
        )
    )


def build() -> VMFMap:
    """Build ``pl_forge_quarry`` and return its complete ``VMFMap``."""
    m = MapBuilder(skyname="sky_badlands_01")

    _build_perimeter_and_terrain(m)
    spawns = _build_spawns(m)
    _build_crusher_house(m)
    _build_stage_a_yard_and_lower_flank(m)
    flank_gate, beacon_name = _build_elevated_north_flank(m)
    _place_cover_and_pickups(m)

    # Track plan feeding MapBuilder.add_payload_system (standard bomb cart, 60s setup)
    track = (
        TrackPlan((-960, -640, 0), heading=0.0)
        .straight(704)
        .turn_left(90)
        .straight(640)
        .mark("Crusher Bend")
        .straight(448)
        .turn_right(90)
        .straight(448)
        .straight(448, dz=128)
        .straight(448)
        .mark("Quarry Pit")
    )
    path_points, checkpoints = track.to_payload_args()
    payload = m.add_payload_system(
        path_points=path_points,
        checkpoints=checkpoints,
        cart_style="bomb",
        timer_length=300,
        setup_length=60,
        time_bonus_per_cap=180,
        max_speed=100.0,
    )

    # Real Stage 0 -> Stage 1 handoff at CP A + moving flank gate + clean round restarts
    wiring = configure_payload_stages(
        m,
        payload,
        stages=[
            PayloadStage(
                blu_spawns=spawns["blu_yard"],
                red_spawns=spawns["red_quarry"],
                blu_wave_time=3.0,
                red_wave_time=7.0,
            ),
            PayloadStage(
                blu_spawns=spawns["blu_forward"],
                red_spawns=spawns["red_pit"],
                blu_wave_time=3.0,
                red_wave_time=8.0,
                on_enter_open=(flank_gate,),
            ),
        ],
        hook_names=("A", "B"),
    )
    # Example custom map-specific action attached via the named CP A capture hook + round reset
    hook_on_capture(m, wiring, "A", beacon_name, "ShowSprite")
    hook_on_reset(m, wiring, beacon_name, "HideSprite")

    return m.build()
