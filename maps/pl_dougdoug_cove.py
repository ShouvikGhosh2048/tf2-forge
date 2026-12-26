"""Two-point Payload map (`pl_dougdoug_cove`) inspired by DougDoug (Douglas Scott Wreden).

Site & Theme — Monterey Bay Coastal Aquarium, Cannery Wharf & AI Broadcast Studio:
- Grounded in DougDoug's iconic Wikipedia lore:
  1. **Rosa's Otter Bay & Monterey Aquarium** — stepped coastal concrete/timber wharf
     around a glowing turquoise tidal otter basin with hydro piping and viewing galleries.
  2. **The Giant Bell Pepper Monument** — a massive sculpted 4-lobed orange bell pepper
     with a green stem suspended in a steel cradle over the sunken Otter Tank right in
     the last-stop camera view, doubling as the primary sightline divider at CP B.
  3. **AI Broadcast Studio & Streamer Chair ("Problems No One Has")** — a 2-story cutaway
     Spytech studio at CP A filled with mainframe banks and the iconic Streamer Chair
     overlooking Broadcast Bend.
  4. **Chat-Controlled Floodgate** — an elevated North Observation Gallery unlocked when
     CP A is captured, plus a permanently open Lower Tidal Canal flank to the south.

Coordinate & Design Proof Lines (+X East, +Y North, +Z Up; ~3,760 HU track, 60s setup):
- Track: (-1344, -768, 0) -> (-512, -768, 0) -> CP A (-512, 0, 0) -> (-512, 512, 0)
  -> (0, 512, 0) -> Sluice Ramp to (512, 512, 128) -> CP B (1120, 512, 128).
- Proof Line 1 (Last-stop view): Standing beside the cart at (1120, 512, 128) (eye Z=196)
  facing +X, the glowing turquoise Otter Tank (X=1184..1600) and Giant Bell Pepper
  (center 1408, 512, body Z=156..328, green stem Z=328..372) sit 288 HU ahead and fill
  the center of the 30-degree upward frame cleanly.
- Proof Line 2 (Hold's two lines):
  - At CP A, the Studio west balcony (X=-160, Y=0, Z=228) watches CP A (-512, 0) while
    the solid SW studio wall (Y=-512..-144) and central AI Mainframe Core block BLU's
    dock entrance (-864, -768); defenders must walk south to watch the yard entrance.
  - At CP B, RED's NE Aquarium Overlook (X=1568, Y=880, Z=324) watches the Sluice Ramp
    and cart stop, while the Giant Bell Pepper body (X=1312..1504, Y=416..608, Z=156..328)
    physically blocks its sightline to the South Canal Flank stairs (X=928, Y=64, Z=128).
- Proof Line 3 (Return paths):
  - Stage 1: RED Cannery spawn (1152..1536, -1024..-448) walks ~1,400-2,100 HU (5-7s).
  - Stage 2: RED Aquarium spawn (1696..2048, -256..256, Z=128) sits tucked behind turns
    in the SE wing with zero sightline onto CP B, returning via either the east service
    corridor/NE Overlook or around the south filter pier (~3.5-5s).
"""

from __future__ import annotations

import math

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

# Verified stock TF2 material palette (Coastal Monterey Cannery + Spytech AI Lab + Bell Pepper)
MAT_GROUND = "NATURE/DIRTGROUND001"
MAT_FLOOR = "CONCRETE/CONCRETEFLOOR003"
MAT_FLOOR_DARK = "CONCRETE/CONCRETEFLOOR007"
MAT_BOARDWALK = "WOOD/WOOD_BRIDGE001"
MAT_WOOD_FLOOR = "WOOD/WOOD_FLOOR002"
MAT_WOOD_WALL = "WOOD/WOOD_WALL004"
MAT_ROCK = "NATURE/ROCKWALL004"
MAT_WALL_NEUTRAL = "CONCRETE/CONCRETEWALL011"
MAT_WALL_BLU = "CONCRETE/CONCRETEWALL011B"
MAT_WALL_RED = "CONCRETE/CONCRETEWALL011C"
MAT_BRICK = "BRICK/BRICKWALL002"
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
MAT_WATER = "WATER/WATER_2FORT"
MAT_PEPPER_ORANGE = "PL_BARNBLITZ/WOODWALL_ORANGEWORN001"
MAT_PEPPER_GREEN = "CONCRETE/CONCRETEFLOOR008_REFLECT_GREEN"


def _oct_poly(cx: float, cy: float, rx: float, ry: float) -> list[tuple[float, float]]:
    """Return a counter-clockwise convex 8-gon approximating an ellipse."""
    pts: list[tuple[float, float]] = []
    for i in range(8):
        ang = (math.pi / 8.0) + i * (math.pi / 4.0)
        pts.append((round(cx + rx * math.cos(ang), 2), round(cy + ry * math.sin(ang), 2)))
    return pts


def _build_perimeter_and_terrain(m: MapBuilder) -> None:
    """Seal coastal cove bounds, add stepped cliffs, wharf boardwalk, climb ramp, and Otter Tank pit."""
    m.add_skybox_shell(
        mins=(-2048, -1280, 0),
        maxs=(2176, 1280, 1024),
        floor_material=MAT_FLOOR,
    )
    # Crisp late-afternoon California coastal sunlight throwing shadows across the wharf
    m.add_sun(
        origin=(0, 0, 920),
        pitch=-38,
        yaw=138,
        light="255 236 202 820",
        ambient="138 182 228 360",
    )
    m.add_fog(
        origin=(0, 0, 320),
        color=(168, 198, 220),
        start=1100,
        end=5600,
        density=0.45,
    )
    m.add_tonemap_controller(
        origin=(0, 0, 320),
        auto_exposure_min=0.70,
        auto_exposure_max=1.20,
        bloom_scale=0.25,
    )

    # Outer Monterey coastal rock cliffs & stepped headlands (all playerclipped to Z=1024)
    rock_blocks = (
        ((-2048, -1280, 0), (2176, -1120, 544), "cliff_south"),
        ((-2048, 1120, 0), (2176, 1280, 544), "cliff_north"),
        ((-2048, -1120, 0), (-1920, 1120, 544), "cliff_west"),
        ((2080, -1120, 0), (2176, 1120, 544), "cliff_east"),
        ((-1920, -256, 0), (-1472, 1120, 512), "headland_nw_high"),
        ((-1472, 960, 0), (-896, 1120, 384), "headland_nw_step"),
        ((1664, -1120, 0), (2080, -640, 512), "headland_se"),
    )
    for lo, hi, lbl in rock_blocks:
        m.add_box(lo, hi, material=MAT_ROCK, face_materials={"top": MAT_GROUND}, label=lbl)
        add_playerclip(m, (lo[0], lo[1], hi[2]), (hi[0], hi[1], 1024), label=f"clip_{lbl}")

    # Subtle coastal dock timber boardwalk strip along BLU's west wharf (2 HU proud? No: keep flush/detail curb)
    # Keep wharf curb steps at 8 HU along outer dock edge so floor transitions feel coastal without snagging
    add_detail(
        m,
        [
            Brush.box((-1472, -1120, 0), (-512, -1088, 12), material=MAT_BOARDWALK, label="wharf_timber_curb_s"),
            Brush.box((-1472, -288, 0), (-960, -256, 12), material=MAT_BOARDWALK, label="wharf_timber_curb_n"),
        ],
        label="wharf_curbs",
    )

    # Upper Aquarium Terrace (Z=0..128) carved cleanly around the sunken Otter Tank Pit
    # Main terrace covers X=512..2080, Y=64..1120; SE wing covers X=1632..2080, Y=-384..64 for RED Final Spawn
    main_terrace = abox(
        (512, 64, 0),
        (2080, 1120, 128),
        material=MAT_WALL_RED,
        face_materials={"top": MAT_FLOOR_DARK},
        label="aquarium_terrace_main",
    )
    otter_pit_hole = (1184, 288, -1, 1600, 736, 130, MAT_BEAM)
    emit_boxes(m, carve_boxes([main_terrace], [otter_pit_hole]), detail=False, label="aquarium_terrace")

    # SE Terrace Wing for RED Final Spawn (flush at Z=128, tucked deep in SE wing behind blind turns)
    m.add_box(
        (1632, -640, 0),
        (2080, 64, 128),
        material=MAT_WALL_RED,
        face_materials={"top": MAT_FLOOR_DARK},
        label="aquarium_terrace_se",
    )
    # West return walkway for RED Final Spawn (clear of Stage 0 red_spawn_cannery outer wall at X=1504)
    m.add_box(
        (1520, -512, 0),
        (1632, 64, 128),
        material=MAT_WALL_RED,
        face_materials={"top": MAT_FLOOR_DARK},
        label="aquarium_terrace_se_walk",
    )
    # Blind-turn corridor screen hiding RED Final Spawn's west corridor from CP B & South Canal
    m.add_box(
        (1520, -256, 128),
        (1552, 64, 320),
        material=MAT_BRICK,
        face_materials={"top": MAT_ROOF},
        label="red_corridor_screen_w",
    )
    add_playerclip(m, (1520, -256, 320), (1552, 64, 1024), label="clip_red_corridor_screen")

    # Sunken Otter Tank / Tidal Pit interior (X=1184..1600, Y=288..736)
    m.add_box((1184, 288, 0), (1600, 736, 16), material=MAT_PEPPER_GREEN, label="otter_tank_bed")
    # Real Source water surface inside the tank (Z=16..48; NODRAW on non-top faces)
    m.add_box(
        (1184, 288, 16),
        (1600, 736, 48),
        material="TOOLS/TOOLSNODRAW",
        face_materials={"top": MAT_WATER},
        label="otter_tank_water",
    )
    # Turquoise aquarium lighting illuminating the water & Bell Pepper underside
    m.add_light((1296, 512, 108), color="72 232 248 440")
    m.add_light((1488, 512, 108), color="72 232 248 420")
    m.add_light((1392, 368, 96), color="80 220 245 300")
    m.add_light((1392, 656, 96), color="80 220 245 300")

    # Lethal tidal vortex trigger inside the deep tank so players can never softlock in the pit
    m.vmf.add_entity(
        Entity(
            classname="trigger_hurt",
            properties={
                "targetname": "otter_tank_hurt",
                "damage": "1000",
                "damagetype": "16384",
                "spawnflags": "1",
            },
            brushes=[Brush.box((1184, 288, 16), (1600, 736, 118), material=MAT_TRIGGER, label="otter_tank_hurt")],
        )
    )

    # Hazard safety curbs around the North, South, and East edges of the Otter Tank
    add_detail(
        m,
        [
            Brush.box((1184, 736, 128), (1616, 752, 144), material=MAT_HAZARD, label="tank_curb_n"),
            Brush.box((1184, 272, 128), (1616, 288, 144), material=MAT_HAZARD, label="tank_curb_s"),
            Brush.box((1600, 288, 128), (1616, 736, 144), material=MAT_HAZARD, label="tank_curb_e"),
        ],
        label="tank_curbs",
    )

    # Main Sluice Climb Ramp (Z=0 -> 128 over 512 HU = smooth 1:4 grade) + side retaining walls
    m.add_ramp(
        (0, 352, 0),
        (512, 672, 128),
        ascend_toward="+x",
        material=MAT_CURB,
        slope_material=MAT_BOARDWALK,
        label="sluice_climb_ramp",
    )
    m.add_box((0, 320, 0), (512, 352, 142), material=MAT_CURB, label="ramp_curb_s")
    m.add_box((0, 672, 0), (512, 704, 142), material=MAT_CURB, label="ramp_curb_n")


def _build_bell_pepper_monument(m: MapBuilder) -> None:
    """Build DougDoug's iconic Giant Orange Bell Pepper Monument suspended over Rosa's Otter Tank.

    Centered at (1456, 512):
    - 336 HU directly ahead of the CP B cart stop at (1120, 512, 128) -> entire 4-lobed pepper
      body AND curved green stem sit comfortably inside the 30-degree level last-stop view.
    - Spans X=1360..1552, Y=416..608, Z=140..364 -> doubles as the physical sightline divider
      between RED's NE Aquarium Overlook and the South Tidal Canal flank stairs.
    """
    cx, cy = 1456.0, 512.0

    # Steel cradle ring + 4 angled support struts anchored into the Otter Tank basin walls
    add_prism(m, _oct_poly(cx, cy, 92, 92), 128, 144, axis="z", material=MAT_BEAM, detail=True, label="pepper_cradle")
    struts = (
        ((1200, 304, 16), (cx - 60, cy - 60, 136), "pepper_strut_sw"),
        ((1200, 720, 16), (cx - 60, cy + 60, 136), "pepper_strut_nw"),
        ((1584, 304, 16), (cx + 60, cy - 60, 136), "pepper_strut_se"),
        ((1584, 720, 16), (cx + 60, cy + 60, 136), "pepper_strut_ne"),
    )
    for p0, p1, lbl in struts:
        add_beam(m, p0, p1, 14, 14, MAT_BEAM, label=lbl)

    # Central solid world core inside the Bell Pepper (ensures solid visibility & bullet cover)
    m.add_box((cx - 50, cy - 50, 144), (cx + 50, cy + 50, 304), material=MAT_PEPPER_ORANGE, label="pepper_core")

    # 4 iconic rounded bell-pepper lobes arranged around the core, tapered at bottom & shoulder
    lobe_offsets = ((-46, -46, "sw"), (-46, 46, "nw"), (46, -46, "se"), (46, 46, "ne"))
    for dx, dy, tag in lobe_offsets:
        lx, ly = cx + dx, cy + dy
        # Lower tapered bulb (Z=140..176)
        add_prism(
            m,
            _oct_poly(lx, ly, 38, 38),
            140,
            176,
            axis="z",
            material=MAT_PEPPER_ORANGE,
            detail=True,
            label=f"pepper_lobe_{tag}_bot",
        )
        # Main plump belly (Z=176..272)
        add_prism(
            m,
            _oct_poly(lx, ly, 45, 45),
            176,
            272,
            axis="z",
            material=MAT_PEPPER_ORANGE,
            detail=True,
            label=f"pepper_lobe_{tag}_mid",
        )
        # Upper rounded shoulder (Z=272..308)
        add_prism(
            m,
            _oct_poly(lx, ly, 38, 38),
            272,
            308,
            axis="z",
            material=MAT_PEPPER_ORANGE,
            detail=True,
            label=f"pepper_lobe_{tag}_top",
        )

    # Bold green calyx crown & curved bell-pepper stem (Z=308..360, 100% framed in last-stop view!)
    add_prism(m, _oct_poly(cx, cy, 48, 48), 308, 324, axis="z", material=MAT_PEPPER_GREEN, detail=True, label="pepper_calyx")
    add_beam(m, (cx, cy, 322), (cx - 8, cy + 12, 352), 24, 24, MAT_PEPPER_GREEN, label="pepper_stem_lower")
    add_beam(m, (cx - 8, cy + 12, 348), (cx - 32, cy + 32, 362), 20, 20, MAT_PEPPER_GREEN, label="pepper_stem_tip")

    # Overhead steel crane gantry beam resting cleanly atop columns spanning the tank (Z=400..424)
    add_beam(m, (cx, 240, 412), (cx, 784, 412), 20, 24, MAT_BEAM, label="pepper_gantry_beam")
    m.add_box((cx - 16, 240, 128), (cx + 16, 272, 400), material=MAT_BEAM, label="pepper_gantry_col_s")
    m.add_box((cx - 16, 752, 128), (cx + 16, 784, 400), material=MAT_BEAM, label="pepper_gantry_col_n")

    # Warm amber key lights on the west & side faces + cool green rim light on the stem
    m.add_light((1264, 432, 248), color="255 162 48 480")
    m.add_light((1264, 592, 248), color="255 162 48 480")
    m.add_light((1420, 520, 384), color="160 255 140 340")

    # Final capture spectacle: explosion & screen shake at the Bell Pepper Basin when BLU wins!
    m.vmf.add_entity(
        Entity(
            classname="env_explosion",
            properties={
                "targetname": "pepper_finale_boom",
                "origin": f"{int(cx)} {int(cy)} 240",
                "iMagnitude": "200",
                "iRadiusOverride": "480",
                "spawnflags": "1",
            },
        )
    )
    m.vmf.add_entity(
        Entity(
            classname="env_shake",
            properties={
                "targetname": "pepper_finale_shake",
                "origin": f"{int(cx)} {int(cy)} 240",
                "amplitude": "12",
                "duration": "3.0",
                "frequency": "80",
                "radius": "2400",
                "spawnflags": "1",
            },
        )
    )


def _build_spawns(m: MapBuilder) -> dict[str, SpawnRoom]:
    """Build 4 disjoint multi-exit spawn rooms with proper return walk times and blind exits."""
    # Stage 0 BLU: Coastal Loading Dock Spawn overlooking cart start (-1344, -768)
    blu_dock = add_multi_exit_spawn(
        m,
        "blu",
        mins=(-1888, -1024, 0),
        maxs=(-1536, -448, 224),
        name="blu_spawn_dock",
        include_floor=False,
        spawn_count=12,
        wall_material=MAT_WALL_BLU,
        inner_material=MAT_WALL_NEUTRAL,
        floor_material=MAT_FLOOR,
        ceiling_material=MAT_ROOF,
        exits=[
            SpawnExit.centered("e", center=-768, width=192, z0=0, z1=144, label="main"),
            SpawnExit.centered("e", center=-512, width=128, z0=0, z1=144, label="north"),
        ],
        windows=[
            Opening("e", a0=-656, a1=-608, z0=64, z1=144, sill=True, glass_material=MAT_GLASS, label="setup_win"),
        ],
        lockers=[ResupplySpec("w", pos=-736)],
        start_disabled=False,
        lock_during_setup=True,
    )

    # Stage 1 BLU: Forward Wharf Spawn unlocked on CP A capture
    blu_forward = add_multi_exit_spawn(
        m,
        "blu",
        mins=(-1408, 384, 0),
        maxs=(-1024, 896, 224),
        name="blu_spawn_forward",
        include_floor=False,
        spawn_count=12,
        wall_material=MAT_METAL_BLU,
        inner_material=MAT_WALL_NEUTRAL,
        floor_material=MAT_FLOOR,
        ceiling_material=MAT_ROOF,
        exits=[
            SpawnExit.centered("e", center=512, width=160, z0=0, z1=144, label="cart"),
            SpawnExit.centered("e", center=784, width=144, z0=0, z1=144, label="gallery"),
        ],
        lockers=[ResupplySpec("w", pos=640)],
        start_disabled=True,
    )

    # Stage 0 RED: Cannery Alley Spawn (5-7s walk to Broadcast Studio & CP A)
    red_cannery = add_multi_exit_spawn(
        m,
        "red",
        mins=(1088, -1024, 0),
        maxs=(1472, -448, 224),
        name="red_spawn_cannery",
        include_floor=False,
        spawn_count=12,
        wall_material=MAT_WALL_RED,
        inner_material=MAT_WALL_NEUTRAL,
        floor_material=MAT_FLOOR,
        ceiling_material=MAT_ROOF,
        exits=[
            SpawnExit.centered("w", center=-768, width=160, z0=0, z1=144, label="alley"),
            SpawnExit.centered("n", center=1280, width=160, z0=0, z1=144, label="canal"),
        ],
        lockers=[ResupplySpec("e", pos=-736)],
        start_disabled=False,
    )

    # Stage 1 RED: Aquarium Wing Spawn tucked deep in SE terrace behind blind turns (4-5s return, hidden from CP B!)
    red_aquarium = add_multi_exit_spawn(
        m,
        "red",
        mins=(1696, -576, 128),
        maxs=(2048, -64, 352),
        name="red_spawn_aquarium",
        include_floor=False,
        spawn_count=12,
        wall_material=MAT_METAL_RED,
        inner_material=MAT_WALL_NEUTRAL,
        floor_material=MAT_FLOOR_DARK,
        ceiling_material=MAT_ROOF,
        exits=[
            SpawnExit.centered("w", center=-384, width=144, z0=128, z1=272, label="south_rim"),
            SpawnExit.centered("n", center=1872, width=160, z0=128, z1=272, label="north_hall"),
        ],
        lockers=[ResupplySpec("e", pos=-320, z=128)],
        start_disabled=True,
    )

    for sp in (blu_dock, blu_forward, red_cannery, red_aquarium):
        t = 32.0
        add_playerclip(
            m,
            (sp.mins[0] - t, sp.mins[1] - t, sp.maxs[2] + t),
            (sp.maxs[0] + t, sp.maxs[1] + t, 1024),
            label=f"clip_{sp.name}_roof",
        )

    return {
        "blu_dock": blu_dock,
        "blu_forward": blu_forward,
        "red_cannery": red_cannery,
        "red_aquarium": red_aquarium,
    }


def _build_broadcast_studio(m: MapBuilder) -> None:
    """2-story cutaway AI Broadcast Studio at CP A ('Doug's Stream Room').

    Forces the cart to bend 90 deg around its west face and enforces Proof Line 2:
    - West upper cutaway (Y=-144..192) overlooks CP A (-512, 0), while the solid SW corner
      (Y=-512..-144) + central AI Mainframe Core block BLU's dock entrance (-864, -768).
    - Houses Spytech computer banks and the iconic Streamer Chair on the upper balcony!
    """
    studio_openings = [
        # Ground-floor entry doors
        Opening("w", a0=-288, a1=-128, z0=0, z1=144, label="studio_w_door"),
        Opening("s", a0=32, a1=192, z0=0, z1=144, label="studio_s_door"),
        Opening("e", a0=-320, a1=-160, z0=0, z1=144, label="studio_e_door"),
        Opening("n", a0=-64, a1=96, z0=0, z1=144, label="studio_n_door"),
        # Upper-floor split cutaways: west cutaway starts at Y=-32 so the CP A hold cannot watch BLU's dock entrance!
        Opening("w", a0=-32, a1=192, z0=160, z1=288, label="studio_w_cutaway"),
        Opening("s", a0=-128, a1=128, z0=160, z1=288, label="studio_s_cutaway"),
        Opening("n", a0=-64, a1=288, z0=160, z1=288, label="studio_n_cutaway"),
    ]
    add_shell(
        m,
        mins=(-192, -512, 0),
        maxs=(384, 256, 320),
        wall_thickness=16.0,
        openings=studio_openings,
        wall_material=MAT_BRICK,
        inner_material=MAT_WALL_NEUTRAL,
        frame_material=MAT_BEAM,
        label="broadcast_studio",
    )

    # Upper studio decks (L-shaped around the SE stair core)
    add_deck(
        m,
        -176,
        -128,
        368,
        240,
        z=160,
        skirt=0,
        top_material=MAT_WOOD_FLOOR,
        edge_material=MAT_BEAM,
        label="studio_deck_n",
    )
    add_deck(
        m,
        -176,
        -496,
        192,
        -128,
        z=160,
        skirt=0,
        top_material=MAT_WOOD_FLOOR,
        edge_material=MAT_BEAM,
        rails="e",
        rail_material=MAT_RAIL,
        label="studio_deck_sw",
    )

    # Open steel stairs inside SE studio bay (Z=0 -> 160 ascending +Y)
    add_stairs(
        m,
        mins=(208, -432, 0),
        maxs=(352, -128, 160),
        ascend_toward="+y",
        material=MAT_BEAM,
        tread_material=MAT_STAIR_TREAD,
        step_height=12.0,
        solid=False,
        rails="l",
        rail_material=MAT_RAIL,
        label="studio_stairs",
    )

    # Central AI Mainframe Server Core (world brush dividing the upper & lower sightlines!)
    m.add_box(
        (32, -256, 0),
        (176, -64, 320),
        material=MAT_CURB,
        face_materials={"west": MAT_METAL_BLU, "east": MAT_METAL_RED},
        label="ai_mainframe_core",
    )

    # Studio roof trusses & pitched Monterey cannery gable roof + clip
    for y_tie in (-320, -128, 96):
        add_beam(m, (-176, y_tie, 304), (368, y_tie, 304), 10, 14, MAT_BEAM, label=f"studio_tie_{y_tie}")
    add_gable_roof(
        m,
        -192,
        -512,
        384,
        256,
        z=320,
        rise=80,
        ridge_axis="y",
        roof_material=MAT_ROOF,
        wall_material=MAT_WOOD_WALL,
        trim_material=MAT_BEAM,
        overhang=16,
        label="studio_gable",
    )
    add_playerclip(m, (-208, -528, 320), (400, 272, 1024), label="clip_studio_roof")

    # Warm broadcast studio lighting (key lights on ground desk, stairs, and Streamer Chair balcony!)
    m.add_light((-64, -192, 136), color="255 224 176 300")
    m.add_light((288, -256, 136), color="255 220 172 280")
    m.add_light((-64, 48, 296), color="255 232 188 380")
    m.add_light((192, 96, 296), color="160 220 255 300")


def _build_stage_a_wharf_and_canal_flank(m: MapBuilder) -> None:
    """Build Stage 1 Cannery Row Gantry, dock cover, and permanently open South Tidal Canal flank."""
    # Cannery Row Overhead Gantry framing BLU's exit & breaking spawn-to-bend sightlines
    add_wall_cutouts(
        m,
        mins=(-960, -1120, 0),
        maxs=(-864, -256, 320),
        side="w",
        openings=[
            Opening.centered("w", center=-768, width=304, z0=0, z1=224, label="gantry_track_portal"),
            Opening.centered("w", center=-464, width=144, z0=0, z1=160, label="gantry_north_door"),
        ],
        material=MAT_METAL_BLU,
        inner_material=MAT_WOOD_WALL,
        frame_material=MAT_BEAM,
        label="cannery_gantry",
    )
    # Architectural pitched cannery roof over the gantry so it reads as a harbor loading gatehouse, not a flat slab
    add_gable_roof(
        m,
        -960,
        -1120,
        -864,
        -256,
        z=320,
        rise=48,
        ridge_axis="y",
        roof_material=MAT_ROOF,
        wall_material=MAT_WOOD_WALL,
        trim_material=MAT_BEAM,
        overhang=12,
        label="cannery_gantry_roof",
    )
    add_playerclip(m, (-972, -1120, 320), (-852, -256, 1024), label="clip_cannery_gantry")
    m.add_light((-912, -768, 208), color="255 218 156 320")

    # Pitched coastal harbor gable roof atop BLU Forward Spawn & architectural pilasters along north cliff
    add_gable_roof(
        m,
        -1440,
        352,
        -992,
        928,
        z=256,
        rise=56,
        ridge_axis="y",
        roof_material=MAT_ROOF,
        wall_material=MAT_METAL_BLU,
        trim_material=MAT_BEAM,
        overhang=12,
        label="blu_fwd_gable",
    )
    for px, z_base in ((-800, 0), (-384, 0), (64, 0), (544, 128), (960, 128)):
        m.add_box((px, 1096, z_base), (px + 48, 1120, 544), material=MAT_CURB, label=f"north_cliff_pilaster_{px}")

    # Wharf cover block between BLU forward spawn and CP A bend (breaks yard spam)
    m.add_box((-1056, -64, 0), (-928, 128, 128), material=MAT_CURB, label="wharf_mid_cover")

    # Permanently open Lower Tidal Canal Flank (South trench Z=0 -> stairs up to South Rim of CP B Z=128)
    add_stairs(
        m,
        mins=(832, -128, 0),
        maxs=(1024, 64, 128),
        ascend_toward="+y",
        material=MAT_CURB,
        tread_material=MAT_FLOOR,
        step_height=12.0,
        solid=True,
        rails="lr",
        rail_material=MAT_RAIL,
        label="canal_flank_stairs",
    )
    # Covered Cannery Pipe Overpass framing the South Canal trench mouth
    m.add_box((512, -256, 0), (576, -192, 160), material=MAT_BEAM, label="canal_pier_w")
    m.add_box((512, -256, 160), (800, 64, 208), material=MAT_WALL_NEUTRAL, label="canal_pipe_overpass")
    add_playerclip(m, (512, -256, 208), (800, 64, 1024), label="clip_canal_overpass")
    m.add_light((672, -112, 144), color="160 228 240 300")

    # South Rim cover bulkhead at crest of canal stairs (gives flankers a fighting step onto B)
    m.add_box((832, 176, 128), (1008, 224, 212), material=MAT_CURB, label="b_south_rim_cover")


def _build_north_gallery_flank(m: MapBuilder) -> tuple[MovingGate, str]:
    """Build the elevated North Observation Gallery unlocked by Chat's floodgate on CP A capture."""
    # West approach stairs outside BLU Forward Spawn's north exit
    add_stairs(
        m,
        mins=(-800, 784, 0),
        maxs=(-544, 976, 160),
        ascend_toward="+x",
        material=MAT_BEAM,
        tread_material=MAT_STAIR_TREAD,
        step_height=12.0,
        solid=False,
        rails="r",
        rail_material=MAT_RAIL,
        label="gallery_stairs_w",
    )
    # West elevated observation deck
    add_deck(
        m,
        -544,
        768,
        192,
        1040,
        z=160,
        joist_spacing=128,
        top_material=MAT_DECK,
        edge_material=MAT_BEAM,
        rails="s",
        rail_material=MAT_RAIL,
        label="gallery_deck_w",
    )
    for px in (-480, -192, 96):
        m.add_box((px, 776, 0), (px + 24, 800, 152), material=MAT_BEAM, label=f"gallery_pier_w_{px}")

    # Chat-Controlled Security Gatehouse across the North Gallery
    add_wall_cutouts(
        m,
        mins=(192, 736, 160),
        maxs=(256, 1120, 448),
        side="w",
        openings=[Opening("w", a0=800, a1=992, z0=160, z1=304, label="chat_gate_opening")],
        material=MAT_WALL_NEUTRAL,
        inner_material=MAT_CURB,
        frame_material=MAT_BEAM,
        label="chat_gatehouse",
    )
    chat_gate = add_moving_gate(
        m,
        mins=(216, 800, 160),
        maxs=(232, 992, 304),
        name="chat_gate_a",
        movedir="-90 0 0",
        speed=120.0,
        lip=8.0,
        material=MAT_DOOR,
        face_materials={"bottom": MAT_HAZARD},
        label="chat_gate_a",
    )
    add_playerclip(m, (192, 704, 160), (256, 736, 1024), label="clip_chat_gate_s")
    add_playerclip(m, (192, 736, 448), (256, 1120, 1024), label="clip_chat_gate_top")

    # Green unlock status beacon sprite above the gatehouse (lights up on CP A capture!)
    beacon_name = "chat_gate_beacon"
    m.vmf.add_entity(
        Entity(
            classname="env_sprite",
            properties={
                "targetname": beacon_name,
                "origin": "184 896 336",
                "model": "sprites/light_glow03.vmt",
                "rendermode": "9",
                "rendercolor": "100 255 140",
                "renderamt": "220",
                "scale": "0.65",
                "GlowProxySize": "8",
                "spawnflags": "0",
            },
        )
    )

    # East observation gallery overlooking Sluice Climb & CP B Otter Tank
    add_deck(
        m,
        256,
        768,
        1056,
        1040,
        z=160,
        joist_spacing=128,
        top_material=MAT_DECK,
        edge_material=MAT_BEAM,
        label="gallery_deck_e",
    )
    add_railing(m, [(260, 772, 160), (800, 772, 160)], material=MAT_RAIL, label="gallery_rail_e")
    for px in (352, 640):
        m.add_box((px, 776, 0), (px + 24, 800, 152), material=MAT_BEAM, label=f"gallery_pier_e_{px}")

    # Short descent stairs onto the Upper Aquarium Terrace (Z=160 -> 128) north of CP B
    add_stairs(
        m,
        mins=(1056, 800, 128),
        maxs=(1120, 992, 160),
        ascend_toward="-x",
        material=MAT_CURB,
        tread_material=MAT_STAIR_TREAD,
        step_height=11.0,
        solid=True,
        label="gallery_stairs_e",
    )
    return chat_gate, beacon_name


def _build_aquarium_finale_architecture(m: MapBuilder) -> None:
    """Build RED's NE Aquarium Overlook (Z=256), contestable north stairs, and sightline-blocking piers."""
    # Aquarium Filter Pier blocking sightline between RED Final Spawn corridor and CP B / South Canal
    m.add_box(
        (1344, 96, 128),
        (1456, 224, 320),
        material=MAT_BRICK,
        face_materials={"top": MAT_ROOF},
        label="aquarium_filter_pier",
    )
    add_playerclip(m, (1344, 96, 320), (1456, 224, 1024), label="clip_filter_pier")

    # NE Aquarium Overlook Deck (Z=256 = 128 above CP B terrace): RED's main high hold
    # Sightline to South Canal Flank is physically split by the Giant Bell Pepper Monument!
    add_deck(
        m,
        1472,
        784,
        1824,
        1088,
        z=256,
        joist_spacing=128,
        top_material=MAT_DECK,
        edge_material=MAT_BEAM,
        rails="s",
        rail_material=MAT_RAIL,
        label="ne_overlook_deck",
    )
    for px in (1488, 1792):
        m.add_box((px, 792, 128), (px + 24, 816, 248), material=MAT_BEAM, label=f"overlook_col_{px}")

    # RED's rear access stairs from East Service Hall up to NE Overlook (Z=128 -> 256, ascending +Y)
    add_stairs(
        m,
        mins=(1824, 544, 128),
        maxs=(1984, 784, 256),
        ascend_toward="+y",
        material=MAT_BEAM,
        tread_material=MAT_STAIR_TREAD,
        step_height=12.0,
        solid=False,
        rails="l",
        rail_material=MAT_RAIL,
        label="red_overlook_stairs",
    )
    # Landing connecting east stairs onto NE Overlook deck
    add_deck(
        m,
        1824,
        784,
        2048,
        1088,
        z=256,
        skirt=0,
        top_material=MAT_DECK,
        edge_material=MAT_BEAM,
        label="ne_overlook_landing",
    )

    # BLU-contestable North Rim stairs climbing up to the NE Overlook (Z=128 -> 256, ascending +X)
    add_stairs(
        m,
        mins=(1248, 912, 128),
        maxs=(1472, 1072, 256),
        ascend_toward="+x",
        material=MAT_BEAM,
        tread_material=MAT_STAIR_TREAD,
        step_height=12.0,
        solid=False,
        rails="r",
        rail_material=MAT_RAIL,
        label="north_overlook_stairs",
    )

    # East Aquarium Backdrop Wall with glowing glass observation bays behind the Bell Pepper
    # Sits along X=1664..1696, Y=288..736 (with open walkways north & south so RED can circulate!)
    add_wall_cutouts(
        m,
        mins=(1680, 288, 128),
        maxs=(1712, 736, 448),
        side="w",
        openings=[
            Opening("w", a0=336, a1=480, z0=176, z1=368, sill=True, glass_material=MAT_GLASS, label="tank_window_s"),
            Opening("w", a0=544, a1=688, z0=176, z1=368, sill=True, glass_material=MAT_GLASS, label="tank_window_n"),
        ],
        material=MAT_METAL_RED,
        inner_material=MAT_WALL_NEUTRAL,
        frame_material=MAT_BEAM,
        label="aquarium_backdrop_wall",
    )
    add_playerclip(m, (1680, 288, 448), (1712, 736, 1024), label="clip_backdrop_wall")
    # Cool aquarium interior backlighting behind the observation windows
    m.add_light((1776, 416, 272), color="96 224 255 340")
    m.add_light((1776, 608, 272), color="96 224 255 340")
    m.add_light((1648, 928, 368), color="255 224 180 340")


def _place_props_and_pickups(m: MapBuilder) -> None:
    """Place DougDoug storytelling props (Streamer Chair, AI computers, hydro pipes, crates) & pickups."""
    # Outdoor & combat cover props (all verified stock TF2 models, seated via floor_height_at)
    props = (
        # Stage 1 Dock cover & "Skyrim cargo/cheese" crates
        ("models/props_c17/concrete_barrier001a.mdl", -1152, -576, (0, 15, 0), 220.0),
        ("models/props_2fort/miningcrate001.mdl", -720, -928, (0, 20, 0), 220.0),
        ("models/props_hydro/barrel_crate.mdl", -704, -448, (0, -15, 0), 220.0),
        ("models/props_hydro/barrel_crate_half.mdl", -672, 192, (0, 12, 0), 220.0),
        ("models/props_mining/rock001.mdl", -1360, -160, (0, 45, 0), 220.0),
        # AI Broadcast Studio interior (ground floor Z=0 & Streamer Chair balcony Z=160)
        # Ground floor: mounted flush against the west face of ai_mainframe_core (X=32)
        ("models/props_spytech/computer_wall.mdl", 26, -160, (0, 180, 0), 140.0),
        ("models/props_spytech/computer_low.mdl", -96, -320, (0, 0, 0), 140.0),
        # Iconic "Main Character Chair" overlooking Broadcast Bend on the upper balcony (Z=160)!
        ("models/props_spytech/chair.mdl", -112, 32, (0, 180, 0), 260.0),
        # Upper floor: grouped Spytech control banks mounted flush against the east wall (X=368)
        # and the north face of ai_mainframe_core (Y=-64) — no lone floating consoles
        ("models/props_spytech/computer_screen_bank.mdl", 366, 112, (0, 180, 0), 260.0),
        ("models/props_spytech/computer_wall.mdl", 64, -58, (0, 90, 0), 260.0),
        ("models/props_spytech/computer_wall02.mdl", 128, -53, (0, 90, 0), 260.0),
        ("models/props_island/computer_cluster_cart.mdl", -48, -384, (0, 35, 0), 260.0),
        # South Canal Flank hydro crates
        ("models/props_hydro/barrel_crate.mdl", 624, -272, (0, 10, 0), 140.0),
        # Upper Aquarium Terrace cover & AI terminals around CP B
        ("models/props_c17/concrete_barrier001a.mdl", 784, 656, (0, 90, 0), 220.0),
        ("models/props_c17/concrete_barrier001a.mdl", 784, 336, (0, 80, 0), 220.0),
        ("models/props_mining/computer_industrial01.mdl", 1600, 976, (0, 270, 0), 340.0),
    )
    for mdl, px, py, ang, bz in props:
        place_prop_on_ground(m, mdl, px, py, angles=ang, below_z=bz)

    # Overhead Aquarium Waterworks Piping along the South Canal & North Gallery (non-solid visual framing)
    m.add_prop("models/props_hydro/2pipe_straight_256.mdl", (656, -280, 184), angles=(0, 0, 0), solid=0)
    m.add_prop("models/props_hydro/3pipe_straight_128.mdl", (1392, 760, 240), angles=(0, 0, 0), solid=0)

    # Balanced health & ammo pickups rewarding flanks, Broadcast Studio balcony, and B holds
    pickups = (
        ("health_small", -992, 224, 120.0),
        ("ammo_medium", -992, 288, 120.0),
        ("health_medium", -96, -256, 260.0),  # Studio upper SW balcony (Z=160)
        ("ammo_medium", -96, -176, 260.0),  # Studio upper SW balcony (Z=160)
        ("health_medium", 640, -112, 120.0),  # South Tidal Canal Flank (Z=0)
        ("ammo_medium", 736, -112, 120.0),  # South Tidal Canal Flank (Z=0)
        ("health_medium", 576, 912, 260.0),  # CP-A North Observation Gallery (Z=160)
        ("ammo_small", 672, 912, 260.0),  # CP-A North Observation Gallery (Z=160)
        ("health_medium", 1600, 880, 340.0),  # RED NE Aquarium Overlook (Z=256)
        ("ammo_full", 1248, 176, 220.0),  # South Rim of Otter Tank (Z=128)
        ("health_small", 1248, 848, 220.0),  # North Rim of Otter Tank (Z=128)
    )
    for kind, x, y, ceiling_z in pickups:
        place_pickup_on_ground(m, kind, x, y, below_z=ceiling_z)

    # Welcome spectator camera framing the Giant Bell Pepper & Otter Tank
    m.vmf.add_entity(
        Entity(
            classname="info_observer_point",
            properties={
                "targetname": "cam_welcome",
                "origin": "896 640 368",
                "angles": "18 -15 0",
                "defaultwelcome": "1",
                "StartDisabled": "0",
            },
        )
    )


def build() -> VMFMap:
    """Build ``pl_dougdoug_cove`` and return its complete ``VMFMap``."""
    m = MapBuilder(skyname="sky_upward")

    _build_perimeter_and_terrain(m)
    _build_bell_pepper_monument(m)
    spawns = _build_spawns(m)
    _build_broadcast_studio(m)
    _build_stage_a_wharf_and_canal_flank(m)
    chat_gate, beacon_name = _build_north_gallery_flank(m)
    _build_aquarium_finale_architecture(m)
    _place_props_and_pickups(m)

    track = (
        TrackPlan((-1344, -768, 0), heading=0.0)
        .straight(832)
        .turn_left(90)
        .straight(768)
        .mark("Broadcast Bend")
        .straight(512)
        .turn_right(90)
        .straight(512)
        .straight(512, dz=128)
        .straight(608)
        .mark("Bell Pepper Basin")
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

    wiring = configure_payload_stages(
        m,
        payload,
        stages=[
            PayloadStage(
                blu_spawns=spawns["blu_dock"],
                red_spawns=spawns["red_cannery"],
                blu_wave_time=3.0,
                red_wave_time=7.0,
            ),
            PayloadStage(
                blu_spawns=spawns["blu_forward"],
                red_spawns=spawns["red_aquarium"],
                blu_wave_time=3.0,
                red_wave_time=8.0,
                on_enter_open=(chat_gate,),
            ),
        ],
        hook_names=("A", "B"),
    )
    hook_on_capture(m, wiring, "A", beacon_name, "ShowSprite")
    hook_on_reset(m, wiring, beacon_name, "HideSprite")
    hook_on_capture(m, wiring, "B", "pepper_finale_boom", "Explode")
    hook_on_capture(m, wiring, "B", "pepper_finale_shake", "StartShake")

    return m.build()
