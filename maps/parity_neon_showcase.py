"""Render-parity showcase map: a Valve-calibrated frontier industrial outpost yard.

Built with grounded `pl_upward`-style afternoon lighting (`light_environment` 640 / 270 and
`env_tonemap_controller` auto-exposure 0.65..1.05, bloom 0.30) and mid-tone TF2 albedos to
exercise offline/web/live render parity across six cohesive yard zones:

- NE  Embankment & Rail Siding: power-3 dirt-to-grass embankment & vertical cliff displacements,
  multi-segment hanging ropes (widths 2.5 / 6.0, varied slack), `env_lightglow` pole lamp,
  3D rail siding with a visible `func_tracktrain` flatbed, `func_door`, `func_door_rotating`,
  and `func_brush`.
- SE  Canal Basin & Catwalk: stepped shallow/mid/deep `WATER/WATER_2FORT` pool, submerged props
  & underwater lights, a `GLASS/COMBINEGLASS001A` pane piercing the waterline (half dry, half
  submerged), rim glass screens, alpha-test grate catwalk, open steel stairs, and chain-link fence.
- S-Center Material Pavilion: alpha-test grate brush & props casting patterned shadows onto a
  4-luxel receiver, `Refract` distorted glass overlapping tinted translucent glass, additive glass,
  and a `$nocull` truss textured only on its far face.
- NW  Prop Showcase Courtyard: two-tier masonry/timber terrace with sunlit static vs dynamic
  console pairs (skin 0 RED & skin 1 BLU), `modelscale` 0.7 / 1.0 / 1.5 barrels, pitch/yaw/roll
  tilted crate, bomb cart, 0/90/180/270 rotated lockers, and all 6 health & ammo pickups.
- W   Dev Calibration & Overlay Wall: sunlit Valve dev measure grids, `REFLECTIVITY_10..90` grey
  swatches, stacked `info_overlay` decals authored out of `RenderOrder`, and recessed neon strips.
- SW  Interior Spytech Control Bunker: enclosed bunker with an open east doorway and glazed north
  window looking out into the sunlit yard, warm/cool light pools, tight & wide `light_spot` cones,
  `env_sprite`, `point_spotlight`, indoor overlays, and an indoor static vs dynamic console pair.
- Y=+6400  3D Skybox (`scale=16`, own fog) with displacement ridges, landmark mesas, sky props, and
  sky overlays.
- X=-5200  Detached sealed lit room for PVS culling verification.

Importing this module has no side effects.
"""

from __future__ import annotations

import math

from tf2_forge.maps.builder import MapBuilder
from tf2_forge.maps.kit import (
    abox,
    add_beam,
    add_detail,
    add_prism,
    add_stairs,
    carve_boxes,
    emit_boxes,
    make_prism,
)
from tf2_forge.maps.vmf import Brush, Entity, VMFMap

Vec3 = tuple[float, float, float]

# Source convention: pitch is positive looking down; fov is TF2's 4:3 horizontal fov.
# Every camera has Z <= 350 and >= 18 HU clearance from all brushes, terrain, and prop bounds.
SHOWCASE_CAMERAS: list[dict[str, object]] = [
    {
        "name": "ov_yard_sw_high",
        "label": "Elevated SW overview across the outpost yard, water basin, rail siding, terrain and 3D skybox",
        "pos": (-340.0, -890.0, 336.0),
        "pitch": 19.0,
        "yaw": 54.0,
        "fov": 75.0,
        "checks": [
            "Valve-calibrated sunlight & tonemap (0.65..1.05, bloom 0.30) across mid-tone albedos",
            "world fog separation against 3D skybox horizon ridges and chimney/silo",
            "water basin, material pavilion, rail siding, dispatch shed and NE embankment in one frame",
        ],
    },
    {
        "name": "ov_yard_ne_high",
        "label": "Elevated reverse NE overview across water basin, bunker, dev wall and prop courtyard",
        "pos": (940.0, 420.0, 320.0),
        "pitch": 22.0,
        "yaw": -138.0,
        "fov": 75.0,
        "checks": [
            "reverse-side shadows from walls, catwalk, pavilion and bunker awning",
            "canal basin, west dev wall, prop courtyard and SW bunker exterior silhouette",
            "consistent exposure and fog depth looking southwest",
        ],
    },
    {
        "name": "tr_embankment_sky",
        "label": "Sunlit yard view of sculpted terrain, vertical cliff, ropes, glow and 3D skybox",
        "pos": (40.0, 40.0, 128.0),
        "pitch": -6.0,
        "yaw": 46.0,
        "fov": 75.0,
        "checks": [
            "power-3 dirt-to-grass displacement height and alpha blend",
            "vertical cliff face normals, rock-to-grass brow and brick buttress",
            "multi-segment hanging ropes and env_lightglow pole lamp",
            "3D skybox mesa with sky overlay, chimney and mountain ridge above the wall",
        ],
    },
    {
        "name": "tr_cliff_seams",
        "label": "Close view of sewn power-3 displacement tile seams, boulder and rock cliff",
        "pos": (300.0, 320.0, 176.0),
        "pitch": 12.0,
        "yaw": 48.0,
        "fov": 75.0,
        "checks": [
            "continuous sewn tile seams across the 3x2 embankment and 3x2 vertical cliff",
            "WorldVertexTransition alpha blend and $blendmodulatetexture edge detail",
            "static rock prop sunk into displacement without z-fighting",
        ],
    },
    {
        "name": "tr_ropes_glow",
        "label": "Hanging rope chain (width 2.5 -> 6.0, varied slack) and pole env_lightglow",
        "pos": (220.0, 40.0, 210.0),
        "pitch": -2.0,
        "yaw": 26.0,
        "fov": 75.0,
        "checks": [
            "move_rope -> keyframe_rope -> keyframe_rope thickness transition and catenary sag",
            "env_lightglow halo at mid-range on the central timber pole lamp",
            "rope lighting and silhouette against sky_upward",
        ],
    },
    {
        "name": "tr_rail_movers",
        "label": "Rail siding with func_tracktrain flatbed, func_door, func_door_rotating and func_brush",
        "pos": (420.0, -180.0, 108.0),
        "pitch": 8.0,
        "yaw": 68.0,
        "fov": 75.0,
        "checks": [
            "func_tracktrain flatbed with octagonal wheels aligned on 3D steel rails",
            "func_brush timber bumper beside the track",
            "func_door sliding steel bay door and func_door_rotating steel hatch on dispatch shed",
        ],
    },
    {
        "name": "wt_basin_steep",
        "label": "Steep view down into the three-step water basin and submerged props",
        "pos": (560.0, -250.0, 196.0),
        "pitch": 36.0,
        "yaw": -90.0,
        "fov": 75.0,
        "checks": [
            "low-Fresnel water refraction and depth fog across 40 / 88 / 152 HU steps",
            "submerged barrel, crate, concrete block, rock and waterline-piercing barrel",
            "underwater cyan & aqua lights illuminating the basin floor",
            "tinted glass pane standing half-dry, half-submerged in the pool",
        ],
    },
    {
        "name": "wt_basin_grazing",
        "label": "Grazing Fresnel view across water through west rim glass and unglazed gap",
        "pos": (110.0, -580.0, 64.0),
        "pitch": 5.0,
        "yaw": 0.0,
        "fov": 75.0,
        "checks": [
            "glazed left half vs unglazed right half of the same water surface",
            "high-Fresnel reflection over WATER/WATER_2FORT and default envmap on glass",
            "depth sort: rim glass -> water -> waterline-piercing pane -> far green glass",
        ],
    },
    {
        "name": "wt_under_across",
        "label": "Underwater in deep basin looking SW across submerged props, glass pane and underwater lights",
        "pos": (856.0, -396.0, -110.0),
        "pitch": -6.0,
        "yaw": -146.0,
        "fov": 75.0,
        "checks": [
            "underwater fog tint, cyan & aqua light pools on submerged floor and props",
            "water surface underside ($bottommaterial) visible from below without culling",
            "concrete block, rock, crate, submerged pane and barrel seen beneath the waterline",
        ],
    },
    {
        "name": "wt_under_through_pane",
        "label": "Underwater looking west directly through the submerged half of the glass pane",
        "pos": (690.0, -570.0, -68.0),
        "pitch": -4.0,
        "yaw": 188.0,
        "fov": 75.0,
        "checks": [
            "submerged portion of COMBINEGLASS001A drawn inside water volume",
            "underwater fog continues beyond the submerged pane to the mid-shelf barrel",
            "waterline-piercing barrel and surface underside visible past the glass",
        ],
    },
    {
        "name": "wt_above_glass_to_water",
        "label": "Above-water looking down through rim glass into water and waterline-piercing pane",
        "pos": (160.0, -470.0, 124.0),
        "pitch": 26.0,
        "yaw": -14.0,
        "fov": 75.0,
        "checks": [
            "three-layer transparency order: rim glass -> water surface -> submerged pane",
            "refraction of submerged crate and underwater aqua light through both glass and water",
            "clean wire glass texture transform over refracted basin",
        ],
    },
    {
        "name": "wt_pane_waterline_close",
        "label": "Close-up where the tinted glass pane pierces the Z=-16 waterline",
        "pos": (460.0, -410.0, 32.0),
        "pitch": 18.0,
        "yaw": -54.0,
        "fov": 75.0,
        "checks": [
            "sharp split at Z=-16 between dry upper glass and submerged refracted glass",
            "pane tint and reflection above water vs water fog below water",
        ],
    },
    {
        "name": "wt_grate_catwalk",
        "label": "Alpha-test metal grate catwalk, open stairs and chain-link fence silhouette",
        "pos": (140.0, -700.0, 114.0),
        "pitch": -4.0,
        "yaw": -28.0,
        "fov": 75.0,
        "checks": [
            "METALGRATE011A alpha-test holes seen from beneath and edge-on",
            "open steel stair stringers and structural beam supports",
            "security_fence_section01 chain-link alpha-test silhouette against sky_upward",
        ],
    },
    {
        "name": "pr_yard_overview",
        "label": "Wide view of the sunlit NW prop showcase courtyard",
        "pos": (-560.0, 180.0, 168.0),
        "pitch": 15.0,
        "yaw": 90.0,
        "fov": 75.0,
        "checks": [
            "two-tier masonry/timber terrace under warm golden sunlight and crisp shadows",
            "all 6 pickups, static/dynamic console pairs, scaled barrels, tilted crate, bomb cart and lockers",
        ],
    },
    {
        "name": "pr_static_vs_dynamic_sun",
        "label": "Sunlit static vs dynamic console pairs in RED (skin 0) and BLU (skin 1)",
        "pos": (-560.0, 310.0, 88.0),
        "pitch": 12.0,
        "yaw": 90.0,
        "fov": 75.0,
        "checks": [
            "prop_static (VRAD baked vertex light) vs prop_dynamic (ambient cube + sun) side-by-side",
            "skin 0 (RED) and skin 1 (BLU) material & $selfillummask parity in direct sun",
        ],
    },
    {
        "name": "pr_scales_tilted_crate",
        "label": "Scaled barrels (0.7 / 1.0 / 1.5), tilted mining crate and bomb cart",
        "pos": (-580.0, 360.0, 128.0),
        "pitch": 13.0,
        "yaw": 90.0,
        "fov": 75.0,
        "checks": [
            "modelscale 0.7 / 1.0 / 1.5 barrels seated flush on the lower terrace",
            "pitch/yaw/roll (20, 38, 24) Euler rotation order on miningcrate001",
            "bomb_cart phong shading and silhouette",
        ],
    },
    {
        "name": "pr_rotated_lockers",
        "label": "Four resupply lockers rotated at 0 / 90 / 180 / 270 yaw",
        "pos": (-544.0, 420.0, 180.0),
        "pitch": 11.0,
        "yaw": 90.0,
        "fov": 75.0,
        "checks": [
            "resupply_locker front, left, back and right faces at cardinal yaws 0/90/180/270",
            "DefaultAnim idle pose and consistent dynamic lighting across orientations",
        ],
    },
    {
        "name": "pr_pickups_row",
        "label": "All six TF2 health kits and ammo packs in sunlit foreground row",
        "pos": (-560.0, 120.0, 76.0),
        "pitch": 14.0,
        "yaw": 90.0,
        "fov": 75.0,
        "checks": [
            "item_healthkit_small/medium/full and item_ammopack_small/medium/full models & lighting",
            "grounded floor shadow and value separation on CONCRETEFLOOR003",
        ],
    },
    {
        "name": "dv_wall_front",
        "label": "Sunlit West Dev Calibration Wall: measure grids, crate and REFLECTIVITY_10..90",
        "pos": (-810.0, -128.0, 96.0),
        "pitch": 2.0,
        "yaw": 180.0,
        "fov": 75.0,
        "checks": [
            "REFLECTIVITY_10 / 30 / 50 / 70 / 90 step smoothly without blowing out under 640 sun & 1.05 max exposure",
            "DEV_MEASUREGENERIC01, 01B, DEV_MEASUREWALL01A and 32 HU DEV_MEASURECRATE01 UVs and scale",
            "sunlight contrast and crisp shadow cast by calibration crate",
        ],
    },
    {
        "name": "dv_overlays_neon",
        "label": "Stacked RenderOrder overlays (0/1/2 reversed) and recessed neon strips",
        "pos": (-840.0, 56.0, 118.0),
        "pitch": 0.0,
        "yaw": 180.0,
        "fov": 75.0,
        "checks": [
            "RenderOrder 0 < 1 < 2: DIRT01 over SIGN001 over HAZARD_YELLOW001 despite reverse entity order",
            "NEON_BLUE_STRIPE, NEON_ORANGE_SOLID, FLUORESCENTCOOL001A and WHITE001 with restrained 0.30 bloom",
            "subtle coloured bounce light on recessed rust frame",
        ],
    },
    {
        "name": "mt_grate_shadows",
        "label": "Material Pavilion Bay A: alpha-test grate brush and door-grate props with shadows",
        "pos": (-215.0, -455.0, 108.0),
        "pitch": 4.0,
        "yaw": 90.0,
        "fov": 75.0,
        "checks": [
            "METALGRATE011A brush vs alpha-tested door_grate002 props casting patterned shadows",
            "4-luxel shadow receiver clarity on wall and floor patch",
        ],
    },
    {
        "name": "mt_refract_tinted_glass",
        "label": "Material Pavilion Bay B: Refract distorted glass overlapping tinted translucent glass",
        "pos": (-56.0, -455.0, 104.0),
        "pitch": 2.0,
        "yaw": 90.0,
        "fov": 75.0,
        "checks": [
            "GLASSWINDOW_DISTORTED001 Refract distortion over high-contrast HAZARD_RED001",
            "overlap region between Refract pane and COMBINEGLASS001A tinted pane",
        ],
    },
    {
        "name": "mt_additive_nocull_truss",
        "label": "Material Pavilion Bay C: additive glass and $nocull truss seen from nodraw side",
        "pos": (95.0, -455.0, 104.0),
        "pitch": 2.0,
        "yaw": 90.0,
        "fov": 75.0,
        "checks": [
            "GLASSWINDOW002C $additive glass brightening over dark rusted metal backdrop",
            "METALTRUSS019A $nocull rendered cleanly from its nodraw south face",
        ],
    },
    {
        "name": "bk_interior_wide",
        "label": "Control bunker interior: warm/cool lights, light_spot cones, wall consoles and overlays",
        "pos": (-510.0, -420.0, 112.0),
        "pitch": 8.0,
        "yaw": -132.0,
        "fov": 75.0,
        "checks": [
            "rich warm vs cool interior light pools and tight red / wide blue light_spot cones",
            "computer_wall02/03/04 skins 0 & 1 and computer_screen_bank $selfillummask glow",
            "indoor info_overlay stack lit solely by local interior lights",
        ],
    },
    {
        "name": "bk_out_doorway",
        "label": "Inside control bunker looking east through open doorway into sunlit yard",
        "pos": (-630.0, -576.0, 94.0),
        "pitch": 2.0,
        "yaw": 0.0,
        "fov": 75.0,
        "checks": [
            "HDR auto-exposure balancing dark spytech interior against bright sunlit doorway",
            "sunlight shaft entering doorway floor beside shaded red alert spot",
            "material pavilion and water basin visible outside in balanced daylight",
        ],
    },
    {
        "name": "bk_out_window",
        "label": "Inside control bunker looking north through glazed window into sunlit prop yard",
        "pos": (-704.0, -480.0, 108.0),
        "pitch": 2.0,
        "yaw": 90.0,
        "fov": 75.0,
        "checks": [
            "GLASSWINDOW001A wire glass silhouetted against sunlit NW prop courtyard",
            "pickups, consoles and lockers readable through interior glazing",
        ],
    },
    {
        "name": "bk_props_spot_sprite",
        "label": "Bunker indoor static vs dynamic console pair, point_spotlight beam and env_sprite",
        "pos": (-580.0, -560.0, 104.0),
        "pitch": 8.0,
        "yaw": 168.0,
        "fov": 75.0,
        "checks": [
            "indoor prop_static vs prop_dynamic console pair under shared warm ceiling light",
            "cyan env_sprite additive halo against dark rusted steel backdrop",
            "warm point_spotlight beam and halo across the console area",
        ],
    },
    {
        "name": "sk_sky3d_horizon",
        "label": "Yard-edge look up at 3D skybox mesa, sky overlay, silo, chimney and sky fog",
        "pos": (120.0, -200.0, 264.0),
        "pitch": -8.0,
        "yaw": 34.0,
        "fov": 75.0,
        "checks": [
            "scale-16 3D skybox mesa with upright HAZARD_YELLOW001 sky overlay",
            "silo_skybox001 and chimney_skybox001 props under sky_camera fog",
            "displacement mountain ridge blending cleanly into sky_upward",
        ],
    },
    {
        "name": "rm_remote_room",
        "label": "Detached sealed lit room at X=-5200 (PVS culling & far-origin check)",
        "pos": (-5200.0, -84.0, 88.0),
        "pitch": 8.0,
        "yaw": 90.0,
        "fov": 75.0,
        "checks": [
            "sealed far room lit cleanly at X=-5200 with barrel prop and wall overlay",
            "isolated from main yard PVS and playable bounds",
        ],
    },
]

# --- Grounded mid-tone TF2 palette (every path verified against installed TF2 VPKs) ---
GROUND = "CONCRETE/CONCRETEFLOOR003"
GRID = "CONCRETE/CONCRETEFLOOR001A"
TERRACE = "CONCRETE/CONCRETEFLOOR002"
WALL_CONCRETE = "CONCRETE/CONCRETEWALL011"
SPY_FLOOR = "CONCRETE/CONCRETEFLOOR008"
SPY_WARM = "CONCRETE/COMPUTERWALL003D"
SPY_COOL = "CONCRETE/COMPUTERWALL005D"
BRICK_RED = "BRICK/BRICKWALL001"
BRICK_DARK = "BRICK/BRICKWALL009A"
BRICK_BASIN = "BRICK/BRICKWALL002"
WOOD_WALL = "WOOD/WOOD_WALL005A"
WOOD_BRIDGE = "WOOD/WOOD_BRIDGE001"
WOOD_BEAM = "WOOD/WOOD_BEAM01"
BEAM = "METAL/IBEAM001"
RUST = "METAL/METALWALL014A"
METAL_PANEL = "METAL/METALWALL013A"
METAL_CEIL = "METAL/METALWALL005B"
METAL_ROOF = "METAL/METALROOF006A"
METAL_DOOR = "METAL/METALDOOR001"
GRATE = "METAL/METALGRATE011A"
TRUSS = "METAL/METALTRUSS019A"
NODRAW = "TOOLS/TOOLSNODRAW"
TERRAIN = "NATURE/BLENDGROUNDTOGRASS007"
CLIFF = "NATURE/BLENDROCKGROUNDWALLFOREST"
WATER = "WATER/WATER_2FORT"

CONSOLE = "models/props_spytech/control_room_console01.mdl"
WALL_PC02 = "models/props_spytech/computer_wall02.mdl"
WALL_PC03 = "models/props_spytech/computer_wall03.mdl"
WALL_PC04 = "models/props_spytech/computer_wall04.mdl"
BARREL = "models/props_farm/wooden_barrel.mdl"
CRATE = "models/props_2fort/miningcrate001.mdl"

WATER_Z = -16.0
SKY_ORIGIN: Vec3 = (0.0, 6400.0, 0.0)
SKY_SCALE = 16


def _v(p: Vec3) -> str:
    return " ".join(f"{c:g}" for c in p)


def _ent(m: MapBuilder, classname: str, brushes: list[Brush] | None = None, **props: object) -> Entity:
    return m.vmf.add_entity(
        Entity(classname=classname, properties={k: str(v) for k, v in props.items()}, brushes=brushes or [])
    )


def _dynamic(
    m: MapBuilder,
    model: str,
    origin: Vec3,
    angles: Vec3 = (0.0, 0.0, 0.0),
    *,
    skin: int = 0,
    scale: float = 1.0,
) -> Entity:
    ent = m.add_prop(model, origin, angles=angles, skin=skin)
    ent.classname = "prop_dynamic"
    if scale != 1.0:
        ent.properties["modelscale"] = f"{scale:g}"
    return ent


def _spot(
    m: MapBuilder,
    origin: Vec3,
    color: str,
    *,
    pitch: float,
    yaw: float,
    inner: int,
    outer: int,
) -> None:
    _ent(
        m,
        "light_spot",
        origin=_v(origin),
        angles=f"{pitch:g} {yaw:g} 0",
        pitch=f"{pitch:g}",
        _light=color,
        _lightHDR="-1 -1 -1 1",
        _lightscaleHDR=1,
        _inner_cone=inner,
        _cone=outer,
        _exponent=1,
        _constant_attn=0,
        _linear_attn=0,
        _quadratic_attn=1,
    )


def _pane(m: MapBuilder, mins: Vec3, maxs: Vec3, material: str, label: str) -> None:
    add_detail(m, [Brush.box(mins, maxs, material=material, label=label)])


def _smooth(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


# ----------------------------------------------------------------------------------------------
def _environment(m: MapBuilder) -> None:
    """Valve-calibrated afternoon lighting matching shipped `pl_upward` / `pl_badwater` ranges."""
    # Sun from SE shining toward NW (yaw=140, pitch=-36): directly illuminates +X dev wall,
    # -Y cliff/prop yard/material pavilion, and streams into the bunker's east doorway.
    sun = m.add_sun(
        origin=(0.0, 0.0, 384.0),
        pitch=-36.0,
        yaw=140.0,
        light="255 232 192 640",
        ambient="152 178 214 270",
    )
    sun.properties["SunSpreadAngle"] = "1.5"
    m.add_fog(
        origin=(0.0, 0.0, 300.0),
        color=(188, 178, 164),
        start=900.0,
        end=5200.0,
        density=0.45,
    )
    m.add_tonemap_controller(
        origin=(0.0, 0.0, 288.0),
        auto_exposure_min=0.65,
        auto_exposure_max=1.05,
        bloom_scale=0.30,
    )


def _shell_and_ground(m: MapBuilder) -> None:
    """Sealed skybox shell, carved yard floor, and low perimeter compound walls."""
    m.add_skybox_shell((-1152.0, -1024.0, -192.0), (1152.0, 1024.0, 640.0), thickness=32.0)

    ground = carve_boxes(
        [abox((-1152.0, -1024.0, -192.0), (1152.0, 1024.0, 0.0), GROUND, label="yard_ground")],
        [
            (256.0, -832.0, -192.0, 896.0, -352.0, 0.0, BRICK_BASIN),  # SE canal water basin
            (160.0, 288.0, -16.0, 992.0, 864.0, 0.0, NODRAW),  # NE terrain displacement bed
            (-320.0, -352.0, -16.0, -112.0, -240.0, 0.0, NODRAW),  # 4-luxel grate shadow patch
        ],
    )
    emit_boxes(m, ground)

    # Fine 4-luxel shadow receiver floor in front of Material Pavilion Bay A
    m.vmf.add_world_brush(
        Brush.box((-320.0, -352.0, -16.0), (-112.0, -240.0, 0.0), GROUND, lightmapscale=4, label="grate_floor_patch")
    )

    # Low weathered brick compound walls keeping the 3D skybox horizon cleanly visible
    m.add_box((-1152.0, -1024.0, 0.0), (-1088.0, 1024.0, 224.0), BRICK_DARK, label="perimeter_west")
    m.add_box((-1088.0, 960.0, 0.0), (1088.0, 1024.0, 192.0), BRICK_DARK, label="perimeter_north")
    m.add_box((1088.0, -1024.0, 0.0), (1152.0, 1024.0, 168.0), BRICK_DARK, label="perimeter_east")
    m.add_box((-1088.0, -1024.0, 0.0), (1088.0, -960.0, 168.0), BRICK_DARK, label="perimeter_south")
    # Steel coping beams along east & south walls for grounded architectural cap
    add_beam(m, (1092.0, -960.0, 172.0), (1092.0, 960.0, 172.0), 12.0, 8.0, BEAM, label="coping_east")
    add_beam(m, (-1088.0, -964.0, 172.0), (1088.0, -964.0, 172.0), 12.0, 8.0, BEAM, label="coping_south")


def _terrain_and_rail_siding(m: MapBuilder) -> None:
    """NE sunlit yard: power-3 blended terrain & cliff, rope chain, lightglow, tracktrain & movers."""

    def embankment_z(x: float, y: float) -> float:
        ty = _smooth((y - 288.0) / 576.0)
        wave = 14.0 * math.sin((x - 160.0) / 84.0) * math.sin(math.pi * (y - 288.0) / 576.0)
        mound = 52.0 * math.exp(-(((x - 640.0) / 145.0) ** 2) - (((y - 540.0) / 115.0) ** 2))
        lip = _smooth((y - 288.0) / 72.0)
        return max(0.0, (96.0 * ty + wave + mound) * lip)

    def embankment_alpha(x: float, y: float) -> float:
        # Smooth 0..255 diagonal dirt-to-grass transition with subtle organic edge wobble
        t = 0.48 * (x - 160.0) / 832.0 + 0.62 * (y - 288.0) / 576.0
        return 255.0 * _smooth(t + 0.09 * math.sin(x / 52.0 + y / 64.0) - 0.06)

    m.add_displacement_sheet(
        (160.0, 288.0, -16.0),
        (992.0, 864.0, 0.0),
        TERRAIN,
        nx=3,
        ny=2,
        height_fn=embankment_z,
        alpha_fn=embankment_alpha,
        feather_edges=False,
        power=3,
        label="ne_embankment",
    )

    def cliff_out(x: float, z: float) -> float:
        strata = 20.0 * (0.5 + 0.5 * math.sin(z / 29.0 + 0.75 * math.sin(x / 96.0)))
        buttress = 18.0 * abs(math.sin((x - 160.0) / 88.0 + z / 150.0))
        return 14.0 + strata + buttress

    def cliff_alpha(x: float, z: float) -> float:
        return 255.0 * _smooth((z - 160.0 + 36.0 * math.sin(x / 62.0)) / 145.0)

    m.add_displacement_sheet(
        (160.0, 864.0, 0.0),
        (992.0, 928.0, 336.0),
        CLIFF,
        nx=3,
        ny=2,
        height_fn=cliff_out,
        alpha_fn=cliff_alpha,
        feather_edges=True,
        feather_width=0.08,
        power=3,
        face="south",
        label="ne_cliff",
    )

    # Grounded masonry retaining buttress, sloped border wing, kerb and sunken boulder
    m.add_box((96.0, 800.0, 0.0), (160.0, 944.0, 352.0), BRICK_RED, label="cliff_buttress")
    add_prism(
        m,
        [(280.0, 0.0), (864.0, 0.0), (864.0, 124.0), (280.0, 18.0)],
        128.0,
        160.0,
        axis="x",
        material=BRICK_RED,
        side_materials=[None, None, TERRACE, None],
        detail=False,
        label="embankment_border",
    )
    m.add_box((160.0, 264.0, 0.0), (992.0, 288.0, 6.0), TERRACE, label="embankment_kerb")
    m.add_prop("models/props_mining/rock001.mdl", (760.0, 660.0, -32.0), angles=(0.0, 210.0, 0.0))

    # Multi-segment hanging ropes (width 2.5 then width 6.0, varied slack) across 3 timber utility poles
    anchors: tuple[Vec3, Vec3, Vec3] = (
        (184.0, 232.0, 240.0),
        (576.0, 232.0, 256.0),
        (968.0, 232.0, 232.0),
    )
    for idx, (px, py, pz) in enumerate(anchors):
        add_beam(m, (px, py, 0.0), (px, py, pz + 14.0), 10.0, 10.0, WOOD_BEAM, label=f"utility_pole_{idx}")
        add_beam(m, (px - 18.0, py, pz), (px + 18.0, py, pz), 6.0, 6.0, WOOD_BEAM, label=f"pole_crossarm_{idx}")
    rope_common = dict(Subdiv=2, RopeMaterial="cable/cable.vmt", TextureScale=1)
    _ent(
        m,
        "move_rope",
        targetname="outpost_rope_a",
        NextKey="outpost_rope_b",
        origin=_v(anchors[0]),
        Slack=115,
        Width=2.5,
        PositionInterpolator=2,
        MoveSpeed=64,
        **rope_common,
    )
    _ent(
        m,
        "keyframe_rope",
        targetname="outpost_rope_b",
        NextKey="outpost_rope_c",
        origin=_v(anchors[1]),
        Slack=195,
        Width=6,
        **rope_common,
    )
    _ent(
        m,
        "keyframe_rope",
        targetname="outpost_rope_c",
        origin=_v(anchors[2]),
        Slack=195,
        Width=6,
        **rope_common,
    )

    # Pole-mounted industrial floodlight with env_lightglow
    m.add_box((568.0, 214.0, 196.0), (584.0, 228.0, 212.0), RUST, label="pole_lamp_box")
    m.add_light((576.0, 200.0, 202.0), color="255 200 130 150")
    _ent(
        m,
        "env_lightglow",
        origin="576 208 204",
        angles="0 270 0",
        rendercolor="255 196 122",
        VerticalGlowSize=42,
        HorizontalGlowSize=42,
        MinDist=64,
        MaxDist=440,
        OuterMaxDist=1800,
        GlowProxySize=8,
        HDRColorScale=0.7,
        spawnflags=0,
    )

    # 3D rail siding & visible func_tracktrain industrial flatbed parked at its first path_track
    m.add_track_railbed([(-128.0, 144.0, 0.0), (512.0, 144.0, 0.0)], use_3d_rails=True)
    ox, oy, oz = 240.0, 144.0, 24.0
    bed_brushes = [
        Brush.box((ox - 84.0, oy - 38.0, oz), (ox + 84.0, oy + 38.0, oz + 8.0), WOOD_BRIDGE, label="flatbed_deck"),
        Brush.box((ox - 84.0, oy - 38.0, oz + 8.0), (ox - 76.0, oy + 38.0, oz + 40.0), METAL_PANEL, label="flatbed_end_w"),
        Brush.box((ox + 76.0, oy - 38.0, oz + 8.0), (ox + 84.0, oy + 38.0, oz + 40.0), METAL_PANEL, label="flatbed_end_e"),
    ]
    for sx in (-54.0, 54.0):
        for wy0 in (oy - 36.0, oy + 28.0):
            wheel_poly = [
                (ox + sx + 19.0 * math.cos(a), 20.0 + 19.0 * math.sin(a))
                for a in (k * math.pi / 4.0 for k in range(8))
            ]
            bed_brushes.append(make_prism(wheel_poly, wy0, wy0 + 8.0, axis="y", material=RUST, label="flatbed_wheel"))
    _ent(
        m,
        "func_tracktrain",
        bed_brushes,
        targetname="yard_flatbed",
        origin=f"{ox:g} {oy:g} {oz:g}",
        target="yard_rail_a",
        startspeed=0,
        speed=0,
        wheels=80,
        height=0,
        orientationtype=1,
        spawnflags=2,
    )
    _ent(m, "path_track", targetname="yard_rail_a", target="yard_rail_b", origin=f"{ox:g} {oy:g} {oz:g}", angles="0 0 0")
    _ent(m, "path_track", targetname="yard_rail_b", origin=f"{ox + 192.0:g} {oy:g} {oz:g}", angles="0 0 0")

    # func_brush rail loading bumper at end of siding
    _ent(
        m,
        "func_brush",
        [make_prism([(104.0, 0.0), (184.0, 0.0), (170.0, 44.0), (118.0, 44.0)], 416.0, 456.0, axis="x", material=WOOD_BRIDGE)],
        targetname="yard_rail_bumper",
        Solidity=0,
    )

    # Outpost Dispatch Shed with visible func_door & func_door_rotating hatch facing south (-Y)
    m.add_box((640.0, 56.0, 0.0), (880.0, 176.0, 168.0), WOOD_WALL, face_materials={"top": METAL_ROOF}, label="dispatch_shed")
    # Frame for func_door
    m.add_box((664.0, 44.0, 0.0), (672.0, 56.0, 136.0), BEAM, label="shed_door_jamb_w")
    m.add_box((744.0, 44.0, 0.0), (752.0, 56.0, 136.0), BEAM, label="shed_door_jamb_e")
    m.add_box((664.0, 44.0, 128.0), (752.0, 56.0, 136.0), BEAM, label="shed_door_head")
    _ent(
        m,
        "func_door",
        [Brush.box((672.0, 46.0, 0.0), (744.0, 54.0, 128.0), METAL_DOOR, label="shed_sliding_door")],
        targetname="outpost_sliding_door",
        movedir="-90 0 0",
        speed=120,
        wait=4,
        spawnflags=0,
    )
    # Hinged steel access hatch (func_door_rotating) beside the door
    _ent(
        m,
        "func_door_rotating",
        [Brush.box((780.0, 48.0, 16.0), (840.0, 54.0, 84.0), METAL_DOOR, label="shed_rot_hatch")],
        targetname="outpost_rot_hatch",
        origin="780 51 50",
        distance=90,
        speed=100,
        spawnflags=0,
    )


def _canal_basin_and_catwalk(m: MapBuilder) -> None:
    """SE stepped water pool, submerged props/lights, waterline-piercing glass & grate catwalk."""
    # Stepped floor from shallow west (-56) -> mid (-104) -> deep east (-168)
    steps = ((256.0, 448.0, -56.0), (448.0, 672.0, -104.0), (672.0, 896.0, -168.0))
    for i, (x0, x1, top_z) in enumerate(steps):
        m.add_box(
            (x0, -832.0, -192.0),
            (x1, -352.0, top_z),
            BRICK_BASIN,
            face_materials={"top": GRID},
            label=f"canal_step_{i}",
        )

    # Single water brush spanning the basin up to WATER_Z = -16.0
    m.vmf.add_world_brush(
        Brush.box(
            (256.0, -832.0, -168.0),
            (896.0, -352.0, WATER_Z),
            NODRAW,
            face_materials={"top": WATER},
            label="canal_water",
        )
    )

    # Submerged props (barrel, crate, concrete block, rock) + waterline-piercing barrel
    m.add_prop(BARREL, (508.0, -640.0, -73.7), angles=(0.0, 32.0, 0.0))  # submerged mid shelf
    m.add_prop(CRATE, (612.0, -520.0, -104.0), angles=(0.0, 18.0, 0.0))  # submerged mid shelf
    m.add_prop("models/props_farm/concrete_block001.mdl", (768.0, -620.0, -168.0), angles=(0.0, 55.0, 0.0))  # deep
    m.add_prop("models/props_nature/rock_worn001.mdl", (796.0, -464.0, -167.0), angles=(0.0, 135.0, 0.0))  # deep
    m.add_prop(BARREL, (376.0, -592.0, -26.0), angles=(0.0, 10.0, 0.0))  # pierces waterline!

    # Underwater lights illuminating deep & mid shelves
    m.add_light((776.0, -552.0, -88.0), color="75 220 255 380")
    m.add_light((552.0, -576.0, -64.0), color="110 245 190 130")

    # Glass pane piercing the waterline (half dry Z=-16..+68, half submerged Z=-96..-16)
    _ent(
        m,
        "func_brush",
        [Brush.box((560.0, -704.0, -96.0), (564.0, -464.0, 68.0), "GLASS/COMBINEGLASS001A", label="waterline_pane")],
        targetname="canal_waterline_pane",
        origin="562 -584 -14",
        Solidity=0,
    )

    # West rim glass screen covering the north half (leaving Y=-832..-616 unglazed for side-by-side comparison)
    _pane(m, (244.0, -616.0, 4.0), (248.0, -360.0, 148.0), "GLASS/GLASSWINDOW001A", "west_rim_glass")
    for py in (-620.0, -488.0, -356.0):
        add_beam(m, (246.0, py, 0.0), (246.0, py, 148.0), 8.0, 8.0, BEAM, label="west_rim_post")
    add_beam(m, (246.0, -624.0, 152.0), (246.0, -352.0, 152.0), 8.0, 8.0, BEAM, label="west_rim_head")

    # Far east rim green glass over hazard sign
    m.add_box((940.0, -672.0, 24.0), (944.0, -512.0, 152.0), "SIGNS/HAZARD_YELLOW001", label="east_rim_sign")
    _pane(m, (916.0, -688.0, 4.0), (920.0, -496.0, 160.0), "GLASS/GLASSWINDOW001B", "east_rim_glass")
    m.add_light((888.0, -592.0, 116.0), color="255 218 160 100")

    # South rim alpha-test metal grate catwalk, open steel stairs, and chain-link fence prop
    _pane(m, (384.0, -932.0, 124.0), (736.0, -836.0, 128.0), GRATE, "catwalk_grate")
    for gy in (-928.0, -840.0):
        add_beam(m, (384.0, gy, 116.0), (736.0, gy, 116.0), 8.0, 14.0, BEAM, label="catwalk_stringer")
    for gx in (392.0, 560.0, 728.0):
        add_beam(m, (gx, -924.0, 0.0), (gx, -924.0, 110.0), 8.0, 8.0, BEAM, label="catwalk_post")
        add_beam(m, (gx, -844.0, 0.0), (gx, -844.0, 110.0), 8.0, 8.0, BEAM, label="catwalk_post")
        add_beam(m, (gx, -924.0, 36.0), (gx, -844.0, 104.0), 6.0, 6.0, BEAM, label="catwalk_brace")
    m.add_prop("models/props_gameplay/security_fence_section01.mdl", (560.0, -928.0, 128.0))
    add_stairs(
        m,
        (216.0, -920.0, 0.0),
        (384.0, -848.0, 128.0),
        ascend_toward="+x",
        tread_material="METAL/METALSTAIR001A",
        step_height=16.0,
        solid=False,
        rails="r",
        label="catwalk_stairs",
    )


def _material_pavilion(m: MapBuilder) -> None:
    """South-central sunlit pavilion testing alpha-test grates, Refract, tinted, additive glass & $nocull truss."""
    wall_y = -240.0
    m.add_box((-336.0, wall_y, 0.0), (176.0, wall_y + 32.0, 224.0), WALL_CONCRETE, label="pavilion_wall")
    # Sloped corrugated metal coping overhanging slightly on top
    m.add_box((-344.0, wall_y - 12.0, 224.0), (184.0, wall_y + 40.0, 236.0), METAL_ROOF, label="pavilion_cap")

    # Steel pilasters dividing Bays A, B, C
    for px in (-328.0, -120.0, 24.0, 168.0):
        add_beam(m, (px, wall_y - 8.0, 0.0), (px, wall_y - 8.0, 224.0), 12.0, 16.0, BEAM, label="pavilion_pilaster")

    # Bay A (X: -320..-128): Alpha-test grate brush & alpha-test door grate props casting shadows on 4-luxel wall
    m.vmf.add_world_brush(
        Brush.box((-316.0, wall_y - 4.0, 8.0), (-128.0, wall_y, 212.0), TERRACE, lightmapscale=4, label="grate_wall_patch")
    )
    _pane(m, (-312.0, -290.0, 0.0), (-264.0, -286.0, 184.0), GRATE, "bay_a_grate_brush")
    # door_grate002 spans ~122 HU along local Y -> yaw=90 aligns it along world X (-252..-130)
    m.add_prop("models/props_gameplay/door_grate002_bottom.mdl", (-192.0, -288.0, 60.0), angles=(0.0, 90.0, 0.0))
    m.add_prop("models/props_gameplay/door_grate002_top.mdl", (-192.0, -288.0, 141.0), angles=(0.0, 90.0, 0.0))

    # Bay B (X: -112..+16): Refract distorted glass overlapping tinted translucent glass over red hazard sign
    m.add_box((-108.0, wall_y - 4.0, 36.0), (12.0, wall_y, 168.0), "SIGNS/HAZARD_RED001", label="bay_b_hazard_sign")
    _pane(m, (-110.0, -298.0, 8.0), (-42.0, -294.0, 176.0), "GLASS/GLASSWINDOW_DISTORTED001", "bay_b_refract")
    _pane(m, (-66.0, -280.0, 8.0), (14.0, -276.0, 176.0), "GLASS/COMBINEGLASS001A", "bay_b_tinted")

    # Bay C (X: +32..+160): Additive glass & $nocull truss (textured ONLY on north face!)
    m.add_box((34.0, wall_y - 4.0, 12.0), (156.0, wall_y, 196.0), RUST, label="bay_c_rust_backdrop")
    _pane(m, (38.0, -284.0, 8.0), (88.0, -280.0, 176.0), "GLASS/GLASSWINDOW002C", "bay_c_additive")
    add_detail(
        m,
        [
            Brush.box(
                (98.0, -292.0, 0.0),
                (154.0, -290.0, 176.0),
                NODRAW,
                face_materials={"north": TRUSS},
                label="bay_c_nocull_truss",
            )
        ],
    )


def _prop_showcase(m: MapBuilder) -> None:
    """NW courtyard: sunlit static vs dynamic pairs, skins, scales, tilted crate, rotated lockers & pickups."""
    # Two-tier grounded concrete & timber terrace
    m.add_box((-896.0, 544.0, 0.0), (-224.0, 672.0, 32.0), WOOD_WALL, face_materials={"top": TERRACE}, label="prop_tier_low")
    m.add_box((-896.0, 672.0, 0.0), (-224.0, 816.0, 72.0), WOOD_WALL, face_materials={"top": TERRACE}, label="prop_tier_high")
    m.add_box((-896.0, 816.0, 0.0), (-224.0, 848.0, 208.0), BRICK_DARK, label="prop_backdrop_wall")
    for px in (-888.0, -664.0, -440.0, -232.0):
        add_beam(m, (px, 810.0, 72.0), (px, 810.0, 208.0), 12.0, 12.0, BEAM, label="prop_wall_pilaster")

    # Foreground row: all 6 health & ammo pickups (small, medium, full)
    pickups = ("health_small", "health_medium", "health_full", "ammo_small", "ammo_medium", "ammo_full")
    for i, kind in enumerate(pickups):
        m.add_pickup(kind, (-760.0 + 80.0 * i, 336.0, 0.0))  # type: ignore[arg-type]

    # Midground apron: sunlit static vs dynamic console pairs in skin 0 (RED) and skin 1 (BLU)
    for x, skin in ((-760.0, 0), (-470.0, 1)):
        m.add_prop(CONSOLE, (x, 448.0, 0.0), angles=(0.0, 180.0, 0.0), skin=skin)
        _dynamic(m, CONSOLE, (x + 110.0, 448.0, 0.0), (0.0, 180.0, 0.0), skin=skin)

    # Lower terrace (Z=32): scaled barrels (0.7 / 1.0 / 1.5), tilted crate & bomb cart
    for x, scale in ((-820.0, 0.7), (-736.0, 1.0), (-636.0, 1.5)):
        _dynamic(m, BARREL, (x, 608.0, 32.0 + 30.3 * scale), scale=scale)
    m.add_prop(CRATE, (-496.0, 608.0, 62.0), angles=(20.0, 38.0, 24.0))
    m.add_prop("models/props_trainyard/bomb_cart.mdl", (-328.0, 608.0, 59.0), angles=(0.0, -35.0, 0.0))

    # Upper terrace (Z=72): four resupply lockers at cardinal yaws 0 / 90 / 180 / 270
    for x, yaw in ((-784.0, 0.0), (-624.0, 90.0), (-464.0, 180.0), (-304.0, 270.0)):
        locker = _dynamic(m, "models/props_gameplay/resupply_locker.mdl", (x, 744.0, 72.0), (0.0, yaw, 0.0))
        locker.properties.update(targetname=f"showcase_locker_{int(yaw)}", DefaultAnim="idle")


def _dev_and_overlay_wall(m: MapBuilder) -> None:
    """West-central sunlit wall: dev measure grids, reflectivity swatches, stacked overlays & neon strips."""
    wall_x = -1024.0
    receiver = m.add_box((-1088.0, -256.0, 0.0), (wall_x, 128.0, 224.0), WALL_CONCRETE, label="dev_receiver_wall")

    # South half (Y: -224..-32): Valve dev measure grids + 32 HU calibration crate + REFLECTIVITY_10..90
    dev_parts = [
        Brush.box((wall_x, -224.0, 0.0), (wall_x + 4.0, -160.0, 128.0), "DEV/DEV_MEASUREGENERIC01B", label="dev_gen_01b"),
        Brush.box((wall_x, -160.0, 0.0), (wall_x + 4.0, -32.0, 128.0), "DEV/DEV_MEASUREWALL01A", label="dev_wall_01a"),
        Brush.box((wall_x + 4.0, -224.0, 0.0), (-892.0, -32.0, 2.0), "DEV/DEV_MEASUREGENERIC01", label="dev_floor_01"),
        Brush.box((-964.0, -128.0, 2.0), (-932.0, -96.0, 34.0), "DEV/DEV_MEASURECRATE01", texture_scale=0.125, label="dev_crate"),
    ]
    for i, level in enumerate((10, 30, 50, 70, 90)):
        y0 = -224.0 + i * 39.0
        dev_parts.append(
            Brush.box(
                (wall_x, y0, 136.0),
                (wall_x + 4.0, y0 + 36.0, 184.0),
                f"DEV/REFLECTIVITY_{level}",
                texture_scale=1.0,
                label=f"dev_reflectivity_{level}",
            )
        )
    add_detail(m, dev_parts)

    # North half (Y: -16..+128): Stacked RenderOrder overlays (authored top-first!) & recessed neon strips
    def wall_overlay(mat: str, y: float, z: float, hu: float, hv: float, order: int) -> None:
        m.add_overlay(
            mat,
            (wall_x, y, z),
            basis_u=(0.0, 1.0, 0.0),
            basis_v=(0.0, 0.0, 1.0),
            basis_normal=(1.0, 0.0, 0.0),
            half_u=hu,
            half_v=hv,
            target_brushes=[receiver],
            render_order=order,
            strict=True,
        )

    # Authored in reverse entity order (2, 1, 0) to verify RenderOrder controls draw order
    wall_overlay("OVERLAYS/DIRT01", 34.0, 148.0, 38.0, 26.0, 2)
    wall_overlay("SIGNS/SIGN001", 18.0, 148.0, 28.0, 28.0, 1)
    wall_overlay("SIGNS/HAZARD_YELLOW001", 2.0, 148.0, 28.0, 28.0, 0)

    # Recessed steel frame with emissive neon strips (modest fixture scale so bloom_scale=0.30 stays crisp)
    m.add_box((wall_x, 52.0, 36.0), (wall_x + 4.0, 120.0, 188.0), RUST, label="neon_bay_backing")
    add_beam(m, (wall_x + 8.0, 50.0, 36.0), (wall_x + 8.0, 50.0, 188.0), 8.0, 8.0, BEAM, label="neon_frame_s")
    add_beam(m, (wall_x + 8.0, 122.0, 36.0), (wall_x + 8.0, 122.0, 188.0), 8.0, 8.0, BEAM, label="neon_frame_n")
    for z0, z1, mat, lbl in (
        (152.0, 172.0, "PASSTIME/NEONS/NEON_BLUE_STRIPE", "neon_strip_blue"),
        (116.0, 136.0, "PASSTIME/NEONS/NEON_ORANGE_SOLID", "neon_strip_orange"),
        (80.0, 100.0, "LIGHTS/FLUORESCENTCOOL001A", "neon_strip_fluor"),
        (48.0, 64.0, "LIGHTS/WHITE001", "neon_strip_white"),
    ):
        m.add_box((wall_x + 4.0, 58.0, z0), (wall_x + 8.0, 114.0, z1), mat, label=lbl)

    m.add_light((wall_x + 28.0, 86.0, 162.0), color="95 150 255 95")
    m.add_light((wall_x + 28.0, 86.0, 126.0), color="255 150 60 95")
    m.add_light((wall_x + 28.0, 86.0, 72.0), color="230 242 255 75")


def _control_bunker(m: MapBuilder) -> None:
    """SW enclosed spytech control bunker with open east doorway, glazed north window & rich interior lighting."""
    # East wall (X: -448..-416) with open doorway Y: -640..-512, Z: 0..144
    east_wall = carve_boxes(
        [abox((-448.0, -864.0, 0.0), (-416.0, -320.0, 240.0), BRICK_DARK, face_materials={"west": SPY_COOL}, label="bunker_e")],
        [(-448.0, -640.0, 0.0, -416.0, -512.0, 144.0, TERRACE)],
    )
    emit_boxes(m, east_wall)

    # North wall (Y: -352..-320) with glazed observation window X: -800..-608, Z: 56..152
    north_wall = carve_boxes(
        [abox((-960.0, -352.0, 0.0), (-448.0, -320.0, 240.0), BRICK_DARK, face_materials={"south": SPY_WARM}, label="bunker_n")],
        [(-800.0, -352.0, 56.0, -608.0, -320.0, 152.0, TERRACE)],
    )
    emit_boxes(m, north_wall)

    # West, South, Interior Ceiling, Overhanging Metal Roof & Floor brushes
    west_wall = m.add_box((-960.0, -864.0, 0.0), (-928.0, -352.0, 240.0), BRICK_DARK, face_materials={"east": SPY_COOL}, label="bunker_w")
    m.add_box((-928.0, -864.0, 0.0), (-448.0, -832.0, 240.0), BRICK_DARK, face_materials={"north": SPY_WARM}, label="bunker_s")
    m.add_box((-928.0, -832.0, 224.0), (-448.0, -352.0, 240.0), METAL_CEIL, label="bunker_ceiling")
    m.add_box((-968.0, -872.0, 240.0), (-408.0, -312.0, 252.0), METAL_ROOF, label="bunker_roof_cap")
    m.add_box((-928.0, -832.0, 0.0), (-448.0, -352.0, 1.0), SPY_FLOOR, label="bunker_floor")

    # Exterior doorway awning shading the sunlit east entrance + north observation window glazing
    m.add_ramp((-416.0, -656.0, 148.0), (-352.0, -496.0, 184.0), ascend_toward="-x", material=METAL_PANEL, label="bunker_awning")
    _pane(m, (-800.0, -338.0, 56.0), (-608.0, -334.0, 152.0), "GLASS/GLASSWINDOW001A", "bunker_north_window")

    # Ceiling rafters
    for rx in (-820.0, -680.0, -540.0):
        add_beam(m, (rx, -832.0, 214.0), (rx, -352.0, 214.0), 12.0, 16.0, BEAM, label="bunker_rafter")

    # South wall spytech computer bank (alternating skins 0 / 1; local +X faces north at yaw=90)
    for cx, mdl, sk in (
        (-840.0, WALL_PC02, 0),
        (-784.0, WALL_PC03, 1),
        (-728.0, WALL_PC04, 0),
        (-672.0, WALL_PC02, 1),
    ):
        m.add_prop(mdl, (cx, -822.0, 1.0), angles=(0.0, 90.0, 0.0), skin=sk)
    m.add_prop("models/props_spytech/computer_screen_bank.mdl", (-564.0, -824.0, 40.0), angles=(0.0, 90.0, 0.0))

    # Indoor static vs dynamic console pair under one shared warm overhead light (facing +X toward cameras)
    m.add_prop(CONSOLE, (-780.0, -596.0, 1.0), angles=(0.0, 270.0, 0.0), skin=0)
    _dynamic(m, CONSOLE, (-780.0, -484.0, 1.0), (0.0, 270.0, 0.0), skin=0)
    m.add_prop("models/props_spytech/terminal_chair.mdl", (-696.0, -540.0, 1.0), angles=(0.0, 165.0, 0.0))
    m.add_prop("models/props_spytech/hanging_ceiling_lamp.mdl", (-708.0, -540.0, 192.0))

    # Multiple light_spot cones (tight red alert, wide cool blue tactical, warm desk pool)
    _spot(m, (-520.0, -430.0, 218.0), "255 48 28 2000", pitch=-90.0, yaw=0.0, inner=10, outer=18)
    _spot(m, (-760.0, -700.0, 216.0), "65 135 255 560", pitch=-42.0, yaw=270.0, inner=30, outer=56)
    _spot(m, (-708.0, -540.0, 184.0), "255 210 150 320", pitch=-90.0, yaw=0.0, inner=22, outer=45)

    # Warm & cool interior light pools
    m.add_light((-718.0, -540.0, 148.0), color="255 180 96 155")
    m.add_light((-860.0, -760.0, 186.0), color="78 130 255 125")
    m.add_light((-540.0, -720.0, 184.0), color="255 162 84 95")
    m.add_light((-520.0, -576.0, 196.0), color="160 198 255 55")

    # Subtle recessed neon ceiling valence strips on south wall
    m.add_box((-880.0, -832.0, 198.0), (-700.0, -828.0, 206.0), "PASSTIME/NEONS/NEON_ORANGE_SOLID", label="bunker_neon_orange")
    m.add_box((-660.0, -832.0, 198.0), (-496.0, -828.0, 206.0), "PASSTIME/NEONS/NEON_BLUE_SOLID", label="bunker_neon_blue")

    # Indoor stacked info_overlay decals on west wall (lit solely by interior lights)
    for mat, y, order in (("SIGNS/SIGN001", -520.0, 1), ("SIGNS/HAZARD_YELLOW001", -546.0, 0)):
        m.add_overlay(
            mat,
            (-928.0, y, 146.0),
            basis_u=(0.0, 1.0, 0.0),
            basis_v=(0.0, 0.0, 1.0),
            basis_normal=(1.0, 0.0, 0.0),
            half_u=26.0,
            half_v=26.0,
            target_brushes=[west_wall],
            render_order=order,
            strict=True,
        )

    # Cyan env_sprite mounted against dark rusted steel panel on west wall
    m.add_box((-928.0, -756.0, 1.0), (-924.0, -660.0, 196.0), RUST, label="bunker_sprite_panel")
    _ent(
        m,
        "env_sprite",
        origin="-912 -708 134",
        model="sprites/light_glow03.vmt",
        rendermode=9,
        renderfx=0,
        renderamt=205,
        rendercolor="115 215 255",
        scale=0.75,
        GlowProxySize=8,
        HDRColorScale=0.75,
        spawnflags=1,
    )

    # Warm point_spotlight angled diagonally across the console bank
    _ent(
        m,
        "point_spotlight",
        origin="-568 -806 204",
        angles="56 135 0",
        spotlightlength=230,
        spotlightwidth=52,
        rendercolor="255 214 152",
        spawnflags=3,
        HDRColorScale=0.7,
    )


def _sky3d(m: MapBuilder) -> None:
    """3D skybox (scale 16, own sky fog) with displacement ridges, landmark mesa, sky props & sky overlay."""
    sx, sy, _sz = SKY_ORIGIN
    m.add_skybox_shell((sx - 256.0, sy - 256.0, -64.0), (sx + 256.0, sy + 256.0, 256.0), thickness=32.0)
    _ent(
        m,
        "sky_camera",
        origin=_v(SKY_ORIGIN),
        scale=SKY_SCALE,
        fogenable=1,
        fogblend=0,
        fogcolor="180 192 208",
        fogcolor2="180 192 208",
        fogdir="1 0 0",
        fogstart=1600,
        fogend=9200,
        fogmaxdensity=0.76,
        use_angles=0,
    )
    m.add_box(
        (sx - 256.0, sy - 256.0, -64.0),
        (sx + 256.0, sy + 256.0, -1.0),
        "NATURE/DIRTGROUND009",
        texture_scale=0.0625,
        label="sky3d_ground",
    )

    # NE landmark rock mesa with clipped shoulders & upright sky overlay facing the yard
    mx, my = sx + 124.0, sy + 148.0
    mesa = m.add_box(
        (mx - 34.0, my, -1.0),
        (mx + 34.0, my + 56.0, 114.0),
        "NATURE/ROCKWALL006",
        texture_scale=0.0625,
        label="sky3d_mesa",
    )
    for sgn in (-1.0, 1.0):
        poly = [
            (mx + sgn * 34.0, -1.0),
            (mx + sgn * 70.0, -1.0),
            (mx + sgn * 48.0, 62.0),
            (mx + sgn * 34.0, 82.0),
        ]
        add_prism(
            m,
            poly,
            my + 4.0,
            my + 52.0,
            axis="y",
            material="NATURE/ROCKWALL006",
            texture_scale=0.0625,
            detail=False,
            label="sky3d_mesa_shoulder",
        )
    m.add_overlay(
        "SIGNS/HAZARD_YELLOW001",
        (mx, my, 86.0),
        basis_u=(1.0, 0.0, 0.0),
        basis_v=(0.0, 0.0, 1.0),
        basis_normal=(0.0, -1.0, 0.0),
        half_u=14.0,
        half_v=14.0,
        target_brushes=[mesa],
        strict=True,
    )

    # NW displacement mountain ridge framing the horizon
    m.add_skybox_ridge(
        (sx - 208.0, sy + 152.0, -8.0),
        (sx + 48.0, sy + 236.0, 0.0),
        CLIFF,
        peak_height=62.0,
        nx=3,
        ny=1,
        seed=1.7,
        alpha_fn=lambda x, y: 255.0 * _smooth((y - sy - 160.0) / 64.0),
        label="sky3d_north_ridge",
    )

    # Distant industrial sky props & SE landmark brick tower
    m.add_prop("models/props_2fort/chimney_skybox001.mdl", (sx + 156.0, sy + 44.0, -1.0))
    m.add_prop("models/props_farm/silo_skybox001.mdl", (sx + 174.0, sy - 64.0, -1.0))
    m.add_prop("models/props_mining/rock005_skybox.mdl", (sx - 156.0, sy + 64.0, -12.0), angles=(0.0, 40.0, 0.0))

    tx, ty = sx + 156.0, sy - 144.0
    tower = m.add_box(
        (tx, ty - 14.0, -1.0),
        (tx + 28.0, ty + 14.0, 92.0),
        BRICK_RED,
        texture_scale=0.0625,
        label="sky3d_se_tower",
    )
    m.add_box(
        (tx + 4.0, ty - 10.0, 92.0),
        (tx + 24.0, ty + 10.0, 108.0),
        METAL_PANEL,
        texture_scale=0.0625,
        label="sky3d_se_tower_cap",
    )
    m.add_overlay(
        "SIGNS/HAZARD_RED001",
        (tx, ty, 76.0),
        basis_u=(0.0, -1.0, 0.0),
        basis_v=(0.0, 0.0, 1.0),
        basis_normal=(-1.0, 0.0, 0.0),
        half_u=8.0,
        half_v=8.0,
        target_brushes=[tower],
        strict=True,
    )


def _remote_room(m: MapBuilder) -> None:
    """Small detached sealed lit room at X=-5200 to test VVIS PVS culling."""
    lo, hi, t = (-5328.0, -128.0, 0.0), (-5072.0, 128.0, 192.0), 32.0
    # Build explicit sealed 6-brush chamber so north interior wall is cleanly targetable for an overlay
    m.add_box((lo[0] - t, lo[1] - t, lo[2] - t), (hi[0] + t, hi[1] + t, lo[2]), GROUND, label="remote_floor")
    m.add_box((lo[0] - t, lo[1] - t, hi[2]), (hi[0] + t, hi[1] + t, hi[2] + t), METAL_CEIL, label="remote_ceil")
    m.add_box((lo[0] - t, lo[1] - t, lo[2]), (lo[0], hi[1] + t, hi[2]), BRICK_DARK, face_materials={"east": WALL_CONCRETE}, label="remote_west")
    m.add_box((hi[0], lo[1] - t, lo[2]), (hi[0] + t, hi[1] + t, hi[2]), BRICK_DARK, face_materials={"west": WALL_CONCRETE}, label="remote_east")
    m.add_box((lo[0], lo[1] - t, lo[2]), (hi[0], lo[1], hi[2]), BRICK_DARK, face_materials={"north": WALL_CONCRETE}, label="remote_south")
    north = m.add_box((lo[0], hi[1], lo[2]), (hi[0], hi[1] + t, hi[2]), BRICK_DARK, face_materials={"south": WALL_CONCRETE}, label="remote_north")

    m.add_light((-5200.0, 0.0, 152.0), color="255 212 156 220")
    m.add_prop(BARREL, (-5200.0, 64.0, 30.3), angles=(0.0, 20.0, 0.0))
    m.add_overlay(
        "SIGNS/SIGN001",
        (-5200.0, hi[1], 104.0),
        basis_u=(-1.0, 0.0, 0.0),
        basis_v=(0.0, 0.0, 1.0),
        basis_normal=(0.0, -1.0, 0.0),
        half_u=28.0,
        half_v=28.0,
        target_brushes=[north],
        strict=True,
    )


def _spawns(m: MapBuilder) -> None:
    """Place BLU & RED info_player_teamspawn entities in open yard aprons so TF2 loads cleanly."""
    for i, x in enumerate((-220.0, -120.0, -20.0)):
        m.add_team_spawn("blu", (x, -680.0, 16.0), yaw=90.0, targetname=f"showcase_blu_{i}")
    for i, x in enumerate((-120.0, -20.0, 80.0)):
        m.add_team_spawn("red", (x, 48.0, 16.0), yaw=270.0, targetname=f"showcase_red_{i}")


def build() -> VMFMap:
    m = MapBuilder(skyname="sky_upward")
    _environment(m)
    _shell_and_ground(m)
    _terrain_and_rail_siding(m)
    _canal_basin_and_catwalk(m)
    _material_pavilion(m)
    _prop_showcase(m)
    _dev_and_overlay_wall(m)
    _control_bunker(m)
    _sky3d(m)
    _remote_room(m)
    _spawns(m)
    return m.build()
