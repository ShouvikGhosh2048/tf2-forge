"""Playable King of the Hill showcase map (`koth_forge_arena`).

Demonstrates the full v1 `MapBuilder` feature set for agents and humans:
- Sealed skybox shell + `light_environment` sun
- Parameterized RED & BLU spawn rooms (resupply lockers + enemy visualizers)
- Raised central capture platform with ramps on both sides
- Cover walls, stock TF2 props, and balanced health/ammo pickups
- Complete Valve-spec KOTH control point & capture trigger logic

Build & play:
    tf2-forge maps build maps/koth_forge_arena.py --check-assets
    tf2-forge play maps/koth_forge_arena.py --bots 6
"""

from tf2_forge.maps import MapBuilder, VMFMap


def build() -> VMFMap:
    m = MapBuilder(skyname="sky_upward")

    # Outer playable courtyard sealed with world brushes (2816 x 1280 x 640 HU)
    m.add_skybox_shell(
        mins=(-1408, -640, 0),
        maxs=(1408, 640, 640),
        floor_material="CONCRETE/CONCRETEFLOOR002",
        wall_material="TOOLS/TOOLSSKYBOX",
        ceiling_material="TOOLS/TOOLSSKYBOX",
    )
    m.add_sun(origin=(0, 0, 512), pitch=-55, yaw=135)

    # Perimeter courtyard cliff walls (Upward-style desert rockwall, open to sky above)
    m.add_box((-1408, -640, 0), (1408, -608, 256), material="NATURE/ROCKWALL001", label="south_wall")
    m.add_box((-1408, 608, 0), (1408, 640, 256), material="NATURE/ROCKWALL001", label="north_wall")
    m.add_box((-1408, -608, 0), (-1376, 608, 256), material="NATURE/ROCKWALL001", label="west_wall")
    m.add_box((1376, -608, 0), (1408, 608, 256), material="NATURE/ROCKWALL001", label="east_wall")

    # Parameterized RED (-X) and BLU (+X) spawn rooms with resupply & protected doorways
    m.add_spawn_room(
        "red",
        mins=(-1344, -256, 0),
        maxs=(-1024, 256, 224),
        exit_face="+x",
        wall_material="BRICK/BRICKWALL001A",
        spawn_count=4,
    )
    m.add_spawn_room(
        "blu",
        mins=(1024, -256, 0),
        maxs=(1344, 256, 224),
        exit_face="-x",
        wall_material="CONCRETE/CONCRETEWALL001A",
        spawn_count=4,
    )

    # Raised central KOTH platform (384x384, height 96 HU) + ramps from RED (-X) and BLU (+X)
    m.add_box(
        (-192, -192, 0),
        (192, 192, 96),
        material="CONCRETE/CONCRETEWALL001A",
        face_materials={"top": "CONCRETE/CONCRETEFLOOR001A"},
        label="mid_platform",
    )
    m.add_ramp((-384, -128, 0), (-192, 128, 96), ascend_toward="+x", label="red_mid_ramp")
    m.add_ramp((192, -128, 0), (384, 128, 96), ascend_toward="-x", label="blu_mid_ramp")

    # Midfield cover walls breaking long sniper sightlines from spawn doorways
    for sign in (-1, 1):
        m.add_box(
            (sign * 560 - 24, -144, 0),
            (sign * 560 + 24, 144, 160),
            material="WOOD/WOOD_WALL002",
            label=f"sightline_blocker_{'blu' if sign > 0 else 'red'}",
        )
        # Side flank cover crates & barrels
        m.add_prop("models/props_2fort/miningcrate001.mdl", (sign * 420, 360, 0), angles=(0, 15 * sign, 0))
        m.add_prop("models/props_2fort/miningcrate002.mdl", (sign * 420, -360, 0), angles=(0, -20 * sign, 0))
        m.add_prop("models/props_2fort/oildrum.mdl", (sign * 720, 260, 0))
        m.add_prop("models/props_2fort/oildrum.mdl", (sign * 720, -260, 0))

        # Flank health & ammo packs
        m.add_pickup("health_medium", (sign * 640, 448, 0))
        m.add_pickup("ammo_medium", (sign * 640, -448, 0))

    # Central pickups on north/south flanks
    m.add_pickup("health_small", (0, 464, 0))
    m.add_pickup("ammo_small", (0, -464, 0))

    # Valve-spec KOTH control point centered atop the mid platform (Z=96)
    m.add_koth_logic(
        cap_origin=(0, 0, 96),
        cap_size=(256, 256, 128),
        point_name="Forge Center",
        timer_length=180,
        unlock_point=15,
        time_to_cap=3,
    )

    return m.build()
