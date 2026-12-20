"""Minimal quick-run TF2 test room (`forge_sandbox`).

Intended for fast iteration, quick compile checks, and future weapon/VScript testing.
Build & play:
    tf2-forge maps build maps/forge_sandbox.py --check-assets
    tf2-forge play maps/forge_sandbox.py
"""

from tf2_forge.maps import MapBuilder, VMFMap


def build() -> VMFMap:
    m = MapBuilder(skyname="sky_badlands_01")

    # Sealed 1024x1024 courtyard (floor at Z=0, sky ceiling at Z=512)
    m.add_skybox_shell(
        mins=(-512, -512, 0),
        maxs=(512, 512, 512),
        floor_material="CONCRETE/CONCRETEFLOOR002",
        wall_material="CONCRETE/CONCRETEWALL001A",
        ceiling_material="TOOLS/TOOLSSKYBOX",
    )
    m.add_sun(origin=(0, 0, 384), pitch=-60, yaw=135)

    # Low wall perimeter trim + raised platform with a ramp
    m.add_box((-128, 128, 0), (128, 320, 96), material="BRICK/BRICKWALL001A", label="platform")
    m.add_ramp((-256, 160, 0), (-128, 288, 96), ascend_toward="+x", label="platform_ramp")

    # A couple of stock TF2 props & pickups
    m.add_prop("models/props_2fort/miningcrate001.mdl", (192, -64, 0), angles=(0, 30, 0))
    m.add_prop("models/props_2fort/oildrum.mdl", (-192, -96, 0))
    m.add_pickup("health_medium", (0, 224, 96))
    m.add_pickup("ammo_medium", (0, -192, 0))

    # Minimal spawns for both teams
    m.add_team_spawn("red", (-384, -64, 16), yaw=0)
    m.add_team_spawn("red", (-384, 64, 16), yaw=0)
    m.add_team_spawn("blu", (384, -64, 16), yaw=180)
    m.add_team_spawn("blu", (384, 64, 16), yaw=180)

    return m.build()
