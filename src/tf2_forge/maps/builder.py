"""High-level TF2 MapBuilder API, proven prefabs, and Python map script loader."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Literal

from tf2_forge.maps.vmf import Brush, Entity, RampDirection, VMFMap, Vec3, _fmt_num, _fmt_vec3

TeamName = Literal["red", "blu"]
PickupKind = Literal[
    "health_small",
    "health_medium",
    "health_full",
    "ammo_small",
    "ammo_medium",
    "ammo_full",
]

TEAM_NUM: dict[TeamName, str] = {"red": "2", "blu": "3"}
PICKUP_CLASSNAME: dict[PickupKind, str] = {
    "health_small": "item_healthkit_small",
    "health_medium": "item_healthkit_medium",
    "health_full": "item_healthkit_full",
    "ammo_small": "item_ammopack_small",
    "ammo_medium": "item_ammopack_medium",
    "ammo_full": "item_ammopack_full",
}


class MapBuilder:
    """Ergonomic builder for playable Team Fortress 2 `.vmf` maps.

    Coordinates are in Hammer Units (HU), Z-up:
    - Player height ~82 HU (standing), eye height ~68 HU, width 48 HU.
    - Standard corridor width: 192-256 HU; wall height: 192-320 HU; ceiling: 384-768 HU.
    """

    def __init__(self, *, skyname: str = "sky_badlands_01") -> None:
        self.vmf = VMFMap(skyname=skyname)
        self._counters: dict[str, int] = {}

    def _next_name(self, prefix: str) -> str:
        idx = self._counters.get(prefix, 0) + 1
        self._counters[prefix] = idx
        return f"{prefix}_{idx}"

    # ------------------------------------------------------------------
    # World geometry
    # ------------------------------------------------------------------

    def add_box(
        self,
        mins: Vec3,
        maxs: Vec3,
        material: str = "CONCRETE/CONCRETEWALL001A",
        *,
        face_materials: dict[str, str] | None = None,
        texture_scale: float = 0.25,
        label: str = "",
    ) -> Brush:
        """Add a solid world brush between `mins=(x0,y0,z0)` and `maxs=(x1,y1,z1)`."""
        brush = Brush.box(
            mins,
            maxs,
            material=material,
            face_materials=face_materials,
            texture_scale=texture_scale,
            label=label,
        )
        return self.vmf.add_world_brush(brush)

    def add_ramp(
        self,
        mins: Vec3,
        maxs: Vec3,
        *,
        ascend_toward: RampDirection = "+x",
        material: str = "CONCRETE/CONCRETEFLOOR002",
        slope_material: str | None = None,
        texture_scale: float = 0.25,
        label: str = "",
    ) -> Brush:
        """Add a sloped wedge world brush rising from `mins[2]` to `maxs[2]` toward `ascend_toward`."""
        brush = Brush.wedge(
            mins,
            maxs,
            ascend_toward=ascend_toward,
            material=material,
            slope_material=slope_material,
            texture_scale=texture_scale,
            label=label,
        )
        return self.vmf.add_world_brush(brush)

    def add_skybox_shell(
        self,
        mins: Vec3,
        maxs: Vec3,
        *,
        floor_material: str = "CONCRETE/CONCRETEFLOOR002",
        wall_material: str = "TOOLS/TOOLSSKYBOX",
        ceiling_material: str = "TOOLS/TOOLSSKYBOX",
        thickness: float = 64.0,
    ) -> list[Brush]:
        """Enclose the playable bounds `[mins, maxs]` with a leak-proof 6-brush world shell.

        Brushes are placed *outside* `[mins, maxs]` with overlapping edges so the map is
        guaranteed sealed against the void.
        """
        x0, y0, z0 = mins
        x1, y1, z1 = maxs
        t = thickness
        return [
            # Floor
            self.add_box((x0 - t, y0 - t, z0 - t), (x1 + t, y1 + t, z0), floor_material, label="shell_floor"),
            # Ceiling
            self.add_box((x0 - t, y0 - t, z1), (x1 + t, y1 + t, z1 + t), ceiling_material, label="shell_ceiling"),
            # West (-X)
            self.add_box((x0 - t, y0 - t, z0), (x0, y1 + t, z1), wall_material, label="shell_west"),
            # East (+X)
            self.add_box((x1, y0 - t, z0), (x1 + t, y1 + t, z1), wall_material, label="shell_east"),
            # South (-Y)
            self.add_box((x0, y0 - t, z0), (x1, y0, z1), wall_material, label="shell_south"),
            # North (+Y)
            self.add_box((x0, y1, z0), (x1, y1 + t, z1), wall_material, label="shell_north"),
        ]

    # ------------------------------------------------------------------
    # Lighting
    # ------------------------------------------------------------------

    def add_sun(
        self,
        *,
        origin: Vec3 = (0.0, 0.0, 256.0),
        pitch: float = -55.0,
        yaw: float = 135.0,
        light: str = "255 245 225 450",
        ambient: str = "180 195 220 180",
    ) -> Entity:
        """Add a `light_environment` sun entity for outdoor skybox lighting."""
        return self.vmf.add_entity(
            Entity(
                classname="light_environment",
                properties={
                    "origin": _fmt_vec3(origin),
                    "angles": f"0 {_fmt_num(yaw)} 0",
                    "pitch": _fmt_num(pitch),
                    "_light": light,
                    "_ambient": ambient,
                    "_lightHDR": "-1 -1 -1 1",
                    "_ambientHDR": "-1 -1 -1 1",
                    "_lightscaleHDR": "1",
                    "_AmbientScaleHDR": "1",
                    "SunSpreadAngle": "3",
                },
            )
        )

    def add_light(
        self,
        origin: Vec3,
        *,
        color: str = "255 240 210 300",
        constant_attn: int = 0,
        linear_attn: int = 0,
        quadratic_attn: int = 1,
    ) -> Entity:
        """Add an indoor omnidirectional `light` entity."""
        return self.vmf.add_entity(
            Entity(
                classname="light",
                properties={
                    "origin": _fmt_vec3(origin),
                    "_light": color,
                    "_constant_attn": str(constant_attn),
                    "_linear_attn": str(linear_attn),
                    "_quadratic_attn": str(quadratic_attn),
                },
            )
        )

    # ------------------------------------------------------------------
    # Props & Pickups
    # ------------------------------------------------------------------

    def add_prop(
        self,
        model: str,
        origin: Vec3,
        *,
        angles: Vec3 = (0.0, 0.0, 0.0),
        solid: int = 6,
        skin: int = 0,
    ) -> Entity:
        """Place a `prop_static` (default `solid=6` uses VPhysics collision)."""
        return self.vmf.add_entity(
            Entity(
                classname="prop_static",
                properties={
                    "origin": _fmt_vec3(origin),
                    "angles": _fmt_vec3(angles),
                    "model": model.replace("\\", "/"),
                    "solid": str(solid),
                    "skin": str(skin),
                    "fademindist": "-1",
                    "fadescale": "1",
                },
            )
        )

    def add_pickup(self, kind: PickupKind, origin: Vec3) -> Entity:
        """Place a TF2 health kit or ammo pack (`origin` Z is the floor height)."""
        if kind not in PICKUP_CLASSNAME:
            raise ValueError(f"Unknown pickup kind {kind!r}; expected one of {sorted(PICKUP_CLASSNAME)}")
        return self.vmf.add_entity(
            Entity(
                classname=PICKUP_CLASSNAME[kind],
                properties={
                    "origin": _fmt_vec3((origin[0], origin[1], origin[2] + 4.0)),
                    "angles": "0 0 0",
                    "TeamNum": "0",
                    "AutoMaterialize": "1",
                },
            )
        )

    # ------------------------------------------------------------------
    # TF2 Spawn Room Prefab (Room + Spawns + Visualizer + Resupply)
    # ------------------------------------------------------------------

    def add_team_spawn(
        self,
        team: TeamName,
        origin: Vec3,
        *,
        yaw: float = 0.0,
    ) -> Entity:
        """Add a single `info_player_teamspawn` (place Z at floor + 16 HU)."""
        return self.vmf.add_entity(
            Entity(
                classname="info_player_teamspawn",
                properties={
                    "origin": _fmt_vec3(origin),
                    "angles": f"0 {_fmt_num(yaw)} 0",
                    "TeamNum": TEAM_NUM[team],
                    "StartDisabled": "0",
                    "SpawnMode": "0",
                },
            )
        )

    def add_spawn_room(
        self,
        team: TeamName,
        mins: Vec3,
        maxs: Vec3,
        *,
        exit_face: Literal["+x", "-x", "+y", "-y"] = "+x",
        exit_width: float = 160.0,
        exit_height: float = 144.0,
        wall_thickness: float = 32.0,
        wall_material: str = "BRICK/BRICKWALL001A",
        floor_material: str = "CONCRETE/CONCRETEFLOOR002",
        ceiling_material: str = "METAL/METALWALL001A",
        spawn_count: int = 4,
        include_resupply: bool = True,
    ) -> dict[str, str]:
        """Build an enclosed TF2 spawn room with protected entrance and resupply locker.

        `[mins, maxs]` defines the walkable interior space of the room.
        Uses `func_respawnroom` + `func_respawnroomvisualizer` (enemy blocker, no moving door)
        and links `func_regenerate` to a `prop_dynamic` resupply cabinet with matching `TeamNum`.
        """
        x0, y0, z0 = mins
        x1, y1, z1 = maxs
        t = wall_thickness
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        team_num = TEAM_NUM[team]
        room_name = self._next_name(f"respawnroom_{team}")

        # Floor & ceiling of spawn room
        self.add_box((x0 - t, y0 - t, z0 - t), (x1 + t, y1 + t, z0), floor_material, label=f"{room_name}_floor")
        self.add_box((x0 - t, y0 - t, z1), (x1 + t, y1 + t, z1 + t), ceiling_material, label=f"{room_name}_ceiling")

        # 4 surrounding walls, leaving a doorway opening on `exit_face`
        def _build_exit_wall_x(wx0: float, wx1: float, outward_face: str) -> None:
            ey0 = max(y0, cy - exit_width * 0.5)
            ey1 = min(y1, cy + exit_width * 0.5)
            ez1 = min(z1, z0 + exit_height)
            if ey0 > y0:
                self.add_box((wx0, y0 - t, z0), (wx1, ey0, z1), wall_material)
            if ey1 < y1:
                self.add_box((wx0, ey1, z0), (wx1, y1 + t, z1), wall_material)
            if ez1 < z1:
                self.add_box((wx0, ey0, ez1), (wx1, ey1, z1), wall_material)
            # Enemy-blocking visualizer across the doorway opening
            viz_mats = {outward_face: "OVERLAYS/NO_ENTRY"}
            self.vmf.add_entity(
                Entity(
                    classname="func_respawnroomvisualizer",
                    properties={
                        "origin": _fmt_vec3(((wx0 + wx1) * 0.5, cy, (z0 + ez1) * 0.5)),
                        "respawnroomname": room_name,
                        "Solidity": "1",
                        "solid_to_enemies": "1",
                        "vrad_brush_cast_shadows": "0",
                        "StartDisabled": "0",
                        "spawnflags": "2",
                    },
                    brushes=[
                        Brush.box(
                            (wx0, ey0, z0),
                            (wx1, ey1, ez1),
                            material="TOOLS/TOOLSNODRAW",
                            face_materials=viz_mats,
                        )
                    ],
                )
            )

        def _build_exit_wall_y(wy0: float, wy1: float, outward_face: str) -> None:
            ex0 = max(x0, cx - exit_width * 0.5)
            ex1 = min(x1, cx + exit_width * 0.5)
            ez1 = min(z1, z0 + exit_height)
            if ex0 > x0:
                self.add_box((x0 - t, wy0, z0), (ex0, wy1, z1), wall_material)
            if ex1 < x1:
                self.add_box((ex1, wy0, z0), (x1 + t, wy1, z1), wall_material)
            if ez1 < z1:
                self.add_box((ex0, wy0, ez1), (ex1, wy1, z1), wall_material)
            viz_mats = {outward_face: "OVERLAYS/NO_ENTRY"}
            self.vmf.add_entity(
                Entity(
                    classname="func_respawnroomvisualizer",
                    properties={
                        "origin": _fmt_vec3((cx, (wy0 + wy1) * 0.5, (z0 + ez1) * 0.5)),
                        "respawnroomname": room_name,
                        "Solidity": "1",
                        "solid_to_enemies": "1",
                        "vrad_brush_cast_shadows": "0",
                        "StartDisabled": "0",
                        "spawnflags": "2",
                    },
                    brushes=[
                        Brush.box(
                            (ex0, wy0, z0),
                            (ex1, wy1, ez1),
                            material="TOOLS/TOOLSNODRAW",
                            face_materials=viz_mats,
                        )
                    ],
                )
            )

        if exit_face == "+x":
            self.add_box((x0 - t, y0 - t, z0), (x0, y1 + t, z1), wall_material)
            self.add_box((x0, y0 - t, z0), (x1, y0, z1), wall_material)
            self.add_box((x0, y1, z0), (x1, y1 + t, z1), wall_material)
            _build_exit_wall_x(x1, x1 + t, "east")
            facing_yaw = 0.0
        elif exit_face == "-x":
            self.add_box((x1, y0 - t, z0), (x1 + t, y1 + t, z1), wall_material)
            self.add_box((x0, y0 - t, z0), (x1, y0, z1), wall_material)
            self.add_box((x0, y1, z0), (x1, y1 + t, z1), wall_material)
            _build_exit_wall_x(x0 - t, x0, "west")
            facing_yaw = 180.0
        elif exit_face == "+y":
            self.add_box((x0 - t, y0 - t, z0), (x0, y1 + t, z1), wall_material)
            self.add_box((x1, y0 - t, z0), (x1 + t, y1 + t, z1), wall_material)
            self.add_box((x0, y0 - t, z0), (x1, y0, z1), wall_material)
            _build_exit_wall_y(y1, y1 + t, "north")
            facing_yaw = 90.0
        elif exit_face == "-y":
            self.add_box((x0 - t, y0 - t, z0), (x0, y1 + t, z1), wall_material)
            self.add_box((x1, y0 - t, z0), (x1 + t, y1 + t, z1), wall_material)
            self.add_box((x0, y1, z0), (x1, y1 + t, z1), wall_material)
            _build_exit_wall_y(y0 - t, y0, "south")
            facing_yaw = 270.0
        else:
            raise ValueError(f"Unsupported exit_face: {exit_face!r}")

        # func_respawnroom trigger volume spanning interior
        self.vmf.add_entity(
            Entity(
                classname="func_respawnroom",
                properties={
                    "targetname": room_name,
                    "TeamNum": team_num,
                    "StartDisabled": "0",
                },
                brushes=[Brush.box(mins, maxs, material="TOOLS/TOOLSTRIGGER")],
            )
        )

        # Interior ceiling light
        self.add_light((cx, cy, z1 - 24.0), color="255 245 225 250")

        # Team spawn points spaced cleanly inside the room
        count = max(1, spawn_count)
        if exit_face in ("+x", "-x"):
            spawn_x = x0 + 64.0 if exit_face == "+x" else x1 - 64.0
            span_y = max(0.0, (y1 - y0) - 128.0)
            for i in range(count):
                frac = 0.5 if count == 1 else i / (count - 1)
                sy = (y0 + 64.0) + frac * span_y
                self.add_team_spawn(team, (spawn_x, sy, z0 + 16.0), yaw=facing_yaw)
        else:
            spawn_y = y0 + 64.0 if exit_face == "+y" else y1 - 64.0
            span_x = max(0.0, (x1 - x0) - 128.0)
            for i in range(count):
                frac = 0.5 if count == 1 else i / (count - 1)
                sx = (x0 + 64.0) + frac * span_x
                self.add_team_spawn(team, (sx, spawn_y, z0 + 16.0), yaw=facing_yaw)

        locker_name = ""
        if include_resupply:
            locker_name = self._next_name(f"prop_resupply_{team}")
            # Place locker against a side wall away from spawn points & doorway
            if exit_face in ("+x", "-x"):
                lx, ly, lyaw = cx, y1 - 20.0, 270.0
                reg_mins = (lx - 48.0, y1 - 72.0, z0)
                reg_maxs = (lx + 48.0, y1, z0 + 112.0)
            else:
                lx, ly, lyaw = x1 - 20.0, cy, 180.0
                reg_mins = (x1 - 72.0, ly - 48.0, z0)
                reg_maxs = (x1, ly + 48.0, z0 + 112.0)

            self.vmf.add_entity(
                Entity(
                    classname="prop_dynamic",
                    properties={
                        "targetname": locker_name,
                        "origin": _fmt_vec3((lx, ly, z0)),
                        "angles": f"0 {_fmt_num(lyaw)} 0",
                        "model": "models/props_gameplay/resupply_locker.mdl",
                        "solid": "6",
                        "StartDisabled": "0",
                    },
                )
            )
            self.vmf.add_entity(
                Entity(
                    classname="func_regenerate",
                    properties={
                        "TeamNum": team_num,
                        "associatedmodel": locker_name,
                        "StartDisabled": "0",
                    },
                    brushes=[Brush.box(reg_mins, reg_maxs, material="TOOLS/TOOLSTRIGGER")],
                )
            )

        return {"respawnroom": room_name, "resupply_model": locker_name}

    # ------------------------------------------------------------------
    # TF2 KOTH Prefab (Modeled directly on Valve's koth_viaduct)
    # ------------------------------------------------------------------

    def add_koth_logic(
        self,
        cap_origin: Vec3,
        *,
        cap_size: Vec3 = (256.0, 256.0, 128.0),
        point_name: str = "Control Point",
        timer_length: int = 180,
        unlock_point: int = 15,
        time_to_cap: int = 3,
        owner_respawn_wave: int = 8,
        attacker_respawn_wave: int = 4,
    ) -> dict[str, str]:
        """Add a complete, playable Valve-spec KOTH entity graph centered on `cap_origin`.

        `cap_origin` is the floor center `(x, y, z)` of the capture point.
        Includes `tf_gamerules`, `tf_logic_koth`, `team_control_point_master`,
        `team_control_point`, `prop_dynamic` cap base, and `trigger_capture_area`
        with ordered `OnCapTeam1` (RED) and `OnCapTeam2` (BLU) outputs.
        """
        cx, cy, cz = cap_origin
        sx, sy, sz = cap_size
        logic_origin: Vec3 = (cx, cy, cz + sz + 64.0)

        gamerules_name = "tf_gamerules"
        koth_name = "tf_logic_koth"
        master_name = "master_control_point"
        point_target = "control_point_1"
        cap_prop_name = "prop_cap_1"
        area_name = "capture_area_1"

        self.vmf.add_entity(
            Entity(
                classname="tf_gamerules",
                properties={
                    "targetname": gamerules_name,
                    "origin": _fmt_vec3((logic_origin[0] - 32.0, logic_origin[1], logic_origin[2])),
                    "hud_type": "0",
                    "ctf_overtime": "1",
                },
            )
        )
        self.vmf.add_entity(
            Entity(
                classname="tf_logic_koth",
                properties={
                    "targetname": koth_name,
                    "origin": _fmt_vec3(logic_origin),
                    "timer_length": str(timer_length),
                    "unlock_point": str(unlock_point),
                },
            )
        )
        self.vmf.add_entity(
            Entity(
                classname="team_control_point_master",
                properties={
                    "targetname": master_name,
                    "origin": _fmt_vec3((logic_origin[0] + 32.0, logic_origin[1], logic_origin[2])),
                    "StartDisabled": "0",
                    "cpm_restrict_team_cap_win": "0",
                    "switch_teams": "0",
                    "score_style": "0",
                    "play_all_rounds": "0",
                    "partial_cap_points_rate": "0",
                    "custom_position_x": "-1",
                    "custom_position_y": "-1",
                    "team_base_icon_2": "sprites/obj_icons/icon_base_red",
                    "team_base_icon_3": "sprites/obj_icons/icon_base_blu",
                },
            )
        )
        self.vmf.add_entity(
            Entity(
                classname="prop_dynamic",
                properties={
                    "targetname": cap_prop_name,
                    "origin": _fmt_vec3((cx, cy, cz)),
                    "angles": "0 0 0",
                    "model": "models/props_gameplay/cap_point_base.mdl",
                    "skin": "0",
                    "solid": "6",
                },
            )
        )
        self.vmf.add_entity(
            Entity(
                classname="team_control_point",
                properties={
                    "targetname": point_target,
                    "origin": _fmt_vec3((cx, cy, cz + 12.0)),
                    "angles": "0 0 0",
                    "point_index": "0",
                    "point_group": "0",
                    "point_default_owner": "0",
                    "point_start_locked": "0",
                    "point_printname": point_name,
                    "point_warn_on_cap": "0",
                    "point_warn_sound": "ControlPoint.CaptureWarn",
                    "random_owner_on_restart": "0",
                    "spawnflags": "4",
                    "team_model_0": "models/effects/cappoint_hologram.mdl",
                    "team_model_2": "models/effects/cappoint_hologram.mdl",
                    "team_model_3": "models/effects/cappoint_hologram.mdl",
                    "team_bodygroup_0": "3",
                    "team_bodygroup_2": "1",
                    "team_bodygroup_3": "1",
                    "team_icon_0": "sprites/obj_icons/icon_obj_neutral",
                    "team_icon_2": "sprites/obj_icons/icon_obj_red",
                    "team_icon_3": "sprites/obj_icons/icon_obj_blu",
                    "team_timedpoints_2": "0",
                    "team_timedpoints_3": "0",
                },
            )
        )

        cap_area = Entity(
            classname="trigger_capture_area",
            properties={
                "targetname": area_name,
                "area_cap_point": point_target,
                "area_time_to_cap": str(time_to_cap),
                "StartDisabled": "0",
                "team_cancap_2": "1",
                "team_cancap_3": "1",
                "team_startcap_2": "1",
                "team_startcap_3": "1",
                "team_numcap_2": "1",
                "team_numcap_3": "1",
                "team_spawn_2": "0",
                "team_spawn_3": "0",
            },
            brushes=[
                Brush.box(
                    (cx - sx * 0.5, cy - sy * 0.5, cz),
                    (cx + sx * 0.5, cy + sy * 0.5, cz + sz),
                    material="TOOLS/TOOLSTRIGGER",
                )
            ],
        )
        # Note: in trigger_capture_area, OnCapTeam1 = RED, OnCapTeam2 = BLU.
        cap_area.add_connection("OnCapTeam1", cap_prop_name, "Skin", "1")
        cap_area.add_connection("OnCapTeam1", gamerules_name, "SetRedKothClockActive")
        cap_area.add_connection("OnCapTeam1", gamerules_name, "SetRedTeamRespawnWaveTime", str(owner_respawn_wave))
        cap_area.add_connection("OnCapTeam1", gamerules_name, "SetBlueTeamRespawnWaveTime", str(attacker_respawn_wave))

        cap_area.add_connection("OnCapTeam2", cap_prop_name, "Skin", "2")
        cap_area.add_connection("OnCapTeam2", gamerules_name, "SetBlueKothClockActive")
        cap_area.add_connection("OnCapTeam2", gamerules_name, "SetBlueTeamRespawnWaveTime", str(owner_respawn_wave))
        cap_area.add_connection("OnCapTeam2", gamerules_name, "SetRedTeamRespawnWaveTime", str(attacker_respawn_wave))
        self.vmf.add_entity(cap_area)

        return {
            "gamerules": gamerules_name,
            "koth": koth_name,
            "master": master_name,
            "control_point": point_target,
            "capture_area": area_name,
            "cap_prop": cap_prop_name,
        }

    def build(self) -> VMFMap:
        return self.vmf


def load_map_script(script_path: str | Path) -> VMFMap:
    """Load a Python map script and invoke its required `build() -> VMFMap` entry point."""
    path = Path(script_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Map script not found: {path}")

    module_name = f"tf2_forge_user_map_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load Python module from: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    build_fn = getattr(module, "build", None)
    if not callable(build_fn):
        raise ValueError(
            f"Map script {path.name} must define a callable `build() -> VMFMap` entry point."
        )

    result = build_fn()
    if isinstance(result, MapBuilder):
        return result.build()
    if isinstance(result, VMFMap):
        return result
    raise TypeError(
        f"{path.name}: build() returned {type(result).__name__}, expected VMFMap or MapBuilder."
    )
