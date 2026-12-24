"""High-level TF2 MapBuilder API, proven prefabs, and Python map script loader."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any, Literal, Sequence

from tf2_forge.maps.vmf import Brush, Entity, RampDirection, VMFMap, Vec3, _fmt_num, _fmt_vec3

TeamName = Literal["red", "blu"]
CartStyle = Literal["lilchewchew", "bomb"]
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

    def add_wall_with_opening(
        self,
        mins: Vec3,
        maxs: Vec3,
        *,
        axis: Literal["x", "y"] = "x",
        opening_center: float | None = None,
        opening_width: float = 256.0,
        opening_height: float = 224.0,
        material: str = "CONCRETE/CONCRETEWALL009",
        label: str = "archway",
    ) -> list[Brush]:
        """Build a wall between `mins` and `maxs` with a centered/positioned doorway or tunnel opening.

        `axis` is the long span axis along which the opening is cut (`"x"` cuts along X; `"y"` cuts along Y).
        """
        x0, y0, z0 = mins
        x1, y1, z1 = maxs
        brushes: list[Brush] = []
        oz1 = min(z1, z0 + opening_height)

        if axis == "x":
            c = (x0 + x1) * 0.5 if opening_center is None else opening_center
            ox0 = min(max(x0, c - opening_width * 0.5), x1)
            ox1 = max(min(x1, c + opening_width * 0.5), x0)
            if ox0 > x0:
                brushes.append(self.add_box((x0, y0, z0), (ox0, y1, z1), material, label=f"{label}_left"))
            if ox1 < x1:
                brushes.append(self.add_box((ox1, y0, z0), (x1, y1, z1), material, label=f"{label}_right"))
            if oz1 < z1 and ox1 > ox0:
                brushes.append(self.add_box((ox0, y0, oz1), (ox1, y1, z1), material, label=f"{label}_top"))
        elif axis == "y":
            c = (y0 + y1) * 0.5 if opening_center is None else opening_center
            oy0 = min(max(y0, c - opening_width * 0.5), y1)
            oy1 = max(min(y1, c + opening_width * 0.5), y0)
            if oy0 > y0:
                brushes.append(self.add_box((x0, y0, z0), (x1, oy0, z1), material, label=f"{label}_left"))
            if oy1 < y1:
                brushes.append(self.add_box((x0, oy1, z0), (x1, y1, z1), material, label=f"{label}_right"))
            if oz1 < z1 and oy1 > oy0:
                brushes.append(self.add_box((x0, oy0, oz1), (x1, oy1, z1), material, label=f"{label}_top"))
        else:
            raise ValueError(f"Unsupported wall axis {axis!r}; expected 'x' or 'y'.")

        return brushes

    def add_track_railbed(
        self,
        path_points: Sequence[Vec3],
        *,
        width: float = 96.0,
        height: float = 2.0,
        material: str = "CONCRETE/CONCRETE_TRACK001",
        use_3d_rails: bool = True,
        skip_segments: set[int] | None = None,
    ) -> list[Brush]:
        """Lay real 3D TF2 steel railroad props (`track_straight_*`) along all segments & slopes."""
        brushes: list[Brush] = []
        skip = skip_segments or set()
        rail_pieces: tuple[tuple[float, str], ...] = (
            (256.0, "models/props_mining/track_straight_256.mdl"),
            (128.0, "models/props_mining/track_straight_128.mdl"),
            (64.0, "models/props_mining/track_straight_64.mdl"),
            (32.0, "models/props_mining/track_straight_32.mdl"),
        )

        if use_3d_rails:
            for idx in range(len(path_points) - 1):
                if idx in skip:
                    continue
                x0, y0, z0 = path_points[idx]
                x1, y1, z1 = path_points[idx + 1]
                dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
                seg_len = math.sqrt(dx * dx + dy * dy + dz * dz)
                if seg_len < 16.0:
                    continue
                ux, uy, uz = dx / seg_len, dy / seg_len, dz / seg_len
                horiz = math.hypot(dx, dy)
                seg_yaw = math.degrees(math.atan2(dy, dx)) if horiz > 1e-4 else 0.0
                slope_deg = math.degrees(math.atan2(dz, horiz)) if horiz > 1e-4 else 0.0
                # `track_straight_*.mdl` length runs along local +Y, so yaw = seg_yaw - 90
                # aligns local +Y along the segment; roll tilts local +Y upward along slopes.
                prop_angles: Vec3 = (0.0, seg_yaw - 90.0, slope_deg)

                dist = 0.0
                remaining = seg_len
                while remaining > 8.0:
                    chosen_len, chosen_mdl = rail_pieces[-1]
                    for plen, pmdl in rail_pieces:
                        if remaining >= plen - 8.0:
                            chosen_len, chosen_mdl = plen, pmdl
                            break
                    if chosen_len >= seg_len:
                        center_d = seg_len * 0.5
                    else:
                        center_d = max(
                            chosen_len * 0.5,
                            min(seg_len - chosen_len * 0.5, dist + chosen_len * 0.5),
                        )
                    px = x0 + ux * center_d
                    py = y0 + uy * center_d
                    pz = z0 + uz * center_d + 2.0
                    self.add_prop(chosen_mdl, (px, py, pz), angles=prop_angles, solid=0)
                    if center_d + chosen_len * 0.5 >= seg_len - 4.0:
                        break
                    dist += chosen_len
                    remaining = seg_len - dist
            return brushes

        hw = width * 0.5
        for idx in range(len(path_points) - 1):
            if idx in skip:
                continue
            x0, y0, z0 = path_points[idx]
            x1, y1, z1 = path_points[idx + 1]
            if abs(z1 - z0) > 1e-3:
                continue
            if abs(y1 - y0) < 1e-3 and abs(x1 - x0) > 1e-3:
                lx0, lx1 = min(x0, x1) - hw, max(x0, x1) + hw
                brushes.append(
                    self.add_box(
                        (lx0, y0 - hw, z0),
                        (lx1, y0 + hw, z0 + height),
                        material=material,
                        label=f"track_seg_{idx}",
                    )
                )
            elif abs(x1 - x0) < 1e-3 and abs(y1 - y0) > 1e-3:
                ly0, ly1 = min(y0, y1) - hw, max(y0, y1) + hw
                brushes.append(
                    self.add_box(
                        (x0 - hw, ly0, z0),
                        (x0 + hw, ly1, z0 + height),
                        material=material,
                        label=f"track_seg_{idx}",
                    )
                )
        return brushes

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
        targetname: str | None = None,
        start_disabled: bool = False,
    ) -> Entity:
        """Add a single `info_player_teamspawn` (place Z at floor + 16 HU)."""
        props: dict[str, str] = {
            "origin": _fmt_vec3(origin),
            "angles": f"0 {_fmt_num(yaw)} 0",
            "TeamNum": TEAM_NUM[team],
            "StartDisabled": "1" if start_disabled else "0",
            "SpawnMode": "0",
        }
        if targetname:
            props["targetname"] = targetname
        return self.vmf.add_entity(
            Entity(
                classname="info_player_teamspawn",
                properties=props,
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
        door_material: str = "METAL/METALDOOR001",
        spawn_count: int = 4,
        include_resupply: bool = True,
        include_door: bool = True,
        start_disabled: bool = False,
        door_start_disabled: bool | None = None,
        name_prefix: str | None = None,
    ) -> dict[str, str]:
        """Build an enclosed TF2 spawn room with sliding team door, visualizer, and resupply locker.

        `[mins, maxs]` defines the walkable interior space of the room.
        Includes `func_respawnroom`, `func_respawnroomvisualizer`, optional team-filtered
        sliding `func_door` + `trigger_multiple`, `info_player_teamspawn` points sharing a
        named targetname, and `func_regenerate` linked to a resupply locker.
        Set `start_disabled=True` for forward/fallback spawns unlocked on CP capture.
        """
        x0, y0, z0 = mins
        x1, y1, z1 = maxs
        t = wall_thickness
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        team_num = TEAM_NUM[team]
        room_name = name_prefix if name_prefix else self._next_name(f"respawnroom_{team}")
        spawns_name = f"{room_name}_spawns"
        viz_name = f"{room_name}_visualizer"
        door_name = f"{room_name}_door" if include_door else ""
        door_trig_name = f"{room_name}_door_trigger" if include_door else ""
        filter_name = f"{room_name}_filter" if include_door else ""
        dis_str = "1" if start_disabled else "0"
        door_dis_str = "1" if (start_disabled if door_start_disabled is None else door_start_disabled) else "0"

        # Floor & ceiling of spawn room
        self.add_box((x0 - t, y0 - t, z0 - t), (x1 + t, y1 + t, z0), floor_material, label=f"{room_name}_floor")
        self.add_box((x0 - t, y0 - t, z1), (x1 + t, y1 + t, z1 + t), ceiling_material, label=f"{room_name}_ceiling")

        def _add_spawn_door(
            d_mins: Vec3,
            d_maxs: Vec3,
            trig_mins: Vec3,
            trig_maxs: Vec3,
            center: Vec3,
        ) -> None:
            self.vmf.add_entity(
                Entity(
                    classname="filter_activator_tfteam",
                    properties={
                        "targetname": filter_name,
                        "origin": _fmt_vec3(center),
                        "TeamNum": team_num,
                        "Negated": "0",
                    },
                )
            )
            self.vmf.add_entity(
                Entity(
                    classname="func_door",
                    properties={
                        "targetname": door_name,
                        "movedir": "-90 0 0",
                        "speed": "500",
                        "wait": "-1",
                        "lip": "8",
                        "dmg": "0",
                        "forceclosed": "0",
                        "spawnflags": "32",
                    },
                    brushes=[Brush.box(d_mins, d_maxs, material=door_material, label=door_name)],
                )
            )
            trig = Entity(
                classname="trigger_multiple",
                properties={
                    "targetname": door_trig_name,
                    "filtername": filter_name,
                    "wait": "0",
                    "spawnflags": "1",
                    "StartDisabled": door_dis_str,
                },
                brushes=[Brush.box(trig_mins, trig_maxs, material="TOOLS/TOOLSTRIGGER", label=door_trig_name)],
            )
            trig.add_connection("OnStartTouch", door_name, "Open")
            trig.add_connection("OnEndTouchAll", door_name, "Close")
            self.vmf.add_entity(trig)

        # 4 surrounding walls, leaving a doorway opening on `exit_face`
        def _build_exit_wall_x(wx0: float, wx1: float, outward_face: str) -> None:
            ey0 = max(y0, cy - exit_width * 0.5)
            ey1 = min(y1, cy + exit_width * 0.5)
            ez1 = min(z1, z0 + exit_height)
            if ey0 > y0 - t:
                self.add_box((wx0, y0 - t, z0), (wx1, ey0, z1), wall_material)
            if ey1 < y1 + t:
                self.add_box((wx0, ey1, z0), (wx1, y1 + t, z1), wall_material)
            if ez1 < z1:
                self.add_box((wx0, ey0, ez1), (wx1, ey1, z1), wall_material)
            # Enemy-blocking visualizer across the doorway opening
            viz_mats = {outward_face: "OVERLAYS/NO_ENTRY"}
            self.vmf.add_entity(
                Entity(
                    classname="func_respawnroomvisualizer",
                    properties={
                        "targetname": viz_name,
                        "origin": _fmt_vec3(((wx0 + wx1) * 0.5, cy, (z0 + ez1) * 0.5)),
                        "respawnroomname": room_name,
                        "Solidity": "1",
                        "solid_to_enemies": "1",
                        "vrad_brush_cast_shadows": "0",
                        "StartDisabled": dis_str,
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
            if include_door:
                mx = (wx0 + wx1) * 0.5
                _add_spawn_door(
                    (mx - 4.0, ey0, z0),
                    (mx + 4.0, ey1, ez1),
                    (wx0 - 96.0, ey0 - 16.0, z0),
                    (wx1 + 96.0, ey1 + 16.0, ez1),
                    (mx, cy, (z0 + ez1) * 0.5),
                )

        def _build_exit_wall_y(wy0: float, wy1: float, outward_face: str) -> None:
            ex0 = max(x0, cx - exit_width * 0.5)
            ex1 = min(x1, cx + exit_width * 0.5)
            ez1 = min(z1, z0 + exit_height)
            if ex0 > x0 - t:
                self.add_box((x0 - t, wy0, z0), (ex0, wy1, z1), wall_material)
            if ex1 < x1 + t:
                self.add_box((ex1, wy0, z0), (x1 + t, wy1, z1), wall_material)
            if ez1 < z1:
                self.add_box((ex0, wy0, ez1), (ex1, wy1, z1), wall_material)
            viz_mats = {outward_face: "OVERLAYS/NO_ENTRY"}
            self.vmf.add_entity(
                Entity(
                    classname="func_respawnroomvisualizer",
                    properties={
                        "targetname": viz_name,
                        "origin": _fmt_vec3((cx, (wy0 + wy1) * 0.5, (z0 + ez1) * 0.5)),
                        "respawnroomname": room_name,
                        "Solidity": "1",
                        "solid_to_enemies": "1",
                        "vrad_brush_cast_shadows": "0",
                        "StartDisabled": dis_str,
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
            if include_door:
                my = (wy0 + wy1) * 0.5
                _add_spawn_door(
                    (ex0, my - 4.0, z0),
                    (ex1, my + 4.0, ez1),
                    (ex0 - 16.0, wy0 - 96.0, z0),
                    (ex1 + 16.0, wy1 + 96.0, ez1),
                    (cx, my, (z0 + ez1) * 0.5),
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
                    "StartDisabled": dis_str,
                },
                brushes=[Brush.box(mins, maxs, material="TOOLS/TOOLSTRIGGER")],
            )
        )

        # Interior ceiling light
        self.add_light((cx, cy, z1 - 24.0), color="255 245 225 250")

        # Team spawn points spaced cleanly inside the room (supports 1-2 rows for up to 16 spawns)
        count = max(1, spawn_count)
        if exit_face in ("+x", "-x"):
            row_xs = [x0 + 64.0, x0 + 136.0] if exit_face == "+x" else [x1 - 64.0, x1 - 136.0]
            if x1 - x0 < 224.0 or count <= 6:
                row_xs = [row_xs[0]]
            ey0 = max(y0, cy - exit_width * 0.5)
            ey1 = min(y1, cy + exit_width * 0.5)
            lo = max(y0 + 64.0, ey0 + 48.0)
            hi = min(y1 - 64.0, ey1 - 48.0)
            if hi < lo:
                lo = hi = cy
            per_row = (count + len(row_xs) - 1) // len(row_xs)
            for i in range(count):
                r_idx = i // per_row
                c_idx = i % per_row
                row_n = min(per_row, count - r_idx * per_row)
                frac = 0.5 if row_n == 1 else c_idx / (row_n - 1)
                sy = lo + frac * (hi - lo)
                self.add_team_spawn(
                    team,
                    (row_xs[min(r_idx, len(row_xs) - 1)], sy, z0 + 16.0),
                    yaw=facing_yaw,
                    targetname=spawns_name,
                    start_disabled=start_disabled,
                )
        else:
            row_ys = [y0 + 64.0, y0 + 136.0] if exit_face == "+y" else [y1 - 64.0, y1 - 136.0]
            if y1 - y0 < 224.0 or count <= 6:
                row_ys = [row_ys[0]]
            ex0 = max(x0, cx - exit_width * 0.5)
            ex1 = min(x1, cx + exit_width * 0.5)
            lo = max(x0 + 64.0, ex0 + 48.0)
            hi = min(x1 - 64.0, ex1 - 48.0)
            if hi < lo:
                lo = hi = cx
            per_row = (count + len(row_ys) - 1) // len(row_ys)
            for i in range(count):
                r_idx = i // per_row
                c_idx = i % per_row
                row_n = min(per_row, count - r_idx * per_row)
                frac = 0.5 if row_n == 1 else c_idx / (row_n - 1)
                sx = lo + frac * (hi - lo)
                self.add_team_spawn(
                    team,
                    (sx, row_ys[min(r_idx, len(row_ys) - 1)], z0 + 16.0),
                    yaw=facing_yaw,
                    targetname=spawns_name,
                    start_disabled=start_disabled,
                )

        locker_name = ""
        regen_name = ""
        if include_resupply:
            locker_name = self._next_name(f"prop_resupply_{team}")
            regen_name = f"{room_name}_resupply"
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
                        "targetname": regen_name,
                        "TeamNum": team_num,
                        "associatedmodel": locker_name,
                        "StartDisabled": "0",
                    },
                    brushes=[Brush.box(reg_mins, reg_maxs, material="TOOLS/TOOLSTRIGGER")],
                )
            )

        return {
            "respawnroom": room_name,
            "spawns": spawns_name,
            "visualizer": viz_name,
            "door": door_name,
            "door_trigger": door_trig_name,
            "resupply": regen_name,
            "resupply_model": locker_name,
        }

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

    # ------------------------------------------------------------------
    # TF2 Payload Prefab (1-8 Checkpoints; Frontier Lil' Chew Chew or Bomb Cart)
    # ------------------------------------------------------------------

    def add_payload_system(
        self,
        path_points: Sequence[Vec3],
        checkpoints: Sequence[tuple[int, str]],
        *,
        cart_style: CartStyle = "lilchewchew",
        timer_length: int = 360,
        setup_length: int = 0,
        time_bonus_per_cap: int = 120,
        max_speed: float = 100.0,
        draw_railbed: bool = True,
        railbed_material: str = "CONCRETE/CONCRETE_TRACK001",
    ) -> dict[str, Any]:
        """Build a complete Valve-spec Payload (1-8 points) entity graph along `path_points`.

        Args:
            path_points: Ordered `(x, y, z)` floor waypoints along the cart track (at least 2).
            checkpoints: Sequence of `(waypoint_index, display_name)` tuples (1..8 points).
                Indices must be strictly increasing within `1..len(path_points)-1`, and the
                final checkpoint should normally be the last waypoint (`len(path_points) - 1`).
            cart_style: `"lilchewchew"` (Frontier's animated Lil' Chew Chew train) or `"bomb"`.
            timer_length: Round timer duration in seconds (default 360).
            setup_length: Pre-round setup gate duration in seconds (default 0 for instant play).
            time_bonus_per_cap: Seconds added to `team_round_timer` per non-final checkpoint.
            max_speed: `func_tracktrain` max speed in HU/s (default 100.0).
            draw_railbed: Lay visual `CONCRETE/CONCRETE_TRACK001` strips along flat cardinal segments.
        """
        if len(path_points) < 2:
            raise ValueError("Payload track requires at least 2 path_points.")
        if not (1 <= len(checkpoints) <= 8):
            raise ValueError(f"TF2 team_train_watcher supports 1..8 checkpoints, got {len(checkpoints)}.")

        cp_indices = [idx for idx, _ in checkpoints]
        if any(idx <= 0 or idx >= len(path_points) for idx in cp_indices):
            raise ValueError(
                f"Checkpoint waypoint indices must lie in 1..{len(path_points) - 1}, got {cp_indices}."
            )
        if cp_indices != sorted(set(cp_indices)):
            raise ValueError(f"Checkpoint waypoint indices must be strictly increasing, got {cp_indices}.")

        if cart_style not in ("lilchewchew", "bomb"):
            raise ValueError(f"Unsupported cart_style {cart_style!r}; expected 'lilchewchew' or 'bomb'.")

        # Smooth sharp horizontal corners into circular 90-degree arcs (matching Valve's
        # `track_arc_90degree_128.mdl`, centerline R=100 HU) or 5-point Bezier arcs so
        # trains turn seamlessly without whipping players off the flatbed.
        raw_pts: list[Vec3] = [(float(p[0]), float(p[1]), float(p[2])) for p in path_points]
        cp_label_by_raw: dict[int, str] = {idx: lbl for idx, lbl in checkpoints}
        smoothed_pts: list[Vec3] = []
        smoothed_cps: list[tuple[int, str]] = []
        arc_skip_segments: set[int] = set()
        arc_props: list[tuple[str, Vec3, Vec3]] = []

        for idx, pt in enumerate(raw_pts):
            if 0 < idx < len(raw_pts) - 1:
                prev_p = raw_pts[idx - 1]
                next_p = raw_pts[idx + 1]
                v1 = (pt[0] - prev_p[0], pt[1] - prev_p[1], pt[2] - prev_p[2])
                v2 = (next_p[0] - pt[0], next_p[1] - pt[1], next_p[2] - pt[2])
                l1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2 + v1[2] ** 2)
                l2 = math.sqrt(v2[0] ** 2 + v2[1] ** 2 + v2[2] ** 2)
                flat_turn = abs(v1[2]) < 1e-3 and abs(v2[2]) < 1e-3 and l1 >= 120.0 and l2 >= 120.0
                if flat_turn:
                    u1x, u1y = v1[0] / l1, v1[1] / l1
                    u2x, u2y = v2[0] / l2, v2[1] / l2
                    dot = u1x * u2x + u1y * u2y
                    if abs(dot) < 0.08:
                        # Exact 90-degree circular arc matching `track_arc_90degree_128.mdl` (R=100 HU)
                        r = 100.0
                        cx = pt[0] + r * (u2x - u1x)
                        cy = pt[1] + r * (u2y - u1y)
                        p_in = (pt[0] - r * u1x, pt[1] - r * u1y)
                        p_out = (pt[0] + r * u2x, pt[1] + r * u2y)
                        a_start = math.atan2(p_in[1] - cy, p_in[0] - cx)
                        a_end = math.atan2(p_out[1] - cy, p_out[0] - cx)
                        da = (a_end - a_start + math.pi) % (2.0 * math.pi) - math.pi
                        arc_steps = 4
                        seg_base = len(smoothed_pts)
                        mid_idx = seg_base + arc_steps // 2
                        for step in range(arc_steps + 1):
                            ang = a_start + da * (step / arc_steps)
                            ax = cx + r * math.cos(ang)
                            ay = cy + r * math.sin(ang)
                            smoothed_pts.append((round(ax, 1), round(ay, 1), pt[2]))
                        for s_i in range(arc_steps):
                            arc_skip_segments.add(seg_base + s_i)
                        arc_origin: Vec3 = (
                            round(pt[0] + 36.0 * (u2x - u1x), 1),
                            round(pt[1] + 36.0 * (u2y - u1y), 1),
                            pt[2] + 2.0,
                        )
                        arc_yaw = math.degrees(math.atan2(u2y - u1y, u2x - u1x)) + 45.0
                        arc_props.append(
                            ("models/props_mining/track_arc_90degree_128.mdl", arc_origin, (0.0, arc_yaw, 0.0))
                        )
                        if idx in cp_label_by_raw:
                            smoothed_cps.append((mid_idx, cp_label_by_raw[idx]))
                        continue
                    elif dot < 0.92:  # Non-90 degree turn > ~23 degrees
                        r = min(128.0, l1 * 0.35, l2 * 0.35)
                        p_in = (pt[0] - u1x * r, pt[1] - u1y * r, pt[2])
                        p_out = (pt[0] + u2x * r, pt[1] + u2y * r, pt[2])
                        arc_steps = 4
                        mid_idx = len(smoothed_pts) + arc_steps // 2
                        for step in range(arc_steps + 1):
                            t = step / arc_steps
                            mt = 1.0 - t
                            ax = mt * mt * p_in[0] + 2 * mt * t * pt[0] + t * t * p_out[0]
                            ay = mt * mt * p_in[1] + 2 * mt * t * pt[1] + t * t * p_out[1]
                            smoothed_pts.append((round(ax, 1), round(ay, 1), pt[2]))
                        if idx in cp_label_by_raw:
                            smoothed_cps.append((mid_idx, cp_label_by_raw[idx]))
                        continue

            new_idx = len(smoothed_pts)
            smoothed_pts.append(pt)
            if idx in cp_label_by_raw:
                smoothed_cps.append((new_idx, cp_label_by_raw[idx]))

        path_points = smoothed_pts
        checkpoints = smoothed_cps

        if draw_railbed:
            self.add_track_railbed(path_points, material=railbed_material, skip_segments=arc_skip_segments)
            for arc_mdl, arc_org, arc_ang in arc_props:
                self.add_prop(arc_mdl, arc_org, angles=arc_ang, solid=0)

        x0, y0, z0 = path_points[0]
        x1, y1, _ = path_points[1]
        init_len = max(1.0, math.hypot(x1 - x0, y1 - y0))
        init_ux, init_uy = (x1 - x0) / init_len, (y1 - y0) / init_len
        logic_origin: Vec3 = (x0, y0, z0 + 192.0)

        gamerules_name = "tf_gamerules"
        master_name = "pl_cp_master"
        timer_name = "pl_round_timer"
        red_win_name = "pl_red_win"
        blu_win_name = "pl_blu_win"
        train_name = "pl_train"
        flatbed_name = "pl_flatbed"
        flatbed_start_node = "pl_flatbed_start"
        watcher_name = "pl_watcher"
        cap_area_name = "pl_cap_area"
        remap_name = "pl_train_remap"
        case_name = "pl_train_case"
        dispenser_trig_name = "pl_dispenser_trigger"
        dispenser_name = "pl_cart_dispenser"

        # 1. Core game rules, CP master, round timer, win entities
        self.vmf.add_entity(
            Entity(
                classname="tf_gamerules",
                properties={
                    "targetname": gamerules_name,
                    "origin": _fmt_vec3(logic_origin),
                    "hud_type": "0",
                    "ctf_overtime": "1",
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
                    "cpm_restrict_team_cap_win": "2",
                    "switch_teams": "1",
                    "score_style": "1",
                    "play_all_rounds": "1",
                    "partial_cap_points_rate": "0.1",
                    "team_base_icon_2": "sprites/obj_icons/icon_base_red",
                    "team_base_icon_3": "sprites/obj_icons/icon_base_blu",
                },
            )
        )
        self.vmf.add_entity(
            Entity(
                classname="game_round_win",
                properties={
                    "targetname": red_win_name,
                    "origin": _fmt_vec3((logic_origin[0] + 64.0, logic_origin[1], logic_origin[2])),
                    "TeamNum": "2",
                    "switch_teams": "1",
                    "force_map_reset": "1",
                },
            )
        )
        self.vmf.add_entity(
            Entity(
                classname="game_round_win",
                properties={
                    "targetname": blu_win_name,
                    "origin": _fmt_vec3((logic_origin[0] + 96.0, logic_origin[1], logic_origin[2])),
                    "TeamNum": "3",
                    "switch_teams": "1",
                    "force_map_reset": "1",
                },
            )
        )
        round_timer = Entity(
            classname="team_round_timer",
            properties={
                "targetname": timer_name,
                "origin": _fmt_vec3((logic_origin[0] + 128.0, logic_origin[1], logic_origin[2])),
                "timer_length": str(timer_length),
                "max_length": str(max(600, timer_length + time_bonus_per_cap * len(checkpoints))),
                "setup_length": str(setup_length),
                "StartDisabled": "0",
                "start_paused": "0",
                "show_in_hud": "1",
                "show_time_remaining": "1",
                "auto_countdown": "1",
            },
        )
        round_timer.add_connection("OnFinished", red_win_name, "RoundWin")
        if setup_length > 0:
            round_timer.add_connection("OnSetupFinished", cap_area_name, "Enable", refire=1)
        self.vmf.add_entity(round_timer)

        # 2. Control points + track_midcap pads for every checkpoint
        cp_by_node_idx: dict[int, tuple[int, str]] = {}
        cp_names: list[str] = []
        for cp_ordinal, (node_idx, cp_label) in enumerate(checkpoints, start=1):
            cp_name = f"pl_cp_{cp_ordinal}"
            cp_model_name = f"pl_cp_model_{cp_ordinal}"
            cp_names.append(cp_name)
            cp_by_node_idx[node_idx] = (cp_ordinal, cp_model_name)

            px, py, pz = path_points[node_idx]
            prev_x, prev_y, _ = path_points[node_idx - 1]
            pad_yaw = math.degrees(math.atan2(py - prev_y, px - prev_x))

            cp_props: dict[str, str] = {
                "targetname": cp_name,
                "origin": _fmt_vec3((px, py, pz + 24.0)),
                "angles": f"0 {_fmt_num(pad_yaw)} 0",
                "point_index": str(cp_ordinal - 1),
                "point_group": "0",
                "point_default_owner": "2",
                "point_start_locked": "0",
                "point_printname": cp_label,
                "point_warn_on_cap": "2",
                "point_warn_sound": "ControlPoint.CaptureWarn",
                "random_owner_on_restart": "0",
                "spawnflags": "12",
                "team_previouspoint_3_0": cp_name if cp_ordinal == 1 else f"pl_cp_{cp_ordinal - 1}",
                "team_model_0": "models/effects/cappoint_hologram.mdl",
                "team_model_2": "models/effects/cappoint_hologram.mdl",
                "team_model_3": "models/effects/cappoint_hologram.mdl",
                "team_bodygroup_0": "3",
                "team_bodygroup_2": "1",
                "team_bodygroup_3": "1",
                "team_icon_0": "sprites/obj_icons/icon_obj_neutral",
                "team_icon_2": "sprites/obj_icons/icon_obj_red",
                "team_icon_3": "sprites/obj_icons/icon_obj_blu",
            }
            cp_ent = Entity(classname="team_control_point", properties=cp_props)
            if cp_ordinal < len(checkpoints):
                cp_ent.add_connection(
                    "OnCapTeam2",
                    cap_area_name,
                    "SetControlPoint",
                    f"pl_cp_{cp_ordinal + 1}",
                    delay=0.05,
                )
            self.vmf.add_entity(cp_ent)
            self.vmf.add_entity(
                Entity(
                    classname="prop_dynamic",
                    properties={
                        "targetname": cp_model_name,
                        "origin": _fmt_vec3((px, py, pz)),
                        "angles": f"0 {_fmt_num(pad_yaw)} 0",
                        "model": "models/props_trainyard/track_midcap.mdl",
                        "skin": "2",
                        "solid": "0",
                    },
                )
            )

        # 3. Linked `path_track` chain (nodes at floor_z + 16 HU)
        path_names: list[str] = [f"pl_path_{i + 1}" for i in range(len(path_points))]
        flatbed_offset = 218.0
        fx0 = x0 - init_ux * flatbed_offset
        fy0 = y0 - init_uy * flatbed_offset
        if cart_style == "lilchewchew":
            # Dedicated pre-start node behind pl_path_1 so pl_flatbed follows the exact same track!
            self.vmf.add_entity(
                Entity(
                    classname="path_track",
                    properties={
                        "targetname": flatbed_start_node,
                        "origin": _fmt_vec3((fx0, fy0, z0 + 16.0)),
                        "target": path_names[0],
                        "orientationtype": "1",
                        "speed": "0",
                        "radius": "0",
                        "spawnflags": "0",
                    },
                )
            )
            if draw_railbed:
                self.add_track_railbed([(fx0, fy0, z0), (x0, y0, z0)], material=railbed_material)

        if cart_style == "lilchewchew":
            rollback_stop = Entity(
                classname="logic_relay",
                properties={
                    "targetname": "pl_rollback_stop",
                    "origin": _fmt_vec3((logic_origin[0] + 32.0, logic_origin[1], logic_origin[2])),
                    "StartDisabled": "0",
                },
            )
            rollback_stop.add_connection("OnTrigger", train_name, "SetSpeedDirAccel", "0")
            rollback_stop.add_connection("OnTrigger", flatbed_name, "SetSpeedDirAccel", "0")
            rollback_stop.add_connection("OnTrigger", "pl_chewchew_body", "SetAnimation", "idle")
            rollback_stop.add_connection("OnTrigger", "pl_chewchew_wheels", "SetAnimation", "idle")
            rollback_stop.add_connection("OnTrigger", "pl_spark_left", "StopSpark")
            rollback_stop.add_connection("OnTrigger", "pl_spark_right", "StopSpark")
            self.vmf.add_entity(rollback_stop)

        def _add_rollback_guard(node_ent: Entity, guard_idx: int, *, initially_armed: bool) -> None:
            filt_name = f"pl_cp_{guard_idx}_train_filter"
            guard_name = f"pl_cp_{guard_idx}_guard"
            filt = Entity(
                classname="filter_activator_name",
                properties={
                    "targetname": filt_name,
                    "origin": _fmt_vec3((logic_origin[0] + 64.0, logic_origin[1] + guard_idx * 16.0, logic_origin[2])),
                    "filtername": train_name,
                    "Negated": "0",
                },
            )
            filt.add_connection("OnPass", guard_name, "Test")
            self.vmf.add_entity(filt)

            branch = Entity(
                classname="logic_branch",
                properties={
                    "targetname": guard_name,
                    "origin": _fmt_vec3((logic_origin[0] + 96.0, logic_origin[1] + guard_idx * 16.0, logic_origin[2])),
                    "InitialValue": "1" if initially_armed else "0",
                },
            )
            branch.add_connection("OnFalse", guard_name, "SetValue", "1")
            branch.add_connection("OnTrue", "pl_rollback_stop", "Trigger")
            self.vmf.add_entity(branch)
            node_ent.add_connection("OnPass", filt_name, "TestActivator")

        for i, (px, py, pz) in enumerate(path_points):
            props: dict[str, str] = {
                "targetname": path_names[i],
                "origin": _fmt_vec3((px, py, pz + 16.0)),
                "orientationtype": "1",
                "speed": "0",
                "radius": "0",
                "spawnflags": "0",
            }
            if i + 1 < len(path_points):
                props["target"] = path_names[i + 1]
            node = Entity(classname="path_track", properties=props)

            if i == 0 and cart_style == "lilchewchew":
                _add_rollback_guard(node, 0, initially_armed=True)

            if i in cp_by_node_idx:
                cp_ordinal, cp_model_name = cp_by_node_idx[i]
                is_final = cp_ordinal == len(checkpoints)
                node.add_connection("OnPass", cap_area_name, "CaptureCurrentCP", refire=1)
                node.add_connection("OnPass", cp_model_name, "Skin", "1", refire=1)
                if i > 0 and cart_style != "lilchewchew":
                    node.add_connection("OnPass", path_names[i - 1], "DisablePath", refire=1)
                if not is_final:
                    if cart_style == "lilchewchew":
                        _add_rollback_guard(node, cp_ordinal, initially_armed=False)
                    if time_bonus_per_cap > 0:
                        node.add_connection("OnPass", timer_name, "AddTime", str(time_bonus_per_cap), refire=1)
                else:
                    node.add_connection("OnPass", case_name, "Kill", refire=1)
                    node.add_connection("OnPass", train_name, "SetSpeedDirAccel", "0", refire=1)
                    if cart_style == "lilchewchew":
                        node.add_connection("OnPass", flatbed_name, "SetSpeedDirAccel", "0", refire=1)
                    node.add_connection("OnPass", blu_win_name, "RoundWin", delay=0.25, refire=1)
            self.vmf.add_entity(node)

        # 4. `func_tracktrain` (MUST face +X at compile time per Source spec)
        train_origin: Vec3 = (x0, y0, z0 + 16.0)
        if cart_style == "lilchewchew":
            wheels = "70"
            move_sound = "ambient/machines/train_wheels_loop1.wav"
            # Front engine car (`pl_train`) — invisible solid collision matching Lil' Chew Chew
            self.vmf.add_entity(
                Entity(
                    classname="func_tracktrain",
                    properties={
                        "targetname": train_name,
                        "origin": _fmt_vec3(train_origin),
                        "target": path_names[0],
                        "startspeed": _fmt_num(max_speed),
                        "speed": "0",
                        "wheels": wheels,
                        "height": "0",
                        "orientationtype": "1",
                        "velocitytype": "1",
                        "ManualSpeedChanges": "1",
                        "ManualAccelSpeed": "70",
                        "ManualDecelSpeed": "150",
                        "spawnflags": "514",
                        "rendermode": "10",
                        "dmg": "1000",
                        "volume": "10",
                        "StartSound": "Cart.RollStart",
                        "StopSound": "Cart.RollStop",
                        "MoveSound": move_sound,
                        "MoveSoundMinPitch": "60",
                        "MoveSoundMaxPitch": "200",
                    },
                    brushes=[
                        Brush.box(
                            (x0 - 92.0, y0 - 44.0, z0 + 12.0),
                            (x0 + 116.0, y0 + 44.0, z0 + 124.0),
                            material="TOOLS/TOOLSNODRAW",
                            label="chewchew_engine_clip",
                        )
                    ],
                )
            )
            # Rear articulated Frontier riding flatcar (`pl_flatbed`) on its own pivot!
            # Built facing +X at `(fx0, fy0, z0 + 16)`; wide open 200x124 diamond-plate deck + rear step + 4 train wheels.
            flatbed_brushes = [
                Brush.box(
                    (fx0 - 100.0, fy0 - 62.0, z0 + 24.0),
                    (fx0 + 100.0, fy0 + 62.0, z0 + 38.0),
                    material="METAL/IBEAM001",
                    face_materials={"top": "CONCRETE/CONCRETEFLOOR003"},
                    label="flatbed_deck",
                ),
                Brush.box(
                    (fx0 - 114.0, fy0 - 52.0, z0 + 14.0),
                    (fx0 - 100.0, fy0 + 52.0, z0 + 24.0),
                    material="METAL/METALTRIM01",
                    label="flatbed_rear_step",
                ),
                # Low 14-HU rear toe-rail (walkable via Source sv_stepsize=18) stops riders sliding off climbs
                Brush.box(
                    (fx0 - 100.0, fy0 - 62.0, z0 + 38.0),
                    (fx0 - 92.0, fy0 + 62.0, z0 + 52.0),
                    material="METAL/METALTRIM01",
                    label="flatbed_rear_lip",
                ),
                Brush.box(
                    (fx0 - 92.0, fy0 - 34.0, z0 + 16.0),
                    (fx0 + 92.0, fy0 + 34.0, z0 + 24.0),
                    material="METAL/IBEAM001",
                    label="flatbed_undercarriage",
                ),
            ]
            self.vmf.add_entity(
                Entity(
                    classname="func_tracktrain",
                    properties={
                        "targetname": flatbed_name,
                        "origin": _fmt_vec3((fx0, fy0, z0 + 16.0)),
                        "target": flatbed_start_node,
                        "startspeed": _fmt_num(max_speed),
                        "speed": "0",
                        "wheels": "82",
                        "height": "0",
                        "orientationtype": "1",
                        "velocitytype": "1",
                        "ManualSpeedChanges": "1",
                        "ManualAccelSpeed": "70",
                        "ManualDecelSpeed": "150",
                        "spawnflags": "514",
                        "rendermode": "0",
                        "dmg": "1000",
                        "volume": "0",
                    },
                    brushes=flatbed_brushes,
                )
            )
            # 4 authentic Frontier train wheels under the flatcar corners riding visibly on the steel rails
            for wx_off in (-56.0, 56.0):
                for wy_off in (-38.0, 38.0):
                    self.vmf.add_entity(
                        Entity(
                            classname="prop_dynamic",
                            properties={
                                "parentname": flatbed_name,
                                "origin": _fmt_vec3((fx0 + wx_off, fy0 + wy_off, z0 + 18.0)),
                                "angles": "0 0 90",
                                "model": "models/props_2fort/trainwheel001.mdl",
                                "solid": "0",
                            },
                        )
                    )
            cap_parent = flatbed_name
            cap_min_x, cap_max_x = fx0 - 136.0, fx0 + 256.0
            cap_min_y, cap_max_y = fy0 - 132.0, fy0 + 132.0
            cap_h = 168.0
            dispenser_origin = (fx0, fy0, z0 + 64.0)
        else:
            self.vmf.add_entity(
                Entity(
                    classname="func_tracktrain",
                    properties={
                        "targetname": train_name,
                        "origin": _fmt_vec3(train_origin),
                        "target": path_names[0],
                        "startspeed": _fmt_num(max_speed),
                        "speed": "0",
                        "wheels": "50",
                        "height": "0",
                        "orientationtype": "1",
                        "velocitytype": "1",
                        "ManualSpeedChanges": "1",
                        "ManualAccelSpeed": "70",
                        "ManualDecelSpeed": "150",
                        "spawnflags": "514",
                        "rendermode": "10",
                        "dmg": "1000",
                        "volume": "10",
                        "StartSound": "Cart.RollStart",
                        "StopSound": "Cart.RollStop",
                        "MoveSound": "Cart.Roll",
                        "MoveSoundMinPitch": "60",
                        "MoveSoundMaxPitch": "200",
                    },
                    brushes=[
                        Brush.box(
                            (x0 - 54.0, y0 - 32.0, z0 + 4.0),
                            (x0 + 54.0, y0 + 32.0, z0 + 80.0),
                            material="TOOLS/TOOLSNODRAW",
                        )
                    ],
                )
            )
            cap_parent = train_name
            cap_min_x, cap_max_x = x0 - 128.0, x0 + 128.0
            cap_min_y, cap_max_y = y0 - 112.0, y0 + 112.0
            cap_h = 136.0
            dispenser_origin = (x0 - 40.0, y0, z0 + 64.0)

        # 5. Cart visual model(s) parented to `pl_train`
        cart_props: list[str] = []
        if cart_style == "lilchewchew":
            body_prop = "pl_chewchew_body"
            wheels_prop = "pl_chewchew_wheels"
            cart_props.extend([body_prop, wheels_prop])
            self.vmf.add_entity(
                Entity(
                    classname="prop_dynamic",
                    properties={
                        "targetname": body_prop,
                        "parentname": train_name,
                        "origin": _fmt_vec3((x0, y0, z0 + 6.0)),
                        "angles": "0 0 0",
                        "model": "models/lilchewchew/lilchewchew_v3.mdl",
                        "DefaultAnim": "idle",
                        "solid": "0",
                        "skin": "0",
                    },
                )
            )
            self.vmf.add_entity(
                Entity(
                    classname="prop_dynamic",
                    properties={
                        "targetname": wheels_prop,
                        "parentname": train_name,
                        "origin": _fmt_vec3((x0, y0, z0 + 6.0)),
                        "angles": "0 0 0",
                        "model": "models/lilchewchew/lilchewchew_wheels_v3.mdl",
                        "DefaultAnim": "idle",
                        "solid": "0",
                        "skin": "0",
                    },
                )
            )
            # Authentic Frontier BLU team glow outline (`tf_glow`) around Lil' Chew Chew
            self.vmf.add_entity(
                Entity(
                    classname="tf_glow",
                    properties={
                        "targetname": "pl_cart_glow",
                        "origin": _fmt_vec3((x0, y0, z0 + 80.0)),
                        "target": body_prop,
                        "GlowColor": "124 169 214 255",
                        "Mode": "0",
                        "StartDisabled": "0",
                    },
                )
            )
            # Frontier dual golden eye headlights (`point_spotlight`) parented to Lil' Chew Chew
            for hl_idx, hy_off in enumerate((-38.0, 38.0), start=1):
                self.vmf.add_entity(
                    Entity(
                        classname="point_spotlight",
                        properties={
                            "targetname": f"pl_headlight_{hl_idx}",
                            "parentname": body_prop,
                            "origin": _fmt_vec3((x0 + 24.0, y0 + hy_off, z0 + 109.0)),
                            "angles": "12.5 0 0",
                            "spotlightwidth": "35",
                            "spotlightlength": "80",
                            "rendercolor": "245 180 56",
                            "renderamt": "255",
                            "HDRColorScale": "1.0",
                            "spawnflags": "3",
                        },
                    )
                )
            # Frontier rail sparks (`env_spark`) under the wheels while rolling
            for sp_name, sy_off in (("pl_spark_left", -18.0), ("pl_spark_right", 18.0)):
                self.vmf.add_entity(
                    Entity(
                        classname="env_spark",
                        properties={
                            "targetname": sp_name,
                            "parentname": train_name,
                            "origin": _fmt_vec3((x0 + 96.0, y0 + sy_off, z0 + 8.0)),
                            "angles": "0 0 0",
                            "Magnitude": "1",
                            "TrailLength": "2",
                            "MaxDelay": "0",
                            "spawnflags": "0",
                        },
                    )
                )
        else:
            bomb_prop = "pl_bomb_cart"
            cart_props.append(bomb_prop)
            self.vmf.add_entity(
                Entity(
                    classname="prop_dynamic",
                    properties={
                        "targetname": bomb_prop,
                        "parentname": train_name,
                        "origin": _fmt_vec3((x0, y0, z0 + 4.0)),
                        "angles": "0 0 0",
                        "model": "models/props_trainyard/bomb_cart.mdl",
                        "solid": "0",
                        "skin": "0",
                    },
                )
            )

        # 6. Cart healing/ammo dispenser for BLU
        self.vmf.add_entity(
            Entity(
                classname="dispenser_touch_trigger",
                properties={
                    "targetname": dispenser_trig_name,
                    "parentname": cap_parent,
                    "origin": _fmt_vec3(dispenser_origin),
                },
                brushes=[
                    Brush.box(
                        (cap_min_x, cap_min_y, z0),
                        (cap_max_x, cap_max_y, z0 + 144.0),
                        material="TOOLS/TOOLSTRIGGER",
                    )
                ],
            )
        )
        self.vmf.add_entity(
            Entity(
                classname="mapobj_cart_dispenser",
                properties={
                    "targetname": dispenser_name,
                    "parentname": cap_parent,
                    "origin": _fmt_vec3(dispenser_origin),
                    "TeamNum": "3",
                    "touch_trigger": dispenser_trig_name,
                    "spawnflags": "12",
                },
            )
        )

        # 7. Capture push zone parented to `cap_parent` + speed remap & animation case
        cap_area = Entity(
            classname="trigger_capture_area",
            properties={
                "targetname": cap_area_name,
                "parentname": cap_parent,
                "area_cap_point": cp_names[0],
                "area_time_to_cap": "99999",
                "StartDisabled": "1" if setup_length > 0 else "0",
                "team_cancap_2": "0",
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
                    (cap_min_x, cap_min_y, z0),
                    (cap_max_x, cap_max_y, z0 + cap_h),
                    material="TOOLS/TOOLSTRIGGER",
                )
            ],
        )
        cap_area.add_connection("OnNumCappersChanged", remap_name, "InValue")
        cap_area.add_connection("OnNumCappersChanged", watcher_name, "SetNumTrainCappers")
        self.vmf.add_entity(cap_area)

        remap = Entity(
            classname="math_remap",
            properties={
                "targetname": remap_name,
                "origin": _fmt_vec3((logic_origin[0] - 32.0, logic_origin[1], logic_origin[2])),
                "in1": "0",
                "in2": "3",
                "out1": "0",
                "out2": "3",
                "spawnflags": "2",
            },
        )
        remap.add_connection("OutValue", case_name, "InValue")
        self.vmf.add_entity(remap)

        train_case = Entity(
            classname="logic_case",
            properties={
                "targetname": case_name,
                "origin": _fmt_vec3((logic_origin[0] - 64.0, logic_origin[1], logic_origin[2])),
                "Case01": "0",
                "Case02": "1",
                "Case03": "2",
                "Case04": "3",
            },
        )
        for case_out, spd in (("OnCase01", "0"), ("OnCase02", "0.5"), ("OnCase03", "0.7"), ("OnCase04", "0.9")):
            train_case.add_connection(case_out, train_name, "SetSpeedDirAccel", spd)
            if cart_style == "lilchewchew":
                train_case.add_connection(case_out, flatbed_name, "SetSpeedDirAccel", spd)
        if cart_style == "lilchewchew":
            for prop_tname in cart_props:
                train_case.add_connection("OnCase01", prop_tname, "SetAnimation", "idle")
                train_case.add_connection("OnCase02", prop_tname, "SetAnimation", "move")
                train_case.add_connection("OnCase03", prop_tname, "SetAnimation", "move")
                train_case.add_connection("OnCase04", prop_tname, "SetAnimation", "move")
            for sp_name in ("pl_spark_left", "pl_spark_right"):
                train_case.add_connection("OnCase01", sp_name, "StopSpark")
                train_case.add_connection("OnCase02", sp_name, "StartSpark")
                train_case.add_connection("OnCase03", sp_name, "StartSpark")
                train_case.add_connection("OnCase04", sp_name, "StartSpark")
        self.vmf.add_entity(train_case)

        # 8. `team_train_watcher` driving the Payload HUD & recede logic
        watcher_props: dict[str, str] = {
            "targetname": watcher_name,
            "origin": _fmt_vec3((logic_origin[0] - 96.0, logic_origin[1], logic_origin[2])),
            "train": train_name,
            "start_node": path_names[0],
            "goal_node": path_names[-1],
            "train_can_recede": "1",
            "handle_train_movement": "0",
            "speed_forward_modifier": "1",
            "hud_min_speed_level_1": "1",
            "hud_min_speed_level_2": "60",
            "hud_min_speed_level_3": "85",
        }
        for cp_ordinal, (node_idx, _) in enumerate(checkpoints, start=1):
            watcher_props[f"linked_pathtrack_{cp_ordinal}"] = path_names[node_idx]
            watcher_props[f"linked_cp_{cp_ordinal}"] = f"pl_cp_{cp_ordinal}"
        watcher = Entity(classname="team_train_watcher", properties=watcher_props)
        watcher.add_connection("OnTrainStartRecede", train_name, "SetSpeedDirAccel", "-0.1")
        if cart_style == "lilchewchew":
            watcher.add_connection("OnTrainStartRecede", flatbed_name, "SetSpeedDirAccel", "-0.1")
        self.vmf.add_entity(watcher)

        return {
            "train": train_name,
            "watcher": watcher_name,
            "capture_area": cap_area_name,
            "checkpoints": cp_names,
            "path_nodes": path_names,
            "cart_props": cart_props,
            "round_timer": timer_name,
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
    prev_module = sys.modules.get(module_name)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)

        build_fn = getattr(module, "build", None)
        if not callable(build_fn):
            raise ValueError(
                f"Map script {path.name} must define a callable `build() -> VMFMap` entry point."
            )

        result = build_fn()
    finally:
        if prev_module is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = prev_module
    if isinstance(result, MapBuilder):
        return result.build()
    if isinstance(result, VMFMap):
        return result
    raise TypeError(
        f"{path.name}: build() returned {type(result).__name__}, expected VMFMap or MapBuilder."
    )
