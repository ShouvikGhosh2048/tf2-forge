"""High-level TF2 MapBuilder API, proven prefabs, and Python map script loader."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from tf2_forge.maps.vmf import Brush, DispInfo, Entity, RampDirection, Side, VMFMap, Vec3, _fmt_num, _fmt_vec3, plane_outward_normal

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

    def __init__(
        self,
        *,
        skyname: str = "sky_badlands_01",
        detailvbsp: str = "detail_2fort.vbsp",
        detailmaterial: str = "detail/detailsprites_2fort",
    ) -> None:
        self.vmf = VMFMap(skyname=skyname, detailvbsp=detailvbsp, detailmaterial=detailmaterial)
        self._counters: dict[str, int] = {}

    def _next_name(self, prefix: str) -> str:
        idx = self._counters.get(prefix, 0) + 1
        self._counters[prefix] = idx
        return f"{prefix}_{idx}"

    # ------------------------------------------------------------------
    # Custom content declarations (built & packed during compile/check)
    # ------------------------------------------------------------------

    def custom_material(
        self,
        name: str,
        *,
        image: str | Path | None = None,
        rgba: tuple[int, int, bytes] | None = None,
        color: tuple[int, ...] | None = None,
        namespace: str = "custom",
        shader: str = "LightmappedGeneric",
        surfaceprop: str = "concrete",
        params: dict[str, str] | None = None,
        clamp: bool = False,
        mipmaps: bool = True,
        normal: bool = False,
    ) -> str:
        """Declare a custom VTF/VMT material and return its Hammer material path.

        No tools run during `build()`; `maps build` / `maps check` / `maps finish` compile
        and pack the material into the BSP automatically.
        """
        from tf2_forge.maps.content import CustomMaterialSpec

        spec = CustomMaterialSpec(
            name=name,
            namespace=namespace,
            image=Path(image) if image is not None else None,
            rgba=rgba,
            color=color,
            shader=shader,
            surfaceprop=surfaceprop,
            params=dict(params or {}),
            clamp=clamp,
            mipmaps=mipmaps,
            normal=normal,
        )
        self.vmf.custom_assets.append(spec)
        return spec.material_path

    def custom_skybox(
        self,
        name: str,
        faces: dict[str, str | Path | tuple[int, int, bytes] | tuple[int, ...]],
        *,
        set_skyname: bool = True,
    ) -> str:
        """Declare a 6-face custom skybox (`rt`, `lf`, `bk`, `ft`, `up`, `dn`) and return its skyname."""
        from tf2_forge.maps.content import CustomSkyboxSpec

        norm_faces = {
            k: (Path(v) if isinstance(v, str) else v)
            for k, v in faces.items()
        }
        spec = CustomSkyboxSpec(name=name, faces=norm_faces)
        self.vmf.custom_assets.append(spec)
        if set_skyname:
            self.vmf.skyname = spec.skyname
        return spec.skyname

    def custom_model(
        self,
        name: str,
        source: str | Path | Any,
        *,
        height: float,
        namespace: str = "custom",
        collision: Literal["none", "box", "hull"] | str | Path = "hull",
        static: bool = True,
        surfaceprop: str = "default",
        materials: dict[str, str | Path | tuple[int, int, bytes] | tuple[int, ...]] | None = None,
        yaw_offset_deg: float = 0.0,
        center_origin: bool = False,
    ) -> str:
        """Declare a custom `.mdl` prop from `.obj`, `.glb`/`.gltf`, or `MeshData` and return its model path.

        `height` (HU) is required so source units are always scaled explicitly.
        """
        from tf2_forge.maps.content import CustomModelSpec

        src_obj = Path(source) if isinstance(source, str) else source
        col_obj: Any = collision
        if isinstance(collision, str) and collision not in ("none", "box", "hull"):
            col_obj = Path(collision)
        norm_mats = {
            k: (Path(v) if isinstance(v, str) else v)
            for k, v in (materials or {}).items()
        }
        spec = CustomModelSpec(
            name=name,
            source=src_obj,
            height=float(height),
            namespace=namespace,
            collision=col_obj,
            static=static,
            surfaceprop=surfaceprop,
            materials=norm_mats,
            yaw_offset_deg=float(yaw_offset_deg),
            center_origin=center_origin,
        )
        self.vmf.custom_assets.append(spec)
        return spec.model_path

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
            # Merge consecutive non-skipped micro-segments (< 16 HU) so short curve
            # fillets never drop steel rail coverage (e.g. two 15.2 HU segments -> 30.4 HU).
            merged_segments: list[tuple[Vec3, Vec3]] = []
            idx = 0
            n_segs = len(path_points) - 1
            while idx < n_segs:
                if idx in skip:
                    idx += 1
                    continue
                p_start = path_points[idx]
                p_end = path_points[idx + 1]
                seg_len = math.dist(p_start, p_end)
                next_idx = idx + 1
                while seg_len < 16.0 and next_idx < n_segs and next_idx not in skip:
                    cand_end = path_points[next_idx + 1]
                    cand_len = math.dist(p_start, cand_end)
                    if cand_len > seg_len:
                        p_end = cand_end
                        seg_len = cand_len
                        next_idx += 1
                    else:
                        break
                if seg_len >= 8.0:
                    merged_segments.append((p_start, p_end))
                idx = next_idx

            for (x0, y0, z0), (x1, y1, z1) in merged_segments:
                dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
                seg_len = math.sqrt(dx * dx + dy * dy + dz * dz)
                if seg_len < 8.0:
                    continue
                ux, uy, uz = dx / seg_len, dy / seg_len, dz / seg_len
                horiz = math.hypot(dx, dy)
                seg_yaw = math.degrees(math.atan2(dy, dx)) if horiz > 1e-4 else 0.0
                slope_deg = math.degrees(math.atan2(dz, horiz)) if horiz > 1e-4 else 0.0

                dist = 0.0
                remaining = seg_len
                while remaining > 4.0:
                    chosen_len, chosen_mdl = rail_pieces[-1]
                    for plen, pmdl in rail_pieces:
                        if remaining >= plen - 4.0:
                            chosen_len, chosen_mdl = plen, pmdl
                            break
                    if chosen_len == 32.0:
                        # `track_straight_32.mdl` runs along local +X (X: -16..+16, rails at Y: ±13.5),
                        # unlike 64/128/256 which run along local +Y. Pitch tilts +X downward in Source,
                        # so pitch = -slope_deg aligns local +X upward along ascending grades.
                        prop_angles: Vec3 = (-slope_deg, seg_yaw, 0.0)
                    else:
                        # `track_straight_64/128/256.mdl` run along local +Y, so yaw = seg_yaw - 90
                        # aligns local +Y along the segment; roll tilts local +Y upward along slopes.
                        prop_angles = (0.0, seg_yaw - 90.0, slope_deg)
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
                    if center_d + chosen_len * 0.5 >= seg_len - 2.0:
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

    def add_fog(
        self,
        *,
        origin: Vec3,
        color: tuple[int, int, int],
        start: float,
        end: float,
        density: float = 1.0,
        name: str = "map_fog",
    ) -> Entity:
        """Add distance fog without clipping geometry at the fog end."""
        if not 0 <= start < end or not math.isfinite(end) or not 0 <= density <= 1:
            raise ValueError("Fog requires 0 <= start < end and 0 <= density <= 1.")
        if len(color) != 3 or any(not isinstance(c, int) or not 0 <= c <= 255 for c in color):
            raise ValueError("Use an RGB triple of integers in [0, 255].")
        rgb = " ".join(map(str, color))
        return self.vmf.add_entity(Entity("env_fog_controller", properties={
            "targetname": name, "origin": _fmt_vec3(origin), "fogenable": "1", "fogblend": "0",
            "fogcolor": rgb, "fogcolor2": rgb, "fogstart": _fmt_num(start), "fogend": _fmt_num(end),
            "fogmaxdensity": _fmt_num(density), "farz": "-1",
        }))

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

        # Precompute safe downstream `DisablePath` triggers for non-final bomb-cart CPs:
        # Firing `path_names[i - 1], DisablePath` at `delay=0` on `path_names[i]` deadlocks
        # `func_tracktrain` (`wheels=50`) whenever a CP sits on a curved fillet (< 64 HU
        # node spacing), because the front wheels trigger `OnPass` while the train origin
        # is still traversing `path[i - 1] -> path[i]`. Instead, disable `path_names[i]`
        # once the cart clears `>= 80 HU` past the CP (Valve's `pl_upward`/`pl_badwater` pattern).
        disable_on_node: dict[int, list[str]] = {}
        if cart_style != "lilchewchew":
            for cp_idx, (cp_ord, _) in cp_by_node_idx.items():
                if cp_ord == len(checkpoints) or cp_idx <= 0:
                    continue
                cum_fwd = 0.0
                trig_idx: int | None = None
                for k in range(cp_idx + 1, len(path_points)):
                    cum_fwd += math.dist(path_points[k - 1], path_points[k])
                    if cum_fwd >= 80.0:
                        trig_idx = k
                        break
                if trig_idx is not None:
                    disable_on_node.setdefault(trig_idx, []).append(path_names[cp_idx])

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

            for locked_node in disable_on_node.get(i, ()):
                node.add_connection("OnPass", locked_node, "DisablePath", refire=1)

            if i in cp_by_node_idx:
                cp_ordinal, cp_model_name = cp_by_node_idx[i]
                is_final = cp_ordinal == len(checkpoints)
                node.add_connection("OnPass", cap_area_name, "CaptureCurrentCP", refire=1)
                node.add_connection("OnPass", cp_model_name, "Skin", "1", refire=1)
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
            # 4 authentic Frontier train wheels under the flatcar seated on the ±13.5 HU rail gauge.
            # `trainwheel001.mdl` spans X/Y ∈ [-18, +18], Z ∈ [0, 9]:
            # roll=+90 maps local +Z -> -Y (origin wy=+18 spans [+9, +18], centered at +13.5);
            # roll=-90 maps local +Z -> +Y (origin wy=-18 spans [-18, -9], centered at -13.5).
            for wx_off in (-56.0, 56.0):
                for wy_off, w_roll in ((-18.0, "-90"), (18.0, "90")):
                    self.vmf.add_entity(
                        Entity(
                            classname="prop_dynamic",
                            properties={
                                "parentname": flatbed_name,
                                "origin": _fmt_vec3((fx0 + wx_off, fy0 + wy_off, z0 + 21.0)),
                                "angles": f"0 0 {w_roll}",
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
                            (x0 - 54.0, y0 - 32.0, z0 + 6.0),
                            (x0 + 54.0, y0 + 32.0, z0 + 96.0),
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
            # Valve's `bomb_cart.mdl` nose points -X in local space with wheel bottoms at Z = -26.81 HU.
            # Match `pl_upward`/`pl_badwater`: yaw 180 deg faces +X along `func_tracktrain`, and
            # `z0 + 32.0` seats wheel bottoms at `z0 + 5.19 HU` cleanly on top of the rail heads.
            self.vmf.add_entity(
                Entity(
                    classname="prop_dynamic",
                    properties={
                        "targetname": bomb_prop,
                        "parentname": train_name,
                        "origin": _fmt_vec3((x0, y0, z0 + 32.0)),
                        "angles": "0 180 0",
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

    # ------------------------------------------------------------------
    # Production Polish: Displacements, Overlays, 3D Skybox, Tonemap, Ropes
    # ------------------------------------------------------------------

    def add_displacement_patch(
        self,
        mins: Vec3,
        maxs: Vec3,
        material: str,
        *,
        height_fn: Callable[[float, float], float] | None = None,
        alpha_fn: Callable[[float, float], float] | None = None,
        power: int = 3,
        face: Literal["top", "north", "south", "east", "west"] = "top",
        texture_scale: float = 0.25,
        lightmapscale: int = 16,
        label: str = "disp",
    ) -> Brush:
        """Create a real Source Engine displacement brush on one face (`top`/`north`/`south`/`east`/`west`).

        Note: Displacement brushes do NOT seal the void in VBSP; always keep `add_skybox_shell`
        outside them. For `face="top"`, `height_fn(x, y)` returns vertical displacement in HU (+Z)
        and `alpha_fn(x, y)` returns `WorldVertexTransition` blend alpha in `[0, 255]`.
        For vertical cliff faces, `height_fn(u_coord, z_coord)` returns outward protrusion in HU.
        """
        if power not in (2, 3, 4):
            raise ValueError(f"Displacement power must be 2, 3, or 4 (got {power}).")
        x0, y0, z0 = mins
        x1, y1, z1 = maxs
        brush = Brush.box(
            mins,
            maxs,
            material="TOOLS/TOOLSNODRAW",
            face_materials={face: material},
            texture_scale=texture_scale,
            lightmapscale=lightmapscale,
            label=label,
        )
        # Map face -> (side_index in Brush.box, startposition, row_vec, col_vec, outward_normal)
        # Brush.box face order: 0=top, 1=bottom, 2=west, 3=east, 4=north, 5=south.
        # Source VBSP walks `row` along edge 0->1 from startposition in clockwise-outside face winding
        # and `col` along edge 0->3 (so `row_vec x col_vec` points along `-outward_normal`).
        face_spec: dict[str, tuple[int, Vec3, Vec3, Vec3, Vec3]] = {
            "top": (0, (x0, y0, z1), (0.0, y1 - y0, 0.0), (x1 - x0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            "west": (2, (x0, y0, z0), (0.0, y1 - y0, 0.0), (0.0, 0.0, z1 - z0), (-1.0, 0.0, 0.0)),
            "east": (3, (x1, y1, z0), (0.0, y0 - y1, 0.0), (0.0, 0.0, z1 - z0), (1.0, 0.0, 0.0)),
            "north": (4, (x0, y1, z0), (x1 - x0, 0.0, 0.0), (0.0, 0.0, z1 - z0), (0.0, 1.0, 0.0)),
            "south": (5, (x1, y0, z0), (x0 - x1, 0.0, 0.0), (0.0, 0.0, z1 - z0), (0.0, -1.0, 0.0)),
        }
        side_idx, start, r_vec, c_vec, out_n = face_spec[face]
        n_verts = (1 << power) + 1
        normals: list[list[Vec3]] = []
        distances: list[list[float]] = []
        alphas: list[list[float]] = []
        for r in range(n_verts):
            fr = r / (n_verts - 1)
            n_row: list[Vec3] = []
            d_row: list[float] = []
            a_row: list[float] = []
            for c in range(n_verts):
                fc = c / (n_verts - 1)
                wx = start[0] + r_vec[0] * fr + c_vec[0] * fc
                wy = start[1] + r_vec[1] * fr + c_vec[1] * fc
                wz = start[2] + r_vec[2] * fr + c_vec[2] * fc
                if face == "top":
                    val = float(height_fn(wx, wy)) if height_fn is not None else 0.0
                    alp = float(alpha_fn(wx, wy)) if alpha_fn is not None else 0.0
                elif face in ("north", "south"):
                    val = float(height_fn(wx, wz)) if height_fn is not None else 0.0
                    alp = float(alpha_fn(wx, wz)) if alpha_fn is not None else 0.0
                else:
                    val = float(height_fn(wy, wz)) if height_fn is not None else 0.0
                    alp = float(alpha_fn(wy, wz)) if alpha_fn is not None else 0.0
                if val < 0.0:
                    n_row.append((-out_n[0], -out_n[1], -out_n[2]))
                    d_row.append(abs(val))
                else:
                    n_row.append(out_n)
                    d_row.append(val)
                a_row.append(max(0.0, min(255.0, alp)))
            normals.append(n_row)
            distances.append(d_row)
            alphas.append(a_row)

        brush.sides[side_idx].dispinfo = DispInfo(
            power=power,
            startposition=start,
            normals=normals,
            distances=distances,
            alphas=alphas if alpha_fn is not None else None,
        )
        return self.vmf.add_world_brush(brush)

    def add_displacement_sheet(
        self,
        mins: Vec3,
        maxs: Vec3,
        material: str,
        *,
        nx: int = 3,
        ny: int = 3,
        height_fn: Callable[[float, float], float] | None = None,
        alpha_fn: Callable[[float, float], float] | None = None,
        feather_edges: bool = True,
        feather_width: float = 0.12,
        power: int = 3,
        face: Literal["top", "north", "south", "east", "west"] = "top",
        texture_scale: float = 0.25,
        lightmapscale: int = 16,
        label: str = "disp_sheet",
    ) -> list[Brush]:
        """Build a sewn `nx x ny` grid of horizontal (`top`) OR vertical cliff displacements.

        - For `face="top"`: tiles split along `(X, Y)` and `height_fn(x, y)` returns `+Z` displacement.
        - For `face in ("north", "south")`: tiles split along `(X, Z)` (`nx` horizontal, `ny` vertical)
          and `height_fn(x, z)` returns outward cliff protrusion.
        - For `face in ("east", "west")`: tiles split along `(Y, Z)` (`nx` horizontal, `ny` vertical)
          and `height_fn(y, z)` returns outward cliff protrusion.

        Shared interior seams evaluate the identical `height_fn` at world coordinates so VBSP sews
        adjacent tiles continuously. `feather_edges=True` tapers outer sheet edges cleanly to 0.
        """
        x0, y0, z0 = mins
        x1, y1, z1 = maxs
        n_u = max(1, nx)
        n_v = max(1, ny)
        fw = max(1e-3, min(0.49, feather_width))

        if face == "top":
            u0, u1, v0, v1 = x0, x1, y0, y1
        elif face in ("north", "south"):
            u0, u1, v0, v1 = x0, x1, z0, z1
        else:
            u0, u1, v0, v1 = y0, y1, z0, z1

        su = max(1e-3, u1 - u0)
        sv = max(1e-3, v1 - v0)
        du = su / n_u
        dv = sv / n_v

        def _wrapped_height(u: float, v: float) -> float:
            raw = float(height_fn(u, v)) if height_fn is not None else 0.0
            if not feather_edges:
                return raw
            tu = min((u - u0) / su, (u1 - u) / su)
            tv = min((v - v0) / sv, (v1 - v) / sv)
            eu = min(1.0, max(0.0, tu / fw))
            ev = min(1.0, max(0.0, tv / fw))
            fu = eu * eu * (3.0 - 2.0 * eu)
            fv = ev * ev * (3.0 - 2.0 * ev)
            return raw * fu * fv

        brushes: list[Brush] = []
        for iu in range(n_u):
            tu0 = u0 + iu * du
            tu1 = u1 if iu == n_u - 1 else u0 + (iu + 1) * du
            for iv in range(n_v):
                tv0 = v0 + iv * dv
                tv1 = v1 if iv == n_v - 1 else v0 + (iv + 1) * dv
                if face == "top":
                    b_min, b_max = (tu0, tv0, z0), (tu1, tv1, z1)
                elif face in ("north", "south"):
                    b_min, b_max = (tu0, y0, tv0), (tu1, y1, tv1)
                else:
                    b_min, b_max = (x0, tu0, tv0), (x1, tu1, tv1)
                brushes.append(
                    self.add_displacement_patch(
                        b_min,
                        b_max,
                        material,
                        height_fn=_wrapped_height,
                        alpha_fn=alpha_fn,
                        power=power,
                        face=face,
                        texture_scale=texture_scale,
                        lightmapscale=lightmapscale,
                        label=f"{label}_{iu}_{iv}",
                    )
                )
        return brushes

    def add_skybox_ridge(
        self,
        mins: Vec3,
        maxs: Vec3,
        material: str,
        *,
        peak_height: float = 128.0,
        nx: int = 3,
        ny: int = 2,
        seed: float = 0.0,
        height_fn: Callable[[float, float], float] | None = None,
        alpha_fn: Callable[[float, float], float] | None = None,
        power: int = 3,
        texture_scale: float = 0.0625,
        label: str = "sky_ridge",
    ) -> list[Brush]:
        """Build a craggy, multi-octave 3D-skybox displacement mountain/mesa ridge.

        Uses `texture_scale=0.0625` by default so 1/16 skybox terrain renders at Valve-crisp
        ~1 HU/texel rather than oversized boulder-scale gravel, and layers ridged multi-octave
        harmonics so peaks read as eroded rock/alpine ridges rather than smooth domes.
        """
        x0, y0, _ = mins
        x1, y1, _ = maxs
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        rx, ry = max(1e-3, (x1 - x0) * 0.5), max(1e-3, (y1 - y0) * 0.5)

        def _craggy_ridge(x: float, y: float) -> float:
            nx_u = (x - cx) / rx
            ny_u = (y - cy) / ry
            # Asymmetric ridge spine with secondary shoulder peaks & ridged-noise crags
            env = max(0.0, 1.0 - nx_u * nx_u) * max(0.0, 1.0 - ny_u * ny_u)
            if env <= 0.0:
                return 0.0
            spine = 1.0 - abs(math.sin(nx_u * 2.1 + seed * 1.3 + 0.35 * math.cos(ny_u * 2.4)))
            oct1 = 0.55 + 0.45 * (spine ** 1.35)
            oct2 = 0.18 * (1.0 - abs(math.sin(nx_u * 4.7 - ny_u * 3.1 + seed * 2.7)))
            oct3 = 0.10 * math.cos(nx_u * 8.3 + ny_u * 6.9 + seed * 4.1)
            return max(0.0, peak_height * (env ** 0.65) * max(0.12, oct1 + oct2 + oct3))

        return self.add_displacement_sheet(
            mins,
            maxs,
            material,
            nx=nx,
            ny=ny,
            height_fn=height_fn if height_fn is not None else _craggy_ridge,
            alpha_fn=alpha_fn,
            feather_edges=True,
            feather_width=0.14,
            power=power,
            face="top",
            texture_scale=texture_scale,
            lightmapscale=32,
            label=label,
        )

    def add_overlay(
        self,
        material: str,
        origin: Vec3,
        *,
        basis_u: Vec3 = (1.0, 0.0, 0.0),
        basis_v: Vec3 = (0.0, 1.0, 0.0),
        basis_normal: Vec3 = (0.0, 0.0, 1.0),
        half_u: float = 64.0,
        half_v: float = 64.0,
        target_sides: Sequence[Side] | None = None,
        target_brushes: Sequence[Brush] | None = None,
        render_order: int = 0,
        max_bind_dist: float = 4.0,
        min_coverage: float = 0.60,
        strict: bool = False,
    ) -> Entity:
        """Place an upright `info_overlay` decal bound to coplanar overlapping world brush faces.

        Uses Source's upright V orientation (`StartV=1, EndV=0`), enforces a right-handed
        `(basis_u, basis_v, basis_normal)` frame so wall signs/arrows are never mirrored,
        restricts bound faces to a single consistent plane, and (when `strict=True`) enforces
        actual 2D `(U, V)` union coverage >= `min_coverage` (default 60%).
        """
        n_len = math.sqrt(sum(c * c for c in basis_normal)) or 1.0
        bn = (basis_normal[0] / n_len, basis_normal[1] / n_len, basis_normal[2] / n_len)
        u_len = math.sqrt(sum(c * c for c in basis_u)) or 1.0
        bu = (basis_u[0] / u_len, basis_u[1] / u_len, basis_u[2] / u_len)
        v_len = math.sqrt(sum(c * c for c in basis_v)) or 1.0
        bv = (basis_v[0] / v_len, basis_v[1] / v_len, basis_v[2] / v_len)

        # Enforce right-handed (bu x bv) . bn >= 0 so text & arrows are never mirrored
        cx = bu[1] * bv[2] - bu[2] * bv[1]
        cy = bu[2] * bv[0] - bu[0] * bv[2]
        cz = bu[0] * bv[1] - bu[1] * bv[0]
        if cx * bn[0] + cy * bn[1] + cz * bn[2] < 0.0:
            bu = (-bu[0], -bu[1], -bu[2])

        def _side_polygon_3d(br: Brush, target_side: Side) -> list[Vec3]:
            sn = plane_outward_normal(target_side.p1, target_side.p2, target_side.p3)
            sn_len = math.sqrt(sn[0] * sn[0] + sn[1] * sn[1] + sn[2] * sn[2])
            if sn_len < 1e-6:
                return []
            nx, ny, nz = sn[0] / sn_len, sn[1] / sn_len, sn[2] / sn_len
            # Build orthonormal basis (t1, t2) on the side plane
            ref = (1.0, 0.0, 0.0) if abs(nx) < 0.9 else (0.0, 1.0, 0.0)
            t1x = ny * ref[2] - nz * ref[1]
            t1y = nz * ref[0] - nx * ref[2]
            t1z = nx * ref[1] - ny * ref[0]
            t1_len = math.sqrt(t1x * t1x + t1y * t1y + t1z * t1z) or 1.0
            t1 = (t1x / t1_len, t1y / t1_len, t1z / t1_len)
            t2 = (
                ny * t1[2] - nz * t1[1],
                nz * t1[0] - nx * t1[2],
                nx * t1[1] - ny * t1[0],
            )
            r = 65536.0
            p0 = target_side.p1
            poly: list[Vec3] = [
                (p0[0] + r * (t1[0] + t2[0]), p0[1] + r * (t1[1] + t2[1]), p0[2] + r * (t1[2] + t2[2])),
                (p0[0] + r * (-t1[0] + t2[0]), p0[1] + r * (-t1[1] + t2[1]), p0[2] + r * (-t1[2] + t2[2])),
                (p0[0] + r * (-t1[0] - t2[0]), p0[1] + r * (-t1[1] - t2[1]), p0[2] + r * (-t1[2] - t2[2])),
                (p0[0] + r * (t1[0] - t2[0]), p0[1] + r * (t1[1] - t2[1]), p0[2] + r * (t1[2] - t2[2])),
            ]
            for other in br.sides:
                if other is target_side:
                    continue
                on = plane_outward_normal(other.p1, other.p2, other.p3)
                on_len = math.sqrt(on[0] * on[0] + on[1] * on[1] + on[2] * on[2])
                if on_len < 1e-6:
                    continue
                onx, ony, onz = on[0] / on_len, on[1] / on_len, on[2] / on_len
                od = other.p1[0] * onx + other.p1[1] * ony + other.p1[2] * onz
                clipped: list[Vec3] = []
                n_pts = len(poly)
                if n_pts == 0:
                    return []
                for i in range(n_pts):
                    a = poly[i]
                    b = poly[(i + 1) % n_pts]
                    da = a[0] * onx + a[1] * ony + a[2] * onz - od
                    db = b[0] * onx + b[1] * ony + b[2] * onz - od
                    a_in = da <= 1e-3
                    b_in = db <= 1e-3
                    if a_in:
                        clipped.append(a)
                    if a_in != b_in and abs(da - db) > 1e-9:
                        t = da / (da - db)
                        clipped.append((
                            a[0] + t * (b[0] - a[0]),
                            a[1] + t * (b[1] - a[1]),
                            a[2] + t * (b[2] - a[2]),
                        ))
                poly = clipped
                if len(poly) < 3:
                    return []
            return poly

        def _clip_poly_2d_box(poly2: list[tuple[float, float]]) -> list[tuple[float, float]]:
            # Clip 2D convex polygon against [-half_u, half_u] x [-half_v, half_v]
            planes = (
                (1.0, 0.0, -half_u),   # u >= -half_u  -> -u - half_u <= 0
                (-1.0, 0.0, -half_u),  # u <= half_u   ->  u - half_u <= 0
                (0.0, 1.0, -half_v),   # v >= -half_v
                (0.0, -1.0, -half_v),  # v <= half_v
            )
            cur = poly2
            for ax, ay, lim in planes:
                if len(cur) < 3:
                    return []
                nxt: list[tuple[float, float]] = []
                m = len(cur)
                for i in range(m):
                    p = cur[i]
                    q = cur[(i + 1) % m]
                    dp = p[0] * ax + p[1] * ay - lim
                    dq = q[0] * ax + q[1] * ay - lim
                    p_in = dp >= -1e-6
                    q_in = dq >= -1e-6
                    if p_in:
                        nxt.append(p)
                    if p_in != q_in and abs(dp - dq) > 1e-9:
                        t = dp / (dp - dq)
                        nxt.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
                cur = nxt
            return cur

        def _poly2_area(poly2: list[tuple[float, float]]) -> float:
            if len(poly2) < 3:
                return 0.0
            acc = 0.0
            m = len(poly2)
            for i in range(m):
                x0, y0 = poly2[i]
                x1, y1 = poly2[(i + 1) % m]
                acc += x0 * y1 - x1 * y0
            return abs(acc) * 0.5

        def _point_in_poly2(u: float, v: float, poly2: list[tuple[float, float]]) -> bool:
            m = len(poly2)
            if m < 3:
                return False
            pos = neg = False
            for i in range(m):
                x0, y0 = poly2[i]
                x1, y1 = poly2[(i + 1) % m]
                cross = (x1 - x0) * (v - y0) - (y1 - y0) * (u - x0)
                if cross > 1e-6:
                    pos = True
                elif cross < -1e-6:
                    neg = True
                if pos and neg:
                    return False
            return True

        def _poly_union_coverage(polys: Sequence[list[tuple[float, float]]]) -> float:
            if not polys:
                return 0.0
            overlay_area = max(1e-6, (2.0 * half_u) * (2.0 * half_v))
            if len(polys) == 1:
                return min(1.0, _poly2_area(polys[0]) / overlay_area)
            # Stratified 16x16 midpoint sampling handles arbitrary overlapping convex polygons
            n_grid = 16
            covered = 0
            for iu in range(n_grid):
                u = -half_u + (iu + 0.5) * (2.0 * half_u / n_grid)
                for iv in range(n_grid):
                    v = -half_v + (iv + 0.5) * (2.0 * half_v / n_grid)
                    if any(_point_in_poly2(u, v, poly) for poly in polys):
                        covered += 1
            return covered / float(n_grid * n_grid)

        ox, oy, oz = origin
        max_overlay_sides = 64  # Source OVERLAY_BSP_FACE_COUNT

        def _eval_side(
            br: Brush, s: Side, dist_limit: float
        ) -> tuple[float, float, Vec3, float, list[tuple[float, float]], Side] | None:
            if s.material.upper().startswith("TOOLS/"):
                return None
            sn = plane_outward_normal(s.p1, s.p2, s.p3)
            sn_len = math.sqrt(sn[0] * sn[0] + sn[1] * sn[1] + sn[2] * sn[2])
            if sn_len < 1e-5:
                return None
            snx, sny, snz = sn[0] / sn_len, sn[1] / sn_len, sn[2] / sn_len
            # Require near-parallel receiver normal (within ~10 deg) so flat overlays never bind sloped ramps
            if snx * bn[0] + sny * bn[1] + snz * bn[2] < 0.985:
                return None
            plane_d = s.p1[0] * snx + s.p1[1] * sny + s.p1[2] * snz
            dist = abs((ox - s.p1[0]) * snx + (oy - s.p1[1]) * sny + (oz - s.p1[2]) * snz)
            if dist > dist_limit:
                return None
            poly3 = _side_polygon_3d(br, s)
            if len(poly3) < 3:
                return None
            poly2 = [
                (
                    (p[0] - ox) * bu[0] + (p[1] - oy) * bu[1] + (p[2] - oz) * bu[2],
                    (p[0] - ox) * bv[0] + (p[1] - oy) * bv[1] + (p[2] - oz) * bv[2],
                )
                for p in poly3
            ]
            clipped2 = _clip_poly_2d_box(poly2)
            area = _poly2_area(clipped2)
            if area <= 1.0:
                return None
            return (area, dist, (snx, sny, snz), plane_d, clipped2, s)

        def _select_coplanar(
            hits: list[tuple[float, float, Vec3, float, list[tuple[float, float]], Side]],
        ) -> list[tuple[float, float, Vec3, float, list[tuple[float, float]], Side]]:
            if not hits:
                return []
            ref_n = hits[0][2]
            ref_d = hits[0][3]
            return [
                item for item in hits
                if (item[2][0] * ref_n[0] + item[2][1] * ref_n[1] + item[2][2] * ref_n[2]) >= 0.999
                and abs(item[3] - ref_d) <= 2.0
            ][:max_overlay_sides]

        matched_sides: list[Side] = []
        coverage = 0.0
        if target_sides is not None:
            side_owner: dict[int, Brush] = {}
            for br in self.vmf.world_brushes:
                for s in br.sides:
                    side_owner[id(s)] = br
            explicit_hits: list[tuple[float, float, Vec3, float, list[tuple[float, float]], Side]] = []
            unowned: list[Side] = []
            for s in target_sides:
                owner = side_owner.get(id(s))
                if owner is None:
                    unowned.append(s)
                    continue
                res = _eval_side(owner, s, max_bind_dist if strict else max(max_bind_dist, 8.0))
                if res is not None:
                    explicit_hits.append(res)
            if explicit_hits:
                explicit_hits.sort(key=lambda item: (-item[0], item[1]))
                coplanar = _select_coplanar(explicit_hits)
                matched_sides = [item[5] for item in coplanar]
                coverage = _poly_union_coverage([item[4] for item in coplanar])
            elif unowned and not strict:
                matched_sides = unowned
                coverage = 1.0
        else:
            candidates = list(target_brushes) if target_brushes is not None else list(self.vmf.world_brushes)

            def _find_overlapping(
                dist_limit: float,
            ) -> list[tuple[float, float, Vec3, float, list[tuple[float, float]], Side]]:
                hits: list[tuple[float, float, Vec3, float, list[tuple[float, float]], Side]] = []
                for br in candidates:
                    for s in br.sides:
                        res = _eval_side(br, s, dist_limit)
                        if res is not None:
                            hits.append(res)
                hits.sort(key=lambda item: (-item[0], item[1]))
                return hits

            ranked = _find_overlapping(max_bind_dist)
            if not ranked and not strict and max_bind_dist < 8.0:
                ranked = _find_overlapping(8.0)

            coplanar = _select_coplanar(ranked)
            matched_sides = [item[5] for item in coplanar]
            coverage = _poly_union_coverage([item[4] for item in coplanar])

        if strict and (not matched_sides or coverage < min_coverage):
            raise ValueError(
                f"add_overlay({material!r}, {origin}) failed strict coverage check: "
                f"matched={len(matched_sides)} faces, coverage={coverage:.1%} < {min_coverage:.0%} "
                f"(within {max_bind_dist} HU)."
            )

        ent = Entity(
            classname="info_overlay",
            properties={
                "origin": _fmt_vec3(origin),
                "BasisOrigin": _fmt_vec3(origin),
                "BasisNormal": _fmt_vec3(bn),
                "BasisU": _fmt_vec3(bu),
                "BasisV": _fmt_vec3(bv),
                "StartU": "0",
                "EndU": "1",
                "StartV": "1",
                "EndV": "0",
                "uv0": _fmt_vec3((-half_u, -half_v, 0.0)),
                "uv1": _fmt_vec3((-half_u, half_v, 0.0)),
                "uv2": _fmt_vec3((half_u, half_v, 0.0)),
                "uv3": _fmt_vec3((half_u, -half_v, 0.0)),
                "material": material,
                "RenderOrder": str(render_order),
                "fademindist": "-1",
                "fademaxdist": "0",
            },
            side_refs=matched_sides,
        )
        return self.vmf.add_entity(ent)

    def add_3d_skybox(
        self,
        camera_origin: Vec3 = (0.0, 0.0, -4096.0),
        *,
        scale: int = 16,
        fog_color: str = "185 198 214",
        fog_start: float = 1200.0,
        fog_end: float = 8500.0,
        fog_maxdensity: float = 0.95,
        box_half_xy: float = 1024.0,
        box_z_min: float = -256.0,
        box_z_max: float = 768.0,
        floor_material: str = "TOOLS/TOOLSSKYBOX",
    ) -> Entity:
        """Create a sealed remote 3D skybox chamber with a `sky_camera` (`1/scale` world ratio)."""
        cx, cy, cz = camera_origin
        self.add_skybox_shell(
            (cx - box_half_xy, cy - box_half_xy, cz + box_z_min),
            (cx + box_half_xy, cy + box_half_xy, cz + box_z_max),
            floor_material=floor_material,
            wall_material="TOOLS/TOOLSSKYBOX",
            ceiling_material="TOOLS/TOOLSSKYBOX",
        )
        cam = Entity(
            classname="sky_camera",
            properties={
                "origin": _fmt_vec3(camera_origin),
                "scale": str(scale),
                "fogenable": "1",
                "fogblend": "0",
                "fogcolor": fog_color,
                "fogcolor2": fog_color,
                "fogdir": "1 0 0",
                "fogstart": _fmt_num(fog_start),
                "fogend": _fmt_num(fog_end),
                "fogmaxdensity": _fmt_num(fog_maxdensity),
                "use_angles": "0",
            },
        )
        return self.vmf.add_entity(cam)

    def add_tonemap_controller(
        self,
        origin: Vec3 = (0.0, 0.0, 288.0),
        *,
        name: str = "tonemap_global",
        auto_exposure_min: float = 0.65,
        auto_exposure_max: float = 1.05,
        bloom_scale: float = 0.30,
    ) -> Entity:
        """Add an `env_tonemap_controller` + `logic_auto` configuring Valve HDR exposure & bloom."""
        ctrl = self.vmf.add_entity(
            Entity(
                classname="env_tonemap_controller",
                properties={"targetname": name, "origin": _fmt_vec3(origin)},
            )
        )
        auto = Entity(
            classname="logic_auto",
            properties={"origin": _fmt_vec3((origin[0] + 16.0, origin[1], origin[2])), "spawnflags": "1"},
        )
        auto.add_connection("OnMapSpawn", name, "SetAutoExposureMin", _fmt_num(auto_exposure_min))
        auto.add_connection("OnMapSpawn", name, "SetAutoExposureMax", _fmt_num(auto_exposure_max))
        auto.add_connection("OnMapSpawn", name, "SetBloomScale", _fmt_num(bloom_scale))
        self.vmf.add_entity(auto)
        return ctrl

    def add_rope(
        self,
        start: Vec3,
        end: Vec3,
        *,
        slack: float = 96.0,
        width: float = 2.0,
        material: str = "cable/cable.vmt",
        subdiv: int = 2,
    ) -> tuple[Entity, Entity]:
        """Add a hanging cable (`move_rope` -> `keyframe_rope`) between `start` and `end`."""
        start_name = self._next_name("rope_start")
        end_name = self._next_name("rope_end")
        r_start = self.vmf.add_entity(
            Entity(
                classname="move_rope",
                properties={
                    "targetname": start_name,
                    "origin": _fmt_vec3(start),
                    "NextKey": end_name,
                    "Slack": _fmt_num(slack),
                    "Width": _fmt_num(width),
                    "Subdiv": str(subdiv),
                    "RopeMaterial": material,
                    "TextureScale": "1",
                    "PositionInterpolator": "2",
                    "MoveSpeed": "64",
                },
            )
        )
        r_end = self.vmf.add_entity(
            Entity(
                classname="keyframe_rope",
                properties={
                    "targetname": end_name,
                    "origin": _fmt_vec3(end),
                    "Slack": _fmt_num(slack),
                    "Width": _fmt_num(width),
                    "Subdiv": str(subdiv),
                    "RopeMaterial": material,
                    "TextureScale": "1",
                },
            )
        )
        return r_start, r_end

    def add_light_glow(
        self,
        origin: Vec3,
        *,
        color: str = "255 220 165",
        scale: float = 0.35,
        renderamt: int = 135,
        model: str = "sprites/light_glow03.vmt",
    ) -> Entity:
        """Add a soft additive `env_sprite` halo at a light fixture."""
        return self.vmf.add_entity(
            Entity(
                classname="env_sprite",
                properties={
                    "origin": _fmt_vec3(origin),
                    "model": model,
                    "rendermode": "9",
                    "renderfx": "0",
                    "renderamt": str(renderamt),
                    "rendercolor": color,
                    "scale": _fmt_num(scale),
                    "GlowProxySize": "8",
                    "HDRColorScale": "0.7",
                    "spawnflags": "1",
                },
            )
        )

    def build(self) -> VMFMap:
        return self.vmf


class _MapSource(importlib.machinery.SourceFileLoader):
    """Read source even for a same-size edit within the .pyc timestamp granularity."""

    def get_code(self, fullname):
        return self.source_to_code(self.get_data(self.path), self.path)


class _MapParts:
    def __init__(self, namespace):
        self.prefix = namespace + "."

    def find_spec(self, fullname, path, target=None):
        if not fullname.startswith(self.prefix):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec and isinstance(spec.loader, importlib.machinery.SourceFileLoader):
            spec.loader = _MapSource(fullname, spec.origin)
        return spec


def load_map_script(script_path: str | Path) -> VMFMap:
    """Load a Python map script and invoke its required `build() -> VMFMap` entry point."""
    path = Path(script_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Map script not found: {path}")

    # Load each map as a private package. A map may import .<name>_parts
    # without adding the user's map directory to the process search path.
    from uuid import uuid4

    module_name = f"tf2_forge_user_map_{uuid4().hex}"
    spec = importlib.util.spec_from_file_location(
        module_name, path, loader=_MapSource(module_name, str(path)), submodule_search_locations=[str(path.parent)]
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load Python module from: {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    parts = _MapParts(module_name)
    sys.meta_path.insert(0, parts)
    try:
        spec.loader.exec_module(module)

        build_fn = getattr(module, "build", None)
        if not callable(build_fn):
            raise ValueError(
                f"Map script {path.name} must define a callable `build() -> VMFMap` entry point."
            )

        result = build_fn()
    finally:
        sys.meta_path.remove(parts)
        for key in tuple(sys.modules):
            if key == module_name or key.startswith(module_name + "."):
                sys.modules.pop(key, None)
    if isinstance(result, MapBuilder):
        return result.build()
    if isinstance(result, VMFMap):
        return result
    raise TypeError(
        f"{path.name}: build() returned {type(result).__name__}, expected VMFMap or MapBuilder."
    )
