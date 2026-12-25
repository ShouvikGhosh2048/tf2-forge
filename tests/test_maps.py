"""Unit tests for VMF geometry, MapBuilder prefabs, validation, compiler, and reload safety."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from tf2_forge.assets import AssetCatalog
from tf2_forge.cli import main as cli_main
from tf2_forge.config import TF2Install
from tf2_forge.maps.builder import MapBuilder, load_map_script
from tf2_forge.maps.compiler import (
    _prepare_clean_build_dir,
    compile_map,
    parse_lin_pointfile,
    safe_install_bsp,
)
from tf2_forge.maps.validate import validate_vmf_assets, validate_vmf_structure
from tf2_forge.maps.vmf import Brush, Entity, Side, VMFMap, _dot, _fmt_num, plane_outward_normal
from tf2_forge.server.launcher import launch_or_reload_map
from tf2_forge.vpk import VPK_INLINE_ARCHIVE
from tests.test_vpk import _build_vpk_dir


class TestVMFGeometryAndValidation(unittest.TestCase):
    def test_asymmetric_wedges_have_outward_normals_and_pass_validation(self) -> None:
        """Verify all 4 ramp orientations with asymmetric dimensions have outward winding."""
        for direction in ("+x", "-x", "+y", "-y"):
            with self.subTest(direction=direction):
                m = MapBuilder()
                m.add_skybox_shell((-256, -256, 0), (256, 256, 256))
                m.add_sun()
                m.add_team_spawn("red", (-128, 0, 16))
                # Deliberately asymmetric box extents (110 x 170 x 73)
                wedge = m.add_ramp((-40, -65, 0), (70, 105, 73), ascend_toward=direction)
                self.assertEqual(len(wedge.sides), 5)

                diags = validate_vmf_structure(m.build())
                errors = [d for d in diags if d.severity == "error"]
                self.assertEqual(errors, [], f"Unexpected errors for wedge {direction}: {errors}")

                # Confirm every face normal points strictly outward from a known interior point
                if direction == "+x":
                    interior = (45.0, 20.0, 18.0)
                elif direction == "-x":
                    interior = (-15.0, 20.0, 18.0)
                elif direction == "+y":
                    interior = (15.0, 65.0, 18.0)
                else:
                    interior = (15.0, -25.0, 18.0)

                for side in wedge.sides:
                    n = plane_outward_normal(side.p1, side.p2, side.p3)
                    rel = (side.p1[0] - interior[0], side.p1[1] - interior[1], side.p1[2] - interior[2])
                    self.assertGreater(_dot(n, rel), 0.0)

    def test_koth_prefab_preserves_ordered_duplicate_connections(self) -> None:
        m = MapBuilder()
        m.add_skybox_shell((-512, -512, 0), (512, 512, 512))
        m.add_sun()
        m.add_spawn_room("red", (-448, -128, 0), (-256, 128, 192), exit_face="+x")
        m.add_spawn_room("blu", (256, -128, 0), (448, 128, 192), exit_face="-x")
        m.add_koth_logic((0, 0, 0))

        vmf = m.build()
        diags = validate_vmf_structure(vmf)
        self.assertEqual([d for d in diags if d.severity == "error"], [])

        text = vmf.to_vmf_text()
        self.assertEqual(text.count('"OnCapTeam1"'), 4)
        self.assertEqual(text.count('"OnCapTeam2"'), 4)
        self.assertIn('"tf_gamerules,SetRedKothClockActive,,0,-1"', text)
        self.assertIn('"tf_gamerules,SetBlueKothClockActive,,0,-1"', text)
        self.assertIn('"associatedmodel" "prop_resupply_red_1"', text)
        self.assertIn('"associatedmodel" "prop_resupply_blu_1"', text)

    def test_structural_validator_catches_broken_links_and_inverted_faces(self) -> None:
        vmf = VMFMap()
        # Inverted side + broken resupply link
        bad_box = Brush.box((0, 0, 0), (64, 64, 64))
        bad_box.sides[0] = Side(
            p1=bad_box.sides[0].p1,
            p2=bad_box.sides[0].p3,  # swapped -> inward!
            p3=bad_box.sides[0].p2,
            material=bad_box.sides[0].material,
        )
        vmf.add_world_brush(bad_box)
        vmf.add_entity(Entity(classname="func_regenerate", properties={"associatedmodel": "missing_locker"}))
        vmf.add_entity(Entity(classname="trigger_capture_area", properties={"area_cap_point": "missing_cp"}))
        vmf.add_entity(Entity(classname="info_player_teamspawn", properties={"origin": "500 0 16", "TeamNum": "2"}))

        codes = {d.code for d in validate_vmf_structure(vmf)}
        self.assertIn("VMF_INVERTED_FACE", codes)
        self.assertIn("TF2_BROKEN_RESUPPLY_LINK", codes)
        self.assertIn("TF2_BROKEN_CAP_LINK", codes)
        self.assertIn("VMF_ENTITY_OUTSIDE_WORLD", codes)

    def test_asset_validator_expands_six_skybox_faces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "TF2"
            tf_dir = root / "tf"
            tf_dir.mkdir(parents=True)
            # Include only 5 of 6 skybox faces + 1 real material
            vpk_bytes, _ = _build_vpk_dir(
                [
                    ("vmt", "materials/skybox", "sky_testup", b"", b'"UnlitGeneric" {}', VPK_INLINE_ARCHIVE, 1),
                    ("vmt", "materials/skybox", "sky_testdn", b"", b'"UnlitGeneric" {}', VPK_INLINE_ARCHIVE, 2),
                    ("vmt", "materials/skybox", "sky_testlf", b"", b'"UnlitGeneric" {}', VPK_INLINE_ARCHIVE, 3),
                    ("vmt", "materials/skybox", "sky_testrt", b"", b'"UnlitGeneric" {}', VPK_INLINE_ARCHIVE, 4),
                    ("vmt", "materials/skybox", "sky_testft", b"", b'"UnlitGeneric" {}', VPK_INLINE_ARCHIVE, 5),
                    ("vmt", "materials/concrete", "floor", b"", b'"LightmappedGeneric" {}', VPK_INLINE_ARCHIVE, 6),
                ]
            )
            (tf_dir / "tf2_misc_dir.vpk").write_bytes(vpk_bytes)
            catalog = AssetCatalog.from_install(TF2Install(root=root), include_hl2=False, include_custom=False)

            m = MapBuilder(skyname="sky_test")
            m.add_box((0, 0, 0), (64, 64, 64), material="concrete/floor")
            m.add_box((64, 0, 0), (128, 64, 64), material="concrete/does_not_exist")
            m.add_prop("models/missing/prop.mdl", (32, 32, 64))

            diags = validate_vmf_assets(m.build(), catalog)
            codes = [d.code for d in diags]
            self.assertIn("ASSET_MISSING_SKYBOX", codes)
            self.assertEqual(codes.count("ASSET_NOT_IN_CATALOG"), 2)

    def test_clean_build_dir_wipes_stale_artifacts_and_lin_parser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stale_dir = root / "test_map"
            stale_dir.mkdir()
            (stale_dir / "test_map.bsp").write_bytes(b"STALE_BSP")
            lin = stale_dir / "test_map.lin"
            lin.write_text("12.5 -34.0 64.0\n128.0 0.0 96.25\n", encoding="utf-8")

            pts = parse_lin_pointfile(lin)
            self.assertEqual(pts, [(12.5, -34.0, 64.0), (128.0, 0.0, 96.25)])

            fresh = _prepare_clean_build_dir(root, "test_map")
            self.assertTrue(fresh.is_dir())
            self.assertEqual(list(fresh.iterdir()), [])

    def test_compile_refuses_source_inside_clean_build_dir_without_deleting_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tf_root = root / "TF2"
            (tf_root / "tf").mkdir(parents=True)
            build_root = root / "build"
            map_dir = build_root / "my_map"
            map_dir.mkdir(parents=True)
            vmf_in_build = map_dir / "my_map.vmf"
            vmf_in_build.write_text("world\n{\n}\n", encoding="utf-8")

            with self.assertRaises(ValueError):
                compile_map(vmf_in_build, TF2Install(root=tf_root), build_root=build_root)
            self.assertTrue(vmf_in_build.is_file())
            self.assertEqual(vmf_in_build.read_text(encoding="utf-8"), "world\n{\n}\n")

    def test_cli_maps_validate_rejects_raw_vmf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_vmf = Path(tmp) / "empty.vmf"
            raw_vmf.write_text("", encoding="utf-8")
            buf = StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["maps", "validate", str(raw_vmf), "--json"])
            self.assertEqual(rc, 1)
            payload = json.loads(buf.getvalue())
            self.assertFalse(payload["ok"])
            self.assertEqual(payload["error"]["code"], "ValueError")

    def test_launcher_defaults_to_windowed_steam_applaunch_and_supports_fullscreen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            steam_root = Path(tmp) / "Steam"
            tf2_root = steam_root / "steamapps" / "common" / "Team Fortress 2"
            (tf2_root / "tf" / "maps").mkdir(parents=True)
            (steam_root / "steam.exe").write_bytes(b"")
            (tf2_root / "tf_win64.exe").write_bytes(b"")
            (tf2_root / "tf" / "maps" / "demo_map.bsp").write_bytes(b"VBSP")
            install = TF2Install(root=tf2_root)

            with patch("tf2_forge.server.launcher.is_tf2_running", return_value=False), patch(
                "tf2_forge.server.launcher._set_tf2_window_border"
            ) as mock_border, patch("tf2_forge.server.launcher.subprocess.Popen") as mock_popen:
                res_win = launch_or_reload_map(install, "demo_map")
                self.assertTrue(res_win.ok)
                self.assertEqual(res_win.mode, "launched")
                mock_border.assert_called_once_with(bordered=True)
                self.assertIn("-applaunch", res_win.command)
                self.assertIn("-windowed", res_win.command)
                self.assertNotIn("-noborder", res_win.command)
                self.assertIn("1280", res_win.command)
                self.assertIn("720", res_win.command)

                res_fs = launch_or_reload_map(install, "demo_map", windowed=False)
                self.assertIn("-fullscreen", res_fs.command)
                self.assertNotIn("-windowed", res_fs.command)
                self.assertEqual(mock_popen.call_count, 2)

    def test_safe_install_bsp_preserves_existing_on_lock_and_retries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "new.bsp"
            dest = root / "installed.bsp"
            src.write_bytes(b"NEW_VERSION")
            dest.write_bytes(b"OLD_VERSION")

            # Persistent lock preserves OLD_VERSION and raises PermissionError
            with patch("tf2_forge.maps.compiler.os.replace", side_effect=PermissionError("locked")):
                with self.assertRaises(PermissionError):
                    safe_install_bsp(src, dest, retries=2, retry_delay=0.01)
            self.assertEqual(dest.read_bytes(), b"OLD_VERSION")
            self.assertFalse(dest.with_name("installed.bsp.forge_tmp").exists())

            # Transient lock succeeds on retry
            real_replace = __import__("os").replace
            calls = {"n": 0}

            def _flaky_replace(a: Path, b: Path) -> None:
                calls["n"] += 1
                if calls["n"] == 1:
                    raise PermissionError("busy once")
                real_replace(a, b)

            with patch("tf2_forge.maps.compiler.os.replace", side_effect=_flaky_replace):
                safe_install_bsp(src, dest, retries=3, retry_delay=0.01)
            self.assertEqual(dest.read_bytes(), b"NEW_VERSION")

    def test_starter_map_scripts_load_cleanly_and_cli_json_errors(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        for name in (
            "forge_sandbox.py",
            "koth_forge_arena.py",
            "pl_frontier_odyssey.py",
            "pl_pinecrest_sluice.py",
        ):
            vmf = load_map_script(repo_root / "maps" / name)
            errors = [d for d in validate_vmf_structure(vmf) if d.severity == "error"]
            self.assertEqual(errors, [], f"{name} had structural errors: {errors}")

    def test_payload_prefab_wires_five_checkpoints_and_lilchewchew(self) -> None:
        m = MapBuilder()
        m.add_skybox_shell((-1024, -1024, 0), (1024, 1024, 512))
        m.add_sun()
        m.add_team_spawn("blu", (-800, 0, 16))
        m.add_team_spawn("red", (800, 0, 16))
        pts = [(-600, 0, 0), (-300, 0, 0), (0, 0, 0), (300, 0, 0), (600, 0, 0), (600, 300, 0)]
        cps = [(1, "A"), (2, "B"), (3, "C"), (4, "D"), (5, "E")]
        info = m.add_payload_system(pts, cps, cart_style="lilchewchew")
        self.assertEqual(len(info["checkpoints"]), 5)
        vmf = m.build()
        self.assertEqual([d for d in validate_vmf_structure(vmf) if d.severity == "error"], [])
        text = vmf.to_vmf_text()
        self.assertIn("models/lilchewchew/lilchewchew_v3.mdl", text)
        self.assertIn('"targetname" "pl_flatbed"', text)
        self.assertIn("models/props_2fort/trainwheel001.mdl", text)
        self.assertIn("models/props_mining/track_straight_", text)
        self.assertIn("models/props_mining/track_arc_90degree_128.mdl", text)
        self.assertIn('"classname" "tf_glow"', text)
        self.assertIn('"classname" "point_spotlight"', text)
        self.assertIn('"linked_cp_5" "pl_cp_5"', text)
        # Turn at (600, 0, 0) -> (600, 300, 0) is smoothed into a 5-point Bezier arc (6 -> 10 nodes)
        self.assertIn('"linked_pathtrack_5" "pl_path_10"', text)
        self.assertIn('"team_previouspoint_3_0" "pl_cp_4"', text)
        self.assertIn('"OnCapTeam2" "pl_cap_area,SetControlPoint,pl_cp_2,0.05,-1"', text)
        # Articulated Lil' Chew Chew rollback guards stop both cars at start & every capped CP
        self.assertIn('"targetname" "pl_rollback_stop"', text)
        self.assertIn('"targetname" "pl_cp_0_guard"', text)
        self.assertIn('"targetname" "pl_cp_4_guard"', text)
        self.assertIn('"targetname" "pl_cp_4_train_filter"', text)

        # Broken watcher link is caught statically
        vmf.add_entity(Entity(classname="team_train_watcher", properties={"train": "missing_train", "start_node": "x", "goal_node": "y"}))
        codes = {d.code for d in validate_vmf_structure(vmf)}
        self.assertIn("TF2_BROKEN_PAYLOAD_LINK", codes)

        # Spawn room aligns spawn points within narrow exit openings, adds sliding team door, and respects start_disabled
        m_narrow = MapBuilder()
        m_narrow.add_skybox_shell((-512, -512, 0), (512, 512, 512))
        m_narrow.add_sun()
        room_info = m_narrow.add_spawn_room(
            "blu", (-448, -256, 0), (-192, 256, 192),
            exit_face="+x", exit_width=192, spawn_count=4,
            include_door=True, start_disabled=True, name_prefix="blu_fwd_test",
        )
        vmf_narrow = m_narrow.build()
        spawn_ys = [float(e.properties["origin"].split()[1]) for e in vmf_narrow.entities if e.classname == "info_player_teamspawn"]
        self.assertEqual(len(spawn_ys), 4)
        self.assertGreaterEqual(min(spawn_ys), -48.0)
        self.assertLessEqual(max(spawn_ys), 48.0)
        self.assertEqual(room_info["spawns"], "blu_fwd_test_spawns")
        self.assertEqual(room_info["door"], "blu_fwd_test_door")
        narrow_text = vmf_narrow.to_vmf_text()
        self.assertIn('"classname" "func_door"', narrow_text)
        self.assertIn('"classname" "filter_activator_tfteam"', narrow_text)
        self.assertIn('"targetname" "blu_fwd_test_door_trigger"', narrow_text)

        # Spawn point embedded inside a solid world brush is caught statically
        m_stuck = MapBuilder()
        m_stuck.add_skybox_shell((-512, -512, 0), (512, 512, 512))
        m_stuck.add_sun()
        m_stuck.add_box((-512, -512, 0), (-300, 512, 256), "NATURE/ROCKWALL001", label="blocking_cliff")
        m_stuck.add_team_spawn("blu", (-350, 0, 16))
        stuck_codes = {d.code for d in validate_vmf_structure(m_stuck.build())}
        self.assertIn("VMF_SPAWN_INSIDE_BRUSH", stuck_codes)

        # Verify CLI emits a single valid JSON object on stdout even on error
        buf = StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["maps", "validate", "maps/nonexistent_map.py", "--json"])
        self.assertEqual(rc, 1)
        payload = json.loads(buf.getvalue())
        self.assertFalse(payload["ok"])
        self.assertIn("error", payload)

    def test_vmf_formatting_and_duplicate_id_guard(self) -> None:
        self.assertEqual(_fmt_num(-1e-5), "0")
        self.assertEqual(_fmt_num(-0.00004), "0")
        self.assertEqual(_fmt_num(-0.0001), "-0.0001")

        vmf = VMFMap()
        vmf.world_properties["id"] = "999"
        vmf.add_world_brush(Brush.box((0, 0, 0), (64, 64, 64)))
        vmf.add_entity(Entity(classname="info_target", properties={"id": "777", "origin": "32 32 32"}))
        text = vmf.to_vmf_text()
        self.assertNotIn('"id" "999"', text)
        self.assertNotIn('"id" "777"', text)

    def test_builder_edge_cases_railbed_wall_opening_spawn_and_dataclass_loader(self) -> None:
        # 1. Flat railbed respects skip_segments; short 3D rail segments center on midpoint
        m = MapBuilder()
        flat = m.add_track_railbed(
            [(0, 0, 0), (256, 0, 0), (512, 0, 0)],
            use_3d_rails=False,
            skip_segments={0},
        )
        self.assertEqual(len(flat), 1)
        self.assertEqual(flat[0].label, "track_seg_1")

        m3d = MapBuilder()
        m3d.add_track_railbed([(0, 0, 0), (24, 0, 0)], use_3d_rails=True)
        self.assertEqual(len(m3d.vmf.entities), 1)
        self.assertEqual(m3d.vmf.entities[0].properties["origin"], "12 0 2")

        # 2. Out-of-bounds opening_center stays within wall bounds
        m_wall = MapBuilder()
        wall_brushes = m_wall.add_wall_with_opening(
            (0, 0, 0), (256, 32, 128), axis="x", opening_center=-500, opening_width=64
        )
        self.assertEqual(len(wall_brushes), 1)
        xs = [pt[0] for side in wall_brushes[0].sides for pt in (side.p1, side.p2, side.p3)]
        self.assertEqual((min(xs), max(xs)), (0.0, 256.0))

        # 3. Full-width spawn room exit keeps corner pillars & narrow room centers spawns inside room
        m_room = MapBuilder()
        m_room.add_skybox_shell((-512, -512, 0), (512, 512, 512))
        m_room.add_sun()
        m_room.add_spawn_room(
            "red", (-200, -48, 0), (0, 48, 160), exit_face="+x", exit_width=128, spawn_count=2
        )
        vmf_room = m_room.build()
        self.assertEqual([d for d in validate_vmf_structure(vmf_room) if d.severity == "error"], [])
        spawn_ys = [
            float(e.properties["origin"].split()[1])
            for e in vmf_room.entities
            if e.classname == "info_player_teamspawn"
        ]
        self.assertEqual(spawn_ys, [0.0, 0.0])

        # 4. load_map_script supports @dataclass with future annotations
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "dc_map.py"
            script.write_text(
                "from __future__ import annotations\n"
                "from dataclasses import dataclass\n"
                "from tf2_forge.maps import MapBuilder, VMFMap\n"
                "@dataclass\n"
                "class Cfg:\n"
                "    size: int = 128\n"
                "def build() -> VMFMap:\n"
                "    c = Cfg()\n"
                "    m = MapBuilder()\n"
                "    m.add_skybox_shell((-c.size, -c.size, 0), (c.size, c.size, c.size))\n"
                "    return m.build()\n",
                encoding="utf-8",
            )
            loaded = load_map_script(script)
            self.assertEqual(len(loaded.world_brushes), 6)

    def test_compile_validates_suffix_and_profile_before_wiping_build_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tf_root = root / "TF2"
            (tf_root / "tf").mkdir(parents=True)
            build_root = root / "build"
            existing = build_root / "bad_input"
            existing.mkdir(parents=True)
            sentinel = existing / "keep.txt"
            sentinel.write_text("keep", encoding="utf-8")

            bad_src = root / "bad_input.txt"
            bad_src.write_text("not a map", encoding="utf-8")
            with self.assertRaises(ValueError):
                compile_map(bad_src, TF2Install(root=tf_root), build_root=build_root)
            self.assertTrue(sentinel.is_file())

            py_src = root / "bad_input.py"
            py_src.write_text("def build(): pass\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                compile_map(py_src, TF2Install(root=tf_root), build_root=build_root, profile="bogus")  # type: ignore[arg-type]
            self.assertTrue(sentinel.is_file())

    def test_rail_32_uses_local_x_axis_while_longer_rails_use_local_y(self) -> None:
        m = MapBuilder()
        # 288 HU horizontal segment along +X -> 256 (local Y) + 32 (local X)
        m.add_track_railbed([(0, 0, 0), (288, 0, 0)], use_3d_rails=True)
        # 32 HU sloped segment ascending at 14.036 deg along +Y (dy=32, dz=8)
        m.add_track_railbed([(0, 0, 0), (0, 32, 8)], use_3d_rails=True)
        props = [e for e in m.vmf.entities if e.classname == "prop_static"]
        self.assertEqual(len(props), 3)

        p256, p32_flat, p32_slope = props
        self.assertIn("track_straight_256.mdl", p256.properties["model"])
        self.assertEqual(p256.properties["angles"], "0 -90 0")

        self.assertIn("track_straight_32.mdl", p32_flat.properties["model"])
        self.assertEqual(p32_flat.properties["angles"], "0 0 0")

        self.assertIn("track_straight_32.mdl", p32_slope.properties["model"])
        pitch, yaw, roll = (float(v) for v in p32_slope.properties["angles"].split())
        self.assertAlmostEqual(yaw, 90.0, places=2)
        self.assertAlmostEqual(pitch, -14.036, places=2)
        self.assertAlmostEqual(roll, 0.0, places=2)

    def test_vertical_and_horizontal_displacement_sheets_match_vbsp_winding_and_seams(self) -> None:
        import math

        def h_asym(u: float, v: float) -> float:
            return 20.0 * math.sin(u * 0.015) + 3.0 * math.cos(v * 0.01) + 0.04 * u

        def a_asym(u: float, v: float) -> float:
            return max(0.0, min(255.0, 128.0 + 80.0 * math.sin(u * 0.012) + 25.0 * math.cos(v * 0.02)))

        cases = [
            ("top", (0.0, 0.0, -32.0), (512.0, 512.0, 0.0), 0, (0.0, 0.0, 1.0)),
            ("west", (400.0, 0.0, 0.0), (432.0, 512.0, 512.0), 2, (-1.0, 0.0, 0.0)),
            ("east", (-432.0, 0.0, 0.0), (-400.0, 512.0, 512.0), 3, (1.0, 0.0, 0.0)),
            ("north", (0.0, -432.0, 0.0), (512.0, -400.0, 512.0), 4, (0.0, 1.0, 0.0)),
            ("south", (0.0, 400.0, 0.0), (512.0, 432.0, 512.0), 5, (0.0, -1.0, 0.0)),
        ]
        for face, mins, maxs, side_idx, out_n in cases:
            with self.subTest(face=face):
                m = MapBuilder()
                brushes = m.add_displacement_sheet(
                    mins,
                    maxs,
                    "NATURE/ROCKWALL001",
                    nx=2,
                    ny=2,
                    height_fn=h_asym,
                    alpha_fn=a_asym,
                    feather_edges=False,
                    power=2,
                    face=face,  # type: ignore[arg-type]
                )
                self.assertEqual(len(brushes), 4)
                # Reconstruct each patch's 4 corners in clockwise-outside VBSP face winding
                # starting from dispinfo.startposition, and check all paired edges match to 1e-4.
                edge_map: dict[tuple, tuple[list[tuple[float, float, float]], list[float]]] = {}
                paired = 0
                for br in brushes:
                    side = br.sides[side_idx]
                    disp = side.dispinfo
                    self.assertIsNotNone(disp)
                    assert disp is not None and disp.alphas is not None
                    # Extract box extents
                    pts = [pt for s in br.sides for pt in (s.p1, s.p2, s.p3)]
                    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
                    y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
                    z0, z1 = min(p[2] for p in pts), max(p[2] for p in pts)
                    # Clockwise-outside corners from startposition (r: 0->1, c: 0->3)
                    corners_by_face = {
                        "top":   [(x0, y0, z1), (x0, y1, z1), (x1, y1, z1), (x1, y0, z1)],
                        "west":  [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
                        "east":  [(x1, y1, z0), (x1, y0, z0), (x1, y0, z1), (x1, y1, z1)],
                        "north": [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
                        "south": [(x1, y0, z0), (x0, y0, z0), (x0, y0, z1), (x1, y0, z1)],
                    }
                    c0, c1, c2, c3 = corners_by_face[face]
                    self.assertEqual(disp.startposition, c0)
                    # Verify clockwise-outside winding: (c1-c0) x (c3-c0) aligns with -out_n
                    r_v = (c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2])
                    c_v = (c3[0] - c0[0], c3[1] - c0[1], c3[2] - c0[2])
                    cross = (
                        r_v[1] * c_v[2] - r_v[2] * c_v[1],
                        r_v[2] * c_v[0] - r_v[0] * c_v[2],
                        r_v[0] * c_v[1] - r_v[1] * c_v[0],
                    )
                    self.assertLess(_dot(cross, out_n), 0.0)

                    nv = (1 << disp.power) + 1
                    grid_p = []
                    for r in range(nv):
                        fr = r / (nv - 1)
                        row_p = []
                        for c in range(nv):
                            fc = c / (nv - 1)
                            bx = (1 - fr) * (1 - fc) * c0[0] + fr * (1 - fc) * c1[0] + fr * fc * c2[0] + (1 - fr) * fc * c3[0]
                            by = (1 - fr) * (1 - fc) * c0[1] + fr * (1 - fc) * c1[1] + fr * fc * c2[1] + (1 - fr) * fc * c3[1]
                            bz = (1 - fr) * (1 - fc) * c0[2] + fr * (1 - fc) * c1[2] + fr * fc * c2[2] + (1 - fr) * fc * c3[2]
                            n = disp.normals[r][c]
                            d = disp.distances[r][c]
                            row_p.append((bx + n[0] * d, by + n[1] * d, bz + n[2] * d))
                        grid_p.append(row_p)

                    patch_edges = [
                        (c0, c1, [grid_p[r][0] for r in range(nv)], [disp.alphas[r][0] for r in range(nv)]),
                        (c1, c2, [grid_p[nv - 1][c] for c in range(nv)], [disp.alphas[nv - 1][c] for c in range(nv)]),
                        (c2, c3, [grid_p[r][nv - 1] for r in range(nv - 1, -1, -1)], [disp.alphas[r][nv - 1] for r in range(nv - 1, -1, -1)]),
                        (c3, c0, [grid_p[0][c] for c in range(nv - 1, -1, -1)], [disp.alphas[0][c] for c in range(nv - 1, -1, -1)]),
                    ]
                    for a, b, plist, alist in patch_edges:
                        ka = (round(a[0], 1), round(a[1], 1), round(a[2], 1))
                        kb = (round(b[0], 1), round(b[1], 1), round(b[2], 1))
                        ekey = tuple(sorted((ka, kb)))
                        if ka > kb:
                            plist, alist = list(reversed(plist)), list(reversed(alist))
                        if ekey in edge_map:
                            paired += 1
                            op, oa = edge_map[ekey]
                            for p1, p2 in zip(plist, op):
                                self.assertLess(math.dist(p1, p2), 1e-4)
                            for a1, a2 in zip(alist, oa):
                                self.assertLess(abs(a1 - a2), 1e-4)
                        else:
                            edge_map[ekey] = (plist, alist)
                self.assertEqual(paired, 4)

    def test_strict_overlay_enforces_coverage_and_single_plane(self) -> None:
        m = MapBuilder()
        # Small 64x64 floor at Z=0 and a second offset floor at Z=2
        m.add_box((0, 0, -16), (64, 64, 0), material="CONCRETE/CONCRETEFLOOR001")
        m.add_box((64, 0, -16), (128, 64, 2.5), material="CONCRETE/CONCRETEFLOOR001")
        # Well-covered overlay on first floor passes
        ent = m.add_overlay(
            "OVERLAYS/NO_ENTRY",
            (32, 32, 0),
            basis_u=(1, 0, 0),
            basis_v=(0, 1, 0),
            basis_normal=(0, 0, 1),
            half_u=24,
            half_v=24,
            strict=True,
        )
        self.assertEqual(len(ent.side_refs), 1)
        # Under-covered overlay (only 25% overlaps the brush) raises ValueError
        with self.assertRaises(ValueError):
            m.add_overlay(
                "OVERLAYS/NO_ENTRY",
                (0, 0, 0),
                basis_u=(1, 0, 0),
                basis_v=(0, 1, 0),
                basis_normal=(0, 0, 1),
                half_u=64,
                half_v=64,
                strict=True,
            )

        # Sloped ramp face (~26.6 deg) must NOT bind to a flat upward floor overlay
        ramp = m.add_ramp((128, 0, 0), (256, 64, 64), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR001")
        with self.assertRaises(ValueError):
            m.add_overlay(
                "OVERLAYS/NO_ENTRY",
                (192, 32, 32),
                basis_u=(1, 0, 0),
                basis_v=(0, 1, 0),
                basis_normal=(0, 0, 1),
                half_u=24,
                half_v=24,
                strict=True,
            )

        # Explicit target_sides also validates coverage when strict=True
        top_side = m.vmf.world_brushes[0].sides[0]
        with self.assertRaises(ValueError):
            m.add_overlay(
                "OVERLAYS/NO_ENTRY",
                (0, 0, 0),
                basis_u=(1, 0, 0),
                basis_v=(0, 1, 0),
                basis_normal=(0, 0, 1),
                half_u=64,
                half_v=64,
                target_sides=[top_side],
                strict=True,
            )
        self.assertIsNotNone(ramp)

        # 4x4 tiled floor (16 faces) retains all 16 faces within Source's 64-face limit (both auto & explicit)
        m_tile = MapBuilder()
        tile_tops = []
        for ix in range(4):
            for iy in range(4):
                br = m_tile.add_box(
                    (ix * 32, iy * 32, -16),
                    ((ix + 1) * 32, (iy + 1) * 32, 0),
                    material="CONCRETE/CONCRETEFLOOR001",
                )
                tile_tops.append(br.sides[0])
        ent_auto = m_tile.add_overlay(
            "OVERLAYS/NO_ENTRY",
            (64, 64, 0),
            basis_u=(1, 0, 0),
            basis_v=(0, 1, 0),
            basis_normal=(0, 0, 1),
            half_u=64,
            half_v=64,
            strict=True,
        )
        self.assertEqual(len(ent_auto.side_refs), 16)
        ent_exp = m_tile.add_overlay(
            "OVERLAYS/NO_ENTRY",
            (64, 64, 0),
            basis_u=(1, 0, 0),
            basis_v=(0, 1, 0),
            basis_normal=(0, 0, 1),
            half_u=64,
            half_v=64,
            target_sides=tile_tops,
            strict=True,
        )
        self.assertEqual(len(ent_exp.side_refs), 16)

        # Flat floor meeting a gentle 64-HU ramp rising 8 HU (~7.1 deg) must bind ONLY the flat floor
        m_junc = MapBuilder()
        flat_br = m_junc.add_box((-64, -32, -16), (0, 32, 0), material="CONCRETE/CONCRETEFLOOR001")
        gentle_ramp = m_junc.add_ramp((0, -32, 0), (64, 32, 8), ascend_toward="+x", material="CONCRETE/CONCRETEFLOOR001")
        ent_junc = m_junc.add_overlay(
            "OVERLAYS/NO_ENTRY",
            (-16, 0, 0),
            basis_u=(1, 0, 0),
            basis_v=(0, 1, 0),
            basis_normal=(0, 0, 1),
            half_u=32,
            half_v=24,
            strict=True,
        )
        self.assertEqual(ent_junc.side_refs, [flat_br.sides[0]])
        ent_junc_exp = m_junc.add_overlay(
            "OVERLAYS/NO_ENTRY",
            (-16, 0, 0),
            basis_u=(1, 0, 0),
            basis_v=(0, 1, 0),
            basis_normal=(0, 0, 1),
            half_u=32,
            half_v=24,
            target_sides=[flat_br.sides[0], gentle_ramp.sides[2]],
            strict=True,
        )
        self.assertEqual(ent_junc_exp.side_refs, [flat_br.sides[0]])

    def test_railbed_merges_consecutive_sub_16_hu_micro_segments(self) -> None:
        m = MapBuilder()
        # Two consecutive 15.2 HU segments (reproducing Canyon (-1841,-2048,272)) must merge into a 30.4 HU rail
        m.add_track_railbed(
            [(-1856.2, -2048.0, 272.0), (-1841.0, -2048.0, 272.0), (-1825.8, -2048.0, 272.0)],
            use_3d_rails=True,
        )
        props = [e for e in m.vmf.entities if e.classname == "prop_static"]
        self.assertEqual(len(props), 1)
        self.assertIn("track_straight_32.mdl", props[0].properties["model"])
        ox = float(props[0].properties["origin"].split()[0])
        self.assertAlmostEqual(ox, -1841.0, places=2)

    def test_bomb_cart_curved_cp_disables_path_downstream_not_on_cp_arrival(self) -> None:
        m = MapBuilder()
        m.add_skybox_shell((-1024, -1024, 0), (1024, 1024, 512))
        m.add_sun()
        m.add_team_spawn("blu", (-800, 0, 16))
        m.add_team_spawn("red", (800, 0, 16))
        # Curved CP at index 2 with short 32 HU node spacing around it
        pts = [(-400, 0, 0), (-32, 0, 0), (0, 0, 0), (32, 0, 0), (128, 0, 0), (400, 0, 0)]
        m.add_payload_system(pts, [(2, "Curve CP"), (5, "Goal")], cart_style="bomb")
        vmf = m.build()
        nodes = {
            e.properties["targetname"]: e
            for e in vmf.entities
            if e.classname == "path_track"
        }
        # CP node (pl_path_3) must NOT disable pl_path_2 on arrival (deadlocks wheels=50 train)
        cp_conns = nodes["pl_path_3"].connections
        self.assertFalse(any(c.input_name == "DisablePath" for c in cp_conns))
        # Downstream node >= 80 HU past CP (pl_path_5 at x=128) disables pl_path_3
        ds_conns = nodes["pl_path_5"].connections
        self.assertTrue(any(c.target == "pl_path_3" and c.input_name == "DisablePath" for c in ds_conns))

        # Standard bomb cart must match Valve's pl_upward/pl_badwater orientation (+X travel -> yaw 180)
        # and sit cleanly on the rail heads (`z0 + 32.0`, wheel bottoms at `z0 + 5.19 HU`).
        cart = next(e for e in vmf.entities if e.properties.get("targetname") == "pl_bomb_cart")
        self.assertEqual(cart.properties["angles"], "0 180 0")
        self.assertEqual(cart.properties["origin"], "-400 0 32")


if __name__ == "__main__":
    unittest.main()
