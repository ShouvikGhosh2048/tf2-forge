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
from tf2_forge.maps.vmf import Brush, Entity, Side, VMFMap, _dot, plane_outward_normal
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
        for name in ("forge_sandbox.py", "koth_forge_arena.py"):
            vmf = load_map_script(repo_root / "maps" / name)
            errors = [d for d in validate_vmf_structure(vmf) if d.severity == "error"]
            self.assertEqual(errors, [], f"{name} had structural errors: {errors}")

        # Verify CLI emits a single valid JSON object on stdout even on error
        buf = StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["maps", "validate", "maps/nonexistent_map.py", "--json"])
        self.assertEqual(rc, 1)
        payload = json.loads(buf.getvalue())
        self.assertFalse(payload["ok"])
        self.assertIn("error", payload)


if __name__ == "__main__":
    unittest.main()
