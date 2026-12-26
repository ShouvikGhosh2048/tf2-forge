"""Tests for P0/P1 tf2-forge upgrades: launcher sv_lan, displacement audits, kit, terrain, custom content & mesh importer."""

from __future__ import annotations

import json
import math
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

from tf2_forge.assets import AssetCatalog
from tf2_forge.audit.compiled_clearance import _disp_grid_z_at
from tf2_forge.audit.evidence import fingerprint as evidence_fingerprint
from tf2_forge.audit.geometry import audit_geometry
from tf2_forge.config import TF2Install, find_tf2_install
from tf2_forge.maps.builder import MapBuilder
from tf2_forge.maps.compiler import compile_map
from tf2_forge.maps.content import (
    CustomMaterialSpec,
    CustomModelSpec,
    MeshData,
    MeshVertex,
    _apply_mesh_transform,
    _compute_mesh_transform,
    _transform_mesh_to_hu,
    fingerprint_custom_assets,
    load_gltf,
    load_obj,
    write_synthetic_gameinfo,
)
from tf2_forge.maps.kit import (
    SpawnExit,
    TrackPlan,
    add_multi_exit_spawn,
    add_stairs,
    floor_height_at,
)
from tf2_forge.maps.terrain import Heightfield, scatter_forest
from tf2_forge.server.launcher import launch_or_reload_map


def _write_minimal_glb(
    path: Path,
    positions: list[tuple[float, float, float]],
    indices: list[int],
    *,
    normals: list[tuple[float, float, float]] | None = None,
    uvs: list[tuple[float, float]] | None = None,
    node_extra: dict | None = None,
    extra_json: dict | None = None,
) -> Path:
    """Write a minimal valid binary glTF 2.0 (.glb) file for testing."""
    pos_bytes = b"".join(struct.pack("<3f", *p) for p in positions)
    idx_bytes = b"".join(struct.pack("<H", i) for i in indices)
    while len(idx_bytes) % 4:
        idx_bytes += b"\x00"
    nrm_bytes = b"".join(struct.pack("<3f", *n) for n in (normals or []))
    uv_bytes = b"".join(struct.pack("<2f", *u) for u in (uvs or []))

    buf = pos_bytes + idx_bytes + nrm_bytes + uv_bytes
    while len(buf) % 4:
        buf += b"\x00"

    pmin = [min(p[k] for p in positions) for k in range(3)]
    pmax = [max(p[k] for p in positions) for k in range(3)]

    bvs = [
        {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes)},
        {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(indices) * 2},
    ]
    accs = [
        {"bufferView": 0, "componentType": 5126, "count": len(positions), "type": "VEC3", "min": pmin, "max": pmax},
        {"bufferView": 1, "componentType": 5123, "count": len(indices), "type": "SCALAR"},
    ]
    attrs = {"POSITION": 0}
    cur_off = len(pos_bytes) + len(idx_bytes)
    if normals:
        bv_idx = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": cur_off, "byteLength": len(nrm_bytes)})
        accs.append({"bufferView": bv_idx, "componentType": 5126, "count": len(normals), "type": "VEC3"})
        attrs["NORMAL"] = len(accs) - 1
        cur_off += len(nrm_bytes)
    if uvs:
        bv_idx = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": cur_off, "byteLength": len(uv_bytes)})
        accs.append({"bufferView": bv_idx, "componentType": 5126, "count": len(uvs), "type": "VEC2"})
        attrs["TEXCOORD_0"] = len(accs) - 1

    node_def: dict = {"mesh": 0}
    if node_extra:
        node_def.update(node_extra)

    gltf: dict = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [node_def],
        "meshes": [{"primitives": [{"attributes": attrs, "indices": 1, "material": 0}]}],
        "materials": [{"name": "paint", "pbrMetallicRoughness": {"baseColorFactor": [0.85, 0.12, 0.12, 1.0]}}],
        "buffers": [{"byteLength": len(buf)}],
        "bufferViews": bvs,
        "accessors": accs,
    }
    if extra_json:
        gltf.update(extra_json)

    json_bytes = json.dumps(gltf).encode("utf-8")
    while len(json_bytes) % 4:
        json_bytes += b" "

    total = 12 + 8 + len(json_bytes) + 8 + len(buf)
    header = struct.pack("<III", 0x46546C67, 2, total)
    c0 = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    c1 = struct.pack("<II", len(buf), 0x004E4942) + buf
    path.write_bytes(header + c0 + c1)
    return path


class TestLauncherSvLan(unittest.TestCase):
    def _fake_install(self, root: Path) -> TF2Install:
        tf_dir = root / "tf"
        (tf_dir / "maps").mkdir(parents=True)
        (tf_dir / "cfg").mkdir(parents=True)
        (root / "tf_win64.exe").write_bytes(b"")
        (tf_dir / "maps" / "pl_test.bsp").write_bytes(b"VBSP")
        return TF2Install(root=root)

    def test_sv_lan_placed_before_map_in_launch_and_reloads(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            install = self._fake_install(Path(td))
            with (
                mock.patch("tf2_forge.server.launcher.is_tf2_running", return_value=False),
                mock.patch("tf2_forge.server.launcher.steam_executable", return_value=None),
                mock.patch("tf2_forge.server.launcher.subprocess.Popen") as popen,
            ):
                res = launch_or_reload_map(install, "pl_test")
                self.assertTrue(res.ok)
                cmd = popen.call_args[0][0]
                self.assertIn("+sv_lan", cmd)
                self.assertLess(cmd.index("+sv_lan"), cmd.index("+map"))
                self.assertEqual(cmd[cmd.index("+sv_lan") + 1], "1")

                res_pub = launch_or_reload_map(install, "pl_test", public=True)
                self.assertTrue(res_pub.ok)
                cmd_pub = popen.call_args[0][0]
                self.assertEqual(cmd_pub[cmd_pub.index("+sv_lan") + 1], "0")

            with (
                mock.patch("tf2_forge.server.launcher.is_tf2_running", return_value=True),
                mock.patch("tf2_forge.server.launcher.subprocess.run") as run_mock,
            ):
                res_reload = launch_or_reload_map(install, "pl_test")
                self.assertTrue(res_reload.ok)
                cmd = run_mock.call_args[0][0]
                self.assertEqual(cmd[cmd.index("+sv_lan") + 1], "1")
                self.assertLess(cmd.index("+sv_lan"), cmd.index("+map"))


class TestDisplacementKitAndAudits(unittest.TestCase):
    def test_floor_height_at_reads_displacement_and_ignores_base(self) -> None:
        m = MapBuilder()
        m.add_displacement_patch(
            (0.0, 0.0, -544.0),
            (256.0, 256.0, -512.0),
            "NATURE/SNOW_FULL001",
            height_fn=lambda x, y: 612.0,  # -512 + 612 = +100.0 HU
            power=2,
        )
        z = floor_height_at(m, 128.0, 128.0)
        self.assertIsNotNone(z)
        self.assertAlmostEqual(z, 100.0, places=2)

    def test_displacement_alternating_diagonal_parity_matches_source(self) -> None:
        # Non-planar grid on 64-HU cells (power=2 on 256x256):
        # - Even cell (0,0): corners (0,0)=0, (1,1)=0, (1,0)=64, (0,1)=64 -> diagonal (0,0)-(1,1) => center z=0
        # - Odd cell  (1,0): corners (1,0)=64, (2,1)=64, (2,0)=64, (1,1)=0 -> diagonal (2,0)-(1,1) => center z=32
        #   (a fixed diagonal (1,0)-(2,1) would erroneously return 64.0)
        verts = {
            (0, 0): 0.0, (1, 0): 64.0, (2, 0): 64.0,
            (0, 1): 64.0, (1, 1): 0.0, (2, 1): 64.0,
        }

        def lookup(x: float, y: float) -> float:
            return verts.get((int(round(x / 64.0)), int(round(y / 64.0))), 0.0)

        hf = Heightfield(0.0, 0.0, 256.0, 256.0, height_fn=lookup, step=64.0, base_z=-64.0)
        self.assertAlmostEqual(hf.height(32.0, 32.0), 0.0, places=3)
        self.assertAlmostEqual(hf.height(96.0, 32.0), 32.0, places=3)

        m = MapBuilder()
        m.add_displacement_patch((0.0, 0.0, -96.0), (256.0, 256.0, -64.0), "NATURE/SNOW_FULL001", height_fn=lambda x, y: lookup(x, y) + 64.0, power=2)
        self.assertAlmostEqual(floor_height_at(m, 32.0, 32.0), 0.0, places=3)
        self.assertAlmostEqual(floor_height_at(m, 96.0, 32.0), 32.0, places=3)

        # Matching compiled vertex grid (r along +Y, c along +X, shape 5x5x3)
        W = np.zeros((5, 5, 3), dtype=np.float64)
        for r in range(5):
            for c in range(5):
                W[r, c] = (c * 64.0, r * 64.0, lookup(c * 64.0, r * 64.0))
        self.assertAlmostEqual(_disp_grid_z_at(W, 32.0, 32.0), 0.0, places=3)
        self.assertAlmostEqual(_disp_grid_z_at(W, 96.0, 32.0), 32.0, places=3)

        # Emitted power=2 terrain on a non-planar sinusoidal hill must match floor_height_at()
        # exactly even though the underlying lattice has step=32.0 (finer than 64-HU power=2 cells).
        hill = Heightfield(
            0.0,
            0.0,
            256.0,
            256.0,
            height_fn=lambda x, y: 128.0 * math.sin(math.pi * x / 128.0) * math.sin(math.pi * y / 128.0),
            step=32.0,
            base_z=-64.0,
        )
        m_hill = MapBuilder()
        hill.emit(m_hill, tile_size=256.0, power_fn=lambda *_: 2)
        for sx, sy in ((32.0, 32.0), (96.0, 32.0), (48.0, 112.0), (192.0, 160.0), (256.0, 256.0)):
            z_hf = hill.height(sx, sy)
            z_disp = floor_height_at(m_hill, sx, sy)
            self.assertIsNotNone(z_disp)
            self.assertAlmostEqual(z_hf, z_disp, places=3, msg=f"Mismatch at ({sx}, {sy})")

    def test_sunk_prop_on_displacement_not_floating_while_truly_floating_warns(self) -> None:
        m = MapBuilder()
        m.add_skybox_shell((-512, -512, -600), (512, 512, 512))
        m.add_displacement_patch(
            (-256.0, -256.0, -544.0),
            (256.0, 256.0, -512.0),
            "NATURE/SNOW_FULL001",
            height_fn=lambda x, y: 512.0,  # surface at z=0
            power=2,
        )
        # Sunk 20 HU into snow (origin at z=-20, bbox extends above z=0)
        m.add_prop("models/props_test/sunk_rock.mdl", (0.0, 0.0, -20.0))
        # Floating 80 HU above snow
        m.add_prop("models/props_test/float_crate.mdl", (120.0, 0.0, 80.0))

        rep = audit_geometry(m.build(), catalog=None)
        floating = [f for f in rep["findings"] if f["code"] == "GEO_PROP_FLOATING"]
        models = [f["parameters"]["model"] for f in floating]
        self.assertNotIn("models/props_test/sunk_rock.mdl", models)
        self.assertIn("models/props_test/float_crate.mdl", models)

    def test_stair_wall_blocked_catches_flush_wall_and_passes_clear_landing(self) -> None:
        m = MapBuilder()
        m.add_skybox_shell((-512, -512, -64), (512, 512, 512))
        m.add_box((-512, -512, -32), (512, 512, 0), "CONCRETE/CONCRETEFLOOR002")
        # Wall right against the foot of blocked_stairs (x=0, stair foot at x=4 climbing +x)
        m.add_box((-16, -64, 0), (0, 64, 192), "CONCRETE/CONCRETEWALL011", label="blocking_wall")
        add_stairs(m, (4, -48, 0), (164, 48, 128), ascend_toward="+x", label="blocked_stairs")

        # Open stair with 128 HU clear at both ends
        add_stairs(m, (-200, 160, 0), (-40, 256, 128), ascend_toward="+x", label="open_stairs")

        rep = audit_geometry(m.build(), catalog=None)
        blocked = [f for f in rep["findings"] if f["code"] == "GEO_STAIR_WALL_BLOCKED"]
        subjects = {(f["parameters"]["stair"], f["parameters"]["end"]) for f in blocked}
        self.assertIn(("blocked_stairs", "foot"), subjects)
        self.assertNotIn(("open_stairs", "foot"), subjects)
        self.assertNotIn(("open_stairs", "top"), subjects)

    def test_track_plan_arc_heightfield_scatter_and_split_setup_gate(self) -> None:
        tp = TrackPlan((0, 0, 0), heading=0.0).straight(256).arc(384, 90, dz=64).straight(256).mark("CP1")
        pts, cps = tp.to_payload_args()
        self.assertEqual(len(cps), 1)
        # Check monotonic Z (no spline overshoot) and smooth arc chords
        zs = [p[2] for p in pts]
        self.assertEqual(zs, sorted(zs))
        self.assertAlmostEqual(pts[-1][2], 64.0, places=2)
        self.assertAlmostEqual(tp.heading, 90.0, places=2)

        # Heightfield triangle query + emit + OOB clips
        hf = Heightfield(-256, -256, 256, 256, height_fn=lambda x, y: 0.25 * x + 16.0, step=32.0, base_z=-256.0)
        self.assertAlmostEqual(hf.height(80.0, 40.0), 36.0, places=2)
        m = MapBuilder()
        tiles = hf.emit(m, tile_size=256.0)
        self.assertEqual(tiles, 4)
        clips = hf.emit_clips(m, lambda x, y: x > 128.0)
        self.assertGreaterEqual(clips, 1)
        trees = scatter_forest(m, (-200, -200, 200, 200), lambda x, y: x < 100, hf.height, spacing=120.0, max_count=10)
        self.assertGreater(len(trees), 0)

        # Split setup gate (compatible 128x160 opening) & team-themed spawns
        blu = add_multi_exit_spawn(
            m,
            "blu",
            (-400, -200, 0),
            (-100, 200, 208),
            exits=[SpawnExit.centered("e", 0, 128, z1=160, kind="setup_gate", label="main")],
            name="blu_a",
            lock_during_setup=True,
        )
        red = add_multi_exit_spawn(
            m,
            "red",
            (100, -200, 0),
            (400, 200, 208),
            exits=[SpawnExit.centered("w", 0, 128, kind="door", label="main")],
            name="red_a",
        )
        self.assertEqual(len(blu.setup_gates), 1)
        gate_name = blu.setup_gates[0]
        doors = [e for e in m.vmf.entities if e.classname == "func_door"]
        by_name = {e.properties.get("targetname"): e for e in doors}
        self.assertIn(gate_name, by_name)
        self.assertIn(f"{gate_name}_bottom", by_name)
        self.assertEqual(by_name[gate_name].properties["movedir"], "-90 0 0")
        self.assertEqual(by_name[f"{gate_name}_bottom"].properties["movedir"], "90 0 0")
        grate_models = {
            e.properties.get("model") for e in m.vmf.entities if e.classname == "prop_dynamic" and "door_grate" in e.properties.get("model", "")
        }
        self.assertEqual(
            grate_models,
            {"models/props_gameplay/door_grate002_top.mdl", "models/props_gameplay/door_grate002_bottom.mdl"},
        )
        # Incompatible wide setup gate auto-falls back to solid func_door; explicit gate_style="grate" raises ValueError
        m_wide = MapBuilder()
        wide = add_multi_exit_spawn(
            m_wide,
            "blu",
            (-400, -200, 0),
            (-100, 200, 208),
            exits=[SpawnExit.centered("e", 0, 160, z1=160, kind="setup_gate", label="wide")],
            name="blu_wide",
            lock_during_setup=True,
        )
        self.assertEqual(len(wide.setup_gates), 1)
        self.assertEqual([e for e in m_wide.vmf.entities if e.classname == "prop_dynamic" and "door_grate" in e.properties.get("model", "")], [])
        self.assertEqual(len([e for e in m_wide.vmf.entities if e.classname == "func_door"]), 1)
        with self.assertRaises(ValueError):
            add_multi_exit_spawn(
                MapBuilder(),
                "blu",
                (-400, -200, 0),
                (-100, 200, 208),
                exits=[SpawnExit.centered("e", 0, 160, z1=160, kind="setup_gate", gate_style="grate", label="bad")],
                name="blu_bad",
            )
        # Distinct team lighting defaults
        blu_lights = [e.properties["_light"] for e in m.vmf.entities if e.classname == "light" and "222 236 255" in e.properties.get("_light", "")]
        red_lights = [e.properties["_light"] for e in m.vmf.entities if e.classname == "light" and "255 218 168" in e.properties.get("_light", "")]
        self.assertTrue(blu_lights and red_lights)


class TestCustomContentAndMeshImporter(unittest.TestCase):
    def test_obj_and_glb_importers_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # OBJ + MTL
            (root / "box.mtl").write_text("newmtl redpaint\nKd 0.8 0.1 0.1\n", encoding="utf-8")
            (root / "box.obj").write_text(
                "mtllib box.mtl\nusemtl redpaint\n"
                "v 0 0 0\nv 2 0 0\nv 0 1 0\nv 0 0 1\n"
                "f 1 2 3\nf 1 2 4\n",
                encoding="utf-8",
            )
            obj_mesh = load_obj(root / "box.obj")
            self.assertEqual(len(obj_mesh.triangles), 2)
            self.assertIn("redpaint", obj_mesh.material_sources)

            # GLB (asymmetric triangle pointing +X in glTF Y-up: x=0..3, y=0..1, z=0..1)
            glb = _write_minimal_glb(
                root / "arrow.glb",
                positions=[(0.0, 0.0, 0.0), (3.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)],
                indices=[0, 1, 2, 0, 2, 3],
                uvs=[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.25)],
            )
            gltf_mesh = load_gltf(glb)
            self.assertEqual(len(gltf_mesh.triangles), 2)
            # V coordinate must be flipped (1.0 - v)
            uvs_loaded = [v.uv for _, tri in gltf_mesh.triangles for v in tri]
            self.assertIn((0.5, 0.75), uvs_loaded)
            # Height scaling + -90° yaw pre-rotation for studiomdl: +X (3.0) rotates into -Y
            tris, (bmin, bmax) = _transform_mesh_to_hu(gltf_mesh, height=100.0)
            self.assertAlmostEqual(bmax[2] - bmin[2], 100.0, places=2)
            self.assertGreater((bmax[1] - bmin[1]), (bmax[0] - bmin[0]) * 2.0)

            # Unsupported glTF features rejected clearly
            draco = _write_minimal_glb(
                root / "draco.glb",
                positions=[(0, 0, 0), (1, 0, 0), (0, 1, 0)],
                indices=[0, 1, 2],
                extra_json={"extensionsRequired": ["KHR_draco_mesh_compression"]},
            )
            with self.assertRaises(ValueError):
                load_gltf(draco)

            skinned = _write_minimal_glb(
                root / "skin.glb",
                positions=[(0, 0, 0), (1, 0, 0), (0, 1, 0)],
                indices=[0, 1, 2],
                extra_json={"skins": [{"joints": [0]}]},
            )
            with self.assertRaises(ValueError):
                load_gltf(skinned)

            # Fingerprint updates when external file OR its dependencies (.mtl / .bin) change
            fp1 = fingerprint_custom_assets([CustomModelSpec("arrow", glb, height=64.0)])
            _write_minimal_glb(
                glb,
                positions=[(0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
                indices=[0, 1, 2],
            )
            fp2 = fingerprint_custom_assets([CustomModelSpec("arrow", glb, height=64.0)])
            self.assertNotEqual(fp1, fp2)

            # OBJ external .mtl color edit must invalidate fingerprint
            obj_fp1 = fingerprint_custom_assets([CustomModelSpec("box", root / "box.obj", height=64.0)])
            (root / "box.mtl").write_text("newmtl redpaint\nKd 0.1 0.8 0.1\n", encoding="utf-8")
            obj_fp2 = fingerprint_custom_assets([CustomModelSpec("box", root / "box.obj", height=64.0)])
            self.assertNotEqual(obj_fp1, obj_fp2)

            # glTF external .bin edit must invalidate fingerprint
            ext_bin = root / "mesh.bin"
            ext_bin.write_bytes(b"\x00" * 16)
            ext_gltf = root / "mesh.gltf"
            ext_gltf.write_text(json.dumps({"asset": {"version": "2.0"}, "buffers": [{"uri": "mesh.bin", "byteLength": 16}]}), encoding="utf-8")
            g_fp1 = fingerprint_custom_assets([CustomModelSpec("ext", ext_gltf, height=64.0)])
            ext_bin.write_bytes(b"\x01" * 16)
            g_fp2 = fingerprint_custom_assets([CustomModelSpec("ext", ext_gltf, height=64.0)])
            self.assertNotEqual(g_fp1, g_fp2)

            # Non-uniform glTF node scale must transform normals via inverse transpose (stay perpendicular to face)
            inv_s2 = 1.0 / math.sqrt(2.0)
            scaled_glb = _write_minimal_glb(
                root / "scaled_slope.glb",
                positions=[(0.0, 1.0, 0.0), (0.0, 1.0, 1.0), (1.0, 0.0, 0.0)],
                indices=[0, 1, 2],
                normals=[(inv_s2, inv_s2, 0.0)] * 3,
                node_extra={"scale": [1.0, 4.0, 1.0]},
            )
            sm = load_gltf(scaled_glb)
            _, (v0, v1, v2) = sm.triangles[0]
            e1 = (v1.pos[0] - v0.pos[0], v1.pos[1] - v0.pos[1], v1.pos[2] - v0.pos[2])
            e2 = (v2.pos[0] - v0.pos[0], v2.pos[1] - v0.pos[1], v2.pos[2] - v0.pos[2])
            for v in (v0, v1, v2):
                self.assertAlmostEqual(v.normal[0] * e1[0] + v.normal[1] * e1[1] + v.normal[2] * e1[2], 0.0, places=4)
                self.assertAlmostEqual(v.normal[0] * e2[0] + v.normal[1] * e2[1] + v.normal[2] * e2[2], 0.0, places=4)

            # Mirrored glTF node (negative determinant scale=[-1, 1, 1]) must reverse triangle winding
            # so geometric face normal stays aligned with imported normals (dot == +1, not -1).
            mirrored_glb = _write_minimal_glb(
                root / "mirrored_slope.glb",
                positions=[(0.0, 1.0, 0.0), (0.0, 1.0, 1.0), (1.0, 0.0, 0.0)],
                indices=[0, 1, 2],
                normals=[(inv_s2, inv_s2, 0.0)] * 3,
                node_extra={"scale": [-1.0, 1.0, 1.0]},
            )
            mm = load_gltf(mirrored_glb)
            _, (m0, m1, m2) = mm.triangles[0]
            me1 = (m1.pos[0] - m0.pos[0], m1.pos[1] - m0.pos[1], m1.pos[2] - m0.pos[2])
            me2 = (m2.pos[0] - m0.pos[0], m2.pos[1] - m0.pos[1], m2.pos[2] - m0.pos[2])
            cx = me1[1] * me2[2] - me1[2] * me2[1]
            cy = me1[2] * me2[0] - me1[0] * me2[2]
            cz = me1[0] * me2[1] - me1[1] * me2[0]
            cl = math.sqrt(cx * cx + cy * cy + cz * cz)
            gfn = (cx / cl, cy / cl, cz / cl)
            for mv in (m0, m1, m2):
                dot = gfn[0] * mv.normal[0] + gfn[1] * mv.normal[1] + gfn[2] * mv.normal[2]
                self.assertAlmostEqual(dot, 1.0, places=4)

            # Separate collision mesh reuses visual transform (preserves relative height and offset)
            vis_mesh = MeshData(
                triangles=[("m", (MeshVertex((-1, 0, 0), (0, 0, 1), (0, 0)), MeshVertex((1, 0, 0), (0, 0, 1), (0, 0)), MeshVertex((0, 0, 2), (0, 0, 1), (0, 0))))]
            )
            col_mesh = MeshData(
                triangles=[("c", (MeshVertex((0.2, 0, 0.25), (0, 0, 1), (0, 0)), MeshVertex((0.8, 0, 0.25), (0, 0, 1), (0, 0)), MeshVertex((0.5, 0, 0.75), (0, 0, 1), (0, 0))))]
            )
            scale, center, rot_rad = _compute_mesh_transform(vis_mesh, height=100.0)
            _, (cmin, cmax) = _apply_mesh_transform(col_mesh, scale, center, rot_rad)
            self.assertAlmostEqual(cmax[2] - cmin[2], 25.0, places=3)
            self.assertAlmostEqual(cmin[2], 12.5, places=3)

            # Synthetic gameinfo preserves tf/custom/* read mount and keeps writes strictly local
            fake_root = root / "tf2"
            (fake_root / "tf").mkdir(parents=True)
            gi = write_synthetic_gameinfo(root / "stage_game", TF2Install(root=fake_root))
            gi_text = gi.read_text(encoding="utf-8")
            self.assertIn("game+mod+custom_mod", gi_text)
            self.assertIn(str((fake_root / "tf" / "custom" / "*").resolve()), gi_text)
            write_lines = [ln for ln in gi_text.splitlines() if "write" in ln]
            self.assertEqual(len(write_lines), 1)
            self.assertIn("|gameinfo_path|.", write_lines[0])

            # Build evidence fingerprint includes content.py and pack.py alongside compiler.py
            fake_tf = fake_root / "tf"
            (fake_tf / "gameinfo.txt").write_text("", encoding="utf-8")
            read_names: list[str] = []
            orig_read_bytes = Path.read_bytes

            def _track_read(p_self: Path) -> bytes:
                read_names.append(p_self.name)
                return orig_read_bytes(p_self)

            with mock.patch.object(Path, "read_bytes", _track_read):
                evidence_fingerprint(TF2Install(root=fake_root), tools=("vbsp",))
            for mod_name in ("compiler.py", "content.py", "pack.py"):
                self.assertIn(mod_name, read_names)

    def test_end_to_end_custom_content_compile_and_pack(self) -> None:
        try:
            install = find_tf2_install()
        except FileNotFoundError:
            self.skipTest("TF2 install not found locally")
        if not all(install.tool_path(t) for t in ("vbsp", "vtex", "studiomdl", "bspzip")):
            self.skipTest("TF2 compile/content SDK tools not installed locally")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Asymmetric prism pointing strongly along +X (x in [0, 3], y in [0, 1], z in [0, 1]) in glTF Y-up:
            # glTF: x=[0,3], y=[0,1] (up -> Source Z), z=[-0.5, 0.5] (-> Source Y)
            glb = _write_minimal_glb(
                root / "beacon.glb",
                positions=[
                    (0.0, 0.0, -0.5),
                    (3.0, 0.0, 0.0),
                    (0.0, 0.0, 0.5),
                    (0.0, 1.0, -0.5),
                    (3.0, 1.0, 0.0),
                    (0.0, 1.0, 0.5),
                ],
                indices=[
                    0, 1, 2,
                    3, 5, 4,
                    0, 3, 4, 0, 4, 1,
                    1, 4, 5, 1, 5, 2,
                    2, 5, 3, 2, 3, 0,
                ],
            )
            script = root / "test_custom_e2e.py"
            script.write_text(
                "from pathlib import Path\n"
                "from tf2_forge.maps.builder import MapBuilder\n"
                "def build():\n"
                "    m = MapBuilder()\n"
                "    mat = m.custom_material('stripe', color=(210, 30, 30), namespace='test_custom_e2e')\n"
                f"    mdl = m.custom_model('beacon', Path(r'{glb}'), height=64.0, namespace='test_custom_e2e', collision='box')\n"
                "    m.add_skybox_shell((-256, -256, -64), (256, 256, 256))\n"
                "    m.add_box((-256, -256, -32), (256, 256, 0), mat)\n"
                "    m.add_prop(mdl, (0, 0, 0))\n"
                "    m.add_team_spawn('blu', (-128, 0, 16))\n"
                "    m.add_team_spawn('red', (128, 0, 16))\n"
                "    m.add_light((0, 0, 160))\n"
                "    return m.build()\n",
                encoding="utf-8",
            )
            res = compile_map(
                script,
                install,
                build_root=root / "build",
                profile="draft",
                check_assets=True,
                install_to_tf=False,
            )
            self.assertTrue(res.ok, msg=[d.to_dict() for d in res.diagnostics])
            self.assertIsNotNone(res.bsp_path)
            assert res.bsp_path is not None

            # Real tf/ directory must remain untouched!
            self.assertFalse((install.tf_dir / "models" / "test_custom_e2e").exists())
            self.assertFalse((install.tf_dir / "materials" / "test_custom_e2e").exists())

            # Packed Lump 40 must contain custom .mdl, .phy, .vmt, .vtf!
            raw = res.bsp_path.read_bytes()
            pak_off, pak_len, _, _ = struct.unpack_from("<iiii", raw, 8 + 40 * 16)
            self.assertGreater(pak_len, 0)
            import io

            with zipfile.ZipFile(io.BytesIO(raw[pak_off : pak_off + pak_len])) as zf:
                names = {n.lower().replace("\\", "/") for n in zf.namelist()}
                self.assertIn("models/test_custom_e2e/beacon.mdl", names)
                self.assertIn("models/test_custom_e2e/beacon.phy", names)
                self.assertIn("materials/test_custom_e2e/stripe.vmt", names)
                self.assertIn("materials/test_custom_e2e/stripe.vtf", names)
                # Verify asymmetric +X beak still has X extent ~3x Y extent in compiled MDL header!
                mdl_bytes = zf.read(next(n for n in zf.namelist() if n.lower().endswith("beacon.mdl")))
                # StudioHdr hull_min at offset 104, hull_max at offset 116 (after 4sii64si + eye/illum = 104)
                hmin = struct.unpack_from("<3f", mdl_bytes, 104)
                hmax = struct.unpack_from("<3f", mdl_bytes, 116)
                dx, dy, dz = hmax[0] - hmin[0], hmax[1] - hmin[1], hmax[2] - hmin[2]
                self.assertAlmostEqual(dz, 64.0, delta=2.0)
                self.assertGreater(dx, dy * 2.0, msg=f"Expected +X beak preserved after studiomdl, got dx={dx}, dy={dy}")


class TestSkillMirrorsInSync(unittest.TestCase):
    def test_agents_and_claude_skills_identical(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        a_root = repo / ".agents" / "skills"
        c_root = repo / ".claude" / "skills"
        a_files = sorted(p.relative_to(a_root).as_posix() for p in a_root.rglob("*") if p.is_file())
        c_files = sorted(p.relative_to(c_root).as_posix() for p in c_root.rglob("*") if p.is_file())
        self.assertEqual(a_files, c_files)
        for rel in a_files:
            self.assertEqual(
                (a_root / rel).read_bytes(),
                (c_root / rel).read_bytes(),
                msg=f"Skill mirror drift in {rel}",
            )


if __name__ == "__main__":
    unittest.main()
