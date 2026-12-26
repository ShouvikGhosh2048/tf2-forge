"""Unit tests for #12 2D/3D Web Map, Nav-Mesh, MDL 3D Mesh, and Asset Previewer."""

from __future__ import annotations

import io
import json
import os
import struct
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from tf2_forge.assets import AssetCatalog, AssetEntry, parse_vmt_text
from tf2_forge.bsp import BSPFormatError, LUMP_ENTITIES, LUMP_TEXDATA_STRING_DATA, VBSP_MAGIC
from tf2_forge.cli import build_parser, main as cli_main
from tf2_forge.config import TF2Install
from tf2_forge.maps.builder import MapBuilder
from tf2_forge.preview.bsp_scene import (
    LUMP_EDGES,
    LUMP_FACES,
    LUMP_MODELS,
    LUMP_PAKFILE,
    LUMP_PLANES,
    LUMP_SURFEDGES,
    LUMP_TEXDATA,
    LUMP_TEXDATA_STRING_TABLE,
    LUMP_TEXINFO,
    LUMP_VERTEXES,
    extract_bsp_preview_geometry,
)
from tf2_forge.preview.mdl_mesh import _extract_vtx_triangles, _parse_mdl_header_and_meshes, _parse_vvd_vertices
from tf2_forge.preview.nav_mesh import parse_nav_mesh, parse_nav_mesh_bytes
from tf2_forge.preview.scene import brush_to_faces, build_preview_scene, parse_vmf_file
from tf2_forge.preview.server import create_preview_server, export_standalone_html
from tf2_forge.preview.vtf_decode import FMT_DXT1, FMT_RGBA8888, decode_vtf_to_png
from tf2_forge.server.nav import NAV_MAGIC


def _build_full_v16_nav(areas_spec: list[dict]) -> bytes:
    """Build a synthetic TF2 v16.2 `.nav` file with complete area payloads."""
    buf = bytearray()
    buf.extend(struct.pack("<IIIIB", NAV_MAGIC, 16, 2, 4096, 1))
    buf.extend(struct.pack("<HB", 0, 1))  # 0 places, has_unnamed_areas=True
    buf.extend(struct.pack("<I", len(areas_spec)))
    for a in areas_spec:
        buf.extend(struct.pack("<II", a["id"], a.get("base_flags", 0)))
        nw = a["nw"]
        se = a["se"]
        buf.extend(struct.pack("<3f3f2f", nw[0], nw[1], nw[2], se[0], se[1], se[2], a.get("ne_z", nw[2]), a.get("sw_z", se[2])))
        conns = a.get("conns", [[], [], [], []])
        for d in range(4):
            targets = conns[d]
            buf.extend(struct.pack("<I", len(targets)))
            if targets:
                buf.extend(struct.pack(f"<{len(targets)}I", *targets))
        buf.extend(struct.pack("<B", 0))  # 0 hiding spots
        buf.extend(struct.pack("<I", 0))  # 0 encounter paths
        buf.extend(struct.pack("<H", 0))  # place_id
        buf.extend(struct.pack("<II", 0, 0))  # 0 ladders up/down
        buf.extend(struct.pack("<2f", 0.0, 0.0))  # earliest occupy
        buf.extend(struct.pack("<4f", 1.0, 1.0, 1.0, 1.0))  # light intensity
        buf.extend(struct.pack("<II", 0, 0))  # 0 vis areas + inherit_vis_from
        buf.extend(struct.pack("<I", a.get("tf_flags", 0)))
    return bytes(buf)


class TestPreviewExtractorsAndServer(unittest.TestCase):
    def test_full_nav_mesh_parser_attributes_links_and_snag_detection(self) -> None:
        raw = _build_full_v16_nav(
            [
                {
                    "id": 1,
                    "nw": (-200.0, -100.0, 0.0),
                    "se": (-100.0, 100.0, 0.0),
                    "conns": [[], [2], [], []],
                    "tf_flags": 0x00000002,  # RED_SPAWN
                },
                {
                    "id": 2,
                    "nw": (-100.0, -100.0, 0.0),
                    "se": (100.0, 100.0, 0.0),
                    "conns": [[], [3], [], [1]],
                    "tf_flags": 0x00000040,  # CONTROL_POINT
                },
                {
                    "id": 3,
                    "nw": (100.0, -100.0, 0.0),
                    "se": (112.0, 100.0, 0.0),  # 12 HU narrow sliver + one-way trap (no outgoing)
                    "conns": [[], [], [], []],
                    "tf_flags": 0,
                },
                {
                    "id": 4,
                    "nw": (500.0, 500.0, 0.0),
                    "se": (600.0, 600.0, 0.0),  # Disconnected island
                    "conns": [[], [], [], []],
                    "tf_flags": 0x00010000,  # SNIPER_SPOT
                },
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            nav_path = Path(tmp) / "test.nav"
            nav_path.write_bytes(raw)
            nm = parse_nav_mesh(nav_path)

        self.assertEqual(nm.version, 16)
        self.assertEqual(nm.sub_version, 2)
        self.assertEqual(len(nm.areas), 4)
        self.assertEqual(nm.island_count, 2)
        self.assertEqual(nm.one_way_link_count, 1)
        self.assertEqual(nm.snag_count, 2)  # Area #3 (sliver + one-way trap) and Area #4 (disconnected island)

        by_id = {a.area_id: a for a in nm.areas}
        self.assertIn("RED_SPAWN", by_id[1].attributes)
        self.assertIn("CONTROL_POINT", by_id[2].attributes)
        self.assertIn("STUCK_RISK", by_id[3].attributes)
        self.assertTrue(any("ONE_WAY_TRAP" in r for r in by_id[3].snag_reasons))
        self.assertTrue(any("NARROW_SLIVER" in r for r in by_id[3].snag_reasons))
        self.assertIn("DISCONNECTED_ISLAND", by_id[4].snag_reasons)

    def test_brush_polyhedron_clipping_and_vmf_roundtrip_and_sightlines(self) -> None:
        m = MapBuilder()
        m.add_skybox_shell((-1024, -512, 0), (1024, 512, 384))
        m.add_sun()
        m.add_team_spawn("red", (-800, 0, 16))
        m.add_team_spawn("blu", (800, 0, 16))
        ramp = m.add_ramp((-128, -64, 0), (128, 64, 64), ascend_toward="+x")
        vmf = m.build()

        faces, bmin, bmax = brush_to_faces(ramp)
        self.assertEqual(len(faces), 5)  # 5 convex faces for a wedge ramp
        self.assertEqual(bmin, (-128.0, -64.0, 0.0))
        self.assertEqual(bmax, (128.0, 64.0, 64.0))
        self.assertEqual(len(faces[0]["uaxis"]), 5)
        self.assertEqual(len(faces[0]["vaxis"]), 5)

        with tempfile.TemporaryDirectory() as tmp:
            vmf_path = Path(tmp) / "roundtrip.vmf"
            vmf_path.write_text(vmf.to_vmf_text(), encoding="utf-8")
            parsed = parse_vmf_file(vmf_path)
            self.assertEqual(len(parsed.world_brushes), len(vmf.world_brushes))
            self.assertEqual(len(parsed.entities), len(vmf.entities))

            scene = build_preview_scene(vmf_path, include_prop_meshes=False)
            self.assertEqual(scene.map_name, "roundtrip")
            # Clear sightline between RED (-800) and BLU (+800) is 1600 HU -> flagged > 1400 HU
            self.assertGreaterEqual(scene.stats["sightline_warnings"], 1)
            self.assertAlmostEqual(scene.sightlines[0]["length_hu"], 1600.0, delta=2.0)

            out_html = export_standalone_html(scene, Path(tmp) / "out.html")
            self.assertTrue(out_html.is_file())
            html_text = out_html.read_text(encoding="utf-8")
            self.assertIn("roundtrip", html_text)
            self.assertNotIn("__TF2_FORGE_BOOT__", html_text)

    def test_live_http_server_endpoints_notes_and_cli_export(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        koth_script = repo_root / "maps" / "koth_forge_arena.py"

        with tempfile.TemporaryDirectory() as tmp:
            notes_dir = Path(tmp) / "notes"
            srv, _state = create_preview_server(
                koth_script,
                port=0,
                include_prop_meshes=False,
                notes_dir=notes_dir,
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                html = urllib.request.urlopen(f"{base}/", timeout=5).read().decode("utf-8")
                self.assertIn("glCanvas", html)

                sc_json = json.loads(urllib.request.urlopen(f"{base}/api/scene", timeout=5).read().decode("utf-8"))
                self.assertEqual(sc_json["map_name"], "koth_forge_arena")
                self.assertGreater(sc_json["stats"]["world_brush_count"], 10)

                poll = json.loads(urllib.request.urlopen(f"{base}/api/poll", timeout=5).read().decode("utf-8"))
                self.assertEqual(poll["version"], 1)

                # Create, read, and delete an Agent Iteration Pin (including saved camera POV)
                req = urllib.request.Request(
                    f"{base}/api/notes",
                    data=json.dumps({
                        "pos": [128, -64, 64],
                        "text": "Widen flank ramp",
                        "asset": "models/props_2fort/miningcrate001.mdl",
                        "camera": {"mode": "fly", "pos": [400, -300, 220], "yaw": 135.5, "pitch": -22.0},
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                created = json.loads(urllib.request.urlopen(req, timeout=5).read().decode("utf-8"))
                self.assertTrue(created["ok"])
                pin_id = created["pin"]["id"]
                self.assertTrue((notes_dir / "koth_forge_arena.notes.json").is_file())
                self.assertEqual(created["pin"]["camera"]["mode"], "fly")
                self.assertEqual(created["pin"]["camera"]["pos"], [400.0, -300.0, 220.0])

                listed = json.loads(urllib.request.urlopen(f"{base}/api/notes", timeout=5).read().decode("utf-8"))
                self.assertEqual(len(listed["pins"]), 1)
                self.assertEqual(listed["pins"][0]["text"], "Widen flank ramp")
                self.assertEqual(listed["pins"][0]["camera"]["yaw"], 135.5)

                del_req = urllib.request.Request(f"{base}/api/notes?id={pin_id}", method="DELETE")
                deleted = json.loads(urllib.request.urlopen(del_req, timeout=5).read().decode("utf-8"))
                self.assertTrue(deleted["ok"])
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2.0)

            # Verify CLI `--export` + `--json`
            parser = build_parser()
            parsed_args = parser.parse_args(["preview", str(koth_script), "--no-assets", "--export", "x.html", "--json"])
            self.assertTrue(parsed_args.no_assets)

            export_file = Path(tmp) / "cli_koth.html"
            buf = StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    ["preview", str(koth_script), "--no-assets", "--export", str(export_file), "--json"]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["ok"])
            self.assertTrue(export_file.is_file())
            self.assertEqual(payload["map_name"], "koth_forge_arena")

    def test_vtf_decoder_rgba_and_dxt1_to_png(self) -> None:
        # Build minimal VTF v7.2 header (64 bytes): RGBA8888 4x4 single mip
        def _make_vtf(w: int, h: int, fmt: int, pixel_data: bytes) -> bytes:
            hdr = bytearray(64)
            struct.pack_into("<4sIIIHHIIHH", hdr, 0, b"VTF\x00", 7, 2, 64, w, h, 0, 1, 0, 0)
            struct.pack_into("<iBiBB", hdr, 52, fmt, 1, -1, 0, 0)
            return bytes(hdr) + pixel_data

        rgba_vtf = _make_vtf(4, 4, FMT_RGBA8888, bytes([200, 100, 50, 255] * 16))
        dec = decode_vtf_to_png(rgba_vtf, max_dim=128)
        self.assertIsNotNone(dec)
        orig_w, orig_h, mw, mh, png = dec
        self.assertEqual((orig_w, orig_h, mw, mh), (4, 4, 4, 4))
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))

        # DXT1 4x4 single block (8 bytes): c0=0xF800 (red), c1=0x07E0 (green), indices=0x55555555
        dxt1_vtf = _make_vtf(4, 4, FMT_DXT1, struct.pack("<HHI", 0xF800, 0x07E0, 0x55555555))
        dec2 = decode_vtf_to_png(dxt1_vtf, max_dim=128)
        self.assertIsNotNone(dec2)
        self.assertTrue(dec2[4].startswith(b"\x89PNG\r\n\x1a\n"))

    def test_vmt_patch_replace_and_catalog_shorthand_vmt(self) -> None:
        parsed = parse_vmt_text(
            '"patch"\n{\n  "include" "materials/base/mat.vmt"\n  "replace"\n  {\n    "$basetexture" "custom/override"\n  }\n}\n'
        )
        self.assertEqual((parsed["shader"] or "").lower(), "patch")
        self.assertEqual(parsed["params"]["include"], "materials/base/mat.vmt")
        self.assertEqual(parsed["params"]["$basetexture"], "custom/override")

        entry = AssetEntry(
            path="materials/water/water_well_beneath.vmt",
            extension="vmt",
            kind="material",
            source="test",
            size=10,
        )
        cat = AssetCatalog({entry.path: entry}, ["test"])
        self.assertIs(cat.get("WATER/WATER_WELL_BENEATH.VMT"), entry)
        self.assertIs(cat.get("water/water_well_beneath"), entry)

    def test_bsp_pakfile_textures_and_visible_func_brush_extraction(self) -> None:
        # Build a minimal valid VBSP v20 with:
        # - model 0 (worldspawn): 1 quad face using a packed custom material (`greek/marble_floor`)
        # - model 1 (func_brush): 1 quad face offset by origin (0, 0, 128) using a WVT patch material
        # - Lump 40 pakfile ZIP packing both VMTs and an RGBA8888 4x4 VTF
        hdr_vtf = bytearray(64)
        struct.pack_into("<4sIIIHHIIHH", hdr_vtf, 0, b"VTF\x00", 7, 2, 64, 4, 4, 0, 1, 0, 0)
        struct.pack_into("<iBiBB", hdr_vtf, 52, FMT_RGBA8888, 1, -1, 0, 0)
        vtf_bytes = bytes(hdr_vtf) + bytes([180, 170, 150, 255] * 16)

        pak_buf = io.BytesIO()
        with zipfile.ZipFile(pak_buf, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr(
                "materials/greek/marble_floor.vmt",
                'LightmappedGeneric\n{\n\t$basetexture "greek/marble_floor"\n}\n',
            )
            zf.writestr(
                "materials/maps/pl_pak_test/nature/cliff_blend_wvt_patch.vmt",
                '"LightmappedGeneric"\n{\n\t"$basetexture" "greek/marble_floor"\n}\n',
            )
            zf.writestr("materials/greek/marble_floor.vtf", vtf_bytes)
        pak_bytes = pak_buf.getvalue()

        ent_text = (
            '{\n"classname" "worldspawn"\n"skyname" "sky_tf2_04"\n}\n'
            '{\n"classname" "func_brush"\n"model" "*1"\n"origin" "0 0 128"\n}\n'
        ).encode("latin-1")

        # 8 vertices: 4 for world floor (Z=0), 4 for func_brush local quad (Z=0 -> world Z=128)
        verts_data = b"".join(
            struct.pack("<3f", *p)
            for p in (
                (0.0, 0.0, 0.0), (128.0, 0.0, 0.0), (128.0, 128.0, 0.0), (0.0, 128.0, 0.0),
                (0.0, 0.0, 0.0), (64.0, 0.0, 0.0), (64.0, 64.0, 0.0), (0.0, 64.0, 0.0),
            )
        )
        # Edge 0 dummy, edges 1..4 world quad, edges 5..8 func_brush quad
        edges_data = b"".join(
            struct.pack("<2H", a, b)
            for a, b in (
                (0, 0),
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
            )
        )
        surfedges_data = struct.pack("<8i", 1, 2, 3, 4, 5, 6, 7, 8)
        planes_data = struct.pack("<3ffi", 0.0, 0.0, 1.0, 0.0, 2)

        str_entries = [b"greek/marble_floor", b"maps/pl_pak_test/nature/cliff_blend_wvt_patch"]
        str_data = bytearray()
        str_offsets: list[int] = []
        for s in str_entries:
            str_offsets.append(len(str_data))
            str_data.extend(s + b"\x00")
        str_table_data = struct.pack(f"<{len(str_offsets)}i", *str_offsets)

        texdata_data = b"".join(
            struct.pack("<3fiiiii", 0.5, 0.5, 0.5, idx, 512, 512, 512, 512)
            for idx in range(2)
        )
        texinfo_data = b"".join(
            struct.pack(
                "<16fii",
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0,
                idx,
            )
            for idx in range(2)
        )
        faces_data = b"".join(
            struct.pack(
                "<HBBihhhh4Bif4iihhI",
                0, 0, 0, first_edge, 4, ti, -1, 0,
                0, 0, 0, 0, 0, 1.0,
                0, 0, 0, 0, 0, 0, 0, 0,
            )
            for first_edge, ti in ((0, 0), (4, 1))
        )
        models_data = b"".join(
            struct.pack("<3f3f3fiii", 0, 0, 0, 128, 128, 128, 0, 0, 0, 0, first_f, 1)
            for first_f in (0, 1)
        )

        lump_payloads: dict[int, bytes] = {
            LUMP_ENTITIES: ent_text,
            LUMP_PLANES: planes_data,
            LUMP_TEXDATA: texdata_data,
            LUMP_VERTEXES: verts_data,
            LUMP_TEXINFO: texinfo_data,
            LUMP_FACES: faces_data,
            LUMP_EDGES: edges_data,
            LUMP_SURFEDGES: surfedges_data,
            LUMP_MODELS: models_data,
            LUMP_PAKFILE: pak_bytes,
            LUMP_TEXDATA_STRING_DATA: bytes(str_data),
            LUMP_TEXDATA_STRING_TABLE: str_table_data,
        }

        header_size = 8 + 64 * 16 + 4
        body = bytearray()
        lump_headers = [(0, 0, 0, 0)] * 64
        for idx, data in lump_payloads.items():
            off = header_size + len(body)
            body.extend(data)
            lump_headers[idx] = (off, len(data), 0, 0)

        bsp_bytes = bytearray(struct.pack("<4sI", VBSP_MAGIC, 20))
        for lh in lump_headers:
            bsp_bytes.extend(struct.pack("<IIII", *lh))
        bsp_bytes.extend(struct.pack("<I", 1))  # map revision
        bsp_bytes.extend(body)

        with tempfile.TemporaryDirectory() as tmp:
            bsp_path = Path(tmp) / "pl_pak_test.bsp"
            bsp_path.write_bytes(bytes(bsp_bytes))

            scene = build_preview_scene(bsp_path, catalog=None, include_prop_meshes=False)
            self.assertEqual(scene.map_name, "pl_pak_test")
            # Both worldspawn face and visible func_brush face (2 triangles each = 4 triangles)
            self.assertEqual(scene.stats["bsp_triangle_count"], 4)
            self.assertIn("GREEK/MARBLE_FLOOR", scene.textures)
            self.assertIn("NATURE/CLIFF_BLEND_WVT_PATCH", scene.textures)
            self.assertEqual(scene.stats["textures_loaded"], 2)
            # func_brush quad should be translated up to Z=128
            self.assertAlmostEqual(scene.bounds_max[2], 128.0, places=1)

    def test_truncated_bsp_and_nav_and_malformed_binary_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_bsp = Path(tmp) / "trunc.bsp"
            bad_bsp.write_bytes(struct.pack("<4sI", VBSP_MAGIC, 20) + b"\x00" * 32)
            with self.assertRaises(BSPFormatError):
                extract_bsp_preview_geometry(bad_bsp)

        # Truncated nav mesh trailing skip fields must raise ValueError
        full_nav = _build_full_v16_nav([{"id": 1, "nw": (0.0, 0.0, 0.0), "se": (64.0, 64.0, 0.0)}])
        with self.assertRaises(ValueError):
            parse_nav_mesh_bytes(full_nav[:-6])

        # Self-loop must not be misclassified as ONE_WAY_TRAP
        self_loop_nav = _build_full_v16_nav(
            [{"id": 7, "nw": (0.0, 0.0, 0.0), "se": (64.0, 64.0, 0.0), "conns": [[7], [], [], []]}]
        )
        nm = parse_nav_mesh_bytes(self_loop_nav)
        self.assertIn("ISOLATED_QUAD", nm.areas[0].snag_reasons)
        self.assertNotIn("ONE_WAY_TRAP", nm.areas[0].snag_reasons)

        # VTF with corrupt header_size=0 must return None rather than decoding header bytes
        bad_vtf = bytearray(128)
        struct.pack_into("<4sIIIHHIIHH", bad_vtf, 0, b"VTF\x00", 7, 2, 0, 4, 4, 0, 1, 0, 0)
        struct.pack_into("<iBiBB", bad_vtf, 52, FMT_RGBA8888, 1, -1, 0, 0)
        self.assertIsNone(decode_vtf_to_png(bytes(bad_vtf)))

        # Corrupt VVD / VTX / MDL negative offsets must not read backwards via negative unpack_from offsets
        vvd_neg = bytearray(64 + 48)
        struct.pack_into("<4siii8iiiii", vvd_neg, 0, b"IDSV", 4, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, -48, 0)
        self.assertEqual(_parse_vvd_vertices(bytes(vvd_neg), 0), [])

        vtx_neg = bytearray(48)
        struct.pack_into("<iiHHi5i", vtx_neg, 0, 7, 0, 0, 0, 1, 0, 1, 0, 1, -8)
        self.assertEqual(_extract_vtx_triangles(bytes(vtx_neg), [[(0, [(0, 0)])]], [""], [(0.0,) * 8], 0, 100)[3], [])

        mdl_neg = bytearray(300)
        mdl_neg[:4] = b"IDST"
        struct.pack_into("<ii", mdl_neg, 232, 1, 240)
        struct.pack_into("<iiii", mdl_neg, 240, 0, 1, 1, -500)
        _mins, _maxs, bps = _parse_mdl_header_and_meshes(bytes(mdl_neg))
        self.assertEqual(bps, [[]])

    def test_vmf_parser_scientific_notation_and_malformed_connections(self) -> None:
        vmf_text = (
            'world\n{\n'
            '  "classname" "worldspawn"\n'
            '  solid\n  {\n    "id" "1"\n'
            '    side\n    {\n'
            '      "id" "1"\n'
            '      "plane" "(0 0 1e+02) (0 64 100) (64 64 100)"\n'
            '      "material" "DEV/DEV_MEASUREGENERIC01B"\n'
            '      "uaxis" "[1 6.12323e-17 0 0] 0.25"\n'
            '      "vaxis" "[0 -1 0 0] 0.25"\n'
            '    }\n'
            '    side\n    {\n'
            '      "id" "2"\n'
            '      "plane" "(0 64 0) (0 0 0) (64 0 0)"\n'
            '      "material" "DEV/DEV_MEASUREGENERIC01B"\n'
            '    }\n'
            '    side\n    {\n'
            '      "id" "3"\n'
            '      "plane" "(0 0 0) (0 64 0) (0 64 100)"\n'
            '      "material" "DEV/DEV_MEASUREGENERIC01B"\n'
            '    }\n'
            '    side\n    {\n'
            '      "id" "4"\n'
            '      "plane" "(64 64 0) (64 0 0) (64 0 100)"\n'
            '      "material" "DEV/DEV_MEASUREGENERIC01B"\n'
            '    }\n'
            '    side\n    {\n'
            '      "id" "5"\n'
            '      "plane" "(0 64 0) (64 64 0) (64 64 100)"\n'
            '      "material" "DEV/DEV_MEASUREGENERIC01B"\n'
            '    }\n'
            '    side\n    {\n'
            '      "id" "6"\n'
            '      "plane" "(64 0 0) (0 0 0) (0 0 100)"\n'
            '      "material" "DEV/DEV_MEASUREGENERIC01B"\n'
            '    }\n'
            '  }\n'
            '}\n'
            'entity\n{\n'
            '  "id" "bad"\n'
            '  "classname" "logic_relay"\n'
            '  "origin" "0 0 16"\n'
            '  connections\n  {\n'
            '    "OnTrigger" "target1,RunScriptCode,fn(1,2),not_a_float,bad_int"\n'
            '  }\n'
            '}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sci.vmf"
            p.write_text(vmf_text, encoding="utf-8")
            vmf = parse_vmf_file(p)
            self.assertEqual(len(vmf.world_brushes), 1)
            self.assertEqual(len(vmf.world_brushes[0].sides), 6)
            self.assertEqual(vmf.world_brushes[0].sides[0].p1, (0.0, 0.0, 100.0))
            self.assertEqual(len(vmf.entities), 1)
            self.assertNotIn("id", vmf.entities[0].properties)
            self.assertEqual(vmf.entities[0].connections[0].delay, 0.0)
            self.assertEqual(vmf.entities[0].connections[0].refire, -1)

    def test_server_input_validation_path_traversal_and_reload_resilience(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            map_script = tmp_path / "live_test.py"
            valid_script = (
                "from tf2_forge.maps.builder import MapBuilder\n"
                "def build():\n"
                "    m = MapBuilder()\n"
                "    m.add_skybox_shell((-256, -256, 0), (256, 256, 256))\n"
                "    m.add_team_spawn('red', (0, 0, 16))\n"
                "    return m.build()\n"
            )
            map_script.write_text(valid_script, encoding="utf-8")

            # Fake TF2 install root with a secret file outside tf/maps/
            tf2_root = tmp_path / "tf2"
            (tf2_root / "tf" / "maps").mkdir(parents=True)
            (tf2_root / "bin").mkdir(parents=True)
            outside_file = tmp_path / "secret.bsp"
            outside_file.write_bytes(b"not a bsp")
            fake_install = TF2Install(root=tf2_root)

            srv, state = create_preview_server(
                map_script,
                install=fake_install,
                port=0,
                include_prop_meshes=False,
                notes_dir=tmp_path / "notes",
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"

                # Non-dict JSON body, invalid pos, and NaN must return 400 Bad Request
                for bad_body in (
                    b"[]",
                    json.dumps({"pos": [1, 2], "text": "short"}).encode("utf-8"),
                    b'{"pos": [NaN, 0, 0], "text": "nan"}',
                ):
                    req = urllib.request.Request(
                        f"{base}/api/notes",
                        data=bad_body,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(req, timeout=5)
                    self.assertEqual(ctx.exception.code, 400)
                    ctx.exception.close()

                # Path traversal on /api/assets/from-map must return 404
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"{base}/api/assets/from-map?map=../../../secret.bsp", timeout=5)
                self.assertEqual(ctx.exception.code, 404)
                ctx.exception.close()

                # Non-dict/non-list notes file must not crash load_notes
                state.notes_path.parent.mkdir(parents=True, exist_ok=True)
                state.notes_path.write_text('"corrupt"', encoding="utf-8")
                self.assertEqual(state.load_notes(), [])

                # Mid-edit syntax error during live poll must keep server alive and recover on fix
                map_script.write_text("def build(:\n", encoding="utf-8")
                os.utime(map_script, (map_script.stat().st_atime + 2, map_script.stat().st_mtime + 2))
                poll_err = json.loads(urllib.request.urlopen(f"{base}/api/poll", timeout=5).read().decode("utf-8"))
                self.assertFalse(poll_err["changed"])
                self.assertEqual(poll_err["version"], 1)
                self.assertIn("error", poll_err)

                map_script.write_text(valid_script, encoding="utf-8")
                os.utime(map_script, (map_script.stat().st_atime + 5, map_script.stat().st_mtime + 5))
                poll_ok = json.loads(urllib.request.urlopen(f"{base}/api/poll", timeout=5).read().decode("utf-8"))
                self.assertTrue(poll_ok["changed"])
                self.assertEqual(poll_ok["version"], 2)
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2.0)

    def test_mdl_vvd_fixup_multi_mesh_lod1_uses_compacted_mesh_offsets(self) -> None:
        # Synthetic 2-mesh model with VVD fixups where LOD 0 has 6+6=12 verts (mesh 1 at offset 6)
        # and LOD 1 compacts to 3+3=6 verts (mesh 1 MUST index compacted offset 3, not LOD-0 offset 6!).
        mdl_bodyparts = [[(0, [(0, 0, (6, 3, 0, 0, 0, 0, 0, 0)), (6, 1, (6, 3, 0, 0, 0, 0, 0, 0))])]]
        # 6 compacted LOD-1 vertices: mesh 0 triangle at X=0..10, mesh 1 triangle at X=100..110
        vvd_verts = [
            (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
            (10.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0),
            (0.0, 10.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0),
            (100.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
            (110.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0),
            (100.0, 10.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0),
        ]
        # Build minimal VTX v7 with 1 bodypart, 1 model, 2 LODs (LOD 0 empty, LOD 1 has 2 meshes of 1 tri each)
        vtx = bytearray()
        # Header (36 bytes): bodypart at offset 36
        vtx.extend(struct.pack("<iiHHi5i", 7, 0, 0, 0, 1, 0, 1, 0, 1, 36))
        # Bodypart at 36 (8 bytes): 1 model at rel +8 -> 44
        vtx.extend(struct.pack("<ii", 1, 8))
        # Model at 44 (8 bytes): 2 LODs at rel +8 -> 52
        vtx.extend(struct.pack("<ii", 2, 8))
        # LOD 0 at 52 (12 bytes): 0 meshes
        vtx.extend(struct.pack("<iif", 0, 0, 0.0))
        # LOD 1 at 64 (12 bytes): 2 meshes at rel +12 -> 76
        vtx.extend(struct.pack("<iif", 2, 12, 10.0))
        # Mesh 0 at 76 (9 bytes): 1 stripgroup at rel +18 -> 94
        # Mesh 1 at 85 (9 bytes): 1 stripgroup at rel +78 -> 163
        mesh0_pos = len(vtx)
        vtx.extend(struct.pack("<iiB", 1, 18, 0))
        mesh1_pos = len(vtx)
        vtx.extend(struct.pack("<iiB", 1, 9 + 69, 0))
        for _ in range(2):
            sg_pos = len(vtx)
            # StripGroup (25 bytes): 3 verts at +25, 3 indices at +52, 1 strip at +58 -> total 25+27+6+27? wait 25+27+6+27=85!
            # Recalculate: 25 (sg) + 27 (3 verts * 9) + 6 (3 indices * 2) + 27 (1 strip) = 85 bytes
            vtx.extend(struct.pack("<iiiiiiB", 3, 25, 3, 52, 1, 58, 0))
            for vi in range(3):
                vtx.extend(struct.pack("<3BBH3B", 0, 0, 0, 1, vi, 0, 0, 0))
            vtx.extend(struct.pack("<3H", 0, 1, 2))
            vtx.extend(struct.pack("<iiiihBii", 3, 0, 3, 0, 1, 0x01, 0, 0))
        # Fix mesh1 stripgroup offset (mesh0 at 76 -> sg0 at 94; sg1 at 94+85=179 -> rel to mesh1(85) is 94)
        struct.pack_into("<iiB", vtx, mesh1_pos, 1, (mesh0_pos + 18 + 85) - mesh1_pos, 0)

        pos, _norm, _uv, idx, subs = _extract_vtx_triangles(
            bytes(vtx),
            mdl_bodyparts,
            ["MAT_A", "MAT_B"],
            vvd_verts,
            target_lod=1,
            max_triangles=100,
            vvd_has_fixups=True,
            vvd_lod=1,
        )
        self.assertEqual(len(idx), 6)
        self.assertEqual([s["material"] for s in subs], ["MAT_A", "MAT_B"])
        self.assertEqual(max(pos[0::3]), 110.0)

    def test_func_detail_stairs_and_decks_render_as_world_brushes(self) -> None:
        from tf2_forge.maps.kit import add_deck, add_stairs

        m = MapBuilder()
        m.add_skybox_shell((-512, -512, 0), (512, 512, 384))
        m.add_sun()
        add_deck(m, -128, -128, 128, 128, z=128, top_material="WOOD/WOOD_FLOOR002", label="upper_deck")
        add_stairs(
            m,
            (128, -64, 0),
            (256, 64, 128),
            ascend_toward="-x",
            tread_material="METAL/METALSTAIR001A",
            step_height=16.0,
            solid=False,
            label="test_stairs",
        )
        vmf = m.build()

        with tempfile.TemporaryDirectory() as tmp:
            vmf_path = Path(tmp) / "detail_test.vmf"
            vmf_path.write_text(vmf.to_vmf_text(), encoding="utf-8")
            scene = build_preview_scene(vmf_path, include_prop_meshes=False, include_textures=False)

        self.assertFalse(any(e["classname"] == "func_detail" for e in scene.entities))
        world_brushes = [b for b in scene.brushes if b["category"] == "world"]
        clip_brushes = [b for b in scene.brushes if b["category"] == "clip"]
        self.assertTrue(
            any("WOOD/WOOD_FLOOR002" in (f["material"] for f in b["faces"]) and b["maxs"][2] == 128.0 for b in world_brushes)
        )
        # Individual stair treads are promoted as world brushes while the playerclip ramp stays clip
        step_brushes = [
            b for b in world_brushes if "METAL/METALSTAIR001A" in (f["material"] for f in b["faces"])
        ]
        self.assertGreaterEqual(len(step_brushes), 6)
        self.assertGreaterEqual(len(clip_brushes), 1)
        # All brush IDs must be unique across world + func_detail solids
        ids = [b["id"] for b in scene.brushes]
        self.assertEqual(len(ids), len(set(ids)))

    def test_live_lighting_extracts_sun_point_lights_and_fog(self) -> None:
        m = MapBuilder()
        m.add_skybox_shell((-512, -512, 0), (512, 512, 384))
        m.add_sun(pitch=-40.0, yaw=135.0, light="255 230 190 720", ambient="140 180 220 300")
        m.add_fog(origin=(0, 0, 128), color=(160, 190, 215), start=900.0, end=4800.0, density=0.5)
        m.add_light((128, -64, 160), color="64 220 245 420")
        m.add_light((-128, 64, 160), color="255 180 90 280")
        vmf = m.build()

        with tempfile.TemporaryDirectory() as tmp:
            vmf_path = Path(tmp) / "lit_test.vmf"
            vmf_path.write_text(vmf.to_vmf_text(), encoding="utf-8")
            scene = build_preview_scene(vmf_path, include_prop_meshes=False, include_textures=False)

        lg = scene.lighting
        self.assertTrue(lg["sun"]["has_entity"])
        # Sun vector points UP (+Z) toward the sun when pitch is negative
        self.assertGreater(lg["sun"]["dir"][2], 0.5)
        self.assertAlmostEqual(lg["sun"]["intensity"], 720.0 / 255.0, places=2)
        self.assertTrue(lg["fog"]["enabled"])
        self.assertEqual(lg["fog"]["start"], 900.0)
        self.assertEqual(lg["fog"]["end"], 4800.0)
        self.assertEqual(len(lg["lights"]), 2)
        # Brightest light sorted first
        self.assertEqual(lg["lights"][0]["origin"], [128.0, -64.0, 160.0])
        self.assertGreater(lg["lights"][0]["intensity"], lg["lights"][1]["intensity"])

    def test_render_material_classification_and_tonemap_extraction(self) -> None:
        from tf2_forge.render_material import (
            MODE_ADDITIVE,
            MODE_ALPHATEST,
            MODE_OPAQUE,
            MODE_TRANSLUCENT,
            MODE_WATER,
            classify_vmt,
            extract_tonemap_settings,
        )

        glass = classify_vmt("glass/glasswindow001a", "LightmappedGeneric", {"$basetexture": "glass/w1", "$translucent": "1"})
        self.assertEqual(glass.mode, MODE_TRANSLUCENT)
        self.assertFalse(glass.unlit)

        water = classify_vmt("water/water_2fort", "Water", {"$fogcolor": "{22 70 84}"})
        self.assertEqual(water.mode, MODE_WATER)
        self.assertEqual(water.basetexture, "__white__")
        self.assertAlmostEqual(water.water_color[2], 84.0 / 255.0, places=3)

        grate = classify_vmt("metal/grate01", "LightmappedGeneric", {"$basetexture": "metal/g1", "$alphatest": "1", "$nocull": "1"})
        self.assertEqual(grate.mode, MODE_ALPHATEST)
        self.assertTrue(grate.alpha_cutout)
        self.assertTrue(grate.nocull)

        neon = classify_vmt("passtime/neons/neon_green_solid", "UnlitGeneric", {"$basetexture": "passtime/neons/g"})
        self.assertEqual(neon.mode, MODE_OPAQUE)
        self.assertTrue(neon.unlit)

        add_glow = classify_vmt("sprites/glow", "UnlitGeneric", {"$basetexture": "sprites/g", "$additive": "1"})
        self.assertEqual(add_glow.mode, MODE_ADDITIVE)
        self.assertTrue(add_glow.unlit)

        tinted = classify_vmt("dev/t", "LightmappedGeneric", {"$basetexture": "dev/t", "$color2": "[0.5 0.25 1.0]", "$alpha": "0.6"})
        self.assertEqual(tinted.mode, MODE_TRANSLUCENT)
        self.assertAlmostEqual(tinted.tint[0], 0.5, places=3)
        self.assertAlmostEqual(tinted.tint[3], 0.6, places=3)

        self.assertTrue(classify_vmt("TOOLS/TOOLSNODRAW", "LightmappedGeneric", {}).skip)

        # Tonemap defaults vs configured env_tonemap_controller
        m_default = MapBuilder()
        m_default.add_skybox_shell((-256, -256, 0), (256, 256, 256))
        tm_def = extract_tonemap_settings(m_default.build().entities, is_hdr=True)
        self.assertFalse(tm_def["has_controller"])
        self.assertEqual(tm_def["bloom_scale"], 1.0)

        m_cfg = MapBuilder()
        m_cfg.add_skybox_shell((-256, -256, 0), (256, 256, 256))
        m_cfg.add_tonemap_controller(bloom_scale=0.28, auto_exposure_min=0.75, auto_exposure_max=1.35)
        tm_cfg = extract_tonemap_settings(m_cfg.build().entities, is_hdr=True)
        self.assertTrue(tm_cfg["has_controller"])
        self.assertAlmostEqual(tm_cfg["bloom_scale"], 0.28, places=3)
        self.assertAlmostEqual(tm_cfg["auto_exposure_min"], 0.75, places=3)
        self.assertAlmostEqual(tm_cfg["auto_exposure_max"], 1.35, places=3)

    def test_scene_promotes_visible_brush_entities_pickups_skins_and_ropes(self) -> None:
        from tf2_forge.maps.vmf import Brush, Entity

        m = MapBuilder()
        m.add_skybox_shell((-512, -512, 0), (512, 512, 384))
        m.add_sun()
        m.add_tonemap_controller(bloom_scale=0.3)
        # Visible func_door + func_brush should render as solid world brushes
        m.vmf.entities.append(
            Entity(
                classname="func_door",
                properties={"targetname": "gate_a", "movedir": "-90 0 0"},
                brushes=[Brush.box((-64, 0, 0), (64, 16, 128), material="METAL/METALDOOR001")],
            )
        )
        m.vmf.entities.append(
            Entity(
                classname="func_brush",
                properties={"targetname": "glass_pane"},
                brushes=[Brush.box((128, 0, 0), (192, 64, 64), material="GLASS/GLASSWINDOW001A")],
            )
        )
        # Skinned & scaled prop + pickup + hanging rope
        locker = m.add_prop("models/props_gameplay/resupply_locker.mdl", (0, -128, 0), angles=(0, 90, 0), skin=1)
        locker.classname = "prop_dynamic"
        locker.properties["modelscale"] = "1.25"
        m.add_pickup("health_medium", (96, -128, 0))
        m.add_rope((-128, 0, 240), (128, 0, 240), slack=140.0, width=2.0)
        vmf = m.build()

        with tempfile.TemporaryDirectory() as tmp:
            vmf_path = Path(tmp) / "parity_unit.vmf"
            vmf_path.write_text(vmf.to_vmf_text(), encoding="utf-8")
            scene = build_preview_scene(vmf_path, include_prop_meshes=False, include_textures=False)

        world_mats = {f["material"] for b in scene.brushes if b["category"] == "world" for f in b["faces"]}
        self.assertIn("METAL/METALDOOR001", world_mats)
        self.assertIn("GLASS/GLASSWINDOW001A", world_mats)

        lockers = [e for e in scene.entities if "resupply_locker" in (e.get("model") or "")]
        self.assertEqual(len(lockers), 1)
        self.assertEqual(lockers[0]["skin"], 1)
        self.assertAlmostEqual(lockers[0]["scale"], 1.25, places=3)
        self.assertTrue(lockers[0]["model"].endswith("#s1b0"))

        medkits = [e for e in scene.entities if e["classname"] == "item_healthkit_medium"]
        self.assertEqual(len(medkits), 1)
        self.assertEqual(medkits[0]["model"], "models/items/medkit_medium.mdl")

        self.assertEqual(len(scene.ropes), 1)
        self.assertGreaterEqual(len(scene.ropes[0]["points"]), 9)
        self.assertAlmostEqual(scene.ropes[0]["width"], 2.0, places=2)
        # Midpoint should sag below endpoint Z=240
        mid_z = scene.ropes[0]["points"][len(scene.ropes[0]["points"]) // 2][2]
        self.assertLess(mid_z, 238.0)
        self.assertAlmostEqual(scene.lighting["tonemap"]["bloom_scale"], 0.3, places=3)

    def test_texture_transform_source_fov_and_dx9_vmt_resolution(self) -> None:
        from tf2_forge.render_material import (
            classify_vmt,
            parse_texture_transform,
            resolve_vmt_from_catalog,
            source_horizontal_fov,
        )

        # Source 4:3 fov 75 at 16:9 -> ~91.31 deg
        self.assertAlmostEqual(source_horizontal_fov(75.0, 16.0 / 9.0), 91.31, places=1)

        # $basetexturetransform parsing ("center .5 .5 scale 4 4 rotate 45 translate 0 0")
        a, b, c, d, tx, ty = parse_texture_transform("center .5 .5 scale 4 4 rotate 45 translate 0 0")
        self.assertAlmostEqual(a, 4.0 * 0.70710678, places=3)
        self.assertAlmostEqual(b, -4.0 * 0.70710678, places=3)
        self.assertAlmostEqual(c, 4.0 * 0.70710678, places=3)
        self.assertAlmostEqual(d, 4.0 * 0.70710678, places=3)
        # Center (0.5, 0.5) is a fixed point
        self.assertAlmostEqual(a * 0.5 + b * 0.5 + tx, 0.5, places=4)
        self.assertAlmostEqual(c * 0.5 + d * 0.5 + ty, 0.5, places=4)

        # DX9 / HDR block merging matches studio/vtf.py
        vmt_map = {
            "test/metal": (
                '"LightmappedGeneric"\n{\n'
                '  "$basetexture" "metal/old"\n'
                '  "$envmap" "env_cubemap"\n'
                '  "$envmaptint" "[.6 .6 .6]"\n'
                '  "lightmappedgeneric_hdr_dx9"\n  {\n    "$envmaptint" "[.25 .25 .25]"\n  }\n'
                '}\n'
            )
        }
        spec = resolve_vmt_from_catalog(lambda name: vmt_map.get(name.lower()), "test/metal")
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertAlmostEqual(spec.reflect, 0.35 * 0.25, places=3)

        # Curly braces parse as 0..255 even when values <= 4 (e.g. water_underworld "{1 1 1}")
        w_spec = classify_vmt("water/dark", "Water", {"$fogcolor": "{1 1 1}"})
        self.assertLess(w_spec.water_color[0], 0.01)

        # Bracket tints above 1.0 are preserved without clamping
        bright = classify_vmt("dev/bright", "LightmappedGeneric", {"$basetexture": "dev/b", "$color2": "[2 1.5 1]"})
        self.assertAlmostEqual(bright.tint[0], 2.0, places=3)

    def test_resupply_locker_posed_mesh_matches_studio_mdl_orientation(self) -> None:
        from tf2_forge.assets import AssetCatalog
        from tf2_forge.config import find_tf2_install
        from tf2_forge.preview.mdl_mesh import extract_mdl_mesh

        try:
            install = find_tf2_install()
        except Exception:
            self.skipTest("TF2 install not available")
        try:
            from tf2_forge.studio.files import GameFS
            from tf2_forge.studio.mdl import MDL
        except ImportError:
            self.skipTest("Optional studio dependencies not installed")

        mdl_path = "models/props_gameplay/resupply_locker.mdl"
        catalog = AssetCatalog.from_install(install)
        prev_mesh = extract_mdl_mesh(catalog, mdl_path, skin=0, posed=True)
        self.assertIsNotNone(prev_mesh)
        assert prev_mesh is not None
        self.assertTrue(prev_mesh.has_mesh)

        studio_mdl = MDL(GameFS(catalog), mdl_path)
        P, _N, _UV, _groups = studio_mdl.mesh(0, posed=True)
        s_mins = P.min(axis=0)
        s_maxs = P.max(axis=0)
        for axis in range(3):
            self.assertAlmostEqual(prev_mesh.mins[axis], float(s_mins[axis]), delta=0.25)
            self.assertAlmostEqual(prev_mesh.maxs[axis], float(s_maxs[axis]), delta=0.25)

    def test_wave2_selfillummask_overlays_sprites_beams_and_vmf_extraction(self) -> None:
        from tf2_forge.maps.vmf import Brush, Entity
        from tf2_forge.render_material import classify_vmt

        sim_spec = classify_vmt(
            "models/props_spytech/computer_wall02",
            "VertexLitGeneric",
            {
                "$basetexture": "models/props_spytech/computer_wall02_noalpha",
                "$selfillum": "1",
                "$selfillummask": "models/props_spytech/computer_wall02_selfillum",
            },
        )
        self.assertTrue(sim_spec.selfillum)
        self.assertEqual(sim_spec.selfillummask, "models/props_spytech/computer_wall02_selfillum")

        blend_spec = classify_vmt(
            "nature/blendgroundtograss007",
            "WorldVertexTransition",
            {
                "$basetexture": "nature/dirtground009",
                "$basetexture2": "nature/grass_07",
                "$blendmodulatetexture": "nature/grass_blendmask",
            },
        )
        self.assertEqual(blend_spec.basetexture, "nature/dirtground009")
        self.assertEqual(blend_spec.basetexture2, "nature/grass_07")
        self.assertEqual(blend_spec.blendmodulatetexture, "nature/grass_blendmask")

        m = MapBuilder()
        m.add_skybox_shell((-512, -512, 0), (512, 512, 384))
        wall = m.add_box((256, -128, 0), (288, 128, 192), material="BRICK/BRICKWALL001A")
        m.add_overlay(
            "SIGNS/HAZARD_YELLOW001",
            (256.0, 0.0, 96.0),
            basis_u=(0.0, 1.0, 0.0),
            basis_v=(0.0, 0.0, -1.0),
            basis_normal=(-1.0, 0.0, 0.0),
            half_u=32.0,
            half_v=32.0,
            target_brushes=[wall],
        )
        m.vmf.entities.append(
            Entity(
                classname="func_door_rotating",
                properties={"targetname": "rot_a", "origin": "128 0 48"},
                brushes=[Brush.box((124, -32, 0), (132, 32, 96), material="METAL/METALDOOR001")],
            )
        )
        m.vmf.entities.append(
            Entity(
                classname="env_sprite",
                properties={
                    "origin": "240 0 140",
                    "model": "sprites/light_glow03.vmt",
                    "rendercolor": "255 220 140",
                    "renderamt": "200",
                    "scale": "0.8",
                },
            )
        )
        m.vmf.entities.append(
            Entity(
                classname="point_spotlight",
                properties={
                    "origin": "240 -64 160",
                    "angles": "55 180 0",
                    "spotlightlength": "220",
                    "spotlightwidth": "48",
                    "rendercolor": "160 220 255",
                },
            )
        )
        m.add_rope((-128, 0, 200), (128, 0, 200), slack=120.0, width=6.0)
        vmf = m.build()

        with tempfile.TemporaryDirectory() as tmp:
            vmf_path = Path(tmp) / "wave2_unit.vmf"
            vmf_path.write_text(vmf.to_vmf_text(), encoding="utf-8")
            scene = build_preview_scene(vmf_path, include_prop_meshes=False, include_textures=False)

        self.assertEqual(len(scene.overlays), 1)
        self.assertEqual(scene.overlays[0]["material"], "SIGNS/HAZARD_YELLOW001")
        self.assertEqual(len(scene.sprites), 1)
        self.assertEqual(scene.sprites[0]["material"], "SPRITES/LIGHT_GLOW03")
        self.assertEqual(len(scene.beams), 1)
        self.assertEqual(scene.beams[0]["kind"], "spotlight")
        self.assertLess(scene.beams[0]["dir"][2], -0.5)  # +55 pitch points downward (-Z)
        self.assertEqual(len(scene.ropes), 1)
        self.assertAlmostEqual(scene.ropes[0]["width"], 6.0, places=2)
        world_mats = {f["material"] for b in scene.brushes if b["category"] == "world" for f in b["faces"]}
        self.assertIn("METAL/METALDOOR001", world_mats)

        # VMF pre-compile displacement subdivision + 3D skybox + env_lightglow fade extraction
        m2 = MapBuilder()
        m2.add_skybox_shell((-512, -512, -64), (512, 512, 384))
        m2.add_team_spawn("blu", (-256, 0, 16))
        m2.add_displacement_patch(
            (-128, -128, -16),
            (128, 128, 0),
            "NATURE/BLENDGROUNDTOGRASS007",
            height_fn=lambda x, y: 12.0,
            alpha_fn=lambda x, y: 200.0 if y > 0 else 20.0,
            power=2,
        )
        m2.add_skybox_shell((2048, -256, -64), (2560, 256, 256))
        m2.vmf.entities.append(
            Entity(
                classname="sky_camera",
                properties={"origin": "2304 0 0", "scale": "16", "fogenable": "1", "fogcolor": "178 198 214", "fogstart": "1200", "fogend": "6000", "fogmaxdensity": "0.5"},
            )
        )
        m2.add_box((2380, 60, -48), (2420, 100, 96), material="BRICK/BRICKWALL001A")
        m2.vmf.entities.append(
            Entity(
                classname="env_lightglow",
                properties={"origin": "0 0 120", "rendercolor": "255 200 120", "HorizontalGlowSize": "36", "MinDist": "24", "MaxDist": "300", "OuterMaxDist": "900"},
            )
        )
        with tempfile.TemporaryDirectory() as tmp2:
            p2 = Path(tmp2) / "vmf_disp_sky3d.vmf"
            p2.write_text(m2.build().to_vmf_text(), encoding="utf-8")
            sc2 = build_preview_scene(p2, include_prop_meshes=False, include_textures=False)
        self.assertEqual(len(sc2.bsp_world_tri_mats), 32)  # power=2 -> 4x4x2 = 32 triangles
        self.assertGreater(max(sc2.bsp_world_alphas), 0.7)
        self.assertIsNotNone(sc2.sky3d)
        self.assertTrue(sc2.sky3d["fog"]["enabled"])
        self.assertGreater(len(sc2.sky3d_world_tri_mats), 0)
        self.assertLess(sc2.bounds_max[0], 1000.0)  # 3D skybox excluded from playable bounds
        glows = [b for b in sc2.beams if b["kind"] == "glow"]
        self.assertEqual(len(glows), 1)
        self.assertEqual(glows[0]["mindist"], 24.0)
        self.assertEqual(glows[0]["outermaxdist"], 900.0)

    def test_compiled_bsp_ambient_cubes_sky3d_blends_and_atlas_capacity(self) -> None:
        from tf2_forge.config import find_tf2_install
        from tf2_forge.preview.bsp_scene import extract_bsp_preview_geometry

        parity_bsp = Path("build/parity_neon_showcase/parity_neon_showcase.bsp")
        if parity_bsp.exists():
            b = extract_bsp_preview_geometry(parity_bsp)
            self.assertIsNotNone(b["sky3d"])
            self.assertGreater(len(b["sky3d_tri_mats"]), 0)
            self.assertGreaterEqual(len(b["overlays"]), 1)
            self.assertGreater(max(b["world_alphas_flat"]), 0.5)
            self.assertIsNotNone(b["lightmap"])
            self.assertEqual(b["lightmap"]["overflow_count"], 0)
            dyns = [e for e in b["raw_entities"] if e["classname"] == "prop_dynamic"]
            self.assertGreaterEqual(len(dyns), 4)
            for d in dyns:
                self.assertEqual(len(d["ambient_cube"]), 18)
                self.assertIn(d["sun_vis"], (0.0, 1.0))

        try:
            install = find_tf2_install()
        except Exception:
            return
        upward = install.tf_dir / "maps" / "pl_upward.bsp"
        if upward.exists():
            ub = extract_bsp_preview_geometry(upward)
            self.assertIsNotNone(ub["lightmap"])
            self.assertEqual(ub["lightmap"]["overflow_count"], 0)
            self.assertGreater(len(ub["overlays"]), 100)
            self.assertIsNotNone(ub["sky3d"])
            self.assertTrue(ub["sky3d"]["fog"]["enabled"])
            self.assertGreater(len(ub["sky3d_tri_mats"]), 0)
            self.assertGreaterEqual(len(ub["sky3d_static_props"]), 55)
            # Playable bounds must stay tight (never polluted by remote out-of-bounds rooms)
            self.assertGreater(ub["bounds_min"][0], -5000.0)
            self.assertGreater(ub["bounds_min"][2], -3000.0)
            self.assertLess(ub["bounds_max"][0], 5500.0)

    def test_round5_texlights_packing_nz_zero_cache_invalidation_and_metered_rows(self) -> None:
        import base64 as _b64
        import math as _math
        from tf2_forge.preview.scene import PreviewScene
        from tf2_forge.preview.vmf_lightmap import _compute_vmf_bake_hash, _extract_texlights, parse_texlights

        # 1. Texlights parser & VRAD surface-light intensity formula
        table = parse_texlights("lights/white001 255 255 255 500 // comment\nforcetextureshadow props/foo.mdl\n")
        self.assertIn("lights/white001", table)
        self.assertNotIn("forcetextureshadow", table)
        self.assertAlmostEqual(table["lights/white001"][0], 500.0 / 255.0, places=4)
        sample_brush = [
            {
                "category": "world",
                "faces": [
                    {
                        "material": "LIGHTS/WHITE001",
                        "normal": [0.0, 0.0, -1.0],
                        "uaxis": [1, 0, 0, 0, 0.25],
                        "vaxis": [0, 1, 0, 0, 0.25],
                        "verts": [[0, 0, 128], [128, 0, 128], [128, 32, 128], [0, 32, 128]],
                    }
                ],
            }
        ]
        tlights = _extract_texlights(sample_brush, {"LIGHTS/WHITE001": {"orig_width": 64, "orig_height": 64}}, table, chop=64.0)
        # 128x32 face chops into two 64x32 cells (area=2048 each), k_tex = 1 / (0.25*0.25*64*64) = 1/256
        self.assertEqual(len(tlights), 2)
        expected_i = (500.0 / 255.0) * 2048.0 / (0.25 * 0.25 * 64.0 * 64.0)
        self.assertAlmostEqual(tlights[0]["color_lin"][0], expected_i, places=3)

        # 2. Compact binary packing preserves vertical-wall nz=0 normals & separates differing bodygroup geometry via CRC
        verts = []
        for i in range(60):
            verts.extend([float(i), 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.5, 0.5])  # vertical wall: nx=1, ny=0, nz=0!
        mesh_a = {
            "model_path": "models/test/prop.mdl",
            "positions": [float(i) for i in range(300)],
            "normals": [1.0, 0.0, 0.0] * 100,
            "uvs": [0.5, 0.5] * 100,
            "indices": [i % 100 for i in range(300)],
            "submeshes": [],
            "vertex_count": 100,
            "triangle_count": 100,
            "has_mesh": True,
        }
        mesh_b_same = dict(mesh_a)
        mesh_c_diff_body = dict(mesh_a, positions=[float(i + 1) for i in range(300)])
        sc = PreviewScene(
            map_name="pack_test",
            source_path=None,
            skyname="sky_tf2_04",
            bounds_min=(0, 0, 0),
            bounds_max=(100, 100, 100),
            brushes=[],
            entities=[],
            entity_io=[],
            payload_track=[],
            sightlines=[],
            prop_meshes={"a": mesh_a, "b": mesh_b_same, "c": mesh_c_diff_body},
            nav=None,
            diagnostics=[],
            camera_presets=[],
            bsp_world_verts=verts,
        )
        d = sc.to_dict()
        pack = d["bsp_world_verts_pack"]
        nrm_bytes = _b64.b64decode(pack["nrm_i8_b64"])
        nx0, ny0, nz0 = struct.unpack_from("<bbb", nrm_bytes, 0)
        self.assertEqual((nx0, ny0, nz0), (127, 0, 0))
        self.assertEqual(d["prop_meshes"]["b"].get("geom_ref"), "a")
        self.assertNotIn("geom_ref", d["prop_meshes"]["c"])  # different geometry despite equal counts!
        self.assertIn("uvs_f16_b64", d["prop_meshes"]["a"])

        # 3. VMF bake cache invalidates when ramp flips inside same AABB or displacement vertices change
        b1 = [{"category": "world", "mins": [0, 0, 0], "maxs": [64, 64, 64], "faces": [{"material": "M", "verts": [[0, 0, 0], [64, 0, 0], [64, 64, 64]]}]}]
        b2 = [{"category": "world", "mins": [0, 0, 0], "maxs": [64, 64, 64], "faces": [{"material": "M", "verts": [[0, 0, 64], [64, 0, 0], [64, 64, 0]]}]}]
        h1 = _compute_vmf_bake_hash(b1, [0.0] * 27, None, [], {}, [], [], [], [], {}, {})
        h2 = _compute_vmf_bake_hash(b2, [0.0] * 27, None, [], {}, [], [], [], [], {}, {})
        h3 = _compute_vmf_bake_hash(b1, [0.0] * 26 + [12.0], None, [], {}, [], [], [], [], {}, {})
        self.assertNotEqual(h1, h2)
        self.assertNotEqual(h1, h3)

        # 4. Studio top-down vs WebGL bottom-up metered row sets match exact count & symmetry
        exp_h = 45
        st_y0, st_y1 = int(exp_h * 0.075), int(exp_h * 0.925)
        gl_y0, gl_y1 = exp_h - _math.floor(exp_h * 0.925), exp_h - _math.floor(exp_h * 0.075)
        self.assertEqual(st_y1 - st_y0, gl_y1 - gl_y0)
        # Converting WebGL bottom-up row `y` to top-down `exp_h - 1 - y` maps `[gl_y0, gl_y1)` onto `[st_y0, st_y1)`!
        self.assertEqual({exp_h - 1 - y for y in range(gl_y0, gl_y1)}, set(range(st_y0, st_y1)))

        # 5. 2x2 adjacent power-3 displacement tiles stay separate (each 9x9, not merged into 16x16)
        m = MapBuilder()
        m.add_skybox_shell((-512, -512, -64), (512, 512, 384))
        m.add_sun()
        for ox in (-256, 0):
            for oy in (-256, 0):
                m.add_displacement_patch((ox, oy, -16), (ox + 256, oy + 256, 0), "NATURE/BLENDGROUNDTOGRASS007", height_fn=lambda x, y: 8.0, power=3)
        with tempfile.TemporaryDirectory() as tmp:
            vp = Path(tmp) / "disp_2x2.vmf"
            vp.write_text(m.build().to_vmf_text(), encoding="utf-8")
            sc_d = build_preview_scene(vp, include_prop_meshes=False, include_textures=True)
        # 4 tiles * 8*8*2 = 512 triangles -> 512*3 = 1536 vertices -> 3072 LUV floats
        self.assertEqual(len(sc_d.bsp_world_tri_mats), 512)
        if sc_d.lightmap is not None:
            self.assertEqual(len(sc_d.bsp_world_luvs), 3072)


if __name__ == "__main__":
    unittest.main()
