"""Unit tests for #12 2D/3D Web Map, Nav-Mesh, MDL 3D Mesh, and Asset Previewer."""

from __future__ import annotations

import io
import json
import struct
import tempfile
import threading
import unittest
import urllib.request
import zipfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from tf2_forge.assets import AssetCatalog, AssetEntry, parse_vmt_text
from tf2_forge.bsp import LUMP_ENTITIES, LUMP_TEXDATA_STRING_DATA, VBSP_MAGIC
from tf2_forge.cli import build_parser, main as cli_main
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
)
from tf2_forge.preview.nav_mesh import parse_nav_mesh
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


if __name__ == "__main__":
    unittest.main()
