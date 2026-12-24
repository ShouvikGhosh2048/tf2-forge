"""Unit tests for Source Engine VBSP palette extraction (`assets from-map`)."""

from __future__ import annotations

import json
import lzma
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from tf2_forge.assets import AssetCatalog
from tf2_forge.bsp import (
    BSPFormatError,
    LUMP_ENTITIES,
    LUMP_GAME_LUMP,
    LUMP_TEXDATA_STRING_DATA,
    SPRP_LUMP_ID,
    VBSP_MAGIC,
    extract_bsp_palette,
    extract_bsp_payload_info,
    normalize_bsp_material,
)
from tf2_forge.cli import main as cli_main
from tf2_forge.config import TF2Install
from tf2_forge.vpk import VPK_INLINE_ARCHIVE
from tests.test_vpk import _build_vpk_dir


def _pack_source_lzma(data: bytes) -> bytes:
    """Wrap bytes in Source Engine's `LZMA` lump format (`LZMA` + actual + compressed + 5B props)."""
    alone = lzma.compress(data, format=lzma.FORMAT_ALONE)
    props = alone[:5]
    payload = alone[13:]  # FORMAT_ALONE header is 5B props + 8B uncompressed size
    return struct.pack("<4sII5s", b"LZMA", len(data), len(payload), props) + payload


def _build_synthetic_bsp(
    *,
    entities_text: str,
    materials: list[str],
    static_props: list[str],
    compress_lumps: bool = False,
) -> bytes:
    header_size = 8 + 64 * 16
    body = bytearray()
    lump_entries = [(0, 0, 0, 0)] * 64

    def _append_lump(idx: int, raw: bytes) -> None:
        blob = _pack_source_lzma(raw) if compress_lumps else raw
        off = header_size + len(body)
        body.extend(blob)
        lump_entries[idx] = (off, len(blob), 0, 0)

    _append_lump(LUMP_ENTITIES, entities_text.encode("latin-1") + b"\x00")
    _append_lump(LUMP_TEXDATA_STRING_DATA, ("\x00".join(materials) + "\x00").encode("latin-1"))

    # Build sprp payload (4-byte count + 128-byte fixed strings)
    sprp_raw = bytearray(struct.pack("<i", len(static_props)))
    for prop in static_props:
        enc = prop.encode("latin-1")[:127]
        sprp_raw.extend(enc + b"\x00" * (128 - len(enc)))
    sprp_blob = _pack_source_lzma(bytes(sprp_raw)) if compress_lumps else bytes(sprp_raw)

    # Game lump header points to absolute offset of sprp_blob
    gl_off = header_size + len(body)
    gl_header_len = 4 + 16
    sprp_abs_off = gl_off + gl_header_len
    gl_header = struct.pack("<i", 1) + struct.pack(
        "<4sHHii", SPRP_LUMP_ID, 1 if compress_lumps else 0, 10, sprp_abs_off, len(sprp_blob)
    )
    body.extend(gl_header)
    body.extend(sprp_blob)
    lump_entries[LUMP_GAME_LUMP] = (gl_off, gl_header_len + len(sprp_blob), 0, 0)

    header = bytearray(struct.pack("<4sI", VBSP_MAGIC, 20))
    for entry in lump_entries:
        header.extend(struct.pack("<IIII", *entry))
    return bytes(header + body)


class TestBSPPalette(unittest.TestCase):
    def test_normalize_cubemap_patched_material(self) -> None:
        self.assertEqual(
            normalize_bsp_material("maps/pl_upward/concrete/concretewall011_-128_512_64"),
            "concrete/concretewall011",
        )
        self.assertEqual(
            normalize_bsp_material("NATURE\\ROCKWALL001"),
            "NATURE/ROCKWALL001",
        )

    def test_extract_lzma_bsp_palette_and_shader_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "TF2"
            tf_dir = root / "tf"
            maps_dir = tf_dir / "maps"
            maps_dir.mkdir(parents=True)

            vpk_bytes, _ = _build_vpk_dir(
                [
                    ("vmt", "materials/brick", "wall028", b"", b'"LightmappedGeneric" { "$basetexture" "brick/wall028" }', VPK_INLINE_ARCHIVE, 1),
                    ("vmt", "materials/nature", "blend01", b"", b'"WorldVertexTransition" { "$basetexture" "nature/a" }', VPK_INLINE_ARCHIVE, 2),
                    ("mdl", "models/props_2fort", "crate01", b"", b"IDST", VPK_INLINE_ARCHIVE, 3),
                ]
            )
            (tf_dir / "tf2_misc_dir.vpk").write_bytes(vpk_bytes)

            entities = (
                '{\n"classname" "worldspawn"\n"skyname" "sky_upward"\n}\n'
                '{\n"classname" "light_environment"\n"pitch" "-50"\n"angles" "0 120 0"\n"_light" "255 240 200 500"\n}\n'
            )
            bsp_bytes = _build_synthetic_bsp(
                entities_text=entities,
                materials=[
                    "maps/pl_fake/brick/wall028_-64_128_32",
                    "NATURE/BLEND01",
                    "TOOLS/TOOLSNODRAW",
                    "CUSTOM_PACKED/ONLY_IN_BSP",
                ],
                static_props=[
                    "models/props_2fort/crate01.mdl",
                    "models/packed_only/custom_tree.mdl",
                ],
                compress_lumps=True,
            )
            bsp_path = maps_dir / "pl_fake.bsp"
            bsp_path.write_bytes(bsp_bytes)

            install = TF2Install(root=root)
            catalog = AssetCatalog.from_install(install, include_hl2=False, include_custom=False)
            palette = extract_bsp_palette(bsp_path, catalog=catalog)

            self.assertEqual(palette.skyname, "sky_upward")
            self.assertIsNotNone(palette.sun)
            assert palette.sun is not None
            self.assertEqual(palette.sun["pitch"], "-50")
            self.assertEqual(palette.brush_materials, ["brick/wall028"])
            self.assertEqual(palette.blend_materials, ["NATURE/BLEND01"])
            self.assertEqual(palette.static_props, ["models/props_2fort/crate01.mdl"])
            self.assertEqual(palette.skipped_packed_materials, 1)
            self.assertEqual(palette.skipped_packed_props, 1)

            # Verify CLI `assets from-map --json`
            buf = StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["--tf2-dir", str(root), "--no-hl2", "--no-custom", "assets", "from-map", "pl_fake", "--json"])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertTrue(data["ok"])
            self.assertEqual(data["skyname"], "sky_upward")
            self.assertEqual(data["brush_materials"], ["brick/wall028"])

    def test_invalid_bsp_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "not_a.bsp"
            bad.write_bytes(b"NOPE_NOT_VBSP")
            with self.assertRaises(BSPFormatError):
                extract_bsp_palette(bad)

            # Valid magic/version but truncated lump directory raises BSPFormatError (not struct.error)
            trunc = Path(tmp) / "trunc.bsp"
            trunc.write_bytes(struct.pack("<4sI", VBSP_MAGIC, 20) + b"\x00" * 32)
            with self.assertRaises(BSPFormatError):
                extract_bsp_palette(trunc)
            with self.assertRaises(BSPFormatError):
                extract_bsp_payload_info(trunc)

    def test_extract_payload_info_case_insensitive_keys_and_nodes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            entities = (
                '{\n"classname" "team_train_watcher"\n"targetname" "watcher_disabled"\n'
                '"startdisabled" "1"\n"train" "old_cart"\n"start_node" "x1"\n"goal_node" "x2"\n}\n'
                '{\n"classname" "team_train_watcher"\n"targetname" "watcher_active"\n'
                '"startdisabled" "0"\n"train" "Cart_Main"\n"start_node" "Path_Start"\n'
                '"goal_node" "Path_Goal"\n"linked_pathtrack_1" "Path_Goal"\n"linked_cp_1" "cp_final"\n}\n'
                '{\n"classname" "func_tracktrain"\n"targetname" "cart_main"\n"origin" "10 20 30"\n}\n'
                '{\n"classname" "path_track"\n"targetname" "path_start"\n"origin" "0 0 0"\n"target" "PATH_GOAL"\n}\n'
                '{\n"classname" "path_track"\n"targetname" "path_goal"\n"origin" "100 0 0"\n}\n'
                '{\n"classname" "team_round_timer"\n"targetname" "timer_off"\n"startdisabled" "1"\n"setup_length" "99"\n}\n'
                '{\n"classname" "team_round_timer"\n"targetname" "timer_on"\n"startdisabled" "0"\n"setup_length" "45"\n}\n'
            )
            bsp_path = Path(tmp) / "pl_case.bsp"
            bsp_path.write_bytes(
                _build_synthetic_bsp(entities_text=entities, materials=[], static_props=[])
            )
            info = extract_bsp_payload_info(bsp_path)
            self.assertEqual(info.watcher_name, "watcher_active")
            self.assertEqual(info.timer_name, "timer_on")
            self.assertEqual(info.setup_length, 45)
            self.assertEqual(info.ride_origin, (10.0, 20.0, 30.0))
            self.assertEqual(len(info.path_points), 2)
            self.assertAlmostEqual(info.total_track_length, 100.0)
            self.assertEqual(len(info.checkpoints), 1)
            self.assertEqual(info.checkpoints[0].cp_name, "cp_final")


if __name__ == "__main__":
    unittest.main()
