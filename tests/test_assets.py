"""Unit tests for the TF2 Asset Catalog, inspectors, and CLI."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from tf2_forge.assets import (
    AssetCatalog,
    AssetEntry,
    inspect_asset,
    parse_mdl_header,
    parse_vmt_text,
    parse_vtf_header,
)
from tf2_forge.cli import main as cli_main
from tf2_forge.config import TF2Install, find_tf2_install
from tf2_forge.vpk import VPK_INLINE_ARCHIVE
from tests.test_vpk import _build_vpk_dir


def _fake_mdl_bytes(name: str = "props_test/crate.mdl") -> bytes:
    return struct.pack(
        "<4sii64si3f3f3f3f3f3fiii",
        b"IDST",
        48,
        0x123456,
        name.encode("utf-8"),
        256,
        0.0, 0.0, 0.0,      # eye
        0.0, 0.0, 16.0,     # illum
        -16.0, -16.0, 0.0,  # hull_min
        16.0, 16.0, 32.0,   # hull_max
        -16.0, -16.0, 0.0,  # view_min
        16.0, 16.0, 32.0,   # view_max
        0x00000010,         # flags
        2,                  # numbones
        164,                # boneindex
    )


def _fake_vtf_bytes(width: int = 512, height: int = 256, fmt_id: int = 13) -> bytes:
    return struct.pack(
        "<4sIIIHHIHH4x3f4xfIB",
        b"VTF\x00",
        7,
        4,
        80,
        width,
        height,
        0x2000,
        1,
        0,
        0.5, 0.4, 0.3,
        1.0,
        fmt_id,
        9,
    )


class TestAssetCatalogAndInspectors(unittest.TestCase):
    def _create_fake_install(self, root: Path) -> TF2Install:
        tf_dir = root / "tf"
        hl2_dir = root / "hl2"
        custom_mod = tf_dir / "custom" / "my_pack" / "materials" / "custom_tex"
        maps_dir = tf_dir / "maps"
        for d in (tf_dir, hl2_dir, custom_mod, maps_dir):
            d.mkdir(parents=True, exist_ok=True)

        vmt_bytes = (
            '"LightmappedGeneric"\n'
            '{\n'
            '    "$basetexture" "concrete/wall01"\n'
            '    "$surfaceprop" "concrete"\n'
            '    "%keywords" "tf"\n'
            '}\n'
        ).encode("utf-8")

        tf_vpk, _ = _build_vpk_dir(
            [
                ("mdl", "models/props_2fort", "miningcrate001", b"", _fake_mdl_bytes(), VPK_INLINE_ARCHIVE, 1),
                ("vmt", "materials/concrete", "wall01", b"", vmt_bytes, VPK_INLINE_ARCHIVE, 2),
                ("vtf", "materials/concrete", "wall01", b"", _fake_vtf_bytes(), VPK_INLINE_ARCHIVE, 3),
            ]
        )
        (tf_dir / "tf2_misc_dir.vpk").write_bytes(tf_vpk)

        hl2_vpk, _ = _build_vpk_dir(
            [
                ("vmt", "materials/tools", "toolsnodraw", b"", b'"LightmappedGeneric" { "$basetexture" "tools/nodraw" }', VPK_INLINE_ARCHIVE, 4),
                # Same path as tf/ should be overridden by tf/ precedence
                ("vmt", "materials/concrete", "wall01", b"", b'"OldShader" {}', VPK_INLINE_ARCHIVE, 5),
            ]
        )
        (hl2_dir / "hl2_misc_dir.vpk").write_bytes(hl2_vpk)

        (custom_mod / "neon.vmt").write_text('"UnlitGeneric" { "$basetexture" "custom_tex/neon" }\n', encoding="utf-8")
        (maps_dir / "koth_test.bsp").write_bytes(b"VBSP")

        return TF2Install(root=root)

    def test_catalog_precedence_search_tree_and_extract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            install = self._create_fake_install(root / "TF2")
            catalog = AssetCatalog.from_install(install)

            # Precedence: tf overrides hl2
            wall = catalog.get("concrete/wall01")  # Hammer shorthand
            self.assertIsNotNone(wall)
            assert wall is not None
            self.assertEqual(wall.source, "tf/tf2_misc_dir.vpk")

            # Custom loose file & map discovery
            neon = catalog.get("materials/custom_tex/neon.vmt")
            self.assertIsNotNone(neon)
            assert neon is not None
            neon_info = inspect_asset(neon)
            self.assertEqual(neon_info["vmt"]["shader"], "UnlitGeneric")
            self.assertEqual(neon_info["vmt"]["params"]["$basetexture"], "custom_tex/neon")
            self.assertIsNotNone(catalog.get("maps/koth_test.bsp"))
            self.assertIsNotNone(catalog.get("tools/toolsnodraw"))

            # Multi-term search & shader filter
            hits, total = catalog.search("2fort crate", kind="model")
            self.assertEqual(total, 1)
            self.assertEqual(hits[0].path, "models/props_2fort/miningcrate001.mdl")

            lg_hits, lg_total = catalog.search("", shader="LightmappedGeneric")
            self.assertEqual(lg_total, 2)
            self.assertEqual({h.path for h in lg_hits}, {"materials/concrete/wall01.vmt", "materials/tools/toolsnodraw.vmt"})
            ug_hits, ug_total = catalog.search("", shader="unlitgeneric")
            self.assertEqual(ug_total, 1)
            self.assertEqual(ug_hits[0].path, "materials/custom_tex/neon.vmt")

            # Tree browsing
            mat_nodes = catalog.tree("materials")
            names = [n.name for n in mat_nodes]
            self.assertEqual(names, ["concrete", "custom_tex", "tools"])

            # Inspectors
            mdl_info = inspect_asset(hits[0])
            self.assertEqual(mdl_info["mdl"]["hull_size_hu"], (32.0, 32.0, 32.0))
            self.assertEqual(mdl_info["mdl"]["bones"], 2)

            vtf_entry = catalog.get("materials/concrete/wall01.vtf")
            assert vtf_entry is not None
            vtf_info = inspect_asset(vtf_entry)
            self.assertEqual(vtf_info["vtf"]["width"], 512)
            self.assertEqual(vtf_info["vtf"]["height"], 256)
            self.assertEqual(vtf_info["vtf"]["format"], "DXT1")

            vmt_info = inspect_asset(wall)
            self.assertEqual(vmt_info["vmt"]["shader"], "LightmappedGeneric")
            self.assertEqual(vmt_info["vmt"]["params"]["$surfaceprop"], "concrete")

            # Extraction
            out_dir = root / "out"
            written = catalog.extract([hits[0]], out_dir)
            self.assertEqual(len(written), 1)
            self.assertTrue(written[0].is_file())

    def test_cli_json_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._create_fake_install(root / "TF2")
            buf = StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["--tf2-dir", str(root / "TF2"), "assets", "search", "crate", "--json"])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["total"], 1)

            # Check missing returns exit code 1
            buf2 = StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["--tf2-dir", str(root / "TF2"), "assets", "check", "models/nope.mdl", "--json"])
            self.assertEqual(rc2, 1)

    def test_header_parsers_handle_bad_magic(self) -> None:
        self.assertIsNone(parse_mdl_header(b"BAD!" + b"\x00" * 200))
        self.assertIsNone(parse_vtf_header(b"BAD!" + b"\x00" * 100))
        parsed = parse_vmt_text("\ufeff// comment\nUnlitGeneric\n{\n $basetexture foo/bar\n}\n")
        self.assertEqual(parsed["shader"], "UnlitGeneric")
        self.assertEqual(parsed["params"]["$basetexture"], "foo/bar")

        # High-bit MDL flags must format as unsigned hex
        high_flag_mdl = bytearray(_fake_mdl_bytes())
        struct.pack_into("<i", high_flag_mdl, 152, -0x7FFFFFFF)
        mdl = parse_mdl_header(bytes(high_flag_mdl))
        assert mdl is not None
        self.assertEqual(mdl["flags"], "0x80000001")

    def test_edge_cases_config_catalog_and_cli_limits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Invalid explicit --tf2-dir must raise instead of falling back to Steam/TF2_DIR
            with self.assertRaises(FileNotFoundError):
                find_tf2_install(root / "does_not_exist")

            # Disk AssetEntry.read_head(<=0) returns empty bytes
            disk_file = root / "sample.txt"
            disk_file.write_bytes(b"hello world")
            disk_entry = AssetEntry(
                path="sample.txt",
                extension="txt",
                kind="data",
                source="custom/test",
                size=11,
                disk_path=disk_file,
            )
            self.assertEqual(disk_entry.read_head(0), b"")
            self.assertEqual(disk_entry.read_head(-5), b"")

            # Tree merges case-variant directory names
            cat = AssetCatalog(
                {
                    "materials/concrete/a.vmt": AssetEntry("materials/Concrete/a.vmt", "vmt", "material", "s1", 10),
                    "materials/concrete/b.vmt": AssetEntry("materials/concrete/b.vmt", "vmt", "material", "s2", 20),
                },
                ["s1", "s2"],
            )
            nodes = cat.tree("materials")
            self.assertEqual(len(nodes), 1)
            self.assertEqual(nodes[0].file_count, 2)
            self.assertEqual(nodes[0].total_bytes, 30)

            # Extract refuses paths resolving to output_dir itself
            dot_entry = AssetEntry(".", "", "other", "test", 5, disk_path=disk_file)
            with self.assertRaises(ValueError):
                cat.extract([dot_entry], root / "out")

            # Negative --limit fails cleanly with JSON error
            self._create_fake_install(root / "TF2")
            buf = StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["--tf2-dir", str(root / "TF2"), "assets", "search", "--limit", "-1", "--json"])
            self.assertEqual(rc, 1)
            err = json.loads(buf.getvalue())
            self.assertFalse(err["ok"])
            self.assertEqual(err["error"]["code"], "ValueError")


if __name__ == "__main__":
    unittest.main()
