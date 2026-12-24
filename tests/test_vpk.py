"""Unit tests for the native VPK v1/v2 reader using synthetic binary fixtures."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from tf2_forge.vpk import (
    VPK_ENTRY_TERMINATOR,
    VPK_INLINE_ARCHIVE,
    VPK_SIGNATURE,
    VPKArchive,
    VPKFormatError,
)


def _build_vpk_dir(
    entries: list[tuple[str, str, str, bytes, bytes, int, int]],
    *,
    version: int = 2,
) -> tuple[bytes, dict[int, bytes]]:
    """Build synthetic VPK directory bytes and external archive chunk payloads.

    Each entry tuple is: (ext, directory, filename, preload, payload, archive_index, crc).
    """
    # Group by ext -> dir -> list of entries
    grouped: dict[str, dict[str, list[tuple[str, bytes, bytes, int, int]]]] = {}
    for ext, directory, filename, preload, payload, archive_idx, crc in entries:
        grouped.setdefault(ext, {}).setdefault(directory, []).append(
            (filename, preload, payload, archive_idx, crc)
        )

    inline_blob = bytearray()
    external_blobs: dict[int, bytearray] = {}
    tree = bytearray()

    for ext, dirs in grouped.items():
        tree.extend(ext.encode("utf-8") + b"\x00")
        for directory, files in dirs.items():
            tree.extend(directory.encode("utf-8") + b"\x00")
            for filename, preload, payload, archive_idx, crc in files:
                tree.extend(filename.encode("utf-8") + b"\x00")
                if archive_idx == VPK_INLINE_ARCHIVE:
                    entry_offset = len(inline_blob)
                    inline_blob.extend(payload)
                else:
                    blob = external_blobs.setdefault(archive_idx, bytearray())
                    entry_offset = len(blob)
                    blob.extend(payload)

                tree.extend(
                    struct.pack(
                        "<IHHIIH",
                        crc,
                        len(preload),
                        archive_idx,
                        entry_offset,
                        len(payload),
                        VPK_ENTRY_TERMINATOR,
                    )
                )
                tree.extend(preload)
            tree.append(0)
        tree.append(0)
    tree.append(0)

    if version == 1:
        header = struct.pack("<III", VPK_SIGNATURE, 1, len(tree))
    else:
        header = struct.pack(
            "<IIIIIII",
            VPK_SIGNATURE,
            2,
            len(tree),
            len(inline_blob),
            0,
            0,
            0,
        )

    return bytes(header + tree + inline_blob), {k: bytes(v) for k, v in external_blobs.items()}


class TestVPKArchive(unittest.TestCase):
    def test_v2_inline_external_and_preload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir_bytes, ext_chunks = _build_vpk_dir(
                [
                    ("vmt", "materials/concrete", "wall01", b"Light", b"mappedGeneric\n{}", 0, 0x11223344),
                    ("txt", " ", "readme", b"", b"hello root", VPK_INLINE_ARCHIVE, 0xAABBCCDD),
                ],
                version=2,
            )
            dir_path = root / "sample_dir.vpk"
            dir_path.write_bytes(dir_bytes)
            for idx, blob in ext_chunks.items():
                (root / f"sample_{idx:03d}.vpk").write_bytes(blob)

            archive = VPKArchive(dir_path)
            self.assertEqual(archive.version, 2)
            self.assertEqual(len(archive), 2)

            vmt = archive.get("materials/concrete/wall01.vmt")
            self.assertIsNotNone(vmt)
            assert vmt is not None
            self.assertEqual(vmt.size, len(b"LightmappedGeneric\n{}"))
            self.assertEqual(vmt.read_bytes(), b"LightmappedGeneric\n{}")
            self.assertEqual(vmt.read_head(8), b"Lightmap")
            self.assertEqual(vmt.read_head(3), b"Lig")

            txt = archive.get("README.TXT")
            self.assertIsNotNone(txt)
            assert txt is not None
            self.assertEqual(txt.path, "readme.txt")
            self.assertEqual(txt.read_bytes(), b"hello root")

    def test_v1_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir_bytes, _ = _build_vpk_dir(
                [("cfg", "cfg", "autoexec", b"sv_", b"cheats 1", VPK_INLINE_ARCHIVE, 0x1234)],
                version=1,
            )
            vpk_path = root / "mod.vpk"
            vpk_path.write_bytes(dir_bytes)

            archive = VPKArchive(vpk_path)
            self.assertEqual(archive.version, 1)
            entry = archive.get("cfg/autoexec.cfg")
            self.assertIsNotNone(entry)
            assert entry is not None
            self.assertEqual(entry.read_bytes(), b"sv_cheats 1")

    def test_invalid_signature_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad_dir.vpk"
            bad.write_bytes(b"NOT_A_VPK_FILE_AT_ALL")
            with self.assertRaises(VPKFormatError):
                VPKArchive(bad)

    def test_truncated_preload_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Directory entry claiming preload_bytes=100 when tree ends immediately after entry struct
            tree = bytearray()
            tree.extend(b"txt\x00dir\x00file\x00")
            tree.extend(struct.pack("<IHHIIH", 0, 100, VPK_INLINE_ARCHIVE, 0, 0, VPK_ENTRY_TERMINATOR))
            header = struct.pack("<III", VPK_SIGNATURE, 1, len(tree))
            bad = Path(tmp) / "trunc_preload.vpk"
            bad.write_bytes(header + tree)
            with self.assertRaises(VPKFormatError):
                VPKArchive(bad)

    def test_backslash_and_slash_only_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dir_bytes, _ = _build_vpk_dir(
                [
                    ("txt", "materials\\concrete", "a", b"", b"win", VPK_INLINE_ARCHIVE, 1),
                    ("txt", "/", "rootfile", b"", b"slash", VPK_INLINE_ARCHIVE, 2),
                ],
                version=1,
            )
            vpk_path = Path(tmp) / "norm.vpk"
            vpk_path.write_bytes(dir_bytes)
            archive = VPKArchive(vpk_path)

            a = archive.get("materials/concrete/a.txt")
            self.assertIsNotNone(a)
            assert a is not None
            self.assertEqual(a.read_bytes(), b"win")

            rf = archive.get("rootfile.txt")
            self.assertIsNotNone(rf)
            assert rf is not None
            self.assertEqual(rf.path, "rootfile.txt")
            self.assertEqual(rf.read_bytes(), b"slash")


if __name__ == "__main__":
    unittest.main()
