"""Native, read-only Valve VPK (v1 & v2) archive parser.

Reads `*_dir.vpk` and standalone `.vpk` files directly without copying or
writing intermediate JSON indexes.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

VPK_SIGNATURE = 0x55AA1234
VPK_INLINE_ARCHIVE = 0x7FFF
VPK_ENTRY_TERMINATOR = 0xFFFF

_HEADER_V1 = struct.Struct("<III")
_HEADER_V2_EXTRA = struct.Struct("<IIII")
_DIR_ENTRY = struct.Struct("<IHHIIH")


class VPKFormatError(ValueError):
    """Raised when a VPK file has an invalid header or directory tree."""


@dataclass(frozen=True, slots=True)
class VPKEntry:
    """Metadata and byte offsets for a single file inside a VPK archive."""

    path: str
    extension: str
    crc: int
    preload_bytes: int
    preload_offset: int
    archive_index: int
    entry_offset: int
    entry_length: int
    vpk_path: Path
    data_offset: int

    @property
    def size(self) -> int:
        return self.preload_bytes + self.entry_length

    def archive_file_path(self) -> Path:
        """Return the concrete `.vpk` file containing the main payload bytes."""
        if self.archive_index == VPK_INLINE_ARCHIVE:
            return self.vpk_path
        name = self.vpk_path.name
        if name.lower().endswith("_dir.vpk"):
            prefix = name[:-8]
            return self.vpk_path.with_name(f"{prefix}_{self.archive_index:03d}.vpk")
        stem = self.vpk_path.stem
        return self.vpk_path.with_name(f"{stem}_{self.archive_index:03d}.vpk")

    def read_bytes(self) -> bytes:
        """Read and return the full file contents directly from the VPK."""
        chunks: list[bytes] = []

        if self.preload_bytes > 0:
            with self.vpk_path.open("rb") as f:
                f.seek(self.preload_offset)
                chunks.append(f.read(self.preload_bytes))

        if self.entry_length > 0:
            if self.archive_index == VPK_INLINE_ARCHIVE:
                target = self.vpk_path
                offset = self.data_offset + self.entry_offset
            else:
                target = self.archive_file_path()
                offset = self.entry_offset
            with target.open("rb") as f:
                f.seek(offset)
                chunks.append(f.read(self.entry_length))

        return b"".join(chunks)

    def read_head(self, max_bytes: int) -> bytes:
        """Read up to `max_bytes` from the start of the file (fast header inspection)."""
        if max_bytes <= 0:
            return b""

        chunks: list[bytes] = []
        remaining = max_bytes

        if self.preload_bytes > 0:
            take = min(remaining, self.preload_bytes)
            with self.vpk_path.open("rb") as f:
                f.seek(self.preload_offset)
                chunks.append(f.read(take))
            remaining -= take

        if remaining > 0 and self.entry_length > 0:
            take = min(remaining, self.entry_length)
            if self.archive_index == VPK_INLINE_ARCHIVE:
                target = self.vpk_path
                offset = self.data_offset + self.entry_offset
            else:
                target = self.archive_file_path()
                offset = self.entry_offset
            with target.open("rb") as f:
                f.seek(offset)
                chunks.append(f.read(take))

        return b"".join(chunks)


class VPKArchive:
    """In-memory directory index over a single VPK archive (`*_dir.vpk` or standalone)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.version: int = 0
        self.tree_size: int = 0
        self.header_size: int = 0
        self.data_offset: int = 0
        self._entries: dict[str, VPKEntry] = {}
        self._parse_directory()

    def _parse_directory(self) -> None:
        with self.path.open("rb") as f:
            head = f.read(_HEADER_V1.size)
            if len(head) < _HEADER_V1.size:
                raise VPKFormatError(f"Truncated VPK header in {self.path}")

            signature, version, tree_size = _HEADER_V1.unpack(head)
            if signature != VPK_SIGNATURE:
                raise VPKFormatError(
                    f"Invalid VPK signature 0x{signature:08x} in {self.path}"
                )
            if version == 1:
                header_size = _HEADER_V1.size
            elif version == 2:
                extra = f.read(_HEADER_V2_EXTRA.size)
                if len(extra) < _HEADER_V2_EXTRA.size:
                    raise VPKFormatError(f"Truncated VPK v2 header in {self.path}")
                header_size = _HEADER_V1.size + _HEADER_V2_EXTRA.size
            else:
                raise VPKFormatError(f"Unsupported VPK version {version} in {self.path}")

            tree = f.read(tree_size)
            if len(tree) < tree_size:
                raise VPKFormatError(f"Truncated VPK directory tree in {self.path}")

        self.version = version
        self.tree_size = tree_size
        self.header_size = header_size
        self.data_offset = header_size + tree_size

        entries = self._entries
        vpk_path = self.path
        data_offset = self.data_offset
        unpack_entry = _DIR_ENTRY.unpack_from
        entry_struct_size = _DIR_ENTRY.size
        find_null = tree.find
        pos = 0
        tree_len = len(tree)

        while pos < tree_len:
            end = find_null(b"\x00", pos)
            if end == -1:
                raise VPKFormatError(f"Unterminated extension string in {vpk_path}")
            ext = tree[pos:end].decode("utf-8", errors="replace")
            pos = end + 1
            if not ext:
                break
            clean_ext = "" if ext == " " else ext.lower()

            while pos < tree_len:
                end = find_null(b"\x00", pos)
                if end == -1:
                    raise VPKFormatError(f"Unterminated path string in {vpk_path}")
                directory = tree[pos:end].decode("utf-8", errors="replace")
                pos = end + 1
                if not directory:
                    break
                dir_prefix = "" if directory == " " else f"{directory.strip('/')}/"

                while pos < tree_len:
                    end = find_null(b"\x00", pos)
                    if end == -1:
                        raise VPKFormatError(f"Unterminated filename string in {vpk_path}")
                    filename = tree[pos:end].decode("utf-8", errors="replace")
                    pos = end + 1
                    if not filename:
                        break

                    if pos + entry_struct_size > tree_len:
                        raise VPKFormatError(f"Truncated directory entry in {vpk_path}")

                    (
                        crc,
                        preload_bytes,
                        archive_index,
                        entry_offset,
                        entry_length,
                        terminator,
                    ) = unpack_entry(tree, pos)
                    pos += entry_struct_size

                    if terminator != VPK_ENTRY_TERMINATOR:
                        raise VPKFormatError(
                            f"Bad VPK entry terminator 0x{terminator:04x} in {vpk_path}"
                        )

                    preload_offset = header_size + pos
                    pos += preload_bytes

                    full_name = f"{filename}.{clean_ext}" if clean_ext else filename
                    rel_path = f"{dir_prefix}{full_name}"
                    key = rel_path.lower()
                    entries[key] = VPKEntry(
                        path=rel_path,
                        extension=clean_ext,
                        crc=crc,
                        preload_bytes=preload_bytes,
                        preload_offset=preload_offset,
                        archive_index=archive_index,
                        entry_offset=entry_offset,
                        entry_length=entry_length,
                        vpk_path=vpk_path,
                        data_offset=data_offset,
                    )

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, path: str) -> bool:
        return _normalize_path(path) in self._entries

    def __iter__(self) -> Iterator[VPKEntry]:
        return iter(self._entries.values())

    def get(self, path: str) -> VPKEntry | None:
        return self._entries.get(_normalize_path(path))


def _normalize_path(path: str) -> str:
    return path.replace("\\", "/").lstrip("/").lower()
