"""High-level TF2 Asset Catalog and binary/text metadata inspectors."""

from __future__ import annotations

import fnmatch
import re
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from tf2_forge.config import TF2Install
from tf2_forge.vpk import VPKArchive, VPKEntry

ASSET_KIND_BY_EXT: dict[str, str] = {
    # Models (canonical .mdl vs companion geometry/physics)
    "mdl": "model",
    "vtx": "model_data",
    "vvd": "model_data",
    "phy": "model_data",
    "ani": "model_data",
    # Materials & textures
    "vmt": "material",
    "vtf": "texture",
    # Audio
    "wav": "sound",
    "mp3": "sound",
    "ogg": "sound",
    # Particles
    "pcf": "particle",
    # Maps & nav
    "bsp": "map",
    "nav": "nav",
    # Scripts & configs
    "nut": "script",
    "cfg": "script",
    "pop": "script",
    # UI / HUD
    "res": "hud",
    "vdf": "data",
    "txt": "data",
}

TEXT_INSPECTABLE_EXTS = {"vmt", "nut", "cfg", "txt", "res", "pop", "vdf", "qc", "lst"}

VTF_IMAGE_FORMATS: dict[int, str] = {
    0: "RGBA8888",
    1: "ABGR8888",
    2: "RGB888",
    3: "BGR888",
    4: "RGB565",
    5: "I8",
    6: "IA88",
    7: "P8",
    8: "A8",
    9: "RGB888_BLUESCREEN",
    10: "BGR888_BLUESCREEN",
    11: "ARGB8888",
    12: "BGRA8888",
    13: "DXT1",
    14: "DXT3",
    15: "DXT5",
    16: "BGRX8888",
    17: "BGR565",
    18: "BGRX5551",
    19: "BGRA4444",
    20: "DXT1_ONEBITALPHA",
    21: "BGRA5551",
    22: "UV88",
    23: "UVWQ8888",
    24: "RGBA16161616F",
    25: "RGBA16161616",
    26: "UVLX8888",
}

_MDL_HEADER_STRUCT = struct.Struct("<4sii64si3f3f3f3f3f3fiii")
_VTF_HEADER_STRUCT = struct.Struct("<4sIIIHHIHH4x3f4xfIB")


def classify_extension(ext: str) -> str:
    return ASSET_KIND_BY_EXT.get(ext.lower(), "other")


@dataclass(frozen=True, slots=True)
class AssetEntry:
    """A single discoverable asset in TF2 (from a VPK archive or loose file)."""

    path: str
    extension: str
    kind: str
    source: str
    size: int
    crc: int | None = None
    vpk_entry: VPKEntry | None = None
    disk_path: Path | None = None

    def read_bytes(self) -> bytes:
        if self.vpk_entry is not None:
            return self.vpk_entry.read_bytes()
        if self.disk_path is not None:
            return self.disk_path.read_bytes()
        raise FileNotFoundError(f"Asset has no readable backing source: {self.path}")

    def read_head(self, max_bytes: int) -> bytes:
        if self.vpk_entry is not None:
            return self.vpk_entry.read_head(max_bytes)
        if self.disk_path is not None:
            if max_bytes <= 0:
                return b""
            with self.disk_path.open("rb") as f:
                return f.read(max_bytes)
        raise FileNotFoundError(f"Asset has no readable backing source: {self.path}")


@dataclass(frozen=True, slots=True)
class TreeNodeSummary:
    """Aggregated directory or file entry for `assets tree` browsing."""

    name: str
    is_dir: bool
    file_count: int
    total_bytes: int


class AssetCatalog:
    """Live in-memory catalog directly backed by TF2's VPK directory headers."""

    def __init__(self, entries: dict[str, AssetEntry], sources: list[str]) -> None:
        self._entries = entries
        self.sources = sources

    @classmethod
    def from_install(
        cls,
        install: TF2Install,
        *,
        include_hl2: bool = True,
        include_custom: bool = True,
        include_maps: bool = True,
    ) -> AssetCatalog:
        entries: dict[str, AssetEntry] = {}
        sources: list[str] = []

        for mount_name, vpk_path in install.discover_vpk_archives(
            include_hl2=include_hl2, include_custom=include_custom
        ):
            archive = VPKArchive(vpk_path)
            sources.append(mount_name)
            for vpk_entry in archive:
                key = vpk_entry.path.lower()
                ext = vpk_entry.extension
                entries[key] = AssetEntry(
                    path=vpk_entry.path,
                    extension=ext,
                    kind=classify_extension(ext),
                    source=mount_name,
                    size=vpk_entry.size,
                    crc=vpk_entry.crc,
                    vpk_entry=vpk_entry,
                )

        if include_maps and install.maps_dir.is_dir():
            map_count = 0
            for map_file in sorted(install.maps_dir.iterdir()):
                if not map_file.is_file():
                    continue
                ext = map_file.suffix.lstrip(".").lower()
                if ext not in {"bsp", "nav"}:
                    continue
                rel = f"maps/{map_file.name}"
                entries[rel.lower()] = AssetEntry(
                    path=rel,
                    extension=ext,
                    kind=classify_extension(ext),
                    source="tf/maps",
                    size=map_file.stat().st_size,
                    disk_path=map_file,
                )
                map_count += 1
            if map_count:
                sources.append("tf/maps")

        if include_custom and install.custom_dir.is_dir():
            for child in sorted(install.custom_dir.iterdir()):
                if not child.is_dir():
                    continue
                mount = f"custom/{child.name}"
                found = False
                for file_path in sorted(child.rglob("*")):
                    if not file_path.is_file():
                        continue
                    rel = file_path.relative_to(child).as_posix()
                    ext = file_path.suffix.lstrip(".").lower()
                    entries[rel.lower()] = AssetEntry(
                        path=rel,
                        extension=ext,
                        kind=classify_extension(ext),
                        source=mount,
                        size=file_path.stat().st_size,
                        disk_path=file_path,
                    )
                    found = True
                if found:
                    sources.append(mount)

        return cls(entries=entries, sources=sources)

    def overlay_directory(self, root: Path, source_name: str = "custom_content") -> AssetCatalog:
        """Return a new catalog with loose files from `root` overlaid on top of this catalog."""
        entries = dict(self._entries)
        sources = list(self.sources)
        if root.is_dir():
            found = False
            for file_path in sorted(root.rglob("*")):
                if not file_path.is_file():
                    continue
                rel = file_path.relative_to(root).as_posix()
                ext = file_path.suffix.lstrip(".").lower()
                entries[rel.lower()] = AssetEntry(
                    path=rel,
                    extension=ext,
                    kind=classify_extension(ext),
                    source=source_name,
                    size=file_path.stat().st_size,
                    disk_path=file_path,
                )
                found = True
            if found and source_name not in sources:
                sources.append(source_name)
        return AssetCatalog(entries=entries, sources=sources)

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, path: str) -> AssetEntry | None:
        """Look up an asset by virtual path (also resolves Hammer material shorthand)."""
        norm = _normalize_virtual_path(path)
        hit = self._entries.get(norm)
        if hit is not None:
            return hit

        # Convenience: allow Hammer material names like `concrete/concretewall011d`
        # or shorthand VMT paths like `water/water_well_beneath.vmt`
        if not norm.startswith("materials/"):
            if norm.endswith(".vmt"):
                return self._entries.get(f"materials/{norm}")
            if "." not in norm.rsplit("/", 1)[-1]:
                return self._entries.get(f"materials/{norm}.vmt")
        elif not norm.endswith(".vmt") and "." not in norm.rsplit("/", 1)[-1]:
            return self._entries.get(f"{norm}.vmt")
        return None

    def search(
        self,
        query: str = "",
        *,
        kind: str | None = None,
        ext: str | None = None,
        prefix: str | None = None,
        source: str | None = None,
        shader: str | None = None,
        use_regex: bool = False,
        limit: int | None = 50,
    ) -> tuple[list[AssetEntry], int]:
        """Search catalog entries. Returns `(matched_slice, total_matches)`."""
        norm_kind = kind.lower() if kind else None
        norm_ext = ext.lstrip(".").lower() if ext else None
        norm_shader = shader.strip().lower() if shader else None
        if norm_shader and norm_ext is None:
            norm_ext = "vmt"
        norm_prefix = _normalize_virtual_path(prefix) if prefix else None
        norm_source = source.lower() if source else None

        compiled_regex: re.Pattern[str] | None = None
        glob_pattern: str | None = None
        terms: list[str] = []

        cleaned_query = query.strip()
        if cleaned_query:
            if use_regex:
                compiled_regex = re.compile(cleaned_query, re.IGNORECASE)
            elif any(ch in cleaned_query for ch in "*?["):
                glob_pattern = cleaned_query.replace("\\", "/").lower()
            else:
                terms = [t.lower() for t in cleaned_query.split() if t]

        matches: list[AssetEntry] = []
        for key, entry in self._entries.items():
            if norm_kind and entry.kind != norm_kind:
                continue
            if norm_ext and entry.extension != norm_ext:
                continue
            if norm_prefix and not key.startswith(norm_prefix):
                continue
            if norm_source and norm_source not in entry.source.lower():
                continue

            if compiled_regex is not None:
                if not compiled_regex.search(entry.path):
                    continue
            elif glob_pattern is not None:
                if not fnmatch.fnmatchcase(key, glob_pattern):
                    continue
            elif terms:
                if not all(t in key for t in terms):
                    continue

            if norm_shader is not None:
                if entry.extension != "vmt":
                    continue
                try:
                    raw = entry.read_bytes()
                    parsed = parse_vmt_text(raw.decode("utf-8", errors="replace"))
                except (OSError, ValueError):
                    continue
                if (parsed.get("shader") or "").lower() != norm_shader:
                    continue

            matches.append(entry)

        matches.sort(key=lambda e: e.path.lower())
        total = len(matches)
        if limit is not None and limit >= 0:
            return matches[:limit], total
        return matches, total

    def tree(
        self,
        prefix: str = "",
        *,
        kind: str | None = None,
        ext: str | None = None,
    ) -> list[TreeNodeSummary]:
        """Summarize immediate subdirectories and files under a virtual directory prefix."""
        norm_prefix = _normalize_virtual_path(prefix).strip("/")
        prefix_slash = f"{norm_prefix}/" if norm_prefix else ""
        norm_kind = kind.lower() if kind else None
        norm_ext = ext.lstrip(".").lower() if ext else None

        dir_counts: dict[str, list[Any]] = {}
        files: list[TreeNodeSummary] = []

        for key, entry in self._entries.items():
            if norm_kind and entry.kind != norm_kind:
                continue
            if norm_ext and entry.extension != norm_ext:
                continue
            if prefix_slash and not key.startswith(prefix_slash):
                continue

            remainder = entry.path[len(prefix_slash) :] if prefix_slash else entry.path
            if "/" in remainder:
                child_dir = remainder.split("/", 1)[0]
                dir_key = child_dir.lower()
                bucket = dir_counts.get(dir_key)
                if bucket is None:
                    dir_counts[dir_key] = [child_dir, 1, entry.size]
                else:
                    bucket[1] += 1
                    bucket[2] += entry.size
            else:
                files.append(
                    TreeNodeSummary(
                        name=remainder,
                        is_dir=False,
                        file_count=1,
                        total_bytes=entry.size,
                    )
                )

        dirs = [
            TreeNodeSummary(name=stats[0], is_dir=True, file_count=stats[1], total_bytes=stats[2])
            for _, stats in sorted(dir_counts.items(), key=lambda kv: kv[0])
        ]
        files.sort(key=lambda f: f.name.lower())
        return dirs + files

    def stats(self) -> dict[str, Any]:
        """Return counts and total sizes grouped by kind, extension, and source."""
        by_kind: Counter[str] = Counter()
        by_ext: Counter[str] = Counter()
        by_source: Counter[str] = Counter()
        total_bytes = 0

        for entry in self._entries.values():
            by_kind[entry.kind] += 1
            by_ext[entry.extension or "(none)"] += 1
            by_source[entry.source] += 1
            total_bytes += entry.size

        return {
            "total_assets": len(self._entries),
            "total_bytes": total_bytes,
            "sources": list(self.sources),
            "by_kind": dict(by_kind.most_common()),
            "top_extensions": dict(by_ext.most_common(15)),
            "by_source": dict(by_source.most_common()),
        }

    def check(self, paths: Iterable[str]) -> list[tuple[str, AssetEntry | None]]:
        """Validate a sequence of virtual asset paths against the catalog."""
        return [(p, self.get(p)) for p in paths]

    def extract(self, entries: Iterable[AssetEntry], output_dir: str | Path) -> list[Path]:
        """Extract one or more assets to `output_dir`, preserving relative paths."""
        out_root = Path(output_dir).resolve()
        written: list[Path] = []
        for entry in entries:
            dest = (out_root / entry.path).resolve()
            if out_root not in dest.parents:
                raise ValueError(f"Refusing to extract outside output_dir: {entry.path}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(entry.read_bytes())
            written.append(dest)
        return written


def inspect_asset(entry: AssetEntry) -> dict[str, Any]:
    """Return structured metadata for an asset, parsing MDL/VTF/VMT headers when applicable."""
    info: dict[str, Any] = {
        "path": entry.path,
        "kind": entry.kind,
        "extension": entry.extension,
        "source": entry.source,
        "size": entry.size,
    }
    if entry.crc is not None:
        info["crc32"] = f"0x{entry.crc:08x}"

    ext = entry.extension
    if ext == "mdl":
        mdl = parse_mdl_header(entry.read_head(_MDL_HEADER_STRUCT.size))
        if mdl:
            info["mdl"] = mdl
    elif ext == "vtf":
        vtf = parse_vtf_header(entry.read_head(_VTF_HEADER_STRUCT.size))
        if vtf:
            info["vtf"] = vtf
    elif ext == "vmt":
        raw = entry.read_head(8192).decode("utf-8", errors="replace")
        info["vmt"] = parse_vmt_text(raw)
        info["preview"] = _trim_lines(raw, max_lines=30)
    elif ext in TEXT_INSPECTABLE_EXTS:
        raw = entry.read_head(4096).decode("utf-8", errors="replace")
        info["preview"] = _trim_lines(raw, max_lines=25)

    return info


def parse_mdl_header(data: bytes) -> dict[str, Any] | None:
    """Parse Source Engine StudioModel (`IDST`) header for dimensions and metadata."""
    if len(data) < _MDL_HEADER_STRUCT.size:
        return None
    unpacked = _MDL_HEADER_STRUCT.unpack_from(data, 0)
    magic = unpacked[0]
    if magic != b"IDST":
        return None

    version = unpacked[1]
    name = unpacked[3].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
    hull_min = tuple(round(v, 2) for v in unpacked[11:14])
    hull_max = tuple(round(v, 2) for v in unpacked[14:17])
    view_min = tuple(round(v, 2) for v in unpacked[17:20])
    view_max = tuple(round(v, 2) for v in unpacked[20:23])
    flags = unpacked[23]
    num_bones = unpacked[24]

    hull_size = tuple(round(hull_max[i] - hull_min[i], 2) for i in range(3))
    view_size = tuple(round(view_max[i] - view_min[i], 2) for i in range(3))

    return {
        "version": version,
        "internal_name": name,
        "hull_min": hull_min,
        "hull_max": hull_max,
        "hull_size_hu": hull_size,
        "view_size_hu": view_size,
        "bones": num_bones,
        "flags": f"0x{flags & 0xFFFFFFFF:08x}",
    }


def parse_vtf_header(data: bytes) -> dict[str, Any] | None:
    """Parse Valve Texture Format (`VTF\\0`) header for resolution and format."""
    if len(data) < _VTF_HEADER_STRUCT.size:
        return None
    (
        magic,
        ver_major,
        ver_minor,
        _header_size,
        width,
        height,
        flags,
        frames,
        _first_frame,
        refl_r,
        refl_g,
        refl_b,
        _bumpmap_scale,
        fmt_id,
        mipmaps,
    ) = _VTF_HEADER_STRUCT.unpack_from(data, 0)
    if magic != b"VTF\x00":
        return None

    return {
        "version": f"{ver_major}.{ver_minor}",
        "width": width,
        "height": height,
        "format": VTF_IMAGE_FORMATS.get(fmt_id, f"UNKNOWN({fmt_id})"),
        "mipmaps": mipmaps,
        "frames": frames,
        "reflectivity": (round(refl_r, 3), round(refl_g, 3), round(refl_b, 3)),
        "flags": f"0x{flags & 0xFFFFFFFF:08x}",
    }


_VMT_TOKEN_RE = re.compile(r'//[^\r\n]*|"([^"]*)"|([{}])|([^\s{}"]+)')


def parse_vmt_text(text: str) -> dict[str, Any]:
    """Extract shader name and common top-level parameters from a `.vmt` file."""
    text = text.lstrip("\ufeff")
    tokens: list[tuple[str, bool]] = []
    for match in _VMT_TOKEN_RE.finditer(text):
        quoted, brace, bare = match.groups()
        if brace is not None:
            tokens.append((brace, True))
        elif quoted is not None:
            tokens.append((quoted, False))
        elif bare is not None:
            tokens.append((bare, False))

    shader: str | None = None
    params: dict[str, str] = {}
    depth = 0
    subblock_name: str | None = None
    i = 0
    n = len(tokens)

    while i < n:
        tok, is_brace = tokens[i]
        if is_brace:
            depth += 1 if tok == "{" else -1
            if depth < 0:
                depth = 0
            if depth < 2:
                subblock_name = None
            i += 1
            continue

        if depth == 0 and shader is None and i + 1 < n and tokens[i + 1] == ("{", True):
            shader = tok
            depth = 1
            i += 2
            continue

        if depth == 1:
            if i + 1 < n and tokens[i + 1] == ("{", True):
                subblock_name = tok.lower()
                depth = 2
                i += 2
                continue
            if i + 1 < n and not tokens[i + 1][1]:
                key = tok.lower()
                val = tokens[i + 1][0].strip()
                if (key.startswith(("$", "%")) or key == "include") and key not in params:
                    params[key] = val
                i += 2
                continue

        if (
            depth == 2
            and shader is not None
            and shader.lower() == "patch"
            and subblock_name in ("replace", "insert")
        ):
            if i + 1 < n and tokens[i + 1] == ("{", True):
                depth = 3
                i += 2
                continue
            if i + 1 < n and not tokens[i + 1][1]:
                key = tok.lower()
                val = tokens[i + 1][0].strip()
                if key.startswith(("$", "%")) and (subblock_name == "replace" or key not in params):
                    params[key] = val
                i += 2
                continue

        i += 1

    return {"shader": shader, "params": params}


def _trim_lines(text: str, *, max_lines: int) -> str:
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return "\n".join(lines)
    return "\n".join(lines[:max_lines]) + f"\n... ({len(lines) - max_lines} more lines)"


def _normalize_virtual_path(path: str) -> str:
    return path.replace("\\", "/").lstrip("/").lower()
