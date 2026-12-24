"""Source Engine VBSP palette extractor (skybox, sun lighting, brush materials, static props).

Reads both uncompressed and LZMA-compressed VBSP lumps using Python stdlib only.
Cross-checks extracted materials and static props against `AssetCatalog` so agents
get guaranteed-usable `LightmappedGeneric` brush materials and mounted `.mdl` props.
"""

from __future__ import annotations

import lzma
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

from tf2_forge.assets import AssetCatalog, parse_vmt_text

VBSP_MAGIC = b"VBSP"
LUMP_ENTITIES = 0
LUMP_GAME_LUMP = 35
LUMP_TEXDATA_STRING_DATA = 43
SPRP_LUMP_ID = b"prps"  # 'sprp' stored little-endian

_LUMP_HEADER = struct.Struct("<IIII")
_LZMA_HEADER = struct.Struct("<4sII5s")
_GAME_LUMP_ENTRY = struct.Struct("<4sHHii")
_ENTITY_BLOCK_RE = re.compile(r"\{([^{}]+)\}")
_KV_RE = re.compile(r'"([^"]+)"\s+"([^"]*)"')
_CUBEMAP_PATCH_RE = re.compile(r"^maps/[^/]+/(.+?)(?:_-?\d+_-?\d+_-?\d+)?$", re.IGNORECASE)


class BSPFormatError(ValueError):
    """Raised when a `.bsp` file has an invalid VBSP header or corrupt lump."""


@dataclass(slots=True)
class BSPPalette:
    """Reusable style palette extracted from a compiled Source Engine `.bsp`."""

    map_name: str
    bsp_path: Path
    version: int
    skyname: str | None = None
    sun: dict[str, str] | None = None
    brush_materials: list[str] = field(default_factory=list)
    blend_materials: list[str] = field(default_factory=list)
    other_materials: list[str] = field(default_factory=list)
    static_props: list[str] = field(default_factory=list)
    skipped_packed_materials: int = 0
    skipped_packed_props: int = 0

    def to_dict(self, *, limit: int | None = None) -> dict[str, Any]:
        def _slice(items: list[str]) -> list[str]:
            return items[:limit] if (limit is not None and limit > 0) else list(items)

        return {
            "ok": True,
            "map_name": self.map_name,
            "bsp_path": str(self.bsp_path),
            "version": self.version,
            "skyname": self.skyname,
            "sun": self.sun,
            "counts": {
                "brush_materials": len(self.brush_materials),
                "blend_materials": len(self.blend_materials),
                "other_materials": len(self.other_materials),
                "static_props": len(self.static_props),
                "skipped_packed_materials": self.skipped_packed_materials,
                "skipped_packed_props": self.skipped_packed_props,
            },
            "brush_materials": _slice(self.brush_materials),
            "blend_materials": _slice(self.blend_materials),
            "other_materials": _slice(self.other_materials),
            "static_props": _slice(self.static_props),
        }


def decompress_lump_if_lzma(raw: bytes) -> bytes:
    """Decompress a Source Engine `LZMA`-prefixed lump, or return `raw` unchanged."""
    if len(raw) >= _LZMA_HEADER.size and raw[:4] == b"LZMA":
        _, actual_size, lzma_size, props = _LZMA_HEADER.unpack_from(raw, 0)
        payload = raw[_LZMA_HEADER.size : _LZMA_HEADER.size + lzma_size]
        try:
            std_header = props + struct.pack("<Q", actual_size)
            return lzma.decompress(std_header + payload, format=lzma.FORMAT_ALONE)
        except lzma.LZMAError:
            eos_header = props + struct.pack("<Q", 0xFFFFFFFFFFFFFFFF)
            return lzma.decompress(eos_header + payload, format=lzma.FORMAT_ALONE)[:actual_size]
    return raw


def normalize_bsp_material(raw_name: str) -> str:
    """Normalize a BSP texdata material string and strip cubemap `maps/<map>/..._x_y_z` wrappers."""
    clean = raw_name.replace("\\", "/").strip("/")
    m = _CUBEMAP_PATCH_RE.match(clean)
    if m:
        clean = m.group(1).strip("/")
    return clean


def _parse_entities_summary(entity_text: str) -> tuple[str | None, dict[str, str] | None]:
    skyname: str | None = None
    sun: dict[str, str] | None = None
    sun_keys = ("pitch", "angles", "_light", "_ambient", "_lightHDR", "_ambientHDR", "SunSpreadAngle")

    for block_match in _ENTITY_BLOCK_RE.finditer(entity_text):
        kvs = {k.lower(): v for k, v in _KV_RE.findall(block_match.group(1))}
        cls = kvs.get("classname", "").lower()
        if cls == "worldspawn" and skyname is None:
            skyname = kvs.get("skyname") or None
        elif cls == "light_environment" and sun is None:
            sun = {k: kvs[k.lower()] for k in sun_keys if k.lower() in kvs}
        if skyname is not None and sun is not None:
            break

    return skyname, sun


def _parse_static_prop_models(sprp_data: bytes) -> list[str]:
    if len(sprp_data) < 4:
        return []
    (dict_count,) = struct.unpack_from("<i", sprp_data, 0)
    if dict_count <= 0:
        return []
    models: list[str] = []
    seen: set[str] = set()
    for i in range(dict_count):
        start = 4 + i * 128
        end = start + 128
        if end > len(sprp_data):
            break
        raw = sprp_data[start:end].split(b"\x00", 1)[0].decode("latin-1", errors="replace")
        norm = raw.replace("\\", "/").lstrip("/")
        key = norm.lower()
        if norm and key not in seen:
            seen.add(key)
            models.append(norm)
    return sorted(models, key=str.lower)


def _read_bsp_header(f: BinaryIO, path: Path) -> tuple[int, list[tuple[int, int, int, int]]]:
    head = f.read(8)
    if len(head) < 8:
        raise BSPFormatError(f"Truncated BSP header in {path}")
    magic, version = struct.unpack("<4sI", head)
    if magic != VBSP_MAGIC:
        raise BSPFormatError(f"Invalid BSP magic {magic!r} in {path}; expected b'VBSP'.")
    if version < 19 or version > 21:
        raise BSPFormatError(f"Unsupported VBSP version {version} in {path}.")

    lump_table_size = 64 * _LUMP_HEADER.size
    lump_bytes = f.read(lump_table_size)
    if len(lump_bytes) < lump_table_size:
        raise BSPFormatError(f"Truncated BSP lump directory in {path}")
    lumps = [_LUMP_HEADER.unpack_from(lump_bytes, i * _LUMP_HEADER.size) for i in range(64)]
    return version, lumps


def extract_bsp_palette(
    bsp_path: str | Path,
    *,
    catalog: AssetCatalog | None = None,
    query: str = "",
    include_tools: bool = False,
    include_packed: bool = False,
) -> BSPPalette:
    """Extract skybox, sun lighting, categorized materials, and static props from a `.bsp`."""
    path = Path(bsp_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"BSP file not found: {path}")

    with path.open("rb") as f:
        version, lumps = _read_bsp_header(f, path)

        def _read_lump(idx: int) -> bytes:
            off, length, _, _ = lumps[idx]
            if off <= 0 or length <= 0:
                return b""
            f.seek(off)
            return decompress_lump_if_lzma(f.read(length))

        ent_text = _read_lump(LUMP_ENTITIES).decode("latin-1", errors="replace")
        tex_text = _read_lump(LUMP_TEXDATA_STRING_DATA).decode("latin-1", errors="replace")

        # Read static prop dictionary from Lump 35 (Game Lump -> 'prps')
        static_props_raw: list[str] = []
        gl_off, gl_len, _, _ = lumps[LUMP_GAME_LUMP]
        if gl_off > 0 and gl_len >= 4:
            f.seek(gl_off)
            raw_gcount = f.read(4)
            if len(raw_gcount) == 4:
                (gcount,) = struct.unpack("<i", raw_gcount)
                max_entries = min(max(0, gcount), 256, (gl_len - 4) // _GAME_LUMP_ENTRY.size)
                entries: list[tuple[bytes, int, int, int, int]] = []
                for _ in range(max_entries):
                    entry_bytes = f.read(_GAME_LUMP_ENTRY.size)
                    if len(entry_bytes) < _GAME_LUMP_ENTRY.size:
                        break
                    entries.append(_GAME_LUMP_ENTRY.unpack(entry_bytes))
                for gid, _gflags, _gver, gofs, glen in entries:
                    if gid == SPRP_LUMP_ID and gofs > 0 and glen > 0:
                        f.seek(gofs)
                        sprp_bytes = decompress_lump_if_lzma(f.read(glen))
                        static_props_raw = _parse_static_prop_models(sprp_bytes)
                        break

    skyname, sun = _parse_entities_summary(ent_text)
    palette = BSPPalette(
        map_name=path.stem,
        bsp_path=path,
        version=version,
        skyname=skyname,
        sun=sun,
    )

    terms = [t.lower() for t in query.split() if t.strip()]

    def _matches_query(val: str) -> bool:
        if not terms:
            return True
        low = val.lower()
        return all(t in low for t in terms)

    # Deduplicate and classify materials
    seen_mats: set[str] = set()
    raw_materials: list[str] = []
    for entry in tex_text.split("\x00"):
        if not entry:
            continue
        norm = normalize_bsp_material(entry)
        if not norm:
            continue
        low = norm.lower()
        if not include_tools and low.startswith("tools/"):
            continue
        if low not in seen_mats:
            seen_mats.add(low)
            raw_materials.append(norm)

    for mat in sorted(raw_materials, key=str.lower):
        if catalog is not None:
            asset = catalog.get(mat)
            if asset is None:
                palette.skipped_packed_materials += 1
                if not include_packed:
                    continue
                if _matches_query(mat):
                    palette.other_materials.append(mat)
                continue

            if not _matches_query(mat):
                continue

            try:
                vmt_text = asset.read_head(4096).decode("utf-8", errors="replace")
                shader = (parse_vmt_text(vmt_text).get("shader") or "").lower()
            except OSError:
                shader = ""
            if shader == "lightmappedgeneric":
                palette.brush_materials.append(mat)
            elif shader == "worldvertextransition":
                palette.blend_materials.append(mat)
            else:
                palette.other_materials.append(mat)
        else:
            if _matches_query(mat):
                palette.brush_materials.append(mat)

    for prop in static_props_raw:
        if catalog is not None and catalog.get(prop) is None:
            palette.skipped_packed_props += 1
            if not include_packed:
                continue
        if _matches_query(prop):
            palette.static_props.append(prop)

    return palette


@dataclass(frozen=True, slots=True)
class BSPPayloadCheckpoint:
    """Checkpoint along a Payload map's `path_track` chain."""

    ordinal: int
    cp_name: str
    path_node: str
    path_index: int
    pos: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ordinal": self.ordinal,
            "cp_name": self.cp_name,
            "path_node": self.path_node,
            "path_index": self.path_index,
            "pos": [round(self.pos[0], 2), round(self.pos[1], 2), round(self.pos[2], 2)],
        }


@dataclass(slots=True)
class BSPPayloadInfo:
    """Auto-discovered Payload cart, timer, checkpoints, and track polyline from any `.bsp`."""

    map_name: str
    bsp_path: Path
    watcher_name: str
    train_name: str
    flatbed_name: str | None
    ride_entity_name: str
    ride_origin: tuple[float, float, float]
    start_node: str
    goal_node: str
    timer_name: str | None
    setup_length: int
    path_points: list[tuple[float, float, float]]
    checkpoints: list[BSPPayloadCheckpoint]
    total_track_length: float

    @property
    def has_flatbed(self) -> bool:
        return self.flatbed_name is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "map_name": self.map_name,
            "bsp_path": str(self.bsp_path),
            "watcher_name": self.watcher_name,
            "train_name": self.train_name,
            "flatbed_name": self.flatbed_name,
            "ride_entity_name": self.ride_entity_name,
            "ride_origin": [round(c, 2) for c in self.ride_origin],
            "start_node": self.start_node,
            "goal_node": self.goal_node,
            "timer_name": self.timer_name,
            "setup_length": self.setup_length,
            "path_node_count": len(self.path_points),
            "total_track_length": round(self.total_track_length, 1),
            "checkpoints": [cp.to_dict() for cp in self.checkpoints],
        }


def _parse_origin_vec3(val: str) -> tuple[float, float, float] | None:
    parts = val.split()
    if len(parts) != 3:
        return None
    try:
        return (float(parts[0]), float(parts[1]), float(parts[2]))
    except ValueError:
        return None


def extract_bsp_payload_info(bsp_path: str | Path) -> BSPPayloadInfo:
    """Extract Payload watcher, cart, flatbed, timer, checkpoints, and track polyline from a `.bsp`."""
    path = Path(bsp_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"BSP file not found: {path}")

    with path.open("rb") as f:
        _, lumps = _read_bsp_header(f, path)
        off, length, _, _ = lumps[LUMP_ENTITIES]
        if off <= 0 or length <= 0:
            raise BSPFormatError(f"Missing entity lump in {path}")
        f.seek(off)
        ent_text = decompress_lump_if_lzma(f.read(length)).decode("latin-1", errors="replace")

    watchers: list[dict[str, str]] = []
    trains: dict[str, tuple[str, dict[str, str]]] = {}
    timers: list[dict[str, str]] = []
    path_tracks: dict[str, tuple[tuple[float, float, float], str]] = {}

    for block_match in _ENTITY_BLOCK_RE.finditer(ent_text):
        kvs: dict[str, str] = {}
        for k, v in _KV_RE.findall(block_match.group(1)):
            kl = k.lower()
            if kl not in kvs:
                kvs[kl] = v
        cls = kvs.get("classname", "").lower()
        if cls == "team_train_watcher":
            watchers.append(kvs)
        elif cls == "func_tracktrain":
            tname = kvs.get("targetname", "")
            if tname:
                trains[tname.lower()] = (tname, kvs)
        elif cls == "team_round_timer":
            timers.append(kvs)
        elif cls == "path_track":
            tname = kvs.get("targetname", "")
            org = _parse_origin_vec3(kvs.get("origin", ""))
            if tname and org is not None:
                path_tracks[tname.lower()] = (org, kvs.get("target", ""))

    if not watchers:
        raise ValueError(f"Map {path.stem!r} has no team_train_watcher entity (not a Payload map).")

    # Prefer enabled watcher for single/first stage
    watcher = next((w for w in watchers if w.get("startdisabled", "0") != "1"), watchers[0])
    watcher_name = watcher.get("targetname") or "team_train_watcher"
    train_name = watcher.get("train", "")
    start_node = watcher.get("start_node", "")
    goal_node = watcher.get("goal_node", "")
    if not train_name or not start_node or not goal_node:
        raise ValueError(f"Incomplete team_train_watcher in {path.stem!r}: missing train/start_node/goal_node.")

    # Detect coupled Frontier-style flatbed train if present
    train_key = train_name.lower()
    flatbed_name: str | None = None
    for tkey, (tname, _tkvs) in trains.items():
        if tkey != train_key and any(tok in tkey for tok in ("flatbed", "platform")):
            flatbed_name = tname
            break

    # Walk ordered path_track chain from start_node to goal_node
    path_points: list[tuple[float, float, float]] = []
    node_to_idx: dict[str, int] = {}
    cur_key = start_node.lower()
    goal_key = goal_node.lower()
    visited: set[str] = set()
    while cur_key and cur_key in path_tracks and cur_key not in visited:
        visited.add(cur_key)
        pos, nxt = path_tracks[cur_key]
        node_to_idx[cur_key] = len(path_points)
        path_points.append(pos)
        if cur_key == goal_key:
            break
        cur_key = nxt.lower()

    if len(path_points) < 2:
        raise ValueError(f"Could not trace path_track chain from {start_node!r} in {path.stem!r}.")

    total_len = 0.0
    for i in range(1, len(path_points)):
        dx = path_points[i][0] - path_points[i - 1][0]
        dy = path_points[i][1] - path_points[i - 1][1]
        dz = path_points[i][2] - path_points[i - 1][2]
        total_len += math.sqrt(dx * dx + dy * dy + dz * dz)

    checkpoints: list[BSPPayloadCheckpoint] = []
    for ordinal in range(1, 9):
        pt_name = watcher.get(f"linked_pathtrack_{ordinal}", "")
        cp_name = watcher.get(f"linked_cp_{ordinal}", "")
        pt_key = pt_name.lower()
        if pt_name and pt_key in node_to_idx:
            pidx = node_to_idx[pt_key]
            checkpoints.append(
                BSPPayloadCheckpoint(
                    ordinal=ordinal,
                    cp_name=cp_name or f"cp_{ordinal}",
                    path_node=pt_name,
                    path_index=pidx,
                    pos=path_points[pidx],
                )
            )

    ride_entity_name = flatbed_name or train_name
    ride_train_kvs = trains.get(ride_entity_name.lower(), ("", {}))[1]
    main_train_kvs = trains.get(train_key, ("", {}))[1]
    ride_origin = (
        _parse_origin_vec3(ride_train_kvs.get("origin", ""))
        or _parse_origin_vec3(main_train_kvs.get("origin", ""))
        or path_points[0]
    )

    timer = next((t for t in timers if t.get("startdisabled", "0") != "1"), timers[0] if timers else None)
    timer_name = timer.get("targetname") if timer else None
    try:
        setup_length = int(timer.get("setup_length", "0")) if timer else 0
    except ValueError:
        setup_length = 0

    return BSPPayloadInfo(
        map_name=path.stem,
        bsp_path=path,
        watcher_name=watcher_name,
        train_name=train_name,
        flatbed_name=flatbed_name,
        ride_entity_name=ride_entity_name,
        ride_origin=ride_origin,
        start_node=start_node,
        goal_node=goal_node,
        timer_name=timer_name,
        setup_length=setup_length,
        path_points=path_points,
        checkpoints=checkpoints,
        total_track_length=total_len,
    )
