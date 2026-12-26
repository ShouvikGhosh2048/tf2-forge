"""Compiled Source Engine `.bsp` geometry, displacement, static prop & entity extractor for `#12`.

Reads Valve VBSP v19–v21 files (both uncompressed and LZMA-compressed lumps) using Python
stdlib only, producing a compact WebGL-ready world + displacement triangle mesh, static prop
placements (`sprp`), entities, Entity I/O wires, and ordered Payload `path_track` chains so
any stock Valve map (e.g. `pl_upward`, `pl_badwater`, `ctf_2fort`) can be previewed directly.
"""

from __future__ import annotations

import base64
import io
import math
import os
import re
import struct
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tf2_forge.assets import AssetCatalog, classify_extension
from tf2_forge.bsp import (
    BSPFormatError,
    LUMP_ENTITIES,
    LUMP_GAME_LUMP,
    LUMP_TEXDATA_STRING_DATA,
    SPRP_LUMP_ID,
    VBSP_MAGIC,
    decompress_lump_if_lzma,
    normalize_bsp_material,
)
from tf2_forge.maps.vmf import Vec3, _cross, _length, _sub
from tf2_forge.preview.vtf_decode import encode_rgba_png
from tf2_forge.render_material import VISIBLE_BRUSH_ENTITIES

LUMP_PLANES = 1
LUMP_TEXDATA = 2
LUMP_VERTEXES = 3
LUMP_VISIBILITY = 4
LUMP_NODES = 5
LUMP_TEXINFO = 6
LUMP_FACES = 7
LUMP_LIGHTING = 8
LUMP_LEAFS = 10
LUMP_EDGES = 12
LUMP_SURFEDGES = 13
LUMP_MODELS = 14
LUMP_LEAFFACES = 16
LUMP_LEAFBRUSHES = 17
LUMP_BRUSHES = 18
LUMP_BRUSHSIDES = 19
LUMP_DISPINFO = 26
LUMP_DISP_VERTS = 33
LUMP_LEAFWATERDATA = 36
LUMP_PAKFILE = 40
LUMP_CUBEMAPS = 42
LUMP_TEXDATA_STRING_TABLE = 44
LUMP_OVERLAYS = 45
LUMP_LEAF_AMBIENT_INDEX_HDR = 51
LUMP_LEAF_AMBIENT_INDEX = 52
LUMP_LIGHTING_HDR = 53
LUMP_LEAF_AMBIENT_LIGHTING_HDR = 55
LUMP_LEAF_AMBIENT_LIGHTING = 56
LUMP_FACES_HDR = 58

# Solid brush entity classes rendered alongside worldspawn (`models[1..N]`)
_VISIBLE_BRUSH_ENTITY_CLASSES = VISIBLE_BRUSH_ENTITIES - {"func_detail"}

# Valve BSP surface flags to exclude from playable solid rendering
SURF_SKY2D = 0x0002
SURF_SKY = 0x0004
SURF_TRIGGER = 0x0040
SURF_NODRAW = 0x0080
SURF_HINT = 0x0100
SURF_SKIP = 0x0200
_SKIP_SURF_FLAGS = SURF_SKY2D | SURF_SKY | SURF_TRIGGER | SURF_NODRAW | SURF_HINT | SURF_SKIP

_LUMP_HEADER = struct.Struct("<IIII")
_GAME_LUMP_ENTRY = struct.Struct("<4sHHii")
_PLANE_STRUCT = struct.Struct("<3ffi")
_MODEL_STRUCT = struct.Struct("<3f3f3fiii")  # 48 bytes
_DISPINFO_HEAD = struct.Struct("<3fiii")  # first 24 bytes of 176-byte ddispinfo_t
_DISPINFO_STRIDE = 176
_DISPVERT_STRUCT = struct.Struct("<3fff")  # 20 bytes

_ENTITY_BLOCK_RE = re.compile(r"\{([^{}]+)\}")
_KV_RE = re.compile(r'"([^"]+)"\s+"([^"]*)"')


def _material_color_rgb(mat: str) -> tuple[int, int, int]:
    """Map a normalized BSP material path to an architectural RGB color."""
    m = mat.lower()
    if "water" in m:
        return (43, 111, 158)
    if "grass" in m or "moss" in m:
        return (94, 118, 86)
    if "rock" in m or "cliff" in m or "stone" in m:
        return (126, 112, 98)
    if "dirt" in m or "ground" in m or "sand" in m or "gravel" in m or "mud" in m:
        return (142, 118, 92)
    if "red" in m or "brick" in m:
        return (158, 72, 60)
    if "blue" in m or "blu" in m:
        return (64, 108, 144)
    if "wood" in m or "plank" in m or "timber" in m:
        return (144, 110, 78)
    if "metal" in m or "steel" in m or "roof" in m or "corrugated" in m or "iron" in m:
        return (98, 110, 122)
    if "concrete" in m or "cement" in m or "wall" in m or "floor" in m:
        return (126, 134, 142)
    return (118, 128, 138)


def _normalize(v: Vec3) -> Vec3:
    mag = _length(v)
    return (v[0] / mag, v[1] / mag, v[2] / mag) if mag > 1e-8 else (0.0, 0.0, 1.0)


def _parse_vec3(raw: str | None) -> Vec3 | None:
    if not raw:
        return None
    parts = raw.strip().split()
    if len(parts) < 3:
        return None
    try:
        return (float(parts[0]), float(parts[1]), float(parts[2]))
    except ValueError:
        return None


def _dist3(a: Vec3, b: Vec3) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _rotate_source_angles(v: Vec3, angles: Vec3) -> Vec3:
    """Rotate a vector by Source Engine Euler angles `(pitch, yaw, roll)` in degrees."""
    pitch, yaw, roll = angles
    if abs(pitch) < 1e-6 and abs(yaw) < 1e-6 and abs(roll) < 1e-6:
        return v
    x, y, z = v
    if abs(roll) >= 1e-6:
        rr = math.radians(roll)
        cr, sr = math.cos(rr), math.sin(rr)
        y, z = y * cr - z * sr, y * sr + z * cr
    if abs(pitch) >= 1e-6:
        pr = math.radians(pitch)
        cp, sp = math.cos(pr), math.sin(pr)
        x, z = x * cp + z * sp, -x * sp + z * cp
    if abs(yaw) >= 1e-6:
        yr = math.radians(yaw)
        cy, sy = math.cos(yr), math.sin(yr)
        x, y = x * cy - y * sy, x * sy + y * cy
    return (x, y, z)


class _FileSlice(io.RawIOBase):
    """Zero-copy read-only seekable window over a byte range in an open binary file."""

    def __init__(self, fp: io.BufferedReader, start: int, length: int) -> None:
        self._fp = fp
        self._start = start
        self._length = length
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            target = offset
        elif whence == os.SEEK_CUR:
            target = self._pos + offset
        elif whence == os.SEEK_END:
            target = self._length + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self._pos = max(0, min(self._length, target))
        return self._pos

    def read(self, size: int = -1) -> bytes:
        rem = self._length - self._pos
        if rem <= 0:
            return b""
        to_read = rem if size is None or size < 0 else min(size, rem)
        self._fp.seek(self._start + self._pos)
        chunk = self._fp.read(to_read)
        self._pos += len(chunk)
        return chunk


@dataclass(frozen=True, slots=True)
class BSPPakAssetEntry:
    """`AssetEntry`-compatible view of a single file packed inside a `.bsp` Lump 40 ZIP."""

    path: str
    extension: str
    kind: str
    source: str
    size: int
    _zf: zipfile.ZipFile
    _member_name: str

    def read_bytes(self) -> bytes:
        try:
            return self._zf.read(self._member_name)
        except (zipfile.BadZipFile, RuntimeError, NotImplementedError, zlib.error) as exc:
            raise OSError(f"Failed to read pakfile entry {self._member_name}: {exc}") from exc

    def read_head(self, max_bytes: int) -> bytes:
        try:
            with self._zf.open(self._member_name, "r") as member:
                return member.read(max_bytes)
        except (zipfile.BadZipFile, RuntimeError, NotImplementedError, zlib.error) as exc:
            raise OSError(f"Failed to read pakfile entry {self._member_name}: {exc}") from exc


class BSPPakOverlayCatalog:
    """Asset lookup overlay that checks a `.bsp`'s Lump 40 pakfile before the global `AssetCatalog`.

    Community and Workshop TF2 maps (e.g. `pl_odyssey`, `pl_frontier_final`, `pl_pier`) pack
    custom `.vmt`, `.vtf`, and `.mdl`/`.vvd`/`.vtx` files directly inside Lump 40 (`LUMP_PAKFILE`).
    """

    def __init__(
        self,
        bsp_path: str | Path,
        *,
        base_catalog: AssetCatalog | None = None,
    ) -> None:
        self._path = Path(bsp_path).resolve()
        self._map_name = self._path.stem.lower()
        self._source_label = f"bsp:{self._path.name}"
        self._base = base_catalog
        self._fp: io.BufferedReader | None = None
        self._zf: zipfile.ZipFile | None = None
        self._entries: dict[str, tuple[str, int]] = {}
        self._open_pakfile()

    def _open_pakfile(self) -> None:
        if not self._path.is_file():
            return
        fp: io.BufferedReader | None = None
        zf: zipfile.ZipFile | None = None
        try:
            fp = self._path.open("rb")
            file_size = fp.seek(0, os.SEEK_END)
            fp.seek(0)
            head = fp.read(8)
            if len(head) < 8:
                fp.close()
                return
            magic, version = struct.unpack("<4sI", head)
            if magic != VBSP_MAGIC or version < 19 or version > 21:
                fp.close()
                return
            lump_pos = 8 + LUMP_PAKFILE * 16
            if lump_pos + 16 > file_size:
                fp.close()
                return
            fp.seek(lump_pos)
            off, length, _, _ = _LUMP_HEADER.unpack(fp.read(16))
            if off <= 0 or length < 22 or off + length > file_size:
                fp.close()
                return
            zf = zipfile.ZipFile(_FileSlice(fp, off, length), mode="r")
            entries: dict[str, tuple[str, int]] = {}
            for info in zf.infolist():
                if info.is_dir():
                    continue
                norm = info.filename.replace("\\", "/").lstrip("/").lower()
                if norm:
                    entries[norm] = (info.filename, info.file_size)
            self._fp = fp
            self._zf = zf
            self._entries = entries
        except (OSError, struct.error, zipfile.BadZipFile):
            if zf is not None:
                try:
                    zf.close()
                except OSError:
                    pass
            if fp is not None:
                try:
                    fp.close()
                except OSError:
                    pass

    @property
    def pak_entry_count(self) -> int:
        return len(self._entries)

    def close(self) -> None:
        if self._zf is not None:
            try:
                self._zf.close()
            except OSError:
                pass
            self._zf = None
        if self._fp is not None:
            try:
                self._fp.close()
            except OSError:
                pass
            self._fp = None

    def __enter__(self) -> BSPPakOverlayCatalog:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def _make_pak_entry(self, norm_key: str) -> BSPPakAssetEntry | None:
        if self._zf is None:
            return None
        hit = self._entries.get(norm_key)
        if hit is None:
            return None
        orig_name, size = hit
        ext = norm_key.rsplit(".", 1)[-1] if "." in norm_key.rsplit("/", 1)[-1] else ""
        return BSPPakAssetEntry(
            path=orig_name.replace("\\", "/").lstrip("/"),
            extension=ext,
            kind=classify_extension(ext),
            source=self._source_label,
            size=size,
            _zf=self._zf,
            _member_name=orig_name,
        )

    def _material_candidates(self, norm: str) -> list[str]:
        """Build candidate `.vmt` paths for Hammer material shorthands, map patches, and WVT patches."""
        cands: list[str] = []
        stem: str | None = None
        if not norm.startswith("materials/"):
            if norm.endswith(".vmt"):
                cands.append(f"materials/{norm}")
                stem = norm[:-4]
            elif "." not in norm.rsplit("/", 1)[-1]:
                cands.append(f"materials/{norm}.vmt")
                stem = norm
        else:
            if norm.endswith(".vmt"):
                stem = norm[len("materials/") : -4]
            elif "." not in norm.rsplit("/", 1)[-1]:
                cands.append(f"{norm}.vmt")
                stem = norm[len("materials/") :]

        if stem:
            cands.append(f"materials/maps/{self._map_name}/{stem}.vmt")
            if stem.endswith("_wvt_patch"):
                base_stem = stem[: -len("_wvt_patch")]
                if base_stem:
                    cands.append(f"materials/{base_stem}.vmt")
        return cands

    def get(self, path: str) -> Any:
        norm = path.replace("\\", "/").lstrip("/").lower()
        if norm in self._entries:
            return self._make_pak_entry(norm)

        cands = self._material_candidates(norm)
        for cand in cands:
            if cand in self._entries:
                return self._make_pak_entry(cand)

        if self._base is not None:
            hit = self._base.get(path)
            if hit is not None:
                return hit
            for cand in cands:
                hit = self._base.get(cand)
                if hit is not None:
                    return hit
        return None


def open_bsp_pak_overlay(
    bsp_path: str | Path,
    *,
    base_catalog: AssetCatalog | None = None,
) -> BSPPakOverlayCatalog:
    """Open a context-managed `BSPPakOverlayCatalog` over a compiled `.bsp`'s Lump 40 pakfile."""
    return BSPPakOverlayCatalog(bsp_path, base_catalog=base_catalog)


def _parse_bsp_entities(entity_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse Lump 0 entity blocks into `(skyname, raw_entities)`."""
    skyname = "sky_tf2_04"
    entities: list[dict[str, Any]] = []

    for block_match in _ENTITY_BLOCK_RE.finditer(entity_text):
        props: dict[str, str] = {}
        conns: list[tuple[str, str]] = []
        for k, v in _KV_RE.findall(block_match.group(1)):
            if "\x1b" in v or (k.startswith("On") and "," in v):
                conns.append((k, v))
            else:
                props[k] = v
        cls = props.get("classname", "")
        if not cls:
            continue
        low = cls.lower()
        if low == "worldspawn":
            skyname = props.get("skyname", skyname)
            continue
        entities.append({"classname": cls, "properties": props, "raw_connections": conns})

    return skyname, entities


def _parse_sprp_placements(sprp_data: bytes) -> list[dict[str, Any]]:
    """Parse all static prop placements `(model, origin, angles)` from Game Lump `sprp`."""
    if len(sprp_data) < 4:
        return []
    (dict_count,) = struct.unpack_from("<i", sprp_data, 0)
    if dict_count <= 0:
        return []

    model_dict: list[str] = []
    off = 4
    for _ in range(dict_count):
        if off + 128 > len(sprp_data):
            break
        raw = sprp_data[off : off + 128].split(b"\x00", 1)[0].decode("latin-1", errors="replace")
        model_dict.append(raw.replace("\\", "/").lstrip("/").lower())
        off += 128

    if off + 4 > len(sprp_data):
        return []
    (leaf_count,) = struct.unpack_from("<i", sprp_data, off)
    off += 4 + max(0, leaf_count) * 2
    if off + 4 > len(sprp_data):
        return []
    (prop_count,) = struct.unpack_from("<i", sprp_data, off)
    off += 4
    if prop_count <= 0 or off >= len(sprp_data):
        return []

    stride = (len(sprp_data) - off) // prop_count
    if stride < 26:
        return []

    placements: list[dict[str, Any]] = []
    for i in range(prop_count):
        pos = off + i * stride
        if pos + 26 > len(sprp_data):
            break
        ox, oy, oz = struct.unpack_from("<3f", sprp_data, pos)
        ap, ay, ar = struct.unpack_from("<3f", sprp_data, pos + 12)
        (prop_type,) = struct.unpack_from("<H", sprp_data, pos + 24)
        flags = 0
        if stride >= 32:
            flags = struct.unpack_from("<B", sprp_data, pos + 31)[0]
        if stride == 72:
            flags = struct.unpack_from("<I", sprp_data, pos + 64)[0]
        skin = struct.unpack_from("<i", sprp_data, pos + 32)[0] if stride >= 36 else 0
        light_org: Vec3 | None = None
        if (flags & 0x2) and stride >= 56:
            lx, ly, lz = struct.unpack_from("<3f", sprp_data, pos + 44)
            light_org = (lx, ly, lz)
        if 0 <= prop_type < len(model_dict) and model_dict[prop_type]:
            placements.append(
                {
                    "prop_index": i,
                    "model": model_dict[prop_type],
                    "origin": (ox, oy, oz),
                    "angles": (ap, ay, ar),
                    "skin": max(0, int(skin)),
                    "flags": int(flags),
                    "lighting_origin": light_org,
                }
            )
    return placements


def extract_bsp_preview_geometry(bsp_path: str | Path) -> dict[str, Any]:
    """Extract world faces, displacements, static props, and entities from a compiled `.bsp`."""
    path = Path(bsp_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"BSP file not found: {path}")

    with path.open("rb") as f:
        head = f.read(8)
        if len(head) < 8:
            raise BSPFormatError(f"Truncated BSP header in {path}")
        magic, version = struct.unpack("<4sI", head)
        if magic != VBSP_MAGIC:
            raise BSPFormatError(f"Invalid BSP magic {magic!r} in {path}")
        if version < 19 or version > 21:
            raise BSPFormatError(f"Unsupported VBSP version {version} in {path}")

        lump_dir = f.read(64 * 16)
        if len(lump_dir) < 64 * 16:
            raise BSPFormatError(f"Truncated BSP lump directory in {path}")
        lumps = [_LUMP_HEADER.unpack_from(lump_dir, i * 16) for i in range(64)]

        def _read_lump(idx: int) -> bytes:
            off, length, _, _ = lumps[idx]
            if off <= 0 or length <= 0:
                return b""
            f.seek(off)
            return decompress_lump_if_lzma(f.read(length))

        ent_text = _read_lump(LUMP_ENTITIES).decode("latin-1", errors="replace")
        planes_raw = _read_lump(LUMP_PLANES)
        texdata_raw = _read_lump(LUMP_TEXDATA)
        verts_raw = _read_lump(LUMP_VERTEXES)
        vis_raw = _read_lump(LUMP_VISIBILITY)
        nodes_raw = _read_lump(LUMP_NODES)
        texinfo_raw = _read_lump(LUMP_TEXINFO)
        faces_ldr_raw = _read_lump(LUMP_FACES)
        faces_hdr_raw = _read_lump(LUMP_FACES_HDR)
        light_ldr_raw = _read_lump(LUMP_LIGHTING)
        light_hdr_raw = _read_lump(LUMP_LIGHTING_HDR)
        use_hdr_lm = len(faces_hdr_raw) >= 56 and len(light_hdr_raw) >= 4
        faces_raw = faces_hdr_raw if use_hdr_lm else faces_ldr_raw
        light_raw = light_hdr_raw if use_hdr_lm else light_ldr_raw
        leafs_raw = _read_lump(LUMP_LEAFS)
        leafs_ver = lumps[LUMP_LEAFS][2]
        edges_raw = _read_lump(LUMP_EDGES)
        surfedges_raw = _read_lump(LUMP_SURFEDGES)
        models_raw = _read_lump(LUMP_MODELS)
        leaffaces_raw = _read_lump(LUMP_LEAFFACES)
        leafbrushes_raw = _read_lump(LUMP_LEAFBRUSHES)
        brushes_raw = _read_lump(LUMP_BRUSHES)
        brushsides_raw = _read_lump(LUMP_BRUSHSIDES)
        dispinfo_raw = _read_lump(LUMP_DISPINFO)
        dispverts_raw = _read_lump(LUMP_DISP_VERTS)
        leafwaterdata_raw = _read_lump(LUMP_LEAFWATERDATA)
        cubemaps_raw = _read_lump(LUMP_CUBEMAPS)
        str_data = _read_lump(LUMP_TEXDATA_STRING_DATA)
        str_table_raw = _read_lump(LUMP_TEXDATA_STRING_TABLE)
        overlays_raw = _read_lump(LUMP_OVERLAYS)
        amb_idx_hdr = _read_lump(LUMP_LEAF_AMBIENT_INDEX_HDR)
        amb_lit_hdr = _read_lump(LUMP_LEAF_AMBIENT_LIGHTING_HDR)
        use_hdr_amb = use_hdr_lm and len(amb_idx_hdr) >= 4 and len(amb_lit_hdr) >= 28
        amb_idx_raw = amb_idx_hdr if use_hdr_amb else _read_lump(LUMP_LEAF_AMBIENT_INDEX)
        amb_lit_raw = amb_lit_hdr if use_hdr_amb else _read_lump(LUMP_LEAF_AMBIENT_LIGHTING)

        sprp_placements: list[dict[str, Any]] = []
        gl_off, gl_len, _, _ = lumps[LUMP_GAME_LUMP]
        if gl_off > 0 and gl_len >= 4:
            f.seek(gl_off)
            raw_gcount = f.read(4)
            if len(raw_gcount) == 4:
                (gcount,) = struct.unpack("<i", raw_gcount)
                max_entries = max(0, min(gcount, 256, (gl_len - 4) // 16))
                g_raw = f.read(max_entries * 16)
                g_entries = [
                    _GAME_LUMP_ENTRY.unpack_from(g_raw, i * 16)
                    for i in range(len(g_raw) // 16)
                ]
                for gid, _gf, _gv, gofs, glen in g_entries:
                    if gid == SPRP_LUMP_ID and gofs > 0 and glen > 0:
                        f.seek(gofs)
                        sprp_placements = _parse_sprp_placements(decompress_lump_if_lzma(f.read(glen)))
                        break

    skyname, all_parsed_entities = _parse_bsp_entities(ent_text)
    sky3d_info: dict[str, Any] | None = None
    raw_entities: list[dict[str, Any]] = []
    for e in all_parsed_entities:
        if e["classname"].lower() == "sky_camera":
            ep = e["properties"]
            org = _parse_vec3(ep.get("origin"))
            if org is not None:
                try:
                    sc_val = float(ep.get("scale", "16"))
                except ValueError:
                    sc_val = 16.0
                sky_fog: dict[str, Any] = {"enabled": False, "color": [0.62, 0.70, 0.78], "start": 0.0, "end": 10000.0, "density": 0.0}
                if str(ep.get("fogenable", "0")).strip() == "1":
                    fc = _parse_vec3(ep.get("fogcolor"))
                    fcol = [round(max(0.0, min(1.0, c / 255.0)), 4) for c in fc] if fc else [0.62, 0.70, 0.78]
                    try:
                        fs = float(ep.get("fogstart", "0"))
                    except ValueError:
                        fs = 0.0
                    try:
                        fe = float(ep.get("fogend", "10000"))
                    except ValueError:
                        fe = 10000.0
                    try:
                        fd = max(0.0, min(1.0, float(ep.get("fogmaxdensity", "1.0"))))
                    except ValueError:
                        fd = 1.0
                    if fe > fs and fd > 0.0:
                        sky_fog = {"enabled": True, "color": fcol, "start": round(fs, 1), "end": round(fe, 1), "density": round(fd, 3)}
                sky3d_info = {
                    "origin": [round(org[0], 2), round(org[1], 2), round(org[2], 2)],
                    "scale": sc_val,
                    "fog": sky_fog,
                }
            continue
        raw_entities.append(e)

    # Compute playable envelope from spawns & objectives, rejecting outlier post-match podium rooms / 3D skyboxes
    raw_anchors: list[Vec3] = []
    for e in raw_entities:
        cls = e["classname"].lower()
        if cls in ("info_player_teamspawn", "team_control_point", "path_track"):
            org = _parse_vec3(e["properties"].get("origin"))
            if org is not None:
                raw_anchors.append(org)

    if len(raw_anchors) >= 5:
        mx = sorted(p[0] for p in raw_anchors)[len(raw_anchors) // 2]
        my = sorted(p[1] for p in raw_anchors)[len(raw_anchors) // 2]
        mz = sorted(p[2] for p in raw_anchors)[len(raw_anchors) // 2]
        med = (mx, my, mz)
        anchor_pts = [p for p in raw_anchors if _dist3(p, med) < 6500.0] or raw_anchors
    else:
        anchor_pts = raw_anchors

    play_min = (
        min(p[0] for p in anchor_pts) - 1800.0 if anchor_pts else -16000.0,
        min(p[1] for p in anchor_pts) - 1800.0 if anchor_pts else -16000.0,
        min(p[2] for p in anchor_pts) - 1200.0 if anchor_pts else -16000.0,
    )
    play_max = (
        max(p[0] for p in anchor_pts) + 1800.0 if anchor_pts else 16000.0,
        max(p[1] for p in anchor_pts) + 1800.0 if anchor_pts else 16000.0,
        max(p[2] for p in anchor_pts) + 1600.0 if anchor_pts else 16000.0,
    )

    # Unpack lookup tables & BSP tree (needed for exact 3D-skybox area test + ambient cubes)
    num_verts = len(verts_raw) // 12
    verts: list[Vec3] = [struct.unpack_from("<3f", verts_raw, i * 12) for i in range(num_verts)]
    num_edges = len(edges_raw) // 4
    edges = [struct.unpack_from("<2H", edges_raw, i * 4) for i in range(num_edges)]
    num_surfedges = len(surfedges_raw) // 4
    surfedges = struct.unpack_from(f"<{num_surfedges}i", surfedges_raw, 0) if num_surfedges else ()
    num_planes = len(planes_raw) // 20
    planes = [_PLANE_STRUCT.unpack_from(planes_raw, i * 20) for i in range(num_planes)]

    num_nodes = len(nodes_raw) // 32
    bsp_nodes = [struct.unpack_from("<iii", nodes_raw, i * 32) for i in range(num_nodes)] if num_nodes else []
    leaf_stride = 56 if leafs_ver == 0 else 32
    num_leafs = len(leafs_raw) // leaf_stride if leaf_stride else 0
    bsp_leafs = [
        struct.unpack_from("<ihH3h3hHHHHh", leafs_raw, i * leaf_stride) for i in range(num_leafs)
    ] if num_leafs else []
    num_leaffaces = len(leaffaces_raw) // 2
    leaffaces = struct.unpack_from(f"<{num_leaffaces}H", leaffaces_raw, 0) if num_leaffaces else ()
    num_leafbrushes = len(leafbrushes_raw) // 2
    leafbrushes = struct.unpack_from(f"<{num_leafbrushes}H", leafbrushes_raw, 0) if num_leafbrushes else ()
    num_brushes = len(brushes_raw) // 12
    bsp_brushes = [struct.unpack_from("<iii", brushes_raw, i * 12) for i in range(num_brushes)] if num_brushes else []
    num_brushsides = len(brushsides_raw) // 8
    bsp_brushsides = [struct.unpack_from("<Hhhh", brushsides_raw, i * 8) for i in range(num_brushsides)] if num_brushsides else []
    num_lwd = len(leafwaterdata_raw) // 12
    leafwaterdata = [struct.unpack_from("<ffhh", leafwaterdata_raw, i * 12) for i in range(num_lwd)] if num_lwd else []
    has_cubemaps = len(cubemaps_raw) > 0

    def _leaf_at(pt: Vec3) -> int:
        if not bsp_nodes:
            return 0
        idx = 0
        px, py, pz = pt
        while idx >= 0:
            if idx >= num_nodes:
                return 0
            pnum, c0, c1 = bsp_nodes[idx]
            nx, ny, nz, pd, _ = planes[pnum]
            idx = c0 if (nx * px + ny * py + nz * pz - pd) >= 0.0 else c1
        return -1 - idx

    def _area_of(pt: Vec3) -> int:
        li = _leaf_at(pt)
        if 0 <= li < num_leafs:
            return int(bsp_leafs[li][2]) & 0x1FF
        return 0

    sky_area: int | None = None
    if sky3d_info is not None and bsp_nodes and bsp_leafs:
        so = sky3d_info["origin"]
        sa = _area_of((float(so[0]), float(so[1]), float(so[2])))
        play_areas = {_area_of(p) for p in anchor_pts} if anchor_pts else set()
        if sa > 0 and sa not in play_areas:
            sky_area = sa

    # Flood-fill BSP LUMP_VISIBILITY clusters into connected components + LEAFFACES ordering
    cluster_comp: dict[int, int] = {}
    if len(vis_raw) >= 4:
        nc = struct.unpack_from("<i", vis_raw, 0)[0]
        if 0 < nc <= 65536 and 4 + nc * 8 <= len(vis_raw):
            parent = list(range(nc))

            def _uf_find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def _uf_union(a: int, b: int) -> None:
                ra, rb = _uf_find(a), _uf_find(b)
                if ra != rb:
                    if ra < rb:
                        parent[rb] = ra
                    else:
                        parent[ra] = rb

            for c_i in range(nc):
                pvs_ofs = struct.unpack_from("<i", vis_raw, 4 + c_i * 8)[0]
                if pvs_ofs < 0 or pvs_ofs >= len(vis_raw):
                    continue
                p_i = pvs_ofs
                cl_i = 0
                while cl_i < nc and p_i < len(vis_raw):
                    bv = vis_raw[p_i]
                    p_i += 1
                    if bv == 0:
                        if p_i >= len(vis_raw):
                            break
                        cl_i += vis_raw[p_i] * 8
                        p_i += 1
                    else:
                        for bit in range(8):
                            if (bv & (1 << bit)) and cl_i + bit < nc:
                                _uf_union(c_i, cl_i + bit)
                        cl_i += 8
            for c_i in range(nc):
                cluster_comp[c_i] = _uf_find(c_i)

    def _comp_of(pt: Vec3) -> int:
        if not cluster_comp or not bsp_leafs:
            return -1
        li = _leaf_at(pt)
        if 0 <= li < num_leafs:
            cl = int(bsp_leafs[li][1])
            return cluster_comp.get(cl, -1) if cl >= 0 else -1
        return -1

    face_comp: dict[int, int] = {}
    face_leaf_info: dict[int, tuple[Vec3, int]] = {}
    comp_boxes: dict[int, list[float]] = {}  # comp -> [minx,miny,minz, maxx,maxy,maxz]
    for lf in bsp_leafs:
        cl = int(lf[1])
        if cl < 0:
            continue
        is_sky_lf = sky_area is not None and (int(lf[2]) & 0x1FF) == sky_area
        comp = cluster_comp.get(cl, -1)
        if comp >= 0 and not is_sky_lf and not (lf[0] & 1):
            bx = comp_boxes.get(comp)
            if bx is None:
                comp_boxes[comp] = [float(lf[3]), float(lf[4]), float(lf[5]), float(lf[6]), float(lf[7]), float(lf[8])]
            else:
                if lf[3] < bx[0]: bx[0] = float(lf[3])
                if lf[4] < bx[1]: bx[1] = float(lf[4])
                if lf[5] < bx[2]: bx[2] = float(lf[5])
                if lf[6] > bx[3]: bx[3] = float(lf[6])
                if lf[7] > bx[4]: bx[4] = float(lf[7])
                if lf[8] > bx[5]: bx[5] = float(lf[8])
        flf, nlf = int(lf[9]), int(lf[10])
        if nlf > 0 and flf + nlf <= num_leaffaces:
            lctr: Vec3 = ((lf[3] + lf[6]) * 0.5, (lf[4] + lf[7]) * 0.5, (lf[5] + lf[8]) * 0.5)
            for k in range(nlf):
                fi_k = int(leaffaces[flf + k])
                if fi_k not in face_comp and comp >= 0:
                    face_comp[fi_k] = comp
                if fi_k not in face_leaf_info:
                    face_leaf_info[fi_k] = (lctr, flf + k)

    pvs_components: list[dict[str, Any]] = [
        {"comp": c_id, "mins": bx[:3], "maxs": bx[3:]}
        for c_id, bx in sorted(comp_boxes.items())
    ]
    emit_tri_comps = len(pvs_components) > 1

    def _is_in_playable_envelope(pt: Vec3) -> bool:
        if not anchor_pts:
            return True
        return (
            play_min[0] - 800.0 <= pt[0] <= play_max[0] + 800.0
            and play_min[1] - 800.0 <= pt[1] <= play_max[1] + 800.0
            and play_min[2] - 400.0 <= pt[2] <= play_max[2] + 600.0
        )

    def _is_in_3d_skybox(pt: Vec3) -> bool:
        if sky_area is not None:
            return _area_of(pt) == sky_area
        if sky3d_info is not None and not _is_in_playable_envelope(pt):
            return True
        return False

    num_str_table = len(str_table_raw) // 4
    str_offsets = struct.unpack_from(f"<{num_str_table}i", str_table_raw, 0) if num_str_table else ()

    def _texdata_info(td_idx: int) -> tuple[str, int, int]:
        if td_idx < 0 or td_idx * 32 + 32 > len(texdata_raw):
            return "", 512, 512
        name_id, tw, th = struct.unpack_from("<iii", texdata_raw, td_idx * 32 + 12)
        tw = tw if tw > 0 else 512
        th = th if th > 0 else 512
        if 0 <= name_id < len(str_offsets):
            so = str_offsets[name_id]
            if 0 <= so < len(str_data):
                end = str_data.find(b"\x00", so)
                raw_s = str_data[so : end if end != -1 else len(str_data)].decode("latin-1", errors="replace")
                return normalize_bsp_material(raw_s), tw, th
        return "", tw, th

    num_texinfo = len(texinfo_raw) // 72
    texinfo_flags: list[int] = []
    texinfo_mats: list[str] = []
    texinfo_uv_proj: list[tuple[tuple[float, float, float, float], tuple[float, float, float, float], float, float]] = []
    texinfo_lm_proj: list[tuple[tuple[float, float, float, float], tuple[float, float, float, float]]] = []
    for i in range(num_texinfo):
        base = i * 72
        s0, s1, s2, s3, t0, t1, t2, t3 = struct.unpack_from("<8f", texinfo_raw, base)
        ls0, ls1, ls2, ls3, lt0, lt1, lt2, lt3 = struct.unpack_from("<8f", texinfo_raw, base + 32)
        flags, td_idx = struct.unpack_from("<ii", texinfo_raw, base + 64)
        mat_name, tw, th = _texdata_info(td_idx)
        texinfo_flags.append(flags)
        texinfo_mats.append(mat_name)
        texinfo_uv_proj.append(((s0, s1, s2, s3), (t0, t1, t2, t3), float(tw), float(th)))
        texinfo_lm_proj.append(((ls0, ls1, ls2, ls3), (lt0, lt1, lt2, lt3)))

    num_disp = len(dispinfo_raw) // _DISPINFO_STRIDE
    num_dispverts = len(dispverts_raw) // 20

    # Parse dmodels (model 0 is worldspawn; models 1..N are brush entities referenced as "*1", "*2", ...)
    num_models = len(models_raw) // 48
    models = [_MODEL_STRUCT.unpack_from(models_raw, i * 48) for i in range(num_models)]
    world_first_face = models[0][10] if models else 0
    world_num_faces = models[0][11] if models else (len(faces_raw) // 56)

    # Compact flat interleaved triangle buffer for WebGL: [x,y,z, nx,ny,nz, r,g,b] (9 floats/vert)
    # Plus parallel material indices, UVs, lightmap UVs, and displacement blend alphas.
    world_verts_flat: list[float] = []
    world_uvs_flat: list[float] = []
    world_luvs_flat: list[float] = []
    world_alphas_flat: list[float] = []
    world_mat_table: list[str] = []
    world_mat_to_idx: dict[str, int] = {}
    world_tri_mats: list[int] = []
    world_tri_comps: list[int] = []
    glass_hints: list[list[float]] = []
    sky3d_verts_flat: list[float] = []
    sky3d_uvs_flat: list[float] = []
    sky3d_luvs_flat: list[float] = []
    sky3d_alphas_flat: list[float] = []
    sky3d_tri_mats: list[int] = []
    face_count_kept = 0
    disp_count_kept = 0
    geom_mins = [1e9, 1e9, 1e9]
    geom_maxs = [-1e9, -1e9, -1e9]

    # Deferred height-sorted VRAD baked lightmap atlas (`sqrt(clamp(lin / 4.0, 0, 1))` in RGBA8, 1px clamped border)
    _LM_MAX_W = 2048
    _LM_MAX_H = 4096
    _LM_SCALE = 4.0
    lm_raw_patches: list[tuple[int, int, int, bytearray]] = []  # (patch_id, lm_w, lm_h, rgba)
    lm_vert_refs: list[tuple[int, float, float]] = []  # per emitted world vertex
    sky3d_lm_vert_refs: list[tuple[int, float, float]] = []  # per emitted 3D skybox vertex

    def _collect_face_lightmap(
        lightofs: int,
        style0: int,
        lm_w: int,
        lm_h: int,
        flags: int,
    ) -> tuple[int, int, int] | None:
        if (
            not light_raw
            or lightofs < 0
            or style0 == 255
            or (flags & 0x400)
            or lm_w <= 0
            or lm_h <= 0
            or lm_w > 256
            or lm_h > 256
        ):
            return None
        need = lm_w * lm_h * 4
        if lightofs + need > len(light_raw):
            return None

        patch = bytearray(lm_w * lm_h * 4)
        inv_255 = 1.0 / 255.0
        _LOG_BIAS = 1.0 / 64.0
        _LOG_SCALE = 255.0 / 14.0
        for pi in range(lm_w * lm_h):
            off = lightofs + pi * 4
            r_b, g_b, b_b, exp_b = struct.unpack_from("<3Bb", light_raw, off)
            mul = math.ldexp(inv_255, exp_b)
            lr = r_b * mul
            lg = g_b * mul
            lb = b_b * mul
            di = pi * 4
            er = int((math.log2(lr + _LOG_BIAS) + 6.0) * _LOG_SCALE + 0.5) if lr > 0.0 else 0
            eg = int((math.log2(lg + _LOG_BIAS) + 6.0) * _LOG_SCALE + 0.5) if lg > 0.0 else 0
            eb = int((math.log2(lb + _LOG_BIAS) + 6.0) * _LOG_SCALE + 0.5) if lb > 0.0 else 0
            patch[di] = 255 if er >= 255 else (0 if er <= 0 else er)
            patch[di + 1] = 255 if eg >= 255 else (0 if eg <= 0 else eg)
            patch[di + 2] = 255 if eb >= 255 else (0 if eb <= 0 else eb)
            patch[di + 3] = 255
        pid = len(lm_raw_patches)
        lm_raw_patches.append((pid, lm_w, lm_h, patch))
        return pid, lm_w, lm_h

    def _expand_bounds(p: Vec3) -> None:
        if p[0] < geom_mins[0]:
            geom_mins[0] = p[0]
        if p[1] < geom_mins[1]:
            geom_mins[1] = p[1]
        if p[2] < geom_mins[2]:
            geom_mins[2] = p[2]
        if p[0] > geom_maxs[0]:
            geom_maxs[0] = p[0]
        if p[1] > geom_maxs[1]:
            geom_maxs[1] = p[1]
        if p[2] > geom_maxs[2]:
            geom_maxs[2] = p[2]

    def _mat_index(mat_name: str) -> int:
        key = mat_name.upper()
        if not key:
            return -1
        idx = world_mat_to_idx.get(key)
        if idx is None:
            idx = len(world_mat_table)
            world_mat_to_idx[key] = idx
            world_mat_table.append(key)
        return idx

    def _proj_uv(pt: Vec3, uv_proj: tuple[tuple[float, float, float, float], tuple[float, float, float, float], float, float] | None) -> tuple[float, float]:
        if uv_proj is None:
            return (0.0, 0.0)
        sv, tv, tw, th = uv_proj
        u = (sv[0] * pt[0] + sv[1] * pt[1] + sv[2] * pt[2] + sv[3]) / tw
        v = (tv[0] * pt[0] + tv[1] * pt[1] + tv[2] * pt[2] + tv[3]) / th
        return (round(u, 3), round(v, 3))

    def _emit_tri(
        a: Vec3,
        b: Vec3,
        c: Vec3,
        n: Vec3,
        rgb: tuple[int, int, int],
        mat_idx: int,
        uv_proj: tuple[tuple[float, float, float, float], tuple[float, float, float, float], float, float] | None,
        uv_pts: tuple[Vec3, Vec3, Vec3] | None = None,
        lm_pid: int = -1,
        luvs: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
        alphas: tuple[float, float, float] = (0.0, 0.0, 0.0),
        in_sky3d: bool = False,
        tri_comp: int = -1,
    ) -> None:
        r, g, bl = round(rgb[0] / 255.0, 3), round(rgb[1] / 255.0, 3), round(rgb[2] / 255.0, 3)
        nx, ny, nz = round(n[0], 3), round(n[1], 3), round(n[2], 3)
        dst_v = sky3d_verts_flat if in_sky3d else world_verts_flat
        dst_uv = sky3d_uvs_flat if in_sky3d else world_uvs_flat
        dst_al = sky3d_alphas_flat if in_sky3d else world_alphas_flat
        dst_lm = sky3d_lm_vert_refs if in_sky3d else lm_vert_refs
        dst_m = sky3d_tri_mats if in_sky3d else world_tri_mats
        dst_v.extend(
            (
                round(a[0], 1), round(a[1], 1), round(a[2], 1), nx, ny, nz, r, g, bl,
                round(b[0], 1), round(b[1], 1), round(b[2], 1), nx, ny, nz, r, g, bl,
                round(c[0], 1), round(c[1], 1), round(c[2], 1), nx, ny, nz, r, g, bl,
            )
        )
        pa, pb, pc = uv_pts if uv_pts is not None else (a, b, c)
        ua, va = _proj_uv(pa, uv_proj)
        ub, vb = _proj_uv(pb, uv_proj)
        uc, vc = _proj_uv(pc, uv_proj)
        dst_uv.extend((ua, va, ub, vb, uc, vc))
        dst_al.extend((round(alphas[0], 3), round(alphas[1], 3), round(alphas[2], 3)))
        if luvs is not None and lm_pid >= 0:
            dst_lm.append((lm_pid, luvs[0][0], luvs[0][1]))
            dst_lm.append((lm_pid, luvs[1][0], luvs[1][1]))
            dst_lm.append((lm_pid, luvs[2][0], luvs[2][1]))
        else:
            dst_lm.append((-1, 1.5, 1.5))
            dst_lm.append((-1, 1.5, 1.5))
            dst_lm.append((-1, 1.5, 1.5))
        dst_m.append(mat_idx)
        if not in_sky3d and emit_tri_comps:
            world_tri_comps.append(tri_comp)

    total_faces = len(faces_raw) // 56

    def _extract_face_range(
        first_face_idx: int,
        face_count: int,
        *,
        origin_offset: Vec3 = (0.0, 0.0, 0.0),
        angles: Vec3 = (0.0, 0.0, 0.0),
        allow_displacements: bool = True,
    ) -> None:
        nonlocal face_count_kept, disp_count_kept
        has_xform = (
            abs(origin_offset[0]) > 1e-6
            or abs(origin_offset[1]) > 1e-6
            or abs(origin_offset[2]) > 1e-6
            or abs(angles[0]) > 1e-6
            or abs(angles[1]) > 1e-6
            or abs(angles[2]) > 1e-6
        )
        has_rot = abs(angles[0]) > 1e-6 or abs(angles[1]) > 1e-6 or abs(angles[2]) > 1e-6

        if first_face_idx < 0 or face_count <= 0:
            return
        for fi in range(first_face_idx, min(first_face_idx + face_count, total_faces)):
            foff = fi * 56
            planenum, side_flag, _on_node, first_edge, num_edges, texinfo_idx, disp_idx = struct.unpack_from(
                "<HBBihhh", faces_raw, foff
            )
            style0 = faces_raw[foff + 16]
            lightofs = struct.unpack_from("<i", faces_raw, foff + 20)[0]
            lm_min_u, lm_min_v, lm_sz_u, lm_sz_v = struct.unpack_from("<4i", faces_raw, foff + 28)
            if num_edges < 3 or first_edge < 0 or first_edge + num_edges > num_surfedges:
                continue
            ti_flags = 0
            lm_proj = None
            if 0 <= texinfo_idx < num_texinfo:
                ti_flags = texinfo_flags[texinfo_idx]
                if ti_flags & _SKIP_SURF_FLAGS:
                    continue
                mat = texinfo_mats[texinfo_idx]
                if mat.lower().startswith("tools/"):
                    continue
                uv_proj = texinfo_uv_proj[texinfo_idx]
                lm_proj = texinfo_lm_proj[texinfo_idx]
            else:
                mat = ""
                uv_proj = None

            # Reconstruct face vertex ring in model-local coordinates
            local_ring: list[Vec3] = []
            for ei in range(num_edges):
                se = surfedges[first_edge + ei]
                e_idx = se if se >= 0 else -se
                if e_idx >= len(edges):
                    local_ring = []
                    break
                v_idx = edges[e_idx][0] if se >= 0 else edges[e_idx][1]
                if v_idx >= num_verts:
                    local_ring = []
                    break
                local_ring.append(verts[v_idx])
            if len(local_ring) < 3:
                continue

            if has_xform:
                ring: list[Vec3] = []
                for pt in local_ring:
                    rp = _rotate_source_angles(pt, angles) if has_rot else pt
                    ring.append((rp[0] + origin_offset[0], rp[1] + origin_offset[1], rp[2] + origin_offset[2]))
            else:
                ring = local_ring

            cx = sum(p[0] for p in ring) / len(ring)
            cy = sum(p[1] for p in ring) / len(ring)
            cz = sum(p[2] for p in ring) / len(ring)
            if 0 <= planenum < num_planes:
                pnx, pny, pnz, _, _ = planes[planenum]
                probe_pt = (cx + pnx * 4.0, cy + pny * 4.0, cz + pnz * 4.0)
            else:
                probe_pt = (cx, cy, cz)
            in_sky3d = _is_in_3d_skybox(probe_pt)
            in_play_env = _is_in_playable_envelope(probe_pt)
            if in_sky3d:
                if sky3d_info is None:
                    continue
            elif sky_area is None and not in_play_env:
                continue

            mat_idx = _mat_index(mat)
            rgb = _material_color_rgb(mat)
            fcomp = face_comp.get(fi, -1) if not has_xform else _comp_of(probe_pt)
            if fcomp < 0 and not in_sky3d:
                fcomp = _comp_of(probe_pt)

            # Displacement surface (e.g. Upward's mountain cliffs & rolling hills!)
            if allow_displacements and disp_idx >= 0 and disp_idx < num_disp and len(ring) == 4:
                sx, sy, sz, dv_start, _dt_start, power = _DISPINFO_HEAD.unpack_from(dispinfo_raw, disp_idx * _DISPINFO_STRIDE)
                if 2 <= power <= 4:
                    grid_n = (1 << power) + 1
                    total_dv = grid_n * grid_n
                    if dv_start >= 0 and dv_start + total_dv <= num_dispverts:
                        start_pos = (sx, sy, sz)
                        best_i = min(range(4), key=lambda k: _dist3(ring[k], start_pos))
                        c = [ring[(best_i + k) % 4] for k in range(4)]

                        # Downsample power=4 (17x17 -> 9x9) to keep standalone JSON lean while preserving cliff silhouettes
                        step = 2 if power == 4 else 1
                        pts_grid: list[list[Vec3]] = []
                        alpha_grid: list[list[float]] = []
                        for r_i in range(0, grid_n, step):
                            v_t = r_i / (grid_n - 1)
                            left = (
                                c[0][0] + (c[1][0] - c[0][0]) * v_t,
                                c[0][1] + (c[1][1] - c[0][1]) * v_t,
                                c[0][2] + (c[1][2] - c[0][2]) * v_t,
                            )
                            right = (
                                c[3][0] + (c[2][0] - c[3][0]) * v_t,
                                c[3][1] + (c[2][1] - c[3][1]) * v_t,
                                c[3][2] + (c[2][2] - c[3][2]) * v_t,
                            )
                            row_pts: list[Vec3] = []
                            row_al: list[float] = []
                            for c_i in range(0, grid_n, step):
                                u_t = c_i / (grid_n - 1)
                                bx = left[0] + (right[0] - left[0]) * u_t
                                by = left[1] + (right[1] - left[1]) * u_t
                                bz = left[2] + (right[2] - left[2]) * u_t
                                dvx, dvy, dvz, ddist, dalpha = _DISPVERT_STRUCT.unpack_from(
                                    dispverts_raw, (dv_start + r_i * grid_n + c_i) * 20
                                )
                                pt = (bx + dvx * ddist, by + dvy * ddist, bz + dvz * ddist)
                                if not in_sky3d and in_play_env:
                                    _expand_bounds(pt)
                                row_pts.append(pt)
                                row_al.append(max(0.0, min(1.0, dalpha / 255.0)))
                            pts_grid.append(row_pts)
                            alpha_grid.append(row_al)

                        gn = len(pts_grid)
                        lm_info = _collect_face_lightmap(lightofs, style0, lm_sz_u + 1, lm_sz_v + 1, ti_flags)
                        for r_i in range(gn - 1):
                            for c_i in range(gn - 1):
                                p00 = pts_grid[r_i][c_i]
                                p10 = pts_grid[r_i + 1][c_i]
                                p11 = pts_grid[r_i + 1][c_i + 1]
                                p01 = pts_grid[r_i][c_i + 1]
                                a00 = alpha_grid[r_i][c_i]
                                a10 = alpha_grid[r_i + 1][c_i]
                                a11 = alpha_grid[r_i + 1][c_i + 1]
                                a01 = alpha_grid[r_i][c_i + 1]
                                n1 = _normalize(_cross(_sub(p11, p00), _sub(p10, p00)))
                                n2 = _normalize(_cross(_sub(p01, p00), _sub(p11, p00)))
                                if lm_info is not None:
                                    pid, lw, lh = lm_info
                                    inv_g = 1.0 / max(1, gn - 1)
                                    lu00 = (0.5 + (c_i * inv_g) * (lw - 1), 0.5 + (r_i * inv_g) * (lh - 1))
                                    lu10 = (0.5 + (c_i * inv_g) * (lw - 1), 0.5 + ((r_i + 1) * inv_g) * (lh - 1))
                                    lu11 = (0.5 + ((c_i + 1) * inv_g) * (lw - 1), 0.5 + ((r_i + 1) * inv_g) * (lh - 1))
                                    lu01 = (0.5 + ((c_i + 1) * inv_g) * (lw - 1), 0.5 + (r_i * inv_g) * (lh - 1))
                                    _emit_tri(p00, p11, p10, n1, rgb, mat_idx, uv_proj, lm_pid=pid, luvs=(lu00, lu11, lu10), alphas=(a00, a11, a10), in_sky3d=in_sky3d, tri_comp=fcomp)
                                    _emit_tri(p00, p01, p11, n2, rgb, mat_idx, uv_proj, lm_pid=pid, luvs=(lu00, lu01, lu11), alphas=(a00, a01, a11), in_sky3d=in_sky3d, tri_comp=fcomp)
                                else:
                                    _emit_tri(p00, p11, p10, n1, rgb, mat_idx, uv_proj, alphas=(a00, a11, a10), in_sky3d=in_sky3d, tri_comp=fcomp)
                                    _emit_tri(p00, p01, p11, n2, rgb, mat_idx, uv_proj, alphas=(a00, a01, a11), in_sky3d=in_sky3d, tri_comp=fcomp)
                        disp_count_kept += 1
                        continue

            # Standard planar BSP face (Source stores both directions of a plane; do NOT flip by side_flag)
            if planenum < num_planes:
                px, py, pz, _, _ = planes[planenum]
                n = (px, py, pz)
                if has_rot:
                    n = _normalize(_rotate_source_angles(n, angles))
            else:
                n = _normalize(_cross(_sub(ring[2], ring[0]), _sub(ring[1], ring[0])))

            if not in_sky3d and in_play_env:
                for pt in ring:
                    _expand_bounds(pt)
            lm_info = _collect_face_lightmap(lightofs, style0, lm_sz_u + 1, lm_sz_v + 1, ti_flags) if lm_proj is not None else None
            ring_luvs: list[tuple[float, float]] | None = None
            lm_pid = -1
            if lm_info is not None and lm_proj is not None:
                lm_pid, _lw, _lh = lm_info
                lsv, ltv = lm_proj
                ring_luvs = [
                    (
                        lsv[0] * lp[0] + lsv[1] * lp[1] + lsv[2] * lp[2] + lsv[3] - lm_min_u + 0.5,
                        ltv[0] * lp[0] + ltv[1] * lp[1] + ltv[2] * lp[2] + ltv[3] - lm_min_v + 0.5,
                    )
                    for lp in local_ring
                ]
            # Record leaf center & LEAFFACES order with material key (filtered by resolved translucent mode in scene.py)
            if not in_sky3d and not has_xform and fi in face_leaf_info:
                lctr, lf_idx = face_leaf_info[fi]
                glass_hints.append([round(cx, 1), round(cy, 1), round(cz, 1), round(lctr[0], 1), round(lctr[1], 1), round(lctr[2], 1), lf_idx, mat.upper()])
            # Source face winding is clockwise when viewed from front -> emit CCW fan `(0, i+1, i)`
            for i in range(1, len(ring) - 1):
                uv_pts = (local_ring[0], local_ring[i + 1], local_ring[i]) if has_xform else None
                tri_luvs = (ring_luvs[0], ring_luvs[i + 1], ring_luvs[i]) if ring_luvs is not None else None
                _emit_tri(ring[0], ring[i + 1], ring[i], n, rgb, mat_idx, uv_proj, uv_pts=uv_pts, lm_pid=lm_pid, luvs=tri_luvs, in_sky3d=in_sky3d, tri_comp=fcomp)
            face_count_kept += 1

    _extract_face_range(world_first_face, world_num_faces, allow_displacements=True)

    # Also include visible structural brush entities (`func_brush`, `func_door`, `func_illusionary`, etc.)
    for ent in raw_entities:
        if ent["classname"].lower() not in _VISIBLE_BRUSH_ENTITY_CLASSES:
            continue
        props = ent["properties"]
        if str(props.get("StartDisabled", "0")).strip() == "1":
            continue
        if str(props.get("rendermode", "0")).strip() == "10":
            continue  # Source `kRenderNone` (Don't Render)
        m_str = props.get("model", "")
        if not m_str.startswith("*") or not m_str[1:].isdigit():
            continue
        mi = int(m_str[1:])
        if not (1 <= mi < len(models)):
            continue
        ent_origin = _parse_vec3(props.get("origin")) or (0.0, 0.0, 0.0)
        ent_angles = _parse_vec3(props.get("angles")) or (0.0, 0.0, 0.0)
        _extract_face_range(
            models[mi][10],
            models[mi][11],
            origin_offset=ent_origin,
            angles=ent_angles,
            allow_displacements=False,
        )

    # Build pure-Python BSP ambient cube + sun-visibility + local light sampler (H7)
    num_amb_idx = len(amb_idx_raw) // 4
    amb_index = [struct.unpack_from("<HH", amb_idx_raw, i * 4) for i in range(num_amb_idx)] if num_amb_idx else []
    num_amb_samp = len(amb_lit_raw) // 28

    sun_to_dir: Vec3 = (0.45, -0.35, 0.82)
    bsp_local_lights: list[tuple[Vec3, tuple[float, float, float], bool, Vec3, float, float]] = []
    for re_e in raw_entities:
        rc = re_e["classname"].lower()
        rp = re_e["properties"]
        if rc == "light_environment":
            ang_s = _parse_vec3(rp.get("angles")) or (0.0, 135.0, 0.0)
            try:
                sp_deg = float(rp.get("pitch", str(ang_s[0])))
            except ValueError:
                sp_deg = -45.0
            pr, yr = math.radians(sp_deg), math.radians(ang_s[1])
            sun_to_dir = (-math.cos(yr) * math.cos(pr), -math.sin(yr) * math.cos(pr), -math.sin(pr))
        elif rc in ("light", "light_spot"):
            lo = _parse_vec3(rp.get("origin"))
            if lo is None:
                continue
            raw_l = rp.get("_lighthdr") or rp.get("_lightHDR")
            if not raw_l or raw_l.strip().startswith("-1"):
                raw_l = rp.get("_light", "255 255 255 200")
            try:
                parts = [float(x) for x in raw_l.split()]
                bri = parts[3] if len(parts) >= 4 else 200.0
                if len(parts) >= 3 and bri > 1.0:
                    lcol = (
                        (max(0.0, min(1.0, parts[0] / 255.0)) ** 2.2) * (bri / 255.0),
                        (max(0.0, min(1.0, parts[1] / 255.0)) ** 2.2) * (bri / 255.0),
                        (max(0.0, min(1.0, parts[2] / 255.0)) ** 2.2) * (bri / 255.0),
                    )
                    is_sp = rc == "light_spot"
                    sdir: Vec3 = (0.0, 0.0, -1.0)
                    ic, oc = -1.0, -1.0
                    if is_sp:
                        sa = _parse_vec3(rp.get("angles")) or (0.0, 0.0, 0.0)
                        sp = float(rp.get("pitch", str(sa[0])))
                        pr, yr = math.radians(sp), math.radians(sa[1])
                        sdir = (math.cos(yr) * math.cos(pr), math.sin(yr) * math.cos(pr), math.sin(pr))
                        ic = math.cos(math.radians(float(rp.get("_inner_cone", "30"))))
                        oc = math.cos(math.radians(float(rp.get("_cone", "50"))))
                    bsp_local_lights.append((lo, lcol, is_sp, sdir, ic, oc))
            except (ValueError, IndexError):
                pass

    def _is_solid(pt: Vec3) -> bool:
        li = _leaf_at(pt)
        return 0 <= li < num_leafs and bool(bsp_leafs[li][0] & 1)

    def _hit_is_sky_brush(li: int, q: Vec3) -> bool:
        if not (0 <= li < num_leafs) or not bsp_brushes or not bsp_brushsides or not leafbrushes:
            return False
        lf = bsp_leafs[li]
        flb, nlb = lf[11], lf[12]
        if nlb == 0 or flb + nlb > num_leafbrushes:
            return False
        qx, qy, qz = q
        hit_sky = False
        hit_non_sky = False
        for k in range(flb, flb + nlb):
            bi = leafbrushes[k]
            if bi >= num_brushes:
                continue
            fs, ns, b_contents = bsp_brushes[bi]
            if not (b_contents & 1) or fs < 0 or fs + ns > num_brushsides:
                continue
            inside = True
            has_sky_side = False
            for si in range(fs, fs + ns):
                pidx, tidx, _disp, _bevel = bsp_brushsides[si]
                if pidx < num_planes:
                    pnx, pny, pnz, pd, _ = planes[pidx]
                    if pnx * qx + pny * qy + pnz * qz - pd > 1.5:
                        inside = False
                        break
                if 0 <= tidx < num_texinfo and (texinfo_flags[tidx] & (SURF_SKY | SURF_SKY2D)):
                    has_sky_side = True
            if inside:
                if has_sky_side:
                    hit_sky = True
                else:
                    hit_non_sky = True
        return hit_sky and not hit_non_sky

    def _sun_visible_bsp(pt: Vec3) -> float:
        if not bsp_leafs:
            return 1.0
        dx, dy, dz = sun_to_dir
        prev_t = 0.0
        for t in (*range(12, 400, 12), *range(400, 3000, 48)):
            q = (pt[0] + dx * t, pt[1] + dy * t, pt[2] + dz * t)
            li = _leaf_at(q)
            if 0 <= li < num_leafs and (bsp_leafs[li][0] & 1):
                lo, hi = prev_t, float(t)
                for _ in range(4):
                    mid = 0.5 * (lo + hi)
                    mli = _leaf_at((pt[0] + dx * mid, pt[1] + dy * mid, pt[2] + dz * mid))
                    if 0 <= mli < num_leafs and (bsp_leafs[mli][0] & 1):
                        hi = mid
                    else:
                        lo = mid
                hit_q = (pt[0] + dx * (hi + 0.5), pt[1] + dy * (hi + 0.5), pt[2] + dz * (hi + 0.5))
                hit_li = _leaf_at(hit_q)
                return 1.0 if _hit_is_sky_brush(hit_li, hit_q) else 0.0
            prev_t = float(t)
        return 1.0

    def _point_vis_bsp(a: Vec3, b: Vec3) -> bool:
        dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist < 8.0 or not bsp_leafs:
            return True
        inv_d = 1.0 / dist
        step = max(24.0, dist / 12.0)
        t = 16.0
        while t < dist - 16.0:
            if _is_solid((a[0] + dx * inv_d * t, a[1] + dy * inv_d * t, a[2] + dz * inv_d * t)):
                return False
            t += step
        return True

    def _sample_ambient_cube(pt: Vec3, *, include_local: bool = False) -> tuple[list[float], float]:
        cube = [0.15] * 18
        sample_pt = pt
        if bsp_leafs and amb_index and num_amb_samp:
            chosen_li = -1
            for ox, oy, oz in ((0.0, 0.0, 0.0), (0.0, 0.0, 24.0), (32.0, 0.0, 16.0), (-32.0, 0.0, 16.0), (0.0, 32.0, 16.0), (0.0, -32.0, 16.0), (0.0, 0.0, 48.0), (0.0, 0.0, -16.0)):
                cand = (pt[0] + ox, pt[1] + oy, pt[2] + oz)
                li = _leaf_at(cand)
                if 0 <= li < len(amb_index) and amb_index[li][0] > 0:
                    chosen_li = li
                    sample_pt = cand
                    break
            if chosen_li >= 0:
                cnt, first = amb_index[chosen_li]
                lf = bsp_leafs[chosen_li]
                mnx, mny, mnz, mxx, mxy, mxz = lf[3], lf[4], lf[5], lf[6], lf[7], lf[8]
                fx = (sample_pt[0] - mnx) / max(1.0, mxx - mnx) * 255.0
                fy = (sample_pt[1] - mny) / max(1.0, mxy - mny) * 255.0
                fz = (sample_pt[2] - mnz) / max(1.0, mxz - mnz) * 255.0
                best_si = first
                best_d2 = 1e18
                for si in range(first, min(first + cnt, num_amb_samp)):
                    so = si * 28
                    sx, sy, sz = amb_lit_raw[so + 24], amb_lit_raw[so + 25], amb_lit_raw[so + 26]
                    d2 = (sx - fx) ** 2 + (sy - fy) ** 2 + (sz - fz) ** 2
                    if d2 < best_d2:
                        best_d2 = d2
                        best_si = si
                so = best_si * 28
                for side_i in range(6):
                    rb, gb, bb, eb = struct.unpack_from("<3Bb", amb_lit_raw, so + side_i * 4)
                    mul = math.ldexp(1.0, eb)
                    cube[side_i * 3] = rb * mul
                    cube[side_i * 3 + 1] = gb * mul
                    cube[side_i * 3 + 2] = bb * mul
        if include_local and bsp_local_lights:
            contribs: list[tuple[float, Vec3, Vec3, tuple[float, float, float]]] = []
            for lo, lcol, is_sp, sdir, ic, oc in bsp_local_lights:
                vx, vy, vz = lo[0] - sample_pt[0], lo[1] - sample_pt[1], lo[2] - sample_pt[2]
                dist = math.sqrt(vx * vx + vy * vy + vz * vz)
                if dist > 900.0 or dist < 1.0:
                    continue
                lx, ly, lz = vx / dist, vy / dist, vz / dist
                spot = 1.0
                if is_sp:
                    cval = -(lx * sdir[0] + ly * sdir[1] + lz * sdir[2])
                    if cval <= oc:
                        continue
                    spot = min(1.0, max(0.0, (cval - oc) / max(1e-4, ic - oc)))
                atten = min(4.0, 10000.0 / max(100.0, dist * dist)) * spot
                rad = (lcol[0] * atten, lcol[1] * atten, lcol[2] * atten)
                sc = max(rad)
                if sc > 0.02:
                    contribs.append((sc, lo, (lx, ly, lz), rad))
            contribs.sort(key=lambda it: it[0], reverse=True)
            used = 0
            for _sc, lo, (lx, ly, lz), rad in contribs:
                if used >= 4:
                    break
                if not _point_vis_bsp(sample_pt, lo):
                    continue
                used += 1
                axes = (
                    (0, lx) if lx > 0 else (1, -lx),
                    (2, ly) if ly > 0 else (3, -ly),
                    (4, lz) if lz > 0 else (5, -lz),
                )
                for ai, wgt in axes:
                    cube[ai * 3] += rad[0] * wgt
                    cube[ai * 3 + 1] += rad[1] * wgt
                    cube[ai * 3 + 2] += rad[2] * wgt
        return [round(v, 4) for v in cube], _sun_visible_bsp(sample_pt)

    # Split playable vs 3D-skybox static props and compute compiled ambient cubes + sun visibility
    kept_props: list[dict[str, Any]] = []
    sky3d_props: list[dict[str, Any]] = []
    for sp in sprp_placements:
        org = sp["origin"]
        lo_pt = sp.get("lighting_origin")
        q = lo_pt if lo_pt is not None else (org[0], org[1], org[2] + 24.0)
        if _is_solid(q):
            q = (org[0], org[1], org[2] + 24.0)
        # Classify using an open air probe above the prop origin so sunken skybox rocks/boulders stay in sky3d
        prop_in_sky = False
        if sky_area is not None:
            for dz in (24.0, 48.0, 8.0, 0.0, 96.0):
                probe = (org[0], org[1], org[2] + dz)
                pa = _area_of(probe)
                if pa > 0:
                    prop_in_sky = (pa == sky_area)
                    break
            else:
                prop_in_sky = _is_in_3d_skybox(q)
        else:
            prop_in_sky = _is_in_3d_skybox(q)
        if prop_in_sky:
            if sky3d_info is not None:
                acube, svis = _sample_ambient_cube(q, include_local=False)
                sky3d_props.append(dict(sp, ambient_cube=acube, sun_vis=svis))
        elif sky_area is not None or _is_in_playable_envelope(org):
            acube, svis = _sample_ambient_cube(q, include_local=True)
            kept_props.append(dict(sp, ambient_cube=acube, sun_vis=svis, comp=_comp_of(q)))

    # Pre-sample compiled lighting for dynamic props and pickups in raw_entities
    for re_e in raw_entities:
        rc = re_e["classname"].lower()
        if rc.startswith("prop_dynamic") or rc.startswith("prop_physics") or rc.startswith("item_healthkit") or rc.startswith("item_ammopack"):
            org = _parse_vec3(re_e["properties"].get("origin"))
            if org is not None:
                q = (org[0], org[1], org[2] + 24.0)
                acube, svis = _sample_ambient_cube(q, include_local=True)
                re_e["ambient_cube"] = acube
                re_e["sun_vis"] = svis
                re_e["comp"] = _comp_of(q)

    # Extract compiled BSP `LUMP_OVERLAYS` (352-byte records matching studio/render.py)
    overlays_out: list[dict[str, Any]] = []
    num_ov = len(overlays_raw) // 352
    for oi in range(num_ov):
        ob = oi * 352
        _oid, ov_tex, _fc = struct.unpack_from("<ihH", overlays_raw, ob)
        if not (0 <= ov_tex < num_texinfo):
            continue
        ov_mat = texinfo_mats[ov_tex]
        if not ov_mat or ov_mat.lower().startswith("tools/"):
            continue
        u0, u1, v0, v1 = struct.unpack_from("<4f", overlays_raw, ob + 264)
        uvp = struct.unpack_from("<12f", overlays_raw, ob + 280)
        org_x, org_y, org_z = struct.unpack_from("<3f", overlays_raw, ob + 328)
        nrm_x, nrm_y, nrm_z = struct.unpack_from("<3f", overlays_raw, ob + 340)
        bu = (uvp[2], uvp[5], uvp[8])
        nrm = (nrm_x, nrm_y, nrm_z)
        bv = _cross(nrm, bu)
        if uvp[11] == 1.0:
            bv = (-bv[0], -bv[1], -bv[2])
        pts: list[list[float]] = []
        for qi in range(4):
            qx, qy = uvp[qi * 3], uvp[qi * 3 + 1]
            pts.append([
                round(org_x + bu[0] * qx + bv[0] * qy + nrm_x * 0.6, 2),
                round(org_y + bu[1] * qx + bv[1] * qy + nrm_y * 0.6, 2),
                round(org_z + bu[2] * qx + bv[2] * qy + nrm_z * 0.6, 2),
            ])
        ov_q = (org_x + nrm_x * 8.0, org_y + nrm_y * 8.0, org_z + nrm_z * 8.0)
        ov_sky = _is_in_3d_skybox(ov_q)
        if ov_sky and sky3d_info is None:
            continue
        ov_cube, ov_svis = _sample_ambient_cube(ov_q, include_local=True)
        render_order = (_fc >> 14) & 0x3
        overlays_out.append(
            {
                "material": ov_mat.upper(),
                "verts": pts,
                "uvs": [[round(u0, 4), round(v0, 4)], [round(u0, 4), round(v1, 4)], [round(u1, 4), round(v1, 4)], [round(u1, 4), round(v0, 4)]],
                "normal": [round(nrm_x, 4), round(nrm_y, 4), round(nrm_z, 4)],
                "ambient_cube": ov_cube,
                "sun_vis": ov_svis,
                "in_sky3d": ov_sky,
                "comp": -1 if ov_sky else _comp_of(ov_q),
                "render_order": render_order,
                "_order_idx": oi,
            }
        )
    overlays_out.sort(key=lambda item: (item["render_order"], item["_order_idx"]))
    for ov in overlays_out:
        ov.pop("_order_idx", None)

    # Extract playable underwater leaf volumes (exclude 3D-skybox water leaves!)
    water_volumes: list[dict[str, Any]] = []
    seen_wboxes: set[tuple[int, int, int, int, int, int]] = set()
    for lf in bsp_leafs:
        lw_id = lf[13]
        if 0 <= lw_id < num_lwd and not (lf[0] & 1):
            if sky_area is not None and (int(lf[2]) & 0x1FF) == sky_area:
                continue
            wbox = (lf[3], lf[4], lf[5], lf[6], lf[7], lf[8])
            if wbox in seen_wboxes:
                continue
            seen_wboxes.add(wbox)
            surf_z, _min_z, surf_ti, _pad = leafwaterdata[lw_id]
            wmat = texinfo_mats[surf_ti].upper() if 0 <= surf_ti < num_texinfo else ""
            water_volumes.append(
                {
                    "mins": [float(lf[3]), float(lf[4]), float(lf[5])],
                    "maxs": [float(lf[6]), float(lf[7]), float(lf[8])],
                    "surface_z": round(float(surf_z), 2),
                    "material": wmat,
                }
            )

    # Resolve brush-entity origins from dmodels (`model: "*12"`)
    model_bounds: dict[str, tuple[Vec3, Vec3]] = {}
    for mi in range(1, len(models)):
        m = models[mi]
        model_bounds[f"*{mi}"] = ((m[0], m[1], m[2]), (m[3], m[4], m[5]))

    # Finalize height-sorted shelf-packed VRAD lightmap atlas PNG and normalize lightmap UVs to [0, 1]
    lightmap_info: dict[str, Any] | None = None
    if lm_raw_patches:
        sorted_patches = sorted(lm_raw_patches, key=lambda item: (-item[2], -item[1]))
        lm_shelf_x = 4
        lm_shelf_y = 0
        lm_shelf_h = 4
        placed: list[tuple[int, int, int, int, bytearray]] = []
        pid_offsets: dict[int, tuple[int, int]] = {}
        overflow_count = 0
        for pid, lw, lh, patch in sorted_patches:
            pw, ph = lw + 2, lh + 2
            if lm_shelf_x + pw > _LM_MAX_W:
                lm_shelf_x = 0
                lm_shelf_y += lm_shelf_h
                lm_shelf_h = 0
            if lm_shelf_y + ph > _LM_MAX_H:
                overflow_count += 1
                continue
            ox, oy = lm_shelf_x + 1, lm_shelf_y + 1
            lm_shelf_x += pw
            lm_shelf_h = max(lm_shelf_h, ph)
            placed.append((ox, oy, lw, lh, patch))
            pid_offsets[pid] = (ox, oy)

        atlas_w = _LM_MAX_W
        raw_h = max(8, lm_shelf_y + lm_shelf_h)
        atlas_h = 16
        while atlas_h < raw_h and atlas_h < _LM_MAX_H:
            atlas_h <<= 1
        atlas_rgba = bytearray(atlas_w * atlas_h * 4)
        for wy in range(3):
            for wx in range(3):
                di = (wy * atlas_w + wx) * 4
                atlas_rgba[di : di + 4] = b"\x6e\x6e\x6e\xff"
        for ox, oy, lw, lh, patch in placed:
            for py_i in range(lh):
                src_row = py_i * lw * 4
                dst_row = ((oy + py_i) * atlas_w + ox) * 4
                atlas_rgba[dst_row : dst_row + lw * 4] = patch[src_row : src_row + lw * 4]
                atlas_rgba[dst_row - 4 : dst_row] = patch[src_row : src_row + 4]
                atlas_rgba[dst_row + lw * 4 : dst_row + lw * 4 + 4] = patch[src_row + (lw - 1) * 4 : src_row + lw * 4]
            top_src = (oy * atlas_w + (ox - 1)) * 4
            top_dst = ((oy - 1) * atlas_w + (ox - 1)) * 4
            row_bytes = (lw + 2) * 4
            atlas_rgba[top_dst : top_dst + row_bytes] = atlas_rgba[top_src : top_src + row_bytes]
            bot_src = ((oy + lh - 1) * atlas_w + (ox - 1)) * 4
            bot_dst = ((oy + lh) * atlas_w + (ox - 1)) * 4
            atlas_rgba[bot_dst : bot_dst + row_bytes] = atlas_rgba[bot_src : bot_src + row_bytes]
        inv_aw = 1.0 / atlas_w
        inv_ah = 1.0 / atlas_h
        for refs, dst_flat in ((lm_vert_refs, world_luvs_flat), (sky3d_lm_vert_refs, sky3d_luvs_flat)):
            for pid, lu, lv in refs:
                off = pid_offsets.get(pid)
                if off is not None:
                    dst_flat.append(round((off[0] + lu) * inv_aw, 5))
                    dst_flat.append(round((off[1] + lv) * inv_ah, 5))
                else:
                    dst_flat.append(round(1.5 * inv_aw, 5))
                    dst_flat.append(round(1.5 * inv_ah, 5))
        lm_png = encode_rgba_png(atlas_w, atlas_h, atlas_rgba)
        lightmap_info = {
            "width": atlas_w,
            "height": atlas_h,
            "scale": _LM_SCALE,
            "encoding": "log2_6_14",
            "hdr": use_hdr_lm,
            "overflow_count": overflow_count,
            "data_uri": "data:image/png;base64," + base64.b64encode(lm_png).decode("ascii"),
        }
    else:
        world_luvs_flat = []
        sky3d_luvs_flat = []

    return {
        "map_name": path.stem,
        "source_path": str(path),
        "skyname": skyname,
        "world_verts_flat": world_verts_flat,
        "world_uvs_flat": world_uvs_flat,
        "world_luvs_flat": world_luvs_flat,
        "world_alphas_flat": world_alphas_flat,
        "world_mat_table": world_mat_table,
        "world_tri_mats": world_tri_mats,
        "world_tri_comps": world_tri_comps,
        "pvs_components": pvs_components,
        "glass_hints": glass_hints,
        "sky3d": sky3d_info,
        "sky3d_verts_flat": sky3d_verts_flat,
        "sky3d_uvs_flat": sky3d_uvs_flat,
        "sky3d_luvs_flat": sky3d_luvs_flat,
        "sky3d_alphas_flat": sky3d_alphas_flat,
        "sky3d_tri_mats": sky3d_tri_mats,
        "sky3d_static_props": sky3d_props,
        "overlays": overlays_out,
        "water_volumes": water_volumes,
        "has_cubemaps": has_cubemaps,
        "lightmap": lightmap_info,
        "face_count": face_count_kept,
        "disp_count": disp_count_kept,
        "triangle_count": len(world_verts_flat) // 27,
        "bounds_min": tuple(geom_mins) if geom_mins[0] < 1e8 else (-1024.0, -1024.0, 0.0),
        "bounds_max": tuple(geom_maxs) if geom_maxs[0] > -1e8 else (1024.0, 1024.0, 512.0),
        "raw_entities": raw_entities,
        "static_props": kept_props,
        "model_bounds": model_bounds,
    }
