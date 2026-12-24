"""Compiled Source Engine `.bsp` geometry, displacement, static prop & entity extractor for `#12`.

Reads Valve VBSP v19–v21 files (both uncompressed and LZMA-compressed lumps) using Python
stdlib only, producing a compact WebGL-ready world + displacement triangle mesh, static prop
placements (`sprp`), entities, Entity I/O wires, and ordered Payload `path_track` chains so
any stock Valve map (e.g. `pl_upward`, `pl_badwater`, `ctf_2fort`) can be previewed directly.
"""

from __future__ import annotations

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

LUMP_PLANES = 1
LUMP_TEXDATA = 2
LUMP_VERTEXES = 3
LUMP_TEXINFO = 6
LUMP_FACES = 7
LUMP_EDGES = 12
LUMP_SURFEDGES = 13
LUMP_MODELS = 14
LUMP_DISPINFO = 26
LUMP_DISP_VERTS = 33
LUMP_PAKFILE = 40
LUMP_TEXDATA_STRING_TABLE = 44

# Solid brush entity classes rendered alongside worldspawn (`models[1..N]`)
_VISIBLE_BRUSH_ENTITY_CLASSES = frozenset(
    {
        "func_brush",
        "func_door",
        "func_illusionary",
        "func_lod",
        "func_wall",
        "func_wall_toggle",
        "func_breakable",
    }
)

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
        if low == "sky_camera":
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
        if 0 <= prop_type < len(model_dict) and model_dict[prop_type]:
            placements.append(
                {
                    "model": model_dict[prop_type],
                    "origin": (ox, oy, oz),
                    "angles": (ap, ay, ar),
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
        texinfo_raw = _read_lump(LUMP_TEXINFO)
        faces_raw = _read_lump(LUMP_FACES)
        edges_raw = _read_lump(LUMP_EDGES)
        surfedges_raw = _read_lump(LUMP_SURFEDGES)
        models_raw = _read_lump(LUMP_MODELS)
        dispinfo_raw = _read_lump(LUMP_DISPINFO)
        dispverts_raw = _read_lump(LUMP_DISP_VERTS)
        str_data = _read_lump(LUMP_TEXDATA_STRING_DATA)
        str_table_raw = _read_lump(LUMP_TEXDATA_STRING_TABLE)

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

    skyname, raw_entities = _parse_bsp_entities(ent_text)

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

    def _is_in_3d_skybox(pt: Vec3) -> bool:
        if not anchor_pts:
            return False
        # Anything inside expanded playable bounds around spawns/CPs/track is kept
        if (
            play_min[0] - 800.0 <= pt[0] <= play_max[0] + 800.0
            and play_min[1] - 800.0 <= pt[1] <= play_max[1] + 800.0
            and play_min[2] - 400.0 <= pt[2] <= play_max[2] + 600.0
        ):
            return False
        # Anything far outside the playable envelope belongs to the 1/16th-scale 3D skybox
        return True

    # Unpack lookup tables
    num_verts = len(verts_raw) // 12
    verts: list[Vec3] = [struct.unpack_from("<3f", verts_raw, i * 12) for i in range(num_verts)]
    num_edges = len(edges_raw) // 4
    edges = [struct.unpack_from("<2H", edges_raw, i * 4) for i in range(num_edges)]
    num_surfedges = len(surfedges_raw) // 4
    surfedges = struct.unpack_from(f"<{num_surfedges}i", surfedges_raw, 0) if num_surfedges else ()
    num_planes = len(planes_raw) // 20
    planes = [_PLANE_STRUCT.unpack_from(planes_raw, i * 20) for i in range(num_planes)]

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
    for i in range(num_texinfo):
        base = i * 72
        s0, s1, s2, s3, t0, t1, t2, t3 = struct.unpack_from("<8f", texinfo_raw, base)
        flags, td_idx = struct.unpack_from("<ii", texinfo_raw, base + 64)
        mat_name, tw, th = _texdata_info(td_idx)
        texinfo_flags.append(flags)
        texinfo_mats.append(mat_name)
        texinfo_uv_proj.append(((s0, s1, s2, s3), (t0, t1, t2, t3), float(tw), float(th)))

    num_disp = len(dispinfo_raw) // _DISPINFO_STRIDE
    num_dispverts = len(dispverts_raw) // 20

    # Parse dmodels (model 0 is worldspawn; models 1..N are brush entities referenced as "*1", "*2", ...)
    num_models = len(models_raw) // 48
    models = [_MODEL_STRUCT.unpack_from(models_raw, i * 48) for i in range(num_models)]
    world_first_face = models[0][10] if models else 0
    world_num_faces = models[0][11] if models else (len(faces_raw) // 56)

    # Compact flat interleaved triangle buffer for WebGL: [x,y,z, nx,ny,nz, r,g,b] (9 floats/vert)
    # Plus parallel material indices + UVs so Textured mode works on compiled Valve .bsp maps too.
    world_verts_flat: list[float] = []
    world_uvs_flat: list[float] = []
    world_mat_table: list[str] = []
    world_mat_to_idx: dict[str, int] = {}
    world_tri_mats: list[int] = []
    face_count_kept = 0
    disp_count_kept = 0
    geom_mins = [1e9, 1e9, 1e9]
    geom_maxs = [-1e9, -1e9, -1e9]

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
    ) -> None:
        r, g, bl = round(rgb[0] / 255.0, 3), round(rgb[1] / 255.0, 3), round(rgb[2] / 255.0, 3)
        nx, ny, nz = round(n[0], 3), round(n[1], 3), round(n[2], 3)
        world_verts_flat.extend(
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
        world_uvs_flat.extend((ua, va, ub, vb, uc, vc))
        world_tri_mats.append(mat_idx)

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
            if num_edges < 3 or first_edge < 0 or first_edge + num_edges > num_surfedges:
                continue
            if 0 <= texinfo_idx < num_texinfo:
                if texinfo_flags[texinfo_idx] & _SKIP_SURF_FLAGS:
                    continue
                mat = texinfo_mats[texinfo_idx]
                if mat.lower().startswith("tools/"):
                    continue
                uv_proj = texinfo_uv_proj[texinfo_idx]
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

            if _is_in_3d_skybox(ring[0]):
                continue

            mat_idx = _mat_index(mat)
            rgb = _material_color_rgb(mat)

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
                            for c_i in range(0, grid_n, step):
                                u_t = c_i / (grid_n - 1)
                                bx = left[0] + (right[0] - left[0]) * u_t
                                by = left[1] + (right[1] - left[1]) * u_t
                                bz = left[2] + (right[2] - left[2]) * u_t
                                dvx, dvy, dvz, ddist, _alpha = _DISPVERT_STRUCT.unpack_from(
                                    dispverts_raw, (dv_start + r_i * grid_n + c_i) * 20
                                )
                                pt = (bx + dvx * ddist, by + dvy * ddist, bz + dvz * ddist)
                                _expand_bounds(pt)
                                row_pts.append(pt)
                            pts_grid.append(row_pts)

                        gn = len(pts_grid)
                        for r_i in range(gn - 1):
                            for c_i in range(gn - 1):
                                p00 = pts_grid[r_i][c_i]
                                p10 = pts_grid[r_i + 1][c_i]
                                p11 = pts_grid[r_i + 1][c_i + 1]
                                p01 = pts_grid[r_i][c_i + 1]
                                n1 = _normalize(_cross(_sub(p11, p00), _sub(p10, p00)))
                                n2 = _normalize(_cross(_sub(p01, p00), _sub(p11, p00)))
                                _emit_tri(p00, p11, p10, n1, rgb, mat_idx, uv_proj)
                                _emit_tri(p00, p01, p11, n2, rgb, mat_idx, uv_proj)
                        disp_count_kept += 1
                        continue

            # Standard planar BSP face
            if planenum < num_planes:
                px, py, pz, _, _ = planes[planenum]
                n = (-px, -py, -pz) if side_flag else (px, py, pz)
                if has_rot:
                    n = _normalize(_rotate_source_angles(n, angles))
            else:
                n = _normalize(_cross(_sub(ring[2], ring[0]), _sub(ring[1], ring[0])))

            for pt in ring:
                _expand_bounds(pt)
            # Source face winding is clockwise when viewed from front -> emit CCW fan `(0, i+1, i)`
            for i in range(1, len(ring) - 1):
                uv_pts = (local_ring[0], local_ring[i + 1], local_ring[i]) if has_xform else None
                _emit_tri(ring[0], ring[i + 1], ring[i], n, rgb, mat_idx, uv_proj, uv_pts=uv_pts)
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

    # Filter out 3D-skybox static props too
    kept_props = [p for p in sprp_placements if not _is_in_3d_skybox(p["origin"])]

    # Resolve brush-entity origins from dmodels (`model: "*12"`)
    model_bounds: dict[str, tuple[Vec3, Vec3]] = {}
    for mi in range(1, len(models)):
        m = models[mi]
        model_bounds[f"*{mi}"] = ((m[0], m[1], m[2]), (m[3], m[4], m[5]))

    return {
        "map_name": path.stem,
        "source_path": str(path),
        "skyname": skyname,
        "world_verts_flat": world_verts_flat,
        "world_uvs_flat": world_uvs_flat,
        "world_mat_table": world_mat_table,
        "world_tri_mats": world_tri_mats,
        "face_count": face_count_kept,
        "disp_count": disp_count_kept,
        "triangle_count": len(world_verts_flat) // 27,
        "bounds_min": tuple(geom_mins) if geom_mins[0] < 1e8 else (-1024.0, -1024.0, 0.0),
        "bounds_max": tuple(geom_maxs) if geom_maxs[0] > -1e8 else (1024.0, 1024.0, 512.0),
        "raw_entities": raw_entities,
        "static_props": kept_props,
        "model_bounds": model_bounds,
    }
