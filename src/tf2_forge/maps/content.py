"""Custom TF2 content pipeline: materials, skyboxes, procedural & imported 3D `.mdl` props.

All authoring methods on `MapBuilder` are pure declarations with zero compile side effects.
Actual compilation (`vtex.exe`, `studiomdl.exe`) runs inside an isolated build-local synthetic
game directory (`<staging_dir>/game/gameinfo.txt`), leaving the user's real `tf/` untouched.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import struct
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

from tf2_forge.config import TF2Install
from tf2_forge.maps.validate import Diagnostic

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]
CollisionMode = Literal["none", "box", "hull"]

_SKY_FACES = ("rt", "lf", "bk", "ft", "up", "dn")


@dataclass(frozen=True, slots=True)
class MeshVertex:
    """Single triangle corner for SMD export."""

    pos: Vec3
    normal: Vec3
    uv: Vec2


@dataclass(slots=True)
class MeshData:
    """In-memory triangulated mesh in Source Z-up coordinates before scaling/pre-rotation.

    `triangles` is a list of `(material_slot_name, (v0, v1, v2))`.
    `material_sources` optionally maps each slot name to an image path, raw `(w, h, rgba_bytes)`,
    or solid RGB/RGBA color tuple `(r, g, b[, a])` in `0..255`.
    """

    triangles: list[tuple[str, tuple[MeshVertex, MeshVertex, MeshVertex]]]
    material_sources: dict[str, Path | tuple[int, int, bytes] | tuple[int, ...]] = field(default_factory=dict)

    def bounds(self) -> tuple[Vec3, Vec3]:
        if not self.triangles:
            raise ValueError("MeshData has no triangles.")
        xs: list[float] = []
        ys: list[float] = []
        zs: list[float] = []
        for _, tri in self.triangles:
            for v in tri:
                xs.append(v.pos[0])
                ys.append(v.pos[1])
                zs.append(v.pos[2])
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


@dataclass(frozen=True, slots=True)
class CustomMaterialSpec:
    """Declaration of a custom VTF + VMT material to compile into the map's staging game dir."""

    name: str
    namespace: str = "custom"
    image: Path | None = None
    rgba: tuple[int, int, bytes] | None = None
    color: tuple[int, ...] | None = None
    shader: str = "LightmappedGeneric"
    surfaceprop: str = "concrete"
    params: dict[str, str] = field(default_factory=dict)
    clamp: bool = False
    mipmaps: bool = True
    normal: bool = False

    @property
    def material_path(self) -> str:
        ns = _sanitize_rel_segment(self.namespace)
        nm = _sanitize_rel_segment(self.name)
        return f"{ns}/{nm}" if ns else nm


@dataclass(frozen=True, slots=True)
class CustomSkyboxSpec:
    """Declaration of a 6-face custom Source skybox (`materials/skybox/<name><face>.vmt/.vtf`)."""

    name: str
    faces: dict[str, Path | tuple[int, int, bytes] | tuple[int, ...]]

    @property
    def skyname(self) -> str:
        return _sanitize_rel_segment(self.name)


@dataclass(frozen=True, slots=True)
class CustomModelSpec:
    """Declaration of a custom `.mdl` prop built from `.obj`, `.glb`/`.gltf`, or `MeshData`."""

    name: str
    source: Path | MeshData
    height: float
    namespace: str = "custom"
    collision: CollisionMode | Path = "hull"
    static: bool = True
    surfaceprop: str = "default"
    materials: dict[str, Path | tuple[int, int, bytes] | tuple[int, ...]] = field(default_factory=dict)
    yaw_offset_deg: float = 0.0
    center_origin: bool = False

    @property
    def model_path(self) -> str:
        ns = _sanitize_rel_segment(self.namespace)
        nm = _sanitize_rel_segment(self.name)
        return f"models/{ns}/{nm}.mdl" if ns else f"models/{nm}.mdl"


CustomAssetSpec = CustomMaterialSpec | CustomSkyboxSpec | CustomModelSpec


@dataclass(slots=True)
class ContentBuildResult:
    """Result of compiling declared custom assets into a build-local synthetic game directory."""

    ok: bool
    game_dir: Path
    produced_files: list[Path] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)
    elapsed_seconds: float = 0.0


def _sanitize_rel_segment(raw: str) -> str:
    clean = raw.strip().replace("\\", "/").strip("/")
    parts = [p for p in clean.split("/") if p and p not in (".", "..")]
    return "/".join(parts).lower()


def _sanitize_mat_slot(raw: str) -> str:
    out = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in raw.strip().lower())
    return out or "default"


def _nearest_pow2(n: int, *, max_dim: int = 2048) -> int:
    n = max(4, min(int(n), max_dim))
    p = 1
    while p < n and p < max_dim:
        p <<= 1
    if p > max_dim:
        return max_dim
    prev = p >> 1
    if prev >= 4 and abs(n - prev) < abs(p - n):
        return prev
    return p


def _norm3(v: Vec3) -> Vec3:
    ln = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if ln < 1e-9:
        return (0.0, 0.0, 1.0)
    return (v[0] / ln, v[1] / ln, v[2] / ln)


def _cross3(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _sub3(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _face_normal(a: Vec3, b: Vec3, c: Vec3) -> Vec3:
    return _norm3(_cross3(_sub3(b, a), _sub3(c, a)))


# ---------------------------------------------------------------------------
# Pure-Python TGA writer & image loader
# ---------------------------------------------------------------------------


def write_tga(path: Path, width: int, height: int, pixels: bytes, *, has_alpha: bool = False) -> Path:
    """Write an uncompressed 24-bit BGR or 32-bit BGRA bottom-up TGA for `vtex.exe`.

    `pixels` is top-to-bottom row-major RGBA bytes (`width * height * 4`).
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid TGA dimensions: {width}x{height}")
    if len(pixels) != width * height * 4:
        raise ValueError(f"Expected {width * height * 4} RGBA bytes, got {len(pixels)}")

    bpp = 32 if has_alpha else 24
    # TGA header: id_len=0, cmap_type=0, image_type=2 (uncompressed truecolor), ..., bottom-left origin
    header = struct.pack(
        "<BBBHHBHHHHBB",
        0,
        0,
        2,
        0,
        0,
        0,
        0,
        0,
        width,
        height,
        bpp,
        8 if has_alpha else 0,
    )
    row_stride = width * 4
    out = bytearray(header)
    for y in range(height - 1, -1, -1):
        row = pixels[y * row_stride : (y + 1) * row_stride]
        if has_alpha:
            for x in range(0, row_stride, 4):
                out.extend((row[x + 2], row[x + 1], row[x], row[x + 3]))
        else:
            for x in range(0, row_stride, 4):
                out.extend((row[x + 2], row[x + 1], row[x]))

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return path


def _load_image_rgba(
    source: Path | tuple[int, int, bytes] | tuple[int, ...],
) -> tuple[int, int, bytes, bool]:
    """Resolve an image path, `(w, h, rgba_bytes)`, or RGB/RGBA color tuple into power-of-2 RGBA."""
    if isinstance(source, tuple) and len(source) == 3 and isinstance(source[2], (bytes, bytearray)):
        w, h, raw = int(source[0]), int(source[1]), bytes(source[2])
        if len(raw) == w * h * 3:
            buf = bytearray(w * h * 4)
            for i in range(w * h):
                buf[i * 4 : i * 4 + 3] = raw[i * 3 : i * 3 + 3]
                buf[i * 4 + 3] = 255
            raw = bytes(buf)
            has_alpha = False
        elif len(raw) == w * h * 4:
            has_alpha = any(raw[i] < 255 for i in range(3, len(raw), 4))
        else:
            raise ValueError(f"Unexpected raw pixel buffer length {len(raw)} for {w}x{h}.")
        pw, ph = _nearest_pow2(w), _nearest_pow2(h)
        if (pw, ph) != (w, h):
            from PIL import Image

            im = Image.frombytes("RGBA", (w, h), raw).resize((pw, ph), Image.Resampling.LANCZOS)
            return pw, ph, im.tobytes(), has_alpha
        return w, h, raw, has_alpha

    if isinstance(source, tuple) and len(source) in (3, 4) and all(isinstance(v, (int, float)) for v in source):
        r = max(0, min(255, int(round(source[0]))))
        g = max(0, min(255, int(round(source[1]))))
        b = max(0, min(255, int(round(source[2]))))
        a = max(0, min(255, int(round(source[3])))) if len(source) == 4 else 255
        return 16, 16, bytes([r, g, b, a]) * (16 * 16), a < 255

    if isinstance(source, (Path, str)):
        p = Path(source)
        if not p.is_file():
            raise FileNotFoundError(f"Custom texture image not found: {p}")
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError(
                "Pillow is required to convert PNG/JPG custom images for vtex. "
                "Install studio extras (`pip install -e .[studio]`) or pass raw RGBA bytes."
            ) from exc
        with Image.open(p) as img:
            has_alpha = "A" in img.getbands()
            rgba_img = img.convert("RGBA")
            w, h = rgba_img.size
            pw, ph = _nearest_pow2(w), _nearest_pow2(h)
            if (pw, ph) != (w, h):
                rgba_img = rgba_img.resize((pw, ph), Image.Resampling.LANCZOS)
            raw = rgba_img.tobytes()
            if has_alpha:
                has_alpha = any(raw[i] < 255 for i in range(3, len(raw), 4))
            return pw, ph, raw, has_alpha

    raise TypeError(f"Unsupported texture source: {type(source).__name__}")


def _decode_embedded_image_bytes(data: bytes) -> tuple[int, int, bytes, bool]:
    import io

    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required to decode embedded glTF textures. Install `pip install -e .[studio]`."
        ) from exc
    with Image.open(io.BytesIO(data)) as img:
        has_alpha = "A" in img.getbands()
        rgba_img = img.convert("RGBA")
        w, h = rgba_img.size
        pw, ph = _nearest_pow2(w), _nearest_pow2(h)
        if (pw, ph) != (w, h):
            rgba_img = rgba_img.resize((pw, ph), Image.Resampling.LANCZOS)
        raw = rgba_img.tobytes()
        if has_alpha:
            has_alpha = any(raw[i] < 255 for i in range(3, len(raw), 4))
        return pw, ph, raw, has_alpha


# ---------------------------------------------------------------------------
# 3D Mesh Importers: Wavefront OBJ + glTF 2.0 (.glb / .gltf)
# ---------------------------------------------------------------------------


def _parse_mtl_file(mtl_path: Path) -> dict[str, Path | tuple[int, int, int]]:
    out: dict[str, Path | tuple[int, int, int]] = {}
    if not mtl_path.is_file():
        return out
    current: str | None = None
    for line in mtl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split(None, 1)
        if len(parts) < 2:
            continue
        key, val = parts[0].lower(), parts[1].strip()
        if key == "newmtl":
            current = _sanitize_mat_slot(val)
        elif current is not None and key == "map_kd":
            # Strip optional OBJ texture flags (e.g. -s 1 1 1 tex.png)
            tex_tok = val.split()[-1]
            cand = (mtl_path.parent / tex_tok).resolve()
            if cand.is_file():
                out[current] = cand
        elif current is not None and key == "kd" and current not in out:
            nums = val.split()
            if len(nums) >= 3:
                try:
                    rgb = tuple(max(0, min(255, int(round(float(c) * 255.0)))) for c in nums[:3])
                    out[current] = (rgb[0], rgb[1], rgb[2])
                except ValueError:
                    pass
    return out


def load_obj(path: Path) -> MeshData:
    """Load a Wavefront `.obj` mesh (with optional `.mtl` diffuse maps/colors)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"OBJ mesh not found: {p}")

    positions: list[Vec3] = []
    normals: list[Vec3] = []
    uvs: list[Vec2] = []
    triangles: list[tuple[str, tuple[MeshVertex, MeshVertex, MeshVertex]]] = []
    mat_sources: dict[str, Path | tuple[int, int, bytes] | tuple[int, ...]] = {}
    current_mat = "default"

    def _resolve_idx(idx_str: str, count: int) -> int | None:
        if not idx_str:
            return None
        val = int(idx_str)
        return (count + val) if val < 0 else (val - 1)

    for raw_line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cmd = parts[0]
        if cmd == "v" and len(parts) >= 4:
            positions.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif cmd == "vn" and len(parts) >= 4:
            normals.append(_norm3((float(parts[1]), float(parts[2]), float(parts[3]))))
        elif cmd == "vt" and len(parts) >= 3:
            uvs.append((float(parts[1]), float(parts[2])))
        elif cmd == "mtllib" and len(parts) >= 2:
            mtl_name = line.split(None, 1)[1].strip()
            for slot, src in _parse_mtl_file(p.parent / mtl_name).items():
                mat_sources[slot] = src
        elif cmd == "usemtl" and len(parts) >= 2:
            current_mat = _sanitize_mat_slot(line.split(None, 1)[1])
        elif cmd == "f" and len(parts) >= 4:
            corners: list[tuple[Vec3, Vec3 | None, Vec2]] = []
            for tok in parts[1:]:
                bits = tok.split("/")
                vi = _resolve_idx(bits[0], len(positions))
                if vi is None or not (0 <= vi < len(positions)):
                    raise ValueError(f"OBJ face vertex index out of range in {p}: {tok!r}")
                ti = _resolve_idx(bits[1], len(uvs)) if len(bits) > 1 else None
                ni = _resolve_idx(bits[2], len(normals)) if len(bits) > 2 else None
                uv = uvs[ti] if (ti is not None and 0 <= ti < len(uvs)) else (0.0, 0.0)
                nrm = normals[ni] if (ni is not None and 0 <= ni < len(normals)) else None
                corners.append((positions[vi], nrm, uv))
            # Fan-triangulate polygons
            for i in range(1, len(corners) - 1):
                c0, c1, c2 = corners[0], corners[i], corners[i + 1]
                fn = _face_normal(c0[0], c1[0], c2[0])
                tri = (
                    MeshVertex(c0[0], c0[1] or fn, c0[2]),
                    MeshVertex(c1[0], c1[1] or fn, c1[2]),
                    MeshVertex(c2[0], c2[1] or fn, c2[2]),
                )
                triangles.append((current_mat, tri))

    if not triangles:
        raise ValueError(f"OBJ file contains no faces: {p}")
    return MeshData(triangles=triangles, material_sources=mat_sources)


# --- glTF 2.0 (.glb / .gltf) importer ---

_GLTF_COMPONENT_FMT: dict[int, tuple[str, int]] = {
    5120: ("b", 1),
    5121: ("B", 1),
    5122: ("h", 2),
    5123: ("H", 2),
    5125: ("I", 4),
    5126: ("f", 4),
}
_GLTF_TYPE_COUNTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT4": 16,
}


def _mat4_identity() -> list[float]:
    return [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]


def _mat4_mul(a: Sequence[float], b: Sequence[float]) -> list[float]:
    """Column-major 4x4 matrix multiplication (glTF convention)."""
    out = [0.0] * 16
    for col in range(4):
        for row in range(4):
            out[col * 4 + row] = (
                a[0 * 4 + row] * b[col * 4 + 0]
                + a[1 * 4 + row] * b[col * 4 + 1]
                + a[2 * 4 + row] * b[col * 4 + 2]
                + a[3 * 4 + row] * b[col * 4 + 3]
            )
    return out


def _mat4_from_trs(
    t: Sequence[float],
    r: Sequence[float],
    s: Sequence[float],
) -> list[float]:
    qx, qy, qz, qw = float(r[0]), float(r[1]), float(r[2]), float(r[3])
    sx, sy, sz = float(s[0]), float(s[1]), float(s[2])
    tx, ty, tz = float(t[0]), float(t[1]), float(t[2])

    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz

    r00 = (1.0 - 2.0 * (yy + zz)) * sx
    r10 = (2.0 * (xy + wz)) * sx
    r20 = (2.0 * (xz - wy)) * sx

    r01 = (2.0 * (xy - wz)) * sy
    r11 = (1.0 - 2.0 * (xx + zz)) * sy
    r21 = (2.0 * (yz + wx)) * sy

    r02 = (2.0 * (xz + wy)) * sz
    r12 = (2.0 * (yz - wx)) * sz
    r22 = (1.0 - 2.0 * (xx + yy)) * sz

    return [
        r00, r10, r20, 0.0,
        r01, r11, r21, 0.0,
        r02, r12, r22, 0.0,
        tx, ty, tz, 1.0,
    ]


def _mat4_apply_point(m: Sequence[float], p: Vec3) -> Vec3:
    x, y, z = p
    return (
        m[0] * x + m[4] * y + m[8] * z + m[12],
        m[1] * x + m[5] * y + m[9] * z + m[13],
        m[2] * x + m[6] * y + m[10] * z + m[14],
    )


def _mat4_det3(m: Sequence[float]) -> float:
    """Determinant of the upper-left 3x3 linear submatrix of column-major 4x4 matrix `m`."""
    a00, a10, a20 = m[0], m[1], m[2]
    a01, a11, a21 = m[4], m[5], m[6]
    a02, a12, a22 = m[8], m[9], m[10]
    return (
        a00 * (a11 * a22 - a12 * a21)
        + a01 * (a12 * a20 - a10 * a22)
        + a02 * (a10 * a21 - a11 * a20)
    )


def _mat4_apply_normal(m: Sequence[float], n: Vec3) -> Vec3:
    """Transform normal `n` by the inverse transpose of the upper-left 3x3 of column-major `m`."""
    x, y, z = n
    a00, a10, a20 = m[0], m[1], m[2]
    a01, a11, a21 = m[4], m[5], m[6]
    a02, a12, a22 = m[8], m[9], m[10]

    # Cofactors of the upper-left 3x3 (cof(M) / det(M) == (M^-1)^T)
    c00 = a11 * a22 - a12 * a21
    c01 = a12 * a20 - a10 * a22
    c02 = a10 * a21 - a11 * a20
    c10 = a02 * a21 - a01 * a22
    c11 = a00 * a22 - a02 * a20
    c12 = a01 * a20 - a00 * a21
    c20 = a01 * a12 - a02 * a11
    c21 = a02 * a10 - a00 * a12
    c22 = a00 * a11 - a01 * a10

    det = a00 * c00 + a01 * c01 + a02 * c02
    if abs(det) > 1e-12:
        inv_det = 1.0 / det
        return _norm3(
            (
                (c00 * x + c01 * y + c02 * z) * inv_det,
                (c10 * x + c11 * y + c12 * z) * inv_det,
                (c20 * x + c21 * y + c22 * z) * inv_det,
            )
        )
    return _norm3(
        (
            a00 * x + a01 * y + a02 * z,
            a10 * x + a11 * y + a12 * z,
            a20 * x + a21 * y + a22 * z,
        )
    )


def _gltf_y_up_to_z_up(v: Vec3) -> Vec3:
    """Convert glTF right-handed Y-up coordinates into Source right-handed Z-up."""
    return (v[0], -v[2], v[1])


def load_gltf(path: Path) -> MeshData:
    """Load a static glTF 2.0 (`.glb` or `.gltf`) mesh into Source Z-up coordinates.

    Explicitly rejects Draco compression, sparse accessors, and skinned meshes with a clear error.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"glTF mesh not found: {p}")

    bin_chunk: bytes | None = None
    if p.suffix.lower() == ".glb":
        raw = p.read_bytes()
        if len(raw) < 20 or raw[:4] != b"glTF":
            raise ValueError(f"Invalid GLB header in {p}")
        version, total_len = struct.unpack_from("<II", raw, 4)
        if version != 2:
            raise ValueError(f"Unsupported glTF version {version} in {p}; expected 2.")
        pos = 12
        gltf: dict[str, Any] | None = None
        while pos + 8 <= min(len(raw), total_len):
            chunk_len, chunk_type = struct.unpack_from("<II", raw, pos)
            pos += 8
            chunk_data = raw[pos : pos + chunk_len]
            pos += chunk_len
            if chunk_type == 0x4E4F534A:  # JSON
                gltf = json.loads(chunk_data.decode("utf-8"))
            elif chunk_type == 0x004E4942:  # BIN
                bin_chunk = chunk_data
        if gltf is None:
            raise ValueError(f"GLB missing JSON chunk: {p}")
    else:
        gltf = json.loads(p.read_text(encoding="utf-8"))

    # Guard unsupported extensions/features cleanly
    exts_req = set(gltf.get("extensionsRequired") or ()) | set(gltf.get("extensionsUsed") or ())
    if "KHR_draco_mesh_compression" in exts_req:
        raise ValueError(f"Unsupported glTF extension KHR_draco_mesh_compression in {p}; export uncompressed glTF/GLB.")
    if gltf.get("skins"):
        raise ValueError(f"Skinned glTF meshes are not supported ({p}); export a static mesh without skinning.")

    # Resolve buffers
    buffers: list[bytes] = []
    for idx, buf in enumerate(gltf.get("buffers") or ()):
        uri = buf.get("uri")
        if uri is None:
            if idx == 0 and bin_chunk is not None:
                buffers.append(bin_chunk)
            else:
                raise ValueError(f"glTF buffer {idx} missing URI and BIN chunk in {p}")
        elif uri.startswith("data:"):
            _, b64 = uri.split(",", 1)
            buffers.append(base64.b64decode(b64))
        else:
            bp = (p.parent / uri).resolve()
            if not bp.is_file():
                raise FileNotFoundError(f"Referenced glTF buffer not found: {bp}")
            buffers.append(bp.read_bytes())

    buffer_views = gltf.get("bufferViews") or []
    accessors = gltf.get("accessors") or []

    def read_accessor(acc_idx: int) -> list[tuple[float, ...]]:
        acc = accessors[acc_idx]
        if "sparse" in acc:
            raise ValueError(f"Sparse glTF accessors are not supported ({p}, accessor {acc_idx}).")
        bv_idx = acc.get("bufferView")
        if bv_idx is None:
            raise ValueError(f"glTF accessor {acc_idx} has no bufferView ({p}).")
        bv = buffer_views[bv_idx]
        buf = buffers[bv["buffer"]]
        comp_type = int(acc["componentType"])
        if comp_type not in _GLTF_COMPONENT_FMT:
            raise ValueError(f"Unsupported glTF componentType {comp_type}")
        fmt_ch, comp_size = _GLTF_COMPONENT_FMT[comp_type]
        n_comp = _GLTF_TYPE_COUNTS[acc["type"]]
        elem_size = comp_size * n_comp
        stride = int(bv.get("byteStride") or elem_size)
        base_off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        count = int(acc["count"])
        unpacker = struct.Struct(f"<{n_comp}{fmt_ch}")
        norm = bool(acc.get("normalized", False))
        scale = 1.0
        if norm:
            scale = {5120: 1.0 / 127.0, 5121: 1.0 / 255.0, 5122: 1.0 / 32767.0, 5123: 1.0 / 65535.0}.get(comp_type, 1.0)
        rows: list[tuple[float, ...]] = []
        for i in range(count):
            vals = unpacker.unpack_from(buf, base_off + i * stride)
            if norm:
                rows.append(tuple(max(-1.0, v * scale) for v in vals))
            else:
                rows.append(tuple(float(v) for v in vals))
        return rows

    # Resolve materials (baseColorTexture or baseColorFactor)
    textures = gltf.get("textures") or []
    images = gltf.get("images") or []
    materials_meta = gltf.get("materials") or []
    mat_sources: dict[str, Path | tuple[int, int, bytes] | tuple[int, ...]] = {}
    mat_slot_names: dict[int, str] = {}

    for mi, mdef in enumerate(materials_meta):
        slot = _sanitize_mat_slot(mdef.get("name") or f"mat_{mi}")
        if slot in mat_slot_names.values():
            slot = f"{slot}_{mi}"
        mat_slot_names[mi] = slot
        pbr = mdef.get("pbrMetallicRoughness") or {}
        bct = pbr.get("baseColorTexture")
        if bct is not None and "index" in bct:
            tex = textures[int(bct["index"])]
            img_idx = tex.get("source")
            if img_idx is not None:
                img_def = images[int(img_idx)]
                if "bufferView" in img_def:
                    bv = buffer_views[int(img_def["bufferView"])]
                    off = int(bv.get("byteOffset", 0))
                    ln = int(bv["byteLength"])
                    img_bytes = buffers[int(bv["buffer"])][off : off + ln]
                    w, h, rgba, _ = _decode_embedded_image_bytes(img_bytes)
                    mat_sources[slot] = (w, h, rgba)
                elif "uri" in img_def:
                    uri = str(img_def["uri"])
                    if uri.startswith("data:"):
                        _, b64 = uri.split(",", 1)
                        w, h, rgba, _ = _decode_embedded_image_bytes(base64.b64decode(b64))
                        mat_sources[slot] = (w, h, rgba)
                    else:
                        cand = (p.parent / uri).resolve()
                        if cand.is_file():
                            mat_sources[slot] = cand
        if slot not in mat_sources:
            bcf = pbr.get("baseColorFactor")
            if isinstance(bcf, list) and len(bcf) >= 3:
                rgba_col = tuple(max(0, min(255, int(round(float(c) * 255.0)))) for c in bcf[:4])
                mat_sources[slot] = rgba_col

    # Traverse scene node hierarchy
    nodes = gltf.get("nodes") or []
    meshes = gltf.get("meshes") or []
    scenes = gltf.get("scenes") or []
    if scenes:
        scene_idx = int(gltf.get("scene", 0))
        root_nodes = list(scenes[scene_idx].get("nodes") or ())
    else:
        referenced = {c for nd in nodes for c in (nd.get("children") or ())}
        root_nodes = [i for i in range(len(nodes)) if i not in referenced]

    triangles: list[tuple[str, tuple[MeshVertex, MeshVertex, MeshVertex]]] = []

    def visit_node(node_idx: int, parent_m: list[float]) -> None:
        nd = nodes[node_idx]
        if "matrix" in nd:
            local_m = [float(x) for x in nd["matrix"]]
        else:
            local_m = _mat4_from_trs(
                nd.get("translation", (0.0, 0.0, 0.0)),
                nd.get("rotation", (0.0, 0.0, 0.0, 1.0)),
                nd.get("scale", (1.0, 1.0, 1.0)),
            )
        world_m = _mat4_mul(parent_m, local_m)
        if "mesh" in nd:
            mesh_def = meshes[int(nd["mesh"])]
            for prim in mesh_def.get("primitives") or ():
                if "extensions" in prim and "KHR_draco_mesh_compression" in prim["extensions"]:
                    raise ValueError(f"Unsupported glTF Draco primitive in {p}.")
                attrs = prim.get("attributes") or {}
                if "JOINTS_0" in attrs or "WEIGHTS_0" in attrs:
                    raise ValueError(f"Skinned glTF primitive is not supported ({p}).")
                mode = int(prim.get("mode", 4))
                if mode != 4:  # TRIANGLES only
                    raise ValueError(f"Unsupported glTF primitive mode {mode} in {p}; expected TRIANGLES (4).")
                if "POSITION" not in attrs:
                    continue
                pos_raw = read_accessor(int(attrs["POSITION"]))
                nrm_raw = read_accessor(int(attrs["NORMAL"])) if "NORMAL" in attrs else None
                uv_raw = read_accessor(int(attrs["TEXCOORD_0"])) if "TEXCOORD_0" in attrs else None

                if "indices" in prim:
                    idx_rows = read_accessor(int(prim["indices"]))
                    indices = [int(r[0]) for r in idx_rows]
                else:
                    indices = list(range(len(pos_raw)))

                slot = mat_slot_names.get(int(prim["material"]), "default") if "material" in prim else "default"

                pos_z = [_gltf_y_up_to_z_up(_mat4_apply_point(world_m, (q[0], q[1], q[2]))) for q in pos_raw]
                nrm_z = (
                    [_gltf_y_up_to_z_up(_mat4_apply_normal(world_m, (q[0], q[1], q[2]))) for q in nrm_raw]
                    if nrm_raw is not None
                    else None
                )
                # Flip glTF V coordinate (top-left origin -> Source/SMD bottom-left V)
                uv_s = [(float(q[0]), 1.0 - float(q[1])) for q in uv_raw] if uv_raw is not None else None
                # glTF 2.0 §3.7.4: negative determinant of accumulated transform reverses triangle winding
                flip_winding = _mat4_det3(world_m) < 0.0

                for k in range(0, len(indices) - 2, 3):
                    i0, i1, i2 = indices[k], indices[k + 1], indices[k + 2]
                    if flip_winding:
                        i1, i2 = i2, i1
                    p0, p1, p2 = pos_z[i0], pos_z[i1], pos_z[i2]
                    fn = _face_normal(p0, p1, p2)
                    v0 = MeshVertex(p0, nrm_z[i0] if nrm_z else fn, uv_s[i0] if uv_s else (0.0, 0.0))
                    v1 = MeshVertex(p1, nrm_z[i1] if nrm_z else fn, uv_s[i1] if uv_s else (0.0, 0.0))
                    v2 = MeshVertex(p2, nrm_z[i2] if nrm_z else fn, uv_s[i2] if uv_s else (0.0, 0.0))
                    triangles.append((slot, (v0, v1, v2)))

        for child in nd.get("children") or ():
            visit_node(int(child), world_m)

    for root in root_nodes:
        visit_node(int(root), _mat4_identity())

    if not triangles:
        raise ValueError(f"glTF file contains no triangle primitives: {p}")
    return MeshData(triangles=triangles, material_sources=mat_sources)


def load_mesh(source: Path | MeshData) -> MeshData:
    """Load an `.obj`, `.glb`, `.gltf`, or pass through an existing `MeshData`."""
    if isinstance(source, MeshData):
        return source
    p = Path(source)
    ext = p.suffix.lower()
    if ext == ".obj":
        return load_obj(p)
    if ext in (".glb", ".gltf"):
        return load_gltf(p)
    raise ValueError(f"Unsupported mesh format {p.suffix!r}; expected .obj, .glb, or .gltf.")


# ---------------------------------------------------------------------------
# SMD & QC generation + synthetic game directory
# ---------------------------------------------------------------------------


def _rotate_z(v: Vec3, rad: float) -> Vec3:
    c, s = math.cos(rad), math.sin(rad)
    return (v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2])


def _compute_mesh_transform(
    mesh: MeshData,
    *,
    height: float,
    yaw_offset_deg: float = 0.0,
    center_origin: bool = False,
) -> tuple[float, Vec3, float]:
    """Compute `(scale, (cx, cy, cz), rot_rad)` from a visual mesh so collision meshes can share the exact transform."""
    if height <= 0.0:
        raise ValueError(f"Custom model height must be positive, got {height}")
    bmin, bmax = mesh.bounds()
    z_span = bmax[2] - bmin[2]
    if z_span < 1e-6:
        raise ValueError("Custom model has zero height (flat along Z); cannot scale to target height.")
    scale = float(height) / z_span
    cx = (bmin[0] + bmax[0]) * 0.5
    cy = (bmin[1] + bmax[1]) * 0.5
    cz = ((bmin[2] + bmax[2]) * 0.5) if center_origin else bmin[2]
    # Valve's studiomdl rotates SMD +X into +Y (+90° yaw), so pre-rotate by -90° + user offset.
    rot_rad = math.radians(yaw_offset_deg - 90.0)
    return scale, (cx, cy, cz), rot_rad


def _apply_mesh_transform(
    mesh: MeshData,
    scale: float,
    center: Vec3,
    rot_rad: float,
) -> tuple[list[tuple[str, tuple[MeshVertex, MeshVertex, MeshVertex]]], tuple[Vec3, Vec3]]:
    """Apply a precomputed `(scale, center, rot_rad)` transform to `mesh`."""
    cx, cy, cz = center
    transformed: list[tuple[str, tuple[MeshVertex, MeshVertex, MeshVertex]]] = []
    out_xs: list[float] = []
    out_ys: list[float] = []
    out_zs: list[float] = []

    for mat_slot, tri in mesh.triangles:
        verts: list[MeshVertex] = []
        for v in tri:
            shifted = ((v.pos[0] - cx) * scale, (v.pos[1] - cy) * scale, (v.pos[2] - cz) * scale)
            rp = _rotate_z(shifted, rot_rad)
            rn = _norm3(_rotate_z(v.normal, rot_rad))
            verts.append(MeshVertex(rp, rn, v.uv))
            out_xs.append(rp[0])
            out_ys.append(rp[1])
            out_zs.append(rp[2])
        transformed.append((_sanitize_mat_slot(mat_slot), (verts[0], verts[1], verts[2])))

    out_bounds = (
        (min(out_xs), min(out_ys), min(out_zs)),
        (max(out_xs), max(out_ys), max(out_zs)),
    )
    return transformed, out_bounds


def _transform_mesh_to_hu(
    mesh: MeshData,
    *,
    height: float,
    yaw_offset_deg: float = 0.0,
    center_origin: bool = False,
) -> tuple[list[tuple[str, tuple[MeshVertex, MeshVertex, MeshVertex]]], tuple[Vec3, Vec3]]:
    """Scale `mesh` uniformly to `height` HU, seat at Z=0 (or center), and pre-rotate -90° yaw for studiomdl."""
    scale, center, rot_rad = _compute_mesh_transform(
        mesh,
        height=height,
        yaw_offset_deg=yaw_offset_deg,
        center_origin=center_origin,
    )
    return _apply_mesh_transform(mesh, scale, center, rot_rad)


def write_smd(path: Path, triangles: Sequence[tuple[str, tuple[MeshVertex, MeshVertex, MeshVertex]]]) -> Path:
    """Write a Valve Reference/Physics `.smd` file."""
    lines = [
        "version 1",
        "nodes",
        '0 "root" -1',
        "end",
        "skeleton",
        "time 0",
        "0 0 0 0 0 0 0",
        "end",
        "triangles",
    ]
    for mat, tri in triangles:
        lines.append(mat)
        for v in tri:
            lines.append(
                f"0 {v.pos[0]:.4f} {v.pos[1]:.4f} {v.pos[2]:.4f} "
                f"{v.normal[0]:.4f} {v.normal[1]:.4f} {v.normal[2]:.4f} "
                f"{v.uv[0]:.5f} {v.uv[1]:.5f}"
            )
    lines.append("end")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _box_triangles(bmin: Vec3, bmax: Vec3, mat: str = "phys") -> list[tuple[str, tuple[MeshVertex, MeshVertex, MeshVertex]]]:
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    faces: list[tuple[Vec3, list[Vec3]]] = [
        ((1.0, 0.0, 0.0), [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)]),
        ((-1.0, 0.0, 0.0), [(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)]),
        ((0.0, 1.0, 0.0), [(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)]),
        ((0.0, -1.0, 0.0), [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)]),
        ((0.0, 0.0, 1.0), [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]),
        ((0.0, 0.0, -1.0), [(x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)]),
    ]
    tris: list[tuple[str, tuple[MeshVertex, MeshVertex, MeshVertex]]] = []
    for nrm, q in faces:
        vs = [MeshVertex(pt, nrm, (0.0, 0.0)) for pt in q]
        tris.append((mat, (vs[0], vs[1], vs[2])))
        tris.append((mat, (vs[0], vs[2], vs[3])))
    return tris


def write_synthetic_gameinfo(game_dir: Path, install: TF2Install) -> Path:
    """Create a build-local `gameinfo.txt` that writes only to `game_dir` while reading TF2/HL2 stock VPKs."""
    game_dir.mkdir(parents=True, exist_ok=True)
    tf = install.tf_dir.resolve()
    hl2 = (install.root / "hl2").resolve()
    platform = (install.root / "platform").resolve()
    lines = [
        '"GameInfo"',
        "{",
        '\tgame\t"Team Fortress 2"',
        "\ttype multiplayer_only",
        "\tFileSystem",
        "\t{",
        "\t\tSteamAppId\t440",
        "\t\tSearchPaths",
        "\t\t{",
        "\t\t\tgame+mod+mod_write+default_write_path+game_write\t|gameinfo_path|.",
        f'\t\t\tgame+mod+custom_mod\t"{tf / "custom" / "*"}"',
        f'\t\t\tgame+mod\t"{tf / "tf2_textures.vpk"}"',
        f'\t\t\tgame+mod\t"{tf / "tf2_sound_vo_english.vpk"}"',
        f'\t\t\tgame+mod\t"{tf / "tf2_sound_misc.vpk"}"',
        f'\t\t\tgame+mod+vgui\t"{tf / "tf2_misc.vpk"}"',
        f'\t\t\tgame\t"{hl2 / "hl2_textures.vpk"}"',
        f'\t\t\tgame\t"{hl2 / "hl2_sound_vo_english.vpk"}"',
        f'\t\t\tgame\t"{hl2 / "hl2_sound_misc.vpk"}"',
        f'\t\t\tgame+vgui\t"{hl2 / "hl2_misc.vpk"}"',
        f'\t\t\tplatform+vgui\t"{platform / "platform_misc.vpk"}"',
        f'\t\t\tgame\t"{tf}"',
        f'\t\t\tgamebin\t"{tf / "bin"}"',
        f'\t\t\tgame\t"{hl2}"',
        f'\t\t\tplatform\t"{platform}"',
        "\t\t}",
        "\t}",
        "}",
    ]
    gi = game_dir / "gameinfo.txt"
    gi.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return gi


def _write_vmt(
    path: Path,
    *,
    shader: str,
    basetexture: str,
    surfaceprop: str | None = None,
    extra: dict[str, str] | None = None,
) -> Path:
    lines = [f'"{shader}"', "{", f'\t"$basetexture" "{basetexture}"']
    if surfaceprop:
        lines.append(f'\t"$surfaceprop" "{surfaceprop}"')
    for k, v in (extra or {}).items():
        key = k if k.startswith("$") else f"${k}"
        lines.append(f'\t"{key}" "{v}"')
    lines.append("}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _compile_vtf_via_vtex(
    tga_path: Path,
    vtf_out_dir: Path,
    game_dir: Path,
    vtex_exe: Path,
    *,
    clamp: bool = False,
    mipmaps: bool = True,
    normal: bool = False,
    timeout: float = 60.0,
) -> tuple[bool, str]:
    txt_lines: list[str] = []
    if clamp:
        txt_lines.extend(["clamps 1", "clampt 1"])
    if not mipmaps:
        txt_lines.append("nomip 1")
    if normal:
        txt_lines.append("normal 1")
    txt_path = tga_path.with_suffix(".txt")
    txt_path.write_text("\n".join(txt_lines) + ("\n" if txt_lines else ""), encoding="utf-8")

    vtf_out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(vtex_exe),
        "-nop4",
        "-nopause",
        "-quiet",
        "-game",
        str(game_dir.resolve()),
        "-outdir",
        str(vtf_out_dir.resolve()),
        str(tga_path.resolve()),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    out = (proc.stdout or "") + (proc.stderr or "")
    expected = vtf_out_dir / f"{tga_path.stem}.vtf"
    return proc.returncode == 0 and expected.is_file() and expected.stat().st_size > 0, out


def _collect_mesh_dependencies(src: Path) -> list[Path]:
    """Return resolved external file dependencies (`.mtl`/textures for `.obj`; `.bin`/images for `.gltf`)."""
    deps: list[Path] = []
    seen: set[Path] = set()

    def _add(cand: Path) -> None:
        r = cand.resolve()
        if r not in seen:
            seen.add(r)
            deps.append(r)

    if not src.is_file():
        return deps

    ext = src.suffix.lower()
    if ext == ".obj":
        for raw_line in src.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if len(parts) == 2 and parts[0] == "mtllib":
                mtl_path = (src.parent / parts[1].strip()).resolve()
                _add(mtl_path)
                if mtl_path.is_file():
                    for mat_src in _parse_mtl_file(mtl_path).values():
                        if isinstance(mat_src, Path):
                            _add(mat_src)
    elif ext == ".gltf":
        try:
            gltf = json.loads(src.read_text(encoding="utf-8"))
        except Exception:
            return deps
        if isinstance(gltf, dict):
            for section in ("buffers", "images"):
                for item in gltf.get(section) or ():
                    if isinstance(item, dict):
                        uri = item.get("uri")
                        if isinstance(uri, str) and uri and not uri.startswith("data:"):
                            _add(src.parent / uri)
    return deps


def fingerprint_custom_assets(assets: Sequence[CustomAssetSpec]) -> str:
    """Return a deterministic SHA-256 hash covering all custom asset declarations and source file bytes."""
    if not assets:
        return "none"
    h = hashlib.sha256()

    def hash_source(src: Any) -> None:
        if isinstance(src, Path):
            h.update(b"path:")
            h.update(str(src.resolve()).encode("utf-8"))
            if src.is_file():
                h.update(hashlib.sha256(src.read_bytes()).digest())
                for dep in _collect_mesh_dependencies(src):
                    h.update(b"dep:")
                    h.update(str(dep).encode("utf-8"))
                    if dep.is_file():
                        h.update(hashlib.sha256(dep.read_bytes()).digest())
                    else:
                        h.update(b"missing")
        elif isinstance(src, tuple) and len(src) == 3 and isinstance(src[2], (bytes, bytearray)):
            h.update(f"rgba:{src[0]}x{src[1]}:".encode("utf-8"))
            h.update(hashlib.sha256(bytes(src[2])).digest())
        elif isinstance(src, MeshData):
            h.update(f"mesh:{len(src.triangles)}:".encode("utf-8"))
            for mat, tri in src.triangles:
                h.update(mat.encode("utf-8"))
                for v in tri:
                    h.update(struct.pack("<8f", *v.pos, *v.normal, *v.uv))
            for k in sorted(src.material_sources):
                h.update(k.encode("utf-8"))
                hash_source(src.material_sources[k])
        else:
            h.update(repr(src).encode("utf-8"))

    for spec in assets:
        h.update(type(spec).__name__.encode("utf-8"))
        if isinstance(spec, CustomMaterialSpec):
            h.update(
                json.dumps(
                    [spec.material_path, spec.shader, spec.surfaceprop, spec.clamp, spec.mipmaps, spec.normal, sorted(spec.params.items())]
                ).encode("utf-8")
            )
            hash_source(spec.image or spec.rgba or spec.color)
        elif isinstance(spec, CustomSkyboxSpec):
            h.update(spec.skyname.encode("utf-8"))
            for face in _SKY_FACES:
                h.update(face.encode("utf-8"))
                hash_source(spec.faces.get(face))
        elif isinstance(spec, CustomModelSpec):
            h.update(
                json.dumps(
                    [spec.model_path, spec.height, str(spec.collision), spec.static, spec.surfaceprop, spec.yaw_offset_deg, spec.center_origin]
                ).encode("utf-8")
            )
            hash_source(spec.source)
            if isinstance(spec.collision, Path):
                hash_source(spec.collision)
            for k in sorted(spec.materials):
                h.update(k.encode("utf-8"))
                hash_source(spec.materials[k])
    return h.hexdigest()


def build_custom_content(
    assets: Sequence[CustomAssetSpec],
    staging_dir: Path,
    install: TF2Install,
    *,
    timeout: float = 120.0,
) -> ContentBuildResult:
    """Compile all custom materials, skyboxes, and models into `<staging_dir>/game`."""
    t0 = time.perf_counter()
    staging = Path(staging_dir).resolve()
    game_dir = staging / "game"
    mat_src_root = staging / "materialsrc"
    mdl_src_root = staging / "modelsrc"
    res = ContentBuildResult(ok=False, game_dir=game_dir)

    if not assets:
        res.ok = True
        return res

    write_synthetic_gameinfo(game_dir, install)
    vtex = install.tool_path("vtex")
    studiomdl = install.tool_path("studiomdl")

    need_vtex = True  # Every custom material, skybox, or model texture uses vtex
    need_mdl = any(isinstance(a, CustomModelSpec) for a in assets)
    if need_vtex and vtex is None:
        res.diagnostics.append(
            Diagnostic(
                code="TOOL_MISSING",
                severity="error",
                stage="content",
                message=f"vtex.exe not found under {install.bin_dir}.",
            )
        )
    if need_mdl and studiomdl is None:
        res.diagnostics.append(
            Diagnostic(
                code="TOOL_MISSING",
                severity="error",
                stage="content",
                message=f"studiomdl.exe not found under {install.bin_dir}.",
            )
        )
    if res.diagnostics:
        res.elapsed_seconds = time.perf_counter() - t0
        return res

    assert vtex is not None

    def compile_one_texture(
        rel_mat_path: str,
        src: Path | tuple[int, int, bytes] | tuple[int, ...],
        *,
        shader: str,
        surfaceprop: str | None,
        extra: dict[str, str] | None,
        clamp: bool,
        mipmaps: bool,
        normal: bool,
    ) -> bool:
        rel_clean = _sanitize_rel_segment(rel_mat_path)
        w, h, rgba, has_alpha = _load_image_rgba(src)
        tga_path = mat_src_root / f"{rel_clean}.tga"
        write_tga(tga_path, w, h, rgba, has_alpha=has_alpha)
        out_dir = (game_dir / "materials" / rel_clean).parent
        ok, out = _compile_vtf_via_vtex(
            tga_path,
            out_dir,
            game_dir,
            vtex,
            clamp=clamp,
            mipmaps=mipmaps,
            normal=normal,
            timeout=timeout,
        )
        if not ok:
            res.diagnostics.append(
                Diagnostic(
                    code="CONTENT_VTEX_FAILED",
                    severity="error",
                    stage="content",
                    message=f"vtex failed for material '{rel_clean}': {out.strip()[-300:]}",
                )
            )
            return False
        vmt_extra = dict(extra or {})
        if has_alpha and "$translucent" not in vmt_extra and "$alphatest" not in vmt_extra and shader != "sky":
            vmt_extra["$translucent"] = "1"
        vmt_path = game_dir / "materials" / f"{rel_clean}.vmt"
        _write_vmt(vmt_path, shader=shader, basetexture=rel_clean, surfaceprop=surfaceprop, extra=vmt_extra)
        res.produced_files.extend([out_dir / f"{tga_path.stem}.vtf", vmt_path])
        return True

    for spec in assets:
        try:
            if isinstance(spec, CustomMaterialSpec):
                src = spec.image if spec.image is not None else (spec.rgba if spec.rgba is not None else spec.color)
                if src is None:
                    raise ValueError(f"CustomMaterialSpec '{spec.name}' requires image, rgba, or color.")
                compile_one_texture(
                    spec.material_path,
                    src,
                    shader=spec.shader,
                    surfaceprop=spec.surfaceprop,
                    extra=spec.params,
                    clamp=spec.clamp,
                    mipmaps=spec.mipmaps,
                    normal=spec.normal,
                )

            elif isinstance(spec, CustomSkyboxSpec):
                missing = [f for f in _SKY_FACES if f not in spec.faces]
                if missing:
                    raise ValueError(f"CustomSkyboxSpec '{spec.name}' missing skybox faces: {missing}")
                for face in _SKY_FACES:
                    rel = f"skybox/{spec.skyname}{face}"
                    compile_one_texture(
                        rel,
                        spec.faces[face],
                        shader="sky",
                        surfaceprop=None,
                        extra={"$hdrbasetexture": rel, "$nofog": "1", "$ignorez": "1"},
                        clamp=True,
                        mipmaps=False,
                        normal=False,
                    )

            elif isinstance(spec, CustomModelSpec):
                assert studiomdl is not None
                mesh = load_mesh(spec.source)
                scale, center, rot_rad = _compute_mesh_transform(
                    mesh,
                    height=spec.height,
                    yaw_offset_deg=spec.yaw_offset_deg,
                    center_origin=spec.center_origin,
                )
                tris, out_bounds = _apply_mesh_transform(mesh, scale, center, rot_rad)
                ns = _sanitize_rel_segment(spec.namespace)
                nm = _sanitize_rel_segment(spec.name)
                rel_mdl_no_ext = f"{ns}/{nm}" if ns else nm
                cdmaterials = f"models/{ns}/{nm}" if ns else f"models/{nm}"

                # Compile one material per slot used in triangles
                used_slots = sorted({mat for mat, _ in tris})
                merged_sources: dict[str, Any] = dict(mesh.material_sources)
                for k, v in spec.materials.items():
                    merged_sources[_sanitize_mat_slot(k)] = v

                for slot in used_slots:
                    tex_src = merged_sources.get(slot, (180, 180, 180))
                    compile_one_texture(
                        f"{cdmaterials}/{slot}",
                        tex_src,
                        shader="VertexLitGeneric",
                        surfaceprop=spec.surfaceprop,
                        extra={},
                        clamp=False,
                        mipmaps=True,
                        normal=False,
                    )

                work = mdl_src_root / rel_mdl_no_ext
                ref_smd = write_smd(work / f"{nm}.smd", tris)

                qc_lines = [
                    f'$modelname "{rel_mdl_no_ext}.mdl"',
                ]
                if spec.static:
                    qc_lines.append("$staticprop")
                qc_lines.extend(
                    [
                        f'$surfaceprop "{spec.surfaceprop}"',
                        f'$cdmaterials "{cdmaterials}"',
                        f'$body "body" "{ref_smd.name}"',
                        f'$sequence "idle" "{ref_smd.name}"',
                    ]
                )

                if spec.collision != "none":
                    if isinstance(spec.collision, Path):
                        col_mesh = load_mesh(spec.collision)
                        col_tris, _ = _apply_mesh_transform(col_mesh, scale, center, rot_rad)
                        phys_smd = write_smd(work / f"{nm}_phys.smd", col_tris)
                        qc_lines.extend([f'$collisionmodel "{phys_smd.name}"', "{", "\t$concave", "}"])
                    elif spec.collision == "box":
                        phys_smd = write_smd(work / f"{nm}_phys.smd", _box_triangles(*out_bounds))
                        qc_lines.append(f'$collisionmodel "{phys_smd.name}"')
                    elif spec.collision == "hull":
                        phys_smd = write_smd(work / f"{nm}_phys.smd", tris)
                        qc_lines.append(f'$collisionmodel "{phys_smd.name}"')
                    else:
                        raise ValueError(f"Unsupported collision mode: {spec.collision!r}")

                qc_path = work / f"{nm}.qc"
                qc_path.write_text("\n".join(qc_lines) + "\n", encoding="utf-8")

                cmd = [
                    str(studiomdl),
                    "-nop4",
                    "-game",
                    str(game_dir.resolve()),
                    str(qc_path.resolve()),
                ]
                proc = subprocess.run(cmd, cwd=str(work), capture_output=True, text=True, timeout=timeout, check=False)
                expected_mdl = game_dir / "models" / f"{rel_mdl_no_ext}.mdl"
                if proc.returncode != 0 or not expected_mdl.is_file() or expected_mdl.stat().st_size == 0:
                    out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
                    res.diagnostics.append(
                        Diagnostic(
                            code="CONTENT_STUDIOMDL_FAILED",
                            severity="error",
                            stage="content",
                            message=f"studiomdl failed for '{spec.model_path}': {out[-400:]}",
                        )
                    )
                else:
                    for ext in (".mdl", ".vvd", ".dx90.vtx", ".dx80.vtx", ".sw.vtx", ".phy"):
                        cand = game_dir / "models" / f"{rel_mdl_no_ext}{ext}"
                        if cand.is_file():
                            res.produced_files.append(cand)
        except Exception as exc:
            res.diagnostics.append(
                Diagnostic(
                    code="CONTENT_BUILD_ERROR",
                    severity="error",
                    stage="content",
                    message=f"Failed building custom asset '{getattr(spec, 'name', spec)}': {exc}",
                )
            )

    res.ok = not any(d.severity == "error" for d in res.diagnostics)
    res.elapsed_seconds = time.perf_counter() - t0
    return res
