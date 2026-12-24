"""Pure-Python Valve Texture Format (`.vtf`) decoder and PNG data-URI encoder.

Decodes DXT1 / DXT3 / DXT5 and uncompressed RGB/BGR/RGBA/BGRA mipmaps directly from
mounted TF2/HL2/custom VPK archives with zero external dependencies, producing compact
PNG data URIs (default max 128px mip) for hardware-accelerated WebGL texture mapping.
"""

from __future__ import annotations

import base64
import struct
import zlib
from dataclasses import dataclass
from typing import Any

from tf2_forge.assets import AssetCatalog, parse_vmt_text

# VTF image format IDs (Valve Source SDK `ImageFormat`)
FMT_RGBA8888 = 0
FMT_ABGR8888 = 1
FMT_RGB888 = 2
FMT_BGR888 = 3
FMT_RGB565 = 4
FMT_I8 = 5
FMT_IA88 = 6
FMT_ARGB8888 = 11
FMT_BGRA8888 = 12
FMT_DXT1 = 13
FMT_DXT3 = 14
FMT_DXT5 = 15
FMT_BGRX8888 = 16
FMT_BGR565 = 17
FMT_DXT1_ONEBITALPHA = 20

_VTF_FLAG_ENVMAP = 0x00004000


@dataclass(slots=True)
class DecodedTexture:
    """Decoded material texture ready for WebGL upload."""

    material: str
    basetexture: str
    orig_width: int
    orig_height: int
    mip_width: int
    mip_height: int
    data_uri: str
    alpha_cutout: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "material": self.material,
            "basetexture": self.basetexture,
            "orig_width": self.orig_width,
            "orig_height": self.orig_height,
            "mip_width": self.mip_width,
            "mip_height": self.mip_height,
            "alpha_cutout": self.alpha_cutout,
            "data_uri": self.data_uri,
        }


def _slice_byte_size(fmt: int, w: int, h: int) -> int | None:
    if fmt in (FMT_DXT1, FMT_DXT1_ONEBITALPHA):
        return max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 8
    if fmt in (FMT_DXT3, FMT_DXT5):
        return max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 16
    if fmt in (FMT_RGB888, FMT_BGR888):
        return w * h * 3
    if fmt in (FMT_RGBA8888, FMT_ABGR8888, FMT_ARGB8888, FMT_BGRA8888, FMT_BGRX8888):
        return w * h * 4
    if fmt == FMT_I8:
        return w * h
    if fmt in (FMT_IA88, FMT_RGB565, FMT_BGR565):
        return w * h * 2
    return None


def _rgb565(val: int) -> tuple[int, int, int]:
    r = ((val >> 11) & 31) * 255 // 31
    g = ((val >> 5) & 63) * 255 // 63
    b = (val & 31) * 255 // 31
    return r, g, b


def _decode_dxt_blocks(data: bytes, offset: int, w: int, h: int, fmt: int) -> bytearray:
    out = bytearray(w * h * 4)
    bw = max(1, (w + 3) // 4)
    bh = max(1, (h + 3) // 4)
    is_dxt1 = fmt in (FMT_DXT1, FMT_DXT1_ONEBITALPHA)
    is_dxt3 = fmt == FMT_DXT3
    is_dxt5 = fmt == FMT_DXT5
    pos = offset
    data_len = len(data)

    for by in range(bh):
        py_base = by * 4
        for bx in range(bw):
            px_base = bx * 4
            if is_dxt1:
                if pos + 8 > data_len:
                    return out
                c0, c1, bits = struct.unpack_from("<HHI", data, pos)
                pos += 8
                alphas = None
            else:
                if pos + 16 > data_len:
                    return out
                if is_dxt3:
                    a_bytes = data[pos : pos + 8]
                    alphas = [
                        ((a_bytes[i // 2] >> (4 * (i & 1))) & 0xF) * 17
                        for i in range(16)
                    ]
                else:  # DXT5
                    a0 = data[pos]
                    a1 = data[pos + 1]
                    abits = int.from_bytes(data[pos + 2 : pos + 8], "little")
                    if a0 > a1:
                        apal = (
                            a0,
                            a1,
                            (6 * a0 + 1 * a1) // 7,
                            (5 * a0 + 2 * a1) // 7,
                            (4 * a0 + 3 * a1) // 7,
                            (3 * a0 + 4 * a1) // 7,
                            (2 * a0 + 5 * a1) // 7,
                            (1 * a0 + 6 * a1) // 7,
                        )
                    else:
                        apal = (
                            a0,
                            a1,
                            (4 * a0 + 1 * a1) // 5,
                            (3 * a0 + 2 * a1) // 5,
                            (2 * a0 + 3 * a1) // 5,
                            (1 * a0 + 4 * a1) // 5,
                            0,
                            255,
                        )
                    alphas = [apal[(abits >> (3 * i)) & 7] for i in range(16)]
                c0, c1, bits = struct.unpack_from("<HHI", data, pos + 8)
                pos += 16

            r0, g0, b0 = _rgb565(c0)
            r1, g1, b1 = _rgb565(c1)
            if not is_dxt1 or c0 > c1:
                pal = (
                    (r0, g0, b0, 255),
                    (r1, g1, b1, 255),
                    ((2 * r0 + r1) // 3, (2 * g0 + g1) // 3, (2 * b0 + b1) // 3, 255),
                    ((r0 + 2 * r1) // 3, (g0 + 2 * g1) // 3, (b0 + 2 * b1) // 3, 255),
                )
            else:
                pal = (
                    (r0, g0, b0, 255),
                    (r1, g1, b1, 255),
                    ((r0 + r1) // 2, (g0 + g1) // 2, (b0 + b1) // 2, 255),
                    (0, 0, 0, 0 if fmt == FMT_DXT1_ONEBITALPHA else 255),
                )

            for ty in range(4):
                py = py_base + ty
                if py >= h:
                    continue
                row_off = py * w * 4
                for tx in range(4):
                    px = px_base + tx
                    if px >= w:
                        continue
                    idx = ty * 4 + tx
                    cr, cg, cb, ca = pal[(bits >> (2 * idx)) & 3]
                    if alphas is not None:
                        ca = alphas[idx]
                    o = row_off + px * 4
                    out[o] = cr
                    out[o + 1] = cg
                    out[o + 2] = cb
                    out[o + 3] = ca
    return out


def _decode_uncompressed(data: bytes, offset: int, w: int, h: int, fmt: int) -> bytearray | None:
    n = w * h
    size = _slice_byte_size(fmt, w, h)
    if size is None or offset + size > len(data):
        return None
    out = bytearray(n * 4)
    p = offset
    if fmt == FMT_RGBA8888:
        out[:] = data[p : p + n * 4]
    elif fmt == FMT_BGRA8888:
        for i in range(0, n * 4, 4):
            out[i] = data[p + i + 2]
            out[i + 1] = data[p + i + 1]
            out[i + 2] = data[p + i]
            out[i + 3] = data[p + i + 3]
    elif fmt == FMT_BGRX8888:
        for i in range(0, n * 4, 4):
            out[i] = data[p + i + 2]
            out[i + 1] = data[p + i + 1]
            out[i + 2] = data[p + i]
            out[i + 3] = 255
    elif fmt == FMT_ABGR8888:
        for i in range(0, n * 4, 4):
            out[i] = data[p + i + 3]
            out[i + 1] = data[p + i + 2]
            out[i + 2] = data[p + i + 1]
            out[i + 3] = data[p + i]
    elif fmt == FMT_ARGB8888:
        for i in range(0, n * 4, 4):
            out[i] = data[p + i + 1]
            out[i + 1] = data[p + i + 2]
            out[i + 2] = data[p + i + 3]
            out[i + 3] = data[p + i]
    elif fmt == FMT_RGB888:
        for i in range(n):
            sp = p + i * 3
            dp = i * 4
            out[dp] = data[sp]
            out[dp + 1] = data[sp + 1]
            out[dp + 2] = data[sp + 2]
            out[dp + 3] = 255
    elif fmt == FMT_BGR888:
        for i in range(n):
            sp = p + i * 3
            dp = i * 4
            out[dp] = data[sp + 2]
            out[dp + 1] = data[sp + 1]
            out[dp + 2] = data[sp]
            out[dp + 3] = 255
    elif fmt == FMT_I8:
        for i in range(n):
            v = data[p + i]
            dp = i * 4
            out[dp] = v
            out[dp + 1] = v
            out[dp + 2] = v
            out[dp + 3] = 255
    elif fmt == FMT_IA88:
        for i in range(n):
            v = data[p + i * 2]
            a = data[p + i * 2 + 1]
            dp = i * 4
            out[dp] = v
            out[dp + 1] = v
            out[dp + 2] = v
            out[dp + 3] = a
    elif fmt in (FMT_RGB565, FMT_BGR565):
        for i in range(n):
            val = struct.unpack_from("<H", data, p + i * 2)[0]
            r, g, b = _rgb565(val)
            if fmt == FMT_BGR565:
                r, b = b, r
            dp = i * 4
            out[dp] = r
            out[dp + 1] = g
            out[dp + 2] = b
            out[dp + 3] = 255
    else:
        return None
    return out


def encode_rgba_png(width: int, height: int, rgba: bytes | bytearray) -> bytes:
    """Encode an RGBA8888 buffer into a standard PNG using only Python's stdlib `zlib`."""

    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype)
        crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    stride = width * 4
    raw = bytearray((stride + 1) * height)
    for y in range(height):
        dst = y * (stride + 1)
        raw[dst] = 0  # Filter type 0 (None)
        raw[dst + 1 : dst + 1 + stride] = rgba[y * stride : (y + 1) * stride]

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def decode_vtf_to_png(vtf_bytes: bytes, *, max_dim: int = 128) -> tuple[int, int, int, int, bytes] | None:
    """Decode a `.vtf` file to `(orig_w, orig_h, mip_w, mip_h, png_bytes)` at `<= max_dim`."""
    if len(vtf_bytes) < 64 or vtf_bytes[:4] != b"VTF\x00":
        return None

    # 4: ver_major(I), 8: ver_minor(I), 12: headerSize(I), 16: width(H), 18: height(H),
    # 20: flags(I), 24: frames(H), 26: firstFrame(H)
    ver_major, ver_minor, header_size, width, height, flags, frames = struct.unpack_from("<IIIHHIH", vtf_bytes, 4)
    fmt, mipmap_count, low_res_fmt, low_w, low_h = struct.unpack_from("<IBIBB", vtf_bytes, 52)
    if width <= 0 or height <= 0 or mipmap_count <= 0:
        return None
    frames = max(1, frames)
    depth = 1
    if (ver_major, ver_minor) >= (7, 2) and len(vtf_bytes) >= 65:
        depth = max(1, struct.unpack_from("<H", vtf_bytes, 63)[0])
    faces = 6 if (flags & _VTF_FLAG_ENVMAP) else 1

    # Locate high-res image data start offset
    data_offset: int | None = None
    if (ver_major, ver_minor) >= (7, 3) and len(vtf_bytes) >= 80:
        num_resources = struct.unpack_from("<I", vtf_bytes, 68)[0]
        if 0 < num_resources <= 64 and 80 + num_resources * 8 <= len(vtf_bytes):
            for r_i in range(num_resources):
                tag = vtf_bytes[80 + r_i * 8 : 80 + r_i * 8 + 3]
                if tag == b"\x30\x00\x00":
                    data_offset = struct.unpack_from("<I", vtf_bytes, 80 + r_i * 8 + 4)[0]
                    break
    if data_offset is None:
        low_size = _slice_byte_size(low_res_fmt, low_w, low_h) if (low_w > 0 and low_h > 0) else 0
        data_offset = header_size + (low_size or 0)

    if data_offset >= len(vtf_bytes):
        return None

    # Walk mipmaps from smallest (mipmap_count - 1) to largest (0)
    mips: list[tuple[int, int, int]] = []  # (mw, mh, offset)
    cur = data_offset
    for m in range(mipmap_count - 1, -1, -1):
        mw = max(1, width >> m)
        mh = max(1, height >> m)
        slice_sz = _slice_byte_size(fmt, mw, mh)
        if slice_sz is None:
            return None
        if cur + slice_sz > len(vtf_bytes):
            break
        mips.append((mw, mh, cur))
        cur += slice_sz * frames * faces * depth

    if not mips:
        return None

    # Choose the sharpest mip whose max dimension <= max_dim (fallback to smallest available)
    chosen = mips[0]
    for mw, mh, off in mips:
        if max(mw, mh) <= max_dim:
            chosen = (mw, mh, off)
        else:
            break

    mw, mh, off = chosen
    if fmt in (FMT_DXT1, FMT_DXT1_ONEBITALPHA, FMT_DXT3, FMT_DXT5):
        rgba = _decode_dxt_blocks(vtf_bytes, off, mw, mh, fmt)
    else:
        rgba = _decode_uncompressed(vtf_bytes, off, mw, mh, fmt)
        if rgba is None:
            return None

    png = encode_rgba_png(mw, mh, rgba)
    return width, height, mw, mh, png


def _resolve_vmt_info(catalog: AssetCatalog, material_name: str, *, _depth: int = 0) -> tuple[str, bool] | None:
    """Resolve a Hammer material path (following `patch`/`include`) to `(basetexture, alpha_cutout)`."""
    if _depth > 3:
        return None
    entry = catalog.get(material_name)
    if entry is None:
        return None
    try:
        text = entry.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return None
    parsed = parse_vmt_text(text)
    params = parsed.get("params") or {}
    alpha_flag = str(params.get("$alphatest", "")).strip() == "1" or str(params.get("$translucent", "")).strip() == "1"
    bt = params.get("$basetexture") or params.get("$basetexture2")
    if bt:
        return bt.replace("\\", "/").strip().lstrip("/"), alpha_flag
    inc = params.get("include")
    if inc:
        sub = _resolve_vmt_info(catalog, inc, _depth=_depth + 1)
        if sub is not None:
            return sub[0], (alpha_flag or sub[1])
    return None


def resolve_vmt_basetexture(catalog: AssetCatalog, material_name: str, *, _depth: int = 0) -> str | None:
    """Resolve a Hammer material path (following `patch`/`include` once) to its `$basetexture`."""
    info = _resolve_vmt_info(catalog, material_name, _depth=_depth)
    return info[0] if info is not None else None


def decode_material_texture(
    catalog: AssetCatalog,
    material_name: str,
    *,
    max_dim: int = 128,
) -> DecodedTexture | None:
    """Resolve a TF2 material name to a compact PNG data URI for WebGL."""
    info = _resolve_vmt_info(catalog, material_name)
    if not info:
        return None
    bt, alpha_cutout = info
    vtf_path = bt if bt.lower().endswith(".vtf") else f"{bt}.vtf"
    if not vtf_path.lower().startswith("materials/"):
        vtf_path = f"materials/{vtf_path}"
    entry = catalog.get(vtf_path)
    if entry is None:
        return None
    try:
        vtf_bytes = entry.read_bytes()
    except OSError:
        return None
    decoded = decode_vtf_to_png(vtf_bytes, max_dim=max_dim)
    if decoded is None:
        return None
    orig_w, orig_h, mw, mh, png = decoded
    data_uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    return DecodedTexture(
        material=material_name.upper(),
        basetexture=bt,
        orig_width=orig_w,
        orig_height=orig_h,
        mip_width=mw,
        mip_height=mh,
        alpha_cutout=alpha_cutout,
        data_uri=data_uri,
    )
