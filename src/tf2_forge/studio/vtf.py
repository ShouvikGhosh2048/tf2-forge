"""VTF decoder and VMT parser (just enough for texture metrics, contact sheets and the offline renderer)."""

import re
import struct

import numpy as np

FMT_BPP = {
    0: 32,
    1: 32,
    2: 24,
    3: 24,
    4: 16,
    5: 8,
    6: 16,
    8: 8,
    9: 24,
    10: 24,
    11: 32,
    12: 32,
    13: 4,
    14: 8,
    15: 8,
    16: 32,
    17: 16,
    18: 16,
    19: 16,
    20: 4,
    21: 16,
    22: 16,
    23: 32,
    24: 64,
    25: 64,
    26: 32,
}


def _size(fmt, w, h):
    if fmt in (13, 20):
        return max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 8
    if fmt in (14, 15):
        return max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 16
    return w * h * FMT_BPP[fmt] // 8


def _565(c):
    r = ((c >> 11) & 31).astype(np.uint16)
    g = ((c >> 5) & 63).astype(np.uint16)
    b = (c & 31).astype(np.uint16)
    return np.stack([(r * 255 + 15) // 31, (g * 255 + 31) // 63, (b * 255 + 15) // 31], -1).astype(np.int32)


def _dxt(data, w, h, fmt):
    bw, bh = max(1, (w + 3) // 4), max(1, (h + 3) // 4)
    n = bw * bh
    if fmt in (13, 20):
        raw = np.frombuffer(data, np.uint8, n * 8).reshape(n, 8)
        col = raw
        alpha = None
    else:
        raw = np.frombuffer(data, np.uint8, n * 16).reshape(n, 16)
        col = raw[:, 8:]
        alpha = raw[:, :8]
    c0 = col[:, 0].astype(np.uint16) | (col[:, 1].astype(np.uint16) << 8)
    c1 = col[:, 2].astype(np.uint16) | (col[:, 3].astype(np.uint16) << 8)
    p0, p1 = _565(c0), _565(c1)
    pal = np.zeros((n, 4, 4), np.int32)
    pal[:, 0, :3], pal[:, 1, :3] = p0, p1
    pal[..., 3] = 255
    four = (c0 > c1) | (fmt not in (13, 20))
    f = four[:, None]
    pal[:, 2, :3] = np.where(f, (2 * p0 + p1) // 3, (p0 + p1) // 2)
    pal[:, 3, :3] = np.where(f, (p0 + 2 * p1) // 3, 0)
    if fmt in (13, 20):
        pal[:, 3, 3] = np.where(four, 255, 0)
    bits = (
        col[:, 4].astype(np.uint32)
        | (col[:, 5].astype(np.uint32) << 8)
        | (col[:, 6].astype(np.uint32) << 16)
        | (col[:, 7].astype(np.uint32) << 24)
    )
    idx = (bits[:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3
    px = pal[np.arange(n)[:, None], idx]
    if fmt == 15:
        a0, a1 = alpha[:, 0].astype(np.int32), alpha[:, 1].astype(np.int32)
        ap = np.zeros((n, 8), np.int32)
        ap[:, 0], ap[:, 1] = a0, a1
        big = a0 > a1
        for i in range(1, 7):
            ap[:, i + 1] = np.where(big, ((7 - i) * a0 + i * a1) // 7, 0)
        for i in range(1, 5):
            ap[:, i + 1] = np.where(big, ap[:, i + 1], ((5 - i) * a0 + i * a1) // 5)
        ap[:, 6] = np.where(big, ap[:, 6], 0)
        ap[:, 7] = np.where(big, ap[:, 7], 255)
        b = np.zeros(n, np.uint64)
        for i in range(6):
            b |= alpha[:, 2 + i].astype(np.uint64) << np.uint64(8 * i)
        ai = ((b[:, None] >> (np.uint64(3) * np.arange(16, dtype=np.uint64))) & np.uint64(7)).astype(np.int64)
        px[..., 3] = ap[np.arange(n)[:, None], ai]
    elif fmt == 14:
        a = np.zeros((n, 16), np.int32)
        for i in range(8):
            a[:, 2 * i] = (alpha[:, i] & 15) * 17
            a[:, 2 * i + 1] = (alpha[:, i] >> 4) * 17
        px[..., 3] = a
    img = px.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)
    return img[:h, :w].astype(np.uint8)


class VTF:
    def __init__(self, data):
        self.data = data
        if data[:4] != b"VTF\0":
            raise ValueError("Invalid VTF header")
        self.ver = struct.unpack_from("<II", data, 4)
        self.hsize, self.w, self.h, self.flags, self.frames, self.first = struct.unpack_from("<IHHIHH", data, 12)
        self.refl = struct.unpack_from("<3f", data, 32)
        self.bump, self.fmt, self.mips = struct.unpack_from("<fIB", data, 48)
        self.lfmt, self.lw, self.lh = struct.unpack_from("<IBB", data, 57)
        self.depth = 1
        if self.ver[1] >= 2:
            self.depth = max(1, struct.unpack_from("<H", data, 63)[0])
        self.frames = max(1, self.frames)
        self.faces = 1
        if self.flags & 0x4000:
            self.faces = 6 if (self.ver[1] >= 5 or self.first == 0xFFFF) else 7
        self.off = None
        if self.ver[1] >= 3:
            nres = struct.unpack_from("<I", data, 68)[0]
            for i in range(nres):
                tag, off = struct.unpack_from("<II", data, 80 + 8 * i)
                if tag & 0xFFFFFF == 0x30:
                    self.off = off
        if self.off is None:
            self.off = self.hsize + (_size(self.lfmt, self.lw, self.lh) if self.lfmt != 0xFFFFFFFF and self.lw else 0)

    def image(self, maxdim=None, frame=0, face=0):
        """-> HxWx4 uint8 (or float32 HxWx3 for half-float images)"""
        level = 0
        if maxdim:
            while max(self.w >> level, self.h >> level) > maxdim and level < self.mips - 1:
                level += 1
        p = self.off
        for m in range(self.mips - 1, level, -1):
            p += (
                _size(self.fmt, max(1, self.w >> m), max(1, self.h >> m))
                * self.frames
                * self.faces
                * max(1, self.depth >> m)
            )
        w, h = max(1, self.w >> level), max(1, self.h >> level)
        sz = _size(self.fmt, w, h)
        p += sz * (frame * self.faces + face)
        d = self.data[p : p + sz]
        f = self.fmt
        if f in (13, 14, 15, 20):
            return _dxt(d, w, h, f)
        if f == 24:
            return np.frombuffer(d, np.float16).reshape(h, w, 4)[..., :3].astype(np.float32)
        if f == 25:
            return (np.frombuffer(d, np.uint16).reshape(h, w, 4) >> 8).astype(np.uint8)
        a = np.frombuffer(d, np.uint8)
        out = np.full((h, w, 4), 255, np.uint8)
        if f == 0:
            out[:] = a.reshape(h, w, 4)
        elif f == 1:
            out[:] = a.reshape(h, w, 4)[..., ::-1]
        elif f in (2, 9):
            out[..., :3] = a.reshape(h, w, 3)
        elif f in (3, 10):
            out[..., :3] = a.reshape(h, w, 3)[..., ::-1]
        elif f == 11:
            out[:] = a.reshape(h, w, 4)[..., [1, 2, 3, 0]]
        elif f in (12, 16):
            out[:] = a.reshape(h, w, 4)[..., [2, 1, 0, 3]]
            if f == 16:
                out[..., 3] = 255
        elif f == 5:
            out[..., :3] = a.reshape(h, w, 1)
        elif f == 6:
            out[..., :3] = a.reshape(h, w, 2)[..., :1]
            out[..., 3] = a.reshape(h, w, 2)[..., 1]
        elif f == 8:
            out[..., 3] = a.reshape(h, w)
        elif f == 17:
            c = np.frombuffer(d, np.uint16)
            out[..., :3] = _565(c).reshape(h, w, 3)
        elif f == 19:
            c = np.frombuffer(d, np.uint16).reshape(h, w)
            out[..., 0], out[..., 1], out[..., 2], out[..., 3] = (
                ((c >> 8) & 15) * 17,
                ((c >> 4) & 15) * 17,
                (c & 15) * 17,
                (c >> 12) * 17,
            )
        elif f == 22:
            out[..., :2] = a.reshape(h, w, 2)
        elif f in (23, 26):
            out[:] = a.reshape(h, w, 4)
        else:
            raise ValueError(f"Unsupported VTF format {f}")
        return out


_TOK = re.compile(r'//[^\n]*|"([^"\n]*)"|([{}])|([^\s{}"]+)')


def parse_kv(text):
    toks = []
    for m in _TOK.finditer(text):
        if m.group(0).startswith("//"):
            continue
        if m.group(2):
            toks.append(("b", m.group(2)))
        else:
            toks.append(("s", m.group(1) if m.group(1) is not None else m.group(3)))
    pos = 0

    def block():
        nonlocal pos
        out = {}
        while pos < len(toks):
            t = toks[pos]
            if t == ("b", "}"):
                pos += 1
                return out
            key = t[1].lower()
            pos += 1
            if pos >= len(toks):
                break
            if toks[pos] == ("b", "{"):
                pos += 1
                out[key] = block()
            elif toks[pos][0] == "s":
                out.setdefault(key, toks[pos][1])
                pos += 1
        return out

    root = block()
    return root


def load_vmt(fs, path, _depth=0):
    """-> (shader, params) with 'patch' includes resolved, or None if the material is missing."""
    path = path.lower().replace("\\", "/").strip().lstrip("/")
    if not path.startswith("materials/"):
        path = "materials/" + path
    if not path.endswith(".vmt"):
        path += ".vmt"
    if path not in fs:
        return None
    root = parse_kv(fs.read(path).decode("latin-1"))
    if not root:
        return None
    shader = next(iter(root))
    prm = root[shader]
    if not isinstance(prm, dict):
        return None
    if shader == "patch" and _depth < 4:
        base = load_vmt(fs, prm.get("include", ""), _depth + 1)
        if base is None:
            return None
        shader, p2 = base
        p2 = dict(p2)
        for sec in ("insert", "replace"):
            if isinstance(prm.get(sec), dict):
                p2.update(prm[sec])
        return shader, p2
    # merge the dx fallback blocks the way a dx9 client would
    for k in list(prm):
        if isinstance(prm[k], dict) and k in (">=dx90", ">=dx90_20b", ">dx80", f"{shader}_hdr_dx9"):
            for a, b in prm[k].items():
                prm[a] = b
    return shader, prm


def tex_path(name):
    n = name.lower().replace("\\", "/").strip().lstrip("/").removeprefix("materials/")
    n = n.removesuffix(".vtf")
    return "materials/" + n + ".vtf"
